#include "emulator/seh_dispatch.hpp"
#include "emulator/ttd_internal.hpp"
#include "emulator/uc_internal.hpp"
#include "emulator/win32_env.hpp"

#include <karyo/disasm.hpp>
#include <karyo/emulator.hpp>
#include <karyo/x86_reg_layout.hpp>

#include <Zydis/Zydis.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace karyo {

const VA MicroEmulator::kDefaultStackBase = 0x7FF00000ULL;  // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kTebBase64 = 0x7FFDF0000000ULL;     // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kPebBase64 = 0x7FFD80000000ULL;     // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kTebBase32 = 0x7FFDF000ULL;         // KARYO-ALLOW: MicroEmulator synthetic memory layout
const VA MicroEmulator::kPebBase32 = 0x7FFD8000ULL;         // KARYO-ALLOW: MicroEmulator synthetic memory layout

void EmulationResult::apply_snapshots_to_overlay(OverlayMap& ov, MemoryMutability mut, const std::string& label) const {
  for (const auto& [va, bytes] : snapshots) {
    ov.add_region(va, bytes, mut, label);
  }
}

namespace {

constexpr size_t kMaxTraceEntries = 250000;

struct PcHitTracker {
  uint64_t hits = 0;
  uint64_t stop_on_hit = 0;
  bool watch_only = false;
};

struct TraceHookCtx {
  uint64_t count = 0;
  bool record = true;
  bool use_global_code_hook = false;
  bool use_block_hook = false;
  bool stopped_cleanly = false;
  bool stopped_at_noreturn = false;
  bool trace_truncated = false;
  Arch arch = Arch::X86_64;
  const std::vector<emu_detail::RegMapEntry>* rtable = nullptr;
  emu_detail::GuestMemMutator* mut = nullptr;
  std::vector<VA>* pcs = nullptr;
  VA last_pc = 0;
  const EmulationOptions* opts = nullptr;
  std::vector<MemWriteEvent>* mem_writes = nullptr;
  std::vector<MemReadEvent>* mem_reads = nullptr;
  std::vector<BreakpointHit>* bp_hits = nullptr;
  uint32_t indirect_jumps_seen = 0;
  uint64_t ret_sentinel = 0;
  uc_engine* uc = nullptr;
  struct ActivePcHook {
    const PcHookSpec* spec = nullptr;
    uint64_t hits = 0;
  };
  ttd_detail::TbDecodeCache tb_cache;
  ttd_detail::TbStepTracker tb_tracker;
  uint64_t last_win32_step = 0;
  std::unordered_map<VA, PcHitTracker> pc_hit_trackers;
  std::unordered_map<VA, std::vector<ActivePcHook>> pc_hooks;
  bool pc_redirected = false;
  VA redirect_pc = 0;
  std::string hook_error;

  uint64_t current_step_at(VA pc) const {
    if (use_global_code_hook) return (count > 0) ? (count - 1) : 0;
    if (use_block_hook) return tb_tracker.peek_step_at(emu_detail::mask_va(arch, pc));
    return 0;
  }

  uint64_t commit_block_up_to(VA pc) {
    if (!use_block_hook) return count;
    count = tb_tracker.commit_open_block_up_to(emu_detail::mask_va(arch, pc));
    return count;
  }
};

void block_hook_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  const VA va = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  ctx->tb_tracker.commit_previous_open_block_on_transition(va);
  ctx->count = ctx->tb_tracker.committed_steps;
  if (va == ctx->ret_sentinel) {
    ctx->stopped_cleanly = true;
    uc_emu_stop(uc);
    return;
  }
  const auto& decoded = ctx->tb_cache.decode_or_get(uc, ctx->arch, va, size, false);
  ctx->tb_tracker.open_owned(va, size, decoded.insn_pcs);
}

bool match_watch_range(const std::vector<std::pair<VA, size_t>>& ranges, uint64_t address) {
  for (const auto& [r_va, r_sz] : ranges) {
    if (r_sz == 0 || (address >= r_va && (address - r_va) < r_sz)) return true;
  }
  return false;
}

VA read_current_pc(uc_engine* uc, const TraceHookCtx* ctx) {
  VA pc = emu_detail::read_pc(uc, ctx->arch);
  return (pc != 0) ? pc : ctx->last_pc;
}

std::map<std::string, uint64_t> capture_event_regs(uc_engine* uc, const TraceHookCtx* ctx, VA pc, bool enabled) {
  std::map<std::string, uint64_t> regs;
  if (enabled && uc && ctx->rtable) {
    regs = emu_detail::read_all_gprs(uc, ctx->arch, *ctx->rtable);
    regs[ctx->arch == Arch::X86_64 ? "rip" : "eip"] = pc;
  }
  return regs;
}

template <typename CheckFn>
bool install_mem_watch_hooks(uc_engine* uc, int hook_type, void* cb, TraceHookCtx* hook_ctx,
                             const std::vector<std::pair<VA, size_t>>& ranges, const char* label, CheckFn&& check_uc) {
  if (ranges.empty()) return true;
  for (const auto& [r_va, r_sz] : ranges) {
    if (r_sz == 0) {
      uc_hook hh = 0;
      return check_uc(uc_hook_add(uc, &hh, hook_type, cb, hook_ctx, 1, 0), label);
    }
  }
  std::vector<std::pair<uint64_t, uint64_t>> intervals;
  intervals.reserve(ranges.size());
  for (const auto& [r_va, r_sz] : ranges) {
    const uint64_t r_end = (r_sz - 1 > std::numeric_limits<uint64_t>::max() - r_va)
                               ? std::numeric_limits<uint64_t>::max()
                               : (r_va + r_sz - 1);
    intervals.emplace_back(r_va, r_end);
  }
  std::sort(intervals.begin(), intervals.end());
  std::vector<std::pair<uint64_t, uint64_t>> merged;
  for (const auto& [lo, hi] : intervals) {
    if (!merged.empty() &&
        (merged.back().second == std::numeric_limits<uint64_t>::max() || lo <= merged.back().second + 1)) {
      merged.back().second = std::max(merged.back().second, hi);
    } else {
      merged.emplace_back(lo, hi);
    }
  }
  for (const auto& [lo, hi] : merged) {
    uc_hook hh = 0;
    if (!check_uc(uc_hook_add(uc, &hh, hook_type, cb, hook_ctx, lo, hi), label)) return false;
  }
  return true;
}

void mem_write_hook_cb(uc_engine* uc, int /*type*/, uint64_t address, int size, int64_t value, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx->opts || ctx->opts->watch_write_ranges.empty()) return;
  if (ctx->mem_writes && ctx->mem_writes->size() >= ctx->opts->max_write_events) return;
  if (!match_watch_range(ctx->opts->watch_write_ranges, address)) return;

  VA pc = read_current_pc(uc, ctx);
  uint64_t uval = (size >= 8) ? static_cast<uint64_t>(value)
                              : (size > 0 ? (static_cast<uint64_t>(value) & ((1ULL << (size * 8)) - 1)) : 0ULL);
  if (ctx->mem_writes) {
    auto regs = capture_event_regs(uc, ctx, pc, ctx->opts->capture_write_regs);
    const uint64_t step = ctx->use_block_hook ? ctx->current_step_at(pc) : ctx->count;
    ctx->mem_writes->push_back(MemWriteEvent{step, pc, static_cast<VA>(address),
                                             static_cast<uint32_t>(std::max(size, 0)), uval, std::move(regs)});
  }
}

void mem_read_hook_cb(uc_engine* uc, int /*type*/, uint64_t address, int size, int64_t /*value*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx->opts || ctx->opts->watch_read_ranges.empty()) return;
  if (ctx->mem_reads && ctx->mem_reads->size() >= ctx->opts->max_read_events) return;
  if (!match_watch_range(ctx->opts->watch_read_ranges, address)) return;

  VA pc = read_current_pc(uc, ctx);
  uint64_t uval = 0;
  const size_t read_sz = (size > 0) ? std::min<size_t>(static_cast<size_t>(size), 8) : 0;
  if (uc && read_sz > 0) {
    std::array<uint8_t, 8> buf{};
    if (uc_mem_read(uc, address, buf.data(), read_sz) == KARYO_UC_ERR_OK) {
      for (size_t i = 0; i < read_sz; ++i) {
        uval |= static_cast<uint64_t>(buf[i]) << (i * 8);
      }
    }
  }
  if (ctx->mem_reads) {
    auto regs = capture_event_regs(uc, ctx, pc, ctx->opts->capture_read_regs);
    const uint64_t step = ctx->use_block_hook ? ctx->current_step_at(pc) : ctx->count;
    ctx->mem_reads->push_back(MemReadEvent{step, pc, static_cast<VA>(address), static_cast<uint32_t>(std::max(size, 0)),
                                           uval, std::move(regs)});
  }
}

void record_bp_hit(uc_engine* uc, uint64_t address, TraceHookCtx* ctx) {
  if (ctx->opts && ctx->bp_hits && ctx->rtable && ctx->bp_hits->size() < ctx->opts->max_bp_hits) {
    auto regs = emu_detail::read_all_gprs(uc, ctx->arch, *ctx->rtable);
    const VA mpc = static_cast<VA>(address);
    regs[ctx->arch == Arch::X86_64 ? "rip" : "eip"] = mpc;
    const uint64_t step = ctx->use_block_hook ? ctx->current_step_at(mpc) : ctx->count;
    ctx->bp_hits->push_back(BreakpointHit{step, mpc, std::move(regs)});
  }
}

void bp_watch_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  record_bp_hit(uc, address, ctx);
}

uint32_t cpuid_hook_cb(uc_engine* uc, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx || !ctx->opts) return 0;
  const bool is64 = ctx->arch == Arch::X86_64;
  uint64_t leaf = 0;
  uint64_t subleaf = 0;
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RAX : KARYO_UC_REG_EAX, &leaf);
  uc_reg_read(uc, is64 ? KARYO_UC_REG_RCX : KARYO_UC_REG_ECX, &subleaf);
  auto hit = lookup_cpuid(ctx->opts->cpuid, static_cast<uint32_t>(leaf), static_cast<uint32_t>(subleaf));
  if (!hit) return 0;
  const int regs64[4] = {KARYO_UC_REG_RAX, KARYO_UC_REG_RBX, KARYO_UC_REG_RCX, KARYO_UC_REG_RDX};
  const int regs32[4] = {KARYO_UC_REG_EAX, KARYO_UC_REG_EBX, KARYO_UC_REG_ECX, KARYO_UC_REG_EDX};
  for (int i = 0; i < 4; ++i) {
    if (is64) {
      uint64_t v = (*hit)[i];
      uc_reg_write(uc, regs64[i], &v);
    } else {
      uint32_t v = (*hit)[i];
      uc_reg_write(uc, regs32[i], &v);
    }
  }
  return 1;
}

void bp_stop_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  record_bp_hit(uc, address, ctx);
  ctx->stopped_cleanly = true;
  if (uc) uc_emu_stop(uc);
}

void bp_hit_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  const VA mpc = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  auto it = ctx->pc_hit_trackers.find(mpc);
  if (it == ctx->pc_hit_trackers.end()) return;
  auto& tracker = it->second;
  const uint64_t hits = ++tracker.hits;
  const bool should_stop = (tracker.stop_on_hit > 0 && hits == tracker.stop_on_hit);
  if (should_stop || tracker.watch_only) {
    record_bp_hit(uc, mpc, ctx);
  }
  if (should_stop) {
    ctx->stopped_cleanly = true;
    if (uc) uc_emu_stop(uc);
  }
}

void ret_sentinel_stop_hook_cb(uc_engine* uc, uint64_t /*address*/, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  ctx->stopped_cleanly = true;
  if (uc) uc_emu_stop(uc);
}

void pc_hook_cb(uc_engine* uc, uint64_t address, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  if (!ctx || !ctx->rtable || !ctx->mut) return;
  const VA mpc = emu_detail::mask_va(ctx->arch, static_cast<VA>(address));
  auto it = ctx->pc_hooks.find(mpc);
  if (it == ctx->pc_hooks.end()) return;
  const uint64_t cur_step = ctx->current_step_at(mpc);
  for (auto& ah : it->second) {
    if (!ah.spec) continue;
    const uint64_t hit_no = ++ah.hits;
    emu_detail::UnicornPcHookContext uctx(*ctx->mut, *ctx->rtable, mpc, hit_no, cur_step);
    try {
      if (ah.spec->callback) {
        ah.spec->callback(uctx);
      } else if (ah.spec->fast_return) {
        uctx.return_from_call(ah.spec->ret_value, ah.spec->pop_bytes);
      }
    } catch (const std::exception& ex) {
      ctx->commit_block_up_to(mpc);
      ctx->hook_error = ex.what();
      if (uc) uc_emu_stop(uc);
      return;
    }
    if (uctx.stopped) {
      ctx->commit_block_up_to(mpc);
      if (uctx.redirected) {
        emu_detail::write_pc(uc, ctx->arch, uctx.next_va);
      }
      ctx->stopped_cleanly = true;
      if (uc) uc_emu_stop(uc);
      return;
    }
    if (uctx.redirected) {
      if (ctx->use_block_hook) {
        ctx->commit_block_up_to(mpc);
        ctx->tb_tracker.committed_steps += 1;
        ctx->count = ctx->tb_tracker.committed_steps;
      }
      ctx->pc_redirected = true;
      ctx->redirect_pc = uctx.next_va;
      if (uc) uc_emu_stop(uc);
      return;
    }
  }
}

void code_hook_cb(uc_engine* uc, uint64_t address, uint32_t size, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  ctx->last_pc = static_cast<VA>(address);
  ++ctx->count;
  if (ctx->record && ctx->pcs) {
    if (ctx->pcs->size() < kMaxTraceEntries) {
      ctx->pcs->push_back(static_cast<VA>(address));
    } else {
      ctx->trace_truncated = true;
    }
  }

  if (ctx->opts && ctx->opts->stop_after_indirect_jumps > 0 && ctx->uc) {
    if (ctx->indirect_jumps_seen >= ctx->opts->stop_after_indirect_jumps) {
      ctx->stopped_cleanly = true;
      uc_emu_stop(ctx->uc);
      return;
    }

    uint8_t insn_bytes[16] = {0};
    size_t fetch_sz = std::min<size_t>(size > 0 ? size : 15, sizeof(insn_bytes));
    if (uc_mem_read(uc, address, insn_bytes, fetch_sz) == KARYO_UC_ERR_OK) {
      ZydisDecodedInstruction zinsn;
      ZydisDecodedOperand zops[ZYDIS_MAX_OPERAND_COUNT];
      if (ZYAN_SUCCESS(ZydisDecoderDecodeFull(&ctx->tb_cache.decoder(), insn_bytes, fetch_sz, &zinsn, zops))) {
        bool is_indirect_branch = false;
        if (zinsn.mnemonic == ZYDIS_MNEMONIC_JMP || zinsn.mnemonic == ZYDIS_MNEMONIC_CALL) {
          if (zinsn.operand_count_visible >= 1 &&
              (zops[0].type == ZYDIS_OPERAND_TYPE_REGISTER || zops[0].type == ZYDIS_OPERAND_TYPE_MEMORY)) {
            is_indirect_branch = true;
          }
        } else if (zinsn.mnemonic == ZYDIS_MNEMONIC_RET) {
          uint64_t rsp_val = 0;
          int esp_reg = (ctx->arch == Arch::X86_64) ? KARYO_UC_REG_RSP : KARYO_UC_REG_ESP;
          if (uc_reg_read(uc, esp_reg, &rsp_val) == KARYO_UC_ERR_OK) {
            uint64_t ret_target = 0;
            size_t ptr_sz = (ctx->arch == Arch::X86_64) ? 8 : 4;
            if (uc_mem_read(uc, rsp_val, &ret_target, ptr_sz) == KARYO_UC_ERR_OK) {
              if (ret_target != ctx->ret_sentinel) {
                is_indirect_branch = true;
              }
            }
          }
        }

        if (is_indirect_branch) {
          ++ctx->indirect_jumps_seen;
        }
      }
    }
  }
}

void noreturn_stop_hook_cb(uc_engine* uc, uint64_t /*address*/, uint32_t /*size*/, void* user_data) {
  auto* ctx = static_cast<TraceHookCtx*>(user_data);
  ctx->stopped_cleanly = true;
  ctx->stopped_at_noreturn = true;
  if (uc) uc_emu_stop(uc);
}

void seed_callee_saved_canaries(Arch arch, EmulationOptions& opts) {
  auto set_if_absent = [&](const char* name, uint64_t val) {
    if (!emu_detail::has_reg_ci(opts.initial_regs, name)) {
      opts.initial_regs[name] = val;
    }
  };
  if (arch == Arch::X86_64) {
    // KARYO-ALLOW: Non-zero ABI callee-saved canaries detect clobbers to 0.
    static constexpr std::pair<const char*, uint64_t> kX64Canaries[] = {
        {"rbx", 0x1111222233334444ULL},  // KARYO-ALLOW: ABI canary
        {"rbp", 0x2222333344445555ULL},  // KARYO-ALLOW: ABI canary
        {"rsi", 0x3333444455556666ULL},  // KARYO-ALLOW: ABI canary
        {"rdi", 0x4444555566667777ULL},  // KARYO-ALLOW: ABI canary
        {"r12", 0x5555666677778888ULL},  // KARYO-ALLOW: ABI canary
        {"r13", 0x6666777788889999ULL},  // KARYO-ALLOW: ABI canary
        {"r14", 0x777788889999AAAAULL},  // KARYO-ALLOW: ABI canary
        {"r15", 0x88889999AAAABBBBULL},  // KARYO-ALLOW: ABI canary
    };
    for (const auto& [name, val] : kX64Canaries) {
      set_if_absent(name, val);
    }
    for (int i = 6; i <= 15; ++i) {
      std::string lo_name = "xmm" + std::to_string(i);
      std::string hi_name = lo_name + "_hi";
      uint64_t lo_val = 0x1020304050607000ULL + static_cast<uint64_t>(i);  // KARYO-ALLOW: ABI canary
      uint64_t hi_val = 0xA0B0C0D0E0F01000ULL + static_cast<uint64_t>(i);  // KARYO-ALLOW: ABI canary
      set_if_absent(lo_name.c_str(), lo_val);
      set_if_absent(hi_name.c_str(), hi_val);
    }
  } else {
    static constexpr std::pair<const char*, uint64_t> kX86Canaries[] = {
        {"ebx", 0x11223344ULL},  // KARYO-ALLOW: ABI canary
        {"ebp", 0x22334455ULL},  // KARYO-ALLOW: ABI canary
        {"esi", 0x33445566ULL},  // KARYO-ALLOW: ABI canary
        {"edi", 0x44556677ULL},  // KARYO-ALLOW: ABI canary
    };
    for (const auto& [name, val] : kX86Canaries) {
      set_if_absent(name, val);
    }
  }
}

bool compare_emulation_outputs(Arch arch, const EmulationResult& ra, const EmulationResult& rb,
                               bool compare_primary_ret, const std::vector<std::string>& compare_regs,
                               const std::vector<std::pair<VA, size_t>>& compare_mem, const std::string& label_prefix,
                               VectorDiffResult& vr) {
  if (!ra.halted_cleanly || !rb.halted_cleanly) {
    if (ra.hit_insn_limit || rb.hit_insn_limit) {
      vr.status = "budget_exceeded";
    } else if (!ra.halted_cleanly && !rb.halted_cleanly) {
      vr.status = "both_faulted";
    } else {
      vr.status = "one_faulted";
    }
    vr.reason = label_prefix + "emulation error: A='" + ra.error + "' B='" + rb.error + "'";
    return false;
  }

  if (ra.halted_at_noreturn || rb.halted_at_noreturn) {
    if (!ra.halted_at_noreturn || !rb.halted_at_noreturn || ra.final_pc != rb.final_pc) {
      vr.status = "ret_mismatch";
      vr.reason = label_prefix + "Mismatch on noreturn API termination";
      return false;
    }
  } else {
    if (compare_primary_ret && vr.expected_ret != vr.actual_ret) {
      vr.status = "ret_mismatch";
      vr.reason = label_prefix + "Return value mismatch";
      return false;
    }

    for (const auto& reg_spec : compare_regs) {
      std::string low = emu_detail::to_lower_str(reg_spec);
      if (low == "xmm0_32") {
        auto va = emu_detail::lookup_reg_ci(ra.final_regs, "xmm0");
        auto vb = emu_detail::lookup_reg_ci(rb.final_regs, "xmm0");
        if (!va || !vb || (static_cast<uint32_t>(*va) != static_cast<uint32_t>(*vb))) {
          vr.status = "ret_mismatch";
          vr.reason = label_prefix + "Register xmm0_32 mismatch";
          return false;
        }
      } else if (low == "xmm0_128") {
        auto va_lo = emu_detail::lookup_reg_ci(ra.final_regs, "xmm0");
        auto vb_lo = emu_detail::lookup_reg_ci(rb.final_regs, "xmm0");
        auto va_hi = emu_detail::lookup_reg_ci(ra.final_regs, "xmm0_hi");
        auto vb_hi = emu_detail::lookup_reg_ci(rb.final_regs, "xmm0_hi");
        if (!va_lo || !vb_lo || !va_hi || !vb_hi || *va_lo != *vb_lo || *va_hi != *vb_hi) {
          vr.status = "ret_mismatch";
          vr.reason = label_prefix + "Register xmm0_128 mismatch";
          return false;
        }
      } else {
        auto va = emu_detail::lookup_reg_ci(ra.final_regs, low);
        auto vb = emu_detail::lookup_reg_ci(rb.final_regs, low);
        if (!va || !vb || *va != *vb) {
          vr.status = "ret_mismatch";
          vr.reason = label_prefix + "Register '" + reg_spec + "' mismatch";
          return false;
        }
      }
    }

    const std::string sp_reg = emu_detail::to_lower_str(sp_reg_name(arch));
    if (emu_detail::lookup_reg_ci(ra.final_regs, sp_reg) != emu_detail::lookup_reg_ci(rb.final_regs, sp_reg)) {
      vr.status = "abi_mismatch";
      vr.reason = label_prefix + "Stack pointer (" + sp_reg + ") mismatch";
      return false;
    }

    for (const char* cs_canon : callee_saved_gprs(arch)) {
      const std::string cs = emu_detail::to_lower_str(cs_canon);
      if (emu_detail::lookup_reg_ci(ra.final_regs, cs) != emu_detail::lookup_reg_ci(rb.final_regs, cs)) {
        vr.status = "abi_mismatch";
        vr.reason = label_prefix + "Callee-saved register '" + cs + "' mismatch";
        return false;
      }
    }
    if (arch == Arch::X86_64) {
      for (int i = 6; i <= 15; ++i) {
        std::string lo_name = "xmm" + std::to_string(i);
        std::string hi_name = lo_name + "_hi";
        if (emu_detail::lookup_reg_ci(ra.final_regs, lo_name) != emu_detail::lookup_reg_ci(rb.final_regs, lo_name) ||
            emu_detail::lookup_reg_ci(ra.final_regs, hi_name) != emu_detail::lookup_reg_ci(rb.final_regs, hi_name)) {
          vr.status = "abi_mismatch";
          vr.reason = label_prefix + "Callee-saved register '" + lo_name + "' mismatch";
          return false;
        }
      }
    }

    constexpr uint64_t kDfMask = 0x400ULL;
    uint64_t df_a = emu_detail::lookup_reg_ci(ra.final_regs, "eflags").value_or(0) & kDfMask;
    uint64_t df_b = emu_detail::lookup_reg_ci(rb.final_regs, "eflags").value_or(0) & kDfMask;
    if (df_a != df_b) {
      vr.status = "abi_mismatch";
      vr.reason = label_prefix + "Direction Flag (DF) mismatch";
      return false;
    }
  }

  for (const auto& [cmp_va, cmp_sz] : compare_mem) {
    if (cmp_sz == 0) continue;
    auto ita = ra.snapshots.find(cmp_va);
    auto itb = rb.snapshots.find(cmp_va);
    if (ita == ra.snapshots.end() || itb == rb.snapshots.end() || ita->second.size() != cmp_sz ||
        itb->second.size() != cmp_sz || ita->second != itb->second) {
      std::ostringstream hs;
      hs << std::hex << cmp_va;
      vr.status = "mem_mismatch";
      vr.reason = label_prefix + "Memory/global mismatch at VA 0x" + hs.str();
      return false;
    }
  }

  vr.status = "match";
  vr.reason = "matched";
  return true;
}

}  // namespace

MicroEmulator::MicroEmulator(Arch arch) : arch_(arch) {}
MicroEmulator::~MicroEmulator() = default;

bool MicroEmulator::resolve_stack_layout(Arch arch, const EmulationOptions& opts, VA& out_base, size_t& out_size,
                                         std::string* out_err) {
  constexpr size_t kMinStackSize = 0x2000;
  size_t sz = opts.stack_size;
  if (sz == 0) {
    sz = kDefaultStackSize;
  } else {
    if (sz < kMinStackSize) {
      if (out_err) *out_err = "Invalid stack_size: must be at least 0x2000 bytes";
      return false;
    }
    if (sz > std::numeric_limits<size_t>::max() - 0xFFFULL) {
      if (out_err) *out_err = "Invalid stack_size: page-alignment overflow";
      return false;
    }
    sz = (sz + 0xFFFULL) & ~0xFFFULL;
  }

  VA base = 0;
  if (opts.stack_base_override.has_value()) {
    base = *opts.stack_base_override & ~0xFFFULL;
  } else if (sz <= kDefaultStackSize) {
    base = kDefaultStackBase;
  } else {
    // Grow large stacks strictly below `PEImage::kSyntheticImportBase` so they never collide with
    // synthetic IAT stubs, the return sentinel, 32-bit GDT/PEB/TEB pages, or `KUSER_SHARED_DATA`.
    const VA large_top = PEImage::kSyntheticImportBase - 0x100000ULL;
    constexpr VA kMinAutoStackBase = VA{16} << 20;
    if (sz > large_top - kMinAutoStackBase) {
      if (out_err) *out_err = "Invalid stack_size: exceeds available auto-placed stack space";
      return false;
    }
    base = large_top - sz;
  }

  // Keep `base + sz` strictly below 4 GB on x86-32 (so 32-bit `TEB.StackBase` never wraps to 0)
  // and below the top unmapped guard page on x86-64.
  const uint64_t max_end =
      (arch == Arch::X86) ? ((uint64_t{1} << 32) - 0x1000ULL) : (std::numeric_limits<uint64_t>::max() - 0xFFFULL);
  if (base >= max_end || static_cast<uint64_t>(sz) > max_end - base) {
    if (out_err) *out_err = "Invalid stack_size: stack range overflows address space";
    return false;
  }
  out_base = base;
  out_size = sz;
  return true;
}

EmulationResult MicroEmulator::emulate(const PEImage& image, VA start_va, const OverlayMap* overlay,
                                       const EmulationOptions& opts) const {
  EmulationResult res;
  const OverlayMap& mem = overlay ? *overlay : image.base_overlay();

  emu_detail::UcGuard guard;
  emu_detail::UnicornMachineLayout layout;
  if (!emu_detail::init_unicorn_machine(guard.uc, arch_, image, mem, opts, layout, res.error)) {
    return res;
  }

  auto check_uc = [&](uc_err e, const char* what) -> bool {
    if (e != KARYO_UC_ERR_OK) {
      res.error = std::string(what) + " failed: " + uc_strerror(e);
      return false;
    }
    return true;
  };

  const uint64_t ret_sentinel = layout.ret_sentinel;
  const auto& rtable = layout.rtable;
  emu_detail::GuestMemMutator mut(guard.uc, arch_);

  TraceHookCtx hook_ctx;
  hook_ctx.record = opts.record_trace;
  hook_ctx.arch = arch_;
  hook_ctx.rtable = &rtable;
  hook_ctx.mut = &mut;
  hook_ctx.pcs = &res.executed_pcs;
  hook_ctx.opts = &opts;
  hook_ctx.mem_writes = &res.mem_writes;
  hook_ctx.mem_reads = &res.mem_reads;
  hook_ctx.bp_hits = &res.bp_hits;
  hook_ctx.ret_sentinel = ret_sentinel;
  hook_ctx.uc = guard.uc;
  hook_ctx.tb_cache.init(arch_);

  // JIT Fast-Path: only attach global [1, 0] UC_HOOK_CODE when per-instruction tracing or
  // indirect-jump counting is requested; when `fast_forward` is enabled, skip UC_HOOK_BLOCK too
  // and rely on Unicorn's native instruction-count limit (`count = opts.max_insns`) for maximum JIT speed.
  const bool need_global_code_hook = opts.record_trace || opts.count_insns || opts.stop_after_indirect_jumps > 0;
  hook_ctx.use_global_code_hook = need_global_code_hook;
  hook_ctx.use_block_hook = !need_global_code_hook && !opts.fast_forward;
  if (need_global_code_hook) {
    uc_hook hh_code = 0;
    if (!check_uc(uc_hook_add(guard.uc, &hh_code, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&code_hook_cb), &hook_ctx,
                              1, 0),
                  "uc_hook_add(code)")) {
      return res;
    }
  } else if (!opts.fast_forward) {
    uc_hook hh_block = 0;
    if (!check_uc(uc_hook_add(guard.uc, &hh_block, KARYO_UC_HOOK_BLOCK, reinterpret_cast<void*>(&block_hook_cb),
                              &hook_ctx, 1, 0),
                  "uc_hook_add(block)")) {
      return res;
    }
  } else if (opts.stop_va.has_value() && *opts.stop_va != ret_sentinel) {
    uc_hook hh_ret = 0;
    if (!check_uc(
            uc_hook_add(guard.uc, &hh_ret, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&ret_sentinel_stop_hook_cb),
                        &hook_ctx, ret_sentinel, ret_sentinel),
            "uc_hook_add(ret_sentinel)")) {
      return res;
    }
  }
  if (!opts.cpuid.empty()) {
    uc_hook hh_cpuid = 0;
    if (!check_uc(uc_hook_add(guard.uc, &hh_cpuid, KARYO_UC_HOOK_INSN, reinterpret_cast<void*>(&cpuid_hook_cb),
                              &hook_ctx, 1, 0, KARYO_UC_X86_INS_CPUID),
                  "uc_hook_add(cpuid)")) {
      return res;
    }
  }

  std::set<VA> seen_watch_pcs;
  for (VA raw_pc : opts.watch_pcs) {
    const VA pc = emu_detail::mask_va(arch_, raw_pc);
    if (seen_watch_pcs.insert(pc).second) {
      uc_hook hh_wp = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_wp, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_watch_hook_cb),
                                &hook_ctx, pc, pc),
                    "uc_hook_add(watch_pc)")) {
        return res;
      }
    }
  }

  std::set<VA> seen_break_pcs;
  for (VA raw_pc : opts.break_on_pcs) {
    const VA pc = emu_detail::mask_va(arch_, raw_pc);
    if (seen_break_pcs.insert(pc).second) {
      uc_hook hh_bp = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_bp, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_stop_hook_cb),
                                &hook_ctx, pc, pc),
                    "uc_hook_add(break_pc)")) {
        return res;
      }
    }
  }

  for (const auto& spec : opts.break_on_pc_hits) {
    const VA pc = emu_detail::mask_va(arch_, spec.pc);
    auto [it, inserted] = hook_ctx.pc_hit_trackers.emplace(pc, PcHitTracker{});
    if (spec.stop_on_hit == 0) {
      it->second.watch_only = true;
    } else if (it->second.stop_on_hit == 0 || spec.stop_on_hit < it->second.stop_on_hit) {
      it->second.stop_on_hit = spec.stop_on_hit;
    }
    if (inserted) {
      uc_hook hh_bp_hit = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_bp_hit, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&bp_hit_hook_cb),
                                &hook_ctx, pc, pc),
                    "uc_hook_add(break_pc_hit)")) {
        return res;
      }
    }
  }

  if (!install_mem_watch_hooks(guard.uc, KARYO_UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(&mem_write_hook_cb),
                               &hook_ctx, opts.watch_write_ranges, "uc_hook_add(mem_write)", check_uc)) {
    return res;
  }
  if (!install_mem_watch_hooks(guard.uc, KARYO_UC_HOOK_MEM_READ, reinterpret_cast<void*>(&mem_read_hook_cb), &hook_ctx,
                               opts.watch_read_ranges, "uc_hook_add(mem_read)", check_uc)) {
    return res;
  }

  if (!opts.win32_env.has_value()) {
    for (VA nr_va : layout.noreturn_stub_vas) {
      uc_hook hh_nr = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_nr, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&noreturn_stop_hook_cb),
                                &hook_ctx, nr_va, nr_va),
                    "uc_hook_add(noreturn_iat)")) {
        return res;
      }
    }
  }

  for (const auto& hspec : opts.pc_hooks) {
    const VA hpc = emu_detail::mask_va(arch_, hspec.pc);
    auto [it, inserted] = hook_ctx.pc_hooks.emplace(hpc, std::vector<TraceHookCtx::ActivePcHook>{});
    it->second.push_back(TraceHookCtx::ActivePcHook{&hspec, 0});
    if (inserted) {
      uc_hook hh_pc = 0;
      if (!check_uc(uc_hook_add(guard.uc, &hh_pc, KARYO_UC_HOOK_CODE, reinterpret_cast<void*>(&pc_hook_cb), &hook_ctx,
                                hpc, hpc),
                    "uc_hook_add(pc_hook)")) {
        return res;
      }
    }
  }

  std::unique_ptr<emu_detail::Win32EnvRuntime> win32_env;
  if (opts.win32_env.has_value()) {
    if (!need_global_code_hook) {
      uc_hook hh_fault_sync = 0;
      if (!emu_detail::install_fault_pc_sync_sentinel(guard.uc, arch_, &hh_fault_sync, res.error)) {
        return res;
      }
    }
    win32_env = std::make_unique<emu_detail::Win32EnvRuntime>(arch_, mut, rtable, image, layout, *opts.win32_env);
    win32_env->set_step_provider([&]() {
      const uint64_t s = hook_ctx.current_step_at(emu_detail::read_pc(guard.uc, arch_));
      hook_ctx.last_win32_step = s;
      return s;
    });
    win32_env->set_skip_stub_predicate(
        [&]() { return hook_ctx.pc_redirected || hook_ctx.stopped_cleanly || !hook_ctx.hook_error.empty(); });
    if (!win32_env->initialize(res.error)) {
      return res;
    }
  }

  auto copy_win32_outputs = [&]() {
    if (!win32_env) return;
    res.api_calls = win32_env->api_calls();
    res.exceptions = win32_env->exceptions();
    res.dynamic_regions = win32_env->dynamic_regions();
    res.stdout_bytes = win32_env->stdout_bytes();
    res.stderr_bytes = win32_env->stderr_bytes();
    res.exit_code = win32_env->exit_code();
  };

  if (opts.max_insns == 0) {
    const VA masked_start = emu_detail::mask_va(arch_, start_va);
    if (!emu_detail::write_pc(guard.uc, arch_, masked_start, &res.error)) {
      copy_win32_outputs();
      return res;
    }
    res.final_regs = emu_detail::read_all_gprs(guard.uc, arch_, rtable);
    res.final_pc = masked_start;
    res.insns_executed = 0;
    res.halted_cleanly = false;
    res.hit_insn_limit = true;
    res.error = "max_insns is 0";
  } else {
    const uint64_t until_va = emu_detail::mask_va(arch_, opts.stop_va.value_or(ret_sentinel));
    uint64_t run_pc = emu_detail::mask_va(arch_, start_va);
    size_t remaining_insns = opts.max_insns;
    bool hook_exhausted_budget = false;
    bool seh_fatal = false;
    bool seh_is_fastfail = false;
    std::string seh_fatal_error;
    uc_err err = KARYO_UC_ERR_OK;

    while (true) {
      hook_ctx.pc_redirected = false;
      hook_ctx.redirect_pc = 0;
      if (win32_env && win32_env->seh()) {
        win32_env->seh()->clear_fault_latch();
      }
      const uint64_t prev_count = hook_ctx.count;
      err = uc_emu_start(guard.uc, run_pc, until_va, 0, remaining_insns);

      if (win32_env) {
        VA api_next_pc = 0;
        bool api_stopped = false;
        bool api_noreturn = false;
        std::string api_err;
        const bool has_api = win32_env->consume_api_redirect(api_next_pc, api_stopped, api_noreturn, api_err);
        if (!api_err.empty()) {
          hook_ctx.hook_error = std::move(api_err);
          break;
        }
        if (has_api || api_stopped) {
          if (hook_ctx.use_block_hook) {
            hook_ctx.tb_tracker.committed_steps = std::max<uint64_t>(
                hook_ctx.tb_tracker.committed_steps, hook_ctx.last_win32_step + (has_api ? 1ULL : 0ULL));
            hook_ctx.tb_tracker.active = false;
            hook_ctx.tb_tracker.insn_pcs_ref = nullptr;
            hook_ctx.count = hook_ctx.tb_tracker.committed_steps;
          }
          if (api_stopped) {
            hook_ctx.stopped_cleanly = true;
            hook_ctx.stopped_at_noreturn = api_noreturn;
            err = KARYO_UC_ERR_OK;
            break;
          }
          run_pc = emu_detail::mask_va(arch_, api_next_pc);
          if (!emu_detail::write_pc(guard.uc, arch_, run_pc, &res.error)) {
            copy_win32_outputs();
            return res;
          }
          if (run_pc == until_va) {
            hook_ctx.stopped_cleanly = true;
            err = KARYO_UC_ERR_OK;
            break;
          }
          const uint64_t delta = (hook_ctx.count > prev_count) ? (hook_ctx.count - prev_count) : 1ULL;
          if (delta >= remaining_insns) {
            hook_exhausted_budget = true;
            break;
          }
          remaining_insns -= static_cast<size_t>(delta);
          continue;
        }

        if (win32_env->seh() && win32_env->seh()->has_pending_dispatch()) {
          auto outcome = win32_env->seh()->take_pending();
          if (hook_ctx.use_block_hook) {
            hook_ctx.tb_tracker.committed_steps = std::max<uint64_t>(
                hook_ctx.tb_tracker.committed_steps, hook_ctx.last_win32_step + (outcome.dispatched ? 1ULL : 0ULL));
            hook_ctx.tb_tracker.active = false;
            hook_ctx.tb_tracker.insn_pcs_ref = nullptr;
            hook_ctx.count = hook_ctx.tb_tracker.committed_steps;
          }
          if (outcome.fatal) {
            seh_fatal = true;
            seh_is_fastfail = outcome.is_fastfail;
            seh_fatal_error = std::move(outcome.error);
            break;
          }
          if (outcome.dispatched) {
            run_pc = emu_detail::mask_va(arch_, outcome.next_pc);
            if (!emu_detail::write_pc(guard.uc, arch_, run_pc, &res.error)) {
              copy_win32_outputs();
              return res;
            }
            if (run_pc == until_va) {
              hook_ctx.stopped_cleanly = true;
              err = KARYO_UC_ERR_OK;
              break;
            }
            const uint64_t delta = (hook_ctx.count > prev_count) ? (hook_ctx.count - prev_count) : 1ULL;
            if (delta >= remaining_insns) {
              hook_exhausted_budget = true;
              break;
            }
            remaining_insns -= static_cast<size_t>(delta);
            continue;
          }
        }
      }

      if (err != KARYO_UC_ERR_OK || !hook_ctx.pc_redirected || hook_ctx.stopped_cleanly ||
          !hook_ctx.hook_error.empty()) {
        break;
      }
      run_pc = hook_ctx.redirect_pc;
      if (!emu_detail::write_pc(guard.uc, arch_, run_pc, &res.error)) {
        copy_win32_outputs();
        return res;
      }
      if (run_pc == until_va) {
        hook_ctx.stopped_cleanly = true;
        break;
      }
      const uint64_t delta = (hook_ctx.count > prev_count) ? (hook_ctx.count - prev_count) : 1ULL;
      if (delta >= remaining_insns) {
        hook_exhausted_budget = true;
        break;
      }
      remaining_insns -= static_cast<size_t>(delta);
    }
    if (hook_ctx.use_block_hook && hook_ctx.tb_tracker.active) {
      hook_ctx.commit_block_up_to(emu_detail::read_pc(guard.uc, arch_));
    }
    res.insns_executed = hook_ctx.count;
    res.trace_truncated = hook_ctx.trace_truncated;
    res.halted_at_noreturn = hook_ctx.stopped_at_noreturn;
    res.final_regs = emu_detail::read_all_gprs(guard.uc, arch_, rtable);
    res.final_pc = res.final_regs[arch_ == Arch::X86_64 ? "rip" : "eip"];
    if (seh_fatal) {
      res.halted_cleanly = false;
      res.halted_at_noreturn = seh_is_fastfail;
      res.error = seh_fatal_error;
    } else if (!hook_ctx.hook_error.empty()) {
      res.halted_cleanly = false;
      res.error = hook_ctx.hook_error;
    } else if (hook_exhausted_budget) {
      res.halted_cleanly = false;
      res.hit_insn_limit = true;
      res.error = "Exceeded max_insns without reaching stop address";
    } else if (err == KARYO_UC_ERR_OK) {
      if (hook_ctx.stopped_cleanly || res.final_pc == until_va) {
        res.halted_cleanly = true;
      } else {
        res.hit_insn_limit = true;
        if (opts.fast_forward && !need_global_code_hook) {
          res.insns_executed = opts.max_insns;
        }
        res.error = "Exceeded max_insns without reaching stop address";
      }
    } else if (hook_ctx.stopped_cleanly) {
      res.halted_cleanly = true;
    } else {
      if (res.insns_executed >= opts.max_insns) {
        res.hit_insn_limit = true;
      }
      res.error = uc_strerror(err);
    }
  }
  copy_win32_outputs();

  // Capture requested memory snapshots (and overlay view for post-unpack disassembly!)
  OverlayMap post_mem = mem.clone();
  for (const auto& [snap_va, snap_sz] : opts.snapshot_ranges) {
    if (snap_sz == 0) continue;
    std::vector<uint8_t> buf(snap_sz, 0);
    uc_err snap_err = uc_mem_read(guard.uc, snap_va, buf.data(), snap_sz);
    if (snap_err == KARYO_UC_ERR_OK) {
      post_mem.add_region(snap_va, buf, MemoryMutability::Constant, "emu_snap");
      res.snapshots[snap_va] = std::move(buf);
    } else {
      res.halted_cleanly = false;
      std::ostringstream oss;
      oss << "snapshot_ranges read failed for [0x" << std::hex << snap_va << ", 0x" << (snap_va + snap_sz)
          << "): " << uc_strerror(snap_err);
      if (res.error.empty()) {
        res.error = oss.str();
      } else {
        res.error += "; " + oss.str();
      }
    }
  }

  // When Win32 Mini-OS is active, also snapshot all Win32-owned mapped ranges (VirtualAlloc/heap,
  // PEB.Ldr, synthetic DLLs, dynamic stub pool, SEH trampoline) so TraceSnapshot::from_emulation
  // includes dynamically created memory without failing on unmapped accesses.
  if (win32_env) {
    for (const auto& [w_va, w_sz] : win32_env->all_mapped_ranges()) {
      if (w_sz == 0 || res.snapshots.contains(w_va)) continue;
      std::vector<uint8_t> buf(w_sz, 0);
      if (uc_mem_read(guard.uc, w_va, buf.data(), w_sz) == KARYO_UC_ERR_OK) {
        post_mem.add_region(w_va, buf, MemoryMutability::Mutable, "win32_env_snap");
        res.snapshots[w_va] = std::move(buf);
      }
    }
  }

  // Extract observed indirect branch transitions from recorded PC trace
  if (opts.record_trace && res.executed_pcs.size() >= 2) {
    Disassembler dis(arch_);
    std::unordered_map<VA, std::optional<InstructionInfo>> decoded_cache;
    for (size_t i = 0; i + 1 < res.executed_pcs.size(); ++i) {
      VA cur_pc = res.executed_pcs[i];
      VA next_pc = res.executed_pcs[i + 1];
      if (next_pc == ret_sentinel) continue;

      auto it = decoded_cache.find(cur_pc);
      if (it == decoded_cache.end()) {
        it = decoded_cache.emplace(cur_pc, dis.decode_one(post_mem, cur_pc)).first;
      }
      if (it->second && ((it->second->is_branch && it->second->is_indirect) || it->second->is_ret)) {
        auto& vec = res.observed_indirect_edges[cur_pc];
        if (std::find(vec.begin(), vec.end(), next_pc) == vec.end()) {
          vec.push_back(next_pc);
        }
      }
    }
  }

  return res;
}

DifferentialTestResult MicroEmulator::differential_test(const PEImage& image_a, VA va_a, const PEImage& image_b,
                                                        VA va_b, uint32_t num_vectors, size_t max_insns,
                                                        const OverlayMap* base_overlay_a,
                                                        const OverlayMap* base_overlay_b, const CpuidMap& cpuid) {
  DifferentialTestResult out;
  if (image_a.arch() != image_b.arch()) {
    out.reason = "Architecture mismatch between images";
    return out;
  }

  Arch arch = image_a.arch();
  MicroEmulator emu(arch);
  const char* ret_reg = (arch == Arch::X86_64) ? "rax" : "eax";
  std::vector<std::string> arg_regs = (arch == Arch::X86_64) ? std::vector<std::string>{"rcx", "rdx", "r8", "r9"}
                                                             : std::vector<std::string>{"ecx", "edx"};

  static constexpr std::array<uint64_t, 8> kSeeds = {0ULL,  1ULL,          2ULL,          7ULL,
                                                     42ULL, 0xFFFFFFFFULL, 0x12345678ULL, 0xDEADBEEFULL};
  std::mt19937_64 rng(0x5EEDCAFE99887766ULL);

  for (uint32_t i = 0; i < num_vectors; ++i) {
    EmulationOptions opts;
    opts.record_trace = false;
    opts.count_insns = true;
    opts.max_insns = max_insns;
    opts.cpuid = cpuid;
    for (size_t k = 0; k < arg_regs.size(); ++k) {
      uint64_t val = (i < kSeeds.size()) ? kSeeds[(i + k) % kSeeds.size()] : (rng() & 0xFFFFFFFFULL);
      opts.initial_regs[arg_regs[k]] = val;
    }
    if (i == 1 && arg_regs.size() >= 2) opts.initial_regs[arg_regs[1]] = 0;
    seed_callee_saved_canaries(arch, opts);

    auto ra = emu.emulate(image_a, va_a, base_overlay_a, opts);
    auto rb = emu.emulate(image_b, va_b, base_overlay_b, opts);

    out.total_insns_a += ra.insns_executed;
    out.total_insns_b += rb.insns_executed;
    ++out.vectors_tested;

    uint64_t ret_a = ra.final_regs.contains(ret_reg) ? ra.final_regs[ret_reg] : 0;
    uint64_t ret_b = rb.final_regs.contains(ret_reg) ? rb.final_regs[ret_reg] : 0;
    VectorDiffResult vr;
    vr.expected_ret = ret_a;
    vr.actual_ret = ret_b;
    if (!compare_emulation_outputs(arch, ra, rb, true, {}, {}, "", vr)) {
      out.failing_input = opts.initial_regs;
      out.expected_ret = ret_a;
      out.actual_ret = ret_b;
      out.reason = vr.reason;
      return out;
    }
  }

  out.passed = true;
  out.reason = "All concrete Unicorn differential test vectors matched";
  return out;
}

void MicroEmulator::marshal_input_case(Arch arch, const EmulationInputCase& ic, EmulationOptions& opts, OverlayMap& ov,
                                       OverlayMap* mirror_ov, const PEImage* image_a, const PEImage* image_b,
                                       std::vector<std::pair<VA, size_t>>* out_arg_buffers) {
  static constexpr std::array<const char*, 4> kWin64ArgRegs = {"rcx", "rdx", "r8", "r9"};

  uint64_t total_scratch = 0;
  for (const auto& arg : ic.args) {
    if (!arg.is_buffer) continue;
    const uint64_t raw_sz = std::max<size_t>(1, arg.buffer.size());
    if (raw_sz > UINT64_MAX - 0xFFULL) {
      throw std::overflow_error("MicroEmulator::marshal_input_case: scratch buffer size overflow");
    }
    const uint64_t padded_sz = (raw_sz + 0xFFULL) & ~0xFFULL;
    if (padded_sz > UINT64_MAX - total_scratch) {
      throw std::overflow_error("MicroEmulator::marshal_input_case: total scratch size overflow");
    }
    total_scratch += padded_sz;
  }

  VA next_scratch_va = emu_detail::kDefaultScratchBase;
  if (total_scratch > 0) {
    std::vector<std::pair<VA, VA>> occupied;
    auto add_occupied = [&](VA start, uint64_t sz) {
      const uint64_t eff_sz = std::max<uint64_t>(1, sz);
      const VA p_lo = start & ~0xFFFULL;
      const VA end_plus = (eff_sz > UINT64_MAX - start) ? UINT64_MAX : (start + eff_sz);
      const VA p_hi = (end_plus > UINT64_MAX - 0xFFFULL) ? UINT64_MAX : ((end_plus + 0xFFFULL) & ~0xFFFULL);
      if (p_hi > p_lo) occupied.emplace_back(p_lo, p_hi);
    };
    auto add_overlay_regions = [&](const OverlayMap& map) {
      for (const auto& reg : map.regions()) {
        add_occupied(reg.va, reg.data.size());
      }
    };
    auto add_image_reservations = [&](const PEImage& img) {
      for (const auto& sec : img.sections()) {
        const uint64_t sec_sz = std::max<uint64_t>(sec.virtual_size, sec.raw_size);
        add_occupied(sec.va, std::max<uint64_t>(1, sec_sz == 0 ? 0x1000 : sec_sz));
      }
      if (!img.raw_bytes().empty()) {
        add_occupied(img.image_base(), 0x1000);
      }
      if ((opts.stub_iat || opts.win32_env.has_value()) && !img.imports().empty()) {
        const uint64_t stub_sz = img.imports().size() * PEImage::kSyntheticImportStride + 0x1000;
        add_occupied(PEImage::kSyntheticImportBase, stub_sz);
      }
    };
    add_overlay_regions(ov);
    if (mirror_ov) add_overlay_regions(*mirror_ov);
    if (image_a) add_image_reservations(*image_a);
    if (image_b) add_image_reservations(*image_b);
    for (const auto& [mva, mbytes] : ic.mem) {
      add_occupied(mva, mbytes.size());
    }
    VA stack_base = 0;
    size_t stack_size = 0;
    std::string stack_err;
    if (!resolve_stack_layout(arch, opts, stack_base, stack_size, &stack_err)) {
      throw std::invalid_argument(stack_err);
    }
    add_occupied(stack_base, stack_size);
    add_occupied(emu_detail::kRetSentinelVa, 0x1000);
    if (opts.map_teb_peb) {
      if (arch == Arch::X86_64) {
        add_occupied(kTebBase64, kTebPebSize);
        add_occupied(kPebBase64, kTebPebSize);
      } else {
        add_occupied(kTebBase32, kTebPebSize32);
        add_occupied(kPebBase32, kTebPebSize32);
        add_occupied(emu_detail::kGdtBase32, 0x1000);
      }
      add_occupied(kKUserSharedDataVa, kKUserSharedDataSize);
    }
    std::sort(occupied.begin(), occupied.end());

    auto find_free_base = [&](VA start_va, VA limit_va) -> std::optional<VA> {
      VA cand = (start_va + 0xFFFULL) & ~0xFFFULL;
      while (cand <= limit_va && total_scratch <= (limit_va - cand)) {
        VA cand_end = cand + total_scratch;
        bool bumped = false;
        for (const auto& [occ_lo, occ_hi] : occupied) {
          if (occ_hi <= cand) continue;
          if (occ_lo >= cand_end) break;
          if (occ_hi > limit_va || occ_hi > UINT64_MAX - 0xFFFULL) return std::nullopt;
          cand = (occ_hi + 0xFFFULL) & ~0xFFFULL;
          bumped = true;
          break;
        }
        if (!bumped) return cand;
      }
      return std::nullopt;
    };

    const VA limit_va = (arch == Arch::X86) ? emu_detail::kX86UserLimitVa : emu_detail::kX64UserLimitVa;
    if (auto found = find_free_base(emu_detail::kDefaultScratchBase, limit_va)) {
      next_scratch_va = *found;
    } else if (auto fallback = find_free_base(emu_detail::kFallbackScratchBase, limit_va)) {
      next_scratch_va = *fallback;
    } else {
      throw std::runtime_error("MicroEmulator::marshal_input_case: unable to allocate conflict-free scratch region");
    }
  }

  std::map<std::string, uint64_t> caller_regs = std::move(opts.initial_regs);
  std::vector<uint64_t> caller_stack = std::move(opts.stack_args);
  opts.initial_regs.clear();
  opts.stack_args.clear();

  for (size_t ai = 0; ai < ic.args.size(); ++ai) {
    uint64_t arg_val = ic.args[ai].scalar;
    if (ic.args[ai].is_buffer) {
      arg_val = next_scratch_va;
      std::vector<uint8_t> padded = ic.args[ai].buffer;
      if (padded.empty()) padded.push_back(0);
      ov.add_region(arg_val, padded, MemoryMutability::Mutable, "emu_arg_buf");
      if (mirror_ov) {
        mirror_ov->add_region(arg_val, padded, MemoryMutability::Mutable, "emu_arg_buf");
      }
      if (out_arg_buffers) {
        out_arg_buffers->emplace_back(arg_val, padded.size());
        opts.snapshot_ranges.emplace_back(arg_val, padded.size());
      }
      next_scratch_va = (next_scratch_va + padded.size() + 0xFFULL) & ~0xFFULL;
    }

    if (arch == Arch::X86_64) {
      if (ai < 4) {
        opts.initial_regs[kWin64ArgRegs[ai]] = arg_val;
      } else {
        opts.stack_args.push_back(arg_val);
      }
    } else {
      opts.stack_args.push_back(arg_val);
      if (ai == 0 && !emu_detail::has_reg_ci(ic.regs, "ecx")) opts.initial_regs["ecx"] = arg_val;
      if (ai == 1 && !emu_detail::has_reg_ci(ic.regs, "edx")) opts.initial_regs["edx"] = arg_val;
    }
  }

  for (const auto& [rname, rval] : ic.regs) {
    opts.initial_regs[rname] = rval;
  }
  for (const auto& [rname, rval] : caller_regs) {
    opts.initial_regs[rname] = rval;
  }
  for (uint64_t sa : ic.stack_args) {
    opts.stack_args.push_back(sa);
  }
  for (uint64_t sa : caller_stack) {
    opts.stack_args.push_back(sa);
  }
  for (const auto& [mva, mbytes] : ic.mem) {
    ov.add_region(mva, mbytes, MemoryMutability::Mutable, "emu_case_mem");
    if (mirror_ov) {
      mirror_ov->add_region(mva, mbytes, MemoryMutability::Mutable, "emu_case_mem");
    }
  }
  opts.snapshot_ranges.insert(opts.snapshot_ranges.end(), ic.compare_mem.begin(), ic.compare_mem.end());
}

DifferentialTestResult MicroEmulator::verify_by_emulation(const PEImage& image_a, VA va_a, const PEImage& image_b,
                                                          VA va_b, const std::vector<EmulationInputCase>& cases,
                                                          const OverlayMap* base_overlay_a,
                                                          const OverlayMap* base_overlay_b, bool stub_iat,
                                                          size_t max_insns, const CpuidMap& cpuid) {
  if (cases.empty()) {
    return differential_test(image_a, va_a, image_b, va_b, 24, max_insns, base_overlay_a, base_overlay_b, cpuid);
  }

  DifferentialTestResult out;
  if (image_a.arch() != image_b.arch()) {
    out.reason = "Architecture mismatch between images";
    return out;
  }

  const Arch arch = image_a.arch();
  MicroEmulator emu(arch);
  const char* ret_reg = (arch == Arch::X86_64) ? "rax" : "eax";

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& ic = cases[ci];
    OverlayMap ova = base_overlay_a ? base_overlay_a->clone() : image_a.clone_overlay();
    OverlayMap ovb = base_overlay_b ? base_overlay_b->clone() : image_b.clone_overlay();

    EmulationOptions opts;
    opts.record_trace = false;
    opts.count_insns = true;
    opts.stub_iat = stub_iat;
    opts.max_insns = max_insns;
    opts.cpuid = cpuid;
    std::vector<std::pair<VA, size_t>> arg_buffers;
    marshal_input_case(arch, ic, opts, ova, &ovb, &image_a, &image_b, &arg_buffers);
    seed_callee_saved_canaries(arch, opts);

    auto ra = emu.emulate(image_a, va_a, &ova, opts);
    auto rb = emu.emulate(image_b, va_b, &ovb, opts);

    uint64_t ret_a = ra.final_regs.contains(ret_reg) ? ra.final_regs[ret_reg] : 0;
    uint64_t ret_b = rb.final_regs.contains(ret_reg) ? rb.final_regs[ret_reg] : 0;

    VectorDiffResult vr;
    vr.index = static_cast<uint32_t>(ci);
    vr.expected_ret = ret_a;
    vr.actual_ret = ret_b;
    vr.orig_halted = ra.halted_cleanly;
    vr.patched_halted = rb.halted_cleanly;
    vr.orig_insns = ra.insns_executed;
    vr.patched_insns = rb.insns_executed;

    out.total_insns_a += ra.insns_executed;
    out.total_insns_b += rb.insns_executed;
    ++out.vectors_tested;

    std::vector<std::pair<VA, size_t>> all_cmp_mem = ic.compare_mem;
    all_cmp_mem.insert(all_cmp_mem.end(), arg_buffers.begin(), arg_buffers.end());

    const std::string prefix = "Case #" + std::to_string(ci) + " ";
    if (!compare_emulation_outputs(arch, ra, rb, ic.compare_primary_ret, ic.compare_regs, all_cmp_mem, prefix, vr)) {
      if (out.reason.empty()) {
        out.failing_input = opts.initial_regs;
        out.failing_input["case_index"] = ci;
        out.expected_ret = ret_a;
        out.actual_ret = ret_b;
        out.reason = vr.reason;
      }
    }
    out.results.push_back(std::move(vr));
  }

  out.passed = out.reason.empty();
  if (out.passed) {
    out.reason = "All relocated-PE InputCase emulations matched";
  }
  return out;
}

}  // namespace karyo
