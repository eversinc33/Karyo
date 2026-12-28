#include "trace_internal.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/ArrayRef.h>

#include <opcodes.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace karyo {

namespace trace_detail {

namespace {

constexpr size_t kMaxVnBytes = 64;

inline bool read_vn_bytes(const FlatVarnode& vn, uint8_t* dst, const RegFile& regs, const uint8_t* uniq,
                          const PagedMemory& mem, Arch arch) {
  const uint8_t sz = vn.size;
  if (sz == 0) return true;
  if (sz > kMaxVnBytes) return false;
  switch (vn.space) {
    case VarnodeSpace::Const: {
      std::memset(dst, 0, sz);
      const uint8_t n = (sz > 8) ? 8 : sz;
      std::memcpy(dst, &vn.offset, n);
      return true;
    }
    case VarnodeSpace::Register:
      regs.read_bytes(vn.offset, dst, sz);
      return true;
    case VarnodeSpace::Unique:
      std::memcpy(dst, uniq + vn.unique_off, sz);
      return true;
    case VarnodeSpace::Ram:
      return mem.read_bytes(mask_va(vn.offset, arch), dst, sz);
    case VarnodeSpace::Other:
      std::memset(dst, 0, sz);
      return true;
  }
  return false;
}

inline bool write_vn_bytes(const FlatVarnode& vn, const uint8_t* src, RegFile& regs, uint8_t* uniq, PagedMemory& mem,
                           Arch arch) {
  const uint8_t sz = vn.size;
  if (sz == 0) return true;
  if (sz > kMaxVnBytes) return false;
  switch (vn.space) {
    case VarnodeSpace::Register:
      regs.write_bytes(vn.offset, src, sz);
      return true;
    case VarnodeSpace::Unique:
      std::memcpy(uniq + vn.unique_off, src, sz);
      return true;
    case VarnodeSpace::Ram:
      return mem.write_bytes(mask_va(vn.offset, arch), src, sz);
    case VarnodeSpace::Const:
    case VarnodeSpace::Other:
      return true;
  }
  return false;
}

inline void clear_vn_taint(TaintState& taint, const FlatVarnode& vn, Arch arch) {
  if (vn.size == 0) return;
  switch (vn.space) {
    case VarnodeSpace::Register:
      taint.clear_reg_taint(vn.offset, vn.size);
      break;
    case VarnodeSpace::Unique:
      taint.clear_unique_taint(vn.unique_off, vn.size);
      break;
    case VarnodeSpace::Ram:
      taint.clear_mem_taint(mask_va(vn.offset, arch), vn.size);
      break;
    default:
      break;
  }
}

inline llvm::APInt bytes_to_apint(const uint8_t* buf, uint8_t size_bytes) {
  const unsigned bits = static_cast<unsigned>(size_bytes) * 8u;
  uint64_t words[8]{};
  const unsigned num_words = (static_cast<unsigned>(size_bytes) + 7u) / 8u;
  std::memcpy(words, buf, size_bytes);
  return llvm::APInt(bits, llvm::ArrayRef<uint64_t>(words, num_words));
}

inline void apint_to_bytes(const llvm::APInt& v, uint8_t* dst, uint8_t size_bytes) {
  std::memset(dst, 0, size_bytes);
  const uint64_t* raw = v.getRawData();
  const size_t avail = static_cast<size_t>(v.getNumWords()) * sizeof(uint64_t);
  std::memcpy(dst, raw, std::min<size_t>(size_bytes, avail));
}

bool is_div_or_rem_opcode(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_DIV:
    case ghidra::CPUI_INT_REM:
    case ghidra::CPUI_INT_SDIV:
    case ghidra::CPUI_INT_SREM:
      return true;
    default:
      return false;
  }
}

uint8_t packed_mul_lane_bytes(std::string_view uname) {
  return static_cast<uint8_t>(pure_pcode_userop_lane_bits(llvm::StringRef(uname.data(), uname.size())) / 8u);
}

bool try_eval_ieee_float_op(uint32_t opcode, const uint8_t* in0, uint8_t in0_sz, const uint8_t* in1, uint8_t in1_sz,
                            uint8_t* out, uint8_t out_sz) {
  const auto opc = static_cast<ghidra::OpCode>(opcode);
  auto load_f = [](const uint8_t* p, uint8_t sz, double& v) -> bool {
    if (sz == 4) {
      float f = 0.0f;
      std::memcpy(&f, p, 4);
      v = static_cast<double>(f);
      return true;
    }
    if (sz == 8) {
      std::memcpy(&v, p, 8);
      return true;
    }
    return false;
  };
  auto store_f = [](double v, uint8_t* p, uint8_t sz) -> bool {
    if (sz == 4) {
      float f = static_cast<float>(v);
      std::memcpy(p, &f, 4);
      return true;
    }
    if (sz == 8) {
      std::memcpy(p, &v, 8);
      return true;
    }
    return false;
  };

  switch (opc) {
    case ghidra::CPUI_FLOAT_INT2FLOAT: {
      if (in0_sz == 0 || in0_sz > 8) return false;
      const int64_t si = llvm::APInt(in0_sz * 8u, load_le_u64(in0, in0_sz)).getSExtValue();
      return store_f(static_cast<double>(si), out, out_sz);
    }
    case ghidra::CPUI_FLOAT_FLOAT2FLOAT: {
      double a = 0.0;
      if (!load_f(in0, in0_sz, a)) return false;
      return store_f(a, out, out_sz);
    }
    case ghidra::CPUI_FLOAT_TRUNC: {
      double a = 0.0;
      if (!load_f(in0, in0_sz, a) || out_sz == 0 || out_sz > 8) return false;
      const unsigned obits = out_sz * 8u;
      const llvm::APInt min_s = llvm::APInt::getSignedMinValue(obits);
      const double min_d = static_cast<double>(min_s.getSExtValue());
      const double max_excl = -min_d;
      uint64_t r = min_s.getZExtValue();
      if (std::isfinite(a) && a > min_d && a < max_excl) {
        r = static_cast<uint64_t>(static_cast<int64_t>(std::trunc(a)));
      }
      store_le_u64(out, out_sz, r);
      return true;
    }
    case ghidra::CPUI_FLOAT_CEIL:
    case ghidra::CPUI_FLOAT_FLOOR:
    case ghidra::CPUI_FLOAT_ROUND:
    case ghidra::CPUI_FLOAT_NEG:
    case ghidra::CPUI_FLOAT_ABS:
    case ghidra::CPUI_FLOAT_SQRT: {
      double a = 0.0;
      if (!load_f(in0, in0_sz, a)) return false;
      double r = a;
      if (opc == ghidra::CPUI_FLOAT_CEIL) r = std::ceil(a);
      else if (opc == ghidra::CPUI_FLOAT_FLOOR) r = std::floor(a);
      else if (opc == ghidra::CPUI_FLOAT_ROUND) r = std::nearbyint(a);
      else if (opc == ghidra::CPUI_FLOAT_NEG) r = -a;
      else if (opc == ghidra::CPUI_FLOAT_ABS) r = std::fabs(a);
      else if (opc == ghidra::CPUI_FLOAT_SQRT) r = std::sqrt(a);
      return store_f(r, out, out_sz);
    }
    case ghidra::CPUI_FLOAT_ADD:
    case ghidra::CPUI_FLOAT_SUB:
    case ghidra::CPUI_FLOAT_MULT:
    case ghidra::CPUI_FLOAT_DIV: {
      double a = 0.0;
      double b = 0.0;
      if (!load_f(in0, in0_sz, a) || !load_f(in1, in1_sz, b)) return false;
      if (out_sz == 4) {
        const float fa = static_cast<float>(a);
        const float fb = static_cast<float>(b);
        float fr = 0.0f;
        if (opc == ghidra::CPUI_FLOAT_ADD) fr = fa + fb;
        else if (opc == ghidra::CPUI_FLOAT_SUB) fr = fa - fb;
        else if (opc == ghidra::CPUI_FLOAT_MULT) fr = fa * fb;
        else fr = fa / fb;
        std::memcpy(out, &fr, 4);
        return true;
      }
      double r = 0.0;
      if (opc == ghidra::CPUI_FLOAT_ADD) r = a + b;
      else if (opc == ghidra::CPUI_FLOAT_SUB) r = a - b;
      else if (opc == ghidra::CPUI_FLOAT_MULT) r = a * b;
      else r = a / b;
      return store_f(r, out, out_sz);
    }
    case ghidra::CPUI_FLOAT_EQUAL:
    case ghidra::CPUI_FLOAT_NOTEQUAL:
    case ghidra::CPUI_FLOAT_LESS:
    case ghidra::CPUI_FLOAT_LESSEQUAL:
    case ghidra::CPUI_FLOAT_NAN: {
      double a = 0.0;
      if (!load_f(in0, in0_sz, a)) return false;
      bool res = false;
      if (opc == ghidra::CPUI_FLOAT_NAN) {
        res = std::isnan(a);
      } else {
        double b = 0.0;
        if (!load_f(in1, in1_sz, b)) return false;
        if (opc == ghidra::CPUI_FLOAT_EQUAL) res = (a == b);
        else if (opc == ghidra::CPUI_FLOAT_NOTEQUAL) res = (a != b);
        else if (opc == ghidra::CPUI_FLOAT_LESS) res = (a < b);
        else res = (a <= b);
      }
      std::memset(out, 0, out_sz);
      if (out_sz > 0) out[0] = res ? 1u : 0u;
      return true;
    }
    default:
      return false;
  }
}

bool write_hits_watch_addr(VA addr, uint8_t size, VA watch_addr, Arch arch) {
  if (size == 0) return false;
  if (arch == Arch::X86 && addr + size > (uint64_t{1} << 32)) {
    for (uint8_t i = 0; i < size; ++i) {
      if (mask_va(addr + i, arch) == watch_addr) return true;
    }
    return false;
  }
  return watch_addr >= addr && (watch_addr - addr) < size;
}

}  // namespace

uint32_t apply_inject_now(Arch arch, const InjectSpec& inj, llvm::Value* sym_arg, bool apply_concrete_always,
                          RegFile& regs, PagedMemory& mem, PCodeTraceCache::Impl& cache, TaintState* taint,
                          std::string* err_out) {
  const uint32_t bytes = inj.bit_width / 8u;
  if (bytes == 0 || bytes > 8) {
    if (err_out) *err_out = "InjectSpec '" + inj.name + "' has unsupported bit_width";
    return 0;
  }
  const bool do_concrete = apply_concrete_always || inj.override_snapshot;
  const uint64_t val = mask_bits(inj.concrete_value, inj.bit_width);

  if (inj.kind == InjectKind::Reg) {
    auto slot = cache.resolve_reg(inj.reg_name);
    if (!slot.has_value()) {
      if (err_out) *err_out = "InjectSpec '" + inj.name + "' references unknown register '" + inj.reg_name + "'";
      return 0;
    }
    if (slot->is_eflags) {
      if (do_concrete) {
        const uint64_t next_v = inj.xor_delta ? (regs.pack_eflags() ^ val) : val;
        regs.unpack_eflags(inj.xor_delta ? next_v : mask_bits(next_v, inj.bit_width));
      }
      if (taint != nullptr && sym_arg != nullptr) {
        taint->set_eflags_taint(sym_arg);
      }
    } else {
      const uint32_t write_sz = std::min<uint32_t>(bytes, slot->size);
      if (do_concrete) {
        const uint64_t cur = regs.read_u64(slot->offset, static_cast<uint8_t>(write_sz));
        const uint64_t next_v = inj.xor_delta ? (cur ^ val) : val;
        regs.write_u64(slot->offset, static_cast<uint8_t>(write_sz), mask_bits(next_v, write_sz * 8u));
      }
      if (taint != nullptr && sym_arg != nullptr) {
        taint->set_reg_taint(slot->offset, write_sz, sym_arg);
      }
    }
    return 1;
  }

  const VA va = mask_va(inj.addr, arch);
  if (do_concrete) {
    uint64_t next_v = val;
    if (inj.xor_delta) {
      uint64_t cur = 0;
      if (!mem.read_u64(va, static_cast<uint8_t>(bytes), cur)) {
        if (err_out) *err_out = "InjectSpec '" + inj.name + "' targets unmapped memory";
        return 0;
      }
      next_v = cur ^ val;
    }
    uint8_t buf[8]{};
    store_le_u64(buf, static_cast<uint8_t>(bytes), mask_bits(next_v, inj.bit_width));
    if (!mem.write_bytes(va, buf, bytes)) {
      if (err_out) *err_out = "InjectSpec '" + inj.name + "' targets unmapped memory";
      return 0;
    }
  }
  if (taint != nullptr && sym_arg != nullptr) {
    taint->set_mem_taint(va, bytes, sym_arg);
  }
  return 1;
}

StepperResult run_trace_stepper(Arch arch, PCodeTraceCache::Impl& cache, PagedMemory& mem, RegFile& regs, VA start_pc,
                                const TraceStopSpec& stop, ObserverState* observer, TaintState* taint,
                                StepperHooks* hooks) {
  const auto t_start = std::chrono::steady_clock::now();

  StepperResult res;
  std::vector<uint8_t> uniq_mem(512, 0);

  std::unordered_set<VA> stop_pc_set;
  stop_pc_set.reserve(stop.stop_pcs.size());
  for (VA spc : stop.stop_pcs) {
    stop_pc_set.insert(mask_va(spc, arch));
  }
  const uint64_t stop_pc_target_hit = std::max<uint64_t>(1, stop.stop_pc_hit);
  const uint64_t stop_write_target_hit = std::max<uint64_t>(1, stop.stop_on_write_hit);
  const std::optional<VA> stop_write_addr =
      stop.stop_on_write_addr ? std::optional<VA>(mask_va(*stop.stop_on_write_addr, arch)) : std::nullopt;

  uint64_t stop_pc_hits = 0;
  uint64_t stop_write_hits = 0;
  const bool track_unique = (observer != nullptr || taint != nullptr);
  std::unordered_set<const FlatBlock*> seen_blocks;
  std::unordered_set<VA> unique_pcs;

  // Direct-mapped lock-free local cache of pinned FlatBlock pointers for this stepping run.
  static constexpr size_t kLocalCacheSize = 4096;
  static constexpr size_t kLocalCacheMask = kLocalCacheSize - 1;
  std::array<const FlatBlock*, kLocalCacheSize> local_blk_cache{};
  std::vector<std::shared_ptr<const FlatBlock>> pinned_blocks;
  std::unordered_set<uint64_t> code_pages;

  VA pc = mask_va(start_pc, arch);
  uint64_t steps = 0;
  std::string stop_reason;
  bool done = false;

  auto record_code_pages = [&](const FlatBlock* b) {
    if (!b || b->code_bytes.empty()) return;
    const VA first_pg = b->start_va >> PagedMemory::kPageShift;
    const VA last_pg = mask_va(b->start_va + b->code_bytes.size() - 1u, arch) >> PagedMemory::kPageShift;
    code_pages.insert(first_pg);
    if (last_pg != first_pg) code_pages.insert(last_pg);
  };

  auto note_ram_write = [&](VA raw_addr, uint8_t size, uint64_t val, bool is_tainted, uint64_t cur_step, VA cur_va,
                            bool& smc_hit_flag, bool& stop_write_flag) {
    const VA addr = mask_va(raw_addr, arch);
    if (!code_pages.empty() && size > 0) {
      const uint64_t p0 = addr >> PagedMemory::kPageShift;
      const uint64_t p1 = mask_va(addr + size - 1u, arch) >> PagedMemory::kPageShift;
      if (code_pages.count(p0) != 0 || (p1 != p0 && code_pages.count(p1) != 0)) {
        local_blk_cache.fill(nullptr);
        smc_hit_flag = true;
      }
    }
    if (observer) {
      observer->on_mem_access(cur_step, cur_va, addr, val, size, /*is_write=*/true, is_tainted);
    }
    if (stop_write_addr && write_hits_watch_addr(addr, size, *stop_write_addr, arch)) {
      ++stop_write_hits;
      if (stop_write_hits >= stop_write_target_hit) {
        stop_write_flag = true;
      }
    }
  };

  auto block_may_stop_mid = [&](const FlatBlock* b) -> bool {
    if (!b || b->insns.size() <= 1) return false;
    if (steps + b->insns.size() > stop.max_steps) return true;
    if (stop_write_addr.has_value() && b->has_early_store) return true;
    if (!stop_pc_set.empty()) {
      for (size_t i = 1; i < b->insns.size(); ++i) {
        if (stop_pc_set.count(b->insns[i].va) != 0) return true;
      }
    }
    if (hooks != nullptr) {
      for (const auto& pi : hooks->injects) {
        if (pi.fired || pi.spec == nullptr) continue;
        if (pi.spec->at_pc.has_value()) {
          const VA target_pc = mask_va(*pi.spec->at_pc, arch);
          for (size_t i = 1; i < b->insns.size(); ++i) {
            if (b->insns[i].va == target_pc) return true;
          }
        } else if (pi.spec->at_step > steps && pi.spec->at_step < steps + b->insns.size()) {
          return true;
        }
      }
      for (const auto& pc_cap : hooks->captures) {
        if (pc_cap.captured || pc_cap.spec == nullptr) continue;
        const VA target_pc = mask_va(pc_cap.spec->at_pc, arch);
        for (size_t i = 1; i < b->insns.size(); ++i) {
          if (b->insns[i].va == target_pc) return true;
        }
      }
    }
    return false;
  };

  const bool observe_shift_or_mul =
      observer != nullptr &&
      (observer->collect_builtins ||
       (observer->event_mask & (trace_event_bit(TraceEventKind::Shift) | trace_event_bit(TraceEventKind::Mul))) != 0);

  while (!done && steps < stop.max_steps) {
    // Check stop_pc before lifting so unmapped stop targets (e.g. sentinel return addresses) stop cleanly.
    if (!stop_pc_set.empty() && stop_pc_set.count(pc) != 0) {
      ++stop_pc_hits;
      if (stop_pc_hits >= stop_pc_target_hit) {
        stop_reason = "stop_pc";
        done = true;
        break;
      }
    }

    const size_t slot = static_cast<size_t>((pc ^ (pc >> 12)) & kLocalCacheMask);
    const FlatBlock* blk = local_blk_cache[slot];
    if (!blk || blk->start_va != pc) {
      auto sp = cache.get_or_lift_block(pc, mem, res.stats.cold_lifts, res.stats.lift_ms, /*single_insn=*/false);
      if (sp) {
        blk = sp.get();
        pinned_blocks.push_back(std::move(sp));
        local_blk_cache[slot] = blk;
        record_code_pages(blk);
      } else {
        blk = nullptr;
      }
    }
    if (blk && block_may_stop_mid(blk)) {
      auto sp = cache.get_or_lift_block(pc, mem, res.stats.cold_lifts, res.stats.lift_ms, /*single_insn=*/true);
      if (sp) {
        blk = sp.get();
        pinned_blocks.push_back(std::move(sp));
        record_code_pages(blk);
      } else {
        blk = nullptr;
      }
    }
    if (!blk || blk->insns.empty()) {
      stop_reason = "unmapped";
      done = true;
      break;
    }
    const bool new_block = track_unique && seen_blocks.insert(blk).second;

    for (size_t ii = 0; ii < blk->insns.size(); ++ii) {
      const FlatInsn& insn = blk->insns[ii];

      // For ii == 0 we already checked stop_pc at the top of the outer loop.
      if (ii > 0 && !stop_pc_set.empty() && stop_pc_set.count(insn.va) != 0) {
        ++stop_pc_hits;
        if (stop_pc_hits >= stop_pc_target_hit) {
          pc = insn.va;
          stop_reason = "stop_pc";
          done = true;
          break;
        }
      }

      if (steps >= stop.max_steps) {
        pc = insn.va;
        stop_reason = "max_steps";
        done = true;
        break;
      }

      if (new_block) {
        unique_pcs.insert(insn.va);
      }
      if (hooks != nullptr) {
        bool inject_modified_code = false;
        // Fire delayed injections triggered at this step or PC hit before executing this instruction.
        for (auto& pi : hooks->injects) {
          if (pi.fired || pi.spec == nullptr) continue;
          bool trigger = false;
          if (pi.spec->at_pc.has_value()) {
            if (insn.va == mask_va(*pi.spec->at_pc, arch)) {
              ++pi.pc_hits;
              if (pi.pc_hits >= std::max<uint64_t>(1, pi.spec->at_pc_hit)) {
                trigger = true;
              }
            }
          } else if (steps >= pi.spec->at_step) {
            trigger = true;
          }
          if (trigger) {
            pi.fired = true;
            std::string ierr;
            const uint32_t h =
                apply_inject_now(arch, *pi.spec, pi.sym_arg, pi.apply_concrete_always, regs, mem, cache, taint, &ierr);
            hooks->inject_hits += h;
            if (!ierr.empty() && hooks->inject_error.empty()) {
              hooks->inject_error = std::move(ierr);
            }
            if (h > 0 && pi.spec->kind == InjectKind::Mem && !code_pages.empty()) {
              const VA va = mask_va(pi.spec->addr, arch);
              const uint32_t bytes = std::max<uint32_t>(1u, pi.spec->bit_width / 8u);
              const uint64_t p0 = va >> PagedMemory::kPageShift;
              const uint64_t p1 = mask_va(va + bytes - 1u, arch) >> PagedMemory::kPageShift;
              if (code_pages.count(p0) != 0 || (p1 != p0 && code_pages.count(p1) != 0)) {
                local_blk_cache.fill(nullptr);
                inject_modified_code = true;
              }
            }
          }
        }
        if (inject_modified_code) {
          // Re-fetch and re-validate instruction bytes at `insn.va` before executing it.
          pc = insn.va;
          break;
        }
        // Fire mid-trace RegAtPc / MemAtPc captures before executing this instruction.
        for (auto& pc_cap : hooks->captures) {
          if (pc_cap.spec == nullptr || pc_cap.captured || steps < pc_cap.spec->min_step) continue;
          const auto& cspec = *pc_cap.spec;
          if (insn.va != mask_va(cspec.at_pc, arch)) continue;
          ++pc_cap.pc_hits;
          if (pc_cap.pc_hits < std::max<uint64_t>(1, cspec.at_pc_hit)) continue;
          pc_cap.captured = true;
          const uint32_t bytes = cspec.bit_width / 8u;
          if (cspec.kind == CaptureKind::RegAtPc) {
            if (auto slot = cache.resolve_reg(cspec.reg_name)) {
              if (slot->is_eflags) {
                pc_cap.val = mask_bits(regs.pack_eflags(), cspec.bit_width);
                if (taint != nullptr) pc_cap.sym = taint->read_eflags_val(regs, cspec.bit_width);
              } else {
                const uint32_t rsz = std::min<uint32_t>(bytes, slot->size);
                uint8_t cbuf[8]{};
                regs.read_bytes(slot->offset, cbuf, rsz);
                pc_cap.val = mask_bits(load_le_u64(cbuf, static_cast<uint8_t>(rsz)), cspec.bit_width);
                if (taint != nullptr) {
                  pc_cap.sym = taint->read_reg_val(slot->offset, rsz, cbuf);
                }
              }
            }
          } else if (cspec.kind == CaptureKind::MemAtPc) {
            const VA va = mask_va(cspec.addr, arch);
            uint8_t cbuf[8]{};
            if (mem.read_bytes(va, cbuf, bytes)) {
              pc_cap.val = mask_bits(load_le_u64(cbuf, static_cast<uint8_t>(bytes)), cspec.bit_width);
              if (taint != nullptr) {
                pc_cap.sym = taint->read_mem_val(va, bytes, cbuf);
              }
            }
          }
        }
      }
      if (observer) {
        observer->on_step(steps, insn.va);
      }

      if (insn.uniq_bytes > 0) {
        if (uniq_mem.size() < insn.uniq_bytes) {
          uniq_mem.resize(std::max<size_t>(insn.uniq_bytes, uniq_mem.size() * 2), 0);
        }
        std::memset(uniq_mem.data(), 0, insn.uniq_bytes);
      }
      if (taint) {
        taint->clear_unique(insn.uniq_bytes);
      }

      const VA next_pc = mask_va(insn.va + insn.length, arch);
      regs.write_u64(cache.ip_reg_offset, static_cast<uint8_t>(cache.ip_reg_size), next_pc);

      bool jumped = false;
      bool faulted = false;
      bool hit_stop_write = false;
      bool smc_hit = false;

      for (uint32_t idx = insn.op_begin; idx < insn.op_end;) {
        const FlatOp& op = blk->ops[idx];
        ++res.stats.pcode_ops_executed;
        const auto opc = static_cast<ghidra::OpCode>(op.opcode);

        switch (opc) {
          case ghidra::CPUI_COPY: {
            uint8_t buf[kMaxVnBytes]{};
            if (!read_vn_bytes(op.in[0], buf, regs, uniq_mem.data(), mem, arch) ||
                !write_vn_bytes(op.out, buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            bool val_tainted = false;
            if (taint) {
              if (taint->is_varnode_tainted(op.in[0])) {
                val_tainted = true;
                llvm::Value* v = taint->read_varnode_val(op.in[0], buf);
                taint->write_varnode_val(op.out, v);
              } else if (taint->is_varnode_tainted(op.out)) {
                clear_vn_taint(*taint, op.out, arch);
              }
            }
            if (op.out.space == VarnodeSpace::Ram) {
              note_ram_write(op.out.offset, op.out.size, load_le_u64(buf, op.out.size), val_tainted, steps, insn.va,
                             smc_hit, hit_stop_write);
            }
            ++idx;
            break;
          }

          case ghidra::CPUI_LOAD: {
            uint8_t addr_buf[kMaxVnBytes]{};
            if (!read_vn_bytes(op.in[1], addr_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            const VA addr = mask_va(load_le_u64(addr_buf, op.in[1].size), arch);
            bool addr_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[1])) {
              addr_tainted = true;
              llvm::Value* addr_val = taint->read_varnode_val(op.in[1], addr_buf);
              taint->record_tainted_mem_addr(steps, insn.va, addr, addr_val, /*is_write=*/false);
            }

            uint8_t val_buf[kMaxVnBytes];
            bool read_ok = false;
            if (op.out.size <= 8) {
              uint64_t tmp = 0;
              read_ok = mem.read_u64(addr, op.out.size, tmp);
              if (read_ok) store_le_u64(val_buf, op.out.size, tmp);
            } else if (op.out.size <= kMaxVnBytes) {
              read_ok = mem.read_bytes(addr, val_buf, op.out.size);
            }
            if (!read_ok || !write_vn_bytes(op.out, val_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }

            bool val_tainted = false;
            if (taint) {
              if (taint->is_mem_tainted(addr, op.out.size)) {
                val_tainted = true;
                llvm::Value* mv = taint->read_mem_val(addr, op.out.size, val_buf);
                taint->write_varnode_val(op.out, mv);
              } else if (taint->is_varnode_tainted(op.out)) {
                clear_vn_taint(*taint, op.out, arch);
              }
            }
            if (observer) {
              observer->on_mem_access(steps, insn.va, addr, load_le_u64(val_buf, op.out.size), op.out.size,
                                      /*is_write=*/false, addr_tainted || val_tainted);
            }
            if (op.out.space == VarnodeSpace::Ram) {
              note_ram_write(op.out.offset, op.out.size, load_le_u64(val_buf, op.out.size), addr_tainted || val_tainted,
                             steps, insn.va, smc_hit, hit_stop_write);
            }
            ++idx;
            break;
          }

          case ghidra::CPUI_STORE: {
            uint8_t addr_buf[kMaxVnBytes]{};
            uint8_t val_buf[kMaxVnBytes]{};
            if (!read_vn_bytes(op.in[1], addr_buf, regs, uniq_mem.data(), mem, arch) ||
                !read_vn_bytes(op.in[2], val_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            const VA addr = mask_va(load_le_u64(addr_buf, op.in[1].size), arch);
            bool addr_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[1])) {
              addr_tainted = true;
              llvm::Value* addr_val = taint->read_varnode_val(op.in[1], addr_buf);
              taint->record_tainted_mem_addr(steps, insn.va, addr, addr_val, /*is_write=*/true);
            }

            bool write_ok = false;
            if (op.in[2].size <= 8) {
              write_ok = mem.write_u64(addr, op.in[2].size, load_le_u64(val_buf, op.in[2].size));
            } else if (op.in[2].size <= kMaxVnBytes) {
              write_ok = mem.write_bytes(addr, val_buf, op.in[2].size);
            }
            if (!write_ok) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            bool val_tainted = false;
            if (taint) {
              if (taint->is_varnode_tainted(op.in[2])) {
                val_tainted = true;
                llvm::Value* vv = taint->read_varnode_val(op.in[2], val_buf);
                taint->set_mem_taint(addr, op.in[2].size, vv);
              } else if (taint->is_mem_tainted(addr, op.in[2].size)) {
                taint->clear_mem_taint(addr, op.in[2].size);
              }
            }
            note_ram_write(addr, op.in[2].size, load_le_u64(val_buf, op.in[2].size), addr_tainted || val_tainted, steps,
                           insn.va, smc_hit, hit_stop_write);
            ++idx;
            break;
          }

          case ghidra::CPUI_BRANCH: {
            if (op.in[0].space == VarnodeSpace::Const) {
              const int64_t delta = static_cast<int64_t>(op.in[0].offset);
              const int64_t next_idx = static_cast<int64_t>(idx) + delta;
              if (delta <= 0) {
                ++steps;
                if (steps >= stop.max_steps) {
                  pc = insn.va;
                  stop_reason = "max_steps";
                  faulted = true;
                  break;
                }
              }
              if (next_idx < static_cast<int64_t>(insn.op_begin) || next_idx >= static_cast<int64_t>(insn.op_end)) {
                idx = insn.op_end;
              } else {
                idx = static_cast<uint32_t>(next_idx);
              }
              break;
            }
            const VA target = mask_va(op.in[0].offset, arch);
            if (observer) {
              observer->on_branch(steps, insn.va, target, /*taken=*/true, /*indirect=*/false, /*tainted=*/false);
            }
            pc = target;
            jumped = true;
            idx = insn.op_end;
            break;
          }

          case ghidra::CPUI_CBRANCH: {
            uint8_t cond_buf[kMaxVnBytes]{};
            if (!read_vn_bytes(op.in[1], cond_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            const bool taken = load_le_u64(cond_buf, op.in[1].size) != 0;
            const bool is_intra = (op.in[0].space == VarnodeSpace::Const);

            bool cond_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[1])) {
              // Branchless LLVM `select` lowering for forward-skip CMOVcc patterns
              // (`CBRANCH next_pc/op_end, !cond; COPY/INT_ZEXT ...`).
              const bool skips_to_end =
                  (is_intra && static_cast<int64_t>(op.in[0].offset) >= 2 &&
                   static_cast<int64_t>(idx) + static_cast<int64_t>(op.in[0].offset) >=
                       static_cast<int64_t>(insn.op_end)) ||
                  (!is_intra && mask_va(op.in[0].offset, arch) == next_pc && idx + 1 < insn.op_end);
              if (skips_to_end && idx + 2 == insn.op_end) {
                const FlatOp& skipped = blk->ops[idx + 1];
                const auto sopc = static_cast<ghidra::OpCode>(skipped.opcode);
                const bool is_cmov_op =
                    (sopc == ghidra::CPUI_COPY || sopc == ghidra::CPUI_INT_ZEXT) && skipped.has_output &&
                    skipped.num_inputs == 1 &&
                    (skipped.out.space == VarnodeSpace::Register || skipped.out.space == VarnodeSpace::Unique) &&
                    skipped.out.size > 0 && skipped.out.size <= 8 && skipped.in[0].size > 0 && skipped.in[0].size <= 8;
                if (is_cmov_op) {
                  uint8_t old_dst_buf[8]{};
                  uint8_t src_buf[8]{};
                  if (read_vn_bytes(skipped.out, old_dst_buf, regs, uniq_mem.data(), mem, arch) &&
                      read_vn_bytes(skipped.in[0], src_buf, regs, uniq_mem.data(), mem, arch)) {
                    llvm::Value* cond_val = taint->read_varnode_val(op.in[1], cond_buf);
                    auto& b = taint->builder();
                    llvm::Value* skip_i1 =
                        cond_val->getType()->isIntegerTy(1)
                            ? cond_val
                            : b.CreateICmpNE(cond_val, llvm::ConstantInt::get(cond_val->getType(), 0));
                    const unsigned dst_bits = static_cast<unsigned>(skipped.out.size) * 8u;
                    auto* dst_ty = llvm::Type::getIntNTy(b.getContext(), dst_bits);
                    llvm::Value* old_sym = taint->read_varnode_val(skipped.out, old_dst_buf);
                    if (!old_sym) {
                      old_sym = llvm::ConstantInt::get(dst_ty, load_le_u64(old_dst_buf, skipped.out.size));
                    }
                    llvm::Value* src_sym = taint->read_varnode_val(skipped.in[0], src_buf);
                    if (!src_sym) {
                      auto* src_ty =
                          llvm::Type::getIntNTy(b.getContext(), static_cast<unsigned>(skipped.in[0].size) * 8u);
                      src_sym = llvm::ConstantInt::get(src_ty, load_le_u64(src_buf, skipped.in[0].size));
                    }
                    llvm::Value* new_sym = coerce_pcode_int(b, src_sym, dst_bits);
                    llvm::Value* sel = b.CreateSelect(skip_i1, coerce_pcode_int(b, old_sym, dst_bits), new_sym);
                    if (!taken) {
                      const uint64_t sv = mask_bits(load_le_u64(src_buf, skipped.in[0].size),
                                                    static_cast<unsigned>(skipped.in[0].size) * 8u);
                      uint8_t dst_out_buf[8]{};
                      store_le_u64(dst_out_buf, skipped.out.size, mask_bits(sv, dst_bits));
                      write_vn_bytes(skipped.out, dst_out_buf, regs, uniq_mem.data(), mem, arch);
                    }
                    taint->write_varnode_val(skipped.out, sel);
                    idx = insn.op_end;
                    break;
                  }
                }
              }
              cond_tainted = true;
              llvm::Value* cond_val = taint->read_varnode_val(op.in[1], cond_buf);
              taint->record_tainted_branch(steps, insn.va, taken, cond_val, is_intra ? "intra_cbranch" : "cbranch");
              if (taint->branch_policy() == BranchPolicy::StopOnSymBranch) {
                pc = insn.va;
                stop_reason = "sym_branch";
                faulted = true;
                break;
              }
            }
            if (observer && !is_intra) {
              observer->on_branch(steps, insn.va, mask_va(op.in[0].offset, arch), taken, /*indirect=*/false,
                                  cond_tainted);
            }
            if (taken) {
              if (is_intra) {
                const int64_t delta = static_cast<int64_t>(op.in[0].offset);
                const int64_t next_idx = static_cast<int64_t>(idx) + delta;
                if (delta <= 0) {
                  ++steps;
                  if (steps >= stop.max_steps) {
                    pc = insn.va;
                    stop_reason = "max_steps";
                    faulted = true;
                    break;
                  }
                }
                if (next_idx < static_cast<int64_t>(insn.op_begin) || next_idx >= static_cast<int64_t>(insn.op_end)) {
                  idx = insn.op_end;
                } else {
                  idx = static_cast<uint32_t>(next_idx);
                }
                break;
              }
              pc = mask_va(op.in[0].offset, arch);
              jumped = true;
              idx = insn.op_end;
              break;
            }
            ++idx;
            break;
          }

          case ghidra::CPUI_BRANCHIND:
          case ghidra::CPUI_CALLIND:
          case ghidra::CPUI_RETURN: {
            uint8_t tgt_buf[kMaxVnBytes]{};
            if (!read_vn_bytes(op.in[0], tgt_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            const VA target = mask_va(load_le_u64(tgt_buf, op.in[0].size), arch);
            bool tgt_tainted = false;
            if (taint && taint->is_varnode_tainted(op.in[0])) {
              tgt_tainted = true;
              llvm::Value* tgt_val = taint->read_varnode_val(op.in[0], tgt_buf);
              taint->record_tainted_branch(steps, insn.va, /*taken=*/true, tgt_val, "indirect_branch", target);
              if (taint->branch_policy() == BranchPolicy::StopOnSymBranch) {
                pc = insn.va;
                stop_reason = "sym_branch";
                faulted = true;
                break;
              }
            }
            if (observer) {
              observer->on_branch(steps, insn.va, target, /*taken=*/true, /*indirect=*/true, tgt_tainted);
            }
            pc = target;
            jumped = true;
            idx = insn.op_end;
            break;
          }

          case ghidra::CPUI_CALL: {
            const VA target = mask_va(op.in[0].offset, arch);
            if (observer) {
              observer->on_branch(steps, insn.va, target, /*taken=*/true, /*indirect=*/false, /*tainted=*/false);
            }
            pc = target;
            jumped = true;
            idx = insn.op_end;
            break;
          }

          case ghidra::CPUI_CALLOTHER: {
            const std::string& uname = cache.userop_name(op.userop_idx);
            if (is_benign_pcode_userop(uname) || uname == "MFENCE" || uname == "LFENCE" || uname == "SFENCE" ||
                uname == "LOCK" || uname == "UNLOCK") {
              ++idx;
              break;
            }
            if (uname == "swi" || uname == "hlt" || uname == "halt" || uname == "invalidInstructionException") {
              pc = insn.va;
              stop_reason = "halt";
              faulted = true;
              break;
            }

            uint8_t in0_buf[kMaxVnBytes]{};
            uint8_t in1_buf[kMaxVnBytes]{};
            uint8_t out_buf[kMaxVnBytes]{};
            if (op.num_inputs >= 1 && !read_vn_bytes(op.in[0], in0_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            if (op.num_inputs >= 2 && !read_vn_bytes(op.in[1], in1_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }

            if (uname == "rdtsc" || uname == "rdtscp" || uname == "RDTSC" || uname == "RDTSCP") {
              const uint64_t tsc = 0x10000ULL + steps * 16ULL;
              if (op.has_output) {
                store_le_u64(out_buf, op.out.size, tsc);
                write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
              } else {
                const uint8_t rw = (arch == Arch::X86_64) ? 8 : 4;
                const uint64_t rdx_off = (arch == Arch::X86_64) ? 0x10ULL : 0x08ULL;
                regs.write_u64(0x00ULL, rw, tsc & 0xFFFFFFFFULL);
                regs.write_u64(rdx_off, rw, (tsc >> 32) & 0xFFFFFFFFULL);
                if (taint) {
                  taint->clear_reg_taint(0x00ULL, rw);
                  taint->clear_reg_taint(rdx_off, rw);
                }
                if (uname == "rdtscp" || uname == "RDTSCP") {
                  const uint64_t rcx_off = (arch == Arch::X86_64) ? 0x08ULL : 0x04ULL;
                  regs.write_u64(rcx_off, rw, 0);
                  if (taint) taint->clear_reg_taint(rcx_off, rw);
                }
              }
            } else if (uname == "cpuid" || uname == "CPUID") {
              const uint8_t rw = (arch == Arch::X86_64) ? 8 : 4;
              for (uint64_t reg_i = 0; reg_i < 4; ++reg_i) {
                const uint64_t roff = reg_i * rw;
                regs.write_u64(roff, rw, 0);
                if (taint) taint->clear_reg_taint(roff, rw);
              }
            } else if ((uname == "bswap" || uname == "BSWAP") && op.has_output && op.num_inputs >= 1 &&
                       op.out.size <= kMaxVnBytes) {
              const uint8_t sz = op.out.size;
              for (uint8_t bi = 0; bi < sz; ++bi) {
                out_buf[bi] = in0_buf[sz - 1u - bi];
              }
              write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
            } else if (const uint8_t lane_bytes = packed_mul_lane_bytes(uname);
                       lane_bytes != 0 && op.has_output && op.num_inputs >= 2 && op.out.size <= kMaxVnBytes) {
              for (uint8_t off = 0; off + lane_bytes <= op.out.size; off += lane_bytes) {
                const uint64_t a = load_le_u64(in0_buf + off, lane_bytes);
                const uint64_t b = load_le_u64(in1_buf + off, lane_bytes);
                store_le_u64(out_buf + off, lane_bytes, a * b);
              }
              write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
            } else if (op.has_output && op.out.size <= kMaxVnBytes) {
              write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch);
            }

            if (taint) {
              taint->handle_callother(op, uname, in0_buf, in1_buf, out_buf);
            }
            if (op.has_output && op.out.space == VarnodeSpace::Ram) {
              const bool out_t = taint && taint->is_varnode_tainted(op.out);
              note_ram_write(op.out.offset, op.out.size, load_le_u64(out_buf, op.out.size), out_t, steps, insn.va,
                             smc_hit, hit_stop_write);
            }
            ++idx;
            break;
          }

          default: {
            if (!op.has_output || op.num_inputs == 0 || op.out.size == 0 || op.out.size > kMaxVnBytes) {
              ++idx;
              break;
            }

            uint8_t in0_buf[kMaxVnBytes]{};
            uint8_t in1_buf[kMaxVnBytes]{};
            uint8_t out_buf[kMaxVnBytes]{};

            if (!read_vn_bytes(op.in[0], in0_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }
            const bool has_in1 = (op.num_inputs >= 2);
            if (has_in1 && !read_vn_bytes(op.in[1], in1_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }

            const uint8_t in0_sz = op.in[0].size;
            const uint8_t in1_sz = (has_in1 && opc != ghidra::CPUI_SUBPIECE) ? op.in[1].size : 0;
            const uint8_t out_sz = op.out.size;

            bool evaluated = false;
            if (in0_sz <= 8 && in1_sz <= 8 && out_sz <= 8) {
              const uint64_t a = load_le_u64(in0_buf, in0_sz);
              const uint64_t b = (in1_sz > 0) ? load_le_u64(in1_buf, in1_sz) : 0ULL;
              if (auto r = eval_pure_pcode_op(op.opcode, a, static_cast<unsigned>(in0_sz) * 8u, b,
                                              static_cast<unsigned>(in1_sz) * 8u, static_cast<unsigned>(out_sz) * 8u,
                                              op.aux_bytes)) {
                store_le_u64(out_buf, out_sz, *r);
                evaluated = true;
              }
            } else {
              const llvm::APInt a_ap = bytes_to_apint(in0_buf, in0_sz);
              const std::optional<llvm::APInt> b_ap =
                  (in1_sz > 0) ? std::optional<llvm::APInt>(bytes_to_apint(in1_buf, in1_sz)) : std::nullopt;
              if (auto r = eval_pure_pcode_op_apint(op.opcode, a_ap, b_ap, static_cast<unsigned>(out_sz) * 8u,
                                                    op.aux_bytes)) {
                apint_to_bytes(*r, out_buf, out_sz);
                evaluated = true;
              }
            }

            if (!evaluated) {
              if (is_div_or_rem_opcode(op.opcode)) {
                pc = insn.va;
                stop_reason = "halt";
                faulted = true;
                break;
              }
              evaluated = try_eval_ieee_float_op(op.opcode, in0_buf, in0_sz, in1_buf, in1_sz, out_buf, out_sz);
            }

            if (!write_vn_bytes(op.out, out_buf, regs, uniq_mem.data(), mem, arch)) {
              pc = insn.va;
              stop_reason = "unmapped";
              faulted = true;
              break;
            }

            const bool any_in_tainted = (taint != nullptr) && (taint->is_varnode_tainted(op.in[0]) ||
                                                               (has_in1 && taint->is_varnode_tainted(op.in[1])));

            if (observe_shift_or_mul) {
              if (opc == ghidra::CPUI_INT_LEFT || opc == ghidra::CPUI_INT_RIGHT || opc == ghidra::CPUI_INT_SRIGHT) {
                const uint8_t amt = static_cast<uint8_t>(load_le_u64(in1_buf, op.in[1].size) & 0xFFu);
                const bool is_right = (opc != ghidra::CPUI_INT_LEFT);
                const bool is_signed = (opc == ghidra::CPUI_INT_SRIGHT);
                observer->on_shift(steps, insn.va, amt, is_right, is_signed, load_le_u64(in0_buf, in0_sz), in0_sz,
                                   any_in_tainted);
              } else if (opc == ghidra::CPUI_INT_MULT && out_sz <= 8) {
                observer->on_mul(steps, insn.va, load_le_u64(in0_buf, in0_sz), load_le_u64(out_buf, out_sz), out_sz,
                                 any_in_tainted);
              }
            }

            if (taint) {
              if (any_in_tainted) {
                taint->handle_pure_op(op, in0_buf, in1_buf, out_buf);
              } else if (taint->is_varnode_tainted(op.out)) {
                clear_vn_taint(*taint, op.out, arch);
              }
            }
            if (op.out.space == VarnodeSpace::Ram) {
              note_ram_write(op.out.offset, op.out.size, load_le_u64(out_buf, out_sz), any_in_tainted, steps, insn.va,
                             smc_hit, hit_stop_write);
            }

            ++idx;
            break;
          }
        }

        if (faulted) break;
      }

      if (faulted) {
        done = true;
        break;
      }

      ++steps;

      if (hit_stop_write) {
        pc = jumped ? pc : next_pc;
        stop_reason = "stop_write";
        done = true;
        break;
      }

      if (smc_hit && !jumped) {
        pc = next_pc;
        break;
      }

      if (jumped) {
        break;
      }
      pc = next_pc;
    }
  }

  if (stop_reason.empty()) {
    if (!stop_pc_set.empty() && stop_pc_set.count(pc) != 0) {
      ++stop_pc_hits;
      if (stop_pc_hits >= stop_pc_target_hit) {
        stop_reason = "stop_pc";
      }
    }
    if (stop_reason.empty()) {
      stop_reason = "max_steps";
    }
  }

  regs.write_u64(cache.ip_reg_offset, static_cast<uint8_t>(cache.ip_reg_size), pc);

  const auto t_end = std::chrono::steady_clock::now();
  const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

  res.stop_reason = stop_reason;
  res.final_pc = pc;
  res.stats.steps_executed = steps;
  res.stats.unique_pcs = unique_pcs.size();
  res.stats.step_ms = std::max(0.0, total_ms - res.stats.lift_ms);
  if (taint) {
    res.stats.tainted_ops_emitted = taint->tainted_ops_emitted();
    res.stats.tainted_branches = taint->tainted_branches().size();
    res.stats.tainted_mem_addrs = taint->tainted_mem_addrs();
  }
  return res;
}

}  // namespace trace_detail

// ---------------------------------------------------------------------------
// TraceLifter (constructor, destructor, observe)
// ---------------------------------------------------------------------------

TraceLifter::TraceLifter(Arch arch, std::shared_ptr<PCodeTraceCache> shared_cache)
    : arch_(arch), cache_(shared_cache ? std::move(shared_cache) : std::make_shared<PCodeTraceCache>(arch)) {
  if (cache_->arch() != arch_) {
    throw std::invalid_argument("TraceLifter: PCodeTraceCache architecture mismatch");
  }
}

TraceLifter::~TraceLifter() = default;

TraceObservationReport TraceLifter::observe(const TraceSnapshot& snap, const TraceStopSpec& stop,
                                            const TraceObserverSpec& observer, bool collect_builtins,
                                            const std::vector<InjectSpec>& perturbations) {
  trace_detail::PagedMemory mem;
  mem.init_from_overlay(snap.memory, arch_);

  trace_detail::RegFile regs;
  regs.load_from_snapshot(snap, cache_->impl());

  trace_detail::StepperHooks hooks;
  bool use_hooks = false;
  for (const auto& p : perturbations) {
    if (p.bit_width != 8 && p.bit_width != 16 && p.bit_width != 32 && p.bit_width != 64) {
      throw std::invalid_argument("TraceLifter::observe: unsupported perturbation bit_width " +
                                  std::to_string(p.bit_width));
    }
    if (p.at_pc.has_value() || p.at_step > 0) {
      trace_detail::StepperHooks::PendingInject pi;
      pi.spec = &p;
      pi.sym_arg = nullptr;
      pi.apply_concrete_always = true;
      hooks.injects.push_back(pi);
      use_hooks = true;
    } else {
      std::string err;
      trace_detail::apply_inject_now(arch_, p, nullptr, /*apply_concrete_always=*/true, regs, mem, cache_->impl(),
                                     nullptr, &err);
      if (!err.empty()) {
        throw std::runtime_error("TraceLifter::observe: " + err);
      }
    }
  }

  const VA start_pc =
      (snap.entry_pc != 0)
          ? trace_detail::mask_va(snap.entry_pc, arch_)
          : trace_detail::mask_va(
                regs.read_u64(cache_->impl().ip_reg_offset, static_cast<uint8_t>(cache_->impl().ip_reg_size)), arch_);

  trace_detail::ObserverState obs;
  obs.init(arch_, observer, collect_builtins);
  const bool need_obs = collect_builtins || observer.event_mask != 0 || !observer.watch_pcs.empty();

  trace_detail::StepperResult sr =
      trace_detail::run_trace_stepper(arch_, cache_->impl(), mem, regs, start_pc, stop, need_obs ? &obs : nullptr,
                                      /*taint=*/nullptr, use_hooks ? &hooks : nullptr);
  if (!hooks.inject_error.empty()) {
    throw std::runtime_error("TraceLifter::observe: " + hooks.inject_error);
  }

  std::map<std::string, uint64_t> final_regs;
  regs.export_canonical_regs(cache_->impl(), final_regs);
  obs.finalize(sr.stats.steps_executed, sr.stats.unique_pcs, sr.final_pc, sr.stop_reason, final_regs);
  return std::move(obs.report);
}

}  // namespace karyo
