#include "session.hpp"

#include <karyo/emulator.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <unordered_set>

namespace karyo::concolic {

void ExplorerSession::invalidate_mem_cache(ExecStep& s, VA va, uint32_t sz) {
  llvm::SmallVector<VA, 4> del;
  for (const auto& [kva, pair] : s.mem_ssa_cache) {
    uint32_t esz = pair.first;
    if (kva < va + sz && va < kva + esz) del.push_back(kva);
  }
  for (VA kva : del)
    s.mem_ssa_cache.erase(kva);
}

void ExplorerSession::invalidate_reg_cache(ExecStep& s, uint32_t off, uint32_t sz) {
  llvm::SmallVector<uint32_t, 4> del;
  for (const auto& [k, pair] : s.reg_ssa_cache) {
    uint32_t esz = pair.first;
    if (k < off + sz && off < k + esz) del.push_back(k);
  }
  for (uint32_t k : del)
    s.reg_ssa_cache.erase(k);
}

llvm::Value* ExplorerSession::load_reg_arg(const ExecStep& s, const char* rname, llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto it = reg_by_name_.find(rname);
  if (it == reg_by_name_.end()) return llvm::ConstantInt::get(iptr_ty, 0);
  auto [off, sz] = it->second;
  if (s.st.reg_known.known(off, sz)) {
    return llvm::ConstantInt::get(*ctx_, load_le_apint(s.st.regs.data() + off, sz));
  }
  auto cit = s.reg_ssa_cache.find(off);
  if (cit != s.reg_ssa_cache.end() && cit->second.first == sz) {
    return cit->second.second;
  }
  return ir.CreateLoad(iptr_ty, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
}

llvm::Value* ExplorerSession::load_stack_arg(const ExecStep& s, VA sp_at_call, uint64_t slot_off,
                                             std::vector<VA>& ptr_args, std::vector<VA>* stack_ptr_args,
                                             llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  VA slot_va = sp_at_call + slot_off;
  llvm::APInt sv;
  if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
    uint64_t u = sv.getZExtValue();
    ptr_args.push_back(u);
    if (stack_ptr_args && u >= opts_.stack_base && u >= sp_at_call && u < opts_.stack_top) {
      stack_ptr_args->push_back(u);
    }
    return llvm::ConstantInt::get(iptr_ty, u);
  }
  if (sp_at_call && find_arena_index(slot_va, ptr_bytes_) >= 0) {
    int aidx = find_arena_index(slot_va, ptr_bytes_);
    uint64_t rel = slot_va - arenas_[aidx].base_va;
    auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
    return ir.CreateLoad(iptr_ty, gep);
  }
  if (sp_at_call) {
    auto* ptr = ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, slot_va), llvm::PointerType::get(*ctx_, kTargetAS));
    return ir.CreateLoad(iptr_ty, ptr);
  }
  llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
  llvm::Value* dyn_addr = ir.CreateAdd(dyn_sp, llvm::ConstantInt::get(iptr_ty, slot_off));
  auto* ptr = ir.CreateIntToPtr(dyn_addr, llvm::PointerType::get(*ctx_, kTargetAS));
  return ir.CreateLoad(iptr_ty, ptr);
}

void ExplorerSession::clobber_volatile_regs(ExecStep& s, const std::vector<std::string>& preserved_regs,
                                            llvm::IRBuilder<>& ir) {
  // Clobber volatile caller-saved GPRs and core status flags in both concrete state and
  // `%karyo_regs` using unique opaque clobber intrinsics so SROA/SCCP/InstCombine cannot
  // forward stale pre-call values or fold clobbered registers to concrete constants.
  const uint64_t clobber_site_id = next_clobber_site_id_++;
  auto mark_sym_reg = [&](const char* rname) {
    auto it = reg_by_name_.find(rname);
    if (it == reg_by_name_.end()) return;
    auto [off, sz] = it->second;
    erase_overlapping_twoval(s.st.reg_twoval, off, sz);
    erase_overlapping_range(s.st.reg_iat_slot, off, sz);
    s.st.reg_known.mark(off, sz, false);
    invalidate_reg_cache(s, off, sz);
    if (sz > 0 && sz <= 16) {
      ir.CreateStore(emit_clobber_reg_value(off, sz, clobber_site_id, ir),
                     ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
    }
  };
  if (!preserved_regs.empty()) {
    std::unordered_set<std::string> keep;
    for (const auto& pr : preserved_regs)
      keep.insert(to_upper_ascii(pr));
    keep.insert(sp_reg_name_);
    for (const char* r : state_gpr_order(arch_)) {
      if (!keep.contains(r)) mark_sym_reg(r);
    }
  } else {
    for (const char* vr : volatile_gprs(arch_))
      mark_sym_reg(vr);
  }
  for (const char* fl : kX86CoreStatusFlags)
    mark_sym_reg(fl);
}

void ExplorerSession::emit_arena_clobber_stores(int aidx, VA lo, VA hi, llvm::IRBuilder<>& ir,
                                                const std::vector<VA>* skip_slots) {
  if (aidx < 0 || lo >= hi) return;
  llvm::AllocaInst* ai = live_arena_alloca(static_cast<size_t>(aidx));
  if (!ai) return;
  llvm::Type* ptr0_ty = llvm::PointerType::get(*ctx_, 0);
  llvm::Type* params[2] = {ptr0_ty, ir.getInt64Ty()};
  auto* fn_ty = llvm::FunctionType::get(ir.getVoidTy(), params, false);
  auto clob_fn = mod_->getOrInsertFunction("karyo.intrinsic.clobber_range", fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(clob_fn.getCallee())) {
    fdecl->setMemoryEffects(llvm::MemoryEffects::argMemOnly(llvm::ModRefInfo::Mod));
    fdecl->addParamAttr(0, llvm::Attribute::WriteOnly);
    fdecl->addParamAttr(0, llvm::Attribute::NoCapture);
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  VA arena_base = arenas_[aidx].base_va;
  VA arena_end = arena_base + arenas_[aidx].size;
  VA start_va = std::max<VA>(lo, arena_base);
  VA end_va = std::min<VA>(hi, arena_end);
  if (start_va >= end_va) return;

  // Build maximal contiguous sub-spans of [start_va, end_va) excluding any synced stack slots.
  std::vector<std::pair<VA, VA>> skips;
  if (skip_slots && !skip_slots->empty()) {
    skips.reserve(skip_slots->size());
    for (VA sva : *skip_slots) {
      VA slo = std::max<VA>(sva, start_va);
      VA shi = std::min<VA>(sva + ptr_bytes_, end_va);
      if (slo < shi) skips.emplace_back(slo, shi);
    }
    std::sort(skips.begin(), skips.end());
  }

  auto emit_span = [&](VA slo, VA shi) {
    if (slo >= shi) return;
    auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), ai, ir.getInt64(slo - arena_base));
    ir.CreateCall(clob_fn, {gep, ir.getInt64(shi - slo)});
  };

  VA cur = start_va;
  for (const auto& [slo, shi] : skips) {
    if (slo > cur) emit_span(cur, slo);
    if (shi > cur) cur = shi;
  }
  if (cur < end_va) emit_span(cur, end_va);
}

// An external call can write through any pointer argument. Mark the reachable data as
// symbolic and emit opaque clobber stores into promoted arena allocas so neither concolic
// stepping nor LLVM SROA/GVN fold stale pre-call values. Without an object size, use a
// bounded window inside the containing arena/section.
void ExplorerSession::clobber_pointer_memory(ConcolicState& st, const std::vector<VA>& args, llvm::IRBuilder<>& ir,
                                             const std::vector<VA>* synced_slots) {
  const uint64_t rsp = read_reg_u64(st, sp_reg_name_).value_or(0);
  for (VA p : args) {
    if (p == 0 || p == opts_.sentinel_va) continue;
    uint64_t lo = p;
    uint64_t hi = p;
    int aidx = find_arena_index(p, 1);
    if (aidx >= 0) {
      uint64_t win = (aidx == stack_alloca_idx_)
                         ? std::max<uint64_t>(0x100ULL, opts_.call_boundary.stack_out_param_sync_bytes)
                         : 0x100ULL;
      uint64_t arena_hi = arenas_[aidx].base_va + arenas_[aidx].size;
      if (aidx == stack_alloca_idx_ && opts_.fresh_stack) {
        arena_hi = std::min<uint64_t>(arena_hi, opts_.stack_top);
      }
      lo = std::max<uint64_t>(p, arenas_[aidx].base_va);
      hi = std::min<uint64_t>(p + win, arena_hi);
    } else {
      const SectionInfo* sec = image_.section_at(p);
      if (!sec || image_.is_readonly(p)) continue;
      lo = p;
      hi = std::min<uint64_t>(p + 0x400ULL, sec->va + sec->virtual_size);
    }
    if (rsp && lo < rsp && rsp < hi) hi = rsp;
    if (lo >= hi) continue;
    erase_overlapping_twoval(st.mem_twoval, lo, static_cast<uint32_t>(std::min<uint64_t>(hi - lo, 0xFFFFFFFFULL)));
    erase_overlapping_range(st.mem_iat_slot, lo, static_cast<uint32_t>(std::min<uint64_t>(hi - lo, 0xFFFFFFFFULL)));
    for (uint64_t b = lo; b < hi; ++b) {
      st.mem_ov.set(b, SymMemOverlay::kDirtySym);
    }
    if (aidx >= 0) {
      emit_arena_clobber_stores(aidx, lo, hi, ir, (aidx == stack_alloca_idx_) ? synced_slots : nullptr);
    }
  }
}

std::vector<VA> ExplorerSession::collect_stack_sync_slots(const ConcolicState& st, const std::vector<VA>& ptr_args,
                                                          VA rsp_at_call) const {
  std::vector<VA> slots;
  if (!opts_.fresh_stack || stack_alloca_idx_ < 0 || opts_.call_boundary.stack_out_param_sync_bytes == 0) {
    return slots;
  }
  if (rsp_at_call == 0) return slots;
  for (VA base_va : ptr_args) {
    if (base_va < opts_.stack_base || base_va < rsp_at_call || base_va >= opts_.stack_top) {
      continue;
    }
    for (uint64_t off = 0; off < opts_.call_boundary.stack_out_param_sync_bytes; off += ptr_bytes_) {
      VA slot_va = base_va + off;
      if (slot_va + ptr_bytes_ > opts_.stack_top) break;
      llvm::APInt cur_v;
      if (read_concrete_mem(slot_va, ptr_bytes_, st, cur_v)) {
        uint64_t cv = cur_v.getZExtValue();
        bool looks_like_code_or_ctx = (cv == opts_.sentinel_va) || (cv >= image_lo_ && cv < image_hi_) ||
                                      (find_arena_index(cv, 1) >= 0 && find_arena_index(cv, 1) != stack_alloca_idx_);
        if (looks_like_code_or_ctx) break;
      }
      if (std::find(slots.begin(), slots.end(), slot_va) == slots.end()) {
        slots.push_back(slot_va);
      }
    }
  }
  return slots;
}

void ExplorerSession::flush_stack_sync_slots(const ConcolicState& st, const std::vector<VA>& slots,
                                             llvm::IRBuilder<>& ir) {
  if (slots.empty() || stack_alloca_idx_ < 0) return;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto* fn_ty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty, iptr_ty}, false);
  auto wr_fn = mod_->getOrInsertFunction("__karyo_ext_stack_write", fn_ty);

  for (VA sva : slots) {
    if (!st.mem_ov.has_dirty_in_range(sva, ptr_bytes_)) continue;
    uint64_t rel = sva - arenas_[stack_alloca_idx_].base_va;
    auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[stack_alloca_idx_], ir.getInt64(rel));
    auto* cur_v = ir.CreateLoad(iptr_ty, gep);
    ir.CreateCall(wr_fn, {llvm::ConstantInt::get(iptr_ty, sva), cur_v});
  }
}

void ExplorerSession::reload_stack_sync_slots(ConcolicState& st, const std::vector<VA>& slots, llvm::IRBuilder<>& ir) {
  if (slots.empty() || stack_alloca_idx_ < 0) return;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto* fn_ty = llvm::FunctionType::get(iptr_ty, {iptr_ty}, false);
  auto rd_fn = mod_->getOrInsertFunction("__karyo_ext_stack_read", fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(rd_fn.getCallee())) {
    fdecl->setOnlyReadsMemory();
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }

  for (VA sva : slots) {
    for (uint32_t b = 0; b < ptr_bytes_; ++b) {
      st.mem_ov.set(sva + b, SymMemOverlay::kCleanSym);
    }
    auto* opaque = ir.CreateCall(rd_fn, {llvm::ConstantInt::get(iptr_ty, sva)});
    uint64_t rel = sva - arenas_[stack_alloca_idx_].base_va;
    auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[stack_alloca_idx_], ir.getInt64(rel));
    ir.CreateStore(opaque, gep);
  }
}

bool ExplorerSession::is_security_check_cookie(VA target) const {
  const auto cookie_opt = image_.security_cookie_va();
  if (!cookie_opt || *cookie_opt == 0 || !overlay_.is_mapped(target, 8)) return false;
  const VA cookie_va = *cookie_opt;
  uint8_t b[9] = {};
  for (size_t i = 0; i < 9; ++i) {
    auto byte = overlay_.read_byte(target + i);
    if (!byte) {
      if (i < 8) return false;
      break;
    }
    b[i] = *byte;
  }
  if (arch_ == Arch::X86_64) {
    if (b[0] != 0x48 || (b[1] != 0x3B && b[1] != 0x39) || b[2] != 0x0D) return false;
    int32_t disp = 0;
    std::memcpy(&disp, b + 3, 4);
    if (static_cast<VA>(static_cast<int64_t>(target + 7) + static_cast<int64_t>(disp)) != cookie_va) return false;
    return b[7] == 0x75 || (b[7] == 0x0F && b[8] == 0x85);
  }
  if ((b[0] != 0x3B && b[0] != 0x39) || b[1] != 0x0D) return false;
  uint32_t addr = 0;
  std::memcpy(&addr, b + 2, 4);
  if (static_cast<VA>(addr) != cookie_va) return false;
  return b[6] == 0x75 || (b[6] == 0x0F && b[7] == 0x85);
}

const IATImportBinding* ExplorerSession::resolve_iat_load_target(const llvm::Value* v) const {
  if (!v || (iat_imports_.empty() && synth_imports_.empty())) return nullptr;
  auto unwrap_trivial = [](const llvm::Value* cur) -> const llvm::Value* {
    for (int depth = 0; depth < 16 && cur; ++depth) {
      if (auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
        switch (ci->getOpcode()) {
          case llvm::Instruction::BitCast:
          case llvm::Instruction::IntToPtr:
          case llvm::Instruction::PtrToInt:
          case llvm::Instruction::ZExt:
          case llvm::Instruction::SExt:
          case llvm::Instruction::Trunc:
            cur = ci->getOperand(0);
            continue;
          default:
            return cur;
        }
      }
      if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
        cur = fi->getOperand(0);
        continue;
      }
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
        switch (ce->getOpcode()) {
          case llvm::Instruction::BitCast:
          case llvm::Instruction::IntToPtr:
          case llvm::Instruction::PtrToInt:
          case llvm::Instruction::ZExt:
          case llvm::Instruction::SExt:
          case llvm::Instruction::Trunc:
            cur = ce->getOperand(0);
            continue;
          default:
            return cur;
        }
      }
      break;
    }
    return cur;
  };

  const llvm::Value* base = unwrap_trivial(v);
  if (!base) return nullptr;
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(base)) {
    if (ci->getBitWidth() <= 64) {
      if (auto it = synth_imports_.find(ci->getZExtValue()); it != synth_imports_.end()) {
        return &it->second;
      }
    }
    return nullptr;
  }
  auto* ld = llvm::dyn_cast<llvm::LoadInst>(base);
  if (!ld || ld->getPointerAddressSpace() != kTargetAS) return nullptr;
  const llvm::Value* ptr = ld->getPointerOperand();
  for (int depth = 0; depth < 8 && ptr; ++depth) {
    if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(ptr)) {
      ptr = bc->getOperand(0);
    } else if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(ptr)) {
      ptr = fi->getOperand(0);
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr);
               ce && ce->getOpcode() == llvm::Instruction::BitCast) {
      ptr = ce->getOperand(0);
    } else {
      break;
    }
  }
  std::optional<VA> slot_va;
  if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
      slot_va = ci->getZExtValue();
    }
  } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0)); ci && ci->getBitWidth() <= 64) {
      slot_va = ci->getZExtValue();
    }
  }
  if (!slot_va) return nullptr;
  if (auto it = iat_imports_.find(*slot_va); it != iat_imports_.end()) {
    return &it->second;
  }
  return nullptr;
}

void ExplorerSession::populate_iat_call_effect(const IATImportBinding& binding, CallEffect& out_eff) const {
  out_eff.symbol_name = "__karyo_iat_" + binding.name;
  out_eff.arity = -1;
  out_eff.stdcall_pop_bytes = binding.stdcall_bytes;
  if (auto sig = lookup_win32_api(binding.name)) {
    out_eff.arity = static_cast<int>(sig->num_args);
    if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0) {
      out_eff.stdcall_pop_bytes = sig->x86_stdcall_pop_bytes();
    }
    if (sig->is_noreturn) {
      out_eff.is_noreturn = true;
    }
  }
  if (opts_.call_boundary.noreturn_vas.contains(binding.synth_va) ||
      opts_.call_boundary.noreturn_vas.contains(binding.iat_va)) {
    out_eff.is_noreturn = true;
  }
}

bool ExplorerSession::is_auto_inline_leaf(VA target) {
  uint32_t max_n = opts_.call_boundary.auto_inline_max_insns;
  if (max_n == 0 || !overlay_.is_mapped(target, 1)) return false;
  if (auto it = leaf_inline_cache_.find(target); it != leaf_inline_cache_.end()) {
    return it->second;
  }
  bool ok = false;
  VA cur = target;
  for (uint32_t i = 0; i < max_n; ++i) {
    auto ins = disasm_.decode_one(overlay_, cur);
    if (!ins || ins->length == 0) break;
    if (ins->is_ret) {
      ok = true;
      break;
    }
    if (ins->is_call || ins->is_branch || ins->is_indirect || ins->mnemonic == "syscall" ||
        ins->mnemonic == "sysenter" || ins->mnemonic == "int" || ins->mnemonic == "int3" || ins->mnemonic == "ud2") {
      break;
    }
    cur += ins->length;
  }
  leaf_inline_cache_.emplace(target, ok);
  return ok;
}

ExplorerSession::TargetKind ExplorerSession::classify_target(const ConcolicState& st, bool has_target, VA target,
                                                             bool is_call_or_jmp_out, CallEffect& out_eff, VA site_pc) {
  out_eff = CallEffect{};
  out_eff.arity = (arch_ == Arch::X86_64) ? 4 : 2;

  if (!has_target) return TargetKind::IndirectCall;
  if (target == opts_.sentinel_va) return TargetKind::SentinelExit;
  if (opts_.call_boundary.noop_vas.contains(target)) return TargetKind::NoopHelper;
  VA entry_lo = opts_.call_boundary.entry_va ? opts_.call_boundary.entry_va : opts_.entry_va;

  auto fill_fallback_symbol = [&](CallEffect& eff) {
    if (!eff.symbol_name.empty()) return;
    if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
      eff.symbol_name = "__karyo_iat_" + iit->second.name;
      return;
    }
    std::ostringstream ss;
    ss << "__karyo_va_" << std::hex << target;
    eff.symbol_name = ss.str();
  };

  StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                     opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                     opts_.symbolic_store_invalidates_writable, site_pc);
  if (site_pc != 0) {
    if (auto sit = opts_.call_boundary.site_effects.find(site_pc); sit != opts_.call_boundary.site_effects.end()) {
      out_eff = sit->second;
      fill_fallback_symbol(out_eff);
      if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0 && out_eff.calling_conv == X86CallingConv::Auto) {
        out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      }
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      auto_bound_syms_[out_eff.symbol_name] = target;
      return TargetKind::ExternalCall;
    }
  }
  if (auto cit = opts_.call_boundary.custom_symbols.find(target); cit != opts_.call_boundary.custom_symbols.end()) {
    out_eff.symbol_name = cit->second.first;
    out_eff.arity = cit->second.second;
    if (arch_ == Arch::X86) {
      if (auto pit = opts_.call_boundary.custom_stdcall_pops.find(target);
          pit != opts_.call_boundary.custom_stdcall_pops.end()) {
        out_eff.stdcall_pop_bytes = pit->second;
      } else {
        out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      }
    }
    if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
    if (!out_eff.symbol_name.empty()) auto_bound_syms_[out_eff.symbol_name] = target;
    return TargetKind::ExternalCall;
  }

  if (opts_.auto_noop_security_cookie && target != entry_lo && !opts_.call_boundary.noreturn_vas.contains(target) &&
      is_security_check_cookie(target)) {
    return TargetKind::NoopHelper;
  }

  if (opts_.call_boundary.custom_call_effect_fn) {
    if (auto ce = opts_.call_boundary.custom_call_effect_fn(view, target)) {
      out_eff = std::move(*ce);
      fill_fallback_symbol(out_eff);
      if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0) {
        out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      }
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      auto_bound_syms_[out_eff.symbol_name] = target;
      return TargetKind::ExternalCall;
    }
  }
  if (opts_.call_boundary.custom_call_fn) {
    if (auto custom = opts_.call_boundary.custom_call_fn(view, target)) {
      out_eff.symbol_name = custom->first;
      out_eff.arity = custom->second;
      fill_fallback_symbol(out_eff);
      if (arch_ == Arch::X86) out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      auto_bound_syms_[out_eff.symbol_name] = target;
      return TargetKind::ExternalCall;
    }
  }

  if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
    populate_iat_call_effect(iit->second, out_eff);
    return TargetKind::ExternalCall;
  }

  if (opts_.call_boundary.noreturn_vas.contains(target)) {
    std::ostringstream ss;
    ss << "__karyo_va_" << std::hex << target;
    out_eff.symbol_name = ss.str();
    out_eff.arity = -1;
    out_eff.is_noreturn = true;
    return TargetKind::ExternalCall;
  }

  // Self-recursion (`target == entry_va` after initial entry)
  VA entry_hi = opts_.call_boundary.entry_end_va;
  bool in_entry_body = (entry_hi > entry_lo) ? (target > entry_lo && target < entry_hi)
                                             : (target > entry_lo && target < entry_lo + 0x400);
  if (is_call_or_jmp_out && target == entry_lo) {
    std::ostringstream ss;
    ss << "__karyo_va_" << std::hex << target;
    out_eff.symbol_name = ss.str();
    out_eff.arity = static_cast<int>(opts_.num_args);
    return TargetKind::ExternalCall;
  }

  auto apply_func_summary = [&](VA tgt, CallEffect& eff) {
    if (!overlay_.is_mapped(tgt, 1)) {
      eff.clobber_writable_image = true;
      return;
    }
    auto it = summary_cache_.find(tgt);
    if (it == summary_cache_.end()) {
      it = summary_cache_.emplace(tgt, summarize_function(disasm_, overlay_, tgt)).first;
    }
    const FunctionSummary& fs = it->second;
    if (!fs.analyzed) {
      eff.clobber_writable_image = true;
      return;
    }
    if (fs.is_noreturn) eff.is_noreturn = true;
    if (fs.writes_global_memory) eff.clobber_writable_image = true;
    if (arch_ == Arch::X86 && eff.stdcall_pop_bytes == 0 && fs.stdcall_pop_bytes > 0) {
      eff.stdcall_pop_bytes = fs.stdcall_pop_bytes;
    }
  };

  auto min_matching_span = [](VA va, const std::vector<std::pair<VA, VA>>& ranges) -> std::optional<uint64_t> {
    std::optional<uint64_t> best;
    for (const auto& [lo, hi] : ranges) {
      if (va >= lo && va < hi) {
        uint64_t span = hi - lo;
        if (!best || span < *best) best = span;
      }
    }
    return best;
  };

  auto ext_span = min_matching_span(target, opts_.call_boundary.external_ranges);
  auto int_span = min_matching_span(target, opts_.call_boundary.internal_ranges);

  // Most-specific matching range wins: a narrower explicit `internal_ranges` helper overrides
  // a broader `external_ranges` (e.g. whole `.text`), while a narrower `external_ranges` hole
  // overrides a broader `internal_ranges` (ties favor `external_ranges`).
  bool explicit_internal = in_entry_body || (int_span && (!ext_span || *int_span < *ext_span));
  bool explicit_external = !in_entry_body && ext_span && (!int_span || *ext_span <= *int_span);

  if (explicit_internal && overlay_.is_mapped(target, 1)) {
    return TargetKind::InternalCode;
  }
  if (explicit_external) {
    std::ostringstream ss;
    ss << "__karyo_va_" << std::hex << target;
    out_eff.symbol_name = ss.str();
    out_eff.arity = -1;
    apply_func_summary(target, out_eff);
    return TargetKind::ExternalCall;
  }

  if (in_va_ranges(target, exec_ranges_) && overlay_.is_mapped(target, 1)) {
    if (!opts_.call_boundary.internal_ranges.empty()) {
      if (opts_.call_boundary.auto_inline_max_insns > 0 && is_auto_inline_leaf(target)) {
        return TargetKind::InternalCode;
      }
      std::ostringstream ss;
      ss << "__karyo_va_" << std::hex << target;
      out_eff.symbol_name = ss.str();
      out_eff.arity = -1;
      apply_func_summary(target, out_eff);
      return TargetKind::ExternalCall;
    }
    return TargetKind::InternalCode;
  }
  return TargetKind::IndirectCall;
}

void ExplorerSession::pop_and_continue_after_call(ExecStep& s, const NodeKey& nk, llvm::Value* call_res,
                                                  uint32_t extra_pop, llvm::IRBuilder<>& ir, bool is_call) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto sp_opt = read_reg_u64(s.st, sp_reg_name_);
  llvm::APInt ret_ap;
  if (sp_opt && read_concrete_mem(*sp_opt, ptr_bytes_, s.st, ret_ap)) {
    VA ret_addr = ret_ap.getZExtValue();
    uint64_t new_sp = *sp_opt + ptr_bytes_ + extra_pop;
    auto [sp_off, sp_sz] = reg_by_name_.at(sp_reg_name_);
    store_le_apint(s.st.regs.data() + sp_off, llvm::APInt(sp_sz * 8, new_sp), sp_sz);
    s.st.reg_known.mark(sp_off, sp_sz, true);
    invalidate_reg_cache(s, sp_off, sp_sz);
    ir.CreateStore(llvm::ConstantInt::get(iptr_ty, new_sp),
                   ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(sp_off)));
    if (ret_addr == opts_.sentinel_va) {
      ++rep_.vm_exits;
      ir.CreateRet(call_res);
    } else {
      enqueue_target(nk, ret_addr, s.st, ir);
    }
  } else if (is_call && s.cur_insn_next_va != 0) {
    // Syntactic `call` whose `[SP]` return address was lost due to symbolic/widened SP:
    // advance SP by `ptr_bytes_ + extra_pop` and resume at the fallthrough VA instead of truncating with `ret`.
    auto [sp_off, sp_sz] = reg_by_name_.at(sp_reg_name_);
    llvm::Value* sp_val = load_reg_arg(s, sp_reg_name_.c_str(), ir);
    llvm::Value* new_sp_ir = ir.CreateAdd(sp_val, llvm::ConstantInt::get(iptr_ty, ptr_bytes_ + extra_pop));
    if (sp_opt) {
      uint64_t new_sp = *sp_opt + ptr_bytes_ + extra_pop;
      store_le_apint(s.st.regs.data() + sp_off, llvm::APInt(sp_sz * 8, new_sp), sp_sz);
      s.st.reg_known.mark(sp_off, sp_sz, true);
    } else {
      s.st.reg_known.mark(sp_off, sp_sz, false);
    }
    invalidate_reg_cache(s, sp_off, sp_sz);
    ir.CreateStore(new_sp_ir, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(sp_off)));
    enqueue_target(nk, s.cur_insn_next_va, s.st, ir);
  } else {
    ++rep_.vm_exits;
    ir.CreateRet(call_res);
  }
}

int ExplorerSession::infer_stack_arity(const ConcolicState& st, VA sp_at_call, int min_arity) const {
  if (arch_ == Arch::X86_64) {
    int arity = std::max(4, min_arity);
    if (sp_at_call == 0) return arity;
    for (int a = arity; a < 12; ++a) {
      VA slot_va = sp_at_call + 0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL;
      if (opts_.fresh_stack && slot_va + 8ULL > opts_.stack_top) break;
      if (!st.mem_ov.has_dirty_in_range(slot_va, 8)) break;
      arity = a + 1;
    }
    return arity;
  }
  int arity = std::max(0, min_arity);
  if (sp_at_call == 0) return arity;
  for (int a = arity; a < 12; ++a) {
    VA slot_va = sp_at_call + 0x04ULL + static_cast<uint64_t>(a) * 4ULL;
    if (opts_.fresh_stack && slot_va + 4ULL > opts_.stack_top) break;
    if (!st.mem_ov.has_dirty_in_range(slot_va, 4)) break;
    arity = a + 1;
  }
  return arity;
}

void ExplorerSession::emit_external_call(ExecStep& s, const CallEffect& eff, const NodeKey& nk, llvm::IRBuilder<>& ir,
                                         bool is_call) {
  ++rep_.external_calls;
  const std::string& sym_name = eff.symbol_name;
  int arity = eff.arity;
  uint32_t stdcall_pop = eff.stdcall_pop_bytes;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  const bool ret_i64_pair = (arch_ == Arch::X86 && eff.ret_bits == 64);
  llvm::Type* ret_ty =
      ret_i64_pair ? static_cast<llvm::Type*>(llvm::Type::getInt64Ty(*ctx_)) : static_cast<llvm::Type*>(iptr_ty);
  VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);

  // Determine x86 register argument count & LLVM calling convention.
  int x86_reg_arg_count = 0;
  llvm::CallingConv::ID x86_cc = llvm::CallingConv::C;
  if (arch_ == Arch::X86) {
    switch (eff.calling_conv) {
      case X86CallingConv::Cdecl:
        x86_cc = llvm::CallingConv::C;
        stdcall_pop = 0;
        break;
      case X86CallingConv::StdCall:
        x86_cc = llvm::CallingConv::X86_StdCall;
        break;
      case X86CallingConv::ThisCall:
        x86_cc = llvm::CallingConv::X86_ThisCall;
        x86_reg_arg_count = 1;
        break;
      case X86CallingConv::FastCall:
        x86_cc = llvm::CallingConv::X86_FastCall;
        x86_reg_arg_count = 2;
        break;
      case X86CallingConv::Auto:
      default:
        break;
    }
  }

  llvm::Function* existing = mod_->getFunction(sym_name);
  if (existing) {
    arity = static_cast<int>(existing->arg_size());
    ret_ty = existing->getReturnType();
    if (arch_ == Arch::X86) {
      llvm::CallingConv::ID exist_cc = existing->getCallingConv();
      if (eff.calling_conv == X86CallingConv::Auto || !existing->use_empty()) {
        x86_cc = exist_cc;
        x86_reg_arg_count = 0;
        if (x86_cc == llvm::CallingConv::X86_ThisCall) x86_reg_arg_count = 1;
        if (x86_cc == llvm::CallingConv::X86_FastCall) x86_reg_arg_count = 2;
      }
    }
  } else if (arity < 0) {
    if (arch_ == Arch::X86 && stdcall_pop > 0 && (stdcall_pop % 4u) == 0 && stdcall_pop <= 48u) {
      arity = static_cast<int>(stdcall_pop / 4u) + x86_reg_arg_count;
    } else {
      arity = infer_stack_arity(s.st, sp_at_call, arch_ == Arch::X86_64 ? 4 : 0) + x86_reg_arg_count;
    }
  } else if (arity > 12) {
    arity = 4;
  }

  if (arch_ == Arch::X86 && !existing && eff.calling_conv == X86CallingConv::Auto && stdcall_pop > 0 &&
      (stdcall_pop % 4u) == 0 && stdcall_pop <= 48u) {
    int expected_stack_args = static_cast<int>(stdcall_pop / 4u);
    if (std::max(0, arity - x86_reg_arg_count) != expected_stack_args) {
      arity = expected_stack_args + x86_reg_arg_count;
    }
  }

  const int x86_stack_args = (arch_ == Arch::X86) ? std::max(0, arity - x86_reg_arg_count) : 0;
  if (arch_ == Arch::X86) {
    if (x86_cc == llvm::CallingConv::X86_StdCall || x86_cc == llvm::CallingConv::X86_ThisCall ||
        x86_cc == llvm::CallingConv::X86_FastCall) {
      if (stdcall_pop == 0 && x86_stack_args > 0 && (eff.arity >= 0 || existing)) {
        stdcall_pop = static_cast<uint32_t>(x86_stack_args) * 4u;
      }
    } else if (eff.calling_conv == X86CallingConv::Auto) {
      if (stdcall_pop > 0 && static_cast<uint32_t>(x86_stack_args) * 4u == stdcall_pop) {
        x86_cc = llvm::CallingConv::X86_StdCall;
      }
    }
    if (existing && !existing->use_empty() && x86_cc == llvm::CallingConv::C) {
      stdcall_pop = 0;
    }
  }

  std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
  auto* ext_ty = llvm::FunctionType::get(ret_ty, arg_tys, false);
  auto ext_fn = mod_->getOrInsertFunction(sym_name, ext_ty);
  if (arch_ == Arch::X86 && x86_cc != llvm::CallingConv::C) {
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
        fdecl && (!existing || existing->use_empty())) {
      fdecl->setCallingConv(x86_cc);
    }
  }

  std::vector<llvm::Value*> call_args;
  std::vector<VA> ptr_args;
  std::vector<VA> stack_ptr_args;

  static const char* kWin64Regs[4] = {"RCX", "RDX", "R8", "R9"};
  static const char* kX86RegArgs[2] = {"ECX", "EDX"};
  for (int a = 0; a < arity; ++a) {
    if (arch_ == Arch::X86_64 && a < 4) {
      llvm::Value* av = load_reg_arg(s, kWin64Regs[a], ir);
      call_args.push_back(av);
      if (auto cv = read_reg_u64(s.st, kWin64Regs[a])) {
        ptr_args.push_back(*cv);
        if (is_local_stack_va(*cv)) s.st.stack_addr_escaped = true;
        if (*cv >= opts_.stack_base && *cv >= sp_at_call && *cv < opts_.stack_top) {
          stack_ptr_args.push_back(*cv);
        }
      } else if (opts_.fresh_stack && may_alias_local_stack(av, s)) {
        s.st.stack_addr_escaped = true;
      }
    } else if (arch_ == Arch::X86 && a < x86_reg_arg_count) {
      llvm::Value* av = load_reg_arg(s, kX86RegArgs[a], ir);
      call_args.push_back(av);
      if (auto cv = read_reg_u64(s.st, kX86RegArgs[a])) {
        ptr_args.push_back(*cv);
        if (is_local_stack_va(*cv)) s.st.stack_addr_escaped = true;
        if (*cv >= opts_.stack_base && *cv >= sp_at_call && *cv < opts_.stack_top) {
          stack_ptr_args.push_back(*cv);
        }
      } else if (opts_.fresh_stack && may_alias_local_stack(av, s)) {
        s.st.stack_addr_escaped = true;
      }
    } else {
      uint64_t slot_off = (arch_ == Arch::X86_64) ? (0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL)
                                                  : (0x04ULL + static_cast<uint64_t>(a - x86_reg_arg_count) * 4ULL);
      llvm::Value* av = load_stack_arg(s, sp_at_call, slot_off, ptr_args, &stack_ptr_args, ir);
      call_args.push_back(av);
      if (opts_.fresh_stack && !s.st.stack_addr_escaped && may_alias_local_stack(av, s)) {
        s.st.stack_addr_escaped = true;
      }
    }
  }
  for (VA p : ptr_args) {
    if (is_local_stack_va(p)) s.st.stack_addr_escaped = true;
  }

  auto sync_slots = collect_stack_sync_slots(s.st, stack_ptr_args, sp_at_call);
  flush_stack_sync_slots(s.st, sync_slots, ir);

  llvm::CallInst* res = ir.CreateCall(ext_fn, call_args);
  if (arch_ == Arch::X86 && x86_cc != llvm::CallingConv::C) {
    res->setCallingConv(x86_cc);
  } else if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
             fdecl && fdecl->getCallingConv() != llvm::CallingConv::C) {
    res->setCallingConv(fdecl->getCallingConv());
  }
  if (eff.is_noreturn) {
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
      fdecl->setDoesNotReturn();
    }
    res->setDoesNotReturn();
    ir.CreateUnreachable();
    return;
  }

  clobber_pointer_memory(s.st, ptr_args, ir, &sync_slots);
  s.mem_ssa_cache.clear();
  apply_call_effect_clobbers(s, eff, ir);
  clobber_volatile_regs(s, eff.preserved_regs, ir);

  llvm::Value* ret_lo = record_call_return_regs(s, res, ir);

  reload_stack_sync_slots(s.st, sync_slots, ir);
  s.st.branch_tag = 0;
  pop_and_continue_after_call(s, nk, ret_lo, stdcall_pop, ir, is_call);
}

void ExplorerSession::apply_call_effect_clobbers(ExecStep& s, const CallEffect& ce, llvm::IRBuilder<>& ir) {
  if (ce.clobber_writable_image) {
    invalidate_writable_image(s.st);
  }
  for (const auto& [cva, csz] : ce.clobber_ranges) {
    if (csz == 0) continue;
    erase_overlapping_twoval(s.st.mem_twoval, cva, static_cast<uint32_t>(std::min<uint64_t>(csz, 0xFFFFFFFFULL)));
    erase_overlapping_range(s.st.mem_iat_slot, cva, static_cast<uint32_t>(std::min<uint64_t>(csz, 0xFFFFFFFFULL)));
    for (uint64_t b = 0; b < csz; ++b) {
      s.st.mem_ov.set(cva + b, SymMemOverlay::kDirtySym);
    }
    for (size_t i = 0; i < arenas_.size(); ++i) {
      VA abase = arenas_[i].base_va;
      VA aend = abase + arenas_[i].size;
      VA olo = std::max<VA>(cva, abase);
      VA ohi = std::min<VA>(cva + csz, aend);
      if (olo < ohi) {
        emit_arena_clobber_stores(static_cast<int>(i), olo, ohi, ir);
      }
    }
  }
}

llvm::Value* ExplorerSession::record_call_return_regs(ExecStep& s, llvm::Value* res, llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto clear_ret_state = [&](const char* rname) {
    auto rit = reg_by_name_.find(rname);
    if (rit == reg_by_name_.end()) return;
    auto [off, sz] = rit->second;
    erase_overlapping_twoval(s.st.reg_twoval, off, sz);
    erase_overlapping_range(s.st.reg_iat_slot, off, sz);
    s.st.reg_known.mark(off, sz, false);
    if (opts_.fresh_stack) s.st.reg_stack_taint.mark(off, sz, false);
  };

  auto [ret_off, ret_sz] = reg_by_name_.at(ret_reg_name_);
  llvm::Value* ret_lo = res;
  if (arch_ == Arch::X86 && res->getType()->isIntegerTy(64)) {
    ret_lo = ir.CreateTrunc(res, iptr_ty);
    llvm::Value* ret_hi = ir.CreateTrunc(ir.CreateLShr(res, ir.getInt64(32)), iptr_ty);
    auto [edx_off, edx_sz] = reg_by_name_.at("EDX");
    clear_ret_state("EDX");
    ir.CreateStore(ret_hi, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(edx_off)));
    s.reg_ssa_cache[edx_off] = {edx_sz, ret_hi};
  }
  clear_ret_state(ret_reg_name_.c_str());
  ir.CreateStore(ret_lo, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(ret_off)));
  s.reg_ssa_cache[ret_off] = {ret_sz, ret_lo};
  return ret_lo;
}

void ExplorerSession::emit_indirect_call(ExecStep& s, llvm::Value* target_val, int arity, const NodeKey& nk,
                                         llvm::IRBuilder<>& ir, bool is_tail_sentinel, const CallEffect* eff_override,
                                         bool is_call) {
  ConcolicState pre_call_st = s.st;
  ++rep_.external_calls;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  const bool ret_i64_pair = (arch_ == Arch::X86 && eff_override && eff_override->ret_bits == 64);
  llvm::Type* ret_ty =
      ret_i64_pair ? static_cast<llvm::Type*>(llvm::Type::getInt64Ty(*ctx_)) : static_cast<llvm::Type*>(iptr_ty);
  VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);

  int x86_reg_arg_count = 0;
  llvm::CallingConv::ID x86_cc = llvm::CallingConv::C;
  uint32_t extra_pop = eff_override ? eff_override->stdcall_pop_bytes : 0;
  if (arch_ == Arch::X86 && eff_override) {
    switch (eff_override->calling_conv) {
      case X86CallingConv::Cdecl:
        x86_cc = llvm::CallingConv::C;
        extra_pop = 0;
        break;
      case X86CallingConv::StdCall:
        x86_cc = llvm::CallingConv::X86_StdCall;
        break;
      case X86CallingConv::ThisCall:
        x86_cc = llvm::CallingConv::X86_ThisCall;
        x86_reg_arg_count = 1;
        break;
      case X86CallingConv::FastCall:
        x86_cc = llvm::CallingConv::X86_FastCall;
        x86_reg_arg_count = 2;
        break;
      case X86CallingConv::Auto:
      default:
        break;
    }
  }
  if (eff_override && eff_override->arity >= 0) {
    arity = eff_override->arity;
  } else if (arity < 0 && arch_ == Arch::X86) {
    if (extra_pop > 0 && (extra_pop % 4u) == 0 && extra_pop <= 48u) {
      arity = static_cast<int>(extra_pop / 4u) + x86_reg_arg_count;
    } else {
      arity = infer_stack_arity(s.st, sp_at_call, 0) + x86_reg_arg_count;
    }
  } else if (arch_ == Arch::X86_64) {
    arity = infer_stack_arity(s.st, sp_at_call, arity);
  } else {
    arity = std::max(0, arity);
  }
  const int x86_stack_args = (arch_ == Arch::X86) ? std::max(0, arity - x86_reg_arg_count) : 0;
  if (arch_ == Arch::X86 && eff_override) {
    if (eff_override->calling_conv == X86CallingConv::StdCall ||
        eff_override->calling_conv == X86CallingConv::ThisCall ||
        eff_override->calling_conv == X86CallingConv::FastCall) {
      if (extra_pop == 0 && x86_stack_args > 0 && eff_override->arity >= 0) {
        extra_pop = static_cast<uint32_t>(x86_stack_args) * 4u;
      }
    } else if (eff_override->calling_conv == X86CallingConv::Auto) {
      if (extra_pop > 0 && static_cast<uint32_t>(x86_stack_args) * 4u == extra_pop) {
        x86_cc = llvm::CallingConv::X86_StdCall;
      }
    }
  }

  std::vector<llvm::Value*> args;
  std::vector<VA> ptr_args;
  std::vector<VA> stack_ptr_args;
  static const char* kWin64Regs[4] = {"RCX", "RDX", "R8", "R9"};
  static const char* kX86RegArgs[2] = {"ECX", "EDX"};
  for (int a = 0; a < arity; ++a) {
    if (arch_ == Arch::X86_64 && a < 4) {
      llvm::Value* av = load_reg_arg(s, kWin64Regs[a], ir);
      args.push_back(av);
      if (auto cv = read_reg_u64(s.st, kWin64Regs[a])) {
        ptr_args.push_back(*cv);
        if (is_local_stack_va(*cv)) s.st.stack_addr_escaped = true;
        if (*cv >= opts_.stack_base && *cv >= sp_at_call && *cv < opts_.stack_top) stack_ptr_args.push_back(*cv);
      } else if (opts_.fresh_stack && may_alias_local_stack(av, s)) {
        s.st.stack_addr_escaped = true;
      }
    } else if (arch_ == Arch::X86 && a < x86_reg_arg_count) {
      llvm::Value* av = load_reg_arg(s, kX86RegArgs[a], ir);
      args.push_back(av);
      if (auto cv = read_reg_u64(s.st, kX86RegArgs[a])) {
        ptr_args.push_back(*cv);
        if (is_local_stack_va(*cv)) s.st.stack_addr_escaped = true;
        if (*cv >= opts_.stack_base && *cv >= sp_at_call && *cv < opts_.stack_top) stack_ptr_args.push_back(*cv);
      } else if (opts_.fresh_stack && may_alias_local_stack(av, s)) {
        s.st.stack_addr_escaped = true;
      }
    } else {
      uint64_t slot_off = (arch_ == Arch::X86_64) ? (0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL)
                                                  : (0x04ULL + static_cast<uint64_t>(a - x86_reg_arg_count) * 4ULL);
      llvm::Value* av = load_stack_arg(s, sp_at_call, slot_off, ptr_args, &stack_ptr_args, ir);
      args.push_back(av);
      if (opts_.fresh_stack && !s.st.stack_addr_escaped && may_alias_local_stack(av, s)) {
        s.st.stack_addr_escaped = true;
      }
    }
  }
  for (VA p : ptr_args) {
    if (is_local_stack_va(p)) s.st.stack_addr_escaped = true;
  }

  auto sync_slots = collect_stack_sync_slots(s.st, stack_ptr_args, sp_at_call);
  flush_stack_sync_slots(s.st, sync_slots, ir);

  std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
  auto* fty = llvm::FunctionType::get(ret_ty, arg_tys, false);
  llvm::Value* fn_ptr = ir.CreateIntToPtr(target_val, llvm::PointerType::get(*ctx_, 0));
  llvm::CallInst* res = ir.CreateCall(fty, fn_ptr, args);
  if (arch_ == Arch::X86 && x86_cc != llvm::CallingConv::C) {
    res->setCallingConv(x86_cc);
  }
  if (eff_override && eff_override->is_noreturn) {
    res->setDoesNotReturn();
    ir.CreateUnreachable();
    return;
  }
  if (is_tail_sentinel) {
    llvm::BasicBlock* jbb = ir.GetInsertBlock();
    std::string bname = jbb->getName().str();
    uint64_t sid = next_site_id_++;
    res->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
    site_id_to_bname_[sid] = bname;
    JumpIndirectSite tsite;
    tsite.site_id = sid;
    tsite.call = res;
    tsite.target_expr = target_val;
    tsite.bb = jbb;
    tsite.from_nk = nk;
    tsite.st = std::move(pre_call_st);
    tsite.is_tail_call = true;
    indirect_sites_[bname] = std::move(tsite);
  }

  clobber_pointer_memory(s.st, ptr_args, ir, &sync_slots);
  s.mem_ssa_cache.clear();
  if (eff_override) {
    apply_call_effect_clobbers(s, *eff_override, ir);
  }
  clobber_volatile_regs(s, eff_override ? eff_override->preserved_regs : std::vector<std::string>{}, ir);

  llvm::Value* ret_lo = record_call_return_regs(s, res, ir);

  reload_stack_sync_slots(s.st, sync_slots, ir);
  s.st.branch_tag = 0;
  pop_and_continue_after_call(s, nk, ret_lo, extra_pop, ir, is_call);
}

llvm::SwitchInst* ExplorerSession::create_open_indirect_switch_from_cases(
    llvm::BasicBlock* parent_bb, llvm::Value* target_val, bool is_call, const NodeKey& from_nk, const ConcolicState& st,
    const std::vector<std::pair<VA, llvm::BasicBlock*>>& cases, const std::string& target_kind,
    std::optional<std::pair<uint64_t, uint64_t>> two_vals, VA call_next_va) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  std::string base_name = parent_bb->getName().str();
  llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_name + ".fswdef", out_fn_);
  node_fork_bbs_[from_nk].push_back(def_bb);

  llvm::IRBuilder<> sb(parent_bb);
  llvm::SwitchInst* sw = sb.CreateSwitch(target_val, def_bb, cases.size());
  std::unordered_set<VA> seen_cases;
  for (const auto& [tgt_va, case_bb] : cases) {
    if (!seen_cases.insert(tgt_va).second) continue;
    sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
  }

  llvm::IRBuilder<> dfb(def_bb);
  uint64_t sid = next_site_id_++;
  auto* jty = llvm::FunctionType::get(dfb.getVoidTy(), {iptr_ty, iptr_ty, i64_ty}, false);
  auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
  auto* jcall = dfb.CreateCall(
      jfn, {target_val, llvm::ConstantInt::get(iptr_ty, from_nk.addr), llvm::ConstantInt::get(i64_ty, sid)});
  std::string def_bname = def_bb->getName().str();
  jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, def_bname)));

  JumpIndirectSite def_site;
  def_site.site_id = sid;
  def_site.call = jcall;
  def_site.target_expr = target_val;
  def_site.bb = def_bb;
  def_site.from_nk = from_nk;
  def_site.st = st;
  def_site.is_tail_call = false;
  def_site.is_call_xfer = is_call;
  def_site.call_next_va = is_call ? call_next_va : 0;
  def_site.target_kind = target_kind;
  def_site.two_vals = two_vals;
  def_site.parent_sw = sw;
  def_site.base_bb_name = base_name;
  def_site.forced_cases = std::move(seen_cases);
  site_id_to_bname_[sid] = def_bname;
  indirect_sites_[def_bname] = std::move(def_site);

  ExecStep ds;
  ds.dst_bb = def_bb;
  ds.st = st;
  dfb.CreateRet(load_reg_arg(ds, ret_reg_name_.c_str(), dfb));
  return sw;
}

void ExplorerSession::emit_open_indirect_switch(ExecStep& s, const SymVal& target_sv, bool is_call, const NodeKey& nk,
                                                const std::vector<VA>& targets, llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  llvm::BasicBlock* cur_bb = ir.GetInsertBlock();
  std::string base_name = cur_bb->getName().str();
  std::vector<std::pair<VA, llvm::BasicBlock*>> cases;
  std::unordered_set<VA> seen;
  for (VA tgt_va : targets) {
    if (!seen.insert(tgt_va).second) continue;
    llvm::BasicBlock* case_bb =
        llvm::BasicBlock::Create(*ctx_, base_name + ".fcase_" + std::to_string(tgt_va), out_fn_);
    node_fork_bbs_[nk].push_back(case_bb);
    llvm::IRBuilder<> cb(case_bb);
    SymVal case_sv;
    case_sv.cval = llvm::APInt(ptr_bits_, tgt_va);
    case_sv.ir = llvm::ConstantInt::get(iptr_ty, tgt_va);
    ExecStep cs = s;
    cs.dst_bb = case_bb;
    cs.st.branch_tag = 0;
    handle_control_transfer(cs, case_sv, is_call, nk, cb);
    cases.emplace_back(tgt_va, case_bb);
  }

  std::string target_kind = "symbolic";
  std::optional<std::pair<uint64_t, uint64_t>> two_vals;
  if (target_sv.twoval) {
    target_kind = "two_val";
    two_vals = std::make_pair(target_sv.twoval->v0, target_sv.twoval->v1);
  } else if (target_sv.partial_known_mask != 0) {
    target_kind = "partial";
  }
  create_open_indirect_switch_from_cases(cur_bb, target_sv.ir, is_call, nk, s.st, cases, target_kind, two_vals,
                                         s.cur_insn_next_va);
}

void ExplorerSession::handle_control_transfer(ExecStep& s, const SymVal& target_sv, bool is_call, const NodeKey& nk,
                                              llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  VA target = target_sv.cval ? target_sv.cval->getZExtValue() : 0;
  bool has_target = target_sv.cval.has_value();

  if (!has_target) {
    if (target_sv.iat_slot_va) {
      if (auto iit = iat_imports_.find(*target_sv.iat_slot_va); iit != iat_imports_.end()) {
        target = iit->second.synth_va;
        has_target = true;
      }
    }
    if (!has_target) {
      if (const IATImportBinding* iat = resolve_iat_load_target(target_sv.ir)) {
        target = iat->synth_va;
        has_target = true;
      }
    }
  }

  if (!has_target) {
    if (auto fit = opts_.call_boundary.force_succ.find(nk.addr);
        fit != opts_.call_boundary.force_succ.end() && !fit->second.empty()) {
      emit_open_indirect_switch(s, target_sv, is_call, nk, fit->second, ir);
      return;
    }
  }

  const VA site_pc = s.cur_insn_va ? s.cur_insn_va : nk.addr;
  CallEffect eff;
  TargetKind kind = classify_target(s.st, has_target, target, /*is_call_or_jmp_out=*/true, eff, site_pc);

  switch (kind) {
    case TargetKind::SentinelExit: {
      ++rep_.vm_exits;
      llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
      ir.CreateRet(rv);
      break;
    }
    case TargetKind::NoopHelper: {
      llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
      pop_and_continue_after_call(s, nk, rv, 0, ir, is_call);
      break;
    }
    case TargetKind::ExternalCall: {
      emit_external_call(s, eff, nk, ir, is_call);
      break;
    }
    case TargetKind::InternalCode: {
      if (is_call && s.cur_insn_next_va != 0 && s.st.call_stack.size() < 16) {
        if (auto sp_at_push = read_reg_u64(s.st, sp_reg_name_); sp_at_push && *sp_at_push != 0) {
          s.st.call_stack.push_back(CallFrame{s.cur_insn_next_va, *sp_at_push});
        }
      }
      enqueue_target(nk, target, s.st, ir);
      break;
    }
    case TargetKind::IndirectCall: {
      // If this node previously had indirect targets expanded (e.g. a loop back-edge or widened
      // ancestor causing re-emission of `nk`), keep those cases wired in an open SwitchInst
      // so the CFG stays intact while any newly-exposed targets remain open on default.
      if (!has_target) {
        if (auto eit = expanded_node_targets_.find(nk); eit != expanded_node_targets_.end() && !eit->second.empty()) {
          emit_open_indirect_switch(s, target_sv, is_call, nk, eit->second, ir);
          break;
        }
      }
      bool in_disp = in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges);
      if (is_call ||
          (opts_.speculative_indirect_tail_calls && !in_disp && read_reg_u64(s.st, sp_reg_name_).has_value())) {
        // Check per-site indirect call overrides (`site_effects` or `custom_call_effect_fn`/`custom_call_fn` with
        // target=0).
        std::optional<CallEffect> site_eff;
        if (is_call) {
          if (auto sit = opts_.call_boundary.site_effects.find(site_pc);
              sit != opts_.call_boundary.site_effects.end()) {
            site_eff = sit->second;
          } else if (auto sit2 = opts_.call_boundary.site_effects.find(nk.addr);
                     sit2 != opts_.call_boundary.site_effects.end()) {
            site_eff = sit2->second;
          } else if (opts_.call_boundary.custom_call_effect_fn || opts_.call_boundary.custom_call_fn) {
            StateViewImpl view(s.st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                               opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                               opts_.symbolic_store_invalidates_writable, site_pc);
            if (opts_.call_boundary.custom_call_effect_fn) {
              site_eff = opts_.call_boundary.custom_call_effect_fn(view, 0);
            } else if (opts_.call_boundary.custom_call_fn) {
              if (auto custom = opts_.call_boundary.custom_call_fn(view, 0)) {
                CallEffect ce;
                ce.symbol_name = custom->first;
                ce.arity = custom->second;
                if (arch_ == Arch::X86) ce.stdcall_pop_bytes = win32_stdcall_pop_bytes(ce.symbol_name);
                site_eff = std::move(ce);
              }
            }
          }
          if (site_eff && !site_eff->symbol_name.empty()) {
            if (arch_ == Arch::X86 && site_eff->stdcall_pop_bytes == 0 &&
                site_eff->calling_conv == X86CallingConv::Auto) {
              site_eff->stdcall_pop_bytes = win32_stdcall_pop_bytes(site_eff->symbol_name);
            }
            emit_external_call(s, *site_eff, nk, ir, /*is_call=*/true);
            break;
          }
        }
        // Check if `[RSP]` holds a concrete return address (either `call reg` or VMEXIT `jmp reg`
        // with pushed re-entry stub).
        auto sp_opt = read_reg_u64(s.st, sp_reg_name_);
        llvm::APInt tos;
        if (sp_opt && read_concrete_mem(*sp_opt, ptr_bytes_, s.st, tos)) {
          VA ret_va = tos.getZExtValue();
          if (ret_va == opts_.sentinel_va || (ret_va >= image_lo_ && ret_va < image_hi_)) {
            int ind_arity = (arch_ == Arch::X86) ? (site_eff ? site_eff->arity : -1) : std::max<int>(4, opts_.num_args);
            emit_indirect_call(s, target_sv.ir, ind_arity, nk, ir, ret_va == opts_.sentinel_va,
                               site_eff ? &*site_eff : nullptr, is_call);
            break;
          }
        }
      }
      auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
      uint64_t sid = next_site_id_++;
      auto* jty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty, iptr_ty, i64_ty}, false);
      auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
      auto* jcall = ir.CreateCall(
          jfn, {target_sv.ir, llvm::ConstantInt::get(iptr_ty, nk.addr), llvm::ConstantInt::get(i64_ty, sid)});
      llvm::BasicBlock* jbb = ir.GetInsertBlock();
      std::string bname = jbb->getName().str();
      jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
      site_id_to_bname_[sid] = bname;
      JumpIndirectSite site;
      site.site_id = sid;
      site.call = jcall;
      site.target_expr = target_sv.ir;
      site.bb = jbb;
      site.from_nk = nk;
      site.st = s.st;
      site.is_tail_call = false;
      site.is_call_xfer = is_call;
      site.call_next_va = is_call ? s.cur_insn_next_va : 0;
      if (target_sv.twoval) {
        site.target_kind = "two_val";
        site.two_vals = std::make_pair(target_sv.twoval->v0, target_sv.twoval->v1);
      } else if (target_sv.partial_known_mask != 0) {
        site.target_kind = "partial";
      }
      indirect_sites_[bname] = std::move(site);
      ir.CreateRet(load_reg_arg(s, ret_reg_name_.c_str(), ir));
      break;
    }
  }
}

}  // namespace karyo::concolic
