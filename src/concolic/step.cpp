#include "session.hpp"

#include <karyo/emulator.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include "opcodes.hh"

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <sstream>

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

void ExplorerSession::emit_arena_clobber_stores(int aidx, VA lo, VA hi, llvm::IRBuilder<>& ir,
                                                const std::vector<VA>* skip_slots) {
  if (aidx < 0 || lo >= hi) return;
  llvm::AllocaInst* ai = live_arena_alloca(static_cast<size_t>(aidx));
  if (!ai) return;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto* fn_ty = llvm::FunctionType::get(ir.getInt8Ty(), {iptr_ty}, false);
  auto rd_fn = mod_->getOrInsertFunction("karyo.intrinsic.mem_clobber_byte", fn_ty);
  if (auto* fdecl = llvm::dyn_cast<llvm::Function>(rd_fn.getCallee())) {
    fdecl->setOnlyReadsMemory();
    fdecl->setDoesNotThrow();
    fdecl->setWillReturn();
  }
  VA arena_base = arenas_[aidx].base_va;
  VA arena_end = arena_base + arenas_[aidx].size;
  VA start_va = std::max<VA>(lo, arena_base);
  VA end_va = std::min<VA>(hi, arena_end);
  for (VA p = start_va; p < end_va; ++p) {
    if (skip_slots && !skip_slots->empty()) {
      bool covered = false;
      for (VA sva : *skip_slots) {
        if (p >= sva && p < sva + ptr_bytes_) {
          covered = true;
          break;
        }
      }
      if (covered) continue;
    }
    auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), ai, ir.getInt64(p - arena_base));
    ir.CreateStore(ir.CreateCall(rd_fn, {llvm::ConstantInt::get(iptr_ty, p)}), gep);
  }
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
    if (rsp && lo <= rsp && rsp < hi) hi = rsp;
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

ExplorerSession::TargetKind ExplorerSession::classify_target(const ConcolicState& st, bool has_target, VA target,
                                                             bool is_call_or_jmp_out, CallEffect& out_eff) {
  out_eff = CallEffect{};
  out_eff.arity = (arch_ == Arch::X86_64) ? 4 : 2;

  if (!has_target) return TargetKind::IndirectCall;
  if (target == opts_.sentinel_va) return TargetKind::SentinelExit;
  if (opts_.call_boundary.noop_vas.contains(target)) return TargetKind::NoopHelper;

  StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                     opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                     opts_.symbolic_store_invalidates_writable);
  if (opts_.call_boundary.custom_call_effect_fn) {
    if (auto ce = opts_.call_boundary.custom_call_effect_fn(view, target)) {
      out_eff = std::move(*ce);
      if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0) {
        out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      }
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      if (!out_eff.symbol_name.empty()) auto_bound_syms_[out_eff.symbol_name] = target;
      return TargetKind::ExternalCall;
    }
  }
  if (opts_.call_boundary.custom_call_fn) {
    if (auto custom = opts_.call_boundary.custom_call_fn(view, target)) {
      out_eff.symbol_name = custom->first;
      out_eff.arity = custom->second;
      if (arch_ == Arch::X86) out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      if (!out_eff.symbol_name.empty()) auto_bound_syms_[out_eff.symbol_name] = target;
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
  VA entry_lo = opts_.call_boundary.entry_va ? opts_.call_boundary.entry_va : opts_.entry_va;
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

  if (in_va_ranges(target, opts_.call_boundary.native_call_ranges) && !in_entry_body) {
    if (is_security_check_cookie(target)) return TargetKind::NoopHelper;
    std::ostringstream ss;
    ss << "__karyo_va_" << std::hex << target;
    out_eff.symbol_name = ss.str();
    out_eff.arity = -1;
    apply_func_summary(target, out_eff);
    return TargetKind::ExternalCall;
  }

  bool in_vm = opts_.call_boundary.vm_ranges.empty()
                   ? in_va_ranges(target, exec_ranges_)
                   : (in_va_ranges(target, opts_.call_boundary.vm_ranges) || in_entry_body);
  if (in_vm && overlay_.is_mapped(target, 1)) {
    return TargetKind::InternalCode;
  }
  if (in_va_ranges(target, exec_ranges_) && overlay_.is_mapped(target, 1)) {
    if (!opts_.call_boundary.vm_ranges.empty()) {
      if (is_security_check_cookie(target)) return TargetKind::NoopHelper;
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
                                                  uint32_t extra_pop, llvm::IRBuilder<>& ir) {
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

void ExplorerSession::emit_external_call(ExecStep& s, const CallEffect& eff, const NodeKey& nk, llvm::IRBuilder<>& ir) {
  ++rep_.external_calls;
  const std::string& sym_name = eff.symbol_name;
  int arity = eff.arity;
  uint32_t stdcall_pop = eff.stdcall_pop_bytes;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);

  if (auto* existing = mod_->getFunction(sym_name)) {
    arity = static_cast<int>(existing->arg_size());
  } else if (arity < 0) {
    if (arch_ == Arch::X86 && stdcall_pop > 0 && (stdcall_pop % 4u) == 0 && stdcall_pop <= 48u) {
      arity = static_cast<int>(stdcall_pop / 4u);
    } else {
      arity = infer_stack_arity(s.st, sp_at_call, arch_ == Arch::X86_64 ? 4 : 0);
    }
  } else if (arity > 12) {
    arity = 4;
  }

  std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
  auto* ext_ty = llvm::FunctionType::get(iptr_ty, arg_tys, false);
  auto ext_fn = mod_->getOrInsertFunction(sym_name, ext_ty);
  const bool use_x86_stdcall =
      (arch_ == Arch::X86 && stdcall_pop > 0 && static_cast<uint32_t>(arity) * 4u == stdcall_pop);
  if (use_x86_stdcall) {
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
      fdecl->setCallingConv(llvm::CallingConv::X86_StdCall);
    }
  }

  std::vector<llvm::Value*> call_args;
  std::vector<VA> ptr_args;
  std::vector<VA> stack_ptr_args;

  static const char* kWin64Regs[4] = {"RCX", "RDX", "R8", "R9"};
  for (int a = 0; a < arity; ++a) {
    if (arch_ == Arch::X86_64 && a < 4) {
      llvm::Value* av = load_reg_arg(s, kWin64Regs[a], ir);
      call_args.push_back(av);
      if (auto cv = read_reg_u64(s.st, kWin64Regs[a])) {
        ptr_args.push_back(*cv);
        if (*cv >= opts_.stack_base && *cv >= sp_at_call && *cv < opts_.stack_top) {
          stack_ptr_args.push_back(*cv);
        }
      }
    } else {
      uint64_t slot_off = (arch_ == Arch::X86_64) ? (0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL)
                                                  : (0x04ULL + static_cast<uint64_t>(a) * 4ULL);
      uint64_t slot_va = sp_at_call + slot_off;
      llvm::APInt sv;
      if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
        uint64_t u = sv.getZExtValue();
        call_args.push_back(llvm::ConstantInt::get(iptr_ty, u));
        ptr_args.push_back(u);
        if (u >= opts_.stack_base && u >= sp_at_call && u < opts_.stack_top) {
          stack_ptr_args.push_back(u);
        }
      } else if (sp_at_call && find_arena_index(slot_va, ptr_bytes_) >= 0) {
        int aidx = find_arena_index(slot_va, ptr_bytes_);
        uint64_t rel = slot_va - arenas_[aidx].base_va;
        auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
        call_args.push_back(ir.CreateLoad(iptr_ty, gep));
      } else if (sp_at_call) {
        auto* ptr =
            ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, slot_va), llvm::PointerType::get(*ctx_, kTargetAS));
        call_args.push_back(ir.CreateLoad(iptr_ty, ptr));
      } else {
        llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
        llvm::Value* dyn_addr = ir.CreateAdd(dyn_sp, llvm::ConstantInt::get(iptr_ty, slot_off));
        auto* ptr = ir.CreateIntToPtr(dyn_addr, llvm::PointerType::get(*ctx_, kTargetAS));
        call_args.push_back(ir.CreateLoad(iptr_ty, ptr));
      }
    }
  }

  auto sync_slots = collect_stack_sync_slots(s.st, stack_ptr_args, sp_at_call);
  flush_stack_sync_slots(s.st, sync_slots, ir);

  llvm::CallInst* res = ir.CreateCall(ext_fn, call_args);
  if (use_x86_stdcall) {
    res->setCallingConv(llvm::CallingConv::X86_StdCall);
  } else if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
             fdecl && fdecl->getCallingConv() == llvm::CallingConv::X86_StdCall) {
    res->setCallingConv(llvm::CallingConv::X86_StdCall);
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
  if (eff.clobber_writable_image) {
    invalidate_writable_image(s.st);
  }
  for (const auto& [cva, csz] : eff.clobber_ranges) {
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

  // Store return value in RAX/EAX and clobber volatile caller-saved GPRs in both concrete state
  // and `%karyo_regs` using unique opaque clobber intrinsics so SROA/SCCP/InstCombine cannot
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
  if (!eff.preserved_regs.empty()) {
    std::unordered_set<std::string> keep;
    for (const auto& pr : eff.preserved_regs)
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

  auto [ret_off, ret_sz] = reg_by_name_.at(ret_reg_name_);
  ir.CreateStore(res, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(ret_off)));
  s.reg_ssa_cache[ret_off] = {ret_sz, res};

  reload_stack_sync_slots(s.st, sync_slots, ir);
  pop_and_continue_after_call(s, nk, res, stdcall_pop, ir);
}

void ExplorerSession::emit_indirect_call(ExecStep& s, llvm::Value* target_val, int arity, const NodeKey& nk,
                                         llvm::IRBuilder<>& ir, bool is_tail_sentinel) {
  ConcolicState pre_call_st = s.st;
  ++rep_.external_calls;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);
  if (arch_ == Arch::X86_64) {
    arity = infer_stack_arity(s.st, sp_at_call, arity);
  } else {
    arity = std::max(0, arity);
  }
  std::vector<llvm::Value*> args;
  std::vector<VA> ptr_args;
  if (arch_ == Arch::X86_64) {
    const char* regs[4] = {"RCX", "RDX", "R8", "R9"};
    for (int a = 0; a < arity && a < 4; ++a) {
      args.push_back(load_reg_arg(s, regs[a], ir));
      if (auto cv = read_reg_u64(s.st, regs[a])) ptr_args.push_back(*cv);
    }
    for (int a = 4; a < arity; ++a) {
      VA slot_off = 0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL;
      VA slot_va = sp_at_call + slot_off;
      llvm::APInt sv;
      if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
        uint64_t u = sv.getZExtValue();
        args.push_back(llvm::ConstantInt::get(iptr_ty, u));
        ptr_args.push_back(u);
      } else if (sp_at_call && find_arena_index(slot_va, ptr_bytes_) >= 0) {
        int aidx = find_arena_index(slot_va, ptr_bytes_);
        uint64_t rel = slot_va - arenas_[aidx].base_va;
        auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
        args.push_back(ir.CreateLoad(iptr_ty, gep));
      } else if (sp_at_call) {
        auto* ptr =
            ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, slot_va), llvm::PointerType::get(*ctx_, kTargetAS));
        args.push_back(ir.CreateLoad(iptr_ty, ptr));
      } else {
        llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
        llvm::Value* dyn_addr = ir.CreateAdd(dyn_sp, llvm::ConstantInt::get(iptr_ty, slot_off));
        auto* ptr = ir.CreateIntToPtr(dyn_addr, llvm::PointerType::get(*ctx_, kTargetAS));
        args.push_back(ir.CreateLoad(iptr_ty, ptr));
      }
    }
  } else {
    for (int a = 0; a < arity; ++a) {
      VA slot_off = 0x04ULL + static_cast<uint64_t>(a) * 4ULL;
      VA slot_va = sp_at_call + slot_off;
      llvm::APInt sv;
      if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
        uint64_t u = sv.getZExtValue();
        args.push_back(llvm::ConstantInt::get(iptr_ty, u));
        ptr_args.push_back(u);
      } else if (sp_at_call && find_arena_index(slot_va, ptr_bytes_) >= 0) {
        int aidx = find_arena_index(slot_va, ptr_bytes_);
        uint64_t rel = slot_va - arenas_[aidx].base_va;
        auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
        args.push_back(ir.CreateLoad(iptr_ty, gep));
      } else if (sp_at_call) {
        auto* ptr =
            ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, slot_va), llvm::PointerType::get(*ctx_, kTargetAS));
        args.push_back(ir.CreateLoad(iptr_ty, ptr));
      } else {
        llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
        llvm::Value* dyn_addr = ir.CreateAdd(dyn_sp, llvm::ConstantInt::get(iptr_ty, slot_off));
        auto* ptr = ir.CreateIntToPtr(dyn_addr, llvm::PointerType::get(*ctx_, kTargetAS));
        args.push_back(ir.CreateLoad(iptr_ty, ptr));
      }
    }
  }

  auto sync_slots = collect_stack_sync_slots(s.st, ptr_args, sp_at_call);
  flush_stack_sync_slots(s.st, sync_slots, ir);

  // Direct LLVM indirect call. The Win64 ABI lowering handles register and stack arguments and
  // keeps the call opaque to the optimizer.
  std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
  auto* fty = llvm::FunctionType::get(iptr_ty, arg_tys, false);
  llvm::Value* fn_ptr = ir.CreateIntToPtr(target_val, llvm::PointerType::get(*ctx_, 0));
  llvm::CallInst* res = ir.CreateCall(fty, fn_ptr, args);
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
  for (const char* vr : volatile_gprs(arch_))
    mark_sym_reg(vr);
  for (const char* fl : kX86CoreStatusFlags)
    mark_sym_reg(fl);

  auto [ret_off, ret_sz] = reg_by_name_.at(ret_reg_name_);
  ir.CreateStore(res, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(ret_off)));
  s.reg_ssa_cache[ret_off] = {ret_sz, res};

  reload_stack_sync_slots(s.st, sync_slots, ir);
  pop_and_continue_after_call(s, nk, res, 0, ir);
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
      llvm::BasicBlock* cur_bb = ir.GetInsertBlock();
      std::string base_name = cur_bb->getName().str();
      llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_name + ".fswdef", out_fn_);
      node_fork_bbs_[nk].push_back(def_bb);
      llvm::SwitchInst* sw = ir.CreateSwitch(target_sv.ir, def_bb, fit->second.size());
      std::unordered_set<VA> seen_cases;
      for (VA tgt_va : fit->second) {
        if (!seen_cases.insert(tgt_va).second) continue;
        llvm::BasicBlock* case_bb =
            llvm::BasicBlock::Create(*ctx_, base_name + ".fcase_" + std::to_string(tgt_va), out_fn_);
        node_fork_bbs_[nk].push_back(case_bb);
        llvm::IRBuilder<> cb(case_bb);
        SymVal case_sv;
        case_sv.cval = llvm::APInt(ptr_bits_, tgt_va);
        case_sv.ir = llvm::ConstantInt::get(iptr_ty, tgt_va);
        ExecStep cs = s;
        cs.dst_bb = case_bb;
        handle_control_transfer(cs, case_sv, is_call, nk, cb);
        sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
      }
      {
        llvm::IRBuilder<> dfb(def_bb);
        auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
        uint64_t sid = next_site_id_++;
        auto* jty = llvm::FunctionType::get(dfb.getVoidTy(), {iptr_ty, iptr_ty, i64_ty}, false);
        auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
        auto* jcall = dfb.CreateCall(
            jfn, {target_sv.ir, llvm::ConstantInt::get(iptr_ty, nk.addr), llvm::ConstantInt::get(i64_ty, sid)});
        std::string def_bname = def_bb->getName().str();
        jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, def_bname)));
        JumpIndirectSite def_site;
        def_site.site_id = sid;
        def_site.call = jcall;
        def_site.target_expr = target_sv.ir;
        def_site.bb = def_bb;
        def_site.from_nk = nk;
        def_site.st = s.st;
        def_site.is_tail_call = false;
        def_site.is_call_xfer = is_call;
        if (target_sv.twoval) {
          def_site.target_kind = "two_val";
          def_site.two_vals = std::make_pair(target_sv.twoval->v0, target_sv.twoval->v1);
        } else if (target_sv.partial_known_mask != 0) {
          def_site.target_kind = "partial";
        }
        def_site.parent_sw = sw;
        def_site.base_bb_name = base_name;
        def_site.forced_cases = std::move(seen_cases);
        site_id_to_bname_[sid] = def_bname;
        indirect_sites_[def_bname] = std::move(def_site);
        dfb.CreateRet(load_reg_arg(s, ret_reg_name_.c_str(), dfb));
      }
      return;
    }
  }

  CallEffect eff;
  TargetKind kind = classify_target(s.st, has_target, target, /*is_call_or_jmp_out=*/true, eff);

  switch (kind) {
    case TargetKind::SentinelExit: {
      ++rep_.vm_exits;
      llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
      ir.CreateRet(rv);
      break;
    }
    case TargetKind::NoopHelper: {
      // Stack-probing helper like `__chkstk`: preserves all GPRs including RAX!
      llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
      pop_and_continue_after_call(s, nk, rv, 0, ir);
      break;
    }
    case TargetKind::ExternalCall: {
      emit_external_call(s, eff, nk, ir);
      break;
    }
    case TargetKind::InternalCode: {
      enqueue_target(nk, target, s.st, ir);
      break;
    }
    case TargetKind::IndirectCall: {
      bool in_disp = in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges);
      if (is_call || (!in_disp && read_reg_u64(s.st, sp_reg_name_).has_value())) {
        // Check if `[RSP]` holds a concrete return address (either `call reg` or VMEXIT `jmp reg`
        // with pushed re-entry stub!)
        auto sp_opt = read_reg_u64(s.st, sp_reg_name_);
        llvm::APInt tos;
        if (sp_opt && read_concrete_mem(*sp_opt, ptr_bytes_, s.st, tos)) {
          VA ret_va = tos.getZExtValue();
          if (ret_va == opts_.sentinel_va || (ret_va >= image_lo_ && ret_va < image_hi_)) {
            emit_indirect_call(s, target_sv.ir, std::max<int>(4, opts_.num_args), nk, ir, ret_va == opts_.sentinel_va);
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

void ExplorerSession::emit_node(const NodeKey& nk) {
  ++rep_.nodes_emitted;
  llvm::BasicBlock* dst_bb = node_bb_[nk];

  for (const auto& old_tk : outgoing_edges_[nk]) {
    incoming_edges_[old_tk].erase(nk);
  }
  outgoing_edges_[nk].clear();

  // Clear previous instructions on `dst_bb` first so its terminator drops any references to
  // intra-node fork blocks before those fork blocks are erased from the function.
  indirect_sites_.erase(dst_bb->getName().str());
  while (!dst_bb->empty()) {
    auto& inst = dst_bb->back();
    if (!inst.getType()->isVoidTy()) {
      inst.replaceAllUsesWith(llvm::PoisonValue::get(inst.getType()));
    }
    inst.eraseFromParent();
  }

  // Erase any intra-node fork blocks owned by a previous emission of `nk`
  if (auto fit = node_fork_bbs_.find(nk); fit != node_fork_bbs_.end()) {
    for (llvm::BasicBlock* fbb : fit->second) {
      indirect_sites_.erase(fbb->getName().str());
      while (!fbb->empty()) {
        auto& inst = fbb->back();
        if (!inst.getType()->isVoidTy()) {
          inst.replaceAllUsesWith(llvm::PoisonValue::get(inst.getType()));
        }
        inst.eraseFromParent();
      }
    }
    for (llvm::BasicBlock* fbb : fit->second) {
      fbb->eraseFromParent();
    }
    fit->second.clear();
  }

  const CachedBlock& blk = get_or_lift_block(nk.addr);
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  if (!blk.valid || blk.insns.empty()) {
    llvm::IRBuilder<> ir(dst_bb);
    ir.CreateRet(llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(-1)));
    return;
  }

  const bool track_cf_deps = blk.has_indirect_transfer || (opts_.node_key.vpc_expr && nk.vpc == 0) ||
                             in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges) ||
                             (opts_.max_node_revisits > 0 && opts_.max_concrete_loop_iters > 0);
  ConcreteDeps* cf_deps = track_cf_deps ? &node_cf_deps_[nk] : nullptr;
  if (cf_deps) {
    cf_deps->regs.clear();
    cf_deps->mems.clear();
    cf_deps->had_symbolic_branch = false;
  }
  auto record_reg_dep = [&](uint32_t coff, uint32_t sz) {
    if (!cf_deps) return;
    for (const auto& p : cf_deps->regs) {
      if (p.first == coff && p.second == sz) return;
    }
    cf_deps->regs.emplace_back(coff, sz);
  };
  auto record_mem_dep = [&](VA va, uint32_t sz) {
    if (!cf_deps) return;
    for (const auto& p : cf_deps->mems) {
      if (p.first == va && p.second == sz) return;
    }
    cf_deps->mems.emplace_back(va, sz);
  };

  std::vector<ExecStep> stack;
  {
    ExecStep s0;
    s0.insn_idx = 0;
    s0.op_idx = 0;
    s0.dst_bb = dst_bb;
    s0.st = node_entry_state_[nk];
    stack.push_back(std::move(s0));
  }

  while (!stack.empty()) {
    ExecStep s = std::move(stack.back());
    stack.pop_back();
    llvm::IRBuilder<> ir(s.dst_bb);

    auto coerce_sv = [&](const SymVal& sv, unsigned dst_bits) -> SymVal {
      if (sv.cval) {
        llvm::APInt c = *sv.cval;
        if (c.getBitWidth() < dst_bits) c = c.zext(dst_bits);
        else if (c.getBitWidth() > dst_bits) c = c.trunc(dst_bits);
        return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
      }
      if (sv.twoval && dst_bits <= 64) {
        uint64_t r0 = twoval_mask(sv.twoval->val_for(false), dst_bits);
        uint64_t r1 = twoval_mask(sv.twoval->val_for(true), dst_bits);
        if (r0 == r1) {
          llvm::APInt c(dst_bits, r0);
          return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
        }
      }
      unsigned sb = sv.ir->getType()->getIntegerBitWidth();
      uint16_t pmask = 0;
      std::array<uint8_t, 16> pbytes{};
      if ((dst_bits % 8) == 0 && (sb % 8) == 0) {
        unsigned dst_bytes = dst_bits / 8;
        unsigned src_bytes = sb / 8;
        unsigned lim = std::min<unsigned>(dst_bytes, 16);
        for (unsigned b = 0; b < lim; ++b) {
          if (b < src_bytes) {
            if (b < 16 && ((sv.partial_known_mask >> b) & 1u)) {
              pmask |= static_cast<uint16_t>(1u << b);
              pbytes[b] = sv.partial_bytes[b];
            }
          } else {
            pmask |= static_cast<uint16_t>(1u << b);
            pbytes[b] = 0;
          }
        }
        if (dst_bytes > 0 && dst_bytes <= 16) {
          uint16_t full_mask = (dst_bytes == 16) ? 0xFFFFu : static_cast<uint16_t>((1u << dst_bytes) - 1u);
          if (pmask == full_mask) {
            llvm::APInt c = load_le_apint(pbytes.data(), dst_bytes);
            return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
          }
        }
      }
      llvm::Value* v = coerce_pcode_int(ir, sv.ir, dst_bits);
      std::optional<TwoVal> tv;
      if (sv.twoval && dst_bits <= 64) {
        tv = make_twoval_opt(sv.twoval->val_for(false), sv.twoval->val_for(true), dst_bits, sv.twoval->origin_id);
      }
      std::optional<VA> iat_slot = (dst_bits == ptr_bits_) ? sv.iat_slot_va : std::nullopt;
      return SymVal{v, std::nullopt, tv, pmask, pbytes, iat_slot};
    };

    auto mem_load = [&](const SymVal& addr_sv, uint32_t sz) -> SymVal {
      unsigned bits = sz * 8;
      auto* ty = llvm::Type::getIntNTy(*ctx_, bits);
      uint16_t pmask = 0;
      std::array<uint8_t, 16> pbytes{};
      if (addr_sv.cval) {
        VA va = addr_sv.cval->getZExtValue();
        // Preserve data loads from PE IAT slots (`mov rax, [__imp_Foo]`) as runtime loads
        // rather than folding them into Karyo's synthetic `0x7DF00xxx` stub addresses; still
        // resolve direct `call [__imp_Foo]` / `jmp [__imp_Foo]` instructions to the import.
        bool is_iat_data_load = (sz == ptr_bytes_ && iat_imports_.contains(va) && !blk.insns[s.insn_idx].dis.is_call &&
                                 !blk.insns[s.insn_idx].dis.is_branch);
        llvm::APInt cv;
        if (!is_iat_data_load && read_concrete_mem(va, sz, s.st, cv)) {
          record_mem_dep(va, sz);
          return SymVal{llvm::ConstantInt::get(*ctx_, cv), cv};
        }
        std::optional<VA> iat_slot;
        if (sz == ptr_bytes_ && iat_imports_.contains(va)) {
          iat_slot = va;
        } else if (!is_iat_data_load && sz == ptr_bytes_) {
          if (auto iit = s.st.mem_iat_slot.find(va); iit != s.st.mem_iat_slot.end() && iit->second.first == sz) {
            iat_slot = iit->second.second;
          }
        }
        if (!is_iat_data_load && sz <= 16) {
          read_partial_concrete_mem(va, sz, s.st, pmask, pbytes);
          if (pmask != 0) {
            uint32_t b = 0;
            while (b < sz) {
              if (!((pmask >> b) & 1u)) {
                ++b;
                continue;
              }
              uint32_t run = 1;
              while (b + run < sz && ((pmask >> (b + run)) & 1u))
                ++run;
              record_mem_dep(va + b, run);
              b += run;
            }
          }
        }
        std::optional<TwoVal> recon_tv;
        if (!is_iat_data_load && sz <= 8) {
          TwoValReconResult recon = reconstruct_twoval_bytes(va, sz, pmask, pbytes, s.st.mem_twoval);
          if (recon.kind == TwoValReconKind::Concrete) {
            llvm::APInt c(bits, recon.concrete);
            return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
          }
          if (recon.kind == TwoValReconKind::TwoVal) {
            recon_tv = recon.tv;
          }
        }
        if (!is_iat_data_load) {
          if (auto cit = s.mem_ssa_cache.find(va); cit != s.mem_ssa_cache.end() && cit->second.first >= sz) {
            llvm::Value* cached = cit->second.second;
            if (cached->getType() != ty) cached = ir.CreateTrunc(cached, ty);
            return SymVal{cached, std::nullopt, recon_tv, pmask, pbytes, iat_slot};
          }
        }
        // Caller stack argument (`[entry_rsp + 0x28..]` on x64, `[entry_esp + 4..]` on x86)
        VA caller_lo = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
        VA caller_hi = opts_.stack_top + 0x200ULL;
        if (opts_.fresh_stack && va >= caller_lo && va + sz <= caller_hi) {
          llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(mod_, llvm::Intrinsic::addressofreturnaddress,
                                                                    {llvm::PointerType::get(*ctx_, 0)});
          llvm::Value* base_p = ir.CreateCall(fn_aora, {});
          llvm::Value* base_i = ir.CreatePtrToInt(base_p, iptr_ty);
          llvm::Value* arg_i = ir.CreateAdd(base_i, llvm::ConstantInt::get(iptr_ty, va - opts_.stack_top));
          llvm::Value* arg_p = ir.CreateIntToPtr(arg_i, llvm::PointerType::get(*ctx_, 0));
          return SymVal{ir.CreateLoad(ty, arg_p), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
        }
        // TEB segment load (`gs:[off]` on x64, `fs:[off]` on x86)
        if (opts_.teb_base != 0 && va >= opts_.teb_base && va + sz <= opts_.teb_base + 0x2000) {
          unsigned seg_as = (arch_ == Arch::X86_64) ? kX64GsAS : kX86FsAS;
          auto* seg_ptr = ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, va - opts_.teb_base),
                                            llvm::PointerType::get(*ctx_, seg_as));
          return SymVal{
              ir.CreateAlignedLoad(ty, seg_ptr, llvm::Align(1)), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
        }
        int aidx = find_arena_index(va, sz);
        if (aidx >= 0) {
          uint64_t rel = va - arenas_[aidx].base_va;
          auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
          return SymVal{ir.CreateLoad(ty, gep), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
        }
        llvm::Value* ptr = ir.CreateIntToPtr(addr_sv.ir, llvm::PointerType::get(*ctx_, kTargetAS));
        return SymVal{ir.CreateLoad(ty, ptr), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
      }
      llvm::Value* ptr = ir.CreateIntToPtr(addr_sv.ir, llvm::PointerType::get(*ctx_, kTargetAS));
      return SymVal{ir.CreateLoad(ty, ptr), std::nullopt, std::nullopt, pmask, pbytes};
    };

    auto mem_store = [&](const SymVal& addr_sv, const SymVal& val_sv, uint32_t sz) {
      if (opts_.fresh_stack && !s.st.stack_addr_escaped) {
        bool val_is_stk = false;
        if (val_sv.cval) {
          val_is_stk =
              (sz == ptr_bytes_ && val_sv.cval->getBitWidth() <= 64 && is_local_stack_va(val_sv.cval->getZExtValue()));
        } else if (sz >= ptr_bytes_) {
          val_is_stk = may_alias_local_stack(val_sv.ir, s.st);
        }
        if (val_is_stk) {
          if (!addr_sv.cval || !val_sv.cval) {
            s.st.stack_addr_escaped = true;
          }
        }
      }
      if (addr_sv.cval) {
        VA va = addr_sv.cval->getZExtValue();
        erase_overlapping_twoval(s.st.mem_twoval, va, sz);
        erase_overlapping_range(s.st.mem_iat_slot, va, sz);
        invalidate_mem_cache(s, va, sz);
        if (val_sv.cval) {
          for (uint32_t b = 0; b < sz; ++b) {
            uint8_t byte_v = static_cast<uint8_t>(val_sv.cval->lshr(b * 8).trunc(8).getZExtValue());
            s.st.mem_ov.set(va + b, byte_v);
          }
        } else {
          for (uint32_t b = 0; b < sz; ++b) {
            if (b < 16 && ((val_sv.partial_known_mask >> b) & 1u)) {
              s.st.mem_ov.set(va + b, val_sv.partial_bytes[b]);
            } else {
              s.st.mem_ov.set(va + b, SymMemOverlay::kDirtySym);
            }
          }
          s.mem_ssa_cache[va] = {sz, val_sv.ir};
          if (val_sv.twoval && sz <= 8) {
            s.st.mem_twoval[va] = {sz, *val_sv.twoval};
          }
          if (val_sv.iat_slot_va && sz == ptr_bytes_) {
            s.st.mem_iat_slot[va] = {sz, *val_sv.iat_slot_va};
          }
        }
        if (opts_.teb_base != 0 && va >= opts_.teb_base && va + sz <= opts_.teb_base + 0x2000) {
          unsigned seg_as = (arch_ == Arch::X86_64) ? kX64GsAS : kX86FsAS;
          auto* seg_ptr = ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, va - opts_.teb_base),
                                            llvm::PointerType::get(*ctx_, seg_as));
          ir.CreateAlignedStore(val_sv.ir, seg_ptr, llvm::Align(1));
          return;
        }
        if (opts_.fresh_stack && opts_.symbolic_caller_stack_args) {
          VA caller_lo = opts_.stack_top + ((arch_ == Arch::X86_64) ? 0x28ULL : 0x04ULL);
          VA caller_hi = opts_.stack_top + 0x200ULL;
          if (va >= caller_lo && va + sz <= caller_hi) {
            llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(mod_, llvm::Intrinsic::addressofreturnaddress,
                                                                      {llvm::PointerType::get(*ctx_, 0)});
            llvm::Value* sp_base = ir.CreatePtrToInt(ir.CreateCall(fn_aora, {}), iptr_ty);
            llvm::Value* arg_addr = ir.CreateAdd(sp_base, llvm::ConstantInt::get(iptr_ty, va - opts_.stack_top));
            llvm::Value* arg_ptr = ir.CreateIntToPtr(arg_addr, llvm::PointerType::get(*ctx_, 0));
            ir.CreateAlignedStore(val_sv.ir, arg_ptr, llvm::Align(1));
            return;
          }
        }
        int aidx = find_arena_index(va, sz);
        if (aidx >= 0) {
          uint64_t rel = va - arenas_[aidx].base_va;
          auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
          ir.CreateStore(val_sv.ir, gep);
          return;
        }
      } else {
        s.st.mem_twoval.clear();
        s.st.mem_iat_slot.clear();
        s.mem_ssa_cache.clear();
        if (opts_.fresh_stack && opts_.symbolic_store_invalidates_stack) {
          StackStoreTarget stk_tgt = analyze_stack_store_target(addr_sv, sz, s.st, opts_.stack_base, opts_.stack_top,
                                                                stack_arena_end_, out_regs_, mod_->getDataLayout());
          if (stk_tgt.kind == StackStoreTargetKind::ExactSet) {
            invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/false);
            for (VA sva : stk_tgt.exact_vas) {
              VA lo = std::max(sva, opts_.stack_base);
              VA hi = std::min(sva + sz, opts_.stack_top);
              if (lo < hi) s.st.mem_ov.invalidate_range(lo, hi);
            }
          } else if (stk_tgt.kind == StackStoreTargetKind::Range) {
            invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/false);
            s.st.mem_ov.invalidate_range(stk_tgt.range_lo, stk_tgt.range_hi);
          } else {
            invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/stk_tgt.kind == StackStoreTargetKind::Unbounded);
          }
        } else {
          invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/false);
        }
        if (opts_.symbolic_store_invalidates_writable) {
          invalidate_writable_image(s.st);
        }
      }
      llvm::Value* ptr = ir.CreateIntToPtr(addr_sv.ir, llvm::PointerType::get(*ctx_, kTargetAS));
      ir.CreateStore(val_sv.ir, ptr);
    };

    auto read_vn = [&](const PCodeVarnode& vn) -> SymVal {
      unsigned bits = vn.size * 8;
      auto* ty = llvm::Type::getIntNTy(*ctx_, bits);
      switch (vn.space) {
        case VarnodeSpace::Const: {
          llvm::APInt c(bits, vn.offset);
          return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
        }
        case VarnodeSpace::Unique: {
          uint64_t key = (vn.offset << 8) | (vn.size & 0xFF);
          auto it = s.uniques.find(key);
          if (it != s.uniques.end()) return coerce_sv(it->second, bits);
          llvm::Value* opaque =
              emit_clobber_reg_value(static_cast<uint32_t>(vn.offset), vn.size, next_clobber_site_id_++, ir);
          return SymVal{opaque, std::nullopt};
        }
        case VarnodeSpace::Register: {
          uint32_t coff = resolve_reg_compact_off(vn.offset, vn.size);
          if (s.st.reg_known.known(coff, vn.size)) {
            record_reg_dep(coff, vn.size);
            llvm::APInt c = load_le_apint(s.st.regs.data() + coff, vn.size);
            return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
          }
          uint16_t pmask = 0;
          std::array<uint8_t, 16> pbytes{};
          if (vn.size <= 16) {
            for (uint32_t b = 0; b < vn.size; ++b) {
              if (s.st.reg_known.known(coff + b, 1)) {
                pmask |= static_cast<uint16_t>(1u << b);
                pbytes[b] = s.st.regs[coff + b];
              }
            }
            if (pmask != 0) {
              uint32_t b = 0;
              while (b < vn.size) {
                if (!((pmask >> b) & 1u)) {
                  ++b;
                  continue;
                }
                uint32_t run = 1;
                while (b + run < vn.size && ((pmask >> (b + run)) & 1u))
                  ++run;
                record_reg_dep(coff + b, run);
                b += run;
              }
            }
          }
          std::optional<TwoVal> tv;
          if (vn.size <= 8) {
            TwoValReconResult recon = reconstruct_twoval_bytes(coff, vn.size, pmask, pbytes, s.st.reg_twoval);
            if (recon.kind == TwoValReconKind::Concrete) {
              llvm::APInt c(bits, recon.concrete);
              return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
            }
            if (recon.kind == TwoValReconKind::TwoVal) {
              tv = recon.tv;
            }
          }
          std::optional<VA> iat_slot;
          if (vn.size == ptr_bytes_) {
            if (auto iit = s.st.reg_iat_slot.find(coff);
                iit != s.st.reg_iat_slot.end() && iit->second.first == vn.size) {
              iat_slot = iit->second.second;
            }
          }
          auto cit = s.reg_ssa_cache.find(coff);
          if (cit != s.reg_ssa_cache.end() && cit->second.first >= vn.size) {
            llvm::Value* cached = cit->second.second;
            if (cached->getType() != ty) cached = ir.CreateTrunc(cached, ty);
            return SymVal{cached, std::nullopt, tv, pmask, pbytes, iat_slot};
          }
          auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(coff));
          llvm::Value* ld = ir.CreateLoad(ty, gep);
          s.reg_ssa_cache[coff] = {vn.size, ld};
          return SymVal{ld, std::nullopt, tv, pmask, pbytes, iat_slot};
        }
        case VarnodeSpace::Ram: {
          llvm::APInt addr_ap(ptr_bits_, vn.offset);
          SymVal asv{llvm::ConstantInt::get(*ctx_, addr_ap), addr_ap};
          return mem_load(asv, vn.size);
        }
        default: {
          llvm::APInt z(bits, 0);
          return SymVal{llvm::ConstantInt::get(*ctx_, z), z};
        }
      }
    };

    auto write_vn = [&](const PCodeVarnode& vn, const SymVal& raw_sv) {
      SymVal sv = coerce_sv(raw_sv, vn.size * 8);
      switch (vn.space) {
        case VarnodeSpace::Unique: {
          uint64_t key = (vn.offset << 8) | (vn.size & 0xFF);
          s.uniques[key] = sv;
          break;
        }
        case VarnodeSpace::Register: {
          uint32_t coff = resolve_reg_compact_off(vn.offset, vn.size);
          erase_overlapping_twoval(s.st.reg_twoval, coff, vn.size);
          erase_overlapping_range(s.st.reg_iat_slot, coff, vn.size);
          if (sv.cval) {
            store_le_apint(s.st.regs.data() + coff, *sv.cval, vn.size);
            s.st.reg_known.mark(coff, vn.size, true);
            if (opts_.fresh_stack) {
              bool is_stk =
                  (vn.size == ptr_bytes_ && sv.cval->getBitWidth() <= 64 && is_local_stack_va(sv.cval->getZExtValue()));
              s.st.reg_stack_taint.mark(coff, vn.size, is_stk);
            }
          } else {
            for (uint32_t b = 0; b < vn.size; ++b) {
              if (b < 16 && ((sv.partial_known_mask >> b) & 1u)) {
                s.st.regs[coff + b] = sv.partial_bytes[b];
                s.st.reg_known.mark(coff + b, 1, true);
              } else {
                s.st.reg_known.mark(coff + b, 1, false);
              }
            }
            if (opts_.fresh_stack) {
              bool is_stk = (vn.size >= ptr_bytes_) && may_alias_local_stack(sv.ir, s.st);
              s.st.reg_stack_taint.mark(coff, vn.size, is_stk);
            }
            if (sv.twoval && vn.size <= 8) {
              s.st.reg_twoval[coff] = {vn.size, *sv.twoval};
            }
            if (sv.iat_slot_va && vn.size == ptr_bytes_) {
              s.st.reg_iat_slot[coff] = {vn.size, *sv.iat_slot_va};
            }
          }
          invalidate_reg_cache(s, coff, vn.size);
          s.reg_ssa_cache[coff] = {vn.size, sv.ir};
          auto idx_rip = reg_by_name_.find(ip_reg_name(arch_));
          if (idx_rip == reg_by_name_.end() || coff != idx_rip->second.first) {
            auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(coff));
            ir.CreateStore(sv.ir, gep);
          }
          // Apply shared sub-register write policy (x86-64 32-bit GPR writes zero-extend to 64 bits).
          const bool is_gpr64_base = gpr64_compact_offs_.contains(coff);
          const SubRegWritePlan wr_plan =
              plan_subreg_write(arch_, is_gpr64_base, is_gpr64_base ? 8u : vn.size, 0u, vn.size);
          if (wr_plan.policy == SubRegWritePolicy::ZeroExtendFull) {
            const uint32_t hi_off = coff + wr_plan.zero_hi_byte_offset;
            const uint32_t hi_sz = wr_plan.zero_hi_bytes;
            std::memset(s.st.regs.data() + hi_off, 0, hi_sz);
            s.st.reg_known.mark(hi_off, hi_sz, true);
            if (opts_.fresh_stack) s.st.reg_stack_taint.mark(hi_off, hi_sz, false);
            erase_overlapping_twoval(s.st.reg_twoval, hi_off, hi_sz);
            erase_overlapping_range(s.st.reg_iat_slot, hi_off, hi_sz);
            if (!sv.cval && sv.twoval) {
              s.st.reg_twoval[coff] = {wr_plan.parent_bytes, TwoVal{sv.twoval->v0, sv.twoval->v1, 64,
                                                                    sv.twoval->origin_id, sv.twoval->inverted}};
            }
            invalidate_reg_cache(s, hi_off, hi_sz);
            auto* gep_hi = ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(hi_off));
            ir.CreateStore(llvm::ConstantInt::get(llvm::Type::getIntNTy(*ctx_, hi_sz * 8), 0), gep_hi);
          }
          break;
        }
        case VarnodeSpace::Ram: {
          llvm::APInt addr_ap(ptr_bits_, vn.offset);
          SymVal asv{llvm::ConstantInt::get(*ctx_, addr_ap), addr_ap};
          mem_store(asv, sv, vn.size);
          break;
        }
        default:
          break;
      }
    };

    bool forked_or_terminated = false;

    for (; s.insn_idx < blk.insns.size() && !forked_or_terminated; ++s.insn_idx, s.op_idx = 0) {
      if (s.op_idx == 0) {
        s.intra_forks_in_insn = 0;
        s.intra_back_edges = 0;
      }
      const CachedInsn& cinsn = blk.insns[s.insn_idx];
      VA insn_next_va = cinsn.dis.va + cinsn.dis.length;
      bool has_more_insns = (s.insn_idx + 1 < blk.insns.size());

      if (s.op_idx == 0) {
        s.uniques.clear();
      }

      if (cinsn.special == SpecialInsnKind::Trap) {
        ir.CreateRet(llvm::ConstantInt::get(iptr_ty, 0));
        forked_or_terminated = true;
        break;
      }

      if (cinsn.special == SpecialInsnKind::FastFail) {
        ++rep_.fastfails;
        llvm::Value* code_v = load_reg_arg(s, arch_ == Arch::X86_64 ? "RCX" : "ECX", ir);
        auto* ff_ty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty}, false);
        auto ff_fn = mod_->getOrInsertFunction("karyo.intrinsic.fastfail", ff_ty);
        if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ff_fn.getCallee())) {
          fdecl->setDoesNotReturn();
          fdecl->setDoesNotThrow();
        }
        auto* ff_call = ir.CreateCall(ff_fn, {code_v});
        ff_call->setDoesNotReturn();
        ir.CreateUnreachable();
        forked_or_terminated = true;
        break;
      }

      if (cinsn.special == SpecialInsnKind::Cpuid) {
        auto* i32_ty = ir.getInt32Ty();
        auto* ret_ty = llvm::StructType::get(*ctx_, {i32_ty, i32_ty, i32_ty, i32_ty});
        auto* fn_ty = llvm::FunctionType::get(ret_ty, {i32_ty, i32_ty}, false);
        auto cpuid_fn = mod_->getOrInsertFunction("karyo.x86.cpuid", fn_ty);

        auto load_low32 = [&](const char* rname) -> llvm::Value* {
          auto [off, _] = reg_by_name_.at(rname);
          if (s.st.reg_known.known(off, 4)) {
            return llvm::ConstantInt::get(*ctx_, load_le_apint(s.st.regs.data() + off, 4));
          }
          return ir.CreateLoad(i32_ty, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
        };
        auto store_zext32 = [&](const char* rname, llvm::Value* v32) {
          auto [off, sz] = reg_by_name_.at(rname);
          erase_overlapping_twoval(s.st.reg_twoval, off, sz);
          erase_overlapping_range(s.st.reg_iat_slot, off, sz);
          s.st.reg_known.mark(off, sz, false);
          invalidate_reg_cache(s, off, sz);
          llvm::Value* ext = (sz == 8) ? ir.CreateZExt(v32, ir.getInt64Ty()) : v32;
          s.reg_ssa_cache[off] = {sz, ext};
          ir.CreateStore(ext, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
        };

        llvm::Value* res = ir.CreateCall(cpuid_fn, {load_low32(arch_ == Arch::X86_64 ? "RAX" : "EAX"),
                                                    load_low32(arch_ == Arch::X86_64 ? "RCX" : "ECX")});
        store_zext32(arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateExtractValue(res, 0));
        store_zext32(arch_ == Arch::X86_64 ? "RBX" : "EBX", ir.CreateExtractValue(res, 1));
        store_zext32(arch_ == Arch::X86_64 ? "RCX" : "ECX", ir.CreateExtractValue(res, 2));
        store_zext32(arch_ == Arch::X86_64 ? "RDX" : "EDX", ir.CreateExtractValue(res, 3));
        continue;
      }

      if (cinsn.special == SpecialInsnKind::Rdtsc || cinsn.special == SpecialInsnKind::Rdtscp) {
        auto store_zext32 = [&](const char* rname, llvm::Value* v32) {
          auto [off, sz] = reg_by_name_.at(rname);
          erase_overlapping_twoval(s.st.reg_twoval, off, sz);
          erase_overlapping_range(s.st.reg_iat_slot, off, sz);
          s.st.reg_known.mark(off, sz, false);
          invalidate_reg_cache(s, off, sz);
          llvm::Value* ext = (sz == 8) ? ir.CreateZExt(v32, ir.getInt64Ty()) : v32;
          s.reg_ssa_cache[off] = {sz, ext};
          ir.CreateStore(ext, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
        };
        if (cinsn.special == SpecialInsnKind::Rdtsc) {
          auto* fn_ty = llvm::FunctionType::get(ir.getInt64Ty(), {}, false);
          auto tsc_fn = mod_->getOrInsertFunction("karyo.x86.rdtsc", fn_ty);
          llvm::Value* tsc = ir.CreateCall(tsc_fn, {});
          store_zext32(arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateTrunc(tsc, ir.getInt32Ty()));
          store_zext32(arch_ == Arch::X86_64 ? "RDX" : "EDX", ir.CreateTrunc(ir.CreateLShr(tsc, 32), ir.getInt32Ty()));
        } else {
          auto* i32_ty = ir.getInt32Ty();
          auto* ret_ty = llvm::StructType::get(*ctx_, {i32_ty, i32_ty, i32_ty});
          auto* fn_ty = llvm::FunctionType::get(ret_ty, {}, false);
          auto tscp_fn = mod_->getOrInsertFunction("karyo.x86.rdtscp", fn_ty);
          llvm::Value* res = ir.CreateCall(tscp_fn, {});
          store_zext32(arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateExtractValue(res, 0));
          store_zext32(arch_ == Arch::X86_64 ? "RDX" : "EDX", ir.CreateExtractValue(res, 1));
          store_zext32(arch_ == Arch::X86_64 ? "RCX" : "ECX", ir.CreateExtractValue(res, 2));
        }
        continue;
      }

      if (cinsn.special == SpecialInsnKind::SysInsn) {
        auto* fn_ty = llvm::FunctionType::get(iptr_ty, {iptr_ty}, false);
        auto sys_fn = mod_->getOrInsertFunction("karyo.x86.sys_insn", fn_ty);
        ir.CreateCall(sys_fn, {llvm::ConstantInt::get(iptr_ty, cinsn.dis.va)});
        s.mem_ssa_cache.clear();
        s.st.mem_twoval.clear();
        s.st.mem_iat_slot.clear();
        invalidate_writable_image(s.st);
        const uint64_t clobber_site_id = next_clobber_site_id_++;
        for (const auto& opnd : cinsn.dis.operands) {
          if (opnd.type == "reg" && (opnd.access == "write" || opnd.access == "readwrite")) {
            std::string rname = to_upper_ascii(opnd.reg);
            if (rname == "RFLAGS" || rname == "EFLAGS" || rname == "FLAGS") {
              for (const char* fl : kX86CoreStatusFlags) {
                auto fit = reg_by_name_.find(fl);
                if (fit == reg_by_name_.end()) continue;
                auto [foff, fsz] = fit->second;
                erase_overlapping_twoval(s.st.reg_twoval, foff, fsz);
                s.st.reg_known.mark(foff, fsz, false);
                invalidate_reg_cache(s, foff, fsz);
                llvm::Value* fval = emit_clobber_reg_value(foff, fsz, clobber_site_id, ir);
                s.reg_ssa_cache[foff] = {fsz, fval};
                ir.CreateStore(fval, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(foff)));
              }
              continue;
            }
            auto rit = reg_by_name_.find(rname);
            if (rit != reg_by_name_.end()) {
              auto [off, sz] = rit->second;
              if (arch_ == Arch::X86_64 && sz == 4 && gpr64_compact_offs_.contains(off)) {
                // 32-bit GPR writes in x86-64 zero-extend into the full 64-bit register.
                erase_overlapping_twoval(s.st.reg_twoval, off, 8);
                erase_overlapping_range(s.st.reg_iat_slot, off, 8);
                s.st.reg_known.mark(off, 8, false);
                invalidate_reg_cache(s, off, 8);
                llvm::Value* lo32 = emit_clobber_reg_value(off, 4, next_clobber_site_id_++, ir);
                llvm::Value* ext64 = ir.CreateZExt(lo32, ir.getInt64Ty());
                s.reg_ssa_cache[off] = {8, ext64};
                ir.CreateStore(ext64, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
              } else {
                erase_overlapping_twoval(s.st.reg_twoval, off, sz);
                erase_overlapping_range(s.st.reg_iat_slot, off, sz);
                s.st.reg_known.mark(off, sz, false);
                invalidate_reg_cache(s, off, sz);
                if (sz > 0 && sz <= 16) {
                  llvm::Value* val = emit_clobber_reg_value(off, sz, next_clobber_site_id_++, ir);
                  s.reg_ssa_cache[off] = {sz, val};
                  ir.CreateStore(val, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
                } else if (sz > 16) {
                  for (uint32_t c = 0; c < sz; c += 16) {
                    uint32_t chunk = std::min<uint32_t>(16, sz - c);
                    llvm::Value* val = emit_clobber_reg_value(off + c, chunk, next_clobber_site_id_++, ir);
                    ir.CreateStore(val, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off + c)));
                  }
                }
              }
            }
          }
        }
        continue;
      }

      const auto& ops = cinsn.pcode.ops;
      for (; s.op_idx < ops.size(); ++s.op_idx) {
        const PCodeOp& op = ops[s.op_idx];
        auto opc = static_cast<ghidra::OpCode>(op.opcode);

        auto read_rhs = [&](const SymVal& lhs) -> SymVal {
          return op.inputs[1] == op.inputs[0] ? lhs : read_vn(op.inputs[1]);
        };

        auto open_twoval_origin = [&](ExecStep& step, VA pc, uint32_t op_idx) -> uint64_t {
          auto [it, inserted] = twoval_site_origins_.emplace(std::make_pair(pc, op_idx), next_twoval_origin_id_);
          if (inserted) ++next_twoval_origin_id_;
          const uint64_t oid = it->second;
          for (auto& [off, ent] : step.st.reg_twoval) {
            if (ent.second.origin_id == oid) ent.second = ent.second.strip_origin();
          }
          for (auto& [va, ent] : step.st.mem_twoval) {
            if (ent.second.origin_id == oid) ent.second = ent.second.strip_origin();
          }
          for (auto& [ukey, sv] : step.uniques) {
            if (sv.twoval && sv.twoval->origin_id == oid) sv.twoval = sv.twoval->strip_origin();
          }
          return oid;
        };

        auto pin_twoval_origin = [&](ExecStep& fs, llvm::BasicBlock* bb, uint64_t oid, bool outcome) {
          if (oid == 0) return;
          llvm::IRBuilder<> pir(bb);
          auto idx_rip = reg_by_name_.find(ip_reg_name(arch_));

          std::vector<std::tuple<uint32_t, uint32_t, TwoVal>> reg_pins;
          for (auto it = fs.st.reg_twoval.begin(); it != fs.st.reg_twoval.end();) {
            if (it->second.second.origin_id == oid) {
              reg_pins.emplace_back(it->first, it->second.first, it->second.second);
              it = fs.st.reg_twoval.erase(it);
            } else {
              ++it;
            }
          }
          for (const auto& [coff, sz, tv] : reg_pins) {
            uint64_t c = tv.val_for(outcome);
            llvm::APInt cv(sz * 8, c);
            store_le_apint(fs.st.regs.data() + coff, cv, sz);
            fs.st.reg_known.mark(coff, sz, true);
            if (opts_.fresh_stack) {
              bool is_stk = (sz == ptr_bytes_ && is_local_stack_va(c));
              fs.st.reg_stack_taint.mark(coff, sz, is_stk);
            }
            invalidate_reg_cache(fs, coff, sz);
            if (idx_rip == reg_by_name_.end() || coff != idx_rip->second.first) {
              auto* gep = pir.CreateInBoundsGEP(pir.getInt8Ty(), out_regs_, pir.getInt64(coff));
              pir.CreateStore(llvm::ConstantInt::get(*ctx_, cv), gep);
            }
          }

          std::vector<std::tuple<VA, uint32_t, TwoVal>> mem_pins;
          for (auto it = fs.st.mem_twoval.begin(); it != fs.st.mem_twoval.end();) {
            if (it->second.second.origin_id == oid) {
              mem_pins.emplace_back(it->first, it->second.first, it->second.second);
              it = fs.st.mem_twoval.erase(it);
            } else {
              ++it;
            }
          }
          for (const auto& [va, sz, tv] : mem_pins) {
            uint64_t c = tv.val_for(outcome);
            for (uint32_t b = 0; b < sz; ++b) {
              fs.st.mem_ov.set(va + b, static_cast<uint8_t>((c >> (b * 8)) & 0xFFULL));
            }
            invalidate_mem_cache(fs, va, sz);
          }

          for (auto& [ukey, sv] : fs.uniques) {
            if (!sv.cval && sv.twoval && sv.twoval->origin_id == oid) {
              unsigned bw = sv.ir->getType()->getIntegerBitWidth();
              llvm::APInt cv(bw, sv.twoval->val_for(outcome));
              sv = SymVal{llvm::ConstantInt::get(*ctx_, cv), cv};
            }
          }
        };

        auto eval_bin = [&](auto ap_fn) {
          SymVal a = read_vn(op.inputs[0]);
          unsigned bw = a.ir->getType()->getIntegerBitWidth();
          SymVal b = coerce_sv(read_rhs(a), bw);
          if (a.cval && b.cval) {
            llvm::APInt r = ap_fn(*a.cval, *b.cval);
            write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            return;
          }
          if ((opc == ghidra::CPUI_INT_XOR || opc == ghidra::CPUI_INT_SUB) && a.ir == b.ir) {
            llvm::APInt z(bw, 0);
            write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
            return;
          }
          // Sound absorbing & identity algebraic folds so dead/cancelled symbolic values
          // (e.g. `0 & sym_CF`, `sym | ~0`, `0 * sym`, `sym + 0`) stay concrete instead of
          // polluting downstream registers, flags, and memory addresses.
          if (opc == ghidra::CPUI_INT_AND) {
            if ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero())) {
              llvm::APInt z(bw, 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
              return;
            }
            if ((a.cval && a.cval->isAllOnes()) || a.ir == b.ir) {
              write_vn(*op.output, b);
              return;
            }
            if (b.cval && b.cval->isAllOnes()) {
              write_vn(*op.output, a);
              return;
            }
          } else if (opc == ghidra::CPUI_INT_OR) {
            if ((a.cval && a.cval->isAllOnes()) || (b.cval && b.cval->isAllOnes())) {
              llvm::APInt ones = llvm::APInt::getAllOnes(bw);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, ones), ones});
              return;
            }
            if ((a.cval && a.cval->isZero()) || a.ir == b.ir) {
              write_vn(*op.output, b);
              return;
            }
            if (b.cval && b.cval->isZero()) {
              write_vn(*op.output, a);
              return;
            }
          } else if (opc == ghidra::CPUI_INT_MULT) {
            if ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero())) {
              llvm::APInt z(bw, 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
              return;
            }
            if (a.cval && a.cval->isOne()) {
              write_vn(*op.output, b);
              return;
            }
            if (b.cval && b.cval->isOne()) {
              write_vn(*op.output, a);
              return;
            }
          } else if (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_XOR) {
            if (a.cval && a.cval->isZero()) {
              write_vn(*op.output, b);
              return;
            }
            if (b.cval && b.cval->isZero()) {
              write_vn(*op.output, a);
              return;
            }
          } else if (opc == ghidra::CPUI_INT_SUB) {
            if (b.cval && b.cval->isZero()) {
              write_vn(*op.output, a);
              return;
            }
          }
          // TwoVal propagation through binary operations (correlated origin-tracking abstract domain)
          std::optional<TwoVal> out_tv;
          if (bw <= 64) {
            bool collapsed = false;
            llvm::APInt collapsed_val(bw, 0);
            auto eval_tv_pair = [&](const llvm::APInt& x0, const llvm::APInt& y0, const llvm::APInt& x1,
                                    const llvm::APInt& y1, uint64_t oid) {
              llvm::APInt r0 = ap_fn(x0, y0);
              llvm::APInt r1 = ap_fn(x1, y1);
              if (r0 == r1) {
                collapsed = true;
                collapsed_val = r0;
              } else {
                out_tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, oid);
              }
            };
            if (a.twoval && b.cval) {
              eval_tv_pair(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval, llvm::APInt(bw, a.twoval->val_for(true)),
                           *b.cval, a.twoval->origin_id);
            } else if (a.cval && b.twoval) {
              eval_tv_pair(*a.cval, llvm::APInt(bw, b.twoval->val_for(false)), *a.cval,
                           llvm::APInt(bw, b.twoval->val_for(true)), b.twoval->origin_id);
            } else if (a.twoval && b.twoval && a.twoval->origin_id != 0 && a.twoval->origin_id == b.twoval->origin_id) {
              eval_tv_pair(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(bw, b.twoval->val_for(false)),
                           llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, b.twoval->val_for(true)),
                           a.twoval->origin_id);
            } else if (a.twoval && b.twoval && a.ir == b.ir) {
              eval_tv_pair(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(bw, a.twoval->val_for(false)),
                           llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, a.twoval->val_for(true)),
                           a.twoval->origin_id);
            } else if (a.twoval && b.twoval &&
                       (opc == ghidra::CPUI_INT_OR || opc == ghidra::CPUI_INT_AND || opc == ghidra::CPUI_INT_XOR ||
                        opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB || opc == ghidra::CPUI_INT_MULT ||
                        opc == ghidra::CPUI_INT_LEFT || opc == ghidra::CPUI_INT_RIGHT ||
                        opc == ghidra::CPUI_INT_SRIGHT || opc == ghidra::CPUI_INT_EQUAL ||
                        opc == ghidra::CPUI_INT_NOTEQUAL || opc == ghidra::CPUI_INT_LESS ||
                        opc == ghidra::CPUI_INT_SLESS || opc == ghidra::CPUI_INT_LESSEQUAL ||
                        opc == ghidra::CPUI_INT_SLESSEQUAL)) {
              const llvm::APInt a0(bw, a.twoval->v0), a1(bw, a.twoval->v1);
              const llvm::APInt b0(bw, b.twoval->v0), b1(bw, b.twoval->v1);
              const llvm::APInt combos[4] = {ap_fn(a0, b0), ap_fn(a0, b1), ap_fn(a1, b0), ap_fn(a1, b1)};
              llvm::SmallVector<llvm::APInt, 4> distinct;
              for (const auto& c : combos) {
                if (std::find(distinct.begin(), distinct.end(), c) == distinct.end()) distinct.push_back(c);
              }
              if (distinct.size() == 1) {
                collapsed = true;
                collapsed_val = distinct[0];
              } else if (distinct.size() == 2) {
                out_tv = make_twoval_opt(distinct[0].getZExtValue(), distinct[1].getZExtValue(), bw, 0);
              }
            } else if (opc == ghidra::CPUI_INT_AND) {
              if (a.cval && a.cval->popcount() == 1) {
                uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                out_tv = make_twoval_opt(0, a.cval->getZExtValue(), bw, oid);
              } else if (b.cval && b.cval->popcount() == 1) {
                uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                out_tv = make_twoval_opt(0, b.cval->getZExtValue(), bw, oid);
              }
            } else if (opc == ghidra::CPUI_INT_OR) {
              if (a.cval && (~(*a.cval)).popcount() == 1) {
                uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                out_tv = make_twoval_opt(a.cval->getZExtValue(), llvm::APInt::getAllOnes(bw).getZExtValue(), bw, oid);
              } else if (b.cval && (~(*b.cval)).popcount() == 1) {
                uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                out_tv = make_twoval_opt(b.cval->getZExtValue(), llvm::APInt::getAllOnes(bw).getZExtValue(), bw, oid);
              }
            }
            if (collapsed) {
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, collapsed_val), collapsed_val});
              return;
            }
          }
          // Online LLVM algebraic simplification (cancels `X ^ (A ^ X) -> A`, `(X + A) - X -> A`,
          // `(X ^ A) ^ A -> X`, etc. while building symbolic values, recovering `cval` immediately).
          unsigned llvm_bin_opc = 0;
          if (opc == ghidra::CPUI_INT_ADD) llvm_bin_opc = llvm::Instruction::Add;
          else if (opc == ghidra::CPUI_INT_SUB) llvm_bin_opc = llvm::Instruction::Sub;
          else if (opc == ghidra::CPUI_INT_XOR) llvm_bin_opc = llvm::Instruction::Xor;
          else if (opc == ghidra::CPUI_INT_AND) llvm_bin_opc = llvm::Instruction::And;
          else if (opc == ghidra::CPUI_INT_OR) llvm_bin_opc = llvm::Instruction::Or;
          if (llvm_bin_opc != 0) {
            if (llvm::Value* simp = llvm::simplifyBinOp(static_cast<llvm::Instruction::BinaryOps>(llvm_bin_opc), a.ir,
                                                        b.ir, mod_->getDataLayout())) {
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(simp)) {
                write_vn(*op.output, SymVal{ci, ci->getValue()});
                return;
              }
              write_vn(*op.output, SymVal{simp, std::nullopt, out_tv});
              return;
            }
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
          write_vn(*op.output, SymVal{res, std::nullopt, out_tv});
        };

        auto eval_cmp = [&](llvm::CmpInst::Predicate pred) {
          SymVal a = read_vn(op.inputs[0]);
          unsigned bw = a.ir->getType()->getIntegerBitWidth();
          SymVal b = coerce_sv(read_rhs(a), bw);
          unsigned out_bits = op.output->size * 8;
          if (a.cval && b.cval) {
            bool r = llvm::ICmpInst::compare(*a.cval, *b.cval, pred);
            llvm::APInt rv(out_bits, r ? 1 : 0);
            write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
            return;
          }
          if (a.ir == b.ir) {
            bool r =
                (pred == llvm::CmpInst::ICMP_EQ || pred == llvm::CmpInst::ICMP_ULE || pred == llvm::CmpInst::ICMP_SLE);
            llvm::APInt rv(out_bits, r ? 1 : 0);
            write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
            return;
          }
          if ((pred == llvm::CmpInst::ICMP_ULT && b.cval && b.cval->isZero()) ||
              (pred == llvm::CmpInst::ICMP_ULE && a.cval && a.cval->isZero())) {
            bool r = (pred == llvm::CmpInst::ICMP_ULE);
            llvm::APInt rv(out_bits, r ? 1 : 0);
            write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
            return;
          }
          std::optional<TwoVal> out_tv;
          if (bw <= 64) {
            auto eval_cmp_tv = [&](const llvm::APInt& x0, const llvm::APInt& y0, const llvm::APInt& x1,
                                   const llvm::APInt& y1, uint64_t oid) -> bool {
              uint64_t r0 = llvm::ICmpInst::compare(x0, y0, pred) ? 1ULL : 0ULL;
              uint64_t r1 = llvm::ICmpInst::compare(x1, y1, pred) ? 1ULL : 0ULL;
              if (r0 == r1) {
                llvm::APInt rv(out_bits, r0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
                return true;
              }
              out_tv = make_twoval_opt(r0, r1, out_bits, oid);
              return false;
            };
            if (a.twoval && b.cval) {
              if (eval_cmp_tv(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval,
                              llvm::APInt(bw, a.twoval->val_for(true)), *b.cval, a.twoval->origin_id)) {
                return;
              }
            } else if (a.cval && b.twoval) {
              if (eval_cmp_tv(*a.cval, llvm::APInt(bw, b.twoval->val_for(false)), *a.cval,
                              llvm::APInt(bw, b.twoval->val_for(true)), b.twoval->origin_id)) {
                return;
              }
            } else if (a.twoval && b.twoval && a.twoval->origin_id != 0 && a.twoval->origin_id == b.twoval->origin_id) {
              if (eval_cmp_tv(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(bw, b.twoval->val_for(false)),
                              llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, b.twoval->val_for(true)),
                              a.twoval->origin_id)) {
                return;
              }
            }
          }
          if (!out_tv) {
            uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
            out_tv = make_twoval_opt(0, 1, out_bits, oid);
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
          write_vn(*op.output, SymVal{res, std::nullopt, out_tv});
        };

        switch (opc) {
          case ghidra::CPUI_COPY:
            write_vn(*op.output, read_vn(op.inputs[0]));
            break;

          case ghidra::CPUI_LOAD: {
            SymVal addr = coerce_sv(read_vn(op.inputs[1]), ptr_bits_);
            if (!addr.cval && addr.twoval &&
                (opts_.fork_on_setcc || in_va_ranges(nk.addr, opts_.call_boundary.vm_ranges))) {
              uint64_t fork_oid = addr.twoval->origin_id;
              VA va0 = addr.twoval->val_for(false);
              VA va1 = addr.twoval->val_for(true);
              llvm::APInt val0, val1;
              if (read_concrete_mem(va0, op.output->size, s.st, val0) &&
                  read_concrete_mem(va1, op.output->size, s.st, val1)) {
                if (val0 == val1) {
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, val0), val0});
                  break;
                }
                // Branchless 2-way concrete table load:
                // fork cleanly into concrete `val0` (addr == va0) and `val1` (addr == va1),
                // pinning all state values sharing `fork_oid` on each arm.
                llvm::Value* cond_i1 = ir.CreateICmpEQ(addr.ir, llvm::ConstantInt::get(addr.ir->getType(), va1));
                auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
                auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
                node_fork_bbs_[nk].push_back(t_bb);
                node_fork_bbs_[nk].push_back(f_bb);
                ir.CreateCondBr(cond_i1, t_bb, f_bb);

                auto write_fork_out = [&](ExecStep& fs, llvm::BasicBlock* bb, const llvm::APInt& cv) {
                  llvm::IRBuilder<> fir(bb);
                  SymVal sv{llvm::ConstantInt::get(*ctx_, cv), cv};
                  if (op.output->space == VarnodeSpace::Unique) {
                    uint64_t key = (op.output->offset << 8) | (op.output->size & 0xFF);
                    fs.uniques[key] = sv;
                  } else if (op.output->space == VarnodeSpace::Register) {
                    uint32_t coff = resolve_reg_compact_off(op.output->offset, op.output->size);
                    erase_overlapping_twoval(fs.st.reg_twoval, coff, op.output->size);
                    erase_overlapping_range(fs.st.reg_iat_slot, coff, op.output->size);
                    store_le_apint(fs.st.regs.data() + coff, cv, op.output->size);
                    fs.st.reg_known.mark(coff, op.output->size, true);
                    invalidate_reg_cache(fs, coff, op.output->size);
                    fs.reg_ssa_cache[coff] = {op.output->size, sv.ir};
                    auto* gep = fir.CreateInBoundsGEP(fir.getInt8Ty(), out_regs_, fir.getInt64(coff));
                    fir.CreateStore(sv.ir, gep);
                    const bool is_gpr64_base = gpr64_compact_offs_.contains(coff);
                    const SubRegWritePlan wr_plan = plan_subreg_write(
                        arch_, is_gpr64_base, is_gpr64_base ? 8u : op.output->size, 0u, op.output->size);
                    if (wr_plan.policy == SubRegWritePolicy::ZeroExtendFull) {
                      const uint32_t hi_off = coff + wr_plan.zero_hi_byte_offset;
                      const uint32_t hi_sz = wr_plan.zero_hi_bytes;
                      std::memset(fs.st.regs.data() + hi_off, 0, hi_sz);
                      fs.st.reg_known.mark(hi_off, hi_sz, true);
                      erase_overlapping_twoval(fs.st.reg_twoval, hi_off, hi_sz);
                      erase_overlapping_range(fs.st.reg_iat_slot, hi_off, hi_sz);
                      invalidate_reg_cache(fs, hi_off, hi_sz);
                      auto* gep_hi = fir.CreateInBoundsGEP(fir.getInt8Ty(), out_regs_, fir.getInt64(hi_off));
                      fir.CreateStore(llvm::ConstantInt::get(llvm::Type::getIntNTy(*ctx_, hi_sz * 8), 0), gep_hi);
                    }
                  }
                };

                ExecStep ft = s;
                ft.dst_bb = t_bb;
                ft.reg_ssa_cache.clear();
                ft.op_idx = s.op_idx + 1;
                ft.st.branch_tag = 1;
                pin_twoval_origin(ft, t_bb, fork_oid, /*outcome=*/true);
                write_fork_out(ft, t_bb, val1);

                ExecStep ff = std::move(s);
                ff.dst_bb = f_bb;
                ff.reg_ssa_cache.clear();
                ff.op_idx += 1;
                ff.st.branch_tag = 2;
                pin_twoval_origin(ff, f_bb, fork_oid, /*outcome=*/false);
                write_fork_out(ff, f_bb, val0);

                stack.push_back(std::move(ff));
                stack.push_back(std::move(ft));
                forked_or_terminated = true;
                break;
              }
            }
            write_vn(*op.output, mem_load(addr, op.output->size));
            break;
          }

          case ghidra::CPUI_STORE: {
            SymVal addr = coerce_sv(read_vn(op.inputs[1]), ptr_bits_);
            SymVal val = read_vn(op.inputs[2]);
            mem_store(addr, val, op.inputs[2].size);
            break;
          }

          case ghidra::CPUI_INT_ADD:
            eval_bin([](const auto& a, const auto& b) { return a + b; });
            break;
          case ghidra::CPUI_INT_SUB:
            eval_bin([](const auto& a, const auto& b) { return a - b; });
            break;
          case ghidra::CPUI_INT_MULT:
            eval_bin([](const auto& a, const auto& b) { return a * b; });
            break;
          case ghidra::CPUI_INT_DIV:
          case ghidra::CPUI_INT_SDIV:
          case ghidra::CPUI_INT_REM:
          case ghidra::CPUI_INT_SREM: {
            SymVal a = read_vn(op.inputs[0]);
            unsigned bw = a.ir->getType()->getIntegerBitWidth();
            SymVal b = coerce_sv(read_rhs(a), bw);
            if (a.cval && b.cval) {
              bool is_signed = (opc == ghidra::CPUI_INT_SDIV || opc == ghidra::CPUI_INT_SREM);
              bool defined = is_signed ? is_sdiv_defined(*a.cval, *b.cval) : is_udiv_defined(*b.cval);
              if (defined) {
                llvm::APInt r = (opc == ghidra::CPUI_INT_DIV)    ? a.cval->udiv(*b.cval)
                                : (opc == ghidra::CPUI_INT_SDIV) ? a.cval->sdiv(*b.cval)
                                : (opc == ghidra::CPUI_INT_REM)  ? a.cval->urem(*b.cval)
                                                                 : a.cval->srem(*b.cval);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                break;
              }
            }
            llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
            write_vn(*op.output, SymVal{res, std::nullopt});
            break;
          }
          case ghidra::CPUI_INT_AND:
            eval_bin([](const auto& a, const auto& b) { return a & b; });
            break;
          case ghidra::CPUI_INT_OR:
            eval_bin([](const auto& a, const auto& b) { return a | b; });
            break;
          case ghidra::CPUI_INT_XOR:
            eval_bin([](const auto& a, const auto& b) { return a ^ b; });
            break;
          case ghidra::CPUI_INT_LEFT:
          case ghidra::CPUI_INT_RIGHT:
          case ghidra::CPUI_INT_SRIGHT: {
            SymVal a = read_vn(op.inputs[0]);
            unsigned bw = a.ir->getType()->getIntegerBitWidth();
            SymVal b = coerce_sv(read_rhs(a), bw);
            auto eval_shift = [&](const llvm::APInt& lhs, const llvm::APInt& rhs) {
              if (opc == ghidra::CPUI_INT_LEFT) return eval_pcode_shl(lhs, rhs);
              if (opc == ghidra::CPUI_INT_RIGHT) return eval_pcode_lshr(lhs, rhs);
              return eval_pcode_ashr(lhs, rhs);
            };
            if (a.cval && b.cval) {
              llvm::APInt r = eval_shift(*a.cval, *b.cval);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else if (a.cval && (a.cval->isZero() || (opc == ghidra::CPUI_INT_SRIGHT && a.cval->isAllOnes()))) {
              write_vn(*op.output, a);
            } else if (b.cval) {
              if (opc != ghidra::CPUI_INT_SRIGHT && !is_shift_count_defined(*b.cval, bw)) {
                llvm::APInt z(bw, 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
              } else if (b.cval->isZero()) {
                write_vn(*op.output, a);
              } else {
                std::optional<TwoVal> tv;
                if (a.twoval && bw <= 64) {
                  llvm::APInt r0 = eval_shift(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval);
                  llvm::APInt r1 = eval_shift(llvm::APInt(bw, a.twoval->val_for(true)), *b.cval);
                  if (r0 == r1) {
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                    break;
                  }
                  tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, a.twoval->origin_id);
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
                write_vn(*op.output, SymVal{res, std::nullopt, tv});
              }
            } else {
              std::optional<TwoVal> tv;
              if (bw <= 64) {
                if (a.cval && b.twoval) {
                  llvm::APInt r0 = eval_shift(*a.cval, llvm::APInt(bw, b.twoval->val_for(false)));
                  llvm::APInt r1 = eval_shift(*a.cval, llvm::APInt(bw, b.twoval->val_for(true)));
                  if (r0 == r1) {
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                    break;
                  }
                  tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, b.twoval->origin_id);
                } else if (a.twoval && b.twoval && a.twoval->origin_id != 0 &&
                           a.twoval->origin_id == b.twoval->origin_id) {
                  llvm::APInt r0 =
                      eval_shift(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(bw, b.twoval->val_for(false)));
                  llvm::APInt r1 =
                      eval_shift(llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, b.twoval->val_for(true)));
                  if (r0 == r1) {
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                    break;
                  }
                  tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, a.twoval->origin_id);
                }
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
              write_vn(*op.output, SymVal{res, std::nullopt, tv});
            }
            break;
          }
          case ghidra::CPUI_INT_2COMP:
          case ghidra::CPUI_INT_NEGATE: {
            SymVal a = read_vn(op.inputs[0]);
            if (a.cval) {
              llvm::APInt r = (opc == ghidra::CPUI_INT_2COMP) ? -(*a.cval) : ~(*a.cval);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              unsigned bw = a.ir->getType()->getIntegerBitWidth();
              std::optional<TwoVal> tv;
              if (a.twoval && bw <= 64) {
                uint64_t r0 = (opc == ghidra::CPUI_INT_2COMP) ? -a.twoval->val_for(false) : ~a.twoval->val_for(false);
                uint64_t r1 = (opc == ghidra::CPUI_INT_2COMP) ? -a.twoval->val_for(true) : ~a.twoval->val_for(true);
                tv = make_twoval_opt(r0, r1, bw, a.twoval->origin_id);
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir}, op.output->size);
              write_vn(*op.output, SymVal{res, std::nullopt, tv});
            }
            break;
          }
          case ghidra::CPUI_INT_ZEXT: {
            write_vn(*op.output, coerce_sv(read_vn(op.inputs[0]), op.output->size * 8));
            break;
          }
          case ghidra::CPUI_INT_SEXT: {
            SymVal a = read_vn(op.inputs[0]);
            unsigned out_bits = op.output->size * 8;
            if (a.cval) {
              llvm::APInt r = a.cval->sextOrTrunc(out_bits);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              std::optional<TwoVal> tv;
              if (a.twoval && out_bits <= 64) {
                unsigned sb = a.twoval->bits;
                llvm::APInt r0 = llvm::APInt(sb, a.twoval->val_for(false)).sextOrTrunc(out_bits);
                llvm::APInt r1 = llvm::APInt(sb, a.twoval->val_for(true)).sextOrTrunc(out_bits);
                if (r0 == r1) {
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                  break;
                }
                tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), out_bits, a.twoval->origin_id);
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir}, op.output->size);
              write_vn(*op.output, SymVal{res, std::nullopt, tv});
            }
            break;
          }

          case ghidra::CPUI_INT_EQUAL:
            eval_cmp(llvm::CmpInst::ICMP_EQ);
            break;
          case ghidra::CPUI_INT_NOTEQUAL:
            eval_cmp(llvm::CmpInst::ICMP_NE);
            break;
          case ghidra::CPUI_INT_LESS:
            eval_cmp(llvm::CmpInst::ICMP_ULT);
            break;
          case ghidra::CPUI_INT_LESSEQUAL:
            eval_cmp(llvm::CmpInst::ICMP_ULE);
            break;
          case ghidra::CPUI_INT_SLESS:
            eval_cmp(llvm::CmpInst::ICMP_SLT);
            break;
          case ghidra::CPUI_INT_SLESSEQUAL:
            eval_cmp(llvm::CmpInst::ICMP_SLE);
            break;

          case ghidra::CPUI_INT_CARRY:
          case ghidra::CPUI_INT_SCARRY:
          case ghidra::CPUI_INT_SBORROW: {
            SymVal a = read_vn(op.inputs[0]);
            unsigned bw = a.ir->getType()->getIntegerBitWidth();
            SymVal b = coerce_sv(read_rhs(a), bw);
            unsigned out_bits = op.output->size * 8;
            if (a.cval && b.cval) {
              bool ov = false;
              if (opc == ghidra::CPUI_INT_CARRY) (void)a.cval->uadd_ov(*b.cval, ov);
              else if (opc == ghidra::CPUI_INT_SCARRY) (void)a.cval->sadd_ov(*b.cval, ov);
              else (void)a.cval->ssub_ov(*b.cval, ov);
              llvm::APInt r(out_bits, ov ? 1 : 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else if (((opc == ghidra::CPUI_INT_CARRY || opc == ghidra::CPUI_INT_SCARRY) &&
                        ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero()))) ||
                       (opc == ghidra::CPUI_INT_SBORROW && ((b.cval && b.cval->isZero()) || a.ir == b.ir))) {
              llvm::APInt r(out_bits, 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
              write_vn(*op.output, SymVal{res, std::nullopt, make_twoval_opt(0, 1, out_bits, oid)});
            }
            break;
          }

          case ghidra::CPUI_BOOL_NEGATE: {
            SymVal a = read_vn(op.inputs[0]);
            unsigned out_bits = op.output->size * 8;
            if (a.cval) {
              llvm::APInt r(out_bits, a.cval->isZero() ? 1 : 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              std::optional<TwoVal> tv;
              if (a.twoval) {
                uint64_t r0 = (a.twoval->val_for(false) == 0) ? 1ULL : 0ULL;
                uint64_t r1 = (a.twoval->val_for(true) == 0) ? 1ULL : 0ULL;
                if (r0 == r1) {
                  llvm::APInt r(out_bits, r0);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                  break;
                }
                tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
              } else {
                uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                tv = make_twoval_opt(0, 1, out_bits, oid);
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir}, op.output->size);
              write_vn(*op.output, SymVal{res, std::nullopt, tv});
            }
            break;
          }

          case ghidra::CPUI_BOOL_AND:
          case ghidra::CPUI_BOOL_OR:
          case ghidra::CPUI_BOOL_XOR: {
            SymVal a = read_vn(op.inputs[0]);
            SymVal b = read_rhs(a);
            unsigned out_bits = op.output->size * 8;
            auto eval_bool_op = [&](bool ba, bool bb) -> uint64_t {
              bool br =
                  (opc == ghidra::CPUI_BOOL_AND) ? (ba && bb) : (opc == ghidra::CPUI_BOOL_OR ? (ba || bb) : (ba != bb));
              return br ? 1ULL : 0ULL;
            };
            if (a.cval && b.cval) {
              llvm::APInt r(out_bits, eval_bool_op(!a.cval->isZero(), !b.cval->isZero()));
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else if (opc == ghidra::CPUI_BOOL_AND && ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero()))) {
              llvm::APInt r(out_bits, 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else if (opc == ghidra::CPUI_BOOL_OR &&
                       ((a.cval && !a.cval->isZero()) || (b.cval && !b.cval->isZero()))) {
              llvm::APInt r(out_bits, 1);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else if (opc == ghidra::CPUI_BOOL_XOR && a.ir == b.ir) {
              llvm::APInt r(out_bits, 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              std::optional<TwoVal> tv;
              if (a.twoval && b.twoval && a.twoval->origin_id != 0 && a.twoval->origin_id == b.twoval->origin_id) {
                uint64_t r0 = eval_bool_op(a.twoval->val_for(false) != 0, b.twoval->val_for(false) != 0);
                uint64_t r1 = eval_bool_op(a.twoval->val_for(true) != 0, b.twoval->val_for(true) != 0);
                if (r0 == r1) {
                  llvm::APInt r(out_bits, r0);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                  break;
                }
                tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
              } else if (a.twoval && b.cval) {
                bool bb = !b.cval->isZero();
                uint64_t r0 = eval_bool_op(a.twoval->val_for(false) != 0, bb);
                uint64_t r1 = eval_bool_op(a.twoval->val_for(true) != 0, bb);
                if (r0 == r1) {
                  llvm::APInt r(out_bits, r0);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                  break;
                }
                tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
              } else if (a.cval && b.twoval) {
                bool ba = !a.cval->isZero();
                uint64_t r0 = eval_bool_op(ba, b.twoval->val_for(false) != 0);
                uint64_t r1 = eval_bool_op(ba, b.twoval->val_for(true) != 0);
                if (r0 == r1) {
                  llvm::APInt r(out_bits, r0);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                  break;
                }
                tv = make_twoval_opt(r0, r1, out_bits, b.twoval->origin_id);
              } else {
                uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                tv = make_twoval_opt(0, 1, out_bits, oid);
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
              write_vn(*op.output, SymVal{res, std::nullopt, tv});
            }
            break;
          }

          case ghidra::CPUI_SUBPIECE: {
            SymVal v = read_vn(op.inputs[0]);
            uint64_t low_byte = op.inputs[1].offset;
            uint32_t out_sz = op.output->size;
            unsigned out_bits = out_sz * 8;
            if (v.cval) {
              llvm::APInt shifted = (low_byte * 8 >= v.cval->getBitWidth())
                                        ? llvm::APInt(v.cval->getBitWidth(), 0)
                                        : v.cval->lshr(static_cast<unsigned>(low_byte * 8));
              llvm::APInt r = shifted.zextOrTrunc(out_bits);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              uint16_t pmask = 0;
              std::array<uint8_t, 16> pbytes{};
              unsigned v_bytes = v.ir->getType()->getIntegerBitWidth() / 8;
              if (out_sz > 0 && out_sz <= 16) {
                for (uint32_t b = 0; b < out_sz; ++b) {
                  uint64_t sb = low_byte + b;
                  if (sb >= v_bytes) {
                    pmask |= static_cast<uint16_t>(1u << b);
                    pbytes[b] = 0;
                  } else if (sb < 16 && ((v.partial_known_mask >> sb) & 1u)) {
                    pmask |= static_cast<uint16_t>(1u << b);
                    pbytes[b] = v.partial_bytes[sb];
                  }
                }
                uint16_t full_mask = (out_sz == 16) ? 0xFFFFu : static_cast<uint16_t>((1u << out_sz) - 1u);
                if (pmask == full_mask) {
                  llvm::APInt c = load_le_apint(pbytes.data(), out_sz);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, c), c});
                  break;
                }
              }
              std::optional<TwoVal> tv;
              if (v.twoval && out_bits <= 64) {
                uint64_t r0 = (low_byte * 8 >= 64) ? 0ULL : (v.twoval->val_for(false) >> (low_byte * 8));
                uint64_t r1 = (low_byte * 8 >= 64) ? 0ULL : (v.twoval->val_for(true) >> (low_byte * 8));
                r0 = twoval_mask(r0, out_bits);
                r1 = twoval_mask(r1, out_bits);
                if (r0 == r1) {
                  llvm::APInt c(out_bits, r0);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, c), c});
                  break;
                }
                tv = make_twoval_opt(r0, r1, out_bits, v.twoval->origin_id);
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {v.ir}, out_sz, low_byte);
              write_vn(*op.output, SymVal{res, std::nullopt, tv, pmask, pbytes});
            }
            break;
          }

          case ghidra::CPUI_PIECE: {
            SymVal hi = read_vn(op.inputs[0]);
            SymVal lo = read_rhs(hi);
            uint32_t out_sz = op.output->size;
            uint32_t lo_sz = op.inputs[1].size;
            uint32_t hi_sz = op.inputs[0].size;
            unsigned out_bits = out_sz * 8;
            unsigned shift_bits = lo_sz * 8;
            if (hi.cval && lo.cval) {
              llvm::APInt r = eval_pcode_piece(*hi.cval, *lo.cval, out_bits, shift_bits);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              uint16_t pmask = 0;
              std::array<uint8_t, 16> pbytes{};
              if (out_sz <= 16) {
                for (uint32_t b = 0; b < lo_sz && b < out_sz; ++b) {
                  if (lo.cval) {
                    pmask |= static_cast<uint16_t>(1u << b);
                    pbytes[b] = static_cast<uint8_t>(lo.cval->lshr(b * 8).trunc(8).getZExtValue());
                  } else if (b < 16 && ((lo.partial_known_mask >> b) & 1u)) {
                    pmask |= static_cast<uint16_t>(1u << b);
                    pbytes[b] = lo.partial_bytes[b];
                  }
                }
                for (uint32_t b = 0; b < hi_sz && (lo_sz + b) < out_sz; ++b) {
                  uint32_t dst_b = lo_sz + b;
                  if (hi.cval) {
                    pmask |= static_cast<uint16_t>(1u << dst_b);
                    pbytes[dst_b] = static_cast<uint8_t>(hi.cval->lshr(b * 8).trunc(8).getZExtValue());
                  } else if (b < 16 && ((hi.partial_known_mask >> b) & 1u)) {
                    pmask |= static_cast<uint16_t>(1u << dst_b);
                    pbytes[dst_b] = hi.partial_bytes[b];
                  }
                }
              }
              std::optional<TwoVal> tv;
              if (out_bits <= 64) {
                auto eval_piece_tv = [&](const llvm::APInt& h0, const llvm::APInt& l0, const llvm::APInt& h1,
                                         const llvm::APInt& l1, uint64_t oid) {
                  llvm::APInt r0 = eval_pcode_piece(h0, l0, out_bits, shift_bits);
                  llvm::APInt r1 = eval_pcode_piece(h1, l1, out_bits, shift_bits);
                  tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), out_bits, oid);
                };
                if (hi.cval && lo.twoval) {
                  eval_piece_tv(*hi.cval, llvm::APInt(lo_sz * 8, lo.twoval->val_for(false)), *hi.cval,
                                llvm::APInt(lo_sz * 8, lo.twoval->val_for(true)), lo.twoval->origin_id);
                } else if (hi.twoval && lo.cval) {
                  eval_piece_tv(llvm::APInt(hi_sz * 8, hi.twoval->val_for(false)), *lo.cval,
                                llvm::APInt(hi_sz * 8, hi.twoval->val_for(true)), *lo.cval, hi.twoval->origin_id);
                } else if (hi.twoval && lo.twoval && hi.twoval->origin_id != 0 &&
                           hi.twoval->origin_id == lo.twoval->origin_id) {
                  eval_piece_tv(llvm::APInt(hi_sz * 8, hi.twoval->val_for(false)),
                                llvm::APInt(lo_sz * 8, lo.twoval->val_for(false)),
                                llvm::APInt(hi_sz * 8, hi.twoval->val_for(true)),
                                llvm::APInt(lo_sz * 8, lo.twoval->val_for(true)), hi.twoval->origin_id);
                }
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {hi.ir, lo.ir}, out_sz, lo_sz);
              write_vn(*op.output, SymVal{res, std::nullopt, tv, pmask, pbytes});
            }
            break;
          }

          case ghidra::CPUI_POPCOUNT: {
            SymVal v = read_vn(op.inputs[0]);
            unsigned out_bits = op.output->size * 8;
            if (v.cval) {
              llvm::APInt r(out_bits, v.cval->popcount());
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              write_vn(*op.output,
                       SymVal{lower_pure_pcode_op(ir, *mod_, op.opcode, {v.ir}, op.output->size), std::nullopt});
            }
            break;
          }

          case ghidra::CPUI_LZCOUNT: {
            SymVal v = read_vn(op.inputs[0]);
            unsigned out_bits = op.output->size * 8;
            if (v.cval) {
              llvm::APInt r(out_bits, v.cval->countl_zero());
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
            } else {
              write_vn(*op.output,
                       SymVal{lower_pure_pcode_op(ir, *mod_, op.opcode, {v.ir}, op.output->size), std::nullopt});
            }
            break;
          }

          case ghidra::CPUI_BRANCH: {
            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
              if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
                if (static_cast<size_t>(tidx) <= s.op_idx) {
                  if (s.intra_forks_in_insn > 0 || ++s.intra_back_edges > 65536u) {
                    emit_unexplored_cap_leaf(nk, cinsn.dis.va, nk.vpc, "symbolic_intra_loop", ir);
                    forked_or_terminated = true;
                    break;
                  }
                }
                s.op_idx = static_cast<size_t>(tidx) - 1;  // loop will ++s.op_idx
                break;
              }
              if (static_cast<size_t>(tidx) >= ops.size()) {
                s.op_idx = ops.size();
                break;
              }
            }
            VA target = op.inputs[0].offset;
            if (target == insn_next_va && has_more_insns) {
              s.op_idx = ops.size();
              break;
            }
            llvm::APInt tap(ptr_bits_, target);
            handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                    /*is_call=*/false, nk, ir);
            forked_or_terminated = true;
            break;
          }

          case ghidra::CPUI_CBRANCH: {
            SymVal cond_sv = read_vn(op.inputs[1]);
            if (cond_sv.cval) {
              bool taken = !cond_sv.cval->isZero();
              if (!taken) break;
              if (op.inputs[0].space == VarnodeSpace::Const) {
                int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
                if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
                  if (static_cast<size_t>(tidx) <= s.op_idx) {
                    if (s.intra_forks_in_insn > 0 || ++s.intra_back_edges > 65536u) {
                      emit_unexplored_cap_leaf(nk, cinsn.dis.va, nk.vpc, "symbolic_intra_loop", ir);
                      forked_or_terminated = true;
                      break;
                    }
                  }
                  s.op_idx = static_cast<size_t>(tidx) - 1;
                  break;
                }
                s.op_idx = ops.size();
                break;
              }
              VA target = op.inputs[0].offset;
              if (target == insn_next_va && has_more_insns) {
                s.op_idx = ops.size();
                break;
              }
              llvm::APInt tap(ptr_bits_, target);
              handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                      /*is_call=*/false, nk, ir);
              forked_or_terminated = true;
              break;
            }

            // Symbolic branch condition -> fork execution frame cleanly!
            if (cf_deps) cf_deps->had_symbolic_branch = true;
            llvm::Value* cond_i1 = ir.CreateICmpNE(cond_sv.ir, llvm::ConstantInt::get(cond_sv.ir->getType(), 0));
            auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
            auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
            node_fork_bbs_[nk].push_back(t_bb);
            node_fork_bbs_[nk].push_back(f_bb);
            ir.CreateCondBr(cond_i1, t_bb, f_bb);

            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
              if (tidx >= 0 && static_cast<size_t>(tidx) <= s.op_idx) {
                // Backward intra-instruction P-Code loop (e.g. `REP MOVS`/`STOS`/`SCAS` with symbolic count):
                // do not unroll infinitely on `stack`; emit an explicit unexplored cap leaf on the taken back-edge.
                llvm::IRBuilder<> irt(t_bb);
                emit_unexplored_cap_leaf(nk, cinsn.dis.va, nk.vpc, "symbolic_intra_loop", irt);
                ExecStep ff = std::move(s);
                ff.dst_bb = f_bb;
                ff.reg_ssa_cache.clear();
                ff.op_idx += 1;
                ff.intra_forks_in_insn += 1;
                stack.push_back(std::move(ff));
              } else {
                ExecStep ft = s;
                ft.dst_bb = t_bb;
                ft.reg_ssa_cache.clear();
                ft.intra_forks_in_insn += 1;
                if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
                  ft.op_idx = static_cast<size_t>(tidx);
                } else {
                  ft.insn_idx = s.insn_idx + 1;
                  ft.op_idx = 0;
                  ft.intra_forks_in_insn = 0;
                  ft.intra_back_edges = 0;
                }
                ExecStep ff = std::move(s);
                ff.dst_bb = f_bb;
                ff.reg_ssa_cache.clear();
                ff.op_idx += 1;
                ff.intra_forks_in_insn += 1;
                stack.push_back(std::move(ff));
                stack.push_back(std::move(ft));
              }
            } else {
              VA target = op.inputs[0].offset;
              if (target == insn_next_va && has_more_insns) {
                // Intra-block conditional skip to next instruction (`CMOVcc`!)
                ExecStep ft = s;
                ft.dst_bb = t_bb;
                ft.reg_ssa_cache.clear();
                ft.insn_idx = s.insn_idx + 1;
                ft.op_idx = 0;

                ExecStep ff = std::move(s);
                ff.dst_bb = f_bb;
                ff.reg_ssa_cache.clear();
                ff.op_idx += 1;
                stack.push_back(std::move(ff));
                stack.push_back(std::move(ft));
              } else {
                // End-of-block conditional jump (`Jcc target` vs `insn_next_va`)
                llvm::IRBuilder<> irt(t_bb);
                llvm::APInt tap(ptr_bits_, target);
                ExecStep ft = s;
                ft.dst_bb = t_bb;
                ft.reg_ssa_cache.clear();
                handle_control_transfer(ft, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                        /*is_call=*/false, nk, irt);

                llvm::IRBuilder<> irf(f_bb);
                llvm::APInt fap(ptr_bits_, insn_next_va);
                ExecStep ff = std::move(s);
                ff.dst_bb = f_bb;
                ff.reg_ssa_cache.clear();
                handle_control_transfer(ff, SymVal{llvm::ConstantInt::get(*ctx_, fap), fap},
                                        /*is_call=*/false, nk, irf);
              }
            }
            forked_or_terminated = true;
            break;
          }

          case ghidra::CPUI_BRANCHIND: {
            SymVal target = coerce_sv(read_vn(op.inputs[0]), ptr_bits_);
            if (!target.cval && target.twoval) {
              uint64_t fork_oid = target.twoval->origin_id;
              VA va0 = target.twoval->val_for(false);
              VA va1 = target.twoval->val_for(true);
              llvm::Value* cond_i1 = ir.CreateICmpEQ(target.ir, llvm::ConstantInt::get(target.ir->getType(), va1));
              auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
              auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
              node_fork_bbs_[nk].push_back(t_bb);
              node_fork_bbs_[nk].push_back(f_bb);
              ir.CreateCondBr(cond_i1, t_bb, f_bb);

              llvm::IRBuilder<> irt(t_bb);
              llvm::APInt tap(ptr_bits_, va1);
              ExecStep ft = s;
              ft.dst_bb = t_bb;
              ft.reg_ssa_cache.clear();
              pin_twoval_origin(ft, t_bb, fork_oid, /*outcome=*/true);
              handle_control_transfer(ft, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                      /*is_call=*/false, nk, irt);

              llvm::IRBuilder<> irf(f_bb);
              llvm::APInt fap(ptr_bits_, va0);
              ExecStep ff = std::move(s);
              ff.dst_bb = f_bb;
              ff.reg_ssa_cache.clear();
              pin_twoval_origin(ff, f_bb, fork_oid, /*outcome=*/false);
              handle_control_transfer(ff, SymVal{llvm::ConstantInt::get(*ctx_, fap), fap},
                                      /*is_call=*/false, nk, irf);
              forked_or_terminated = true;
              break;
            }
            handle_control_transfer(s, target, /*is_call=*/false, nk, ir);
            forked_or_terminated = true;
            break;
          }

          case ghidra::CPUI_CALL: {
            // Note: SLEIGH's `CALL` already decremented RSP and stored `insn_next_va` at `[RSP]`!
            llvm::APInt tap(ptr_bits_, op.inputs[0].offset);
            handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                    /*is_call=*/true, nk, ir);
            forked_or_terminated = true;
            break;
          }

          case ghidra::CPUI_CALLIND: {
            // Note: SLEIGH's `CALLIND` already decremented RSP and stored `insn_next_va` at `[RSP]`!
            SymVal target = coerce_sv(read_vn(op.inputs[0]), ptr_bits_);
            handle_control_transfer(s, target, /*is_call=*/true, nk, ir);
            forked_or_terminated = true;
            break;
          }

          case ghidra::CPUI_RETURN: {
            // Note: SLEIGH's `RET` already popped `[RSP]` into `op.inputs[0]` (`RIP`/`EIP`) and
            // incremented `RSP` — so if `RET` transfers to an external API/helper (VMProtect 3.x
            // `push ret_stub; push api_va; ret` VMEXIT), `[RSP]` now holds `ret_stub` and
            // `[RSP+4]` holds `arg0`, matching `handle_control_transfer`!
            SymVal target = coerce_sv(read_vn(op.inputs[0]), ptr_bits_);

            // Record CPUI_RETURN & stack-balance telemetry
            ConcolicRetSite rs;
            rs.ret_va = cinsn.dis.va;
            rs.from_vpc = nk.vpc;
            if (auto sp_after = read_reg_u64(s.st, sp_reg_name_)) {
              uint64_t sp_before = *sp_after - ptr_bytes_;
              rs.rsp_at_ret = sp_before;
              if (opts_.fresh_stack) {
                rs.stack_top_delta = static_cast<int64_t>(sp_before - opts_.stack_top);
              }
            }
            if (target.cval) {
              VA tva = target.cval->getZExtValue();
              rs.target_va = tva;
              if (tva == opts_.sentinel_va) {
                rs.outcome = "vm_exit_sentinel";
              } else if (overlay_.is_mapped(tva, 1)) {
                rs.outcome = "internal_ret";
              } else {
                rs.outcome = "unmapped";
              }
            } else {
              rs.outcome = "symbolic_indirect";
              if (target.ir) {
                std::string prev;
                llvm::raw_string_ostream rso(prev);
                target.ir->print(rso);
                rso.flush();
                while (!prev.empty() && prev.front() == ' ')
                  prev.erase(prev.begin());
                if (prev.size() > 160) prev.resize(160);
                rs.target_expr_preview = std::move(prev);
              }
            }
            rep_.ret_sites.push_back(std::move(rs));

            if (target.cval && target.cval->getZExtValue() == opts_.sentinel_va) {
              ++rep_.vm_exits;
              ir.CreateRet(load_reg_arg(s, ret_reg_name_.c_str(), ir));
            } else if (!target.cval) {
              bool in_disp = in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges);
              handle_control_transfer(s, target, /*is_call=*/!in_disp, nk, ir);
            } else {
              handle_control_transfer(s, target, /*is_call=*/false, nk, ir);
            }
            forked_or_terminated = true;
            break;
          }

          case ghidra::CPUI_CALLOTHER: {
            uint32_t uidx = !op.inputs.empty() ? static_cast<uint32_t>(op.inputs[0].offset) : 0;
            std::string uname = sleigh_->userop_name(uidx);
            if (uname == "LOCK" || uname == "UNLOCK" || uname == "MFENCE" || uname == "SFENCE" || uname == "LFENCE" ||
                uname == "PAUSE") {
              break;
            }
            if (uname == "swi" && op.inputs.size() >= 2 && op.inputs[1].space == VarnodeSpace::Const &&
                op.inputs[1].offset == 0x29) {
              ++rep_.fastfails;
              llvm::Value* code_v = load_reg_arg(s, arch_ == Arch::X86_64 ? "RCX" : "ECX", ir);
              auto* ff_ty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty}, false);
              auto ff_fn = mod_->getOrInsertFunction("karyo.intrinsic.fastfail", ff_ty);
              if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ff_fn.getCallee())) {
                fdecl->setDoesNotReturn();
                fdecl->setDoesNotThrow();
              }
              auto* ff_call = ir.CreateCall(ff_fn, {code_v});
              ff_call->setDoesNotReturn();
              ir.CreateUnreachable();
              forked_or_terminated = true;
              break;
            }
            std::vector<llvm::Value*> args;
            std::vector<llvm::Type*> arg_tys;
            for (size_t k = 1; k < op.inputs.size(); ++k) {
              SymVal v = read_vn(op.inputs[k]);
              args.push_back(v.ir);
              arg_tys.push_back(v.ir->getType());
            }
            std::string intr_name = "karyo.intrinsic." + uname;
            llvm::Type* rty =
                op.output.has_value() ? llvm::Type::getIntNTy(*ctx_, op.output->size * 8) : ir.getVoidTy();
            auto* cty = llvm::FunctionType::get(rty, arg_tys, false);
            if (auto* existing = mod_->getFunction(intr_name); existing && existing->getFunctionType() != cty) {
              intr_name += ".r" + std::to_string(rty->isVoidTy() ? 0u : rty->getIntegerBitWidth());
              for (auto* at : arg_tys) {
                intr_name += "_a" + std::to_string(at->isIntegerTy() ? at->getIntegerBitWidth() : 0u);
              }
            }
            auto callee = mod_->getOrInsertFunction(intr_name, cty);
            llvm::Value* cres = ir.CreateCall(callee, args);
            if (op.output.has_value()) {
              write_vn(*op.output, SymVal{cres, std::nullopt});
            }
            break;
          }

          default: {
            if (op.output.has_value() && !op.inputs.empty()) {
              llvm::SmallVector<llvm::Value*, 4> pure_ins;
              for (const auto& inp : op.inputs) {
                pure_ins.push_back(read_vn(inp).ir);
              }
              if (llvm::Value* lowered = lower_pure_pcode_op(ir, *mod_, op.opcode, pure_ins, op.output->size)) {
                write_vn(*op.output, SymVal{lowered, std::nullopt});
                break;
              }
            }
            std::ostringstream oss;
            oss << "Unsupported P-Code opcode " << SleighEngine::opcode_name(op.opcode) << " (" << op.opcode
                << ") at VA 0x" << std::hex << cinsn.dis.va;
            throw std::runtime_error(oss.str());
          }
        }
        if (forked_or_terminated) break;
      }

      if (!forked_or_terminated && opts_.fork_on_setcc && cinsn.is_setcc && !ops.empty()) {
        const auto& last_op = ops.back();
        if (last_op.output.has_value() && last_op.output->space == VarnodeSpace::Register &&
            last_op.output->size == 1) {
          SymVal dst_sv = read_vn(*last_op.output);
          if (!dst_sv.cval) {
            llvm::Value* cond_i1 = ir.CreateICmpNE(dst_sv.ir, llvm::ConstantInt::get(dst_sv.ir->getType(), 0));
            auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
            auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
            node_fork_bbs_[nk].push_back(t_bb);
            node_fork_bbs_[nk].push_back(f_bb);
            ir.CreateCondBr(cond_i1, t_bb, f_bb);

            uint32_t coff = resolve_reg_compact_off(last_op.output->offset, 1);
            auto write_reg8_const = [&](ExecStep& es, llvm::BasicBlock* bb, uint32_t off, uint8_t val) {
              erase_overlapping_twoval(es.st.reg_twoval, off, 1);
              erase_overlapping_range(es.st.reg_iat_slot, off, 1);
              es.st.regs[off] = val;
              es.st.reg_known.mark(off, 1, true);
              es.reg_ssa_cache.clear();
              llvm::IRBuilder<> bir(bb);
              llvm::Value* cv = llvm::ConstantInt::get(bir.getInt8Ty(), val);
              bir.CreateStore(cv, bir.CreateInBoundsGEP(bir.getInt8Ty(), out_regs_, bir.getInt64(off)));
            };
            auto write_flag_const = [&](ExecStep& es, llvm::BasicBlock* bb, const char* fname, uint8_t val) {
              auto fit = reg_by_name_.find(fname);
              if (fit == reg_by_name_.end() || fit->second.second != 1) return;
              write_reg8_const(es, bb, fit->second.first, val);
            };
            auto correlate_setcc_flags = [&](ExecStep& es, llvm::BasicBlock* bb, bool branch_val) {
              for (const auto& fl : x86_setcc_implied_flags(cinsn.dis.mnemonic, branch_val)) {
                write_flag_const(es, bb, fl.name, fl.value);
              }
            };

            ExecStep ft = s;
            ft.dst_bb = t_bb;
            ft.st.branch_tag = 1;
            write_reg8_const(ft, t_bb, coff, 1);
            correlate_setcc_flags(ft, t_bb, true);
            ft.insn_idx = s.insn_idx + 1;
            ft.op_idx = 0;

            ExecStep ff = std::move(s);
            ff.dst_bb = f_bb;
            ff.st.branch_tag = 2;
            write_reg8_const(ff, f_bb, coff, 0);
            correlate_setcc_flags(ff, f_bb, false);
            ff.insn_idx = ff.insn_idx + 1;
            ff.op_idx = 0;

            stack.push_back(std::move(ff));
            stack.push_back(std::move(ft));
            forked_or_terminated = true;
            break;
          }
        }
      }
    }

    // Fallthrough at end of sequential non-branching block
    if (!forked_or_terminated && !s.dst_bb->getTerminator()) {
      VA fall_va = blk.insns.back().dis.va + blk.insns.back().dis.length;
      enqueue_target(nk, fall_va, s.st, ir);
    }
  }
}

}  // namespace karyo::concolic
