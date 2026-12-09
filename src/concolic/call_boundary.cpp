#include "session.hpp"

#include <karyo/iat_binding.hpp>
#include <karyo/intrinsics.hpp>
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
#include <llvm/IR/Intrinsics.h>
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
    uint64_t val = load_le_apint(s.st.regs.data() + off, sz).getZExtValue();
    if (opts_.fresh_stack && sz == ptr_bytes_ && has_exact_stack_ptr(s.st.reg_stack_ptr, off, sz) &&
        is_local_stack_va(val)) {
      return emit_stack_va_ir(val, sz * 8, ir);
    }
    return llvm::ConstantInt::get(*ctx_, load_le_apint(s.st.regs.data() + off, sz));
  }
  auto cit = s.reg_ssa_cache.find(off);
  if (cit != s.reg_ssa_cache.end() && cit->second.first == sz) {
    return cit->second.second;
  }
  return ir.CreateLoad(iptr_ty, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
}

llvm::Value* ExplorerSession::load_stack_arg(const ExecStep& s, VA sp_at_call, uint64_t slot_off,
                                             std::vector<VA>& ptr_args, bool* escaped_stack_arg,
                                             llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  VA slot_va = sp_at_call + slot_off;
  llvm::APInt sv;
  if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
    uint64_t u = sv.getZExtValue();
    ptr_args.push_back(u);
    if (opts_.fresh_stack && has_exact_stack_ptr(s.st.mem_stack_ptr, slot_va, ptr_bytes_) && is_local_stack_va(u)) {
      if (escaped_stack_arg) *escaped_stack_arg = true;
      return emit_stack_va_ir(u, ptr_bits_, ir);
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
  // Clobber volatile caller-saved GPRs, vector/x87 registers, and core status flags in both
  // concrete state and `%karyo_regs` using unique opaque clobber intrinsics so SROA/SCCP/InstCombine
  // cannot forward stale pre-call values or fold clobbered registers to concrete constants.
  const uint64_t clobber_site_id = next_clobber_site_id_++;
  auto mark_sym_range = [&](uint32_t off, uint32_t sz, bool may_carry_stack_ptr) {
    if (sz == 0) return;
    erase_overlapping_twoval(s.st.reg_twoval, off, sz);
    erase_overlapping_range(s.st.reg_iat_slot, off, sz);
    erase_overlapping_range(s.st.reg_stack_ptr, off, sz);
    s.st.reg_known.mark(off, sz, false);
    if (opts_.fresh_stack) {
      const bool taint = may_carry_stack_ptr && s.st.stack_addr_escaped;
      s.st.reg_stack_taint.mark(off, sz, taint);
      if (taint) s.block_stack_taint.mark(off, sz, true);
    }
    invalidate_reg_cache(s, off, sz);
    uint32_t cur = 0;
    while (cur < sz) {
      uint32_t chunk = next_clobber_chunk_size(sz - cur);
      ir.CreateAlignedStore(emit_clobber_reg_value(off + cur, chunk, clobber_site_id, ir),
                            ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off + cur)), llvm::Align(1));
      cur += chunk;
    }
  };
  auto mark_sym_reg = [&](const char* rname, bool may_carry_stack_ptr) {
    auto it = reg_by_name_.find(rname);
    if (it == reg_by_name_.end()) return;
    mark_sym_range(it->second.first, it->second.second, may_carry_stack_ptr);
  };
  std::unordered_set<std::string> keep;
  if (!preserved_regs.empty()) {
    for (const auto& pr : preserved_regs)
      keep.insert(to_upper_ascii(pr));
    keep.insert(sp_reg_name_);
    for (const char* r : state_gpr_order(arch_)) {
      if (!keep.contains(r)) mark_sym_reg(r, true);
    }
  } else {
    for (const char* vr : volatile_gprs(arch_))
      mark_sym_reg(vr, true);
  }
  for (const char* fl : kX86CoreStatusFlags)
    mark_sym_reg(fl, false);

  auto find_vec_reg = [&](uint32_t idx) -> std::optional<std::pair<uint32_t, uint32_t>> {
    std::string num = std::to_string(idx);
    for (const char* pfx : {"ZMM", "YMM", "XMM"}) {
      auto it = reg_by_name_.find(pfx + num);
      if (it != reg_by_name_.end()) return it->second;
    }
    return std::nullopt;
  };
  const uint32_t vol_vecs = X86SimdLayout::volatile_vec_count(arch_);
  const uint32_t max_vecs = X86SimdLayout::max_vec_regs(arch_);
  for (uint32_t i = 0; i < max_vecs; ++i) {
    auto vreg = find_vec_reg(i);
    if (!vreg) continue;
    std::string num = std::to_string(i);
    std::string zmm = "ZMM" + num;
    std::string ymm = "YMM" + num;
    std::string xmm = "XMM" + num;
    const bool keep_full = keep.contains(zmm) || keep.contains(ymm);
    const bool keep_low = keep_full || keep.contains(xmm);
    if (i < vol_vecs || i >= 16) {
      if (!keep_low) mark_sym_range(vreg->first, vreg->second, false);
    } else if (!keep_full && vreg->second > X86SimdLayout::kXmmWidthBytes) {
      mark_sym_range(vreg->first + X86SimdLayout::kXmmWidthBytes, vreg->second - X86SimdLayout::kXmmWidthBytes, false);
    }
  }
  for (const char* st_reg : kX87StackRegs) {
    if (!keep.contains(st_reg)) mark_sym_reg(st_reg, false);
  }
}

void ExplorerSession::emit_arena_clobber_stores(int aidx, VA lo, VA hi, llvm::IRBuilder<>& ir) {
  if (aidx < 0 || lo >= hi) return;
  llvm::AllocaInst* ai = live_arena_alloca(static_cast<size_t>(aidx));
  if (!ai) return;
  auto clob_fn = intrinsics::get_or_insert_clobber_range(*mod_);
  VA arena_base = arenas_[aidx].base_va;
  VA arena_end = arena_base + arenas_[aidx].size;
  VA start_va = std::max<VA>(lo, arena_base);
  VA end_va = std::min<VA>(hi, arena_end);
  if (start_va >= end_va) return;

  auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), ai, ir.getInt64(start_va - arena_base));
  ir.CreateCall(clob_fn, {gep, ir.getInt64(end_va - start_va)});
}

// An external call can write through any pointer argument. Mark the reachable data as
// symbolic and emit opaque clobber stores into promoted arena allocas so neither concolic
// stepping nor LLVM SROA/GVN fold stale pre-call values. Without an object size, use a
// bounded window inside the containing arena/section.
void ExplorerSession::clobber_pointer_memory(ConcolicState& st, const std::vector<VA>& args, llvm::IRBuilder<>& ir,
                                             bool skip_stack_clobber_range) {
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
    erase_stack_ptr_window(st, lo, hi);
    for (uint64_t b = lo; b < hi; ++b) {
      st.mem_ov.set(b, SymMemOverlay::kDirtySym);
    }
    if (aidx >= 0 && !(skip_stack_clobber_range && aidx == stack_alloca_idx_)) {
      emit_arena_clobber_stores(aidx, lo, hi, ir);
    }
  }
}

bool ExplorerSession::is_security_check_cookie(VA target) const {
  const auto cookie_opt = image_.security_cookie_va();
  if (!cookie_opt || *cookie_opt == 0 || !overlay_.is_mapped(target, 1)) return false;

  auto ins1 = disasm_.decode_one(overlay_, target);
  if (!ins1 || ins1->length == 0 || ins1->mnemonic != "cmp" || ins1->mem_target != *cookie_opt ||
      ins1->operands.size() != 2) {
    return false;
  }
  const std::string expected_reg = (arch_ == Arch::X86_64) ? "rcx" : "ecx";
  const bool has_cookie_reg =
      (ins1->operands[0].type == "reg" && ins1->operands[0].reg == expected_reg && ins1->operands[1].type == "mem") ||
      (ins1->operands[1].type == "reg" && ins1->operands[1].reg == expected_reg && ins1->operands[0].type == "mem");
  if (!has_cookie_reg) {
    return false;
  }

  auto ins2 = disasm_.decode_one(overlay_, target + ins1->length);
  return ins2 && ins2->is_branch && ins2->is_conditional && ins2->mnemonic == "jnz";
}

const IATImportBinding* ExplorerSession::resolve_iat_load_target(const llvm::Value* v) const {
  return karyo::resolve_iat_load_target(v, mod_->getDataLayout(), arch_, iat_imports_, synth_imports_).binding;
}

void ExplorerSession::populate_iat_call_effect(const IATImportBinding& binding, CallEffect& out_eff) const {
  out_eff.symbol_name = std::string(intrinsics::kSymIatPrefix) + binding.name;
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

void ExplorerSession::record_auto_bound_symbol(const CallEffect& eff, VA target) {
  if (eff.symbol_name.empty() || eff.symbol_name.starts_with(intrinsics::kSymIatPrefix) ||
      eff.symbol_name.starts_with(intrinsics::kSymVaPrefix)) {
    return;
  }
  auto_bound_syms_[eff.symbol_name] = target;
}

ExplorerSession::TargetKind ExplorerSession::classify_target(const ConcolicState& st, bool has_target, VA target,
                                                             bool is_call_or_jmp_out, CallEffect& out_eff, VA site_pc,
                                                             bool record_auto_bound, bool bypass_defer) {
  out_eff = CallEffect{};
  out_eff.arity = (arch_ == Arch::X86_64) ? 4 : 2;

  if (!has_target) return TargetKind::IndirectCall;
  if (target == opts_.sentinel_va) return TargetKind::SentinelExit;
  if (opts_.call_boundary.noop_vas.contains(target)) return TargetKind::NoopHelper;
  VA entry_lo = opts_.entry_va;

  auto fill_fallback_symbol = [&](CallEffect& eff) {
    if (!eff.symbol_name.empty()) return;
    if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
      eff.symbol_name = std::string(intrinsics::kSymIatPrefix) + iit->second.name;
      return;
    }
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
    eff.symbol_name = ss.str();
  };

  StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.memory.writable_image_unknown,
                     opts_.memory.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                     opts_.memory.symbolic_store_invalidates_writable, site_pc);
  if (site_pc != 0) {
    if (auto sit = opts_.call_boundary.site_effects.find(site_pc); sit != opts_.call_boundary.site_effects.end()) {
      out_eff = sit->second;
      fill_fallback_symbol(out_eff);
      if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0 && out_eff.calling_conv == X86CallingConv::Auto) {
        out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      }
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      if (record_auto_bound) record_auto_bound_symbol(out_eff, target);
      return TargetKind::ExternalCall;
    }
  }
  if (auto cit = opts_.call_boundary.callee_effects.find(target); cit != opts_.call_boundary.callee_effects.end()) {
    out_eff = cit->second;
    fill_fallback_symbol(out_eff);
    if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0 && out_eff.calling_conv == X86CallingConv::Auto) {
      out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
    }
    if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
    if (record_auto_bound) record_auto_bound_symbol(out_eff, target);
    return TargetKind::ExternalCall;
  }

  if (!bypass_defer && opts_.call_boundary.defer_vas.contains(target)) {
    return TargetKind::Deferred;
  }

  if (opts_.call_boundary.auto_noop_security_cookie && target != entry_lo &&
      !opts_.call_boundary.noreturn_vas.contains(target) && is_security_check_cookie(target)) {
    return TargetKind::NoopHelper;
  }

  if (opts_.call_boundary.custom_call_effect_fn) {
    if (auto ce = opts_.call_boundary.custom_call_effect_fn(view, target)) {
      out_eff = std::move(*ce);
      fill_fallback_symbol(out_eff);
      if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0 && out_eff.calling_conv == X86CallingConv::Auto) {
        out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
      }
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      if (record_auto_bound) record_auto_bound_symbol(out_eff, target);
      return TargetKind::ExternalCall;
    }
  }

  if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
    populate_iat_call_effect(iit->second, out_eff);
    return TargetKind::ExternalCall;
  }

  if (opts_.call_boundary.noreturn_vas.contains(target)) {
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
    out_eff.symbol_name = ss.str();
    out_eff.arity = -1;
    out_eff.is_noreturn = true;
    return TargetKind::ExternalCall;
  }

  // Self-recursion (`target == entry_va` after initial entry)
  VA entry_hi = opts_.call_boundary.entry_end_va;
  bool in_entry_body = (entry_hi > entry_lo) && (target > entry_lo && target < entry_hi);
  if (is_call_or_jmp_out && target == entry_lo) {
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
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
    ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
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
      ss << intrinsics::kSymVaPrefix.data() << std::hex << target;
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
  auto advance_sp = [&](bool use_ir_add_when_sym) {
    auto [sp_off, sp_sz] = reg_by_name_.at(sp_reg_name_);
    const bool was_stk = opts_.fresh_stack && has_exact_stack_ptr(s.st.reg_stack_ptr, sp_off, sp_sz);
    llvm::Value* sp_val = use_ir_add_when_sym ? load_reg_arg(s, sp_reg_name_.c_str(), ir) : nullptr;
    erase_overlapping_range(s.st.reg_stack_ptr, sp_off, sp_sz);
    llvm::Value* sp_ir = nullptr;
    if (sp_opt) {
      uint64_t new_sp = *sp_opt + ptr_bytes_ + extra_pop;
      store_le_apint(s.st.regs.data() + sp_off, llvm::APInt(sp_sz * 8, new_sp), sp_sz);
      s.st.reg_known.mark(sp_off, sp_sz, true);
      const bool new_is_stk = was_stk && is_local_stack_va(new_sp);
      if (new_is_stk) {
        s.st.reg_stack_ptr[sp_off] = {sp_sz, 1};
      }
      if (opts_.fresh_stack) {
        s.st.reg_stack_taint.mark(sp_off, sp_sz, new_is_stk);
        if (new_is_stk) s.block_stack_taint.mark(sp_off, sp_sz, true);
      }
      sp_ir = new_is_stk ? emit_stack_va_ir(new_sp, sp_sz * 8, ir) : llvm::ConstantInt::get(iptr_ty, new_sp);
      s.reg_ssa_cache[sp_off] = {sp_sz, sp_ir};
    } else {
      s.st.reg_known.mark(sp_off, sp_sz, false);
      sp_ir = ir.CreateAdd(sp_val, llvm::ConstantInt::get(iptr_ty, ptr_bytes_ + extra_pop));
      s.reg_ssa_cache[sp_off] = {sp_sz, sp_ir};
    }
    invalidate_reg_cache(s, sp_off, sp_sz);
    s.reg_ssa_cache[sp_off] = {sp_sz, sp_ir};
    ir.CreateStore(sp_ir, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(sp_off)));
  };

  llvm::APInt ret_ap;
  if (sp_opt && read_concrete_mem(*sp_opt, ptr_bytes_, s.st, ret_ap)) {
    VA ret_addr = ret_ap.getZExtValue();
    advance_sp(false);
    if (ret_addr == opts_.sentinel_va) {
      const VA site_pc = s.cur_insn_va ? s.cur_insn_va : nk.addr;
      llvm::BasicBlock* cur_bb = ir.GetInsertBlock();
      std::string cur_bname = cur_bb ? cur_bb->getName().str() : std::string();
      std::string site_bname = indirect_sites_.contains(cur_bname) ? std::move(cur_bname) : std::string();
      RetSiteMeta meta;
      meta.rsp_at_ret = *sp_opt;
      if (opts_.fresh_stack) {
        meta.stack_top_delta = static_cast<int64_t>((*sp_opt + extra_pop) - opts_.stack_top);
      }
      record_live_ret_site(nk, cur_bb, std::move(site_bname), site_pc, meta, "vm_exit_sentinel", opts_.sentinel_va);
      ir.CreateRet(call_res);
    } else {
      enqueue_target(nk, ret_addr, s.st, ir);
    }
  } else if (is_call && s.cur_insn_next_va != 0) {
    // Syntactic `call` whose `[SP]` return address was lost due to symbolic/widened SP:
    // advance SP by `ptr_bytes_ + extra_pop` and resume at the fallthrough VA instead of truncating with `ret`.
    advance_sp(true);
    enqueue_target(nk, s.cur_insn_next_va, s.st, ir);
  } else {
    // Fail closed when `[SP]` is unknown on a non-call tail transfer (or missing call fallthrough):
    // load the symbolic return target from `[SP]` before advancing SP and emit `@karyo.jump_indirect`.
    llvm::Value* ret_addr_ir = nullptr;
    if (sp_opt) {
      if (int aidx = find_arena_index(*sp_opt, ptr_bytes_); aidx >= 0) {
        uint64_t rel = *sp_opt - arenas_[aidx].base_va;
        auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
        ret_addr_ir = ir.CreateAlignedLoad(iptr_ty, gep, llvm::Align(1));
      } else {
        VA caller_lo = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
        VA caller_hi = opts_.stack_top + 0x200ULL;
        if (opts_.fresh_stack && *sp_opt >= caller_lo && *sp_opt + ptr_bytes_ <= caller_hi) {
          llvm::Value* arg_p = emit_caller_stack_slot_ptr(ir, *mod_, arch_, *sp_opt - opts_.stack_top);
          ret_addr_ir = ir.CreateAlignedLoad(iptr_ty, arg_p, llvm::Align(1));
        } else {
          auto* rptr =
              ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, *sp_opt), llvm::PointerType::get(*ctx_, kTargetAS));
          ret_addr_ir = ir.CreateAlignedLoad(iptr_ty, rptr, llvm::Align(1));
        }
      }
    } else {
      llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
      auto* rptr = ir.CreateIntToPtr(dyn_sp, llvm::PointerType::get(*ctx_, kTargetAS));
      ret_addr_ir = ir.CreateAlignedLoad(iptr_ty, rptr, llvm::Align(1));
    }
    advance_sp(true);

    llvm::BasicBlock* cur_bb = ir.GetInsertBlock();
    std::string bname = cur_bb->getName().str();
    if (indirect_sites_.contains(bname)) {
      llvm::BasicBlock* tail_bb = llvm::BasicBlock::Create(*ctx_, bname + ".tail_ret", out_fn_);
      node_fork_bbs_[nk].push_back(tail_bb);
      ir.CreateBr(tail_bb);
      cur_bb = tail_bb;
      ir.SetInsertPoint(cur_bb);
    }
    const VA site_pc = s.cur_insn_va ? s.cur_insn_va : nk.addr;
    RetSiteMeta rmeta;
    if (sp_opt) {
      rmeta.rsp_at_ret = *sp_opt;
      if (opts_.fresh_stack) {
        rmeta.stack_top_delta = static_cast<int64_t>((*sp_opt + extra_pop) - opts_.stack_top);
      }
    }
    std::string site_bname =
        emit_open_jump_indirect_site(cur_bb, ret_addr_ir, site_pc, IndirectXferKind::Ret, nk, s.st, "symbolic",
                                     std::nullopt, /*call_next_va=*/0, rmeta, nullptr, "", {}, ir);
    record_live_ret_site(nk, cur_bb, site_bname, site_pc, rmeta, "symbolic_indirect", std::nullopt,
                         format_expr_preview(ret_addr_ir));
  }
}

int ExplorerSession::infer_stack_arity(const ConcolicState& st, VA sp_at_call, int min_arity) const {
  if (arch_ == Arch::X86_64) {
    int arity = std::max(4, min_arity);
    if (sp_at_call == 0) return arity;
    for (int a = arity; a < kMaxCallArity; ++a) {
      VA slot_va = sp_at_call + 0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL;
      if (opts_.fresh_stack && slot_va + 8ULL > opts_.stack_top) break;
      if (!st.mem_ov.has_dirty_in_range(slot_va, 8)) break;
      arity = a + 1;
    }
    return arity;
  }
  int arity = std::max(0, min_arity);
  if (sp_at_call == 0) return arity;
  for (int a = arity; a < kMaxCallArity; ++a) {
    VA slot_va = sp_at_call + 0x04ULL + static_cast<uint64_t>(a) * 4ULL;
    if (opts_.fresh_stack && slot_va + 4ULL > opts_.stack_top) break;
    if (!st.mem_ov.has_dirty_in_range(slot_va, 4)) break;
    arity = a + 1;
  }
  return arity;
}

ResolvedCallPlan ExplorerSession::build_external_call_plan(const CallEffect& eff, llvm::Function* existing,
                                                           const ConcolicState& st, VA sp_at_call) const {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  ResolvedCallPlan plan;
  plan.ret_ty = resolve_call_ret_ty(arch_, eff.ret_bits, *ctx_, iptr_ty);
  plan.arity = eff.arity;
  plan.stdcall_pop = eff.stdcall_pop_bytes;

  if (arch_ == Arch::X86) {
    map_x86_calling_conv(eff.calling_conv, llvm::CallingConv::C, plan.stdcall_pop, plan.cc, plan.x86_reg_arg_count);
  }

  if (existing) {
    plan.arity = static_cast<int>(existing->arg_size());
    plan.ret_ty = existing->getReturnType();
    if (arch_ == Arch::X86) {
      llvm::CallingConv::ID exist_cc = existing->getCallingConv();
      if (eff.calling_conv == X86CallingConv::Auto || !existing->use_empty()) {
        plan.cc = exist_cc;
        plan.x86_reg_arg_count = x86_cc_reg_arg_count(plan.cc);
      }
    }
  } else if (plan.arity < 0) {
    if (arch_ == Arch::X86 && plan.stdcall_pop > 0 && (plan.stdcall_pop % 4u) == 0 &&
        plan.stdcall_pop <= kMaxStdcallPopBytes) {
      plan.arity = static_cast<int>(plan.stdcall_pop / 4u) + plan.x86_reg_arg_count;
    } else {
      plan.arity = infer_stack_arity(st, sp_at_call, arch_ == Arch::X86_64 ? 4 : 0) + plan.x86_reg_arg_count;
    }
  } else if (plan.arity > kMaxCallArity) {
    plan.arity = kMaxCallArity;
  }

  if (arch_ == Arch::X86 && !existing && eff.calling_conv == X86CallingConv::Auto && plan.stdcall_pop > 0 &&
      (plan.stdcall_pop % 4u) == 0 && plan.stdcall_pop <= kMaxStdcallPopBytes) {
    int expected_stack_args = static_cast<int>(plan.stdcall_pop / 4u);
    if (std::max(0, plan.arity - plan.x86_reg_arg_count) != expected_stack_args) {
      plan.arity = expected_stack_args + plan.x86_reg_arg_count;
    }
  }

  if (arch_ == Arch::X86) {
    finalize_x86_calling_conv(eff.calling_conv, plan.arity, /*allow_synth_pop=*/(eff.arity >= 0 || existing != nullptr),
                              plan.stdcall_pop, plan.cc, plan.x86_reg_arg_count);
    if (existing && !existing->use_empty() && plan.cc == llvm::CallingConv::C) {
      plan.stdcall_pop = 0;
    }
  }
  return plan;
}

ResolvedCallPlan ExplorerSession::build_indirect_call_plan(int arity, const CallEffect* eff_override,
                                                           const ConcolicState& st, VA sp_at_call) const {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  ResolvedCallPlan plan;
  plan.ret_ty = resolve_call_ret_ty(arch_, eff_override ? eff_override->ret_bits : 0, *ctx_, iptr_ty);
  plan.arity = arity;
  plan.stdcall_pop = eff_override ? eff_override->stdcall_pop_bytes : 0;

  if (arch_ == Arch::X86 && eff_override) {
    map_x86_calling_conv(eff_override->calling_conv, llvm::CallingConv::C, plan.stdcall_pop, plan.cc,
                         plan.x86_reg_arg_count);
  }

  if (eff_override && eff_override->arity >= 0) {
    plan.arity = std::min(eff_override->arity, kMaxCallArity);
  } else if (plan.arity < 0 && arch_ == Arch::X86) {
    if (plan.stdcall_pop > 0 && (plan.stdcall_pop % 4u) == 0 && plan.stdcall_pop <= kMaxStdcallPopBytes) {
      plan.arity = static_cast<int>(plan.stdcall_pop / 4u) + plan.x86_reg_arg_count;
    } else {
      plan.arity = infer_stack_arity(st, sp_at_call, 0) + plan.x86_reg_arg_count;
    }
  } else if (arch_ == Arch::X86_64) {
    plan.arity = infer_stack_arity(st, sp_at_call, plan.arity);
  } else {
    plan.arity = std::max(0, plan.arity);
  }

  if (arch_ == Arch::X86 && eff_override) {
    finalize_x86_calling_conv(eff_override->calling_conv, plan.arity, /*allow_synth_pop=*/(eff_override->arity >= 0),
                              plan.stdcall_pop, plan.cc, plan.x86_reg_arg_count);
  }
  return plan;
}

ExplorerSession::MarshaledCallArgs ExplorerSession::marshal_call_args(ExecStep& s, const ResolvedCallPlan& plan,
                                                                      VA sp_at_call, llvm::IRBuilder<>& ir) {
  MarshaledCallArgs out;
  out.ir_args.reserve(static_cast<size_t>(plan.arity));

  static const char* kWin64Regs[4] = {"RCX", "RDX", "R8", "R9"};
  static const char* kX86RegArgs[2] = {"ECX", "EDX"};
  for (int a = 0; a < plan.arity; ++a) {
    const char* reg_arg = nullptr;
    if (arch_ == Arch::X86_64 && a < 4) {
      reg_arg = kWin64Regs[a];
    } else if (arch_ == Arch::X86 && a < plan.x86_reg_arg_count) {
      reg_arg = kX86RegArgs[a];
    }

    if (reg_arg) {
      llvm::Value* av = load_reg_arg(s, reg_arg, ir);
      out.ir_args.push_back(av);
      if (auto cv = read_reg_u64(s.st, reg_arg)) {
        out.ptr_args.push_back(*cv);
        auto it_reg = reg_by_name_.find(reg_arg);
        if (opts_.fresh_stack && it_reg != reg_by_name_.end() &&
            has_exact_stack_ptr(s.st.reg_stack_ptr, it_reg->second.first, it_reg->second.second) &&
            is_local_stack_va(*cv)) {
          out.escaped_stack_arg = true;
          s.st.stack_addr_escaped = true;
        }
      } else if (opts_.fresh_stack && may_alias_local_stack(av, s)) {
        out.escaped_stack_arg = true;
        s.st.stack_addr_escaped = true;
      }
    } else {
      uint64_t slot_off = (arch_ == Arch::X86_64)
                              ? (0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL)
                              : (0x04ULL + static_cast<uint64_t>(a - plan.x86_reg_arg_count) * 4ULL);
      llvm::Value* av = load_stack_arg(s, sp_at_call, slot_off, out.ptr_args, &out.escaped_stack_arg, ir);
      out.ir_args.push_back(av);
      if (opts_.fresh_stack && may_alias_local_stack(av, s)) {
        out.escaped_stack_arg = true;
        s.st.stack_addr_escaped = true;
      }
    }
  }
  return out;
}

void ExplorerSession::emit_external_call(ExecStep& s, const CallEffect& eff, const NodeKey& nk, llvm::IRBuilder<>& ir,
                                         bool is_call) {
  ++rep_.external_calls;
  const std::string& sym_name = eff.symbol_name;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);

  llvm::Function* existing = mod_->getFunction(sym_name);
  ResolvedCallPlan plan = build_external_call_plan(eff, existing, s.st, sp_at_call);

  std::vector<llvm::Type*> arg_tys(static_cast<size_t>(plan.arity), iptr_ty);
  auto* ext_ty = llvm::FunctionType::get(plan.ret_ty, arg_tys, false);
  auto ext_fn = mod_->getOrInsertFunction(sym_name, ext_ty);
  if (arch_ == Arch::X86 && plan.cc != llvm::CallingConv::C) {
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
        fdecl && (!existing || existing->use_empty())) {
      fdecl->setCallingConv(plan.cc);
      if (plan.cc == llvm::CallingConv::X86_FastCall) {
        const unsigned reg_n = static_cast<unsigned>(std::min<int>(plan.arity, 2));
        for (unsigned ai = 0; ai < reg_n; ++ai) {
          fdecl->addParamAttr(ai, llvm::Attribute::InReg);
        }
      }
    }
  }

  MarshaledCallArgs marshaled = marshal_call_args(s, plan, sp_at_call, ir);

  llvm::CallInst* res = ir.CreateCall(ext_fn, marshaled.ir_args);
  if (arch_ == Arch::X86 && plan.cc != llvm::CallingConv::C) {
    res->setCallingConv(plan.cc);
  } else if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
             fdecl && fdecl->getCallingConv() != llvm::CallingConv::C) {
    res->setCallingConv(fdecl->getCallingConv());
  }
  if (arch_ == Arch::X86 && res->getCallingConv() == llvm::CallingConv::X86_FastCall) {
    const unsigned reg_n = static_cast<unsigned>(std::min<size_t>(res->arg_size(), 2));
    for (unsigned ai = 0; ai < reg_n; ++ai) {
      res->addParamAttr(ai, llvm::Attribute::InReg);
    }
  }
  if (eff.is_noreturn) {
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
      fdecl->setDoesNotReturn();
    }
    res->setDoesNotReturn();
    ir.CreateUnreachable();
    return;
  }

  clobber_pointer_memory(s.st, marshaled.ptr_args, ir, marshaled.escaped_stack_arg);
  s.mem_ssa_cache.clear();
  apply_call_effect_clobbers(s, eff, ir);
  clobber_volatile_regs(s, eff.preserved_regs, ir);

  llvm::Value* ret_lo = record_call_return_regs(s, res, ir);

  s.st.branch_tag = 0;
  pop_and_continue_after_call(s, nk, ret_lo, plan.stdcall_pop, ir, is_call);
}

void ExplorerSession::apply_call_effect_clobbers(ExecStep& s, const CallEffect& ce, llvm::IRBuilder<>& ir) {
  if (ce.clobber_writable_image) {
    invalidate_writable_image(s.st);
  }
  for (const auto& [cva, csz] : ce.clobber_ranges) {
    if (csz == 0) continue;
    erase_overlapping_twoval(s.st.mem_twoval, cva, static_cast<uint32_t>(std::min<uint64_t>(csz, 0xFFFFFFFFULL)));
    erase_overlapping_range(s.st.mem_iat_slot, cva, static_cast<uint32_t>(std::min<uint64_t>(csz, 0xFFFFFFFFULL)));
    erase_stack_ptr_window(s.st, cva, cva + csz);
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
    erase_overlapping_range(s.st.reg_stack_ptr, off, sz);
    s.st.reg_known.mark(off, sz, false);
    if (opts_.fresh_stack) {
      const bool ret_taint = s.st.stack_addr_escaped;
      s.st.reg_stack_taint.mark(off, sz, ret_taint);
      if (ret_taint) s.block_stack_taint.mark(off, sz, true);
    }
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
                                         bool is_call, const std::optional<RetSiteMeta>& ret_meta) {
  ConcolicState pre_call_st = s.st;
  ++rep_.external_calls;
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);

  ResolvedCallPlan plan = build_indirect_call_plan(arity, eff_override, s.st, sp_at_call);
  MarshaledCallArgs marshaled = marshal_call_args(s, plan, sp_at_call, ir);

  std::vector<llvm::Type*> arg_tys(static_cast<size_t>(plan.arity), iptr_ty);
  auto* fty = llvm::FunctionType::get(plan.ret_ty, arg_tys, false);
  llvm::Value* fn_ptr = ir.CreateIntToPtr(target_val, llvm::PointerType::get(*ctx_, 0));
  llvm::CallInst* res = ir.CreateCall(fty, fn_ptr, marshaled.ir_args);
  if (arch_ == Arch::X86 && plan.cc != llvm::CallingConv::C) {
    res->setCallingConv(plan.cc);
    if (plan.cc == llvm::CallingConv::X86_FastCall) {
      const unsigned reg_n = static_cast<unsigned>(std::min<int>(plan.arity, 2));
      for (unsigned ai = 0; ai < reg_n; ++ai) {
        res->addParamAttr(ai, llvm::Attribute::InReg);
      }
    }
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
    res->setMetadata(intrinsics::kMdSite, llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
    site_id_to_bname_[sid] = bname;
    JumpIndirectSite tsite;
    tsite.site_id = sid;
    tsite.call = res;
    tsite.target_expr = target_val;
    tsite.bb = jbb;
    tsite.from_nk = nk;
    tsite.insn_va = s.cur_insn_va ? s.cur_insn_va : nk.addr;
    tsite.st = std::move(pre_call_st);
    tsite.xfer_kind = IndirectXferKind::TailCall;
    tsite.ret_meta = ret_meta;
    indirect_sites_[bname] = std::move(tsite);
  }

  clobber_pointer_memory(s.st, marshaled.ptr_args, ir, marshaled.escaped_stack_arg);
  s.mem_ssa_cache.clear();
  if (eff_override) {
    apply_call_effect_clobbers(s, *eff_override, ir);
  }
  clobber_volatile_regs(s, eff_override ? eff_override->preserved_regs : std::vector<std::string>{}, ir);

  llvm::Value* ret_lo = record_call_return_regs(s, res, ir);

  s.st.branch_tag = 0;
  pop_and_continue_after_call(s, nk, ret_lo, plan.stdcall_pop, ir, is_call);
}

std::string ExplorerSession::format_expr_preview(const llvm::Value* v) {
  if (!v) return {};
  std::string prev;
  llvm::raw_string_ostream rso(prev);
  v->print(rso);
  rso.flush();
  while (!prev.empty() && prev.front() == ' ') {
    prev.erase(prev.begin());
  }
  if (prev.size() > 160) prev.resize(160);
  return prev;
}

void ExplorerSession::emit_trap_terminator(llvm::IRBuilder<>& ir) {
  llvm::Function* trap_fn = llvm::Intrinsic::getDeclaration(mod_, llvm::Intrinsic::trap);
  ir.CreateCall(trap_fn);
  ir.CreateUnreachable();
}

void ExplorerSession::erase_from_inst_to_block_end(llvm::BasicBlock* bb, llvm::Instruction* first) {
  if (!bb || !first || first->getParent() != bb) return;
  if (bb->getTerminator()) {
    llvm::SmallVector<llvm::BasicBlock*, 4> succs(llvm::successors(bb));
    for (llvm::BasicBlock* s : succs) {
      s->removePredecessor(bb);
    }
  }
  while (!bb->empty()) {
    llvm::Instruction* last = &bb->back();
    bool done = (last == first);
    if (!last->getType()->isVoidTy()) {
      last->replaceAllUsesWith(llvm::PoisonValue::get(last->getType()));
    }
    last->eraseFromParent();
    if (done) break;
  }
}

void ExplorerSession::record_live_ret_site(const NodeKey& from_nk, llvm::BasicBlock* bb, std::string site_bname,
                                           VA ret_va, const RetSiteMeta& meta, std::string outcome,
                                           std::optional<VA> target_va, std::string expr_preview) {
  live_ret_sites_.push_back(LiveRetSiteRecord{from_nk, llvm::WeakVH(bb), std::move(site_bname), ret_va, meta.rsp_at_ret,
                                              meta.stack_top_delta, std::move(outcome), target_va,
                                              std::move(expr_preview)});
}

void ExplorerSession::erase_ret_sites_for_site_bname(const std::string& bname) {
  if (bname.empty()) return;
  live_ret_sites_.erase(std::remove_if(live_ret_sites_.begin(), live_ret_sites_.end(),
                                       [&](const LiveRetSiteRecord& rec) { return rec.site_bname == bname; }),
                        live_ret_sites_.end());
}

std::string ExplorerSession::emit_open_jump_indirect_site(llvm::BasicBlock* bb, llvm::Value* target_val, VA site_pc,
                                                          IndirectXferKind xfer_kind, const NodeKey& from_nk,
                                                          const ConcolicState& st, const std::string& target_kind,
                                                          std::optional<std::pair<VA, VA>> two_vals, VA call_next_va,
                                                          const std::optional<RetSiteMeta>& ret_meta,
                                                          llvm::SwitchInst* parent_sw, std::string base_bb_name,
                                                          std::unordered_set<VA> forced_cases, llvm::IRBuilder<>& ir) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  uint64_t sid = next_site_id_++;
  auto jfn = intrinsics::get_or_insert_jump_indirect(*mod_, ptr_bits_);
  auto* jcall =
      ir.CreateCall(jfn, {target_val, llvm::ConstantInt::get(iptr_ty, site_pc), llvm::ConstantInt::get(i64_ty, sid)});
  std::string bname = bb->getName().str();
  jcall->setMetadata(intrinsics::kMdSite, llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
  site_id_to_bname_[sid] = bname;

  JumpIndirectSite site;
  site.site_id = sid;
  site.call = jcall;
  site.target_expr = target_val;
  site.bb = bb;
  site.from_nk = from_nk;
  site.insn_va = site_pc;
  site.st = st;
  site.xfer_kind = xfer_kind;
  site.call_next_va = (xfer_kind == IndirectXferKind::Call) ? call_next_va : 0;
  site.ret_meta = ret_meta;
  site.target_kind = target_kind.empty() ? "symbolic" : target_kind;
  site.two_vals = two_vals;
  site.parent_sw = parent_sw;
  site.base_bb_name = std::move(base_bb_name);
  site.forced_cases = std::move(forced_cases);
  indirect_sites_[bname] = std::move(site);

  emit_trap_terminator(ir);
  return bname;
}

llvm::SwitchInst* ExplorerSession::create_open_indirect_switch_from_cases(
    llvm::BasicBlock* parent_bb, llvm::Value* target_val, VA site_pc, IndirectXferKind xfer_kind,
    const NodeKey& from_nk, const ConcolicState& st, const std::vector<std::pair<VA, llvm::BasicBlock*>>& cases,
    const std::string& target_kind, std::optional<std::pair<uint64_t, uint64_t>> two_vals, VA call_next_va,
    const std::optional<RetSiteMeta>& ret_meta) {
  auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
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
  std::string def_bname =
      emit_open_jump_indirect_site(def_bb, target_val, site_pc, xfer_kind, from_nk, st, target_kind, two_vals,
                                   call_next_va, ret_meta, sw, base_name, std::move(seen_cases), dfb);
  if (xfer_kind == IndirectXferKind::Ret && ret_meta) {
    record_live_ret_site(from_nk, def_bb, def_bname, site_pc, *ret_meta, "symbolic_indirect", std::nullopt,
                         format_expr_preview(target_val));
  }
  return sw;
}

void ExplorerSession::emit_open_indirect_switch(ExecStep& s, const SymVal& target_sv, IndirectXferKind xfer_kind,
                                                const NodeKey& nk, const std::vector<VA>& targets,
                                                llvm::IRBuilder<>& ir, const std::optional<RetSiteMeta>& ret_meta) {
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
    handle_control_transfer(cs, case_sv, xfer_kind, nk, cb, ret_meta);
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
  const VA site_pc = s.cur_insn_va ? s.cur_insn_va : nk.addr;
  create_open_indirect_switch_from_cases(cur_bb, target_sv.ir, site_pc, xfer_kind, nk, s.st, cases, target_kind,
                                         two_vals, s.cur_insn_next_va, ret_meta);
}

void ExplorerSession::handle_control_transfer(ExecStep& s, const SymVal& target_sv, IndirectXferKind xfer_kind,
                                              const NodeKey& nk, llvm::IRBuilder<>& ir,
                                              const std::optional<RetSiteMeta>& ret_meta, bool bypass_defer) {
  VA target = target_sv.cval ? target_sv.cval->getZExtValue() : 0;
  bool has_target = target_sv.cval.has_value();

  llvm::LoadInst* resolved_iat_load = nullptr;
  if (!has_target) {
    if (target_sv.iat_slot_va) {
      if (auto iit = iat_imports_.find(*target_sv.iat_slot_va); iit != iat_imports_.end()) {
        target = iit->second.synth_va;
        has_target = true;
        auto res =
            karyo::resolve_iat_load_target(target_sv.ir, mod_->getDataLayout(), arch_, iat_imports_, synth_imports_);
        resolved_iat_load = const_cast<llvm::LoadInst*>(res.load_inst);
      }
    }
    if (!has_target) {
      auto res =
          karyo::resolve_iat_load_target(target_sv.ir, mod_->getDataLayout(), arch_, iat_imports_, synth_imports_);
      if (res.binding) {
        target = res.binding->synth_va;
        has_target = true;
        resolved_iat_load = const_cast<llvm::LoadInst*>(res.load_inst);
      }
    }
  }

  const VA site_pc = s.cur_insn_va ? s.cur_insn_va : nk.addr;
  const bool is_call = (xfer_kind == IndirectXferKind::Call);
  const bool is_ret = (xfer_kind == IndirectXferKind::Ret);

  if (!has_target) {
    if (auto fit = opts_.call_boundary.force_succ.find(site_pc);
        fit != opts_.call_boundary.force_succ.end() && !fit->second.empty()) {
      emit_open_indirect_switch(s, target_sv, xfer_kind, nk, fit->second, ir, ret_meta);
      return;
    }
  }

  CallEffect eff;
  TargetKind kind = classify_target(s.st, has_target, target, /*is_call_or_jmp_out=*/true, eff, site_pc,
                                    /*record_auto_bound=*/true, bypass_defer);

  if (is_ret && has_target && target != opts_.sentinel_va && kind != TargetKind::Deferred &&
      kind != TargetKind::IndirectCall && !s.st.call_stack.empty()) {
    if (s.st.call_stack.back().ret_va == target) {
      s.st.call_stack.pop_back();
    } else {
      for (size_t i = s.st.call_stack.size(); i-- > 0;) {
        if (s.st.call_stack[i].ret_va == target) {
          s.st.call_stack.resize(i);
          break;
        }
      }
    }
  }

  switch (kind) {
    case TargetKind::SentinelExit: {
      RetSiteMeta meta;
      if (ret_meta) {
        meta = *ret_meta;
      } else if (auto sp_cur = read_reg_u64(s.st, sp_reg_name_)) {
        meta.rsp_at_ret = *sp_cur;
      }
      record_live_ret_site(nk, ir.GetInsertBlock(), "", site_pc, meta, "vm_exit_sentinel", opts_.sentinel_va);
      llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
      ir.CreateRet(rv);
      break;
    }
    case TargetKind::NoopHelper: {
      if (is_ret && ret_meta && has_target) {
        record_live_ret_site(nk, ir.GetInsertBlock(), "", site_pc, *ret_meta,
                             overlay_.is_mapped(target, 1) ? "internal_ret" : "unmapped", target);
      }
      llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
      pop_and_continue_after_call(s, nk, rv, 0, ir, is_call);
      break;
    }
    case TargetKind::ExternalCall: {
      if (is_ret && ret_meta && has_target) {
        record_live_ret_site(nk, ir.GetInsertBlock(), "", site_pc, *ret_meta,
                             overlay_.is_mapped(target, 1) ? "internal_ret" : "unmapped", target);
      }
      emit_external_call(s, eff, nk, ir, is_call);
      if (resolved_iat_load && resolved_iat_load->use_empty()) {
        auto* ptr_op = llvm::dyn_cast<llvm::Instruction>(resolved_iat_load->getPointerOperand());
        resolved_iat_load->eraseFromParent();
        if (ptr_op && ptr_op->use_empty()) ptr_op->eraseFromParent();
      }
      break;
    }
    case TargetKind::Deferred: {
      auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
      llvm::BasicBlock* jbb = ir.GetInsertBlock();
      llvm::Value* deferred_tgt = llvm::ConstantInt::get(iptr_ty, target);
      std::string bname = emit_open_jump_indirect_site(jbb, deferred_tgt, site_pc, xfer_kind, nk, s.st, "deferred",
                                                       std::nullopt, s.cur_insn_next_va, ret_meta, nullptr, "", {}, ir);
      if (is_ret && ret_meta) {
        record_live_ret_site(nk, jbb, bname, site_pc, *ret_meta, "deferred", target);
      }
      break;
    }
    case TargetKind::InternalCode: {
      if (is_ret && ret_meta && has_target) {
        record_live_ret_site(nk, ir.GetInsertBlock(), "", site_pc, *ret_meta,
                             overlay_.is_mapped(target, 1) ? "internal_ret" : "unmapped", target);
      }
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
          emit_open_indirect_switch(s, target_sv, xfer_kind, nk, eit->second, ir, ret_meta);
          break;
        }
      }
      bool in_disp = in_va_ranges(site_pc, opts_.node_key.dispatcher_ranges) ||
                     in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges);
      if (is_call || (opts_.call_boundary.speculative_indirect_tail_calls && !in_disp &&
                      read_reg_u64(s.st, sp_reg_name_).has_value())) {
        // Check per-site indirect call overrides (`site_effects` or `custom_call_effect_fn` with target=0).
        std::optional<CallEffect> site_eff;
        if (is_call) {
          if (auto sit = opts_.call_boundary.site_effects.find(site_pc);
              sit != opts_.call_boundary.site_effects.end()) {
            site_eff = sit->second;
          } else if (auto sit2 = opts_.call_boundary.site_effects.find(nk.addr);
                     sit2 != opts_.call_boundary.site_effects.end()) {
            site_eff = sit2->second;
          } else if (opts_.call_boundary.custom_call_effect_fn) {
            StateViewImpl view(s.st, overlay_, reg_by_name_, opts_.teb_base, opts_.memory.writable_image_unknown,
                               opts_.memory.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                               opts_.memory.symbolic_store_invalidates_writable, site_pc);
            site_eff = opts_.call_boundary.custom_call_effect_fn(view, 0);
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
                               site_eff ? &*site_eff : nullptr, is_call, ret_meta);
            break;
          }
        }
      }
      std::string target_kind = "symbolic";
      std::optional<std::pair<VA, VA>> two_vals;
      if (target_sv.twoval) {
        target_kind = "two_val";
        two_vals = std::make_pair(target_sv.twoval->v0, target_sv.twoval->v1);
      } else if (target_sv.partial_known_mask != 0) {
        target_kind = "partial";
      }
      llvm::BasicBlock* jbb = ir.GetInsertBlock();
      std::string bname = emit_open_jump_indirect_site(jbb, target_sv.ir, site_pc, xfer_kind, nk, s.st, target_kind,
                                                       two_vals, s.cur_insn_next_va, ret_meta, nullptr, "", {}, ir);
      if (is_ret && ret_meta) {
        if (has_target) {
          record_live_ret_site(nk, jbb, bname, site_pc, *ret_meta, "unmapped", target);
        } else {
          record_live_ret_site(nk, jbb, bname, site_pc, *ret_meta, "symbolic_indirect", std::nullopt,
                               format_expr_preview(target_sv.ir));
        }
      }
      break;
    }
  }
}

}  // namespace karyo::concolic
