#include "session.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include "opcodes.hh"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <tuple>
#include <vector>

namespace karyo::concolic {

/// Executes a single lifted `CachedBlock` node under an `ExplorerSession`, lowering
/// SLEIGH P-Code operations into LLVM IR while tracking concrete/partial/`TwoVal` state.
class NodeStepper {
 public:
  using ExecStep = ExplorerSession::ExecStep;

  NodeStepper(ExplorerSession& sess, const NodeKey& nk, const CachedBlock& blk, ConcreteDeps* cf_deps)
      : sess_(sess),
        nk_(nk),
        blk_(blk),
        cf_deps_(cf_deps),
        iptr_ty_(llvm::Type::getIntNTy(*sess_.ctx_, sess_.ptr_bits_)) {}

  void run(llvm::BasicBlock* dst_bb) {
    std::vector<ExecStep> stack;
    {
      ExecStep s0;
      s0.insn_idx = 0;
      s0.op_idx = 0;
      s0.dst_bb = dst_bb;
      s0.st = sess_.node_entry_state_[nk_];
      s0.block_stack_taint = s0.st.reg_stack_taint;
      stack.push_back(std::move(s0));
    }

    while (!stack.empty()) {
      ExecStep s = std::move(stack.back());
      stack.pop_back();
      llvm::IRBuilder<> ir(s.dst_bb);

      bool forked_or_terminated = false;
      for (; s.insn_idx < blk_.insns.size() && !forked_or_terminated; ++s.insn_idx, s.op_idx = 0) {
        if (s.op_idx == 0) {
          s.intra_forks_in_insn = 0;
          s.intra_back_edges = 0;
          s.uniques.clear();
          s.atomic_active = false;
          s.atomic_old_val = nullptr;
          s.atomic_new_val = nullptr;
        }
        const CachedInsn& cinsn = blk_.insns[s.insn_idx];
        s.cur_insn_va = cinsn.dis.va;
        s.cur_insn_next_va = cinsn.dis.va + cinsn.dis.length;
        if (cinsn.special != SpecialInsnKind::None) {
          if (emit_special_insn(s, cinsn, ir)) {
            forked_or_terminated = true;
            break;
          }
          continue;
        }

        const auto& ops = cinsn.pcode.ops;
        for (; s.op_idx < ops.size(); ++s.op_idx) {
          if (step_pcode_op(s, cinsn, ops, stack, ir)) {
            forked_or_terminated = true;
            break;
          }
        }
        if (forked_or_terminated) break;

        if (try_fork_setcc(s, cinsn, ops, stack, ir)) {
          forked_or_terminated = true;
          break;
        }
      }

      // Fallthrough at end of sequential non-branching block.
      if (!forked_or_terminated && !s.dst_bb->getTerminator()) {
        VA fall_va = blk_.insns.back().dis.va + blk_.insns.back().dis.length;
        sess_.enqueue_target(nk_, fall_va, s.st, ir);
      }
    }
  }

 private:
  void record_reg_dep(uint32_t coff, uint32_t sz) {
    if (!cf_deps_) return;
    for (const auto& p : cf_deps_->regs) {
      if (p.first == coff && p.second == sz) return;
    }
    cf_deps_->regs.emplace_back(coff, sz);
  }

  void record_mem_dep(VA va, uint32_t sz) {
    if (!cf_deps_) return;
    for (const auto& p : cf_deps_->mems) {
      if (p.first == va && p.second == sz) return;
    }
    cf_deps_->mems.emplace_back(va, sz);
  }

  llvm::Value* materialize_ir(const SymVal& sv, llvm::IRBuilder<>& ir) {
    if (sv.is_stack_ptr && sv.cval && sess_.opts_.fresh_stack && sv.cval->getBitWidth() <= 64 &&
        sess_.is_local_stack_va(sv.cval->getZExtValue())) {
      return sess_.emit_stack_va_ir(sv.cval->getZExtValue(), sv.ir->getType()->getIntegerBitWidth(), ir);
    }
    return sv.ir;
  }

  SymVal coerce_sv(const SymVal& sv, unsigned dst_bits, llvm::IRBuilder<>& ir) {
    if (sv.cval) {
      llvm::APInt c = *sv.cval;
      if (c.getBitWidth() < dst_bits) c = c.zext(dst_bits);
      else if (c.getBitWidth() > dst_bits) c = c.trunc(dst_bits);
      bool keep_stk = sv.is_stack_ptr && sess_.opts_.fresh_stack && dst_bits == sess_.ptr_bits_;
      return SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c, std::nullopt, 0, {}, std::nullopt, keep_stk};
    }
    if (sv.twoval && dst_bits <= 64) {
      uint64_t r0 = twoval_mask(sv.twoval->val_for(false), dst_bits);
      uint64_t r1 = twoval_mask(sv.twoval->val_for(true), dst_bits);
      if (r0 == r1) {
        llvm::APInt c(dst_bits, r0);
        return SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c};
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
          return SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c};
        }
      }
    }
    llvm::Value* v = coerce_pcode_int(ir, materialize_ir(sv, ir), dst_bits);
    std::optional<TwoVal> tv;
    if (sv.twoval && dst_bits <= 64) {
      tv = make_twoval_opt(sv.twoval->val_for(false), sv.twoval->val_for(true), dst_bits, sv.twoval->origin_id);
    }
    std::optional<VA> iat_slot = (dst_bits == sess_.ptr_bits_) ? sv.iat_slot_va : std::nullopt;
    return SymVal{v, std::nullopt, tv, pmask, pbytes, iat_slot};
  }

  SymVal mem_load(ExecStep& s, const SymVal& addr_sv, uint32_t sz, llvm::IRBuilder<>& ir) {
    unsigned bits = sz * 8;
    auto* ty = llvm::Type::getIntNTy(*sess_.ctx_, bits);
    uint16_t pmask = 0;
    std::array<uint8_t, 16> pbytes{};
    if (addr_sv.cval) {
      VA va = addr_sv.cval->getZExtValue();
      llvm::APInt cv;
      if (sess_.read_concrete_mem(va, sz, s.st, cv)) {
        record_mem_dep(va, sz);
        bool is_stk =
            sess_.opts_.fresh_stack && sz == sess_.ptr_bytes_ && has_exact_stack_ptr(s.st.mem_stack_ptr, va, sz);
        return SymVal{llvm::ConstantInt::get(*sess_.ctx_, cv), cv, std::nullopt, 0, {}, std::nullopt, is_stk};
      }
      std::optional<VA> stored_iat_slot;
      if (sz == sess_.ptr_bytes_) {
        if (auto iit = s.st.mem_iat_slot.find(va); iit != s.st.mem_iat_slot.end() && iit->second.first == sz) {
          stored_iat_slot = iit->second.second;
        }
      }
      if (sz <= 16) {
        sess_.read_partial_concrete_mem(va, sz, s.st, pmask, pbytes);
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
      if (sz <= 8) {
        TwoValReconResult recon = reconstruct_twoval_bytes(va, sz, pmask, pbytes, s.st.mem_twoval);
        if (recon.kind == TwoValReconKind::Concrete) {
          llvm::APInt c(bits, recon.concrete);
          return SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c};
        }
        if (recon.kind == TwoValReconKind::TwoVal) {
          recon_tv = recon.tv;
        }
      }
      if (auto cit = s.mem_ssa_cache.find(va); cit != s.mem_ssa_cache.end() && cit->second.first >= sz) {
        llvm::Value* cached = cit->second.second;
        if (cached->getType() != ty) cached = ir.CreateTrunc(cached, ty);
        return SymVal{cached, std::nullopt, recon_tv, pmask, pbytes, stored_iat_slot};
      }
      std::optional<VA> iat_slot =
          (sz == sess_.ptr_bytes_ && sess_.iat_imports_.contains(va)) ? std::optional<VA>(va) : stored_iat_slot;
      // Caller stack argument (`[entry_rsp + 0x28..]` on x64, `[entry_esp + 4..]` on x86)
      VA caller_lo = sess_.opts_.stack_top + (sess_.arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
      VA caller_hi = sess_.opts_.stack_top + 0x200ULL;
      if (sess_.opts_.fresh_stack && va >= caller_lo && va + sz <= caller_hi) {
        llvm::Value* arg_p = emit_caller_stack_slot_ptr(ir, *sess_.mod_, sess_.arch_, va - sess_.opts_.stack_top);
        return SymVal{ir.CreateLoad(ty, arg_p), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
      }
      // TEB segment load (`gs:[off]` on x64, `fs:[off]` on x86)
      if (sess_.opts_.teb_base != 0 && va >= sess_.opts_.teb_base && va + sz <= sess_.opts_.teb_base + 0x2000) {
        unsigned seg_as = (sess_.arch_ == Arch::X86_64) ? kX64GsAS : kX86FsAS;
        auto* seg_ptr = ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty_, va - sess_.opts_.teb_base),
                                          llvm::PointerType::get(*sess_.ctx_, seg_as));
        return SymVal{
            ir.CreateAlignedLoad(ty, seg_ptr, llvm::Align(1)), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
      }
      int aidx = sess_.find_arena_index(va, sz);
      if (aidx >= 0) {
        uint64_t rel = va - sess_.arenas_[aidx].base_va;
        auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.arena_allocas_[aidx], ir.getInt64(rel));
        return SymVal{ir.CreateLoad(ty, gep), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
      }
      llvm::Value* ptr = ir.CreateIntToPtr(materialize_ir(addr_sv, ir), llvm::PointerType::get(*sess_.ctx_, kTargetAS));
      return SymVal{ir.CreateLoad(ty, ptr), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
    }
    llvm::Value* ptr = ir.CreateIntToPtr(materialize_ir(addr_sv, ir), llvm::PointerType::get(*sess_.ctx_, kTargetAS));
    return SymVal{ir.CreateLoad(ty, ptr), std::nullopt, std::nullopt, pmask, pbytes};
  }

  void check_stack_ptr_escape(ExecStep& s, const SymVal& addr_sv, const SymVal& val_sv, uint32_t sz) {
    if (!sess_.opts_.fresh_stack || s.st.stack_addr_escaped) return;
    bool val_is_stk = false;
    if (val_sv.cval) {
      val_is_stk = (sz == sess_.ptr_bytes_ && val_sv.is_stack_ptr && val_sv.cval->getBitWidth() <= 64 &&
                    sess_.is_local_stack_va(val_sv.cval->getZExtValue()));
    } else if (sz >= sess_.ptr_bytes_) {
      val_is_stk = sess_.may_alias_local_stack(val_sv.ir, s);
    }
    if (val_is_stk) {
      if (!addr_sv.cval || !sess_.is_local_stack_va(addr_sv.cval->getZExtValue())) {
        s.st.stack_addr_escaped = true;
      } else if (!val_sv.cval) {
        s.st.sym_stack_ptr_spilled = true;
      }
    }
  }

  void invalidate_concrete_store_shadow(ExecStep& s, VA va, uint32_t sz, bool mark_dirty_ov) {
    erase_overlapping_twoval(s.st.mem_twoval, va, sz);
    erase_overlapping_range(s.st.mem_iat_slot, va, sz);
    if (sess_.opts_.fresh_stack && !s.st.mem_stack_ptr.empty()) {
      auto it = s.st.mem_stack_ptr.lower_bound(va);
      if (it != s.st.mem_stack_ptr.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second.first > va) it = prev;
      }
      const VA w_end = va + sz;
      for (; it != s.st.mem_stack_ptr.end() && it->first < w_end; ++it) {
        const VA e_lo = it->first;
        const VA e_hi = e_lo + it->second.first;
        if (va > e_lo || w_end < e_hi) {
          s.st.sym_stack_ptr_spilled = true;
          break;
        }
      }
    }
    erase_overlapping_range(s.st.mem_stack_ptr, va, sz);
    sess_.invalidate_mem_cache(s, va, sz);
    if (mark_dirty_ov) {
      s.st.mem_ov.invalidate_range(va, va + sz, SymMemOverlay::kDirtySym, /*mark_absent=*/false);
    }
  }

  void invalidate_symbolic_store_mem(ExecStep& s, const SymVal& addr_sv, uint32_t sz) {
    s.st.mem_twoval.clear();
    s.st.mem_iat_slot.clear();
    s.mem_ssa_cache.clear();
    if (sess_.opts_.fresh_stack && sess_.opts_.memory.symbolic_store_invalidates_stack) {
      const ConcolicState* taint_st = &s.st;
      ConcolicState tmp_st;
      if (s.block_stack_taint != s.st.reg_stack_taint) {
        tmp_st = s.st;
        tmp_st.reg_stack_taint = s.block_stack_taint;
        taint_st = &tmp_st;
      }
      const llvm::AllocaInst* stk_alloca = sess_.stack_alloca_idx_ >= 0
                                               ? sess_.live_arena_alloca(static_cast<size_t>(sess_.stack_alloca_idx_))
                                               : nullptr;
      StackStoreTarget stk_tgt =
          analyze_stack_store_target(addr_sv, sz, *taint_st, sess_.opts_.stack_base, sess_.opts_.stack_top,
                                     sess_.stack_arena_end_, sess_.out_regs_, sess_.mod_->getDataLayout(), stk_alloca);
      auto erase_stack_ptr_win = [&](VA lo, VA hi) { erase_stack_ptr_window(s.st, lo, hi); };
      if (stk_tgt.kind == StackStoreTargetKind::ExactSet) {
        sess_.invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/false);
        for (VA sva : stk_tgt.exact_vas) {
          VA lo = std::max(sva, sess_.opts_.stack_base);
          VA hi = std::min(sva + sz, sess_.stack_arena_end_);
          if (lo < hi) {
            s.st.mem_ov.invalidate_range(lo, hi, SymMemOverlay::kDirtySym, /*mark_absent=*/true);
            erase_stack_ptr_win(lo, hi);
          }
        }
      } else if (stk_tgt.kind == StackStoreTargetKind::Range) {
        sess_.invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/false);
        s.st.mem_ov.invalidate_range(stk_tgt.range_lo, stk_tgt.range_hi, SymMemOverlay::kDirtySym,
                                     /*mark_absent=*/true);
        erase_stack_ptr_win(stk_tgt.range_lo, stk_tgt.range_hi);
      } else {
        sess_.invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/stk_tgt.kind == StackStoreTargetKind::Unbounded);
      }
    } else {
      sess_.invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/false);
    }
    if (sess_.opts_.memory.symbolic_store_invalidates_writable) {
      sess_.invalidate_writable_image(s.st);
    }
  }

  llvm::Value* resolve_mem_ptr(const SymVal& addr_sv, uint32_t sz, llvm::IRBuilder<>& ir) {
    if (addr_sv.cval) {
      VA va = addr_sv.cval->getZExtValue();
      if (sess_.opts_.teb_base != 0 && va >= sess_.opts_.teb_base && va + sz <= sess_.opts_.teb_base + 0x2000) {
        unsigned seg_as = (sess_.arch_ == Arch::X86_64) ? kX64GsAS : kX86FsAS;
        return ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty_, va - sess_.opts_.teb_base),
                                 llvm::PointerType::get(*sess_.ctx_, seg_as));
      }
      if (sess_.opts_.fresh_stack) {
        VA caller_lo = sess_.opts_.stack_top + ((sess_.arch_ == Arch::X86_64) ? 0x28ULL : 0x04ULL);
        VA caller_hi = sess_.opts_.stack_top + 0x200ULL;
        if (va >= caller_lo && va + sz <= caller_hi) {
          return emit_caller_stack_slot_ptr(ir, *sess_.mod_, sess_.arch_, va - sess_.opts_.stack_top);
        }
      }
      int aidx = sess_.find_arena_index(va, sz);
      if (aidx >= 0) {
        uint64_t rel = va - sess_.arenas_[aidx].base_va;
        return ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.arena_allocas_[aidx], ir.getInt64(rel));
      }
    }
    return ir.CreateIntToPtr(materialize_ir(addr_sv, ir), llvm::PointerType::get(*sess_.ctx_, kTargetAS));
  }

  void mem_store(ExecStep& s, const SymVal& addr_sv, const SymVal& val_sv, uint32_t sz, llvm::IRBuilder<>& ir) {
    check_stack_ptr_escape(s, addr_sv, val_sv, sz);
    llvm::Value* store_val_ir = materialize_ir(val_sv, ir);
    if (addr_sv.cval) {
      VA va = addr_sv.cval->getZExtValue();
      invalidate_concrete_store_shadow(s, va, sz, /*mark_dirty_ov=*/false);
      if (val_sv.cval) {
        for (uint32_t b = 0; b < sz; ++b) {
          uint8_t byte_v = static_cast<uint8_t>(val_sv.cval->lshr(b * 8).trunc(8).getZExtValue());
          s.st.mem_ov.set(va + b, byte_v);
        }
        if (sess_.opts_.fresh_stack && val_sv.is_stack_ptr && sz == sess_.ptr_bytes_ &&
            val_sv.cval->getBitWidth() <= 64) {
          s.st.mem_stack_ptr[va] = {sz, 1};
        }
      } else {
        for (uint32_t b = 0; b < sz; ++b) {
          if (b < 16 && ((val_sv.partial_known_mask >> b) & 1u)) {
            s.st.mem_ov.set(va + b, val_sv.partial_bytes[b]);
          } else {
            s.st.mem_ov.set(va + b, SymMemOverlay::kDirtySym);
          }
        }
        s.mem_ssa_cache[va] = {sz, store_val_ir};
        if (val_sv.twoval && sz <= 8) {
          s.st.mem_twoval[va] = {sz, *val_sv.twoval};
        }
        if (val_sv.iat_slot_va && sz == sess_.ptr_bytes_) {
          s.st.mem_iat_slot[va] = {sz, *val_sv.iat_slot_va};
        }
      }
      if (sess_.opts_.teb_base != 0 && va >= sess_.opts_.teb_base && va + sz <= sess_.opts_.teb_base + 0x2000) {
        ir.CreateAlignedStore(store_val_ir, resolve_mem_ptr(addr_sv, sz, ir), llvm::Align(1));
        return;
      }
      if (sess_.opts_.fresh_stack) {
        VA caller_lo = sess_.opts_.stack_top + ((sess_.arch_ == Arch::X86_64) ? 0x28ULL : 0x04ULL);
        VA caller_hi = sess_.opts_.stack_top + 0x200ULL;
        if (va >= caller_lo && va + sz <= caller_hi) {
          ir.CreateAlignedStore(store_val_ir, resolve_mem_ptr(addr_sv, sz, ir), llvm::Align(1));
          return;
        }
      }
      int aidx = sess_.find_arena_index(va, sz);
      if (aidx >= 0) {
        ir.CreateStore(store_val_ir, resolve_mem_ptr(addr_sv, sz, ir));
        return;
      }
    } else {
      invalidate_symbolic_store_mem(s, addr_sv, sz);
    }
    llvm::Value* ptr = ir.CreateIntToPtr(materialize_ir(addr_sv, ir), llvm::PointerType::get(*sess_.ctx_, kTargetAS));
    ir.CreateStore(store_val_ir, ptr);
  }

  SymVal slice_symval(const SymVal& src, uint64_t byte_off, uint32_t dst_bytes, llvm::IRBuilder<>& ir) {
    const unsigned dst_bits = dst_bytes * 8;
    if (src.cval) {
      llvm::APInt sub = src.cval->lshr(byte_off * 8).trunc(dst_bits);
      bool keep_stk = sess_.opts_.fresh_stack && src.is_stack_ptr && byte_off == 0 && dst_bytes == sess_.ptr_bytes_ &&
                      src.cval->getBitWidth() == sess_.ptr_bits_;
      return SymVal{llvm::ConstantInt::get(*sess_.ctx_, sub), sub, std::nullopt, 0, {}, std::nullopt, keep_stk};
    }
    uint16_t pmask = 0;
    std::array<uint8_t, 16> pbytes{};
    if (dst_bytes <= 16) {
      for (uint32_t b = 0; b < dst_bytes; ++b) {
        const uint64_t sb = byte_off + b;
        if (sb < 16 && ((src.partial_known_mask >> sb) & 1u)) {
          pmask |= static_cast<uint16_t>(1u << b);
          pbytes[b] = src.partial_bytes[sb];
        }
      }
      const uint16_t full_mask = (dst_bytes == 16) ? 0xFFFFu : static_cast<uint16_t>((1u << dst_bytes) - 1u);
      if (dst_bytes > 0 && pmask == full_mask) {
        llvm::APInt sub = load_le_apint(pbytes.data(), dst_bytes);
        return SymVal{llvm::ConstantInt::get(*sess_.ctx_, sub), sub};
      }
    }
    const unsigned need_bits = static_cast<unsigned>((byte_off + dst_bytes) * 8);
    llvm::Value* v = coerce_pcode_int(ir, src.ir, std::max(src.ir->getType()->getIntegerBitWidth(), need_bits));
    if (byte_off > 0) v = ir.CreateLShr(v, byte_off * 8);
    v = coerce_pcode_int(ir, v, dst_bits);
    return SymVal{v, std::nullopt, std::nullopt, pmask, pbytes};
  }

  SymVal read_unique_slice(ExecStep& s, uint64_t off, uint32_t sz, llvm::IRBuilder<>& ir) {
    const unsigned bits = sz * 8;
    if (sz == 0) {
      llvm::APInt z(1, 0);
      return SymVal{llvm::ConstantInt::get(*sess_.ctx_, z), z};
    }
    for (const auto& u : s.uniques) {
      if (u.offset == off && u.size == sz) return coerce_sv(u.val, bits, ir);
      if (u.offset <= off && off + sz <= u.offset + u.size) {
        return slice_symval(u.val, off - u.offset, sz, ir);
      }
    }
    const uint64_t r_hi = off + sz;
    std::vector<const ExecStep::UniqueSlice*> hits;
    for (const auto& u : s.uniques) {
      if (u.offset < r_hi && u.offset + u.size > off) hits.push_back(&u);
    }
    if (hits.empty()) {
      llvm::Value* opaque =
          sess_.emit_clobber_reg_value(static_cast<uint32_t>(off), sz, sess_.next_clobber_site_id_++, ir);
      return SymVal{opaque, std::nullopt};
    }
    llvm::Value* acc = nullptr;
    bool all_const = true;
    llvm::APInt const_acc(bits, 0);
    uint16_t pmask = 0;
    std::array<uint8_t, 16> pbytes{};
    uint32_t cur_b = 0;
    while (cur_b < sz) {
      const uint64_t cur_off = off + cur_b;
      const ExecStep::UniqueSlice* cover = nullptr;
      for (const auto* u : hits) {
        if (u->offset <= cur_off && cur_off < u->offset + u->size) {
          cover = u;
          break;
        }
      }
      uint32_t chunk = 1;
      SymVal piece;
      if (cover) {
        const uint64_t avail = (cover->offset + cover->size) - cur_off;
        chunk = static_cast<uint32_t>(std::min<uint64_t>(avail, sz - cur_b));
        piece = slice_symval(cover->val, cur_off - cover->offset, chunk, ir);
      } else {
        while (cur_b + chunk < sz) {
          const uint64_t next_off = off + cur_b + chunk;
          bool next_covered = false;
          for (const auto* u : hits) {
            if (u->offset <= next_off && next_off < u->offset + u->size) {
              next_covered = true;
              break;
            }
          }
          if (next_covered) break;
          ++chunk;
        }
        llvm::Value* opaque =
            sess_.emit_clobber_reg_value(static_cast<uint32_t>(cur_off), chunk, sess_.next_clobber_site_id_++, ir);
        piece = SymVal{opaque, std::nullopt};
      }
      if (piece.cval) {
        if (all_const) const_acc |= piece.cval->zext(bits).shl(cur_b * 8);
        for (uint32_t kb = 0; kb < chunk; ++kb) {
          if (cur_b + kb < 16) {
            pmask |= static_cast<uint16_t>(1u << (cur_b + kb));
            pbytes[cur_b + kb] = static_cast<uint8_t>(piece.cval->lshr(kb * 8).trunc(8).getZExtValue());
          }
        }
      } else {
        all_const = false;
        for (uint32_t kb = 0; kb < chunk && kb < 16 && cur_b + kb < 16; ++kb) {
          if ((piece.partial_known_mask >> kb) & 1u) {
            pmask |= static_cast<uint16_t>(1u << (cur_b + kb));
            pbytes[cur_b + kb] = piece.partial_bytes[kb];
          }
        }
      }
      llvm::Value* ext = coerce_pcode_int(ir, materialize_ir(piece, ir), bits);
      if (cur_b > 0) ext = ir.CreateShl(ext, cur_b * 8);
      acc = acc ? ir.CreateOr(acc, ext) : ext;
      cur_b += chunk;
    }
    if (all_const) {
      return SymVal{llvm::ConstantInt::get(*sess_.ctx_, const_acc), const_acc};
    }
    return SymVal{acc, std::nullopt, std::nullopt, pmask, pbytes};
  }

  void write_unique_slice(ExecStep& s, uint64_t off, uint32_t sz, const SymVal& sv, llvm::IRBuilder<>& ir) {
    if (sz == 0) return;
    const uint64_t w_hi = off + sz;
    for (auto& u : s.uniques) {
      if (u.offset <= off && w_hi <= u.offset + u.size) {
        if (u.offset == off && u.size == sz) {
          u.val = sv;
          return;
        }
        const uint32_t rel = static_cast<uint32_t>(off - u.offset);
        const unsigned u_bits = u.size * 8;
        const unsigned shift_bits = rel * 8;
        if (u.val.cval && sv.cval) {
          llvm::APInt mask = llvm::APInt::getBitsSet(u_bits, shift_bits, shift_bits + sz * 8);
          llvm::APInt updated = (*u.val.cval & ~mask) | sv.cval->zext(u_bits).shl(shift_bits);
          u.val = SymVal{llvm::ConstantInt::get(*sess_.ctx_, updated), updated};
          return;
        }
        llvm::APInt clear_mask = ~llvm::APInt::getBitsSet(u_bits, shift_bits, shift_bits + sz * 8);
        llvm::Value* cleared = ir.CreateAnd(coerce_pcode_int(ir, materialize_ir(u.val, ir), u_bits),
                                            llvm::ConstantInt::get(*sess_.ctx_, clear_mask));
        llvm::Value* ins = coerce_pcode_int(ir, materialize_ir(sv, ir), u_bits);
        if (shift_bits > 0) ins = ir.CreateShl(ins, shift_bits);
        llvm::Value* merged = ir.CreateOr(cleared, ins);
        uint16_t pmask = 0;
        std::array<uint8_t, 16> pbytes{};
        if (u.size <= 16) {
          for (uint32_t b = 0; b < u.size; ++b) {
            if (b >= rel && b < rel + sz) {
              const uint32_t sb = b - rel;
              if (sv.cval) {
                pmask |= static_cast<uint16_t>(1u << b);
                pbytes[b] = static_cast<uint8_t>(sv.cval->lshr(sb * 8).trunc(8).getZExtValue());
              } else if (sb < 16 && ((sv.partial_known_mask >> sb) & 1u)) {
                pmask |= static_cast<uint16_t>(1u << b);
                pbytes[b] = sv.partial_bytes[sb];
              }
            } else if (u.val.cval) {
              pmask |= static_cast<uint16_t>(1u << b);
              pbytes[b] = static_cast<uint8_t>(u.val.cval->lshr(b * 8).trunc(8).getZExtValue());
            } else if ((u.val.partial_known_mask >> b) & 1u) {
              pmask |= static_cast<uint16_t>(1u << b);
              pbytes[b] = u.val.partial_bytes[b];
            }
          }
          const uint16_t full_mask = (u.size == 16) ? 0xFFFFu : static_cast<uint16_t>((1u << u.size) - 1u);
          if (pmask == full_mask) {
            llvm::APInt c = load_le_apint(pbytes.data(), u.size);
            u.val = SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c};
            return;
          }
        }
        u.val = SymVal{merged, std::nullopt, std::nullopt, pmask, pbytes};
        return;
      }
    }
    std::vector<ExecStep::UniqueSlice> next_uniques;
    next_uniques.reserve(s.uniques.size() + 2);
    for (auto& u : s.uniques) {
      const uint64_t u_hi = u.offset + u.size;
      if (u_hi <= off || u.offset >= w_hi) {
        next_uniques.push_back(std::move(u));
        continue;
      }
      if (u.offset < off) {
        uint32_t pre_sz = static_cast<uint32_t>(off - u.offset);
        next_uniques.push_back({u.offset, pre_sz, slice_symval(u.val, 0, pre_sz, ir)});
      }
      if (u_hi > w_hi) {
        uint32_t post_sz = static_cast<uint32_t>(u_hi - w_hi);
        next_uniques.push_back({w_hi, post_sz, slice_symval(u.val, w_hi - u.offset, post_sz, ir)});
      }
    }
    next_uniques.push_back({off, sz, sv});
    s.uniques = std::move(next_uniques);
  }

  SymVal read_vn(ExecStep& s, const CachedInsn& cinsn, const PCodeVarnode& vn, llvm::IRBuilder<>& ir) {
    unsigned bits = vn.size * 8;
    auto* ty = llvm::Type::getIntNTy(*sess_.ctx_, bits);
    switch (vn.space) {
      case VarnodeSpace::Const: {
        llvm::APInt c(bits, vn.offset);
        return SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c};
      }
      case VarnodeSpace::Unique: {
        return read_unique_slice(s, vn.offset, vn.size, ir);
      }
      case VarnodeSpace::Register: {
        uint32_t coff = sess_.resolve_reg_compact_off(vn.offset, vn.size);
        if (s.st.reg_known.known(coff, vn.size)) {
          record_reg_dep(coff, vn.size);
          llvm::APInt c = load_le_apint(s.st.regs.data() + coff, vn.size);
          bool is_stk = sess_.opts_.fresh_stack && vn.size == sess_.ptr_bytes_ &&
                        has_exact_stack_ptr(s.st.reg_stack_ptr, coff, vn.size);
          return SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c, std::nullopt, 0, {}, std::nullopt, is_stk};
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
            return SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c};
          }
          if (recon.kind == TwoValReconKind::TwoVal) {
            tv = recon.tv;
          }
        }
        std::optional<VA> iat_slot;
        if (vn.size == sess_.ptr_bytes_) {
          if (auto iit = s.st.reg_iat_slot.find(coff); iit != s.st.reg_iat_slot.end() && iit->second.first == vn.size) {
            iat_slot = iit->second.second;
          }
        }
        auto cit = s.reg_ssa_cache.find(coff);
        if (cit != s.reg_ssa_cache.end() && cit->second.first >= vn.size) {
          llvm::Value* cached = cit->second.second;
          if (cached->getType() != ty) cached = ir.CreateTrunc(cached, ty);
          return SymVal{cached, std::nullopt, tv, pmask, pbytes, iat_slot};
        }
        auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(coff));
        llvm::Value* ld = ir.CreateLoad(ty, gep);
        s.reg_ssa_cache[coff] = {vn.size, ld};
        return SymVal{ld, std::nullopt, tv, pmask, pbytes, iat_slot};
      }
      case VarnodeSpace::Ram: {
        llvm::APInt addr_ap(sess_.ptr_bits_, vn.offset);
        SymVal asv{llvm::ConstantInt::get(*sess_.ctx_, addr_ap), addr_ap};
        return mem_load(s, asv, vn.size, ir);
      }
      default: {
        llvm::APInt z(bits, 0);
        return SymVal{llvm::ConstantInt::get(*sess_.ctx_, z), z};
      }
    }
  }

  void write_vn(ExecStep& s, const PCodeVarnode& vn, const SymVal& raw_sv, llvm::IRBuilder<>& ir) {
    SymVal sv = coerce_sv(raw_sv, vn.size * 8, ir);
    switch (vn.space) {
      case VarnodeSpace::Unique: {
        write_unique_slice(s, vn.offset, vn.size, sv, ir);
        break;
      }
      case VarnodeSpace::Register: {
        uint32_t coff = sess_.resolve_reg_compact_off(vn.offset, vn.size);
        erase_overlapping_twoval(s.st.reg_twoval, coff, vn.size);
        erase_overlapping_range(s.st.reg_iat_slot, coff, vn.size);
        erase_overlapping_range(s.st.reg_stack_ptr, coff, vn.size);
        llvm::Value* reg_ir = materialize_ir(sv, ir);
        if (sv.cval) {
          store_le_apint(s.st.regs.data() + coff, *sv.cval, vn.size);
          s.st.reg_known.mark(coff, vn.size, true);
          if (sess_.opts_.fresh_stack) {
            if (s.st.reg_stack_taint.any(coff, vn.size)) {
              s.block_stack_taint.mark(coff, vn.size, true);
            }
            bool has_prov = (vn.size == sess_.ptr_bytes_ && sv.is_stack_ptr && sv.cval->getBitWidth() <= 64);
            if (has_prov) s.st.reg_stack_ptr[coff] = {vn.size, 1};
            s.st.reg_stack_taint.mark(coff, vn.size, has_prov);
            if (has_prov) s.block_stack_taint.mark(coff, vn.size, true);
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
          if (sess_.opts_.fresh_stack) {
            if (s.st.reg_stack_taint.any(coff, vn.size)) {
              s.block_stack_taint.mark(coff, vn.size, true);
            }
            bool is_stk = (vn.size > 1) && sess_.may_alias_local_stack(reg_ir, s);
            s.st.reg_stack_taint.mark(coff, vn.size, is_stk);
            if (is_stk) s.block_stack_taint.mark(coff, vn.size, true);
          }
          if (sv.twoval && vn.size <= 8) {
            s.st.reg_twoval[coff] = {vn.size, *sv.twoval};
          }
          if (sv.iat_slot_va && vn.size == sess_.ptr_bytes_) {
            s.st.reg_iat_slot[coff] = {vn.size, *sv.iat_slot_va};
          }
        }
        sess_.invalidate_reg_cache(s, coff, vn.size);
        s.reg_ssa_cache[coff] = {vn.size, reg_ir};
        auto idx_rip = sess_.reg_by_name_.find(ip_reg_name(sess_.arch_));
        if (idx_rip == sess_.reg_by_name_.end() || coff != idx_rip->second.first) {
          auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(coff));
          ir.CreateStore(reg_ir, gep);
        }
        // Apply shared sub-register write policy (x86-64 32-bit GPR writes zero-extend to 64 bits).
        const bool is_gpr64_base = sess_.gpr64_compact_offs_.contains(coff);
        const SubRegWritePlan wr_plan =
            plan_subreg_write(sess_.arch_, is_gpr64_base, is_gpr64_base ? 8u : vn.size, 0u, vn.size);
        if (wr_plan.policy == SubRegWritePolicy::ZeroExtendFull) {
          const uint32_t hi_off = coff + wr_plan.zero_hi_byte_offset;
          const uint32_t hi_sz = wr_plan.zero_hi_bytes;
          std::memset(s.st.regs.data() + hi_off, 0, hi_sz);
          s.st.reg_known.mark(hi_off, hi_sz, true);
          if (sess_.opts_.fresh_stack) s.st.reg_stack_taint.mark(hi_off, hi_sz, false);
          erase_overlapping_range(s.st.reg_stack_ptr, hi_off, hi_sz);
          erase_overlapping_twoval(s.st.reg_twoval, hi_off, hi_sz);
          erase_overlapping_range(s.st.reg_iat_slot, hi_off, hi_sz);
          if (!sv.cval && sv.twoval) {
            s.st.reg_twoval[coff] = {wr_plan.parent_bytes, TwoVal{sv.twoval->v0, sv.twoval->v1, 64,
                                                                  sv.twoval->origin_id, sv.twoval->inverted}};
          }
          sess_.invalidate_reg_cache(s, hi_off, hi_sz);
          auto* gep_hi = ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(hi_off));
          ir.CreateStore(llvm::ConstantInt::get(llvm::Type::getIntNTy(*sess_.ctx_, hi_sz * 8), 0), gep_hi);
        }
        break;
      }
      case VarnodeSpace::Ram: {
        llvm::APInt addr_ap(sess_.ptr_bits_, vn.offset);
        SymVal asv{llvm::ConstantInt::get(*sess_.ctx_, addr_ap), addr_ap};
        mem_store(s, asv, sv, vn.size, ir);
        break;
      }
      default:
        break;
    }
  }

  uint64_t open_twoval_origin(ExecStep& step, VA pc, uint32_t op_idx) {
    auto [it, inserted] = sess_.twoval_site_origins_.emplace(std::make_pair(pc, op_idx), sess_.next_twoval_origin_id_);
    if (inserted) ++sess_.next_twoval_origin_id_;
    const uint64_t oid = it->second;
    for (auto& [off, ent] : step.st.reg_twoval) {
      if (ent.second.origin_id == oid) ent.second = ent.second.strip_origin();
    }
    for (auto& [va, ent] : step.st.mem_twoval) {
      if (ent.second.origin_id == oid) ent.second = ent.second.strip_origin();
    }
    for (auto& u : step.uniques) {
      if (u.val.twoval && u.val.twoval->origin_id == oid) u.val.twoval = u.val.twoval->strip_origin();
    }
    return oid;
  }

  void pin_twoval_origin(ExecStep& fs, llvm::BasicBlock* bb, uint64_t oid, bool outcome) {
    if (oid == 0) return;
    llvm::IRBuilder<> pir(bb);
    auto idx_rip = sess_.reg_by_name_.find(ip_reg_name(sess_.arch_));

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
      const bool had_taint = sess_.opts_.fresh_stack && fs.st.reg_stack_taint.any(coff, sz);
      const bool pin_is_stk = had_taint && sz == sess_.ptr_bytes_ && sess_.is_local_stack_va(c);
      erase_overlapping_range(fs.st.reg_stack_ptr, coff, sz);
      if (pin_is_stk) {
        fs.st.reg_stack_ptr[coff] = {sz, 1};
      }
      if (sess_.opts_.fresh_stack) {
        fs.st.reg_stack_taint.mark(coff, sz, pin_is_stk);
        fs.block_stack_taint.mark(coff, sz, pin_is_stk);
      }
      sess_.invalidate_reg_cache(fs, coff, sz);
      if (idx_rip == sess_.reg_by_name_.end() || coff != idx_rip->second.first) {
        auto* gep = pir.CreateInBoundsGEP(pir.getInt8Ty(), sess_.out_regs_, pir.getInt64(coff));
        llvm::Value* pin_v =
            pin_is_stk ? sess_.emit_stack_va_ir(c, sz * 8, pir) : llvm::ConstantInt::get(*sess_.ctx_, cv);
        pir.CreateStore(pin_v, gep);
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
      const bool had_stk = sess_.opts_.fresh_stack && (has_exact_stack_ptr(fs.st.mem_stack_ptr, va, sz) ||
                                                       fs.st.sym_stack_ptr_spilled || fs.st.stack_addr_escaped);
      const bool pin_is_stk = had_stk && sz == sess_.ptr_bytes_ && sess_.is_local_stack_va(c);
      erase_overlapping_range(fs.st.mem_stack_ptr, va, sz);
      if (pin_is_stk) {
        fs.st.mem_stack_ptr[va] = {sz, 1};
        if (int aidx = sess_.find_arena_index(va, sz); aidx >= 0) {
          if (llvm::AllocaInst* aai = sess_.live_arena_alloca(static_cast<size_t>(aidx))) {
            uint64_t rel = va - sess_.arenas_[static_cast<size_t>(aidx)].base_va;
            auto* gep = pir.CreateInBoundsGEP(pir.getInt8Ty(), aai, pir.getInt64(rel));
            pir.CreateStore(sess_.emit_stack_va_ir(c, sz * 8, pir), gep);
          }
        }
      }
      for (uint32_t b = 0; b < sz; ++b) {
        fs.st.mem_ov.set(va + b, static_cast<uint8_t>((c >> (b * 8)) & 0xFFULL));
      }
      sess_.invalidate_mem_cache(fs, va, sz);
    }

    for (auto& u : fs.uniques) {
      if (!u.val.cval && u.val.twoval && u.val.twoval->origin_id == oid) {
        unsigned bw = u.val.ir->getType()->getIntegerBitWidth();
        llvm::APInt cv(bw, u.val.twoval->val_for(outcome));
        u.val = SymVal{llvm::ConstantInt::get(*sess_.ctx_, cv), cv};
      }
    }
  }

  void emit_fastfail(ExecStep& s, llvm::IRBuilder<>& ir) {
    ++sess_.rep_.fastfails;
    llvm::Value* code_v = sess_.load_reg_arg(s, sess_.arch_ == Arch::X86_64 ? "RCX" : "ECX", ir);
    emit_fastfail_intrinsic(ir, *sess_.mod_, sess_.arch_, code_v);
  }

  void invalidate_opaque_insn_side_effects(ExecStep& s, const CachedInsn& cinsn, bool always_invalidate_mem,
                                           llvm::IRBuilder<>& ir) {
    s.mem_ssa_cache.clear();
    s.st.mem_twoval.clear();
    s.st.mem_iat_slot.clear();
    bool writes_mem = false;
    for (const auto& opnd : cinsn.dis.operands) {
      if (opnd.type == "mem" && (opnd.access == "write" || opnd.access == "readwrite")) {
        writes_mem = true;
        break;
      }
    }
    if (writes_mem || always_invalidate_mem) {
      s.st.mem_stack_ptr.clear();
      sess_.invalidate_writable_image(s.st);
      sess_.invalidate_non_arena_mem_ov(s.st, /*invalidate_stack=*/true);
    }
    const uint64_t clobber_site_id = sess_.next_clobber_site_id_++;
    auto clobber_sys_reg = [&](const std::string& raw_reg) {
      std::string rname = to_upper_ascii(raw_reg);
      if (rname == "RFLAGS" || rname == "EFLAGS" || rname == "FLAGS") {
        for (const char* fl : kX86CoreStatusFlags) {
          auto fit = sess_.reg_by_name_.find(fl);
          if (fit == sess_.reg_by_name_.end()) continue;
          auto [foff, fsz] = fit->second;
          erase_overlapping_twoval(s.st.reg_twoval, foff, fsz);
          s.st.reg_known.mark(foff, fsz, false);
          sess_.invalidate_reg_cache(s, foff, fsz);
          llvm::Value* fval = sess_.emit_clobber_reg_value(foff, fsz, clobber_site_id, ir);
          s.reg_ssa_cache[foff] = {fsz, fval};
          ir.CreateStore(fval, ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(foff)));
        }
        return;
      }
      auto rit = sess_.reg_by_name_.find(rname);
      if (rit == sess_.reg_by_name_.end()) return;
      auto [off, sz] = rit->second;
      if (sess_.arch_ == Arch::X86_64 && sz == 4 && sess_.gpr64_compact_offs_.contains(off)) {
        erase_overlapping_twoval(s.st.reg_twoval, off, 8);
        erase_overlapping_range(s.st.reg_iat_slot, off, 8);
        erase_overlapping_range(s.st.reg_stack_ptr, off, 8);
        s.st.reg_known.mark(off, 8, false);
        if (sess_.opts_.fresh_stack) s.st.reg_stack_taint.mark(off, 8, false);
        sess_.invalidate_reg_cache(s, off, 8);
        llvm::Value* lo32 = sess_.emit_clobber_reg_value(off, 4, sess_.next_clobber_site_id_++, ir);
        llvm::Value* ext64 = ir.CreateZExt(lo32, ir.getInt64Ty());
        s.reg_ssa_cache[off] = {8, ext64};
        ir.CreateStore(ext64, ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(off)));
      } else {
        erase_overlapping_twoval(s.st.reg_twoval, off, sz);
        erase_overlapping_range(s.st.reg_iat_slot, off, sz);
        erase_overlapping_range(s.st.reg_stack_ptr, off, sz);
        s.st.reg_known.mark(off, sz, false);
        if (sess_.opts_.fresh_stack) s.st.reg_stack_taint.mark(off, sz, false);
        sess_.invalidate_reg_cache(s, off, sz);
        if (sz > 0 && sz <= 16) {
          llvm::Value* val = sess_.emit_clobber_reg_value(off, sz, sess_.next_clobber_site_id_++, ir);
          s.reg_ssa_cache[off] = {sz, val};
          ir.CreateStore(val, ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(off)));
        } else if (sz > 16) {
          for (uint32_t c = 0; c < sz; c += 16) {
            uint32_t chunk = std::min<uint32_t>(16, sz - c);
            llvm::Value* val = sess_.emit_clobber_reg_value(off + c, chunk, sess_.next_clobber_site_id_++, ir);
            ir.CreateStore(val, ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(off + c)));
          }
        }
      }
    };
    for (const auto& opnd : cinsn.dis.operands) {
      if (opnd.type == "reg" && (opnd.access == "write" || opnd.access == "readwrite")) {
        clobber_sys_reg(opnd.reg);
      }
    }
    for (const std::string& imp_reg :
         sess_.disasm_.implicit_written_regs(cinsn.dis.raw_bytes.data(), cinsn.dis.raw_bytes.size())) {
      clobber_sys_reg(imp_reg);
    }
  }

  // Returns true if the special instruction terminates the current execution path.
  bool emit_special_insn(ExecStep& s, const CachedInsn& cinsn, llvm::IRBuilder<>& ir) {
    if (cinsn.special == SpecialInsnKind::Trap) {
      emit_trap_intrinsic(ir, *sess_.mod_);
      return true;
    }
    if (cinsn.special == SpecialInsnKind::FastFail) {
      emit_fastfail(s, ir);
      return true;
    }
    if (cinsn.special == SpecialInsnKind::ShadowStackNoop) {
      return false;
    }
    if (cinsn.special == SpecialInsnKind::Mfence) {
      ir.CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
      return false;
    }
    if (cinsn.special == SpecialInsnKind::Lfence) {
      ir.CreateFence(llvm::AtomicOrdering::Acquire);
      return false;
    }
    if (cinsn.special == SpecialInsnKind::Sfence) {
      ir.CreateFence(llvm::AtomicOrdering::Release);
      return false;
    }
    auto store_zext32 = [&](const char* rname, llvm::Value* v32) {
      auto [off, sz] = sess_.reg_by_name_.at(rname);
      erase_overlapping_twoval(s.st.reg_twoval, off, sz);
      erase_overlapping_range(s.st.reg_iat_slot, off, sz);
      erase_overlapping_range(s.st.reg_stack_ptr, off, sz);
      s.st.reg_known.mark(off, sz, false);
      if (sess_.opts_.fresh_stack) s.st.reg_stack_taint.mark(off, sz, false);
      sess_.invalidate_reg_cache(s, off, sz);
      llvm::Value* ext = (sz == 8) ? ir.CreateZExt(v32, ir.getInt64Ty()) : v32;
      s.reg_ssa_cache[off] = {sz, ext};
      ir.CreateStore(ext, ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(off)));
    };
    auto store_const32 = [&](const char* rname, uint32_t v) {
      store_zext32(rname, ir.getInt32(v));
      auto [off, sz] = sess_.reg_by_name_.at(rname);
      uint64_t v64 = v;
      std::memcpy(s.st.regs.data() + off, &v64, sz);
      s.st.reg_known.mark(off, sz, true);
    };
    if (cinsn.special == SpecialInsnKind::Cpuid) {
      auto load_low32 = [&](const char* rname) -> llvm::Value* {
        auto [off, _] = sess_.reg_by_name_.at(rname);
        if (s.st.reg_known.known(off, 4)) {
          return llvm::ConstantInt::get(*sess_.ctx_, load_le_apint(s.st.regs.data() + off, 4));
        }
        return ir.CreateLoad(ir.getInt32Ty(), ir.CreateInBoundsGEP(ir.getInt8Ty(), sess_.out_regs_, ir.getInt64(off)));
      };
      if (!sess_.opts_.concrete_cpuid.empty()) {
        auto [leaf_off, _l] = sess_.reg_by_name_.at(sess_.arch_ == Arch::X86_64 ? "RAX" : "EAX");
        if (s.st.reg_known.known(leaf_off, 4)) {
          auto leaf = static_cast<uint32_t>(load_le_apint(s.st.regs.data() + leaf_off, 4).getZExtValue());
          auto [sub_off, _s] = sess_.reg_by_name_.at(sess_.arch_ == Arch::X86_64 ? "RCX" : "ECX");
          std::optional<uint32_t> subleaf;
          if (s.st.reg_known.known(sub_off, 4)) {
            subleaf = static_cast<uint32_t>(load_le_apint(s.st.regs.data() + sub_off, 4).getZExtValue());
          }
          if (auto hit = lookup_cpuid(sess_.opts_.concrete_cpuid, leaf, subleaf)) {
            store_const32(sess_.arch_ == Arch::X86_64 ? "RAX" : "EAX", (*hit)[0]);
            store_const32(sess_.arch_ == Arch::X86_64 ? "RBX" : "EBX", (*hit)[1]);
            store_const32(sess_.arch_ == Arch::X86_64 ? "RCX" : "ECX", (*hit)[2]);
            store_const32(sess_.arch_ == Arch::X86_64 ? "RDX" : "EDX", (*hit)[3]);
            return false;
          }
        }
      }
      llvm::Value* res =
          emit_x86_cpuid_intrinsic(ir, *sess_.mod_, load_low32(sess_.arch_ == Arch::X86_64 ? "RAX" : "EAX"),
                                   load_low32(sess_.arch_ == Arch::X86_64 ? "RCX" : "ECX"));
      store_zext32(sess_.arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateExtractValue(res, 0));
      store_zext32(sess_.arch_ == Arch::X86_64 ? "RBX" : "EBX", ir.CreateExtractValue(res, 1));
      store_zext32(sess_.arch_ == Arch::X86_64 ? "RCX" : "ECX", ir.CreateExtractValue(res, 2));
      store_zext32(sess_.arch_ == Arch::X86_64 ? "RDX" : "EDX", ir.CreateExtractValue(res, 3));
      return false;
    }
    if (cinsn.special == SpecialInsnKind::Rdtsc || cinsn.special == SpecialInsnKind::Rdtscp) {
      if (sess_.opts_.concrete_tsc) {
        uint64_t tsc = *sess_.opts_.concrete_tsc;
        store_const32(sess_.arch_ == Arch::X86_64 ? "RAX" : "EAX", static_cast<uint32_t>(tsc));
        store_const32(sess_.arch_ == Arch::X86_64 ? "RDX" : "EDX", static_cast<uint32_t>(tsc >> 32));
        if (cinsn.special == SpecialInsnKind::Rdtscp) {
          store_const32(sess_.arch_ == Arch::X86_64 ? "RCX" : "ECX", 0);
        }
        return false;
      }
      if (cinsn.special == SpecialInsnKind::Rdtsc) {
        llvm::Value* tsc = emit_x86_rdtsc_intrinsic(ir, *sess_.mod_);
        store_zext32(sess_.arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateTrunc(tsc, ir.getInt32Ty()));
        store_zext32(sess_.arch_ == Arch::X86_64 ? "RDX" : "EDX",
                     ir.CreateTrunc(ir.CreateLShr(tsc, 32), ir.getInt32Ty()));
      } else {
        llvm::Value* res = emit_x86_rdtscp_intrinsic(ir, *sess_.mod_);
        store_zext32(sess_.arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateExtractValue(res, 0));
        store_zext32(sess_.arch_ == Arch::X86_64 ? "RDX" : "EDX", ir.CreateExtractValue(res, 1));
        store_zext32(sess_.arch_ == Arch::X86_64 ? "RCX" : "ECX", ir.CreateExtractValue(res, 2));
      }
      return false;
    }
    if (cinsn.special == SpecialInsnKind::SysInsn) {
      emit_x86_sys_insn_intrinsic(ir, *sess_.mod_, sess_.arch_, cinsn.dis.va);
      invalidate_opaque_insn_side_effects(s, cinsn, /*always_invalidate_mem=*/true, ir);
    }
    return false;
  }

  template <typename ApFn>
  void eval_bin_op(ExecStep& s, const CachedInsn& cinsn, const PCodeOp& op, ghidra::OpCode opc, ApFn ap_fn,
                   llvm::IRBuilder<>& ir) {
    SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
    unsigned bw = a.ir->getType()->getIntegerBitWidth();
    SymVal rhs = (op.inputs[1] == op.inputs[0]) ? a : read_vn(s, cinsn, op.inputs[1], ir);
    SymVal b = coerce_sv(rhs, bw, ir);
    if (a.cval && b.cval) {
      llvm::APInt r = ap_fn(*a.cval, *b.cval);
      bool out_stk = false;
      if (sess_.opts_.fresh_stack && r.getBitWidth() == sess_.ptr_bits_) {
        const bool a_loc = sess_.is_local_stack_va(a.cval->getZExtValue());
        const bool b_loc = sess_.is_local_stack_va(b.cval->getZExtValue());
        const bool r_loc = sess_.is_local_stack_va(r.getZExtValue());
        const bool small_int = r.isZero() || r.getLimitedValue() < 0x10000 || (-r).getLimitedValue() < 0x10000;
        if (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB) {
          if (a.is_stack_ptr != b.is_stack_ptr) {
            out_stk = true;
          } else if (a.is_stack_ptr && b.is_stack_ptr) {
            out_stk = !(a_loc && b_loc) && (r_loc || !small_int);
          }
        } else if (opc == ghidra::CPUI_INT_XOR) {
          if (a.is_stack_ptr != b.is_stack_ptr) {
            out_stk = true;
          } else if (a.is_stack_ptr && b.is_stack_ptr) {
            out_stk = !(a_loc && b_loc) && (r_loc || !small_int);
          }
        } else if (opc == ghidra::CPUI_INT_AND) {
          auto is_small_low_mask = [](const llvm::APInt& m) {
            return !m.isNegative() && m.getLimitedValue() < 0x10000;
          };
          if (a.is_stack_ptr && b.is_stack_ptr) {
            out_stk = !r.isZero();
          } else if (a.is_stack_ptr && !b.is_stack_ptr) {
            out_stk = !b.cval->isZero() && !is_small_low_mask(*b.cval);
          } else if (b.is_stack_ptr && !a.is_stack_ptr) {
            out_stk = !a.cval->isZero() && !is_small_low_mask(*a.cval);
          }
        } else if (opc == ghidra::CPUI_INT_OR) {
          out_stk = (a.is_stack_ptr || b.is_stack_ptr) && !a.cval->isAllOnes() && !b.cval->isAllOnes();
        } else if (opc == ghidra::CPUI_INT_MULT) {
          out_stk = (a.is_stack_ptr != b.is_stack_ptr) && !a.cval->isZero() && !b.cval->isZero();
        }
      }
      write_vn(s, *op.output,
               SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r, std::nullopt, 0, {}, std::nullopt, out_stk}, ir);
      return;
    }
    if ((opc == ghidra::CPUI_INT_XOR || opc == ghidra::CPUI_INT_SUB) && a.ir == b.ir) {
      llvm::APInt z(bw, 0);
      write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, z), z}, ir);
      return;
    }
    // Sound absorbing & identity algebraic folds so cancelled symbolic values stay concrete.
    if (opc == ghidra::CPUI_INT_AND) {
      if ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero())) {
        llvm::APInt z(bw, 0);
        write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, z), z}, ir);
        return;
      }
      if ((a.cval && a.cval->isAllOnes()) || a.ir == b.ir) {
        write_vn(s, *op.output, b, ir);
        return;
      }
      if (b.cval && b.cval->isAllOnes()) {
        write_vn(s, *op.output, a, ir);
        return;
      }
    } else if (opc == ghidra::CPUI_INT_OR) {
      if ((a.cval && a.cval->isAllOnes()) || (b.cval && b.cval->isAllOnes())) {
        llvm::APInt ones = llvm::APInt::getAllOnes(bw);
        write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, ones), ones}, ir);
        return;
      }
      if ((a.cval && a.cval->isZero()) || a.ir == b.ir) {
        write_vn(s, *op.output, b, ir);
        return;
      }
      if (b.cval && b.cval->isZero()) {
        write_vn(s, *op.output, a, ir);
        return;
      }
    } else if (opc == ghidra::CPUI_INT_MULT) {
      if ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero())) {
        llvm::APInt z(bw, 0);
        write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, z), z}, ir);
        return;
      }
      if (a.cval && a.cval->isOne()) {
        write_vn(s, *op.output, b, ir);
        return;
      }
      if (b.cval && b.cval->isOne()) {
        write_vn(s, *op.output, a, ir);
        return;
      }
    } else if (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_XOR) {
      if (a.cval && a.cval->isZero()) {
        write_vn(s, *op.output, b, ir);
        return;
      }
      if (b.cval && b.cval->isZero()) {
        write_vn(s, *op.output, a, ir);
        return;
      }
    } else if (opc == ghidra::CPUI_INT_SUB) {
      if (b.cval && b.cval->isZero()) {
        write_vn(s, *op.output, a, ir);
        return;
      }
    }

    // TwoVal propagation through binary operations (correlated origin-tracking abstract domain).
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
                  opc == ghidra::CPUI_INT_LEFT || opc == ghidra::CPUI_INT_RIGHT || opc == ghidra::CPUI_INT_SRIGHT ||
                  opc == ghidra::CPUI_INT_EQUAL || opc == ghidra::CPUI_INT_NOTEQUAL || opc == ghidra::CPUI_INT_LESS ||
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
        write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, collapsed_val), collapsed_val}, ir);
        return;
      }
    }

    // Online LLVM algebraic simplification cancels `X ^ (A ^ X) -> A`, `(X + A) - X -> A`, etc.
    llvm::Value* a_ir = materialize_ir(a, ir);
    llvm::Value* b_ir = materialize_ir(b, ir);
    unsigned llvm_bin_opc = 0;
    if (opc == ghidra::CPUI_INT_ADD) llvm_bin_opc = llvm::Instruction::Add;
    else if (opc == ghidra::CPUI_INT_SUB) llvm_bin_opc = llvm::Instruction::Sub;
    else if (opc == ghidra::CPUI_INT_XOR) llvm_bin_opc = llvm::Instruction::Xor;
    else if (opc == ghidra::CPUI_INT_AND) llvm_bin_opc = llvm::Instruction::And;
    else if (opc == ghidra::CPUI_INT_OR) llvm_bin_opc = llvm::Instruction::Or;
    if (llvm_bin_opc != 0) {
      if (llvm::Value* simp = llvm::simplifyBinOp(static_cast<llvm::Instruction::BinaryOps>(llvm_bin_opc), a_ir, b_ir,
                                                  sess_.mod_->getDataLayout())) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(simp)) {
          write_vn(s, *op.output, SymVal{ci, ci->getValue()}, ir);
          return;
        }
        write_vn(s, *op.output, SymVal{simp, std::nullopt, out_tv}, ir);
        return;
      }
    }
    llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {a_ir, b_ir}, op.output->size);
    write_vn(s, *op.output, SymVal{res, std::nullopt, out_tv}, ir);
  }

  void eval_cmp_op(ExecStep& s, const CachedInsn& cinsn, const PCodeOp& op, llvm::CmpInst::Predicate pred,
                   llvm::IRBuilder<>& ir) {
    SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
    unsigned bw = a.ir->getType()->getIntegerBitWidth();
    SymVal rhs = (op.inputs[1] == op.inputs[0]) ? a : read_vn(s, cinsn, op.inputs[1], ir);
    SymVal b = coerce_sv(rhs, bw, ir);
    unsigned out_bits = op.output->size * 8;
    if (a.cval && b.cval) {
      bool r = llvm::ICmpInst::compare(*a.cval, *b.cval, pred);
      llvm::APInt rv(out_bits, r ? 1 : 0);
      write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, rv), rv}, ir);
      return;
    }
    if (a.ir == b.ir) {
      bool r = (pred == llvm::CmpInst::ICMP_EQ || pred == llvm::CmpInst::ICMP_ULE || pred == llvm::CmpInst::ICMP_SLE);
      llvm::APInt rv(out_bits, r ? 1 : 0);
      write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, rv), rv}, ir);
      return;
    }
    if ((pred == llvm::CmpInst::ICMP_ULT && b.cval && b.cval->isZero()) ||
        (pred == llvm::CmpInst::ICMP_ULE && a.cval && a.cval->isZero())) {
      bool r = (pred == llvm::CmpInst::ICMP_ULE);
      llvm::APInt rv(out_bits, r ? 1 : 0);
      write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, rv), rv}, ir);
      return;
    }
    std::optional<TwoVal> out_tv;
    if (bw <= 64) {
      auto eval_cmp_tv = [&](const llvm::APInt& x0, const llvm::APInt& y0, const llvm::APInt& x1, const llvm::APInt& y1,
                             uint64_t oid) -> bool {
        uint64_t r0 = llvm::ICmpInst::compare(x0, y0, pred) ? 1ULL : 0ULL;
        uint64_t r1 = llvm::ICmpInst::compare(x1, y1, pred) ? 1ULL : 0ULL;
        if (r0 == r1) {
          llvm::APInt rv(out_bits, r0);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, rv), rv}, ir);
          return true;
        }
        out_tv = make_twoval_opt(r0, r1, out_bits, oid);
        return false;
      };
      if (a.twoval && b.cval) {
        if (eval_cmp_tv(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval, llvm::APInt(bw, a.twoval->val_for(true)),
                        *b.cval, a.twoval->origin_id)) {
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
    llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {materialize_ir(a, ir), materialize_ir(b, ir)},
                                           op.output->size);
    write_vn(s, *op.output, SymVal{res, std::nullopt, out_tv}, ir);
  }

  // Executes one P-Code op. Returns true if the current execution frame forked or terminated.
  bool step_pcode_op(ExecStep& s, const CachedInsn& cinsn, const std::vector<PCodeOp>& ops,
                     std::vector<ExecStep>& stack, llvm::IRBuilder<>& ir) {
    const PCodeOp& op = ops[s.op_idx];
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);
    const VA insn_next_va = cinsn.dis.va + cinsn.dis.length;
    const bool has_more_insns = (s.insn_idx + 1 < blk_.insns.size());
    auto read_rhs = [&](const SymVal& lhs) -> SymVal {
      return op.inputs[1] == op.inputs[0] ? lhs : read_vn(s, cinsn, op.inputs[1], ir);
    };

    switch (opc) {
      case ghidra::CPUI_COPY:
        write_vn(s, *op.output, read_vn(s, cinsn, op.inputs[0], ir), ir);
        return false;

      case ghidra::CPUI_LOAD: {
        const LockedAtomicPlan& plan = cinsn.atomic_plan;
        if (s.atomic_active && plan.kind == LockedAtomicKind::Rmw) {
          if (plan.has_post_store_load(s.op_idx) && s.atomic_new_val) {
            write_vn(s, *op.output, SymVal{s.atomic_new_val, std::nullopt}, ir);
            return false;
          }
          if (plan.has_pre_store_load(s.op_idx) && s.atomic_old_val) {
            write_vn(s, *op.output, SymVal{s.atomic_old_val, std::nullopt}, ir);
            return false;
          }
        }
        SymVal addr = coerce_sv(read_vn(s, cinsn, op.inputs[1], ir), sess_.ptr_bits_, ir);
        if (plan.kind != LockedAtomicKind::None && s.op_idx == plan.first_load_idx) {
          const bool local_stack_slot = addr.cval && sess_.is_local_stack_va(addr.cval->getZExtValue()) &&
                                        plan.width_bytes <= sess_.stack_arena_end_ - addr.cval->getZExtValue();
          const bool is_private_local_stack =
              local_stack_slot && (!s.st.stack_addr_escaped || !sess_.opts_.memory.symbolic_store_invalidates_stack);
          if (!is_private_local_stack) {
            const uint32_t abytes = plan.width_bytes;
            const unsigned abits = abytes * 8;
            llvm::Value* ptr = resolve_mem_ptr(addr, abytes, ir);
            auto invalidate_atomic_mem = [&]() {
              if (addr.cval) {
                invalidate_concrete_store_shadow(s, addr.cval->getZExtValue(), abytes, /*mark_dirty_ov=*/true);
              } else {
                invalidate_symbolic_store_mem(s, addr, abytes);
              }
            };
            if (plan.kind == LockedAtomicKind::Rmw) {
              SymVal rhs_sv = coerce_sv(read_vn(s, cinsn, plan.rmw_rhs, ir), abits, ir);
              check_stack_ptr_escape(s, addr, rhs_sv, abytes);
              invalidate_atomic_mem();
              llvm::Value* rhs_ir = materialize_ir(rhs_sv, ir);
              s.atomic_old_val = ir.CreateAtomicRMW(plan.rmw_op, ptr, rhs_ir, llvm::Align(abytes),
                                                    llvm::AtomicOrdering::SequentiallyConsistent);
              s.atomic_new_val = compute_atomic_rmw_new_val(ir, plan.rmw_op, s.atomic_old_val, rhs_ir);
              s.atomic_active = true;
              write_vn(s, *op.output, SymVal{s.atomic_old_val, std::nullopt}, ir);
              return false;
            }
            SymVal exp_sv = coerce_sv(read_vn(s, cinsn, plan.cmp_expected, ir), abits, ir);
            SymVal des_sv = coerce_sv(read_vn(s, cinsn, plan.cmp_desired, ir), abits, ir);
            check_stack_ptr_escape(s, addr, des_sv, abytes);
            invalidate_atomic_mem();
            llvm::AtomicCmpXchgInst* cx = ir.CreateAtomicCmpXchg(
                ptr, materialize_ir(exp_sv, ir), materialize_ir(des_sv, ir), llvm::Align(abytes),
                llvm::AtomicOrdering::SequentiallyConsistent, llvm::AtomicOrdering::SequentiallyConsistent);
            s.atomic_old_val = ir.CreateExtractValue(cx, 0);
            s.atomic_active = true;
            write_vn(s, *op.output, SymVal{s.atomic_old_val, std::nullopt}, ir);
            return false;
          }
        }
        if (!addr.cval && addr.twoval &&
            (sess_.opts_.fork_policy.fork_two_val_loads ||
             in_va_ranges(nk_.addr, sess_.opts_.call_boundary.internal_ranges))) {
          uint64_t fork_oid = addr.twoval->origin_id;
          VA va0 = addr.twoval->val_for(false);
          VA va1 = addr.twoval->val_for(true);
          llvm::APInt val0, val1;
          if (sess_.read_concrete_mem(va0, op.output->size, s.st, val0) &&
              sess_.read_concrete_mem(va1, op.output->size, s.st, val1)) {
            const bool stk0 = sess_.opts_.fresh_stack && op.output->size == sess_.ptr_bytes_ &&
                              has_exact_stack_ptr(s.st.mem_stack_ptr, va0, op.output->size);
            const bool stk1 = sess_.opts_.fresh_stack && op.output->size == sess_.ptr_bytes_ &&
                              has_exact_stack_ptr(s.st.mem_stack_ptr, va1, op.output->size);
            if (val0 == val1) {
              write_vn(
                  s, *op.output,
                  SymVal{
                      llvm::ConstantInt::get(*sess_.ctx_, val0), val0, std::nullopt, 0, {}, std::nullopt, stk0 && stk1},
                  ir);
              return false;
            }
            // Branchless 2-way concrete table load: fork into concrete `val0` / `val1` arms
            // and pin all state values sharing `fork_oid`.
            const bool cmp_as_stack = sess_.opts_.fresh_stack && sess_.is_local_stack_va(va1) &&
                                      (addr.is_stack_ptr || sess_.may_alias_local_stack(addr.ir, s));
            llvm::Value* va1_ir = cmp_as_stack
                                      ? sess_.emit_stack_va_ir(va1, addr.ir->getType()->getIntegerBitWidth(), ir)
                                      : llvm::ConstantInt::get(addr.ir->getType(), va1);
            llvm::Value* cond_i1 = ir.CreateICmpEQ(addr.ir, va1_ir);
            auto* t_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkT", sess_.out_fn_);
            auto* f_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkF", sess_.out_fn_);
            sess_.node_fork_bbs_[nk_].push_back(t_bb);
            sess_.node_fork_bbs_[nk_].push_back(f_bb);
            ir.CreateCondBr(cond_i1, t_bb, f_bb);

            ExecStep ft = s;
            ft.dst_bb = t_bb;
            ft.reg_ssa_cache.clear();
            ft.op_idx = s.op_idx + 1;
            ft.st.branch_tag = 1;
            pin_twoval_origin(ft, t_bb, fork_oid, /*outcome=*/true);
            {
              llvm::IRBuilder<> fir(t_bb);
              write_vn(ft, *op.output,
                       SymVal{llvm::ConstantInt::get(*sess_.ctx_, val1), val1, std::nullopt, 0, {}, std::nullopt, stk1},
                       fir);
            }

            ExecStep ff = std::move(s);
            ff.dst_bb = f_bb;
            ff.reg_ssa_cache.clear();
            ff.op_idx += 1;
            ff.st.branch_tag = 2;
            pin_twoval_origin(ff, f_bb, fork_oid, /*outcome=*/false);
            {
              llvm::IRBuilder<> fir(f_bb);
              write_vn(ff, *op.output,
                       SymVal{llvm::ConstantInt::get(*sess_.ctx_, val0), val0, std::nullopt, 0, {}, std::nullopt, stk0},
                       fir);
            }

            stack.push_back(std::move(ff));
            stack.push_back(std::move(ft));
            return true;
          }
        }
        write_vn(s, *op.output, mem_load(s, addr, op.output->size, ir), ir);
        return false;
      }

      case ghidra::CPUI_STORE: {
        if (s.atomic_active && s.op_idx == cinsn.atomic_plan.store_idx) {
          return false;
        }
        SymVal addr = coerce_sv(read_vn(s, cinsn, op.inputs[1], ir), sess_.ptr_bits_, ir);
        SymVal val = read_vn(s, cinsn, op.inputs[2], ir);
        mem_store(s, addr, val, op.inputs[2].size, ir);
        return false;
      }

      case ghidra::CPUI_INT_ADD:
        eval_bin_op(s, cinsn, op, opc, [](const auto& a, const auto& b) { return a + b; }, ir);
        return false;
      case ghidra::CPUI_INT_SUB:
        eval_bin_op(s, cinsn, op, opc, [](const auto& a, const auto& b) { return a - b; }, ir);
        return false;
      case ghidra::CPUI_INT_MULT:
        eval_bin_op(s, cinsn, op, opc, [](const auto& a, const auto& b) { return a * b; }, ir);
        return false;
      case ghidra::CPUI_INT_AND:
        eval_bin_op(s, cinsn, op, opc, [](const auto& a, const auto& b) { return a & b; }, ir);
        return false;
      case ghidra::CPUI_INT_OR:
        eval_bin_op(s, cinsn, op, opc, [](const auto& a, const auto& b) { return a | b; }, ir);
        return false;
      case ghidra::CPUI_INT_XOR:
        eval_bin_op(s, cinsn, op, opc, [](const auto& a, const auto& b) { return a ^ b; }, ir);
        return false;

      case ghidra::CPUI_INT_DIV:
      case ghidra::CPUI_INT_SDIV:
      case ghidra::CPUI_INT_REM:
      case ghidra::CPUI_INT_SREM: {
        SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
        unsigned bw = a.ir->getType()->getIntegerBitWidth();
        SymVal b = coerce_sv(read_rhs(a), bw, ir);
        if (a.cval && b.cval) {
          bool is_signed = (opc == ghidra::CPUI_INT_SDIV || opc == ghidra::CPUI_INT_SREM);
          bool defined = is_signed ? is_sdiv_defined(*a.cval, *b.cval) : is_udiv_defined(*b.cval);
          if (defined) {
            llvm::APInt r = (opc == ghidra::CPUI_INT_DIV)    ? a.cval->udiv(*b.cval)
                            : (opc == ghidra::CPUI_INT_SDIV) ? a.cval->sdiv(*b.cval)
                            : (opc == ghidra::CPUI_INT_REM)  ? a.cval->urem(*b.cval)
                                                             : a.cval->srem(*b.cval);
            write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
            return false;
          }
        }
        bool terminated = false;
        llvm::Value* res = lower_pure_pcode(s, ir, op.opcode, {materialize_ir(a, ir), materialize_ir(b, ir)},
                                            op.output->size, 0, &terminated);
        if (terminated) return true;
        write_vn(s, *op.output, SymVal{res, std::nullopt}, ir);
        return false;
      }

      case ghidra::CPUI_INT_LEFT:
      case ghidra::CPUI_INT_RIGHT:
      case ghidra::CPUI_INT_SRIGHT: {
        SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
        unsigned bw = a.ir->getType()->getIntegerBitWidth();
        SymVal b = read_rhs(a);
        const unsigned b_bw = b.ir->getType()->getIntegerBitWidth();
        auto eval_shift = [&](const llvm::APInt& lhs, const llvm::APInt& rhs) {
          if (opc == ghidra::CPUI_INT_LEFT) return eval_pcode_shl(lhs, rhs);
          if (opc == ghidra::CPUI_INT_RIGHT) return eval_pcode_lshr(lhs, rhs);
          return eval_pcode_ashr(lhs, rhs);
        };
        if (a.cval && b.cval) {
          llvm::APInt r = eval_shift(*a.cval, *b.cval);
          bool out_stk = sess_.opts_.fresh_stack && a.is_stack_ptr && bw == sess_.ptr_bits_ &&
                         opc == ghidra::CPUI_INT_LEFT && b.cval->getLimitedValue() < 4 && !r.isZero();
          write_vn(s, *op.output,
                   SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r, std::nullopt, 0, {}, std::nullopt, out_stk}, ir);
        } else if (a.cval && (a.cval->isZero() || (opc == ghidra::CPUI_INT_SRIGHT && a.cval->isAllOnes()))) {
          write_vn(s, *op.output, a, ir);
        } else if (b.cval) {
          if (opc != ghidra::CPUI_INT_SRIGHT && !is_shift_count_defined(*b.cval, bw)) {
            llvm::APInt z(bw, 0);
            write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, z), z}, ir);
          } else if (b.cval->isZero()) {
            write_vn(s, *op.output, a, ir);
          } else {
            std::optional<TwoVal> tv;
            if (a.twoval && bw <= 64) {
              llvm::APInt r0 = eval_shift(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval);
              llvm::APInt r1 = eval_shift(llvm::APInt(bw, a.twoval->val_for(true)), *b.cval);
              if (r0 == r1) {
                write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r0), r0}, ir);
                return false;
              }
              tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, a.twoval->origin_id);
            }
            llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode,
                                                   {materialize_ir(a, ir), materialize_ir(b, ir)}, op.output->size);
            write_vn(s, *op.output, SymVal{res, std::nullopt, tv}, ir);
          }
        } else {
          std::optional<TwoVal> tv;
          if (bw <= 64 && b_bw <= 64) {
            if (a.cval && b.twoval) {
              llvm::APInt r0 = eval_shift(*a.cval, llvm::APInt(b_bw, b.twoval->val_for(false)));
              llvm::APInt r1 = eval_shift(*a.cval, llvm::APInt(b_bw, b.twoval->val_for(true)));
              if (r0 == r1) {
                write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r0), r0}, ir);
                return false;
              }
              tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, b.twoval->origin_id);
            } else if (a.twoval && b.twoval && a.twoval->origin_id != 0 && a.twoval->origin_id == b.twoval->origin_id) {
              llvm::APInt r0 =
                  eval_shift(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(b_bw, b.twoval->val_for(false)));
              llvm::APInt r1 =
                  eval_shift(llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(b_bw, b.twoval->val_for(true)));
              if (r0 == r1) {
                write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r0), r0}, ir);
                return false;
              }
              tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, a.twoval->origin_id);
            }
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode,
                                                 {materialize_ir(a, ir), materialize_ir(b, ir)}, op.output->size);
          write_vn(s, *op.output, SymVal{res, std::nullopt, tv}, ir);
        }
        return false;
      }

      case ghidra::CPUI_INT_2COMP:
      case ghidra::CPUI_INT_NEGATE: {
        SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
        if (a.cval) {
          llvm::APInt r = (opc == ghidra::CPUI_INT_2COMP) ? -(*a.cval) : ~(*a.cval);
          bool out_stk = sess_.opts_.fresh_stack && a.is_stack_ptr && r.getBitWidth() == sess_.ptr_bits_;
          write_vn(s, *op.output,
                   SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r, std::nullopt, 0, {}, std::nullopt, out_stk}, ir);
        } else {
          unsigned bw = a.ir->getType()->getIntegerBitWidth();
          std::optional<TwoVal> tv;
          if (a.twoval && bw <= 64) {
            uint64_t r0 = (opc == ghidra::CPUI_INT_2COMP) ? -a.twoval->val_for(false) : ~a.twoval->val_for(false);
            uint64_t r1 = (opc == ghidra::CPUI_INT_2COMP) ? -a.twoval->val_for(true) : ~a.twoval->val_for(true);
            tv = make_twoval_opt(r0, r1, bw, a.twoval->origin_id);
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {materialize_ir(a, ir)}, op.output->size);
          write_vn(s, *op.output, SymVal{res, std::nullopt, tv}, ir);
        }
        return false;
      }

      case ghidra::CPUI_INT_ZEXT:
        write_vn(s, *op.output, coerce_sv(read_vn(s, cinsn, op.inputs[0], ir), op.output->size * 8, ir), ir);
        return false;

      case ghidra::CPUI_INT_SEXT: {
        SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
        unsigned out_bits = op.output->size * 8;
        if (a.cval) {
          llvm::APInt r = a.cval->sextOrTrunc(out_bits);
          bool out_stk = sess_.opts_.fresh_stack && a.is_stack_ptr && out_bits == sess_.ptr_bits_ &&
                         a.cval->getBitWidth() == sess_.ptr_bits_;
          write_vn(s, *op.output,
                   SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r, std::nullopt, 0, {}, std::nullopt, out_stk}, ir);
        } else {
          std::optional<TwoVal> tv;
          if (a.twoval && out_bits <= 64) {
            unsigned sb = a.twoval->bits;
            llvm::APInt r0 = llvm::APInt(sb, a.twoval->val_for(false)).sextOrTrunc(out_bits);
            llvm::APInt r1 = llvm::APInt(sb, a.twoval->val_for(true)).sextOrTrunc(out_bits);
            if (r0 == r1) {
              write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r0), r0}, ir);
              return false;
            }
            tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), out_bits, a.twoval->origin_id);
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {materialize_ir(a, ir)}, op.output->size);
          write_vn(s, *op.output, SymVal{res, std::nullopt, tv}, ir);
        }
        return false;
      }

      case ghidra::CPUI_INT_EQUAL:
        eval_cmp_op(s, cinsn, op, llvm::CmpInst::ICMP_EQ, ir);
        return false;
      case ghidra::CPUI_INT_NOTEQUAL:
        eval_cmp_op(s, cinsn, op, llvm::CmpInst::ICMP_NE, ir);
        return false;
      case ghidra::CPUI_INT_LESS:
        eval_cmp_op(s, cinsn, op, llvm::CmpInst::ICMP_ULT, ir);
        return false;
      case ghidra::CPUI_INT_LESSEQUAL:
        eval_cmp_op(s, cinsn, op, llvm::CmpInst::ICMP_ULE, ir);
        return false;
      case ghidra::CPUI_INT_SLESS:
        eval_cmp_op(s, cinsn, op, llvm::CmpInst::ICMP_SLT, ir);
        return false;
      case ghidra::CPUI_INT_SLESSEQUAL:
        eval_cmp_op(s, cinsn, op, llvm::CmpInst::ICMP_SLE, ir);
        return false;

      case ghidra::CPUI_INT_CARRY:
      case ghidra::CPUI_INT_SCARRY:
      case ghidra::CPUI_INT_SBORROW: {
        SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
        unsigned bw = a.ir->getType()->getIntegerBitWidth();
        SymVal b = coerce_sv(read_rhs(a), bw, ir);
        unsigned out_bits = op.output->size * 8;
        if (a.cval && b.cval) {
          bool ov = false;
          if (opc == ghidra::CPUI_INT_CARRY) (void)a.cval->uadd_ov(*b.cval, ov);
          else if (opc == ghidra::CPUI_INT_SCARRY) (void)a.cval->sadd_ov(*b.cval, ov);
          else (void)a.cval->ssub_ov(*b.cval, ov);
          llvm::APInt r(out_bits, ov ? 1 : 0);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else if (((opc == ghidra::CPUI_INT_CARRY || opc == ghidra::CPUI_INT_SCARRY) &&
                    ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero()))) ||
                   (opc == ghidra::CPUI_INT_SBORROW && ((b.cval && b.cval->isZero()) || a.ir == b.ir))) {
          llvm::APInt r(out_bits, 0);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else {
          uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode,
                                                 {materialize_ir(a, ir), materialize_ir(b, ir)}, op.output->size);
          write_vn(s, *op.output, SymVal{res, std::nullopt, make_twoval_opt(0, 1, out_bits, oid)}, ir);
        }
        return false;
      }

      case ghidra::CPUI_BOOL_NEGATE: {
        SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
        unsigned out_bits = op.output->size * 8;
        if (a.cval) {
          llvm::APInt r(out_bits, a.cval->isZero() ? 1 : 0);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else {
          std::optional<TwoVal> tv;
          if (a.twoval) {
            uint64_t r0 = (a.twoval->val_for(false) == 0) ? 1ULL : 0ULL;
            uint64_t r1 = (a.twoval->val_for(true) == 0) ? 1ULL : 0ULL;
            if (r0 == r1) {
              llvm::APInt r(out_bits, r0);
              write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
              return false;
            }
            tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
          } else {
            uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
            tv = make_twoval_opt(0, 1, out_bits, oid);
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {materialize_ir(a, ir)}, op.output->size);
          write_vn(s, *op.output, SymVal{res, std::nullopt, tv}, ir);
        }
        return false;
      }

      case ghidra::CPUI_BOOL_AND:
      case ghidra::CPUI_BOOL_OR:
      case ghidra::CPUI_BOOL_XOR: {
        SymVal a = read_vn(s, cinsn, op.inputs[0], ir);
        SymVal b = read_rhs(a);
        unsigned out_bits = op.output->size * 8;
        auto eval_bool_op = [&](bool ba, bool bb) -> uint64_t {
          bool br =
              (opc == ghidra::CPUI_BOOL_AND) ? (ba && bb) : (opc == ghidra::CPUI_BOOL_OR ? (ba || bb) : (ba != bb));
          return br ? 1ULL : 0ULL;
        };
        if (a.cval && b.cval) {
          llvm::APInt r(out_bits, eval_bool_op(!a.cval->isZero(), !b.cval->isZero()));
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else if (opc == ghidra::CPUI_BOOL_AND && ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero()))) {
          llvm::APInt r(out_bits, 0);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else if (opc == ghidra::CPUI_BOOL_OR && ((a.cval && !a.cval->isZero()) || (b.cval && !b.cval->isZero()))) {
          llvm::APInt r(out_bits, 1);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else if (opc == ghidra::CPUI_BOOL_XOR && a.ir == b.ir) {
          llvm::APInt r(out_bits, 0);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else {
          std::optional<TwoVal> tv;
          if (a.twoval && b.twoval && a.twoval->origin_id != 0 && a.twoval->origin_id == b.twoval->origin_id) {
            uint64_t r0 = eval_bool_op(a.twoval->val_for(false) != 0, b.twoval->val_for(false) != 0);
            uint64_t r1 = eval_bool_op(a.twoval->val_for(true) != 0, b.twoval->val_for(true) != 0);
            if (r0 == r1) {
              llvm::APInt r(out_bits, r0);
              write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
              return false;
            }
            tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
          } else if (a.twoval && b.cval) {
            bool bb = !b.cval->isZero();
            uint64_t r0 = eval_bool_op(a.twoval->val_for(false) != 0, bb);
            uint64_t r1 = eval_bool_op(a.twoval->val_for(true) != 0, bb);
            if (r0 == r1) {
              llvm::APInt r(out_bits, r0);
              write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
              return false;
            }
            tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
          } else if (a.cval && b.twoval) {
            bool ba = !a.cval->isZero();
            uint64_t r0 = eval_bool_op(ba, b.twoval->val_for(false) != 0);
            uint64_t r1 = eval_bool_op(ba, b.twoval->val_for(true) != 0);
            if (r0 == r1) {
              llvm::APInt r(out_bits, r0);
              write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
              return false;
            }
            tv = make_twoval_opt(r0, r1, out_bits, b.twoval->origin_id);
          } else {
            uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
            tv = make_twoval_opt(0, 1, out_bits, oid);
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode,
                                                 {materialize_ir(a, ir), materialize_ir(b, ir)}, op.output->size);
          write_vn(s, *op.output, SymVal{res, std::nullopt, tv}, ir);
        }
        return false;
      }

      case ghidra::CPUI_SUBPIECE: {
        SymVal v = read_vn(s, cinsn, op.inputs[0], ir);
        uint64_t low_byte = op.inputs[1].offset;
        uint32_t out_sz = op.output->size;
        unsigned out_bits = out_sz * 8;
        if (v.cval) {
          llvm::APInt shifted = (low_byte * 8 >= v.cval->getBitWidth())
                                    ? llvm::APInt(v.cval->getBitWidth(), 0)
                                    : v.cval->lshr(static_cast<unsigned>(low_byte * 8));
          llvm::APInt r = shifted.zextOrTrunc(out_bits);
          bool out_stk = sess_.opts_.fresh_stack && v.is_stack_ptr && low_byte == 0 && out_bits == sess_.ptr_bits_ &&
                         v.cval->getBitWidth() == sess_.ptr_bits_;
          write_vn(s, *op.output,
                   SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r, std::nullopt, 0, {}, std::nullopt, out_stk}, ir);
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
              write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c}, ir);
              return false;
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
              write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, c), c}, ir);
              return false;
            }
            tv = make_twoval_opt(r0, r1, out_bits, v.twoval->origin_id);
          }
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {materialize_ir(v, ir)}, out_sz, low_byte);
          write_vn(s, *op.output, SymVal{res, std::nullopt, tv, pmask, pbytes}, ir);
        }
        return false;
      }

      case ghidra::CPUI_PIECE: {
        SymVal hi = read_vn(s, cinsn, op.inputs[0], ir);
        SymVal lo = read_rhs(hi);
        uint32_t out_sz = op.output->size;
        uint32_t lo_sz = op.inputs[1].size;
        uint32_t hi_sz = op.inputs[0].size;
        unsigned out_bits = out_sz * 8;
        unsigned shift_bits = lo_sz * 8;
        if (hi.cval && lo.cval) {
          llvm::APInt r = eval_pcode_piece(*hi.cval, *lo.cval, out_bits, shift_bits);
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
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
          llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode,
                                                 {materialize_ir(hi, ir), materialize_ir(lo, ir)}, out_sz, lo_sz);
          write_vn(s, *op.output, SymVal{res, std::nullopt, tv, pmask, pbytes}, ir);
        }
        return false;
      }

      case ghidra::CPUI_POPCOUNT: {
        SymVal v = read_vn(s, cinsn, op.inputs[0], ir);
        unsigned out_bits = op.output->size * 8;
        if (v.cval) {
          llvm::APInt r(out_bits, v.cval->popcount());
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else {
          write_vn(s, *op.output,
                   SymVal{lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {materialize_ir(v, ir)}, op.output->size),
                          std::nullopt},
                   ir);
        }
        return false;
      }

      case ghidra::CPUI_LZCOUNT: {
        SymVal v = read_vn(s, cinsn, op.inputs[0], ir);
        unsigned out_bits = op.output->size * 8;
        if (v.cval) {
          llvm::APInt r(out_bits, v.cval->countl_zero());
          write_vn(s, *op.output, SymVal{llvm::ConstantInt::get(*sess_.ctx_, r), r}, ir);
        } else {
          write_vn(s, *op.output,
                   SymVal{lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, {materialize_ir(v, ir)}, op.output->size),
                          std::nullopt},
                   ir);
        }
        return false;
      }

      case ghidra::CPUI_BRANCH: {
        if (op.inputs[0].space == VarnodeSpace::Const) {
          int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
          if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
            if (static_cast<size_t>(tidx) <= s.op_idx) {
              if (s.intra_forks_in_insn > 0 || ++s.intra_back_edges > 65536u) {
                sess_.emit_unexplored_cap_leaf(nk_, cinsn.dis.va, nk_.vpc, "symbolic_intra_loop", ir);
                return true;
              }
            }
            s.op_idx = static_cast<size_t>(tidx) - 1;  // loop will ++s.op_idx
            return false;
          }
          if (static_cast<size_t>(tidx) >= ops.size()) {
            s.op_idx = ops.size();
            return false;
          }
        }
        VA target = op.inputs[0].offset;
        if (target == insn_next_va && (has_more_insns || s.op_idx + 1 < ops.size())) {
          s.op_idx = ops.size();
          return false;
        }
        llvm::APInt tap(sess_.ptr_bits_, target);
        sess_.handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*sess_.ctx_, tap), tap},
                                      ExplorerSession::IndirectXferKind::Jmp, nk_, ir);
        return true;
      }

      case ghidra::CPUI_CBRANCH: {
        SymVal cond_sv = read_vn(s, cinsn, op.inputs[1], ir);
        if (cond_sv.cval) {
          if (cond_sv.cval->isZero()) return false;
          if (op.inputs[0].space == VarnodeSpace::Const) {
            int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
            if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
              if (static_cast<size_t>(tidx) <= s.op_idx) {
                if (s.intra_forks_in_insn > 0 || ++s.intra_back_edges > 65536u) {
                  sess_.emit_unexplored_cap_leaf(nk_, cinsn.dis.va, nk_.vpc, "symbolic_intra_loop", ir);
                  return true;
                }
              }
              s.op_idx = static_cast<size_t>(tidx) - 1;
              return false;
            }
            s.op_idx = ops.size();
            return false;
          }
          VA target = op.inputs[0].offset;
          if (target == insn_next_va && (has_more_insns || s.op_idx + 1 < ops.size())) {
            s.op_idx = ops.size();
            return false;
          }
          llvm::APInt tap(sess_.ptr_bits_, target);
          sess_.handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*sess_.ctx_, tap), tap},
                                        ExplorerSession::IndirectXferKind::Jmp, nk_, ir);
          return true;
        }

        // Symbolic branch condition -> fork execution frame cleanly.
        if (cf_deps_) cf_deps_->had_symbolic_branch = true;
        llvm::Value* cond_i1 = ir.CreateICmpNE(cond_sv.ir, llvm::ConstantInt::get(cond_sv.ir->getType(), 0));
        auto* t_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkT", sess_.out_fn_);
        auto* f_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkF", sess_.out_fn_);
        sess_.node_fork_bbs_[nk_].push_back(t_bb);
        sess_.node_fork_bbs_[nk_].push_back(f_bb);
        ir.CreateCondBr(cond_i1, t_bb, f_bb);

        if (op.inputs[0].space == VarnodeSpace::Const) {
          int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
          if (tidx >= 0 && static_cast<size_t>(tidx) <= s.op_idx) {
            // Backward intra-instruction P-Code loop (`REP MOVS`/`STOS`/`SCAS` with symbolic count):
            // emit an explicit unexplored cap leaf on the taken back-edge instead of unrolling infinitely.
            llvm::IRBuilder<> irt(t_bb);
            sess_.emit_unexplored_cap_leaf(nk_, cinsn.dis.va, nk_.vpc, "symbolic_intra_loop", irt);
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
          if (target == insn_next_va && (has_more_insns || s.op_idx + 1 < ops.size())) {
            // Intra-block conditional skip to next instruction (`CMOVcc` even at end of cached block).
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
            // End-of-block conditional jump (`Jcc target` vs `insn_next_va`).
            llvm::IRBuilder<> irt(t_bb);
            llvm::APInt tap(sess_.ptr_bits_, target);
            ExecStep ft = s;
            ft.dst_bb = t_bb;
            ft.reg_ssa_cache.clear();
            ft.st.branch_tag = 0;
            sess_.handle_control_transfer(ft, SymVal{llvm::ConstantInt::get(*sess_.ctx_, tap), tap},
                                          ExplorerSession::IndirectXferKind::Jmp, nk_, irt);

            llvm::IRBuilder<> irf(f_bb);
            llvm::APInt fap(sess_.ptr_bits_, insn_next_va);
            ExecStep ff = std::move(s);
            ff.dst_bb = f_bb;
            ff.reg_ssa_cache.clear();
            ff.st.branch_tag = 0;
            sess_.handle_control_transfer(ff, SymVal{llvm::ConstantInt::get(*sess_.ctx_, fap), fap},
                                          ExplorerSession::IndirectXferKind::Jmp, nk_, irf);
          }
        }
        return true;
      }

      case ghidra::CPUI_BRANCHIND: {
        SymVal target = coerce_sv(read_vn(s, cinsn, op.inputs[0], ir), sess_.ptr_bits_, ir);
        if (!target.cval && target.twoval) {
          uint64_t fork_oid = target.twoval->origin_id;
          VA va0 = target.twoval->val_for(false);
          VA va1 = target.twoval->val_for(true);
          llvm::Value* cond_i1 = ir.CreateICmpEQ(target.ir, llvm::ConstantInt::get(target.ir->getType(), va1));
          auto* t_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkT", sess_.out_fn_);
          auto* f_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkF", sess_.out_fn_);
          sess_.node_fork_bbs_[nk_].push_back(t_bb);
          sess_.node_fork_bbs_[nk_].push_back(f_bb);
          ir.CreateCondBr(cond_i1, t_bb, f_bb);

          llvm::IRBuilder<> irt(t_bb);
          llvm::APInt tap(sess_.ptr_bits_, va1);
          ExecStep ft = s;
          ft.dst_bb = t_bb;
          ft.reg_ssa_cache.clear();
          ft.st.branch_tag = 0;
          pin_twoval_origin(ft, t_bb, fork_oid, /*outcome=*/true);
          sess_.handle_control_transfer(ft, SymVal{llvm::ConstantInt::get(*sess_.ctx_, tap), tap},
                                        ExplorerSession::IndirectXferKind::Jmp, nk_, irt);

          llvm::IRBuilder<> irf(f_bb);
          llvm::APInt fap(sess_.ptr_bits_, va0);
          ExecStep ff = std::move(s);
          ff.dst_bb = f_bb;
          ff.reg_ssa_cache.clear();
          ff.st.branch_tag = 0;
          pin_twoval_origin(ff, f_bb, fork_oid, /*outcome=*/false);
          sess_.handle_control_transfer(ff, SymVal{llvm::ConstantInt::get(*sess_.ctx_, fap), fap},
                                        ExplorerSession::IndirectXferKind::Jmp, nk_, irf);
          return true;
        }
        sess_.handle_control_transfer(s, target, ExplorerSession::IndirectXferKind::Jmp, nk_, ir);
        return true;
      }

      case ghidra::CPUI_CALL: {
        llvm::APInt tap(sess_.ptr_bits_, op.inputs[0].offset);
        sess_.handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*sess_.ctx_, tap), tap},
                                      ExplorerSession::IndirectXferKind::Call, nk_, ir);
        return true;
      }

      case ghidra::CPUI_CALLIND: {
        SymVal target = coerce_sv(read_vn(s, cinsn, op.inputs[0], ir), sess_.ptr_bits_, ir);
        sess_.handle_control_transfer(s, target, ExplorerSession::IndirectXferKind::Call, nk_, ir);
        return true;
      }

      case ghidra::CPUI_RETURN: {
        SymVal target = coerce_sv(read_vn(s, cinsn, op.inputs[0], ir), sess_.ptr_bits_, ir);
        ExplorerSession::RetSiteMeta rmeta;
        if (auto sp_after = sess_.read_reg_u64(s.st, sess_.sp_reg_name_)) {
          uint64_t sp_before = *sp_after - sess_.ptr_bytes_;
          rmeta.rsp_at_ret = sp_before;
          if (sess_.opts_.fresh_stack) {
            rmeta.stack_top_delta = static_cast<int64_t>(sp_before - sess_.opts_.stack_top);
          }
        }
        sess_.handle_control_transfer(s, target, ExplorerSession::IndirectXferKind::Ret, nk_, ir, rmeta);
        return true;
      }

      case ghidra::CPUI_CALLOTHER: {
        uint32_t uidx = !op.inputs.empty() ? static_cast<uint32_t>(op.inputs[0].offset) : 0;
        std::string uname = sess_.sleigh_->userop_name(uidx);
        if (is_benign_pcode_userop(uname)) {
          return false;
        }
        if (try_lower_pcode_fence_userop(ir, uname)) {
          return false;
        }
        if ((uname == "LOCK" || uname == "UNLOCK") && cinsn.atomic_plan.kind != LockedAtomicKind::None) {
          return false;
        }
        if (is_fastfail_pcode_userop(uname, op)) {
          emit_fastfail(s, ir);
          return true;
        }
        std::vector<llvm::Value*> args;
        std::vector<llvm::Type*> arg_tys;
        for (size_t k = 1; k < op.inputs.size(); ++k) {
          SymVal v = read_vn(s, cinsn, op.inputs[k], ir);
          llvm::Value* v_ir = materialize_ir(v, ir);
          args.push_back(v_ir);
          arg_tys.push_back(v_ir->getType());
        }
        if (op.output.has_value()) {
          if (llvm::Value* lowered = try_lower_pure_pcode_userop(ir, uname, args, op.output->size)) {
            std::optional<llvm::APInt> conc;
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(lowered)) {
              conc = ci->getValue();
            }
            write_vn(s, *op.output, SymVal{lowered, conc}, ir);
            return false;
          }
        }
        llvm::Type* rty =
            op.output.has_value() ? llvm::Type::getIntNTy(*sess_.ctx_, op.output->size * 8) : ir.getVoidTy();
        auto callee = intrinsics::get_or_insert_x86_userop(*sess_.mod_, uname, rty, arg_tys);
        llvm::Value* cres = ir.CreateCall(callee, args);
        invalidate_opaque_insn_side_effects(s, cinsn, /*always_invalidate_mem=*/!op.output.has_value(), ir);
        if (op.output.has_value()) {
          write_vn(s, *op.output, SymVal{cres, std::nullopt}, ir);
        }
        return false;
      }

      default: {
        if (op.output.has_value() && !op.inputs.empty()) {
          llvm::SmallVector<llvm::Value*, 4> pure_ins;
          for (const auto& inp : op.inputs) {
            pure_ins.push_back(materialize_ir(read_vn(s, cinsn, inp, ir), ir));
          }
          if (llvm::Value* lowered = lower_pure_pcode_op(ir, *sess_.mod_, op.opcode, pure_ins, op.output->size)) {
            write_vn(s, *op.output, SymVal{lowered, std::nullopt}, ir);
            return false;
          }
        }
        std::ostringstream oss;
        oss << "Unsupported P-Code opcode " << SleighEngine::opcode_name(op.opcode) << " (" << op.opcode << ") at VA 0x"
            << std::hex << cinsn.dis.va;
        throw std::runtime_error(oss.str());
      }
    }
  }

  bool try_fork_setcc(ExecStep& s, const CachedInsn& cinsn, const std::vector<PCodeOp>& ops,
                      std::vector<ExecStep>& stack, llvm::IRBuilder<>& ir) {
    if (!sess_.opts_.fork_policy.fork_on_setcc || !cinsn.is_setcc || ops.empty()) return false;
    const auto& ranges = sess_.opts_.fork_policy.setcc_ranges;
    if (!ranges.empty() && !in_va_ranges(cinsn.dis.va, ranges)) return false;
    const auto& last_op = ops.back();
    if (!last_op.output.has_value() || last_op.output->space != VarnodeSpace::Register || last_op.output->size != 1) {
      return false;
    }
    SymVal dst_sv = read_vn(s, cinsn, *last_op.output, ir);
    if (dst_sv.cval) return false;

    llvm::Value* cond_i1 = ir.CreateICmpNE(dst_sv.ir, llvm::ConstantInt::get(dst_sv.ir->getType(), 0));
    auto* t_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkT", sess_.out_fn_);
    auto* f_bb = llvm::BasicBlock::Create(*sess_.ctx_, "forkF", sess_.out_fn_);
    sess_.node_fork_bbs_[nk_].push_back(t_bb);
    sess_.node_fork_bbs_[nk_].push_back(f_bb);
    ir.CreateCondBr(cond_i1, t_bb, f_bb);

    uint32_t coff = sess_.resolve_reg_compact_off(last_op.output->offset, 1);
    auto write_reg8_const = [&](ExecStep& es, llvm::BasicBlock* bb, uint32_t off, uint8_t val) {
      erase_overlapping_twoval(es.st.reg_twoval, off, 1);
      erase_overlapping_range(es.st.reg_iat_slot, off, 1);
      erase_overlapping_range(es.st.reg_stack_ptr, off, 1);
      es.st.regs[off] = val;
      es.st.reg_known.mark(off, 1, true);
      es.reg_ssa_cache.clear();
      llvm::IRBuilder<> bir(bb);
      llvm::Value* cv = llvm::ConstantInt::get(bir.getInt8Ty(), val);
      bir.CreateStore(cv, bir.CreateInBoundsGEP(bir.getInt8Ty(), sess_.out_regs_, bir.getInt64(off)));
    };
    auto correlate_setcc_flags = [&](ExecStep& es, llvm::BasicBlock* bb, bool branch_val) {
      for (const auto& fl : x86_setcc_implied_flags(cinsn.dis.mnemonic, branch_val)) {
        auto fit = sess_.reg_by_name_.find(fl.name);
        if (fit != sess_.reg_by_name_.end() && fit->second.second == 1) {
          write_reg8_const(es, bb, fit->second.first, fl.value);
        }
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
    return true;
  }

  llvm::Value* lower_pure_pcode(ExecStep& s, llvm::IRBuilder<>& ir, uint32_t opcode,
                                llvm::ArrayRef<llvm::Value*> inputs, uint32_t out_bytes, uint64_t aux_bytes = 0,
                                bool* terminated = nullptr) {
    llvm::SmallVector<llvm::BasicBlock*, 4> new_bbs;
    llvm::Value* res = lower_pure_pcode_op(ir, *sess_.mod_, opcode, inputs, out_bytes, aux_bytes, &new_bbs);
    llvm::BasicBlock* cur_bb = ir.GetInsertBlock();
    const bool dead_after_trap = !new_bbs.empty() && llvm::pred_empty(cur_bb);
    for (llvm::BasicBlock* bb : new_bbs) {
      if (dead_after_trap && bb == cur_bb) continue;
      sess_.node_fork_bbs_[nk_].push_back(bb);
    }
    if (dead_after_trap) {
      cur_bb->eraseFromParent();
      if (terminated) *terminated = true;
      return nullptr;
    }
    s.dst_bb = cur_bb;
    if (terminated) *terminated = false;
    return res;
  }

  ExplorerSession& sess_;
  const NodeKey& nk_;
  const CachedBlock& blk_;
  ConcreteDeps* cf_deps_ = nullptr;
  llvm::Type* iptr_ty_ = nullptr;
};

void ExplorerSession::emit_node(const NodeKey& nk) {
  ++rep_.nodes_emitted;
  llvm::BasicBlock* dst_bb = node_bb_[nk];

  std::set<NodeKey> prev_outgoing = std::move(outgoing_edges_[nk]);
  for (const auto& old_tk : prev_outgoing) {
    incoming_edges_[old_tk].erase(nk);
  }
  outgoing_edges_[nk].clear();

  struct ReemitGuard {
    const std::set<NodeKey>*& slot;
    const std::set<NodeKey>* saved;
    ~ReemitGuard() { slot = saved; }
  } reemit_guard{reemit_prev_outgoing_, reemit_prev_outgoing_};
  reemit_prev_outgoing_ = &prev_outgoing;

  live_ret_sites_.erase(std::remove_if(live_ret_sites_.begin(), live_ret_sites_.end(),
                                       [&](const LiveRetSiteRecord& rec) { return rec.from_nk == nk; }),
                        live_ret_sites_.end());

  // Clear previous instructions on `dst_bb` first so its terminator drops any references to
  // intra-node fork blocks before those fork blocks are erased from the function.
  if (auto sit = indirect_sites_.find(dst_bb->getName().str()); sit != indirect_sites_.end()) {
    site_id_to_bname_.erase(sit->second.site_id);
    indirect_sites_.erase(sit);
  }
  while (!dst_bb->empty()) {
    auto& inst = dst_bb->back();
    if (!inst.getType()->isVoidTy()) {
      inst.replaceAllUsesWith(llvm::PoisonValue::get(inst.getType()));
    }
    inst.eraseFromParent();
  }

  if (auto fit = node_fork_bbs_.find(nk); fit != node_fork_bbs_.end()) {
    for (llvm::BasicBlock* fbb : fit->second) {
      if (auto sit = indirect_sites_.find(fbb->getName().str()); sit != indirect_sites_.end()) {
        site_id_to_bname_.erase(sit->second.site_id);
        indirect_sites_.erase(sit);
      }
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
  if (!blk.valid || blk.insns.empty()) {
    llvm::IRBuilder<> ir(dst_bb);
    emit_unexplored_terminator(nk.addr, ir);
    rep_.unresolved_sites.push_back(ConcolicUnresolvedSite{nk.addr, nk.vpc, "invalid_block"});
    return;
  }

  const bool track_cf_deps = blk.has_indirect_transfer || (opts_.node_key.vpc_expr && nk.vpc == 0) ||
                             in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges) ||
                             (opts_.budgets.max_node_revisits > 0 && opts_.budgets.max_concrete_loop_iters > 0);
  ConcreteDeps* cf_deps = track_cf_deps ? &node_cf_deps_[nk] : nullptr;
  if (cf_deps) {
    cf_deps->regs.clear();
    cf_deps->mems.clear();
    cf_deps->had_symbolic_branch = false;
  }

  NodeStepper stepper(*this, nk, blk, cf_deps);
  stepper.run(dst_bb);
}

}  // namespace karyo::concolic
