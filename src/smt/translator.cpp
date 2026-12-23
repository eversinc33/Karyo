#include "smt_internal.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/smt_ir_eval.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <karyo/smt.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo::smt_detail {

SymFunctionResult SmtTranslator::translate(const llvm::Function& F, uint32_t max_loop_iters,
                                           const std::vector<std::string>* arg_keys,
                                           std::optional<std::chrono::steady_clock::time_point> deadline) {
  SymFunctionResult out(ctx_);
  const llvm::DataLayout& dl = F.getParent()->getDataLayout();
  const bool raw_abi = is_raw_state_func(F, arch_);
  auto rnames = state_reg_names(arch_);

  auto mark_unsound = [&](const std::string& reason) {
    out.sound = false;
    if (out.unsound_reason.empty()) out.unsound_reason = reason;
  };
  auto deadline_expired = [&]() -> bool {
    return deadline.has_value() && std::chrono::steady_clock::now() >= *deadline;
  };

  auto type_bw = [&](const llvm::Type* ty) -> unsigned {
    if (auto bw = smt_fixed_type_bits(ty, ptr_bits_)) return *bw;
    mark_unsound("Unsupported or scalable LLVM type in SmtTranslator");
    return ptr_bits_;
  };

  auto fresh_unsound_bv = [&](const char* prefix, const llvm::Type* ty, const std::string& reason) -> smt::Expr {
    mark_unsound(reason);
    unsigned bw = type_bw(ty);
    std::string nm = std::string(prefix) + "_" + std::to_string(next_undef_id_++);
    return ctx_.bv_const(nm, bw);
  };

  // Helper to extract a ConstantInt base VA from a target pointer expression
  // (handles GEP with constant offsets over IntToPtr(ConstantInt), or IntToPtr over Add/Or-disjoint with ConstantInt).
  auto find_const_table_base = [&](const llvm::Value* ptr_op) -> std::optional<VA> {
    if (!overlay_) return std::nullopt;
    const llvm::Value* cur = ptr_op;
    uint64_t gep_const_off = 0;
    while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      llvm::Type* cur_ty = gep->getSourceElementType();
      for (unsigned i = 1; i < gep->getNumOperands(); ++i) {
        const llvm::Value* op = gep->getOperand(i);
        uint64_t elem_sz = 0;
        if (i == 1) {
          if (!cur_ty->isSized() || cur_ty->isScalableTy()) return std::nullopt;
          elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
        } else if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
          cur_ty = arr_ty->getElementType();
          if (!cur_ty->isSized() || cur_ty->isScalableTy()) return std::nullopt;
          elem_sz = dl.getTypeAllocSize(cur_ty).getFixedValue();
        } else if (auto* st_ty = llvm::dyn_cast<llvm::StructType>(cur_ty)) {
          if (st_ty->isOpaque() || !st_ty->isSized()) return std::nullopt;
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op);
          if (!ci || ci->getValue().getActiveBits() > 32) return std::nullopt;
          const unsigned fidx = static_cast<unsigned>(ci->getZExtValue());
          if (fidx >= st_ty->getNumElements()) return std::nullopt;
          gep_const_off += dl.getStructLayout(st_ty)->getElementOffset(fidx);
          cur_ty = st_ty->getElementType(fidx);
          continue;
        } else {
          return std::nullopt;
        }
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op)) {
          if (ci->getValue().getSignificantBits() > 64) return std::nullopt;
          gep_const_off += static_cast<uint64_t>(ci->getSExtValue()) * elem_sz;
        }
      }
      cur = gep->getPointerOperand();
    }
    if (const llvm::Value* iv = ir::unwrap_inttoptr_operand(cur)) {
      cur = iv;
    }
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      if (ci->getValue().getActiveBits() <= 64) {
        VA cand = ir::mask_va(ci->getZExtValue() + gep_const_off, arch_);
        if (overlay_->is_constant(cand, 1)) return cand;
      }
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      if (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Or) {
        for (unsigned k = 0; k < 2; ++k) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(k))) {
            if (ci->getValue().getActiveBits() <= 64) {
              VA cand = ir::mask_va(ci->getZExtValue() + gep_const_off, arch_);
              if (overlay_->is_constant(cand, 1)) return cand;
            }
          }
        }
      }
    }
    return std::nullopt;
  };

  smt::Expr ram_seeded = initial_ram_;

  struct SymState {
    smt::Expr reach;
    std::unordered_map<const llvm::Value*, smt::Expr> env;
    llvm::DenseSet<const llvm::Value*> undef_tainted;
    llvm::DenseSet<const llvm::Value*> undef_read_once;
    smt::Expr frame_mem;
    smt::Expr local_mem;
    smt::Expr ram_mem;

    SymState(smt::Context& c, smt::Expr r, smt::Expr fmem, smt::Expr lmem, smt::Expr rmem)
        : reach(std::move(r)), frame_mem(std::move(fmem)), local_mem(std::move(lmem)), ram_mem(std::move(rmem)) {}
  };

  constexpr uint64_t kStatePtrVal = kSymStateBase;
  const uint64_t tid = next_translation_id_++;
  const uint64_t max_va = (ptr_bits_ == 32) ? uint64_t{0xFFFFFFFFULL} : UINT64_MAX;
  uint64_t total_frame_size = 0;
  uint64_t max_frame_align = 16;
  bool uses_ret_addr = false;
  std::unordered_map<const llvm::AllocaInst*, uint64_t> alloca_offsets;
  std::unordered_map<const llvm::AllocaInst*, uint64_t> alloca_sizes;

  auto allocate_frame_slot = [&](const llvm::AllocaInst* ai, std::optional<uint64_t>* out_size = nullptr) -> uint64_t {
    if (ai->getAddressSpace() != 0) {
      mark_unsound("Non-zero address space alloca not supported in SmtTranslator");
      return total_frame_size;
    }
    if (ai->getAllocatedType()->isScalableTy()) {
      mark_unsound("Scalable alloca type not supported in SmtTranslator");
      return total_frame_size;
    }
    uint64_t sz = dl.getTypeAllocSize(ai->getAllocatedType());
    bool overflowed = false;
    bool dynamic_array = false;
    if (ai->isArrayAllocation()) {
      if (auto* cnt = llvm::dyn_cast<llvm::ConstantInt>(ai->getArraySize());
          cnt && cnt->getValue().getActiveBits() <= 64) {
        if (__builtin_mul_overflow(sz, cnt->getZExtValue(), &sz)) overflowed = true;
      } else {
        dynamic_array = true;
        mark_unsound("Dynamic array alloca not supported in SmtTranslator");
      }
    }
    if (!overflowed && !dynamic_array && out_size) *out_size = sz;
    uint64_t align = std::max<uint64_t>(16, ai->getAlign().value());
    max_frame_align = std::max(max_frame_align, align);
    uint64_t aligned_off = 0;
    if (!overflowed && __builtin_add_overflow(total_frame_size, align - 1, &aligned_off)) {
      overflowed = true;
    }
    aligned_off &= ~(align - 1);
    const uint64_t slot_off = overflowed ? total_frame_size : aligned_off;
    uint64_t end_off = 0;
    if (!overflowed && (__builtin_add_overflow(aligned_off, sz, &end_off) ||
                        __builtin_add_overflow(end_off, uint64_t{15}, &end_off))) {
      overflowed = true;
    }
    uint64_t min_slot_end = 0;
    if (!overflowed && __builtin_add_overflow(aligned_off, uint64_t{16}, &min_slot_end)) {
      overflowed = true;
    }
    uint64_t aligned_next = std::max<uint64_t>(end_off & ~15ULL, min_slot_end);
    if (overflowed || aligned_next > max_va) {
      mark_unsound("Alloca address space overflow in SmtTranslator");
    } else {
      total_frame_size = aligned_next;
    }
    return slot_off;
  };

  const llvm::BasicBlock* entry_bb = &F.getEntryBlock();
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (const auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
          intr && intr->getIntrinsicID() == llvm::Intrinsic::addressofreturnaddress) {
        uses_ret_addr = true;
      }
      if (&BB == entry_bb) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
          std::optional<uint64_t> sz_opt;
          alloca_offsets[ai] = allocate_frame_slot(ai, &sz_opt);
          if (sz_opt) alloca_sizes[ai] = *sz_opt;
        }
      }
    }
  }

  bool has_as0_ptr_arg = false;
  if (!raw_abi) {
    for (unsigned i = 0; i < F.arg_size(); ++i) {
      const auto* ty = F.getArg(i)->getType();
      if (ty->isPointerTy() && ty->getPointerAddressSpace() == 0) {
        has_as0_ptr_arg = true;
        break;
      }
    }
  }
  const bool shares_caller_as0 = has_as0_ptr_arg || uses_ret_addr;
  out.has_as0_ptr_arg = shares_caller_as0;

  const uint64_t frame_region_lo = uint64_t{1} << (ptr_bits_ - 1);
  const uint64_t frame_region_size = uint64_t{1} << (ptr_bits_ - 2);
  const uint64_t frame_region_hi = frame_region_lo + frame_region_size;
  if (uses_ret_addr && !ret_addr_constrained_) {
    ret_addr_constrained_ = true;
    const uint64_t min_ra = 0x10000ULL;
    const uint64_t max_ra = (ptr_bits_ == 32) ? 0xFFFF0000ULL : 0xFFFFFFFFFFFF0000ULL;  // KARYO-ALLOW: high guard limit
    const uint64_t guard_sz = 0x10000ULL;
    const uint64_t align_mask = ptr_bytes_ - 1;
    init_constraints_.push_back(smt::uge(ret_addr_ptr_, ctx_.bv_val(min_ra, ptr_bits_)));
    init_constraints_.push_back(smt::ule(ret_addr_ptr_, ctx_.bv_val(max_ra, ptr_bits_)));
    init_constraints_.push_back((ret_addr_ptr_ & ctx_.bv_val(align_mask, ptr_bits_)) ==
                                ctx_.bv_val(uint64_t{0}, ptr_bits_));
    init_constraints_.push_back(
        smt::ult(ret_addr_ptr_, ctx_.bv_val(static_cast<uint64_t>(frame_region_lo - guard_sz), ptr_bits_)) ||
        smt::uge(ret_addr_ptr_, ctx_.bv_val(static_cast<uint64_t>(frame_region_hi), ptr_bits_)));
    init_constraints_.push_back(
        smt::ult(ret_addr_ptr_, ctx_.bv_val(static_cast<uint64_t>(kStatePtrVal - guard_sz), ptr_bits_)) ||
        smt::uge(ret_addr_ptr_, ctx_.bv_val(static_cast<uint64_t>(kStatePtrVal + guard_sz), ptr_bits_)));
  }
  smt::Expr frame_base = ctx_.bv_const("frame_base_" + std::to_string(tid), ptr_bits_);

  // Identify non-escaping static allocas whose accesses are strictly in-bounds constant offsets.
  // Routing them to a dedicated per-translation `frame_mem` array keeps caller `local_mem`
  // completely free of local scratch writes and lets Bitwuzla fold stack read-over-write in O(1).
  llvm::DenseSet<const llvm::AllocaInst*> private_allocas;
  for (const auto& [ai, sz] : alloca_sizes) {
    if (sz == 0 || !ai->isStaticAlloca() || ai->getParent() != &F.getEntryBlock() || ai->getAddressSpace() != 0) {
      continue;
    }
    std::vector<std::pair<const llvm::Value*, uint64_t>> work{{ai, 0}};
    bool escaped = false;
    while (!work.empty() && !escaped) {
      auto [cur, off] = work.back();
      work.pop_back();
      for (const llvm::Use& u : cur->uses()) {
        const llvm::User* usr = u.getUser();
        if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          work.emplace_back(bc, off);
        } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (u.getOperandNo() != 0 || gep->getType()->isVectorTy()) {
            escaped = true;
            break;
          }
          llvm::APInt delta = ir::gep_offset_apint(dl, gep);
          if (!gep->accumulateConstantOffset(dl, delta) || delta.isNegative() || delta.getActiveBits() > 64 ||
              delta.getZExtValue() > sz - off) {
            escaped = true;
            break;
          }
          work.emplace_back(gep, off + delta.getZExtValue());
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          auto bw = smt_fixed_type_bits(li->getType(), ptr_bits_);
          if (u.getOperandNo() != 0 || li->isVolatile() || li->isAtomic() || li->getPointerAddressSpace() != 0 || !bw) {
            escaped = true;
            break;
          }
          const uint64_t nb = bit_width_to_byte_size(*bw);
          if (nb > sz - off) {
            escaped = true;
            break;
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          auto bw = smt_fixed_type_bits(si->getValueOperand()->getType(), ptr_bits_);
          if (u.getOperandNo() != 1 || si->isVolatile() || si->isAtomic() || si->getPointerAddressSpace() != 0 || !bw) {
            escaped = true;
            break;
          }
          const uint64_t nb = bit_width_to_byte_size(*bw);
          if (nb > sz - off) {
            escaped = true;
            break;
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
          auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
          if (u.getOperandNo() != 0 || msi->isVolatile() || !len_ci || len_ci->getValue().getActiveBits() > 64 ||
              len_ci->getZExtValue() > sz - off) {
            escaped = true;
            break;
          }
        } else if (auto* mcpi = llvm::dyn_cast<llvm::MemCpyInst>(usr)) {
          auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(mcpi->getLength());
          if ((u.getOperandNo() != 0 && u.getOperandNo() != 1) || mcpi->isVolatile() || !len_ci ||
              len_ci->getValue().getActiveBits() > 64 || len_ci->getZExtValue() > sz - off) {
            escaped = true;
            break;
          }
        } else if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(usr);
                   intr && (intr->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                            intr->getIntrinsicID() == llvm::Intrinsic::lifetime_end)) {
          continue;
        } else {
          escaped = true;
          break;
        }
      }
    }
    if (!escaped) {
      private_allocas.insert(ai);
    }
  }

  auto resolve_private_alloca_offset = [&](const llvm::Value* ptr_op) -> std::optional<uint64_t> {
    if (!ptr_op || private_allocas.empty()) return std::nullopt;
    llvm::APInt off_ap = ir::gep_offset_apint(dl, ptr_op);
    const llvm::Value* base = ptr_op->stripAndAccumulateConstantOffsets(dl, off_ap, /*AllowNonInbounds=*/true);
    auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
    if (!ai || !private_allocas.contains(ai) || off_ap.isNegative() || off_ap.getActiveBits() > 64) {
      return std::nullopt;
    }
    return alloca_offsets.at(ai) + off_ap.getZExtValue();
  };

  smt::Expr frame0 = ctx_.byte_array_const("frame0_" + std::to_string(tid), ptr_bits_);
  smt::Expr local0 = initial_caller_as0_;

  auto write_array_le = [&](smt::Expr arr, const smt::Expr& addr, const smt::Expr& val) -> smt::Expr {
    unsigned bits = val.bw();
    unsigned bytes = bit_width_to_byte_size(bits);
    smt::Expr padded = (bytes * 8 > bits) ? smt::zext(val, bytes * 8 - bits) : val;
    for (unsigned b = 0; b < bytes; ++b) {
      smt::Expr byte_e = padded.extract(b * 8 + 7, b * 8);
      smt::Expr off_addr = (b == 0) ? addr : (addr + ctx_.bv_val(b, ptr_bits_));
      arr = smt::store(arr, off_addr, byte_e);
    }
    return arr;
  };

  // Memory after a fill or copy whose length is not a small constant: a new array defined at
  // every address by `body`, which is written in terms of the bound address `idx`.
  auto define_memory = [&](const char* what, const smt::Expr& idx, const smt::Expr& body) -> smt::Expr {
    auto [arr, definition] =
        ctx_.define_byte_array(std::string(what) + "_mem_" + std::to_string(next_undef_id_++), idx, body);
    init_constraints_.push_back(definition);
    return arr;
  };

  auto read_array_le = [&](const smt::Expr& arr, const smt::Expr& addr, unsigned bits) -> smt::Expr {
    unsigned bytes = bit_width_to_byte_size(bits);
    smt::Expr acc = smt::select(arr, addr);
    for (unsigned b = 1; b < bytes; ++b) {
      smt::Expr hi = smt::select(arr, addr + ctx_.bv_val(b, ptr_bits_));
      acc = smt::concat(hi, acc);
    }
    if (acc.bw() > bits) {
      acc = acc.extract(bits - 1, 0);
    }
    return acc;
  };

  std::vector<smt::Expr> as0_ptr_arg_vals;
  SymState init_state(ctx_, ctx_.bool_val(true), frame0, local0, ram_seeded);
  if (raw_abi) {
    init_state.env.emplace(F.getArg(0), ctx_.bv_val(kStatePtrVal, ptr_bits_));
    for (size_t i = 0; i < rnames.size(); ++i) {
      init_state.local_mem = write_array_le(init_state.local_mem, ctx_.bv_val(kStatePtrVal + i * ptr_bytes_, ptr_bits_),
                                            input_regs_.at(rnames[i]));
    }
  } else {
    std::unordered_set<std::string> used_arg_keys;
    for (unsigned i = 0; i < F.arg_size(); ++i) {
      const auto* arg = F.getArg(i);
      std::string key = resolve_unique_arg_key(arg, i, arg_keys, used_arg_keys);
      unsigned bw = type_bw(arg->getType());
      smt::Expr arg_val;
      if (input_regs_.contains(key)) {
        smt::Expr reg_e = input_regs_.at(key);
        if (reg_e.bw() != bw) {
          reg_e = bw < reg_e.bw() ? reg_e.extract(bw - 1, 0) : smt::zext(reg_e, bw - reg_e.bw());
        }
        init_state.env.emplace(arg, reg_e);
        input_args_.try_emplace(key, reg_e);
        arg_val = reg_e;
      } else {
        std::string sym_name = (arg_keys && i < arg_keys->size()) ? (*arg_keys)[i] : key;
        smt::Expr arg_e = ctx_.bv_const(sym_name, bw);
        init_state.env.emplace(arg, arg_e);
        input_args_.try_emplace(sym_name, arg_e);
        arg_val = arg_e;
      }
      if (arg->getType()->isPointerTy() && arg->getType()->getPointerAddressSpace() == 0) {
        as0_ptr_arg_vals.push_back(arg_val);
      }
    }
  }

  // Compute Reverse Post-Order (RPO) and identify back-edges for bounded loop unrolling
  llvm::ReversePostOrderTraversal<const llvm::Function*> rpot(&F);
  std::unordered_map<const llvm::BasicBlock*, size_t> rpo_idx;
  std::vector<const llvm::BasicBlock*> rpo_blocks;
  for (const llvm::BasicBlock* bb : rpot) {
    rpo_idx[bb] = rpo_blocks.size();
    rpo_blocks.push_back(bb);
  }

  bool has_back_edge = false;
  for (const llvm::BasicBlock* bb : rpo_blocks) {
    for (const llvm::BasicBlock* succ : llvm::successors(bb)) {
      if (rpo_idx.contains(succ) && rpo_idx[succ] <= rpo_idx[bb]) {
        has_back_edge = true;
        break;
      }
    }
  }

  // Incoming edge record: (pred_bb, cond, SymState)
  struct IncomingEdge {
    const llvm::BasicBlock* pred;
    smt::Expr edge_cond;
    SymState state;
  };

  uint32_t passes = has_back_edge ? std::max<uint32_t>(1, max_loop_iters) : 1;
  std::unordered_map<const llvm::BasicBlock*, std::vector<IncomingEdge>> pending_in;
  pending_in[&F.getEntryBlock()].push_back({nullptr, ctx_.bool_val(true), std::move(init_state)});

  struct ReturnExit {
    smt::Expr cond;
    smt::Expr val;
    smt::Expr local_mem;
    smt::Expr ram_mem;
  };
  std::vector<ReturnExit> returns;

  const SymState* active_st = nullptr;
  bool cur_eval_saw_undef = false;
  SmtIREvalContext eval_ctx{
      ctx_,
      ptr_bits_,
      /*eval_operand=*/nullptr,
      /*fresh_sym=*/
      [&](const char* prefix, unsigned bw) -> smt::Expr {
        if (std::string_view(prefix) == "undef") {
          cur_eval_saw_undef = true;
        }
        std::string nm = std::string(prefix) + "_" + std::to_string(next_undef_id_++);
        return ctx_.bv_const(nm, bw);
      },
      /*on_ub=*/
      [&](const smt::Expr& defined, const smt::Expr& total_res, unsigned bw) -> smt::Expr {
        smt::Expr ub_cond = (active_st->reach && !defined).simplify();
        if (!ub_cond.is_false()) {
          out.ub_triggered = (out.ub_triggered || ub_cond).simplify();
        }
        std::string nm = "ub_" + std::to_string(next_undef_id_++);
        return smt::ite(defined, total_res, ctx_.bv_const(nm, bw));
      },
      /*on_poison=*/
      [&](const llvm::Value*, const std::string& reason) { mark_unsound(reason); },
      /*on_unsound=*/
      [&](const llvm::Value*, const std::string& reason) { mark_unsound(reason); },
  };

  auto eval_value = [&](const SymState& st, const llvm::Value* v) -> smt::Expr {
    if (st.undef_tainted.contains(v)) {
      cur_eval_saw_undef = true;
      if (!const_cast<SymState&>(st).undef_read_once.insert(v).second) {
        mark_unsound("Repeated use of unfrozen undef-derived SSA value in SmtTranslator");
      }
    }
    if (auto it = st.env.find(v); it != st.env.end()) return it->second;
    const SymState* prev_st = active_st;
    active_st = &st;
    SmtEvalResult pv = smt_eval_pure_value(v, eval_ctx);
    active_st = prev_st;
    if (pv.ok()) return *pv.expr;
    return fresh_unsound_bv("unsupported_val", v->getType(), "Unsupported LLVM value/ConstantExpr in SmtTranslator");
  };
  eval_ctx.eval_operand = [&](const llvm::Value* op) -> smt::Expr { return eval_value(*active_st, op); };

  auto merge_incoming = [&](const llvm::BasicBlock* bb, std::vector<IncomingEdge>& edges) -> SymState {
    if (edges.size() == 1) {
      SymState merged = edges[0].state;
      merged.reach = edges[0].edge_cond.simplify();
      for (const auto& phi : bb->phis()) {
        const int idx = edges[0].pred ? phi.getBasicBlockIndex(edges[0].pred) : -1;
        if (idx >= 0) {
          cur_eval_saw_undef = false;
          merged.env.insert_or_assign(&phi, eval_value(merged, phi.getIncomingValue(idx)));
          if (cur_eval_saw_undef) {
            merged.undef_tainted.insert(&phi);
          }
        }
      }
      cur_eval_saw_undef = false;
      return merged;
    }

    smt::Expr reach_or = edges[0].edge_cond;
    for (size_t i = 1; i < edges.size(); ++i) {
      reach_or = reach_or || edges[i].edge_cond;
    }

    smt::Expr fmem = edges.back().state.frame_mem;
    smt::Expr lmem = edges.back().state.local_mem;
    smt::Expr rmem = edges.back().state.ram_mem;
    for (int i = static_cast<int>(edges.size()) - 2; i >= 0; --i) {
      if (!smt::same(edges[i].state.frame_mem, fmem)) {
        fmem = smt::ite(edges[i].edge_cond, edges[i].state.frame_mem, fmem);
      }
      if (!smt::same(edges[i].state.local_mem, lmem)) {
        lmem = smt::ite(edges[i].edge_cond, edges[i].state.local_mem, lmem);
      }
      if (!smt::same(edges[i].state.ram_mem, rmem)) {
        rmem = smt::ite(edges[i].edge_cond, edges[i].state.ram_mem, rmem);
      }
    }

    SymState merged(ctx_, reach_or.simplify(), std::move(fmem), std::move(lmem), std::move(rmem));

    // Merge SSA values & undef taint across incoming environments
    std::unordered_set<const llvm::Value*> keys;
    for (const auto& e : edges) {
      for (const auto& [k, _] : e.state.env)
        keys.insert(k);
      for (const llvm::Value* uv : e.state.undef_tainted)
        merged.undef_tainted.insert(uv);
      for (const llvm::Value* ur : e.state.undef_read_once)
        merged.undef_read_once.insert(ur);
    }
    uint32_t key_steps = 0;
    for (const llvm::Value* k : keys) {
      if ((++key_steps & 63u) == 0 && deadline_expired()) {
        out.timed_out = true;
        mark_unsound("Bitwuzla translation timeout exceeded");
        return merged;
      }
      std::optional<smt::Expr> acc;
      for (int i = static_cast<int>(edges.size()) - 1; i >= 0; --i) {
        auto it = edges[i].state.env.find(k);
        if (it == edges[i].state.env.end()) continue;
        if (!acc) {
          acc = it->second;
        } else if (!smt::same(it->second, *acc)) {
          acc = smt::ite(edges[i].edge_cond, it->second, *acc);
        }
      }
      if (acc) merged.env.emplace(k, std::move(*acc));
    }

    // Evaluate PHINodes in `bb`
    for (const auto& phi : bb->phis()) {
      std::optional<smt::Expr> pval;
      bool phi_saw_undef = false;
      for (int i = static_cast<int>(edges.size()) - 1; i >= 0; --i) {
        if (!edges[i].pred) continue;
        int idx = phi.getBasicBlockIndex(edges[i].pred);
        if (idx < 0) continue;
        cur_eval_saw_undef = false;
        smt::Expr v = eval_value(edges[i].state, phi.getIncomingValue(idx));
        phi_saw_undef = phi_saw_undef || cur_eval_saw_undef;
        if (!pval) {
          pval = v;
        } else if (!smt::same(v, *pval)) {
          pval = smt::ite(edges[i].edge_cond, v, *pval);
        }
      }
      cur_eval_saw_undef = false;
      if (pval) {
        merged.env.insert_or_assign(&phi, std::move(*pval));
        if (phi_saw_undef) merged.undef_tainted.insert(&phi);
      }
    }
    for (const auto& e : edges) {
      for (const llvm::Value* ur : e.state.undef_read_once)
        merged.undef_read_once.insert(ur);
    }
    return merged;
  };

  auto finish_timeout = [&]() -> SymFunctionResult {
    out.timed_out = true;
    mark_unsound("Bitwuzla translation timeout exceeded");
    out.indirect_jumps.clear();
    out.ret_expr = ctx_.bv_val(0, ptr_bits_);
    out.local_mem = local0;
    out.ram_mem = initial_ram_;
    out.returned = ctx_.bool_val(false);
    return out;
  };

  for (uint32_t iter = 0; iter < passes; ++iter) {
    if (deadline_expired()) return finish_timeout();
    std::unordered_map<const llvm::BasicBlock*, std::vector<IncomingEdge>> next_iter_backedges;

    for (const llvm::BasicBlock* bb : rpo_blocks) {
      if (deadline_expired()) return finish_timeout();
      auto in_it = pending_in.find(bb);
      if (in_it == pending_in.end() || in_it->second.empty()) continue;
      std::vector<IncomingEdge> edges = std::move(in_it->second);
      pending_in.erase(in_it);

      SymState st = merge_incoming(bb, edges);
      if (out.timed_out) return finish_timeout();

      auto push_edge = [&](const llvm::BasicBlock* succ, const smt::Expr& cond, const SymState& cur_st) {
        smt::Expr full_c = (cur_st.reach && cond).simplify();
        if (full_c.is_false()) return;
        if (rpo_idx[succ] <= rpo_idx[bb]) {
          if (iter + 1 < passes) {
            next_iter_backedges[succ].push_back({bb, full_c, cur_st});
          } else {
            out.truncated = (out.truncated || full_c).simplify();
          }
        } else {
          pending_in[succ].push_back({bb, full_c, cur_st});
        }
      };

      uint32_t inst_steps = 0;
      for (const auto& I : *bb) {
        if (llvm::isa<llvm::PHINode>(&I)) continue;
        if ((++inst_steps & 15u) == 0 && deadline_expired()) return finish_timeout();
        cur_eval_saw_undef = false;
        struct UndefTaintGuard {
          const llvm::Instruction& inst;
          SymState& st;
          bool& saw_undef;
          ~UndefTaintGuard() {
            if (!llvm::isa<llvm::FreezeInst>(&inst) && saw_undef && !inst.getType()->isVoidTy()) {
              st.undef_tainted.insert(&inst);
            }
            saw_undef = false;
          }
        } undef_guard{I, st, cur_eval_saw_undef};

        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
          if (private_allocas.contains(ai)) {
            st.env.insert_or_assign(&I, ctx_.bv_val(alloca_offsets.at(ai), ptr_bits_));
          } else {
            const uint64_t slot_off =
                (bb == entry_bb && alloca_offsets.contains(ai)) ? alloca_offsets.at(ai) : allocate_frame_slot(ai);
            smt::Expr ptr_val = (frame_base + ctx_.bv_val(slot_off, ptr_bits_)).simplify();
            st.env.insert_or_assign(&I, ptr_val);
          }
          continue;
        }

        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
          std::string gep_err;
          auto gep_res = smt_eval_gep(
              llvm::cast<llvm::GEPOperator>(gep), dl, ctx_, ptr_bits_,
              [&](const llvm::Value* op) { return eval_value(st, op); }, &gep_err);
          if (gep_res) {
            st.env.insert_or_assign(&I, std::move(*gep_res));
          } else {
            st.env.insert_or_assign(&I,
                                    fresh_unsound_bv("unsupported_gep", gep->getType(),
                                                     gep_err.empty() ? "Unsupported GEP in SmtTranslator" : gep_err));
          }
          continue;
        }

        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          unsigned bw = type_bw(li->getType());
          if (li->isVolatile() || li->isAtomic()) {
            st.env.insert_or_assign(&I, fresh_unsound_bv("volatile_load", li->getType(),
                                                         "Volatile/atomic load not supported in SmtTranslator"));
            continue;
          }
          cur_eval_saw_undef = false;
          smt::Expr ptr_e = eval_value(st, li->getPointerOperand()).simplify();
          if (cur_eval_saw_undef) {
            out.ub_triggered = (out.ub_triggered || st.reach).simplify();
          }
          if (li->getPointerAddressSpace() == kTargetAS) {
            const bool ram_unmodified = smt::same(st.ram_mem, initial_ram_);
            const unsigned byte_sz = bit_width_to_byte_size(bw);

            // Seed initial_ram_ for Constant-overlay addresses referenced by a Constant target ptr or SelectInst tree.
            std::function<void(const llvm::Value*, int)> seed_const_select_addrs = [&](const llvm::Value* pop,
                                                                                       int depth) {
              if (!overlay_ || depth > 8) return;
              if (auto pva = ir::extract_const_target_va(pop, dl, arch_)) {
                seed_const_overlay_range(*pva, byte_sz);
                return;
              }
              if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(pop)) {
                seed_const_select_addrs(sel->getTrueValue(), depth + 1);
                seed_const_select_addrs(sel->getFalseValue(), depth + 1);
              }
            };

            // Recursive helper for Constant target ptr and SelectInst-of-Constant VAs when st.ram_mem is unmodified.
            std::function<std::optional<smt::Expr>(const llvm::Value*, int)> eval_const_select_load =
                [&](const llvm::Value* pop, int depth) -> std::optional<smt::Expr> {
              if (!overlay_ || depth > 8) return std::nullopt;
              if (auto pva = ir::extract_const_target_va(pop, dl, arch_)) {
                if (auto cval = overlay_->read_const_uint(*pva, byte_sz)) {
                  return ctx_.bv_val(*cval, bw);
                }
                return std::nullopt;
              }
              if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(pop)) {
                auto tv = eval_const_select_load(sel->getTrueValue(), depth + 1);
                auto fv = eval_const_select_load(sel->getFalseValue(), depth + 1);
                if (tv && fv) {
                  smt::Expr cond_e = eval_value(st, sel->getCondition());
                  return smt::ite(cond_e == ctx_.bv_val(1, 1), *tv, *fv).simplify();
                }
              }
              return std::nullopt;
            };

            if (overlay_ && (bw == 8 || bw == 16 || bw == 32 || bw == 64)) {
              if (const std::optional<uint64_t> const_va = ptr_e.as_u64()) {
                seed_const_overlay_range(*const_va, byte_sz);
                if (ram_unmodified) {
                  if (auto cval = overlay_->read_const_uint(*const_va, byte_sz)) {
                    st.env.insert_or_assign(&I, ctx_.bv_val(*cval, bw));
                    continue;
                  }
                }
              } else {
                seed_const_select_addrs(li->getPointerOperand(), 0);
                if (ram_unmodified) {
                  if (auto sel_val = eval_const_select_load(li->getPointerOperand(), 0)) {
                    st.env.insert_or_assign(&I, *sel_val);
                    continue;
                  }
                }
                if (auto base_va = find_const_table_base(li->getPointerOperand())) {
                  // Read contiguous constant overlay entries from `base_va` (byte-granular up to
                  // 4096 offsets to handle aligned and misaligned `byte_sz > 1` loads uniformly,
                  // falling back to 4096 aligned entries for larger multi-byte tables).
                  constexpr size_t kMaxByteOffsets = 4096;
                  const uint64_t max_addr = (ptr_bits_ == 32) ? 0xFFFFFFFFULL : UINT64_MAX;
                  std::vector<uint64_t> byte_indexed_vals;
                  byte_indexed_vals.reserve(256);
                  bool truncated_bytes = false;
                  for (size_t k = 0; k <= kMaxByteOffsets; ++k) {
                    if (static_cast<uint64_t>(k) > max_addr - *base_va) break;
                    const VA entry_va = *base_va + static_cast<uint64_t>(k);
                    if (byte_sz > 1 && entry_va > max_addr - (byte_sz - 1)) break;
                    auto entry_val = overlay_->read_const_uint(entry_va, byte_sz);
                    if (!entry_val) break;
                    if (k == kMaxByteOffsets) {
                      truncated_bytes = true;
                      break;
                    }
                    byte_indexed_vals.push_back(*entry_val);
                  }
                  if (!byte_indexed_vals.empty()) {
                    if (ram_unmodified) {
                      smt::Expr fallback = read_array_le(st.ram_mem, ptr_e, bw);
                      smt::Expr delta = ptr_e - ctx_.bv_val(*base_va, ptr_bits_);

                      const bool use_aligned = (byte_sz > 1 && truncated_bytes);
                      std::vector<uint64_t> mux_vals;
                      uint64_t entry_step = 1;
                      if (!use_aligned) {
                        mux_vals = std::move(byte_indexed_vals);
                      } else {
                        entry_step = byte_sz;
                        mux_vals.reserve(1024);
                        for (size_t k = 0; k < kMaxByteOffsets; ++k) {
                          const uint64_t off = static_cast<uint64_t>(k) * byte_sz;
                          if (off > max_addr - *base_va) break;
                          const VA entry_va = *base_va + off;
                          if (entry_va > max_addr - (byte_sz - 1)) break;
                          auto entry_val = overlay_->read_const_uint(entry_va, byte_sz);
                          if (!entry_val) break;
                          mux_vals.push_back(*entry_val);
                        }
                      }

                      const size_t n = mux_vals.size();
                      const uint64_t max_off = static_cast<uint64_t>(n - 1) * entry_step;
                      smt::Expr in_range = smt::ule(delta, ctx_.bv_val(max_off, ptr_bits_));
                      unsigned shift = 0;
                      if (entry_step > 1) {
                        in_range =
                            in_range && ((delta & ctx_.bv_val(entry_step - 1, ptr_bits_)) == ctx_.bv_val(0, ptr_bits_));
                        while ((uint64_t{1} << shift) < entry_step)
                          ++shift;
                      }
                      smt::Expr idx_full = (shift == 0) ? delta : smt::lshr(delta, ctx_.bv_val(shift, ptr_bits_));
                      unsigned idx_bits = 0;
                      while ((size_t{1} << idx_bits) < n)
                        ++idx_bits;
                      std::function<smt::Expr(size_t, unsigned)> build_mux = [&](size_t lo, unsigned bit) -> smt::Expr {
                        if (bit == 0) {
                          const uint64_t v = (lo < n) ? mux_vals[lo] : mux_vals[0];
                          return ctx_.bv_val(v, bw);
                        }
                        const size_t half = size_t{1} << (bit - 1);
                        smt::Expr lo_e = build_mux(lo, bit - 1);
                        if (lo + half >= n) return lo_e;
                        smt::Expr hi_e = build_mux(lo + half, bit - 1);
                        if (smt::same(lo_e, hi_e)) return lo_e;
                        smt::Expr sel_bit = idx_full.extract(bit - 1, bit - 1) == ctx_.bv_val(1, 1);
                        return smt::ite(sel_bit, hi_e, lo_e);
                      };
                      smt::Expr tree = build_mux(0, idx_bits);
                      st.env.insert_or_assign(&I, smt::ite(in_range, tree, fallback).simplify());
                      continue;
                    }
                    const size_t seed_bytes = std::min<size_t>(byte_indexed_vals.size() + byte_sz - 1, 256);
                    seed_const_overlay_range(*base_va, seed_bytes);
                  }
                }
              }
            }
            st.env.insert_or_assign(&I, read_array_le(st.ram_mem, ptr_e, bw));
          } else if (auto p_off = resolve_private_alloca_offset(li->getPointerOperand())) {
            st.env.insert_or_assign(&I, read_array_le(st.frame_mem, ctx_.bv_val(*p_off, ptr_bits_), bw).simplify());
          } else {
            st.env.insert_or_assign(&I, read_array_le(st.local_mem, ptr_e, bw));
          }
          continue;
        }

        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->isVolatile() || si->isAtomic()) {
            out.sound = false;
            if (out.unsound_reason.empty()) {
              out.unsound_reason = "Volatile/atomic store not supported in SmtTranslator";
            }
          }
          cur_eval_saw_undef = false;
          smt::Expr val_e = eval_value(st, si->getValueOperand());
          if (cur_eval_saw_undef) {
            mark_unsound("Storing unfrozen undef-derived value to memory in SmtTranslator");
          }
          cur_eval_saw_undef = false;
          smt::Expr ptr_e = eval_value(st, si->getPointerOperand()).simplify();
          if (cur_eval_saw_undef) {
            out.ub_triggered = (out.ub_triggered || st.reach).simplify();
          }
          if (si->getPointerAddressSpace() == kTargetAS) {
            if (const std::optional<uint64_t> store_va = overlay_ ? ptr_e.as_u64() : std::nullopt) {
              seed_const_overlay_range(*store_va, bit_width_to_byte_size(val_e.bw()));
            }
            st.ram_mem = write_array_le(st.ram_mem, ptr_e, val_e);
          } else if (auto p_off = resolve_private_alloca_offset(si->getPointerOperand())) {
            st.frame_mem = write_array_le(st.frame_mem, ctx_.bv_val(*p_off, ptr_bits_), val_e);
          } else {
            st.local_mem = write_array_le(st.local_mem, ptr_e, val_e);
          }
          continue;
        }

        if (auto* call = llvm::dyn_cast<llvm::CallBase>(&I)) {
          if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
            if (intr->getIntrinsicID() == llvm::Intrinsic::trap) {
              out.trapped = (out.trapped || st.reach).simplify();
              break;
            }
            if (ir::is_overflow_intrinsic(intr->getIntrinsicID())) continue;
            if (intr->getIntrinsicID() == llvm::Intrinsic::memset) {
              if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(intr); msi && msi->isVolatile()) {
                mark_unsound("Volatile llvm.memset");
                continue;
              }
              if (intr->arg_size() >= 3 && intr->getArgOperand(0)->getType()->getPointerAddressSpace() == 0) {
                auto p_off = resolve_private_alloca_offset(intr->getArgOperand(0));
                smt::Expr& dst_mem = p_off ? st.frame_mem : st.local_mem;
                cur_eval_saw_undef = false;
                smt::Expr dst = p_off ? ctx_.bv_val(*p_off, ptr_bits_) : eval_value(st, intr->getArgOperand(0));
                if (cur_eval_saw_undef) {
                  out.ub_triggered = (out.ub_triggered || st.reach).simplify();
                }
                cur_eval_saw_undef = false;
                smt::Expr fill = eval_value(st, intr->getArgOperand(1));
                if (cur_eval_saw_undef) {
                  mark_unsound("llvm.memset with unfrozen undef-derived fill value in SmtTranslator");
                }
                if (fill.bw() != 8) {
                  fill = (fill.bw() > 8) ? fill.extract(7, 0) : smt::zext(fill, 8 - fill.bw());
                }
                auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(intr->getArgOperand(2));
                if (len_ci && len_ci->getValue().getActiveBits() <= 64 && len_ci->getZExtValue() <= 64) {
                  uint64_t len = len_ci->getZExtValue();
                  for (uint64_t b = 0; b < len; ++b) {
                    smt::Expr off_addr = (b == 0) ? dst : (dst + ctx_.bv_val(b, ptr_bits_)).simplify();
                    dst_mem = smt::store(dst_mem, off_addr, fill);
                  }
                } else {
                  cur_eval_saw_undef = false;
                  smt::Expr len_e = eval_value(st, intr->getArgOperand(2));
                  if (cur_eval_saw_undef) {
                    out.ub_triggered = (out.ub_triggered || st.reach).simplify();
                  }
                  if (len_e.bw() != ptr_bits_) {
                    len_e = (len_e.bw() > ptr_bits_) ? len_e.extract(ptr_bits_ - 1, 0)
                                                     : smt::zext(len_e, ptr_bits_ - len_e.bw());
                  }
                  smt::Expr idx = ctx_.bound_bv("memset_idx", ptr_bits_);
                  smt::Expr in_range = smt::ult(idx - dst, len_e);
                  dst_mem = define_memory("memset", idx, smt::ite(in_range, fill, smt::select(dst_mem, idx)));
                }
                continue;
              }
            }
            if (intr->getIntrinsicID() == llvm::Intrinsic::memcpy) {
              if (auto* mcpi = llvm::dyn_cast<llvm::MemCpyInst>(intr); mcpi && mcpi->isVolatile()) {
                mark_unsound("Volatile llvm.memcpy");
                continue;
              }
              if (intr->arg_size() >= 3) {
                unsigned dst_as = intr->getArgOperand(0)->getType()->getPointerAddressSpace();
                unsigned src_as = intr->getArgOperand(1)->getType()->getPointerAddressSpace();
                if ((dst_as == 0 || dst_as == 1) && (src_as == 0 || src_as == 1)) {
                  auto dst_priv = (dst_as == 0) ? resolve_private_alloca_offset(intr->getArgOperand(0)) : std::nullopt;
                  auto src_priv = (src_as == 0) ? resolve_private_alloca_offset(intr->getArgOperand(1)) : std::nullopt;
                  cur_eval_saw_undef = false;
                  smt::Expr dst = dst_priv ? ctx_.bv_val(*dst_priv, ptr_bits_) : eval_value(st, intr->getArgOperand(0));
                  smt::Expr src = src_priv ? ctx_.bv_val(*src_priv, ptr_bits_) : eval_value(st, intr->getArgOperand(1));
                  if (cur_eval_saw_undef) {
                    out.ub_triggered = (out.ub_triggered || st.reach).simplify();
                  }
                  smt::Expr& dst_mem = (dst_as == 1) ? st.ram_mem : (dst_priv ? st.frame_mem : st.local_mem);
                  smt::Expr src_snap = (src_as == 1) ? st.ram_mem : (src_priv ? st.frame_mem : st.local_mem);
                  auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(intr->getArgOperand(2));
                  if (len_ci && len_ci->getValue().getActiveBits() <= 64 && len_ci->getZExtValue() <= 64) {
                    uint64_t len = len_ci->getZExtValue();
                    smt::Expr updated = dst_mem;
                    for (uint64_t b = 0; b < len; ++b) {
                      smt::Expr s_addr = (b == 0) ? src : (src + ctx_.bv_val(b, ptr_bits_)).simplify();
                      smt::Expr d_addr = (b == 0) ? dst : (dst + ctx_.bv_val(b, ptr_bits_)).simplify();
                      updated = smt::store(updated, d_addr, smt::select(src_snap, s_addr).simplify());
                    }
                    dst_mem = std::move(updated);
                  } else {
                    cur_eval_saw_undef = false;
                    smt::Expr len_e = eval_value(st, intr->getArgOperand(2));
                    if (cur_eval_saw_undef) {
                      out.ub_triggered = (out.ub_triggered || st.reach).simplify();
                    }
                    if (len_e.bw() != ptr_bits_) {
                      len_e = (len_e.bw() > ptr_bits_) ? len_e.extract(ptr_bits_ - 1, 0)
                                                       : smt::zext(len_e, ptr_bits_ - len_e.bw());
                    }
                    smt::Expr dst_snap = dst_mem;
                    smt::Expr idx = ctx_.bound_bv("memcpy_idx", ptr_bits_);
                    smt::Expr off = idx - dst;
                    smt::Expr in_range = smt::ult(off, len_e);
                    dst_mem =
                        define_memory("memcpy", idx,
                                      smt::ite(in_range, smt::select(src_snap, src + off), smt::select(dst_snap, idx)));
                  }
                  continue;
                }
              }
            }
            if (intr->getIntrinsicID() == llvm::Intrinsic::addressofreturnaddress) {
              st.env.insert_or_assign(&I, ret_addr_ptr_);
              continue;
            }
            active_st = &st;
            SmtEvalResult pure_intr = smt_eval_pure_instruction(intr, eval_ctx);
            active_st = nullptr;
            if (pure_intr.ok()) {
              st.env.insert_or_assign(&I, std::move(*pure_intr.expr));
              continue;
            }
          }

          if (const auto* callee = call->getCalledFunction()) {
            llvm::StringRef cname = callee->getName();
            const intrinsics::Kind ikind = intrinsics::classify(cname);
            const intrinsics::SmtPolicy ipol = intrinsics::smt_policy(ikind);

            if (ipol == intrinsics::SmtPolicy::IndirectJump) {
              if (call->arg_size() < 1) {
                mark_unsound("Malformed @karyo.jump_indirect without target operand");
                break;
              }
              smt::Expr target_bv = eval_value(st, call->getArgOperand(0));
              VA insn_va = 0;
              if (call->arg_size() >= 2) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1))) {
                  insn_va = ci->getZExtValue();
                }
              }
              if (const auto* jmp_ci = llvm::dyn_cast<llvm::CallInst>(call)) {
                out.indirect_jumps.push_back({jmp_ci, insn_va, bb->getName().str(), st.reach, target_bv});
              } else {
                mark_unsound("Non-CallInst @karyo.jump_indirect not supported in SmtTranslator");
              }
              break;
            }

            if (ipol == intrinsics::SmtPolicy::FreshPerInvocation) {
              if (call->getType()->isIntegerTy()) {
                unsigned rbw = call->getType()->getIntegerBitWidth();
                std::string nm = "clobber_reg_" + std::to_string(next_undef_id_++);
                st.env.insert_or_assign(&I, ctx_.bv_const(nm, rbw));
              } else {
                mark_unsound("Non-integer clobber_reg return type in SmtTranslator");
                if (!call->getType()->isVoidTy()) {
                  st.env.insert_or_assign(
                      &I, fresh_unsound_bv("clobber_reg_bad", call->getType(), "Non-integer clobber_reg return type"));
                }
              }
              continue;
            }

            if (ipol == intrinsics::SmtPolicy::InvalidateMemory) {
              mark_unsound("Memory clobber_range: " + cname.str());
              st.ram_mem = ctx_.byte_array_const("ram_postcall_" + std::to_string(next_undef_id_++), ptr_bits_);
              st.local_mem = ctx_.byte_array_const("local_postcall_" + std::to_string(next_undef_id_++), ptr_bits_);
              if (!call->getType()->isVoidTy()) {
                st.env.insert_or_assign(&I, fresh_unsound_bv("clobber_range_ret", call->getType(),
                                                             "Non-void clobber_range in SmtTranslator"));
              }
              continue;
            }

            const bool is_pure_intrinsic_uf = (ipol == intrinsics::SmtPolicy::PureEntryUF);
            const bool is_generic_pure_external_uf =
                (ipol == intrinsics::SmtPolicy::None && callee->isDeclaration() && callee->doesNotAccessMemory() &&
                 (call->doesNotThrow() || callee->doesNotThrow()) && !call->doesNotReturn() &&
                 !callee->doesNotReturn() && !call->getType()->isVoidTy());
            const bool is_pure_external_uf = is_pure_intrinsic_uf || is_generic_pure_external_uf;
            if (!is_pure_external_uf) {
              if (!callee->isDeclaration()) {
                mark_unsound("Call to defined helper function not inlined: " + cname.str());
              } else {
                mark_unsound("Impure external call: " + cname.str());
              }
              if (!call->doesNotAccessMemory() && !call->onlyReadsMemory() && !call->onlyAccessesInaccessibleMemory()) {
                st.ram_mem = ctx_.byte_array_const("ram_postcall_" + std::to_string(next_undef_id_++), ptr_bits_);
                st.local_mem = ctx_.byte_array_const("local_postcall_" + std::to_string(next_undef_id_++), ptr_bits_);
              }
            }
            if (call->getType()->isIntegerTy()) {
              unsigned rbw = call->getType()->getIntegerBitWidth();
              if (!is_pure_external_uf) {
                std::string nm = "call_ret_" + std::to_string(next_undef_id_++);
                st.env.insert_or_assign(&I, ctx_.bv_const(nm, rbw));
                continue;
              }
              std::vector<smt::Expr> args;
              args.reserve(call->arg_size());
              std::string uf_name = cname.str() + "__r" + std::to_string(rbw);
              for (unsigned k = 0; k < call->arg_size(); ++k) {
                args.push_back(eval_value(st, call->getArgOperand(k)));
                uf_name += "_" + std::to_string(args.back().bw());
              }
              st.env.insert_or_assign(&I, ctx_.apply(uf_name, args, rbw));
              continue;
            }
            if (!call->getType()->isVoidTy()) {
              st.env.insert_or_assign(
                  &I, fresh_unsound_bv("unsupported_call", call->getType(),
                                       "Unsupported non-integer call return type in SmtTranslator: " + cname.str()));
              continue;
            }
          } else {
            out.sound = false;
            out.unsound_reason = "Indirect call not supported in SmtTranslator";
            st.ram_mem = ctx_.byte_array_const("ram_postcall_" + std::to_string(next_undef_id_++), ptr_bits_);
            if (!call->getType()->isVoidTy()) {
              st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_icall", call->getType(),
                                                           "Indirect call not supported in SmtTranslator"));
            }
          }
          continue;
        }

        if (auto* br = llvm::dyn_cast<llvm::BranchInst>(&I)) {
          if (br->isUnconditional()) {
            push_edge(br->getSuccessor(0), ctx_.bool_val(true), st);
          } else {
            cur_eval_saw_undef = false;
            smt::Expr cv = eval_value(st, br->getCondition());
            if (cur_eval_saw_undef) {
              out.ub_triggered = (out.ub_triggered || st.reach).simplify();
            }
            smt::Expr cb = (cv == ctx_.bv_val(1, 1)).simplify();
            push_edge(br->getSuccessor(0), cb, st);
            push_edge(br->getSuccessor(1), !cb, st);
          }
          break;
        }

        if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(&I)) {
          cur_eval_saw_undef = false;
          smt::Expr cv = eval_value(st, sw->getCondition());
          if (cur_eval_saw_undef) {
            out.ub_triggered = (out.ub_triggered || st.reach).simplify();
          }
          smt::Expr any_case = ctx_.bool_val(false);
          for (const auto& cs : sw->cases()) {
            smt::Expr k = smt_bv_from_apint(ctx_, cs.getCaseValue()->getValue());
            smt::Expr m = (cv == k);
            any_case = any_case || m;
            push_edge(cs.getCaseSuccessor(), m, st);
          }
          push_edge(sw->getDefaultDest(), !any_case, st);
          break;
        }

        if (auto* ret = llvm::dyn_cast<llvm::ReturnInst>(&I)) {
          smt::Expr rv = ret->getReturnValue() ? eval_value(st, ret->getReturnValue()) : ctx_.bv_val(0, ptr_bits_);
          returns.push_back({st.reach, rv, st.local_mem, st.ram_mem});
          break;
        }

        if (llvm::isa<llvm::UnreachableInst>(&I)) {
          out.ub_triggered = (out.ub_triggered || st.reach).simplify();
          break;
        }

        active_st = &st;
        SmtEvalResult pure_res = smt_eval_pure_instruction(&I, eval_ctx);
        active_st = nullptr;
        if (pure_res.ok()) {
          st.env.insert_or_assign(&I, std::move(*pure_res.expr));
          continue;
        }
        std::string reason = pure_res.reason.empty()
                                 ? (std::string("Unsupported instruction in SmtTranslator: ") + I.getOpcodeName())
                                 : pure_res.reason;
        if (!I.getType()->isVoidTy()) {
          st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_inst", I.getType(), reason));
        } else {
          mark_unsound(reason);
        }
      }
    }

    pending_in = std::move(next_iter_backedges);
    if (pending_in.empty()) break;
  }

  if (total_frame_size > 0) {
    if (total_frame_size > frame_region_size || max_frame_align > frame_region_lo) {
      mark_unsound("Alloca frame size exceeds SmtTranslator stack region");
    } else {
      out.frame_base = frame_base;
      out.frame_size = total_frame_size;
      init_constraints_.push_back(smt::uge(frame_base, ctx_.bv_val(frame_region_lo, ptr_bits_)));
      init_constraints_.push_back(smt::ule(frame_base, ctx_.bv_val(frame_region_hi - total_frame_size, ptr_bits_)));
      if ((max_frame_align & (max_frame_align - 1)) == 0 && max_frame_align > 1) {
        init_constraints_.push_back((frame_base & ctx_.bv_val(max_frame_align - 1, ptr_bits_)) ==
                                    ctx_.bv_val(0, ptr_bits_));
      }
      constexpr uint64_t kCallerGuard = 0x10000ULL;
      for (const smt::Expr& arg_val : as0_ptr_arg_vals) {
        init_constraints_.push_back(smt::ult(arg_val, ctx_.bv_val(frame_region_lo - kCallerGuard, ptr_bits_)));
      }
    }
  }

  if (returns.empty()) {
    out.ret_expr = ctx_.bv_val(0, ptr_bits_);
    out.local_mem = local0;
    out.ram_mem = initial_ram_;
    out.returned = ctx_.bool_val(false);
  } else {
    smt::Expr acc_ret = returns.back().val;
    smt::Expr acc_lmem = returns.back().local_mem;
    smt::Expr acc_rmem = returns.back().ram_mem;
    smt::Expr any_ret = returns.back().cond;
    for (int i = static_cast<int>(returns.size()) - 2; i >= 0; --i) {
      if ((i & 15) == 0 && deadline_expired()) return finish_timeout();
      acc_ret = smt::ite(returns[i].cond, returns[i].val, acc_ret);
      acc_lmem = smt::ite(returns[i].cond, returns[i].local_mem, acc_lmem);
      acc_rmem = smt::ite(returns[i].cond, returns[i].ram_mem, acc_rmem);
      any_ret = any_ret || returns[i].cond;
    }
    out.ret_expr = acc_ret.simplify();
    out.local_mem = acc_lmem.simplify();
    out.ram_mem = acc_rmem.simplify();
    out.returned = any_ret.simplify();
    if (raw_abi) {
      for (size_t i = 0; i < rnames.size(); ++i) {
        if (rnames[i] == "rsp" || rnames[i] == "esp") continue;
        out.state_out.emplace(
            i, read_array_le(acc_lmem, ctx_.bv_val(kStatePtrVal + i * ptr_bytes_, ptr_bits_), ptr_bits_).simplify());
      }
    }
  }

  return out;
}

void SmtTranslator::seed_const_overlay_range(VA va, size_t n) {
  if (!overlay_) return;
  for (size_t b = 0; b < n; ++b) {
    if (UINT64_MAX - va < b) break;
    MemoryMutability mut = MemoryMutability::Mutable;
    auto ob = overlay_->read_byte(va + b, &mut);
    if (ob && mut == MemoryMutability::Constant) {
      seeded_ram_bytes_.emplace(va + b, *ob);
    }
  }
}

}  // namespace karyo::smt_detail
