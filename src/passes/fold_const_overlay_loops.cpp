#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace karyo::passes {

namespace {

bool is_supported_value_type(const llvm::Type* ty, unsigned ptr_bits) {
  if (!ty) return false;
  if (auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) {
    return it->getBitWidth() >= 1 && it->getBitWidth() <= 64;
  }
  return ty->isPointerTy() && ty->getPointerAddressSpace() == kTargetAS && (ptr_bits == 32 || ptr_bits == 64);
}

unsigned value_bitwidth(const llvm::Type* ty, unsigned ptr_bits) {
  if (auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) return it->getBitWidth();
  return ptr_bits;
}

bool is_supported_load_type(const llvm::Type* ty) {
  auto* it = llvm::dyn_cast<llvm::IntegerType>(ty);
  if (!it) return false;
  const unsigned bw = it->getBitWidth();
  return bw == 8 || bw == 16 || bw == 32 || bw == 64;
}

bool dominates_block(const llvm::Value* v, const llvm::BasicBlock* bb, const llvm::DominatorTree& dt) {
  if (!v || !bb) return false;
  if (llvm::isa<llvm::Constant>(v) || llvm::isa<llvm::Argument>(v)) return true;
  if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
    return inst->getParent() != bb && dt.dominates(inst, bb);
  }
  return false;
}

std::optional<llvm::APInt> eval_gep_op(const llvm::GEPOperator* gep, const llvm::APInt& base_ap,
                                       const llvm::DataLayout& dl, unsigned ptr_bits,
                                       const std::function<std::optional<llvm::APInt>(const llvm::Value*)>& eval_idx) {
  if (!gep || gep->getPointerAddressSpace() != kTargetAS) return std::nullopt;
  llvm::APInt acc = base_ap.zextOrTrunc(ptr_bits);
  auto gti = llvm::gep_type_begin(gep);
  auto gte = llvm::gep_type_end(gep);
  for (; gti != gte; ++gti) {
    const llvm::Value* idx_v = gti.getOperand();
    if (llvm::StructType* st = gti.getStructTypeOrNull()) {
      auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v);
      if (!ci || ci->getValue().getActiveBits() > 32) return std::nullopt;
      const uint32_t field = static_cast<uint32_t>(ci->getZExtValue());
      if (field >= st->getNumElements()) return std::nullopt;
      acc += llvm::APInt(ptr_bits, dl.getStructLayout(st)->getElementOffset(field));
    } else {
      const llvm::TypeSize elem_sz = dl.getTypeAllocSize(gti.getIndexedType());
      if (elem_sz.isScalable()) return std::nullopt;
      auto idx_ap = eval_idx(idx_v);
      if (!idx_ap) return std::nullopt;
      acc += idx_ap->sextOrTrunc(ptr_bits) * llvm::APInt(ptr_bits, elem_sz.getFixedValue());
    }
  }
  return acc;
}

// Evaluates a loop-invariant external value (defined outside `loop_bb`) under an optional single
// boolean leaf assignment. Fails closed on undef/poison, unsupported casts (including narrow
// `inttoptr`), or more than one distinct boolean leaf.
struct ExtEvalState {
  const llvm::BasicBlock* loop_bb = nullptr;
  const llvm::DataLayout* dl = nullptr;
  unsigned ptr_bits = 64;
  llvm::Value* bool_leaf = nullptr;
  bool discover_leaf = true;
  bool bool_leaf_val = false;
  llvm::DenseMap<const llvm::Value*, llvm::APInt> cache;

  std::optional<llvm::APInt> eval(llvm::Value* v, unsigned depth = 0) {
    if (!v || depth > 12) return std::nullopt;
    if (auto it = cache.find(v); it != cache.end()) return it->second;

    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      if (ci->getBitWidth() == 0 || ci->getBitWidth() > 64) return std::nullopt;
      return ci->getValue();
    }
    if (llvm::isa<llvm::ConstantPointerNull>(v)) {
      if (v->getType()->getPointerAddressSpace() != kTargetAS) return std::nullopt;
      return llvm::APInt::getZero(ptr_bits);
    }
    if (llvm::isa<llvm::UndefValue>(v) || llvm::isa<llvm::PoisonValue>(v)) return std::nullopt;
    if (!is_supported_value_type(v->getType(), ptr_bits)) return std::nullopt;

    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      std::optional<llvm::APInt> res;
      if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
        if (!ce->getOperand(0)->getType()->isIntegerTy(ptr_bits)) return std::nullopt;
        res = eval(ce->getOperand(0), depth + 1);
      } else if (ce->getOpcode() == llvm::Instruction::PtrToInt) {
        if (!ce->getType()->isIntegerTy(ptr_bits) ||
            ce->getOperand(0)->getType()->getPointerAddressSpace() != kTargetAS) {
          return std::nullopt;
        }
        res = eval(ce->getOperand(0), depth + 1);
      } else if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ce)) {
        auto base_ap = eval(gep->getPointerOperand(), depth + 1);
        if (!base_ap) return std::nullopt;
        res = eval_gep_op(gep, *base_ap, *dl, ptr_bits,
                          [&](const llvm::Value* iv) { return eval(const_cast<llvm::Value*>(iv), depth + 1); });
      } else if (ce->getOpcode() == llvm::Instruction::BitCast) {
        if (ce->getOperand(0)->getType() == ce->getType()) res = eval(ce->getOperand(0), depth + 1);
      }
      if (res) cache.try_emplace(v, *res);
      return res;
    }

    if (llvm::isa<llvm::Constant>(v)) return std::nullopt;

    if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (inst->getParent() == loop_bb) return std::nullopt;
      if (v == bool_leaf) {
        return llvm::APInt(1, bool_leaf_val ? 1u : 0u);
      }

      std::optional<llvm::APInt> res;
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
        auto a = eval(bo->getOperand(0), depth + 1);
        auto b = eval(bo->getOperand(1), depth + 1);
        if (a && b) res = ir::eval_binary_inst(*bo, *a, *b);
      } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(inst)) {
        const unsigned opc = ci->getOpcode();
        if (opc == llvm::Instruction::IntToPtr) {
          if (ci->getOperand(0)->getType()->isIntegerTy(ptr_bits)) res = eval(ci->getOperand(0), depth + 1);
        } else if (opc == llvm::Instruction::PtrToInt) {
          if (ci->getType()->isIntegerTy(ptr_bits) &&
              ci->getOperand(0)->getType()->getPointerAddressSpace() == kTargetAS) {
            res = eval(ci->getOperand(0), depth + 1);
          }
        } else if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt ||
                   opc == llvm::Instruction::Trunc || opc == llvm::Instruction::BitCast) {
          if (ci->getOperand(0)->getType()->isIntegerTy() && ci->getType()->isIntegerTy()) {
            if (auto src = eval(ci->getOperand(0), depth + 1)) {
              res = ir::eval_cast_inst(*ci, *src, ci->getType()->getIntegerBitWidth());
            }
          }
        }
      } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
        if (is_supported_value_type(ic->getOperand(0)->getType(), ptr_bits) &&
            ic->getOperand(0)->getType() == ic->getOperand(1)->getType()) {
          auto a = eval(ic->getOperand(0), depth + 1);
          auto b = eval(ic->getOperand(1), depth + 1);
          if (a && b) res = llvm::APInt(1, ir::eval_icmp_op(ic->getPredicate(), *a, *b) ? 1u : 0u);
        }
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
        if (sel->getCondition()->getType()->isIntegerTy(1)) {
          if (auto c = eval(sel->getCondition(), depth + 1)) {
            res = eval(c->isOne() ? sel->getTrueValue() : sel->getFalseValue(), depth + 1);
          }
        }
      } else if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(inst)) {
        if (auto base_ap = eval(gep->getPointerOperand(), depth + 1)) {
          res = eval_gep_op(gep, *base_ap, *dl, ptr_bits,
                            [&](const llvm::Value* iv) { return eval(const_cast<llvm::Value*>(iv), depth + 1); });
        }
      } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
        const unsigned arity = ir::scalar_intrinsic_value_arity(ii);
        if (arity >= 1 && arity <= 3) {
          auto a = eval(ii->getArgOperand(0), depth + 1);
          std::optional<llvm::APInt> b, c;
          if (arity >= 2) b = eval(ii->getArgOperand(1), depth + 1);
          if (arity >= 3) c = eval(ii->getArgOperand(2), depth + 1);
          if (a && (arity < 2 || b) && (arity < 3 || c)) {
            res = ir::eval_scalar_intrinsic(*ii, *a, b ? &*b : nullptr, c ? &*c : nullptr);
          }
        }
      }
      if (res) {
        cache.try_emplace(v, *res);
        return res;
      }
    }

    // Fallback: bind at most one non-constant `i1` value as the single boolean leaf.
    if (v->getType()->isIntegerTy(1)) {
      if (bool_leaf == v) return llvm::APInt(1, bool_leaf_val ? 1u : 0u);
      if (discover_leaf && bool_leaf == nullptr) {
        bool_leaf = v;
        return llvm::APInt(1, bool_leaf_val ? 1u : 0u);
      }
    }
    return std::nullopt;
  }
};

llvm::Constant* materialize_const(llvm::Type* ty, const llvm::APInt& ap, unsigned ptr_bits) {
  if (ty->isIntegerTy()) return llvm::ConstantInt::get(ty, ap);
  auto* iptr_ty = llvm::IntegerType::get(ty->getContext(), ptr_bits);
  return llvm::ConstantExpr::getIntToPtr(llvm::ConstantInt::get(iptr_ty, ap), ty);
}

bool validate_loop_block(llvm::BasicBlock& BB, unsigned ptr_bits, llvm::BranchInst*& out_br,
                         llvm::BasicBlock*& out_exit_bb, llvm::SmallVectorImpl<llvm::PHINode*>& out_phis,
                         llvm::SmallVectorImpl<llvm::Instruction*>& out_live_outs) {
  out_br = nullptr;
  out_exit_bb = nullptr;
  out_phis.clear();
  out_live_outs.clear();
  if (BB.isEHPad()) return false;

  auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
  if (!br || !br->isConditional()) return false;
  llvm::BasicBlock* succ0 = br->getSuccessor(0);
  llvm::BasicBlock* succ1 = br->getSuccessor(1);
  if ((succ0 == &BB) == (succ1 == &BB)) return false;

  bool has_overlay_load = false;
  for (llvm::Instruction& I : BB) {
    if (&I == br) continue;
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
      if (!is_supported_value_type(phi->getType(), ptr_bits) || phi->getNumIncomingValues() < 2) return false;
      out_phis.push_back(phi);
    } else if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
      if (ld->isVolatile() || ld->isAtomic() || ld->getPointerAddressSpace() != kTargetAS ||
          !is_supported_load_type(ld->getType())) {
        return false;
      }
      has_overlay_load = true;
    } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
      if (!bo->getType()->isIntegerTy() || bo->getType()->getIntegerBitWidth() > 64) return false;
    } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(&I)) {
      const unsigned opc = ci->getOpcode();
      if (opc == llvm::Instruction::IntToPtr) {
        if (!ci->getOperand(0)->getType()->isIntegerTy(ptr_bits) || !ci->getType()->isPointerTy() ||
            ci->getType()->getPointerAddressSpace() != kTargetAS) {
          return false;
        }
      } else if (opc == llvm::Instruction::PtrToInt) {
        if (!ci->getType()->isIntegerTy(ptr_bits) || !ci->getOperand(0)->getType()->isPointerTy() ||
            ci->getOperand(0)->getType()->getPointerAddressSpace() != kTargetAS) {
          return false;
        }
      } else if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt || opc == llvm::Instruction::Trunc ||
                 opc == llvm::Instruction::BitCast) {
        if (!ci->getOperand(0)->getType()->isIntegerTy() || !ci->getType()->isIntegerTy() ||
            ci->getOperand(0)->getType()->getIntegerBitWidth() > 64 || ci->getType()->getIntegerBitWidth() > 64) {
          return false;
        }
      } else {
        return false;
      }
    } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
      if (!is_supported_value_type(ic->getOperand(0)->getType(), ptr_bits) ||
          ic->getOperand(0)->getType() != ic->getOperand(1)->getType()) {
        return false;
      }
    } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
      if (!sel->getCondition()->getType()->isIntegerTy(1) || !is_supported_value_type(sel->getType(), ptr_bits)) {
        return false;
      }
    } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
      if (gep->getPointerAddressSpace() != kTargetAS) return false;
    } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
      const bool ok_scalar = ir::scalar_intrinsic_value_arity(ii) > 0 && ii->getType()->isIntegerTy() &&
                             ii->getType()->getIntegerBitWidth() <= 64;
      const bool ok_ovf = ir::is_overflow_intrinsic(ii) && ii->getArgOperand(0)->getType()->isIntegerTy() &&
                          ii->getArgOperand(0)->getType()->getIntegerBitWidth() <= 64;
      if (!ok_scalar && !ok_ovf) return false;
    } else if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
      auto* agg = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
      if (!agg || agg->getParent() != &BB || !ir::is_overflow_intrinsic(agg)) return false;
    } else {
      return false;
    }

    if (I.mayHaveSideEffects()) return false;

    for (const llvm::User* U : I.users()) {
      const auto* ui = llvm::dyn_cast<llvm::Instruction>(U);
      if (!ui || ui->getParent() != &BB) {
        if (!is_supported_value_type(I.getType(), ptr_bits)) return false;
        out_live_outs.push_back(&I);
        break;
      }
    }
  }

  if (out_phis.empty() || !has_overlay_load) return false;
  out_br = br;
  out_exit_bb = (succ0 == &BB) ? succ1 : succ0;
  return true;
}

uint32_t fold_const_overlay_loops_in_func(llvm::Function& F, Arch arch, const OverlayMap& overlay, uint32_t max_iters,
                                          bool trust_const, bool& out_cfg_changed) {
  if (F.isDeclaration() || F.empty() || max_iters == 0) return 0;
  llvm::Module* mod = F.getParent();
  if (!mod || !mod->getDataLayout().isLittleEndian()) return 0;

  const llvm::DataLayout& dl = mod->getDataLayout();
  const unsigned ptr_bits = (arch == Arch::X86) ? 32u : 64u;
  const uint64_t va_mask = (arch == Arch::X86) ? 0xFFFFFFFFULL : ~uint64_t{0};

  std::optional<ir::TargetWriteSummary> target_writes;
  auto ensure_target_writes = [&]() -> const ir::TargetWriteSummary& {
    if (!target_writes) target_writes = ir::TargetWriteSummary::collect(F, arch);
    return *target_writes;
  };
  std::optional<llvm::DominatorTree> DT;
  auto ensure_dt = [&]() -> llvm::DominatorTree& {
    if (!DT) DT.emplace(F);
    return *DT;
  };

  uint32_t folded = 0;
  llvm::SmallVector<llvm::BasicBlock*, 16> blocks;
  for (llvm::BasicBlock& BB : F)
    blocks.push_back(&BB);

  for (llvm::BasicBlock* BBPtr : blocks) {
    llvm::BasicBlock& BB = *BBPtr;
    llvm::BranchInst* br = nullptr;
    llvm::BasicBlock* exit_bb = nullptr;
    llvm::SmallVector<llvm::PHINode*, 4> phis;
    llvm::SmallVector<llvm::Instruction*, 4> live_outs;
    if (!validate_loop_block(BB, ptr_bits, br, exit_bb, phis, live_outs)) continue;
    if (!ensure_dt().isReachableFromEntry(&BB)) continue;

    // Collect distinct non-self entry predecessor blocks.
    llvm::SmallVector<llvm::BasicBlock*, 4> entry_preds;
    llvm::DenseSet<llvm::BasicBlock*> pred_seen;
    bool has_self_edge = false;
    for (unsigned i = 0; i < phis[0]->getNumIncomingValues(); ++i) {
      llvm::BasicBlock* inc_bb = phis[0]->getIncomingBlock(i);
      if (inc_bb == &BB) {
        has_self_edge = true;
      } else if (pred_seen.insert(inc_bb).second) {
        entry_preds.push_back(inc_bb);
      }
    }
    if (!has_self_edge || entry_preds.empty()) continue;

    // Collect all direct external (non-`BB`) value operands consumed by `BB`.
    llvm::SmallVector<llvm::Value*, 8> direct_ext_ops;
    llvm::DenseSet<llvm::Value*> direct_ext_seen;
    auto record_ext = [&](llvm::Value* v) {
      if (!v) return;
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v); inst && inst->getParent() == &BB) return;
      if (llvm::isa<llvm::BasicBlock>(v) || llvm::isa<llvm::Function>(v)) return;
      if (direct_ext_seen.insert(v).second) direct_ext_ops.push_back(v);
    };
    for (llvm::Instruction& I : BB) {
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          if (phi->getIncomingBlock(i) != &BB) record_ext(phi->getIncomingValue(i));
        }
      } else {
        for (llvm::Value* op : I.operands()) {
          if (&I == br && llvm::isa<llvm::BasicBlock>(op)) continue;
          if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
            if (op == ii->getCalledOperand()) continue;
          }
          record_ext(op);
        }
      }
    }

    // Discover whether there is 0 or 1 boolean leaf across all external operands.
    ExtEvalState probe;
    probe.loop_bb = &BB;
    probe.dl = &dl;
    probe.ptr_bits = ptr_bits;
    probe.discover_leaf = true;
    probe.bool_leaf_val = false;
    bool ext_ok = true;
    for (llvm::Value* ev : direct_ext_ops) {
      if (!probe.eval(ev)) {
        ext_ok = false;
        break;
      }
    }
    if (!ext_ok) continue;

    llvm::Value* bool_leaf = probe.bool_leaf;
    const bool exit_on_true = (br->getSuccessor(0) == exit_bb);

    auto run_scenario = [&](llvm::BasicBlock* pred_bb, bool leaf_val, llvm::SmallVectorImpl<llvm::APInt>& out_vals,
                            llvm::DenseMap<llvm::Value*, llvm::APInt>* out_ext_vals = nullptr) -> bool {
      ExtEvalState ext;
      ext.loop_bb = &BB;
      ext.dl = &dl;
      ext.ptr_bits = ptr_bits;
      ext.bool_leaf = bool_leaf;
      ext.discover_leaf = false;
      ext.bool_leaf_val = leaf_val;

      llvm::DenseMap<const llvm::Value*, llvm::APInt> ext_vals;
      for (llvm::Value* ev : direct_ext_ops) {
        auto v = ext.eval(ev);
        if (!v) return false;
        ext_vals.try_emplace(ev, *v);
        if (out_ext_vals) out_ext_vals->try_emplace(ev, *v);
      }

      llvm::SmallVector<llvm::APInt, 4> phi_vals;
      phi_vals.reserve(phis.size());
      for (llvm::PHINode* phi : phis) {
        llvm::Value* init_v = phi->getIncomingValueForBlock(pred_bb);
        auto it = ext_vals.find(init_v);
        if (it == ext_vals.end()) return false;
        phi_vals.push_back(it->second);
      }

      llvm::DenseMap<const llvm::Value*, llvm::APInt> cur;
      auto get_val = [&](const llvm::Value* v) -> std::optional<llvm::APInt> {
        if (auto it = cur.find(v); it != cur.end()) return it->second;
        if (auto it = ext_vals.find(v); it != ext_vals.end()) return it->second;
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
          if (ci->getBitWidth() > 0 && ci->getBitWidth() <= 64) return ci->getValue();
        }
        return std::nullopt;
      };

      for (uint32_t iter = 0; iter < max_iters; ++iter) {
        cur.clear();
        for (size_t i = 0; i < phis.size(); ++i) {
          cur.try_emplace(phis[i], phi_vals[i]);
        }

        for (llvm::Instruction& I : BB) {
          if (&I == br || llvm::isa<llvm::PHINode>(&I)) continue;
          if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I); ii && ir::is_overflow_intrinsic(ii)) {
            continue;
          }

          std::optional<llvm::APInt> res;
          if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            auto ptr_ap = get_val(ld->getPointerOperand());
            if (!ptr_ap) return false;
            const uint64_t bytes = ld->getType()->getIntegerBitWidth() / 8;
            const VA va = ir::mask_va(ptr_ap->getZExtValue(), arch);
            if (bytes == 0 || va > va_mask - (bytes - 1)) return false;
            if (ensure_target_writes().may_alias_const_overlay(ld, va, bytes, trust_const)) return false;
            auto val = overlay.read_const_uint(va, bytes);
            if (!val) return false;
            res = llvm::APInt(ld->getType()->getIntegerBitWidth(), *val);
          } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
            auto a = get_val(bo->getOperand(0));
            auto b = get_val(bo->getOperand(1));
            if (!a || !b) return false;
            res = ir::eval_binary_inst(*bo, *a, *b);
          } else if (auto* ci = llvm::dyn_cast<llvm::CastInst>(&I)) {
            auto src = get_val(ci->getOperand(0));
            if (!src) return false;
            const unsigned dst_bits = value_bitwidth(ci->getType(), ptr_bits);
            res = ir::eval_cast_inst(*ci, *src, dst_bits);
          } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
            auto a = get_val(ic->getOperand(0));
            auto b = get_val(ic->getOperand(1));
            if (!a || !b) return false;
            res = llvm::APInt(1, ir::eval_icmp_op(ic->getPredicate(), *a, *b) ? 1u : 0u);
          } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
            auto c = get_val(sel->getCondition());
            if (!c) return false;
            res = get_val(c->isOne() ? sel->getTrueValue() : sel->getFalseValue());
          } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
            auto base_ap = get_val(gep->getPointerOperand());
            if (!base_ap) return false;
            res = eval_gep_op(llvm::cast<llvm::GEPOperator>(gep), *base_ap, dl, ptr_bits, get_val);
          } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
            const unsigned arity = ir::scalar_intrinsic_value_arity(ii);
            auto a = get_val(ii->getArgOperand(0));
            std::optional<llvm::APInt> b, c;
            if (arity >= 2) b = get_val(ii->getArgOperand(1));
            if (arity >= 3) c = get_val(ii->getArgOperand(2));
            if (!a || (arity >= 2 && !b) || (arity >= 3 && !c)) return false;
            res = ir::eval_scalar_intrinsic(*ii, *a, b ? &*b : nullptr, c ? &*c : nullptr);
          } else if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
            auto* agg = llvm::cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
            auto a = get_val(agg->getArgOperand(0));
            auto b = get_val(agg->getArgOperand(1));
            if (!a || !b) return false;
            res = ir::eval_overflow_extract(*ev, *a, *b);
          }
          if (!res) return false;
          cur.try_emplace(&I, *res);
        }

        auto cond_ap = get_val(br->getCondition());
        if (!cond_ap || cond_ap->getBitWidth() != 1) return false;
        const bool take_exit = (cond_ap->isOne() == exit_on_true);
        if (take_exit) {
          out_vals.clear();
          out_vals.reserve(live_outs.size());
          for (llvm::Instruction* lo : live_outs) {
            auto it = cur.find(lo);
            if (it == cur.end()) return false;
            out_vals.push_back(it->second);
          }
          return true;
        }

        llvm::SmallVector<llvm::APInt, 4> next_phi_vals;
        next_phi_vals.reserve(phis.size());
        for (llvm::PHINode* phi : phis) {
          auto nv = get_val(phi->getIncomingValueForBlock(&BB));
          if (!nv) return false;
          next_phi_vals.push_back(*nv);
        }
        phi_vals = std::move(next_phi_vals);
      }
      return false;
    };

    llvm::SmallVector<llvm::APInt, 4> false_vals;
    llvm::SmallVector<llvm::APInt, 4> true_vals;
    llvm::DenseMap<llvm::Value*, llvm::APInt> ext_false;
    llvm::DenseMap<llvm::Value*, llvm::APInt> ext_true;
    bool all_ok = true;
    bool preds_agree_false = true;
    bool preds_agree_true = true;

    for (size_t pi = 0; pi < entry_preds.size(); ++pi) {
      llvm::SmallVector<llvm::APInt, 4> fv;
      if (!run_scenario(entry_preds[pi], false, fv, (pi == 0) ? &ext_false : nullptr)) {
        all_ok = false;
        break;
      }
      if (pi == 0) {
        false_vals = std::move(fv);
      } else if (fv != false_vals) {
        preds_agree_false = false;
      }
      if (bool_leaf) {
        llvm::SmallVector<llvm::APInt, 4> tv;
        if (!run_scenario(entry_preds[pi], true, tv, (pi == 0) ? &ext_true : nullptr)) {
          all_ok = false;
          break;
        }
        if (pi == 0) {
          true_vals = std::move(tv);
        } else if (tv != true_vals) {
          preds_agree_true = false;
        }
      }
    }
    if (!all_ok) continue;

    const bool uniform = (!bool_leaf && preds_agree_false) ||
                         (bool_leaf && preds_agree_false && preds_agree_true && false_vals == true_vals);
    if (!uniform && (!bool_leaf || !preds_agree_false || !preds_agree_true)) continue;

    llvm::Value* sel_cond = nullptr;
    llvm::Value* corr_root = nullptr;
    llvm::APInt corr_true_ap;
    if (!uniform) {
      llvm::DominatorTree& dt = ensure_dt();
      if (dominates_block(bool_leaf, &BB, dt) && llvm::isGuaranteedNotToBeUndef(bool_leaf, /*AC=*/nullptr, br, &dt)) {
        sel_cond = bool_leaf;
      } else {
        // When `bool_leaf` may be `undef`, correlate on a single varying external operand via
        // `icmp eq %root, C_true` so no `undef` bit is duplicated across distinct users.
        llvm::Value* varying_root = nullptr;
        unsigned varying_count = 0;
        for (llvm::Value* ev : direct_ext_ops) {
          auto itf = ext_false.find(ev);
          auto itt = ext_true.find(ev);
          if (itf == ext_false.end() || itt == ext_true.end()) {
            varying_count = 2;
            break;
          }
          if (itf->second != itt->second) {
            varying_root = ev;
            ++varying_count;
          }
        }
        if (varying_count == 1 && varying_root && dominates_block(varying_root, &BB, dt)) {
          corr_root = varying_root;
          corr_true_ap = ext_true.lookup(varying_root);
        } else {
          continue;
        }
      }
    }

    llvm::SmallVector<llvm::Instruction*, 16> dead_insns;
    for (llvm::Instruction& I : BB) {
      if (!I.isTerminator()) dead_insns.push_back(&I);
    }

    llvm::IRBuilder<> B(br);
    if (!uniform && !sel_cond) {
      llvm::Constant* c_true = materialize_const(corr_root->getType(), corr_true_ap, ptr_bits);
      // Freeze the correlation predicate so a potentially-`undef` `corr_root` (or `InstCombine`
      // folding `icmp eq (select %c, A, B), A` back to `%c`) picks one consistent bit across
      // all live-out `select`s while preserving exact correlation with concrete `%sel` values.
      sel_cond = B.CreateFreeze(B.CreateICmpEQ(corr_root, c_true, "ovloop.cond"), "ovloop.cond.fr");
    }

    for (size_t i = 0; i < live_outs.size(); ++i) {
      llvm::Instruction* lo = live_outs[i];
      llvm::Value* repl = nullptr;
      if (uniform || false_vals[i] == true_vals[i]) {
        repl = materialize_const(lo->getType(), false_vals[i], ptr_bits);
      } else {
        llvm::Constant* ct = materialize_const(lo->getType(), true_vals[i], ptr_bits);
        llvm::Constant* cf = materialize_const(lo->getType(), false_vals[i], ptr_bits);
        repl = B.CreateSelect(sel_cond, ct, cf, "ovloop.val");
      }
      lo->replaceUsesWithIf(repl, [&](llvm::Use& U) {
        auto* ui = llvm::dyn_cast<llvm::Instruction>(U.getUser());
        return !ui || ui->getParent() != &BB;
      });
    }

    B.CreateBr(exit_bb);
    br->eraseFromParent();
    for (auto it = dead_insns.rbegin(); it != dead_insns.rend(); ++it) {
      (*it)->replaceAllUsesWith(llvm::PoisonValue::get((*it)->getType()));
      (*it)->eraseFromParent();
    }
    if (DT) DT->recalculate(F);
    target_writes.reset();
    out_cfg_changed = true;
    ++folded;
  }

  return folded;
}

}  // namespace

uint32_t fold_const_overlay_loops(llvm::Module& mod, Arch arch, const OverlayMap& overlay, uint32_t max_iters,
                                  bool trust_const, bool* out_cfg_changed) {
  if (out_cfg_changed) *out_cfg_changed = false;
  if (!mod.getDataLayout().isLittleEndian() || max_iters == 0) return 0;
  uint32_t total = 0;
  bool any_cfg = false;
  for (llvm::Function& F : mod) {
    bool fn_cfg = false;
    total += fold_const_overlay_loops_in_func(F, arch, overlay, max_iters, trust_const, fn_cfg);
    any_cfg |= fn_cfg;
  }
  if (out_cfg_changed) *out_cfg_changed = any_cfg;
  return total;
}

}  // namespace karyo::passes
