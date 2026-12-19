#include <karyo/intrinsics.hpp>
#include <karyo/ir_diagnostics.hpp>
#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo::ir {

namespace {

constexpr size_t kMaxBfsNodes = 128;
constexpr size_t kMaxBlockersPerGroup = 16;
constexpr size_t kMaxStripSteps = 32;
constexpr size_t kMaxCycleCheckNodes = 64;
constexpr unsigned kMaxTableLeafCount = 4;
constexpr uint64_t kMaxTableLeafBits = 16;

std::string format_hex(uint64_t v) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "0x";
  os.write_hex(v);
  return out;
}

std::string format_ssa_name(const llvm::Value* v) {
  if (!v) return "";
  std::string out;
  llvm::raw_string_ostream os(out);
  v->printAsOperand(os, /*PrintType=*/false);
  return out;
}

const llvm::Value* strip_ptr_casts_and_freeze(const llvm::Value* v) {
  for (size_t i = 0; i < kMaxStripSteps && v; ++i) {
    if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(v)) {
      v = bc->getOperand(0);
    } else if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(v)) {
      v = asc->getOperand(0);
    } else if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(v)) {
      v = fi->getOperand(0);
    } else {
      break;
    }
  }
  return v;
}

std::string describe_overlay_region(const OverlayMap& overlay, VA va, size_t size, Arch arch) {
  VA target = mask_va(va, arch);
  MemoryMutability mut = MemoryMutability::Mutable;
  if (size > 1) {
    for (size_t i = 0; i < size; ++i) {
      const VA cur = mask_va(va + i, arch);
      MemoryMutability m = MemoryMutability::Mutable;
      if (overlay.read_byte(cur, &m) && m != MemoryMutability::Constant) {
        target = cur;
        mut = m;
        break;
      }
    }
  }
  if (!overlay.read_byte(target, &mut)) {
    return "unmapped";
  }
  std::string label;
  const auto& regions = overlay.regions();
  for (auto it = regions.rbegin(); it != regions.rend(); ++it) {
    if (it->data.empty()) continue;
    const VA s = it->va;
    const size_t len = it->data.size();
    const VA e_inc = (UINT64_MAX - s < len - 1) ? UINT64_MAX : (s + static_cast<VA>(len - 1));
    if (target >= s && target <= e_inc) {
      label = it->label;
      mut = it->mutability;
      break;
    }
  }
  const char* mut_str = mut == MemoryMutability::Constant   ? "constant"
                        : mut == MemoryMutability::Volatile ? "volatile"
                                                            : "mutable";
  if (label.empty()) {
    return std::string("<unnamed> (") + mut_str + ")";
  }
  return label + " (" + mut_str + ")";
}

std::string describe_write_inst(const llvm::Instruction* wi) {
  if (!wi) return "unknown_write";
  if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(wi)) {
    if (cb->isInlineAsm()) return "inline_asm";
    if (const llvm::Function* cf = cb->getCalledFunction()) {
      if (!cf->getName().empty()) return cf->getName().str();
    }
    return "indirect_call";
  }
  if (llvm::isa<llvm::StoreInst>(wi)) return "dynamic_store";
  if (llvm::isa<llvm::AtomicRMWInst>(wi)) return "atomicrmw";
  if (llvm::isa<llvm::AtomicCmpXchgInst>(wi)) return "cmpxchg";
  return std::string(wi->getOpcodeName());
}

std::vector<std::string> collect_unknown_write_blockers(const TargetWriteSummary& writes, const llvm::LoadInst* li,
                                                        bool for_const_overlay) {
  std::vector<std::string> out;
  std::set<std::string> seen;
  std::unordered_map<const llvm::BasicBlock*, bool> bb_precedes;
  const llvm::BasicBlock* load_bb = li->getParent();
  const auto& list = for_const_overlay ? writes.const_overlay_unknown_writes : writes.unknown_writes;
  for (const llvm::Instruction* wi : list) {
    if (!wi) continue;
    const llvm::BasicBlock* w_bb = wi->getParent();
    bool precedes = false;
    if (w_bb == load_bb) {
      precedes = wi->comesBefore(li);
    } else if (w_bb) {
      auto [it, inserted] = bb_precedes.emplace(w_bb, false);
      if (inserted) {
        it->second = writes.write_may_precede(wi, li);
      }
      precedes = it->second;
    }
    if (!precedes) continue;
    std::string desc = describe_write_inst(wi);
    if (seen.insert(desc).second) {
      out.push_back(std::move(desc));
      if (out.size() >= kMaxBlockersPerGroup) break;
    }
  }
  return out;
}

bool is_pure_llvm_intrinsic(const llvm::CallBase* cb) {
  const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
  if (!ii || !ii->doesNotAccessMemory()) return false;
  const llvm::Function* cf = ii->getCalledFunction();
  if (!cf) return false;
  return intrinsics::classify(cf->getName()) == intrinsics::Kind::None;
}

bool phi_is_cyclic(const llvm::PHINode* target) {
  if (!target) return false;
  llvm::DenseSet<const llvm::Value*> visited;
  llvm::SmallVector<const llvm::Value*, 32> work;
  for (const llvm::Value* inc : target->incoming_values()) {
    if (inc == target) return true;
    if (llvm::isa<llvm::Instruction>(inc) || llvm::isa<llvm::Operator>(inc)) {
      work.push_back(inc);
    }
  }
  size_t steps = 0;
  while (!work.empty() && steps < kMaxCycleCheckNodes) {
    const llvm::Value* cur = work.pop_back_val();
    if (!cur || !visited.insert(cur).second) continue;
    ++steps;
    if (llvm::isa<llvm::LoadInst>(cur) || llvm::isa<llvm::Argument>(cur) || llvm::isa<llvm::Constant>(cur)) {
      continue;
    }
    if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(cur)) {
      if (!is_pure_llvm_intrinsic(cb)) continue;
      for (const llvm::Value* arg : cb->args()) {
        if (arg == target) return true;
        work.push_back(arg);
      }
      continue;
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
      for (const llvm::Value* op : inst->operands()) {
        if (op == target) return true;
        if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
          work.push_back(op);
        }
      }
    } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      for (const llvm::Value* op : ce->operands()) {
        if (op == target) return true;
        work.push_back(op);
      }
    }
  }
  return false;
}

unsigned value_bitwidth(const llvm::Value* v, const llvm::DataLayout& dl) {
  if (!v) return 0;
  llvm::Type* ty = v->getType();
  if (ty->isIntegerTy()) return ty->getIntegerBitWidth();
  if (ty->isPointerTy()) return dl.getPointerSizeInBits(ty->getPointerAddressSpace());
  const llvm::TypeSize ts = dl.getTypeSizeInBits(ty);
  if (ts.isScalable()) return 64;
  return static_cast<unsigned>(ts.getFixedValue());
}

uint64_t full_mask_for_value(const llvm::Value* v, const llvm::DataLayout& dl) {
  const unsigned bw = value_bitwidth(v, dl);
  return low_mask_u64(bw > 64 ? 64 : bw);
}

unsigned effective_leaf_bits(const llvm::Value* leaf, uint64_t demanded_mask, const llvm::DataLayout& dl, Arch arch) {
  const unsigned raw_bw = value_bitwidth(leaf, dl);
  if (raw_bw == 0) return 0;
  if (raw_bw > 64) return raw_bw;
  unsigned mask_bits = static_cast<unsigned>(std::popcount(demanded_mask & low_mask_u64(raw_bw)));
  if (leaf->getType()->isIntegerTy()) {
    uint64_t lo = 0;
    uint64_t hi = 0;
    if (try_compute_unsigned_bounds(const_cast<llvm::Value*>(leaf), dl, lo, hi, 8)) {
      if (lo == hi) return 0;
      const uint64_t span = hi - lo;
      const unsigned range_bits = static_cast<unsigned>(std::bit_width(span));
      return std::min(mask_bits, range_bits);
    }
    const llvm::ConstantRange cr = compute_value_range64(const_cast<llvm::Value*>(leaf), dl, arch, 4);
    if (!cr.isEmptySet() && !cr.isFullSet() && !cr.isWrappedSet()) {
      const uint64_t lo64 = cr.getUnsignedMin().getZExtValue();
      const uint64_t hi64 = cr.getUnsignedMax().getZExtValue();
      if (lo64 == hi64) return 0;
      const unsigned range_bits = static_cast<unsigned>(std::bit_width(hi64 - lo64));
      return std::min(mask_bits, range_bits);
    }
  }
  return mask_bits;
}

bool is_direct_arg_deref(const llvm::Value* ptr_op, const llvm::DataLayout& dl, std::string& out_arg_name) {
  llvm::DenseSet<const llvm::Value*> visited;
  llvm::SmallVector<const llvm::Value*, 16> work;
  work.push_back(ptr_op);
  size_t steps = 0;
  while (!work.empty() && steps < kMaxStripSteps) {
    const llvm::Value* cur = work.pop_back_val();
    if (!cur || !visited.insert(cur).second) continue;
    ++steps;
    if (const auto* arg = llvm::dyn_cast<llvm::Argument>(cur)) {
      out_arg_name = arg->getName().empty() ? ("arg" + std::to_string(arg->getArgNo())) : arg->getName().str();
      return true;
    }
    if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      work.push_back(gep->getPointerOperand());
      continue;
    }
    if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      work.push_back(bc->getOperand(0));
      continue;
    }
    if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
      work.push_back(asc->getOperand(0));
      continue;
    }
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      work.push_back(fi->getOperand(0));
      continue;
    }
    if (const llvm::Value* iv = unwrap_inttoptr_operand(cur)) {
      work.push_back(iv);
      continue;
    }
    if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
      work.push_back(pti->getPointerOperand());
      continue;
    }
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      const unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::Add) {
        work.push_back(bo->getOperand(0));
        work.push_back(bo->getOperand(1));
      } else if (opc == llvm::Instruction::Sub) {
        work.push_back(bo->getOperand(0));
      } else if (opc == llvm::Instruction::Or) {
        const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
        if ((pdo && pdo->isDisjoint()) || llvm::haveNoCommonBitsSet(bo->getOperand(0), bo->getOperand(1), dl)) {
          work.push_back(bo->getOperand(0));
          work.push_back(bo->getOperand(1));
        }
      }
      continue;
    }
  }
  return false;
}

struct DynamicConeInfo {
  std::optional<VA> table_base_va;
  std::vector<unsigned> leaf_bitwidths;
  uint64_t total_leaf_bits = 0;
  size_t nodes_visited = 0;
};

DynamicConeInfo analyze_dynamic_pointer_cone(const llvm::Value* ptr_op, const llvm::DataLayout& dl, Arch arch,
                                             const OverlayMap* overlay) {
  DynamicConeInfo info;

  int64_t extra_const = 0;
  llvm::Value* unwrapped = unwrap_target_int_offset(const_cast<llvm::Value*>(ptr_op), dl, extra_const);
  const llvm::Value* root = unwrapped ? unwrapped : ptr_op;

  llvm::DenseMap<const llvm::Value*, uint64_t> seen_mask;
  llvm::DenseSet<const llvm::Value*> seen_wide;
  llvm::DenseMap<const llvm::Value*, uint64_t> leaf_demanded;
  llvm::DenseSet<const llvm::Value*> wide_leaves;
  std::vector<const llvm::Value*> leaf_order;
  llvm::DenseSet<const llvm::Value*> leaf_recorded;

  struct WorkItem {
    const llvm::Value* v = nullptr;
    uint64_t mask = 0;
  };
  llvm::SmallVector<WorkItem, 32> queue;
  size_t q_head = 0;

  auto record_table_base_if_mapped = [&](uint64_t raw_va) {
    if (!overlay || info.table_base_va.has_value()) return;
    if (extra_const != 0) {
      const VA shifted = mask_va(raw_va + static_cast<uint64_t>(extra_const), arch);
      if (overlay->is_mapped(shifted, 1)) {
        info.table_base_va = shifted;
        return;
      }
    }
    const VA cand = mask_va(raw_va, arch);
    if (overlay->is_mapped(cand, 1)) {
      info.table_base_va = cand;
    }
  };

  auto record_leaf = [&](const llvm::Value* leaf, uint64_t mask) {
    if (!leaf) return;
    const unsigned bw = value_bitwidth(leaf, dl);
    if (bw > 64) {
      wide_leaves.insert(leaf);
    } else {
      leaf_demanded[leaf] |= (mask & low_mask_u64(bw));
    }
    if (leaf_recorded.insert(leaf).second) {
      leaf_order.push_back(leaf);
    }
  };

  auto enqueue = [&](const llvm::Value* v, uint64_t mask) {
    if (!v) return;
    if (llvm::isa<llvm::ConstantInt>(v) || llvm::isa<llvm::ConstantPointerNull>(v) || llvm::isa<llvm::UndefValue>(v) ||
        llvm::isa<llvm::PoisonValue>(v)) {
      return;
    }
    if (v->getType()->isPointerTy() && extract_const_target_va(v, dl, arch).has_value()) {
      record_table_base_if_mapped(*extract_const_target_va(v, dl, arch));
      return;
    }
    const unsigned bw = value_bitwidth(v, dl);
    if (bw > 64) {
      if (seen_wide.insert(v).second) {
        queue.push_back({v, ~uint64_t{0}});
      }
      return;
    }
    const uint64_t clamped = mask & low_mask_u64(bw);
    if (clamped == 0) return;
    auto it = seen_mask.find(v);
    if (it != seen_mask.end()) {
      const uint64_t merged = it->second | clamped;
      if (merged == it->second) return;
      it->second = merged;
      queue.push_back({v, merged});
      return;
    }
    seen_mask.insert({v, clamped});
    queue.push_back({v, clamped});
  };

  // Seed BFS; also scan GEPs if unwrap_target_int_offset returned an integer root.
  enqueue(root, full_mask_for_value(root, dl));
  if (root != ptr_op) {
    const llvm::Value* cur = ptr_op;
    for (size_t i = 0; i < kMaxStripSteps && cur; ++i) {
      if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        if (auto base = extract_const_target_va(gep->getPointerOperand(), dl, arch)) {
          record_table_base_if_mapped(*base);
        }
        cur = gep->getPointerOperand();
      } else {
        break;
      }
    }
  }

  while (q_head < queue.size() && info.nodes_visited < kMaxBfsNodes) {
    const WorkItem item = queue[q_head++];
    const llvm::Value* cur = item.v;
    const uint64_t cur_mask = item.mask;
    ++info.nodes_visited;

    if (llvm::isa<llvm::Argument>(cur)) {
      record_leaf(cur, cur_mask);
      continue;
    }
    if (llvm::isa<llvm::LoadInst>(cur)) {
      record_leaf(cur, cur_mask);
      continue;
    }
    if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(cur)) {
      if (is_pure_llvm_intrinsic(cb)) {
        for (const llvm::Value* arg : cb->args()) {
          enqueue(arg, full_mask_for_value(arg, dl));
        }
      } else {
        record_leaf(cur, cur_mask);
      }
      continue;
    }
    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (phi_is_cyclic(phi)) {
        record_leaf(cur, cur_mask);
        continue;
      }
      for (const llvm::Value* inc : phi->incoming_values()) {
        enqueue(inc, cur_mask);
      }
      continue;
    }
    if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
      enqueue(sel->getCondition(), 1);
      enqueue(sel->getTrueValue(), cur_mask);
      enqueue(sel->getFalseValue(), cur_mask);
      continue;
    }
    if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      if (auto base = extract_const_target_va(gep->getPointerOperand(), dl, arch)) {
        record_table_base_if_mapped(*base);
      } else {
        enqueue(gep->getPointerOperand(), full_mask_for_value(gep->getPointerOperand(), dl));
      }
      for (const llvm::Use& idx_u : gep->indices()) {
        const llvm::Value* idx = idx_u.get();
        if (!llvm::isa<llvm::ConstantInt>(idx)) {
          enqueue(idx, full_mask_for_value(idx, dl));
        }
      }
      continue;
    }
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      const unsigned opc = bo->getOpcode();
      const unsigned bw = value_bitwidth(bo, dl);
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0);
      const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1);

      const bool is_add = (opc == llvm::Instruction::Add);
      bool is_disjoint_or = false;
      if (opc == llvm::Instruction::Or) {
        const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
        is_disjoint_or = (pdo && pdo->isDisjoint()) || llvm::haveNoCommonBitsSet(op0, op1, dl);
      }
      if (is_add || is_disjoint_or) {
        if (c0 && c0->getValue().getActiveBits() <= 64) {
          record_table_base_if_mapped(c0->getZExtValue());
        }
        if (c1 && c1->getValue().getActiveBits() <= 64) {
          record_table_base_if_mapped(c1->getZExtValue());
        }
      }

      if (bw <= 64) {
        if (opc == llvm::Instruction::And) {
          uint64_t next0 = cur_mask;
          uint64_t next1 = cur_mask;
          if (c1 && c1->getValue().getActiveBits() <= 64) {
            next0 &= c1->getZExtValue();
          }
          if (c0 && c0->getValue().getActiveBits() <= 64) {
            next1 &= c0->getZExtValue();
          }
          enqueue(op0, next0);
          enqueue(op1, next1);
        } else if (opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor) {
          enqueue(op0, cur_mask);
          enqueue(op1, cur_mask);
        } else if (opc == llvm::Instruction::Shl && c1 && c1->getValue().getActiveBits() <= 64) {
          const uint64_t sh = c1->getZExtValue();
          if (sh < bw) {
            enqueue(op0, cur_mask >> sh);
          }
        } else if (opc == llvm::Instruction::LShr && c1 && c1->getValue().getActiveBits() <= 64) {
          const uint64_t sh = c1->getZExtValue();
          if (sh < bw) {
            enqueue(op0, (cur_mask << sh) & low_mask_u64(bw));
          }
        } else if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Mul) {
          const unsigned hi_bits = static_cast<unsigned>(std::bit_width(cur_mask));
          const uint64_t carry_mask = low_mask_u64(hi_bits);
          enqueue(op0, carry_mask);
          enqueue(op1, carry_mask);
        } else {
          const uint64_t fm = low_mask_u64(bw);
          enqueue(op0, fm);
          enqueue(op1, fm);
        }
      } else {
        enqueue(op0, ~uint64_t{0});
        enqueue(op1, ~uint64_t{0});
      }
      continue;
    }
    if (const auto* zext = llvm::dyn_cast<llvm::ZExtInst>(cur)) {
      enqueue(zext->getOperand(0), cur_mask & full_mask_for_value(zext->getOperand(0), dl));
      continue;
    }
    if (const auto* tr = llvm::dyn_cast<llvm::TruncInst>(cur)) {
      enqueue(tr->getOperand(0), cur_mask);
      continue;
    }
    if (const auto* sext = llvm::dyn_cast<llvm::SExtInst>(cur)) {
      const unsigned src_bw = value_bitwidth(sext->getOperand(0), dl);
      uint64_t next = cur_mask;
      if (src_bw > 0 && src_bw <= 64) {
        const uint64_t src_mask = low_mask_u64(src_bw);
        if ((cur_mask & ~src_mask) != 0) {
          next = (cur_mask & src_mask) | (uint64_t{1} << (src_bw - 1));
        } else {
          next = cur_mask & src_mask;
        }
      }
      enqueue(sext->getOperand(0), next);
      continue;
    }
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      enqueue(fi->getOperand(0), cur_mask);
      continue;
    }
    if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      enqueue(bc->getOperand(0), cur_mask);
      continue;
    }
    if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
      enqueue(asc->getOperand(0), cur_mask);
      continue;
    }
    if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
      enqueue(pti->getPointerOperand(), cur_mask);
      continue;
    }
    if (const llvm::Value* iv = unwrap_inttoptr_operand(cur)) {
      enqueue(iv, cur_mask);
      continue;
    }
    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      if (ce->getOpcode() == llvm::Instruction::Add || ce->getOpcode() == llvm::Instruction::Or) {
        const bool is_add_ce = ce->getOpcode() == llvm::Instruction::Add;
        const bool disjoint_ce = !is_add_ce && llvm::haveNoCommonBitsSet(ce->getOperand(0), ce->getOperand(1), dl);
        if (is_add_ce || disjoint_ce) {
          for (unsigned i = 0; i < ce->getNumOperands(); ++i) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(i));
                ci && ci->getValue().getActiveBits() <= 64) {
              record_table_base_if_mapped(ci->getZExtValue());
            }
          }
        }
      }
      for (const llvm::Value* op : ce->operands()) {
        enqueue(op, full_mask_for_value(op, dl));
      }
      continue;
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
      for (const llvm::Value* op : inst->operands()) {
        enqueue(op, full_mask_for_value(op, dl));
      }
      continue;
    }
  }

  for (const llvm::Value* leaf : leaf_order) {
    unsigned bits = 0;
    if (wide_leaves.contains(leaf)) {
      bits = value_bitwidth(leaf, dl);
    } else {
      bits = effective_leaf_bits(leaf, leaf_demanded.lookup(leaf), dl, arch);
    }
    if (bits > 0) {
      info.leaf_bitwidths.push_back(bits);
      info.total_leaf_bits += bits;
    }
  }
  return info;
}

std::string format_leaf_shape(const std::vector<unsigned>& raw_widths) {
  std::vector<unsigned> widths = raw_widths;
  std::sort(widths.begin(), widths.end(), std::greater<unsigned>());
  std::string out = std::to_string(widths.size());
  out += (widths.size() == 1) ? " input (" : " inputs (";
  const size_t show = std::min<size_t>(widths.size(), 8);
  for (size_t i = 0; i < show; ++i) {
    if (i > 0) out += '+';
    out += std::to_string(widths[i]);
  }
  if (widths.size() > show) {
    out += "+...";
  }
  out += " bits)";
  return out;
}

}  // namespace

ResidualLoadReport diagnose_residual_loads(const llvm::Module& mod, Arch arch, const OverlayMap* overlay,
                                           size_t max_examples) {
  ResidualLoadReport report;
  const llvm::DataLayout& dl = mod.getDataLayout();

  struct GroupBuilder {
    ResidualLoadGroup group;
    std::set<std::string> blocker_set;
  };
  std::map<std::string, GroupBuilder> buckets;

  auto record = [&](const std::string& reason, const std::string& suggestion, const std::vector<std::string>& blockers,
                    const ResidualLoadExample& ex) {
    auto& gb = buckets[reason];
    if (gb.group.reason.empty()) {
      gb.group.reason = reason;
      gb.group.suggestion = suggestion;
    }
    ++gb.group.count;
    for (const auto& b : blockers) {
      if (!b.empty()) gb.blocker_set.insert(b);
    }
    if (gb.group.examples.size() < max_examples) {
      gb.group.examples.push_back(ex);
    }
  };

  for (const llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;

    std::vector<const llvm::LoadInst*> target_loads;
    for (const llvm::BasicBlock& BB : F) {
      for (const llvm::Instruction& I : BB) {
        if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == kTargetAS) {
            target_loads.push_back(li);
          }
        }
      }
    }
    if (target_loads.empty()) continue;

    TargetWriteSummary writes = TargetWriteSummary::collect(F, arch);

    for (const llvm::LoadInst* li : target_loads) {
      ++report.total_target_loads;

      ResidualLoadExample ex;
      if (li->getType()->isIntegerTy()) {
        ex.load_bits = li->getType()->getIntegerBitWidth();
      } else {
        const llvm::TypeSize ts = dl.getTypeSizeInBits(li->getType());
        ex.load_bits = ts.isScalable() ? 0 : static_cast<uint32_t>(ts.getFixedValue());
      }
      const uint64_t load_bytes = (ex.load_bits == 0) ? 0 : (static_cast<uint64_t>(ex.load_bits) + 7) / 8;
      const llvm::BasicBlock* parent_bb = li->getParent();
      ex.block_name = parent_bb ? parent_bb->getName().str() : std::string{};
      ex.ssa_name = format_ssa_name(li);
      const std::optional<VA> bb_va = parent_bb ? block_entry_va(*parent_bb) : std::nullopt;
      ex.insn_va = mask_va(instruction_va(*li).value_or(bb_va.value_or(0)), arch);

      // 1. Volatile or atomic load.
      if (li->isVolatile() || li->isAtomic()) {
        ex.detail = (li->isVolatile() && li->isAtomic()) ? "volatile atomic load"
                    : li->isVolatile()                   ? "volatile load"
                                                         : "atomic load";
        record("volatile_or_atomic", "Volatile or atomic loads are preserved for soundness.", {}, ex);
        continue;
      }

      // 2. Pointer operand strips to a PHINode of pointer type (e.g. GVN PRE hoisted load).
      const llvm::Value* ptr_op = li->getPointerOperand();
      const llvm::Value* stripped = strip_ptr_casts_and_freeze(ptr_op);
      if (const auto* phi = llvm::dyn_cast_or_null<llvm::PHINode>(stripped); phi && phi->getType()->isPointerTy()) {
        ex.detail = "pointer operand strips to PHI node with " + std::to_string(phi->getNumIncomingValues()) +
                    " incoming values";
        record("phi_ptr", "Run FoldLuts before GVN (fold_luts_before_gvn=True) or split the PHI pointer.", {}, ex);
        continue;
      }

      // 3. Constant address.
      if (auto const_va = extract_const_target_va(ptr_op, dl, arch)) {
        const VA va = *const_va;
        ex.const_va = va;
        if (!overlay) {
          ex.detail = "constant VA " + format_hex(va) + " (no overlay provided)";
          record("unmapped_const_va", "Pass an OverlayMap to inspect constant region backing and mutability.", {}, ex);
          continue;
        }
        const size_t check_bytes = (load_bytes == 0) ? 1 : static_cast<size_t>(load_bytes);
        if (!overlay->is_mapped(va, check_bytes)) {
          ex.detail = "constant VA " + format_hex(va) + " (" + std::to_string(load_bytes) + "B) is unmapped in overlay";
          record("unmapped_const_va", "Map the backing region in OverlayMap if this address holds valid data.", {}, ex);
          continue;
        }
        if (load_bytes > 0 && overlay->is_constant(va, static_cast<size_t>(load_bytes))) {
          if (writes.may_alias_const_overlay(li, va, load_bytes)) {
            std::vector<std::string> cw_blockers;
            for (const auto& cw : writes.const_writes) {
              if (writes.ranges_overlap(va, load_bytes, cw.va, cw.bytes) && writes.write_may_precede(cw.inst, li)) {
                cw_blockers.push_back(format_hex(cw.va) + " (" + std::to_string(cw.bytes) + "B)");
              }
            }
            if (!cw_blockers.empty()) {
              ex.detail = "constant overlay VA " + format_hex(va) + " overlaps preceding constant-address store";
              record("aliased_by_const_write",
                     "A preceding constant-address store overlaps this load; verify write ordering or mark the region "
                     "Mutable.",
                     cw_blockers, ex);
            } else {
              std::vector<std::string> uw_blockers =
                  collect_unknown_write_blockers(writes, li, /*for_const_overlay=*/true);
              ex.detail = "constant overlay VA " + format_hex(va) + " blocked by preceding unknown write";
              record("aliased_by_unknown_write",
                     "Mark read-only helpers with " + intrinsics::kAttrPreservesConstOverlay.str() +
                         " or resolve preceding dynamic stores.",
                     uw_blockers, ex);
            }
          } else {
            ex.detail = "constant overlay VA " + format_hex(va) + " (" + std::to_string(load_bytes) + "B) not folded";
            record("synth_or_table_unfolded", "Run fold_overlay / fold_luts to fold this constant overlay load.", {},
                   ex);
          }
          continue;
        }
        const std::string region_desc = describe_overlay_region(*overlay, va, check_bytes, arch);
        ex.detail = "constant VA " + format_hex(va) + " maps to non-constant region " + region_desc;
        record("non_const_overlay", "Use overlay.mark_const(va, size) if immutable, or model it with MemoryArena.",
               {region_desc}, ex);
        continue;
      }

      // 4. Dynamic address.
      const DynamicConeInfo cone = analyze_dynamic_pointer_cone(ptr_op, dl, arch, overlay);
      if (cone.table_base_va.has_value() && overlay) {
        const VA base_va = *cone.table_base_va;
        if (overlay->is_mapped(base_va, 1) && !overlay->is_constant(base_va, 1)) {
          const std::string region_desc = describe_overlay_region(*overlay, base_va, 1, arch);
          ex.detail = "dynamic lookup from non-constant base " + format_hex(base_va) + " in " + region_desc;
          record("non_const_overlay", "Use overlay.mark_const(va, size) if immutable, or model it with MemoryArena.",
                 {region_desc}, ex);
          continue;
        }
        if (writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) {
          std::vector<std::string> uw_blockers = collect_unknown_write_blockers(writes, li, /*for_const_overlay=*/true);
          ex.detail = "table lookup from " + format_hex(base_va) + " blocked by preceding unknown write";
          record("aliased_by_unknown_write",
                 "Mark read-only helpers with " + intrinsics::kAttrPreservesConstOverlay.str() +
                     " or resolve preceding dynamic stores.",
                 uw_blockers, ex);
          continue;
        }
        if (cone.total_leaf_bits > kMaxTableLeafBits || cone.leaf_bitwidths.size() > kMaxTableLeafCount) {
          const std::string shape = format_leaf_shape(cone.leaf_bitwidths);
          ex.detail = "table lookup from " + format_hex(base_va) + " has wide index cone: " + shape;
          record("cone_too_wide",
                 "Narrow or constant-propagate the index expression before running fold_luts / fold_table_load.",
                 {shape}, ex);
          continue;
        }
        ex.detail = "constant table lookup from " + format_hex(base_va) + " with bounded cone (" +
                    format_leaf_shape(cone.leaf_bitwidths) + ")";
        record("synth_or_table_unfolded", "Run fold_luts or custom fold_table_load to synthesize this table lookup.",
               {}, ex);
        continue;
      }

      std::string arg_name;
      if (is_direct_arg_deref(ptr_op, dl, arg_name)) {
        ex.detail = "derives directly from argument " + arg_name;
        record("arg_or_global_deref", "Genuine program pointer/buffer dereference; expected to remain in IR.", {}, ex);
        continue;
      }

      if (writes.has_preceding_unknown_write(li, /*for_const_overlay=*/false)) {
        std::vector<std::string> uw_blockers = collect_unknown_write_blockers(writes, li, /*for_const_overlay=*/false);
        ex.detail = "dynamic base load preceded by unknown memory write";
        record("aliased_by_unknown_write",
               "Resolve preceding dynamic stores or calls so the pointer base can be analyzed.", uw_blockers, ex);
        continue;
      }

      ex.detail = "dynamic pointer with no mapped constant base or direct argument origin";
      record("dynamic_base_unknown", "Inspect the pointer def-use chain for unresolved indirect bases or loaded ptrs.",
             {}, ex);
    }
  }

  report.groups.reserve(buckets.size());
  for (auto& [_, gb] : buckets) {
    size_t count = 0;
    for (const auto& b : gb.blocker_set) {
      gb.group.blockers.push_back(b);
      if (++count >= kMaxBlockersPerGroup) break;
    }
    report.groups.push_back(std::move(gb.group));
  }

  std::sort(report.groups.begin(), report.groups.end(), [](const ResidualLoadGroup& a, const ResidualLoadGroup& b) {
    if (a.count != b.count) return a.count > b.count;
    return a.reason < b.reason;
  });

  return report;
}

}  // namespace karyo::ir
