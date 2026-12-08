#include "z3_internal.hpp"
#include "../passes/pass_utils.hpp"

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>
#include <karyo/z3_ir_eval.hpp>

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
#include <z3++.h>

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

namespace karyo::z3_detail {

const llvm::Function* find_primary_entry_func(const llvm::Module& mod) {
  std::vector<const llvm::Function*> defs;
  for (const auto& F : mod) {
    if (!F.isDeclaration()) defs.push_back(&F);
  }
  if (defs.empty()) return nullptr;
  if (defs.size() == 1) return defs[0];

  std::vector<const llvm::Function*> ext_defs;
  for (const auto* F : defs) {
    if (!F->hasLocalLinkage()) ext_defs.push_back(F);
  }
  if (ext_defs.size() == 1) return ext_defs[0];

  const auto& candidates = ext_defs.empty() ? defs : ext_defs;

  std::vector<const llvm::Function*> sub_matches;
  for (const auto* F : candidates) {
    if (F->getName().starts_with("sub_")) {  // KARYO-ALLOW: Karyo entry symbol naming convention
      sub_matches.push_back(F);
    }
  }
  if (sub_matches.size() == 1) return sub_matches[0];

  std::unordered_set<const llvm::Function*> called;
  for (const auto* F : defs) {
    for (const auto& BB : *F) {
      for (const auto& I : BB) {
        if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
          if (const auto* callee = cb->getCalledFunction()) {
            if (callee != F && !callee->isDeclaration()) {
              called.insert(callee);
            }
          }
        }
      }
    }
  }
  std::vector<const llvm::Function*> roots;
  for (const auto* F : candidates) {
    if (!called.contains(F)) roots.push_back(F);
  }
  if (roots.size() == 1) return roots[0];

  return nullptr;
}

const llvm::Function* find_main_func(const llvm::Module& mod) {
  return find_primary_entry_func(mod);
}

llvm::Function* find_main_func_mut(llvm::Module& mod) {
  return const_cast<llvm::Function*>(find_primary_entry_func(mod));
}

std::pair<const llvm::Function*, const llvm::Function*> select_entry_pair(const llvm::Module& mod_a,
                                                                          const llvm::Module& mod_b,
                                                                          std::string* err_reason) {
  auto collect_defs = [](const llvm::Module& mod) {
    std::vector<const llvm::Function*> defs;
    for (const auto& F : mod) {
      if (!F.isDeclaration()) defs.push_back(&F);
    }
    return defs;
  };
  auto find_by_name = [](const llvm::Module& mod, llvm::StringRef name) -> const llvm::Function* {
    if (name.empty()) return nullptr;
    if (const auto* F = mod.getFunction(name)) {
      if (!F->isDeclaration()) return F;
    }
    return nullptr;
  };

  auto defs_a = collect_defs(mod_a);
  auto defs_b = collect_defs(mod_b);
  if (defs_a.empty() || defs_b.empty()) {
    if (err_reason) *err_reason = "Missing function definition in module";
    return {nullptr, nullptr};
  }
  if (defs_a.size() == 1 && defs_b.size() == 1) {
    return {defs_a[0], defs_b[0]};
  }

  if (const auto* fa = find_primary_entry_func(mod_a)) {
    if (const auto* fb = find_by_name(mod_b, fa->getName())) {
      return {fa, fb};
    }
    if (const auto* fb = find_primary_entry_func(mod_b)) {
      return {fa, fb};
    }
    if (err_reason) *err_reason = "Ambiguous entry function in target module";
    return {nullptr, nullptr};
  }

  if (const auto* fb = find_primary_entry_func(mod_b)) {
    if (const auto* fa = find_by_name(mod_a, fb->getName())) {
      return {fa, fb};
    }
  }

  if (err_reason) *err_reason = "Ambiguous entry function in module";
  return {nullptr, nullptr};
}

bool is_raw_state_func(const llvm::Function& F, Arch arch) {
  if (F.arg_size() != 1) return false;
  const llvm::Argument* arg0 = F.getArg(0);
  if (!arg0->getType()->isPointerTy()) return false;
  if (arg0->getType()->getPointerAddressSpace() != 0) return false;
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  if (!F.getReturnType()->isIntegerTy(ptr_bits) && !F.getReturnType()->isVoidTy()) return false;
  if (F.hasFnAttribute(intrinsics::kAttrRawStateAbi)) return true;
  llvm::StringRef aname = arg0->getName();
  return aname == "state" || aname == "regs";
}

bool llvm_types_compatible(const llvm::Type* ta, const llvm::Type* tb) {
  if (!ta || !tb) return false;
  if (ta->getTypeID() != tb->getTypeID()) return false;
  if (ta->isVoidTy()) return true;
  if (ta->isIntegerTy()) return ta->getIntegerBitWidth() == tb->getIntegerBitWidth();
  if (ta->isPointerTy()) return ta->getPointerAddressSpace() == tb->getPointerAddressSpace();
  if (ta->isFloatingPointTy()) return ta->getPrimitiveSizeInBits() == tb->getPrimitiveSizeInBits();
  if (auto* va = llvm::dyn_cast<llvm::FixedVectorType>(ta)) {
    auto* vb = llvm::dyn_cast<llvm::FixedVectorType>(tb);
    return vb && va->getNumElements() == vb->getNumElements() &&
           llvm_types_compatible(va->getElementType(), vb->getElementType());
  }
  return false;
}

std::vector<std::string> state_reg_names(Arch arch) {
  auto ordered = state_gpr_order(arch);
  std::vector<std::string> names;
  names.reserve(ordered.size());
  for (const char* r : ordered) {
    std::string lower(r);
    for (char& c : lower) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    names.push_back(std::move(lower));
  }
  return names;
}

ConcreteRunResult eval_concrete_function(const llvm::Function& F, Arch arch,
                                         const std::map<std::string, uint64_t>& inputs, const OverlayMap* overlay,
                                         const std::vector<std::string>* arg_keys, uint32_t max_steps,
                                         uint64_t ret_addr_va) {
  ConcreteRunResult res;
  const llvm::DataLayout& dl = F.getParent()->getDataLayout();
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  const uint32_t ptr_bytes = arch_ptr_size(arch);

  std::unordered_map<const llvm::Value*, llvm::APInt> env;
  // Local byte-addressable memory for allocas and raw_state_abi `ptr %state`
  constexpr uint64_t kStateBase = kSymStateBase;
  constexpr uint64_t kAllocaBaseStart = kSymAllocaBase;
  uint64_t next_alloca_addr = kAllocaBaseStart;
  std::unordered_map<uint64_t, uint8_t> local_mem;
  std::unordered_map<uint64_t, uint8_t> target_writes;

  auto write_le = [&](std::unordered_map<uint64_t, uint8_t>& mem, uint64_t addr, const llvm::APInt& val) {
    unsigned bw = val.getBitWidth();
    unsigned bytes = bit_width_to_byte_size(bw);
    llvm::APInt padded = (bytes * 8 > bw) ? val.zext(bytes * 8) : val;
    for (unsigned i = 0; i < bytes; ++i) {
      uint8_t b = static_cast<uint8_t>(padded.extractBitsAsZExtValue(8, i * 8));
      mem[addr + i] = b;
    }
  };

  auto read_le = [&](const std::unordered_map<uint64_t, uint8_t>& mem, uint64_t addr,
                     unsigned bits) -> std::optional<llvm::APInt> {
    unsigned bytes = bit_width_to_byte_size(bits);
    llvm::APInt out(bytes * 8, 0);
    for (unsigned i = 0; i < bytes; ++i) {
      auto it = mem.find(addr + i);
      if (it == mem.end()) return std::nullopt;
      out.insertBits(llvm::APInt(8, it->second), i * 8);
    }
    return out.trunc(bits);
  };

  const bool raw_abi = is_raw_state_func(F, arch);
  auto rnames = state_reg_names(arch);
  if (raw_abi) {
    env[F.getArg(0)] = llvm::APInt(ptr_bits, kStateBase);
    for (size_t i = 0; i < rnames.size(); ++i) {
      uint64_t v = inputs.contains(rnames[i]) ? inputs.at(rnames[i]) : 0;
      write_le(local_mem, kStateBase + i * ptr_bytes, llvm::APInt(ptr_bits, v));
    }
  } else {
    std::unordered_set<std::string> used_arg_keys;
    for (unsigned i = 0; i < F.arg_size(); ++i) {
      const auto* arg = F.getArg(i);
      if (!arg->getType()->isIntOrPtrTy()) return res;
      if (arg->getType()->isPointerTy() && arg->getType()->getPointerAddressSpace() == 0) return res;
      unsigned bw = arg->getType()->isIntegerTy() ? arg->getType()->getIntegerBitWidth() : ptr_bits;
      std::string key = resolve_unique_arg_key(arg, i, arg_keys, used_arg_keys);
      uint64_t v = inputs.contains(key) ? inputs.at(key) : 0;
      env[arg] = llvm::APInt(bw, v);
    }
  }

  std::function<std::optional<llvm::APInt>(const llvm::Value*)> get_v =
      [&](const llvm::Value* v) -> std::optional<llvm::APInt> {
    if (auto it = env.find(v); it != env.end()) return it->second;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return ci->getValue();
    if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v)) {
      return std::nullopt;
    }
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      if ((ce->getOpcode() == llvm::Instruction::IntToPtr || ce->getOpcode() == llvm::Instruction::PtrToInt) &&
          !ce->getType()->isVectorTy()) {
        return get_v(ce->getOperand(0));
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ce)) {
        if (gep->getType()->isVectorTy()) return std::nullopt;
        auto base = get_v(gep->getPointerOperand());
        llvm::APInt off(ptr_bits, 0);
        if (base && gep->accumulateConstantOffset(dl, off)) {
          return *base + off;
        }
      }
    }
    return std::nullopt;
  };

  const llvm::BasicBlock* prev_bb = nullptr;
  const llvm::BasicBlock* cur_bb = &F.getEntryBlock();

  for (uint32_t step = 0; step < max_steps; ++step) {
    // Evaluate all PHIs simultaneously using prev_bb
    std::vector<std::pair<const llvm::PHINode*, llvm::APInt>> phi_updates;
    for (const auto& phi : cur_bb->phis()) {
      if (!prev_bb) return res;
      auto pv = get_v(phi.getIncomingValueForBlock(prev_bb));
      if (!pv) return res;
      phi_updates.emplace_back(&phi, *pv);
    }
    for (auto& [p, val] : phi_updates)
      env[p] = std::move(val);

    const llvm::BasicBlock* next_bb = nullptr;
    for (const auto& I : *cur_bb) {
      if (llvm::isa<llvm::PHINode>(&I)) continue;

      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getAllocatedType()->isScalableTy()) return res;
        uint64_t sz = dl.getTypeAllocSize(ai->getAllocatedType());
        if (ai->isArrayAllocation()) {
          auto* cnt = llvm::dyn_cast<llvm::ConstantInt>(ai->getArraySize());
          if (!cnt || cnt->getValue().getActiveBits() > 64) return res;
          if (__builtin_mul_overflow(sz, cnt->getZExtValue(), &sz)) return res;
        }
        uint64_t align = std::max<uint64_t>(16, ai->getAlign().value());
        uint64_t addr = 0;
        if (__builtin_add_overflow(next_alloca_addr, align - 1, &addr)) return res;
        addr &= ~(align - 1);
        uint64_t end_addr = 0;
        if (__builtin_add_overflow(addr, sz, &end_addr) || __builtin_add_overflow(end_addr, uint64_t{15}, &end_addr)) {
          return res;
        }
        uint64_t aligned_next = end_addr & ~15ULL;
        const uint64_t max_addr = (ptr_bits == 32) ? uint64_t{0xFFFFFFFFULL} : UINT64_MAX;
        if (addr > max_addr || aligned_next > max_addr) return res;
        next_alloca_addr = aligned_next;
        env[&I] = llvm::APInt(ptr_bits, addr);
        continue;
      }

      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
        if (gep->getType()->isVectorTy()) return res;
        auto base = get_v(gep->getPointerOperand());
        if (!base) return res;
        llvm::APInt total = *base;
        llvm::APInt const_off(ptr_bits, 0);
        if (gep->accumulateConstantOffset(dl, const_off)) {
          total += const_off;
        } else if (gep->getNumIndices() == 1) {
          auto idx = get_v(gep->getOperand(1));
          if (!idx) return res;
          uint64_t elem_sz = dl.getTypeAllocSize(gep->getSourceElementType());
          total += idx->sextOrTrunc(ptr_bits) * llvm::APInt(ptr_bits, elem_sz);
        } else {
          return res;
        }
        env[&I] = total;
        continue;
      }

      if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        if (li->isVolatile() || li->isAtomic()) return res;
        if (!li->getType()->isIntegerTy()) return res;
        unsigned bw = li->getType()->getIntegerBitWidth();
        auto p = get_v(li->getPointerOperand());
        if (!p) return res;
        uint64_t addr = p->getZExtValue();
        if (li->getPointerAddressSpace() == kTargetAS) {
          unsigned bytes = bit_width_to_byte_size(bw);
          llvm::APInt out(bytes * 8, 0);
          for (unsigned b = 0; b < bytes; ++b) {
            uint8_t byte_val = 0;
            if (auto tw = target_writes.find(addr + b); tw != target_writes.end()) {
              byte_val = tw->second;
            } else if (overlay) {
              MemoryMutability mut = MemoryMutability::Mutable;
              auto ob = overlay->read_byte(addr + b, &mut);
              if (!ob || mut == MemoryMutability::Volatile) return res;
              byte_val = *ob;
            } else {
              return res;
            }
            out.insertBits(llvm::APInt(8, byte_val), b * 8);
          }
          env[&I] = out.trunc(bw);
        } else {
          auto lv = read_le(local_mem, addr, bw);
          if (!lv) return res;
          env[&I] = std::move(*lv);
        }
        continue;
      }

      if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (si->isVolatile() || si->isAtomic()) return res;
        if (!si->getValueOperand()->getType()->isIntOrPtrTy()) return res;
        auto val = get_v(si->getValueOperand());
        auto p = get_v(si->getPointerOperand());
        if (!val || !p) return res;
        uint64_t addr = p->getZExtValue();
        if (si->getPointerAddressSpace() == kTargetAS) {
          write_le(target_writes, addr, *val);
        } else {
          write_le(local_mem, addr, *val);
        }
        continue;
      }

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
        if (!bo->getType()->isIntegerTy()) return res;
        auto a = get_v(bo->getOperand(0));
        auto b = get_v(bo->getOperand(1));
        if (!a || !b) return res;
        switch (bo->getOpcode()) {
          case llvm::Instruction::Add:
            env[&I] = *a + *b;
            break;
          case llvm::Instruction::Sub:
            env[&I] = *a - *b;
            break;
          case llvm::Instruction::Mul:
            env[&I] = *a * *b;
            break;
          case llvm::Instruction::UDiv:
            if (!is_udiv_defined(*b)) return res;
            env[&I] = a->udiv(*b);
            break;
          case llvm::Instruction::SDiv:
            if (!is_sdiv_defined(*a, *b)) return res;
            env[&I] = a->sdiv(*b);
            break;
          case llvm::Instruction::URem:
            if (!is_udiv_defined(*b)) return res;
            env[&I] = a->urem(*b);
            break;
          case llvm::Instruction::SRem:
            if (!is_sdiv_defined(*a, *b)) return res;
            env[&I] = a->srem(*b);
            break;
          case llvm::Instruction::Shl:
            if (!is_shift_count_defined(*b, a->getBitWidth())) return res;
            env[&I] = a->shl(static_cast<unsigned>(b->getLimitedValue(a->getBitWidth())));
            break;
          case llvm::Instruction::LShr:
            if (!is_shift_count_defined(*b, a->getBitWidth())) return res;
            env[&I] = a->lshr(static_cast<unsigned>(b->getLimitedValue(a->getBitWidth())));
            break;
          case llvm::Instruction::AShr:
            if (!is_shift_count_defined(*b, a->getBitWidth())) return res;
            env[&I] = a->ashr(static_cast<unsigned>(b->getLimitedValue(a->getBitWidth())));
            break;
          case llvm::Instruction::And:
            env[&I] = *a & *b;
            break;
          case llvm::Instruction::Or:
            env[&I] = *a | *b;
            break;
          case llvm::Instruction::Xor:
            env[&I] = *a ^ *b;
            break;
          default:
            return res;
        }
        continue;
      }

      if (auto* ci = llvm::dyn_cast<llvm::CastInst>(&I)) {
        const llvm::Type* src_ty = ci->getSrcTy();
        const llvm::Type* dst_ty = ci->getDestTy();
        if (!src_ty->isIntOrPtrTy() || !dst_ty->isIntOrPtrTy()) return res;
        auto src = get_v(ci->getOperand(0));
        if (!src) return res;
        unsigned dst_bw = dst_ty->isIntegerTy() ? dst_ty->getIntegerBitWidth() : ptr_bits;
        switch (ci->getOpcode()) {
          case llvm::Instruction::Trunc:
            if (!src_ty->isIntegerTy() || !dst_ty->isIntegerTy()) return res;
            env[&I] = src->trunc(dst_bw);
            break;
          case llvm::Instruction::ZExt:
            if (!src_ty->isIntegerTy() || !dst_ty->isIntegerTy()) return res;
            env[&I] = src->zext(dst_bw);
            break;
          case llvm::Instruction::SExt:
            if (!src_ty->isIntegerTy() || !dst_ty->isIntegerTy()) return res;
            env[&I] = src->sext(dst_bw);
            break;
          case llvm::Instruction::PtrToInt:
            if (!src_ty->isPointerTy() || !dst_ty->isIntegerTy()) return res;
            env[&I] = src->zextOrTrunc(dst_bw);
            break;
          case llvm::Instruction::IntToPtr:
            if (!src_ty->isIntegerTy() || !dst_ty->isPointerTy()) return res;
            env[&I] = src->zextOrTrunc(dst_bw);
            break;
          case llvm::Instruction::BitCast:
            if (src->getBitWidth() != dst_bw) return res;
            env[&I] = *src;
            break;
          default:
            return res;
        }
        continue;
      }

      if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
        if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntOrPtrTy()) return res;
        auto a = get_v(ic->getOperand(0));
        auto b = get_v(ic->getOperand(1));
        if (!a || !b) return res;
        bool cmp = llvm::ICmpInst::compare(*a, *b, ic->getPredicate());
        env[&I] = llvm::APInt(1, cmp ? 1 : 0);
        continue;
      }

      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
        if (!sel->getCondition()->getType()->isIntegerTy(1) || !sel->getType()->isIntOrPtrTy()) return res;
        auto c = get_v(sel->getCondition());
        auto tv = get_v(sel->getTrueValue());
        auto fv = get_v(sel->getFalseValue());
        if (!c || !tv || !fv) return res;
        env[&I] = c->isOne() ? *tv : *fv;
        continue;
      }

      if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
        auto* call = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand());
        if (!call || ev->getNumIndices() != 1 || !ev->getType()->isIntegerTy() ||
            !call->getArgOperand(0)->getType()->isIntegerTy()) {
          return res;
        }
        auto a = get_v(call->getArgOperand(0));
        auto b = get_v(call->getArgOperand(1));
        if (!a || !b) return res;
        unsigned idx = ev->getIndices()[0];
        bool ovf = false;
        llvm::APInt r(a->getBitWidth(), 0);
        switch (call->getIntrinsicID()) {
          case llvm::Intrinsic::uadd_with_overflow:
            r = a->uadd_ov(*b, ovf);
            break;
          case llvm::Intrinsic::sadd_with_overflow:
            r = a->sadd_ov(*b, ovf);
            break;
          case llvm::Intrinsic::usub_with_overflow:
            r = a->usub_ov(*b, ovf);
            break;
          case llvm::Intrinsic::ssub_with_overflow:
            r = a->ssub_ov(*b, ovf);
            break;
          case llvm::Intrinsic::umul_with_overflow:
            r = a->umul_ov(*b, ovf);
            break;
          case llvm::Intrinsic::smul_with_overflow:
            r = a->smul_ov(*b, ovf);
            break;
          default:
            return res;
        }
        env[&I] = (idx == 0) ? r : llvm::APInt(1, ovf ? 1 : 0);
        continue;
      }

      if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        if (intr->getIntrinsicID() == llvm::Intrinsic::trap) {
          res.trapped = true;
          res.ok = true;
          return res;
        }
        if (is_overflow_intrinsic(intr->getIntrinsicID())) {
          // Handled when ExtractValueInst inspects this IntrinsicInst
          continue;
        }
        if (intr->getIntrinsicID() == llvm::Intrinsic::addressofreturnaddress) {
          env[&I] = llvm::APInt(ptr_bits, ret_addr_va);
          continue;
        }
        if (intr->arg_size() == 0) return res;
        if (!intr->getType()->isIntegerTy() || !intr->getArgOperand(0)->getType()->isIntegerTy()) return res;
        auto a = get_v(intr->getArgOperand(0));
        if (!a) return res;
        auto is_zero_poison = [&]() -> bool {
          if (intr->arg_size() < 2) return false;
          if (const auto* zpi = llvm::dyn_cast<llvm::ConstantInt>(intr->getArgOperand(1))) {
            return zpi->isOne();
          }
          return true;
        };
        switch (intr->getIntrinsicID()) {
          case llvm::Intrinsic::ctpop:
            env[&I] = llvm::APInt(a->getBitWidth(), a->popcount());
            break;
          case llvm::Intrinsic::ctlz:
            if (a->isZero() && is_zero_poison()) return res;
            env[&I] = llvm::APInt(a->getBitWidth(), a->countl_zero());
            break;
          case llvm::Intrinsic::cttz:
            if (a->isZero() && is_zero_poison()) return res;
            env[&I] = llvm::APInt(a->getBitWidth(), a->countr_zero());
            break;
          case llvm::Intrinsic::bswap:
            env[&I] = a->byteSwap();
            break;
          default:
            return res;
        }
        continue;
      }

      if (auto* br = llvm::dyn_cast<llvm::BranchInst>(&I)) {
        if (br->isUnconditional()) {
          next_bb = br->getSuccessor(0);
        } else {
          auto c = get_v(br->getCondition());
          if (!c) return res;
          next_bb = c->isOne() ? br->getSuccessor(0) : br->getSuccessor(1);
        }
        break;
      }

      if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(&I)) {
        auto c = get_v(sw->getCondition());
        if (!c) return res;
        next_bb = sw->getDefaultDest();
        for (const auto& cs : sw->cases()) {
          if (cs.getCaseValue()->getValue() == *c) {
            next_bb = cs.getCaseSuccessor();
            break;
          }
        }
        break;
      }

      if (auto* ret = llvm::dyn_cast<llvm::ReturnInst>(&I)) {
        if (ret->getReturnValue()) {
          if (!ret->getReturnValue()->getType()->isIntOrPtrTy()) return res;
          auto rv = get_v(ret->getReturnValue());
          if (!rv) return res;
          res.ret_val = rv->zextOrTrunc(64).getZExtValue();
        }
        if (raw_abi) {
          for (size_t i = 0; i < rnames.size(); ++i) {
            if (rnames[i] == "rsp" || rnames[i] == "esp") continue;
            auto sv = read_le(local_mem, kStateBase + i * ptr_bytes, ptr_bits);
            if (!sv) return res;
            res.state_out[i] = sv->getZExtValue();
          }
        }
        res.target_writes = std::move(target_writes);
        res.ok = true;
        return res;
      }

      // Uninterpreted external call or unsupported op -> bail out to Stage 2 Z3
      return res;
    }

    if (!next_bb) return res;
    prev_bb = cur_bb;
    cur_bb = next_bb;
  }

  return res;
}

}  // namespace karyo::z3_detail
