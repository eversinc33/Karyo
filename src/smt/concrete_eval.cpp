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
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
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

  std::vector<const llvm::Function*> entry_attr_matches;
  for (const auto* F : candidates) {
    if (F->hasFnAttribute(intrinsics::kAttrEntryFunc)) {
      entry_attr_matches.push_back(F);
    }
  }
  if (entry_attr_matches.size() == 1) return entry_attr_matches[0];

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
  if (F.arg_size() != 1 && F.arg_size() != 2) return false;
  const llvm::Argument* arg0 = F.getArg(0);
  if (!arg0->getType()->isPointerTy() || arg0->getType()->getPointerAddressSpace() != 0) return false;
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  if (!F.getReturnType()->isIntegerTy(ptr_bits) && !F.getReturnType()->isVoidTy()) return false;
  if (F.arg_size() == 2) {
    const llvm::Argument* arg1 = F.getArg(1);
    return F.hasFnAttribute(intrinsics::kAttrRawStateAbi) && arg1->getType()->isPointerTy() &&
           arg1->getType()->getPointerAddressSpace() == 0;
  }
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
    if (F.arg_size() == 2) return res;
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
      env[arg] = llvm::APInt(bw, v, /*isSigned=*/false, /*implicitTrunc=*/true);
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
        if (auto opv = get_v(ce->getOperand(0))) {
          unsigned dst_bw = ce->getType()->isIntegerTy() ? ce->getType()->getIntegerBitWidth() : ptr_bits;
          return opv->zextOrTrunc(dst_bw);
        }
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ce)) {
        if (gep->getType()->isVectorTy()) return std::nullopt;
        auto base = get_v(gep->getPointerOperand());
        llvm::APInt off = ir::gep_offset_apint(dl, gep);
        if (base && gep->accumulateConstantOffset(dl, off)) {
          return *base + off.sextOrTrunc(ptr_bits);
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
        llvm::APInt const_off = ir::gep_offset_apint(dl, gep);
        if (gep->accumulateConstantOffset(dl, const_off)) {
          total += const_off.sextOrTrunc(ptr_bits);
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
        auto r = ir::eval_binary_inst(*bo, *a, *b, nullptr, /*max_bits=*/0);
        if (!r) return res;
        env[&I] = *r;
        continue;
      }

      if (auto* ci = llvm::dyn_cast<llvm::CastInst>(&I)) {
        const llvm::Type* src_ty = ci->getSrcTy();
        const llvm::Type* dst_ty = ci->getDestTy();
        if (!src_ty->isIntOrPtrTy() || !dst_ty->isIntOrPtrTy()) return res;
        auto src = get_v(ci->getOperand(0));
        if (!src) return res;
        unsigned dst_bw = dst_ty->isIntegerTy() ? dst_ty->getIntegerBitWidth() : ptr_bits;
        auto r = ir::eval_cast_inst(*ci, *src, dst_bw, /*max_bits=*/0);
        if (!r) return res;
        env[&I] = *r;
        continue;
      }

      if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
        if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntOrPtrTy()) return res;
        auto a = get_v(ic->getOperand(0));
        auto b = get_v(ic->getOperand(1));
        if (!a || !b) return res;
        bool cmp = ir::eval_icmp_op(ic->getPredicate(), *a, *b);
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
        auto r = ir::eval_overflow_extract(*ev, *a, *b);
        if (!r) return res;
        env[&I] = *r;
        continue;
      }

      if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        if (intr->getIntrinsicID() == llvm::Intrinsic::trap) {
          res.trapped = true;
          res.ok = true;
          return res;
        }
        if (ir::is_overflow_intrinsic(intr->getIntrinsicID())) {
          // Handled when ExtractValueInst inspects this IntrinsicInst
          continue;
        }
        if (intr->getIntrinsicID() == llvm::Intrinsic::addressofreturnaddress) {
          env[&I] = llvm::APInt(ptr_bits, ret_addr_va);
          continue;
        }
        const unsigned arity = ir::scalar_intrinsic_value_arity(intr);
        if (arity == 0 || !intr->getArgOperand(0)->getType()->isIntegerTy()) return res;
        auto a = get_v(intr->getArgOperand(0));
        if (!a) return res;
        std::optional<llvm::APInt> b_val, c_val;
        if (arity >= 2) {
          b_val = get_v(intr->getArgOperand(1));
          if (!b_val) return res;
        }
        if (arity >= 3) {
          c_val = get_v(intr->getArgOperand(2));
          if (!c_val) return res;
        }
        auto r = ir::eval_scalar_intrinsic(*intr, *a, b_val ? &*b_val : nullptr, c_val ? &*c_val : nullptr);
        if (!r) return res;
        env[&I] = *r;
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

      // Uninterpreted external call or unsupported op -> bail out to Stage 2 Bitwuzla
      return res;
    }

    if (!next_bb) return res;
    prev_bb = cur_bb;
    cur_bb = next_bb;
  }

  return res;
}

namespace {

bool is_supported_concrete_sort(const bitwuzla::Sort& s) {
  if (s.is_null()) return false;
  if (s.is_bool()) return true;
  if (s.is_bv()) {
    const uint64_t bw = s.bv_size();
    return bw >= 1 && bw <= 128;
  }
  return false;
}

bool is_supported_concrete_kind(bitwuzla::Kind k, size_t n) {
  switch (k) {
    case bitwuzla::Kind::CONSTANT:
    case bitwuzla::Kind::VALUE:
      return n == 0;
    case bitwuzla::Kind::NOT:
    case bitwuzla::Kind::BV_NOT:
    case bitwuzla::Kind::BV_NEG:
    case bitwuzla::Kind::BV_INC:
    case bitwuzla::Kind::BV_DEC:
    case bitwuzla::Kind::BV_NEG_OVERFLOW:
    case bitwuzla::Kind::BV_REDAND:
    case bitwuzla::Kind::BV_REDOR:
    case bitwuzla::Kind::BV_REDXOR:
    case bitwuzla::Kind::BV_EXTRACT:
    case bitwuzla::Kind::BV_ZERO_EXTEND:
    case bitwuzla::Kind::BV_SIGN_EXTEND:
    case bitwuzla::Kind::BV_REPEAT:
    case bitwuzla::Kind::BV_ROLI:
    case bitwuzla::Kind::BV_RORI:
      return n == 1;
    case bitwuzla::Kind::DISTINCT:
    case bitwuzla::Kind::BV_SUB:
    case bitwuzla::Kind::BV_NAND:
    case bitwuzla::Kind::BV_NOR:
    case bitwuzla::Kind::BV_XNOR:
    case bitwuzla::Kind::BV_COMP:
    case bitwuzla::Kind::BV_SHL:
    case bitwuzla::Kind::BV_SHR:
    case bitwuzla::Kind::BV_ASHR:
    case bitwuzla::Kind::BV_ROL:
    case bitwuzla::Kind::BV_ROR:
    case bitwuzla::Kind::BV_UDIV:
    case bitwuzla::Kind::BV_UREM:
    case bitwuzla::Kind::BV_SDIV:
    case bitwuzla::Kind::BV_SREM:
    case bitwuzla::Kind::BV_SDIV_OVERFLOW:
    case bitwuzla::Kind::BV_UADD_OVERFLOW:
    case bitwuzla::Kind::BV_SADD_OVERFLOW:
    case bitwuzla::Kind::BV_USUB_OVERFLOW:
    case bitwuzla::Kind::BV_SSUB_OVERFLOW:
    case bitwuzla::Kind::BV_UMUL_OVERFLOW:
    case bitwuzla::Kind::BV_SMUL_OVERFLOW:
    case bitwuzla::Kind::BV_ULT:
    case bitwuzla::Kind::BV_ULE:
    case bitwuzla::Kind::BV_UGT:
    case bitwuzla::Kind::BV_UGE:
    case bitwuzla::Kind::BV_SLT:
    case bitwuzla::Kind::BV_SLE:
    case bitwuzla::Kind::BV_SGT:
    case bitwuzla::Kind::BV_SGE:
      return n == 2;
    case bitwuzla::Kind::ITE:
      return n == 3;
    case bitwuzla::Kind::AND:
    case bitwuzla::Kind::OR:
    case bitwuzla::Kind::XOR:
    case bitwuzla::Kind::IMPLIES:
    case bitwuzla::Kind::IFF:
    case bitwuzla::Kind::EQUAL:
    case bitwuzla::Kind::BV_ADD:
    case bitwuzla::Kind::BV_MUL:
    case bitwuzla::Kind::BV_AND:
    case bitwuzla::Kind::BV_OR:
    case bitwuzla::Kind::BV_XOR:
    case bitwuzla::Kind::BV_CONCAT:
      return n >= 2;
    default:
      return false;
  }
}

std::optional<ConcreteTermVal> eval_value_term(const bitwuzla::Term& t) {
  const bitwuzla::Sort s = t.sort();
  if (s.is_bool()) {
    if (t.is_true()) return ConcreteTermVal::make_bool(true);
    if (t.is_false()) return ConcreteTermVal::make_bool(false);
    return std::nullopt;
  }
  if (!s.is_bv()) return std::nullopt;
  const uint64_t bw64 = s.bv_size();
  if (bw64 == 0 || bw64 > 128) return std::nullopt;
  const unsigned bw = static_cast<unsigned>(bw64);
  if (t.is_bv_value_zero()) return ConcreteTermVal::make_bv(llvm::APInt::getZero(bw));
  if (t.is_bv_value_one()) return ConcreteTermVal::make_bv(llvm::APInt(bw, 1));
  if (t.is_bv_value_ones()) return ConcreteTermVal::make_bv(llvm::APInt::getAllOnes(bw));
  const std::string bits = t.value<std::string>(2);
  if (bits.size() != bw) return std::nullopt;
  if (bw <= 64) {
    uint64_t v = 0;
    for (char ch : bits) {
      if (ch != '0' && ch != '1') return std::nullopt;
      v = (v << 1) | static_cast<uint64_t>(ch - '0');
    }
    return ConcreteTermVal::make_bv(llvm::APInt(bw, v));
  }
  for (char ch : bits) {
    if (ch != '0' && ch != '1') return std::nullopt;
  }
  return ConcreteTermVal::make_bv(llvm::APInt(bw, bits, 2));
}

std::optional<ConcreteTermVal> eval_const_term(const bitwuzla::Term& t, const ConcreteTermEnv& env) {
  const bitwuzla::Sort s = t.sort();
  if (s.is_bool()) {
    auto it = env.bool_vals.find(t.id());
    if (it == env.bool_vals.end()) return std::nullopt;
    return ConcreteTermVal::make_bool(it->second);
  }
  if (s.is_bv()) {
    const uint64_t bw = s.bv_size();
    if (bw == 0 || bw > 128) return std::nullopt;
    auto it = env.bv_vals.find(t.id());
    if (it == env.bv_vals.end() || it->second.getBitWidth() != bw) return std::nullopt;
    return ConcreteTermVal::make_bv(it->second);
  }
  return std::nullopt;
}

std::optional<ConcreteTermVal> eval_strict_op(const bitwuzla::Term& t, bitwuzla::Kind k,
                                              const llvm::SmallVectorImpl<const ConcreteTermVal*>& args) {
  switch (k) {
    case bitwuzla::Kind::NOT:
      if (args.size() != 1 || !args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bool(!args[0]->bool_val);

    case bitwuzla::Kind::XOR: {
      if (args.size() < 2 || !args[0]->is_bool) return std::nullopt;
      bool acc = args[0]->bool_val;
      for (size_t i = 1; i < args.size(); ++i) {
        if (!args[i]->is_bool) return std::nullopt;
        acc = (acc != args[i]->bool_val);
      }
      return ConcreteTermVal::make_bool(acc);
    }

    case bitwuzla::Kind::IFF: {
      if (args.size() < 2 || !args[0]->is_bool) return std::nullopt;
      const bool first = args[0]->bool_val;
      for (size_t i = 1; i < args.size(); ++i) {
        if (!args[i]->is_bool) return std::nullopt;
        if (args[i]->bool_val != first) return ConcreteTermVal::make_bool(false);
      }
      return ConcreteTermVal::make_bool(true);
    }

    case bitwuzla::Kind::EQUAL: {
      if (args.size() < 2) return std::nullopt;
      if (args[0]->is_bool) {
        const bool first = args[0]->bool_val;
        for (size_t i = 1; i < args.size(); ++i) {
          if (!args[i]->is_bool) return std::nullopt;
          if (args[i]->bool_val != first) return ConcreteTermVal::make_bool(false);
        }
        return ConcreteTermVal::make_bool(true);
      }
      const llvm::APInt& first = args[0]->bv_val;
      const unsigned bw = first.getBitWidth();
      for (size_t i = 1; i < args.size(); ++i) {
        if (args[i]->is_bool || args[i]->bv_val.getBitWidth() != bw) return std::nullopt;
        if (args[i]->bv_val != first) return ConcreteTermVal::make_bool(false);
      }
      return ConcreteTermVal::make_bool(true);
    }

    case bitwuzla::Kind::DISTINCT: {
      if (args.size() != 2 || args[0]->is_bool != args[1]->is_bool) return std::nullopt;
      if (args[0]->is_bool) {
        return ConcreteTermVal::make_bool(args[0]->bool_val != args[1]->bool_val);
      }
      if (args[0]->bv_val.getBitWidth() != args[1]->bv_val.getBitWidth()) return std::nullopt;
      return ConcreteTermVal::make_bool(args[0]->bv_val != args[1]->bv_val);
    }

    case bitwuzla::Kind::BV_NOT:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bv(~args[0]->bv_val);

    case bitwuzla::Kind::BV_NEG:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bv(-args[0]->bv_val);

    case bitwuzla::Kind::BV_INC:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bv(args[0]->bv_val + 1);

    case bitwuzla::Kind::BV_DEC:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bv(args[0]->bv_val - 1);

    case bitwuzla::Kind::BV_NEG_OVERFLOW:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bool(args[0]->bv_val.isMinSignedValue());

    case bitwuzla::Kind::BV_REDAND:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bv(llvm::APInt(1, args[0]->bv_val.isAllOnes() ? 1u : 0u));

    case bitwuzla::Kind::BV_REDOR:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bv(llvm::APInt(1, !args[0]->bv_val.isZero() ? 1u : 0u));

    case bitwuzla::Kind::BV_REDXOR:
      if (args.size() != 1 || args[0]->is_bool) return std::nullopt;
      return ConcreteTermVal::make_bv(llvm::APInt(1, (args[0]->bv_val.popcount() & 1u) ? 1u : 0u));

    case bitwuzla::Kind::BV_EXTRACT: {
      if (args.size() != 1 || args[0]->is_bool || t.num_indices() != 2) return std::nullopt;
      const std::vector<uint64_t> idx = t.indices();
      const uint64_t hi = idx[0];
      const uint64_t lo = idx[1];
      const unsigned bw = args[0]->bv_val.getBitWidth();
      if (lo > hi || hi >= bw) return std::nullopt;
      const uint64_t width = hi - lo + 1;
      if (width == 0 || width > 128) return std::nullopt;
      return ConcreteTermVal::make_bv(
          args[0]->bv_val.extractBits(static_cast<unsigned>(width), static_cast<unsigned>(lo)));
    }

    case bitwuzla::Kind::BV_ZERO_EXTEND:
    case bitwuzla::Kind::BV_SIGN_EXTEND: {
      if (args.size() != 1 || args[0]->is_bool || t.num_indices() != 1) return std::nullopt;
      const uint64_t extra = t.indices()[0];
      const unsigned bw = args[0]->bv_val.getBitWidth();
      if (extra > 128 || bw + extra > 128) return std::nullopt;
      if (extra == 0) return ConcreteTermVal::make_bv(args[0]->bv_val);
      const unsigned new_bw = static_cast<unsigned>(bw + extra);
      return ConcreteTermVal::make_bv((k == bitwuzla::Kind::BV_ZERO_EXTEND) ? args[0]->bv_val.zext(new_bw)
                                                                            : args[0]->bv_val.sext(new_bw));
    }

    case bitwuzla::Kind::BV_REPEAT: {
      if (args.size() != 1 || args[0]->is_bool || t.num_indices() != 1) return std::nullopt;
      const uint64_t rep = t.indices()[0];
      const unsigned bw = args[0]->bv_val.getBitWidth();
      if (rep == 0 || rep > 128 || bw * rep > 128) return std::nullopt;
      llvm::APInt acc = args[0]->bv_val;
      for (uint64_t i = 1; i < rep; ++i) {
        acc = acc.concat(args[0]->bv_val);
      }
      return ConcreteTermVal::make_bv(std::move(acc));
    }

    case bitwuzla::Kind::BV_ROLI:
    case bitwuzla::Kind::BV_RORI: {
      if (args.size() != 1 || args[0]->is_bool || t.num_indices() != 1) return std::nullopt;
      const unsigned bw = args[0]->bv_val.getBitWidth();
      const unsigned amt = static_cast<unsigned>(t.indices()[0] % bw);
      return ConcreteTermVal::make_bv((k == bitwuzla::Kind::BV_ROLI) ? args[0]->bv_val.rotl(amt)
                                                                     : args[0]->bv_val.rotr(amt));
    }

    case bitwuzla::Kind::BV_ADD:
    case bitwuzla::Kind::BV_MUL:
    case bitwuzla::Kind::BV_AND:
    case bitwuzla::Kind::BV_OR:
    case bitwuzla::Kind::BV_XOR: {
      if (args.size() < 2 || args[0]->is_bool) return std::nullopt;
      llvm::APInt acc = args[0]->bv_val;
      const unsigned bw = acc.getBitWidth();
      for (size_t i = 1; i < args.size(); ++i) {
        if (args[i]->is_bool || args[i]->bv_val.getBitWidth() != bw) return std::nullopt;
        if (k == bitwuzla::Kind::BV_ADD) {
          acc += args[i]->bv_val;
        } else if (k == bitwuzla::Kind::BV_MUL) {
          acc *= args[i]->bv_val;
        } else if (k == bitwuzla::Kind::BV_AND) {
          acc &= args[i]->bv_val;
        } else if (k == bitwuzla::Kind::BV_OR) {
          acc |= args[i]->bv_val;
        } else {
          acc ^= args[i]->bv_val;
        }
      }
      return ConcreteTermVal::make_bv(std::move(acc));
    }

    case bitwuzla::Kind::BV_CONCAT: {
      if (args.size() < 2 || args[0]->is_bool) return std::nullopt;
      uint64_t total_bw = args[0]->bv_val.getBitWidth();
      for (size_t i = 1; i < args.size(); ++i) {
        if (args[i]->is_bool) return std::nullopt;
        total_bw += args[i]->bv_val.getBitWidth();
        if (total_bw > 128) return std::nullopt;
      }
      llvm::APInt acc = args[0]->bv_val;
      for (size_t i = 1; i < args.size(); ++i) {
        acc = acc.concat(args[i]->bv_val);
      }
      return ConcreteTermVal::make_bv(std::move(acc));
    }

    default:
      break;
  }

  // Remaining supported kinds are binary equal-width BV operations / predicates.
  if (args.size() != 2 || args[0]->is_bool || args[1]->is_bool) return std::nullopt;
  const llvm::APInt& a = args[0]->bv_val;
  const llvm::APInt& b = args[1]->bv_val;
  const unsigned bw = a.getBitWidth();
  if (b.getBitWidth() != bw) return std::nullopt;

  switch (k) {
    case bitwuzla::Kind::BV_SUB:
      return ConcreteTermVal::make_bv(a - b);
    case bitwuzla::Kind::BV_NAND:
      return ConcreteTermVal::make_bv(~(a & b));
    case bitwuzla::Kind::BV_NOR:
      return ConcreteTermVal::make_bv(~(a | b));
    case bitwuzla::Kind::BV_XNOR:
      return ConcreteTermVal::make_bv(~(a ^ b));
    case bitwuzla::Kind::BV_COMP:
      return ConcreteTermVal::make_bv(llvm::APInt(1, a == b ? 1u : 0u));
    case bitwuzla::Kind::BV_SHL:
      if (b.uge(bw)) return ConcreteTermVal::make_bv(llvm::APInt::getZero(bw));
      return ConcreteTermVal::make_bv(a.shl(static_cast<unsigned>(b.getZExtValue())));
    case bitwuzla::Kind::BV_SHR:
      if (b.uge(bw)) return ConcreteTermVal::make_bv(llvm::APInt::getZero(bw));
      return ConcreteTermVal::make_bv(a.lshr(static_cast<unsigned>(b.getZExtValue())));
    case bitwuzla::Kind::BV_ASHR:
      if (b.uge(bw)) {
        return ConcreteTermVal::make_bv(a.isNegative() ? llvm::APInt::getAllOnes(bw) : llvm::APInt::getZero(bw));
      }
      return ConcreteTermVal::make_bv(a.ashr(static_cast<unsigned>(b.getZExtValue())));
    case bitwuzla::Kind::BV_ROL:
      return ConcreteTermVal::make_bv(a.rotl(static_cast<unsigned>(b.urem(static_cast<uint64_t>(bw)))));
    case bitwuzla::Kind::BV_ROR:
      return ConcreteTermVal::make_bv(a.rotr(static_cast<unsigned>(b.urem(static_cast<uint64_t>(bw)))));
    case bitwuzla::Kind::BV_UDIV:
      if (b.isZero()) return std::nullopt;
      return ConcreteTermVal::make_bv(a.udiv(b));
    case bitwuzla::Kind::BV_UREM:
      if (b.isZero()) return std::nullopt;
      return ConcreteTermVal::make_bv(a.urem(b));
    case bitwuzla::Kind::BV_SDIV:
      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return std::nullopt;
      return ConcreteTermVal::make_bv(a.sdiv(b));
    case bitwuzla::Kind::BV_SREM:
      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return std::nullopt;
      return ConcreteTermVal::make_bv(a.srem(b));
    case bitwuzla::Kind::BV_SDIV_OVERFLOW:
      if (b.isZero()) return std::nullopt;
      return ConcreteTermVal::make_bool(a.isMinSignedValue() && b.isAllOnes());
    case bitwuzla::Kind::BV_UADD_OVERFLOW: {
      bool ov = false;
      (void)a.uadd_ov(b, ov);
      return ConcreteTermVal::make_bool(ov);
    }
    case bitwuzla::Kind::BV_SADD_OVERFLOW: {
      bool ov = false;
      (void)a.sadd_ov(b, ov);
      return ConcreteTermVal::make_bool(ov);
    }
    case bitwuzla::Kind::BV_USUB_OVERFLOW: {
      bool ov = false;
      (void)a.usub_ov(b, ov);
      return ConcreteTermVal::make_bool(ov);
    }
    case bitwuzla::Kind::BV_SSUB_OVERFLOW: {
      bool ov = false;
      (void)a.ssub_ov(b, ov);
      return ConcreteTermVal::make_bool(ov);
    }
    case bitwuzla::Kind::BV_UMUL_OVERFLOW: {
      bool ov = false;
      (void)a.umul_ov(b, ov);
      return ConcreteTermVal::make_bool(ov);
    }
    case bitwuzla::Kind::BV_SMUL_OVERFLOW: {
      bool ov = false;
      (void)a.smul_ov(b, ov);
      return ConcreteTermVal::make_bool(ov);
    }
    case bitwuzla::Kind::BV_ULT:
      return ConcreteTermVal::make_bool(a.ult(b));
    case bitwuzla::Kind::BV_ULE:
      return ConcreteTermVal::make_bool(a.ule(b));
    case bitwuzla::Kind::BV_UGT:
      return ConcreteTermVal::make_bool(a.ugt(b));
    case bitwuzla::Kind::BV_UGE:
      return ConcreteTermVal::make_bool(a.uge(b));
    case bitwuzla::Kind::BV_SLT:
      return ConcreteTermVal::make_bool(a.slt(b));
    case bitwuzla::Kind::BV_SLE:
      return ConcreteTermVal::make_bool(a.sle(b));
    case bitwuzla::Kind::BV_SGT:
      return ConcreteTermVal::make_bool(a.sgt(b));
    case bitwuzla::Kind::BV_SGE:
      return ConcreteTermVal::make_bool(a.sge(b));
    default:
      return std::nullopt;
  }
}

}  // namespace

bool collect_concrete_term_leaves(const std::vector<bitwuzla::Term>& roots, std::vector<bitwuzla::Term>& out_leaves,
                                  size_t max_nodes) {
  out_leaves.clear();
  std::unordered_set<uint64_t> visited;
  visited.reserve(64);
  std::vector<bitwuzla::Term> wl;
  wl.reserve(64);
  for (size_t i = roots.size(); i-- > 0;) {
    wl.push_back(roots[i]);
  }

  while (!wl.empty()) {
    bitwuzla::Term t = std::move(wl.back());
    wl.pop_back();
    if (t.is_null()) return false;
    if (!visited.insert(t.id()).second) continue;
    if (visited.size() > max_nodes) return false;
    if (!is_supported_concrete_sort(t.sort())) return false;
    const bitwuzla::Kind k = t.kind();
    const size_t n = t.num_children();
    if (!is_supported_concrete_kind(k, n)) return false;
    if (k == bitwuzla::Kind::CONSTANT) {
      out_leaves.push_back(std::move(t));
      continue;
    }
    for (size_t i = n; i-- > 0;) {
      wl.push_back(t[i]);
    }
  }
  return true;
}

std::vector<ConcreteTermEnv> make_concrete_term_samples(const std::vector<bitwuzla::Term>& leaves, size_t num_samples) {
  std::vector<ConcreteTermEnv> out;
  if (num_samples == 0) return out;
  if (leaves.empty()) {
    out.emplace_back();
    return out;
  }

  out.reserve(num_samples);
  uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
  auto next_u64 = [&]() -> uint64_t {
    rng_state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0x517cc1b727220a95ULL;
    z = (z ^ (z >> 27)) * 0x9e3779b97f4a7c15ULL;
    return z ^ (z >> 31);
  };

  auto make_rand_apint = [&](unsigned bw) -> llvm::APInt {
    if (bw <= 64) {
      return llvm::APInt(bw, next_u64(), /*isSigned=*/false, /*implicitTrunc=*/true);
    }
    llvm::APInt lo(64, next_u64());
    llvm::APInt hi(bw - 64, next_u64(), /*isSigned=*/false, /*implicitTrunc=*/true);
    return hi.concat(lo);
  };

  auto make_boundary_apint = [](unsigned bw, size_t kind) -> llvm::APInt {
    switch (kind % 6) {
      case 0:
        return llvm::APInt::getZero(bw);
      case 1:
        return llvm::APInt(bw, 1);
      case 2:
        return llvm::APInt::getAllOnes(bw);
      case 3:
        return llvm::APInt::getSignedMinValue(bw);
      case 4:
        return llvm::APInt::getSignedMaxValue(bw);
      default:
        return llvm::APInt(bw, 2, /*isSigned=*/false, /*implicitTrunc=*/true);
    }
  };

  for (size_t s = 0; s < num_samples; ++s) {
    ConcreteTermEnv env;
    env.bv_vals.reserve(leaves.size());
    for (size_t j = 0; j < leaves.size(); ++j) {
      const bitwuzla::Term& leaf = leaves[j];
      const bitwuzla::Sort sort = leaf.sort();
      const uint64_t id = leaf.id();
      if (sort.is_bool()) {
        bool bv = false;
        if (s == 0 || s == 3) {
          bv = false;
        } else if (s == 1 || s == 2 || s == 4) {
          bv = true;
        } else if (s == 5) {
          bv = ((j & 1u) == 0);
        } else if (s == 6) {
          bv = ((j & 1u) != 0);
        } else if (s == 7) {
          bv = (((j + 1) & 1u) == 0);
        } else {
          bv = (next_u64() & 1u) != 0;
        }
        env.bool_vals.emplace(id, bv);
        continue;
      }
      if (!sort.is_bv()) continue;
      const uint64_t bw64 = sort.bv_size();
      if (bw64 == 0 || bw64 > 128) continue;
      const unsigned bw = static_cast<unsigned>(bw64);

      llvm::APInt val(bw, 0);
      if (s <= 4) {
        val = make_boundary_apint(bw, s);
      } else if (s == 5) {
        val = llvm::APInt(bw, static_cast<uint64_t>(j + 2), /*isSigned=*/false, /*implicitTrunc=*/true);
      } else if (s == 6) {
        val = llvm::APInt(bw, static_cast<uint64_t>(leaves.size() + 2 - j), /*isSigned=*/false, /*implicitTrunc=*/true);
      } else if (s == 7) {
        val = -llvm::APInt(bw, static_cast<uint64_t>(j + 2), /*isSigned=*/false, /*implicitTrunc=*/true);
      } else if (s < 12) {
        const uint64_t mask = (s < 10) ? 0xFu : 0xFFu;
        val = llvm::APInt(bw, next_u64() & mask, /*isSigned=*/false, /*implicitTrunc=*/true);
      } else if (s < 16) {
        const uint64_t r = next_u64();
        if ((r & 3u) == 0) {
          val = make_boundary_apint(bw, static_cast<size_t>((r >> 2) % 6));
        } else {
          val = make_rand_apint(bw);
        }
      } else {
        val = make_rand_apint(bw);
      }
      env.bv_vals.emplace(id, std::move(val));
    }
    out.push_back(std::move(env));
  }
  return out;
}

std::optional<ConcreteTermVal> eval_concrete_term(const bitwuzla::Term& root, const ConcreteTermEnv& env,
                                                  ConcreteTermMemo* memo, const ConcreteTermMemo* readonly_memo) {
  if (root.is_null()) return std::nullopt;

  ConcreteTermMemo local_memo;
  ConcreteTermMemo& write_memo = memo ? *memo : local_memo;
  auto lookup = [&](uint64_t id) -> const std::optional<ConcreteTermVal>* {
    if (readonly_memo) {
      if (auto it = readonly_memo->entries.find(id); it != readonly_memo->entries.end()) {
        return &it->second;
      }
    }
    if (auto it = write_memo.entries.find(id); it != write_memo.entries.end()) {
      return &it->second;
    }
    return nullptr;
  };

  auto get_or_eval_leaf = [&](const bitwuzla::Term& t) -> const std::optional<ConcreteTermVal>* {
    if (t.is_null()) return nullptr;
    const uint64_t tid = t.id();
    if (const auto* hit = lookup(tid)) return hit;
    const bitwuzla::Kind k = t.kind();
    if (k == bitwuzla::Kind::VALUE) {
      auto [it, _] = write_memo.entries.emplace(tid, eval_value_term(t));
      return &it->second;
    }
    if (k == bitwuzla::Kind::CONSTANT) {
      auto [it, _] = write_memo.entries.emplace(tid, eval_const_term(t, env));
      return &it->second;
    }
    return nullptr;
  };

  if (const auto* root_hit = get_or_eval_leaf(root)) {
    return *root_hit;
  }

  struct EvalFrame {
    bitwuzla::Term term;
    uint64_t id = 0;
    bitwuzla::Kind kind = bitwuzla::Kind::CONSTANT;
    size_t num_children = 0;
    size_t next_child = 0;
    bool any_child_failed = false;
    int8_t ite_branch = -1;
  };

  std::vector<EvalFrame> stack;
  stack.reserve(64);
  auto push_node = [&](bitwuzla::Term t) {
    const uint64_t id = t.id();
    const bitwuzla::Kind k = t.kind();
    const size_t n = t.num_children();
    stack.push_back(EvalFrame{std::move(t), id, k, n, 0, false, -1});
  };
  push_node(root);

  constexpr size_t kMaxEvalSteps = 65536;
  size_t steps = 0;
  while (!stack.empty()) {
    if (++steps > kMaxEvalSteps) return std::nullopt;
    EvalFrame& f = stack.back();

    if (lookup(f.id) != nullptr) {
      stack.pop_back();
      continue;
    }

    if (!is_supported_concrete_sort(f.term.sort()) || !is_supported_concrete_kind(f.kind, f.num_children)) {
      write_memo.entries.emplace(f.id, std::nullopt);
      stack.pop_back();
      continue;
    }

    if (f.kind == bitwuzla::Kind::ITE) {
      if (f.ite_branch == -1) {
        const bitwuzla::Term cond_t = f.term[0];
        if (cond_t.is_null()) {
          write_memo.entries.emplace(f.id, std::nullopt);
          stack.pop_back();
          continue;
        }
        const auto* cv = get_or_eval_leaf(cond_t);
        if (!cv) {
          push_node(cond_t);
          continue;
        }
        if (!*cv || !(*cv)->is_bool) {
          write_memo.entries.emplace(f.id, std::nullopt);
          stack.pop_back();
          continue;
        }
        f.ite_branch = (*cv)->bool_val ? 1 : 2;
      }
      const bitwuzla::Term arm_t = f.term[static_cast<size_t>(f.ite_branch)];
      if (arm_t.is_null()) {
        write_memo.entries.emplace(f.id, std::nullopt);
        stack.pop_back();
        continue;
      }
      const auto* av = get_or_eval_leaf(arm_t);
      if (!av) {
        push_node(arm_t);
        continue;
      }
      std::optional<ConcreteTermVal> arm_copy = *av;
      write_memo.entries.emplace(f.id, std::move(arm_copy));
      stack.pop_back();
      continue;
    }

    if (f.kind == bitwuzla::Kind::AND || f.kind == bitwuzla::Kind::OR) {
      bool pushed = false;
      bool finished = false;
      while (f.next_child < f.num_children) {
        const bitwuzla::Term ch = f.term[f.next_child];
        if (ch.is_null()) {
          f.any_child_failed = true;
          ++f.next_child;
          continue;
        }
        const auto* cv = get_or_eval_leaf(ch);
        if (!cv) {
          push_node(ch);
          pushed = true;
          break;
        }
        ++f.next_child;
        if (!*cv || !(*cv)->is_bool) {
          f.any_child_failed = true;
        } else if (f.kind == bitwuzla::Kind::AND && !(*cv)->bool_val) {
          write_memo.entries.emplace(f.id, ConcreteTermVal::make_bool(false));
          stack.pop_back();
          finished = true;
          break;
        } else if (f.kind == bitwuzla::Kind::OR && (*cv)->bool_val) {
          write_memo.entries.emplace(f.id, ConcreteTermVal::make_bool(true));
          stack.pop_back();
          finished = true;
          break;
        }
      }
      if (pushed || finished) continue;
      if (f.any_child_failed) {
        write_memo.entries.emplace(f.id, std::nullopt);
      } else {
        write_memo.entries.emplace(f.id, ConcreteTermVal::make_bool(f.kind == bitwuzla::Kind::AND));
      }
      stack.pop_back();
      continue;
    }

    if (f.kind == bitwuzla::Kind::IMPLIES) {
      bool pushed = false;
      bool finished = false;
      while (f.next_child < f.num_children) {
        const bitwuzla::Term ch = f.term[f.next_child];
        if (ch.is_null()) {
          f.any_child_failed = true;
          ++f.next_child;
          continue;
        }
        const auto* cv = get_or_eval_leaf(ch);
        if (!cv) {
          push_node(ch);
          pushed = true;
          break;
        }
        ++f.next_child;
        const bool is_consequent = (f.next_child == f.num_children);
        if (!*cv || !(*cv)->is_bool) {
          f.any_child_failed = true;
        } else if (!is_consequent && !(*cv)->bool_val) {
          write_memo.entries.emplace(f.id, ConcreteTermVal::make_bool(true));
          stack.pop_back();
          finished = true;
          break;
        } else if (is_consequent && (*cv)->bool_val) {
          write_memo.entries.emplace(f.id, ConcreteTermVal::make_bool(true));
          stack.pop_back();
          finished = true;
          break;
        }
      }
      if (pushed || finished) continue;
      if (f.any_child_failed) {
        write_memo.entries.emplace(f.id, std::nullopt);
      } else {
        write_memo.entries.emplace(f.id, ConcreteTermVal::make_bool(false));
      }
      stack.pop_back();
      continue;
    }

    // Strict operators: every child must evaluate cleanly.
    bool pushed = false;
    while (f.next_child < f.num_children) {
      const bitwuzla::Term ch = f.term[f.next_child];
      if (ch.is_null()) {
        f.any_child_failed = true;
        break;
      }
      const auto* cv = get_or_eval_leaf(ch);
      if (!cv) {
        push_node(ch);
        pushed = true;
        break;
      }
      ++f.next_child;
      if (!*cv) {
        f.any_child_failed = true;
        break;
      }
    }
    if (pushed) continue;
    if (f.any_child_failed) {
      write_memo.entries.emplace(f.id, std::nullopt);
      stack.pop_back();
      continue;
    }

    llvm::SmallVector<const ConcreteTermVal*, 4> child_vals;
    child_vals.reserve(f.num_children);
    bool all_ok = true;
    for (size_t i = 0; i < f.num_children; ++i) {
      const auto* cv = lookup(f.term[i].id());
      if (!cv || !*cv) {
        all_ok = false;
        break;
      }
      child_vals.push_back(&(**cv));
    }
    std::optional<ConcreteTermVal> res = all_ok ? eval_strict_op(f.term, f.kind, child_vals) : std::nullopt;
    write_memo.entries.emplace(f.id, std::move(res));
    stack.pop_back();
  }

  const auto* final_hit = lookup(root.id());
  return final_hit ? *final_hit : std::nullopt;
}

std::optional<bool> eval_concrete_bool(const bitwuzla::Term& root, const ConcreteTermEnv& env, ConcreteTermMemo* memo,
                                       const ConcreteTermMemo* readonly_memo) {
  const std::optional<ConcreteTermVal> val = eval_concrete_term(root, env, memo, readonly_memo);
  if (!val || !val->is_bool) return std::nullopt;
  return val->bool_val;
}

void prepare_function_for_parallel_read(const llvm::Function& F, llvm::DominatorTree& DT) {
  DT.updateDFSNumbers();
  const llvm::Module* mod = F.getParent();
  llvm::DenseSet<const llvm::Type*> visited_types;
  llvm::SmallVector<const llvm::Type*, 32> type_wl;
  auto enqueue_type = [&](const llvm::Type* ty) {
    if (ty && visited_types.insert(ty).second) {
      type_wl.push_back(ty);
    }
  };
  llvm::DenseSet<const llvm::Constant*> visited_consts;
  llvm::SmallVector<const llvm::Constant*, 16> const_wl;
  auto enqueue_const = [&](const llvm::Constant* c) {
    if (c && visited_consts.insert(c).second) {
      const_wl.push_back(c);
    }
  };

  for (const llvm::BasicBlock& BB : F) {
    if (!BB.isInstrOrderValid()) {
      const_cast<llvm::BasicBlock&>(BB).renumberInstructions();
    }
    if (!mod) continue;
    for (const llvm::Instruction& I : BB) {
      enqueue_type(I.getType());
      if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(&I)) {
        enqueue_type(gep->getSourceElementType());
      } else if (const auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        enqueue_type(ai->getAllocatedType());
      }
      for (const llvm::Use& u : I.operands()) {
        if (const auto* c = llvm::dyn_cast<llvm::Constant>(u.get())) {
          enqueue_const(c);
        }
      }
    }
  }
  if (!mod) return;
  const llvm::DataLayout& dl = mod->getDataLayout();
  while (!const_wl.empty()) {
    const llvm::Constant* c = const_wl.pop_back_val();
    enqueue_type(c->getType());
    if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(c)) {
      enqueue_type(gep->getSourceElementType());
    }
    for (const llvm::Use& u : c->operands()) {
      if (const auto* sub = llvm::dyn_cast<llvm::Constant>(u.get())) {
        enqueue_const(sub);
      }
    }
  }
  while (!type_wl.empty()) {
    const llvm::Type* ty = type_wl.pop_back_val();
    if (const auto* st = llvm::dyn_cast<llvm::StructType>(ty)) {
      if (st->isSized()) {
        (void)dl.getStructLayout(const_cast<llvm::StructType*>(st));
      }
      if (!st->isOpaque()) {
        for (const llvm::Type* elem : st->elements()) {
          enqueue_type(elem);
        }
      }
    } else if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
      enqueue_type(at->getElementType());
    } else if (const auto* vt = llvm::dyn_cast<llvm::VectorType>(ty)) {
      enqueue_type(vt->getElementType());
    }
  }
}

}  // namespace karyo::smt_detail
