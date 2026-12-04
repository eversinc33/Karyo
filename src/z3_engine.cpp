#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallString.h>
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
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

namespace {

constexpr unsigned kTargetAS = 1;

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
    if (F->getName().starts_with("sub_")) sub_matches.push_back(F);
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
  if (F.hasFnAttribute("karyo.raw_state_abi")) return true;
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

std::optional<unsigned> fixed_type_bits(const llvm::Type* ty, uint32_t ptr_bits) {
  if (!ty) return std::nullopt;
  if (ty->isIntegerTy()) return ty->getIntegerBitWidth();
  if (ty->isPointerTy()) return ptr_bits;
  if (ty->isFloatingPointTy()) {
    unsigned bits = static_cast<unsigned>(ty->getPrimitiveSizeInBits().getFixedValue());
    return bits > 0 ? std::optional<unsigned>(bits) : std::nullopt;
  }
  if (auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
    auto elem_bits = fixed_type_bits(fvt->getElementType(), ptr_bits);
    if (!elem_bits) return std::nullopt;
    uint64_t total = static_cast<uint64_t>(fvt->getNumElements()) * (*elem_bits);
    if (total == 0 || total > 65536) return std::nullopt;
    return static_cast<unsigned>(total);
  }
  return std::nullopt;
}

// ============================================================================
// Stage 1: Fast Concrete APInt Interpreter for Fuzz-Then-Prove
// ============================================================================

struct ConcreteRunResult {
  bool ok = false;
  uint64_t ret_val = 0;
  std::map<uint64_t, uint64_t> state_out;
  std::unordered_map<uint64_t, uint8_t> target_writes;
};

ConcreteRunResult eval_concrete_function(const llvm::Function& F, Arch arch,
                                         const std::map<std::string, uint64_t>& inputs, const OverlayMap* overlay,
                                         const std::vector<std::string>* arg_keys = nullptr,
                                         uint32_t max_steps = 2048) {
  ConcreteRunResult res;
  const llvm::DataLayout& dl = F.getParent()->getDataLayout();
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  const uint32_t ptr_bytes = arch_ptr_size(arch);

  std::unordered_map<const llvm::Value*, llvm::APInt> env;
  // Local byte-addressable memory for allocas and raw_state_abi `ptr %state`
  constexpr uint64_t kStateBase = 0x10000000ULL;
  constexpr uint64_t kAllocaBaseStart = 0x20000000ULL;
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

  auto read_le = [&](const std::unordered_map<uint64_t, uint8_t>& mem, uint64_t addr, unsigned bits) -> llvm::APInt {
    unsigned bytes = bit_width_to_byte_size(bits);
    llvm::APInt out(bytes * 8, 0);
    for (unsigned i = 0; i < bytes; ++i) {
      uint8_t b = 0;
      if (auto it = mem.find(addr + i); it != mem.end()) b = it->second;
      out.insertBits(llvm::APInt(8, b), i * 8);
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
    for (unsigned i = 0; i < F.arg_size(); ++i) {
      const auto* arg = F.getArg(i);
      if (!arg->getType()->isIntOrPtrTy()) return res;
      unsigned bw = arg->getType()->isIntegerTy() ? arg->getType()->getIntegerBitWidth() : ptr_bits;
      uint64_t v = 0;
      if (arg_keys && i < arg_keys->size() && inputs.contains((*arg_keys)[i])) {
        v = inputs.at((*arg_keys)[i]);
      } else if (std::string aname = arg->getName().str(); !aname.empty() && inputs.contains(aname)) {
        v = inputs.at(aname);
      } else if (std::string fallback = "arg_" + std::to_string(i); inputs.contains(fallback)) {
        v = inputs.at(fallback);
      }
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
        uint64_t addr = next_alloca_addr;
        uint64_t end_addr = 0;
        if (__builtin_add_overflow(next_alloca_addr, sz, &end_addr) ||
            __builtin_add_overflow(end_addr, uint64_t{15}, &end_addr)) {
          return res;
        }
        uint64_t aligned_next = end_addr & ~15ULL;
        const uint64_t max_addr = (ptr_bits == 32) ? uint64_t{0xFFFFFFFFULL} : UINT64_MAX;
        if (aligned_next > max_addr) return res;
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
          env[&I] = read_le(local_mem, addr, bw);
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
        if (intr->getType()->isStructTy()) {
          // Handled when ExtractValueInst inspects this IntrinsicInst
          continue;
        }
        if (intr->getIntrinsicID() == llvm::Intrinsic::addressofreturnaddress) {
          env[&I] = llvm::APInt(ptr_bits, 0x7FFF0000ULL);
          continue;
        }
        if (intr->arg_size() == 0) return res;
        if (!intr->getType()->isIntegerTy() || !intr->getArgOperand(0)->getType()->isIntegerTy()) return res;
        auto a = get_v(intr->getArgOperand(0));
        if (!a) return res;
        switch (intr->getIntrinsicID()) {
          case llvm::Intrinsic::ctpop:
            env[&I] = llvm::APInt(a->getBitWidth(), a->popcount());
            break;
          case llvm::Intrinsic::ctlz:
            env[&I] = llvm::APInt(a->getBitWidth(), a->countl_zero());
            break;
          case llvm::Intrinsic::cttz:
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
            res.state_out[i] = read_le(local_mem, kStateBase + i * ptr_bytes, ptr_bits).getZExtValue();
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

// Returns true if any instruction in `F` may write to target memory (`addrspace(1)`)
// overlapping `[load_va, load_va + load_bytes)`.
bool may_alias_target_write(const llvm::Function& F, VA load_va, uint64_t load_bytes) {
  const llvm::DataLayout& dl = F.getParent()->getDataLayout();
  auto extract_const_va = [](const llvm::Value* ptr) -> std::optional<VA> {
    const llvm::Value* cur = ptr;
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
      cur = itp->getOperand(0);
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr) cur = ce->getOperand(0);
    }
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
      if (ci->getBitWidth() <= 64) return static_cast<VA>(ci->getZExtValue());
    }
    return std::nullopt;
  };
  auto ranges_overlap = [](VA a, uint64_t len_a, VA b, uint64_t len_b) -> bool {
    if (len_a == 0 || len_b == 0) return false;
    VA a_end = (UINT64_MAX - a < len_a - 1) ? UINT64_MAX : (a + len_a - 1);
    VA b_end = (UINT64_MAX - b < len_b - 1) ? UINT64_MAX : (b + len_b - 1);
    return a <= b_end && b <= a_end;
  };

  for (const auto& BB : F) {
    for (const auto& I : BB) {
      if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        if (si->getPointerAddressSpace() != kTargetAS) continue;
        if (auto s_va = extract_const_va(si->getPointerOperand())) {
          uint64_t s_bytes = dl.getTypeStoreSize(si->getValueOperand()->getType());
          if (s_bytes == 0 || ranges_overlap(*s_va, s_bytes, load_va, load_bytes)) {
            return true;
          }
        } else {
          return true;
        }
        continue;
      }
      if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
        if (rmw->getPointerAddressSpace() == kTargetAS) return true;
        continue;
      }
      if (auto* cmpx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
        if (cmpx->getPointerAddressSpace() == kTargetAS) return true;
        continue;
      }
      if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
        if (cb->doesNotAccessMemory() || cb->onlyReadsMemory()) continue;
        if (const auto* callee = cb->getCalledFunction()) {
          llvm::StringRef cname = callee->getName();
          if (cname == "karyo.jump_indirect" || cname.starts_with("karyo.intrinsic.entry_reg") ||
              cname.starts_with("karyo.intrinsic.clobber_reg")) {
            continue;
          }
        }
        return true;
      }
    }
  }
  return false;
}

// ============================================================================
// Stage 2: Exact LLVM IR -> Z3 Bitvector & Array Symbolic Translator
// ============================================================================

struct SymFunctionResult {
  z3::expr ret_expr;
  z3::expr ram_mem;
  z3::expr returned;
  z3::expr truncated;
  z3::expr ub_triggered;
  bool sound = true;
  std::string unsound_reason;
  std::map<size_t, z3::expr> state_out;
  // Per `@karyo.jump_indirect`: (call, insn_va, block_name, reachability_bool, target_bv)
  struct IndirectJumpSite {
    const llvm::CallInst* call = nullptr;
    VA insn_va = 0;
    std::string block_name;
    z3::expr reach;
    z3::expr target;
  };
  std::vector<IndirectJumpSite> indirect_jumps;

  explicit SymFunctionResult(z3::context& c)
      : ret_expr(c),
        ram_mem(c),
        returned(c.bool_val(false)),
        truncated(c.bool_val(false)),
        ub_triggered(c.bool_val(false)) {}
};

class Z3Translator {
 public:
  Z3Translator(z3::context& ctx, Arch arch, const OverlayMap* overlay)
      : ctx_(ctx),
        arch_(arch),
        ptr_bits_(arch_ptr_size(arch) * 8),
        ptr_bytes_(arch_ptr_size(arch)),
        overlay_(overlay),
        initial_ram_(ctx.constant("ram0", ctx.array_sort(ctx.bv_sort(ptr_bits_), ctx.bv_sort(8)))) {
    // Create shared symbolic inputs for standard ABI and raw_state_abi
    for (const auto& rn : state_reg_names(arch)) {
      input_regs_.emplace(rn, ctx_.bv_const(rn.c_str(), ptr_bits_));
    }
  }

  const std::map<std::string, z3::expr>& input_regs() const { return input_regs_; }
  const std::map<std::string, z3::expr>& input_args() const { return input_args_; }

  void add_ram_init_constraints(z3::solver& solver) const {
    for (const auto& [va, byte] : seeded_ram_bytes_) {
      solver.add(z3::select(initial_ram_, ctx_.bv_val(va, ptr_bits_)) == ctx_.bv_val(byte, 8));
    }
  }

  z3::expr bv_from_apint(const llvm::APInt& ap) {
    unsigned bw = ap.getBitWidth();
    if (bw <= 64) {
      return ctx_.bv_val(ap.getZExtValue(), bw);
    }
    z3::expr res = ctx_.bv_val(ap.extractBitsAsZExtValue(64, 0), 64);
    unsigned pos = 64;
    while (pos < bw) {
      unsigned chunk = std::min<unsigned>(64, bw - pos);
      z3::expr hi = ctx_.bv_val(ap.extractBitsAsZExtValue(chunk, pos), chunk);
      res = z3::concat(hi, res);
      pos += chunk;
    }
    return res;
  }

  SymFunctionResult translate(const llvm::Function& F, uint32_t max_loop_iters = 4,
                              const std::vector<std::string>* arg_keys = nullptr) {
    SymFunctionResult out(ctx_);
    const llvm::DataLayout& dl = F.getParent()->getDataLayout();
    const bool raw_abi = is_raw_state_func(F, arch_);
    auto rnames = state_reg_names(arch_);

    auto mark_unsound = [&](const std::string& reason) {
      out.sound = false;
      if (out.unsound_reason.empty()) out.unsound_reason = reason;
    };

    auto type_bw = [&](const llvm::Type* ty) -> unsigned {
      if (auto bw = fixed_type_bits(ty, ptr_bits_)) return *bw;
      mark_unsound("Unsupported or scalable LLVM type in Z3Translator");
      return ptr_bits_;
    };

    auto fresh_unsound_bv = [&](const char* prefix, const llvm::Type* ty, const std::string& reason) -> z3::expr {
      mark_unsound(reason);
      unsigned bw = type_bw(ty);
      std::string nm = std::string(prefix) + "_" + std::to_string(next_undef_id_++);
      return ctx_.bv_const(nm.c_str(), bw);
    };

    // Helper to extract a ConstantInt base VA from a target pointer expression
    // (handles IntToPtr over Add, Or-disjoint, Sub, or GEPOperator)
    auto find_const_table_base = [&](const llvm::Value* ptr_op) -> std::optional<VA> {
      if (!overlay_) return std::nullopt;
      const llvm::Value* cur = ptr_op;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        cur = gep->getPointerOperand();
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
        cur = itp->getOperand(0);
      } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
        if (ce->getOpcode() == llvm::Instruction::IntToPtr) cur = ce->getOperand(0);
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
        if (bo->getOpcode() == llvm::Instruction::Add || bo->getOpcode() == llvm::Instruction::Or) {
          for (unsigned k = 0; k < 2; ++k) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(k))) {
              if (ci->getBitWidth() <= 64) {
                VA cand = ci->getZExtValue();
                if (overlay_->is_constant(cand, 1)) return cand;
              }
            }
          }
        }
      }
      return std::nullopt;
    };

    z3::expr ram_seeded = initial_ram_;

    struct SymState {
      z3::expr reach;
      std::unordered_map<const llvm::Value*, z3::expr> env;
      z3::expr local_mem;
      z3::expr ram_mem;

      SymState(z3::context& c, z3::expr r, z3::expr lmem, z3::expr rmem)
          : reach(std::move(r)), local_mem(std::move(lmem)), ram_mem(std::move(rmem)) {}
    };

    constexpr uint64_t kStatePtrVal = 0x10000000ULL;
    uint64_t next_alloca_va = 0x20000000ULL;
    std::unordered_map<const llvm::AllocaInst*, uint64_t> alloca_addrs;
    for (const auto& BB : F) {
      for (const auto& I : BB) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
          if (ai->getAllocatedType()->isScalableTy()) {
            mark_unsound("Scalable alloca type not supported in Z3Translator");
            alloca_addrs[ai] = next_alloca_va;
            continue;
          }
          uint64_t sz = dl.getTypeAllocSize(ai->getAllocatedType());
          bool overflowed = false;
          if (ai->isArrayAllocation()) {
            if (auto* cnt = llvm::dyn_cast<llvm::ConstantInt>(ai->getArraySize());
                cnt && cnt->getValue().getActiveBits() <= 64) {
              if (__builtin_mul_overflow(sz, cnt->getZExtValue(), &sz)) overflowed = true;
            } else {
              out.sound = false;
              out.unsound_reason = "Dynamic array alloca not supported in Z3Translator";
            }
          }
          alloca_addrs[ai] = next_alloca_va;
          uint64_t end_va = 0;
          if (!overflowed && (__builtin_add_overflow(next_alloca_va, sz, &end_va) ||
                              __builtin_add_overflow(end_va, uint64_t{15}, &end_va))) {
            overflowed = true;
          }
          const uint64_t max_va = (ptr_bits_ == 32) ? uint64_t{0xFFFFFFFFULL} : UINT64_MAX;
          uint64_t aligned_next = end_va & ~15ULL;
          if (overflowed || aligned_next > max_va) {
            out.sound = false;
            out.unsound_reason = "Alloca address space overflow in Z3Translator";
          } else {
            next_alloca_va = aligned_next;
          }
        }
      }
    }

    z3::expr local0 = ctx_.constant("local0", ctx_.array_sort(ctx_.bv_sort(ptr_bits_), ctx_.bv_sort(8)));

    auto write_array_le = [&](z3::expr arr, const z3::expr& addr, const z3::expr& val) -> z3::expr {
      unsigned bits = val.get_sort().bv_size();
      unsigned bytes = bit_width_to_byte_size(bits);
      z3::expr padded = (bytes * 8 > bits) ? z3::zext(val, bytes * 8 - bits) : val;
      for (unsigned b = 0; b < bytes; ++b) {
        z3::expr byte_e = padded.extract(b * 8 + 7, b * 8);
        z3::expr off_addr = (b == 0) ? addr : (addr + ctx_.bv_val(b, ptr_bits_));
        arr = z3::store(arr, off_addr, byte_e);
      }
      return arr;
    };

    auto read_array_le = [&](const z3::expr& arr, const z3::expr& addr, unsigned bits) -> z3::expr {
      unsigned bytes = bit_width_to_byte_size(bits);
      z3::expr acc = z3::select(arr, addr);
      for (unsigned b = 1; b < bytes; ++b) {
        z3::expr hi = z3::select(arr, addr + ctx_.bv_val(b, ptr_bits_));
        acc = z3::concat(hi, acc);
      }
      if (acc.get_sort().bv_size() > bits) {
        acc = acc.extract(bits - 1, 0);
      }
      return acc;
    };

    SymState init_state(ctx_, ctx_.bool_val(true), local0, ram_seeded);
    if (raw_abi) {
      init_state.env.emplace(F.getArg(0), ctx_.bv_val(kStatePtrVal, ptr_bits_));
      for (size_t i = 0; i < rnames.size(); ++i) {
        init_state.local_mem = write_array_le(
            init_state.local_mem, ctx_.bv_val(kStatePtrVal + i * ptr_bytes_, ptr_bits_), input_regs_.at(rnames[i]));
      }
    } else {
      for (unsigned i = 0; i < F.arg_size(); ++i) {
        const auto* arg = F.getArg(i);
        std::string key = (arg_keys && i < arg_keys->size()) ? (*arg_keys)[i] : arg->getName().str();
        unsigned bw = type_bw(arg->getType());
        if (input_regs_.contains(key)) {
          z3::expr reg_e = input_regs_.at(key);
          if (reg_e.get_sort().bv_size() != bw) {
            reg_e = bw < reg_e.get_sort().bv_size() ? reg_e.extract(bw - 1, 0)
                                                    : z3::zext(reg_e, bw - reg_e.get_sort().bv_size());
          }
          init_state.env.emplace(arg, reg_e);
          input_args_.try_emplace(key, reg_e);
        } else {
          std::string sym_name = (arg_keys && i < arg_keys->size()) ? (*arg_keys)[i] : ("arg_" + std::to_string(i));
          z3::expr arg_e = ctx_.bv_const(sym_name.c_str(), bw);
          init_state.env.emplace(arg, arg_e);
          input_args_.try_emplace(sym_name, arg_e);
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
      z3::expr edge_cond;
      SymState state;
    };

    uint32_t passes = has_back_edge ? std::max<uint32_t>(1, max_loop_iters) : 1;
    std::unordered_map<const llvm::BasicBlock*, std::vector<IncomingEdge>> pending_in;
    pending_in[&F.getEntryBlock()].push_back({nullptr, ctx_.bool_val(true), std::move(init_state)});

    struct ReturnExit {
      z3::expr cond;
      z3::expr val;
      z3::expr local_mem;
      z3::expr ram_mem;
    };
    std::vector<ReturnExit> returns;

    auto eval_value = [&](const SymState& st, const llvm::Value* v) -> z3::expr {
      if (auto it = st.env.find(v); it != st.env.end()) return it->second;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return bv_from_apint(ci->getValue());
      if (llvm::isa<llvm::PoisonValue>(v)) {
        return fresh_unsound_bv("poison", v->getType(), "Poison value encountered in Z3Translator");
      }
      if (llvm::isa<llvm::UndefValue>(v)) {
        unsigned bw = type_bw(v->getType());
        std::string nm = "undef_" + std::to_string(next_undef_id_++);
        return ctx_.bv_const(nm.c_str(), bw);
      }
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
        if ((ce->getOpcode() == llvm::Instruction::IntToPtr || ce->getOpcode() == llvm::Instruction::PtrToInt) &&
            !ce->getType()->isVectorTy()) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
            unsigned dst_bw = type_bw(ce->getType());
            return bv_from_apint(ci->getValue().zextOrTrunc(dst_bw));
          }
        }
      }
      return fresh_unsound_bv("unsupported_val", v->getType(), "Unsupported LLVM value/ConstantExpr in Z3Translator");
    };

    auto merge_incoming = [&](const llvm::BasicBlock* bb, const std::vector<IncomingEdge>& edges) -> SymState {
      if (edges.size() == 1) {
        SymState merged = edges[0].state;
        merged.reach = edges[0].edge_cond.simplify();
        for (const auto& phi : bb->phis()) {
          if (edges[0].pred) {
            merged.env.insert_or_assign(&phi, eval_value(edges[0].state, phi.getIncomingValueForBlock(edges[0].pred)));
          }
        }
        return merged;
      }

      z3::expr reach_or = edges[0].edge_cond;
      for (size_t i = 1; i < edges.size(); ++i) {
        reach_or = reach_or || edges[i].edge_cond;
      }

      z3::expr lmem = edges.back().state.local_mem;
      z3::expr rmem = edges.back().state.ram_mem;
      for (int i = static_cast<int>(edges.size()) - 2; i >= 0; --i) {
        if (!z3::eq(edges[i].state.local_mem, lmem)) {
          lmem = z3::ite(edges[i].edge_cond, edges[i].state.local_mem, lmem);
        }
        if (!z3::eq(edges[i].state.ram_mem, rmem)) {
          rmem = z3::ite(edges[i].edge_cond, edges[i].state.ram_mem, rmem);
        }
      }

      SymState merged(ctx_, reach_or.simplify(), std::move(lmem), std::move(rmem));

      // Merge all SSA values present in incoming environments
      std::unordered_set<const llvm::Value*> keys;
      for (const auto& e : edges) {
        for (const auto& [k, _] : e.state.env)
          keys.insert(k);
      }
      for (const llvm::Value* k : keys) {
        std::optional<z3::expr> acc;
        for (int i = static_cast<int>(edges.size()) - 1; i >= 0; --i) {
          auto it = edges[i].state.env.find(k);
          if (it == edges[i].state.env.end()) continue;
          if (!acc) {
            acc = it->second;
          } else if (!z3::eq(it->second, *acc)) {
            acc = z3::ite(edges[i].edge_cond, it->second, *acc);
          }
        }
        if (acc) merged.env.emplace(k, std::move(*acc));
      }

      // Evaluate PHINodes in `bb`
      for (const auto& phi : bb->phis()) {
        std::optional<z3::expr> pval;
        for (int i = static_cast<int>(edges.size()) - 1; i >= 0; --i) {
          if (!edges[i].pred) continue;
          int idx = phi.getBasicBlockIndex(edges[i].pred);
          if (idx < 0) continue;
          z3::expr v = eval_value(edges[i].state, phi.getIncomingValue(idx));
          if (!pval) {
            pval = v;
          } else if (!z3::eq(v, *pval)) {
            pval = z3::ite(edges[i].edge_cond, v, *pval);
          }
        }
        if (pval) merged.env.insert_or_assign(&phi, std::move(*pval));
      }
      return merged;
    };

    for (uint32_t iter = 0; iter < passes; ++iter) {
      std::unordered_map<const llvm::BasicBlock*, std::vector<IncomingEdge>> next_iter_backedges;

      for (const llvm::BasicBlock* bb : rpo_blocks) {
        auto in_it = pending_in.find(bb);
        if (in_it == pending_in.end() || in_it->second.empty()) continue;
        std::vector<IncomingEdge> edges = std::move(in_it->second);
        pending_in.erase(in_it);

        SymState st = merge_incoming(bb, edges);

        auto push_edge = [&](const llvm::BasicBlock* succ, const z3::expr& cond, const SymState& cur_st) {
          z3::expr full_c = (cur_st.reach && cond).simplify();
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

        for (const auto& I : *bb) {
          if (llvm::isa<llvm::PHINode>(&I)) continue;

          if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
            st.env.insert_or_assign(&I, ctx_.bv_val(alloca_addrs.at(ai), ptr_bits_));
            continue;
          }

          if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I)) {
            if (gep->getType()->isVectorTy()) {
              st.env.insert_or_assign(
                  &I, fresh_unsound_bv("unsupported_gep", gep->getType(), "Vector GEP not supported in Z3Translator"));
              continue;
            }
            z3::expr base = eval_value(st, gep->getPointerOperand());
            llvm::APInt const_off(ptr_bits_, 0);
            if (gep->accumulateConstantOffset(dl, const_off)) {
              st.env.insert_or_assign(&I, base + bv_from_apint(const_off));
            } else {
              z3::expr acc = base;
              llvm::Type* cur_ty = gep->getSourceElementType();
              for (unsigned op_i = 1; op_i < gep->getNumOperands(); ++op_i) {
                z3::expr idx = eval_value(st, gep->getOperand(op_i));
                unsigned ibw = idx.get_sort().bv_size();
                if (ibw < ptr_bits_) idx = z3::sext(idx, ptr_bits_ - ibw);
                if (ibw > ptr_bits_) idx = idx.extract(ptr_bits_ - 1, 0);
                if (op_i == 1) {
                  uint64_t elem_sz = dl.getTypeAllocSize(cur_ty);
                  acc = acc + idx * ctx_.bv_val(elem_sz, ptr_bits_);
                } else if (auto* arr_ty = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
                  cur_ty = arr_ty->getElementType();
                  uint64_t elem_sz = dl.getTypeAllocSize(cur_ty);
                  acc = acc + idx * ctx_.bv_val(elem_sz, ptr_bits_);
                }
              }
              st.env.insert_or_assign(&I, acc);
            }
            continue;
          }

          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            unsigned bw = type_bw(li->getType());
            if (li->isVolatile() || li->isAtomic()) {
              st.env.insert_or_assign(&I, fresh_unsound_bv("volatile_load", li->getType(),
                                                           "Volatile/atomic load not supported in Z3Translator"));
              continue;
            }
            z3::expr ptr_e = eval_value(st, li->getPointerOperand()).simplify();
            if (li->getPointerAddressSpace() == kTargetAS) {
              const bool ram_unmodified = z3::eq(st.ram_mem, initial_ram_);
              const unsigned byte_sz = bit_width_to_byte_size(bw);

              // Seed initial_ram_ for Constant-overlay addresses referenced by a ConstantInt or SelectInst tree.
              std::function<void(const llvm::Value*, int)> seed_const_select_addrs = [&](const llvm::Value* pop,
                                                                                         int depth) {
                if (!overlay_ || depth > 8) return;
                const llvm::Value* cur = pop;
                if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
                  cur = itp->getOperand(0);
                } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
                  if (ce->getOpcode() == llvm::Instruction::IntToPtr) cur = ce->getOperand(0);
                }
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
                  if (ci->getBitWidth() <= 64) {
                    seed_const_overlay_range(static_cast<VA>(ci->getZExtValue()), byte_sz);
                  }
                  return;
                }
                if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
                  seed_const_select_addrs(sel->getTrueValue(), depth + 1);
                  seed_const_select_addrs(sel->getFalseValue(), depth + 1);
                }
              };

              // Recursive helper for ConstantInt and SelectInst-of-ConstantInt VAs when st.ram_mem is unmodified.
              std::function<std::optional<z3::expr>(const llvm::Value*, int)> eval_const_select_load =
                  [&](const llvm::Value* pop, int depth) -> std::optional<z3::expr> {
                if (!overlay_ || depth > 8) return std::nullopt;
                const llvm::Value* cur = pop;
                if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(cur)) {
                  cur = itp->getOperand(0);
                } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
                  if (ce->getOpcode() == llvm::Instruction::IntToPtr) cur = ce->getOperand(0);
                }
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cur)) {
                  if (ci->getBitWidth() <= 64) {
                    if (auto cval = overlay_->read_const_uint(ci->getZExtValue(), byte_sz)) {
                      return ctx_.bv_val(*cval, bw);
                    }
                  }
                  return std::nullopt;
                }
                if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(cur)) {
                  auto tv = eval_const_select_load(sel->getTrueValue(), depth + 1);
                  auto fv = eval_const_select_load(sel->getFalseValue(), depth + 1);
                  if (tv && fv) {
                    z3::expr cond_e = eval_value(st, sel->getCondition());
                    return z3::ite(cond_e == ctx_.bv_val(1, 1), *tv, *fv).simplify();
                  }
                }
                return std::nullopt;
              };

              uint64_t const_va = 0;
              if (overlay_ && (bw == 8 || bw == 16 || bw == 32 || bw == 64)) {
                if (ptr_e.is_numeral_u64(const_va)) {
                  seed_const_overlay_range(const_va, byte_sz);
                  if (ram_unmodified) {
                    if (auto cval = overlay_->read_const_uint(const_va, byte_sz)) {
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
                    for (int k = 0; k < 64; ++k) {
                      VA entry_va = *base_va + static_cast<VA>(k) * byte_sz;
                      seed_const_overlay_range(entry_va, byte_sz);
                    }
                    if (ram_unmodified) {
                      z3::expr acc = read_array_le(st.ram_mem, ptr_e, bw);
                      for (int k = 63; k >= 0; --k) {
                        VA entry_va = *base_va + static_cast<VA>(k) * byte_sz;
                        if (auto entry_val = overlay_->read_const_uint(entry_va, byte_sz)) {
                          acc = z3::ite(ptr_e == ctx_.bv_val(entry_va, ptr_bits_), ctx_.bv_val(*entry_val, bw), acc);
                        }
                      }
                      st.env.insert_or_assign(&I, acc.simplify());
                      continue;
                    }
                  }
                }
              }
              st.env.insert_or_assign(&I, read_array_le(st.ram_mem, ptr_e, bw));
            } else {
              st.env.insert_or_assign(&I, read_array_le(st.local_mem, ptr_e, bw));
            }
            continue;
          }

          if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
            if (si->isVolatile() || si->isAtomic()) {
              out.sound = false;
              if (out.unsound_reason.empty()) {
                out.unsound_reason = "Volatile/atomic store not supported in Z3Translator";
              }
            }
            z3::expr val_e = eval_value(st, si->getValueOperand());
            z3::expr ptr_e = eval_value(st, si->getPointerOperand()).simplify();
            if (si->getPointerAddressSpace() == kTargetAS) {
              uint64_t store_va = 0;
              if (overlay_ && ptr_e.is_numeral_u64(store_va)) {
                seed_const_overlay_range(store_va, bit_width_to_byte_size(val_e.get_sort().bv_size()));
              }
              st.ram_mem = write_array_le(st.ram_mem, ptr_e, val_e);
            } else {
              st.local_mem = write_array_le(st.local_mem, ptr_e, val_e);
            }
            continue;
          }

          if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
            if (!bo->getType()->isIntegerTy()) {
              st.env.insert_or_assign(
                  &I, fresh_unsound_bv("unsupported_binop", bo->getType(),
                                       std::string("Unsupported non-integer BinaryOperator in Z3Translator: ") +
                                           bo->getOpcodeName()));
              continue;
            }
            z3::expr a = eval_value(st, bo->getOperand(0));
            z3::expr b = eval_value(st, bo->getOperand(1));
            unsigned bw = a.get_sort().bv_size();
            auto record_ub_op = [&](const z3::expr& defined, const z3::expr& total_res) -> z3::expr {
              z3::expr ub_cond = (st.reach && !defined).simplify();
              if (!ub_cond.is_false()) {
                out.ub_triggered = (out.ub_triggered || ub_cond).simplify();
              }
              std::string nm = "ub_" + std::to_string(next_undef_id_++);
              return z3::ite(defined, total_res, ctx_.bv_const(nm.c_str(), bw));
            };
            z3::expr r(ctx_);
            switch (bo->getOpcode()) {
              case llvm::Instruction::Add:
                r = a + b;
                break;
              case llvm::Instruction::Sub:
                r = a - b;
                break;
              case llvm::Instruction::Mul:
                r = a * b;
                break;
              case llvm::Instruction::UDiv:
                r = record_ub_op(b != ctx_.bv_val(0, bw), z3::udiv(a, b));
                break;
              case llvm::Instruction::SDiv: {
                z3::expr smin = bv_from_apint(llvm::APInt::getSignedMinValue(bw));
                z3::expr neg1 = bv_from_apint(llvm::APInt::getAllOnes(bw));
                z3::expr defined = (b != ctx_.bv_val(0, bw)) && !(a == smin && b == neg1);
                r = record_ub_op(defined, a / b);
                break;
              }
              case llvm::Instruction::URem:
                r = record_ub_op(b != ctx_.bv_val(0, bw), z3::urem(a, b));
                break;
              case llvm::Instruction::SRem: {
                z3::expr smin = bv_from_apint(llvm::APInt::getSignedMinValue(bw));
                z3::expr neg1 = bv_from_apint(llvm::APInt::getAllOnes(bw));
                z3::expr defined = (b != ctx_.bv_val(0, bw)) && !(a == smin && b == neg1);
                r = record_ub_op(defined, z3::srem(a, b));
                break;
              }
              case llvm::Instruction::Shl:
                r = record_ub_op(z3::ult(b, bv_from_apint(llvm::APInt(bw, bw))), z3::shl(a, b));
                break;
              case llvm::Instruction::LShr:
                r = record_ub_op(z3::ult(b, bv_from_apint(llvm::APInt(bw, bw))), z3::lshr(a, b));
                break;
              case llvm::Instruction::AShr:
                r = record_ub_op(z3::ult(b, bv_from_apint(llvm::APInt(bw, bw))), z3::ashr(a, b));
                break;
              case llvm::Instruction::And:
                r = a & b;
                break;
              case llvm::Instruction::Or:
                r = a | b;
                break;
              case llvm::Instruction::Xor:
                r = a ^ b;
                break;
              default:
                r = fresh_unsound_bv("unsupported_binop", bo->getType(),
                                     std::string("Unsupported BinaryOperator in Z3Translator: ") + bo->getOpcodeName());
                break;
            }
            st.env.insert_or_assign(&I, r);
            continue;
          }

          if (auto* ci = llvm::dyn_cast<llvm::CastInst>(&I)) {
            auto opc = ci->getOpcode();
            const llvm::Type* src_ty = ci->getSrcTy();
            const llvm::Type* dst_ty = ci->getDestTy();
            const auto src_bits_opt = fixed_type_bits(src_ty, ptr_bits_);
            const auto dst_bits_opt = fixed_type_bits(dst_ty, ptr_bits_);
            const bool is_supported_cast =
                src_bits_opt && dst_bits_opt &&
                (((opc == llvm::Instruction::Trunc || opc == llvm::Instruction::ZExt ||
                   opc == llvm::Instruction::SExt) &&
                  src_ty->isIntegerTy() && dst_ty->isIntegerTy()) ||
                 (opc == llvm::Instruction::PtrToInt && src_ty->isPointerTy() && dst_ty->isIntegerTy()) ||
                 (opc == llvm::Instruction::IntToPtr && src_ty->isIntegerTy() && dst_ty->isPointerTy()) ||
                 (opc == llvm::Instruction::BitCast && *src_bits_opt == *dst_bits_opt));
            if (!is_supported_cast) {
              st.env.insert_or_assign(
                  &I, fresh_unsound_bv("unsupported_cast", dst_ty,
                                       std::string("Unsupported CastInst in Z3Translator: ") + ci->getOpcodeName()));
              continue;
            }
            z3::expr s = eval_value(st, ci->getOperand(0));
            unsigned sbw = s.get_sort().bv_size();
            unsigned dbw = *dst_bits_opt;
            z3::expr r = s;
            if (opc == llvm::Instruction::Trunc && dbw < sbw) {
              r = s.extract(dbw - 1, 0);
            } else if (opc == llvm::Instruction::ZExt && dbw > sbw) {
              r = z3::zext(s, dbw - sbw);
            } else if (opc == llvm::Instruction::SExt && dbw > sbw) {
              r = z3::sext(s, dbw - sbw);
            } else if (dbw < sbw) {
              r = s.extract(dbw - 1, 0);
            } else if (dbw > sbw) {
              r = z3::zext(s, dbw - sbw);
            }
            st.env.insert_or_assign(&I, r);
            continue;
          }

          if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
            if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntOrPtrTy()) {
              st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_icmp", ic->getType(),
                                                           "Vector/non-scalar ICmpInst not supported in Z3Translator"));
              continue;
            }
            z3::expr a = eval_value(st, ic->getOperand(0));
            z3::expr b = eval_value(st, ic->getOperand(1));
            z3::expr cond_b(ctx_);
            bool pred_ok = true;
            switch (ic->getPredicate()) {
              case llvm::CmpInst::ICMP_EQ:
                cond_b = (a == b);
                break;
              case llvm::CmpInst::ICMP_NE:
                cond_b = (a != b);
                break;
              case llvm::CmpInst::ICMP_UGT:
                cond_b = z3::ugt(a, b);
                break;
              case llvm::CmpInst::ICMP_UGE:
                cond_b = z3::uge(a, b);
                break;
              case llvm::CmpInst::ICMP_ULT:
                cond_b = z3::ult(a, b);
                break;
              case llvm::CmpInst::ICMP_ULE:
                cond_b = z3::ule(a, b);
                break;
              case llvm::CmpInst::ICMP_SGT:
                cond_b = (a > b);
                break;
              case llvm::CmpInst::ICMP_SGE:
                cond_b = (a >= b);
                break;
              case llvm::CmpInst::ICMP_SLT:
                cond_b = (a < b);
                break;
              case llvm::CmpInst::ICMP_SLE:
                cond_b = (a <= b);
                break;
              default:
                pred_ok = false;
                break;
            }
            if (!pred_ok) {
              st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_icmp", ic->getType(),
                                                           "Unsupported ICmp predicate in Z3Translator"));
              continue;
            }
            st.env.insert_or_assign(&I, z3::ite(cond_b, ctx_.bv_val(1, 1), ctx_.bv_val(0, 1)));
            continue;
          }

          if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
            if (!sel->getCondition()->getType()->isIntegerTy(1)) {
              st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_select", sel->getType(),
                                                           "Vector SelectInst not supported in Z3Translator"));
              continue;
            }
            z3::expr c = eval_value(st, sel->getCondition());
            z3::expr tv = eval_value(st, sel->getTrueValue());
            z3::expr fv = eval_value(st, sel->getFalseValue());
            st.env.insert_or_assign(&I, z3::ite(c == ctx_.bv_val(1, 1), tv, fv));
            continue;
          }

          if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
            if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand())) {
              if (ev->getNumIndices() == 1 && ev->getType()->isIntegerTy() && intr->arg_size() >= 2 &&
                  intr->getArgOperand(0)->getType()->isIntegerTy()) {
                z3::expr a = eval_value(st, intr->getArgOperand(0));
                z3::expr b = eval_value(st, intr->getArgOperand(1));
                unsigned idx = ev->getIndices()[0];
                if (idx == 0) {
                  switch (intr->getIntrinsicID()) {
                    case llvm::Intrinsic::uadd_with_overflow:
                    case llvm::Intrinsic::sadd_with_overflow:
                      st.env.insert_or_assign(&I, a + b);
                      break;
                    case llvm::Intrinsic::usub_with_overflow:
                    case llvm::Intrinsic::ssub_with_overflow:
                      st.env.insert_or_assign(&I, a - b);
                      break;
                    case llvm::Intrinsic::umul_with_overflow:
                    case llvm::Intrinsic::smul_with_overflow:
                      st.env.insert_or_assign(&I, a * b);
                      break;
                    default:
                      st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_ovf", ev->getType(),
                                                                   "Unsupported overflow intrinsic in Z3Translator"));
                      break;
                  }
                } else {
                  z3::expr ov_b = ctx_.bool_val(false);
                  bool known = true;
                  switch (intr->getIntrinsicID()) {
                    case llvm::Intrinsic::uadd_with_overflow:
                      ov_b = !z3::bvadd_no_overflow(a, b, /*is_signed=*/false);
                      break;
                    case llvm::Intrinsic::sadd_with_overflow:
                      ov_b = !z3::bvadd_no_overflow(a, b, /*is_signed=*/true) || !z3::bvadd_no_underflow(a, b);
                      break;
                    case llvm::Intrinsic::usub_with_overflow:
                      ov_b = !z3::bvsub_no_underflow(a, b, /*is_signed=*/false);
                      break;
                    case llvm::Intrinsic::ssub_with_overflow:
                      ov_b = !z3::bvsub_no_overflow(a, b) || !z3::bvsub_no_underflow(a, b, /*is_signed=*/true);
                      break;
                    case llvm::Intrinsic::umul_with_overflow:
                      ov_b = !z3::bvmul_no_overflow(a, b, /*is_signed=*/false);
                      break;
                    case llvm::Intrinsic::smul_with_overflow:
                      ov_b = !z3::bvmul_no_overflow(a, b, /*is_signed=*/true) || !z3::bvmul_no_underflow(a, b);
                      break;
                    default:
                      known = false;
                      break;
                  }
                  if (known) {
                    st.env.insert_or_assign(&I, z3::ite(ov_b, ctx_.bv_val(1, 1), ctx_.bv_val(0, 1)));
                  } else {
                    st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_ovf", ev->getType(),
                                                                 "Unsupported overflow intrinsic in Z3Translator"));
                  }
                }
                continue;
              }
            }
          }

          if (auto* call = llvm::dyn_cast<llvm::CallBase>(&I)) {
            if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
              if (intr->getType()->isStructTy()) continue;
              if (intr->getIntrinsicID() == llvm::Intrinsic::memset) {
                if (intr->arg_size() >= 3 && intr->getArgOperand(0)->getType()->getPointerAddressSpace() == 0) {
                  z3::expr dst = eval_value(st, intr->getArgOperand(0));
                  z3::expr fill = eval_value(st, intr->getArgOperand(1));
                  if (fill.get_sort().bv_size() != 8) {
                    fill = (fill.get_sort().bv_size() > 8) ? fill.extract(7, 0)
                                                           : z3::zext(fill, 8 - fill.get_sort().bv_size());
                  }
                  auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(intr->getArgOperand(2));
                  if (len_ci && len_ci->getValue().getActiveBits() <= 64 && len_ci->getZExtValue() <= 64) {
                    uint64_t len = len_ci->getZExtValue();
                    for (uint64_t b = 0; b < len; ++b) {
                      z3::expr off_addr = (b == 0) ? dst : (dst + ctx_.bv_val(b, ptr_bits_));
                      st.local_mem = z3::store(st.local_mem, off_addr, fill);
                    }
                  } else {
                    z3::expr len_e = eval_value(st, intr->getArgOperand(2));
                    if (len_e.get_sort().bv_size() != ptr_bits_) {
                      len_e = (len_e.get_sort().bv_size() > ptr_bits_)
                                  ? len_e.extract(ptr_bits_ - 1, 0)
                                  : z3::zext(len_e, ptr_bits_ - len_e.get_sort().bv_size());
                    }
                    z3::expr idx = ctx_.bv_const("__memset_idx", ptr_bits_);
                    z3::expr in_range = z3::ult(idx - dst, len_e);
                    st.local_mem = z3::lambda(idx, z3::ite(in_range, fill, z3::select(st.local_mem, idx)));
                  }
                  continue;
                }
              }
              if (intr->getIntrinsicID() == llvm::Intrinsic::addressofreturnaddress) {
                st.env.insert_or_assign(&I, ctx_.bv_val(uint64_t{0x7FFF0000ULL}, ptr_bits_));
                continue;
              }
              if (intr->arg_size() > 0 && intr->getType()->isIntegerTy() &&
                  intr->getArgOperand(0)->getType()->isIntegerTy()) {
                z3::expr a = eval_value(st, intr->getArgOperand(0));
                unsigned bw = a.get_sort().bv_size();
                if (intr->getIntrinsicID() == llvm::Intrinsic::ctpop) {
                  z3::expr sum = ctx_.bv_val(0, bw);
                  for (unsigned k = 0; k < bw; ++k) {
                    sum = sum + z3::zext(a.extract(k, k), bw - 1);
                  }
                  st.env.insert_or_assign(&I, sum);
                  continue;
                }
                if (intr->getIntrinsicID() == llvm::Intrinsic::bswap && (bw % 16 == 0)) {
                  unsigned bytes = bw / 8;
                  z3::expr swp = a.extract(bytes * 8 - 1, (bytes - 1) * 8);
                  for (int b_i = static_cast<int>(bytes) - 2; b_i >= 0; --b_i) {
                    swp = z3::concat(a.extract(b_i * 8 + 7, b_i * 8), swp);
                  }
                  st.env.insert_or_assign(&I, swp);
                  continue;
                }
                if (intr->getIntrinsicID() == llvm::Intrinsic::ctlz) {
                  z3::expr res_lz = ctx_.bv_val(bw, bw);
                  for (unsigned k = 0; k < bw; ++k) {
                    res_lz = z3::ite(a.extract(k, k) == ctx_.bv_val(1, 1), ctx_.bv_val(bw - 1 - k, bw), res_lz);
                  }
                  st.env.insert_or_assign(&I, res_lz);
                  continue;
                }
              }
            }

            if (const auto* callee = call->getCalledFunction()) {
              llvm::StringRef cname = callee->getName();
              if (cname == "karyo.jump_indirect" && call->arg_size() >= 1) {
                z3::expr target_bv = eval_value(st, call->getArgOperand(0));
                VA insn_va = 0;
                if (call->arg_size() >= 2) {
                  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1))) {
                    insn_va = ci->getZExtValue();
                  }
                }
                if (const auto* jmp_ci = llvm::dyn_cast<llvm::CallInst>(call)) {
                  out.indirect_jumps.push_back({jmp_ci, insn_va, bb->getName().str(), st.reach, target_bv});
                }
                continue;
              }

              const bool is_pure_external_uf = cname.starts_with("karyo.intrinsic.entry_reg") ||
                                               cname.starts_with("karyo.intrinsic.clobber_reg") ||
                                               (callee->isDeclaration() && callee->doesNotAccessMemory());
              if (!is_pure_external_uf) {
                if (!callee->isDeclaration()) {
                  mark_unsound("Call to defined helper function not inlined: " + cname.str());
                } else {
                  mark_unsound("Impure external call: " + cname.str());
                }
                if (!callee->doesNotAccessMemory() && !callee->onlyReadsMemory()) {
                  st.ram_mem = ctx_.constant(("ram_postcall_" + std::to_string(next_undef_id_++)).c_str(),
                                             ctx_.array_sort(ctx_.bv_sort(ptr_bits_), ctx_.bv_sort(8)));
                }
              }
              if (call->getType()->isIntegerTy()) {
                unsigned rbw = call->getType()->getIntegerBitWidth();
                if (!is_pure_external_uf) {
                  std::string nm = "call_ret_" + std::to_string(next_undef_id_++);
                  st.env.insert_or_assign(&I, ctx_.bv_const(nm.c_str(), rbw));
                  continue;
                }
                z3::sort_vector domain(ctx_);
                z3::expr_vector args(ctx_);
                std::string uf_name = cname.str() + "__r" + std::to_string(rbw);
                for (unsigned k = 0; k < call->arg_size(); ++k) {
                  z3::expr av = eval_value(st, call->getArgOperand(k));
                  domain.push_back(av.get_sort());
                  args.push_back(av);
                  uf_name += "_" + std::to_string(av.get_sort().bv_size());
                }
                z3::func_decl uf = ctx_.function(uf_name.c_str(), domain, ctx_.bv_sort(rbw));
                st.env.insert_or_assign(&I, uf(args));
                continue;
              }
              if (!call->getType()->isVoidTy()) {
                st.env.insert_or_assign(
                    &I, fresh_unsound_bv("unsupported_call", call->getType(),
                                         "Unsupported non-integer call return type in Z3Translator: " + cname.str()));
                continue;
              }
            } else {
              out.sound = false;
              out.unsound_reason = "Indirect call not supported in Z3Translator";
              st.ram_mem = ctx_.constant(("ram_postcall_" + std::to_string(next_undef_id_++)).c_str(),
                                         ctx_.array_sort(ctx_.bv_sort(ptr_bits_), ctx_.bv_sort(8)));
              if (!call->getType()->isVoidTy()) {
                st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_icall", call->getType(),
                                                             "Indirect call not supported in Z3Translator"));
              }
            }
            continue;
          }

          if (auto* br = llvm::dyn_cast<llvm::BranchInst>(&I)) {
            if (br->isUnconditional()) {
              push_edge(br->getSuccessor(0), ctx_.bool_val(true), st);
            } else {
              z3::expr cv = eval_value(st, br->getCondition());
              z3::expr cb = (cv == ctx_.bv_val(1, 1)).simplify();
              push_edge(br->getSuccessor(0), cb, st);
              push_edge(br->getSuccessor(1), !cb, st);
            }
            break;
          }

          if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(&I)) {
            z3::expr cv = eval_value(st, sw->getCondition());
            z3::expr any_case = ctx_.bool_val(false);
            for (const auto& cs : sw->cases()) {
              z3::expr k = bv_from_apint(cs.getCaseValue()->getValue());
              z3::expr m = (cv == k);
              any_case = any_case || m;
              push_edge(cs.getCaseSuccessor(), m, st);
            }
            push_edge(sw->getDefaultDest(), !any_case, st);
            break;
          }

          if (auto* ret = llvm::dyn_cast<llvm::ReturnInst>(&I)) {
            z3::expr rv = ret->getReturnValue() ? eval_value(st, ret->getReturnValue()) : ctx_.bv_val(0, ptr_bits_);
            returns.push_back({st.reach, rv, st.local_mem, st.ram_mem});
            break;
          }

          if (!llvm::isa<llvm::UnreachableInst>(&I)) {
            std::string reason = std::string("Unsupported instruction in Z3Translator: ") + I.getOpcodeName();
            if (!I.getType()->isVoidTy()) {
              st.env.insert_or_assign(&I, fresh_unsound_bv("unsupported_inst", I.getType(), reason));
            } else {
              mark_unsound(reason);
            }
          }
        }
      }

      pending_in = std::move(next_iter_backedges);
      if (pending_in.empty()) break;
    }

    if (returns.empty()) {
      out.ret_expr = ctx_.bv_val(0, ptr_bits_);
      out.ram_mem = initial_ram_;
      out.returned = ctx_.bool_val(false);
    } else {
      z3::expr acc_ret = returns.back().val;
      z3::expr acc_lmem = returns.back().local_mem;
      z3::expr acc_rmem = returns.back().ram_mem;
      z3::expr any_ret = returns.back().cond;
      for (int i = static_cast<int>(returns.size()) - 2; i >= 0; --i) {
        acc_ret = z3::ite(returns[i].cond, returns[i].val, acc_ret);
        acc_lmem = z3::ite(returns[i].cond, returns[i].local_mem, acc_lmem);
        acc_rmem = z3::ite(returns[i].cond, returns[i].ram_mem, acc_rmem);
        any_ret = any_ret || returns[i].cond;
      }
      out.ret_expr = acc_ret.simplify();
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

 private:
  void seed_const_overlay_range(VA va, size_t n) {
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

  z3::context& ctx_;
  Arch arch_;
  uint32_t ptr_bits_;
  uint32_t ptr_bytes_;
  const OverlayMap* overlay_;
  z3::expr initial_ram_;
  std::map<VA, uint8_t> seeded_ram_bytes_;
  std::map<std::string, z3::expr> input_regs_;
  std::map<std::string, z3::expr> input_args_;
  uint64_t next_undef_id_ = 0;
};

}  // namespace

// ============================================================================
// Public Z3Engine API
// ============================================================================

EquivResult Z3Engine::verify_equiv(const LiftedModule& mod_a, const LiftedModule& mod_b, const EquivOptions& opts) {
  EquivResult result;
  if (mod_a.arch() != mod_b.arch()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Architecture mismatch between modules";
    return result;
  }

  std::string entry_err;
  auto [fa, fb] = select_entry_pair(mod_a.module(), mod_b.module(), &entry_err);
  if (!fa || !fb) {
    result.status = EquivStatus::Unknown;
    result.reason = entry_err.empty() ? "Missing function definition in module" : std::move(entry_err);
    return result;
  }

  const Arch arch = mod_a.arch();
  const uint32_t ptr_bits = arch_ptr_size(arch) * 8;
  const bool raw_a = is_raw_state_func(*fa, arch);
  const bool raw_b = is_raw_state_func(*fb, arch);
  if (raw_a != raw_b) {
    result.status = EquivStatus::Unknown;
    result.reason = "Function ABI mode mismatch between modules";
    return result;
  }
  if (fa->isVarArg() != fb->isVarArg()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Variadic signature mismatch between functions";
    return result;
  }
  if (fa->getCallingConv() != fb->getCallingConv()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Calling convention mismatch between functions";
    return result;
  }
  if (fa->arg_size() != fb->arg_size()) {
    result.status = EquivStatus::Unknown;
    result.reason = "Argument count mismatch between functions";
    return result;
  }
  for (unsigned i = 0; i < fa->arg_size(); ++i) {
    if (!llvm_types_compatible(fa->getArg(i)->getType(), fb->getArg(i)->getType())) {
      result.status = EquivStatus::Unknown;
      result.reason = "Argument type/width mismatch between functions";
      return result;
    }
  }
  if (!llvm_types_compatible(fa->getReturnType(), fb->getReturnType())) {
    result.status = EquivStatus::Unknown;
    result.reason = "Return types differ between functions";
    return result;
  }

  const bool raw_abi = raw_a;
  const auto rnames = state_reg_names(arch);
  std::unordered_set<std::string> reg_set(rnames.begin(), rnames.end());
  std::vector<std::string> arg_keys;
  if (!raw_abi) {
    arg_keys.reserve(fa->arg_size());
    for (unsigned i = 0; i < fa->arg_size(); ++i) {
      std::string na = fa->getArg(i)->getName().str();
      std::string nb = fb->getArg(i)->getName().str();
      if (reg_set.contains(na) && (nb == na || !reg_set.contains(nb))) {
        arg_keys.push_back(na);
      } else if (reg_set.contains(nb) && !reg_set.contains(na)) {
        arg_keys.push_back(nb);
      } else {
        arg_keys.push_back("arg_" + std::to_string(i));
      }
    }
  }

  // Stage 1: Fast Concrete Fuzz-Then-Prove
  if (opts.fuzz_rounds > 0) {
    static constexpr std::array<uint64_t, 12> kEdgeVals = {
        0ULL,
        1ULL,
        2ULL,
        0xFFFFFFFFULL,
        0x7FFFFFFFULL,
        0x80000000ULL,
        0xFFFFFFFFFFFFFFFFULL,
        0x7FFFFFFFFFFFFFFFULL,
        0x8000000000000000ULL,
        0x5555555555555555ULL,
        0xAAAAAAAAAAAAAAAAULL,
        42ULL,
    };
    std::mt19937_64 rng(0xC0FFEE123456789ULL);
    bool all_concrete_ran = true;
    uint32_t completed_rounds = 0;

    for (uint32_t r = 0; r < opts.fuzz_rounds; ++r) {
      std::map<std::string, uint64_t> vec;
      if (raw_abi) {
        for (size_t i = 0; i < rnames.size(); ++i) {
          uint64_t v = (r < kEdgeVals.size()) ? kEdgeVals[(r + i) % kEdgeVals.size()] : rng();
          if (arch == Arch::X86) v &= 0xFFFFFFFFULL;
          vec[rnames[i]] = v;
        }
        // Specifically exercise rdx == 0 and rcx == rdx on early rounds
        if (r == 1 && vec.contains("rdx")) vec["rdx"] = 0;
        if (r == 2 && vec.contains("rcx") && vec.contains("rdx")) vec["rdx"] = vec["rcx"];
      } else {
        for (size_t i = 0; i < arg_keys.size(); ++i) {
          uint64_t v = (r < kEdgeVals.size()) ? kEdgeVals[(r + i) % kEdgeVals.size()] : rng();
          const llvm::Type* aty = fa->getArg(static_cast<unsigned>(i))->getType();
          if (auto bw = fixed_type_bits(aty, ptr_bits); bw && *bw < 64) {
            v &= ((1ULL << *bw) - 1ULL);
          }
          vec[arg_keys[i]] = v;
        }
        if (r == 1 && arg_keys.size() >= 2) vec[arg_keys[1]] = 0;
        if (r == 2 && arg_keys.size() >= 2) {
          uint64_t v0 = vec[arg_keys[0]];
          const llvm::Type* aty1 = fa->getArg(1)->getType();
          if (auto bw1 = fixed_type_bits(aty1, ptr_bits); bw1 && *bw1 < 64) {
            v0 &= ((1ULL << *bw1) - 1ULL);
          }
          vec[arg_keys[1]] = v0;
        }
      }

      auto ra = eval_concrete_function(*fa, arch, vec, opts.overlay, raw_abi ? nullptr : &arg_keys);
      auto rb = eval_concrete_function(*fb, arch, vec, opts.overlay, raw_abi ? nullptr : &arg_keys);
      if (!ra.ok || !rb.ok) {
        all_concrete_ran = false;
        break;
      }

      bool mismatch = (ra.ret_val != rb.ret_val) || (ra.state_out != rb.state_out);
      if (!mismatch && ra.target_writes != rb.target_writes) {
        bool inconclusive = false;
        auto check_addr = [&](uint64_t addr) {
          std::optional<uint8_t> ba;
          if (auto it = ra.target_writes.find(addr); it != ra.target_writes.end()) {
            ba = it->second;
          } else if (opts.overlay) {
            ba = opts.overlay->read_byte(addr);
          }
          std::optional<uint8_t> bb;
          if (auto it = rb.target_writes.find(addr); it != rb.target_writes.end()) {
            bb = it->second;
          } else if (opts.overlay) {
            bb = opts.overlay->read_byte(addr);
          }
          if (!ba || !bb) {
            inconclusive = true;
          } else if (*ba != *bb) {
            mismatch = true;
          }
        };
        for (const auto& [addr, _] : ra.target_writes) {
          check_addr(addr);
          if (mismatch || inconclusive) break;
        }
        if (!mismatch && !inconclusive) {
          for (const auto& [addr, _] : rb.target_writes) {
            if (ra.target_writes.contains(addr)) continue;
            check_addr(addr);
            if (mismatch || inconclusive) break;
          }
        }
        if (inconclusive && !mismatch) {
          all_concrete_ran = false;
          break;
        }
      }
      if (mismatch) {
        result.status = EquivStatus::CounterexampleFound;
        result.equivalent = false;
        result.fuzz_passed = false;
        result.counterexample = std::move(vec);
        result.reason = "Concrete fuzzing found output mismatch";
        return result;
      }
      ++completed_rounds;
    }
    result.fuzz_passed = all_concrete_ran && (completed_rounds > 0);
  }

  // Stage 2: Exact Z3 Bitvector & Array Equivalence Proof
  try {
    z3::context ctx;
    Z3Translator translator(ctx, arch, opts.overlay);

    SymFunctionResult sa = translator.translate(*fa, opts.max_loop_iters, raw_abi ? nullptr : &arg_keys);
    SymFunctionResult sb = translator.translate(*fb, opts.max_loop_iters, raw_abi ? nullptr : &arg_keys);

    if (!sa.sound || !sb.sound) {
      result.status = EquivStatus::Unknown;
      result.equivalent = false;
      std::string why = !sa.sound ? sa.unsound_reason : sb.unsound_reason;
      result.reason = why.empty() ? "Symbolic translation was unsound; cannot prove equivalence" : std::move(why);
      return result;
    }

    z3::solver solver(ctx);
    z3::params p(ctx);
    p.set("timeout", opts.timeout_ms);
    solver.set(p);
    translator.add_ram_init_constraints(solver);

    if (!sa.truncated.is_false() || !sb.truncated.is_false()) {
      solver.push();
      solver.add(sa.truncated || sb.truncated);
      auto tres = solver.check();
      solver.pop();
      if (tres != z3::unsat) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = "Loop unrolling bound exceeded; cannot prove equivalence";
        return result;
      }
    }

    if (!sa.ub_triggered.is_false() || !sb.ub_triggered.is_false()) {
      solver.push();
      solver.add(sa.ub_triggered || sb.ub_triggered);
      auto ub_res = solver.check();
      solver.pop();
      if (ub_res != z3::unsat) {
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = "Undefined behavior (division/remainder/shift) is reachable; cannot prove equivalence";
        return result;
      }
    }

    z3::expr ret_a = sa.ret_expr;
    z3::expr ret_b = sb.ret_expr;
    unsigned bwa = ret_a.get_sort().bv_size();
    unsigned bwb = ret_b.get_sort().bv_size();
    if (bwa < bwb) ret_a = z3::zext(ret_a, bwb - bwa);
    if (bwb < bwa) ret_b = z3::zext(ret_b, bwa - bwb);

    z3::expr diff_cond =
        (sa.returned != sb.returned) || (sa.returned && ((ret_a != ret_b) || (sa.ram_mem != sb.ram_mem)));
    if (raw_abi) {
      for (const auto& [slot_idx, expr_a] : sa.state_out) {
        if (sb.state_out.contains(slot_idx)) {
          diff_cond = diff_cond || (sa.returned && (expr_a != sb.state_out.at(slot_idx)));
        }
      }
    }

    solver.add(diff_cond);

    switch (solver.check()) {
      case z3::unsat:
        result.status = EquivStatus::Proven;
        result.equivalent = true;
        result.reason = "Proven bit-exact equivalent across all inputs by Z3";
        break;
      case z3::sat: {
        result.status = EquivStatus::CounterexampleFound;
        result.equivalent = false;
        z3::model mdl = solver.get_model();
        const auto& sym_inputs = raw_abi ? translator.input_regs() : translator.input_args();
        for (const auto& [nm, sym_v] : sym_inputs) {
          z3::expr mv = mdl.eval(sym_v, /*model_completion=*/true);
          uint64_t cval = 0;
          if (mv.is_numeral_u64(cval)) {
            result.counterexample[nm] = cval;
          }
        }
        result.reason = "Z3 found concrete counterexample";
        break;
      }
      default:
        result.status = EquivStatus::Unknown;
        result.equivalent = false;
        result.reason = "Z3 solver returned unknown / timed out";
        break;
    }
  } catch (const z3::exception& e) {
    result.status = EquivStatus::Unknown;
    result.equivalent = false;
    result.reason = std::string("Z3 exception: ") + e.msg();
  }

  return result;
}

uint32_t Z3Engine::fold_opaque_predicates(LiftedModule& mod, const OverlayMap* overlay, uint32_t timeout_ms,
                                          uint32_t max_loop_iters) {
  llvm::Function* F = find_main_func_mut(mod.module());
  if (!F) return 0;

  try {
    // Sound over-approximate Cone-of-Influence + Dominator-Edge Z3 opaque predicate solver:
    // - Avoids whole-function loop unrolling (which is unsound on >N-iteration CFF loops and
    //   exponentially slow on 200+ block functions).
    // - Models loop PHIs, non-constant loads, and arguments as memoized free bitvectors (with exact
    //   inductive constant-set disjunctions bounded by `max_loop_iters` for loop-carried PHIs),
    //   and conjoins dominating branch-edge conditions proven via
    //   `llvm::DominatorTree::dominates(BasicBlockEdge, BB)`.
    llvm::DominatorTree DT(*F);
    const uint32_t ptr_bits = (mod.arch() == Arch::X86_64) ? 64 : 32;

    z3::context ctx;
    z3::params p(ctx);
    p.set("timeout", std::min<uint32_t>(timeout_ms, 250u));

    std::unordered_map<const llvm::Value*, z3::expr> sym_leaves;
    uint32_t next_sym_id = 0;
    bool saw_poison = false;

    auto bv_from_ap = [&](const llvm::APInt& ap) -> z3::expr {
      unsigned bw = ap.getBitWidth();
      if (bw <= 64) return ctx.bv_val(ap.getZExtValue(), bw);
      llvm::SmallString<64> dec;
      ap.toStringUnsigned(dec, 10);
      return ctx.bv_val(dec.c_str(), bw);
    };

    auto get_leaf_bv = [&](const llvm::Value* v, unsigned bw) -> z3::expr {
      if (llvm::isa<llvm::PoisonValue>(v)) {
        saw_poison = true;
        std::string nm = "op_poison_" + std::to_string(next_sym_id++);
        return ctx.bv_const(nm.c_str(), bw);
      }
      if (llvm::isa<llvm::UndefValue>(v)) {
        std::string nm = "op_undef_" + std::to_string(next_sym_id++);
        return ctx.bv_const(nm.c_str(), bw);
      }
      auto it = sym_leaves.find(v);
      if (it != sym_leaves.end()) return it->second;
      std::string nm = "op_leaf_" + std::to_string(next_sym_id++);
      z3::expr e = ctx.bv_const(nm.c_str(), bw);
      sym_leaves.emplace(v, e);
      return e;
    };

    std::unordered_map<const llvm::Value*, z3::expr> cone_memo;
    std::vector<z3::expr> phi_invariants;
    std::unordered_set<const llvm::PHINode*> constrained_phis;
    z3::expr cone_ub = ctx.bool_val(false);
    bool track_ub = false;

    auto cone_type_bw = [&](const llvm::Type* ty) -> unsigned {
      if (auto bw = fixed_type_bits(ty, ptr_bits)) return *bw;
      saw_poison = true;
      return ptr_bits;
    };

    std::function<z3::expr(const llvm::Value*, int)> eval_cone = [&](const llvm::Value* v, int depth) -> z3::expr {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        return bv_from_ap(ci->getValue());
      }
      if (llvm::isa<llvm::PoisonValue>(v)) {
        saw_poison = true;
        unsigned bw = cone_type_bw(v->getType());
        std::string nm = "op_poison_" + std::to_string(next_sym_id++);
        return ctx.bv_const(nm.c_str(), bw);
      }
      if (llvm::isa<llvm::UndefValue>(v)) {
        unsigned bw = cone_type_bw(v->getType());
        std::string nm = "op_undef_" + std::to_string(next_sym_id++);
        return ctx.bv_const(nm.c_str(), bw);
      }
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
        if ((ce->getOpcode() == llvm::Instruction::IntToPtr || ce->getOpcode() == llvm::Instruction::PtrToInt) &&
            !ce->getType()->isVectorTy()) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
            unsigned dst_bw = cone_type_bw(ce->getType());
            return bv_from_ap(ci->getValue().zextOrTrunc(dst_bw));
          }
        }
      }

      auto mit = cone_memo.find(v);
      if (mit != cone_memo.end()) return mit->second;

      unsigned v_bw = cone_type_bw(v->getType());
      if (depth > 48) {
        return get_leaf_bv(v, v_bw);
      }

      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        z3::expr leaf = get_leaf_bv(phi, v_bw);
        if (phi->getType()->isIntegerTy() && v_bw <= 64 && phi->getNumIncomingValues() > 0 &&
            phi->getNumIncomingValues() <= 16 && constrained_phis.insert(phi).second) {
          constexpr size_t kMaxPhiConstSet = 16;
          auto add_unique = [](std::vector<llvm::APInt>& dst, const llvm::APInt& val) -> bool {
            for (const auto& existing : dst) {
              if (existing == val) return false;
            }
            dst.push_back(val);
            return true;
          };

          // Concrete pure-integer evaluator for back-edge transition expressions of `phi`.
          std::function<bool(const llvm::Value*, const llvm::APInt&, std::vector<llvm::APInt>&, int)> eval_phi_step =
              [&](const llvm::Value* expr, const llvm::APInt& phi_val, std::vector<llvm::APInt>& out_vals,
                  int eval_depth) -> bool {
            if (!expr || eval_depth > 16 || !expr->getType()->isIntegerTy()) return false;
            if (expr == phi) {
              add_unique(out_vals, phi_val);
              return out_vals.size() <= kMaxPhiConstSet;
            }
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(expr)) {
              add_unique(out_vals, ci->getValue());
              return out_vals.size() <= kMaxPhiConstSet;
            }
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(expr)) {
              std::vector<llvm::APInt> lhs_vals;
              std::vector<llvm::APInt> rhs_vals;
              if (!eval_phi_step(bo->getOperand(0), phi_val, lhs_vals, eval_depth + 1) ||
                  !eval_phi_step(bo->getOperand(1), phi_val, rhs_vals, eval_depth + 1)) {
                return false;
              }
              for (const auto& a : lhs_vals) {
                for (const auto& b : rhs_vals) {
                  unsigned bw = a.getBitWidth();
                  llvm::APInt r(bw, 0);
                  switch (bo->getOpcode()) {
                    case llvm::Instruction::Add:
                      r = a + b;
                      break;
                    case llvm::Instruction::Sub:
                      r = a - b;
                      break;
                    case llvm::Instruction::Mul:
                      r = a * b;
                      break;
                    case llvm::Instruction::UDiv:
                      if (b.isZero()) return false;
                      r = a.udiv(b);
                      break;
                    case llvm::Instruction::SDiv:
                      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return false;
                      r = a.sdiv(b);
                      break;
                    case llvm::Instruction::URem:
                      if (b.isZero()) return false;
                      r = a.urem(b);
                      break;
                    case llvm::Instruction::SRem:
                      if (b.isZero() || (a.isMinSignedValue() && b.isAllOnes())) return false;
                      r = a.srem(b);
                      break;
                    case llvm::Instruction::Shl:
                      if (b.uge(bw)) return false;
                      r = a.shl(b);
                      break;
                    case llvm::Instruction::LShr:
                      if (b.uge(bw)) return false;
                      r = a.lshr(b);
                      break;
                    case llvm::Instruction::AShr:
                      if (b.uge(bw)) return false;
                      r = a.ashr(b);
                      break;
                    case llvm::Instruction::And:
                      r = a & b;
                      break;
                    case llvm::Instruction::Or:
                      r = a | b;
                      break;
                    case llvm::Instruction::Xor:
                      r = a ^ b;
                      break;
                    default:
                      return false;
                  }
                  add_unique(out_vals, r);
                  if (out_vals.size() > kMaxPhiConstSet) return false;
                }
              }
              return !out_vals.empty();
            }
            if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(expr)) {
              if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntegerTy()) return false;
              std::vector<llvm::APInt> lhs_vals;
              std::vector<llvm::APInt> rhs_vals;
              if (!eval_phi_step(ic->getOperand(0), phi_val, lhs_vals, eval_depth + 1) ||
                  !eval_phi_step(ic->getOperand(1), phi_val, rhs_vals, eval_depth + 1)) {
                return false;
              }
              for (const auto& a : lhs_vals) {
                for (const auto& b : rhs_vals) {
                  bool cmp = llvm::ICmpInst::compare(a, b, ic->getPredicate());
                  add_unique(out_vals, llvm::APInt(1, cmp ? 1 : 0));
                }
              }
              return !out_vals.empty();
            }
            if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(expr)) {
              if (!sel->getCondition()->getType()->isIntegerTy(1)) return false;
              std::vector<llvm::APInt> cond_vals;
              bool cond_known = eval_phi_step(sel->getCondition(), phi_val, cond_vals, eval_depth + 1);
              bool take_true = !cond_known;
              bool take_false = !cond_known;
              if (cond_known) {
                for (const auto& cv : cond_vals) {
                  if (cv.isOne()) take_true = true;
                  if (cv.isZero()) take_false = true;
                }
              }
              if (take_true && !eval_phi_step(sel->getTrueValue(), phi_val, out_vals, eval_depth + 1)) return false;
              if (take_false && !eval_phi_step(sel->getFalseValue(), phi_val, out_vals, eval_depth + 1)) return false;
              return !out_vals.empty() && out_vals.size() <= kMaxPhiConstSet;
            }
            if (auto* ci = llvm::dyn_cast<llvm::CastInst>(expr)) {
              if (!ci->getSrcTy()->isIntegerTy() || !ci->getDestTy()->isIntegerTy()) return false;
              std::vector<llvm::APInt> src_vals;
              if (!eval_phi_step(ci->getOperand(0), phi_val, src_vals, eval_depth + 1)) return false;
              unsigned dbw = ci->getDestTy()->getIntegerBitWidth();
              for (const auto& sv : src_vals) {
                llvm::APInt r = sv;
                switch (ci->getOpcode()) {
                  case llvm::Instruction::Trunc:
                    r = sv.trunc(dbw);
                    break;
                  case llvm::Instruction::ZExt:
                    r = sv.zext(dbw);
                    break;
                  case llvm::Instruction::SExt:
                    r = sv.sext(dbw);
                    break;
                  case llvm::Instruction::BitCast:
                    if (sv.getBitWidth() != dbw) return false;
                    break;
                  default:
                    return false;
                }
                add_unique(out_vals, r);
                if (out_vals.size() > kMaxPhiConstSet) return false;
              }
              return !out_vals.empty();
            }
            return false;
          };

          std::vector<llvm::APInt> const_set;
          std::vector<const llvm::Value*> back_edges;
          bool init_ok = true;
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
            const llvm::Value* inc = phi->getIncomingValue(i);
            if (inc == phi) continue;
            const llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
            if (DT.dominates(phi->getParent(), inc_bb)) {
              back_edges.push_back(inc);
            } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
              add_unique(const_set, ci->getValue());
            } else {
              init_ok = false;
              break;
            }
          }

          bool closed = false;
          if (init_ok && !const_set.empty() && const_set.size() <= kMaxPhiConstSet) {
            if (back_edges.empty()) {
              closed = true;
            } else if (max_loop_iters > 0) {
              bool step_ok = true;
              for (uint32_t iter = 0; iter < max_loop_iters && step_ok; ++iter) {
                std::vector<llvm::APInt> next_vals;
                for (const auto& cur_v : const_set) {
                  for (const llvm::Value* be : back_edges) {
                    if (!eval_phi_step(be, cur_v, next_vals, 0)) {
                      step_ok = false;
                      break;
                    }
                  }
                  if (!step_ok) break;
                }
                if (!step_ok) break;
                bool any_added = false;
                for (const auto& nv : next_vals) {
                  if (add_unique(const_set, nv)) any_added = true;
                  if (const_set.size() > kMaxPhiConstSet) {
                    step_ok = false;
                    break;
                  }
                }
                if (!step_ok) break;
                if (!any_added) {
                  closed = true;
                  break;
                }
              }
              // Verify inductive closure of `const_set` after exhausting expansion iterations.
              if (step_ok && !closed) {
                bool all_contained = true;
                for (const auto& cur_v : const_set) {
                  std::vector<llvm::APInt> check_vals;
                  for (const llvm::Value* be : back_edges) {
                    if (!eval_phi_step(be, cur_v, check_vals, 0)) {
                      all_contained = false;
                      break;
                    }
                  }
                  if (!all_contained) break;
                  for (const auto& cv : check_vals) {
                    bool found = false;
                    for (const auto& existing : const_set) {
                      if (existing == cv) {
                        found = true;
                        break;
                      }
                    }
                    if (!found) {
                      all_contained = false;
                      break;
                    }
                  }
                  if (!all_contained) break;
                }
                closed = all_contained;
              }
            }
          }

          if (closed && !const_set.empty()) {
            z3::expr disj = (leaf == bv_from_ap(const_set[0]));
            for (size_t i = 1; i < const_set.size(); ++i) {
              disj = disj || (leaf == bv_from_ap(const_set[i]));
            }
            phi_invariants.push_back(disj.simplify());
          }
        }
        cone_memo.emplace(v, leaf);
        return leaf;
      }

      if (auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
        if (overlay && !li->isVolatile() && !li->isAtomic() && li->getType()->isIntegerTy() &&
            li->getPointerAddressSpace() == kTargetAS && (v_bw == 8 || v_bw == 16 || v_bw == 32 || v_bw == 64)) {
          const llvm::Value* p_op = li->getPointerOperand();
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p_op)) {
            p_op = itp->getOperand(0);
          } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(p_op)) {
            if (ce->getOpcode() == llvm::Instruction::IntToPtr) p_op = ce->getOperand(0);
          }
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(p_op)) {
            if (ci->getBitWidth() <= 64) {
              const VA load_va = static_cast<VA>(ci->getZExtValue());
              const uint64_t load_bytes = v_bw / 8;
              if (!may_alias_target_write(*F, load_va, load_bytes)) {
                if (auto cval = overlay->read_const_uint(load_va, load_bytes)) {
                  z3::expr ce_val = ctx.bv_val(*cval, v_bw);
                  cone_memo.emplace(v, ce_val);
                  return ce_val;
                }
              }
            }
          }
        }
        z3::expr leaf = get_leaf_bv(v, v_bw);
        cone_memo.emplace(v, leaf);
        return leaf;
      }

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        if (!bo->getType()->isIntegerTy()) {
          z3::expr leaf = get_leaf_bv(v, v_bw);
          cone_memo.emplace(v, leaf);
          return leaf;
        }
        z3::expr a = eval_cone(bo->getOperand(0), depth + 1);
        z3::expr b = eval_cone(bo->getOperand(1), depth + 1);
        unsigned bw = a.get_sort().bv_size();
        auto eval_ub_op = [&](const z3::expr& defined, const z3::expr& total_res) -> z3::expr {
          if (track_ub) {
            z3::expr neg_def = (!defined).simplify();
            if (!neg_def.is_false()) {
              cone_ub = (cone_ub || neg_def).simplify();
            }
          }
          std::string nm = "op_ub_" + std::to_string(next_sym_id++);
          return z3::ite(defined, total_res, ctx.bv_const(nm.c_str(), bw));
        };
        z3::expr r(ctx);
        switch (bo->getOpcode()) {
          case llvm::Instruction::Add:
            r = a + b;
            break;
          case llvm::Instruction::Sub:
            r = a - b;
            break;
          case llvm::Instruction::Mul:
            r = a * b;
            break;
          case llvm::Instruction::UDiv:
            r = eval_ub_op(b != ctx.bv_val(0, bw), z3::udiv(a, b));
            break;
          case llvm::Instruction::SDiv: {
            z3::expr smin = bv_from_ap(llvm::APInt::getSignedMinValue(bw));
            z3::expr neg1 = bv_from_ap(llvm::APInt::getAllOnes(bw));
            z3::expr defined = (b != ctx.bv_val(0, bw)) && !(a == smin && b == neg1);
            r = eval_ub_op(defined, a / b);
            break;
          }
          case llvm::Instruction::URem:
            r = eval_ub_op(b != ctx.bv_val(0, bw), z3::urem(a, b));
            break;
          case llvm::Instruction::SRem: {
            z3::expr smin = bv_from_ap(llvm::APInt::getSignedMinValue(bw));
            z3::expr neg1 = bv_from_ap(llvm::APInt::getAllOnes(bw));
            z3::expr defined = (b != ctx.bv_val(0, bw)) && !(a == smin && b == neg1);
            r = eval_ub_op(defined, z3::srem(a, b));
            break;
          }
          case llvm::Instruction::Shl:
            r = eval_ub_op(z3::ult(b, bv_from_ap(llvm::APInt(bw, bw))), z3::shl(a, b));
            break;
          case llvm::Instruction::LShr:
            r = eval_ub_op(z3::ult(b, bv_from_ap(llvm::APInt(bw, bw))), z3::lshr(a, b));
            break;
          case llvm::Instruction::AShr:
            r = eval_ub_op(z3::ult(b, bv_from_ap(llvm::APInt(bw, bw))), z3::ashr(a, b));
            break;
          case llvm::Instruction::And:
            r = a & b;
            break;
          case llvm::Instruction::Or:
            r = a | b;
            break;
          case llvm::Instruction::Xor:
            r = a ^ b;
            break;
          default:
            r = get_leaf_bv(v, v_bw);
            break;
        }
        cone_memo.emplace(v, r);
        return r;
      }

      if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
        auto opc = ci->getOpcode();
        const llvm::Type* src_ty = ci->getSrcTy();
        const llvm::Type* dst_ty = ci->getDestTy();
        const bool is_supported_cast =
            ((opc == llvm::Instruction::Trunc || opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
             src_ty->isIntegerTy() && dst_ty->isIntegerTy()) ||
            (opc == llvm::Instruction::PtrToInt && src_ty->isPointerTy() && dst_ty->isIntegerTy()) ||
            (opc == llvm::Instruction::IntToPtr && src_ty->isIntegerTy() && dst_ty->isPointerTy()) ||
            (opc == llvm::Instruction::BitCast && src_ty->isIntegerTy() && dst_ty->isIntegerTy());
        if (is_supported_cast) {
          z3::expr s = eval_cone(ci->getOperand(0), depth + 1);
          unsigned sbw = s.get_sort().bv_size();
          z3::expr r = s;
          if (opc == llvm::Instruction::Trunc && v_bw < sbw) {
            r = s.extract(v_bw - 1, 0);
          } else if (opc == llvm::Instruction::ZExt && v_bw > sbw) {
            r = z3::zext(s, v_bw - sbw);
          } else if (opc == llvm::Instruction::SExt && v_bw > sbw) {
            r = z3::sext(s, v_bw - sbw);
          } else if (v_bw < sbw) {
            r = s.extract(v_bw - 1, 0);
          } else if (v_bw > sbw) {
            r = z3::zext(s, v_bw - sbw);
          }
          cone_memo.emplace(v, r);
          return r;
        }
        z3::expr leaf = get_leaf_bv(v, v_bw);
        cone_memo.emplace(v, leaf);
        return leaf;
      }

      if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
        if (!ic->getType()->isIntegerTy(1) || !ic->getOperand(0)->getType()->isIntOrPtrTy()) {
          z3::expr leaf = get_leaf_bv(v, v_bw);
          cone_memo.emplace(v, leaf);
          return leaf;
        }
        z3::expr a = eval_cone(ic->getOperand(0), depth + 1);
        z3::expr b = eval_cone(ic->getOperand(1), depth + 1);
        z3::expr cb(ctx);
        bool pred_ok = true;
        switch (ic->getPredicate()) {
          case llvm::CmpInst::ICMP_EQ:
            cb = (a == b);
            break;
          case llvm::CmpInst::ICMP_NE:
            cb = (a != b);
            break;
          case llvm::CmpInst::ICMP_UGT:
            cb = z3::ugt(a, b);
            break;
          case llvm::CmpInst::ICMP_UGE:
            cb = z3::uge(a, b);
            break;
          case llvm::CmpInst::ICMP_ULT:
            cb = z3::ult(a, b);
            break;
          case llvm::CmpInst::ICMP_ULE:
            cb = z3::ule(a, b);
            break;
          case llvm::CmpInst::ICMP_SGT:
            cb = (a > b);
            break;
          case llvm::CmpInst::ICMP_SGE:
            cb = (a >= b);
            break;
          case llvm::CmpInst::ICMP_SLT:
            cb = (a < b);
            break;
          case llvm::CmpInst::ICMP_SLE:
            cb = (a <= b);
            break;
          default:
            pred_ok = false;
            break;
        }
        if (!pred_ok) {
          z3::expr leaf = get_leaf_bv(v, v_bw);
          cone_memo.emplace(v, leaf);
          return leaf;
        }
        z3::expr r = z3::ite(cb, ctx.bv_val(1, 1), ctx.bv_val(0, 1));
        cone_memo.emplace(v, r);
        return r;
      }

      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        if (!sel->getCondition()->getType()->isIntegerTy(1) || !sel->getType()->isIntOrPtrTy()) {
          z3::expr leaf = get_leaf_bv(v, v_bw);
          cone_memo.emplace(v, leaf);
          return leaf;
        }
        z3::expr c = eval_cone(sel->getCondition(), depth + 1);
        z3::expr tv = eval_cone(sel->getTrueValue(), depth + 1);
        z3::expr fv = eval_cone(sel->getFalseValue(), depth + 1);
        z3::expr r = z3::ite(c == ctx.bv_val(1, 1), tv, fv);
        cone_memo.emplace(v, r);
        return r;
      }

      if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(v)) {
        if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand())) {
          if (ev->getNumIndices() == 1 && ev->getType()->isIntegerTy() && intr->arg_size() >= 2 &&
              intr->getArgOperand(0)->getType()->isIntegerTy()) {
            z3::expr a = eval_cone(intr->getArgOperand(0), depth + 1);
            z3::expr b = eval_cone(intr->getArgOperand(1), depth + 1);
            unsigned idx = ev->getIndices()[0];
            z3::expr r = get_leaf_bv(v, v_bw);
            if (idx == 0) {
              switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::uadd_with_overflow:
                case llvm::Intrinsic::sadd_with_overflow:
                  r = a + b;
                  break;
                case llvm::Intrinsic::usub_with_overflow:
                case llvm::Intrinsic::ssub_with_overflow:
                  r = a - b;
                  break;
                case llvm::Intrinsic::umul_with_overflow:
                case llvm::Intrinsic::smul_with_overflow:
                  r = a * b;
                  break;
                default:
                  break;
              }
            } else {
              z3::expr ov_b = ctx.bool_val(false);
              bool known = true;
              switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::uadd_with_overflow:
                  ov_b = !z3::bvadd_no_overflow(a, b, false);
                  break;
                case llvm::Intrinsic::sadd_with_overflow:
                  ov_b = !z3::bvadd_no_overflow(a, b, true) || !z3::bvadd_no_underflow(a, b);
                  break;
                case llvm::Intrinsic::usub_with_overflow:
                  ov_b = !z3::bvsub_no_underflow(a, b, false);
                  break;
                case llvm::Intrinsic::ssub_with_overflow:
                  ov_b = !z3::bvsub_no_overflow(a, b) || !z3::bvsub_no_underflow(a, b, true);
                  break;
                default:
                  known = false;
                  break;
              }
              if (known) r = z3::ite(ov_b, ctx.bv_val(1, 1), ctx.bv_val(0, 1));
            }
            cone_memo.emplace(v, r);
            return r;
          }
        }
      }

      z3::expr leaf = get_leaf_bv(v, v_bw);
      cone_memo.emplace(v, leaf);
      return leaf;
    };

    struct FoldAction {
      llvm::BranchInst* br;
      bool always_true;
    };
    std::vector<FoldAction> actions;

    for (auto& BB : *F) {
      if (!DT.isReachableFromEntry(&BB)) continue;
      auto* br = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
      if (!br || !br->isConditional()) continue;
      if (llvm::isa<llvm::ConstantInt>(br->getCondition())) continue;

      phi_invariants.clear();
      constrained_phis.clear();
      cone_memo.clear();
      saw_poison = false;
      cone_ub = ctx.bool_val(false);
      track_ub = true;

      z3::expr cond_bv = eval_cone(br->getCondition(), 0);
      track_ub = false;
      if (saw_poison) continue;
      z3::expr cond = (cond_bv == ctx.bv_val(1, 1)).simplify();

      // Collect sound dominating edge conditions up the immediate-dominator tree
      z3::expr reach = ctx.bool_val(true);
      llvm::DomTreeNode* node = DT.getNode(&BB);
      for (int hop = 0; hop < 16 && node && node->getIDom(); ++hop) {
        llvm::BasicBlock* dom_bb = node->getIDom()->getBlock();
        if (auto* dbr = llvm::dyn_cast<llvm::BranchInst>(dom_bb->getTerminator())) {
          if (dbr->isConditional() && dbr->getSuccessor(0) != dbr->getSuccessor(1)) {
            if (DT.dominates(llvm::BasicBlockEdge(dom_bb, dbr->getSuccessor(0)), &BB)) {
              saw_poison = false;
              z3::expr dcond = eval_cone(dbr->getCondition(), 0);
              if (!saw_poison) {
                reach = reach && (dcond == ctx.bv_val(1, 1));
              } else {
                cone_memo.clear();
              }
            } else if (DT.dominates(llvm::BasicBlockEdge(dom_bb, dbr->getSuccessor(1)), &BB)) {
              saw_poison = false;
              z3::expr dcond = eval_cone(dbr->getCondition(), 0);
              if (!saw_poison) {
                reach = reach && (dcond == ctx.bv_val(0, 1));
              } else {
                cone_memo.clear();
              }
            }
          }
        }
        node = node->getIDom();
      }
      for (const auto& inv : phi_invariants) {
        reach = reach && inv;
      }
      reach = reach.simplify();

      // Verify dominating guards themselves are satisfiable (skip dead blocks)
      if (!reach.is_true()) {
        z3::solver s_reach(ctx);
        s_reach.set(p);
        s_reach.add(reach);
        if (s_reach.check() != z3::sat) continue;
      }

      // Refuse to fold if UB (div/rem/shift) is reachable in the condition cone under `reach`
      if (!cone_ub.is_false()) {
        z3::solver s_ub(ctx);
        s_ub.set(p);
        s_ub.add(reach && cone_ub);
        if (s_ub.check() != z3::unsat) continue;
      }

      // Check if `cond == false` is UNSAT under `reach` -> AlwaysTrue!
      {
        z3::solver s_false(ctx);
        s_false.set(p);
        s_false.add(reach && !cond);
        if (s_false.check() == z3::unsat) {
          actions.push_back({br, /*always_true=*/true});
          continue;
        }
      }

      // Check if `cond == true` is UNSAT under `reach` -> AlwaysFalse!
      {
        z3::solver s_true(ctx);
        s_true.set(p);
        s_true.add(reach && cond);
        if (s_true.check() == z3::unsat) {
          actions.push_back({br, /*always_true=*/false});
          continue;
        }
      }
    }

    uint32_t folded = 0;
    for (const auto& act : actions) {
      llvm::BasicBlock* parent_bb = act.br->getParent();
      llvm::BasicBlock* live_succ = act.always_true ? act.br->getSuccessor(0) : act.br->getSuccessor(1);
      llvm::BasicBlock* dead_succ = act.always_true ? act.br->getSuccessor(1) : act.br->getSuccessor(0);

      if (live_succ != dead_succ) {
        dead_succ->removePredecessor(parent_bb);
      }
      llvm::IRBuilder<> B(act.br);
      B.CreateBr(live_succ);
      act.br->eraseFromParent();
      ++folded;
    }

    return folded;
  } catch (const z3::exception&) {
    return 0;
  }
}

namespace {

struct EnumeratedIndirectSite {
  const llvm::CallInst* call = nullptr;
  IndirectTargetSet target_set;
};

std::vector<EnumeratedIndirectSite> enumerate_indirect_targets_for_func(const llvm::Function& F, Arch arch,
                                                                        const OverlayMap* overlay, uint32_t max_targets,
                                                                        uint32_t timeout_ms, uint32_t max_loop_iters) {
  std::vector<const llvm::CallInst*> all_sites;
  for (const auto& BB : F) {
    for (const auto& I : BB) {
      auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
      if (!ci || !ci->getCalledFunction() || ci->getCalledFunction()->getName() != "karyo.jump_indirect" ||
          ci->arg_size() < 1) {
        continue;
      }
      all_sites.push_back(ci);
    }
  }
  if (all_sites.empty()) return {};

  // Fast loop-independent IR target collector for `ConstantInt`, `SelectInst`, `PHINode`, and
  // `LoadInst` from `Constant` overlay (handles jump sites located after long loops).
  std::function<bool(const llvm::Value*, std::vector<VA>&, int)> collect_ir_targets =
      [&](const llvm::Value* v, std::vector<VA>& dst, int depth) -> bool {
    if (!v || depth > 12) return false;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      if (ci->getBitWidth() <= 64) {
        dst.push_back(static_cast<VA>(ci->getZExtValue()));
        return true;
      }
      return false;
    }
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
      return collect_ir_targets(itp->getOperand(0), dst, depth + 1);
    }
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr || ce->getOpcode() == llvm::Instruction::ZExt ||
          ce->getOpcode() == llvm::Instruction::BitCast) {
        return collect_ir_targets(ce->getOperand(0), dst, depth + 1);
      }
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      bool ok_t = collect_ir_targets(sel->getTrueValue(), dst, depth + 1);
      bool ok_f = collect_ir_targets(sel->getFalseValue(), dst, depth + 1);
      return ok_t && ok_f;
    }
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      if (phi->getNumIncomingValues() == 0 || phi->getNumIncomingValues() > max_targets) return false;
      bool all_ok = true;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        const llvm::Value* inc = phi->getIncomingValue(i);
        if (inc == phi) continue;
        if (!collect_ir_targets(inc, dst, depth + 1)) all_ok = false;
      }
      return all_ok && !dst.empty();
    }
    if (auto* li = llvm::dyn_cast<llvm::LoadInst>(v)) {
      if (overlay && !li->isVolatile() && !li->isAtomic() && li->getPointerAddressSpace() == kTargetAS &&
          li->getType()->isIntegerTy()) {
        unsigned bw = li->getType()->getIntegerBitWidth();
        if (bw == 32 || bw == 64) {
          std::vector<VA> ptrs;
          if (collect_ir_targets(li->getPointerOperand(), ptrs, depth + 1) && !ptrs.empty()) {
            bool all_const = true;
            for (VA pva : ptrs) {
              if (!may_alias_target_write(F, pva, bw / 8)) {
                if (auto loaded = overlay->read_const_uint(pva, bw / 8)) {
                  dst.push_back(static_cast<VA>(*loaded));
                  continue;
                }
              }
              all_const = false;
            }
            return all_const && !dst.empty();
          }
        }
      }
    }
    return false;
  };

  std::unordered_map<const llvm::CallInst*, IndirectTargetSet> static_results;
  std::unordered_set<const llvm::CallInst*> statically_complete_sites;
  for (const llvm::CallInst* ci : all_sites) {
    VA insn_va = 0;
    if (ci->arg_size() >= 2) {
      if (auto* va_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1))) {
        insn_va = static_cast<VA>(va_ci->getZExtValue());
      }
    }

    std::vector<VA> ir_targets;
    bool complete = collect_ir_targets(ci->getArgOperand(0), ir_targets, 0);
    if (!ir_targets.empty()) {
      std::sort(ir_targets.begin(), ir_targets.end());
      ir_targets.erase(std::unique(ir_targets.begin(), ir_targets.end()), ir_targets.end());
      if (ir_targets.size() <= max_targets) {
        IndirectTargetSet tset;
        tset.insn_va = insn_va;
        tset.block_name = ci->getParent()->getName().str();
        tset.targets = std::move(ir_targets);
        tset.complete = complete;
        if (complete) statically_complete_sites.insert(ci);
        static_results.emplace(ci, std::move(tset));
      }
    }
  }

  // If every `@karyo.jump_indirect` call site in F is already completely resolved via static IR, return directly.
  if (statically_complete_sites.size() == all_sites.size()) {
    std::vector<EnumeratedIndirectSite> out;
    out.reserve(all_sites.size());
    for (const llvm::CallInst* ci : all_sites) {
      out.push_back({ci, std::move(static_results.at(ci))});
    }
    return out;
  }

  bool sym_complete_base = false;
  std::unordered_map<const llvm::CallInst*, IndirectTargetSet> z3_results;
  try {
    z3::context ctx;
    Z3Translator translator(ctx, arch, overlay);
    SymFunctionResult sym = translator.translate(F, max_loop_iters);

    sym_complete_base = sym.sound;
    if (sym_complete_base && !sym.truncated.is_false()) {
      z3::solver trunc_s(ctx);
      z3::params tp(ctx);
      tp.set("timeout", std::max<uint32_t>(1u, timeout_ms));
      trunc_s.set(tp);
      translator.add_ram_init_constraints(trunc_s);
      trunc_s.add(sym.truncated);
      if (trunc_s.check() != z3::unsat) {
        sym_complete_base = false;
      }
    }
    if (sym_complete_base && !sym.ub_triggered.is_false()) {
      z3::solver ub_s(ctx);
      z3::params up(ctx);
      up.set("timeout", std::max<uint32_t>(1u, timeout_ms));
      ub_s.set(up);
      translator.add_ram_init_constraints(ub_s);
      ub_s.add(sym.ub_triggered);
      if (ub_s.check() != z3::unsat) {
        sym_complete_base = false;
      }
    }

    // Merge loop-unrolled IndirectJumpSites by exact CallInst identity and enforce a total
    // wall-clock budget (`timeout_ms`) across the target enumeration loop.
    for (const auto& site : sym.indirect_jumps) {
      if (!site.call || statically_complete_sites.contains(site.call)) continue;
      auto [it, inserted] = z3_results.try_emplace(site.call);
      IndirectTargetSet& tset = it->second;
      if (inserted) {
        tset.insn_va = site.insn_va;
        tset.block_name = site.block_name;
        tset.complete = sym_complete_base;
      }

      auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
      z3::solver solver(ctx);
      translator.add_ram_init_constraints(solver);
      solver.add(site.reach);
      for (VA existing : tset.targets) {
        solver.add(site.target != ctx.bv_val(existing, site.target.get_sort().bv_size()));
      }

      bool site_exhausted = false;
      for (uint32_t k = static_cast<uint32_t>(tset.targets.size()); k <= max_targets; ++k) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) break;
        auto rem_ms =
            static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        z3::params p(ctx);
        p.set("timeout", std::max<uint32_t>(1u, rem_ms));
        solver.set(p);

        auto res = solver.check();
        if (res == z3::unsat) {
          site_exhausted = true;
          break;
        }
        if (res != z3::sat) {
          break;
        }
        if (k == max_targets) {
          // At least one more target exists beyond max_targets.
          break;
        }
        z3::model mdl = solver.get_model();
        z3::expr tv = mdl.eval(site.target, /*model_completion=*/true);
        uint64_t val = 0;
        if (!tv.is_numeral_u64(val)) break;
        tset.targets.push_back(static_cast<VA>(val));
        solver.add(site.target != ctx.bv_val(val, site.target.get_sort().bv_size()));
      }
      if (!site_exhausted) {
        tset.complete = false;
      }

      std::sort(tset.targets.begin(), tset.targets.end());
      tset.targets.erase(std::unique(tset.targets.begin(), tset.targets.end()), tset.targets.end());
    }
  } catch (const z3::exception&) {
    sym_complete_base = false;
    for (auto& [_, tset] : z3_results) {
      tset.complete = false;
    }
  }

  // Produce one authoritative IndirectTargetSet per CallInst in deterministic program order.
  std::vector<EnumeratedIndirectSite> out;
  out.reserve(all_sites.size());
  for (const llvm::CallInst* ci : all_sites) {
    if (statically_complete_sites.contains(ci)) {
      out.push_back({ci, std::move(static_results.at(ci))});
      continue;
    }
    if (auto zit = z3_results.find(ci); zit != z3_results.end()) {
      IndirectTargetSet tset = std::move(zit->second);
      if (!tset.complete) {
        if (auto sit = static_results.find(ci); sit != static_results.end()) {
          for (VA sv : sit->second.targets) {
            if (tset.targets.size() >= max_targets) break;
            if (std::find(tset.targets.begin(), tset.targets.end(), sv) == tset.targets.end()) {
              tset.targets.push_back(sv);
            }
          }
          std::sort(tset.targets.begin(), tset.targets.end());
          tset.targets.erase(std::unique(tset.targets.begin(), tset.targets.end()), tset.targets.end());
        }
      }
      out.push_back({ci, std::move(tset)});
      continue;
    }
    if (!sym_complete_base) {
      if (auto sit = static_results.find(ci); sit != static_results.end()) {
        out.push_back({ci, std::move(sit->second)});
      }
    }
  }

  return out;
}

}  // namespace

std::vector<IndirectTargetSet> Z3Engine::enumerate_indirect_targets(const LiftedModule& mod, const OverlayMap* overlay,
                                                                    uint32_t max_targets, uint32_t timeout_ms,
                                                                    uint32_t max_loop_iters) {
  std::vector<IndirectTargetSet> out;
  const llvm::Function* F = find_main_func(mod.module());
  if (!F) return out;

  try {
    auto sites = enumerate_indirect_targets_for_func(*F, mod.arch(), overlay, max_targets, timeout_ms, max_loop_iters);
    out.reserve(sites.size());
    for (auto& site : sites) {
      out.push_back(std::move(site.target_set));
    }
  } catch (const z3::exception&) {
    out.clear();
  }
  return out;
}

uint32_t Z3Engine::resolve_in_module_indirect_branches(LiftedModule& mod, const OverlayMap* overlay,
                                                       uint32_t max_targets, uint32_t timeout_ms) {
  llvm::Function* F = find_main_func_mut(mod.module());
  if (!F) return 0;

  std::vector<EnumeratedIndirectSite> sites;
  try {
    sites = enumerate_indirect_targets_for_func(*F, mod.arch(), overlay, max_targets, timeout_ms, /*max_loop_iters=*/4);
  } catch (const z3::exception&) {
    return 0;
  }
  if (sites.empty()) return 0;

  // Map `bb_<hex>` -> BasicBlock*
  std::unordered_map<VA, llvm::BasicBlock*> va_blocks;
  for (auto& BB : *F) {
    llvm::StringRef nm = BB.getName();
    if (nm.starts_with("bb_")) {
      uint64_t bva = 0;
      if (!nm.drop_front(3).getAsInteger(16, bva)) {
        va_blocks[static_cast<VA>(bva)] = &BB;
      }
    }
  }

  // Collect all planned rewrites before mutating `F` so block creation never invalidates iterators.
  struct PlannedRewrite {
    llvm::CallInst* jmp_call = nullptr;
    llvm::BasicBlock* bb = nullptr;
    std::vector<std::pair<VA, llvm::BasicBlock*>> matched;
  };
  std::vector<PlannedRewrite> plan;
  std::unordered_set<llvm::BasicBlock*> planned_bbs;

  for (const auto& site : sites) {
    const auto& tset = site.target_set;
    if (!tset.complete || tset.targets.empty()) continue;

    auto* jmp_call = const_cast<llvm::CallInst*>(site.call);
    if (!jmp_call || jmp_call->arg_size() < 1) continue;
    llvm::BasicBlock* bb = jmp_call->getParent();
    if (!bb || planned_bbs.contains(bb)) continue;

    llvm::Value* target_val = jmp_call->getArgOperand(0);
    if (!llvm::isa<llvm::IntegerType>(target_val->getType())) continue;

    std::vector<std::pair<VA, llvm::BasicBlock*>> matched;
    matched.reserve(tset.targets.size());
    bool all_matched = true;
    for (VA t : tset.targets) {
      auto it = va_blocks.find(t);
      if (it == va_blocks.end() || it->second == &F->getEntryBlock()) {
        all_matched = false;
        break;
      }
      matched.emplace_back(t, it->second);
    }
    if (!all_matched) continue;

    planned_bbs.insert(bb);
    plan.push_back({jmp_call, bb, std::move(matched)});
  }

  uint32_t resolved = 0;
  for (const auto& rw : plan) {
    llvm::BasicBlock* bb = rw.bb;
    llvm::CallInst* jmp_call = rw.jmp_call;
    llvm::Value* target_val = jmp_call->getArgOperand(0);
    auto* int_ty = llvm::cast<llvm::IntegerType>(target_val->getType());

    // Always use a dedicated unreachable default arm rather than redirecting unlisted values
    // to an arbitrary old successor.
    llvm::BasicBlock* def_dest = llvm::BasicBlock::Create(F->getContext(), bb->getName() + ".ind_default", F);
    {
      llvm::IRBuilder<> db(def_dest);
      db.CreateUnreachable();
    }

    std::set<llvm::BasicBlock*> matched_bbs;
    for (const auto& [_, dest_bb] : rw.matched) {
      matched_bbs.insert(dest_bb);
    }

    bool need_dom = false;
    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        if (phi.getBasicBlockIndex(bb) < 0 && dest_bb != bb) {
          need_dom = true;
          break;
        }
      }
      if (need_dom) break;
    }
    std::optional<llvm::DominatorTree> DT;
    if (need_dom) DT.emplace(*F);

    std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        int idx = phi.getBasicBlockIndex(bb);
        if (idx >= 0) {
          saved_incoming[&phi] = phi.getIncomingValue(static_cast<unsigned>(idx));
        } else if (dest_bb == bb) {
          saved_incoming[&phi] = &phi;
        } else {
          llvm::Value* unique_val = nullptr;
          bool ambiguous = false;
          for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
            llvm::Value* iv = phi.getIncomingValue(k);
            if (llvm::isa<llvm::UndefValue>(iv)) continue;
            if (!unique_val) {
              unique_val = iv;
            } else if (unique_val != iv) {
              ambiguous = true;
              break;
            }
          }
          bool dom_ok = unique_val && !ambiguous &&
                        (llvm::isa<llvm::Constant>(unique_val) || llvm::isa<llvm::Argument>(unique_val) ||
                         (DT && DT->dominates(unique_val, jmp_call)));
          saved_incoming[&phi] = dom_ok ? unique_val : llvm::UndefValue::get(phi.getType());
        }
      }
    }

    if (auto* term = bb->getTerminator()) {
      std::set<llvm::BasicBlock*> old_succs;
      for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
        llvm::BasicBlock* succ = term->getSuccessor(s);
        if (!matched_bbs.contains(succ)) old_succs.insert(succ);
      }
      for (llvm::BasicBlock* os : old_succs) {
        os->removePredecessor(bb);
      }
    }

    // Erase all instructions after `jmp_call` (up to & including the old terminator), then `jmp_call`.
    std::vector<llvm::Instruction*> to_erase;
    for (auto it = std::next(jmp_call->getIterator()); it != bb->end(); ++it) {
      to_erase.push_back(&*it);
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->dropAllReferences();
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->eraseFromParent();
    }
    jmp_call->eraseFromParent();

    llvm::IRBuilder<> B(bb);
    auto* sw = B.CreateSwitch(target_val, def_dest, static_cast<unsigned>(rw.matched.size()));
    for (const auto& [tva, dest_bb] : rw.matched) {
      sw->addCase(llvm::ConstantInt::get(int_ty, tva), dest_bb);
    }

    for (llvm::BasicBlock* dest_bb : matched_bbs) {
      for (auto& phi : dest_bb->phis()) {
        if (phi.getBasicBlockIndex(bb) < 0) {
          llvm::Value* v = saved_incoming.count(&phi) ? saved_incoming[&phi] : llvm::UndefValue::get(phi.getType());
          phi.addIncoming(v, bb);
        }
      }
    }

    ++resolved;
  }
  return resolved;
}

}  // namespace karyo
