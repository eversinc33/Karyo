#include <karyo/cobra_mba.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>

#include "opcodes.hh"

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ModuleSlotTracker.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PatternMatch.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace karyo {

namespace {

constexpr unsigned kLocalAS = 0;   // Promotable registers, stack allocas, VM context
constexpr unsigned kTargetAS = 1;  // Target PE virtual memory (RAM / overlays)

void init_llvm_x86_once() {
  static std::once_flag flag;
  std::call_once(flag, []() {
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
    LLVMInitializeX86AsmPrinter();
    LLVMInitializeX86AsmParser();
  });
}

std::string windows_triple(Arch arch) {
  return arch == Arch::X86_64 ? "x86_64-pc-windows-msvc" : "i386-pc-windows-msvc";
}

llvm::ConstantRange compute_value_range_native(llvm::Value* v, const llvm::DataLayout& dl, unsigned depth) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return llvm::ConstantRange::getFull(64);
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return llvm::ConstantRange(ci->getValue());
  }

  llvm::KnownBits kb = llvm::computeKnownBits(v, dl);
  llvm::ConstantRange base_r = llvm::ConstantRange::fromKnownBits(kb, /*isSigned=*/false);
  if (depth == 0) return base_r;

  llvm::ConstantRange rec_r = llvm::ConstantRange::getFull(bw);
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    rec_r = compute_value_range_native(sel->getTrueValue(), dl, depth - 1)
                .unionWith(compute_value_range_native(sel->getFalseValue(), dl, depth - 1));
  } else if (auto* zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
    if (zext->getSrcTy()->isIntegerTy() && zext->getSrcTy()->getIntegerBitWidth() < bw) {
      rec_r = compute_value_range_native(zext->getOperand(0), dl, depth - 1).zeroExtend(bw);
    }
  } else if (auto* sext = llvm::dyn_cast<llvm::SExtInst>(v)) {
    if (sext->getSrcTy()->isIntegerTy() && sext->getSrcTy()->getIntegerBitWidth() < bw) {
      rec_r = compute_value_range_native(sext->getOperand(0), dl, depth - 1).signExtend(bw);
    }
  } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    if (bo->getOpcode() == llvm::Instruction::And) {
      const llvm::ConstantInt* mask = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
      if (!mask) mask = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
      if (mask && mask->getBitWidth() == bw && !mask->isMaxValue(false)) {
        rec_r = llvm::ConstantRange(llvm::APInt(bw, 0), mask->getValue() + 1);
      }
    } else if (bo->getOpcode() == llvm::Instruction::URem) {
      if (auto* divisor = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          divisor && divisor->getBitWidth() == bw && !divisor->isZero()) {
        rec_r = llvm::ConstantRange(llvm::APInt(bw, 0), divisor->getValue());
      }
    } else if (bo->getOpcode() == llvm::Instruction::Add) {
      rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1)
                  .add(compute_value_range_native(bo->getOperand(1), dl, depth - 1));
    } else if (bo->getOpcode() == llvm::Instruction::Sub) {
      rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1)
                  .sub(compute_value_range_native(bo->getOperand(1), dl, depth - 1));
    } else if (bo->getOpcode() == llvm::Instruction::Mul) {
      rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1)
                  .multiply(compute_value_range_native(bo->getOperand(1), dl, depth - 1));
    } else if (bo->getOpcode() == llvm::Instruction::Shl) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1).shl(llvm::ConstantRange(sh->getValue()));
      }
    } else if (bo->getOpcode() == llvm::Instruction::LShr) {
      if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
          sh && sh->getBitWidth() == bw && sh->getValue().ult(bw)) {
        rec_r = compute_value_range_native(bo->getOperand(0), dl, depth - 1).lshr(llvm::ConstantRange(sh->getValue()));
      }
    }
  }
  llvm::ConstantRange merged = base_r.intersectWith(rec_r);
  return merged.isEmptySet() ? llvm::ConstantRange::getFull(bw) : merged;
}

llvm::ConstantRange compute_value_range64(llvm::Value* v, const llvm::DataLayout& dl, Arch arch, unsigned depth = 8) {
  if (!v || !v->getType()->isIntegerTy()) return llvm::ConstantRange::getFull(64);
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return llvm::ConstantRange::getFull(64);
  llvm::ConstantRange r = compute_value_range_native(v, dl, depth);
  if (r.isEmptySet()) return llvm::ConstantRange::getFull(64);
  if (bw < 64) {
    r = (arch == Arch::X86) ? r.signExtend(64) : r.zeroExtend(64);
  }
  return r;
}

std::string windows_datalayout(Arch arch) {
  if (arch == Arch::X86_64) {
    return "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128";
  }
  return "e-m:x-p:32:32-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:32-n8:16:32-a:0:32-S32";
}

// Trim whitespace helper
std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

// Resolve a constant target address from an addrspace(1) pointer operand
std::optional<VA> extract_const_target_va(const llvm::Value* ptr_val, Arch arch = Arch::X86_64) {
  auto mask_va = [arch](uint64_t v) -> VA { return (arch == Arch::X86) ? (v & 0xFFFFFFFFULL) : v; };
  if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_val)) {
    if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
      if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0));
          ci && ci->getValue().getActiveBits() <= 64) {
        return mask_va(ci->getZExtValue());
      }
    }
  }
  if (const auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_val)) {
    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0));
        ci && ci->getValue().getActiveBits() <= 64) {
      return mask_va(ci->getZExtValue());
    }
  }
  if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_val)) {
    if (auto base = extract_const_target_va(gep->getPointerOperand(), arch)) {
      if (gep->getNumIndices() == 1) {
        if (const auto* idx = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1)); idx && idx->getBitWidth() <= 64) {
          llvm::Type* src_ty = gep->getSourceElementType();
          if (src_ty->isIntegerTy(8)) {
            return mask_va(*base + static_cast<uint64_t>(idx->getSExtValue()));
          }
        }
      }
    }
  }
  return std::nullopt;
}

// Summarizes all instructions in a function that may write to target virtual
// memory (addrspace(1)), enabling sound CFG-order alias queries before folding overlay loads.
struct TargetWriteSummary {
  struct ConstWrite {
    const llvm::Instruction* inst;
    VA va;
    uint64_t bytes;
  };

  std::vector<const llvm::Instruction*> unknown_writes;
  std::vector<ConstWrite> const_writes;
  mutable std::unordered_map<const llvm::BasicBlock*, std::unordered_set<const llvm::BasicBlock*>> pred_cache;

  static TargetWriteSummary collect(const llvm::Function& F, Arch arch) {
    TargetWriteSummary summary;
    const llvm::DataLayout& dl = F.getParent()->getDataLayout();
    for (const auto& BB : F) {
      for (const auto& I : BB) {
        if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS) continue;
          if (auto s_va = extract_const_target_va(si->getPointerOperand(), arch)) {
            uint64_t s_bytes = dl.getTypeStoreSize(si->getValueOperand()->getType());
            if (s_bytes == 0) {
              summary.unknown_writes.push_back(&I);
            } else {
              summary.const_writes.push_back({&I, *s_va, s_bytes});
            }
          } else {
            summary.unknown_writes.push_back(&I);
          }
          continue;
        }
        if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (rmw->getPointerAddressSpace() == kTargetAS) {
            summary.unknown_writes.push_back(&I);
          }
          continue;
        }
        if (const auto* cmpx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          if (cmpx->getPointerAddressSpace() == kTargetAS) {
            summary.unknown_writes.push_back(&I);
          }
          continue;
        }
        if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
          if (cb->doesNotAccessMemory() || cb->onlyReadsMemory()) continue;
          if (const auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(cb)) {
            if (mi->getDestAddressSpace() != kTargetAS) continue;
            summary.unknown_writes.push_back(&I);
            continue;
          }
          if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb)) {
            if (ii->isLifetimeStartOrEnd()) continue;
          }
          if (const auto* callee = cb->getCalledFunction()) {
            if (callee->getName() == "karyo.jump_indirect") continue;
          }
          summary.unknown_writes.push_back(&I);
        }
      }
    }
    return summary;
  }

  const std::unordered_set<const llvm::BasicBlock*>& strict_predecessors(const llvm::BasicBlock* bb) const {
    auto it = pred_cache.find(bb);
    if (it != pred_cache.end()) return it->second;
    auto& reach = pred_cache[bb];
    std::queue<const llvm::BasicBlock*> q;
    for (const llvm::BasicBlock* p : llvm::predecessors(bb)) {
      if (reach.insert(p).second) q.push(p);
    }
    while (!q.empty()) {
      const llvm::BasicBlock* cur = q.front();
      q.pop();
      for (const llvm::BasicBlock* p : llvm::predecessors(cur)) {
        if (reach.insert(p).second) q.push(p);
      }
    }
    return reach;
  }

  bool write_may_precede(const llvm::Instruction* write_inst, const llvm::Instruction* load_inst) const {
    const llvm::BasicBlock* w_bb = write_inst->getParent();
    const llvm::BasicBlock* l_bb = load_inst->getParent();
    if (w_bb == l_bb && write_inst->comesBefore(load_inst)) return true;
    return strict_predecessors(l_bb).count(w_bb) > 0;
  }

  bool may_alias(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes) const {
    if (unknown_writes.empty() && const_writes.empty()) return false;
    if (load_bytes == 0) return false;
    for (const llvm::Instruction* w : unknown_writes) {
      if (write_may_precede(w, load_inst)) return true;
    }
    VA load_end = (UINT64_MAX - load_va < load_bytes - 1) ? UINT64_MAX : (load_va + load_bytes - 1);
    for (const auto& cw : const_writes) {
      VA w_end = (UINT64_MAX - cw.va < cw.bytes - 1) ? UINT64_MAX : (cw.va + cw.bytes - 1);
      if (load_va <= w_end && cw.va <= load_end && write_may_precede(cw.inst, load_inst)) {
        return true;
      }
    }
    return false;
  }
};

}  // namespace

// ============================================================================
// LiftedModule
// ============================================================================

LiftedModule::LiftedModule(Arch arch, std::string func_name, VA entry_va)
    : arch_(arch),
      func_name_(std::move(func_name)),
      entry_va_(entry_va),
      ctx_(std::make_unique<llvm::LLVMContext>()),
      mod_(std::make_unique<llvm::Module>("karyo_" + func_name_, *ctx_)) {
  mod_->setTargetTriple(windows_triple(arch));
  mod_->setDataLayout(windows_datalayout(arch));
}

LiftedModule::~LiftedModule() = default;
LiftedModule::LiftedModule(LiftedModule&&) noexcept = default;
LiftedModule& LiftedModule::operator=(LiftedModule&&) noexcept = default;

llvm::LLVMContext& LiftedModule::context() {
  return *ctx_;
}
llvm::Module& LiftedModule::module() {
  return *mod_;
}
const llvm::Module& LiftedModule::module() const {
  return *mod_;
}

std::string LiftedModule::to_ir_string() const {
  std::string out;
  llvm::raw_string_ostream rso(out);
  mod_->print(rso, nullptr);
  rso.flush();
  return out;
}

std::vector<uint8_t> LiftedModule::to_bitcode() const {
  llvm::SmallVector<char, 0> buf;
  llvm::raw_svector_ostream os(buf);
  llvm::WriteBitcodeToFile(*mod_, os);
  return std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(buf.data()),
                              reinterpret_cast<const uint8_t*>(buf.data() + buf.size()));
}

std::unique_ptr<LiftedModule> LiftedModule::from_bitcode(const std::vector<uint8_t>& bc, Arch arch, VA entry_va) {
  auto lm = std::make_unique<LiftedModule>(arch, "restored", entry_va);
  auto mem = llvm::MemoryBuffer::getMemBufferCopy(llvm::StringRef(reinterpret_cast<const char*>(bc.data()), bc.size()));
  auto parsed = llvm::parseBitcodeFile(mem->getMemBufferRef(), *lm->ctx_);
  if (!parsed) {
    std::string err = llvm::toString(parsed.takeError());
    throw std::runtime_error("Failed to parse LLVM bitcode: " + err);
  }
  lm->mod_ = std::move(*parsed);
  for (const auto& F : *lm->mod_) {
    if (!F.isDeclaration()) {
      lm->func_name_ = F.getName().str();
      break;
    }
  }
  return lm;
}

std::unique_ptr<LiftedModule> LiftedModule::from_ir(const std::string& ir_text, Arch arch, VA entry_va) {
  auto lm = std::make_unique<LiftedModule>(arch, "restored", entry_va);
  llvm::SMDiagnostic err;
  auto parsed = llvm::parseAssemblyString(ir_text, err, *lm->ctx_);
  if (!parsed) {
    std::string msg;
    llvm::raw_string_ostream os(msg);
    err.print("karyo", os);
    throw std::runtime_error("Failed to parse LLVM IR: " + os.str());
  }
  lm->mod_ = std::move(parsed);
  for (const auto& F : *lm->mod_) {
    if (!F.isDeclaration()) {
      lm->func_name_ = F.getName().str();
      break;
    }
  }
  return lm;
}

uint32_t LiftedModule::fold_overlay_constants(const OverlayMap& overlay) {
  uint32_t folded = 0;
  std::vector<llvm::LoadInst*> to_erase;

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    TargetWriteSummary target_writes = TargetWriteSummary::collect(F, arch_);
    for (auto& BB : F) {
      for (auto& I : BB) {
        auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
        if (!li || li->isVolatile() || li->isAtomic()) continue;
        if (li->getPointerAddressSpace() != kTargetAS) continue;

        auto va = extract_const_target_va(li->getPointerOperand(), arch_);
        if (!va) continue;

        llvm::Type* lty = li->getType();
        if (auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(lty)) {
          unsigned bits = int_ty->getBitWidth();
          if (bits == 8 || bits == 16 || bits == 32 || bits == 64) {
            if (target_writes.may_alias(li, *va, bits / 8)) continue;
            auto val = overlay.read_const_uint(*va, bits / 8);
            if (!val) continue;
            li->replaceAllUsesWith(llvm::ConstantInt::get(int_ty, *val, false));
            to_erase.push_back(li);
            ++folded;
          } else if (bits == 128) {
            if (target_writes.may_alias(li, *va, 16)) continue;
            auto lo = overlay.read_const_uint(*va, 8);
            auto hi = overlay.read_const_uint(*va + 8, 8);
            if (!lo || !hi) continue;
            uint64_t words[2] = {*lo, *hi};
            llvm::APInt ap(128, words);
            li->replaceAllUsesWith(llvm::ConstantInt::get(*ctx_, ap));
            to_erase.push_back(li);
            ++folded;
          }
        } else if (lty->isFloatTy()) {
          if (target_writes.may_alias(li, *va, 4)) continue;
          auto val = overlay.read_const_uint(*va, 4);
          if (!val) continue;
          llvm::APFloat apf(llvm::APFloat::IEEEsingle(), llvm::APInt(32, static_cast<uint32_t>(*val)));
          li->replaceAllUsesWith(llvm::ConstantFP::get(*ctx_, apf));
          to_erase.push_back(li);
          ++folded;
        } else if (lty->isDoubleTy()) {
          if (target_writes.may_alias(li, *va, 8)) continue;
          auto val = overlay.read_const_uint(*va, 8);
          if (!val) continue;
          llvm::APFloat apf(llvm::APFloat::IEEEdouble(), llvm::APInt(64, *val));
          li->replaceAllUsesWith(llvm::ConstantFP::get(*ctx_, apf));
          to_erase.push_back(li);
          ++folded;
        }
      }
    }
  }

  for (auto* li : to_erase) {
    li->eraseFromParent();
  }
  return folded;
}

uint32_t LiftedModule::promote_stack() {
  uint32_t promoted = 0;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* stack_alloca = nullptr;
    uint64_t stack_size = 0;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName().starts_with("karyo_stack")) {
          if (auto* arr = llvm::dyn_cast<llvm::ArrayType>(ai->getAllocatedType())) {
            stack_alloca = ai;
            stack_size = arr->getNumElements();
            break;
          }
        }
      }
    }
    if (!stack_alloca || stack_size == 0) continue;

    std::unordered_map<llvm::Value*, std::optional<int64_t>> memo;
    std::unordered_set<llvm::Value*> visiting;

    std::function<std::optional<int64_t>(llvm::Value*)> resolve_off = [&](llvm::Value* val) -> std::optional<int64_t> {
      if (auto it = memo.find(val); it != memo.end()) return it->second;
      if (!visiting.insert(val).second) return std::nullopt;

      std::optional<int64_t> res;
      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(val)) {
        llvm::Value* ptr = pti->getPointerOperand();
        llvm::APInt ap_off(64, 0);
        llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, ap_off, true);
        if (base == stack_alloca) {
          res = ap_off.getSExtValue();
        }
      } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(val)) {
        if (bo->getOpcode() == llvm::Instruction::Add) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) res = *lhs + ci->getSExtValue();
          } else if (auto* ci0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            if (auto rhs = resolve_off(bo->getOperand(1))) res = *rhs + ci0->getSExtValue();
          }
        } else if (bo->getOpcode() == llvm::Instruction::Sub) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            if (auto lhs = resolve_off(bo->getOperand(0))) res = *lhs - ci->getSExtValue();
          }
        }
      } else if (auto* phi = llvm::dyn_cast<llvm::PHINode>(val)) {
        std::optional<int64_t> common;
        bool ok = phi->getNumIncomingValues() > 0;
        for (unsigned i = 0; i < phi->getNumIncomingValues() && ok; ++i) {
          llvm::Value* inc = phi->getIncomingValue(i);
          if (inc == phi) continue;
          auto sub = resolve_off(inc);
          if (!sub) {
            ok = false;
          } else if (!common) {
            common = *sub;
          } else if (*common != *sub) {
            ok = false;
          }
        }
        if (ok && common) res = common;
      }

      visiting.erase(val);
      memo[val] = res;
      return res;
    };

    auto extract_stack_ptr_off = [&](llvm::Value* ptr_op) -> std::optional<int64_t> {
      int64_t extra = 0;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
        llvm::APInt ap(64, 0);
        if (!gep->accumulateConstantOffset(dl, ap)) return std::nullopt;
        extra += ap.getSExtValue();
        ptr_op = gep->getPointerOperand();
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
        if (auto base_off = resolve_off(itp->getOperand(0))) {
          return *base_off + extra;
        }
      }
      return std::nullopt;
    };

    constexpr int64_t kEntryStackOff = 61440;
    const int64_t ptr_bytes = (arch_ == Arch::X86_64) ? 8 : 4;

    // Pre-scan positive-offset local stores (`>= kEntryStackOff`, e.g., Win64 home/shadow space spills)
    // and compute DominatorTree so caller stack arguments are only treated as local spills when
    // dominating stores cover the full loaded byte range.
    llvm::DominatorTree DT(F);
    struct PosStore {
      llvm::StoreInst* si;
      int64_t off;
      uint64_t sz;
    };
    std::vector<PosStore> pos_stores;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          if (auto off = extract_stack_ptr_off(si->getPointerOperand())) {
            if (*off >= kEntryStackOff) {
              uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
              pos_stores.push_back(PosStore{si, *off, sz});
            }
          }
        }
      }
    }
    auto has_dominating_local_store = [&](llvm::LoadInst* li, int64_t load_off, uint64_t load_sz) -> bool {
      for (uint64_t b = 0; b < load_sz; ++b) {
        int64_t byte_off = load_off + static_cast<int64_t>(b);
        bool covered = false;
        for (const auto& ps : pos_stores) {
          if (byte_off >= ps.off && byte_off < ps.off + static_cast<int64_t>(ps.sz) && DT.dominates(ps.si, li)) {
            covered = true;
            break;
          }
        }
        if (!covered) return false;
      }
      return load_sz > 0;
    };

    // Any caller-stack byte (`>= kEntryStackOff + ptr_bytes`) read by a load without a dominating
    // local store must stay in `caller_frame_base` (`addrspace(1)`) for all overlapping loads and
    // stores so conditional caller-stack stores are not split across `stack_alloca` and caller RAM.
    std::unordered_set<int64_t> caller_frame_bytes;
    for (auto& BB : F) {
      for (auto& I : BB) {
        auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
        if (!li || li->getPointerAddressSpace() != kTargetAS) continue;
        uint64_t access_sz = dl.getTypeStoreSize(li->getType());
        auto off = extract_stack_ptr_off(li->getPointerOperand());
        if (off && *off >= kEntryStackOff + ptr_bytes && !has_dominating_local_store(li, *off, access_sz)) {
          for (uint64_t b = 0; b < access_sz; ++b) {
            caller_frame_bytes.insert(*off + static_cast<int64_t>(b));
          }
        }
      }
    }
    auto overlaps_caller_frame = [&](int64_t off, uint64_t sz) -> bool {
      for (uint64_t b = 0; b < sz; ++b) {
        if (caller_frame_bytes.contains(off + static_cast<int64_t>(b))) return true;
      }
      return false;
    };

    llvm::Value* caller_frame_base = nullptr;
    auto get_caller_frame_base = [&]() -> llvm::Value* {
      if (caller_frame_base) return caller_frame_base;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
      llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(mod_.get(), llvm::Intrinsic::addressofreturnaddress,
                                                                {llvm::PointerType::get(*ctx_, 0)});
      caller_frame_base = eb.CreateCall(fn_aora, {}, "caller_sp_base");
      return caller_frame_base;
    };

    auto dyn_stack_offset_in_bounds = [&](int64_t base_off, llvm::Value* dyn_idx, uint64_t access_sz) -> bool {
      if (base_off < 0 || access_sz == 0 || access_sz > stack_size) return false;
      llvm::ConstantRange dyn_r = compute_value_range64(dyn_idx, dl, arch_, 8);
      llvm::ConstantRange full_r = dyn_r.add(llvm::ConstantRange(llvm::APInt(64, static_cast<uint64_t>(base_off))));
      if (full_r.isEmptySet() || full_r.isFullSet() || full_r.isWrappedSet()) return false;
      if (full_r.getUnsignedMax().ugt(stack_size - access_sz)) return false;
      if (!caller_frame_bytes.empty()) {
        uint64_t local_limit = static_cast<uint64_t>(kEntryStackOff + ptr_bytes);
        if (access_sz > local_limit || full_r.getUnsignedMax().ugt(local_limit - access_sz)) return false;
      }
      return true;
    };

    std::vector<llvm::Instruction*> to_erase;
    std::unordered_set<llvm::Instruction*> skipped_unbounded;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          auto off = extract_stack_ptr_off(li->getPointerOperand());
          if (!off) {
            // Dynamic indexed local stack load: `inttoptr(add(stack_base_off, dyn_idx))`
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand())) {
              if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                  bo && bo->getOpcode() == llvm::Instruction::Add) {
                std::optional<int64_t> base_off;
                llvm::Value* dyn_idx = nullptr;
                if (auto o0 = resolve_off(bo->getOperand(0)); o0 && *o0 >= 0 && *o0 < kEntryStackOff) {
                  base_off = o0;
                  dyn_idx = bo->getOperand(1);
                } else if (auto o1 = resolve_off(bo->getOperand(1)); o1 && *o1 >= 0 && *o1 < kEntryStackOff) {
                  base_off = o1;
                  dyn_idx = bo->getOperand(0);
                }
                if (base_off && dyn_idx) {
                  if (dyn_stack_offset_in_bounds(*base_off, dyn_idx, access_sz)) {
                    llvm::IRBuilder<> B(li);
                    auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
                    llvm::Value* idx64 = (arch_ == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty)
                                                              : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                    llvm::Value* full_off = B.CreateAdd(llvm::ConstantInt::get(i64_ty, *base_off), idx64);
                    llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                    auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
                    if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
                      new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
                    }
                    li->replaceAllUsesWith(new_li);
                    to_erase.push_back(li);
                    ++promoted;
                  } else {
                    skipped_unbounded.insert(li);
                  }
                }
              }
            }
            continue;
          }
          if (*off < 0) continue;

          // Caller stack arguments (`[esp + 4..]` on x86, `[rsp + 0x28..]` on x64) not locally spilled:
          // bind via `ptrtoint(@llvm.addressofreturnaddress()) + rel_off` -> `ptr` (addrspace(0)) so
          // host stack accesses stay in addrspace(0) while avoiding BasicAA OOB assumptions on the
          // return-address slot.
          if (*off >= kEntryStackOff + ptr_bytes &&
              (!has_dominating_local_store(li, *off, access_sz) || overlaps_caller_frame(*off, access_sz))) {
            llvm::IRBuilder<> B(li);
            auto* iptr_ty = (arch_ == Arch::X86_64) ? llvm::Type::getInt64Ty(*ctx_) : llvm::Type::getInt32Ty(*ctx_);
            llvm::Value* base_p = get_caller_frame_base();
            llvm::Value* base_int = B.CreatePtrToInt(base_p, iptr_ty, "caller_sp_int");
            llvm::Value* arg_int = B.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, *off - kEntryStackOff));
            llvm::Value* arg_ptr = B.CreateIntToPtr(arg_int, llvm::PointerType::get(*ctx_, 0));
            auto* new_li = B.CreateAlignedLoad(li->getType(), arg_ptr, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
            continue;
          }

          if (static_cast<uint64_t>(*off) + access_sz > stack_size) continue;

          llvm::IRBuilder<> B(li);
          llvm::Value* gep =
              B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
          auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
          if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
            new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
          }
          li->replaceAllUsesWith(new_li);
          to_erase.push_back(li);
          ++promoted;
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          auto off = extract_stack_ptr_off(si->getPointerOperand());
          if (off && *off >= kEntryStackOff + ptr_bytes && overlaps_caller_frame(*off, access_sz)) {
            llvm::IRBuilder<> B(si);
            auto* iptr_ty = (arch_ == Arch::X86_64) ? llvm::Type::getInt64Ty(*ctx_) : llvm::Type::getInt32Ty(*ctx_);
            llvm::Value* base_p = get_caller_frame_base();
            llvm::Value* base_int = B.CreatePtrToInt(base_p, iptr_ty, "caller_sp_int");
            llvm::Value* arg_int = B.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, *off - kEntryStackOff));
            llvm::Value* arg_ptr = B.CreateIntToPtr(arg_int, llvm::PointerType::get(*ctx_, 0));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), arg_ptr, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          if (off && *off >= 0 && static_cast<uint64_t>(*off) + access_sz <= stack_size) {
            llvm::IRBuilder<> B(si);
            llvm::Value* gep =
                B.CreateInBoundsGEP(i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            to_erase.push_back(si);
            ++promoted;
            continue;
          }
          // Dynamic indexed local stack store: `inttoptr(add(stack_base_off, dyn_idx))`
          // (e.g. `mov [rsp + rcx], al` inside XOR string-decryptor loops after __chkstk).
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand())) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                bo && bo->getOpcode() == llvm::Instruction::Add) {
              std::optional<int64_t> base_off;
              llvm::Value* dyn_idx = nullptr;
              if (auto o0 = resolve_off(bo->getOperand(0)); o0 && *o0 >= 0 && *o0 < kEntryStackOff) {
                base_off = o0;
                dyn_idx = bo->getOperand(1);
              } else if (auto o1 = resolve_off(bo->getOperand(1)); o1 && *o1 >= 0 && *o1 < kEntryStackOff) {
                base_off = o1;
                dyn_idx = bo->getOperand(0);
              }
              if (base_off && dyn_idx) {
                if (dyn_stack_offset_in_bounds(*base_off, dyn_idx, access_sz)) {
                  llvm::IRBuilder<> B(si);
                  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
                  llvm::Value* idx64 = (arch_ == Arch::X86) ? B.CreateSExtOrTrunc(dyn_idx, i64_ty)
                                                            : B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                  llvm::Value* full_off = B.CreateAdd(llvm::ConstantInt::get(i64_ty, *base_off), idx64);
                  llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, stack_alloca, full_off);
                  auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
                  if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
                    new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
                  }
                  to_erase.push_back(si);
                  ++promoted;
                } else {
                  skipped_unbounded.insert(si);
                }
              }
            }
          }
        }
      }
    }

    for (auto* inst : to_erase)
      inst->eraseFromParent();

    // Ensure any remaining dynamic `addrspace(1)` loads/stores derived from `stack_alloca`
    // (e.g. PHI-based `rep stosb` pointers) are rebound to `addrspace(0)` so `stack_alloca`
    // is never split across `addrspace(0)` and `addrspace(1)`.
    auto derives_from_stack = [&](llvm::Value* v) -> bool {
      std::unordered_set<llvm::Value*> seen;
      std::vector<llvm::Value*> work{v};
      while (!work.empty()) {
        llvm::Value* cur = work.back();
        work.pop_back();
        if (!cur || !seen.insert(cur).second) continue;
        if (cur == stack_alloca) return true;
        if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
          llvm::APInt ap_off(64, 0);
          if (pti->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, ap_off, true) == stack_alloca) {
            return true;
          }
        } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
          if (llvm::isa<llvm::LoadInst>(inst) || llvm::isa<llvm::CallBase>(inst)) continue;
          for (llvm::Value* op : inst->operands()) {
            if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
              work.push_back(op);
            }
          }
        }
      }
      return false;
    };
    auto* ptr0_ty = llvm::PointerType::get(*ctx_, 0);
    std::vector<llvm::Instruction*> cross_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I); li && li->getPointerAddressSpace() == kTargetAS) {
          if (li->isVolatile() || li->isAtomic() || skipped_unbounded.contains(li)) continue;
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0))) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_li = B.CreateAlignedLoad(li->getType(), p0, li->getAlign(), false);
            if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            li->replaceAllUsesWith(new_li);
            cross_erase.push_back(li);
            ++promoted;
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I); si && si->getPointerAddressSpace() == kTargetAS) {
          if (si->isVolatile() || si->isAtomic() || skipped_unbounded.contains(si)) continue;
          if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(si->getPointerOperand());
              itp && derives_from_stack(itp->getOperand(0))) {
            llvm::IRBuilder<> B(si);
            llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), p0, si->getAlign(), false);
            if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
              new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
            }
            cross_erase.push_back(si);
            ++promoted;
          }
        }
      }
    }
    for (auto* inst : cross_erase) {
      inst->eraseFromParent();
    }
  }
  return promoted;
}

uint32_t LiftedModule::cleanup_partial_regs() {
  using namespace llvm::PatternMatch;
  uint32_t simplified = 0;

  std::deque<llvm::Instruction*> worklist;
  std::unordered_set<llvm::Instruction*> in_wl;
  auto push_inst = [&](llvm::Instruction* inst) {
    if (inst && in_wl.insert(inst).second) {
      worklist.push_back(inst);
    }
  };

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (llvm::isa<llvm::TruncInst>(&I) ||
            (llvm::isa<llvm::BinaryOperator>(&I) && I.getOpcode() == llvm::Instruction::Or)) {
          push_inst(&I);
        }
      }
    }
  }

  while (!worklist.empty()) {
    llvm::Instruction* I = worklist.front();
    worklist.pop_front();
    in_wl.erase(I);

    llvm::IRBuilder<> B(I);
    llvm::Value* rep = nullptr;

    // Pattern 1: trunc_iM(or(and(X, C_mask), Z)) where low M bits of C_mask are 0 -> trunc_iM(Z)
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(I); tr && tr->getDestTy()->isIntegerTy()) {
      unsigned dst_bits = tr->getDestTy()->getIntegerBitWidth();
      llvm::Value *x = nullptr, *z = nullptr;
      const llvm::APInt* c_mask = nullptr;
      llvm::Value* src = tr->getOperand(0);
      if ((match(src, m_Or(m_And(m_Value(x), m_APInt(c_mask)), m_Value(z))) ||
           match(src, m_Or(m_Value(z), m_And(m_Value(x), m_APInt(c_mask))))) &&
          c_mask->trunc(dst_bits).isZero()) {
        rep = B.CreateTruncOrBitCast(z, tr->getDestTy());
      }
    }

    // Pattern 2: dead narrower partial write overwritten by wider partial write:
    // or(and(or(and(X, C1), V1), C2), V2) where C2 clears all bits that ~C1 allowed V1 to set,
    // i.e., (~C1 & C2) == 0 and V1 only touches ~C1 (verified via zext/and).
    if (!rep) {
      llvm::Value *inner_or = nullptr, *v2 = nullptr;
      const llvm::APInt* c2 = nullptr;
      if (match(I, m_c_Or(m_And(m_Value(inner_or), m_APInt(c2)), m_Value(v2)))) {
        llvm::Value *x = nullptr, *v1 = nullptr, *v1_inner = nullptr;
        const llvm::APInt* c1 = nullptr;
        if (match(inner_or, m_c_Or(m_And(m_Value(x), m_APInt(c1)), m_Value(v1)))) {
          llvm::APInt written1 = ~(*c1);
          bool v1_bounded = false;
          if (match(v1, m_ZExt(m_Value(v1_inner))) && v1_inner->getType()->isIntegerTy()) {
            unsigned w = v1_inner->getType()->getIntegerBitWidth();
            if (w < c1->getBitWidth() && llvm::APInt::getLowBitsSet(c1->getBitWidth(), w).isSubsetOf(written1)) {
              v1_bounded = true;
            }
          }
          if (v1_bounded && (written1 & (*c2)).isZero()) {
            llvm::Value* new_and = B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), *c2));
            rep = B.CreateOr(new_and, v2);
          }
        }
      }
    }

    if (rep) {
      for (llvm::User* u : I->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) {
          push_inst(ui);
        }
      }
      if (auto* ri = llvm::dyn_cast<llvm::Instruction>(rep)) {
        push_inst(ri);
      }
      I->replaceAllUsesWith(rep);
      I->eraseFromParent();
      ++simplified;
    }
  }
  return simplified;
}

std::vector<DispatcherInfo> LiftedModule::find_dispatchers() const {
  std::vector<DispatcherInfo> results;
  for (const auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (const auto& BB : F) {
      for (const auto& phi : BB.phis()) {
        if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
        DispatcherInfo info;
        info.block_name = BB.hasName() ? BB.getName().str() : "";
        info.pred_count = phi.getNumIncomingValues();
        info.succ_count = BB.getTerminator()->getNumSuccessors();
        info.has_switch = llvm::isa<llvm::SwitchInst>(BB.getTerminator());
        info.state_phis.push_back(phi.hasName() ? phi.getName().str() : "");
        results.push_back(info);
        break;
      }
    }
  }
  return results;
}

uint32_t LiftedModule::specialize_paths(const PathSpecializeOptions& opts, const OverlayMap* overlay) {
  uint32_t total_bypassed = 0;

  // Hoist PassBuilder + analysis managers once so repeated specialization iterations
  // reuse the parsed cleanup pipeline instead of rebuilding LLVM pass infrastructure.
  llvm::PassBuilder PB;
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  llvm::ModulePassManager cleanup_mpm;
  if (auto err =
          PB.parsePassPipeline(cleanup_mpm, "function(mem2reg,simplifycfg,instcombine<no-verify-fixpoint>,adce)")) {
    llvm::consumeError(std::move(err));
  }

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    uint32_t bb_idx = 0;
    for (auto& BB : F) {
      if (!BB.hasName()) {
        BB.setName("bb_" + std::to_string(bb_idx++));
      } else {
        bb_idx++;
      }
      uint32_t phi_idx = 0;
      for (auto& phi : BB.phis()) {
        if (!phi.hasName()) {
          phi.setName("state_phi_" + std::to_string(phi_idx++));
        } else {
          phi_idx++;
        }
      }
    }
  }

  auto eval_binop = [](unsigned opc, const llvm::APInt& a, const llvm::APInt& b) -> std::optional<llvm::APInt> {
    switch (opc) {
      case llvm::Instruction::Add:
        return a + b;
      case llvm::Instruction::Sub:
        return a - b;
      case llvm::Instruction::Mul:
        return a * b;
      case llvm::Instruction::And:
        return a & b;
      case llvm::Instruction::Or:
        return a | b;
      case llvm::Instruction::Xor:
        return a ^ b;
      case llvm::Instruction::Shl:
        return a.shl(b);
      case llvm::Instruction::LShr:
        return a.lshr(b);
      case llvm::Instruction::AShr:
        return a.ashr(b);
      default:
        return std::nullopt;
    }
  };

  auto eval_dispatch = [&](llvm::BasicBlock* disp_bb, llvm::PHINode* state_phi, const llvm::APInt& state_val,
                           const TargetWriteSummary& target_writes,
                           llvm::BasicBlock* pred_bb = nullptr) -> llvm::BasicBlock* {
    std::unordered_map<llvm::Value*, llvm::APInt> env;
    std::unordered_map<llvm::AllocaInst*, llvm::APInt> alloca_env;
    env[state_phi] = state_val;

    if (pred_bb != nullptr) {
      llvm::BasicBlock* mid_bb = nullptr;
      if (auto* pbr = llvm::dyn_cast<llvm::BranchInst>(pred_bb->getTerminator())) {
        if (pbr->isUnconditional() && pbr->getSuccessor(0) != disp_bb) {
          mid_bb = pbr->getSuccessor(0);
        }
      }
      for (auto& other_phi : disp_bb->phis()) {
        if (&other_phi == state_phi) continue;
        int bidx = other_phi.getBasicBlockIndex(pred_bb);
        if (bidx >= 0) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(other_phi.getIncomingValue(bidx))) {
            env[&other_phi] = ci->getValue();
          }
        } else if (mid_bb != nullptr) {
          int midx = other_phi.getBasicBlockIndex(mid_bb);
          if (midx >= 0) {
            llvm::Value* mv = other_phi.getIncomingValue(midx);
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(mv)) {
              env[&other_phi] = ci->getValue();
            } else if (auto* mphi = llvm::dyn_cast<llvm::PHINode>(mv)) {
              if (mphi->getParent() == mid_bb) {
                int sidx = mphi->getBasicBlockIndex(pred_bb);
                if (sidx >= 0) {
                  if (auto* sci = llvm::dyn_cast<llvm::ConstantInt>(mphi->getIncomingValue(sidx))) {
                    env[&other_phi] = sci->getValue();
                  }
                }
              }
            }
          }
        }
      }

      auto scan_stores = [&](llvm::BasicBlock* b) {
        for (auto& pi : *b) {
          if (llvm::isa<llvm::CallBase>(&pi)) {
            alloca_env.clear();
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&pi)) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(si->getPointerOperand())) {
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(si->getValueOperand())) {
                alloca_env[ai] = ci->getValue();
              } else {
                alloca_env.erase(ai);
              }
            } else if (si->getPointerAddressSpace() == kLocalAS) {
              const llvm::Value* uo = llvm::getUnderlyingObject(si->getPointerOperand());
              if (auto* uai = llvm::dyn_cast_or_null<llvm::AllocaInst>(uo)) {
                alloca_env.erase(const_cast<llvm::AllocaInst*>(uai));
              } else {
                alloca_env.clear();
              }
            }
          }
        }
      };
      if (llvm::BasicBlock* sp = pred_bb->getSinglePredecessor()) {
        scan_stores(sp);
      }
      scan_stores(pred_bb);
    }

    auto get_val = [&](llvm::Value* v) -> std::optional<llvm::APInt> {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return ci->getValue();
      if (auto it = env.find(v); it != env.end()) return it->second;
      return std::nullopt;
    };

    auto resolve_target_ptr_va = [&](llvm::Value* ptr) -> std::optional<VA> {
      auto mask_va = [this](uint64_t v) -> VA { return (arch_ == Arch::X86) ? (v & 0xFFFFFFFFULL) : v; };
      if (auto va = extract_const_target_va(ptr, arch_)) return va;
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
        if (auto v = get_val(itp->getOperand(0))) return mask_va(v->getZExtValue());
      }
      if (auto v = get_val(ptr)) return mask_va(v->getZExtValue());
      return std::nullopt;
    };

    llvm::BasicBlock* cur = disp_bb;
    for (uint32_t step = 0; step < opts.max_hops && cur != nullptr; ++step) {
      if (cur != disp_bb) {
        bool pure_dispatch = true;
        for (auto& I : *cur) {
          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            if (li->getPointerAddressSpace() == kLocalAS && llvm::isa<llvm::AllocaInst>(li->getPointerOperand())) {
              continue;
            }
            if (li->getPointerAddressSpace() == kTargetAS && overlay != nullptr && !li->isVolatile() &&
                !li->isAtomic() && li->getType()->isIntegerTy()) {
              if (auto va = resolve_target_ptr_va(li->getPointerOperand())) {
                uint32_t bsz = cur->getDataLayout().getTypeStoreSize(li->getType());
                if (bsz > 0 && bsz <= 8 && !target_writes.may_alias(li, *va, bsz)) {
                  if (auto r = overlay->read_const_uint(*va, bsz)) {
                    env[&I] = llvm::APInt(bsz * 8, *r);
                    continue;
                  }
                }
              }
            }
            pure_dispatch = false;
            break;
          }
          if (llvm::isa<llvm::PHINode>(&I) || llvm::isa<llvm::StoreInst>(&I) || llvm::isa<llvm::CallBase>(&I) ||
              llvm::isa<llvm::ReturnInst>(&I)) {
            pure_dispatch = false;
            break;
          }
        }
        if (!pure_dispatch) {
          return cur;
        }
      }

      bool all_insts_evaluated = true;
      for (auto& I : *cur) {
        if (llvm::isa<llvm::PHINode>(&I) || I.isTerminator()) continue;
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == kLocalAS) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(li->getPointerOperand())) {
              if (auto it = alloca_env.find(ai); it != alloca_env.end()) {
                if (li->getType()->isIntegerTy() && li->getType()->getIntegerBitWidth() == it->second.getBitWidth()) {
                  env[&I] = it->second;
                  continue;
                }
              }
            }
          }
          if (li->getPointerAddressSpace() == kTargetAS && overlay != nullptr && !li->isVolatile() && !li->isAtomic() &&
              li->getType()->isIntegerTy()) {
            if (auto va = resolve_target_ptr_va(li->getPointerOperand())) {
              uint32_t bsz = cur->getDataLayout().getTypeStoreSize(li->getType());
              if (bsz > 0 && bsz <= 8 && !target_writes.may_alias(li, *va, bsz)) {
                if (auto r = overlay->read_const_uint(*va, bsz)) {
                  env[&I] = llvm::APInt(bsz * 8, *r);
                  continue;
                }
              }
            }
          }
          if (cur == disp_bb) return nullptr;
          return cur;
        } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
          if (auto v = get_val(itp->getOperand(0))) {
            env[&I] = *v;
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
          auto lhs = get_val(ic->getOperand(0));
          auto rhs = get_val(ic->getOperand(1));
          if (lhs && rhs) {
            bool r = llvm::ICmpInst::compare(*lhs, *rhs, ic->getPredicate());
            env[&I] = llvm::APInt(1, r ? 1 : 0);
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          auto lhs = get_val(bo->getOperand(0));
          auto rhs = get_val(bo->getOperand(1));
          if (lhs && rhs) {
            if (auto r = eval_binop(bo->getOpcode(), *lhs, *rhs)) {
              env[&I] = *r;
            } else {
              all_insts_evaluated = false;
            }
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&I)) {
          auto c = get_val(sel->getCondition());
          auto tv = get_val(sel->getTrueValue());
          auto fv = get_val(sel->getFalseValue());
          if (c && tv && fv) {
            env[&I] = c->isOne() ? *tv : *fv;
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(&I)) {
          if (auto v = get_val(ze->getOperand(0))) {
            env[&I] = v->zext(ze->getDestTy()->getIntegerBitWidth());
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* se = llvm::dyn_cast<llvm::SExtInst>(&I)) {
          if (auto v = get_val(se->getOperand(0))) {
            env[&I] = v->sext(se->getDestTy()->getIntegerBitWidth());
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(&I)) {
          if (auto v = get_val(tr->getOperand(0))) {
            env[&I] = v->trunc(tr->getDestTy()->getIntegerBitWidth());
          } else {
            all_insts_evaluated = false;
          }
        } else if (auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&I)) {
          bool ok_ev = false;
          if (auto* intr = llvm::dyn_cast<llvm::IntrinsicInst>(ev->getAggregateOperand())) {
            if (intr->arg_size() >= 2) {
              auto a = get_val(intr->getArgOperand(0));
              auto b = get_val(intr->getArgOperand(1));
              if (a && b) {
                bool ov = false;
                llvm::APInt res_ap(a->getBitWidth(), 0);
                ok_ev = true;
                switch (intr->getIntrinsicID()) {
                  case llvm::Intrinsic::uadd_with_overflow:
                    res_ap = a->uadd_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::sadd_with_overflow:
                    res_ap = a->sadd_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::usub_with_overflow:
                    res_ap = a->usub_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::ssub_with_overflow:
                    res_ap = a->ssub_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::umul_with_overflow:
                    res_ap = a->umul_ov(*b, ov);
                    break;
                  case llvm::Intrinsic::smul_with_overflow:
                    res_ap = a->smul_ov(*b, ov);
                    break;
                  default:
                    ok_ev = false;
                    break;
                }
                if (ok_ev) {
                  env[&I] = (ev->getIndices()[0] == 0) ? res_ap : llvm::APInt(1, ov ? 1 : 0);
                }
              }
            }
          }
          if (!ok_ev) all_insts_evaluated = false;
        } else if (cur == disp_bb) {
          return nullptr;
        } else {
          return cur;
        }
      }

      if (cur != disp_bb) {
        if (!all_insts_evaluated) return cur;
        for (auto& I : *cur) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui->getParent() != cur) {
              return cur;
            }
          }
        }
      }

      llvm::Instruction* term = cur->getTerminator();
      if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
        auto cond = get_val(sw->getCondition());
        if (!cond) return cur == disp_bb ? nullptr : cur;
        auto* ci = llvm::ConstantInt::get(*ctx_, *cond);
        auto case_it = sw->findCaseValue(ci);
        llvm::BasicBlock* next = (case_it == sw->case_default()) ? sw->getDefaultDest() : case_it->getCaseSuccessor();
        if (next == disp_bb) return nullptr;
        if (!next->phis().empty()) return cur == disp_bb ? nullptr : cur;
        cur = next;
      } else if (auto* br = llvm::dyn_cast<llvm::BranchInst>(term)) {
        if (br->isUnconditional()) {
          llvm::BasicBlock* succ = br->getSuccessor(0);
          if (succ == disp_bb) return cur == disp_bb ? nullptr : cur;
          if (!succ->phis().empty()) return cur == disp_bb ? nullptr : cur;
          if (all_insts_evaluated &&
              cur->sizeWithoutDebug() == 1 + std::distance(cur->phis().begin(), cur->phis().end())) {
            cur = succ;
            continue;
          }
          return cur == disp_bb ? nullptr : cur;
        }
        auto cond = get_val(br->getCondition());
        if (!cond) return cur == disp_bb ? nullptr : cur;
        llvm::BasicBlock* next = cond->isOne() ? br->getSuccessor(0) : br->getSuccessor(1);
        if (next == disp_bb) return nullptr;
        if (!next->phis().empty()) return cur == disp_bb ? nullptr : cur;
        cur = next;
      } else {
        return cur == disp_bb ? nullptr : cur;
      }
    }
    return nullptr;
  };

  struct ExprNode {
    bool is_select = false;
    llvm::APInt val;
    llvm::Value* cond = nullptr;
    std::shared_ptr<ExprNode> t_branch;
    std::shared_ptr<ExprNode> f_branch;
  };

  std::function<std::shared_ptr<ExprNode>(unsigned, const std::shared_ptr<ExprNode>&, const std::shared_ptr<ExprNode>&,
                                          uint32_t&)>
      apply_binop = [&](unsigned op, const std::shared_ptr<ExprNode>& lhs, const std::shared_ptr<ExprNode>& rhs,
                        uint32_t& leaf_count) -> std::shared_ptr<ExprNode> {
    if (!lhs || !rhs) return nullptr;
    if (!lhs->is_select && !rhs->is_select) {
      leaf_count++;
      if (leaf_count > 8) return nullptr;
      llvm::APInt res;
      unsigned bits = std::max(lhs->val.getBitWidth(), rhs->val.getBitWidth());
      llvm::APInt lval = lhs->val;
      if (lval.getBitWidth() < bits) lval = lval.zext(bits);
      else if (lval.getBitWidth() > bits) lval = lval.trunc(bits);

      llvm::APInt rval = rhs->val;
      if (rval.getBitWidth() < bits) rval = rval.zext(bits);
      else if (rval.getBitWidth() > bits) rval = rval.trunc(bits);
      switch (op) {
        case llvm::Instruction::Add:
          res = lval + rval;
          break;
        case llvm::Instruction::Sub:
          res = lval - rval;
          break;
        case llvm::Instruction::Xor:
          res = lval ^ rval;
          break;
        case llvm::Instruction::And:
          res = lval & rval;
          break;
        case llvm::Instruction::Or:
          res = lval | rval;
          break;
        case llvm::Instruction::Mul:
          res = lval * rval;
          break;
        case llvm::Instruction::Shl:
          res = lval.shl(rval.getZExtValue());
          break;
        case llvm::Instruction::LShr:
          res = lval.lshr(rval.getZExtValue());
          break;
        case llvm::Instruction::AShr:
          res = lval.ashr(rval.getZExtValue());
          break;
        default:
          return nullptr;
      }
      return std::make_shared<ExprNode>(ExprNode{false, res, nullptr, nullptr, nullptr});
    }
    if (lhs->is_select) {
      auto tb = apply_binop(op, lhs->t_branch, rhs, leaf_count);
      auto fb = apply_binop(op, lhs->f_branch, rhs, leaf_count);
      if (!tb || !fb) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), lhs->cond, tb, fb});
    } else {
      auto tb = apply_binop(op, lhs, rhs->t_branch, leaf_count);
      auto fb = apply_binop(op, lhs, rhs->f_branch, leaf_count);
      if (!tb || !fb) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), rhs->cond, tb, fb});
    }
  };

  std::function<std::shared_ptr<ExprNode>(llvm::Value*, uint32_t, uint32_t&, llvm::BasicBlock*)> eval_inc_expr =
      [&](llvm::Value* v, uint32_t depth, uint32_t& leaf_count,
          llvm::BasicBlock* cur_disp_bb) -> std::shared_ptr<ExprNode> {
    if (depth > 6 || leaf_count >= 8) return nullptr;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      leaf_count++;
      if (leaf_count > 8) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{false, ci->getValue(), nullptr, nullptr, nullptr});
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      unsigned op = bo->getOpcode();
      if (op == llvm::Instruction::Add || op == llvm::Instruction::Sub || op == llvm::Instruction::Xor ||
          op == llvm::Instruction::And || op == llvm::Instruction::Or || op == llvm::Instruction::Mul ||
          op == llvm::Instruction::Shl || op == llvm::Instruction::LShr || op == llvm::Instruction::AShr) {
        auto l = eval_inc_expr(bo->getOperand(0), depth + 1, leaf_count, cur_disp_bb);
        auto r = eval_inc_expr(bo->getOperand(1), depth + 1, leaf_count, cur_disp_bb);
        return apply_binop(op, l, r, leaf_count);
      }
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      if (llvm::isa<llvm::PHINode>(sel->getCondition())) return nullptr;
      if (auto* ci_inst = llvm::dyn_cast<llvm::Instruction>(sel->getCondition())) {
        if (ci_inst->getParent() == cur_disp_bb) return nullptr;
      }
      auto tv = eval_inc_expr(sel->getTrueValue(), depth + 1, leaf_count, cur_disp_bb);
      auto fv = eval_inc_expr(sel->getFalseValue(), depth + 1, leaf_count, cur_disp_bb);
      if (tv && fv) {
        return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), sel->getCondition(), tv, fv});
      }
    }
    if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
      if (auto sub = eval_inc_expr(ze->getOperand(0), depth + 1, leaf_count, cur_disp_bb)) {
        unsigned dst_bits = ze->getType()->getIntegerBitWidth();
        std::function<std::shared_ptr<ExprNode>(const std::shared_ptr<ExprNode>&)> trans =
            [&](const std::shared_ptr<ExprNode>& n) -> std::shared_ptr<ExprNode> {
          if (!n) return nullptr;
          if (!n->is_select) {
            return std::make_shared<ExprNode>(ExprNode{false, n->val.zext(dst_bits), nullptr, nullptr, nullptr});
          }
          return std::make_shared<ExprNode>(
              ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
        };
        return trans(sub);
      }
    }
    if (auto* se = llvm::dyn_cast<llvm::SExtInst>(v)) {
      if (auto sub = eval_inc_expr(se->getOperand(0), depth + 1, leaf_count, cur_disp_bb)) {
        unsigned dst_bits = se->getType()->getIntegerBitWidth();
        std::function<std::shared_ptr<ExprNode>(const std::shared_ptr<ExprNode>&)> trans =
            [&](const std::shared_ptr<ExprNode>& n) -> std::shared_ptr<ExprNode> {
          if (!n) return nullptr;
          if (!n->is_select) {
            return std::make_shared<ExprNode>(ExprNode{false, n->val.sext(dst_bits), nullptr, nullptr, nullptr});
          }
          return std::make_shared<ExprNode>(
              ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
        };
        return trans(sub);
      }
    }
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
      if (auto sub = eval_inc_expr(tr->getOperand(0), depth + 1, leaf_count, cur_disp_bb)) {
        unsigned dst_bits = tr->getType()->getIntegerBitWidth();
        std::function<std::shared_ptr<ExprNode>(const std::shared_ptr<ExprNode>&)> trans =
            [&](const std::shared_ptr<ExprNode>& n) -> std::shared_ptr<ExprNode> {
          if (!n) return nullptr;
          if (!n->is_select) {
            return std::make_shared<ExprNode>(ExprNode{false, n->val.trunc(dst_bits), nullptr, nullptr, nullptr});
          }
          return std::make_shared<ExprNode>(
              ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
        };
        return trans(sub);
      }
    }
    return nullptr;
  };

  struct DecisionNode {
    llvm::BasicBlock* leaf_target = nullptr;
    llvm::Value* cond = nullptr;
    std::shared_ptr<DecisionNode> true_br;
    std::shared_ptr<DecisionNode> false_br;
  };

  std::function<std::shared_ptr<DecisionNode>(llvm::BasicBlock*, llvm::PHINode*, llvm::Value*, llvm::BasicBlock*,
                                              const TargetWriteSummary&)>
      resolve_decision_tree = [&](llvm::BasicBlock* dbb, llvm::PHINode* dphi, llvm::Value* inc,
                                  llvm::BasicBlock* pred_bb,
                                  const TargetWriteSummary& target_writes) -> std::shared_ptr<DecisionNode> {
    uint32_t leaf_c = 0;
    auto expr = eval_inc_expr(inc, 0, leaf_c, dbb);
    if (!expr) return nullptr;

    std::function<std::shared_ptr<DecisionNode>(const std::shared_ptr<ExprNode>&)> convert =
        [&](const std::shared_ptr<ExprNode>& en) -> std::shared_ptr<DecisionNode> {
      if (!en) return nullptr;
      if (!en->is_select) {
        llvm::BasicBlock* dst = eval_dispatch(dbb, dphi, en->val, target_writes, pred_bb);
        if (!dst || dst == dbb) return nullptr;
        return std::make_shared<DecisionNode>(DecisionNode{dst, nullptr, nullptr, nullptr});
      }
      auto dt = convert(en->t_branch);
      auto df = convert(en->f_branch);
      if (!dt || !df) return nullptr;
      if (dt->leaf_target && dt->leaf_target == df->leaf_target) {
        return dt;
      }
      return std::make_shared<DecisionNode>(DecisionNode{nullptr, en->cond, dt, df});
    };
    return convert(expr);
  };

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    bool fn_changed = true;
    uint32_t iter_count = 0;
    while (fn_changed && iter_count < opts.max_iters) {
      fn_changed = false;
      iter_count++;

      {
        std::vector<std::pair<llvm::Instruction*, unsigned>> crit_edges;
        for (auto& BB : F) {
          llvm::Instruction* term = BB.getTerminator();
          if (term->getNumSuccessors() > 1) {
            for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
              if (!term->getSuccessor(s)->phis().empty()) {
                crit_edges.emplace_back(term, s);
              }
            }
          }
        }
        llvm::CriticalEdgeSplittingOptions ceso;
        for (auto& [term, s] : crit_edges) {
          llvm::SplitCriticalEdge(term, s, ceso);
        }
      }

      const TargetWriteSummary target_writes = TargetWriteSummary::collect(F, arch_);

      llvm::BasicBlock* found_disp = nullptr;
      llvm::PHINode* found_phi = nullptr;
      llvm::BasicBlock* opt_merge_pred = nullptr;
      llvm::PHINode* opt_sub_phi = nullptr;

      for (auto& BB : F) {
        if (!opts.target_blocks.empty()) {
          bool match_tb = false;
          for (const auto& tb : opts.target_blocks) {
            if (BB.getName() == tb) {
              match_tb = true;
              break;
            }
          }
          if (!match_tb) continue;
        }

        for (auto& phi : BB.phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
          if (!opts.state_phis.empty()) {
            bool match_sp = false;
            for (const auto& sp : opts.state_phis) {
              if (phi.getName() == sp) {
                match_sp = true;
                break;
              }
            }
            if (!match_sp) continue;
          }

          bool used_in_bb = false;
          for (llvm::User* u : phi.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() == &BB) {
                used_in_bb = true;
                break;
              }
            }
          }
          if (!used_in_bb) continue;

          bool resolves_any = false;
          for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
            llvm::Value* inc = phi.getIncomingValue(i);
            llvm::BasicBlock* pred = phi.getIncomingBlock(i);
            auto* pbr = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
            if (!pbr || !pbr->isUnconditional() || pbr->getSuccessor(0) != &BB) continue;

            if (resolve_decision_tree(&BB, &phi, inc, pred, target_writes) != nullptr) {
              resolves_any = true;
              break;
            }
          }

          if (resolves_any) {
            found_disp = &BB;
            found_phi = &phi;
            break;
          } else {
            // Case A check
            for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
              llvm::Value* inc = phi.getIncomingValue(i);
              llvm::BasicBlock* pred = phi.getIncomingBlock(i);
              auto* pbr = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
              if (!pbr || !pbr->isUnconditional() || pbr->getSuccessor(0) != &BB) continue;

              if (auto* sp = llvm::dyn_cast<llvm::PHINode>(inc)) {
                if (sp->getParent() == pred && pred != &BB && sp->getNumIncomingValues() >= 2 &&
                    pred->sizeWithoutDebug() <= 16) {
                  bool has_call = false;
                  for (auto& I : *pred) {
                    if (llvm::isa<llvm::CallBase>(&I)) {
                      has_call = true;
                      break;
                    }
                  }
                  if (!has_call) {
                    for (unsigned k = 0; k < sp->getNumIncomingValues(); ++k) {
                      llvm::BasicBlock* sub_pred = sp->getIncomingBlock(k);
                      auto* sub_br = llvm::dyn_cast<llvm::BranchInst>(sub_pred->getTerminator());
                      if (sub_br && sub_br->isUnconditional() && sub_br->getSuccessor(0) == pred) {
                        if (resolve_decision_tree(&BB, &phi, sp->getIncomingValue(k), sub_pred, target_writes) !=
                            nullptr) {
                          found_disp = &BB;
                          found_phi = &phi;
                          opt_merge_pred = pred;
                          opt_sub_phi = sp;
                          break;
                        }
                      }
                    }
                  }
                }
              }
              if (opt_merge_pred) break;
            }
            if (found_disp) break;
          }
        }
        if (found_disp) break;
      }

      if (!found_disp || !found_phi) break;

      if (opt_merge_pred && opt_sub_phi) {
        std::vector<llvm::PHINode*> to_demote;
        for (auto& bbb : F) {
          for (auto& p : bbb.phis()) {
            if (&p != found_phi && &p != opt_sub_phi) {
              to_demote.push_back(&p);
            }
          }
        }
        for (auto* p : to_demote) {
          llvm::DemotePHIToStack(p);
        }
        std::vector<llvm::Instruction*> escaping_in_merge;
        for (auto& I : *opt_merge_pred) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() != opt_merge_pred) {
                escaping_in_merge.push_back(&I);
                break;
              }
            }
          }
        }
        for (auto* ei : escaping_in_merge) {
          llvm::DemoteRegToStack(*ei, false);
        }

        std::vector<std::pair<llvm::BasicBlock*, llvm::Value*>> resolvable_edges;
        for (unsigned k = 0; k < opt_sub_phi->getNumIncomingValues(); ++k) {
          llvm::BasicBlock* spred = opt_sub_phi->getIncomingBlock(k);
          auto* sub_br = llvm::dyn_cast<llvm::BranchInst>(spred->getTerminator());
          if (sub_br && sub_br->isUnconditional() && sub_br->getSuccessor(0) == opt_merge_pred) {
            llvm::Value* sinc = opt_sub_phi->getIncomingValue(k);
            if (resolve_decision_tree(found_disp, found_phi, sinc, spred, target_writes) != nullptr) {
              resolvable_edges.push_back({spred, sinc});
            }
          }
        }

        for (auto& [spred, sinc] : resolvable_edges) {
          llvm::ValueToValueMapTy vmap;
          llvm::BasicBlock* opt_clone = llvm::CloneBasicBlock(opt_merge_pred, vmap, ".spec.merge", &F);
          for (auto& I : *opt_clone) {
            llvm::RemapInstruction(&I, vmap);
          }
          if (auto it = vmap.find(opt_sub_phi); it != vmap.end()) {
            if (auto* cloned_phi = llvm::dyn_cast<llvm::PHINode>(it->second)) {
              cloned_phi->replaceAllUsesWith(sinc);
              cloned_phi->eraseFromParent();
            }
          }
          spred->getTerminator()->setSuccessor(0, opt_clone);
          found_phi->addIncoming(sinc, opt_clone);
        }

        for (auto& [spred, sinc] : resolvable_edges) {
          opt_sub_phi->removeIncomingValue(spred, false);
        }
        if (opt_sub_phi->getNumIncomingValues() == 0) {
          opt_sub_phi->eraseFromParent();
        }

        llvm::EliminateUnreachableBlocks(F);
        run_passes("mem2reg,simplifycfg,instcombine,adce");
        fn_changed = true;
        continue;
      }

      struct RedirectPlan {
        llvm::BasicBlock* pred;
        std::shared_ptr<DecisionNode> tree;
      };
      std::vector<RedirectPlan> plans;

      for (unsigned i = 0; i < found_phi->getNumIncomingValues(); ++i) {
        llvm::BasicBlock* pred = found_phi->getIncomingBlock(i);
        auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
        if (!br || !br->isUnconditional() || br->getSuccessor(0) != found_disp) continue;

        llvm::Value* inc = found_phi->getIncomingValue(i);
        if (auto tree = resolve_decision_tree(found_disp, found_phi, inc, pred, target_writes)) {
          plans.push_back({pred, tree});
        }
      }

      if (plans.empty()) break;

      std::vector<llvm::PHINode*> all_phis;
      for (auto& BB : F) {
        for (auto& phi : BB.phis()) {
          all_phis.push_back(&phi);
        }
      }
      for (auto* p : all_phis) {
        llvm::DemotePHIToStack(p);
      }

      {
        std::unordered_map<llvm::BasicBlock*, std::unordered_set<llvm::Instruction*>> needed_per_bb;
        for (auto& I : *found_disp) {
          if (I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (ui->getParent() != found_disp) {
                llvm::BasicBlock* ubb = ui->getParent();
                std::queue<llvm::Instruction*> q;
                q.push(&I);
                while (!q.empty()) {
                  llvm::Instruction* cur_i = q.front();
                  q.pop();
                  if (!needed_per_bb[ubb].insert(cur_i).second) continue;
                  for (llvm::Value* op : cur_i->operands()) {
                    if (auto* op_i = llvm::dyn_cast<llvm::Instruction>(op)) {
                      if (op_i->getParent() == found_disp) q.push(op_i);
                    }
                  }
                }
              }
            }
          }
        }

        for (auto& [ubb, needed] : needed_per_bb) {
          llvm::Instruction* insert_before = &*ubb->getFirstInsertionPt();
          std::unordered_map<llvm::Value*, llvm::Value*> vmap;
          for (auto& I : *found_disp) {
            if (!needed.contains(&I)) continue;
            llvm::Instruction* cloned = I.clone();
            for (unsigned op_idx = 0; op_idx < cloned->getNumOperands(); ++op_idx) {
              if (auto it = vmap.find(cloned->getOperand(op_idx)); it != vmap.end()) {
                cloned->setOperand(op_idx, it->second);
              }
            }
            cloned->insertBefore(insert_before);
            vmap[&I] = cloned;
          }
          for (auto& I : *found_disp) {
            auto it = vmap.find(&I);
            if (it == vmap.end()) continue;
            std::vector<llvm::Use*> uses_in_ubb;
            for (llvm::Use& use : I.uses()) {
              if (auto* ui = llvm::dyn_cast<llvm::Instruction>(use.getUser())) {
                if (ui->getParent() == ubb && !needed.contains(ui)) {
                  bool is_clone = false;
                  for (auto& [orig_k, cl_v] : vmap) {
                    if (cl_v == ui) {
                      is_clone = true;
                      break;
                    }
                  }
                  if (!is_clone) uses_in_ubb.push_back(&use);
                }
              }
            }
            for (llvm::Use* u : uses_in_ubb) {
              u->set(it->second);
            }
          }
        }
      }

      for (const auto& p : plans) {
        p.pred->getTerminator()->eraseFromParent();
        std::function<void(llvm::BasicBlock*, const std::shared_ptr<DecisionNode>&)> emit_decision =
            [&](llvm::BasicBlock* cur_bb, const std::shared_ptr<DecisionNode>& dn) {
              if (dn->leaf_target) {
                llvm::IRBuilder<> B(cur_bb);
                B.CreateBr(dn->leaf_target);
                return;
              }
              llvm::BasicBlock* t_bb = dn->true_br->leaf_target ? dn->true_br->leaf_target
                                                                : llvm::BasicBlock::Create(*ctx_, "spec.true", &F);
              llvm::BasicBlock* f_bb = dn->false_br->leaf_target ? dn->false_br->leaf_target
                                                                 : llvm::BasicBlock::Create(*ctx_, "spec.false", &F);
              llvm::IRBuilder<> B(cur_bb);
              B.CreateCondBr(dn->cond, t_bb, f_bb);
              if (!dn->true_br->leaf_target) emit_decision(t_bb, dn->true_br);
              if (!dn->false_br->leaf_target) emit_decision(f_bb, dn->false_br);
            };
        emit_decision(p.pred, p.tree);
        ++total_bypassed;
        fn_changed = true;
      }

      llvm::EliminateUnreachableBlocks(F);
      MAM.clear();
      FAM.clear();
      LAM.clear();
      CGAM.clear();
      cleanup_mpm.run(*mod_, MAM);
    }
  }

  return total_bypassed;
}

uint32_t LiftedModule::simplify_mba() {
  using namespace llvm::PatternMatch;
  uint32_t total = 0;

  auto same_pair = [](llvm::Value* a, llvm::Value* b, llvm::Value* c, llvm::Value* d) {
    return (a == c && b == d) || (a == d && b == c);
  };

  auto match_2x = [](llvm::Value* v, llvm::Value*& inner) -> bool {
    if (match(v, m_Shl(m_Value(inner), m_SpecificInt(1)))) return true;
    if (match(v, m_c_Mul(m_Value(inner), m_SpecificInt(2)))) return true;
    llvm::Value *x = nullptr, *y = nullptr;
    if (match(v, m_Add(m_Value(x), m_Value(y))) && x == y) {
      inner = x;
      return true;
    }
    return false;
  };

  std::deque<llvm::Instruction*> worklist;
  std::unordered_set<llvm::Instruction*> in_wl;
  auto push_inst = [&](llvm::Instruction* inst) {
    if (!inst) return;
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
      unsigned opc = bo->getOpcode();
      if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
          opc == llvm::Instruction::Or || opc == llvm::Instruction::And) {
        if (in_wl.insert(inst).second) {
          worklist.push_back(inst);
        }
      }
    }
  };

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (auto& BB : F) {
      for (auto& I : BB) {
        push_inst(&I);
      }
    }
  }

  while (!worklist.empty()) {
    llvm::Instruction* I = worklist.front();
    worklist.pop_front();
    in_wl.erase(I);

    llvm::Value *lhs = nullptr, *rhs = nullptr;
    llvm::Value* replacement = nullptr;
    llvm::IRBuilder<> B(I);

    // Pattern 1 & 2: associative add-tree matching (resilient to LLVM Reassociate/-O2)
    // Handles (x ^ y) + ... + 2*(x & y) -> (x + y) + ...
    // and     (x | y) + ... + (x & y)   -> (x + y) + ...
    if (llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Add) {
      std::vector<llvm::Value*> terms;
      std::function<void(llvm::Value*, bool)> collect = [&](llvm::Value* v, bool is_root) {
        if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
          if (bo->getOpcode() == llvm::Instruction::Add && (is_root || bo->hasOneUse())) {
            collect(bo->getOperand(0), false);
            collect(bo->getOperand(1), false);
            return;
          }
        }
        terms.push_back(v);
      };
      collect(I, true);

      bool matched_pair = false;
      for (size_t i = 0; i < terms.size() && !matched_pair; ++i) {
        for (size_t j = 0; j < terms.size() && !matched_pair; ++j) {
          if (i == j) continue;
          llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
          bool is_xor_2and = match(terms[i], m_Xor(m_Value(x), m_Value(y))) && match_2x(terms[j], inner) &&
                             match(inner, m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b);
          bool is_or_and = !is_xor_2and && match(terms[i], m_Or(m_Value(x), m_Value(y))) &&
                           match(terms[j], m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b);
          if (is_xor_2and || is_or_and) {
            llvm::Value* acc = B.CreateAdd(x, y);
            for (size_t k = 0; k < terms.size(); ++k) {
              if (k == i || k == j) continue;
              acc = B.CreateAdd(acc, terms[k]);
            }
            replacement = acc;
            matched_pair = true;
          }
        }
      }
    }

    // Pattern 3: sub-based linear MBA identities
    if (!replacement && match(I, m_Sub(m_Value(lhs), m_Value(rhs)))) {
      llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
      // (x | y) - (x & y) == x ^ y
      if (match(lhs, m_Or(m_Value(x), m_Value(y))) && match(rhs, m_And(m_Value(a), m_Value(b))) &&
          same_pair(x, y, a, b)) {
        replacement = B.CreateXor(x, y);
      }
      // 2*(x | y) - (x ^ y) == x + y
      else if (match_2x(lhs, inner) && match(inner, m_Or(m_Value(x), m_Value(y))) &&
               match(rhs, m_Xor(m_Value(a), m_Value(b))) && same_pair(x, y, a, b)) {
        replacement = B.CreateAdd(x, y);
      }
      // (x + y) - 2*(x & y) == x ^ y
      else if (match(lhs, m_Add(m_Value(x), m_Value(y))) && match_2x(rhs, inner) &&
               match(inner, m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b)) {
        replacement = B.CreateXor(x, y);
      }
      // (x ^ y) - 2*(~x & y) == x - y
      else if (match(lhs, m_Xor(m_Value(x), m_Value(y))) && match_2x(rhs, inner) &&
               match(inner, m_c_And(m_Not(m_Value(a)), m_Value(b))) && same_pair(x, y, a, b)) {
        replacement = B.CreateSub(a, b);
      }
    }

    // Pattern 4: Disjoint-OR / XOR & two's-complement mask identities
    // 4a. ((x & c2) | c3) ^ (x & c1) -> (x & (c1 ^ c2)) ^ c3  when (c2 & c3) == 0
    if (!replacement && llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Xor) {
      llvm::Value *op0 = I->getOperand(0), *op1 = I->getOperand(1);
      const llvm::APInt *c1 = nullptr, *c2 = nullptr;
      // Also fold (v ^ c1) ^ c2 -> v ^ (c1 ^ c2)
      llvm::Value* v_inner = nullptr;
      if (match(op0, m_Xor(m_Value(v_inner), m_APInt(c1))) && match(op1, m_APInt(c2))) {
        replacement = B.CreateXor(v_inner, llvm::ConstantInt::get(I->getType(), *c1 ^ *c2));
      } else {
        auto try_or_xor = [&](llvm::Value* or_side, llvm::Value* and_side) -> llvm::Value* {
          llvm::Value *x1 = nullptr, *x2 = nullptr;
          const llvm::APInt *m1 = nullptr, *m2 = nullptr, *k3 = nullptr;
          if (match(or_side, m_c_Or(m_And(m_Value(x2), m_APInt(m2)), m_APInt(k3))) &&
              match(and_side, m_And(m_Value(x1), m_APInt(m1))) && x1 == x2 && (*m2 & *k3).isZero()) {
            llvm::Value* merged_and = B.CreateAnd(x1, llvm::ConstantInt::get(I->getType(), *m1 ^ *m2));
            return B.CreateXor(merged_and, llvm::ConstantInt::get(I->getType(), *k3));
          }
          return nullptr;
        };
        replacement = try_or_xor(op0, op1);
        if (!replacement) replacement = try_or_xor(op1, op0);
      }
    }

    // 4b. ((x & m) ^ c1) | c2 -> (x & m) ^ (c1 | c2)  when (m & c2) == 0
    if (!replacement && llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::Or) {
      llvm::Value* x = nullptr;
      const llvm::APInt *m = nullptr, *c1 = nullptr, *c2 = nullptr;
      if (match(I, m_c_Or(m_Xor(m_And(m_Value(x), m_APInt(m)), m_APInt(c1)), m_APInt(c2))) && (*m & *c2).isZero()) {
        llvm::Value* xm = B.CreateAnd(x, llvm::ConstantInt::get(I->getType(), *m));
        replacement = B.CreateXor(xm, llvm::ConstantInt::get(I->getType(), *c1 | *c2));
      }
    }

    // 4c. ((c - y) & m) -> (((y + ~c) & m) ^ m) when c < 0 (VMProtect NOR/NAND ~add idiom)
    // and (((z & mask2) + k) & m) -> ((z + k) & m) when ~mask2 = 2^b - 1 and (k & ~mask2) == 0 && (m & ~mask2) == 0
    if (!replacement && llvm::isa<llvm::BinaryOperator>(I) && I->getOpcode() == llvm::Instruction::And) {
      llvm::Value *y = nullptr, *z = nullptr;
      const llvm::APInt *c = nullptr, *m = nullptr, *mask2 = nullptr, *k = nullptr;
      if (match(I, m_And(m_Sub(m_APInt(c), m_Value(y)), m_APInt(m))) && c->isNegative()) {
        llvm::APInt not_c = ~(*c);
        llvm::Value* add_v = B.CreateAdd(y, llvm::ConstantInt::get(I->getType(), not_c));
        llvm::Value* masked = B.CreateAnd(add_v, llvm::ConstantInt::get(I->getType(), *m));
        replacement = B.CreateXor(masked, llvm::ConstantInt::get(I->getType(), *m));
      } else if (match(I, m_And(m_Add(m_And(m_Value(z), m_APInt(mask2)), m_APInt(k)), m_APInt(m)))) {
        llvm::APInt inv_m2 = ~(*mask2);
        if ((inv_m2 + 1).isPowerOf2() && (*k & inv_m2).isZero() && (*m & inv_m2).isZero()) {
          llvm::Value* add_v = B.CreateAdd(z, llvm::ConstantInt::get(I->getType(), *k));
          replacement = B.CreateAnd(add_v, llvm::ConstantInt::get(I->getType(), *m));
        }
      }
    }

    if (replacement) {
      for (llvm::User* u : I->users()) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) {
          push_inst(ui);
        }
      }
      if (auto* ri = llvm::dyn_cast<llvm::Instruction>(replacement)) {
        push_inst(ri);
      }
      I->replaceAllUsesWith(replacement);
      I->eraseFromParent();
      ++total;
      continue;
    }

    // Patterns 5, 6, 7: Ring-linear cancellation, disjoint-mask recombination,
    // and select-add cancellation on scalar integer add/sub trees.
    if (I->getType()->isIntegerTy() &&
        (I->getOpcode() == llvm::Instruction::Add || I->getOpcode() == llvm::Instruction::Sub)) {
      unsigned bw = I->getType()->getIntegerBitWidth();
      llvm::Type* ity = I->getType();

      struct LinearForm {
        std::vector<std::pair<llvm::Value*, llvm::APInt>> terms;
        llvm::APInt const_term;
        bool had_duplicate_var = false;
      };

      auto collect_linear = [&](llvm::Value* root, bool allow_multi_use_root) -> LinearForm {
        LinearForm lf;
        lf.const_term = llvm::APInt::getZero(bw);
        std::vector<std::pair<llvm::Value*, llvm::APInt>> raw;

        std::function<void(llvm::Value*, llvm::APInt, int)> walk = [&](llvm::Value* v, llvm::APInt coeff, int depth) {
          if (coeff.isZero()) return;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            lf.const_term += coeff * ci->getValue();
            return;
          }
          if (depth < 8 && raw.size() < 24) {
            if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
              bool expandable =
                  (depth == 0 && allow_multi_use_root) || bo->hasOneUse() || bo->getOpcode() == llvm::Instruction::Mul;
              if (expandable && bo->getOpcode() == llvm::Instruction::Add) {
                walk(bo->getOperand(0), coeff, depth + 1);
                walk(bo->getOperand(1), coeff, depth + 1);
                return;
              }
              if (expandable && bo->getOpcode() == llvm::Instruction::Sub) {
                walk(bo->getOperand(0), coeff, depth + 1);
                walk(bo->getOperand(1), -coeff, depth + 1);
                return;
              }
              if (bo->getOpcode() == llvm::Instruction::Mul) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
                  walk(bo->getOperand(0), coeff * ci->getValue(), depth + 1);
                  return;
                }
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
                  walk(bo->getOperand(1), coeff * ci->getValue(), depth + 1);
                  return;
                }
              }
            }
          }
          raw.emplace_back(v, coeff);
        };
        walk(root, llvm::APInt(bw, 1), 0);

        for (auto& [val, coeff] : raw) {
          bool found = false;
          for (auto& [ev, ec] : lf.terms) {
            if (ev == val) {
              ec += coeff;
              lf.had_duplicate_var = true;
              found = true;
              break;
            }
          }
          if (!found) {
            lf.terms.emplace_back(val, coeff);
          }
        }
        return lf;
      };

      auto build_linear = [&](const LinearForm& lf) -> llvm::Value* {
        llvm::Value* acc = nullptr;
        auto add_term = [&](llvm::Value* v, const llvm::APInt& coeff) {
          if (coeff.isZero()) return;
          if (coeff.isOne()) {
            acc = acc ? B.CreateAdd(acc, v) : v;
          } else if (coeff.isAllOnes()) {
            acc = acc ? B.CreateSub(acc, v) : B.CreateNeg(v);
          } else {
            llvm::Value* prod = B.CreateMul(v, llvm::ConstantInt::get(ity, coeff));
            acc = acc ? B.CreateAdd(acc, prod) : prod;
          }
        };
        // Emit positive-coefficient terms first so `a - b` is preferred over `(-b) + a`.
        for (const auto& [v, c] : lf.terms) {
          if (!c.isZero() && !c.isAllOnes()) add_term(v, c);
        }
        for (const auto& [v, c] : lf.terms) {
          if (c.isAllOnes()) add_term(v, c);
        }
        if (!lf.const_term.isZero()) {
          llvm::Value* cv = llvm::ConstantInt::get(ity, lf.const_term);
          acc = acc ? B.CreateAdd(acc, cv) : cv;
        }
        if (!acc) {
          acc = llvm::ConstantInt::get(ity, 0);
        }
        return acc;
      };

      LinearForm lf = collect_linear(I, true);

      // Pattern 5: Ring-linear cancellation (e.g. x*C + x*(-C) -> 0, (x*C + K) + x*(-C) -> K).
      if (lf.had_duplicate_var) {
        size_t nonzero_vars = 0;
        for (const auto& [v, c] : lf.terms) {
          if (!c.isZero()) ++nonzero_vars;
        }
        // Only rewrite when combining duplicates actually simplified at least one variable term.
        if (nonzero_vars < lf.terms.size() || lf.terms.size() == 1) {
          replacement = build_linear(lf);
        }
      }

      // Pattern 6: Disjoint-mask recombination: (X & m1) + (X & m2) -> X & (m1 | m2) when (m1 & m2) == 0.
      if (!replacement && lf.terms.size() >= 2) {
        bool merged_mask = false;
        for (size_t i = 0; i < lf.terms.size() && !merged_mask; ++i) {
          if (lf.terms[i].second.isZero()) continue;
          llvm::Value* x1 = nullptr;
          const llvm::APInt* m1 = nullptr;
          if (!match(lf.terms[i].first, m_And(m_Value(x1), m_APInt(m1)))) continue;
          for (size_t j = i + 1; j < lf.terms.size() && !merged_mask; ++j) {
            if (lf.terms[j].second != lf.terms[i].second) continue;
            llvm::Value* x2 = nullptr;
            const llvm::APInt* m2 = nullptr;
            if (!match(lf.terms[j].first, m_And(m_Value(x2), m_APInt(m2)))) continue;
            if (x1 == x2 && (*m1 & *m2).isZero()) {
              llvm::APInt combined = *m1 | *m2;
              llvm::Value* merged_v =
                  combined.isAllOnes() ? x1 : B.CreateAnd(x1, llvm::ConstantInt::get(ity, combined));
              lf.terms[i].first = merged_v;
              lf.terms[j].second = llvm::APInt::getZero(bw);
              merged_mask = true;
            }
          }
        }
        if (merged_mask) {
          replacement = build_linear(lf);
        }
      }

      // Pattern 7: Distribute Add/Sub into a single-use Select when at least one arm cancels a variable term.
      if (!replacement) {
        auto try_select_cancel = [&](llvm::Value* sel_v, llvm::Value* other_v, bool sub_other,
                                     bool other_minus_sel) -> llvm::Value* {
          auto* si = llvm::dyn_cast<llvm::SelectInst>(sel_v);
          if (!si || !si->hasOneUse()) return nullptr;
          LinearForm lf_other = collect_linear(other_v, true);
          if (lf_other.terms.empty()) return nullptr;

          auto check_arm = [&](llvm::Value* arm_v, LinearForm& out_lf) -> bool {
            LinearForm lf_arm = collect_linear(arm_v, true);
            out_lf.const_term = llvm::APInt::getZero(bw);
            if (other_minus_sel) {
              out_lf.const_term = lf_other.const_term - lf_arm.const_term;
            } else if (sub_other) {
              out_lf.const_term = lf_arm.const_term - lf_other.const_term;
            } else {
              out_lf.const_term = lf_arm.const_term + lf_other.const_term;
            }
            out_lf.terms = lf_arm.terms;
            if (other_minus_sel) {
              for (auto& [v, c] : out_lf.terms)
                c = -c;
            }
            bool cancelled = false;
            for (const auto& [ov, oc] : lf_other.terms) {
              llvm::APInt add_c = sub_other ? -oc : oc;
              bool found = false;
              for (auto& [av, ac] : out_lf.terms) {
                if (av == ov) {
                  ac += add_c;
                  if (ac.isZero()) cancelled = true;
                  found = true;
                  break;
                }
              }
              if (!found) {
                out_lf.terms.emplace_back(ov, add_c);
              }
            }
            return cancelled;
          };

          LinearForm lf_true, lf_false;
          bool c_true = check_arm(si->getTrueValue(), lf_true);
          bool c_false = check_arm(si->getFalseValue(), lf_false);
          if (!c_true && !c_false) return nullptr;

          llvm::Value* new_t = build_linear(lf_true);
          llvm::Value* new_f = build_linear(lf_false);
          return B.CreateSelect(si->getCondition(), new_t, new_f);
        };

        llvm::Value* op0 = I->getOperand(0);
        llvm::Value* op1 = I->getOperand(1);
        if (I->getOpcode() == llvm::Instruction::Add) {
          replacement = try_select_cancel(op0, op1, false, false);
          if (!replacement) replacement = try_select_cancel(op1, op0, false, false);
        } else {
          replacement = try_select_cancel(op0, op1, true, false);
          if (!replacement) replacement = try_select_cancel(op1, op0, false, true);
        }
      }

      if (replacement) {
        for (llvm::User* u : I->users()) {
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && ui != I) {
            push_inst(ui);
          }
        }
        if (auto* ri = llvm::dyn_cast<llvm::Instruction>(replacement)) {
          push_inst(ri);
        }
        I->replaceAllUsesWith(replacement);
        I->eraseFromParent();
        ++total;
      }
    }
  }
  return total;
}

uint32_t LiftedModule::simplify_mba_cobra(bool verify_z3, uint32_t max_vars, uint32_t min_ast_size,
                                          uint32_t total_timeout_ms, uint32_t max_exprs) {
  return CoBRAEngine::simplify_module(*this, verify_z3, max_vars, min_ast_size, total_timeout_ms, max_exprs);
}

uint32_t LiftedModule::fold_opaque_predicates(const OverlayMap* overlay, uint32_t timeout_ms) {
  return Z3Engine::fold_opaque_predicates(*this, overlay, timeout_ms);
}

uint32_t LiftedModule::resolve_indirect_branches(const OverlayMap* overlay, uint32_t max_targets, uint32_t timeout_ms) {
  return Z3Engine::resolve_in_module_indirect_branches(*this, overlay, max_targets, timeout_ms);
}

uint32_t LiftedModule::promote_memory_arena(VA base_va, uint32_t size, const std::string& alloca_name, bool zero_init) {
  if (size == 0) return 0;
  uint32_t promoted = 0;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* arena_alloca = nullptr;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName() == alloca_name) {
          if (dl.getTypeAllocSize(ai->getAllocatedType()) >= size) {
            arena_alloca = ai;
          }
          break;
        }
      }
    }
    if (!arena_alloca) {
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().begin());
      auto* arr_ty = llvm::ArrayType::get(i8_ty, size);
      arena_alloca = eb.CreateAlloca(arr_ty, nullptr, alloca_name);
      arena_alloca->setAlignment(llvm::Align(16));
      if (zero_init) {
        eb.CreateMemSet(arena_alloca, llvm::ConstantInt::get(i8_ty, 0), size, llvm::Align(16));
      }
    }

    auto match_arena_int = [&](llvm::Value* int_v, int64_t extra_const, uint64_t access_sz,
                               llvm::IRBuilder<>* B) -> llvm::Value* {
      if (!int_v || access_sz > size) return nullptr;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v)) {
        if (ci->getValue().getActiveBits() > 64) return nullptr;
        uint64_t va = ci->getZExtValue() + static_cast<uint64_t>(extra_const);
        if (va >= base_va && (va - base_va) <= size - access_sz) {
          return llvm::ConstantInt::get(i64_ty, va - base_va);
        }
        return nullptr;
      }

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(int_v)) {
        bool is_add = (bo->getOpcode() == llvm::Instruction::Add);
        bool is_disjoint_or = (bo->getOpcode() == llvm::Instruction::Or) &&
                              llvm::haveNoCommonBitsSet(bo->getOperand(0), bo->getOperand(1), dl);
        if (is_add || is_disjoint_or) {
          for (unsigned side = 0; side < 2; ++side) {
            if (auto* c_base = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(side));
                c_base && c_base->getValue().getActiveBits() <= 64) {
              uint64_t bva = c_base->getZExtValue() + static_cast<uint64_t>(extra_const);
              if (bva >= base_va && (bva - base_va) < size) {
                llvm::Value* dyn_part = bo->getOperand(1 - side);
                uint64_t base_rel = bva - base_va;
                llvm::ConstantRange dyn_r = compute_value_range64(dyn_part, dl, arch_, 8);
                llvm::ConstantRange full_r = dyn_r.add(llvm::ConstantRange(llvm::APInt(64, base_rel)));
                // Provably in-bounds: every runtime offset + access_sz fits within [0, size].
                if (full_r.isEmptySet() || full_r.isFullSet() || full_r.isWrappedSet() ||
                    full_r.getUnsignedMax().ugt(size - access_sz)) {
                  continue;
                }
                if (!B) return dyn_part;  // Dry-run probe: do not emit IR
                if (dyn_part->getType() != i64_ty) {
                  dyn_part = (arch_ == Arch::X86) ? B->CreateSExtOrTrunc(dyn_part, i64_ty)
                                                  : B->CreateZExtOrTrunc(dyn_part, i64_ty);
                }
                return base_rel == 0 ? dyn_part : B->CreateAdd(dyn_part, llvm::ConstantInt::get(i64_ty, base_rel));
              }
            }
          }
        }
      }
      return nullptr;
    };

    auto unwrap_target_int = [&](llvm::Value* ptr_op, int64_t& extra_const) -> llvm::Value* {
      extra_const = 0;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
        llvm::APInt ap(64, 0);
        if (!gep->accumulateConstantOffset(dl, ap)) return nullptr;
        extra_const += ap.getSExtValue();
        ptr_op = gep->getPointerOperand();
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) return itp->getOperand(0);
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_op)) {
        if (ce->getOpcode() == llvm::Instruction::IntToPtr) return ce->getOperand(0);
      }
      return nullptr;
    };

    auto match_arena_offset = [&](llvm::Value* ptr_op, uint64_t access_sz, llvm::IRBuilder<>& B) -> llvm::Value* {
      int64_t extra_const = 0;
      llvm::Value* int_v = unwrap_target_int(ptr_op, extra_const);
      return match_arena_int(int_v, extra_const, access_sz, &B);
    };

    std::vector<llvm::Instruction*> to_erase;
    std::vector<llvm::LoadInst*> select_loads_to_split;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS || li->isVolatile() || li->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(li->getType());
          llvm::IRBuilder<> B(li);
          if (llvm::Value* rel_off = match_arena_offset(li->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
            auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
          } else {
            int64_t extra_const = 0;
            llvm::Value* int_v = unwrap_target_int(li->getPointerOperand(), extra_const);
            if (auto* sel = llvm::dyn_cast_or_null<llvm::SelectInst>(int_v)) {
              if (sel->getCondition()->getType()->isIntegerTy(1)) {
                bool t_in = match_arena_int(sel->getTrueValue(), extra_const, sz, nullptr) != nullptr;
                bool f_in = match_arena_int(sel->getFalseValue(), extra_const, sz, nullptr) != nullptr;
                if (t_in || f_in) {
                  select_loads_to_split.push_back(li);
                }
              }
            }
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS || si->isVolatile() || si->isAtomic()) continue;
          uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          llvm::IRBuilder<> B(si);
          if (llvm::Value* rel_off = match_arena_offset(si->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
            B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), false);
            to_erase.push_back(si);
            ++promoted;
          }
        }
      }
    }
    for (auto* inst : to_erase)
      inst->eraseFromParent();

    // Split mixed-arena `select` loads so the in-arena arm uses `addrspace(0)` (unlocking SROA)
    // while the out-of-arena arm stays in `addrspace(1)`.
    for (llvm::LoadInst* li : select_loads_to_split) {
      int64_t extra_const = 0;
      llvm::Value* int_v = unwrap_target_int(li->getPointerOperand(), extra_const);
      auto* sel = llvm::dyn_cast_or_null<llvm::SelectInst>(int_v);
      if (!sel) continue;
      uint64_t sz = dl.getTypeStoreSize(li->getType());
      llvm::BasicBlock* orig_bb = li->getParent();
      llvm::BasicBlock* merge_bb = orig_bb->splitBasicBlock(li, orig_bb->getName() + ".asel.merge");
      llvm::BasicBlock* t_bb = llvm::BasicBlock::Create(*ctx_, "asel.t", &F, merge_bb);
      llvm::BasicBlock* f_bb = llvm::BasicBlock::Create(*ctx_, "asel.f", &F, merge_bb);
      orig_bb->getTerminator()->eraseFromParent();
      llvm::IRBuilder<> ob(orig_bb);
      ob.CreateCondBr(sel->getCondition(), t_bb, f_bb);

      auto emit_arm = [&](llvm::BasicBlock* arm_bb, llvm::Value* arm_int) -> llvm::Value* {
        llvm::IRBuilder<> ab(arm_bb);
        llvm::Value* loaded = nullptr;
        if (llvm::Value* rel_off = match_arena_int(arm_int, extra_const, sz, &ab)) {
          llvm::Value* gep = ab.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
          loaded = ab.CreateAlignedLoad(li->getType(), gep, li->getAlign(), false);
        } else {
          llvm::Value* addr = arm_int;
          if (extra_const != 0) {
            addr = ab.CreateAdd(addr, llvm::ConstantInt::get(addr->getType(), static_cast<uint64_t>(extra_const)));
          }
          llvm::Value* ptr = ab.CreateIntToPtr(addr, llvm::PointerType::get(*ctx_, kTargetAS));
          loaded = ab.CreateAlignedLoad(li->getType(), ptr, li->getAlign(), false);
        }
        ab.CreateBr(merge_bb);
        return loaded;
      };

      llvm::Value* t_val = emit_arm(t_bb, sel->getTrueValue());
      llvm::Value* f_val = emit_arm(f_bb, sel->getFalseValue());
      llvm::IRBuilder<> mb(li);
      llvm::PHINode* phi = mb.CreatePHI(li->getType(), 2, "asel.val");
      phi->addIncoming(t_val, t_bb);
      phi->addIncoming(f_val, f_bb);
      li->replaceAllUsesWith(phi);
      li->eraseFromParent();
      ++promoted;
    }
  }
  return promoted;
}

uint32_t LiftedModule::cleanup_split_phis() {
  constexpr uint64_t kLow32Mask = 0xFFFFFFFFULL;
  constexpr uint64_t kHigh32Mask = 0xFFFFFFFF00000000ULL;
  constexpr size_t kMaxClosedPhiSet = 64;
  constexpr unsigned kMaxCleanupIters = 256;

  auto match_masked = [](llvm::Value* v, llvm::Value*& base, uint64_t& mask) -> bool {
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      if (bo->getOpcode() == llvm::Instruction::And) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
          if (ci->getBitWidth() <= 64) {
            base = bo->getOperand(0);
            mask = ci->getZExtValue();
            return true;
          }
        }
      }
    }
    return false;
  };

  auto match_bit_recombine = [&](llvm::Value* v, llvm::Value*& a, llvm::Value*& b) -> bool {
    auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (!bo || bo->getOpcode() != llvm::Instruction::Or) return false;
    auto* ty = bo->getType();
    if (!ty->isIntegerTy()) return false;
    unsigned bw = ty->getIntegerBitWidth();
    if (bw != 32 && bw != 64) return false;
    uint64_t full_mask = (bw == 64) ? ~0ULL : kLow32Mask;

    llvm::Value *b0 = nullptr, *b1 = nullptr;
    uint64_t m0 = 0, m1 = 0;
    if (match_masked(bo->getOperand(0), b0, m0) && match_masked(bo->getOperand(1), b1, m1) &&
        ((m0 | m1) == full_mask) && ((m0 & m1) == 0)) {
      a = b0;
      b = b1;
      return true;
    }
    if (bw == 64) {
      for (int side = 0; side < 2; ++side) {
        llvm::Value* op_a = bo->getOperand(side);
        llvm::Value* op_b = bo->getOperand(1 - side);
        if (match_masked(op_a, b0, m0) && m0 == kHigh32Mask) {
          if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(op_b)) {
            if (ze->getOperand(0)->getType()->isIntegerTy(32)) {
              a = b0;
              b = ze->getOperand(0);
              return true;
            }
          }
        }
      }
    }
    return false;
  };

  auto simplify_paired_lo_hi = [&](llvm::Function& F, llvm::DominatorTree& DT) -> bool {
    for (auto& bb : F) {
      for (auto& I : bb) {
        auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        if (!bo || bo->getOpcode() != llvm::Instruction::Or || !bo->getType()->isIntegerTy(64)) {
          continue;
        }
        llvm::Value* lo_base = nullptr;
        uint64_t lo_mask = 0;
        llvm::Value* hi_val = nullptr;
        if (match_masked(bo->getOperand(0), lo_base, lo_mask) && lo_mask == kLow32Mask) {
          hi_val = bo->getOperand(1);
        } else if (match_masked(bo->getOperand(1), lo_base, lo_mask) && lo_mask == kLow32Mask) {
          hi_val = bo->getOperand(0);
        } else {
          continue;
        }

        if (auto* p_lo = llvm::dyn_cast<llvm::PHINode>(lo_base)) {
          if (auto* p_hi = llvm::dyn_cast<llvm::PHINode>(hi_val)) {
            if (p_lo->getParent() == p_hi->getParent() &&
                p_lo->getNumIncomingValues() == p_hi->getNumIncomingValues()) {
              bool all_match = true;
              for (unsigned i = 0; i < p_lo->getNumIncomingValues(); ++i) {
                llvm::BasicBlock* inc_bb = p_lo->getIncomingBlock(i);
                llvm::Value* v_lo = p_lo->getIncomingValue(i);
                llvm::Value* v_hi = p_hi->getIncomingValueForBlock(inc_bb);
                if (!v_hi) {
                  all_match = false;
                  break;
                }
                auto* c_lo = llvm::dyn_cast<llvm::ConstantInt>(v_lo);
                auto* c_hi = llvm::dyn_cast<llvm::ConstantInt>(v_hi);
                if (c_lo && c_hi && c_hi->getZExtValue() == (c_lo->getZExtValue() & kHigh32Mask)) {
                  continue;
                }
                llvm::Value* h_base = nullptr;
                uint64_t h_mask = 0;
                if (match_masked(v_hi, h_base, h_mask) && h_mask == kHigh32Mask && h_base == v_lo) {
                  continue;
                }
                all_match = false;
                break;
              }
              if (all_match) {
                bo->replaceAllUsesWith(p_lo);
                bo->eraseFromParent();
                return true;
              }
            }
          }
        }

        if (auto* s_hi = llvm::dyn_cast<llvm::SelectInst>(hi_val)) {
          if (auto* p_lo = llvm::dyn_cast<llvm::PHINode>(lo_base)) {
            if (p_lo->getNumIncomingValues() == 2 && DT.isReachableFromEntry(p_lo->getParent())) {
              llvm::SelectInst* s_lo = nullptr;
              llvm::BasicBlock* init_bb = nullptr;
              llvm::BasicBlock* back_bb = nullptr;
              for (unsigned i = 0; i < 2; ++i) {
                llvm::Value* inc = p_lo->getIncomingValue(i);
                llvm::BasicBlock* inc_bb = p_lo->getIncomingBlock(i);
                if (inc == bo) {
                  back_bb = inc_bb;
                } else if (auto* sl = llvm::dyn_cast<llvm::SelectInst>(inc)) {
                  s_lo = sl;
                  init_bb = inc_bb;
                }
              }
              llvm::BasicBlock* header = p_lo->getParent();
              bool valid_loop_merge = false;
              if (back_bb != nullptr && init_bb != nullptr && s_lo != nullptr &&
                  s_lo->getCondition() == s_hi->getCondition() && DT.dominates(header, back_bb) &&
                  !DT.dominates(header, init_bb) && s_lo->getParent() != header && DT.dominates(s_lo, p_lo) &&
                  DT.dominates(s_lo, bo)) {
                // Compute the natural loop for backedge back_bb -> header:
                // {header} U {B : B can reach back_bb without passing through header}.
                std::unordered_set<llvm::BasicBlock*> loop_blocks;
                loop_blocks.insert(header);
                if (back_bb != header) {
                  std::queue<llvm::BasicBlock*> work;
                  loop_blocks.insert(back_bb);
                  work.push(back_bb);
                  while (!work.empty()) {
                    llvm::BasicBlock* cur = work.front();
                    work.pop();
                    for (llvm::BasicBlock* pred : llvm::predecessors(cur)) {
                      if (loop_blocks.insert(pred).second) {
                        work.push(pred);
                      }
                    }
                  }
                }
                auto is_loop_invariant = [&](llvm::Value* v) -> bool {
                  auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
                  if (!inst) return true;
                  return !loop_blocks.contains(inst->getParent()) && DT.dominates(inst, header);
                };
                valid_loop_merge = loop_blocks.contains(back_bb) && !loop_blocks.contains(init_bb) &&
                                   is_loop_invariant(s_lo) && is_loop_invariant(s_lo->getCondition()) &&
                                   is_loop_invariant(s_lo->getTrueValue());
              }
              if (valid_loop_merge) {
                llvm::Value* ht_base = nullptr;
                uint64_t ht_mask = 0;
                auto* c_lof = llvm::dyn_cast<llvm::ConstantInt>(s_lo->getFalseValue());
                auto* c_hif = llvm::dyn_cast<llvm::ConstantInt>(s_hi->getFalseValue());
                if (match_masked(s_hi->getTrueValue(), ht_base, ht_mask) && ht_mask == kHigh32Mask &&
                    ht_base == s_lo->getTrueValue() && c_lof && c_hif && (c_lof->getZExtValue() & kHigh32Mask) == 0 &&
                    (c_hif->getZExtValue() & kLow32Mask) == 0) {
                  uint64_t full_c = c_hif->getZExtValue() | c_lof->getZExtValue();
                  llvm::IRBuilder<> ib(s_lo);
                  llvm::Value* merged =
                      ib.CreateSelect(s_lo->getCondition(), s_lo->getTrueValue(), ib.getInt64(full_c));
                  bo->replaceAllUsesWith(merged);
                  bo->eraseFromParent();
                  if (p_lo->hasOneUse()) {
                    p_lo->replaceAllUsesWith(merged);
                    p_lo->eraseFromParent();
                  }
                  return true;
                }
              }
            }
          }
        }
      }
    }
    return false;
  };

  auto collapse_closed_split_phis = [&](llvm::Function& F, llvm::DominatorTree& DT) -> bool {
    auto dominates = [&](llvm::Value* V, llvm::Instruction* I) -> bool {
      if (llvm::isa<llvm::Constant>(V) || llvm::isa<llvm::Argument>(V)) return true;
      if (auto* vi = llvm::dyn_cast<llvm::Instruction>(V)) return DT.dominates(vi, I);
      return false;
    };

    for (auto& bb : F) {
      for (auto& I : bb) {
        auto* phi = llvm::dyn_cast<llvm::PHINode>(&I);
        if (!phi || !phi->getType()->isIntegerTy()) continue;
        unsigned bw = phi->getType()->getIntegerBitWidth();
        if (bw != 32 && bw != 64) continue;

        llvm::SmallVector<llvm::Value*, 4> cands;
        auto add_cand = [&](llvm::Value* v) {
          if (!v || v == phi || v->getType() != phi->getType()) return;
          if (std::find(cands.begin(), cands.end(), v) == cands.end()) cands.push_back(v);
        };
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          llvm::Value* inc = phi->getIncomingValue(i);
          if (!llvm::isa<llvm::PHINode>(inc)) add_cand(inc);
          llvm::Value *a = nullptr, *b = nullptr;
          if (match_bit_recombine(inc, a, b)) {
            if (!llvm::isa<llvm::PHINode>(a)) add_cand(a);
            if (!llvm::isa<llvm::PHINode>(b)) add_cand(b);
          }
        }

        for (llvm::Value* V : cands) {
          if (!dominates(V, phi)) continue;
          std::set<llvm::Value*> S;
          std::deque<llvm::Value*> q;
          S.insert(phi);
          q.push_back(phi);
          bool ok = true;

          auto is_root = [&](llvm::Value* u) -> bool {
            if (u == V) return true;
            if (auto* ti = llvm::dyn_cast<llvm::TruncInst>(u)) {
              if (ti->getOperand(0) == V) return true;
            }
            if (auto* ti = llvm::dyn_cast<llvm::TruncInst>(V)) {
              if (ti->getOperand(0) == u) return true;
            }
            return false;
          };

          while (!q.empty() && ok) {
            llvm::Value* cur = q.front();
            q.pop_front();
            if (is_root(cur)) continue;
            auto* inst = llvm::dyn_cast<llvm::Instruction>(cur);
            if (!inst || !dominates(V, inst)) {
              ok = false;
              break;
            }
            if (auto* p = llvm::dyn_cast<llvm::PHINode>(inst)) {
              for (unsigned i = 0; i < p->getNumIncomingValues(); ++i) {
                llvm::Value* inc = p->getIncomingValue(i);
                if (!is_root(inc) && S.insert(inc).second) q.push_back(inc);
              }
            } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
              for (llvm::Value* arm : {sel->getTrueValue(), sel->getFalseValue()}) {
                if (!is_root(arm) && S.insert(arm).second) q.push_back(arm);
              }
            } else {
              llvm::Value *a = nullptr, *b = nullptr;
              if (match_bit_recombine(inst, a, b)) {
                if (!is_root(a) && S.insert(a).second) q.push_back(a);
                if (!is_root(b) && S.insert(b).second) q.push_back(b);
              } else {
                ok = false;
                break;
              }
            }
            if (S.size() > kMaxClosedPhiSet) {
              ok = false;
              break;
            }
          }

          if (ok) {
            phi->replaceAllUsesWith(V);
            phi->eraseFromParent();
            return true;
          }
        }
      }
    }
    return false;
  };

  uint32_t total = 0;
  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    llvm::DominatorTree DT(F);
    bool progress = true;
    unsigned iter = 0;
    while (progress && ++iter < kMaxCleanupIters) {
      progress = false;
      DT.recalculate(F);
      if (simplify_paired_lo_hi(F, DT) || collapse_closed_split_phis(F, DT)) {
        ++total;
        progress = true;
      }
    }
  }
  return total;
}

uint32_t LiftedModule::forward_alloca_loads() {
  if (!mod_) return 0;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  if (!dl.isLittleEndian()) return 0;

  auto collect_escapes = [](llvm::AllocaInst* ai) -> std::unordered_set<llvm::Instruction*> {
    std::unordered_set<llvm::Instruction*> escapes;
    std::vector<llvm::Value*> work{ai};
    std::unordered_set<llvm::Value*> seen{ai};
    while (!work.empty()) {
      llvm::Value* cur = work.back();
      work.pop_back();
      for (llvm::Use& u : cur->uses()) {
        llvm::User* usr = u.getUser();
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
          if (seen.insert(gep).second) work.push_back(gep);
        } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
          if (seen.insert(bc).second) work.push_back(bc);
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(usr)) {
          if (li->getPointerOperand() != cur) escapes.insert(li);
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
          if (si->getPointerOperand() != cur || si->getValueOperand() == cur) escapes.insert(si);
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
          if (msi->getRawDest() != cur) escapes.insert(msi);
        } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(usr)) {
          auto id = ii->getIntrinsicID();
          if (id != llvm::Intrinsic::lifetime_start && id != llvm::Intrinsic::lifetime_end) {
            escapes.insert(ii);
          }
        } else if (auto* inst = llvm::dyn_cast<llvm::Instruction>(usr)) {
          escapes.insert(inst);
        } else {
          // ConstantExpr or non-instruction use: treat as escaped from entry.
          escapes.insert(ai);
        }
      }
    }
    return escapes;
  };

  auto byte_width_of = [](llvm::Type* t) -> unsigned {
    if (auto* it = llvm::dyn_cast<llvm::IntegerType>(t)) {
      if ((it->getBitWidth() % 8) == 0 && it->getBitWidth() > 0 && it->getBitWidth() <= 128) {
        return it->getBitWidth() / 8;
      }
    } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
      if (auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType())) {
        unsigned tot = et->getBitWidth() * vt->getNumElements();
        if ((et->getBitWidth() % 8) == 0 && tot > 0 && tot <= 128) return tot / 8;
      }
    }
    return 0;
  };

  struct ByteVal {
    bool is_const = false;
    uint8_t cbyte = 0;
    llvm::Value* src = nullptr;
    uint8_t src_byte = 0;
  };

  uint32_t forwarded = 0;
  for (llvm::Function& fn : *mod_) {
    if (fn.isDeclaration() || fn.empty()) continue;

    std::unordered_set<llvm::AllocaInst*> tracked;
    std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> alloca_escapes;
    std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> escaped_on_entry;
    for (llvm::Instruction& inst : fn.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
        auto escs = collect_escapes(ai);
        if (escs.contains(ai)) continue;  // ConstantExpr / unknown escape from entry
        tracked.insert(ai);
        if (!escs.empty()) {
          // BFS from successors of each escaping instruction's block to find all blocks
          // where `ai` is already escaped upon block entry.
          std::unordered_set<llvm::BasicBlock*> esc_entry;
          std::deque<llvm::BasicBlock*> q;
          for (llvm::Instruction* e : escs) {
            for (llvm::BasicBlock* succ : llvm::successors(e->getParent())) {
              if (esc_entry.insert(succ).second) q.push_back(succ);
            }
          }
          while (!q.empty()) {
            llvm::BasicBlock* cur_bb = q.front();
            q.pop_front();
            for (llvm::BasicBlock* succ : llvm::successors(cur_bb)) {
              if (esc_entry.insert(succ).second) q.push_back(succ);
            }
          }
          alloca_escapes[ai] = std::move(escs);
          escaped_on_entry[ai] = std::move(esc_entry);
        }
      }
    }
    if (tracked.empty()) continue;

    auto resolve_ptr = [&](llvm::Value* ptr, llvm::AllocaInst*& out_ai, int64_t& out_off) -> bool {
      llvm::APInt off(dl.getIndexTypeSizeInBits(ptr->getType()), 0);
      llvm::Value* base = ptr->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
      if (!ai || !tracked.contains(ai)) return false;
      out_ai = ai;
      out_off = off.getSExtValue();
      return true;
    };

    auto find_underlying_tracked = [&](llvm::Value* ptr) -> llvm::AllocaInst* {
      llvm::Value* base = ptr->stripPointerCastsAndAliases();
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(base)) {
        base = gep->getPointerOperand()->stripPointerCastsAndAliases();
      }
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(base);
      return (ai && tracked.contains(ai)) ? ai : nullptr;
    };

    for (llvm::BasicBlock& bb : fn) {
      std::unordered_map<llvm::AllocaInst*, std::map<int64_t, ByteVal>> state;
      std::unordered_set<llvm::AllocaInst*> currently_escaped;
      for (const auto& [ai, bset] : escaped_on_entry) {
        if (bset.contains(&bb)) currently_escaped.insert(ai);
      }
      std::vector<llvm::LoadInst*> to_erase;

      for (llvm::Instruction& inst : bb) {
        // Flip any alloca whose escaping instruction executes here.
        for (const auto& [ai, eset] : alloca_escapes) {
          if (eset.contains(&inst)) currently_escaped.insert(ai);
        }
        if (auto* cb = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          if (!llvm::isa<llvm::MemSetInst>(cb)) {
            auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(cb);
            bool is_lifetime = ii && (ii->getIntrinsicID() == llvm::Intrinsic::lifetime_start ||
                                      ii->getIntrinsicID() == llvm::Intrinsic::lifetime_end);
            if (!is_lifetime && !cb->doesNotAccessMemory() && !cb->onlyReadsMemory()) {
              for (llvm::AllocaInst* eai : currently_escaped)
                state[eai].clear();
            }
          }
        }
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!resolve_ptr(si->getPointerOperand(), ai, off)) {
            if (auto* uai = find_underlying_tracked(si->getPointerOperand())) {
              state[uai].clear();
            } else {
              // Store through an arbitrary/addrspace(1) pointer may alias any currently-escaped alloca.
              for (llvm::AllocaInst* eai : currently_escaped)
                state[eai].clear();
            }
            continue;
          }
          llvm::Value* val = si->getValueOperand();
          unsigned w = byte_width_of(val->getType());
          if (si->isVolatile() || si->isAtomic() || off < 0 || w == 0) {
            state[ai].clear();
            continue;
          }
          auto& bmap = state[ai];
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(val)) {
            const llvm::APInt& cv = ci->getValue();
            for (unsigned k = 0; k < w; ++k) {
              uint8_t byte_v = static_cast<uint8_t>(cv.lshr(k * 8).trunc(8).getZExtValue());
              bmap[off + k] = ByteVal{true, byte_v, nullptr, 0};
            }
          } else {
            for (unsigned k = 0; k < w; ++k) {
              bmap[off + k] = ByteVal{false, 0, val, static_cast<uint8_t>(k)};
            }
          }
        } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(&inst)) {
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!resolve_ptr(msi->getRawDest(), ai, off)) {
            if (auto* uai = find_underlying_tracked(msi->getRawDest())) state[uai].clear();
            continue;
          }
          auto* cval = llvm::dyn_cast<llvm::ConstantInt>(msi->getValue());
          auto* clen = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
          if (!cval || !clen || off < 0 || clen->getZExtValue() > 4096) {
            state[ai].clear();
            continue;
          }
          uint8_t fill = static_cast<uint8_t>(cval->getZExtValue());
          uint64_t len = clen->getZExtValue();
          auto& bmap = state[ai];
          for (uint64_t k = 0; k < len; ++k) {
            bmap[off + static_cast<int64_t>(k)] = ByteVal{true, fill, nullptr, 0};
          }
        } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
          if (li->isVolatile() || li->isAtomic()) continue;
          unsigned w = byte_width_of(li->getType());
          if (w == 0) continue;
          unsigned bits = w * 8;
          auto* wide_ity = llvm::Type::getIntNTy(*ctx_, bits);
          llvm::AllocaInst* ai = nullptr;
          int64_t off = 0;
          if (!resolve_ptr(li->getPointerOperand(), ai, off) || off < 0) continue;
          auto sit = state.find(ai);
          if (sit == state.end()) continue;
          const auto& bmap = sit->second;
          bool all_known = true;
          std::array<ByteVal, 16> bytes{};
          for (unsigned k = 0; k < w; ++k) {
            auto bit = bmap.find(off + k);
            if (bit == bmap.end()) {
              all_known = false;
              break;
            }
            bytes[k] = bit->second;
          }
          if (!all_known) continue;

          llvm::IRBuilder<> ir(li);
          llvm::APInt const_acc(bits, 0);
          llvm::Value* dyn_acc = nullptr;
          unsigned k = 0;
          while (k < w) {
            if (bytes[k].is_const) {
              const_acc |= llvm::APInt(bits, bytes[k].cbyte).shl(k * 8);
              ++k;
              continue;
            }
            llvm::Value* src = bytes[k].src;
            unsigned src_start = bytes[k].src_byte;
            unsigned run = 1;
            while (k + run < w && !bytes[k + run].is_const && bytes[k + run].src == src &&
                   bytes[k + run].src_byte == src_start + run) {
              ++run;
            }
            llvm::Value* piece = src;
            if (piece->getType()->isVectorTy()) {
              unsigned sbits = static_cast<unsigned>(dl.getTypeSizeInBits(piece->getType()).getFixedValue());
              piece = ir.CreateBitCast(piece, llvm::Type::getIntNTy(*ctx_, sbits));
            }
            if (src_start > 0) {
              piece = ir.CreateLShr(piece, llvm::ConstantInt::get(piece->getType(), src_start * 8));
            }
            auto* run_ty = llvm::Type::getIntNTy(*ctx_, run * 8);
            if (piece->getType() != run_ty) {
              piece = ir.CreateTrunc(piece, run_ty);
            }
            if (piece->getType() != wide_ity) {
              piece = ir.CreateZExt(piece, wide_ity);
            }
            if (k > 0) {
              piece = ir.CreateShl(piece, llvm::ConstantInt::get(wide_ity, k * 8));
            }
            dyn_acc = dyn_acc ? ir.CreateOr(dyn_acc, piece) : piece;
            k += run;
          }

          llvm::Value* repl = nullptr;
          if (!dyn_acc) {
            repl = llvm::ConstantInt::get(*ctx_, const_acc);
          } else if (!const_acc.isZero()) {
            repl = ir.CreateOr(dyn_acc, llvm::ConstantInt::get(*ctx_, const_acc));
          } else {
            repl = dyn_acc;
          }
          if (li->getType()->isVectorTy()) {
            repl = ir.CreateBitCast(repl, li->getType());
          }
          li->replaceAllUsesWith(repl);
          to_erase.push_back(li);
          ++forwarded;
        }
      }
      for (llvm::LoadInst* li : to_erase)
        li->eraseFromParent();
    }
  }
  return forwarded;
}

IRMetrics LiftedModule::run_passes(const std::string& pipeline, const OverlayMap* overlay) {
  if (pipeline.empty()) return metrics();

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;

  llvm::PassBuilder PB;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  register_karyo_passes(PB, *this, overlay);

  // If the caller already passed structured NewPM syntax (contains '(' or ')'), parse directly.
  if (pipeline.find('(') != std::string::npos || pipeline.find(')') != std::string::npos) {
    llvm::ModulePassManager MPM;
    if (auto err = PB.parsePassPipeline(MPM, pipeline)) {
      throw std::runtime_error("Invalid LLVM pass pipeline '" + pipeline + "': " + llvm::toString(std::move(err)));
    }
    MPM.run(*mod_, MAM);
  } else {
    // Split flat comma-separated pipeline into module-level items (Karyo PassInfoMixin passes,
    // `default<O*>`, and LLVM module passes) and function-level pass groups wrapped in `function(...)`.
    std::vector<std::string> tokens;
    {
      std::stringstream ss(pipeline);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        if (!tok.empty()) tokens.push_back(tok);
      }
    }

    auto is_module_level = [&](const std::string& tok) -> bool {
      if (is_karyo_pass_name(tok) || tok.starts_with("default<")) return true;
      llvm::FunctionPassManager probe_fpm;
      if (auto err = PB.parsePassPipeline(probe_fpm, tok)) {
        llvm::consumeError(std::move(err));
        return true;
      }
      return false;
    };

    std::vector<std::string> module_elems;
    std::vector<std::string> pending_fn;
    auto flush_fn = [&]() {
      if (pending_fn.empty()) return;
      std::string group = "function(";
      for (size_t i = 0; i < pending_fn.size(); ++i) {
        if (i > 0) group += ",";
        group += pending_fn[i];
      }
      group += ")";
      module_elems.push_back(std::move(group));
      pending_fn.clear();
    };

    for (const auto& tok : tokens) {
      std::string norm = (tok == "instcombine") ? "instcombine<max-iterations=4>" : tok;
      if (is_module_level(norm)) {
        flush_fn();
        module_elems.push_back(std::move(norm));
      } else {
        pending_fn.push_back(std::move(norm));
      }
    }
    flush_fn();

    if (!module_elems.empty()) {
      std::string joined;
      for (size_t i = 0; i < module_elems.size(); ++i) {
        if (i > 0) joined += ",";
        joined += module_elems[i];
      }
      llvm::ModulePassManager MPM;
      if (auto err = PB.parsePassPipeline(MPM, joined)) {
        throw std::runtime_error("Invalid LLVM pass pipeline '" + joined + "': " + llvm::toString(std::move(err)));
      }
      MPM.run(*mod_, MAM);
    }
  }

  return metrics();
}

IRMetrics LiftedModule::metrics() const {
  IRMetrics m;
  for (const auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (const auto& BB : F) {
      ++m.block_count;
      for (const auto& I : BB) {
        ++m.insn_count;
        if (llvm::isa<llvm::AllocaInst>(&I)) ++m.alloca_count;
        if (llvm::isa<llvm::LoadInst>(&I)) ++m.load_count;
        if (llvm::isa<llvm::StoreInst>(&I)) ++m.store_count;
        if (llvm::isa<llvm::IndirectBrInst>(&I)) ++m.indirect_br_count;
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (auto* callee = ci->getCalledFunction()) {
            if (callee->getName().starts_with("karyo.")) {
              ++m.intrinsic_count;
              if (callee->getName() == "karyo.jump_indirect") {
                ++m.indirect_br_count;
              }
            }
          }
        }
      }
    }
  }
  return m;
}

bool LiftedModule::verify(std::string* error_out) const {
  std::string err;
  llvm::raw_string_ostream rso(err);
  bool broken = llvm::verifyModule(*mod_, &rso);
  rso.flush();
  if (error_out) *error_out = err;
  return !broken;
}

namespace {

constexpr uint64_t kMaxAggregateLeaves = 4096;

bool contains_poison_constant(const llvm::Constant* c, llvm::SmallPtrSetImpl<const llvm::Constant*>& visited) {
  if (!c) return false;
  if (llvm::isa<llvm::PoisonValue>(c)) return true;
  if (llvm::isa<llvm::GlobalValue>(c)) return false;
  if (!visited.insert(c).second) return false;
  for (const llvm::Use& op : c->operands()) {
    if (const auto* sub = llvm::dyn_cast<llvm::Constant>(op.get())) {
      if (contains_poison_constant(sub, visited)) return true;
    }
  }
  return false;
}

bool insert_element_chain_overwrites_all(const llvm::InsertElementInst* ie, uint64_t num_lanes,
                                         std::vector<bool> covered, uint64_t covered_count) {
  const auto* idx_ci = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
  if (!idx_ci) return false;
  const llvm::APInt& idx_ap = idx_ci->getValue();
  if (idx_ap.uge(num_lanes)) return false;
  const uint64_t lane = idx_ap.getZExtValue();
  if (!covered[lane]) {
    covered[lane] = true;
    ++covered_count;
  }
  if (covered_count == num_lanes) return true;
  if (ie->use_empty()) return false;
  for (const llvm::Use& u : ie->uses()) {
    const auto* next_ie = llvm::dyn_cast<llvm::InsertElementInst>(u.getUser());
    if (!next_ie || u.getOperandNo() != 0) return false;
    if (!insert_element_chain_overwrites_all(next_ie, num_lanes, covered, covered_count)) {
      return false;
    }
  }
  return true;
}

std::optional<uint64_t> aggregate_leaf_count(const llvm::Type* ty, uint64_t max_leaves) {
  if (!ty) return std::nullopt;
  if (const auto* st = llvm::dyn_cast<llvm::StructType>(ty)) {
    uint64_t total = 0;
    for (unsigned i = 0; i < st->getNumElements(); ++i) {
      auto sub = aggregate_leaf_count(st->getElementType(i), max_leaves - total);
      if (!sub) return std::nullopt;
      total += *sub;
      if (total > max_leaves) return std::nullopt;
    }
    return total;
  }
  if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
    uint64_t n = at->getNumElements();
    if (n == 0) return 0;
    auto elem = aggregate_leaf_count(at->getElementType(), max_leaves);
    if (!elem) return std::nullopt;
    if (*elem == 0) return 0;
    if (n > max_leaves / *elem) return std::nullopt;
    return n * (*elem);
  }
  return 1;
}

std::optional<std::pair<uint64_t, uint64_t>> insert_value_leaf_range(const llvm::Type* agg_ty,
                                                                     llvm::ArrayRef<unsigned> indices,
                                                                     uint64_t max_leaves) {
  uint64_t offset = 0;
  const llvm::Type* cur = agg_ty;
  for (unsigned idx : indices) {
    if (const auto* st = llvm::dyn_cast<llvm::StructType>(cur)) {
      if (idx >= st->getNumElements()) return std::nullopt;
      for (unsigned k = 0; k < idx; ++k) {
        auto sub = aggregate_leaf_count(st->getElementType(k), max_leaves);
        if (!sub) return std::nullopt;
        offset += *sub;
      }
      cur = st->getElementType(idx);
    } else if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(cur)) {
      if (idx >= at->getNumElements()) return std::nullopt;
      auto elem = aggregate_leaf_count(at->getElementType(), max_leaves);
      if (!elem) return std::nullopt;
      offset += static_cast<uint64_t>(idx) * (*elem);
      cur = at->getElementType();
    } else {
      return std::nullopt;
    }
  }
  auto span = aggregate_leaf_count(cur, max_leaves);
  if (!span) return std::nullopt;
  return std::make_pair(offset, *span);
}

bool insert_value_chain_overwrites_all(const llvm::InsertValueInst* iv, const llvm::Type* agg_ty, uint64_t total_leaves,
                                       std::vector<bool> covered, uint64_t covered_count) {
  auto range = insert_value_leaf_range(agg_ty, iv->getIndices(), kMaxAggregateLeaves);
  if (!range) return false;
  auto [offset, span] = *range;
  if (offset + span > total_leaves) return false;
  for (uint64_t i = offset; i < offset + span; ++i) {
    if (!covered[i]) {
      covered[i] = true;
      ++covered_count;
    }
  }
  if (covered_count == total_leaves) return true;
  if (iv->use_empty()) return false;
  for (const llvm::Use& u : iv->uses()) {
    const auto* next_iv = llvm::dyn_cast<llvm::InsertValueInst>(u.getUser());
    if (!next_iv || u.getOperandNo() != 0) return false;
    if (!insert_value_chain_overwrites_all(next_iv, agg_ty, total_leaves, covered, covered_count)) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool verify_no_leaked_poison(const llvm::Module& mod, std::string* error_out) {
  auto report_error = [&](const llvm::Function& F, const llvm::Instruction& I, unsigned op_idx, const char* reason) {
    if (!error_out) return;
    std::string msg;
    llvm::raw_string_ostream rso(msg);
    rso << "Leaked PoisonValue in function @" << F.getName() << " at operand " << op_idx << " (" << reason
        << "): " << I;
    rso.flush();
    *error_out = std::move(msg);
  };

  for (const llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;
    for (const llvm::BasicBlock& BB : F) {
      for (const llvm::Instruction& I : BB) {
        for (const llvm::Use& U : I.operands()) {
          const llvm::Value* op = U.get();
          const unsigned op_idx = U.getOperandNo();
          if (llvm::isa<llvm::PoisonValue>(op)) {
            if (const auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(&I)) {
              if (op_idx == 0) {
                if (const auto* fvt = llvm::dyn_cast<llvm::FixedVectorType>(ie->getType())) {
                  const uint64_t n = fvt->getNumElements();
                  if (n > 0 && n <= kMaxAggregateLeaves &&
                      insert_element_chain_overwrites_all(ie, n, std::vector<bool>(n, false), 0)) {
                    continue;
                  }
                }
              }
              report_error(F, I, op_idx, "insertelement does not completely overwrite poison vector");
              return false;
            }
            if (const auto* iv = llvm::dyn_cast<llvm::InsertValueInst>(&I)) {
              if (op_idx == 0) {
                if (auto total = aggregate_leaf_count(iv->getType(), kMaxAggregateLeaves);
                    total && *total > 0 &&
                    insert_value_chain_overwrites_all(iv, iv->getType(), *total, std::vector<bool>(*total, false), 0)) {
                  continue;
                }
              }
              report_error(F, I, op_idx, "insertvalue does not completely overwrite poison aggregate");
              return false;
            }
            report_error(F, I, op_idx, "direct PoisonValue operand");
            return false;
          }
          if (const auto* c = llvm::dyn_cast<llvm::Constant>(op)) {
            llvm::SmallPtrSet<const llvm::Constant*, 16> visited;
            if (contains_poison_constant(c, visited)) {
              report_error(F, I, op_idx, "constant operand contains PoisonValue");
              return false;
            }
          }
        }
      }
    }
  }
  return true;
}

bool LiftedModule::verify_no_leaked_poison(std::string* error_out) const {
  if (!mod_) {
    if (error_out) *error_out = "LiftedModule has null llvm::Module";
    return false;
  }
  return karyo::verify_no_leaked_poison(*mod_, error_out);
}

std::unordered_map<std::string, VA> LiftedModule::extern_symbols() const {
  std::unordered_map<std::string, VA> out;
  if (!mod_) return out;
  if (auto* nmd = mod_->getNamedMetadata("karyo.extern_syms")) {
    for (unsigned i = 0; i < nmd->getNumOperands(); ++i) {
      const llvm::MDNode* node = nmd->getOperand(i);
      if (!node || node->getNumOperands() < 2) continue;
      auto* sym_md = llvm::dyn_cast<llvm::MDString>(node->getOperand(0));
      auto* va_md = llvm::dyn_cast<llvm::ConstantAsMetadata>(node->getOperand(1));
      if (!sym_md || !va_md) continue;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(va_md->getValue())) {
        out[sym_md->getString().str()] = ci->getZExtValue();
      }
    }
  }
  return out;
}

std::vector<uint8_t> LiftedModule::emit_coff_object() const {
  // Refuse to compile incomplete IR that still contains live `@karyo.intrinsic.unexplored` leaves.
  if (const llvm::Function* unexp = mod_->getFunction("karyo.intrinsic.unexplored")) {
    size_t live_calls = 0;
    for (const llvm::User* U : unexp->users()) {
      if (llvm::isa<llvm::CallBase>(U)) {
        ++live_calls;
      }
    }
    if (live_calls > 0) {
      throw std::runtime_error("LiftedModule::emit_coff_object: refusing to compile incomplete IR containing " +
                               std::to_string(live_calls) + " `@karyo.intrinsic.unexplored` leaf call(s)");
    }
  }

  init_llvm_x86_once();

  std::string triple_str = windows_triple(arch_);
  std::string err;
  const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple_str, err);
  if (!target) {
    throw std::runtime_error("LLVM TargetRegistry lookup failed for " + triple_str + ": " + err);
  }

  llvm::TargetOptions opt;
  auto rm = std::optional<llvm::Reloc::Model>(llvm::Reloc::PIC_);
  // Enable SSE2 on 32-bit x86 so IEEE-754 float/double IR lowers to SSE/SSE2 instructions
  // (`cvtsi2ss`, `ucomiss`, etc.) rather than 80-bit x87 extended precision (`fild`/`fucompp`).
  const std::string features = (arch_ == Arch::X86) ? "+sse2" : "";
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(triple_str, "generic", features, opt, rm));
  if (!tm) {
    throw std::runtime_error("Failed to create LLVM TargetMachine for " + triple_str);
  }

  // Clone module so codegen passes & addrspace legalization don't mutate the lifted IR
  auto cloned = llvm::CloneModule(*mod_);
  cloned->setDataLayout(tm->createDataLayout());
  cloned->setTargetTriple(triple_str);

  // Lower addrspace(1) loads/stores/inttoptr to addrspace(0) for native X86 COFF codegen.
  // Constant image-neighborhood VAs are lowered to external DSO-local `__karyo_va_<hex>` globals
  // so LLVM emits real COFF relocations (RIP-relative REL32 on x64, DIR32 + HIGHLOW on x86).
  llvm::LLVMContext& c = cloned->getContext();
  auto* ptr0 = llvm::PointerType::get(c, 0);
  auto* i8_ty = llvm::Type::getInt8Ty(c);
  auto try_symbolic_va_ptr = [&](llvm::Value* p) -> llvm::Value* {
    if (entry_va_ == 0) return nullptr;
    llvm::Value* int_op = nullptr;
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
      int_op = itp->getOperand(0);
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(p); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
      int_op = ce->getOperand(0);
    }
    auto* ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(int_op);
    if (!ci || ci->getBitWidth() > 64) return nullptr;
    VA va = ci->getZExtValue();
    // Only symbolize VAs within the same 256 MB image neighborhood as entry_va_ (not TEB/stack/sentinel)
    if (va < 0x10000ULL || (va & ~0xFFFFFFFULL) != (entry_va_ & ~0xFFFFFFFULL)) return nullptr;
    std::ostringstream ss;
    ss << "__karyo_va_" << std::hex << va;
    std::string sym = ss.str();
    if (auto* existing = cloned->getNamedValue(sym)) {
      return existing;
    }
    auto* gv = new llvm::GlobalVariable(*cloned, i8_ty, /*isConstant=*/false, llvm::GlobalValue::ExternalLinkage,
                                        /*Initializer=*/nullptr, sym);
    gv->setDSOLocal(true);
    return gv;
  };
  for (auto& F : *cloned) {
    if (F.isDeclaration()) continue;
    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p = li->getPointerOperand();
            if (llvm::Value* sym_p = try_symbolic_va_ptr(p)) {
              p = sym_p;
            } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
              p = B.CreateIntToPtr(itp->getOperand(0), ptr0);
            } else {
              p = B.CreateAddrSpaceCast(p, ptr0);
            }
            auto* new_li = B.CreateAlignedLoad(li->getType(), p, li->getAlign(), li->isVolatile());
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(si);
            llvm::Value* p = si->getPointerOperand();
            if (llvm::Value* sym_p = try_symbolic_va_ptr(p)) {
              p = sym_p;
            } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
              p = B.CreateIntToPtr(itp->getOperand(0), ptr0);
            } else {
              p = B.CreateAddrSpaceCast(p, ptr0);
            }
            B.CreateAlignedStore(si->getValueOperand(), p, si->getAlign(), si->isVolatile());
            to_erase.push_back(si);
          }
        } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (auto* cf = ci->getCalledFunction()) {
            if (cf->getName() == "karyo.x86.cpuid") {
              llvm::IRBuilder<> B(ci);
              auto* ia = llvm::InlineAsm::get(cf->getFunctionType(), "cpuid",
                                              "={ax},={bx},={cx},={dx},{ax},{cx},~{dirflag},~{fpsr},~{flags}",
                                              /*hasSideEffects=*/false);
              llvm::Value* res = B.CreateCall(ia, {ci->getArgOperand(0), ci->getArgOperand(1)});
              ci->replaceAllUsesWith(res);
              to_erase.push_back(ci);
            } else if (cf->getName() == "karyo.x86.rdtsc") {
              llvm::IRBuilder<> B(ci);
              auto* i32_ty = B.getInt32Ty();
              auto* st_ty = llvm::StructType::get(c, {i32_ty, i32_ty});
              auto* fn_ty = llvm::FunctionType::get(st_ty, {}, false);
              auto* ia = llvm::InlineAsm::get(fn_ty, "rdtsc", "={ax},={dx},~{dirflag},~{fpsr},~{flags}",
                                              /*hasSideEffects=*/true);
              llvm::Value* pair = B.CreateCall(ia, {});
              llvm::Value* lo = B.CreateZExt(B.CreateExtractValue(pair, 0), B.getInt64Ty());
              llvm::Value* hi = B.CreateShl(B.CreateZExt(B.CreateExtractValue(pair, 1), B.getInt64Ty()), 32);
              ci->replaceAllUsesWith(B.CreateOr(hi, lo));
              to_erase.push_back(ci);
            } else if (cf->getName() == "karyo.x86.rdtscp") {
              llvm::IRBuilder<> B(ci);
              auto* ia =
                  llvm::InlineAsm::get(cf->getFunctionType(), "rdtscp", "={ax},={dx},={cx},~{dirflag},~{fpsr},~{flags}",
                                       /*hasSideEffects=*/true);
              llvm::Value* res = B.CreateCall(ia, {});
              ci->replaceAllUsesWith(res);
              to_erase.push_back(ci);
            }
          }
        }
      }
    }
    for (auto* inst : to_erase)
      inst->eraseFromParent();
    // Clean up any now-dead inttoptr addrspace(1) instructions
    std::vector<llvm::Instruction*> dead_itp;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
          if (itp->use_empty()) dead_itp.push_back(itp);
        }
      }
    }
    for (auto* inst : dead_itp)
      inst->eraseFromParent();
  }

  llvm::SmallVector<char, 0> obj_buf;
  llvm::raw_svector_ostream dest(obj_buf);

  llvm::legacy::PassManager pm;
  if (tm->addPassesToEmitFile(pm, dest, nullptr, llvm::CodeGenFileType::ObjectFile)) {
    throw std::runtime_error("LLVM TargetMachine cannot emit COFF ObjectFile");
  }
  pm.run(*cloned);

  return std::vector<uint8_t>(reinterpret_cast<const uint8_t*>(obj_buf.data()),
                              reinterpret_cast<const uint8_t*>(obj_buf.data() + obj_buf.size()));
}

// ============================================================================
// LLVMLifter (SLEIGH P-Code -> Dead-Flag Elimination -> Clean LLVM IR)
// ============================================================================

namespace {

struct CanonicalReg {
  std::string name;
  uint64_t offset;
  uint32_t size;
  llvm::AllocaInst* alloca = nullptr;
};

struct RegKey {
  uint64_t offset;
  uint32_t size;
  bool operator==(const RegKey& o) const { return offset == o.offset && size == o.size; }
};

struct RegKeyHash {
  size_t operator()(const RegKey& k) const {
    return std::hash<uint64_t>{}(k.offset) ^ (std::hash<uint32_t>{}(k.size) << 1);
  }
};

// Eliminates dead x86 flag writes (CF, PF, AF, ZF, SF, OF) and dead Unique temps within a block
PCodeBlock eliminate_dead_flags_in_block(const PCodeBlock& block, const std::unordered_set<uint64_t>& flag_offsets,
                                         bool block_returns) {
  // Detect instructions containing intra-instruction control flow (e.g. SHL r, cl; BSF/BSR; CMOVcc; REP*).
  // A linear backward scan cannot soundly kill flags across conditional/looping intra-instruction paths.
  std::vector<bool> insn_has_intra_cf(block.insns.size(), false);
  for (size_t i = 0; i < block.insns.size(); ++i) {
    for (const auto& op : block.insns[i].ops) {
      auto opc = static_cast<ghidra::OpCode>(op.opcode);
      if (opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) {
        if (!op.inputs.empty() &&
            (op.inputs[0].space == VarnodeSpace::Const || op.inputs[0].offset == block.insns[i].va ||
             op.inputs[0].offset == block.insns[i].va + block.insns[i].length)) {
          insn_has_intra_cf[i] = true;
          break;
        }
      }
    }
  }

  // Flatten all ops with instruction boundaries preserved
  struct FlatOp {
    size_t insn_idx;
    size_t op_idx;
    const PCodeOp* op;
  };
  std::vector<FlatOp> flat;
  for (size_t i = 0; i < block.insns.size(); ++i) {
    for (size_t j = 0; j < block.insns[i].ops.size(); ++j) {
      flat.push_back({i, j, &block.insns[i].ops[j]});
    }
  }

  std::vector<bool> keep(flat.size(), true);

  // Backward liveness for flag registers and byte-granular Unique temporaries.
  // At block exit: flags are dead if block returns; otherwise conservatively live.
  std::unordered_set<uint64_t> live_flags;
  if (!block_returns) {
    live_flags = flag_offsets;
  }
  std::unordered_set<uint64_t> live_unique_bytes;

  auto is_pure_op = [](uint32_t opc) {
    switch (static_cast<ghidra::OpCode>(opc)) {
      case ghidra::CPUI_LOAD:
      case ghidra::CPUI_STORE:
      case ghidra::CPUI_BRANCH:
      case ghidra::CPUI_CBRANCH:
      case ghidra::CPUI_BRANCHIND:
      case ghidra::CPUI_CALL:
      case ghidra::CPUI_CALLIND:
      case ghidra::CPUI_CALLOTHER:
      case ghidra::CPUI_RETURN:
        return false;
      default:
        return true;
    }
  };

  size_t prev_insn_idx = block.insns.size();
  for (int idx = static_cast<int>(flat.size()) - 1; idx >= 0; --idx) {
    const size_t cur_insn = flat[idx].insn_idx;
    if (cur_insn != prev_insn_idx) {
      // SLEIGH Unique temporaries are instruction-local.
      live_unique_bytes.clear();
      prev_insn_idx = cur_insn;
    }

    const PCodeOp& op = *flat[idx].op;
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);

    if (opc == ghidra::CPUI_CALL || opc == ghidra::CPUI_CALLIND || opc == ghidra::CPUI_CALLOTHER) {
      // Conservatively assume callees and userops may read incoming flags.
      live_flags.insert(flag_offsets.begin(), flag_offsets.end());
    }

    bool dead = false;
    if (!insn_has_intra_cf[cur_insn] && is_pure_op(op.opcode) && op.output.has_value()) {
      const auto& out = *op.output;
      if (out.space == VarnodeSpace::Register && flag_offsets.contains(out.offset)) {
        if (!live_flags.contains(out.offset)) {
          dead = true;
        } else {
          live_flags.erase(out.offset);
        }
      } else if (out.space == VarnodeSpace::Unique) {
        bool any_live = false;
        for (uint32_t b = 0; b < out.size; ++b) {
          if (live_unique_bytes.contains(out.offset + b)) {
            any_live = true;
            break;
          }
        }
        if (!any_live) {
          dead = true;
        } else {
          for (uint32_t b = 0; b < out.size; ++b) {
            live_unique_bytes.erase(out.offset + b);
          }
        }
      }
    }

    if (dead) {
      keep[idx] = false;
      continue;
    }

    // Mark inputs as live
    for (const auto& in : op.inputs) {
      if (in.space == VarnodeSpace::Register && flag_offsets.contains(in.offset)) {
        live_flags.insert(in.offset);
      } else if (in.space == VarnodeSpace::Unique) {
        for (uint32_t b = 0; b < in.size; ++b) {
          live_unique_bytes.insert(in.offset + b);
        }
      }
    }
  }

  PCodeBlock cleaned;
  cleaned.start_va = block.start_va;
  cleaned.insns.resize(block.insns.size());
  std::vector<std::vector<size_t>> old_to_new(block.insns.size());
  for (size_t i = 0; i < block.insns.size(); ++i) {
    cleaned.insns[i].va = block.insns[i].va;
    cleaned.insns[i].length = block.insns[i].length;
    old_to_new[i].assign(block.insns[i].ops.size() + 1, 0);
  }
  for (size_t k = 0; k < flat.size(); ++k) {
    const size_t i = flat[k].insn_idx;
    const size_t j = flat[k].op_idx;
    old_to_new[i][j] = cleaned.insns[i].ops.size();
    if (keep[k]) {
      cleaned.insns[i].ops.push_back(*flat[k].op);
    }
  }
  for (size_t i = 0; i < block.insns.size(); ++i) {
    old_to_new[i][block.insns[i].ops.size()] = cleaned.insns[i].ops.size();
  }

  // Remap relative intra-instruction Const branch deltas to the compacted op indices
  for (size_t k = 0; k < flat.size(); ++k) {
    if (!keep[k]) continue;
    const size_t i = flat[k].insn_idx;
    const size_t old_j = flat[k].op_idx;
    const size_t new_j = old_to_new[i][old_j];
    PCodeOp& op = cleaned.insns[i].ops[new_j];
    auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !op.inputs.empty() &&
        op.inputs[0].space == VarnodeSpace::Const) {
      int64_t rel = sext_pcode_rel(op.inputs[0]);
      int64_t old_target = static_cast<int64_t>(old_j) + rel;
      if (old_target >= 0 && old_target <= static_cast<int64_t>(block.insns[i].ops.size())) {
        int64_t new_target = static_cast<int64_t>(old_to_new[i][static_cast<size_t>(old_target)]);
        op.inputs[0].offset = static_cast<uint64_t>(new_target - static_cast<int64_t>(new_j));
        op.inputs[0].size = 8;
      }
    }
  }
  return cleaned;
}

}  // namespace

LLVMLifter::LLVMLifter(Arch arch, const std::string& spec_dir) : arch_(arch), sleigh_(arch, spec_dir) {}

std::unique_ptr<LiftedModule> LLVMLifter::lift_cfg(const CFG& cfg, const OverlayMap& mem, const std::string& func_name,
                                                   const LiftOptions& opts) {
  std::map<VA, PCodeBlock> pcode_blocks;
  for (const auto& [bb_va, bb] : cfg.blocks) {
    pcode_blocks.emplace(bb_va, sleigh_.lift_block(mem, bb));
  }
  return lift_pcode_cfg(cfg, pcode_blocks, mem, func_name, opts);
}

std::unique_ptr<LiftedModule> LLVMLifter::lift_pcode_cfg(const CFG& cfg, const std::map<VA, PCodeBlock>& pcode_blocks,
                                                         const OverlayMap& mem, const std::string& func_name,
                                                         const LiftOptions& opts) {
  std::string fname = func_name;
  if (fname.empty()) {
    std::ostringstream oss;
    oss << "sub_" << std::hex << cfg.entry_va;
    fname = oss.str();
  }

  auto lm = std::make_unique<LiftedModule>(arch_, fname, cfg.entry_va);
  llvm::LLVMContext& ctx = lm->context();
  llvm::Module& mod = lm->module();
  llvm::IRBuilder<> builder(ctx);

  const uint32_t ptr_bits = arch_ptr_size(arch_) * 8;
  auto* iptr_ty = llvm::Type::getIntNTy(ctx, ptr_bits);
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  auto* i8_ty = llvm::Type::getInt8Ty(ctx);
  auto* void_ty = llvm::Type::getVoidTy(ctx);
  auto* target_ptr_ty = llvm::PointerType::get(ctx, kTargetAS);

  // Build function signature (Windows x64 / x86 ABI or Raw State ABI)
  llvm::FunctionType* fty = nullptr;
  if (opts.raw_state_abi) {
    fty = llvm::FunctionType::get(iptr_ty, {llvm::PointerType::get(ctx, 0)}, false);
  } else if (arch_ == Arch::X86_64) {
    // Win64 fastcall: rcx, rdx, r8, r9 -> rax
    fty = llvm::FunctionType::get(i64_ty, {i64_ty, i64_ty, i64_ty, i64_ty}, false);
  } else {
    // x86 cdecl/fastcall common registers
    fty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty}, false);
  }

  llvm::Function* fn = llvm::Function::Create(fty, llvm::Function::ExternalLinkage, fname, mod);
  fn->addFnAttr("no-stack-arg-probe");
  if (!opts.raw_state_abi) {
    if (arch_ == Arch::X86_64) {
      fn->getArg(0)->setName("rcx");
      fn->getArg(1)->setName("rdx");
      fn->getArg(2)->setName("r8");
      fn->getArg(3)->setName("r9");
    } else {
      fn->getArg(0)->setName("ecx");
      fn->getArg(1)->setName("edx");
    }
  } else {
    fn->addFnAttr("karyo.raw_state_abi");
    fn->getArg(0)->setName("state");
  }

  // Gather canonical x86 / x86-64 architectural registers from SLEIGH
  std::vector<CanonicalReg> canonical_regs;
  auto add_canonical = [&](const std::string& nm) {
    if (auto vn = sleigh_.register_varnode(nm)) {
      canonical_regs.push_back(CanonicalReg{nm, vn->offset, vn->size, nullptr});
    }
  };

  auto add_vector_regs = [&](int count) {
    for (int i = 0; i < count; ++i) {
      std::string zmm = "ZMM" + std::to_string(i);
      std::string ymm = "YMM" + std::to_string(i);
      std::string xmm = "XMM" + std::to_string(i);
      if (sleigh_.register_varnode(zmm)) {
        add_canonical(zmm);
      } else if (sleigh_.register_varnode(ymm)) {
        add_canonical(ymm);
      } else {
        add_canonical(xmm);
      }
    }
  };

  for (const char* r : state_gpr_order(arch_)) {
    add_canonical(r);
  }
  add_canonical(ip_reg_name(arch_));
  add_vector_regs(static_cast<int>(X86SimdLayout::max_vec_regs(arch_)));
  for (uint32_t i = 0; i < X86SimdLayout::kX87RegCount; ++i) {
    add_canonical("ST" + std::to_string(i));
  }

  std::unordered_set<uint64_t> flag_offsets;
  for (const char* fl : kX86LiftedFlags) {
    if (auto vn = sleigh_.register_varnode(fl)) {
      canonical_regs.push_back(CanonicalReg{fl, vn->offset, vn->size, nullptr});
      if (is_x86_core_status_flag(fl)) {
        flag_offsets.insert(vn->offset);
      }
    }
  }

  // Entry block: create clean local allocas for architectural registers
  auto* entry_bb = llvm::BasicBlock::Create(ctx, "entry", fn);
  builder.SetInsertPoint(entry_bb);

  for (auto& cr : canonical_regs) {
    auto* rty = llvm::Type::getIntNTy(ctx, cr.size * 8);
    cr.alloca = builder.CreateAlloca(rty, nullptr, cr.name);
    builder.CreateStore(llvm::ConstantInt::get(rty, 0), cr.alloca);
  }

  // Local stack frame buffer (64 KB) for RSP/ESP so both negative stack allocations
  // and positive caller stack offsets remain in-bounds & promotable via StackPromotionPass.
  constexpr uint64_t kStackBufSize = 65536;
  constexpr uint64_t kStackInitOff = 61440;
  auto* stack_arr_ty = llvm::ArrayType::get(i8_ty, kStackBufSize);
  auto* stack_alloca = builder.CreateAlloca(stack_arr_ty, nullptr, "karyo_stack");
  auto* stack_top_ptr = builder.CreateInBoundsGEP(
      stack_arr_ty, stack_alloca, {llvm::ConstantInt::get(iptr_ty, 0), llvm::ConstantInt::get(iptr_ty, kStackInitOff)});
  auto* stack_top_int = builder.CreatePtrToInt(stack_top_ptr, iptr_ty);

  // Map register name -> CanonicalReg*
  std::unordered_map<std::string, CanonicalReg*> reg_by_name;
  for (auto& cr : canonical_regs)
    reg_by_name[cr.name] = &cr;

  // Ordered GPR table for raw_state_abi marshaling (matches PEPatcher ABI shim layout)
  const auto state_gpr_order = karyo::state_gpr_order(arch_);

  // Dynamic fallback allocas for any exotic register offset not in canonical_regs
  std::unordered_map<RegKey, llvm::AllocaInst*, RegKeyHash> extra_reg_allocas;

  auto find_parent_reg = [&](uint64_t offset, uint32_t size) -> CanonicalReg* {
    for (auto& cr : canonical_regs) {
      if (offset >= cr.offset && (offset + size) <= (cr.offset + cr.size)) {
        return &cr;
      }
    }
    return nullptr;
  };

  auto get_or_create_extra_reg = [&](uint64_t offset, uint32_t size, const std::string& hint) -> llvm::AllocaInst* {
    RegKey k{offset, size};
    auto it = extra_reg_allocas.find(k);
    if (it != extra_reg_allocas.end()) return it->second;
    llvm::IRBuilder<> eb(entry_bb, entry_bb->begin());
    auto* ty = llvm::Type::getIntNTy(ctx, size * 8);
    std::string nm = hint.empty() ? ("reg_" + std::to_string(offset)) : hint;
    auto* a = eb.CreateAlloca(ty, nullptr, nm);
    eb.CreateStore(llvm::ConstantInt::get(ty, 0), a);
    extra_reg_allocas[k] = a;
    return a;
  };

  // Seed ABI arguments & RSP/ESP
  if (arch_ == Arch::X86_64) {
    if (reg_by_name.contains("RSP")) builder.CreateStore(stack_top_int, reg_by_name["RSP"]->alloca);
    if (!opts.raw_state_abi) {
      if (reg_by_name.contains("RCX")) builder.CreateStore(fn->getArg(0), reg_by_name["RCX"]->alloca);
      if (reg_by_name.contains("RDX")) builder.CreateStore(fn->getArg(1), reg_by_name["RDX"]->alloca);
      if (reg_by_name.contains("R8")) builder.CreateStore(fn->getArg(2), reg_by_name["R8"]->alloca);
      if (reg_by_name.contains("R9")) builder.CreateStore(fn->getArg(3), reg_by_name["R9"]->alloca);
    }
  } else {
    if (reg_by_name.contains("ESP")) builder.CreateStore(stack_top_int, reg_by_name["ESP"]->alloca);
    if (!opts.raw_state_abi) {
      if (reg_by_name.contains("ECX")) builder.CreateStore(fn->getArg(0), reg_by_name["ECX"]->alloca);
      if (reg_by_name.contains("EDX")) builder.CreateStore(fn->getArg(1), reg_by_name["EDX"]->alloca);
    }
  }

  if (opts.raw_state_abi) {
    llvm::Value* state_ptr = fn->getArg(0);
    for (size_t idx = 0; idx < state_gpr_order.size(); ++idx) {
      const char* rname = state_gpr_order[idx];
      if (std::string_view(rname) == sp_reg_name(arch_)) continue;
      if (reg_by_name.contains(rname)) {
        llvm::Value* slot = builder.CreateInBoundsGEP(iptr_ty, state_ptr, llvm::ConstantInt::get(iptr_ty, idx));
        llvm::Value* val = builder.CreateLoad(iptr_ty, slot);
        builder.CreateStore(val, reg_by_name[rname]->alloca);
      }
    }
  }

  // Pre-create LLVM BasicBlocks for all CFG basic blocks
  std::map<VA, llvm::BasicBlock*> va_to_bb;
  for (const auto& [va, _] : cfg.blocks) {
    std::ostringstream oss;
    oss << "bb_" << std::hex << va;
    va_to_bb[va] = llvm::BasicBlock::Create(ctx, oss.str(), fn);
  }

  // Exit block returning RAX / EAX (and marshaling live-outs in raw_state_abi mode)
  auto* exit_bb = llvm::BasicBlock::Create(ctx, "exit", fn);
  {
    llvm::IRBuilder<> exb(exit_bb);
    if (opts.raw_state_abi) {
      llvm::Value* state_ptr = fn->getArg(0);
      for (size_t idx = 0; idx < state_gpr_order.size(); ++idx) {
        const char* rname = state_gpr_order[idx];
        if (std::string_view(rname) == sp_reg_name(arch_)) continue;
        if (reg_by_name.contains(rname)) {
          llvm::Value* val = exb.CreateLoad(iptr_ty, reg_by_name[rname]->alloca);
          llvm::Value* slot = exb.CreateInBoundsGEP(iptr_ty, state_ptr, llvm::ConstantInt::get(iptr_ty, idx));
          exb.CreateStore(val, slot);
        }
      }
    }
    const char* ret_reg = ret_reg_name(arch_);
    llvm::Value* ret_val = llvm::ConstantInt::get(iptr_ty, 0);
    if (reg_by_name.contains(ret_reg)) {
      ret_val = exb.CreateLoad(iptr_ty, reg_by_name[ret_reg]->alloca, "ret_val");
    }
    exb.CreateRet(ret_val);
  }

  // Branch from entry to CFG entry block (or exit if CFG is empty)
  if (va_to_bb.contains(cfg.entry_va)) {
    builder.CreateBr(va_to_bb[cfg.entry_va]);
  } else {
    builder.CreateBr(exit_bb);
  }

  // Helpers for minimal Karyo intrinsics
  auto get_call_helper = [&](const std::string& sym) -> llvm::FunctionCallee {
    auto* cty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty, iptr_ty, iptr_ty}, false);
    return mod.getOrInsertFunction(sym, cty);
  };
  auto get_indirect_call_helper = [&]() -> llvm::FunctionCallee {
    auto* cty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty, iptr_ty, iptr_ty, iptr_ty}, false);
    return mod.getOrInsertFunction("karyo.call_indirect", cty);
  };
  auto get_indirect_jmp_helper = [&]() -> llvm::FunctionCallee {
    auto* jty = llvm::FunctionType::get(void_ty, {iptr_ty, iptr_ty}, false);
    return mod.getOrInsertFunction("karyo.jump_indirect", jty);
  };

  const unsigned karyo_va_kind = ctx.getMDKindID("karyo.va");
  auto make_va_md = [&](VA va) -> llvm::MDNode* {
    return llvm::MDNode::get(ctx, {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))});
  };
  auto tag_untagged_block = [&](llvm::BasicBlock* b, llvm::MDNode* md) {
    if (!b || !md) return;
    for (auto& I : *b) {
      if (!I.getMetadata(karyo_va_kind)) {
        I.setMetadata(karyo_va_kind, md);
      }
    }
  };

  // Lift each CFG basic block
  for (const auto& [bb_va, bb] : cfg.blocks) {
    auto pbit = pcode_blocks.find(bb_va);
    PCodeBlock pblock = (pbit != pcode_blocks.end()) ? pbit->second : sleigh_.lift_block(mem, bb);
    if (opts.eliminate_dead_flags) {
      pblock = eliminate_dead_flags_in_block(pblock, flag_offsets, bb.is_return_block);
    }

    llvm::BasicBlock* cur_bb = va_to_bb[bb_va];
    builder.SetInsertPoint(cur_bb);

    // Unique temporary storage scoped per machine instruction
    std::unordered_map<uint64_t, llvm::AllocaInst*> unique_allocas;
    auto get_unique_alloca = [&](uint64_t offset, uint32_t size) -> llvm::AllocaInst* {
      uint64_t key = (offset << 8) | (size & 0xFF);
      auto it = unique_allocas.find(key);
      if (it != unique_allocas.end()) return it->second;
      llvm::IRBuilder<> eb(entry_bb, entry_bb->begin());
      auto* ty = llvm::Type::getIntNTy(ctx, size * 8);
      auto* a = eb.CreateAlloca(ty, nullptr, "u");
      eb.CreateStore(llvm::ConstantInt::get(ty, 0), a);
      unique_allocas[key] = a;
      return a;
    };

    auto coerce_int = [&](llvm::Value* v, unsigned bits) -> llvm::Value* {
      auto* target_ty = llvm::Type::getIntNTy(ctx, bits);
      if (v->getType() == target_ty) return v;
      if (v->getType()->isIntegerTy()) {
        unsigned src_bits = v->getType()->getIntegerBitWidth();
        if (src_bits < bits) return builder.CreateZExt(v, target_ty);
        if (src_bits > bits) return builder.CreateTrunc(v, target_ty);
      }
      return builder.CreateBitCast(v, target_ty);
    };

    auto read_varnode = [&](const PCodeVarnode& vn) -> llvm::Value* {
      unsigned bits = vn.size * 8;
      auto* ty = llvm::Type::getIntNTy(ctx, bits);
      switch (vn.space) {
        case VarnodeSpace::Const:
          return llvm::ConstantInt::get(ty, vn.offset, false);
        case VarnodeSpace::Unique: {
          auto* a = get_unique_alloca(vn.offset, vn.size);
          return builder.CreateLoad(ty, a);
        }
        case VarnodeSpace::Register: {
          if (auto* parent = find_parent_reg(vn.offset, vn.size)) {
            auto* pty = llvm::Type::getIntNTy(ctx, parent->size * 8);
            llvm::Value* pval = builder.CreateLoad(pty, parent->alloca);
            uint64_t byte_off = vn.offset - parent->offset;
            if (byte_off > 0) {
              pval = builder.CreateLShr(pval, llvm::ConstantInt::get(pty, byte_off * 8));
            }
            return coerce_int(pval, bits);
          }
          auto* a = get_or_create_extra_reg(vn.offset, vn.size, vn.reg_name);
          return builder.CreateLoad(ty, a);
        }
        case VarnodeSpace::Ram: {
          auto* ptr = builder.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, vn.offset), target_ptr_ty);
          return builder.CreateLoad(ty, ptr);
        }
        default:
          return llvm::ConstantInt::get(ty, 0);
      }
    };

    auto write_varnode = [&](const PCodeVarnode& vn, llvm::Value* val) {
      unsigned bits = vn.size * 8;
      val = coerce_int(val, bits);
      switch (vn.space) {
        case VarnodeSpace::Unique: {
          auto* a = get_unique_alloca(vn.offset, vn.size);
          builder.CreateStore(val, a);
          break;
        }
        case VarnodeSpace::Register: {
          if (auto* parent = find_parent_reg(vn.offset, vn.size)) {
            const bool parent_is_gpr = (arch_ == Arch::X86_64) && is_x64_gpr_offset(parent->offset);
            const uint32_t byte_off = static_cast<uint32_t>(vn.offset - parent->offset);
            const SubRegWritePlan plan = plan_subreg_write(arch_, parent_is_gpr, parent->size, byte_off, vn.size);
            if (plan.policy == SubRegWritePolicy::FullReplace) {
              builder.CreateStore(val, parent->alloca);
            } else if (plan.policy == SubRegWritePolicy::ZeroExtendFull) {
              auto* pty = llvm::Type::getIntNTy(ctx, parent->size * 8);
              builder.CreateStore(builder.CreateZExt(val, pty), parent->alloca);
            } else {
              auto* pty = llvm::Type::getIntNTy(ctx, parent->size * 8);
              llvm::APInt mask = subreg_write_bit_mask(parent->size * 8, plan.bit_shift, plan.bit_width);
              llvm::Value* old_v = builder.CreateLoad(pty, parent->alloca);
              llvm::Value* cleared = builder.CreateAnd(old_v, llvm::ConstantInt::get(pty, ~mask));
              llvm::Value* ext = builder.CreateZExt(val, pty);
              if (plan.bit_shift > 0) {
                ext = builder.CreateShl(ext, llvm::ConstantInt::get(pty, plan.bit_shift));
              }
              builder.CreateStore(builder.CreateOr(cleared, ext), parent->alloca);
            }
            return;
          }
          auto* a = get_or_create_extra_reg(vn.offset, vn.size, vn.reg_name);
          builder.CreateStore(val, a);
          break;
        }
        case VarnodeSpace::Ram: {
          auto* ptr = builder.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, vn.offset), target_ptr_ty);
          builder.CreateStore(val, ptr);
          break;
        }
        default:
          break;
      }
    };

    // Emit P-Code instructions for this basic block
    for (size_t i_idx = 0; i_idx < pblock.insns.size(); ++i_idx) {
      const auto& pinsn = pblock.insns[i_idx];
      if (builder.GetInsertBlock()->getTerminator() != nullptr) break;

      llvm::MDNode* insn_va_md = make_va_md(pinsn.va);
      llvm::BasicBlock* start_bb = builder.GetInsertBlock();
      std::map<size_t, llvm::BasicBlock*> intra_bbs;
      llvm::BasicBlock* next_insn_bb = nullptr;
      struct InsnVaTagger {
        llvm::BasicBlock* start_bb;
        llvm::IRBuilder<>& builder;
        std::map<size_t, llvm::BasicBlock*>& intra_bbs;
        llvm::BasicBlock*& next_insn_bb;
        llvm::MDNode* md;
        std::function<void(llvm::BasicBlock*, llvm::MDNode*)> tag_fn;
        ~InsnVaTagger() {
          tag_fn(start_bb, md);
          tag_fn(builder.GetInsertBlock(), md);
          for (auto& [_, ibb] : intra_bbs) {
            tag_fn(ibb, md);
          }
          tag_fn(next_insn_bb, md);
        }
      } va_tagger{start_bb, builder, intra_bbs, next_insn_bb, insn_va_md, tag_untagged_block};

      if (i_idx < bb.instructions.size()) {
        const std::string& mnem = bb.instructions[i_idx].mnemonic;
        if (mnem == "endbr64" || mnem == "endbr32" || mnem == "incsspq" || mnem == "incsspd") {
          continue;
        }
        if (mnem == "rdsspq" || mnem == "rdsspd") {
          const auto& ops = bb.instructions[i_idx].operands;
          if (!ops.empty() && ops[0].type == "reg" && !ops[0].reg.empty()) {
            std::string rn = ops[0].reg;
            std::transform(rn.begin(), rn.end(), rn.begin(), ::toupper);
            if (reg_by_name.contains(rn)) {
              auto* rty = llvm::Type::getIntNTy(ctx, reg_by_name[rn]->size * 8);
              builder.CreateStore(llvm::ConstantInt::get(rty, 0), reg_by_name[rn]->alloca);
            }
          }
          continue;
        }
        if (mnem == "cpuid") {
          auto* i32_ty = builder.getInt32Ty();
          auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty, i32_ty});
          auto* cty = llvm::FunctionType::get(ret_ty, {i32_ty, i32_ty}, false);
          auto cpuid_fn = mod.getOrInsertFunction("karyo.x86.cpuid", cty);
          auto load32 = [&](const char* r64, const char* r32) -> llvm::Value* {
            const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
            if (!reg_by_name.contains(rn)) return builder.getInt32(0);
            return coerce_int(
                builder.CreateLoad(llvm::Type::getIntNTy(ctx, reg_by_name[rn]->size * 8), reg_by_name[rn]->alloca), 32);
          };
          auto store_res32 = [&](const char* r64, const char* r32, llvm::Value* v32) {
            const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
            if (!reg_by_name.contains(rn)) return;
            llvm::Value* ext = (arch_ == Arch::X86_64) ? builder.CreateZExt(v32, i64_ty) : v32;
            builder.CreateStore(ext, reg_by_name[rn]->alloca);
          };
          llvm::Value* res = builder.CreateCall(cpuid_fn, {load32("RAX", "EAX"), load32("RCX", "ECX")});
          store_res32("RAX", "EAX", builder.CreateExtractValue(res, 0));
          store_res32("RBX", "EBX", builder.CreateExtractValue(res, 1));
          store_res32("RCX", "ECX", builder.CreateExtractValue(res, 2));
          store_res32("RDX", "EDX", builder.CreateExtractValue(res, 3));
          continue;
        }
        if (mnem == "rdtsc" || mnem == "rdtscp") {
          auto store_res32 = [&](const char* r64, const char* r32, llvm::Value* v32) {
            const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
            if (!reg_by_name.contains(rn)) return;
            llvm::Value* ext = (arch_ == Arch::X86_64) ? builder.CreateZExt(v32, i64_ty) : v32;
            builder.CreateStore(ext, reg_by_name[rn]->alloca);
          };
          if (mnem == "rdtsc") {
            auto* cty = llvm::FunctionType::get(i64_ty, {}, false);
            auto tsc_fn = mod.getOrInsertFunction("karyo.x86.rdtsc", cty);
            llvm::Value* tsc = builder.CreateCall(tsc_fn, {});
            store_res32("RAX", "EAX", builder.CreateTrunc(tsc, builder.getInt32Ty()));
            store_res32("RDX", "EDX", builder.CreateTrunc(builder.CreateLShr(tsc, 32), builder.getInt32Ty()));
          } else {
            auto* i32_ty = builder.getInt32Ty();
            auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty});
            auto* cty = llvm::FunctionType::get(ret_ty, {}, false);
            auto tscp_fn = mod.getOrInsertFunction("karyo.x86.rdtscp", cty);
            llvm::Value* res = builder.CreateCall(tscp_fn, {});
            store_res32("RAX", "EAX", builder.CreateExtractValue(res, 0));
            store_res32("RDX", "EDX", builder.CreateExtractValue(res, 1));
            store_res32("RCX", "ECX", builder.CreateExtractValue(res, 2));
          }
          continue;
        }
      }

      // Pre-scan for intra-instruction relative P-Code branch targets (CMOVcc, REP, etc.)
      // and self-loop back-edges (`BRANCH ram(pinsn.va)` for mid-block `REP*`).
      bool has_self_loop = false;
      for (size_t op_i = 0; op_i < pinsn.ops.size(); ++op_i) {
        const auto& op = pinsn.ops[op_i];
        auto opc = static_cast<ghidra::OpCode>(op.opcode);
        if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !op.inputs.empty()) {
          if (op.inputs[0].space == VarnodeSpace::Const) {
            int64_t rel = sext_pcode_rel(op.inputs[0]);
            int64_t target_idx = static_cast<int64_t>(op_i) + rel;
            if (target_idx >= 0 && target_idx <= static_cast<int64_t>(pinsn.ops.size())) {
              size_t tidx = static_cast<size_t>(target_idx);
              if (!intra_bbs.contains(tidx)) {
                intra_bbs[tidx] = llvm::BasicBlock::Create(ctx, "intra", fn);
              }
            }
          } else if (op.inputs[0].offset == pinsn.va) {
            has_self_loop = true;
          }
        }
      }

      llvm::BasicBlock* insn_start_bb = nullptr;
      if (has_self_loop) {
        insn_start_bb = llvm::BasicBlock::Create(ctx, "insn_loop", fn);
        if (builder.GetInsertBlock()->getTerminator() == nullptr) {
          builder.CreateBr(insn_start_bb);
        }
        builder.SetInsertPoint(insn_start_bb);
      }

      VA insn_next_va = pinsn.va + pinsn.length;
      auto get_next_insn_bb = [&]() -> llvm::BasicBlock* {
        if (!next_insn_bb) {
          next_insn_bb = llvm::BasicBlock::Create(ctx, "inst_next", fn);
        }
        return next_insn_bb;
      };

      for (size_t op_i = 0; op_i < pinsn.ops.size(); ++op_i) {
        if (auto it = intra_bbs.find(op_i); it != intra_bbs.end()) {
          if (builder.GetInsertBlock()->getTerminator() == nullptr) {
            builder.CreateBr(it->second);
          }
          builder.SetInsertPoint(it->second);
        }

        if (builder.GetInsertBlock()->getTerminator() != nullptr) continue;

        const auto& op = pinsn.ops[op_i];
        auto opc = static_cast<ghidra::OpCode>(op.opcode);

        switch (opc) {
          case ghidra::CPUI_COPY:
            write_varnode(*op.output, read_varnode(op.inputs[0]));
            break;

          case ghidra::CPUI_LOAD: {
            // inputs[0] = space id const, inputs[1] = address
            llvm::Value* addr = coerce_int(read_varnode(op.inputs[1]), ptr_bits);
            llvm::Value* ptr = builder.CreateIntToPtr(addr, target_ptr_ty);
            auto* ty = llvm::Type::getIntNTy(ctx, op.output->size * 8);
            write_varnode(*op.output, builder.CreateAlignedLoad(ty, ptr, llvm::Align(1)));
            break;
          }

          case ghidra::CPUI_STORE: {
            // inputs[0] = space id const, inputs[1] = address, inputs[2] = value
            llvm::Value* addr = coerce_int(read_varnode(op.inputs[1]), ptr_bits);
            llvm::Value* ptr = builder.CreateIntToPtr(addr, target_ptr_ty);
            llvm::Value* val = read_varnode(op.inputs[2]);
            builder.CreateAlignedStore(val, ptr, llvm::Align(1));
            break;
          }

          case ghidra::CPUI_BRANCH: {
            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(op_i) + sext_pcode_rel(op.inputs[0]);
              auto it = intra_bbs.find(static_cast<size_t>(tidx));
              if (it != intra_bbs.end()) {
                builder.CreateBr(it->second);
              }
            } else {
              VA target = op.inputs[0].offset;
              if (target == pinsn.va && insn_start_bb != nullptr) {
                builder.CreateBr(insn_start_bb);
              } else if (target == insn_next_va) {
                builder.CreateBr(get_next_insn_bb());
              } else if (va_to_bb.contains(target)) {
                builder.CreateBr(va_to_bb[target]);
              } else {
                builder.CreateBr(exit_bb);
              }
            }
            break;
          }

          case ghidra::CPUI_CBRANCH: {
            llvm::Value* cond_raw = read_varnode(op.inputs[1]);
            llvm::Value* cond = builder.CreateICmpNE(cond_raw, llvm::ConstantInt::get(cond_raw->getType(), 0));
            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(op_i) + sext_pcode_rel(op.inputs[0]);
              llvm::BasicBlock* true_bb =
                  intra_bbs.contains(static_cast<size_t>(tidx)) ? intra_bbs[static_cast<size_t>(tidx)] : exit_bb;
              llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "intra_cont", fn);
              builder.CreateCondBr(cond, true_bb, fall_bb);
              builder.SetInsertPoint(fall_bb);
            } else {
              VA target = op.inputs[0].offset;
              if (target == pinsn.va && insn_start_bb != nullptr) {
                llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "rep_cont", fn);
                builder.CreateCondBr(cond, insn_start_bb, fall_bb);
                builder.SetInsertPoint(fall_bb);
              } else if (target == insn_next_va) {
                // Intra-block conditional skip to `inst_next` (e.g. CMOVcc, string prefixes — even at end of BB)
                llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "cmov_body", fn);
                builder.CreateCondBr(cond, get_next_insn_bb(), fall_bb);
                builder.SetInsertPoint(fall_bb);
              } else {
                llvm::BasicBlock* true_bb = va_to_bb.contains(target) ? va_to_bb[target] : exit_bb;
                llvm::BasicBlock* false_bb = va_to_bb.contains(insn_next_va) ? va_to_bb[insn_next_va] : exit_bb;
                builder.CreateCondBr(cond, true_bb, false_bb);
              }
            }
            break;
          }

          case ghidra::CPUI_BRANCHIND: {
            llvm::Value* target = coerce_int(read_varnode(op.inputs[0]), ptr_bits);
            if (!bb.has_indirect_branch && !bb.successors.empty()) {
              llvm::BasicBlock* default_bb = exit_bb;
              if (opts.emit_indirect_fallback_intrinsic) {
                default_bb = llvm::BasicBlock::Create(ctx, "ind_fallback", fn);
                llvm::IRBuilder<> fb(default_bb);
                fb.CreateCall(get_indirect_jmp_helper(), {target, llvm::ConstantInt::get(iptr_ty, pinsn.va)});
                fb.CreateBr(exit_bb);
              }
              auto* sw = builder.CreateSwitch(target, default_bb, static_cast<unsigned>(bb.successors.size()));
              for (VA succ_va : bb.successors) {
                if (va_to_bb.contains(succ_va)) {
                  sw->addCase(llvm::ConstantInt::get(iptr_ty, succ_va), va_to_bb[succ_va]);
                }
              }
            } else {
              builder.CreateCall(get_indirect_jmp_helper(), {target, llvm::ConstantInt::get(iptr_ty, pinsn.va)});
              builder.CreateBr(exit_bb);
            }
            break;
          }

          case ghidra::CPUI_CALL: {
            VA target = op.inputs[0].offset;
            const bool is_explicit_noop =
                std::find(opts.noop_vas.begin(), opts.noop_vas.end(), target) != opts.noop_vas.end();
            bool is_stack_probe = false;
            if (opts.model_stack_probes && i_idx + 1 < bb.instructions.size()) {
              const auto& next_insn = bb.instructions[i_idx + 1];
              if (next_insn.mnemonic == "sub" && (next_insn.text.find("rsp, rax") != std::string::npos ||
                                                  next_insn.text.find("esp, eax") != std::string::npos)) {
                is_stack_probe = true;
              }
            }
            if (!is_explicit_noop && !is_stack_probe) {
              std::ostringstream sym;
              sym << "__karyo_va_" << std::hex << target;
              auto load_arg = [&](const char* rname) -> llvm::Value* {
                if (reg_by_name.contains(rname)) {
                  return coerce_int(builder.CreateLoad(llvm::Type::getIntNTy(ctx, reg_by_name[rname]->size * 8),
                                                       reg_by_name[rname]->alloca),
                                    ptr_bits);
                }
                return llvm::ConstantInt::get(iptr_ty, 0);
              };
              llvm::Value* a0 = load_arg(arch_ == Arch::X86_64 ? "RCX" : "ECX");
              llvm::Value* a1 = load_arg(arch_ == Arch::X86_64 ? "RDX" : "EDX");
              llvm::Value* a2 = load_arg(arch_ == Arch::X86_64 ? "R8" : "EAX");
              llvm::Value* a3 = load_arg(arch_ == Arch::X86_64 ? "R9" : "EBX");
              llvm::Value* rv = builder.CreateCall(get_call_helper(sym.str()), {a0, a1, a2, a3});
              const char* ret_r = ret_reg_name(arch_);
              if (reg_by_name.contains(ret_r)) {
                builder.CreateStore(rv, reg_by_name[ret_r]->alloca);
              }
            }
            // SLEIGH's x86 `CALL` pushed the return address onto RSP/ESP before `CPUI_CALL`;
            // simulate the callee's `RET` popping the return address so RSP/ESP stays balanced!
            const char* sp_r = sp_reg_name(arch_);
            if (reg_by_name.contains(sp_r)) {
              llvm::Value* sp_v = builder.CreateLoad(iptr_ty, reg_by_name[sp_r]->alloca);
              builder.CreateStore(builder.CreateAdd(sp_v, llvm::ConstantInt::get(iptr_ty, ptr_bits / 8)),
                                  reg_by_name[sp_r]->alloca);
            }
            break;
          }

          case ghidra::CPUI_CALLIND: {
            llvm::Value* target = coerce_int(read_varnode(op.inputs[0]), ptr_bits);
            auto load_arg = [&](const char* rname) -> llvm::Value* {
              if (reg_by_name.contains(rname)) {
                return coerce_int(builder.CreateLoad(llvm::Type::getIntNTy(ctx, reg_by_name[rname]->size * 8),
                                                     reg_by_name[rname]->alloca),
                                  ptr_bits);
              }
              return llvm::ConstantInt::get(iptr_ty, 0);
            };
            llvm::Value* rv =
                builder.CreateCall(get_indirect_call_helper(), {target, load_arg(arch_ == Arch::X86_64 ? "RCX" : "ECX"),
                                                                load_arg(arch_ == Arch::X86_64 ? "RDX" : "EDX"),
                                                                load_arg(arch_ == Arch::X86_64 ? "R8" : "EAX"),
                                                                load_arg(arch_ == Arch::X86_64 ? "R9" : "EBX")});
            const char* ret_r = ret_reg_name(arch_);
            if (reg_by_name.contains(ret_r)) {
              builder.CreateStore(rv, reg_by_name[ret_r]->alloca);
            }
            // Pop return address pushed by SLEIGH's `CALLIND` (+ any known 32-bit Win32 stdcall args)
            uint32_t pop_bytes = ptr_bits / 8;
            if (arch_ == Arch::X86 && !opts.iat_imports.empty()) {
              // Check if target came directly from an IAT memory varnode `[iat_va]` or a register
              // loaded from `[iat_va]` earlier in this basic block!
              if (op.inputs[0].space == VarnodeSpace::Ram) {
                if (auto it = opts.iat_imports.find(op.inputs[0].offset); it != opts.iat_imports.end()) {
                  pop_bytes += it->second.stdcall_bytes;
                }
              } else {
                // Scan backwards in `pblock` for `LOAD const(iat_va)` flowing into `op.inputs[0]`
                PCodeVarnode cur_vn = op.inputs[0];
                for (int bi = static_cast<int>(i_idx); bi >= 0; --bi) {
                  bool resolved_vn = false;
                  const auto& prev_pi = pblock.insns[static_cast<size_t>(bi)];
                  int max_op = (static_cast<size_t>(bi) == i_idx) ? static_cast<int>(op_i) - 1
                                                                  : static_cast<int>(prev_pi.ops.size()) - 1;
                  for (int poj = max_op; poj >= 0; --poj) {
                    const auto& pop = prev_pi.ops[static_cast<size_t>(poj)];
                    if (!pop.output || pop.output->space != cur_vn.space || pop.output->offset != cur_vn.offset) {
                      continue;
                    }
                    if (pop.opcode == ghidra::CPUI_COPY && !pop.inputs.empty()) {
                      cur_vn = pop.inputs[0];
                      if (cur_vn.space == VarnodeSpace::Ram) {
                        if (auto it = opts.iat_imports.find(cur_vn.offset); it != opts.iat_imports.end()) {
                          pop_bytes += it->second.stdcall_bytes;
                        }
                        resolved_vn = true;
                        break;
                      }
                    } else if (pop.opcode == ghidra::CPUI_LOAD && pop.inputs.size() >= 2 &&
                               pop.inputs[1].space == VarnodeSpace::Const) {
                      if (auto it = opts.iat_imports.find(pop.inputs[1].offset); it != opts.iat_imports.end()) {
                        pop_bytes += it->second.stdcall_bytes;
                      }
                      resolved_vn = true;
                      break;
                    } else {
                      resolved_vn = true;  // Overwritten by non-IAT op
                      break;
                    }
                  }
                  if (resolved_vn) break;
                }
              }
            }
            const char* sp_r = sp_reg_name(arch_);
            if (reg_by_name.contains(sp_r)) {
              llvm::Value* sp_v = builder.CreateLoad(iptr_ty, reg_by_name[sp_r]->alloca);
              builder.CreateStore(builder.CreateAdd(sp_v, llvm::ConstantInt::get(iptr_ty, pop_bytes)),
                                  reg_by_name[sp_r]->alloca);
            }
            break;
          }

          case ghidra::CPUI_RETURN:
            builder.CreateBr(exit_bb);
            break;

          case ghidra::CPUI_CALLOTHER: {
            uint32_t u_idx = !op.inputs.empty() ? static_cast<uint32_t>(op.inputs[0].offset) : 0;
            std::string u_op = sleigh_.userop_name(u_idx);
            if (u_op == "swi" && op.inputs.size() >= 2 && op.inputs[1].space == VarnodeSpace::Const &&
                op.inputs[1].offset == 0x29) {
              const char* code_reg = (arch_ == Arch::X86_64) ? "RCX" : "ECX";
              llvm::Value* code_v = llvm::ConstantInt::get(iptr_ty, 0);
              if (reg_by_name.contains(code_reg)) {
                code_v = builder.CreateLoad(iptr_ty, reg_by_name[code_reg]->alloca);
              }
              auto* fty_ff = llvm::FunctionType::get(void_ty, {iptr_ty}, false);
              auto callee_ff = mod.getOrInsertFunction("karyo.intrinsic.fastfail", fty_ff);
              if (auto* fn_ff = llvm::dyn_cast<llvm::Function>(callee_ff.getCallee())) {
                fn_ff->setDoesNotReturn();
              }
              auto* call_ff = builder.CreateCall(callee_ff, {code_v});
              call_ff->setDoesNotReturn();
              builder.CreateUnreachable();
              auto* dead_cont = llvm::BasicBlock::Create(ctx, "after_fastfail", fn);
              builder.SetInsertPoint(dead_cont);
              break;
            }
            std::string uname = "karyo.intrinsic." + u_op;
            std::vector<llvm::Value*> args;
            std::vector<llvm::Type*> arg_tys;
            for (size_t k = 1; k < op.inputs.size(); ++k) {
              llvm::Value* v = read_varnode(op.inputs[k]);
              args.push_back(v);
              arg_tys.push_back(v->getType());
            }
            llvm::Type* rty = op.output.has_value() ? llvm::Type::getIntNTy(ctx, op.output->size * 8) : void_ty;
            auto* cty = llvm::FunctionType::get(rty, arg_tys, false);
            if (auto* existing = mod.getFunction(uname); existing && existing->getFunctionType() != cty) {
              uname += ".r" + std::to_string(rty->isVoidTy() ? 0u : rty->getIntegerBitWidth());
              for (auto* at : arg_tys) {
                uname += "_a" + std::to_string(at->isIntegerTy() ? at->getIntegerBitWidth() : 0u);
              }
            }
            auto callee = mod.getOrInsertFunction(uname, cty);
            llvm::Value* call_res = builder.CreateCall(callee, args);
            if (op.output.has_value()) {
              write_varnode(*op.output, call_res);
            }
            break;
          }

          default: {
            if (op.output.has_value() && !op.inputs.empty()) {
              llvm::SmallVector<llvm::Value*, 4> pure_ins;
              uint64_t aux_bytes = 0;
              if (opc == ghidra::CPUI_SUBPIECE && op.inputs.size() >= 2) {
                pure_ins.push_back(read_varnode(op.inputs[0]));
                aux_bytes = op.inputs[1].offset;
              } else {
                for (const auto& inp : op.inputs) {
                  pure_ins.push_back(read_varnode(inp));
                }
                if (opc == ghidra::CPUI_PIECE && op.inputs.size() >= 2) {
                  aux_bytes = op.inputs[1].size;
                }
              }
              if (llvm::Value* lowered =
                      lower_pure_pcode_op(builder, mod, op.opcode, pure_ins, op.output->size, aux_bytes)) {
                write_varnode(*op.output, lowered);
                break;
              }
            }
            std::ostringstream oss;
            oss << "Unsupported P-Code opcode " << SleighEngine::opcode_name(op.opcode) << " (" << op.opcode
                << ") at VA 0x" << std::hex << pinsn.va;
            throw std::runtime_error(oss.str());
          }
        }
      }

      // If an intra-instruction jump targeted end-of-instruction (pinsn.ops.size())
      if (auto it = intra_bbs.find(pinsn.ops.size()); it != intra_bbs.end()) {
        if (builder.GetInsertBlock()->getTerminator() == nullptr) {
          builder.CreateBr(it->second);
        }
        builder.SetInsertPoint(it->second);
      }

      // Join any intra-block `inst_next` skip (e.g. CMOVcc) before continuing to instruction i_idx+1
      if (next_insn_bb != nullptr) {
        if (builder.GetInsertBlock()->getTerminator() == nullptr) {
          builder.CreateBr(next_insn_bb);
        }
        builder.SetInsertPoint(next_insn_bb);
      }
    }

    // Ensure basic block has a valid LLVM terminator
    if (builder.GetInsertBlock()->getTerminator() == nullptr) {
      llvm::Instruction* term = nullptr;
      if (!bb.successors.empty() && va_to_bb.contains(bb.successors[0])) {
        term = builder.CreateBr(va_to_bb[bb.successors[0]]);
      } else {
        term = builder.CreateBr(exit_bb);
      }
      if (term) {
        VA term_va = pblock.insns.empty() ? bb_va : pblock.insns.back().va;
        term->setMetadata(karyo_va_kind, make_va_md(term_va));
      }
    }
  }

  std::string verify_err;
  if (!lm->verify(&verify_err)) {
    throw std::runtime_error("LLVM IR verification failed after lifting " + fname + ":\n" + verify_err);
  }
  std::string poison_err;
  if (!lm->verify_no_leaked_poison(&poison_err)) {
    throw std::runtime_error("Post-lift PoisonValue invariant failed after lifting " + fname + ":\n" + poison_err);
  }

  // Apply post-lifting cleanup passes as requested
  auto rewrite_synth_iat_calls = [&]() {
    if (opts.synth_imports.empty()) return;
    std::vector<std::pair<llvm::CallInst*, std::string>> to_rewrite;
    for (auto& F : lm->module()) {
      for (auto& BB : F) {
        for (auto& I : BB) {
          auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
          if (!ci || !ci->getCalledFunction()) continue;
          if (ci->getCalledFunction()->getName() != "karyo.call_indirect" || ci->arg_size() < 5) {
            continue;
          }
          if (auto* target_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(0))) {
            VA sva = target_ci->getZExtValue();
            if (auto it = opts.synth_imports.find(sva); it != opts.synth_imports.end()) {
              to_rewrite.emplace_back(ci, "__karyo_iat_" + it->second.name);
            }
          }
        }
      }
    }
    for (auto& [ci, sym_name] : to_rewrite) {
      llvm::IRBuilder<> B(ci);
      auto callee = get_call_helper(sym_name);
      llvm::Value* new_call = B.CreateCall(
          callee, {ci->getArgOperand(1), ci->getArgOperand(2), ci->getArgOperand(3), ci->getArgOperand(4)});
      ci->replaceAllUsesWith(new_call);
      ci->eraseFromParent();
    }
  };

  if (opts.promote_registers && !opts.opt_pipeline.empty()) {
    std::string pipe = "mem2reg,partial_reg_cleanup,instcombine,stack_promote,sroa,instcombine";
    if (opts.fold_overlay_constants) {
      pipe += ",overlay_fold";
    }
    lm->run_passes(pipe, &mem);
    rewrite_synth_iat_calls();
    lm->run_passes(opts.opt_pipeline, &mem);
    rewrite_synth_iat_calls();
  } else if (opts.fold_overlay_constants) {
    lm->fold_overlay_constants(mem);
    rewrite_synth_iat_calls();
  }

  return lm;
}

}  // namespace karyo
