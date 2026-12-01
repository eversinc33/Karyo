#include <karyo/cobra_mba.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/z3_engine.hpp>

#include "opcodes.hh"

#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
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
std::optional<VA> extract_const_target_va(llvm::Value* ptr_val) {
  if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_val)) {
    if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
        return ci->getZExtValue();
      }
    }
  }
  if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_val)) {
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0))) {
      return ci->getZExtValue();
    }
  }
  if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_val)) {
    if (auto base = extract_const_target_va(gep->getPointerOperand())) {
      if (gep->getNumIndices() == 1) {
        if (auto* idx = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1))) {
          llvm::Type* src_ty = gep->getSourceElementType();
          if (src_ty->isIntegerTy(8)) {
            return static_cast<VA>(static_cast<int64_t>(*base) + idx->getSExtValue());
          }
        }
      }
    }
  }
  return std::nullopt;
}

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

llvm::LLVMContext& LiftedModule::context() { return *ctx_; }
llvm::Module& LiftedModule::module() { return *mod_; }
const llvm::Module& LiftedModule::module() const { return *mod_; }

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

std::unique_ptr<LiftedModule> LiftedModule::from_bitcode(const std::vector<uint8_t>& bc,
                                                         Arch arch, VA entry_va) {
  auto lm = std::make_unique<LiftedModule>(arch, "restored", entry_va);
  auto mem = llvm::MemoryBuffer::getMemBufferCopy(
      llvm::StringRef(reinterpret_cast<const char*>(bc.data()), bc.size()));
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

std::unique_ptr<LiftedModule> LiftedModule::from_ir(const std::string& ir_text,
                                                    Arch arch, VA entry_va) {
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
    for (auto& BB : F) {
      for (auto& I : BB) {
        auto* li = llvm::dyn_cast<llvm::LoadInst>(&I);
        if (!li) continue;
        if (li->getPointerAddressSpace() != kTargetAS) continue;

        auto va = extract_const_target_va(li->getPointerOperand());
        if (!va) continue;

        llvm::Type* lty = li->getType();
        if (auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(lty)) {
          unsigned bits = int_ty->getBitWidth();
          if (bits == 8 || bits == 16 || bits == 32 || bits == 64) {
            auto val = overlay.read_const_uint(*va, bits / 8);
            if (!val) continue;
            li->replaceAllUsesWith(llvm::ConstantInt::get(int_ty, *val, false));
            to_erase.push_back(li);
            ++folded;
          } else if (bits == 128) {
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
          auto val = overlay.read_const_uint(*va, 4);
          if (!val) continue;
          llvm::APFloat apf(llvm::APFloat::IEEEsingle(),
                            llvm::APInt(32, static_cast<uint32_t>(*val)));
          li->replaceAllUsesWith(llvm::ConstantFP::get(*ctx_, apf));
          to_erase.push_back(li);
          ++folded;
        } else if (lty->isDoubleTy()) {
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

    std::function<std::optional<int64_t>(llvm::Value*)> resolve_off =
        [&](llvm::Value* val) -> std::optional<int64_t> {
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

    // Pre-scan which positive offsets (>= kEntryStackOff) are locally written in F
    // (e.g., Win64 home/shadow space `[rsp + 8 .. 0x20]` register spills).
    std::unordered_set<int64_t> written_pos_offs;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS) continue;
          if (auto off = extract_stack_ptr_off(si->getPointerOperand())) {
            if (*off >= kEntryStackOff) {
              uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
              for (uint64_t b = 0; b < sz; ++b) {
                written_pos_offs.insert(*off + static_cast<int64_t>(b));
              }
            }
          }
        }
      }
    }

    llvm::Value* caller_frame_base = nullptr;
    auto get_caller_frame_base = [&]() -> llvm::Value* {
      if (caller_frame_base) return caller_frame_base;
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().getFirstInsertionPt());
      llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(
          mod_.get(), llvm::Intrinsic::addressofreturnaddress, {llvm::PointerType::get(*ctx_, 0)});
      caller_frame_base = eb.CreateCall(fn_aora, {}, "caller_sp_base");
      return caller_frame_base;
    };

    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          auto off = extract_stack_ptr_off(li->getPointerOperand());
          if (!off) {
            // Dynamic indexed local stack load: `inttoptr(add(stack_base_off, dyn_idx))`
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(li->getPointerOperand())) {
              if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(itp->getOperand(0));
                  bo && bo->getOpcode() == llvm::Instruction::Add) {
                std::optional<int64_t> base_off;
                llvm::Value* dyn_idx = nullptr;
                if (auto o0 = resolve_off(bo->getOperand(0));
                    o0 && *o0 >= 0 && *o0 < kEntryStackOff) {
                  base_off = o0;
                  dyn_idx = bo->getOperand(1);
                } else if (auto o1 = resolve_off(bo->getOperand(1));
                           o1 && *o1 >= 0 && *o1 < kEntryStackOff) {
                  base_off = o1;
                  dyn_idx = bo->getOperand(0);
                }
                if (base_off && dyn_idx) {
                  llvm::IRBuilder<> B(li);
                  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
                  llvm::Value* idx64 = B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                  llvm::Value* full_off =
                      B.CreateAdd(llvm::ConstantInt::get(i64_ty, *base_off), idx64);
                  llvm::Value* gep = B.CreateGEP(i8_ty, stack_alloca, full_off);
                  auto* new_li =
                      B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), li->isVolatile());
                  if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
                    new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
                  }
                  li->replaceAllUsesWith(new_li);
                  to_erase.push_back(li);
                  ++promoted;
                }
              }
            }
            continue;
          }
          if (*off < 0) continue;

          // Caller stack arguments (`[esp + 4..]` on x86, `[rsp + 0x28..]` on x64) not locally spilled:
          // bind via `ptrtoint(@llvm.addressofreturnaddress()) + rel_off` -> `ptr addrspace(1)` so
          // LLVM `BasicAA` never treats `+rel_off` as out-of-bounds of the 8-byte return-addr slot!
          if (*off >= kEntryStackOff + ptr_bytes && !written_pos_offs.contains(*off)) {
            llvm::IRBuilder<> B(li);
            auto* iptr_ty = (arch_ == Arch::X86_64) ? llvm::Type::getInt64Ty(*ctx_)
                                                    : llvm::Type::getInt32Ty(*ctx_);
            llvm::Value* base_p = get_caller_frame_base();
            llvm::Value* base_int = B.CreatePtrToInt(base_p, iptr_ty, "caller_sp_int");
            llvm::Value* arg_int =
                B.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, *off - kEntryStackOff));
            llvm::Value* arg_ptr = B.CreateIntToPtr(arg_int, llvm::PointerType::get(*ctx_, kTargetAS));
            auto* new_li =
                B.CreateAlignedLoad(li->getType(), arg_ptr, li->getAlign(), li->isVolatile());
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
            continue;
          }

          if (static_cast<uint64_t>(*off) + access_sz > stack_size) continue;

          llvm::IRBuilder<> B(li);
          llvm::Value* gep = B.CreateInBoundsGEP(
              i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
          auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), li->isVolatile());
          if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
            new_li->setMetadata(ctx_->getMDKindID("karyo.va"), md);
          }
          li->replaceAllUsesWith(new_li);
          to_erase.push_back(li);
          ++promoted;
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          auto off = extract_stack_ptr_off(si->getPointerOperand());
          if (off && *off >= 0 && static_cast<uint64_t>(*off) + access_sz <= stack_size) {
            llvm::IRBuilder<> B(si);
            llvm::Value* gep = B.CreateInBoundsGEP(
                i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
            auto* new_si =
                B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), si->isVolatile());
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
              } else if (auto o1 = resolve_off(bo->getOperand(1));
                         o1 && *o1 >= 0 && *o1 < kEntryStackOff) {
                base_off = o1;
                dyn_idx = bo->getOperand(0);
              }
              if (base_off && dyn_idx) {
                llvm::IRBuilder<> B(si);
                auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
                llvm::Value* idx64 = B.CreateZExtOrTrunc(dyn_idx, i64_ty);
                llvm::Value* full_off = B.CreateAdd(llvm::ConstantInt::get(i64_ty, *base_off), idx64);
                llvm::Value* gep = B.CreateGEP(i8_ty, stack_alloca, full_off);
                auto* new_si = B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(),
                                                    si->isVolatile());
                if (auto* md = si->getMetadata(ctx_->getMDKindID("karyo.va"))) {
                  new_si->setMetadata(ctx_->getMDKindID("karyo.va"), md);
                }
                to_erase.push_back(si);
                ++promoted;
              }
            }
          }
        }
      }
    }

    for (auto* inst : to_erase) inst->eraseFromParent();
  }
  return promoted;
}

uint32_t LiftedModule::cleanup_partial_regs() {
  using namespace llvm::PatternMatch;
  uint32_t simplified = 0;

  bool changed = true;
  while (changed) {
    changed = false;
    for (auto& F : *mod_) {
      if (F.isDeclaration()) continue;
      for (auto& BB : F) {
        for (auto it = BB.begin(); it != BB.end();) {
          llvm::Instruction& I = *it++;
          llvm::IRBuilder<> B(&I);

          // Pattern 1: trunc_iM(or(and(X, C_mask), Z)) where low M bits of C_mask are 0 -> trunc_iM(Z)
          if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(&I)) {
            unsigned dst_bits = tr->getDestTy()->getIntegerBitWidth();
            llvm::Value *x = nullptr, *z = nullptr;
            const llvm::APInt* c_mask = nullptr;
            llvm::Value* src = tr->getOperand(0);
            if ((match(src, m_Or(m_And(m_Value(x), m_APInt(c_mask)), m_Value(z))) ||
                 match(src, m_Or(m_Value(z), m_And(m_Value(x), m_APInt(c_mask))))) &&
                c_mask->trunc(dst_bits).isZero()) {
              llvm::Value* rep = B.CreateTruncOrBitCast(z, tr->getDestTy());
              I.replaceAllUsesWith(rep);
              I.eraseFromParent();
              ++simplified;
              changed = true;
              continue;
            }
          }

          // Pattern 2: dead narrower partial write overwritten by wider partial write:
          // or(and(or(and(X, C1), V1), C2), V2) where C2 clears all bits that ~C1 allowed V1 to set,
          // i.e., (~C1 & C2) == 0 and V1 only touches ~C1 (verified via zext/and).
          llvm::Value *inner_or = nullptr, *v2 = nullptr;
          const llvm::APInt* c2 = nullptr;
          if (match(&I, m_c_Or(m_And(m_Value(inner_or), m_APInt(c2)), m_Value(v2)))) {
            llvm::Value *x = nullptr, *v1 = nullptr, *v1_inner = nullptr;
            const llvm::APInt* c1 = nullptr;
            if (match(inner_or, m_c_Or(m_And(m_Value(x), m_APInt(c1)), m_Value(v1)))) {
              llvm::APInt written1 = ~(*c1);
              bool v1_bounded = false;
              if (match(v1, m_ZExt(m_Value(v1_inner)))) {
                unsigned w = v1_inner->getType()->getIntegerBitWidth();
                if (w < c1->getBitWidth() &&
                    llvm::APInt::getLowBitsSet(c1->getBitWidth(), w).isSubsetOf(written1)) {
                  v1_bounded = true;
                }
              }
              if (v1_bounded && (written1 & (*c2)).isZero()) {
                llvm::Value* new_and = B.CreateAnd(x, llvm::ConstantInt::get(I.getType(), *c2));
                llvm::Value* rep = B.CreateOr(new_and, v2);
                I.replaceAllUsesWith(rep);
                I.eraseFromParent();
                ++simplified;
                changed = true;
              }
            }
          }
        }
      }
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

uint32_t LiftedModule::specialize_paths(const PathSpecializeOptions& opts,
                                      const OverlayMap* overlay) {
  uint32_t total_bypassed = 0;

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

  auto eval_binop = [](unsigned opc, const llvm::APInt& a,
                       const llvm::APInt& b) -> std::optional<llvm::APInt> {
    switch (opc) {
      case llvm::Instruction::Add: return a + b;
      case llvm::Instruction::Sub: return a - b;
      case llvm::Instruction::Mul: return a * b;
      case llvm::Instruction::And: return a & b;
      case llvm::Instruction::Or:  return a | b;
      case llvm::Instruction::Xor: return a ^ b;
      case llvm::Instruction::Shl: return a.shl(b);
      case llvm::Instruction::LShr: return a.lshr(b);
      case llvm::Instruction::AShr: return a.ashr(b);
      default: return std::nullopt;
    }
  };

  auto eval_dispatch = [&](llvm::BasicBlock* disp_bb, llvm::PHINode* state_phi,
                           const llvm::APInt& state_val,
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
          if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&pi)) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(si->getPointerOperand())) {
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(si->getValueOperand())) {
                alloca_env[ai] = ci->getValue();
              } else {
                alloca_env.erase(ai);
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

    llvm::BasicBlock* cur = disp_bb;
    for (uint32_t step = 0; step < opts.max_hops && cur != nullptr; ++step) {
      if (cur != disp_bb) {
        bool pure_dispatch = true;
        for (auto& I : *cur) {
          if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
            if (li->getPointerAddressSpace() == kLocalAS &&
                llvm::isa<llvm::AllocaInst>(li->getPointerOperand())) {
              continue;
            }
            if (li->getPointerAddressSpace() == kTargetAS && overlay != nullptr) {
              auto ptr_v = get_val(li->getPointerOperand());
              if (ptr_v) {
                uint64_t va = ptr_v->getZExtValue();
                uint32_t bsz = cur->getDataLayout().getTypeStoreSize(li->getType());
                if (auto r = overlay->read_const_uint(va, bsz)) {
                  env[&I] = llvm::APInt(bsz * 8, *r);
                  continue;
                }
              }
            }
            pure_dispatch = false;
            break;
          }
          if (llvm::isa<llvm::PHINode>(&I) || llvm::isa<llvm::StoreInst>(&I) ||
              llvm::isa<llvm::CallBase>(&I) || llvm::isa<llvm::ReturnInst>(&I)) {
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
                env[&I] = it->second;
                continue;
              }
            }
          }
          if (li->getPointerAddressSpace() == kTargetAS && overlay != nullptr) {
            auto ptr_v = get_val(li->getPointerOperand());
            if (ptr_v) {
              uint64_t va = ptr_v->getZExtValue();
              uint32_t bsz = cur->getDataLayout().getTypeStoreSize(li->getType());
              if (auto r = overlay->read_const_uint(va, bsz)) {
                env[&I] = llvm::APInt(bsz * 8, *r);
                continue;
              }
            }
          }
          if (cur == disp_bb) return nullptr;
          return cur;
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
                  case llvm::Intrinsic::uadd_with_overflow: res_ap = a->uadd_ov(*b, ov); break;
                  case llvm::Intrinsic::sadd_with_overflow: res_ap = a->sadd_ov(*b, ov); break;
                  case llvm::Intrinsic::usub_with_overflow: res_ap = a->usub_ov(*b, ov); break;
                  case llvm::Intrinsic::ssub_with_overflow: res_ap = a->ssub_ov(*b, ov); break;
                  case llvm::Intrinsic::umul_with_overflow: res_ap = a->umul_ov(*b, ov); break;
                  case llvm::Intrinsic::smul_with_overflow: res_ap = a->smul_ov(*b, ov); break;
                  default: ok_ev = false; break;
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

      llvm::Instruction* term = cur->getTerminator();
      if (auto* sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
        auto cond = get_val(sw->getCondition());
        if (!cond) return cur == disp_bb ? nullptr : cur;
        auto* ci = llvm::ConstantInt::get(*ctx_, *cond);
        auto case_it = sw->findCaseValue(ci);
        llvm::BasicBlock* next =
            (case_it == sw->case_default()) ? sw->getDefaultDest() : case_it->getCaseSuccessor();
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

  std::function<std::shared_ptr<ExprNode>(unsigned, const std::shared_ptr<ExprNode>&, const std::shared_ptr<ExprNode>&, uint32_t&)> apply_binop =
      [&](unsigned op, const std::shared_ptr<ExprNode>& lhs, const std::shared_ptr<ExprNode>& rhs, uint32_t& leaf_count) -> std::shared_ptr<ExprNode> {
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
        case llvm::Instruction::Add: res = lval + rval; break;
        case llvm::Instruction::Sub: res = lval - rval; break;
        case llvm::Instruction::Xor: res = lval ^ rval; break;
        case llvm::Instruction::And: res = lval & rval; break;
        case llvm::Instruction::Or:  res = lval | rval; break;
        case llvm::Instruction::Mul: res = lval * rval; break;
        case llvm::Instruction::Shl: res = lval.shl(rval.getZExtValue()); break;
        case llvm::Instruction::LShr: res = lval.lshr(rval.getZExtValue()); break;
        case llvm::Instruction::AShr: res = lval.ashr(rval.getZExtValue()); break;
        default: return nullptr;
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
      [&](llvm::Value* v, uint32_t depth, uint32_t& leaf_count, llvm::BasicBlock* cur_disp_bb) -> std::shared_ptr<ExprNode> {
    if (depth > 6 || leaf_count >= 8) return nullptr;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      leaf_count++;
      if (leaf_count > 8) return nullptr;
      return std::make_shared<ExprNode>(ExprNode{false, ci->getValue(), nullptr, nullptr, nullptr});
    }
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
      unsigned op = bo->getOpcode();
      if (op == llvm::Instruction::Add || op == llvm::Instruction::Sub ||
          op == llvm::Instruction::Xor || op == llvm::Instruction::And ||
          op == llvm::Instruction::Or  || op == llvm::Instruction::Mul ||
          op == llvm::Instruction::Shl || op == llvm::Instruction::LShr ||
          op == llvm::Instruction::AShr) {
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
          return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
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
          return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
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
          return std::make_shared<ExprNode>(ExprNode{true, llvm::APInt(1, 0), n->cond, trans(n->t_branch), trans(n->f_branch)});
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

  std::function<std::shared_ptr<DecisionNode>(llvm::BasicBlock*, llvm::PHINode*, llvm::Value*, llvm::BasicBlock*)> resolve_decision_tree =
      [&](llvm::BasicBlock* dbb, llvm::PHINode* dphi, llvm::Value* inc, llvm::BasicBlock* pred_bb) -> std::shared_ptr<DecisionNode> {
    uint32_t leaf_c = 0;
    auto expr = eval_inc_expr(inc, 0, leaf_c, dbb);
    if (!expr) return nullptr;

    std::function<std::shared_ptr<DecisionNode>(const std::shared_ptr<ExprNode>&)> convert =
        [&](const std::shared_ptr<ExprNode>& en) -> std::shared_ptr<DecisionNode> {
      if (!en) return nullptr;
      if (!en->is_select) {
        llvm::BasicBlock* dst = eval_dispatch(dbb, dphi, en->val, pred_bb);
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

      llvm::BasicBlock* found_disp = nullptr;
      llvm::PHINode* found_phi = nullptr;
      llvm::BasicBlock* opt_merge_pred = nullptr;
      llvm::PHINode* opt_sub_phi = nullptr;

      for (auto& BB : F) {
        if (!opts.target_blocks.empty()) {
          bool match_tb = false;
          for (const auto& tb : opts.target_blocks) {
            if (BB.getName() == tb) { match_tb = true; break; }
          }
          if (!match_tb) continue;
        }

        for (auto& phi : BB.phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
          if (!opts.state_phis.empty()) {
            bool match_sp = false;
            for (const auto& sp : opts.state_phis) {
              if (phi.getName() == sp) { match_sp = true; break; }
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

            if (resolve_decision_tree(&BB, &phi, inc, pred) != nullptr) {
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
                if (sp->getParent() == pred && pred != &BB && sp->getNumIncomingValues() >= 2 && pred->sizeWithoutDebug() <= 16) {
                  bool has_call = false;
                  for (auto& I : *pred) {
                    if (llvm::isa<llvm::CallBase>(&I)) { has_call = true; break; }
                  }
                  if (!has_call) {
                    for (unsigned k = 0; k < sp->getNumIncomingValues(); ++k) {
                      llvm::BasicBlock* sub_pred = sp->getIncomingBlock(k);
                      auto* sub_br = llvm::dyn_cast<llvm::BranchInst>(sub_pred->getTerminator());
                      if (sub_br && sub_br->isUnconditional() && sub_br->getSuccessor(0) == pred) {
                        if (resolve_decision_tree(&BB, &phi, sp->getIncomingValue(k), sub_pred) != nullptr) {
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
        for (auto& bbb : F) {
          for (auto& p : bbb.phis()) {
            if (&p != found_phi && &p != opt_sub_phi) {
              llvm::DemotePHIToStack(&p);
            }
          }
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
            if (resolve_decision_tree(found_disp, found_phi, sinc, spred) != nullptr) {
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
        if (auto tree = resolve_decision_tree(found_disp, found_phi, inc, pred)) {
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
                    if (cl_v == ui) { is_clone = true; break; }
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
          llvm::BasicBlock* t_bb = dn->true_br->leaf_target
              ? dn->true_br->leaf_target
              : llvm::BasicBlock::Create(*ctx_, "spec.true", &F);
          llvm::BasicBlock* f_bb = dn->false_br->leaf_target
              ? dn->false_br->leaf_target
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
      run_passes("mem2reg,simplifycfg,instcombine,adce");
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

  bool changed = true;
  while (changed) {
    changed = false;
    for (auto& F : *mod_) {
      if (F.isDeclaration()) continue;
      for (auto& BB : F) {
        for (auto it = BB.begin(); it != BB.end();) {
          llvm::Instruction& I = *it++;
          llvm::Value *lhs = nullptr, *rhs = nullptr;
          llvm::Value* replacement = nullptr;
          llvm::IRBuilder<> B(&I);

          // Pattern 1 & 2: associative add-tree matching (resilient to LLVM Reassociate/-O2)
          // Handles (x ^ y) + ... + 2*(x & y) -> (x + y) + ...
          // and     (x | y) + ... + (x & y)   -> (x + y) + ...
          if (llvm::isa<llvm::BinaryOperator>(&I) && I.getOpcode() == llvm::Instruction::Add) {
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
            collect(&I, true);

            bool matched_pair = false;
            for (size_t i = 0; i < terms.size() && !matched_pair; ++i) {
              for (size_t j = 0; j < terms.size() && !matched_pair; ++j) {
                if (i == j) continue;
                llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
                bool is_xor_2and = match(terms[i], m_Xor(m_Value(x), m_Value(y))) &&
                                   match_2x(terms[j], inner) &&
                                   match(inner, m_And(m_Value(a), m_Value(b))) &&
                                   same_pair(x, y, a, b);
                bool is_or_and = !is_xor_2and &&
                                 match(terms[i], m_Or(m_Value(x), m_Value(y))) &&
                                 match(terms[j], m_And(m_Value(a), m_Value(b))) &&
                                 same_pair(x, y, a, b);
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
          if (!replacement && match(&I, m_Sub(m_Value(lhs), m_Value(rhs)))) {
            llvm::Value *x = nullptr, *y = nullptr, *inner = nullptr, *a = nullptr, *b = nullptr;
            // (x | y) - (x & y) == x ^ y
            if (match(lhs, m_Or(m_Value(x), m_Value(y))) &&
                match(rhs, m_And(m_Value(a), m_Value(b))) && same_pair(x, y, a, b)) {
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
                     match(inner, m_c_And(m_Not(m_Value(a)), m_Value(b))) &&
                     same_pair(x, y, a, b)) {
              replacement = B.CreateSub(a, b);
            }
          }

          // Pattern 4: Disjoint-OR / XOR & two's-complement mask identities
          // 4a. ((x & c2) | c3) ^ (x & c1) -> (x & (c1 ^ c2)) ^ c3  when (c2 & c3) == 0
          if (!replacement && llvm::isa<llvm::BinaryOperator>(&I) &&
              I.getOpcode() == llvm::Instruction::Xor) {
            llvm::Value *op0 = I.getOperand(0), *op1 = I.getOperand(1);
            const llvm::APInt *c1 = nullptr, *c2 = nullptr;
            // Also fold (v ^ c1) ^ c2 -> v ^ (c1 ^ c2)
            llvm::Value* v_inner = nullptr;
            if (match(op0, m_Xor(m_Value(v_inner), m_APInt(c1))) && match(op1, m_APInt(c2))) {
              replacement = B.CreateXor(v_inner, llvm::ConstantInt::get(I.getType(), *c1 ^ *c2));
            } else {
              auto try_or_xor = [&](llvm::Value* or_side, llvm::Value* and_side) -> llvm::Value* {
                llvm::Value *x1 = nullptr, *x2 = nullptr;
                const llvm::APInt *m1 = nullptr, *m2 = nullptr, *k3 = nullptr;
                if (match(or_side, m_c_Or(m_And(m_Value(x2), m_APInt(m2)), m_APInt(k3))) &&
                    match(and_side, m_And(m_Value(x1), m_APInt(m1))) && x1 == x2 &&
                    (*m2 & *k3).isZero()) {
                  llvm::Value* merged_and =
                      B.CreateAnd(x1, llvm::ConstantInt::get(I.getType(), *m1 ^ *m2));
                  return B.CreateXor(merged_and, llvm::ConstantInt::get(I.getType(), *k3));
                }
                return nullptr;
              };
              replacement = try_or_xor(op0, op1);
              if (!replacement) replacement = try_or_xor(op1, op0);
            }
          }

          // 4b. ((x & m) ^ c1) | c2 -> (x & m) ^ (c1 | c2)  when (m & c2) == 0
          if (!replacement && llvm::isa<llvm::BinaryOperator>(&I) &&
              I.getOpcode() == llvm::Instruction::Or) {
            llvm::Value* x = nullptr;
            const llvm::APInt *m = nullptr, *c1 = nullptr, *c2 = nullptr;
            if (match(&I, m_c_Or(m_Xor(m_And(m_Value(x), m_APInt(m)), m_APInt(c1)),
                                 m_APInt(c2))) &&
                (*m & *c2).isZero()) {
              llvm::Value* xm = B.CreateAnd(x, llvm::ConstantInt::get(I.getType(), *m));
              replacement = B.CreateXor(xm, llvm::ConstantInt::get(I.getType(), *c1 | *c2));
            }
          }

          // 4c. ((c - y) & m) -> (((y + ~c) & m) ^ m) when c < 0 (VMProtect NOR/NAND ~add idiom)
          // and (((z & mask2) + k) & m) -> ((z + k) & m) when ~mask2 = 2^b - 1 and (k & ~mask2) == 0 && (m & ~mask2) == 0
          if (!replacement && llvm::isa<llvm::BinaryOperator>(&I) &&
              I.getOpcode() == llvm::Instruction::And) {
            llvm::Value *y = nullptr, *z = nullptr;
            const llvm::APInt *c = nullptr, *m = nullptr, *mask2 = nullptr, *k = nullptr;
            if (match(&I, m_And(m_Sub(m_APInt(c), m_Value(y)), m_APInt(m))) && c->isNegative()) {
              llvm::APInt not_c = ~(*c);
              llvm::Value* add_v = B.CreateAdd(y, llvm::ConstantInt::get(I.getType(), not_c));
              llvm::Value* masked = B.CreateAnd(add_v, llvm::ConstantInt::get(I.getType(), *m));
              replacement = B.CreateXor(masked, llvm::ConstantInt::get(I.getType(), *m));
            } else if (match(&I, m_And(m_Add(m_And(m_Value(z), m_APInt(mask2)), m_APInt(k)),
                                       m_APInt(m)))) {
              llvm::APInt inv_m2 = ~(*mask2);
              if ((inv_m2 + 1).isPowerOf2() && (*k & inv_m2).isZero() && (*m & inv_m2).isZero()) {
                llvm::Value* add_v = B.CreateAdd(z, llvm::ConstantInt::get(I.getType(), *k));
                replacement = B.CreateAnd(add_v, llvm::ConstantInt::get(I.getType(), *m));
              }
            }
          }

          if (replacement) {
            I.replaceAllUsesWith(replacement);
            I.eraseFromParent();
            ++total;
            changed = true;
          }
        }
      }
    }
  }
  return total;
}

uint32_t LiftedModule::simplify_mba_cobra(bool verify_z3, uint32_t max_vars,
                                          uint32_t min_ast_size) {
  return CoBRAEngine::simplify_module(*this, verify_z3, max_vars, min_ast_size);
}

uint32_t LiftedModule::fold_opaque_predicates(const OverlayMap* overlay, uint32_t timeout_ms) {
  return Z3Engine::fold_opaque_predicates(*this, overlay, timeout_ms);
}

uint32_t LiftedModule::resolve_indirect_branches(const OverlayMap* overlay, uint32_t max_targets,
                                                 uint32_t timeout_ms) {
  return Z3Engine::resolve_in_module_indirect_branches(*this, overlay, max_targets, timeout_ms);
}

uint32_t LiftedModule::promote_memory_arena(VA base_va, uint32_t size,
                                            const std::string& alloca_name, bool zero_init) {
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
          arena_alloca = ai;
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

    auto match_arena_offset = [&](llvm::Value* ptr_op, uint64_t access_sz,
                                  llvm::IRBuilder<>& B) -> llvm::Value* {
      int64_t extra_const = 0;
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ptr_op)) {
        llvm::APInt ap(64, 0);
        if (!gep->accumulateConstantOffset(dl, ap)) return nullptr;
        extra_const += ap.getSExtValue();
        ptr_op = gep->getPointerOperand();
      }

      llvm::Value* int_v = nullptr;
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op)) {
        int_v = itp->getOperand(0);
      } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr_op)) {
        if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
          int_v = ce->getOperand(0);
        }
      }
      if (!int_v) return nullptr;

      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v)) {
        uint64_t va = static_cast<uint64_t>(static_cast<int64_t>(ci->getZExtValue()) + extra_const);
        if (va >= base_va && (va - base_va) + access_sz <= size) {
          return llvm::ConstantInt::get(i64_ty, va - base_va);
        }
        return nullptr;
      }

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(int_v)) {
        if (bo->getOpcode() == llvm::Instruction::Add ||
            bo->getOpcode() == llvm::Instruction::Or) {
          for (unsigned side = 0; side < 2; ++side) {
            if (auto* c_base = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(side))) {
              uint64_t bva =
                  static_cast<uint64_t>(static_cast<int64_t>(c_base->getZExtValue()) + extra_const);
              if (bva >= base_va && bva < base_va + size) {
                llvm::Value* dyn_part = bo->getOperand(1 - side);
                if (dyn_part->getType() != i64_ty) {
                  dyn_part = B.CreateZExtOrTrunc(dyn_part, i64_ty);
                }
                uint64_t base_rel = bva - base_va;
                return base_rel == 0
                           ? dyn_part
                           : B.CreateAdd(dyn_part, llvm::ConstantInt::get(i64_ty, base_rel));
              }
            }
          }
        }
      }
      return nullptr;
    };

    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS) continue;
          uint64_t sz = dl.getTypeStoreSize(li->getType());
          llvm::IRBuilder<> B(li);
          if (llvm::Value* rel_off = match_arena_offset(li->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
            auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), li->isVolatile());
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS) continue;
          uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          llvm::IRBuilder<> B(si);
          if (llvm::Value* rel_off = match_arena_offset(si->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, arena_alloca, rel_off);
            B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), si->isVolatile());
            to_erase.push_back(si);
            ++promoted;
          }
        }
      }
    }
    for (auto* inst : to_erase) inst->eraseFromParent();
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

  auto simplify_paired_lo_hi = [&](llvm::Function& F) -> bool {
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
            if (p_lo->getNumIncomingValues() == 2) {
              llvm::SelectInst* s_lo = nullptr;
              bool self_back = false;
              for (unsigned i = 0; i < 2; ++i) {
                llvm::Value* inc = p_lo->getIncomingValue(i);
                if (inc == bo) self_back = true;
                else if (auto* sl = llvm::dyn_cast<llvm::SelectInst>(inc)) s_lo = sl;
              }
              if (self_back && s_lo && s_lo->getCondition() == s_hi->getCondition()) {
                llvm::Value* ht_base = nullptr;
                uint64_t ht_mask = 0;
                auto* c_lof = llvm::dyn_cast<llvm::ConstantInt>(s_lo->getFalseValue());
                auto* c_hif = llvm::dyn_cast<llvm::ConstantInt>(s_hi->getFalseValue());
                if (match_masked(s_hi->getTrueValue(), ht_base, ht_mask) &&
                    ht_mask == kHigh32Mask && ht_base == s_lo->getTrueValue() && c_lof && c_hif &&
                    (c_lof->getZExtValue() & kHigh32Mask) == 0 &&
                    (c_hif->getZExtValue() & kLow32Mask) == 0) {
                  uint64_t full_c = c_hif->getZExtValue() | c_lof->getZExtValue();
                  llvm::IRBuilder<> ib(s_lo);
                  llvm::Value* merged = ib.CreateSelect(s_lo->getCondition(), s_lo->getTrueValue(),
                                                        ib.getInt64(full_c));
                  bo->replaceAllUsesWith(merged);
                  bo->eraseFromParent();
                  p_lo->replaceAllUsesWith(merged);
                  p_lo->eraseFromParent();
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
      if (simplify_paired_lo_hi(F) || collapse_closed_split_phis(F, DT)) {
        ++total;
        progress = true;
      }
    }
  }
  return total;
}

IRMetrics LiftedModule::run_passes(const std::string& pipeline, const OverlayMap* overlay) {
  if (pipeline.empty()) return metrics();

  // Split pipeline into segments separated by ','
  std::vector<std::string> tokens;
  {
    std::stringstream ss(pipeline);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      tok = trim(tok);
      if (!tok.empty()) tokens.push_back(tok);
    }
  }

  auto run_llvm_segment = [&](const std::vector<std::string>& seg) {
    if (seg.empty()) return;
    std::string joined;
    for (size_t i = 0; i < seg.size(); ++i) {
      if (i > 0) joined += ",";
      joined += seg[i];
    }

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

    llvm::ModulePassManager MPM;
    if (auto err = PB.parsePassPipeline(MPM, joined)) {
      llvm::consumeError(std::move(err));
      // Retry wrapped as function(...) pipeline for convenience (e.g. "mem2reg,instcombine,dce")
      llvm::ModulePassManager MPM2;
      std::string wrapped = "function(" + joined + ")";
      if (auto err2 = PB.parsePassPipeline(MPM2, wrapped)) {
        throw std::runtime_error("Invalid LLVM pass pipeline '" + joined +
                                 "': " + llvm::toString(std::move(err2)));
      }
      MPM2.run(*mod_, MAM);
    } else {
      MPM.run(*mod_, MAM);
    }
  };

  std::vector<std::string> pending_llvm;
  for (const auto& tok : tokens) {
    if (tok == "overlay_fold") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      if (overlay) {
        fold_overlay_constants(*overlay);
      }
    } else if (tok == "stack_promote") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      promote_stack();
    } else if (tok == "partial_reg_cleanup") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      cleanup_partial_regs();
    } else if (tok == "path_specialize") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      specialize_paths({}, overlay);
    } else if (tok == "mba_simplify") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      simplify_mba();
    } else if (tok == "cobra_mba" || tok == "cobra-simplify") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      simplify_mba_cobra(/*verify_z3=*/true);
    } else if (tok == "z3_opaque_pred") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      fold_opaque_predicates(overlay);
    } else if (tok == "z3_indirect_br") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      resolve_indirect_branches(overlay);
    } else if (tok == "cleanup_split_phis") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      cleanup_split_phis();
    } else if (tok.starts_with("default<")) {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      run_llvm_segment({tok});
    } else if (tok == "instcombine") {
      pending_llvm.push_back("instcombine<no-verify-fixpoint>");
    } else {
      pending_llvm.push_back(tok);
    }
  }
  run_llvm_segment(pending_llvm);

  // Propagate `!karyo.va` metadata to PHIs and newly synthesized instructions (e.g. folded icmp/select)
  // created by LLVM passes so instruction-level VA provenance remains near-complete.
  const unsigned karyo_va_kind = ctx_->getMDKindID("karyo.va");
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (auto& BB : F) {
      llvm::MDNode* bb_md = nullptr;
      std::string bname = BB.getName().str();
      if (bname.rfind("bb_", 0) == 0 && bname.size() > 3) {
        try {
          size_t pos = 0;
          std::string hex = bname.substr(3);
          VA parsed = std::stoull(hex, &pos, 16);
          if (pos == hex.size() && parsed >= 0x1000) {
            bb_md = llvm::MDNode::get(
                *ctx_, {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, parsed))});
          }
        } catch (...) {
        }
      }
      if (!bb_md) {
        for (auto& I : BB) {
          if (auto* md = I.getMetadata(karyo_va_kind)) {
            bb_md = md;
            break;
          }
        }
      }
      llvm::MDNode* last_md = nullptr;
      for (auto& I : BB) {
        if (auto* md = I.getMetadata(karyo_va_kind)) {
          last_md = md;
          continue;
        }
        if (llvm::isa<llvm::AllocaInst>(&I)) continue;
        if (llvm::isa<llvm::PHINode>(&I)) {
          if (bb_md) I.setMetadata(karyo_va_kind, bb_md);
          continue;
        }
        llvm::MDNode* inherited = nullptr;
        for (const llvm::Use& u : I.operands()) {
          if (auto* op_i = llvm::dyn_cast<llvm::Instruction>(u.get())) {
            if (op_i->getParent() == &BB) {
              if (auto* omd = op_i->getMetadata(karyo_va_kind)) {
                inherited = omd;
                break;
              }
            }
          }
        }
        if (!inherited) inherited = last_md ? last_md : bb_md;
        if (inherited) {
          I.setMetadata(karyo_va_kind, inherited);
          last_md = inherited;
        }
      }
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

std::vector<uint8_t> LiftedModule::emit_coff_object() const {
  init_llvm_x86_once();

  std::string triple_str = windows_triple(arch_);
  std::string err;
  const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple_str, err);
  if (!target) {
    throw std::runtime_error("LLVM TargetRegistry lookup failed for " + triple_str + ": " + err);
  }

  llvm::TargetOptions opt;
  auto rm = std::optional<llvm::Reloc::Model>(llvm::Reloc::PIC_);
  std::unique_ptr<llvm::TargetMachine> tm(
      target->createTargetMachine(triple_str, "generic", "", opt, rm));
  if (!tm) {
    throw std::runtime_error("Failed to create LLVM TargetMachine for " + triple_str);
  }

  // Clone module so codegen passes & addrspace legalization don't mutate the lifted IR
  auto cloned = llvm::CloneModule(*mod_);
  cloned->setDataLayout(tm->createDataLayout());
  cloned->setTargetTriple(triple_str);

  // Lower addrspace(1) loads/stores/inttoptr to addrspace(0) for native X86 COFF codegen
  llvm::LLVMContext& c = cloned->getContext();
  auto* ptr0 = llvm::PointerType::get(c, 0);
  for (auto& F : *cloned) {
    if (F.isDeclaration()) continue;
    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p = li->getPointerOperand();
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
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
            if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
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
              auto* ia = llvm::InlineAsm::get(
                  cf->getFunctionType(), "cpuid",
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
              auto* ia = llvm::InlineAsm::get(fn_ty, "rdtsc",
                                              "={ax},={dx},~{dirflag},~{fpsr},~{flags}",
                                              /*hasSideEffects=*/true);
              llvm::Value* pair = B.CreateCall(ia, {});
              llvm::Value* lo = B.CreateZExt(B.CreateExtractValue(pair, 0), B.getInt64Ty());
              llvm::Value* hi =
                  B.CreateShl(B.CreateZExt(B.CreateExtractValue(pair, 1), B.getInt64Ty()), 32);
              ci->replaceAllUsesWith(B.CreateOr(hi, lo));
              to_erase.push_back(ci);
            }
          }
        }
      }
    }
    for (auto* inst : to_erase) inst->eraseFromParent();
    // Clean up any now-dead inttoptr addrspace(1) instructions
    std::vector<llvm::Instruction*> dead_itp;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(&I)) {
          if (itp->use_empty()) dead_itp.push_back(itp);
        }
      }
    }
    for (auto* inst : dead_itp) inst->eraseFromParent();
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
PCodeBlock eliminate_dead_flags_in_block(const PCodeBlock& block,
                                         const std::unordered_set<uint64_t>& flag_offsets,
                                         bool block_returns) {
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

  // Backward liveness for flag registers and Unique temporaries.
  // At block exit: flags are dead if block returns; otherwise conservatively live.
  std::unordered_set<uint64_t> live_flags;
  if (!block_returns) {
    live_flags = flag_offsets;
  }
  std::unordered_set<uint64_t> live_uniques;

  auto is_pure_op = [](uint32_t opc) {
    switch (static_cast<ghidra::OpCode>(opc)) {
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

  for (int idx = static_cast<int>(flat.size()) - 1; idx >= 0; --idx) {
    const PCodeOp& op = *flat[idx].op;

    // Conservative barrier on CALL/CALLIND/CALLOTHER: mark all flags live before calls?
    // Actually x86 calls clobber flags (caller-saved), so flags are dead across calls!
    bool dead = false;
    if (is_pure_op(op.opcode) && op.output.has_value()) {
      const auto& out = *op.output;
      if (out.space == VarnodeSpace::Register && flag_offsets.contains(out.offset)) {
        if (!live_flags.contains(out.offset)) {
          dead = true;
        } else {
          live_flags.erase(out.offset);
        }
      } else if (out.space == VarnodeSpace::Unique) {
        if (!live_uniques.contains(out.offset)) {
          dead = true;
        } else {
          live_uniques.erase(out.offset);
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
        live_uniques.insert(in.offset);
      }
    }
  }

  PCodeBlock cleaned;
  cleaned.start_va = block.start_va;
  cleaned.insns.resize(block.insns.size());
  for (size_t i = 0; i < block.insns.size(); ++i) {
    cleaned.insns[i].va = block.insns[i].va;
    cleaned.insns[i].length = block.insns[i].length;
  }
  for (size_t k = 0; k < flat.size(); ++k) {
    if (keep[k]) {
      cleaned.insns[flat[k].insn_idx].ops.push_back(*flat[k].op);
    }
  }
  return cleaned;
}

}  // namespace

LLVMLifter::LLVMLifter(Arch arch, const std::string& spec_dir)
    : arch_(arch), sleigh_(arch, spec_dir) {}

std::unique_ptr<LiftedModule> LLVMLifter::lift_cfg(const CFG& cfg, const OverlayMap& mem,
                                                   const std::string& func_name,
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

  llvm::Function* fn =
      llvm::Function::Create(fty, llvm::Function::ExternalLinkage, fname, mod);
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
    fn->getArg(0)->setName("state");
  }

  // Gather canonical x86 / x86-64 architectural registers from SLEIGH
  std::vector<CanonicalReg> canonical_regs;
  auto add_canonical = [&](const std::string& nm) {
    if (auto vn = sleigh_.register_varnode(nm)) {
      canonical_regs.push_back(CanonicalReg{nm, vn->offset, vn->size, nullptr});
    }
  };

  if (arch_ == Arch::X86_64) {
    for (const char* r : {"RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP",
                          "R8",  "R9",  "R10", "R11", "R12", "R13", "R14", "R15", "RIP"}) {
      add_canonical(r);
    }
    for (const char* x : {"XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5", "XMM6", "XMM7",
                          "XMM8", "XMM9", "XMM10", "XMM11", "XMM12", "XMM13", "XMM14", "XMM15"}) {
      add_canonical(x);
    }
  } else {
    for (const char* r : {"EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP", "EIP"}) {
      add_canonical(r);
    }
    for (const char* x : {"XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5", "XMM6", "XMM7"}) {
      add_canonical(x);
    }
  }

  std::unordered_set<uint64_t> flag_offsets;
  for (const char* fl : {"CF", "PF", "AF", "ZF", "SF", "OF", "DF"}) {
    if (auto vn = sleigh_.register_varnode(fl)) {
      canonical_regs.push_back(CanonicalReg{fl, vn->offset, vn->size, nullptr});
      if (std::strcmp(fl, "DF") != 0) {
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
  auto* stack_top_ptr =
      builder.CreateInBoundsGEP(stack_arr_ty, stack_alloca,
                                {llvm::ConstantInt::get(iptr_ty, 0),
                                 llvm::ConstantInt::get(iptr_ty, kStackInitOff)});
  auto* stack_top_int = builder.CreatePtrToInt(stack_top_ptr, iptr_ty);

  // Map register name -> CanonicalReg*
  std::unordered_map<std::string, CanonicalReg*> reg_by_name;
  for (auto& cr : canonical_regs) reg_by_name[cr.name] = &cr;

  // Ordered GPR table for raw_state_abi marshaling (matches PEPatcher ABI shim layout)
  std::vector<const char*> state_gpr_order;
  if (arch_ == Arch::X86_64) {
    state_gpr_order = {"RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP",
                       "R8",  "R9",  "R10", "R11", "R12", "R13", "R14", "R15"};
  } else {
    state_gpr_order = {"EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP"};
  }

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

  auto get_or_create_extra_reg = [&](uint64_t offset, uint32_t size,
                                     const std::string& hint) -> llvm::AllocaInst* {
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
      if (std::strcmp(rname, "RSP") == 0 || std::strcmp(rname, "ESP") == 0) continue;
      if (reg_by_name.contains(rname)) {
        llvm::Value* slot =
            builder.CreateInBoundsGEP(iptr_ty, state_ptr, llvm::ConstantInt::get(iptr_ty, idx));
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
        if (std::strcmp(rname, "RSP") == 0 || std::strcmp(rname, "ESP") == 0) continue;
        if (reg_by_name.contains(rname)) {
          llvm::Value* val = exb.CreateLoad(iptr_ty, reg_by_name[rname]->alloca);
          llvm::Value* slot =
              exb.CreateInBoundsGEP(iptr_ty, state_ptr, llvm::ConstantInt::get(iptr_ty, idx));
          exb.CreateStore(val, slot);
        }
      }
    }
    const char* ret_reg = (arch_ == Arch::X86_64) ? "RAX" : "EAX";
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
    auto* cty =
        llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty, iptr_ty, iptr_ty, iptr_ty}, false);
    return mod.getOrInsertFunction("karyo.call_indirect", cty);
  };
  auto get_indirect_jmp_helper = [&]() -> llvm::FunctionCallee {
    auto* jty = llvm::FunctionType::get(void_ty, {iptr_ty, iptr_ty}, false);
    return mod.getOrInsertFunction("karyo.jump_indirect", jty);
  };

  const unsigned karyo_va_kind = ctx.getMDKindID("karyo.va");
  auto make_va_md = [&](VA va) -> llvm::MDNode* {
    return llvm::MDNode::get(
        ctx, {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))});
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
    PCodeBlock pblock = sleigh_.lift_block(mem, bb);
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
          auto* ptr = builder.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, vn.offset),
                                             target_ptr_ty);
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
            if (vn.offset == parent->offset && vn.size == parent->size) {
              builder.CreateStore(val, parent->alloca);
            } else {
              auto* pty = llvm::Type::getIntNTy(ctx, parent->size * 8);
              uint64_t bit_shift = (vn.offset - parent->offset) * 8;
              llvm::APInt mask = llvm::APInt::getBitsSet(parent->size * 8,
                                                         static_cast<unsigned>(bit_shift),
                                                         static_cast<unsigned>(bit_shift + bits));
              llvm::Value* old_v = builder.CreateLoad(pty, parent->alloca);
              llvm::Value* cleared = builder.CreateAnd(old_v, llvm::ConstantInt::get(pty, ~mask));
              llvm::Value* ext = builder.CreateZExt(val, pty);
              if (bit_shift > 0) {
                ext = builder.CreateShl(ext, llvm::ConstantInt::get(pty, bit_shift));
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
          auto* ptr = builder.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, vn.offset),
                                             target_ptr_ty);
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
        if (mnem == "cpuid") {
          auto* i32_ty = builder.getInt32Ty();
          auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty, i32_ty});
          auto* cty = llvm::FunctionType::get(ret_ty, {i32_ty, i32_ty}, false);
          auto cpuid_fn = mod.getOrInsertFunction("karyo.x86.cpuid", cty);
          auto load32 = [&](const char* r64, const char* r32) -> llvm::Value* {
            const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
            if (!reg_by_name.contains(rn)) return builder.getInt32(0);
            return coerce_int(
                builder.CreateLoad(llvm::Type::getIntNTy(ctx, reg_by_name[rn]->size * 8),
                                   reg_by_name[rn]->alloca),
                32);
          };
          auto store_res32 = [&](const char* r64, const char* r32, llvm::Value* v32) {
            const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
            if (!reg_by_name.contains(rn)) return;
            llvm::Value* ext = (arch_ == Arch::X86_64) ? builder.CreateZExt(v32, i64_ty) : v32;
            builder.CreateStore(ext, reg_by_name[rn]->alloca);
          };
          llvm::Value* res =
              builder.CreateCall(cpuid_fn, {load32("RAX", "EAX"), load32("RCX", "ECX")});
          store_res32("RAX", "EAX", builder.CreateExtractValue(res, 0));
          store_res32("RBX", "EBX", builder.CreateExtractValue(res, 1));
          store_res32("RCX", "ECX", builder.CreateExtractValue(res, 2));
          store_res32("RDX", "EDX", builder.CreateExtractValue(res, 3));
          continue;
        }
        if (mnem == "rdtsc" || mnem == "rdtscp") {
          auto* cty = llvm::FunctionType::get(i64_ty, {}, false);
          auto tsc_fn = mod.getOrInsertFunction("karyo.x86.rdtsc", cty);
          llvm::Value* tsc = builder.CreateCall(tsc_fn, {});
          auto store_res32 = [&](const char* r64, const char* r32, llvm::Value* v32) {
            const char* rn = (arch_ == Arch::X86_64) ? r64 : r32;
            if (!reg_by_name.contains(rn)) return;
            llvm::Value* ext = (arch_ == Arch::X86_64) ? builder.CreateZExt(v32, i64_ty) : v32;
            builder.CreateStore(ext, reg_by_name[rn]->alloca);
          };
          store_res32("RAX", "EAX", builder.CreateTrunc(tsc, builder.getInt32Ty()));
          store_res32("RDX", "EDX",
                      builder.CreateTrunc(builder.CreateLShr(tsc, 32), builder.getInt32Ty()));
          if (mnem == "rdtscp") {
            store_res32("RCX", "ECX", builder.getInt32(0));
          }
          continue;
        }
      }

      // Pre-scan for intra-instruction relative P-Code branch targets (CMOVcc, REP, etc.)
      for (size_t op_i = 0; op_i < pinsn.ops.size(); ++op_i) {
        const auto& op = pinsn.ops[op_i];
        auto opc = static_cast<ghidra::OpCode>(op.opcode);
        if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !op.inputs.empty() &&
            op.inputs[0].space == VarnodeSpace::Const) {
          int64_t rel = static_cast<int64_t>(op.inputs[0].offset);
          int64_t target_idx = static_cast<int64_t>(op_i) + rel;
          if (target_idx >= 0 && target_idx <= static_cast<int64_t>(pinsn.ops.size())) {
            size_t tidx = static_cast<size_t>(target_idx);
            if (!intra_bbs.contains(tidx)) {
              intra_bbs[tidx] = llvm::BasicBlock::Create(ctx, "intra", fn);
            }
          }
        }
      }

      VA insn_next_va = pinsn.va + pinsn.length;
      const bool has_next_insn_in_bb = (i_idx + 1 < pblock.insns.size());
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

        auto bin_int = [&](auto fn_build) {
          llvm::Value* a = read_varnode(op.inputs[0]);
          llvm::Value* b = coerce_int(read_varnode(op.inputs[1]), a->getType()->getIntegerBitWidth());
          write_varnode(*op.output, fn_build(a, b));
        };

        auto cmp_int = [&](llvm::CmpInst::Predicate pred) {
          llvm::Value* a = read_varnode(op.inputs[0]);
          llvm::Value* b = coerce_int(read_varnode(op.inputs[1]), a->getType()->getIntegerBitWidth());
          llvm::Value* cmp = builder.CreateICmp(pred, a, b);
          write_varnode(*op.output, builder.CreateZExt(cmp, llvm::Type::getIntNTy(ctx, op.output->size * 8)));
        };

        switch (opc) {
          case ghidra::CPUI_COPY:
            write_varnode(*op.output, read_varnode(op.inputs[0]));
            break;

          case ghidra::CPUI_LOAD: {
            // inputs[0] = space id const, inputs[1] = address
            llvm::Value* addr = coerce_int(read_varnode(op.inputs[1]), ptr_bits);
            llvm::Value* ptr = builder.CreateIntToPtr(addr, target_ptr_ty);
            auto* ty = llvm::Type::getIntNTy(ctx, op.output->size * 8);
            write_varnode(*op.output, builder.CreateLoad(ty, ptr));
            break;
          }

          case ghidra::CPUI_STORE: {
            // inputs[0] = space id const, inputs[1] = address, inputs[2] = value
            llvm::Value* addr = coerce_int(read_varnode(op.inputs[1]), ptr_bits);
            llvm::Value* ptr = builder.CreateIntToPtr(addr, target_ptr_ty);
            llvm::Value* val = read_varnode(op.inputs[2]);
            builder.CreateStore(val, ptr);
            break;
          }

          case ghidra::CPUI_INT_ADD:
            bin_int([&](auto* a, auto* b) { return builder.CreateAdd(a, b); });
            break;
          case ghidra::CPUI_INT_SUB:
            bin_int([&](auto* a, auto* b) { return builder.CreateSub(a, b); });
            break;
          case ghidra::CPUI_INT_MULT:
            bin_int([&](auto* a, auto* b) { return builder.CreateMul(a, b); });
            break;
          case ghidra::CPUI_INT_DIV:
            bin_int([&](auto* a, auto* b) { return builder.CreateUDiv(a, b); });
            break;
          case ghidra::CPUI_INT_SDIV:
            bin_int([&](auto* a, auto* b) { return builder.CreateSDiv(a, b); });
            break;
          case ghidra::CPUI_INT_REM:
            bin_int([&](auto* a, auto* b) { return builder.CreateURem(a, b); });
            break;
          case ghidra::CPUI_INT_SREM:
            bin_int([&](auto* a, auto* b) { return builder.CreateSRem(a, b); });
            break;
          case ghidra::CPUI_INT_AND:
            bin_int([&](auto* a, auto* b) { return builder.CreateAnd(a, b); });
            break;
          case ghidra::CPUI_INT_OR:
            bin_int([&](auto* a, auto* b) { return builder.CreateOr(a, b); });
            break;
          case ghidra::CPUI_INT_XOR:
            bin_int([&](auto* a, auto* b) { return builder.CreateXor(a, b); });
            break;
          case ghidra::CPUI_INT_LEFT:
            bin_int([&](auto* a, auto* b) { return builder.CreateShl(a, b); });
            break;
          case ghidra::CPUI_INT_RIGHT:
            bin_int([&](auto* a, auto* b) { return builder.CreateLShr(a, b); });
            break;
          case ghidra::CPUI_INT_SRIGHT:
            bin_int([&](auto* a, auto* b) { return builder.CreateAShr(a, b); });
            break;
          case ghidra::CPUI_INT_2COMP:
            write_varnode(*op.output, builder.CreateNeg(read_varnode(op.inputs[0])));
            break;
          case ghidra::CPUI_INT_NEGATE:
            write_varnode(*op.output, builder.CreateNot(read_varnode(op.inputs[0])));
            break;
          case ghidra::CPUI_INT_ZEXT:
            write_varnode(*op.output,
                          builder.CreateZExt(read_varnode(op.inputs[0]),
                                             llvm::Type::getIntNTy(ctx, op.output->size * 8)));
            break;
          case ghidra::CPUI_INT_SEXT:
            write_varnode(*op.output,
                          builder.CreateSExt(read_varnode(op.inputs[0]),
                                             llvm::Type::getIntNTy(ctx, op.output->size * 8)));
            break;

          case ghidra::CPUI_INT_EQUAL:
            cmp_int(llvm::CmpInst::ICMP_EQ);
            break;
          case ghidra::CPUI_INT_NOTEQUAL:
            cmp_int(llvm::CmpInst::ICMP_NE);
            break;
          case ghidra::CPUI_INT_LESS:
            cmp_int(llvm::CmpInst::ICMP_ULT);
            break;
          case ghidra::CPUI_INT_LESSEQUAL:
            cmp_int(llvm::CmpInst::ICMP_ULE);
            break;
          case ghidra::CPUI_INT_SLESS:
            cmp_int(llvm::CmpInst::ICMP_SLT);
            break;
          case ghidra::CPUI_INT_SLESSEQUAL:
            cmp_int(llvm::CmpInst::ICMP_SLE);
            break;

          case ghidra::CPUI_INT_CARRY: {
            llvm::Value* a = read_varnode(op.inputs[0]);
            unsigned bw = a->getType()->getIntegerBitWidth();
            llvm::Value* b = coerce_int(read_varnode(op.inputs[1]), bw);
            auto* ov = builder.CreateBinaryIntrinsic(llvm::Intrinsic::uadd_with_overflow, a, b);
            llvm::Value* cflag = builder.CreateExtractValue(ov, 1);
            write_varnode(*op.output,
                          builder.CreateZExt(cflag, llvm::Type::getIntNTy(ctx, op.output->size * 8)));
            break;
          }
          case ghidra::CPUI_INT_SCARRY: {
            llvm::Value* a = read_varnode(op.inputs[0]);
            unsigned bw = a->getType()->getIntegerBitWidth();
            llvm::Value* b = coerce_int(read_varnode(op.inputs[1]), bw);
            auto* ov = builder.CreateBinaryIntrinsic(llvm::Intrinsic::sadd_with_overflow, a, b);
            llvm::Value* cflag = builder.CreateExtractValue(ov, 1);
            write_varnode(*op.output,
                          builder.CreateZExt(cflag, llvm::Type::getIntNTy(ctx, op.output->size * 8)));
            break;
          }
          case ghidra::CPUI_INT_SBORROW: {
            llvm::Value* a = read_varnode(op.inputs[0]);
            unsigned bw = a->getType()->getIntegerBitWidth();
            llvm::Value* b = coerce_int(read_varnode(op.inputs[1]), bw);
            auto* ov = builder.CreateBinaryIntrinsic(llvm::Intrinsic::ssub_with_overflow, a, b);
            llvm::Value* cflag = builder.CreateExtractValue(ov, 1);
            write_varnode(*op.output,
                          builder.CreateZExt(cflag, llvm::Type::getIntNTy(ctx, op.output->size * 8)));
            break;
          }

          case ghidra::CPUI_BOOL_NEGATE: {
            llvm::Value* a = read_varnode(op.inputs[0]);
            llvm::Value* is_zero = builder.CreateICmpEQ(
                a, llvm::ConstantInt::get(a->getType(), 0));
            write_varnode(*op.output,
                          builder.CreateZExt(is_zero, llvm::Type::getIntNTy(ctx, op.output->size * 8)));
            break;
          }
          case ghidra::CPUI_BOOL_AND:
          case ghidra::CPUI_BOOL_OR:
          case ghidra::CPUI_BOOL_XOR: {
            llvm::Value* a = builder.CreateICmpNE(
                read_varnode(op.inputs[0]),
                llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, op.inputs[0].size * 8), 0));
            llvm::Value* b = builder.CreateICmpNE(
                read_varnode(op.inputs[1]),
                llvm::ConstantInt::get(llvm::Type::getIntNTy(ctx, op.inputs[1].size * 8), 0));
            llvm::Value* res = (opc == ghidra::CPUI_BOOL_AND)
                                   ? builder.CreateAnd(a, b)
                                   : (opc == ghidra::CPUI_BOOL_OR ? builder.CreateOr(a, b)
                                                                  : builder.CreateXor(a, b));
            write_varnode(*op.output,
                          builder.CreateZExt(res, llvm::Type::getIntNTy(ctx, op.output->size * 8)));
            break;
          }

          case ghidra::CPUI_SUBPIECE: {
            // out = trunc(in0 >> (in1 * 8))
            llvm::Value* v = read_varnode(op.inputs[0]);
            uint64_t low_byte = op.inputs[1].offset;
            if (low_byte > 0) {
              v = builder.CreateLShr(v, llvm::ConstantInt::get(v->getType(), low_byte * 8));
            }
            write_varnode(*op.output, coerce_int(v, op.output->size * 8));
            break;
          }

          case ghidra::CPUI_PIECE: {
            // out = (zext(hi) << (lo_bytes * 8)) | zext(lo)
            unsigned out_bits = op.output->size * 8;
            auto* out_ty = llvm::Type::getIntNTy(ctx, out_bits);
            llvm::Value* hi = builder.CreateZExtOrTrunc(read_varnode(op.inputs[0]), out_ty);
            llvm::Value* lo = builder.CreateZExtOrTrunc(read_varnode(op.inputs[1]), out_ty);
            llvm::Value* shifted =
                builder.CreateShl(hi, llvm::ConstantInt::get(out_ty, op.inputs[1].size * 8));
            write_varnode(*op.output, builder.CreateOr(shifted, lo));
            break;
          }

          case ghidra::CPUI_POPCOUNT: {
            llvm::Value* v = read_varnode(op.inputs[0]);
            llvm::Value* pc = builder.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, v);
            write_varnode(*op.output, coerce_int(pc, op.output->size * 8));
            break;
          }

          case ghidra::CPUI_LZCOUNT: {
            llvm::Value* v = read_varnode(op.inputs[0]);
            llvm::Function* ctlz =
                llvm::Intrinsic::getDeclaration(&mod, llvm::Intrinsic::ctlz, {v->getType()});
            llvm::Value* lz = builder.CreateCall(ctlz, {v, llvm::ConstantInt::getFalse(ctx)});
            write_varnode(*op.output, coerce_int(lz, op.output->size * 8));
            break;
          }

          case ghidra::CPUI_BRANCH: {
            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(op_i) + static_cast<int64_t>(op.inputs[0].offset);
              auto it = intra_bbs.find(static_cast<size_t>(tidx));
              if (it != intra_bbs.end()) {
                builder.CreateBr(it->second);
              }
            } else {
              VA target = op.inputs[0].offset;
              if (target == insn_next_va && has_next_insn_in_bb) {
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
            llvm::Value* cond = builder.CreateICmpNE(
                cond_raw, llvm::ConstantInt::get(cond_raw->getType(), 0));
            if (op.inputs[0].space == VarnodeSpace::Const) {
              int64_t tidx = static_cast<int64_t>(op_i) + static_cast<int64_t>(op.inputs[0].offset);
              llvm::BasicBlock* true_bb = intra_bbs.contains(static_cast<size_t>(tidx))
                                              ? intra_bbs[static_cast<size_t>(tidx)]
                                              : exit_bb;
              llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "intra_cont", fn);
              builder.CreateCondBr(cond, true_bb, fall_bb);
              builder.SetInsertPoint(fall_bb);
            } else {
              VA target = op.inputs[0].offset;
              if (target == insn_next_va && has_next_insn_in_bb) {
                // Intra-block conditional skip to `inst_next` (e.g. CMOVcc, string prefixes)
                llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "cmov_body", fn);
                builder.CreateCondBr(cond, get_next_insn_bb(), fall_bb);
                builder.SetInsertPoint(fall_bb);
              } else {
                llvm::BasicBlock* true_bb = va_to_bb.contains(target) ? va_to_bb[target] : exit_bb;
                llvm::BasicBlock* false_bb =
                    va_to_bb.contains(insn_next_va) ? va_to_bb[insn_next_va] : exit_bb;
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
                fb.CreateCall(get_indirect_jmp_helper(),
                              {target, llvm::ConstantInt::get(iptr_ty, pinsn.va)});
                fb.CreateBr(exit_bb);
              }
              auto* sw = builder.CreateSwitch(target, default_bb,
                                              static_cast<unsigned>(bb.successors.size()));
              for (VA succ_va : bb.successors) {
                if (va_to_bb.contains(succ_va)) {
                  sw->addCase(llvm::ConstantInt::get(iptr_ty, succ_va), va_to_bb[succ_va]);
                }
              }
            } else {
              builder.CreateCall(get_indirect_jmp_helper(),
                                 {target, llvm::ConstantInt::get(iptr_ty, pinsn.va)});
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
              if (next_insn.mnemonic == "sub" &&
                  (next_insn.text.find("rsp, rax") != std::string::npos ||
                   next_insn.text.find("esp, eax") != std::string::npos)) {
                is_stack_probe = true;
              }
            }
            if (!is_explicit_noop && !is_stack_probe) {
              std::ostringstream sym;
              sym << "__karyo_va_" << std::hex << target;
              auto load_arg = [&](const char* rname) -> llvm::Value* {
                if (reg_by_name.contains(rname)) {
                  return coerce_int(
                      builder.CreateLoad(llvm::Type::getIntNTy(ctx, reg_by_name[rname]->size * 8),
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
              const char* ret_r = arch_ == Arch::X86_64 ? "RAX" : "EAX";
              if (reg_by_name.contains(ret_r)) {
                builder.CreateStore(rv, reg_by_name[ret_r]->alloca);
              }
            }
            // SLEIGH's x86 `CALL` pushed the return address onto RSP/ESP before `CPUI_CALL`;
            // simulate the callee's `RET` popping the return address so RSP/ESP stays balanced!
            const char* sp_r = arch_ == Arch::X86_64 ? "RSP" : "ESP";
            if (reg_by_name.contains(sp_r)) {
              llvm::Value* sp_v = builder.CreateLoad(iptr_ty, reg_by_name[sp_r]->alloca);
              builder.CreateStore(
                  builder.CreateAdd(sp_v, llvm::ConstantInt::get(iptr_ty, ptr_bits / 8)),
                  reg_by_name[sp_r]->alloca);
            }
            break;
          }

          case ghidra::CPUI_CALLIND: {
            llvm::Value* target = coerce_int(read_varnode(op.inputs[0]), ptr_bits);
            auto load_arg = [&](const char* rname) -> llvm::Value* {
              if (reg_by_name.contains(rname)) {
                return coerce_int(
                    builder.CreateLoad(llvm::Type::getIntNTy(ctx, reg_by_name[rname]->size * 8),
                                       reg_by_name[rname]->alloca),
                    ptr_bits);
              }
              return llvm::ConstantInt::get(iptr_ty, 0);
            };
            llvm::Value* rv = builder.CreateCall(
                get_indirect_call_helper(),
                {target, load_arg(arch_ == Arch::X86_64 ? "RCX" : "ECX"),
                 load_arg(arch_ == Arch::X86_64 ? "RDX" : "EDX"),
                 load_arg(arch_ == Arch::X86_64 ? "R8" : "EAX"),
                 load_arg(arch_ == Arch::X86_64 ? "R9" : "EBX")});
            const char* ret_r = arch_ == Arch::X86_64 ? "RAX" : "EAX";
            if (reg_by_name.contains(ret_r)) {
              builder.CreateStore(rv, reg_by_name[ret_r]->alloca);
            }
            // Pop return address pushed by SLEIGH's `CALLIND` (+ any known 32-bit Win32 stdcall args)
            uint32_t pop_bytes = ptr_bits / 8;
            if (arch_ == Arch::X86 && !opts.iat_imports.empty()) {
              // Check if target came directly from an IAT memory varnode `[iat_va]` or a register
              // loaded from `[iat_va]` earlier in this basic block!
              if (op.inputs[0].space == VarnodeSpace::Ram) {
                if (auto it = opts.iat_imports.find(op.inputs[0].offset);
                    it != opts.iat_imports.end()) {
                  pop_bytes += it->second.stdcall_bytes;
                }
              } else {
                // Scan backwards in `pblock` for `LOAD const(iat_va)` flowing into `op.inputs[0]`
                PCodeVarnode cur_vn = op.inputs[0];
                for (int bi = static_cast<int>(i_idx); bi >= 0; --bi) {
                  bool resolved_vn = false;
                  const auto& prev_pi = pblock.insns[static_cast<size_t>(bi)];
                  int max_op = (static_cast<size_t>(bi) == i_idx)
                                   ? static_cast<int>(op_i) - 1
                                   : static_cast<int>(prev_pi.ops.size()) - 1;
                  for (int poj = max_op; poj >= 0; --poj) {
                    const auto& pop = prev_pi.ops[static_cast<size_t>(poj)];
                    if (!pop.output || pop.output->space != cur_vn.space ||
                        pop.output->offset != cur_vn.offset) {
                      continue;
                    }
                    if (pop.opcode == ghidra::CPUI_COPY && !pop.inputs.empty()) {
                      cur_vn = pop.inputs[0];
                      if (cur_vn.space == VarnodeSpace::Ram) {
                        if (auto it = opts.iat_imports.find(cur_vn.offset);
                            it != opts.iat_imports.end()) {
                          pop_bytes += it->second.stdcall_bytes;
                        }
                        resolved_vn = true;
                        break;
                      }
                    } else if (pop.opcode == ghidra::CPUI_LOAD && pop.inputs.size() >= 2 &&
                               pop.inputs[1].space == VarnodeSpace::Const) {
                      if (auto it = opts.iat_imports.find(pop.inputs[1].offset);
                          it != opts.iat_imports.end()) {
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
            const char* sp_r = arch_ == Arch::X86_64 ? "RSP" : "ESP";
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
            std::string uname = "karyo.intrinsic." + sleigh_.userop_name(u_idx);
            std::vector<llvm::Value*> args;
            std::vector<llvm::Type*> arg_tys;
            for (size_t k = 1; k < op.inputs.size(); ++k) {
              llvm::Value* v = read_varnode(op.inputs[k]);
              args.push_back(v);
              arg_tys.push_back(v->getType());
            }
            llvm::Type* rty =
                op.output.has_value() ? llvm::Type::getIntNTy(ctx, op.output->size * 8) : void_ty;
            auto* cty = llvm::FunctionType::get(rty, arg_tys, false);
            auto callee = mod.getOrInsertFunction(uname, cty);
            llvm::Value* call_res = builder.CreateCall(callee, args);
            if (op.output.has_value()) {
              write_varnode(*op.output, call_res);
            }
            break;
          }

          default: {
            // Unsupported/rare P-Code op (e.g. exotic x87 float): emit named intrinsic placeholder
            std::string uname =
                std::string("karyo.pcode.") + SleighEngine::opcode_name(op.opcode);
            std::vector<llvm::Value*> args;
            std::vector<llvm::Type*> arg_tys;
            for (const auto& inp : op.inputs) {
              llvm::Value* v = read_varnode(inp);
              args.push_back(v);
              arg_tys.push_back(v->getType());
            }
            llvm::Type* rty =
                op.output.has_value() ? llvm::Type::getIntNTy(ctx, op.output->size * 8) : void_ty;
            auto* cty = llvm::FunctionType::get(rty, arg_tys, false);
            auto callee = mod.getOrInsertFunction(uname, cty);
            llvm::Value* res = builder.CreateCall(callee, args);
            if (op.output.has_value()) {
              write_varnode(*op.output, res);
            }
            break;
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
    throw std::runtime_error("LLVM IR verification failed after lifting " + fname + ":\n" +
                             verify_err);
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
          callee, {ci->getArgOperand(1), ci->getArgOperand(2), ci->getArgOperand(3),
                   ci->getArgOperand(4)});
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

namespace {

llvm::Function* primary_defined_function(llvm::Module& mod, const std::string& preferred) {
  if (!preferred.empty()) {
    if (auto* f = mod.getFunction(preferred); f && !f->isDeclaration()) {
      return f;
    }
  }
  for (auto& f : mod) {
    if (!f.isDeclaration()) return &f;
  }
  return nullptr;
}

llvm::Instruction* lookup_instruction(llvm::Function* fn, uint32_t bb_index, uint32_t inst_index) {
  if (!fn) throw std::invalid_argument("Module has no defined function");
  uint32_t b_i = 0;
  for (auto& BB : *fn) {
    if (b_i == bb_index) {
      uint32_t i_i = 0;
      for (auto& I : BB) {
        if (i_i == inst_index) return &I;
        ++i_i;
      }
      throw std::out_of_range("inst_index out of range for basic block");
    }
    ++b_i;
  }
  throw std::out_of_range("bb_index out of range for function");
}

llvm::BasicBlock* find_block_by_name(llvm::Function* fn, const std::string& name) {
  if (!fn) return nullptr;
  for (auto& BB : *fn) {
    if (BB.getName() == name) return &BB;
  }
  return nullptr;
}

std::string type_to_string(const llvm::Type* ty) {
  if (!ty) return "";
  std::string s;
  llvm::raw_string_ostream os(s);
  ty->print(os);
  return s;
}

std::string value_display_name(const llvm::Value* v, llvm::ModuleSlotTracker& mst) {
  if (!v) return "";
  if (llvm::isa<llvm::BasicBlock>(v)) {
    if (v->hasName()) return v->getName().str();
    int slot = mst.getLocalSlot(v);
    return slot >= 0 ? std::to_string(slot) : "";
  }
  if (llvm::isa<llvm::GlobalValue>(v)) {
    if (v->hasName()) return "@" + v->getName().str();
    return "";
  }
  if (v->hasName()) return "%" + v->getName().str();
  if (!v->getType()->isVoidTy() && !llvm::isa<llvm::Constant>(v)) {
    int slot = mst.getLocalSlot(v);
    if (slot >= 0) return "%" + std::to_string(slot);
  }
  return "";
}

}  // namespace

std::vector<IRBasicBlockInfo> LiftedModule::inspect_blocks() const {
  std::vector<IRBasicBlockInfo> out;
  const llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  if (!fn) return out;

  llvm::ModuleSlotTracker mst(mod_.get());
  mst.incorporateFunction(*fn);

  const unsigned karyo_va_kind = ctx_->getMDKindID("karyo.va");

  // Map Instruction* -> (bb_index, inst_index) for operand def references
  std::unordered_map<const llvm::Instruction*, std::pair<uint32_t, uint32_t>> inst_pos;
  uint32_t b_idx = 0;
  for (const auto& BB : *fn) {
    uint32_t i_idx = 0;
    for (const auto& I : BB) {
      inst_pos[&I] = {b_idx, i_idx};
      ++i_idx;
    }
    ++b_idx;
  }

  b_idx = 0;
  for (const auto& BB : *fn) {
    IRBasicBlockInfo binfo;
    binfo.index = b_idx;
    binfo.name = value_display_name(&BB, mst);

    for (const llvm::BasicBlock* pred : llvm::predecessors(&BB)) {
      binfo.preds.push_back(value_display_name(pred, mst));
    }
    for (const llvm::BasicBlock* succ : llvm::successors(&BB)) {
      binfo.succs.push_back(value_display_name(succ, mst));
    }

    uint32_t i_idx = 0;
    for (const auto& I : BB) {
      IRInstructionInfo iinfo;
      iinfo.bb_index = b_idx;
      iinfo.inst_index = i_idx;
      iinfo.parent = binfo.name;
      iinfo.name = value_display_name(&I, mst);
      iinfo.opcode = I.getOpcodeName();
      iinfo.type = type_to_string(I.getType());
      if (I.getType()->isIntegerTy()) {
        iinfo.bitwidth = I.getType()->getIntegerBitWidth();
      }
      if (I.getType()->isPointerTy()) {
        iinfo.addrspace = I.getType()->getPointerAddressSpace();
      } else if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
        iinfo.addrspace = li->getPointerAddressSpace();
      } else if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
        iinfo.addrspace = si->getPointerAddressSpace();
      }
      if (const auto* md = I.getMetadata(karyo_va_kind)) {
        if (md->getNumOperands() >= 1) {
          if (const auto* cam = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(0))) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue())) {
              iinfo.va = ci->getZExtValue();
            }
          }
        }
      }
      if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
        if (const auto* callee = cb->getCalledFunction()) {
          iinfo.callee = callee->getName().str();
        }
      }
      iinfo.num_uses = I.getNumUses();
      {
        std::string txt;
        llvm::raw_string_ostream os(txt);
        I.print(os);
        size_t first = txt.find_first_not_of(" \t");
        iinfo.text = (first == std::string::npos) ? txt : txt.substr(first);
      }

      iinfo.operands.reserve(I.getNumOperands());
      for (const llvm::Use& u : I.operands()) {
        const llvm::Value* op = u.get();
        IRValueInfo vinfo;
        vinfo.name = value_display_name(op, mst);
        vinfo.type = type_to_string(op->getType());
        if (op->getType()->isIntegerTy()) {
          vinfo.bitwidth = op->getType()->getIntegerBitWidth();
        }
        if (op->getType()->isPointerTy()) {
          vinfo.addrspace = op->getType()->getPointerAddressSpace();
        }
        vinfo.is_const = llvm::isa<llvm::Constant>(op);
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(op)) {
          if (ci->getBitWidth() <= 64) {
            vinfo.const_int = ci->getZExtValue();
          }
        } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(op)) {
          if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
              if (ci->getBitWidth() <= 64) {
                vinfo.const_int = ci->getZExtValue();
              }
            }
          }
        }
        vinfo.is_arg = llvm::isa<llvm::Argument>(op);
        if (const auto* def_i = llvm::dyn_cast<llvm::Instruction>(op)) {
          vinfo.is_inst = true;
          if (auto it = inst_pos.find(def_i); it != inst_pos.end()) {
            vinfo.def_bb_index = it->second.first;
            vinfo.def_inst_index = it->second.second;
          }
        }
        iinfo.operands.push_back(std::move(vinfo));
      }

      if (!binfo.va.has_value() && iinfo.va.has_value()) {
        binfo.va = iinfo.va;
      }
      binfo.insts.push_back(std::move(iinfo));
      ++i_idx;
    }

    if (!binfo.va.has_value() && binfo.name.rfind("bb_", 0) == 0 && binfo.name.size() > 3) {
      try {
        size_t pos = 0;
        std::string hex = binfo.name.substr(3);
        VA parsed = std::stoull(hex, &pos, 16);
        if (pos == hex.size() && parsed >= 0x1000) {
          binfo.va = parsed;
        }
      } catch (...) {
      }
    }

    out.push_back(std::move(binfo));
    ++b_idx;
  }
  return out;
}

bool LiftedModule::fold_load_const(uint32_t bb_index, uint32_t inst_index, uint64_t value) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
  if (!li) {
    throw std::invalid_argument("fold_load_const requires a 'load' instruction");
  }
  if (!li->getType()->isIntegerTy()) {
    throw std::invalid_argument("fold_load_const requires an integer-typed load");
  }
  auto* c = llvm::ConstantInt::get(li->getType(), value, false);
  li->replaceAllUsesWith(c);
  li->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_load_const: " + err);
  }
  return true;
}

bool LiftedModule::fold_table_load(uint32_t bb_index, uint32_t inst_index, VA base_va, uint64_t lo,
                                   uint64_t hi, const OverlayMap& overlay, bool require_const) {
  if (lo >= hi || (hi - lo) > 65536) {
    throw std::invalid_argument("fold_table_load requires 0 <= lo < hi and (hi - lo) <= 65536");
  }
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  auto* li = llvm::dyn_cast<llvm::LoadInst>(I);
  if (!li || !li->getType()->isIntegerTy()) {
    throw std::invalid_argument("fold_table_load requires an integer-typed 'load' instruction");
  }
  if (li->getPointerAddressSpace() != 1) {
    throw std::invalid_argument("fold_table_load requires an addrspace(1) load");
  }
  unsigned bits = li->getType()->getIntegerBitWidth();
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64) {
    throw std::invalid_argument("fold_table_load supports 8, 16, 32, or 64-bit integer loads");
  }

  auto extract_const_ptr_va = [](llvm::Value* v) -> std::optional<VA> {
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0))) {
        return ci->getZExtValue();
      }
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
          return ci->getZExtValue();
        }
      }
    }
    return std::nullopt;
  };

  llvm::Value* ptr = li->getPointerOperand();
  llvm::Value* idx_val = nullptr;
  uint64_t elem_scale = 1;

  if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
    llvm::Value* addr = itp->getOperand(0);
    if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(addr);
        bo && bo->getOpcode() == llvm::Instruction::Add) {
      if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0));
          c0 && c0->getZExtValue() == base_va) {
        idx_val = bo->getOperand(1);
      } else if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1));
                 c1 && c1->getZExtValue() == base_va) {
        idx_val = bo->getOperand(0);
      }
    } else if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(addr);
               ci && ci->getZExtValue() == base_va) {
      idx_val = llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), 0);
    }
  } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr)) {
    if (auto pva = extract_const_ptr_va(gep->getPointerOperand());
        pva && *pva == base_va && gep->getNumIndices() == 1) {
      idx_val = gep->getOperand(1);
      llvm::Type* src_ty = gep->getSourceElementType();
      if (src_ty->isIntegerTy()) {
        elem_scale = src_ty->getIntegerBitWidth() / 8;
      }
    }
  }

  if (!idx_val) {
    throw std::invalid_argument(
        "fold_table_load: load pointer does not match indexed access to base_va");
  }

  size_t byte_len = static_cast<size_t>(hi - lo);
  if (require_const && !overlay.is_constant(base_va + lo, byte_len)) {
    throw std::invalid_argument("fold_table_load: table range is not constant in overlay");
  }
  auto raw = overlay.read(base_va + lo, byte_len);
  if (!raw || raw->size() < byte_len) {
    throw std::invalid_argument("fold_table_load: unmapped or truncated table range in overlay");
  }

  auto* arr_const =
      llvm::ConstantDataArray::get(*ctx_, llvm::ArrayRef<uint8_t>(raw->data(), raw->size()));
  std::ostringstream gname;
  gname << "karyo_tbl_" << std::hex << (base_va + lo);
  auto* gv = new llvm::GlobalVariable(
      *mod_, arr_const->getType(), /*isConstant=*/true, llvm::GlobalValue::PrivateLinkage,
      arr_const, gname.str(), nullptr, llvm::GlobalValue::NotThreadLocal, /*AddressSpace=*/0);
  gv->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);

  llvm::IRBuilder<> B(li);
  llvm::Value* idx64 = B.CreateZExtOrTrunc(idx_val, B.getInt64Ty());
  if (elem_scale > 1) {
    idx64 = B.CreateMul(idx64, B.getInt64(elem_scale));
  }
  if (lo != 0) {
    idx64 = B.CreateSub(idx64, B.getInt64(lo));
  }
  llvm::Value* gep = B.CreateInBoundsGEP(arr_const->getType(), gv, {B.getInt64(0), idx64});
  auto* new_load = B.CreateAlignedLoad(li->getType(), gep, llvm::Align(1));
  if (auto* md = li->getMetadata(ctx_->getMDKindID("karyo.va"))) {
    new_load->setMetadata(ctx_->getMDKindID("karyo.va"), md);
  }
  li->replaceAllUsesWith(new_load);
  li->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after fold_table_load: " + err);
  }
  return true;
}

bool LiftedModule::replace_uses_with_const(uint32_t bb_index, uint32_t inst_index, uint64_t value,
                                           bool erase_if_unused) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  if (!I->getType()->isIntegerTy()) {
    throw std::invalid_argument(
        "replace_uses_with_const requires an integer-typed instruction (preserves addrspace safety)");
  }
  auto* c = llvm::ConstantInt::get(I->getType(), value, false);
  I->replaceAllUsesWith(c);
  if (erase_if_unused && !I->isTerminator() && I->use_empty() &&
      (!I->mayHaveSideEffects() || llvm::isa<llvm::LoadInst>(I))) {
    I->eraseFromParent();
  }

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after replace_uses_with_const: " + err);
  }
  return true;
}

bool LiftedModule::erase_if_dead(uint32_t bb_index, uint32_t inst_index) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  if (I->isTerminator() || !I->use_empty()) {
    return false;
  }
  I->eraseFromParent();

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after erase_if_dead: " + err);
  }
  return true;
}

bool LiftedModule::replace_indirect_br(uint32_t bb_index, uint32_t inst_index,
                                       const std::vector<std::pair<uint64_t, std::string>>& cases,
                                       const std::string& default_block) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  llvm::BasicBlock* bb = I->getParent();

  llvm::Value* target_val = nullptr;
  bool is_indirect_br = false;
  if (auto* ibr = llvm::dyn_cast<llvm::IndirectBrInst>(I)) {
    is_indirect_br = true;
    llvm::IRBuilder<> B(ibr);
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, arch_ == Arch::X86_64 ? 64 : 32);
    target_val = B.CreatePtrToInt(ibr->getAddress(), iptr_ty);
  } else if (auto* ci = llvm::dyn_cast<llvm::CallInst>(I)) {
    if (!ci->getCalledFunction() || ci->getCalledFunction()->getName() != "karyo.jump_indirect" ||
        ci->arg_size() < 1) {
      throw std::invalid_argument(
          "replace_indirect_br requires an indirectbr or @karyo.jump_indirect call");
    }
    target_val = ci->getArgOperand(0);
    if (!target_val->getType()->isIntegerTy()) {
      throw std::invalid_argument("@karyo.jump_indirect target operand must be integer-typed");
    }
  } else {
    throw std::invalid_argument(
        "replace_indirect_br requires an indirectbr or @karyo.jump_indirect call");
  }

  auto* target_int_ty = llvm::cast<llvm::IntegerType>(target_val->getType());

  std::vector<std::pair<uint64_t, llvm::BasicBlock*>> resolved_cases;
  std::set<uint64_t> seen_vals;
  resolved_cases.reserve(cases.size());
  for (const auto& [val, bname] : cases) {
    if (!seen_vals.insert(val).second) {
      throw std::invalid_argument("Duplicate case value in replace_indirect_br");
    }
    llvm::BasicBlock* tbb = find_block_by_name(fn, bname);
    if (!tbb) {
      throw std::invalid_argument("Target basic block not found: " + bname);
    }
    if (tbb == &fn->getEntryBlock()) {
      throw std::invalid_argument("Cannot branch to function entry block: " + bname);
    }
    resolved_cases.emplace_back(val, tbb);
  }

  llvm::BasicBlock* def_bb = nullptr;
  if (!default_block.empty()) {
    def_bb = find_block_by_name(fn, default_block);
    if (!def_bb) {
      throw std::invalid_argument("Default basic block not found: " + default_block);
    }
    if (def_bb == &fn->getEntryBlock()) {
      throw std::invalid_argument("Cannot branch to function entry block: " + default_block);
    }
  } else {
    def_bb = llvm::BasicBlock::Create(*ctx_, "karyo_switch_default", fn);
    llvm::IRBuilder<> DB(def_bb);
    DB.CreateUnreachable();
  }

  // Count how many switch edges will target each destination block (LLVM requires one PHI
  // incoming entry per predecessor edge, including duplicate cases and default edge).
  std::unordered_map<llvm::BasicBlock*, uint32_t> target_edge_counts;
  target_edge_counts[def_bb] += 1;
  for (const auto& [_, tbb] : resolved_cases) {
    target_edge_counts[tbb] += 1;
  }

  // Compute dominators and preserve any existing PHI incoming values from `bb` before
  // removing the old terminator.
  llvm::DominatorTree DT(*fn);
  llvm::Instruction* orig_term = bb->getTerminator();
  std::unordered_map<llvm::PHINode*, llvm::Value*> saved_incoming;
  for (const auto& [tbb, _] : target_edge_counts) {
    for (auto& phi : tbb->phis()) {
      int idx = phi.getBasicBlockIndex(bb);
      if (idx >= 0) {
        saved_incoming[&phi] = phi.getIncomingValue(static_cast<unsigned>(idx));
      } else if (tbb == bb) {
        saved_incoming[&phi] = &phi;
      } else {
        llvm::Value* chosen = nullptr;
        for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
          llvm::Value* iv = phi.getIncomingValue(k);
          if (llvm::isa<llvm::UndefValue>(iv)) continue;
          if (llvm::isa<llvm::Constant>(iv) || llvm::isa<llvm::Argument>(iv) ||
              (orig_term && DT.dominates(iv, orig_term))) {
            chosen = iv;
            break;
          }
        }
        saved_incoming[&phi] = chosen ? chosen : llvm::UndefValue::get(phi.getType());
      }
    }
  }

  // Remove old predecessor entries from old successors before dropping old terminator
  if (orig_term) {
    std::set<llvm::BasicBlock*> old_succs;
    for (unsigned s = 0; s < orig_term->getNumSuccessors(); ++s) {
      old_succs.insert(orig_term->getSuccessor(s));
    }
    for (llvm::BasicBlock* os : old_succs) {
      os->removePredecessor(bb);
    }
  }

  if (is_indirect_br) {
    I->eraseFromParent();
  } else {
    // Erase all instructions after the @karyo.jump_indirect call (up to & including terminator)
    std::vector<llvm::Instruction*> to_erase;
    for (auto it = std::next(I->getIterator()); it != bb->end(); ++it) {
      to_erase.push_back(&*it);
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->dropAllReferences();
    }
    for (auto it = to_erase.rbegin(); it != to_erase.rend(); ++it) {
      (*it)->eraseFromParent();
    }
    I->eraseFromParent();
  }

  llvm::IRBuilder<> B(bb);
  auto* sw = B.CreateSwitch(target_val, def_bb, static_cast<unsigned>(resolved_cases.size()));
  for (const auto& [val, tbb] : resolved_cases) {
    sw->addCase(llvm::ConstantInt::get(target_int_ty, val, false), tbb);
  }

  // Repair PHINodes in every switch target block so each edge from `bb` has a valid entry
  for (const auto& [tbb, needed] : target_edge_counts) {
    for (auto& phi : tbb->phis()) {
      llvm::Value* v = saved_incoming.count(&phi) ? saved_incoming[&phi]
                                                  : llvm::UndefValue::get(phi.getType());
      // Count how many entries for `bb` remain (should be 0 after removePredecessor,
      // except if `tbb == bb` and `bb` wasn't an old successor).
      uint32_t have = 0;
      for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
        if (phi.getIncomingBlock(k) == bb) ++have;
      }
      while (have < needed) {
        phi.addIncoming(v, bb);
        ++have;
      }
    }
  }

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after replace_indirect_br: " + err);
  }
  return true;
}

bool LiftedModule::redirect_branch(uint32_t bb_index, uint32_t inst_index,
                                   const std::string& old_succ, const std::string& new_succ) {
  llvm::Function* fn = primary_defined_function(*mod_, func_name_);
  llvm::Instruction* I = lookup_instruction(fn, bb_index, inst_index);
  if (!I->isTerminator()) {
    throw std::invalid_argument("redirect_branch requires a terminator instruction");
  }
  llvm::BasicBlock* bb = I->getParent();
  llvm::BasicBlock* old_bb = find_block_by_name(fn, old_succ);
  llvm::BasicBlock* new_bb = find_block_by_name(fn, new_succ);
  if (!old_bb) throw std::invalid_argument("old_succ basic block not found: " + old_succ);
  if (!new_bb) throw std::invalid_argument("new_succ basic block not found: " + new_succ);
  if (new_bb == &fn->getEntryBlock()) {
    throw std::invalid_argument("Cannot redirect branch to function entry block: " + new_succ);
  }

  llvm::DominatorTree DT(*fn);
  uint32_t redirected_edges = 0;
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      I->setSuccessor(s, new_bb);
      ++redirected_edges;
    }
  }
  if (redirected_edges == 0) {
    throw std::invalid_argument("Terminator does not have successor: " + old_succ);
  }

  // Fix up PHINodes in new_bb for the newly redirected edge(s) from `bb`
  for (auto& phi : new_bb->phis()) {
    llvm::Value* chosen = nullptr;
    int existing = phi.getBasicBlockIndex(bb);
    if (existing >= 0) {
      chosen = phi.getIncomingValue(static_cast<unsigned>(existing));
    } else if (new_bb == bb) {
      chosen = &phi;
    } else {
      for (unsigned k = 0; k < phi.getNumIncomingValues(); ++k) {
        llvm::Value* iv = phi.getIncomingValue(k);
        if (llvm::isa<llvm::UndefValue>(iv)) continue;
        if (llvm::isa<llvm::Constant>(iv) || llvm::isa<llvm::Argument>(iv) ||
            DT.dominates(iv, I)) {
          chosen = iv;
          break;
        }
      }
      if (!chosen) chosen = llvm::UndefValue::get(phi.getType());
    }
    for (uint32_t e = 0; e < redirected_edges; ++e) {
      phi.addIncoming(chosen, bb);
    }
  }

  // If old_bb is no longer a successor of bb, update its PHIs
  bool still_succ = false;
  for (unsigned s = 0; s < I->getNumSuccessors(); ++s) {
    if (I->getSuccessor(s) == old_bb) {
      still_succ = true;
      break;
    }
  }
  if (!still_succ) {
    old_bb->removePredecessor(bb);
  }

  std::string err;
  if (!verify(&err)) {
    throw std::runtime_error("IR verification failed after redirect_branch: " + err);
  }
  return true;
}

}  // namespace karyo
