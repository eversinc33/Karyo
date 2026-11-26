#include <karyo/llvm_lifter.hpp>
#include <karyo/z3_engine.hpp>

#include "opcodes.hh"

#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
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
        auto* int_ty = llvm::dyn_cast<llvm::IntegerType>(li->getType());
        if (!int_ty) continue;
        unsigned bits = int_ty->getBitWidth();
        if (bits != 8 && bits != 16 && bits != 32 && bits != 64) continue;

        auto va = extract_const_target_va(li->getPointerOperand());
        if (!va) continue;
        auto val = overlay.read_const_uint(*va, bits / 8);
        if (!val) continue;

        li->replaceAllUsesWith(llvm::ConstantInt::get(int_ty, *val, false));
        to_erase.push_back(li);
        ++folded;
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

    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() != kTargetAS) continue;
          uint64_t access_sz = dl.getTypeStoreSize(li->getType());
          auto off = extract_stack_ptr_off(li->getPointerOperand());
          if (!off || *off < 0 || static_cast<uint64_t>(*off) + access_sz > stack_size) continue;

          llvm::IRBuilder<> B(li);
          llvm::Value* gep = B.CreateInBoundsGEP(
              i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
          auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), li->isVolatile());
          li->replaceAllUsesWith(new_li);
          to_erase.push_back(li);
          ++promoted;
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS) continue;
          uint64_t access_sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          auto off = extract_stack_ptr_off(si->getPointerOperand());
          if (!off || *off < 0 || static_cast<uint64_t>(*off) + access_sz > stack_size) continue;

          llvm::IRBuilder<> B(si);
          llvm::Value* gep = B.CreateInBoundsGEP(
              i8_ty, stack_alloca, llvm::ConstantInt::get(llvm::Type::getInt64Ty(*ctx_), *off));
          B.CreateAlignedStore(si->getValueOperand(), gep, si->getAlign(), si->isVolatile());
          to_erase.push_back(si);
          ++promoted;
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

uint32_t LiftedModule::unflatten_cff() {
  uint32_t total_bypassed = 0;

  // Normalize CFG & SSA first so cascading icmp dispatchers coalesce into SwitchInst where possible
  run_passes("mem2reg,instcombine,simplifycfg");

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

  // Evaluates a pure comparison/switch dispatcher subgraph starting at `disp_bb`
  // when `state_phi` has concrete value `state_val`.
  auto eval_dispatch = [&](llvm::BasicBlock* disp_bb, llvm::PHINode* state_phi,
                           const llvm::APInt& state_val) -> llvm::BasicBlock* {
    std::unordered_map<llvm::Value*, llvm::APInt> env;
    env[state_phi] = state_val;

    auto get_val = [&](llvm::Value* v) -> std::optional<llvm::APInt> {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) return ci->getValue();
      if (auto it = env.find(v); it != env.end()) return it->second;
      return std::nullopt;
    };

    llvm::BasicBlock* cur = disp_bb;
    for (int step = 0; step < 64 && cur != nullptr; ++step) {
      // For sub-dispatcher blocks after disp_bb, verify block has no side effects or stores/calls
      if (cur != disp_bb) {
        bool pure_dispatch = true;
        for (auto& I : *cur) {
          if (llvm::isa<llvm::PHINode>(&I) || llvm::isa<llvm::StoreInst>(&I) ||
              llvm::isa<llvm::LoadInst>(&I) || llvm::isa<llvm::CallBase>(&I) ||
              llvm::isa<llvm::ReturnInst>(&I)) {
            pure_dispatch = false;
            break;
          }
        }
        if (!pure_dispatch) {
          return cur;  // Reached real case target block!
        }
      }

      // Evaluate scalar instructions inside cur using env
      for (auto& I : *cur) {
        if (llvm::isa<llvm::PHINode>(&I) || I.isTerminator()) continue;
        if (auto* ic = llvm::dyn_cast<llvm::ICmpInst>(&I)) {
          auto lhs = get_val(ic->getOperand(0));
          auto rhs = get_val(ic->getOperand(1));
          if (lhs && rhs) {
            bool r = llvm::ICmpInst::compare(*lhs, *rhs, ic->getPredicate());
            env[&I] = llvm::APInt(1, r ? 1 : 0);
          }
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&I)) {
          auto lhs = get_val(bo->getOperand(0));
          auto rhs = get_val(bo->getOperand(1));
          if (lhs && rhs) {
            if (auto r = eval_binop(bo->getOpcode(), *lhs, *rhs)) env[&I] = *r;
          }
        } else if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(&I)) {
          if (auto v = get_val(ze->getOperand(0))) {
            env[&I] = v->zext(ze->getDestTy()->getIntegerBitWidth());
          }
        } else if (auto* se = llvm::dyn_cast<llvm::SExtInst>(&I)) {
          if (auto v = get_val(se->getOperand(0))) {
            env[&I] = v->sext(se->getDestTy()->getIntegerBitWidth());
          }
        } else if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(&I)) {
          if (auto v = get_val(tr->getOperand(0))) {
            env[&I] = v->trunc(tr->getDestTy()->getIntegerBitWidth());
          }
        } else if (cur == disp_bb) {
          // Non-dispatcher computation inside disp_bb itself -> not a pure CFF dispatcher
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
        cur = next;
      } else if (auto* br = llvm::dyn_cast<llvm::BranchInst>(term)) {
        if (br->isUnconditional()) {
          if (cur == disp_bb) return nullptr;
          return cur;
        }
        auto cond = get_val(br->getCondition());
        if (!cond) return cur == disp_bb ? nullptr : cur;
        llvm::BasicBlock* next = cond->isOne() ? br->getSuccessor(0) : br->getSuccessor(1);
        if (next == disp_bb) return nullptr;
        cur = next;
      } else {
        return cur == disp_bb ? nullptr : cur;
      }
    }
    return nullptr;
  };

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    bool fn_changed = true;
    while (fn_changed) {
      fn_changed = false;

      llvm::BasicBlock* found_disp = nullptr;
      llvm::PHINode* found_phi = nullptr;

      for (auto& BB : F) {
        llvm::Instruction* term = BB.getTerminator();
        if (!llvm::isa<llvm::SwitchInst>(term) &&
            !(llvm::isa<llvm::BranchInst>(term) && llvm::cast<llvm::BranchInst>(term)->isConditional())) {
          continue;
        }
        for (auto& phi : BB.phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
          // Check if at least one incoming state resolves through BB's dispatch tree
          bool resolves_any = false;
          for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
            llvm::Value* inc = phi.getIncomingValue(i);
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
              if (auto* dst = eval_dispatch(&BB, &phi, ci->getValue()); dst && dst != &BB) {
                resolves_any = true;
                break;
              }
            } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inc)) {
              auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
              auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
              if (ct && cf && eval_dispatch(&BB, &phi, ct->getValue()) &&
                  eval_dispatch(&BB, &phi, cf->getValue())) {
                resolves_any = true;
                break;
              }
            }
          }
          if (resolves_any) {
            found_disp = &BB;
            found_phi = &phi;
            break;
          }
        }
        if (found_disp) break;
      }

      if (!found_disp || !found_phi) break;

      // Demote all PHINodes in F OTHER than `found_phi` to stack allocas before rewiring edges.
      // This guarantees 100% valid SSA dominance across arbitrary CFF bypasses & loops.
      std::vector<llvm::PHINode*> phis_to_demote;
      for (auto& BB : F) {
        for (auto& phi : BB.phis()) {
          if (&phi != found_phi) {
            phis_to_demote.push_back(&phi);
          }
        }
      }
      for (auto* p : phis_to_demote) {
        llvm::DemotePHIToStack(p);
      }

      // Collect predecessors that unconditionally jump to found_disp and have resolvable state
      struct RedirectPlan {
        llvm::BasicBlock* pred;
        llvm::Value* cond;  // nullptr for unconditional
        llvm::BasicBlock* true_dst;
        llvm::BasicBlock* false_dst;
      };
      std::vector<RedirectPlan> plans;

      for (unsigned i = 0; i < found_phi->getNumIncomingValues(); ++i) {
        llvm::BasicBlock* pred = found_phi->getIncomingBlock(i);
        auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
        if (!br || !br->isUnconditional() || br->getSuccessor(0) != found_disp) continue;

        llvm::Value* inc = found_phi->getIncomingValue(i);
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
          llvm::BasicBlock* dst = eval_dispatch(found_disp, found_phi, ci->getValue());
          if (dst && dst != found_disp) {
            plans.push_back({pred, nullptr, dst, nullptr});
          }
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inc)) {
          auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
          auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
          if (ct && cf) {
            llvm::BasicBlock* dt = eval_dispatch(found_disp, found_phi, ct->getValue());
            llvm::BasicBlock* df = eval_dispatch(found_disp, found_phi, cf->getValue());
            if (dt && df && dt != found_disp && df != found_disp) {
              plans.push_back({pred, sel->getCondition(), dt, df});
            }
          }
        }
      }

      if (plans.empty()) break;

      for (const auto& p : plans) {
        found_phi->removeIncomingValue(p.pred, /*DeletePHIIfEmpty=*/false);
        p.pred->getTerminator()->eraseFromParent();
        llvm::IRBuilder<> B(p.pred);
        if (!p.cond || p.true_dst == p.false_dst) {
          B.CreateBr(p.true_dst);
        } else {
          B.CreateCondBr(p.cond, p.true_dst, p.false_dst);
        }
        ++total_bypassed;
        fn_changed = true;
      }

      // If no predecessors remain for found_disp, clean up found_phi before mem2reg/simplifycfg
      if (found_phi->getNumIncomingValues() == 0) {
        found_phi->replaceAllUsesWith(llvm::PoisonValue::get(found_phi->getType()));
        found_phi->eraseFromParent();
      }

      // Restore clean SSA and prune dead dispatcher blocks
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

uint32_t LiftedModule::fold_opaque_predicates(const OverlayMap* overlay, uint32_t timeout_ms) {
  return Z3Engine::fold_opaque_predicates(*this, overlay, timeout_ms);
}

uint32_t LiftedModule::resolve_indirect_branches(const OverlayMap* overlay, uint32_t max_targets,
                                                 uint32_t timeout_ms) {
  return Z3Engine::resolve_in_module_indirect_branches(*this, overlay, max_targets, timeout_ms);
}

uint32_t LiftedModule::promote_vm_context(VA ctx_base_va, uint32_t ctx_size) {
  if (ctx_size == 0) return 0;
  uint32_t promoted = 0;
  const llvm::DataLayout& dl = mod_->getDataLayout();
  auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    llvm::AllocaInst* ctx_alloca = nullptr;
    for (auto& I : F.getEntryBlock()) {
      if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
        if (ai->getName() == "karyo_vm_ctx") {
          ctx_alloca = ai;
          break;
        }
      }
    }
    if (!ctx_alloca) {
      llvm::IRBuilder<> eb(&F.getEntryBlock(), F.getEntryBlock().begin());
      auto* arr_ty = llvm::ArrayType::get(i8_ty, ctx_size);
      ctx_alloca = eb.CreateAlloca(arr_ty, nullptr, "karyo_vm_ctx");
      ctx_alloca->setAlignment(llvm::Align(16));
      eb.CreateMemSet(ctx_alloca, llvm::ConstantInt::get(i8_ty, 0), ctx_size, llvm::Align(16));
    }

    // Attempts to express `int_addr` as `ctx_base_va + offset_val` (where offset_val is in [0, ctx_size))
    auto match_ctx_offset = [&](llvm::Value* ptr_op, uint64_t access_sz,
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

      // Case 1: Constant address inside [ctx_base_va, ctx_base_va + ctx_size)
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(int_v)) {
        uint64_t va = static_cast<uint64_t>(static_cast<int64_t>(ci->getZExtValue()) + extra_const);
        if (va >= ctx_base_va && (va - ctx_base_va) + access_sz <= ctx_size) {
          return llvm::ConstantInt::get(i64_ty, va - ctx_base_va);
        }
        return nullptr;
      }

      // Case 2: Affine `base_const + dyn_idx` or `or disjoint(dyn_idx, base_const)`
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(int_v)) {
        if (bo->getOpcode() == llvm::Instruction::Add ||
            bo->getOpcode() == llvm::Instruction::Or) {
          for (unsigned side = 0; side < 2; ++side) {
            if (auto* c_base = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(side))) {
              uint64_t bva =
                  static_cast<uint64_t>(static_cast<int64_t>(c_base->getZExtValue()) + extra_const);
              if (bva >= ctx_base_va && bva < ctx_base_va + ctx_size) {
                llvm::Value* dyn_part = bo->getOperand(1 - side);
                if (dyn_part->getType() != i64_ty) {
                  dyn_part = B.CreateZExtOrTrunc(dyn_part, i64_ty);
                }
                uint64_t base_rel = bva - ctx_base_va;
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
          if (llvm::Value* rel_off = match_ctx_offset(li->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, ctx_alloca, rel_off);
            auto* new_li = B.CreateAlignedLoad(li->getType(), gep, li->getAlign(), li->isVolatile());
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
            ++promoted;
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() != kTargetAS) continue;
          uint64_t sz = dl.getTypeStoreSize(si->getValueOperand()->getType());
          llvm::IRBuilder<> B(si);
          if (llvm::Value* rel_off = match_ctx_offset(si->getPointerOperand(), sz, B)) {
            llvm::Value* gep = B.CreateInBoundsGEP(i8_ty, ctx_alloca, rel_off);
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

uint32_t LiftedModule::devirtualize_vm(const OverlayMap& overlay, uint32_t max_vstates) {
  uint32_t specialized_count = 0;

  // Normalize registers, stack, and constant loads first
  run_passes("mem2reg,partial_reg_cleanup,instcombine,stack_promote,sroa,instcombine,overlay_fold,simplifycfg",
             &overlay);

  auto feeds_target_load = [](llvm::PHINode* phi) -> bool {
    std::queue<llvm::Value*> q;
    std::unordered_set<llvm::Value*> seen;
    q.push(phi);
    seen.insert(phi);
    int steps = 0;
    while (!q.empty() && steps++ < 64) {
      llvm::Value* cur = q.front();
      q.pop();
      for (llvm::User* u : cur->users()) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(u)) {
          if (li->getPointerAddressSpace() == kTargetAS && li->getPointerOperand() == cur) {
            return true;
          }
        }
        if (llvm::isa<llvm::BinaryOperator>(u) || llvm::isa<llvm::CastInst>(u) ||
            llvm::isa<llvm::GetElementPtrInst>(u)) {
          auto* v = llvm::cast<llvm::Value>(u);
          if (seen.insert(v).second) q.push(v);
        }
      }
    }
    return false;
  };

  for (auto& F : *mod_) {
    if (F.isDeclaration()) continue;

    for (uint32_t wave = 0; wave < max_vstates; ++wave) {
      // Locate VM dispatcher block `disp_bb` and `vip_phi`
      llvm::BasicBlock* disp_bb = nullptr;
      llvm::PHINode* vip_phi = nullptr;
      std::unordered_set<llvm::BasicBlock*> body_blocks_set;
      std::vector<llvm::BasicBlock*> body_blocks;

      for (auto& BB : F) {
        if (BB.getName().starts_with("vstate_")) continue;
        for (auto& phi : BB.phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() < 2) continue;
          if (!feeds_target_load(&phi)) continue;

          // Compute interpreter loop body + halt exits reachable from BB
          std::vector<llvm::BasicBlock*> cand_vec;
          std::unordered_set<llvm::BasicBlock*> cand_set;
          std::queue<llvm::BasicBlock*> bfs;
          bfs.push(&BB);
          cand_set.insert(&BB);
          while (!bfs.empty()) {
            llvm::BasicBlock* cur = bfs.front();
            bfs.pop();
            cand_vec.push_back(cur);
            for (llvm::BasicBlock* succ : llvm::successors(cur)) {
              if (succ->getName().starts_with("vstate_")) continue;
              if (cand_set.insert(succ).second) bfs.push(succ);
            }
          }

          // Check if there is at least one external predecessor with a Constant (or Select of Constants)
          // pointing into `overlay`'s Constant bytecode memory!
          bool has_external_const_vip = false;
          for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
            llvm::BasicBlock* pred = phi.getIncomingBlock(i);
            if (cand_set.contains(pred)) continue;
            auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
            if (!br || !br->isUnconditional() || br->getSuccessor(0) != &BB) continue;

            llvm::Value* inc = phi.getIncomingValue(i);
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
              if (overlay.is_constant(ci->getZExtValue(), 1)) {
                has_external_const_vip = true;
                break;
              }
            } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inc)) {
              auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
              auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
              if (ct && cf && overlay.is_constant(ct->getZExtValue(), 1) &&
                  overlay.is_constant(cf->getZExtValue(), 1)) {
                has_external_const_vip = true;
                break;
              }
            }
          }

          if (has_external_const_vip) {
            disp_bb = &BB;
            vip_phi = &phi;
            body_blocks = std::move(cand_vec);
            body_blocks_set = std::move(cand_set);
            break;
          }
        }
        if (disp_bb) break;
      }

      if (!disp_bb || !vip_phi) break;

      // Demote all PHINodes in F OTHER than `vip_phi` to entry-block allocas before cloning,
      // and demote any instruction inside `body_blocks` that has a user outside `body_blocks`.
      std::vector<llvm::PHINode*> to_demote;
      for (auto& BB : F) {
        for (auto& phi : BB.phis()) {
          if (&phi != vip_phi) to_demote.push_back(&phi);
        }
      }
      for (auto* p : to_demote) {
        llvm::DemotePHIToStack(p);
      }

      std::vector<llvm::Instruction*> escaping_defs;
      for (llvm::BasicBlock* b : body_blocks) {
        for (auto& I : *b) {
          if (&I == vip_phi || llvm::isa<llvm::AllocaInst>(&I) || I.isTerminator()) continue;
          for (llvm::User* u : I.users()) {
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u)) {
              if (!body_blocks_set.contains(ui->getParent())) {
                escaping_defs.push_back(&I);
                break;
              }
            }
          }
        }
      }
      for (auto* esc : escaping_defs) {
        llvm::DemoteRegToStack(*esc, false);
      }

      std::unordered_map<uint64_t, llvm::BasicBlock*> wave_vstate_cache;

      auto get_or_clone_vstate = [&](uint64_t vip_val) -> llvm::BasicBlock* {
        if (auto it = wave_vstate_cache.find(vip_val); it != wave_vstate_cache.end()) {
          return it->second;
        }

        llvm::ValueToValueMapTy vmap;
        std::vector<std::pair<llvm::BasicBlock*, llvm::BasicBlock*>> pairs;
        llvm::BasicBlock* entry_clone = nullptr;

        for (llvm::BasicBlock* orig_bb : body_blocks) {
          std::ostringstream sfx;
          sfx << ".vip_" << std::hex << vip_val << "_w" << std::dec << wave;
          llvm::BasicBlock* cbb = llvm::CloneBasicBlock(orig_bb, vmap, sfx.str(), &F);
          if (orig_bb == disp_bb) {
            // Erase cloned PHINodes from `cbb` and map `vip_phi` -> ConstantInt(vip_val)
            // AFTER CloneBasicBlock (which otherwise overwrites `vmap[vip_phi]` with the clone!).
            for (auto it = cbb->begin(); it != cbb->end();) {
              if (llvm::isa<llvm::PHINode>(&*it)) {
                it = it->eraseFromParent();
              } else {
                break;
              }
            }
            vmap[vip_phi] = llvm::ConstantInt::get(vip_phi->getType(), vip_val);
            std::ostringstream vnm;
            vnm << "vstate_" << std::hex << vip_val << "_w" << std::dec << wave;
            cbb->setName(vnm.str());
            entry_clone = cbb;
            // Intentionally do NOT map `disp_bb` in `vmap` so handler back-edges jump to `disp_bb`!
          } else {
            vmap[orig_bb] = cbb;
          }
          pairs.emplace_back(orig_bb, cbb);
        }

        for (auto& [orig_bb, cbb] : pairs) {
          for (auto& inst : *cbb) {
            llvm::RemapInstruction(
                &inst, vmap, llvm::RF_NoModuleLevelChanges | llvm::RF_IgnoreMissingLocals);
          }
          for (llvm::BasicBlock* succ : llvm::successors(cbb)) {
            if (succ == disp_bb) {
              int idx = vip_phi->getBasicBlockIndex(orig_bb);
              if (idx >= 0) {
                llvm::Value* orig_inc = vip_phi->getIncomingValue(idx);
                llvm::Value* mapped_inc = llvm::MapValue(
                    orig_inc, vmap, llvm::RF_NoModuleLevelChanges | llvm::RF_IgnoreMissingLocals);
                vip_phi->addIncoming(mapped_inc ? mapped_inc : orig_inc, cbb);
              }
            }
          }
        }

        wave_vstate_cache[vip_val] = entry_clone;
        ++specialized_count;
        return entry_clone;
      };

      struct ExtRedirect {
        llvm::BasicBlock* pred;
        llvm::Value* cond;
        uint64_t vip_t;
        uint64_t vip_f;
      };
      std::vector<ExtRedirect> redirects;

      for (unsigned i = 0; i < vip_phi->getNumIncomingValues(); ++i) {
        llvm::BasicBlock* pred = vip_phi->getIncomingBlock(i);
        if (body_blocks_set.contains(pred)) continue;
        auto* br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
        if (!br || !br->isUnconditional() || br->getSuccessor(0) != disp_bb) continue;

        llvm::Value* inc = vip_phi->getIncomingValue(i);
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inc)) {
          uint64_t v = ci->getZExtValue();
          if (overlay.is_constant(v, 1)) {
            redirects.push_back({pred, nullptr, v, 0});
          }
        } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(inc)) {
          auto* ct = llvm::dyn_cast<llvm::ConstantInt>(sel->getTrueValue());
          auto* cf = llvm::dyn_cast<llvm::ConstantInt>(sel->getFalseValue());
          if (ct && cf && overlay.is_constant(ct->getZExtValue(), 1) &&
              overlay.is_constant(cf->getZExtValue(), 1)) {
            redirects.push_back({pred, sel->getCondition(), ct->getZExtValue(), cf->getZExtValue()});
          }
        }
      }

      if (redirects.empty()) break;

      for (const auto& r : redirects) {
        llvm::BasicBlock* dst_t = get_or_clone_vstate(r.vip_t);
        llvm::BasicBlock* dst_f = r.cond ? get_or_clone_vstate(r.vip_f) : nullptr;

        vip_phi->removeIncomingValue(r.pred, /*DeletePHIIfEmpty=*/false);
        r.pred->getTerminator()->eraseFromParent();
        llvm::IRBuilder<> B(r.pred);
        if (!r.cond || dst_t == dst_f) {
          B.CreateBr(dst_t);
        } else {
          B.CreateCondBr(r.cond, dst_t, dst_f);
        }
      }

      if (vip_phi->getNumIncomingValues() == 0) {
        vip_phi->replaceAllUsesWith(llvm::PoisonValue::get(vip_phi->getType()));
        vip_phi->eraseFromParent();
      }

      // Fold bytecode loads and collapse specialized vstates down to direct VIP transitions
      run_passes("mem2reg,instcombine,overlay_fold,sccp,instcombine,simplifycfg", &overlay);
    }
  }

  // Final cleanup: promote stack/context, simplify MBA & opaque predicates, optimize with O2
  run_passes("mem2reg,partial_reg_cleanup,instcombine,stack_promote,sroa,instcombine,overlay_fold,"
             "mba_simplify,instcombine,z3_opaque_pred,simplifycfg,adce,default<O2>",
             &overlay);

  return specialized_count;
}

IRMetrics LiftedModule::run_passes(const std::string& pipeline, const OverlayMap* overlay) {
  if (pipeline.empty()) return metrics();

  // Split pipeline into segments separated by ';' or handle overlay_fold interleaved with LLVM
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
    } else if (tok == "cff_unflatten") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      unflatten_cff();
    } else if (tok == "mba_simplify") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      simplify_mba();
    } else if (tok == "z3_opaque_pred") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      fold_opaque_predicates(overlay);
    } else if (tok == "z3_indirect_br") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      resolve_indirect_branches(overlay);
    } else if (tok == "vm_devirt") {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      if (overlay) {
        devirtualize_vm(*overlay);
      }
    } else if (tok.starts_with("default<")) {
      run_llvm_segment(pending_llvm);
      pending_llvm.clear();
      run_llvm_segment({tok});
    } else {
      pending_llvm.push_back(tok);
    }
  }
  run_llvm_segment(pending_llvm);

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
    for (const char* x : {"XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5", "XMM6", "XMM7"}) {
      add_canonical(x);
    }
  } else {
    for (const char* r : {"EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP", "EIP"}) {
      add_canonical(r);
    }
    for (const char* x : {"XMM0", "XMM1", "XMM2", "XMM3"}) {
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

      // Pre-scan for intra-instruction relative P-Code branch targets (CMOVcc, REP, etc.)
      std::map<size_t, llvm::BasicBlock*> intra_bbs;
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
      llvm::BasicBlock* next_insn_bb = nullptr;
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
      if (!bb.successors.empty() && va_to_bb.contains(bb.successors[0])) {
        builder.CreateBr(va_to_bb[bb.successors[0]]);
      } else {
        builder.CreateBr(exit_bb);
      }
    }
  }

  std::string verify_err;
  if (!lm->verify(&verify_err)) {
    throw std::runtime_error("LLVM IR verification failed after lifting " + fname + ":\n" +
                             verify_err);
  }

  // Apply post-lifting cleanup passes as requested
  if (opts.promote_registers && !opts.opt_pipeline.empty()) {
    std::string pipe = "mem2reg,partial_reg_cleanup,instcombine,stack_promote,sroa,instcombine";
    if (opts.fold_overlay_constants) {
      pipe += ",overlay_fold";
    }
    pipe += "," + opts.opt_pipeline;
    lm->run_passes(pipe, &mem);
  } else if (opts.fold_overlay_constants) {
    lm->fold_overlay_constants(mem);
  }

  return lm;
}

}  // namespace karyo
