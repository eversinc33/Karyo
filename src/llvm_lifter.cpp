#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include "opcodes.hh"

#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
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
#include <llvm/IR/Verifier.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <mutex>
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

void LiftedModule::set_image_bounds(VA image_base, VA image_end) {
  image_base_ = image_base;
  image_end_ = image_end;
  if (!mod_ || image_end_ <= image_base_) return;
  if (auto* old = mod_->getNamedMetadata(intrinsics::kMdImageBounds)) {
    mod_->eraseNamedMetadata(old);
  }
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdImageBounds);
  nmd->addOperand(
      llvm::MDNode::get(*ctx_, {llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, image_base_)),
                                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, image_end_))}));
}

namespace {
void restore_image_bounds_from_metadata(const llvm::Module& mod, VA& image_base, VA& image_end) {
  auto* nmd = mod.getNamedMetadata(intrinsics::kMdImageBounds);
  if (!nmd || nmd->getNumOperands() == 0) return;
  auto* node = nmd->getOperand(0);
  if (!node || node->getNumOperands() < 2) return;
  auto* c0 = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node->getOperand(0));
  auto* c1 = llvm::mdconst::dyn_extract_or_null<llvm::ConstantInt>(node->getOperand(1));
  if (c0 && c1 && c1->getZExtValue() > c0->getZExtValue()) {
    image_base = c0->getZExtValue();
    image_end = c1->getZExtValue();
  }
}
}  // namespace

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
  restore_image_bounds_from_metadata(*lm->mod_, lm->image_base_, lm->image_end_);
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
  restore_image_bounds_from_metadata(*lm->mod_, lm->image_base_, lm->image_end_);
  for (const auto& F : *lm->mod_) {
    if (!F.isDeclaration()) {
      lm->func_name_ = F.getName().str();
      break;
    }
  }
  return lm;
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
              if (callee->getName() == intrinsics::kJumpIndirect) {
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
                                         std::vector<bool> covered, uint64_t covered_count,
                                         llvm::SmallPtrSetImpl<const llvm::Instruction*>& visited, unsigned depth) {
  if (depth > 64 || !visited.insert(ie).second) return false;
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
    if (!insert_element_chain_overwrites_all(next_ie, num_lanes, covered, covered_count, visited, depth + 1)) {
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
                                       std::vector<bool> covered, uint64_t covered_count,
                                       llvm::SmallPtrSetImpl<const llvm::Instruction*>& visited, unsigned depth) {
  if (depth > 64 || !visited.insert(iv).second) return false;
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
    if (!insert_value_chain_overwrites_all(next_iv, agg_ty, total_leaves, covered, covered_count, visited, depth + 1)) {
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
                  llvm::SmallPtrSet<const llvm::Instruction*, 16> visited;
                  if (n > 0 && n <= kMaxAggregateLeaves &&
                      insert_element_chain_overwrites_all(ie, n, std::vector<bool>(n, false), 0, visited, 0)) {
                    continue;
                  }
                }
              }
              report_error(F, I, op_idx, "insertelement does not completely overwrite poison vector");
              return false;
            }
            if (const auto* iv = llvm::dyn_cast<llvm::InsertValueInst>(&I)) {
              if (op_idx == 0) {
                llvm::SmallPtrSet<const llvm::Instruction*, 16> visited;
                if (auto total = aggregate_leaf_count(iv->getType(), kMaxAggregateLeaves);
                    total && *total > 0 &&
                    insert_value_chain_overwrites_all(iv, iv->getType(), *total, std::vector<bool>(*total, false), 0,
                                                      visited, 0)) {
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
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdExternSyms)) {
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
  // Refuse to compile incomplete IR containing live intrinsics forbidden in COFF codegen.
  for (const llvm::Function& F : *mod_) {
    llvm::StringRef fname = F.getName();
    if (!intrinsics::is_forbidden_in_coff(fname)) continue;
    size_t live_calls = 0;
    for (const llvm::User* U : F.users()) {
      if (llvm::isa<llvm::CallBase>(U)) {
        ++live_calls;
      }
    }
    if (live_calls > 0) {
      throw std::runtime_error("LiftedModule::emit_coff_object: refusing to compile incomplete IR containing " +
                               std::to_string(live_calls) + " live `@" + fname.str() + "` call(s)");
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

  // Localize any surviving synthetic concolic stack addresses recorded in `!karyo.local_frame`
  // before lowering target `addrspace(1)` accesses to native COFF codegen.
  passes::localize_stack_frame(*cloned, arch_);

  // Drop surviving memory-barrier intrinsics on the codegen clone
  // so COFF output never emits external calls to a runtime stub.
  llvm::SmallVector<llvm::Function*, 4> strip_fns;
  for (llvm::Function& F : *cloned) {
    if (intrinsics::coff_policy(intrinsics::classify(F.getName())) == intrinsics::CoffPolicy::StripAtCodegen) {
      strip_fns.push_back(&F);
    }
  }
  for (llvm::Function* strip_fn : strip_fns) {
    llvm::SmallVector<llvm::Instruction*, 16> to_erase;
    for (llvm::User* U : strip_fn->users()) {
      if (auto* cb = llvm::dyn_cast<llvm::CallBase>(U)) {
        if (cb->getType()->isVoidTy()) {
          to_erase.push_back(cb);
        }
      }
    }
    for (llvm::Instruction* inst : to_erase) {
      inst->eraseFromParent();
    }
    if (strip_fn->use_empty()) {
      strip_fn->eraseFromParent();
    }
  }

  // Lower division/remainder fault intrinsics into native trap blocks before addrspace legalization.
  intrinsics::lower_div_faults_to_traps(*cloned);

  // Lower addrspace(1) loads/stores/inttoptr to addrspace(0) for native X86 COFF codegen.
  // Constant image-neighborhood VAs are lowered to external DSO-local `__karyo_va_<hex>` globals
  // so LLVM emits real COFF relocations (RIP-relative REL32 on x64, DIR32 + HIGHLOW on x86).
  llvm::LLVMContext& c = cloned->getContext();
  auto* ptr0 = llvm::PointerType::get(c, 0);
  auto* i8_ty = llvm::Type::getInt8Ty(c);
  auto try_symbolic_va_ptr = [&](llvm::Value* p) -> llvm::Value* {
    if (image_end_ <= image_base_ && entry_va_ == 0) return nullptr;
    llvm::Value* int_op = nullptr;
    if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
      int_op = itp->getOperand(0);
    } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(p); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
      int_op = ce->getOperand(0);
    }
    auto* ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(int_op);
    if (!ci || ci->getBitWidth() > 64) return nullptr;
    VA va = ci->getZExtValue();
    if (image_end_ > image_base_) {
      if (va < image_base_ || va >= image_end_) return nullptr;
    } else {
      constexpr uint64_t kFallbackRadius = 1ULL << 28;
      const uint64_t diff = (va >= entry_va_) ? (va - entry_va_) : (entry_va_ - va);
      if (va < 0x10000ULL || diff >= kFallbackRadius) return nullptr;
    }
    std::ostringstream ss;
    ss << intrinsics::kSymVaPrefix.data() << std::hex << va;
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
            const intrinsics::Kind ikind = intrinsics::classify(cf->getName());
            if (intrinsics::coff_policy(ikind) == intrinsics::CoffPolicy::LowerToInlineAsm) {
              if (ikind == intrinsics::Kind::X86Cpuid) {
                llvm::IRBuilder<> B(ci);
                auto* ia = llvm::InlineAsm::get(cf->getFunctionType(), "cpuid",
                                                "={ax},={bx},={cx},={dx},{ax},{cx},~{dirflag},~{fpsr},~{flags}",
                                                /*hasSideEffects=*/false);
                llvm::Value* res = B.CreateCall(ia, {ci->getArgOperand(0), ci->getArgOperand(1)});
                ci->replaceAllUsesWith(res);
                to_erase.push_back(ci);
              } else if (ikind == intrinsics::Kind::X86Rdtsc) {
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
              } else if (ikind == intrinsics::Kind::X86Rdtscp) {
                llvm::IRBuilder<> B(ci);
                auto* ia = llvm::InlineAsm::get(cf->getFunctionType(), "rdtscp",
                                                "={ax},={dx},={cx},~{dirflag},~{fpsr},~{flags}",
                                                /*hasSideEffects=*/true);
                llvm::Value* res = B.CreateCall(ia, {});
                ci->replaceAllUsesWith(res);
                to_erase.push_back(ci);
              }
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
  if (opts.image_end > opts.image_base) {
    lm->set_image_bounds(opts.image_base, opts.image_end);
  }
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
    fn->addFnAttr(intrinsics::kAttrRawStateAbi);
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
  auto* stack_alloca = builder.CreateAlloca(stack_arr_ty, nullptr, intrinsics::kStackAllocaPrefix);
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
    return intrinsics::get_or_insert_call_indirect(mod, ptr_bits);
  };
  auto get_indirect_jmp_helper = [&]() -> llvm::FunctionCallee {
    auto* jty = llvm::FunctionType::get(void_ty, {iptr_ty, iptr_ty}, false);
    return mod.getOrInsertFunction(intrinsics::kJumpIndirect, jty);
  };

  const unsigned karyo_va_kind = ctx.getMDKindID(intrinsics::kMdVa);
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
      eliminate_dead_pcode_ops(pblock, flag_offsets, /*flags_live_at_exit=*/!bb.is_return_block);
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
          auto cpuid_fn = mod.getOrInsertFunction(intrinsics::kX86Cpuid, cty);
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
            auto tsc_fn = mod.getOrInsertFunction(intrinsics::kX86Rdtsc, cty);
            llvm::Value* tsc = builder.CreateCall(tsc_fn, {});
            store_res32("RAX", "EAX", builder.CreateTrunc(tsc, builder.getInt32Ty()));
            store_res32("RDX", "EDX", builder.CreateTrunc(builder.CreateLShr(tsc, 32), builder.getInt32Ty()));
          } else {
            auto* i32_ty = builder.getInt32Ty();
            auto* ret_ty = llvm::StructType::get(ctx, {i32_ty, i32_ty, i32_ty});
            auto* cty = llvm::FunctionType::get(ret_ty, {}, false);
            auto tscp_fn = mod.getOrInsertFunction(intrinsics::kX86Rdtscp, cty);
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
              auto eq_ci = [](std::string_view a, std::string_view b) {
                if (a.size() != b.size()) return false;
                for (size_t k = 0; k < a.size(); ++k) {
                  if (std::tolower(static_cast<unsigned char>(a[k])) !=
                      std::tolower(static_cast<unsigned char>(b[k]))) {
                    return false;
                  }
                }
                return true;
              };
              if (next_insn.mnemonic == "sub" && next_insn.operands.size() >= 2 &&
                  next_insn.operands[0].type == "reg" && next_insn.operands[1].type == "reg" &&
                  eq_ci(next_insn.operands[0].reg, sp_reg_name(arch_)) &&
                  eq_ci(next_insn.operands[1].reg, ret_reg_name(arch_))) {
                is_stack_probe = true;
              }
            }
            if (!is_explicit_noop && !is_stack_probe) {
              std::ostringstream sym;
              sym << intrinsics::kSymVaPrefix.data() << std::hex << target;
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
              auto callee_ff = intrinsics::get_or_insert_fastfail(mod, ptr_bits);
              auto* call_ff = builder.CreateCall(callee_ff, {code_v});
              call_ff->setDoesNotReturn();
              builder.CreateUnreachable();
              auto* dead_cont = llvm::BasicBlock::Create(ctx, "after_fastfail", fn);
              builder.SetInsertPoint(dead_cont);
              break;
            }
            std::string uname = intrinsics::kIntrinsicPrefix.str() + u_op;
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
          if (ci->getCalledFunction()->getName() != intrinsics::kCallIndirect || ci->arg_size() < 5) {
            continue;
          }
          if (auto* target_ci = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(0))) {
            VA sva = target_ci->getZExtValue();
            if (auto it = opts.synth_imports.find(sva); it != opts.synth_imports.end()) {
              to_rewrite.emplace_back(ci, intrinsics::kSymIatPrefix.str() + it->second.name);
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
    passes::fold_overlay_constants(lm->module(), arch_, mem);
    rewrite_synth_iat_calls();
  }

  return lm;
}

}  // namespace karyo
