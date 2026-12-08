#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include "opcodes.hh"

#include <llvm/ADT/DenseSet.h>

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

constexpr unsigned kLocalAS = 0;  // Promotable registers, stack allocas, VM context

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
            if (callee->getName().starts_with(intrinsics::kKaryoPrefix)) {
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

std::vector<VA> LiftedModule::external_call_targets() const {
  std::vector<VA> targets;
  if (!mod_) return targets;
  const auto ext_syms = extern_symbols();
  std::unordered_set<VA> seen;
  for (const llvm::Function& F : *mod_) {
    if (F.isDeclaration()) continue;
    for (const llvm::BasicBlock& BB : F) {
      for (const llvm::Instruction& I : BB) {
        const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I);
        if (!cb) continue;
        const llvm::Value* called = cb->getCalledOperand();
        if (!called) continue;
        const auto* callee = llvm::dyn_cast<llvm::Function>(called->stripPointerCasts());
        if (!callee) continue;
        llvm::StringRef raw_nm = callee->getName();
        llvm::StringRef nm = raw_nm;
        // Strip leading \01 mangling prefix if present
        if (!nm.empty() && nm.front() == '\x01') nm = nm.drop_front(1);
        if (nm.starts_with(intrinsics::kSymVaPrefix)) {
          llvm::StringRef rest = nm.drop_front(intrinsics::kSymVaPrefix.size());
          size_t at_pos = rest.find('@');
          if (at_pos != llvm::StringRef::npos) rest = rest.take_front(at_pos);
          uint64_t va = 0;
          if (!rest.empty() && !rest.getAsInteger(16, va)) {
            if (seen.insert(va).second) targets.push_back(va);
          }
        } else if (auto it = ext_syms.find(raw_nm.str()); it != ext_syms.end()) {
          if (seen.insert(it->second).second) targets.push_back(it->second);
        } else if (auto it2 = ext_syms.find(nm.str()); it2 != ext_syms.end()) {
          if (seen.insert(it2->second).second) targets.push_back(it2->second);
        }
      }
    }
  }
  std::sort(targets.begin(), targets.end());
  return targets;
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

  // Lower addrspace(1) loads/stores/atomics/mem-intrinsics to addrspace(0) for native X86 COFF codegen.
  // Target expressions rooted at image-neighborhood VAs are lowered to DSO-local symbolic
  // `__karyo_va_<hex>` globals (plus non-inbounds GEPs for offsets) so LLVM emits real COFF
  // relocations (RIP-relative REL32 on x64, DIR32 + HIGHLOW on x86) without disassembly heuristics.
  llvm::LLVMContext& c = cloned->getContext();
  const unsigned ptr_bits = arch_ptr_size(arch_) * 8u;
  auto* ptr0 = llvm::PointerType::get(c, 0);
  auto* i8_ty = llvm::Type::getInt8Ty(c);

  struct TargetPtrSymbolizer {
    llvm::Module& mod;
    VA image_base;
    VA image_end;
    VA entry_va;
    unsigned ptr_bits;
    llvm::PointerType* ptr0;
    llvm::Type* i8_ty;
    llvm::DenseMap<llvm::PHINode*, llvm::Value*> completed_phis{};
    llvm::DenseMap<llvm::PHINode*, llvm::PHINode*> active_phis{};
    std::vector<llvm::Instruction*> created_insts{};

    llvm::Value* track(llvm::Value* v) {
      if (auto* inst = llvm::dyn_cast_or_null<llvm::Instruction>(v)) {
        created_insts.push_back(inst);
      }
      return v;
    }

    void rollback_created(size_t checkpoint) {
      while (created_insts.size() > checkpoint) {
        llvm::Instruction* inst = created_insts.back();
        created_insts.pop_back();
        if (!inst->use_empty()) {
          inst->replaceAllUsesWith(llvm::PoisonValue::get(inst->getType()));
        }
        inst->eraseFromParent();
      }
    }

    bool is_strict_image_va(VA va) const { return image_end > image_base && va >= image_base && va < image_end; }

    bool is_direct_image_va(VA va) const {
      if (image_end > image_base) return va >= image_base && va < image_end;
      if (entry_va == 0) return false;
      constexpr uint64_t kFallbackRadius = 1ULL << 28;
      const uint64_t diff = (va >= entry_va) ? (va - entry_va) : (entry_va - va);
      return va >= 0x10000ULL && diff < kFallbackRadius;
    }

    llvm::Value* get_or_create_va_global(VA va) {
      std::ostringstream ss;
      ss << intrinsics::kSymVaPrefix.data() << std::hex << va;
      std::string sym = ss.str();
      if (auto* existing = mod.getNamedValue(sym)) {
        if (auto* gv = llvm::dyn_cast<llvm::GlobalValue>(existing)) {
          gv->setDSOLocal(true);
        }
        return existing;
      }
      auto* gv = new llvm::GlobalVariable(mod, i8_ty, /*isConstant=*/false, llvm::GlobalValue::ExternalLinkage,
                                          /*Initializer=*/nullptr, sym);
      gv->setDSOLocal(true);
      return gv;
    }

    llvm::Value* symbolize_phi(llvm::PHINode* phi, bool as_target_ptr, bool allow_fallback_direct, unsigned depth,
                               bool& hit_real_root) {
      if (auto it = completed_phis.find(phi); it != completed_phis.end()) {
        if (it->second) hit_real_root = true;
        return it->second;
      }
      if (auto it = active_phis.find(phi); it != active_phis.end()) {
        return it->second;
      }
      if (depth > 8 || phi->getNumIncomingValues() == 0) return nullptr;

      const size_t ckpt = created_insts.size();
      auto* new_phi = llvm::PHINode::Create(ptr0, phi->getNumIncomingValues(), phi->getName() + ".sym", phi);
      track(new_phi);
      active_phis[phi] = new_phi;

      llvm::SmallVector<llvm::Value*, 4> sym_arms;
      sym_arms.reserve(phi->getNumIncomingValues());
      bool any_real_root = false;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        llvm::Value* iv = phi->getIncomingValue(i);
        llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
        llvm::IRBuilder<> predB(inc_bb->getTerminator());
        bool arm_root = false;
        llvm::Value* sv = as_target_ptr ? symbolize_target_ptr(predB, iv, allow_fallback_direct, depth + 1, arm_root)
                                        : symbolize_addr_expr(predB, iv, allow_fallback_direct, depth + 1, arm_root);
        if (arm_root) any_real_root = true;
        sym_arms.push_back(sv);
      }

      active_phis.erase(phi);
      if (!any_real_root) {
        rollback_created(ckpt);
        if (active_phis.empty()) {
          completed_phis[phi] = nullptr;
        }
        return nullptr;
      }

      completed_phis[phi] = new_phi;
      hit_real_root = true;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        llvm::Value* arm = sym_arms[i];
        if (!arm) {
          llvm::IRBuilder<> predB(phi->getIncomingBlock(i)->getTerminator());
          arm = as_target_ptr ? lower_target_ptr(predB, phi->getIncomingValue(i))
                              : predB.CreateIntToPtr(phi->getIncomingValue(i), ptr0);
        }
        new_phi->addIncoming(arm, phi->getIncomingBlock(i));
      }
      return new_phi;
    }

    llvm::Value* symbolize_addr_expr(llvm::IRBuilder<>& B, llvm::Value* addr, bool allow_fallback_direct,
                                     unsigned depth, bool& hit_real_root) {
      if (!addr || depth > 8) return nullptr;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(addr)) {
        if (ci->getBitWidth() > 64) return nullptr;
        VA va = ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
        const bool ok = allow_fallback_direct ? is_direct_image_va(va) : is_strict_image_va(va);
        if (!ok) return nullptr;
        hit_real_root = true;
        return get_or_create_va_global(va);
      }
      if (!addr->getType()->isIntegerTy(ptr_bits)) return nullptr;

      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(addr)) {
        const auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Or) {
          if (opc == llvm::Instruction::Or) {
            auto* pdi = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
            if (!pdi || !pdi->isDisjoint()) return nullptr;
          }
          llvm::Value* lhs = bo->getOperand(0);
          llvm::Value* rhs = bo->getOperand(1);
          if (auto* rhs_ci = llvm::dyn_cast<llvm::ConstantInt>(rhs); rhs_ci && rhs_ci->getBitWidth() <= 64) {
            VA va = rhs_ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
            if (is_strict_image_va(va)) {
              hit_real_root = true;
              return track(B.CreateGEP(i8_ty, get_or_create_va_global(va), lhs));
            }
          }
          if (auto* lhs_ci = llvm::dyn_cast<llvm::ConstantInt>(lhs); lhs_ci && lhs_ci->getBitWidth() <= 64) {
            VA va = lhs_ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
            if (is_strict_image_va(va)) {
              hit_real_root = true;
              return track(B.CreateGEP(i8_ty, get_or_create_va_global(va), rhs));
            }
          }
          if (llvm::Value* base = symbolize_addr_expr(B, lhs, false, depth + 1, hit_real_root)) {
            return track(B.CreateGEP(i8_ty, base, rhs));
          }
          if (llvm::Value* base = symbolize_addr_expr(B, rhs, false, depth + 1, hit_real_root)) {
            return track(B.CreateGEP(i8_ty, base, lhs));
          }
          return nullptr;
        }
        if (opc == llvm::Instruction::Sub) {
          llvm::Value* lhs = bo->getOperand(0);
          llvm::Value* rhs = bo->getOperand(1);
          if (auto* lhs_ci = llvm::dyn_cast<llvm::ConstantInt>(lhs); lhs_ci && lhs_ci->getBitWidth() <= 64) {
            VA va = lhs_ci->getValue().zextOrTrunc(ptr_bits).getZExtValue();
            if (is_strict_image_va(va)) {
              hit_real_root = true;
              return track(B.CreateGEP(i8_ty, get_or_create_va_global(va), track(B.CreateNeg(rhs))));
            }
          }
          if (llvm::Value* base = symbolize_addr_expr(B, lhs, false, depth + 1, hit_real_root)) {
            return track(B.CreateGEP(i8_ty, base, track(B.CreateNeg(rhs))));
          }
          return nullptr;
        }
        return nullptr;
      }

      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(addr); sel && !sel->getType()->isVectorTy()) {
        bool t_root = false;
        bool f_root = false;
        llvm::Value* t_sym = symbolize_addr_expr(B, sel->getTrueValue(), allow_fallback_direct, depth + 1, t_root);
        llvm::Value* f_sym = symbolize_addr_expr(B, sel->getFalseValue(), allow_fallback_direct, depth + 1, f_root);
        if (!t_sym && !f_sym) return nullptr;
        hit_real_root |= (t_root || f_root);
        llvm::Value* pt = t_sym ? t_sym : track(B.CreateIntToPtr(sel->getTrueValue(), ptr0));
        llvm::Value* pf = f_sym ? f_sym : track(B.CreateIntToPtr(sel->getFalseValue(), ptr0));
        return track(B.CreateSelect(sel->getCondition(), pt, pf));
      }

      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(addr)) {
        return symbolize_phi(phi, /*as_target_ptr=*/false, allow_fallback_direct, depth, hit_real_root);
      }

      if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(addr)) {
        if (pti->getPointerAddressSpace() == kTargetAS) {
          return symbolize_target_ptr(B, pti->getPointerOperand(), allow_fallback_direct, depth + 1, hit_real_root);
        }
      } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(addr);
                 ce && ce->getOpcode() == llvm::Instruction::PtrToInt) {
        llvm::Value* src = ce->getOperand(0);
        if (src->getType()->getPointerAddressSpace() == kTargetAS) {
          return symbolize_target_ptr(B, src, allow_fallback_direct, depth + 1, hit_real_root);
        }
      }
      return nullptr;
    }

    llvm::Value* symbolize_target_ptr(llvm::IRBuilder<>& B, llvm::Value* p, bool allow_fallback_direct, unsigned depth,
                                      bool& hit_real_root) {
      if (!p || depth > 8 || !p->getType()->isPointerTy() || p->getType()->getPointerAddressSpace() != kTargetAS) {
        return nullptr;
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
        return symbolize_addr_expr(B, itp->getOperand(0), allow_fallback_direct, depth + 1, hit_real_root);
      }
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(p); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
        return symbolize_addr_expr(B, ce->getOperand(0), allow_fallback_direct, depth + 1, hit_real_root);
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(p)) {
        if (llvm::Value* base =
                symbolize_target_ptr(B, gep->getPointerOperand(), allow_fallback_direct, depth + 1, hit_real_root)) {
          llvm::SmallVector<llvm::Value*, 4> idxs(gep->idx_begin(), gep->idx_end());
          return track(B.CreateGEP(gep->getSourceElementType(), base, idxs));
        }
        return nullptr;
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(p)) {
        bool t_root = false;
        bool f_root = false;
        llvm::Value* t_sym = symbolize_target_ptr(B, sel->getTrueValue(), allow_fallback_direct, depth + 1, t_root);
        llvm::Value* f_sym = symbolize_target_ptr(B, sel->getFalseValue(), allow_fallback_direct, depth + 1, f_root);
        if (!t_sym && !f_sym) return nullptr;
        hit_real_root |= (t_root || f_root);
        llvm::Value* pt = t_sym ? t_sym : lower_target_ptr(B, sel->getTrueValue());
        llvm::Value* pf = f_sym ? f_sym : lower_target_ptr(B, sel->getFalseValue());
        return track(B.CreateSelect(sel->getCondition(), pt, pf));
      }
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(p)) {
        return symbolize_phi(phi, /*as_target_ptr=*/true, allow_fallback_direct, depth, hit_real_root);
      }
      if (auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(p)) {
        if (bc->getSrcTy()->getPointerAddressSpace() == kTargetAS) {
          return symbolize_target_ptr(B, bc->getOperand(0), allow_fallback_direct, depth + 1, hit_real_root);
        }
      }
      if (auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastInst>(p); asc && asc->getSrcAddressSpace() == kTargetAS) {
        return symbolize_target_ptr(B, asc->getOperand(0), allow_fallback_direct, depth + 1, hit_real_root);
      }
      return nullptr;
    }

    llvm::Value* lower_target_ptr(llvm::IRBuilder<>& B, llvm::Value* p) {
      if (p->getType()->getPointerAddressSpace() != kTargetAS) return p;
      bool dummy_root = false;
      if (llvm::Value* sym_p = symbolize_target_ptr(B, p, /*allow_fallback_direct=*/true, 0, dummy_root)) {
        return sym_p;
      }
      if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(p)) {
        return track(B.CreateIntToPtr(itp->getOperand(0), ptr0));
      }
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(p); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
        return track(B.CreateIntToPtr(ce->getOperand(0), ptr0));
      }
      if (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(p)) {
        llvm::Value* base = lower_target_ptr(B, gep->getPointerOperand());
        llvm::SmallVector<llvm::Value*, 4> idxs(gep->idx_begin(), gep->idx_end());
        return track(B.CreateGEP(gep->getSourceElementType(), base, idxs));
      }
      return track(B.CreateAddrSpaceCast(p, ptr0));
    }
  } symbolizer{*cloned, image_base_, image_end_, entry_va_, ptr_bits, ptr0, i8_ty};

  for (auto& F : *cloned) {
    if (F.isDeclaration()) continue;
    std::vector<llvm::Instruction*> to_erase;
    for (auto& BB : F) {
      for (auto& I : BB) {
        if (auto* li = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (li->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(li);
            llvm::Value* p = symbolizer.lower_target_ptr(B, li->getPointerOperand());
            auto* new_li = B.CreateAlignedLoad(li->getType(), p, li->getAlign(), li->isVolatile());
            if (li->isAtomic()) new_li->setAtomic(li->getOrdering(), li->getSyncScopeID());
            li->replaceAllUsesWith(new_li);
            to_erase.push_back(li);
          }
        } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (si->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(si);
            llvm::Value* p = symbolizer.lower_target_ptr(B, si->getPointerOperand());
            auto* new_si = B.CreateAlignedStore(si->getValueOperand(), p, si->getAlign(), si->isVolatile());
            if (si->isAtomic()) new_si->setAtomic(si->getOrdering(), si->getSyncScopeID());
            to_erase.push_back(si);
          }
        } else if (auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&I)) {
          if (rmw->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(rmw);
            llvm::Value* p = symbolizer.lower_target_ptr(B, rmw->getPointerOperand());
            auto* new_rmw = B.CreateAtomicRMW(rmw->getOperation(), p, rmw->getValOperand(), rmw->getAlign(),
                                              rmw->getOrdering(), rmw->getSyncScopeID());
            new_rmw->setVolatile(rmw->isVolatile());
            rmw->replaceAllUsesWith(new_rmw);
            to_erase.push_back(rmw);
          }
        } else if (auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&I)) {
          if (cx->getPointerAddressSpace() == kTargetAS) {
            llvm::IRBuilder<> B(cx);
            llvm::Value* p = symbolizer.lower_target_ptr(B, cx->getPointerOperand());
            auto* new_cx =
                B.CreateAtomicCmpXchg(p, cx->getCompareOperand(), cx->getNewValOperand(), cx->getAlign(),
                                      cx->getSuccessOrdering(), cx->getFailureOrdering(), cx->getSyncScopeID());
            new_cx->setVolatile(cx->isVolatile());
            new_cx->setWeak(cx->isWeak());
            cx->replaceAllUsesWith(new_cx);
            to_erase.push_back(cx);
          }
        } else if (auto* mi = llvm::dyn_cast<llvm::MemIntrinsic>(&I)) {
          auto* mti = llvm::dyn_cast<llvm::MemTransferInst>(mi);
          if (mi->getDestAddressSpace() == kTargetAS || (mti && mti->getSourceAddressSpace() == kTargetAS)) {
            llvm::IRBuilder<> B(mi);
            llvm::Value* dst = symbolizer.lower_target_ptr(B, mi->getRawDest());
            if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(mi)) {
              B.CreateMemSet(dst, msi->getValue(), msi->getLength(), msi->getDestAlign(), msi->isVolatile());
              to_erase.push_back(mi);
            } else if (auto* mcpi = llvm::dyn_cast<llvm::MemCpyInst>(mi)) {
              llvm::Value* src = symbolizer.lower_target_ptr(B, mcpi->getRawSource());
              B.CreateMemCpy(dst, mcpi->getDestAlign(), src, mcpi->getSourceAlign(), mcpi->getLength(),
                             mcpi->isVolatile());
              to_erase.push_back(mi);
            } else if (auto* mmvi = llvm::dyn_cast<llvm::MemMoveInst>(mi)) {
              llvm::Value* src = symbolizer.lower_target_ptr(B, mmvi->getRawSource());
              B.CreateMemMove(dst, mmvi->getDestAlign(), src, mmvi->getSourceAlign(), mmvi->getLength(),
                              mmvi->isVolatile());
              to_erase.push_back(mi);
            }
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
    // Clean up any now-dead addrspace(1) pointer chains (`inttoptr`, `gep`, `bitcast`, `addrspacecast`, `select`,
    // `phi`).
    bool erased_ptr = true;
    while (erased_ptr) {
      erased_ptr = false;
      std::vector<llvm::Instruction*> dead_ptrs;
      for (auto& BB : F) {
        for (auto& I : BB) {
          if (!I.getType()->isPointerTy() || I.getType()->getPointerAddressSpace() != kTargetAS) {
            continue;
          }
          const bool only_self_phi = [&]() {
            auto* phi = llvm::dyn_cast<llvm::PHINode>(&I);
            return phi && llvm::all_of(I.users(), [&](llvm::User* u) { return u == phi; });
          }();
          if (!I.use_empty() && !only_self_phi) continue;
          if (llvm::isa<llvm::IntToPtrInst>(&I) || llvm::isa<llvm::GetElementPtrInst>(&I) ||
              llvm::isa<llvm::BitCastInst>(&I) || llvm::isa<llvm::AddrSpaceCastInst>(&I) ||
              llvm::isa<llvm::SelectInst>(&I) || llvm::isa<llvm::PHINode>(&I)) {
            if (only_self_phi) {
              I.replaceAllUsesWith(llvm::PoisonValue::get(I.getType()));
            }
            dead_ptrs.push_back(&I);
          }
        }
      }
      if (!dead_ptrs.empty()) {
        erased_ptr = true;
        for (auto* inst : dead_ptrs)
          inst->eraseFromParent();
      }
    }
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
  fn->addFnAttr(intrinsics::kAttrEntryFunc);
  if (!opts.raw_state_abi) {
    if (arch_ == Arch::X86_64) {
      fn->getArg(0)->setName("rcx");
      fn->getArg(1)->setName("rdx");
      fn->getArg(2)->setName("r8");
      fn->getArg(3)->setName("r9");
    } else {
      fn->setCallingConv(llvm::CallingConv::X86_FastCall);
      fn->addParamAttr(0, llvm::Attribute::InReg);
      fn->addParamAttr(1, llvm::Attribute::InReg);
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

  const std::optional<PCodeVarnode> gs_off_vn = sleigh_.register_varnode("GS_OFFSET");
  const std::optional<PCodeVarnode> fs_off_vn = sleigh_.register_varnode("FS_OFFSET");
  auto seg_as_for_reg = [&](uint64_t off, uint32_t sz) -> unsigned {
    if (gs_off_vn && off == gs_off_vn->offset && sz == gs_off_vn->size) return kX64GsAS;
    if (fs_off_vn && off == fs_off_vn->offset && sz == fs_off_vn->size) return kX86FsAS;
    return 0;
  };

  // Materialize P-Code blocks up front so overlapping non-canonical Register slots merge cleanly.
  std::map<VA, PCodeBlock> mat_pblocks;
  for (const auto& [bb_va, bb] : cfg.blocks) {
    auto pbit = pcode_blocks.find(bb_va);
    PCodeBlock pb = (pbit != pcode_blocks.end()) ? pbit->second : sleigh_.lift_block(mem, bb);
    if (opts.eliminate_dead_flags) {
      eliminate_dead_pcode_ops(pb, flag_offsets, /*flags_live_at_exit=*/!bb.is_return_block);
    }
    mat_pblocks.emplace(bb_va, std::move(pb));
  }

  auto find_parent_reg = [&](uint64_t offset, uint32_t size) -> CanonicalReg* {
    for (auto& cr : canonical_regs) {
      if (offset >= cr.offset && (offset + size) <= (cr.offset + cr.size)) {
        return &cr;
      }
    }
    return nullptr;
  };

  {
    std::vector<VarnodeByteSlot> extra_raw;
    auto collect_extra = [&](const PCodeVarnode& vn) {
      if (vn.space != VarnodeSpace::Register || vn.size == 0) return;
      if (seg_as_for_reg(vn.offset, vn.size) != 0) return;
      if (find_parent_reg(vn.offset, vn.size) != nullptr) return;
      extra_raw.push_back({vn.offset, vn.size, vn.reg_name});
    };
    for (const auto& [_, pb] : mat_pblocks) {
      for (const auto& pi : pb.insns) {
        for (const auto& op : pi.ops) {
          if (op.output) collect_extra(*op.output);
          for (const auto& inp : op.inputs)
            collect_extra(inp);
        }
      }
    }
    for (const auto& slot : merge_varnode_byte_intervals(std::move(extra_raw))) {
      std::string nm = slot.hint.empty() ? ("reg_" + std::to_string(slot.offset)) : slot.hint;
      canonical_regs.push_back(CanonicalReg{std::move(nm), slot.offset, slot.size, nullptr});
    }
  }

  // Entry block: create clean local allocas for all architectural and merged register slots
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
    return intrinsics::get_or_insert_jump_indirect(mod, ptr_bits);
  };
  uint64_t next_ind_site_id = 0;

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

  uint64_t next_clobber_site = 1;
  auto clobber_volatile_after_call = [&]() {
    const uint64_t site_id = next_clobber_site++;
    const char* ret_r = ret_reg_name(arch_);
    auto clobber_reg_range = [&](CanonicalReg* cr, uint32_t start_byte, uint32_t byte_len) {
      uint32_t cur = start_byte;
      const uint32_t end = std::min(cr->size, start_byte + byte_len);
      while (cur < end) {
        uint32_t chunk = next_clobber_chunk_size(end - cur);
        auto clob_fn = intrinsics::get_or_insert_clobber_reg(mod, chunk * 8);
        llvm::Value* v = builder.CreateCall(
            clob_fn, {llvm::ConstantInt::get(builder.getInt32Ty(), static_cast<uint32_t>(cr->offset + cur)),
                      llvm::ConstantInt::get(i64_ty, site_id)});
        llvm::Value* ptr = (cur == 0)
                               ? static_cast<llvm::Value*>(cr->alloca)
                               : builder.CreateInBoundsGEP(builder.getInt8Ty(), cr->alloca, builder.getInt64(cur));
        builder.CreateAlignedStore(v, ptr, llvm::Align(1));
        cur += chunk;
      }
    };
    auto clobber_reg = [&](const char* rname) {
      if (!reg_by_name.contains(rname)) return;
      CanonicalReg* cr = reg_by_name[rname];
      clobber_reg_range(cr, 0, cr->size);
    };
    for (const char* vr : volatile_gprs(arch_)) {
      if (std::string_view(vr) == ret_r) continue;
      clobber_reg(vr);
    }
    for (const char* fl : kX86CoreStatusFlags) {
      clobber_reg(fl);
    }
    const uint32_t vol_vecs = X86SimdLayout::volatile_vec_count(arch_);
    const uint32_t max_vecs = X86SimdLayout::max_vec_regs(arch_);
    for (uint32_t i = 0; i < max_vecs; ++i) {
      CanonicalReg* cr = nullptr;
      std::string num = std::to_string(i);
      for (const char* pfx : {"ZMM", "YMM", "XMM"}) {
        auto it = reg_by_name.find(pfx + num);
        if (it != reg_by_name.end()) {
          cr = it->second;
          break;
        }
      }
      if (!cr) continue;
      if (i < vol_vecs || i >= 16) {
        clobber_reg_range(cr, 0, cr->size);
      } else if (cr->size > X86SimdLayout::kXmmWidthBytes) {
        clobber_reg_range(cr, X86SimdLayout::kXmmWidthBytes, cr->size - X86SimdLayout::kXmmWidthBytes);
      }
    }
    for (const char* st_reg : kX87StackRegs) {
      clobber_reg(st_reg);
    }
  };

  // Lift each CFG basic block
  for (const auto& [bb_va, bb] : cfg.blocks) {
    const PCodeBlock& pblock = mat_pblocks.at(bb_va);

    llvm::BasicBlock* cur_bb = va_to_bb[bb_va];
    builder.SetInsertPoint(cur_bb);

    // Unified merged Unique temporary storage scoped per block
    struct UniqueSlot {
      uint64_t offset = 0;
      uint32_t size = 0;
      llvm::AllocaInst* alloca = nullptr;
    };
    std::vector<UniqueSlot> unique_slots;
    {
      std::vector<VarnodeByteSlot> u_raw;
      auto collect_u = [&](const PCodeVarnode& vn) {
        if (vn.space == VarnodeSpace::Unique && vn.size > 0) u_raw.push_back({vn.offset, vn.size, {}});
      };
      for (const auto& pi : pblock.insns) {
        for (const auto& op : pi.ops) {
          if (op.output) collect_u(*op.output);
          for (const auto& inp : op.inputs)
            collect_u(inp);
        }
      }
      llvm::IRBuilder<> eb(entry_bb, entry_bb->begin());
      for (const auto& s : merge_varnode_byte_intervals(std::move(u_raw))) {
        auto* ty = llvm::Type::getIntNTy(ctx, s.size * 8);
        auto* a = eb.CreateAlloca(ty, nullptr, "u");
        eb.CreateStore(llvm::ConstantInt::get(ty, 0), a);
        unique_slots.push_back({s.offset, s.size, a});
      }
    }
    auto find_unique_slot = [&](uint64_t off, uint32_t sz) -> const UniqueSlot* {
      for (const auto& us : unique_slots) {
        if (off >= us.offset && (off + sz) <= (us.offset + us.size)) return &us;
      }
      return nullptr;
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

    auto read_slot_slice = [&](uint64_t slot_off, uint32_t slot_sz, llvm::AllocaInst* alloca, uint64_t vn_off,
                               uint32_t vn_sz) -> llvm::Value* {
      auto* pty = llvm::Type::getIntNTy(ctx, slot_sz * 8);
      llvm::Value* pval = builder.CreateLoad(pty, alloca);
      uint64_t byte_off = vn_off - slot_off;
      if (byte_off > 0) {
        pval = builder.CreateLShr(pval, llvm::ConstantInt::get(pty, byte_off * 8));
      }
      return coerce_int(pval, vn_sz * 8);
    };

    auto write_slot_slice = [&](uint64_t slot_off, uint32_t slot_sz, llvm::AllocaInst* alloca, bool is_gpr64,
                                uint64_t vn_off, uint32_t vn_sz, llvm::Value* val) {
      const uint32_t byte_off = static_cast<uint32_t>(vn_off - slot_off);
      const SubRegWritePlan plan = plan_subreg_write(arch_, is_gpr64, slot_sz, byte_off, vn_sz);
      if (plan.policy == SubRegWritePolicy::FullReplace) {
        builder.CreateStore(val, alloca);
      } else if (plan.policy == SubRegWritePolicy::ZeroExtendFull) {
        auto* pty = llvm::Type::getIntNTy(ctx, slot_sz * 8);
        builder.CreateStore(builder.CreateZExt(val, pty), alloca);
      } else {
        auto* pty = llvm::Type::getIntNTy(ctx, slot_sz * 8);
        llvm::APInt mask = subreg_write_bit_mask(slot_sz * 8, plan.bit_shift, plan.bit_width);
        llvm::Value* old_v = builder.CreateLoad(pty, alloca);
        llvm::Value* cleared = builder.CreateAnd(old_v, llvm::ConstantInt::get(pty, ~mask));
        llvm::Value* ext = builder.CreateZExt(val, pty);
        if (plan.bit_shift > 0) {
          ext = builder.CreateShl(ext, llvm::ConstantInt::get(pty, plan.bit_shift));
        }
        builder.CreateStore(builder.CreateOr(cleared, ext), alloca);
      }
    };

    struct SegVal {
      llvm::Value* val = nullptr;
      unsigned seg_as = 0;
      llvm::Value* seg_off = nullptr;
    };
    struct UniqueSegTag {
      uint64_t offset = 0;
      uint32_t size = 0;
      unsigned seg_as = 0;
      llvm::Value* seg_off = nullptr;
    };
    std::vector<UniqueSegTag> unique_segs;

    auto read_varnode = [&](const PCodeVarnode& vn) -> SegVal {
      unsigned bits = vn.size * 8;
      auto* ty = llvm::Type::getIntNTy(ctx, bits);
      switch (vn.space) {
        case VarnodeSpace::Const:
          return {llvm::ConstantInt::get(ty, vn.offset, false), 0, nullptr};
        case VarnodeSpace::Unique: {
          llvm::Value* v = llvm::ConstantInt::get(ty, 0);
          if (const auto* us = find_unique_slot(vn.offset, vn.size)) {
            v = read_slot_slice(us->offset, us->size, us->alloca, vn.offset, vn.size);
          }
          for (const auto& ts : unique_segs) {
            if (ts.offset == vn.offset && ts.size == vn.size) {
              return {v, ts.seg_as, ts.seg_off};
            }
          }
          return {v, 0, nullptr};
        }
        case VarnodeSpace::Register: {
          if (unsigned sas = seg_as_for_reg(vn.offset, vn.size); sas != 0) {
            return {llvm::ConstantInt::get(ty, 0), sas, llvm::ConstantInt::get(iptr_ty, 0)};
          }
          if (auto* parent = find_parent_reg(vn.offset, vn.size)) {
            return {read_slot_slice(parent->offset, parent->size, parent->alloca, vn.offset, vn.size), 0, nullptr};
          }
          return {llvm::ConstantInt::get(ty, 0), 0, nullptr};
        }
        case VarnodeSpace::Ram: {
          auto* ptr = builder.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, vn.offset), target_ptr_ty);
          return {builder.CreateLoad(ty, ptr), 0, nullptr};
        }
        default:
          return {llvm::ConstantInt::get(ty, 0), 0, nullptr};
      }
    };

    auto write_varnode_sv = [&](const PCodeVarnode& vn, const SegVal& raw_sv) {
      unsigned bits = vn.size * 8;
      llvm::Value* val = coerce_int(raw_sv.val, bits);
      switch (vn.space) {
        case VarnodeSpace::Unique: {
          if (const auto* us = find_unique_slot(vn.offset, vn.size)) {
            write_slot_slice(us->offset, us->size, us->alloca, false, vn.offset, vn.size, val);
          }
          unique_segs.erase(std::remove_if(unique_segs.begin(), unique_segs.end(),
                                           [&](const UniqueSegTag& t) {
                                             return t.offset < vn.offset + vn.size && t.offset + t.size > vn.offset;
                                           }),
                            unique_segs.end());
          if (raw_sv.seg_as != 0) {
            unique_segs.push_back({vn.offset, vn.size, raw_sv.seg_as, raw_sv.seg_off});
          }
          break;
        }
        case VarnodeSpace::Register: {
          if (auto* parent = find_parent_reg(vn.offset, vn.size)) {
            const bool parent_is_gpr = (arch_ == Arch::X86_64) && is_x64_gpr_offset(parent->offset);
            write_slot_slice(parent->offset, parent->size, parent->alloca, parent_is_gpr, vn.offset, vn.size, val);
          }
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
    auto write_varnode = [&](const PCodeVarnode& vn, llvm::Value* val) {
      write_varnode_sv(vn, SegVal{val, 0, nullptr});
    };

    // Emit P-Code instructions for this basic block
    for (size_t i_idx = 0; i_idx < pblock.insns.size(); ++i_idx) {
      const auto& pinsn = pblock.insns[i_idx];
      if (builder.GetInsertBlock()->getTerminator() != nullptr) break;

      llvm::MDNode* insn_va_md = make_va_md(pinsn.va);
      llvm::BasicBlock* start_bb = builder.GetInsertBlock();
      std::map<size_t, llvm::BasicBlock*> intra_bbs;
      llvm::SmallVector<llvm::BasicBlock*, 4> created_bbs;
      llvm::BasicBlock* next_insn_bb = nullptr;
      struct InsnVaTagger {
        llvm::BasicBlock* start_bb;
        llvm::IRBuilder<>& builder;
        std::map<size_t, llvm::BasicBlock*>& intra_bbs;
        llvm::SmallVector<llvm::BasicBlock*, 4>& created_bbs;
        llvm::BasicBlock*& next_insn_bb;
        llvm::MDNode* md;
        std::function<void(llvm::BasicBlock*, llvm::MDNode*)> tag_fn;
        ~InsnVaTagger() {
          tag_fn(start_bb, md);
          tag_fn(builder.GetInsertBlock(), md);
          for (auto& [_, ibb] : intra_bbs) {
            tag_fn(ibb, md);
          }
          for (llvm::BasicBlock* cbb : created_bbs) {
            tag_fn(cbb, md);
          }
          tag_fn(next_insn_bb, md);
        }
      } va_tagger{start_bb, builder, intra_bbs, created_bbs, next_insn_bb, insn_va_md, tag_untagged_block};

      unique_segs.clear();

      if (i_idx < bb.instructions.size()) {
        const SpecialInsnKind skind = classify_special_insn(bb.instructions[i_idx]);
        if (skind == SpecialInsnKind::ShadowStackNoop) {
          continue;
        }
        if (skind == SpecialInsnKind::Mfence) {
          builder.CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
          continue;
        }
        if (skind == SpecialInsnKind::Lfence) {
          builder.CreateFence(llvm::AtomicOrdering::Acquire);
          continue;
        }
        if (skind == SpecialInsnKind::Sfence) {
          builder.CreateFence(llvm::AtomicOrdering::Release);
          continue;
        }
        if (skind == SpecialInsnKind::Trap) {
          emit_trap_intrinsic(builder, mod);
          break;
        }
        if (skind == SpecialInsnKind::FastFail) {
          const char* code_reg = (arch_ == Arch::X86_64) ? "RCX" : "ECX";
          llvm::Value* code_v = llvm::ConstantInt::get(iptr_ty, 0);
          if (reg_by_name.contains(code_reg)) {
            code_v = builder.CreateLoad(iptr_ty, reg_by_name[code_reg]->alloca);
          }
          emit_fastfail_intrinsic(builder, mod, arch_, code_v);
          break;
        }
        auto load32_reg = [&](const char* r64, const char* r32) -> llvm::Value* {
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
        if (skind == SpecialInsnKind::Cpuid) {
          llvm::Value* res = emit_x86_cpuid_intrinsic(builder, mod, load32_reg("RAX", "EAX"), load32_reg("RCX", "ECX"));
          store_res32("RAX", "EAX", builder.CreateExtractValue(res, 0));
          store_res32("RBX", "EBX", builder.CreateExtractValue(res, 1));
          store_res32("RCX", "ECX", builder.CreateExtractValue(res, 2));
          store_res32("RDX", "EDX", builder.CreateExtractValue(res, 3));
          continue;
        }
        if (skind == SpecialInsnKind::Rdtsc) {
          llvm::Value* tsc = emit_x86_rdtsc_intrinsic(builder, mod);
          store_res32("RAX", "EAX", builder.CreateTrunc(tsc, builder.getInt32Ty()));
          store_res32("RDX", "EDX", builder.CreateTrunc(builder.CreateLShr(tsc, 32), builder.getInt32Ty()));
          continue;
        }
        if (skind == SpecialInsnKind::Rdtscp) {
          llvm::Value* res = emit_x86_rdtscp_intrinsic(builder, mod);
          store_res32("RAX", "EAX", builder.CreateExtractValue(res, 0));
          store_res32("RDX", "EDX", builder.CreateExtractValue(res, 1));
          store_res32("RCX", "ECX", builder.CreateExtractValue(res, 2));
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

      const LockedAtomicPlan atomic_plan = analyze_locked_atomic(pinsn, sleigh_);
      llvm::Value* atomic_old_val = nullptr;
      llvm::Value* atomic_new_val = nullptr;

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
            write_varnode_sv(*op.output, read_varnode(op.inputs[0]));
            break;

          case ghidra::CPUI_LOAD: {
            if (atomic_plan.kind == LockedAtomicKind::Rmw) {
              if (atomic_plan.has_post_store_load(op_i) && atomic_new_val != nullptr) {
                write_varnode(*op.output, atomic_new_val);
                break;
              }
              if (atomic_plan.has_pre_store_load(op_i) && atomic_old_val != nullptr) {
                write_varnode(*op.output, atomic_old_val);
                break;
              }
            }
            // inputs[0] = space id const, inputs[1] = address
            SegVal addr_sv = read_varnode(op.inputs[1]);
            llvm::Value* ptr = (addr_sv.seg_as != 0)
                                   ? builder.CreateIntToPtr(coerce_int(addr_sv.seg_off, ptr_bits),
                                                            llvm::PointerType::get(ctx, addr_sv.seg_as))
                                   : builder.CreateIntToPtr(coerce_int(addr_sv.val, ptr_bits), target_ptr_ty);
            if (atomic_plan.kind == LockedAtomicKind::Rmw && op_i == atomic_plan.first_load_idx) {
              llvm::Value* rhs_v = coerce_int(read_varnode(atomic_plan.rmw_rhs).val, atomic_plan.width_bytes * 8);
              atomic_old_val =
                  builder.CreateAtomicRMW(atomic_plan.rmw_op, ptr, rhs_v, llvm::Align(atomic_plan.width_bytes),
                                          llvm::AtomicOrdering::SequentiallyConsistent);
              atomic_new_val = compute_atomic_rmw_new_val(builder, atomic_plan.rmw_op, atomic_old_val, rhs_v);
              write_varnode(*op.output, atomic_old_val);
              break;
            }
            if (atomic_plan.kind == LockedAtomicKind::CmpXchg && op_i == atomic_plan.first_load_idx) {
              const unsigned abits = atomic_plan.width_bytes * 8;
              llvm::Value* exp_v = coerce_int(read_varnode(atomic_plan.cmp_expected).val, abits);
              llvm::Value* des_v = coerce_int(read_varnode(atomic_plan.cmp_desired).val, abits);
              llvm::AtomicCmpXchgInst* cx = builder.CreateAtomicCmpXchg(
                  ptr, exp_v, des_v, llvm::Align(atomic_plan.width_bytes), llvm::AtomicOrdering::SequentiallyConsistent,
                  llvm::AtomicOrdering::SequentiallyConsistent);
              atomic_old_val = builder.CreateExtractValue(cx, 0);
              write_varnode(*op.output, atomic_old_val);
              break;
            }
            auto* ty = llvm::Type::getIntNTy(ctx, op.output->size * 8);
            write_varnode(*op.output, builder.CreateAlignedLoad(ty, ptr, llvm::Align(1)));
            break;
          }

          case ghidra::CPUI_STORE: {
            if (atomic_plan.kind != LockedAtomicKind::None && op_i == atomic_plan.store_idx) {
              break;
            }
            // inputs[0] = space id const, inputs[1] = address, inputs[2] = value
            SegVal addr_sv = read_varnode(op.inputs[1]);
            llvm::Value* ptr = (addr_sv.seg_as != 0)
                                   ? builder.CreateIntToPtr(coerce_int(addr_sv.seg_off, ptr_bits),
                                                            llvm::PointerType::get(ctx, addr_sv.seg_as))
                                   : builder.CreateIntToPtr(coerce_int(addr_sv.val, ptr_bits), target_ptr_ty);
            llvm::Value* val = read_varnode(op.inputs[2]).val;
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
            llvm::Value* cond_raw = read_varnode(op.inputs[1]).val;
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
                if (i_idx + 1 == pblock.insns.size() && op_i + 1 == pinsn.ops.size()) {
                  llvm::BasicBlock* false_bb = va_to_bb.contains(insn_next_va) ? va_to_bb[insn_next_va] : exit_bb;
                  builder.CreateCondBr(cond, insn_start_bb, false_bb);
                } else {
                  llvm::BasicBlock* fall_bb = llvm::BasicBlock::Create(ctx, "rep_cont", fn);
                  builder.CreateCondBr(cond, insn_start_bb, fall_bb);
                  builder.SetInsertPoint(fall_bb);
                }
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
            llvm::Value* target = coerce_int(read_varnode(op.inputs[0]).val, ptr_bits);
            if (!bb.has_indirect_branch && !bb.successors.empty()) {
              llvm::BasicBlock* default_bb = exit_bb;
              if (opts.emit_indirect_fallback_intrinsic) {
                default_bb = llvm::BasicBlock::Create(ctx, "ind_fallback", fn);
                llvm::IRBuilder<> fb(default_bb);
                fb.CreateCall(get_indirect_jmp_helper(), {target, llvm::ConstantInt::get(iptr_ty, pinsn.va),
                                                          llvm::ConstantInt::get(i64_ty, next_ind_site_id++)});
                fb.CreateBr(exit_bb);
              }
              auto* sw = builder.CreateSwitch(target, default_bb, static_cast<unsigned>(bb.successors.size()));
              for (VA succ_va : bb.successors) {
                if (va_to_bb.contains(succ_va)) {
                  sw->addCase(llvm::ConstantInt::get(iptr_ty, succ_va), va_to_bb[succ_va]);
                }
              }
            } else {
              builder.CreateCall(get_indirect_jmp_helper(), {target, llvm::ConstantInt::get(iptr_ty, pinsn.va),
                                                             llvm::ConstantInt::get(i64_ty, next_ind_site_id++)});
              builder.CreateBr(exit_bb);
            }
            break;
          }

          case ghidra::CPUI_CALL: {
            VA target = op.inputs[0].offset;
            const bool is_explicit_noop =
                std::find(opts.noop_vas.begin(), opts.noop_vas.end(), target) != opts.noop_vas.end();
            bool is_stack_probe = false;
            if (opts.model_stack_probes) {
              const InstructionInfo* next_insn_ptr = nullptr;
              if (i_idx + 1 < bb.instructions.size()) {
                next_insn_ptr = &bb.instructions[i_idx + 1];
              } else if (auto nb_it = cfg.blocks.find(insn_next_va);
                         nb_it != cfg.blocks.end() && !nb_it->second.instructions.empty()) {
                next_insn_ptr = &nb_it->second.instructions.front();
              }
              const bool next_is_sub_sp_ret =
                  next_insn_ptr != nullptr && next_insn_ptr->mnemonic == "sub" && next_insn_ptr->operands.size() >= 2 &&
                  next_insn_ptr->operands[0].type == "reg" && next_insn_ptr->operands[1].type == "reg" &&
                  detail::ascii_iequals(next_insn_ptr->operands[0].reg, sp_reg_name(arch_)) &&
                  detail::ascii_iequals(next_insn_ptr->operands[1].reg, ret_reg_name(arch_));
              bool has_probe_size_setup = false;
              size_t prev = std::min(i_idx, bb.instructions.size());
              while (prev-- > 0) {
                const auto& pi = bb.instructions[prev];
                if (pi.is_call || pi.is_branch) break;
                if ((pi.mnemonic == "mov" || pi.mnemonic == "movabs") && pi.operands.size() >= 2 &&
                    pi.operands[0].type == "reg" && pi.operands[1].type == "imm" &&
                    canonical_gpr(pi.operands[0].reg, arch_) == ret_reg_name(arch_)) {
                  has_probe_size_setup = (pi.operands[1].imm >= 0x1000ULL);
                  break;
                }
                bool writes_ret = false;
                for (const auto& opnd : pi.operands) {
                  if (opnd.type == "reg" && (opnd.access == "write" || opnd.access == "readwrite") &&
                      canonical_gpr(opnd.reg, arch_) == ret_reg_name(arch_)) {
                    writes_ret = true;
                    break;
                  }
                }
                if (writes_ret) break;
              }
              is_stack_probe = next_is_sub_sp_ret && has_probe_size_setup;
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
              clobber_volatile_after_call();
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
            llvm::Value* target = coerce_int(read_varnode(op.inputs[0]).val, ptr_bits);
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
            clobber_volatile_after_call();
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
            if (is_benign_pcode_userop(u_op)) {
              break;
            }
            if (try_lower_pcode_fence_userop(builder, u_op)) {
              break;
            }
            if ((u_op == "LOCK" || u_op == "UNLOCK") && atomic_plan.kind != LockedAtomicKind::None) {
              break;
            }
            if (is_fastfail_pcode_userop(u_op, op)) {
              const char* code_reg = (arch_ == Arch::X86_64) ? "RCX" : "ECX";
              llvm::Value* code_v = llvm::ConstantInt::get(iptr_ty, 0);
              if (reg_by_name.contains(code_reg)) {
                code_v = builder.CreateLoad(iptr_ty, reg_by_name[code_reg]->alloca);
              }
              emit_fastfail_intrinsic(builder, mod, arch_, code_v);
              break;
            }
            std::vector<llvm::Value*> args;
            std::vector<llvm::Type*> arg_tys;
            for (size_t k = 1; k < op.inputs.size(); ++k) {
              llvm::Value* v = read_varnode(op.inputs[k]).val;
              args.push_back(v);
              arg_tys.push_back(v->getType());
            }
            llvm::Type* rty = op.output.has_value() ? llvm::Type::getIntNTy(ctx, op.output->size * 8) : void_ty;
            auto callee = intrinsics::get_or_insert_x86_userop(mod, u_op, rty, arg_tys);
            llvm::Value* call_res = builder.CreateCall(callee, args);
            if (op.output.has_value()) {
              write_varnode(*op.output, call_res);
            }
            break;
          }

          default: {
            if (op.output.has_value() && !op.inputs.empty()) {
              llvm::SmallVector<SegVal, 4> pure_svs;
              llvm::SmallVector<llvm::Value*, 4> pure_ins;
              uint64_t aux_bytes = 0;
              if (opc == ghidra::CPUI_SUBPIECE && op.inputs.size() >= 2) {
                pure_svs.push_back(read_varnode(op.inputs[0]));
                pure_ins.push_back(pure_svs.back().val);
                aux_bytes = op.inputs[1].offset;
              } else {
                for (const auto& inp : op.inputs) {
                  pure_svs.push_back(read_varnode(inp));
                  pure_ins.push_back(pure_svs.back().val);
                }
                if (opc == ghidra::CPUI_PIECE && op.inputs.size() >= 2) {
                  aux_bytes = op.inputs[1].size;
                }
              }
              llvm::BasicBlock* before_bb = builder.GetInsertBlock();
              const size_t prev_created_sz = created_bbs.size();
              if (llvm::Value* lowered = lower_pure_pcode_op(builder, mod, op.opcode, pure_ins, op.output->size,
                                                             aux_bytes, &created_bbs)) {
                if (created_bbs.size() > prev_created_sz && builder.GetInsertBlock() != before_bb &&
                    llvm::pred_empty(builder.GetInsertBlock())) {
                  llvm::BasicBlock* dead_cont = builder.GetInsertBlock();
                  created_bbs.erase(std::remove(created_bbs.begin(), created_bbs.end(), dead_cont), created_bbs.end());
                  dead_cont->eraseFromParent();
                  builder.SetInsertPoint(before_bb);
                  break;
                }
                unsigned out_seg_as = 0;
                llvm::Value* out_seg_off = nullptr;
                if (opc == ghidra::CPUI_INT_ADD && pure_svs.size() >= 2) {
                  if (pure_svs[0].seg_as != 0 && pure_svs[1].seg_as == 0) {
                    out_seg_as = pure_svs[0].seg_as;
                    out_seg_off = builder.CreateAdd(coerce_int(pure_svs[0].seg_off, ptr_bits),
                                                    coerce_int(pure_svs[1].val, ptr_bits));
                  } else if (pure_svs[1].seg_as != 0 && pure_svs[0].seg_as == 0) {
                    out_seg_as = pure_svs[1].seg_as;
                    out_seg_off = builder.CreateAdd(coerce_int(pure_svs[1].seg_off, ptr_bits),
                                                    coerce_int(pure_svs[0].val, ptr_bits));
                  }
                } else if (opc == ghidra::CPUI_INT_SUB && pure_svs.size() >= 2 && pure_svs[0].seg_as != 0 &&
                           pure_svs[1].seg_as == 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  out_seg_off = builder.CreateSub(coerce_int(pure_svs[0].seg_off, ptr_bits),
                                                  coerce_int(pure_svs[1].val, ptr_bits));
                } else if (opc == ghidra::CPUI_PTRADD && pure_svs.size() >= 3 && pure_svs[0].seg_as != 0 &&
                           pure_svs[1].seg_as == 0) {
                  out_seg_as = pure_svs[0].seg_as;
                  llvm::Value* idx = coerce_int(pure_svs[1].val, ptr_bits);
                  llvm::Value* elem_sz = coerce_int(pure_svs[2].val, ptr_bits);
                  out_seg_off =
                      builder.CreateAdd(coerce_int(pure_svs[0].seg_off, ptr_bits), builder.CreateMul(idx, elem_sz));
                }
                write_varnode_sv(*op.output, SegVal{lowered, out_seg_as, out_seg_off});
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
      if (builder.GetInsertBlock()->getTerminator() != nullptr) break;
    }

    // Ensure basic block has a valid LLVM terminator
    if (builder.GetInsertBlock()->getTerminator() == nullptr) {
      llvm::Instruction* term = nullptr;
      VA fall_va = pblock.insns.empty() ? bb_va : (pblock.insns.back().va + pblock.insns.back().length);
      if (!pblock.insns.empty() && va_to_bb.contains(fall_va)) {
        term = builder.CreateBr(va_to_bb[fall_va]);
      } else if (!bb.successors.empty() && va_to_bb.contains(bb.successors[0])) {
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
