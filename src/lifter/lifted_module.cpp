#include "lifter_internal.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace karyo::lifter_detail {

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

}  // namespace karyo::lifter_detail

namespace karyo {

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

void stamp_default_windows_target(llvm::Module& mod, Arch arch) {
  if (mod.getTargetTriple().empty()) {
    mod.setTargetTriple(lifter_detail::windows_triple(arch));
  }
  if (mod.getDataLayoutStr().empty()) {
    mod.setDataLayout(lifter_detail::windows_datalayout(arch));
  }
}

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

LiftedModule::LiftedModule(Arch arch, std::string func_name, VA entry_va)
    : arch_(arch),
      func_name_(std::move(func_name)),
      entry_va_(entry_va),
      ctx_(std::make_unique<llvm::LLVMContext>()),
      mod_(std::make_unique<llvm::Module>("karyo_" + func_name_, *ctx_)) {
  mod_->setTargetTriple(lifter_detail::windows_triple(arch));
  mod_->setDataLayout(lifter_detail::windows_datalayout(arch));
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

std::unique_ptr<LiftedModule> LiftedModule::clone() const {
  if (!mod_) {
    throw std::runtime_error("Cannot clone LiftedModule with null llvm::Module");
  }
  llvm::SmallVector<char, 0> buf;
  llvm::raw_svector_ostream os(buf);
  llvm::WriteBitcodeToFile(*mod_, os);
  auto out = std::make_unique<LiftedModule>(arch_, func_name_, entry_va_);
  auto parsed = llvm::parseBitcodeFile(
      llvm::MemoryBufferRef(llvm::StringRef(buf.data(), buf.size()), mod_->getModuleIdentifier()), *out->ctx_);
  if (!parsed) {
    std::string err = llvm::toString(parsed.takeError());
    throw std::runtime_error("Failed to clone LLVM module via bitcode round-trip: " + err);
  }
  out->mod_ = std::move(*parsed);
  stamp_default_windows_target(*out->mod_, arch_);
  out->arch_ = arch_;
  out->func_name_ = func_name_;
  out->entry_va_ = entry_va_;
  out->image_base_ = image_base_;
  out->image_end_ = image_end_;
  return out;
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
  stamp_default_windows_target(*lm->mod_, arch);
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
  stamp_default_windows_target(*lm->mod_, arch);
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

}  // namespace karyo
