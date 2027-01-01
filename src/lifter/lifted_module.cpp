#include "lifter_internal.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/llvm_lifter.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DiagnosticHandler.h>
#include <llvm/IR/DiagnosticInfo.h>
#include <llvm/IR/DiagnosticPrinter.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <map>
#include <mutex>
#include <optional>
#include <set>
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
  if (auto bounds = ir::read_image_bounds(mod)) {
    image_base = bounds->first;
    image_end = bounds->second;
  }
}

void stamp_default_windows_target(llvm::Module& mod, Arch arch) {
  if (mod.getTargetTriple().empty()) {
#if LLVM_VERSION_MAJOR >= 21
    mod.setTargetTriple(llvm::Triple(lifter_detail::windows_triple(arch)));
#else
    mod.setTargetTriple(lifter_detail::windows_triple(arch));
#endif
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
#if LLVM_VERSION_MAJOR >= 21
  mod_->setTargetTriple(llvm::Triple(lifter_detail::windows_triple(arch)));
#else
  mod_->setTargetTriple(lifter_detail::windows_triple(arch));
#endif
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

namespace {

std::string format_fn_sig(const llvm::Function& f) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "cc=" << f.getCallingConv() << " ";
  f.getFunctionType()->print(os);
  return out;
}

llvm::StringRef strip_numeric_struct_suffix(llvm::StringRef name) {
  size_t dot = name.rfind('.');
  if (dot == llvm::StringRef::npos || dot + 1 >= name.size()) return name;
  for (size_t i = dot + 1; i < name.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(name[i]))) return name;
  }
  return name.take_front(dot);
}

bool types_structurally_equal_impl(const llvm::Type* a, const llvm::Type* b,
                                   std::set<std::pair<const llvm::Type*, const llvm::Type*>>& visited) {
  if (a == b) return true;
  if (!a || !b || a->getTypeID() != b->getTypeID()) return false;
  if (!visited.emplace(a, b).second) return true;

  if (const auto* sa = llvm::dyn_cast<llvm::StructType>(a)) {
    const auto* sb = llvm::cast<llvm::StructType>(b);
    if (sa->isPacked() != sb->isPacked() || sa->isOpaque() != sb->isOpaque()) return false;
    if (sa->isOpaque()) {
      return sa->hasName() && sb->hasName() &&
             strip_numeric_struct_suffix(sa->getName()) == strip_numeric_struct_suffix(sb->getName());
    }
    if (sa->getNumElements() != sb->getNumElements()) return false;
    for (unsigned i = 0; i < sa->getNumElements(); ++i) {
      if (!types_structurally_equal_impl(sa->getElementType(i), sb->getElementType(i), visited)) return false;
    }
    return true;
  }
  if (const auto* aa = llvm::dyn_cast<llvm::ArrayType>(a)) {
    const auto* ab = llvm::cast<llvm::ArrayType>(b);
    return aa->getNumElements() == ab->getNumElements() &&
           types_structurally_equal_impl(aa->getElementType(), ab->getElementType(), visited);
  }
  if (const auto* va = llvm::dyn_cast<llvm::VectorType>(a)) {
    const auto* vb = llvm::cast<llvm::VectorType>(b);
    return va->getElementCount() == vb->getElementCount() &&
           types_structurally_equal_impl(va->getElementType(), vb->getElementType(), visited);
  }
  if (const auto* pa = llvm::dyn_cast<llvm::PointerType>(a)) {
    return pa->getAddressSpace() == llvm::cast<llvm::PointerType>(b)->getAddressSpace();
  }
  if (const auto* fa = llvm::dyn_cast<llvm::FunctionType>(a)) {
    const auto* fb = llvm::cast<llvm::FunctionType>(b);
    if (fa->isVarArg() != fb->isVarArg() || fa->getNumParams() != fb->getNumParams()) return false;
    if (!types_structurally_equal_impl(fa->getReturnType(), fb->getReturnType(), visited)) return false;
    for (unsigned i = 0; i < fa->getNumParams(); ++i) {
      if (!types_structurally_equal_impl(fa->getParamType(i), fb->getParamType(i), visited)) return false;
    }
    return true;
  }
  return false;
}

bool types_structurally_equal(const llvm::Type* a, const llvm::Type* b) {
  std::set<std::pair<const llvm::Type*, const llvm::Type*>> visited;
  return types_structurally_equal_impl(a, b, visited);
}

bool abi_attr_sets_match(const llvm::AttributeSet& a, const llvm::AttributeSet& b,
                         llvm::ArrayRef<llvm::Attribute::AttrKind> kinds) {
  for (llvm::Attribute::AttrKind k : kinds) {
    if (a.hasAttribute(k) != b.hasAttribute(k)) return false;
    if (!a.hasAttribute(k)) continue;
    llvm::Attribute aa = a.getAttribute(k);
    llvm::Attribute ba = b.getAttribute(k);
    if (aa.isTypeAttribute() && ba.isTypeAttribute()) {
      if (!types_structurally_equal(aa.getValueAsType(), ba.getValueAsType())) return false;
    } else if (aa != ba) {
      return false;
    }
  }
  return true;
}

void validate_fn_compatibility(const llvm::Function& a, const llvm::Function& b) {
  if (!types_structurally_equal(a.getFunctionType(), b.getFunctionType())) {
    throw std::runtime_error("LiftedModule::link: signature mismatch for '@" + a.getName().str() +
                             "': destination has (" + format_fn_sig(a) + "), source has (" + format_fn_sig(b) + ")");
  }
  if (a.getCallingConv() != b.getCallingConv()) {
    throw std::runtime_error("LiftedModule::link: calling convention mismatch for '@" + a.getName().str() +
                             "': destination has (" + format_fn_sig(a) + "), source has (" + format_fn_sig(b) + ")");
  }
  if (a.getAddressSpace() != b.getAddressSpace()) {
    throw std::runtime_error("LiftedModule::link: program address space mismatch for '@" + a.getName().str() + "'");
  }
  const llvm::AttributeList a_attrs = a.getAttributes();
  const llvm::AttributeList b_attrs = b.getAttributes();
  if (!abi_attr_sets_match(a_attrs.getRetAttrs(), b_attrs.getRetAttrs(), ir::kAbiRetAttrs)) {
    throw std::runtime_error("LiftedModule::link: ABI return attribute mismatch for '@" + a.getName().str() + "'");
  }
  for (unsigned i = 0; i < a.arg_size(); ++i) {
    if (!abi_attr_sets_match(a_attrs.getParamAttrs(i), b_attrs.getParamAttrs(i), ir::kAbiParamAttrs)) {
      throw std::runtime_error("LiftedModule::link: ABI parameter attribute mismatch on parameter " +
                               std::to_string(i) + " of '@" + a.getName().str() + "'");
    }
  }
}

template <typename Fn>
void for_each_extern_sym(const llvm::Module& mod, Fn&& cb) {
  if (auto* nmd = mod.getNamedMetadata(intrinsics::kMdExternSyms)) {
    for (unsigned i = 0; i < nmd->getNumOperands(); ++i) {
      const llvm::MDNode* node = nmd->getOperand(i);
      if (!node || node->getNumOperands() < 2) continue;
      auto* sym_md = llvm::dyn_cast<llvm::MDString>(node->getOperand(0));
      auto* va_md = llvm::dyn_cast<llvm::ConstantAsMetadata>(node->getOperand(1));
      if (!sym_md || !va_md) continue;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(va_md->getValue()); ci && ci->getValue().getActiveBits() <= 64) {
        cb(sym_md->getString(), ci->getZExtValue());
      }
    }
  }
}

void materialize_local_frame_metadata(llvm::Module& mod) {
  auto* nmd = mod.getNamedMetadata(intrinsics::kMdLocalFrame);
  if (!nmd) return;
  if (nmd->getNumOperands() > 0) {
    llvm::MDNode* mod_md = nmd->getOperand(0);
    const unsigned md_kind = mod.getContext().getMDKindID(intrinsics::kMdLocalFrame);
    for (llvm::Function& f : mod) {
      if (!f.isDeclaration() && !f.empty() && f.getMetadata(md_kind) == nullptr) {
        f.setMetadata(md_kind, mod_md);
      }
    }
  }
  mod.eraseNamedMetadata(nmd);
}

struct LinkDiagCapture final : llvm::DiagnosticHandler {
  std::string messages;
  bool handleDiagnostics(const llvm::DiagnosticInfo& di) override {
    if (di.getSeverity() == llvm::DS_Error || di.getSeverity() == llvm::DS_Warning) {
      if (!messages.empty()) messages += "; ";
      llvm::raw_string_ostream os(messages);
      llvm::DiagnosticPrinterRawOStream dp(os);
      di.print(dp);
    }
    return true;
  }
};

}  // namespace

void LiftedModule::link(const LiftedModule& other, bool internalize, bool always_inline) {
  if (arch_ != other.arch_) {
    throw std::invalid_argument(std::string("LiftedModule::link: architecture mismatch (destination is ") +
                                (arch_ == Arch::X86_64 ? "x86_64" : "x86") + ", source is " +
                                (other.arch_ == Arch::X86_64 ? "x86_64" : "x86") + ")");
  }
  if (!mod_ || !other.mod_) {
    throw std::runtime_error("LiftedModule::link: cannot link null llvm::Module");
  }

  // Parse `other` into `*ctx_` first so all type/symbol validation runs before mutating `*mod_`.
  const auto src_bc = other.to_bitcode();
  auto parsed = llvm::parseBitcodeFile(
      llvm::MemoryBufferRef(llvm::StringRef(reinterpret_cast<const char*>(src_bc.data()), src_bc.size()),
                            other.mod_->getModuleIdentifier()),
      *ctx_);
  if (!parsed) {
    throw std::runtime_error("LiftedModule::link: failed to parse source bitcode: " +
                             llvm::toString(parsed.takeError()));
  }
  std::unique_ptr<llvm::Module> src_mod = std::move(*parsed);
  stamp_default_windows_target(*src_mod, arch_);

  const llvm::DataLayout& dst_dl = mod_->getDataLayout();
  const llvm::DataLayout& src_dl = src_mod->getDataLayout();
  if (dst_dl.getPointerSizeInBits(0) != src_dl.getPointerSizeInBits(0) ||
      dst_dl.getPointerSizeInBits(kTargetAS) != src_dl.getPointerSizeInBits(kTargetAS)) {
    throw std::runtime_error("LiftedModule::link: incompatible pointer size in DataLayout");
  }

  // Pre-link validation: functions, globals, aliases, ifuncs, and `!karyo.extern_syms`.
  std::unordered_set<std::string> dst_defined_names;
  for (const llvm::Function& f : *mod_) {
    if (!f.isDeclaration()) {
      dst_defined_names.insert(f.getName().str());
    }
  }

  std::vector<std::string> src_defined_names;
  for (const llvm::Function& sf : *src_mod) {
    const llvm::StringRef name = sf.getName();
    if (!sf.isDeclaration()) {
      if (name.empty()) {
        throw std::runtime_error("LiftedModule::link: source module contains an anonymous defined function");
      }
      if (dst_defined_names.contains(name.str())) {
        throw std::runtime_error("LiftedModule::link: duplicate function definition '@" + name.str() + "'");
      }
      src_defined_names.push_back(name.str());
    }
    if (!name.empty()) {
      if (const llvm::GlobalValue* dgv = mod_->getNamedValue(name)) {
        const auto* df = llvm::dyn_cast<llvm::Function>(dgv);
        if (!df) {
          throw std::runtime_error("LiftedModule::link: symbol kind conflict for '@" + name.str() +
                                   "' (function vs non-function global)");
        }
        validate_fn_compatibility(*df, sf);
        if (!sf.isDeclaration() && sf.hasLocalLinkage()) {
          throw std::runtime_error("LiftedModule::link: source function '@" + name.str() +
                                   "' has local linkage and cannot satisfy declaration in destination module");
        }
        if (sf.isDeclaration() && !df->isDeclaration() && df->hasLocalLinkage()) {
          throw std::runtime_error("LiftedModule::link: destination function '@" + name.str() +
                                   "' has local linkage and cannot satisfy declaration in source module");
        }
      }
    }
  }

  for (const llvm::GlobalVariable& sg : src_mod->globals()) {
    const llvm::StringRef name = sg.getName();
    if (name.empty()) continue;
    const llvm::GlobalValue* dgv = mod_->getNamedValue(name);
    if (!dgv) continue;
    const auto* dg = llvm::dyn_cast<llvm::GlobalVariable>(dgv);
    if (!dg) {
      if (!sg.hasLocalLinkage() && !dgv->hasLocalLinkage()) {
        throw std::runtime_error("LiftedModule::link: symbol kind conflict for '@" + name.str() + "'");
      }
      continue;
    }
    if (!sg.hasLocalLinkage() && !dg->hasLocalLinkage()) {
      if (!sg.isDeclaration() && !dg->isDeclaration() && !sg.isWeakForLinker() && !dg->isWeakForLinker()) {
        throw std::runtime_error("LiftedModule::link: duplicate global variable definition '@" + name.str() + "'");
      }
      if (sg.getAddressSpace() != dg->getAddressSpace()) {
        throw std::runtime_error("LiftedModule::link: address space mismatch for global '@" + name.str() + "'");
      }
    }
  }

  for (const llvm::GlobalAlias& sa : src_mod->aliases()) {
    const llvm::StringRef name = sa.getName();
    if (name.empty()) continue;
    const llvm::GlobalValue* dgv = mod_->getNamedValue(name);
    if (!dgv) continue;
    if (!sa.hasLocalLinkage() && !dgv->hasLocalLinkage()) {
      if (!dgv->isDeclaration() && !sa.isWeakForLinker() && !dgv->isWeakForLinker()) {
        throw std::runtime_error("LiftedModule::link: duplicate alias/symbol definition '@" + name.str() + "'");
      }
      if (sa.getAddressSpace() != dgv->getAddressSpace()) {
        throw std::runtime_error("LiftedModule::link: address space mismatch for alias '@" + name.str() + "'");
      }
      if (const auto* df = llvm::dyn_cast<llvm::Function>(dgv)) {
        const auto* aliasee_fn = llvm::dyn_cast_or_null<llvm::Function>(sa.getAliaseeObject());
        if (!aliasee_fn || !types_structurally_equal(df->getValueType(), sa.getValueType())) {
          throw std::runtime_error("LiftedModule::link: alias '@" + name.str() +
                                   "' does not target a compatible function for destination declaration");
        }
        validate_fn_compatibility(*df, *aliasee_fn);
      } else if (llvm::isa<llvm::GlobalVariable>(dgv)) {
        if (llvm::isa_and_nonnull<llvm::Function>(sa.getAliaseeObject())) {
          throw std::runtime_error("LiftedModule::link: alias '@" + name.str() +
                                   "' targets a function, conflicting with destination global variable");
        }
      }
    }
  }

  for (const llvm::GlobalIFunc& si : src_mod->ifuncs()) {
    const llvm::StringRef name = si.getName();
    if (name.empty()) continue;
    const llvm::GlobalValue* dgv = mod_->getNamedValue(name);
    if (!dgv) continue;
    if (!si.hasLocalLinkage() && !dgv->hasLocalLinkage()) {
      if (!dgv->isDeclaration() && !si.isWeakForLinker() && !dgv->isWeakForLinker()) {
        throw std::runtime_error("LiftedModule::link: duplicate ifunc/symbol definition '@" + name.str() + "'");
      }
      if (si.getAddressSpace() != dgv->getAddressSpace()) {
        throw std::runtime_error("LiftedModule::link: address space mismatch for ifunc '@" + name.str() + "'");
      }
      if (const auto* df = llvm::dyn_cast<llvm::Function>(dgv)) {
        if (!types_structurally_equal(df->getValueType(), si.getValueType())) {
          throw std::runtime_error("LiftedModule::link: ifunc '@" + name.str() +
                                   "' type does not match destination function declaration");
        }
      } else if (!llvm::isa<llvm::GlobalIFunc>(dgv)) {
        throw std::runtime_error("LiftedModule::link: symbol kind conflict for ifunc '@" + name.str() + "'");
      }
    }
  }

  // Merge `!karyo.extern_syms` keyed by `\x01`-normalized symbol name so conflicting mangled/unmangled bindings fail.
  std::map<std::string, std::pair<std::string, VA>> merged_extern_syms;
  auto collect_extern_syms = [&](const llvm::Module& m) {
    for_each_extern_sym(m, [&](llvm::StringRef sym, VA va) {
      const std::string norm = ir::normalize_extern_sym_name(sym).str();
      auto [it, inserted] = merged_extern_syms.emplace(norm, std::make_pair(sym.str(), va));
      if (!inserted && it->second.second != va) {
        throw std::runtime_error("LiftedModule::link: conflicting !karyo.extern_syms VA for '@" + norm + "'");
      }
    });
  };
  collect_extern_syms(*mod_);
  collect_extern_syms(*src_mod);

  VA dst_lo = image_base_;
  VA dst_hi = image_end_;
  if (dst_hi <= dst_lo) {
    restore_image_bounds_from_metadata(*mod_, dst_lo, dst_hi);
  }
  VA src_lo = other.image_base_;
  VA src_hi = other.image_end_;
  if (src_hi <= src_lo) {
    restore_image_bounds_from_metadata(*src_mod, src_lo, src_hi);
  }
  VA merged_lo = 0;
  VA merged_hi = 0;
  if (dst_hi > dst_lo && src_hi > src_lo) {
    merged_lo = std::min(dst_lo, src_lo);
    merged_hi = std::max(dst_hi, src_hi);
  } else if (dst_hi > dst_lo) {
    merged_lo = dst_lo;
    merged_hi = dst_hi;
  } else if (src_hi > src_lo) {
    merged_lo = src_lo;
    merged_hi = src_hi;
  }

  // Snapshot destination state before any mutation for strong exception safety.
  const auto backup_bc = to_bitcode();
  const std::string saved_func_name = func_name_;
  const VA saved_image_base = image_base_;
  const VA saved_image_end = image_end_;
  auto rollback = [&]() {
    func_name_ = saved_func_name;
    image_base_ = saved_image_base;
    image_end_ = saved_image_end;
    restore_from_bitcode(backup_bc);
  };

  // Preserve per-function `!karyo.local_frame` metadata cleanly without module-level collisions.
  materialize_local_frame_metadata(*mod_);
  materialize_local_frame_metadata(*src_mod);

  // Preserve preview-stubbed, trace-slice, and relocatable image-VA metadata across linking.
  const bool merged_preview_stubbed = (mod_->getNamedMetadata(intrinsics::kMdPreviewStubbed) != nullptr) ||
                                      (src_mod->getNamedMetadata(intrinsics::kMdPreviewStubbed) != nullptr);
  const bool merged_trace_slice = (mod_->getNamedMetadata(intrinsics::kMdTraceSlice) != nullptr) ||
                                  (src_mod->getNamedMetadata(intrinsics::kMdTraceSlice) != nullptr);
  std::vector<VA> merged_reloc_vas = reloc_vas();
  {
    auto other_relocs = other.reloc_vas();
    merged_reloc_vas.insert(merged_reloc_vas.end(), other_relocs.begin(), other_relocs.end());
  }

  // Clear named metadata that will be re-emitted deduplicated after linking.
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdExternSyms)) mod_->eraseNamedMetadata(nmd);
  if (auto* nmd = src_mod->getNamedMetadata(intrinsics::kMdExternSyms)) src_mod->eraseNamedMetadata(nmd);
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdImageBounds)) mod_->eraseNamedMetadata(nmd);
  if (auto* nmd = src_mod->getNamedMetadata(intrinsics::kMdImageBounds)) src_mod->eraseNamedMetadata(nmd);
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdRelocVas)) mod_->eraseNamedMetadata(nmd);
  if (auto* nmd = src_mod->getNamedMetadata(intrinsics::kMdRelocVas)) src_mod->eraseNamedMetadata(nmd);
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdPreviewStubbed)) mod_->eraseNamedMetadata(nmd);
  if (auto* nmd = src_mod->getNamedMetadata(intrinsics::kMdPreviewStubbed)) src_mod->eraseNamedMetadata(nmd);
  if (auto* nmd = mod_->getNamedMetadata(intrinsics::kMdTraceSlice)) mod_->eraseNamedMetadata(nmd);
  if (auto* nmd = src_mod->getNamedMetadata(intrinsics::kMdTraceSlice)) src_mod->eraseNamedMetadata(nmd);

  // Keep destination's primary entry function uniquely marked when destination already has definitions.
  if (!dst_defined_names.empty()) {
    for (llvm::Function& sf : *src_mod) {
      if (!sf.isDeclaration() && sf.hasFnAttribute(intrinsics::kAttrEntryFunc)) {
        sf.removeFnAttr(intrinsics::kAttrEntryFunc);
      }
    }
  }

  std::string link_diag;
  bool link_failed = false;
  {
    auto diag_cap = std::make_unique<LinkDiagCapture>();
    LinkDiagCapture* diag_ptr = diag_cap.get();
    auto prev_handler = ctx_->getDiagnosticHandler();
    ctx_->setDiagnosticHandler(std::move(diag_cap));
    link_failed = llvm::Linker::linkModules(*mod_, std::move(src_mod));
    link_diag = diag_ptr->messages;
    ctx_->setDiagnosticHandler(std::move(prev_handler));
  }
  if (link_failed) {
    rollback();
    throw std::runtime_error("LiftedModule::link: llvm::Linker::linkModules failed" +
                             (link_diag.empty() ? "" : (": " + link_diag)));
  }

  // Apply `internalize` and `always_inline` AFTER linking so external declarations in `*mod_`
  // resolve cleanly against the newly linked definitions rather than getting renamed.
  for (const std::string& name : src_defined_names) {
    llvm::Function* fn = mod_->getFunction(name);
    if (!fn || fn->isDeclaration()) {
      rollback();
      throw std::runtime_error("LiftedModule::link: expected linked definition '@" + name + "' was not materialized");
    }
    if (internalize) {
      fn->setDLLStorageClass(llvm::GlobalValue::DefaultStorageClass);
      fn->setVisibility(llvm::GlobalValue::DefaultVisibility);
      fn->setComdat(nullptr);
      fn->setLinkage(llvm::GlobalValue::InternalLinkage);
    }
    if (always_inline) {
      fn->removeFnAttr(llvm::Attribute::NoInline);
      fn->removeFnAttr(llvm::Attribute::OptimizeNone);
      fn->addFnAttr(llvm::Attribute::AlwaysInline);
    }
  }

  // If destination had no defined functions before linking, update `func_name_` to the linked entry function.
  if (dst_defined_names.empty() && !src_defined_names.empty()) {
    std::string chosen;
    for (const std::string& name : src_defined_names) {
      if (const llvm::Function* fn = mod_->getFunction(name);
          fn && !fn->isDeclaration() && fn->hasFnAttribute(intrinsics::kAttrEntryFunc)) {
        chosen = name;
        break;
      }
    }
    if (chosen.empty() && !other.func_name_.empty()) {
      if (const llvm::Function* fn = mod_->getFunction(other.func_name_); fn && !fn->isDeclaration()) {
        chosen = other.func_name_;
      }
    }
    func_name_ = chosen.empty() ? src_defined_names.front() : chosen;
  }

  // Re-emit deduplicated `!karyo.extern_syms` containing only symbols that remain declarations.
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  llvm::NamedMDNode* out_extern_nmd = nullptr;
  for (const auto& [norm, sym_va] : merged_extern_syms) {
    const std::string& sym = sym_va.first;
    const VA va = sym_va.second;
    const llvm::GlobalValue* gv = mod_->getNamedValue(sym);
    if (!gv) gv = mod_->getNamedValue(norm);
    if (!gv) gv = mod_->getNamedValue("\x01" + norm);
    if (!gv || !gv->isDeclaration()) continue;
    if (!out_extern_nmd) {
      out_extern_nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdExternSyms);
    }
    out_extern_nmd->addOperand(llvm::MDNode::get(
        *ctx_, {llvm::MDString::get(*ctx_, sym), llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))}));
  }

  if (merged_preview_stubbed) {
    auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdPreviewStubbed);
    nmd->addOperand(llvm::MDNode::get(*ctx_, {llvm::MDString::get(*ctx_, "preview_only")}));
  }
  if (merged_trace_slice) {
    auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdTraceSlice);
    nmd->addOperand(llvm::MDNode::get(*ctx_, {llvm::MDString::get(*ctx_, "single_trace")}));
  }

  if (merged_hi > merged_lo) {
    set_image_bounds(merged_lo, merged_hi);
  } else {
    image_base_ = 0;
    image_end_ = 0;
  }
  if (!merged_reloc_vas.empty()) {
    add_reloc_vas(merged_reloc_vas);
  }

  std::string verify_err;
  if (!verify(&verify_err)) {
    rollback();
    throw std::runtime_error("LiftedModule::link: linked module failed verification: " + verify_err);
  }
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

std::unique_ptr<LiftedModule> LiftedModule::from_ir_like(const LiftedModule& orig, const std::string& ir_text) {
  auto mod = from_ir(ir_text, orig.arch_, orig.entry_va_);
  if (mod->image_end_ <= mod->image_base_ && orig.image_end_ > orig.image_base_) {
    mod->set_image_bounds(orig.image_base_, orig.image_end_);
  }
  if (orig.mod_ && orig.mod_->getNamedMetadata(intrinsics::kMdPreviewStubbed) != nullptr &&
      mod->mod_->getNamedMetadata(intrinsics::kMdPreviewStubbed) == nullptr) {
    auto* nmd = mod->mod_->getOrInsertNamedMetadata(intrinsics::kMdPreviewStubbed);
    nmd->addOperand(llvm::MDNode::get(*mod->ctx_, {llvm::MDString::get(*mod->ctx_, "preview_only")}));
  }
  if (orig.mod_ && orig.mod_->getNamedMetadata(intrinsics::kMdTraceSlice) != nullptr &&
      mod->mod_->getNamedMetadata(intrinsics::kMdTraceSlice) == nullptr) {
    auto* nmd = mod->mod_->getOrInsertNamedMetadata(intrinsics::kMdTraceSlice);
    nmd->addOperand(llvm::MDNode::get(*mod->ctx_, {llvm::MDString::get(*mod->ctx_, "single_trace")}));
  }
  if (auto rvas = orig.reloc_vas(); !rvas.empty()) {
    mod->add_reloc_vas(rvas);
  }
  return mod;
}

void LiftedModule::add_reloc_vas(const std::vector<VA>& vas) {
  if (!mod_ || vas.empty()) return;
  std::vector<VA> merged = reloc_vas();
  merged.insert(merged.end(), vas.begin(), vas.end());
  std::sort(merged.begin(), merged.end());
  merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
  if (auto* old = mod_->getNamedMetadata(intrinsics::kMdRelocVas)) {
    mod_->eraseNamedMetadata(old);
  }
  auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
  llvm::SmallVector<llvm::Metadata*, 16> ops;
  ops.reserve(merged.size());
  for (VA va : merged) {
    ops.push_back(llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va)));
  }
  auto* nmd = mod_->getOrInsertNamedMetadata(intrinsics::kMdRelocVas);
  nmd->addOperand(llvm::MDNode::get(*ctx_, ops));
}

std::vector<VA> LiftedModule::reloc_vas() const {
  std::vector<VA> out;
  if (!mod_) return out;
  const auto* nmd = mod_->getNamedMetadata(intrinsics::kMdRelocVas);
  if (!nmd) return out;
  for (unsigned i = 0; i < nmd->getNumOperands(); ++i) {
    const llvm::MDNode* md = nmd->getOperand(i);
    if (!md) continue;
    for (unsigned j = 0; j < md->getNumOperands(); ++j) {
      if (const auto* cm = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(j))) {
        if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cm->getValue())) {
          out.push_back(ci->getZExtValue());
        }
      }
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

bool LiftedModule::is_trace_slice() const {
  return mod_ && mod_->getNamedMetadata(intrinsics::kMdTraceSlice) != nullptr;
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
  for_each_extern_sym(*mod_, [&](llvm::StringRef sym, VA va) { out[sym.str()] = va; });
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

uint32_t LiftedModule::compact_stack_frame() {
  uint32_t count = passes::compact_stack_frame(*mod_, arch_);
  if (count > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after compact_stack_frame: " + err);
    }
  }
  return count;
}

uint32_t LiftedModule::stub_open_sites_for_preview(bool zero_clobber_regs) {
  uint32_t count = passes::stub_open_sites_for_preview(*mod_, zero_clobber_regs);
  if (count > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after stub_open_sites_for_preview: " + err);
    }
  }
  return count;
}

namespace {

llvm::Function* find_primary_defined_function(llvm::Module& mod, const std::string& func_name) {
  if (!func_name.empty()) {
    if (llvm::Function* f = mod.getFunction(func_name); f && !f->isDeclaration() && !f->empty()) {
      return f;
    }
  }
  for (llvm::Function& f : mod) {
    if (!f.isDeclaration() && !f.empty() && f.hasFnAttribute(intrinsics::kAttrEntryFunc)) {
      return &f;
    }
  }
  for (llvm::Function& f : mod) {
    if (!f.isDeclaration() && !f.empty()) {
      return &f;
    }
  }
  return nullptr;
}

}  // namespace

void LiftedModule::set_param_range(uint32_t arg_index, uint64_t lo, uint64_t hi) {
  if (!mod_) {
    throw std::runtime_error("LiftedModule::set_param_range: null llvm::Module");
  }
  llvm::Function* target_fn = find_primary_defined_function(*mod_, func_name_);
  if (!target_fn) {
    throw std::invalid_argument("LiftedModule::set_param_range: module has no non-empty defined function");
  }
  if (arg_index >= target_fn->arg_size()) {
    throw std::invalid_argument("LiftedModule::set_param_range: arg_index " + std::to_string(arg_index) +
                                " out of range (function has " + std::to_string(target_fn->arg_size()) + " args)");
  }
  auto* ity = llvm::dyn_cast<llvm::IntegerType>(target_fn->getArg(arg_index)->getType());
  if (!ity || ity->getBitWidth() == 0 || ity->getBitWidth() > 64) {
    throw std::invalid_argument("LiftedModule::set_param_range: parameter " + std::to_string(arg_index) +
                                " must be an integer type of width 1..64");
  }
  const unsigned bits = ity->getBitWidth();
  if (bits < 64) {
    const uint64_t limit = uint64_t{1} << bits;
    if (lo >= limit || hi >= limit) {
      throw std::invalid_argument("LiftedModule::set_param_range: range bounds exceed i" + std::to_string(bits) +
                                  " width");
    }
  }
  const llvm::APInt lo_ap(bits, lo);
  const llvm::APInt hi_ap(bits, hi);
  if (lo_ap == hi_ap) {
    throw std::invalid_argument("LiftedModule::set_param_range: range must be non-empty and non-full (lo != hi)");
  }
  const bool had_prev_range = target_fn->hasParamAttribute(arg_index, llvm::Attribute::Range);
  llvm::Attribute prev_range;
  if (had_prev_range) {
    prev_range = target_fn->getAttributes().getParamAttr(arg_index, llvm::Attribute::Range);
  }
  target_fn->removeParamAttr(arg_index, llvm::Attribute::Range);
  target_fn->addParamAttr(arg_index,
                          llvm::Attribute::get(*ctx_, llvm::Attribute::Range, llvm::ConstantRange(lo_ap, hi_ap)));
  std::string err;
  if (!verify(&err)) {
    target_fn->removeParamAttr(arg_index, llvm::Attribute::Range);
    if (had_prev_range) {
      target_fn->addParamAttr(arg_index, prev_range);
    }
    throw std::runtime_error("IR verification failed after set_param_range: " + err);
  }
}

std::unique_ptr<LiftedModule> LiftedModule::extract_region(const std::vector<std::string>& block_names,
                                                           const std::string& entry_block,
                                                           bool capture_live_outs) const {
  if (!mod_) {
    throw std::runtime_error("LiftedModule::extract_region: null llvm::Module");
  }
  const llvm::Function* target_fn = find_primary_defined_function(*mod_, func_name_);
  if (!target_fn) {
    throw std::invalid_argument("LiftedModule::extract_region: module has no non-empty defined function");
  }
  passes::RegionSliceOptions opts;
  opts.capture_live_outs = capture_live_outs;
  passes::RegionSliceResult res = passes::extract_block_region(*target_fn, arch_, entry_va_, image_base_, image_end_,
                                                               block_names, entry_block, opts);
  return std::move(res.module);
}

uint32_t LiftedModule::prove_loop_invariants(const std::string& pipeline, const OverlayMap* overlay,
                                             uint32_t max_loop_blocks, uint32_t max_iters) {
  if (!mod_) {
    throw std::runtime_error("LiftedModule::prove_loop_invariants: null llvm::Module");
  }
  passes::LoopInvariantOptions opts;
  opts.probe_pipeline = pipeline;
  opts.max_loop_blocks = max_loop_blocks;
  opts.max_iters = max_iters;
  uint32_t count = passes::prove_loop_invariants(*mod_, arch_, overlay, opts);
  if (count > 0) {
    std::string err;
    if (!verify(&err)) {
      throw std::runtime_error("IR verification failed after prove_loop_invariants: " + err);
    }
  }
  return count;
}

}  // namespace karyo
