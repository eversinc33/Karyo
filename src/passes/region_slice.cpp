#include "cfg_rewrite.hpp"
#include "region_slice_internal.hpp"

#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/llvm_passes.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalAlias.h>
#include <llvm/IR/GlobalIFunc.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/ModRef.h>
#include <llvm/Support/raw_ostream.h>

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace karyo::passes {

namespace {

bool constant_contains_module_ref(const llvm::Constant* root) {
  if (!root) return false;
  llvm::SmallVector<const llvm::Constant*, 16> work{root};
  llvm::SmallPtrSet<const llvm::Constant*, 32> visited;
  visited.insert(root);
  constexpr size_t kMaxConstNodes = 256;

  while (!work.empty()) {
    const llvm::Constant* cur = work.pop_back_val();
    if (llvm::isa<llvm::GlobalValue>(cur) || llvm::isa<llvm::BlockAddress>(cur)) {
      return true;
    }
    for (const llvm::Use& op : cur->operands()) {
      const auto* sub = llvm::dyn_cast<llvm::Constant>(op.get());
      if (!sub) continue;
      if (visited.insert(sub).second) {
        if (visited.size() > kMaxConstNodes) return true;
        work.push_back(sub);
      }
    }
  }
  return false;
}

bool md_contains_unsafe_ref(const llvm::Metadata* root) {
  if (!root) return false;
  llvm::SmallVector<const llvm::Metadata*, 16> work{root};
  llvm::SmallPtrSet<const llvm::Metadata*, 32> visited;
  visited.insert(root);
  constexpr size_t kMaxMdNodes = 256;

  while (!work.empty()) {
    const llvm::Metadata* cur = work.pop_back_val();
    if (llvm::isa<llvm::DINode>(cur) || llvm::isa<llvm::LocalAsMetadata>(cur)) {
      return true;
    }
    if (const auto* cam = llvm::dyn_cast<llvm::ConstantAsMetadata>(cur)) {
      if (constant_contains_module_ref(cam->getValue())) {
        return true;
      }
      continue;
    }
    if (const auto* node = llvm::dyn_cast<llvm::MDNode>(cur)) {
      for (const llvm::MDOperand& op : node->operands()) {
        const llvm::Metadata* sub = op.get();
        if (!sub) continue;
        if (visited.insert(sub).second) {
          if (visited.size() > kMaxMdNodes) return true;
          work.push_back(sub);
        }
      }
    }
  }
  return false;
}

void sanitize_cloned_instruction_metadata(llvm::Instruction* inst) {
  inst->setDebugLoc(llvm::DebugLoc());
  inst->dropDbgRecords();
  llvm::SmallVector<std::pair<unsigned, llvm::MDNode*>, 8> mds;
  inst->getAllMetadata(mds);
  for (const auto& [kind, node] : mds) {
    if (kind == llvm::LLVMContext::MD_dbg || kind == llvm::LLVMContext::MD_DIAssignID || md_contains_unsafe_ref(node)) {
      inst->setMetadata(kind, nullptr);
    }
  }
}

void copy_safe_metadata(const llvm::Instruction& src, llvm::Instruction* dst) {
  llvm::SmallVector<std::pair<unsigned, llvm::MDNode*>, 8> mds;
  src.getAllMetadata(mds);
  for (const auto& [kind, node] : mds) {
    if (kind == llvm::LLVMContext::MD_dbg || kind == llvm::LLVMContext::MD_DIAssignID || md_contains_unsafe_ref(node)) {
      continue;
    }
    dst->setMetadata(kind, node);
  }
}

void collect_constant_globals(const llvm::Constant* c, llvm::DenseSet<const llvm::Constant*>& visited,
                              std::vector<const llvm::GlobalValue*>& globals_out,
                              llvm::DenseSet<const llvm::GlobalValue*>& globals_seen) {
  if (!c) return;
  if (llvm::isa<llvm::BlockAddress>(c)) {
    throw std::invalid_argument("extract_block_region: BlockAddress constants are not supported in region slicing");
  }
  if (const auto* gv = llvm::dyn_cast<llvm::GlobalValue>(c)) {
    if (globals_seen.insert(gv).second) {
      globals_out.push_back(gv);
    }
    return;
  }
  if (c->getNumOperands() == 0) return;
  if (!visited.insert(c).second) return;

  if (const auto* dso = llvm::dyn_cast<llvm::DSOLocalEquivalent>(c)) {
    collect_constant_globals(dso->getGlobalValue(), visited, globals_out, globals_seen);
    return;
  }
  if (const auto* nocfi = llvm::dyn_cast<llvm::NoCFIValue>(c)) {
    collect_constant_globals(nocfi->getGlobalValue(), visited, globals_out, globals_seen);
    return;
  }
  if (!llvm::isa<llvm::ConstantExpr>(c) && !llvm::isa<llvm::ConstantArray>(c) && !llvm::isa<llvm::ConstantStruct>(c) &&
      !llvm::isa<llvm::ConstantVector>(c)) {
    throw std::invalid_argument("extract_block_region: unsupported compound Constant in region");
  }
  for (const llvm::Use& op : c->operands()) {
    const auto* sub = llvm::dyn_cast<llvm::Constant>(op.get());
    if (!sub) {
      throw std::invalid_argument("extract_block_region: unexpected non-Constant operand inside Constant");
    }
    collect_constant_globals(sub, visited, globals_out, globals_seen);
  }
}

llvm::Constant* remap_constant(const llvm::Constant* c,
                               const llvm::DenseMap<const llvm::GlobalValue*, llvm::GlobalValue*>& gv_map,
                               llvm::DenseMap<const llvm::Constant*, llvm::Constant*>& memo) {
  if (!c) return nullptr;
  if (const auto* gv = llvm::dyn_cast<llvm::GlobalValue>(c)) {
    auto it = gv_map.find(gv);
    if (it == gv_map.end() || !it->second) {
      throw std::runtime_error("extract_block_region: missing remapped GlobalValue");
    }
    return it->second;
  }
  if (c->getNumOperands() == 0) {
    return const_cast<llvm::Constant*>(c);
  }
  if (auto it = memo.find(c); it != memo.end()) {
    return it->second;
  }

  llvm::Constant* out = nullptr;
  if (const auto* dso = llvm::dyn_cast<llvm::DSOLocalEquivalent>(c)) {
    auto* mapped_gv = llvm::cast<llvm::GlobalValue>(remap_constant(dso->getGlobalValue(), gv_map, memo));
    out = llvm::DSOLocalEquivalent::get(mapped_gv);
  } else if (const auto* nocfi = llvm::dyn_cast<llvm::NoCFIValue>(c)) {
    auto* mapped_gv = llvm::cast<llvm::GlobalValue>(remap_constant(nocfi->getGlobalValue(), gv_map, memo));
    out = llvm::NoCFIValue::get(mapped_gv);
  } else {
    llvm::SmallVector<llvm::Constant*, 8> new_ops;
    new_ops.reserve(c->getNumOperands());
    bool any_changed = false;
    for (const llvm::Use& op : c->operands()) {
      const auto* sub = llvm::cast<llvm::Constant>(op.get());
      llvm::Constant* mapped = remap_constant(sub, gv_map, memo);
      if (mapped != sub) any_changed = true;
      new_ops.push_back(mapped);
    }
    if (!any_changed) {
      out = const_cast<llvm::Constant*>(c);
    } else if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(c)) {
      out = ce->getWithOperands(new_ops);
    } else if (const auto* ca = llvm::dyn_cast<llvm::ConstantArray>(c)) {
      out = llvm::ConstantArray::get(ca->getType(), new_ops);
    } else if (const auto* cs = llvm::dyn_cast<llvm::ConstantStruct>(c)) {
      out = llvm::ConstantStruct::get(cs->getType(), new_ops);
    } else if (llvm::isa<llvm::ConstantVector>(c)) {
      out = llvm::ConstantVector::get(new_ops);
    } else {
      throw std::invalid_argument("extract_block_region: unsupported compound Constant during remap");
    }
  }

  memo[c] = out;
  return out;
}

void copy_strict_abi_attrs(const llvm::Function& src, llvm::Function& dst) {
  if (src.getFunctionType() != dst.getFunctionType()) return;
  const llvm::AttributeList src_attrs = src.getAttributes();
  const llvm::AttributeSet ret_attrs = src_attrs.getRetAttrs();
  for (llvm::Attribute::AttrKind k : ir::kAbiRetAttrs) {
    if (ret_attrs.hasAttribute(k)) {
      dst.addRetAttr(ret_attrs.getAttribute(k));
    }
  }
  for (unsigned i = 0; i < src.arg_size(); ++i) {
    const llvm::AttributeSet pa = src_attrs.getParamAttrs(i);
    for (llvm::Attribute::AttrKind k : ir::kAbiParamAttrs) {
      if (pa.hasAttribute(k)) {
        dst.addParamAttr(i, pa.getAttribute(k));
      }
    }
  }
}

llvm::GlobalValue* materialize_external_global(const llvm::GlobalValue* src_gv, llvm::Module& tmp_mod) {
  if (const auto* sf = llvm::dyn_cast<llvm::Function>(src_gv)) {
    auto* nf = llvm::Function::Create(sf->getFunctionType(), llvm::GlobalValue::ExternalLinkage, sf->getAddressSpace(),
                                      sf->getName(), &tmp_mod);
    nf->setCallingConv(sf->getCallingConv());
    if (sf->isIntrinsic()) {
      nf->setAttributes(sf->getAttributes());
    } else if (sf->isDeclaration()) {
      nf->setAttributes(sf->getAttributes());
      if (nf->hasFnAttribute(intrinsics::kAttrEntryFunc)) {
        nf->removeFnAttr(intrinsics::kAttrEntryFunc);
      }
    } else {
      copy_strict_abi_attrs(*sf, *nf);
    }
    return nf;
  }

  if (const auto* sgv = llvm::dyn_cast<llvm::GlobalVariable>(src_gv)) {
    auto* ngv = new llvm::GlobalVariable(tmp_mod, sgv->getValueType(), sgv->isConstant(),
                                         llvm::GlobalValue::ExternalLinkage, /*Initializer=*/nullptr, sgv->getName(),
                                         /*InsertBefore=*/nullptr, sgv->getThreadLocalMode(), sgv->getAddressSpace());
    if (auto al = sgv->getAlign()) {
      ngv->setAlignment(*al);
    }
    return ngv;
  }

  if (const auto* sga = llvm::dyn_cast<llvm::GlobalAlias>(src_gv)) {
    if (auto* fn_ty = llvm::dyn_cast<llvm::FunctionType>(sga->getValueType())) {
      auto* nf = llvm::Function::Create(fn_ty, llvm::GlobalValue::ExternalLinkage, sga->getAddressSpace(),
                                        sga->getName(), &tmp_mod);
      if (const auto* af = llvm::dyn_cast_or_null<llvm::Function>(sga->getAliaseeObject());
          af && af->getFunctionType() == fn_ty) {
        nf->setCallingConv(af->getCallingConv());
        copy_strict_abi_attrs(*af, *nf);
      }
      return nf;
    }
    if (!sga->getValueType()->isSized()) {
      throw std::invalid_argument("extract_block_region: unsupported unsized GlobalAlias");
    }
    return new llvm::GlobalVariable(tmp_mod, sga->getValueType(), /*isConstant=*/false,
                                    llvm::GlobalValue::ExternalLinkage, /*Initializer=*/nullptr, sga->getName(),
                                    /*InsertBefore=*/nullptr, sga->getThreadLocalMode(), sga->getAddressSpace());
  }

  if (const auto* sgi = llvm::dyn_cast<llvm::GlobalIFunc>(src_gv)) {
    if (auto* fn_ty = llvm::dyn_cast<llvm::FunctionType>(sgi->getValueType())) {
      return llvm::Function::Create(fn_ty, llvm::GlobalValue::ExternalLinkage, sgi->getAddressSpace(), sgi->getName(),
                                    &tmp_mod);
    }
    throw std::invalid_argument("extract_block_region: unsupported non-function GlobalIFunc");
  }

  throw std::invalid_argument("extract_block_region: unsupported GlobalValue kind");
}

void copy_matching_extern_syms(const llvm::Module& src_mod, llvm::Module& dst_mod) {
  const auto* src_nmd = src_mod.getNamedMetadata(intrinsics::kMdExternSyms);
  if (!src_nmd) return;

  llvm::LLVMContext& ctx = dst_mod.getContext();
  auto* i64_ty = llvm::Type::getInt64Ty(ctx);
  llvm::NamedMDNode* dst_nmd = nullptr;
  std::map<std::string, VA> emitted;

  for (unsigned i = 0; i < src_nmd->getNumOperands(); ++i) {
    const llvm::MDNode* node = src_nmd->getOperand(i);
    if (!node || node->getNumOperands() < 2) continue;
    const auto* sym_md = llvm::dyn_cast<llvm::MDString>(node->getOperand(0));
    const auto* va_md = llvm::dyn_cast<llvm::ConstantAsMetadata>(node->getOperand(1));
    if (!sym_md || !va_md) continue;
    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(va_md->getValue());
    if (!ci || ci->getValue().getActiveBits() > 64) continue;

    const llvm::StringRef raw_sym = sym_md->getString();
    const llvm::StringRef norm = ir::normalize_extern_sym_name(raw_sym);
    const llvm::GlobalValue* gv = dst_mod.getNamedValue(raw_sym);
    if (!gv) gv = dst_mod.getNamedValue(norm);
    if (!gv) gv = dst_mod.getNamedValue("\x01" + norm.str());
    if (!gv || !gv->isDeclaration()) continue;

    if (!emitted.emplace(norm.str(), ci->getZExtValue()).second) continue;
    if (!dst_nmd) {
      dst_nmd = dst_mod.getOrInsertNamedMetadata(intrinsics::kMdExternSyms);
    }
    dst_nmd->addOperand(
        llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, raw_sym),
                                llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, ci->getZExtValue()))}));
  }
}

llvm::Function* create_live_out_sink(llvm::Module& mod, const std::string& base_name,
                                     llvm::ArrayRef<llvm::Type*> arg_tys) {
  llvm::LLVMContext& ctx = mod.getContext();
  const std::string fn_name = pick_unique_global_name(mod, base_name);
  auto* fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), arg_tys, false);
  auto* fn = llvm::Function::Create(fn_ty, llvm::GlobalValue::ExternalLinkage, 0, fn_name, &mod);
  fn->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::Mod));
  fn->setDoesNotThrow();
  fn->setWillReturn();
  return fn;
}

}  // namespace

RegionSliceResult extract_block_region(const llvm::Function& src_fn, Arch arch, VA entry_va, VA image_lo, VA image_hi,
                                       llvm::ArrayRef<const llvm::BasicBlock*> blocks, const llvm::BasicBlock* entry_bb,
                                       const RegionSliceOptions& opts) {
  if (src_fn.isDeclaration() || src_fn.empty()) {
    throw std::invalid_argument("extract_block_region: source function must be a non-empty definition");
  }
  const llvm::Module* src_mod = src_fn.getParent();
  if (!src_mod) {
    throw std::invalid_argument("extract_block_region: source function is not attached to a module");
  }
  if (blocks.empty()) {
    throw std::invalid_argument("extract_block_region: block list must not be empty");
  }

  std::vector<const llvm::BasicBlock*> ordered_blocks;
  ordered_blocks.reserve(blocks.size());
  llvm::DenseSet<const llvm::BasicBlock*> region_set;
  for (const llvm::BasicBlock* bb : blocks) {
    if (!bb) {
      throw std::invalid_argument("extract_block_region: null basic block pointer");
    }
    if (bb->getParent() != &src_fn) {
      throw std::invalid_argument("extract_block_region: basic block does not belong to source function");
    }
    if (region_set.insert(bb).second) {
      ordered_blocks.push_back(bb);
    }
  }

  llvm::DominatorTree DT(const_cast<llvm::Function&>(src_fn));

  if (entry_bb != nullptr) {
    if (entry_bb->getParent() != &src_fn || !region_set.contains(entry_bb)) {
      throw std::invalid_argument("extract_block_region: entry_bb must belong to the requested block region");
    }
  } else {
    std::vector<const llvm::BasicBlock*> entry_cands;
    for (const llvm::BasicBlock* bb : ordered_blocks) {
      bool is_cand = (bb == &src_fn.getEntryBlock());
      if (!is_cand) {
        for (const llvm::BasicBlock* pred : llvm::predecessors(bb)) {
          if (pred && DT.isReachableFromEntry(pred) && !region_set.contains(pred)) {
            is_cand = true;
            break;
          }
        }
      }
      if (is_cand) {
        entry_cands.push_back(bb);
      }
    }
    if (entry_cands.size() == 1) {
      entry_bb = entry_cands[0];
    } else if (entry_cands.empty()) {
      entry_bb = ordered_blocks[0];
    } else {
      throw std::invalid_argument(
          "extract_block_region: region has multiple entry blocks (not single-entry); specify entry_block only if "
          "single-entry");
    }
  }

  // Enforce strict single-entry validity: no non-entry block may be the function entry or have a reachable outside
  // pred.
  for (const llvm::BasicBlock* bb : ordered_blocks) {
    if (bb == entry_bb) continue;
    if (bb == &src_fn.getEntryBlock()) {
      throw std::invalid_argument("extract_block_region: non-entry region block is the source function entry block");
    }
    for (const llvm::BasicBlock* pred : llvm::predecessors(bb)) {
      if (pred && DT.isReachableFromEntry(pred) && !region_set.contains(pred)) {
        throw std::invalid_argument(
            "extract_block_region: region is not single-entry (irreducible non-entry block has reachable outside "
            "predecessor)");
      }
    }
  }

  // Enforce internal connectivity: every block in `region_set` must be reachable from `entry_bb` within `region_set`.
  {
    llvm::DenseSet<const llvm::BasicBlock*> visited;
    llvm::SmallVector<const llvm::BasicBlock*, 16> work{entry_bb};
    visited.insert(entry_bb);
    while (!work.empty()) {
      const llvm::BasicBlock* cur = work.pop_back_val();
      for (const llvm::BasicBlock* succ : llvm::successors(cur)) {
        if (succ && region_set.contains(succ) && visited.insert(succ).second) {
          work.push_back(succ);
        }
      }
    }
    if (visited.size() != ordered_blocks.size()) {
      throw std::invalid_argument("extract_block_region: region contains blocks unreachable from entry_bb");
    }
  }

  // Collect distinct reachable outside predecessors of `entry_bb` in deterministic order.
  std::vector<const llvm::BasicBlock*> outside_preds;
  llvm::DenseMap<const llvm::BasicBlock*, uint32_t> outside_pred_idx;
  for (const llvm::BasicBlock* pred : llvm::predecessors(entry_bb)) {
    if (pred && DT.isReachableFromEntry(pred) && !region_set.contains(pred)) {
      if (!outside_pred_idx.contains(pred)) {
        const uint32_t idx = static_cast<uint32_t>(outside_preds.size());
        outside_pred_idx[pred] = idx;
        outside_preds.push_back(pred);
      }
    }
  }

  // Validate instructions, collect external live-ins and referenced globals.
  struct LiveInSpec {
    llvm::Type* type = nullptr;
    std::string preferred_name;
    const llvm::Value* orig_value = nullptr;
  };
  std::vector<LiveInSpec> live_in_specs;
  llvm::DenseMap<const llvm::Value*, uint32_t> live_in_map;
  llvm::DenseMap<const llvm::Value*, uint32_t> outside_phi_internal_live_in_map;
  llvm::DenseMap<const llvm::PHINode*, uint32_t> synth_phi_init_map;

  auto register_live_in = [&](const llvm::Value* v, llvm::DenseMap<const llvm::Value*, uint32_t>& map,
                              const std::string& name_hint) {
    if (map.contains(v)) return;
    if (!is_passable_value_type(v->getType())) {
      throw std::invalid_argument("extract_block_region: live-in value has unsupported non-first-class or token type");
    }
    const uint32_t idx = static_cast<uint32_t>(live_in_specs.size());
    map[v] = idx;
    std::string nm = name_hint;
    if (nm.empty() && v->hasName()) nm = v->getName().str();
    if (nm.empty()) nm = "live_in_" + std::to_string(idx);
    live_in_specs.push_back(LiveInSpec{v->getType(), std::move(nm), v});
  };

  llvm::DenseSet<const llvm::Constant*> const_visited;
  std::vector<const llvm::GlobalValue*> referenced_globals;
  llvm::DenseSet<const llvm::GlobalValue*> referenced_globals_seen;

  auto inspect_value = [&](const llvm::Value* v, bool is_entry_outside_phi) {
    if (!v) return;
    if (llvm::isa<llvm::BasicBlock>(v) || llvm::isa<llvm::InlineAsm>(v)) return;
    if (const auto* mdv = llvm::dyn_cast<llvm::MetadataAsValue>(v)) {
      if (md_contains_unsafe_ref(mdv->getMetadata())) {
        throw std::invalid_argument("extract_block_region: unsupported local/debug/module metadata operand");
      }
      return;
    }
    if (const auto* c = llvm::dyn_cast<llvm::Constant>(v)) {
      collect_constant_globals(c, const_visited, referenced_globals, referenced_globals_seen);
      return;
    }
    if (llvm::isa<llvm::Argument>(v)) {
      register_live_in(v, live_in_map, "");
      return;
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (!region_set.contains(inst->getParent())) {
        register_live_in(v, live_in_map, "");
      } else if (is_entry_outside_phi) {
        std::string hint = inst->hasName() ? (inst->getName().str() + ".in") : "";
        register_live_in(v, outside_phi_internal_live_in_map, hint);
      }
      return;
    }
    throw std::invalid_argument("extract_block_region: unsupported SSA operand kind");
  };

  for (const llvm::BasicBlock* bb : ordered_blocks) {
    if (!is_supported_region_terminator(bb->getTerminator())) {
      throw std::invalid_argument("extract_block_region: unsupported terminator instruction in region");
    }
    for (const llvm::Instruction& I : *bb) {
      if (I.isDebugOrPseudoInst()) continue;
      if (I.isEHPad()) {
        throw std::invalid_argument("extract_block_region: EH pad instructions are not supported in region slicing");
      }
      if (const auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->isSwiftError()) {
        throw std::invalid_argument("extract_block_region: swifterror allocas are not supported in region slicing");
      }
      if (const auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(&I)) {
        const llvm::Intrinsic::ID iid = ii->getIntrinsicID();
        if (iid == llvm::Intrinsic::vastart || iid == llvm::Intrinsic::localescape || iid == llvm::Intrinsic::gcroot) {
          throw std::invalid_argument(
              "extract_block_region: function-context-bound intrinsic is not supported in region slicing");
        }
      }
      if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(&I)) {
        for (unsigned arg_i = 0; arg_i < cb->arg_size(); ++arg_i) {
          if (cb->paramHasAttr(arg_i, llvm::Attribute::SwiftError)) {
            throw std::invalid_argument(
                "extract_block_region: swifterror call arguments are not supported in region slicing");
          }
          if (cb->paramHasAttr(arg_i, llvm::Attribute::InAlloca)) {
            const auto* arg_ai = llvm::dyn_cast<llvm::AllocaInst>(cb->getArgOperand(arg_i));
            if (!arg_ai || !region_set.contains(arg_ai->getParent())) {
              throw std::invalid_argument(
                  "extract_block_region: external inalloca call arguments are not supported in region slicing");
            }
          }
        }
      }
      if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          const llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
          const bool in_region = region_set.contains(inc_bb);
          const bool is_entry_out = (bb == entry_bb && outside_pred_idx.contains(inc_bb));
          if (!in_region && !is_entry_out) continue;
          inspect_value(phi->getIncomingValue(i), is_entry_out);
        }
        if (bb == entry_bb && outside_preds.empty()) {
          if (!is_passable_value_type(phi->getType())) {
            throw std::invalid_argument(
                "extract_block_region: entry PHI has unsupported non-first-class or token type");
          }
          const uint32_t idx = static_cast<uint32_t>(live_in_specs.size());
          synth_phi_init_map[phi] = idx;
          std::string nm =
              phi->hasName() ? (phi->getName().str() + ".init") : ("__karyo_phi_init_" + std::to_string(idx));
          live_in_specs.push_back(LiveInSpec{phi->getType(), std::move(nm), nullptr});
        }
        continue;
      }
      for (const llvm::Use& u : I.operands()) {
        inspect_value(u.get(), /*is_entry_outside_phi=*/false);
      }
    }
  }

  // Build temporary module sharing `src_fn`'s LLVMContext without mutating `src_fn` or `src_mod`.
  llvm::LLVMContext& ctx = src_fn.getContext();
  auto tmp_mod = std::make_unique<llvm::Module>("karyo_region_slice", ctx);
  if (!src_mod->getTargetTriple().empty()) {
    tmp_mod->setTargetTriple(src_mod->getTargetTriple());
  }
  if (!src_mod->getDataLayoutStr().empty()) {
    tmp_mod->setDataLayout(src_mod->getDataLayout());
  }

  // Materialize all referenced globals/callees first so they retain their exact original names.
  llvm::DenseMap<const llvm::GlobalValue*, llvm::GlobalValue*> gv_map;
  for (const llvm::GlobalValue* src_gv : referenced_globals) {
    gv_map[src_gv] = materialize_external_global(src_gv, *tmp_mod);
  }

  // Build `slice_fn` signature with plain conservative parameters (zero optimistic attributes).
  llvm::SmallVector<llvm::Type*, 16> param_tys;
  param_tys.reserve(live_in_specs.size() + (outside_preds.size() > 1 ? 1u : 0u));
  for (const LiveInSpec& spec : live_in_specs) {
    param_tys.push_back(spec.type);
  }
  std::optional<uint32_t> entry_edge_arg_index;
  if (outside_preds.size() > 1) {
    entry_edge_arg_index = static_cast<uint32_t>(param_tys.size());
    param_tys.push_back(llvm::Type::getInt32Ty(ctx));
  }

  const std::string desired_fn_name = !opts.func_name.empty()
                                          ? opts.func_name
                                          : (src_fn.hasName() ? (src_fn.getName().str() + ".region") : "region_slice");
  const std::string slice_fn_name = pick_unique_global_name(*tmp_mod, desired_fn_name);
  auto* slice_fn_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), param_tys, false);
  auto* slice_fn =
      llvm::Function::Create(slice_fn_ty, llvm::GlobalValue::ExternalLinkage, 0, slice_fn_name, tmp_mod.get());

  for (size_t i = 0; i < live_in_specs.size(); ++i) {
    slice_fn->getArg(static_cast<unsigned>(i))->setName(live_in_specs[i].preferred_name);
  }
  if (entry_edge_arg_index.has_value()) {
    slice_fn->getArg(*entry_edge_arg_index)->setName("__karyo_entry_edge");
  }

  RegionSliceResult result;
  result.entry_edge_arg_index = entry_edge_arg_index;
  result.live_ins.reserve(live_in_specs.size());
  for (size_t i = 0; i < live_in_specs.size(); ++i) {
    const uint32_t arg_idx = static_cast<uint32_t>(i);
    result.live_ins.push_back(
        RegionLiveIn{arg_idx, slice_fn->getArg(arg_idx)->getName().str(), live_in_specs[i].orig_value});
  }

  // Create synthetic entry block, multi-preheader trampolines, and cloned region blocks.
  auto* region_entry = llvm::BasicBlock::Create(ctx, "region.entry", slice_fn);
  std::vector<llvm::BasicBlock*> trampolines;
  if (outside_preds.size() > 1) {
    trampolines.reserve(outside_preds.size());
    for (size_t j = 0; j < outside_preds.size(); ++j) {
      trampolines.push_back(llvm::BasicBlock::Create(ctx, "region.in." + std::to_string(j), slice_fn));
    }
  }

  llvm::DenseMap<const llvm::BasicBlock*, llvm::BasicBlock*> bb_map;
  for (size_t i = 0; i < ordered_blocks.size(); ++i) {
    const llvm::BasicBlock* orig_bb = ordered_blocks[i];
    const std::string bname = orig_bb->hasName() ? orig_bb->getName().str() : ("region.bb." + std::to_string(i));
    bb_map[orig_bb] = llvm::BasicBlock::Create(ctx, bname, slice_fn);
  }

  llvm::BasicBlock* entry_bb_clone = bb_map[entry_bb];
  if (outside_preds.size() <= 1) {
    llvm::BranchInst::Create(entry_bb_clone, region_entry);
  } else {
    auto* i32_ty = llvm::Type::getInt32Ty(ctx);
    auto* sw = llvm::SwitchInst::Create(slice_fn->getArg(*entry_edge_arg_index), trampolines[0],
                                        static_cast<unsigned>(outside_preds.size() - 1), region_entry);
    for (size_t j = 1; j < outside_preds.size(); ++j) {
      sw->addCase(llvm::ConstantInt::get(i32_ty, j), trampolines[j]);
    }
    for (llvm::BasicBlock* tramp : trampolines) {
      llvm::BranchInst::Create(entry_bb_clone, tramp);
    }
  }

  // Pass 1: Clone instructions in exact order.
  llvm::DenseMap<const llvm::Instruction*, llvm::Instruction*> inst_map;
  for (const llvm::BasicBlock* orig_bb : ordered_blocks) {
    llvm::BasicBlock* dst_bb = bb_map[orig_bb];
    for (const llvm::Instruction& I : *orig_bb) {
      if (I.isDebugOrPseudoInst()) continue;
      if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
        auto* new_phi = llvm::PHINode::Create(phi->getType(), phi->getNumIncomingValues(), phi->getName(), dst_bb);
        copy_safe_metadata(*phi, new_phi);
        inst_map[phi] = new_phi;
      } else {
        llvm::Instruction* cloned = I.clone();
        cloned->setName(I.getName());
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(cloned); ci && ci->isMustTailCall()) {
          ci->setTailCallKind(llvm::CallInst::TCK_None);
        }
        sanitize_cloned_instruction_metadata(cloned);
        cloned->insertInto(dst_bb, dst_bb->end());
        inst_map[&I] = cloned;
      }
    }
  }

  // Pass 2: Remap operands and populate PHI incoming entries.
  llvm::DenseMap<const llvm::Constant*, llvm::Constant*> const_memo;
  auto map_value = [&](const llvm::Value* v, bool use_outside_phi_internal_map) -> llvm::Value* {
    if (!v) return nullptr;
    if (const auto* c = llvm::dyn_cast<llvm::Constant>(v)) {
      return remap_constant(c, gv_map, const_memo);
    }
    if (use_outside_phi_internal_map) {
      if (auto it = outside_phi_internal_live_in_map.find(v); it != outside_phi_internal_live_in_map.end()) {
        return slice_fn->getArg(it->second);
      }
    }
    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
      if (auto it = inst_map.find(inst); it != inst_map.end()) {
        return it->second;
      }
    }
    if (auto it = live_in_map.find(v); it != live_in_map.end()) {
      return slice_fn->getArg(it->second);
    }
    if (const auto* bb = llvm::dyn_cast<llvm::BasicBlock>(v)) {
      if (auto it = bb_map.find(bb); it != bb_map.end()) {
        return it->second;
      }
    }
    if (llvm::isa<llvm::InlineAsm>(v) || llvm::isa<llvm::MetadataAsValue>(v)) {
      return const_cast<llvm::Value*>(v);
    }
    throw std::runtime_error("extract_block_region: failed to remap operand");
  };

  for (const llvm::BasicBlock* orig_bb : ordered_blocks) {
    for (const llvm::Instruction& I : *orig_bb) {
      if (I.isDebugOrPseudoInst()) continue;
      if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(&I)) {
        auto* new_phi = llvm::cast<llvm::PHINode>(inst_map[phi]);
        llvm::DenseSet<const llvm::BasicBlock*> added_outside_preds;
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          const llvm::BasicBlock* inc_bb = phi->getIncomingBlock(i);
          if (region_set.contains(inc_bb)) {
            new_phi->addIncoming(map_value(phi->getIncomingValue(i), /*use_outside_phi_internal_map=*/false),
                                 bb_map[inc_bb]);
          } else if (orig_bb == entry_bb) {
            auto pred_it = outside_pred_idx.find(inc_bb);
            if (pred_it != outside_pred_idx.end() && added_outside_preds.insert(inc_bb).second) {
              llvm::BasicBlock* src_pred_bb = (outside_preds.size() == 1) ? region_entry : trampolines[pred_it->second];
              new_phi->addIncoming(map_value(phi->getIncomingValue(i), /*use_outside_phi_internal_map=*/true),
                                   src_pred_bb);
            }
          }
        }
        if (orig_bb == entry_bb && outside_preds.empty()) {
          new_phi->addIncoming(slice_fn->getArg(synth_phi_init_map[phi]), region_entry);
        }
        continue;
      }
      llvm::Instruction* cloned = inst_map[&I];
      for (unsigned op_i = 0; op_i < cloned->getNumOperands(); ++op_i) {
        const llvm::Value* orig_op = I.getOperand(op_i);
        if (llvm::isa<llvm::BasicBlock>(orig_op)) continue;
        cloned->setOperand(op_i, map_value(orig_op, /*use_outside_phi_internal_map=*/false));
      }
    }
  }

  // Pass 3: Rewrite terminator edges, create exit stubs, and optionally anchor live-outs & return values.
  struct ExitEdgeStub {
    const llvm::BasicBlock* from_orig = nullptr;
    const llvm::BasicBlock* to_outside_orig = nullptr;
    llvm::BasicBlock* stub_bb = nullptr;
  };
  std::vector<ExitEdgeStub> exit_stubs;
  llvm::DenseMap<std::pair<const llvm::BasicBlock*, const llvm::BasicBlock*>, llvm::BasicBlock*> exit_stub_map;
  llvm::BasicBlock* shared_exit_bb = nullptr;

  auto get_or_create_exit_stub = [&](const llvm::BasicBlock* from_orig,
                                     const llvm::BasicBlock* to_outside_orig) -> llvm::BasicBlock* {
    if (!opts.capture_live_outs) {
      if (!shared_exit_bb) {
        shared_exit_bb = llvm::BasicBlock::Create(ctx, "region.exit", slice_fn);
        llvm::ReturnInst::Create(ctx, shared_exit_bb);
      }
      return shared_exit_bb;
    }
    auto key = std::make_pair(from_orig, to_outside_orig);
    if (auto it = exit_stub_map.find(key); it != exit_stub_map.end()) {
      return it->second;
    }
    const size_t idx = exit_stubs.size();
    auto* stub_bb = llvm::BasicBlock::Create(ctx, "region.exit." + std::to_string(idx), slice_fn);
    llvm::ReturnInst::Create(ctx, stub_bb);
    exit_stub_map[key] = stub_bb;
    exit_stubs.push_back(ExitEdgeStub{from_orig, to_outside_orig, stub_bb});
    return stub_bb;
  };

  for (const llvm::BasicBlock* orig_bb : ordered_blocks) {
    const llvm::Instruction* orig_term = orig_bb->getTerminator();
    llvm::Instruction* cloned_term = inst_map[orig_term];
    for (unsigned s = 0; s < orig_term->getNumSuccessors(); ++s) {
      const llvm::BasicBlock* orig_succ = orig_term->getSuccessor(s);
      if (region_set.contains(orig_succ)) {
        cloned_term->setSuccessor(s, bb_map[orig_succ]);
      } else {
        cloned_term->setSuccessor(s, get_or_create_exit_stub(orig_bb, orig_succ));
      }
    }
  }

  if (opts.capture_live_outs && !exit_stubs.empty()) {
    // Identify in-region definitions with any outside use (non-PHI or PHI incoming from outside `region_set`).
    std::vector<const llvm::Instruction*> external_escaping_defs;
    for (const llvm::BasicBlock* orig_bb : ordered_blocks) {
      for (const llvm::Instruction& I : *orig_bb) {
        if (I.isDebugOrPseudoInst() || I.getType()->isVoidTy()) continue;
        bool escapes = false;
        for (const llvm::Use& u : I.uses()) {
          const auto* user_inst = llvm::dyn_cast<llvm::Instruction>(u.getUser());
          if (!user_inst || region_set.contains(user_inst->getParent())) continue;
          if (const auto* uphi = llvm::dyn_cast<llvm::PHINode>(user_inst)) {
            const llvm::BasicBlock* inc_bb = uphi->getIncomingBlock(u);
            if (region_set.contains(inc_bb)) continue;
          }
          escapes = true;
          break;
        }
        if (escapes) {
          external_escaping_defs.push_back(&I);
        }
      }
    }

    llvm::DominatorTree slice_dt(*slice_fn);

    for (size_t idx = 0; idx < exit_stubs.size(); ++idx) {
      const ExitEdgeStub& edge = exit_stubs[idx];
      std::vector<llvm::Value*> live_outs;
      llvm::SmallPtrSet<llvm::Value*, 16> seen_live_outs;

      auto add_live_out = [&](llvm::Value* v) {
        if (!v || !seen_live_outs.insert(v).second) return;
        if (!is_passable_value_type(v->getType())) {
          throw std::invalid_argument("extract_block_region: live-out value has unsupported non-first-class type");
        }
        live_outs.push_back(v);
      };

      // (a) PHI incoming values in `OutsideBB` along edge `from_orig -> to_outside_orig` defined in `region_set`.
      for (const llvm::PHINode& out_phi : edge.to_outside_orig->phis()) {
        for (unsigned i = 0; i < out_phi.getNumIncomingValues(); ++i) {
          if (out_phi.getIncomingBlock(i) != edge.from_orig) continue;
          if (const auto* def = llvm::dyn_cast<llvm::Instruction>(out_phi.getIncomingValue(i));
              def && region_set.contains(def->getParent())) {
            add_live_out(inst_map[def]);
          }
        }
      }

      // (b) In-region definitions with outside non-PHI (or outside-pred PHI) uses dominating `from_orig`.
      llvm::BasicBlock* from_clone = bb_map[edge.from_orig];
      for (const llvm::Instruction* def : external_escaping_defs) {
        llvm::Instruction* def_clone = inst_map[def];
        if (slice_dt.dominates(def_clone->getParent(), from_clone)) {
          add_live_out(def_clone);
        }
      }

      if (!live_outs.empty()) {
        llvm::SmallVector<llvm::Type*, 16> arg_tys;
        arg_tys.reserve(live_outs.size());
        for (llvm::Value* v : live_outs) {
          arg_tys.push_back(v->getType());
        }
        llvm::Function* sink_fn = create_live_out_sink(*tmp_mod, "__karyo_region_exit." + std::to_string(idx), arg_tys);
        llvm::CallInst::Create(sink_fn, live_outs, "", edge.stub_bb->getTerminator()->getIterator());
      }
    }
  }

  // Rewrite `ReturnInst`s inside cloned region blocks to `ret void` (anchoring non-void return values if requested).
  uint32_t ret_sink_idx = 0;
  for (const llvm::BasicBlock* orig_bb : ordered_blocks) {
    llvm::BasicBlock* dst_bb = bb_map[orig_bb];
    auto* cloned_ret = llvm::dyn_cast<llvm::ReturnInst>(dst_bb->getTerminator());
    if (!cloned_ret) continue;
    llvm::Value* rv = cloned_ret->getReturnValue();
    if (!rv) continue;

    if (opts.capture_live_outs) {
      if (!is_passable_value_type(rv->getType())) {
        throw std::invalid_argument("extract_block_region: return value has unsupported non-first-class type");
      }
      llvm::Function* ret_sink =
          create_live_out_sink(*tmp_mod, "__karyo_region_ret." + std::to_string(ret_sink_idx++), {rv->getType()});
      llvm::CallInst::Create(ret_sink, {rv}, "", cloned_ret->getIterator());
    }
    auto* void_ret = llvm::ReturnInst::Create(ctx, nullptr, cloned_ret->getIterator());
    copy_safe_metadata(*cloned_ret, void_ret);
    cloned_ret->eraseFromParent();
  }

  // Propagate `!karyo.preview_stubbed` and `!karyo.trace_slice` taint and matching `!karyo.extern_syms` entries.
  if (src_mod->getNamedMetadata(intrinsics::kMdPreviewStubbed) != nullptr) {
    auto* nmd = tmp_mod->getOrInsertNamedMetadata(intrinsics::kMdPreviewStubbed);
    nmd->addOperand(llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "preview_only")}));
  }
  if (src_mod->getNamedMetadata(intrinsics::kMdTraceSlice) != nullptr) {
    auto* nmd = tmp_mod->getOrInsertNamedMetadata(intrinsics::kMdTraceSlice);
    nmd->addOperand(llvm::MDNode::get(ctx, {llvm::MDString::get(ctx, "single_trace")}));
  }
  if (const auto* src_reloc = src_mod->getNamedMetadata(intrinsics::kMdRelocVas)) {
    auto* i64_ty = llvm::Type::getInt64Ty(ctx);
    llvm::SmallVector<llvm::Metadata*, 16> ops;
    for (unsigned i = 0; i < src_reloc->getNumOperands(); ++i) {
      if (const auto* md = src_reloc->getOperand(i)) {
        for (unsigned j = 0; j < md->getNumOperands(); ++j) {
          if (const auto* cm = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(j))) {
            if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(cm->getValue())) {
              ops.push_back(llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, ci->getZExtValue())));
            }
          }
        }
      }
    }
    if (!ops.empty()) {
      auto* nmd = tmp_mod->getOrInsertNamedMetadata(intrinsics::kMdRelocVas);
      nmd->addOperand(llvm::MDNode::get(ctx, ops));
    }
  }
  copy_matching_extern_syms(*src_mod, *tmp_mod);

  std::string verify_err;
  llvm::raw_string_ostream verr_os(verify_err);
  if (llvm::verifyModule(*tmp_mod, &verr_os)) {
    verr_os.flush();
    throw std::runtime_error("extract_block_region: extracted region failed LLVM verification: " + verify_err);
  }

  llvm::SmallVector<char, 0> bc_buf;
  llvm::raw_svector_ostream bc_os(bc_buf);
  llvm::WriteBitcodeToFile(*tmp_mod, bc_os);
  std::vector<uint8_t> bc_bytes(reinterpret_cast<const uint8_t*>(bc_buf.data()),
                                reinterpret_cast<const uint8_t*>(bc_buf.data() + bc_buf.size()));

  result.module = LiftedModule::from_bitcode(bc_bytes, arch, entry_va);

  VA eff_lo = image_lo;
  VA eff_hi = image_hi;
  if (eff_hi <= eff_lo) {
    if (auto bounds = ir::read_image_bounds(*src_mod)) {
      eff_lo = bounds->first;
      eff_hi = bounds->second;
    }
  }
  if (eff_hi > eff_lo) {
    result.module->set_image_bounds(eff_lo, eff_hi);
  }

  return result;
}

RegionSliceResult extract_block_region(const llvm::Function& src_fn, Arch arch, VA entry_va, VA image_lo, VA image_hi,
                                       const std::vector<std::string>& block_names, const std::string& entry_block,
                                       const RegionSliceOptions& opts) {
  if (src_fn.isDeclaration() || src_fn.empty()) {
    throw std::invalid_argument("extract_block_region: source function must be a non-empty definition");
  }
  if (block_names.empty()) {
    throw std::invalid_argument("extract_block_region: block_names must not be empty");
  }

  auto& mut_fn = const_cast<llvm::Function&>(src_fn);
  std::vector<const llvm::BasicBlock*> resolved;
  resolved.reserve(block_names.size());
  llvm::DenseSet<const llvm::BasicBlock*> seen;

  for (const std::string& name : block_names) {
    if (name.empty()) {
      throw std::invalid_argument("extract_block_region: block name must not be empty");
    }
    llvm::BasicBlock* bb = find_block_by_display_name(mut_fn, name);
    if (!bb) {
      throw std::invalid_argument("extract_block_region: unknown block name '" + name + "'");
    }
    if (!seen.insert(bb).second) {
      throw std::invalid_argument("extract_block_region: duplicate block name '" + name + "'");
    }
    resolved.push_back(bb);
  }

  const llvm::BasicBlock* entry_bb = nullptr;
  if (!entry_block.empty()) {
    entry_bb = find_block_by_display_name(mut_fn, entry_block);
    if (!entry_bb) {
      throw std::invalid_argument("extract_block_region: unknown entry block '" + entry_block + "'");
    }
  }

  return extract_block_region(src_fn, arch, entry_va, image_lo, image_hi, resolved, entry_bb, opts);
}

}  // namespace karyo::passes
