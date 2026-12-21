#include <karyo/ir_diagnostics.hpp>

#include <karyo/finite_domain.hpp>
#include <karyo/intrinsics.hpp>
#include <karyo/ir_semantics.hpp>
#include <karyo/overlay.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace karyo::ir {
namespace {

constexpr uint32_t kMaxConeNodes = 512;
constexpr uint32_t kMaxFiniteTargets = 64;
constexpr uint32_t kMaxFiniteLeaves = 14;
constexpr uint32_t kMaxFiniteDepth = 16;

std::string format_ssa_operand(const llvm::Value* v) {
  if (!v) return {};
  std::string out;
  llvm::raw_string_ostream rso(out);
  v->printAsOperand(rso, /*PrintType=*/false);
  rso.flush();
  return out;
}

std::string format_hex_va(VA va) {
  std::ostringstream oss;
  oss << "0x" << std::hex << va;
  return oss.str();
}

void sort_and_dedup(std::vector<std::string>& vec) {
  std::sort(vec.begin(), vec.end());
  vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

void sort_and_dedup(std::vector<VA>& vec) {
  std::sort(vec.begin(), vec.end());
  vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

uint64_t extract_site_id(const llvm::CallInst* ci, intrinsics::Kind kind) {
  if (!ci) return 0;
  if (const llvm::MDNode* md = ci->getMetadata(intrinsics::kMdSite); md && md->getNumOperands() >= 1) {
    if (const auto* cam = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(0))) {
      if (const auto* cint = llvm::dyn_cast<llvm::ConstantInt>(cam->getValue()); cint && cint->getBitWidth() <= 64) {
        return cint->getZExtValue();
      }
    }
  }
  if (kind == intrinsics::Kind::JumpIndirect && ci->arg_size() >= 3) {
    if (const auto* csid = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(2)); csid && csid->getBitWidth() <= 64) {
      return csid->getZExtValue();
    }
  }
  return 0;
}

std::string find_overlay_region_label(const OverlayMap& overlay, VA va, MemoryMutability mut) {
  const auto& regions = overlay.regions();
  for (size_t i = regions.size(); i > 0; --i) {
    const auto& r = regions[i - 1];
    if (r.data.empty()) continue;
    if (va >= r.va && (va - r.va) < r.data.size()) {
      if (!r.label.empty()) return r.label;
      break;
    }
  }
  switch (mut) {
    case MemoryMutability::Volatile:
      return "volatile_overlay";
    case MemoryMutability::Mutable:
      return "mutable_overlay";
    case MemoryMutability::Constant:
      return "const_overlay";
  }
  return "overlay";
}

void record_write_inst(const llvm::Instruction* w, const llvm::DataLayout& dl, Arch arch,
                       std::vector<std::string>& sources, std::vector<VA>& vas) {
  if (!w) return;
  if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(w)) {
    if (cb->isInlineAsm()) {
      sources.emplace_back("inline_asm");
    } else if (const llvm::Function* callee = cb->getCalledFunction()) {
      sources.push_back(callee->getName().str());
    } else {
      sources.emplace_back("indirect_call");
    }
    return;
  }
  if (const auto* si = llvm::dyn_cast<llvm::StoreInst>(w)) {
    if (auto sva = extract_const_target_va(si->getPointerOperand(), dl, arch)) {
      vas.push_back(*sva);
      sources.push_back("store:" + format_hex_va(*sva));
    } else {
      sources.emplace_back("dynamic_store");
    }
    return;
  }
  if (const auto* rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(w)) {
    if (auto ava = extract_const_target_va(rmw->getPointerOperand(), dl, arch)) {
      vas.push_back(*ava);
      sources.push_back("atomic:" + format_hex_va(*ava));
    } else {
      sources.emplace_back("atomic_write");
    }
    return;
  }
  if (const auto* cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(w)) {
    if (auto ava = extract_const_target_va(cx->getPointerOperand(), dl, arch)) {
      vas.push_back(*ava);
      sources.push_back("cmpxchg:" + format_hex_va(*ava));
    } else {
      sources.emplace_back("atomic_write");
    }
    return;
  }
  sources.emplace_back("unknown_write");
}

void collect_preceding_write_blockers(const TargetWriteSummary& writes, const llvm::LoadInst* li,
                                      std::optional<VA> const_va, uint64_t load_bytes, bool for_const_overlay,
                                      const llvm::DataLayout& dl, Arch arch, std::vector<std::string>& sources,
                                      std::vector<VA>& vas) {
  const auto& unknown_list = for_const_overlay ? writes.const_overlay_unknown_writes : writes.unknown_writes;
  for (const llvm::Instruction* w : unknown_list) {
    if (writes.write_may_precede(w, li)) {
      record_write_inst(w, dl, arch, sources, vas);
    }
  }
  if (const_va && load_bytes > 0) {
    vas.push_back(*const_va);
    for (const auto& cw : writes.const_writes) {
      if (writes.ranges_overlap(*const_va, load_bytes, cw.va, cw.bytes) && writes.write_may_precede(cw.inst, li)) {
        const size_t vas_before = vas.size();
        record_write_inst(cw.inst, dl, arch, sources, vas);
        if (vas.size() == vas_before) {
          vas.push_back(cw.va);
        }
      }
    }
  }
}

std::optional<VA> find_mapped_base_va(const llvm::Value* ptr_op, const llvm::DataLayout& dl, Arch arch,
                                      const OverlayMap* overlay) {
  if (!ptr_op || !overlay) return std::nullopt;
  int64_t extra_const = 0;
  llvm::Value* unwrapped = unwrap_target_int_offset(const_cast<llvm::Value*>(ptr_op), dl, extra_const);
  const llvm::Value* root = unwrapped ? unwrapped : ptr_op;

  auto try_base = [&](uint64_t raw_va) -> std::optional<VA> {
    if (extra_const != 0) {
      const VA shifted = mask_va(raw_va + static_cast<uint64_t>(extra_const), arch);
      if (overlay->is_mapped(shifted, 1)) return shifted;
    }
    const VA cand = mask_va(raw_va, arch);
    if (overlay->is_mapped(cand, 1)) return cand;
    return std::nullopt;
  };

  if (root != ptr_op) {
    const llvm::Value* cur = ptr_op;
    for (size_t i = 0; i < 32 && cur; ++i) {
      if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
        if (auto base = extract_const_target_va(gep->getPointerOperand(), dl, arch)) {
          if (auto mapped = try_base(*base)) return mapped;
        }
        cur = gep->getPointerOperand();
      } else {
        break;
      }
    }
  }

  llvm::DenseSet<const llvm::Value*> visited;
  llvm::SmallVector<const llvm::Value*, 16> work;
  work.push_back(root);
  size_t steps = 0;
  while (!work.empty() && steps < 64) {
    const llvm::Value* cur = work.pop_back_val();
    if (!cur || !visited.insert(cur).second) continue;
    ++steps;
    if (llvm::isa<llvm::ConstantInt>(cur) || llvm::isa<llvm::ConstantPointerNull>(cur) ||
        llvm::isa<llvm::UndefValue>(cur) || llvm::isa<llvm::PoisonValue>(cur)) {
      continue;
    }
    if (cur->getType()->isPointerTy()) {
      if (auto base = extract_const_target_va(cur, dl, arch)) {
        if (auto mapped = try_base(*base)) return mapped;
        continue;
      }
    }
    if (const auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
      work.push_back(fi->getOperand(0));
    } else if (const auto* bc = llvm::dyn_cast<llvm::BitCastOperator>(cur)) {
      work.push_back(bc->getOperand(0));
    } else if (const auto* asc = llvm::dyn_cast<llvm::AddrSpaceCastOperator>(cur)) {
      work.push_back(asc->getOperand(0));
    } else if (const llvm::Value* itp = unwrap_inttoptr_operand(cur)) {
      work.push_back(itp);
    } else if (const auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(cur)) {
      work.push_back(pti->getPointerOperand());
    } else if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(cur)) {
      if (auto base = extract_const_target_va(gep->getPointerOperand(), dl, arch)) {
        if (auto mapped = try_base(*base)) return mapped;
      } else {
        work.push_back(gep->getPointerOperand());
      }
    } else if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(cur)) {
      const unsigned opc = bo->getOpcode();
      const bool is_add = (opc == llvm::Instruction::Add);
      bool is_disjoint_or = false;
      if (opc == llvm::Instruction::Or) {
        const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(bo);
        is_disjoint_or =
            (pdo && pdo->isDisjoint()) || llvm::haveNoCommonBitsSet(bo->getOperand(0), bo->getOperand(1), dl);
      }
      if (is_add || is_disjoint_or) {
        const llvm::Value* op0 = bo->getOperand(0);
        const llvm::Value* op1 = bo->getOperand(1);
        if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->getValue().getActiveBits() <= 64) {
          if (auto mapped = try_base(c0->getZExtValue())) return mapped;
        }
        if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->getValue().getActiveBits() <= 64) {
          if (auto mapped = try_base(c1->getZExtValue())) return mapped;
        }
        work.push_back(op0);
        work.push_back(op1);
      }
    }
  }
  return std::nullopt;
}

bool is_cyclic_phi(const llvm::PHINode* phi, CfgReachabilityCache& reach_cache) {
  if (!phi || !phi->getParent()) return false;
  const llvm::BasicBlock* bb = phi->getParent();
  return reach_cache.non_empty_reachable_bbs(bb).contains(bb);
}

std::string join_preview(const std::vector<std::string>& items, size_t max_items = 4) {
  if (items.empty()) return {};
  std::string out;
  const size_t n = std::min(items.size(), max_items);
  for (size_t i = 0; i < n; ++i) {
    if (i > 0) out += ", ";
    out += items[i];
  }
  if (items.size() > max_items) {
    out += ", ...";
  }
  return out;
}

std::string join_vas_preview(const std::vector<VA>& vas, size_t max_items = 4) {
  if (vas.empty()) return {};
  std::string out;
  const size_t n = std::min(vas.size(), max_items);
  for (size_t i = 0; i < n; ++i) {
    if (i > 0) out += ", ";
    out += format_hex_va(vas[i]);
  }
  if (vas.size() > max_items) {
    out += ", ...";
  }
  return out;
}

struct SiteRef {
  const llvm::CallInst* call = nullptr;
  intrinsics::Kind kind = intrinsics::Kind::None;
  uint64_t site_id = 0;
};

IndirectSiteBlocker analyze_site(const SiteRef& ref, const llvm::DataLayout& dl, Arch arch, const OverlayMap* overlay,
                                 const TargetWriteSummary& writes, const llvm::DominatorTree& dt,
                                 CfgReachabilityCache& reach_cache) {
  const llvm::CallInst* ci = ref.call;
  IndirectSiteBlocker out;
  out.site_id = ref.site_id;
  if (const llvm::BasicBlock* bb = ci->getParent()) {
    out.block_name = bb->getName().str();
  }
  if (auto va = instruction_va(*ci)) {
    out.insn_va = mask_va(*va, arch);
  } else if (ci->arg_size() >= 2) {
    if (const auto* cva = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(1));
        cva && cva->getBitWidth() <= 64 && cva->getZExtValue() != 0) {
      out.insn_va = mask_va(cva->getZExtValue(), arch);
    }
  }
  if (out.insn_va == 0) {
    if (const llvm::BasicBlock* bb = ci->getParent()) {
      if (auto bva = block_entry_va(*bb)) {
        out.insn_va = mask_va(*bva, arch);
      }
    }
  }
  out.xfer_kind = (ref.kind == intrinsics::Kind::CallIndirect) ? "call" : "jmp";

  llvm::Value* target_op = (ci->arg_size() > 0) ? ci->getArgOperand(0) : nullptr;
  out.target_ssa_name = format_ssa_operand(target_op);

  if (!target_op) {
    out.reason = "unclassified_symbolic";
    out.detail = "indirect site has no target operand";
    return out;
  }

  if (const auto* cint = llvm::dyn_cast<llvm::ConstantInt>(target_op); cint && cint->getBitWidth() <= 64) {
    const VA target_va = mask_va(cint->getZExtValue(), arch);
    out.reason = "resolved_const";
    out.detail = "target operand is constant " + format_hex_va(target_va);
    out.suggestion = "run indirect-branch resolution pass to lower constant target";
    out.candidate_targets.push_back(target_va);
    out.cone_depth = 0;
    out.cone_nodes = 1;
    return out;
  }

  bool blocked_by_unknown_write = false;
  bool blocked_by_mutable_memory = false;
  bool has_loop_phi = false;
  bool hit_node_cap = false;

  std::vector<std::string> unknown_write_sources;
  std::vector<VA> unknown_write_vas;
  std::vector<std::string> mutable_mem_sources;
  std::vector<VA> mutable_mem_vas;
  std::vector<std::string> loop_phi_sources;
  std::vector<std::string> acyclic_phi_sources;
  std::vector<std::string> call_return_sources;
  std::vector<std::string> arg_sources;

  std::deque<std::pair<const llvm::Value*, uint32_t>> queue;
  llvm::DenseSet<const llvm::Value*> visited;
  visited.insert(target_op);
  queue.emplace_back(target_op, 0u);

  auto enqueue = [&](const llvm::Value* v, uint32_t depth) {
    if (!v) return;
    if (llvm::isa<llvm::ConstantData>(v) || llvm::isa<llvm::BasicBlock>(v) || llvm::isa<llvm::MetadataAsValue>(v)) {
      return;
    }
    if (llvm::isa<llvm::Function>(v)) return;
    if (visited.insert(v).second) {
      queue.emplace_back(v, depth);
    }
  };

  while (!queue.empty()) {
    if (out.cone_nodes >= kMaxConeNodes) {
      hit_node_cap = true;
      break;
    }
    const auto [cur, depth] = queue.front();
    queue.pop_front();
    ++out.cone_nodes;
    if (depth > out.cone_depth) out.cone_depth = depth;

    if (const auto* arg = llvm::dyn_cast<llvm::Argument>(cur)) {
      arg_sources.push_back(format_ssa_operand(arg));
      continue;
    }

    if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(cur)) {
      if (is_cyclic_phi(phi, reach_cache)) {
        has_loop_phi = true;
        loop_phi_sources.push_back(format_ssa_operand(phi));
      } else {
        acyclic_phi_sources.push_back(format_ssa_operand(phi));
      }
      for (const llvm::Value* inc : phi->incoming_values()) {
        enqueue(inc, depth + 1);
      }
      continue;
    }

    if (const auto* li = llvm::dyn_cast<llvm::LoadInst>(cur)) {
      const llvm::Value* ptr = li->getPointerOperand();
      if (li->getPointerAddressSpace() == kTargetAS) {
        const llvm::TypeSize ts = dl.getTypeStoreSize(li->getType());
        const uint64_t load_bytes = (ts.isScalable() || ts.getFixedValue() == 0) ? 0 : ts.getFixedValue();
        if (auto cva = extract_const_target_va(ptr, dl, arch)) {
          bool handled_overlay = false;
          if (overlay && load_bytes > 0) {
            const bool mapped = overlay->is_mapped(*cva, static_cast<size_t>(load_bytes));
            const bool is_const = mapped && overlay->is_constant(*cva, static_cast<size_t>(load_bytes));
            if (is_const) {
              handled_overlay = true;
              if (writes.may_alias_const_overlay(li, *cva, load_bytes) ||
                  writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) {
                blocked_by_unknown_write = true;
                collect_preceding_write_blockers(writes, li, *cva, load_bytes, /*for_const_overlay=*/true, dl, arch,
                                                 unknown_write_sources, unknown_write_vas);
              }
            } else if (mapped) {
              handled_overlay = true;
              blocked_by_mutable_memory = true;
              mutable_mem_vas.push_back(*cva);
              MemoryMutability mut = MemoryMutability::Mutable;
              (void)overlay->read_byte(*cva, &mut);
              mutable_mem_sources.push_back(find_overlay_region_label(*overlay, *cva, mut));
            }
          }
          if (!handled_overlay) {
            if (writes.may_alias_const_overlay(li, *cva, load_bytes > 0 ? load_bytes : 1) ||
                writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) {
              blocked_by_unknown_write = true;
              collect_preceding_write_blockers(writes, li, *cva, load_bytes, /*for_const_overlay=*/true, dl, arch,
                                               unknown_write_sources, unknown_write_vas);
            }
          }
        } else {
          bool handled_base = false;
          if (auto base_va = find_mapped_base_va(ptr, dl, arch, overlay)) {
            const size_t check_bytes = static_cast<size_t>(load_bytes > 0 ? load_bytes : 1);
            if (overlay->is_constant(*base_va, check_bytes)) {
              handled_base = true;
              if (writes.has_preceding_unknown_write(li, /*for_const_overlay=*/true)) {
                blocked_by_unknown_write = true;
                collect_preceding_write_blockers(writes, li, *base_va, load_bytes, /*for_const_overlay=*/true, dl, arch,
                                                 unknown_write_sources, unknown_write_vas);
              }
            } else {
              handled_base = true;
              blocked_by_mutable_memory = true;
              mutable_mem_vas.push_back(*base_va);
              MemoryMutability mut = MemoryMutability::Mutable;
              (void)overlay->read_byte(*base_va, &mut);
              mutable_mem_sources.push_back(find_overlay_region_label(*overlay, *base_va, mut));
            }
          }
          if (!handled_base && writes.has_preceding_unknown_write(li, /*for_const_overlay=*/false)) {
            blocked_by_unknown_write = true;
            collect_preceding_write_blockers(writes, li, std::nullopt, load_bytes, /*for_const_overlay=*/false, dl,
                                             arch, unknown_write_sources, unknown_write_vas);
          }
          enqueue(ptr, depth + 1);
        }
      } else {
        enqueue(ptr, depth + 1);
      }
      continue;
    }

    if (const auto* cb = llvm::dyn_cast<llvm::CallBase>(cur)) {
      const llvm::Function* callee = cb->getCalledFunction();
      if (callee) {
        const llvm::StringRef name = callee->getName();
        const intrinsics::Kind ck = intrinsics::classify(name);
        if (ck == intrinsics::Kind::EntryReg) {
          std::string label = name.str();
          if (cb->arg_size() >= 1) {
            label += "(" + format_ssa_operand(cb->getArgOperand(0)) + ")";
          }
          arg_sources.push_back(std::move(label));
          continue;
        }
        if (llvm::isa<llvm::IntrinsicInst>(cb)) {
          for (const llvm::Value* arg : cb->args()) {
            enqueue(arg, depth + 1);
          }
          continue;
        }
        call_return_sources.push_back(name.str());
      } else if (cb->isInlineAsm()) {
        call_return_sources.emplace_back("inline_asm");
      } else {
        call_return_sources.emplace_back("indirect_call");
      }
      continue;
    }

    if (const auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
      for (const llvm::Value* op : inst->operands()) {
        enqueue(op, depth + 1);
      }
      continue;
    }

    if (const auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
      for (const llvm::Value* op : ce->operands()) {
        enqueue(op, depth + 1);
      }
      continue;
    }
  }

  FiniteDomainOptions fopts;
  fopts.max_leaves = kMaxFiniteLeaves;
  fopts.max_targets = kMaxFiniteTargets;
  fopts.max_depth = kMaxFiniteDepth;
  fopts.overlay = overlay;
  fopts.dt = &dt;
  fopts.may_alias_target_write = [&writes, ci](VA va, uint64_t size_bytes) {
    return writes.may_alias_const_overlay(ci, va, size_bytes);
  };
  const FiniteTargets ft = collect_finite_targets(target_op, fopts);
  for (const llvm::APInt& v : ft.values) {
    if (v.getBitWidth() <= 64) {
      out.candidate_targets.push_back(mask_va(v.getZExtValue(), arch));
    }
  }
  sort_and_dedup(out.candidate_targets);

  const bool finite_domain_overflow = ft.hit_cap || hit_node_cap;

  if (ft.certainty == DomainCertainty::CycleAssumed && !has_loop_phi) {
    has_loop_phi = true;
  }

  sort_and_dedup(unknown_write_sources);
  sort_and_dedup(unknown_write_vas);
  sort_and_dedup(mutable_mem_sources);
  sort_and_dedup(mutable_mem_vas);
  sort_and_dedup(loop_phi_sources);
  sort_and_dedup(acyclic_phi_sources);
  sort_and_dedup(call_return_sources);
  sort_and_dedup(arg_sources);

  if (blocked_by_unknown_write) {
    out.reason = "blocked_by_unknown_write";
    out.blocking_sources = std::move(unknown_write_sources);
    out.blocking_vas = std::move(unknown_write_vas);
    out.detail = "target depends on addrspace(1) load potentially invalidated by preceding write";
    if (!out.blocking_sources.empty()) {
      out.detail += " (" + join_preview(out.blocking_sources) + ")";
    } else if (!out.blocking_vas.empty()) {
      out.detail += " (" + join_vas_preview(out.blocking_vas) + ")";
    }
    out.suggestion =
        "mark non-clobbering calls with CallEffect(..., clobber_constant_memory=False) or mark table "
        "memory as MemoryMutability::Constant";
  } else if (blocked_by_mutable_memory) {
    out.reason = "blocked_by_mutable_memory";
    out.blocking_sources = std::move(mutable_mem_sources);
    out.blocking_vas = std::move(mutable_mem_vas);
    out.detail = "target depends on non-constant overlay memory";
    if (!out.blocking_vas.empty()) {
      out.detail += " at " + join_vas_preview(out.blocking_vas);
    }
    if (!out.blocking_sources.empty()) {
      out.detail += " [" + join_preview(out.blocking_sources) + "]";
    }
    out.suggestion = "model backing range with MemoryArena or mark immutable table via overlay.mark_const(va, size)";
  } else if (has_loop_phi) {
    out.reason = "dispatch_key_widened";
    out.blocking_sources = std::move(loop_phi_sources);
    out.detail = "loop-header PHI feeds indirect target cone";
    if (!out.blocking_sources.empty()) {
      out.detail += " (" + join_preview(out.blocking_sources) + ")";
    }
    out.suggestion = "add NodeKeySpec for the dispatch key register or enable recover_regs=True";
  } else if (finite_domain_overflow) {
    out.reason = "finite_domain_overflow";
    out.detail = hit_node_cap
                     ? "backward target cone exceeded traversal limit (" + std::to_string(kMaxConeNodes) + " nodes)"
                     : "finite-domain target set reached cap (" + std::to_string(kMaxFiniteTargets) + ")";
    out.suggestion = "refine NodeKeySpec or ConcolicIndirectSpec, or enable use_smt=True";
  } else if (!call_return_sources.empty()) {
    out.reason = "blocked_by_call_return";
    out.blocking_sources = std::move(call_return_sources);
    out.detail = "target depends on external call return value (" + join_preview(out.blocking_sources) + ")";
    out.suggestion = "specify CallEffect for callee or supply concrete targets via resume(site_targets=...)";
  } else if (!arg_sources.empty()) {
    out.reason = "symbolic_arg_dependent";
    out.blocking_sources = std::move(arg_sources);
    out.detail = "target depends on function argument or entry register (" + join_preview(out.blocking_sources) + ")";
    out.suggestion = "configure CallBoundarySpec(site_effects=...) or enable speculative_indirect_tail_calls=True";
  } else {
    out.reason = "unclassified_symbolic";
    out.blocking_sources = std::move(acyclic_phi_sources);
    out.detail = "target could not be statically resolved from backward def-use cone";
    out.suggestion = "inspect target slice IR or refine concolic/SMT options";
  }

  return out;
}

}  // namespace

std::vector<IndirectSiteBlocker> diagnose_indirect_sites(const llvm::Module& mod, Arch arch, const OverlayMap* overlay,
                                                         uint64_t filter_site_id) {
  std::vector<IndirectSiteBlocker> results;
  const llvm::DataLayout& dl = mod.getDataLayout();

  for (const llvm::Function& F : mod) {
    if (F.isDeclaration()) continue;

    std::vector<SiteRef> sites;
    for (const llvm::BasicBlock& BB : F) {
      for (const llvm::Instruction& I : BB) {
        const auto* ci = llvm::dyn_cast<llvm::CallInst>(&I);
        if (!ci) continue;
        const llvm::Function* callee = ci->getCalledFunction();
        if (!callee) continue;
        const intrinsics::Kind kind = intrinsics::classify(callee->getName());
        if (kind != intrinsics::Kind::JumpIndirect && kind != intrinsics::Kind::CallIndirect) continue;
        const uint64_t site_id = extract_site_id(ci, kind);
        if (filter_site_id != 0 && site_id != filter_site_id) continue;
        sites.push_back(SiteRef{ci, kind, site_id});
      }
    }

    if (sites.empty()) continue;

    const TargetWriteSummary writes = TargetWriteSummary::collect(F, arch);
    const llvm::DominatorTree dt(const_cast<llvm::Function&>(F));
    CfgReachabilityCache reach_cache;

    for (const SiteRef& ref : sites) {
      results.push_back(analyze_site(ref, dl, arch, overlay, writes, dt, reach_cache));
    }
  }

  std::sort(results.begin(), results.end(), [](const IndirectSiteBlocker& a, const IndirectSiteBlocker& b) {
    if (a.site_id != b.site_id) return a.site_id < b.site_id;
    if (a.insn_va != b.insn_va) return a.insn_va < b.insn_va;
    return a.block_name < b.block_name;
  });

  return results;
}

}  // namespace karyo::ir
