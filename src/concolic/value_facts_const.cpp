#include <karyo/llvm_compat.hpp>
#include <karyo/llvm_passes.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/smt_engine.hpp>
#include <karyo/value_facts.hpp>

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Passes/PassBuilder.h>

#include <opcodes.hh>

#include <algorithm>
#include <deque>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace karyo {

namespace {

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

// Breadth-first frontier expansion returning the set of nodes to expand within `(max_nodes, max_leaves)`.
// Any non-constant node reachable from `root` not in the returned set becomes a shared cutset leaf.
template <typename IsConstFn, typename IsExpandableFn, typename ForEachChildFn>
std::unordered_set<ValueId> build_bfs_cutset_expanded(ValueId root, size_t max_nodes, size_t max_leaves,
                                                      IsConstFn&& is_const, IsExpandableFn&& is_expandable,
                                                      ForEachChildFn&& for_each_child, bool* out_was_cut = nullptr) {
  std::unordered_set<ValueId> expanded, frontier, consts;
  std::deque<ValueId> q;
  frontier.insert(root);
  if (is_expandable(root)) q.push_back(root);
  bool cut = false;
  while (!q.empty()) {
    const ValueId u = q.front();
    q.pop_front();
    if (!frontier.contains(u)) continue;
    llvm::SmallVector<ValueId, 3> ch;
    for_each_child(u, [&](ValueId c) {
      if (c != 0 && std::find(ch.begin(), ch.end(), c) == ch.end()) ch.push_back(c);
    });
    size_t add_front = 0, add_const = 0;
    for (ValueId c : ch) {
      if (is_const(c)) add_const += !consts.contains(c);
      else if (!expanded.contains(c) && !frontier.contains(c)) ++add_front;
    }
    if (expanded.size() + frontier.size() + consts.size() + add_front + add_const > max_nodes ||
        frontier.size() - 1u + add_front > max_leaves) {
      cut = true;
      continue;
    }
    frontier.erase(u);
    expanded.insert(u);
    for (ValueId c : ch) {
      if (is_const(c)) consts.insert(c);
      else if (!expanded.contains(c) && frontier.insert(c).second && is_expandable(c)) q.push_back(c);
    }
  }
  if (out_was_cut) {
    *out_was_cut = cut || std::any_of(frontier.begin(), frontier.end(), is_expandable);
  }
  return expanded;
}

template <typename IsConstFn, typename IsExpandableFn, typename ForEachChildFn, typename CollectFn, typename EvalFn>
std::optional<uint64_t> prove_with_bfs_cutsets(ValueId root, std::initializer_list<size_t> cut_budgets,
                                               size_t max_leaves, IsConstFn&& is_const, IsExpandableFn&& is_expandable,
                                               ForEachChildFn&& for_each_child, CollectFn&& collect_fn,
                                               EvalFn&& eval_fn, bool* out_any_collected = nullptr) {
  if (collect_fn(nullptr)) {
    if (out_any_collected) *out_any_collected = true;
    return eval_fn();
  }
  bool any_collected = false;
  std::unordered_set<ValueId> prev_exp;
  for (size_t cut_nodes : cut_budgets) {
    auto bfs_exp = build_bfs_cutset_expanded(root, cut_nodes, max_leaves, is_const, is_expandable, for_each_child);
    if (bfs_exp.empty() || bfs_exp == prev_exp) continue;
    prev_exp = bfs_exp;
    if (!collect_fn(&bfs_exp)) continue;
    any_collected = true;
    if (auto res = eval_fn()) {
      if (out_any_collected) *out_any_collected = true;
      return res;
    }
  }
  if (out_any_collected) *out_any_collected = any_collected;
  return std::nullopt;
}

bool is_pure_bitwise_op(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_AND:
    case ghidra::CPUI_INT_OR:
    case ghidra::CPUI_INT_XOR:
    case ghidra::CPUI_INT_NEGATE:
      return true;
    default:
      return false;
  }
}

bool is_pure_bv_smt_op(uint32_t opcode) {
  return opcode == ValueGraph::kSelect || is_pure_int_pcode_op(opcode);
}

void run_probe_instcombine(llvm::Module& m) {
  llvm::PassBuilder pb;
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);
  llvm::ModulePassManager mpm;
  if (auto err = pb.parsePassPipeline(mpm, "function(instcombine<max-iterations=2;no-verify-fixpoint>)")) {
    llvm::consumeError(std::move(err));
    return;
  }
  mpm.run(m, mam);
}

}  // namespace

std::optional<uint64_t> ValueFacts::try_prove_const_truth_table(ValueId root) const {
  if (root == 0 || root >= graph_.size()) return std::nullopt;
  const ValueGraph::Node rn = graph_.node(root);
  if (rn.kind != ValueGraph::Kind::Op || rn.bits == 0 || rn.bits > 64 || !is_pure_bitwise_op(rn.opcode)) {
    return std::nullopt;
  }
  const unsigned width = rn.bits;

  constexpr size_t kMaxNodes = 256;
  constexpr size_t kMaxLeaves = 6;

  struct Step {
    enum class Kind : uint8_t { Const, Leaf, Op };
    Kind kind = Kind::Const;
    uint32_t opcode = 0;
    uint32_t a_idx = 0;
    uint32_t b_idx = 0;
    uint64_t imm = 0;
  };

  std::vector<Step> steps;
  std::unordered_map<ValueId, uint32_t> id_to_step;
  std::unordered_map<ValueId, uint32_t> leaf_to_var;
  uint32_t num_vars = 0;
  auto is_const_w = [&](ValueId id) {
    const ValueGraph::Node n = graph_.node(id);
    return n.kind == ValueGraph::Kind::Constant && n.bits == width;
  };
  auto is_exp_w = [&](ValueId id) {
    const ValueGraph::Node n = graph_.node(id);
    return n.kind == ValueGraph::Kind::Op && n.bits == width && is_pure_bitwise_op(n.opcode) && n.a != 0 &&
           graph_.bits(n.a) == width && (n.b == 0 || graph_.bits(n.b) == width);
  };

  auto collect_steps = [&](const std::unordered_set<ValueId>* allowed_expanded) -> bool {
    steps.clear();
    id_to_step.clear();
    leaf_to_var.clear();
    num_vars = 0;
    struct Frame {
      ValueId id;
      bool expanded;
    };
    std::vector<Frame> stk;
    stk.push_back({root, false});

    while (!stk.empty()) {
      const Frame f = stk.back();
      stk.pop_back();
      if (id_to_step.contains(f.id)) continue;
      if (steps.size() >= kMaxNodes) return false;

      const ValueGraph::Node n = graph_.node(f.id);
      if (n.kind == ValueGraph::Kind::Constant && n.bits == width) {
        id_to_step.emplace(f.id, static_cast<uint32_t>(steps.size()));
        steps.push_back(Step{Step::Kind::Const, 0, 0, 0, mask_bits(n.imm, width)});
        continue;
      }

      const bool expandable = allowed_expanded ? allowed_expanded->contains(f.id) : is_exp_w(f.id);
      if (!expandable) {
        uint32_t v_idx = 0;
        if (auto vit = leaf_to_var.find(f.id); vit != leaf_to_var.end()) {
          v_idx = vit->second;
        } else {
          if (num_vars >= kMaxLeaves) return false;
          v_idx = num_vars++;
          leaf_to_var.emplace(f.id, v_idx);
        }
        id_to_step.emplace(f.id, static_cast<uint32_t>(steps.size()));
        steps.push_back(Step{Step::Kind::Leaf, 0, v_idx, 0, 0});
        continue;
      }

      if (!f.expanded) {
        stk.push_back({f.id, true});
        if (n.b != 0 && !id_to_step.contains(n.b)) stk.push_back({n.b, false});
        if (!id_to_step.contains(n.a)) stk.push_back({n.a, false});
        continue;
      }

      id_to_step.emplace(f.id, static_cast<uint32_t>(steps.size()));
      steps.push_back(Step{Step::Kind::Op, n.opcode, id_to_step.at(n.a), (n.b != 0) ? id_to_step.at(n.b) : 0u, 0});
    }
    return !steps.empty() && num_vars > 0;
  };

  auto eval_current_steps = [&]() -> std::optional<uint64_t> {
    uint64_t basis[kMaxLeaves]{};
    for (uint32_t v = 0; v < num_vars; ++v) {
      uint64_t m = 0;
      for (unsigned lane = 0; lane < 64u; ++lane) {
        if ((lane >> v) & 1u) m |= (uint64_t{1} << lane);
      }
      basis[v] = m;
    }

    std::vector<uint64_t> vals(steps.size());
    uint64_t result = 0;
    for (unsigned bit = 0; bit < width; ++bit) {
      for (size_t i = 0; i < steps.size(); ++i) {
        const Step& s = steps[i];
        if (s.kind == Step::Kind::Const) {
          vals[i] = ((s.imm >> bit) & 1u) ? ~uint64_t{0} : uint64_t{0};
        } else if (s.kind == Step::Kind::Leaf) {
          vals[i] = basis[s.a_idx];
        } else {
          switch (static_cast<ghidra::OpCode>(s.opcode)) {
            case ghidra::CPUI_INT_AND:
              vals[i] = vals[s.a_idx] & vals[s.b_idx];
              break;
            case ghidra::CPUI_INT_OR:
              vals[i] = vals[s.a_idx] | vals[s.b_idx];
              break;
            case ghidra::CPUI_INT_XOR:
              vals[i] = vals[s.a_idx] ^ vals[s.b_idx];
              break;
            case ghidra::CPUI_INT_NEGATE:
              vals[i] = ~vals[s.a_idx];
              break;
            default:
              return std::nullopt;
          }
        }
      }
      const uint64_t r = vals.back();
      if (r == ~uint64_t{0}) {
        result |= (uint64_t{1} << bit);
      } else if (r != 0) {
        return std::nullopt;
      }
    }
    return mask_bits(result, width);
  };

  return prove_with_bfs_cutsets(
      root, {size_t{64}, kMaxNodes}, kMaxLeaves, is_const_w, is_exp_w,
      [&](ValueId u, auto&& cb) {
        const ValueGraph::Node n = graph_.node(u);
        cb(n.a);
        cb(n.b);
      },
      collect_steps, eval_current_steps);
}

std::optional<uint64_t> ValueFacts::try_prove_const_smt(ValueId root, bool* out_used_domain,
                                                        std::vector<ValueId>* out_leaves, bool* out_aborted) const {
  if (out_used_domain) *out_used_domain = false;
  if (out_leaves) out_leaves->clear();
  if (out_aborted) *out_aborted = false;
  if (root == 0 || root >= graph_.size()) return std::nullopt;
  const ValueGraph::Node rn = graph_.node(root);
  if (rn.kind != ValueGraph::Kind::Op || rn.bits == 0 || rn.bits > 64 || (rn.bits % 8u) != 0 ||
      !is_pure_bv_smt_op(rn.opcode)) {
    if (out_aborted) *out_aborted = true;
    return std::nullopt;
  }

  constexpr size_t kMaxNodes = 256;
  constexpr size_t kMaxLeaves = 32;

  std::vector<ValueId> order;
  std::unordered_map<ValueId, uint32_t> id_to_pos;
  std::unordered_map<ValueId, uint32_t> nonconst_refs;
  std::vector<ValueId> leaves;
  std::unordered_map<ValueId, uint32_t> leaf_to_arg;
  std::vector<uint64_t> cone_consts;

  auto is_expandable = [&](const ValueGraph::Node& n) -> bool {
    if (n.kind != ValueGraph::Kind::Op || n.bits == 0 || n.bits > 64 || (n.bits % 8u) != 0 ||
        !is_pure_bv_smt_op(n.opcode)) {
      return false;
    }
    auto ok_child = [&](ValueId cid) -> bool {
      if (cid == 0) return true;
      const unsigned cb = graph_.bits(cid);
      return cb > 0 && cb <= 64 && (cb % 8u) == 0;
    };
    if (!ok_child(n.a) || !ok_child(n.b)) return false;
    if (n.opcode == ValueGraph::kSelect && !ok_child(static_cast<ValueId>(n.imm))) return false;
    return true;
  };

  auto collect_order = [&](const std::unordered_set<ValueId>* allowed_expanded) -> bool {
    order.clear();
    id_to_pos.clear();
    nonconst_refs.clear();
    leaves.clear();
    leaf_to_arg.clear();
    cone_consts.clear();
    struct Frame {
      ValueId id;
      bool expanded;
    };
    std::vector<Frame> stk;
    stk.push_back({root, false});

    while (!stk.empty()) {
      const Frame f = stk.back();
      stk.pop_back();
      if (id_to_pos.contains(f.id)) continue;
      if (order.size() >= kMaxNodes) return false;

      const ValueGraph::Node n = graph_.node(f.id);
      if (n.kind == ValueGraph::Kind::Constant) {
        if (cone_consts.size() < 16) cone_consts.push_back(mask_bits(n.imm, n.bits));
        id_to_pos.emplace(f.id, static_cast<uint32_t>(order.size()));
        order.push_back(f.id);
        continue;
      }

      const bool expandable = allowed_expanded ? allowed_expanded->contains(f.id) : is_expandable(n);
      if (!expandable) {
        if (n.bits == 0 || n.bits > 64) return false;
        if (!leaf_to_arg.contains(f.id)) {
          if (leaves.size() >= kMaxLeaves) return false;
          leaf_to_arg.emplace(f.id, static_cast<uint32_t>(leaves.size()));
          leaves.push_back(f.id);
        }
        id_to_pos.emplace(f.id, static_cast<uint32_t>(order.size()));
        order.push_back(f.id);
        continue;
      }

      if (!f.expanded) {
        stk.push_back({f.id, true});
        auto note_child = [&](ValueId cid) {
          if (cid == 0) return;
          if (graph_.node(cid).kind != ValueGraph::Kind::Constant) ++nonconst_refs[cid];
          if (!id_to_pos.contains(cid)) stk.push_back({cid, false});
        };
        if (n.opcode == ValueGraph::kSelect) {
          note_child(n.b);
          note_child(n.a);
          note_child(static_cast<ValueId>(n.imm));
        } else {
          note_child(n.b);
          note_child(n.a);
        }
        continue;
      }

      id_to_pos.emplace(f.id, static_cast<uint32_t>(order.size()));
      order.push_back(f.id);
    }
    return !order.empty() && !leaves.empty();
  };

  auto try_prove_current_cone = [&](bool* cone_used_domain) -> std::optional<uint64_t> {
    bool used_domain = false;
    std::vector<std::vector<uint64_t>> leaf_domains(leaves.size());
    for (size_t i = 0; i < leaves.size(); ++i) {
      if (auto cit = custom_values_.find(leaves[i]); cit != custom_values_.end() && !cit->second.empty()) {
        leaf_domains[i] = cit->second;
        used_domain = true;
      }
    }
    if (cone_used_domain) *cone_used_domain = used_domain;

    bool has_shared_var = false;
    for (const auto& [cid, cnt] : nonconst_refs) {
      if (cnt >= 2) {
        has_shared_var = true;
        break;
      }
    }
    if (!used_domain && !has_shared_var) return std::nullopt;

    std::sort(cone_consts.begin(), cone_consts.end());
    cone_consts.erase(std::unique(cone_consts.begin(), cone_consts.end()), cone_consts.end());

    std::vector<uint64_t> probe_seeds = {0ULL, ~uint64_t{0}, 1ULL, uint64_t{1} << 63, (uint64_t{1} << 63) - 1ULL};
    for (uint64_t c : cone_consts) {
      probe_seeds.push_back(c);
      probe_seeds.push_back(c - 1ULL);
      probe_seeds.push_back(c + 1ULL);
    }
    const size_t total_probes = probe_seeds.size() + 4u;

    std::mt19937_64 rng(static_cast<uint64_t>(root) * 2654435761ULL + 17ULL);
    std::vector<uint64_t> pvals(order.size());
    uint64_t candidate = 0;
    for (size_t p = 0; p < total_probes; ++p) {
      std::vector<uint64_t> lvals(leaves.size());
      for (size_t i = 0; i < leaves.size(); ++i) {
        const unsigned lb = graph_.bits(leaves[i]);
        if (!leaf_domains[i].empty()) {
          const auto& dom = leaf_domains[i];
          lvals[i] = (p < dom.size()) ? dom[p] : dom[static_cast<size_t>(rng() % dom.size())];
        } else if (p < probe_seeds.size()) {
          const size_t seed_idx = (p == 0 || leaves.size() == 1) ? p : ((p + i * 3u) % probe_seeds.size());
          uint64_t s = probe_seeds[seed_idx];
          if (seed_idx == 3 && lb < 64) s = uint64_t{1} << (lb - 1u);
          else if (seed_idx == 4 && lb < 64) s = (uint64_t{1} << (lb - 1u)) - 1ULL;
          lvals[i] = mask_bits(s, lb);
        } else {
          lvals[i] = mask_bits(rng(), lb);
        }
      }

      for (size_t i = 0; i < order.size(); ++i) {
        const ValueId nid = order[i];
        const ValueGraph::Node n = graph_.node(nid);
        if (n.kind == ValueGraph::Kind::Constant) {
          pvals[i] = mask_bits(n.imm, n.bits);
        } else if (auto lit = leaf_to_arg.find(nid); lit != leaf_to_arg.end()) {
          pvals[i] = lvals[lit->second];
        } else if (n.opcode == ValueGraph::kSelect) {
          const uint64_t cv = pvals[id_to_pos.at(static_cast<ValueId>(n.imm))];
          const uint64_t tv = pvals[id_to_pos.at(n.a)];
          const uint64_t fv = pvals[id_to_pos.at(n.b)];
          auto v = graph_.apply(nid, tv, fv, cv, image_);
          if (!v) return std::nullopt;
          pvals[i] = *v;
        } else {
          const uint64_t va = (n.a != 0) ? pvals[id_to_pos.at(n.a)] : 0ULL;
          const uint64_t vb = (n.b != 0) ? pvals[id_to_pos.at(n.b)] : 0ULL;
          auto v = graph_.apply(nid, va, vb, 0, image_);
          if (!v) return std::nullopt;
          pvals[i] = *v;
        }
      }
      const uint64_t res = pvals.back();
      if (p == 0) {
        candidate = res;
      } else if (res != candidate) {
        return std::nullopt;
      }
    }

    llvm::LLVMContext lctx;
    llvm::Module lmod("karyo_vf_const_probe", lctx);
    std::vector<llvm::Type*> arg_tys;
    arg_tys.reserve(leaves.size());
    for (ValueId lid : leaves) {
      arg_tys.push_back(llvm::Type::getIntNTy(lctx, graph_.bits(lid)));
    }
    llvm::Type* ret_ty = llvm::Type::getIntNTy(lctx, rn.bits);
    auto* fty = llvm::FunctionType::get(ret_ty, arg_tys, false);
    auto* fn = llvm::Function::Create(fty, llvm::Function::ExternalLinkage, "probe", lmod);
    for (llvm::Argument& arg : fn->args()) {
      arg.addAttr(llvm::Attribute::NoUndef);
    }
    auto* bb = llvm::BasicBlock::Create(lctx, "entry", fn);
    llvm::IRBuilder<> ir(bb);

    std::vector<llvm::Value*> lvals(order.size(), nullptr);
    for (size_t i = 0; i < order.size(); ++i) {
      const ValueId nid = order[i];
      const ValueGraph::Node n = graph_.node(nid);
      if (n.kind == ValueGraph::Kind::Constant) {
        lvals[i] = llvm::ConstantInt::get(llvm::Type::getIntNTy(lctx, n.bits), mask_bits(n.imm, n.bits));
      } else if (auto lit = leaf_to_arg.find(nid); lit != leaf_to_arg.end()) {
        lvals[i] = fn->getArg(lit->second);
      } else if (n.opcode == ValueGraph::kSelect) {
        llvm::Value* cv = lvals[id_to_pos.at(static_cast<ValueId>(n.imm))];
        llvm::Value* i1_c = ir.CreateICmpNE(cv, llvm::ConstantInt::get(cv->getType(), 0));
        llvm::Value* tv = coerce_pcode_int(ir, lvals[id_to_pos.at(n.a)], n.bits);
        llvm::Value* fv = coerce_pcode_int(ir, lvals[id_to_pos.at(n.b)], n.bits);
        lvals[i] = ir.CreateSelect(i1_c, tv, fv);
      } else {
        llvm::SmallVector<llvm::Value*, 2> inps;
        if (n.a != 0) inps.push_back(lvals[id_to_pos.at(n.a)]);
        if (n.b != 0) inps.push_back(lvals[id_to_pos.at(n.b)]);
        const uint32_t out_bytes = std::max<uint32_t>(1u, n.bits / 8u);
        llvm::Value* r = lower_pure_pcode_op(ir, lmod, n.opcode, inps, out_bytes, n.imm);
        if (!r || ir.GetInsertBlock() != bb) return std::nullopt;
        if (r->getType()->getIntegerBitWidth() != n.bits) {
          r = coerce_pcode_int(ir, r, n.bits);
        }
        lvals[i] = r;
      }
    }
    ir.CreateRet(coerce_pcode_int(ir, lvals.back(), rn.bits));

    // Simplify stacked linear/bitwise MBA identities before handing the cone to Bitwuzla
    // (only reached after all concrete probes matched `candidate`).
    auto get_const_ret = [&]() -> std::optional<uint64_t> {
      if (fn->size() != 1) return std::nullopt;
      auto* r = llvm::dyn_cast_or_null<llvm::ReturnInst>(llvm_compat::get_terminator_or_null(&fn->getEntryBlock()));
      if (!r || !r->getReturnValue()) return std::nullopt;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(r->getReturnValue()); ci && ci->getBitWidth() <= 64) {
        return mask_bits(ci->getZExtValue(), rn.bits);
      }
      return std::nullopt;
    };
    if (order.size() >= 16) {
      passes::simplify_mba(lmod);
      if (!get_const_ret()) {
        run_probe_instcombine(lmod);
        if (!get_const_ret()) {
          passes::simplify_mba(lmod);
          if (!get_const_ret()) {
            run_probe_instcombine(lmod);
          }
        }
      }
      if (auto cv = get_const_ret(); cv && *cv == candidate) {
        return candidate;
      }
    }

    if (SmtEngine::prove_pure_return_constant(lmod, *fn, candidate, leaf_domains, /*timeout_ms=*/50)) {
      return candidate;
    }
    return std::nullopt;
  };

  bool any_collected = false;
  bool any_used_domain = false;
  bool winning_used_domain = false;
  std::vector<ValueId> winning_leaves;
  std::vector<ValueId> all_leaves;
  std::unordered_set<ValueId> all_leaves_seen;
  auto res = prove_with_bfs_cutsets(
      root, {size_t{64}, size_t{128}, kMaxNodes}, kMaxLeaves,
      [&](ValueId id) { return graph_.node(id).kind == ValueGraph::Kind::Constant; },
      [&](ValueId id) { return is_expandable(graph_.node(id)); },
      [&](ValueId u, auto&& cb) {
        const ValueGraph::Node n = graph_.node(u);
        cb(n.a);
        cb(n.b);
        if (n.opcode == ValueGraph::kSelect) cb(static_cast<ValueId>(n.imm));
      },
      collect_order,
      [&]() {
        bool used_domain = false;
        auto r = try_prove_current_cone(&used_domain);
        if (r) {
          winning_used_domain = used_domain;
          winning_leaves = leaves;
        } else {
          any_used_domain |= used_domain;
          for (ValueId lv : leaves) {
            if (all_leaves_seen.insert(lv).second) all_leaves.push_back(lv);
          }
        }
        return r;
      },
      &any_collected);
  if (!any_collected) {
    if (out_aborted) *out_aborted = true;
    return std::nullopt;
  }
  if (res) {
    if (out_used_domain) *out_used_domain = winning_used_domain;
    if (out_leaves) *out_leaves = std::move(winning_leaves);
  } else {
    if (out_used_domain) *out_used_domain = any_used_domain;
    if (out_leaves) *out_leaves = std::move(all_leaves);
  }
  return res;
}

}  // namespace karyo
