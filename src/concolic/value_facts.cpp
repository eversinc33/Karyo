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

#include <opcodes.hh>

#include <algorithm>
#include <bit>
#include <deque>
#include <numeric>
#include <random>
#include <stdexcept>

namespace karyo {

namespace {

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

ValueFacts::KnownBits zext_or_trunc_kb(ValueFacts::KnownBits kb, unsigned src_bits, unsigned out_bits) {
  const uint64_t out_mask = mask_bits(~uint64_t{0}, out_bits);
  if (out_bits <= src_bits) {
    return {kb.zero & out_mask, kb.one & out_mask};
  }
  const uint64_t src_mask = mask_bits(~uint64_t{0}, src_bits);
  const uint64_t hi_zero = out_mask & ~src_mask;
  return {(kb.zero & src_mask) | hi_zero, kb.one & src_mask};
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

}  // namespace

ValueFacts::ValueFacts(ValueGraph& graph, ValueGraph::ImageRead image) : graph_(graph), image_(std::move(image)) {}

void ValueFacts::clear_caches() {
  known_bits_cache_.clear();
  sources_cache_.clear();
  cases_cache_.clear();
  value_set_cache_.clear();
  apart_cache_.clear();
  const_oracle_cache_.clear();
}

ValueFacts::KnownBits ValueFacts::known_bits(ValueId root) const {
  if (root == 0 || root >= graph_.size()) return {};
  if (auto it = known_bits_cache_.find(root); it != known_bits_cache_.end()) {
    return it->second;
  }

  // Iterative post-order traversal over the `ValueGraph` DAG.
  struct Frame {
    ValueId id;
    bool expanded;
  };
  std::vector<Frame> stack;
  stack.push_back({root, false});

  while (!stack.empty()) {
    const Frame f = stack.back();
    stack.pop_back();
    if (known_bits_cache_.contains(f.id)) continue;

    if (f.id == 0 || f.id >= graph_.size()) {
      known_bits_cache_.emplace(f.id, KnownBits{});
      continue;
    }
    const ValueGraph::Node n = graph_.node(f.id);
    if (n.bits == 0 || n.bits > 64) {
      known_bits_cache_.emplace(f.id, KnownBits{});
      continue;
    }
    const uint64_t mask = mask_bits(~uint64_t{0}, n.bits);

    if (n.kind == ValueGraph::Kind::Constant) {
      const uint64_t v = mask_bits(n.imm, n.bits);
      known_bits_cache_.emplace(f.id, KnownBits{mask & ~v, v});
      continue;
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      if (auto cit = custom_values_.find(f.id); cit != custom_values_.end() && !cit->second.empty()) {
        uint64_t all_one = mask;
        uint64_t any_one = 0;
        for (uint64_t v : cit->second) {
          all_one &= v;
          any_one |= v;
        }
        known_bits_cache_.emplace(f.id, KnownBits{mask & ~any_one, all_one & mask});
      } else {
        known_bits_cache_.emplace(f.id, KnownBits{});
      }
      continue;
    }

    // Boolean ops always produce `{0, 1}` regardless of operand widths/values.
    if (is_boolean_pcode_op(n.opcode)) {
      known_bits_cache_.emplace(f.id, KnownBits{mask & ~uint64_t{1}, 0});
      continue;
    }

    const auto opc = static_cast<ghidra::OpCode>(n.opcode);
    ValueId kids[2] = {0, 0};
    size_t n_kids = 0;
    if (n.opcode == ValueGraph::kSelect) {
      kids[0] = n.a;
      kids[1] = n.b;
      n_kids = 2;
    } else {
      switch (opc) {
        case ghidra::CPUI_INT_AND:
        case ghidra::CPUI_INT_OR:
        case ghidra::CPUI_INT_XOR:
        case ghidra::CPUI_INT_ADD:
        case ghidra::CPUI_INT_SUB:
        case ghidra::CPUI_PIECE:
          kids[0] = n.a;
          kids[1] = n.b;
          n_kids = 2;
          break;
        case ghidra::CPUI_INT_NEGATE:
        case ghidra::CPUI_INT_ZEXT:
        case ghidra::CPUI_INT_SEXT:
        case ghidra::CPUI_SUBPIECE:
        case ghidra::CPUI_INT_LEFT:
        case ghidra::CPUI_INT_RIGHT:
        case ghidra::CPUI_INT_SRIGHT:
          kids[0] = n.a;
          n_kids = 1;
          break;
        default:
          known_bits_cache_.emplace(f.id, KnownBits{});
          continue;
      }
    }

    if (!f.expanded) {
      bool any_missing = false;
      for (size_t i = 0; i < n_kids; ++i) {
        if (kids[i] != 0 && !known_bits_cache_.contains(kids[i])) {
          any_missing = true;
          break;
        }
      }
      if (any_missing) {
        stack.push_back({f.id, true});
        for (size_t i = n_kids; i > 0; --i) {
          const ValueId k = kids[i - 1];
          if (k != 0 && !known_bits_cache_.contains(k)) {
            stack.push_back({k, false});
          }
        }
        continue;
      }
    }

    const KnownBits raw_a = (n.a != 0) ? known_bits_cache_.at(n.a) : KnownBits{};
    const KnownBits raw_b = (n.b != 0 && known_bits_cache_.contains(n.b)) ? known_bits_cache_.at(n.b) : KnownBits{};
    const unsigned a_bits = (n.a != 0) ? graph_.bits(n.a) : 0u;
    const unsigned b_bits = (n.b != 0) ? graph_.bits(n.b) : 0u;
    KnownBits res{};

    if (n.opcode == ValueGraph::kSelect) {
      if (a_bits > 0 && a_bits <= 64 && b_bits > 0 && b_bits <= 64) {
        const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
        const KnownBits kb = zext_or_trunc_kb(raw_b, b_bits, n.bits);
        res.zero = (ka.zero & kb.zero) & mask;
        res.one = (ka.one & kb.one) & mask;
      }
    } else if (a_bits > 0 && a_bits <= 64) {
      switch (opc) {
        case ghidra::CPUI_INT_AND:
          if (b_bits > 0 && b_bits <= 64) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            const KnownBits kb = zext_or_trunc_kb(raw_b, b_bits, n.bits);
            res.zero = (ka.zero | kb.zero) & mask;
            res.one = (ka.one & kb.one) & mask;
          }
          break;
        case ghidra::CPUI_INT_OR:
          if (b_bits > 0 && b_bits <= 64) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            const KnownBits kb = zext_or_trunc_kb(raw_b, b_bits, n.bits);
            res.one = (ka.one | kb.one) & mask;
            res.zero = (ka.zero & kb.zero) & mask;
          }
          break;
        case ghidra::CPUI_INT_XOR:
          if (b_bits > 0 && b_bits <= 64) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            const KnownBits kb = zext_or_trunc_kb(raw_b, b_bits, n.bits);
            res.one = ((ka.one & kb.zero) | (ka.zero & kb.one)) & mask;
            res.zero = ((ka.zero & kb.zero) | (ka.one & kb.one)) & mask;
          }
          break;
        case ghidra::CPUI_INT_NEGATE: {
          const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
          res.one = ka.zero & mask;
          res.zero = ka.one & mask;
          break;
        }
        case ghidra::CPUI_INT_ZEXT:
          res = zext_or_trunc_kb(raw_a, a_bits, n.bits);
          break;
        case ghidra::CPUI_INT_SEXT: {
          if (n.bits <= a_bits) {
            res = {raw_a.zero & mask, raw_a.one & mask};
          } else {
            const uint64_t src_mask = mask_bits(~uint64_t{0}, a_bits);
            const uint64_t hi_mask = mask & ~src_mask;
            const uint64_t sign_bit = uint64_t{1} << (a_bits - 1u);
            res.one = raw_a.one & src_mask;
            res.zero = raw_a.zero & src_mask;
            if (raw_a.one & sign_bit) {
              res.one |= hi_mask;
            } else if (raw_a.zero & sign_bit) {
              res.zero |= hi_mask;
            }
          }
          break;
        }
        case ghidra::CPUI_SUBPIECE: {
          if (n.imm >= 8 || n.imm * 8u >= a_bits) {
            res = {mask, 0};
          } else {
            const unsigned sh = static_cast<unsigned>(n.imm * 8u);
            const unsigned rem = a_bits - sh;
            res = zext_or_trunc_kb({raw_a.zero >> sh, raw_a.one >> sh}, rem, n.bits);
          }
          break;
        }
        case ghidra::CPUI_PIECE: {
          if (b_bits > 0 && b_bits <= 64) {
            const unsigned lo_bits = (n.imm >= 8) ? 64u : static_cast<unsigned>(n.imm * 8u);
            const unsigned lo_w = std::min<unsigned>(n.bits, lo_bits);
            const KnownBits lo_k = (lo_w > 0) ? zext_or_trunc_kb(raw_b, b_bits, lo_w) : KnownBits{};
            res = lo_k;
            if (lo_bits < n.bits) {
              const unsigned hi_w = n.bits - lo_bits;
              const KnownBits hi_k = zext_or_trunc_kb(raw_a, a_bits, hi_w);
              res.one |= (hi_k.one << lo_bits) & mask;
              res.zero |= (hi_k.zero << lo_bits) & mask;
            }
          }
          break;
        }
        case ghidra::CPUI_INT_LEFT: {
          if (auto sh_c = graph_.constant_of(n.b)) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            if (*sh_c >= n.bits) {
              res = {mask, 0};
            } else if (*sh_c == 0) {
              res = ka;
            } else {
              const unsigned sh = static_cast<unsigned>(*sh_c);
              const uint64_t low_zero = (uint64_t{1} << sh) - 1u;
              res.one = mask_bits(ka.one << sh, n.bits);
              res.zero = mask_bits((ka.zero << sh) | low_zero, n.bits);
            }
          }
          break;
        }
        case ghidra::CPUI_INT_RIGHT: {
          if (auto sh_c = graph_.constant_of(n.b)) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            if (*sh_c >= n.bits) {
              res = {mask, 0};
            } else if (*sh_c == 0) {
              res = ka;
            } else {
              const unsigned sh = static_cast<unsigned>(*sh_c);
              const uint64_t hi_zero = mask & ~mask_bits(~uint64_t{0}, n.bits - sh);
              res.one = mask_bits(ka.one >> sh, n.bits);
              res.zero = mask_bits((ka.zero >> sh) | hi_zero, n.bits);
            }
          }
          break;
        }
        case ghidra::CPUI_INT_SRIGHT: {
          if (auto sh_c = graph_.constant_of(n.b)) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            const uint64_t sign_bit = uint64_t{1} << (n.bits - 1u);
            if (*sh_c >= n.bits) {
              res.one = (ka.one & sign_bit) ? mask : 0;
              res.zero = (ka.zero & sign_bit) ? mask : 0;
            } else if (*sh_c == 0) {
              res = ka;
            } else {
              const unsigned sh = static_cast<unsigned>(*sh_c);
              const uint64_t hi_mask = mask & ~mask_bits(~uint64_t{0}, n.bits - sh);
              res.one = mask_bits(ka.one >> sh, n.bits) | ((ka.one & sign_bit) ? hi_mask : 0);
              res.zero = mask_bits(ka.zero >> sh, n.bits) | ((ka.zero & sign_bit) ? hi_mask : 0);
            }
          }
          break;
        }
        case ghidra::CPUI_INT_ADD:
          if (b_bits > 0 && b_bits <= 64) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            const KnownBits kb = zext_or_trunc_kb(raw_b, b_bits, n.bits);
            const uint64_t a_min = ka.one;
            const uint64_t a_max = mask & ~ka.zero;
            const uint64_t b_min = kb.one;
            const uint64_t b_max = mask & ~kb.zero;
            const uint64_t sum_min = mask_bits(a_min + b_min, n.bits);
            const uint64_t sum_max = mask_bits(a_max + b_max, n.bits);
            const uint64_t unk = mask & ((sum_min ^ sum_max) | ~(ka.zero | ka.one) | ~(kb.zero | kb.one));
            res.one = sum_min & ~unk;
            res.zero = mask & ~sum_min & ~unk;
          }
          break;
        case ghidra::CPUI_INT_SUB:
          if (b_bits > 0 && b_bits <= 64) {
            const KnownBits ka = zext_or_trunc_kb(raw_a, a_bits, n.bits);
            const KnownBits kb = zext_or_trunc_kb(raw_b, b_bits, n.bits);
            const uint64_t a_min = ka.one;
            const uint64_t a_max = mask & ~ka.zero;
            const uint64_t b_not_min = kb.zero;
            const uint64_t b_not_max = mask & ~kb.one;
            const uint64_t sum_min = mask_bits(a_min + b_not_min + uint64_t{1}, n.bits);
            const uint64_t sum_max = mask_bits(a_max + b_not_max + uint64_t{1}, n.bits);
            const uint64_t unk = mask & ((sum_min ^ sum_max) | ~(ka.zero | ka.one) | ~(kb.zero | kb.one));
            res.one = sum_min & ~unk;
            res.zero = mask & ~sum_min & ~unk;
          }
          break;
        default:
          break;
      }
    }

    res.zero &= mask;
    res.one &= mask;
    known_bits_cache_.emplace(f.id, res);
  }

  return known_bits_cache_.at(root);
}

bool ValueFacts::is_explicit_source(ValueId id) const {
  if (id == 0 || id >= graph_.size()) return false;
  if (custom_values_.contains(id)) return true;
  const ValueGraph::Node& n = graph_.node(id);
  if (n.kind == ValueGraph::Kind::Unknown) {
    return n.bits >= 1 && n.bits <= kMaxSourceBits;
  }
  return false;
}

size_t ValueFacts::source_domain_size(ValueId source) const {
  if (auto it = custom_values_.find(source); it != custom_values_.end()) {
    return it->second.size();
  }
  const ValueGraph::Node& n = graph_.node(source);
  if (n.bits == 0 || n.bits > 64) return 0;
  const KnownBits kb = known_bits(source);
  const uint64_t unk = mask_bits(~(kb.zero | kb.one), n.bits);
  const unsigned w = static_cast<unsigned>(std::popcount(unk));
  const size_t kb_sz = (w <= kMaxSourceBits) ? (size_t{1} << w) : 0;
  if (n.kind == ValueGraph::Kind::Op) {
    if (const auto* vs = eval_value_set(source); vs && !vs->empty() && (kb_sz == 0 || vs->size() < kb_sz)) {
      return vs->size();
    }
  }
  return kb_sz;
}

std::vector<uint64_t> ValueFacts::source_values(ValueId source) const {
  if (auto it = custom_values_.find(source); it != custom_values_.end()) {
    return it->second;
  }
  const ValueGraph::Node& n = graph_.node(source);
  if (n.bits == 0 || n.bits > 64) return {};
  const KnownBits kb = known_bits(source);
  const uint64_t unk = mask_bits(~(kb.zero | kb.one), n.bits);
  const unsigned w = static_cast<unsigned>(std::popcount(unk));
  const size_t kb_sz = (w <= kMaxSourceBits) ? (size_t{1} << w) : 0;
  if (n.kind == ValueGraph::Kind::Op) {
    if (const auto* vs = eval_value_set(source); vs && !vs->empty() && (kb_sz == 0 || vs->size() < kb_sz)) {
      return *vs;
    }
  }
  if (kb_sz == 0) return {};
  std::vector<uint64_t> out;
  out.reserve(kb_sz);
  uint64_t sub = 0;
  do {
    out.push_back(kb.one | sub);
    sub = (sub - unk) & unk;
  } while (sub != 0);
  return out;
}

void ValueFacts::set_values(ValueId unknown, std::vector<uint64_t> values) {
  if (unknown == 0 || unknown >= graph_.size()) {
    throw std::invalid_argument("ValueFacts::set_values requires valid ValueId");
  }
  const unsigned width = graph_.bits(unknown);
  if (width == 0 || width > 64) {
    throw std::invalid_argument("ValueFacts::set_values requires width in [1, 64]");
  }
  if (values.empty()) {
    throw std::invalid_argument("ValueFacts::set_values requires non-empty domain");
  }
  for (uint64_t& v : values) {
    v = mask_bits(v, width);
  }
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  if (auto it = custom_values_.find(unknown); it != custom_values_.end() && it->second == values) {
    return;
  }
  custom_values_[unknown] = std::move(values);
  // Invalidate cached results that may depend on `unknown`.
  clear_caches();
}

void ValueFacts::clear_values(ValueId unknown) {
  if (custom_values_.erase(unknown) > 0) {
    clear_caches();
  }
}

const std::vector<uint64_t>* ValueFacts::registered_values(ValueId unknown) const {
  auto it = custom_values_.find(unknown);
  return (it != custom_values_.end()) ? &it->second : nullptr;
}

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

  if (!collect_steps(nullptr)) {
    auto bfs_exp =
        build_bfs_cutset_expanded(root, kMaxNodes, kMaxLeaves, is_const_w, is_exp_w, [&](ValueId u, auto&& cb) {
          const ValueGraph::Node n = graph_.node(u);
          cb(n.a);
          cb(n.b);
        });
    if (bfs_exp.empty() || !collect_steps(&bfs_exp)) return std::nullopt;
  }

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

  if (!collect_order(nullptr)) {
    auto bfs_exp = build_bfs_cutset_expanded(
        root, kMaxNodes, kMaxLeaves, [&](ValueId id) { return graph_.node(id).kind == ValueGraph::Kind::Constant; },
        [&](ValueId id) { return is_expandable(graph_.node(id)); },
        [&](ValueId u, auto&& cb) {
          const ValueGraph::Node n = graph_.node(u);
          cb(n.a);
          cb(n.b);
          if (n.opcode == ValueGraph::kSelect) cb(static_cast<ValueId>(n.imm));
        });
    if (bfs_exp.empty() || !collect_order(&bfs_exp)) {
      if (out_aborted) *out_aborted = true;
      return std::nullopt;
    }
  }
  if (out_leaves) *out_leaves = leaves;

  // Gather optional registered finite domains for leaves.
  bool used_domain = false;
  std::vector<std::vector<uint64_t>> leaf_domains(leaves.size());
  for (size_t i = 0; i < leaves.size(); ++i) {
    if (auto cit = custom_values_.find(leaves[i]); cit != custom_values_.end() && !cit->second.empty()) {
      leaf_domains[i] = cit->second;
      used_domain = true;
    }
  }
  if (out_used_domain) *out_used_domain = used_domain;

  // A read-once expression tree with no constrained leaf domains cannot cancel its own variables
  // into a non-trivial MBA constant (and single-leaf masks/shifts are already caught by `KnownBits`).
  bool has_shared_var = false;
  for (const auto& [cid, cnt] : nonconst_refs) {
    if (cnt >= 2) {
      has_shared_var = true;
      break;
    }
  }
  if (!used_domain && !has_shared_var) return std::nullopt;

  // Fast concrete probe filter (corner values, constants appearing in the cone +/- 1, plus random probes)
  // using single-owner `ValueGraph::apply` so non-constant comparisons/expressions reject in <1us.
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
        // Diversify leaf assignments across corner seeds so multi-leaf differences (`a - b`, `a == b`)
        // falsify immediately rather than aliasing every leaf to the same value.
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

  // All probes matched `candidate`: lower the pure cone via single-owner `lower_pure_pcode_op` and
  // formally prove `ret == candidate` via read-only `SmtEngine::prove_pure_return_constant`.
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

  if (SmtEngine::prove_pure_return_constant(lmod, *fn, candidate, leaf_domains, /*timeout_ms=*/50)) {
    return candidate;
  }
  return std::nullopt;
}

std::optional<uint64_t> ValueFacts::prove_constant(ValueId id, const Constraints* path, bool allow_smt) {
  if (id == 0 || id >= graph_.size()) return std::nullopt;
  if (auto c = graph_.constant_of(id)) return c;
  const ValueGraph::Node n = graph_.node(id);
  if (n.bits == 0 || n.bits > 64) return std::nullopt;

  const bool has_path = (path != nullptr && !path->empty());
  auto uncond_entry_blocks_smt = [&](const UncondConstEntry& e) -> bool {
    if (e.value.has_value() || e.aborted) return true;
    for (ValueId lv : e.leaves) {
      if (custom_values_.contains(lv)) return false;
    }
    return true;
  };
  if (auto uit = uncond_const_cache_.find(id); uit != uncond_const_cache_.end() && uit->second.value.has_value()) {
    return uit->second.value;
  }
  if (auto it = const_oracle_cache_.find(id); it != const_oracle_cache_.end()) {
    if (it->second.kind == ConstOracleKind::Const) return it->second.value;
    if (!has_path && (it->second.kind == ConstOracleKind::FullNonConst || !allow_smt)) return std::nullopt;
  }

  // Tier 1a: `KnownBits` (instant for constants, single-element domains, and bitwise masks).
  const uint64_t mask = mask_bits(~uint64_t{0}, n.bits);
  const KnownBits kb = known_bits(id);
  if ((kb.zero | kb.one) == mask) {
    const uint64_t c = kb.one & mask;
    const_oracle_cache_[id] = ConstOracleEntry{ConstOracleKind::Const, c};
    return c;
  }

  // Tier 1b: Finite-domain enumeration (handles small sources & path constraints).
  if (auto vals = values(id, 1, path); vals && vals->size() == 1) {
    const uint64_t c = (*vals)[0];
    if (!has_path) const_oracle_cache_[id] = ConstOracleEntry{ConstOracleKind::Const, c};
    return c;
  }

  if (n.kind != ValueGraph::Kind::Op) {
    if (!has_path) const_oracle_cache_[id] = ConstOracleEntry{ConstOracleKind::FullNonConst, 0};
    return std::nullopt;
  }

  // If oracle was already computed as non-constant under current domains at this tier, avoid re-running under `path`.
  if (auto it = const_oracle_cache_.find(id);
      it != const_oracle_cache_.end() && (it->second.kind == ConstOracleKind::FullNonConst || !allow_smt)) {
    return std::nullopt;
  }

  // Tier 2: Exact 64-lane bit-parallel truth table for pure bitwise cones (sub-microsecond, zero solver calls).
  auto uit = uncond_const_cache_.find(id);
  if (uit == uncond_const_cache_.end()) {
    if (auto tc = try_prove_const_truth_table(id)) {
      uncond_const_cache_[id] = UncondConstEntry{*tc, {}, false};
      const_oracle_cache_[id] = ConstOracleEntry{ConstOracleKind::Const, *tc};
      return *tc;
    }
  }

  if (!allow_smt) {
    if (!const_oracle_cache_.contains(id)) {
      const_oracle_cache_[id] = ConstOracleEntry{ConstOracleKind::FastNonConst, 0};
    }
    return std::nullopt;
  }

  // Tier 3: Probe-guarded Bitwuzla proof for mixed-arithmetic/bitwise MBA cones (address/VIP/transfer boundaries).
  if (uit == uncond_const_cache_.end() || !uncond_entry_blocks_smt(uit->second)) {
    bool used_domain = false;
    std::vector<ValueId> cone_leaves;
    bool cone_aborted = false;
    if (auto sc = try_prove_const_smt(id, &used_domain, &cone_leaves, &cone_aborted)) {
      if (!used_domain) uncond_const_cache_[id] = UncondConstEntry{*sc, {}, false};
      const_oracle_cache_[id] = ConstOracleEntry{ConstOracleKind::Const, *sc};
      return *sc;
    }
    if (!used_domain) {
      uncond_const_cache_[id] = UncondConstEntry{std::nullopt, std::move(cone_leaves), cone_aborted};
    }
  }

  const_oracle_cache_[id] = ConstOracleEntry{ConstOracleKind::FullNonConst, 0};
  return std::nullopt;
}

ValueId ValueFacts::collapse_const_subexprs(ValueId id) {
  if (id == 0 || id >= graph_.size()) return id;
  if (graph_.constant_of(id).has_value() || sources(id) != nullptr) return id;

  std::unordered_map<ValueId, ValueId> memo;
  std::function<ValueId(ValueId, unsigned)> go = [&](ValueId cur, unsigned depth) -> ValueId {
    if (cur == 0 || cur >= graph_.size() || depth > 64) return cur;
    if (auto it = memo.find(cur); it != memo.end()) return it->second;
    const ValueGraph::Node n = graph_.node(cur);
    if (n.kind != ValueGraph::Kind::Op) {
      memo.emplace(cur, cur);
      return cur;
    }
    if (sources(cur) != nullptr) {
      memo.emplace(cur, cur);
      return cur;
    }
    if (auto c = prove_constant(cur)) {
      const ValueId cv = graph_.constant(*c, n.bits);
      memo.emplace(cur, cv);
      return cv;
    }
    ValueId res = cur;
    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cid = static_cast<ValueId>(n.imm);
      const ValueId nc = go(cid, depth + 1);
      const ValueId na = go(n.a, depth + 1);
      const ValueId nb = go(n.b, depth + 1);
      if (nc != cid || na != n.a || nb != n.b) {
        res = graph_.select(nc, na, nb);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      const ValueId na = go(n.a, depth + 1);
      if (na != n.a) {
        res = graph_.image_load(na, static_cast<unsigned>(n.imm));
      }
    } else {
      const ValueId na = (n.a != 0) ? go(n.a, depth + 1) : 0;
      const ValueId nb = (n.b != 0) ? go(n.b, depth + 1) : 0;
      if (na != n.a || nb != n.b) {
        res = graph_.op(n.opcode, na, nb, n.bits, n.imm);
      }
    }
    if (res != cur && !graph_.constant_of(res) && sources(res) == nullptr) {
      if (auto c = prove_constant(res)) {
        res = graph_.constant(*c, graph_.bits(res));
      }
    }
    memo.emplace(cur, res);
    return res;
  };
  return go(id, 0);
}

const std::vector<ValueId>* ValueFacts::sources(ValueId root) {
  if (auto it = sources_cache_.find(root); it != sources_cache_.end()) {
    return it->second ? &(*it->second) : nullptr;
  }

  // Iterative post-order traversal to avoid stack overflow on deep DAGs.
  struct Frame {
    ValueId id;
    bool expanded;
  };
  std::vector<Frame> stack;
  stack.push_back({root, false});

  while (!stack.empty()) {
    const Frame f = stack.back();
    stack.pop_back();
    if (sources_cache_.contains(f.id)) continue;

    if (f.id == 0 || f.id >= graph_.size()) {
      sources_cache_.emplace(f.id, std::nullopt);
      continue;
    }
    const ValueGraph::Node n = graph_.node(f.id);
    if (n.bits == 0 || n.bits > 64) {
      sources_cache_.emplace(f.id, std::nullopt);
      continue;
    }
    if (n.kind == ValueGraph::Kind::Constant) {
      sources_cache_.emplace(f.id, std::vector<ValueId>{});
      continue;
    }
    if (is_explicit_source(f.id)) {
      sources_cache_.emplace(f.id, std::vector<ValueId>{f.id});
      continue;
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      sources_cache_.emplace(f.id, std::nullopt);
      continue;
    }

    const bool is_float_op = (n.opcode >= static_cast<uint32_t>(ghidra::CPUI_FLOAT_EQUAL) &&
                              n.opcode <= static_cast<uint32_t>(ghidra::CPUI_FLOAT_ROUND));
    ValueId kids[3] = {0, 0, 0};
    size_t n_kids = 0;
    if (!is_float_op) {
      if (n.opcode == ValueGraph::kSelect) {
        kids[0] = static_cast<ValueId>(n.imm);
        kids[1] = n.a;
        kids[2] = n.b;
        n_kids = 3;
      } else if (n.opcode == ValueGraph::kImageLoad) {
        kids[0] = n.a;
        n_kids = 1;
      } else {
        kids[0] = n.a;
        n_kids = 1;
        if (n.b != 0) {
          kids[1] = n.b;
          n_kids = 2;
        }
      }
    }

    if (!f.expanded && !is_float_op) {
      bool any_missing = false;
      for (size_t i = 0; i < n_kids; ++i) {
        if (kids[i] != 0 && !sources_cache_.contains(kids[i])) {
          any_missing = true;
          break;
        }
      }
      if (any_missing) {
        stack.push_back({f.id, true});
        for (size_t i = n_kids; i > 0; --i) {
          const ValueId k = kids[i - 1];
          if (k != 0 && !sources_cache_.contains(k)) {
            stack.push_back({k, false});
          }
        }
        continue;
      }
    }

    bool children_ok = false;
    std::vector<ValueId> merged;
    if (!is_float_op) {
      children_ok = true;
      for (size_t i = 0; i < n_kids; ++i) {
        const ValueId k = kids[i];
        if (k == 0) continue;
        auto kit = sources_cache_.find(k);
        if (kit == sources_cache_.end() || !kit->second) {
          children_ok = false;
          break;
        }
        merged.insert(merged.end(), kit->second->begin(), kit->second->end());
      }
      if (children_ok) {
        std::sort(merged.begin(), merged.end());
        merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
        size_t prod = 1;
        for (ValueId s : merged) {
          const size_t d = source_domain_size(s);
          if (d == 0 || prod > kMaxCases / d) {
            children_ok = false;
            break;
          }
          prod *= d;
        }
      }
    }

    if (children_ok) {
      sources_cache_.emplace(f.id, std::move(merged));
      continue;
    }

    // Fallback leaf abstraction: when exact child Cartesian product exceeds `kMaxCases` or hits an
    // unbounded condition, abstract `f.id` as a finite source if either a sound bottom-up finite
    // value set (`eval_value_set`, e.g. deep join ladders or `select(unbounded_cond, C1, C2)`) or
    // `KnownBits` (<= `kMaxSourceBits` unknown bits) bounds its domain (`source_values` picks the
    // strictly tighter of the two).
    if (const auto* vs = eval_value_set(f.id); vs && !vs->empty()) {
      sources_cache_.emplace(f.id, std::vector<ValueId>{f.id});
      continue;
    }
    const KnownBits kb = known_bits(f.id);
    const uint64_t unk = mask_bits(~(kb.zero | kb.one), n.bits);
    if (static_cast<unsigned>(std::popcount(unk)) <= kMaxSourceBits) {
      sources_cache_.emplace(f.id, std::vector<ValueId>{f.id});
      continue;
    }
    sources_cache_.emplace(f.id, std::nullopt);
  }

  auto it = sources_cache_.find(root);
  return (it != sources_cache_.end() && it->second) ? &(*it->second) : nullptr;
}

bool ValueFacts::compute_cases(ValueId id, std::vector<uint64_t>& out) {
  const auto* srcs = sources(id);
  if (!srcs) return false;

  const size_t k = srcs->size();
  std::vector<std::vector<uint64_t>> doms(k);
  std::vector<size_t> strides(k, 1);
  size_t total = 1;
  for (size_t i = 0; i < k; ++i) {
    doms[i] = source_values((*srcs)[i]);
    if (doms[i].empty() || total > kMaxCases / doms[i].size()) return false;
    total *= doms[i].size();
  }
  for (size_t i = k; i > 0; --i) {
    strides[i - 1] = (i == k) ? 1 : (strides[i] * doms[i].size());
  }

  std::unordered_map<ValueId, size_t> src_index;
  src_index.reserve(k * 2);
  for (size_t i = 0; i < k; ++i) {
    src_index.emplace((*srcs)[i], i);
  }

  std::unordered_map<ValueId, std::vector<uint64_t>> owned_cols;
  std::unordered_map<ValueId, const std::vector<uint64_t>*> cols;
  auto store_col = [&](ValueId cid, std::vector<uint64_t>&& vec) {
    auto [it, _] = owned_cols.insert_or_assign(cid, std::move(vec));
    cols[cid] = &it->second;
  };
  struct Frame {
    ValueId id;
    bool expanded;
  };
  std::vector<Frame> stack;
  stack.push_back({id, false});

  while (!stack.empty()) {
    const Frame f = stack.back();
    stack.pop_back();
    if (cols.contains(f.id)) continue;

    if (auto sit = src_index.find(f.id); sit != src_index.end()) {
      const size_t idx = sit->second;
      const auto& d = doms[idx];
      const size_t stride = strides[idx];
      const size_t dsz = d.size();
      std::vector<uint64_t> col(total);
      for (size_t r = 0; r < total; ++r) {
        col[r] = d[(r / stride) % dsz];
      }
      store_col(f.id, std::move(col));
      work_done_ += total;
      continue;
    }

    // Reuse previously cached sub-expression columns without re-evaluating ancestor DAGs.
    if (f.id != id) {
      if (auto cit = cases_cache_.find(f.id); cit != cases_cache_.end() && cit->second) {
        const auto& cached = *cit->second;
        const auto* csrcs = sources(f.id);
        if (csrcs) {
          if (*csrcs == *srcs && cached.size() == total) {
            cols.emplace(f.id, &cached);
            continue;
          }
          const size_t ck = csrcs->size();
          std::vector<size_t> map_pos(ck);
          std::vector<size_t> c_sizes(ck);
          std::vector<size_t> c_strides(ck, 1);
          size_t c_total = 1;
          bool subset_ok = true;
          for (size_t ci = 0; ci < ck; ++ci) {
            auto pit = src_index.find((*csrcs)[ci]);
            if (pit == src_index.end()) {
              subset_ok = false;
              break;
            }
            map_pos[ci] = pit->second;
            c_sizes[ci] = doms[pit->second].size();
            if (c_sizes[ci] == 0 || c_total > cached.size() / c_sizes[ci]) {
              subset_ok = false;
              break;
            }
            c_total *= c_sizes[ci];
          }
          if (subset_ok && c_total == cached.size()) {
            for (size_t ci = ck; ci > 0; --ci) {
              c_strides[ci - 1] = (ci == ck) ? 1 : (c_strides[ci] * c_sizes[ci]);
            }
            std::vector<uint64_t> col(total);
            if (ck == 0) {
              std::fill(col.begin(), col.end(), cached[0]);
            } else {
              for (size_t r = 0; r < total; ++r) {
                size_t cr = 0;
                for (size_t ci = 0; ci < ck; ++ci) {
                  const size_t si = map_pos[ci];
                  cr += ((r / strides[si]) % doms[si].size()) * c_strides[ci];
                }
                col[r] = cached[cr];
              }
            }
            store_col(f.id, std::move(col));
            work_done_ += total;
            continue;
          }
        }
      }
    }

    const ValueGraph::Node& n = graph_.node(f.id);
    if (n.kind == ValueGraph::Kind::Constant) {
      store_col(f.id, std::vector<uint64_t>(total, n.imm));
      work_done_ += total;
      continue;
    }
    if (n.kind != ValueGraph::Kind::Op || n.bits == 0 || n.bits > 64) {
      return false;
    }

    if (!f.expanded) {
      stack.push_back({f.id, true});
      if (n.opcode == ValueGraph::kSelect) {
        const ValueId cond_id = static_cast<ValueId>(n.imm);
        if (!cols.contains(n.b)) stack.push_back({n.b, false});
        if (!cols.contains(n.a)) stack.push_back({n.a, false});
        if (!cols.contains(cond_id)) stack.push_back({cond_id, false});
      } else if (n.opcode == ValueGraph::kImageLoad) {
        if (!cols.contains(n.a)) stack.push_back({n.a, false});
      } else {
        if (n.b != 0 && !cols.contains(n.b)) stack.push_back({n.b, false});
        if (!cols.contains(n.a)) stack.push_back({n.a, false});
      }
      continue;
    }

    std::vector<uint64_t> col(total);
    if (n.opcode == ValueGraph::kSelect) {
      const auto& cc = *cols.at(static_cast<ValueId>(n.imm));
      const auto& ca = *cols.at(n.a);
      const auto& cb = *cols.at(n.b);
      const unsigned cbits = graph_.bits(static_cast<ValueId>(n.imm));
      for (size_t r = 0; r < total; ++r) {
        col[r] = (mask_bits(cc[r], cbits) != 0) ? mask_bits(ca[r], n.bits) : mask_bits(cb[r], n.bits);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      const auto& ca = *cols.at(n.a);
      for (size_t r = 0; r < total; ++r) {
        auto v = graph_.apply(f.id, ca[r], 0, 0, image_);
        if (!v) return false;
        col[r] = *v;
      }
    } else {
      const auto& ca = *cols.at(n.a);
      const std::vector<uint64_t>* cb_ptr = (n.b != 0) ? cols.at(n.b) : nullptr;
      for (size_t r = 0; r < total; ++r) {
        auto v = graph_.apply(f.id, ca[r], cb_ptr ? (*cb_ptr)[r] : 0, 0, image_);
        if (!v) return false;
        col[r] = *v;
      }
    }
    work_done_ += total;
    store_col(f.id, std::move(col));
  }

  auto oit = owned_cols.find(id);
  if (oit != owned_cols.end()) {
    out = std::move(oit->second);
  } else {
    out = *cols.at(id);
  }
  return true;
}

const std::vector<uint64_t>* ValueFacts::cases(ValueId id) {
  if (auto it = cases_cache_.find(id); it != cases_cache_.end()) {
    return it->second ? &(*it->second) : nullptr;
  }
  ++questions_;
  std::vector<uint64_t> c;
  if (compute_cases(id, c)) {
    largest_question_ = std::max<uint64_t>(largest_question_, c.size());
    cases_cache_[id] = std::move(c);
    return &(*cases_cache_[id]);
  }
  cases_cache_[id] = std::nullopt;
  return nullptr;
}

const ValueFacts::Apart* ValueFacts::apart(ValueId id) {
  if (auto it = apart_cache_.find(id); it != apart_cache_.end()) {
    return it->second ? &(*it->second) : nullptr;
  }
  const auto* srcs = sources(id);
  const auto* c = cases(id);
  if (!srcs || !c) {
    apart_cache_[id] = std::nullopt;
    return nullptr;
  }
  Apart ap;
  ap.from = *srcs;
  ap.values.reserve(srcs->size());
  for (ValueId s : *srcs) {
    ap.values.push_back(source_values(s));
  }
  ap.cases = *c;
  apart_cache_[id] = std::move(ap);
  return &(*apart_cache_[id]);
}

std::optional<std::vector<uint64_t>> ValueFacts::values(ValueId id, size_t limit, const Constraints* path) {
  if (id == 0 || id >= graph_.size()) return std::nullopt;

  auto is_valid_constraint = [](const Constraint& con) -> bool {
    if (con.sources.size() != con.sizes.size() || con.allowed.empty()) return false;
    size_t prod = 1;
    for (size_t sz : con.sizes) {
      if (sz == 0 || prod > con.allowed.size() / sz) return false;
      prod *= sz;
    }
    return prod == con.allowed.size();
  };

  if (path && !path->empty()) {
    for (const auto& con : *path) {
      if (!con || !is_valid_constraint(*con)) continue;
      bool any_allowed = false;
      for (bool b : con->allowed) {
        if (b) {
          any_allowed = true;
          break;
        }
      }
      if (!any_allowed) {
        return std::vector<uint64_t>{};
      }
    }
  }

  if (auto c = graph_.constant_of(id)) {
    if (limit == 0) return std::nullopt;
    return std::vector<uint64_t>{*c};
  }
  const auto* srcs = sources(id);
  const auto* row_vals = cases(id);
  if (!srcs || !row_vals) return std::nullopt;

  const size_t total = row_vals->size();
  std::vector<bool> active(total, true);

  if (path && !path->empty()) {
    const size_t k = srcs->size();
    std::vector<size_t> sizes(k);
    std::vector<size_t> strides(k, 1);
    std::unordered_map<ValueId, size_t> src_pos;
    for (size_t i = 0; i < k; ++i) {
      sizes[i] = source_domain_size((*srcs)[i]);
      src_pos.emplace((*srcs)[i], i);
    }
    for (size_t i = k; i > 0; --i) {
      strides[i - 1] = (i == k) ? 1 : (strides[i] * sizes[i]);
    }

    for (const auto& con : *path) {
      if (!con || !is_valid_constraint(*con)) continue;
      const size_t ck = con->sources.size();
      std::vector<size_t> c_strides(ck, 1);
      for (size_t i = ck; i > 0; --i) {
        c_strides[i - 1] = (i == ck) ? 1 : (c_strides[i] * con->sizes[i]);
      }

      // Identify shared sources between `con` and `srcs`.
      std::vector<std::pair<size_t, size_t>> shared;  // (pos_in_con, pos_in_srcs)
      for (size_t ci = 0; ci < ck; ++ci) {
        if (auto it = src_pos.find(con->sources[ci]); it != src_pos.end()) {
          if (con->sizes[ci] == sizes[it->second]) {
            shared.emplace_back(ci, it->second);
          }
        }
      }
      if (shared.empty()) continue;

      if (shared.size() == ck) {
        // Exact full match: every source of `con` is in `srcs`.
        for (size_t r = 0; r < total; ++r) {
          if (!active[r]) continue;
          size_t cr = 0;
          for (const auto& [ci, si] : shared) {
            const size_t digit = (r / strides[si]) % sizes[si];
            cr += digit * c_strides[ci];
          }
          if (cr < con->allowed.size() && !con->allowed[cr]) {
            active[r] = false;
          }
        }
      } else {
        // Project `con` existentially onto the shared sources so extra sources in `con` still restrict `srcs`.
        size_t proj_total = 1;
        std::vector<size_t> proj_strides(shared.size(), 1);
        for (size_t j = 0; j < shared.size(); ++j) {
          proj_total *= con->sizes[shared[j].first];
        }
        for (size_t j = shared.size(); j > 0; --j) {
          proj_strides[j - 1] = (j == shared.size()) ? 1 : (proj_strides[j] * con->sizes[shared[j].first]);
        }
        std::vector<bool> proj_allowed(proj_total, false);
        for (size_t cr = 0; cr < con->allowed.size(); ++cr) {
          if (!con->allowed[cr]) continue;
          size_t pr = 0;
          for (size_t j = 0; j < shared.size(); ++j) {
            const size_t ci = shared[j].first;
            const size_t digit = (cr / c_strides[ci]) % con->sizes[ci];
            pr += digit * proj_strides[j];
          }
          proj_allowed[pr] = true;
        }
        for (size_t r = 0; r < total; ++r) {
          if (!active[r]) continue;
          size_t pr = 0;
          for (size_t j = 0; j < shared.size(); ++j) {
            const size_t si = shared[j].second;
            const size_t digit = (r / strides[si]) % sizes[si];
            pr += digit * proj_strides[j];
          }
          if (!proj_allowed[pr]) {
            active[r] = false;
          }
        }
      }
    }
  }

  std::vector<uint64_t> out;
  out.reserve(std::min<size_t>(limit + 1, total));
  for (size_t r = 0; r < total; ++r) {
    if (!active[r]) continue;
    const uint64_t v = (*row_vals)[r];
    if (std::find(out.begin(), out.end(), v) == out.end()) {
      if (out.size() >= limit) return std::nullopt;
      out.push_back(v);
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::shared_ptr<const ValueFacts::Constraint> ValueFacts::constraint_that(ValueId id, uint64_t value, bool differs) {
  const auto* srcs = sources(id);
  const auto* row_vals = cases(id);
  if (!srcs || !row_vals) return nullptr;

  auto con = std::make_shared<Constraint>();
  con->sources = *srcs;
  con->sizes.reserve(srcs->size());
  for (ValueId s : *srcs) {
    con->sizes.push_back(source_domain_size(s));
  }
  con->allowed.resize(row_vals->size());
  for (size_t r = 0; r < row_vals->size(); ++r) {
    con->allowed[r] = differs ? ((*row_vals)[r] != value) : ((*row_vals)[r] == value);
  }
  return con;
}

ValueFacts::Constraints ValueFacts::constraints_that(ValueId id, uint64_t value, bool differs) {
  Constraints out;
  struct Item {
    ValueId id;
    uint64_t value;
    bool differs;
    std::shared_ptr<const Constraint> fallback;
    size_t out_mark;
    bool is_finalize;
  };
  std::vector<Item> work;
  work.push_back({id, value, differs, nullptr, 0, false});

  while (!work.empty()) {
    Item cur = std::move(work.back());
    work.pop_back();

    if (cur.is_finalize) {
      if (out.size() == cur.out_mark && cur.fallback) {
        out.push_back(std::move(cur.fallback));
      }
      continue;
    }

    auto c = constraint_that(cur.id, cur.value, cur.differs);
    if (c) {
      bool any_allowed = false;
      for (bool b : c->allowed) {
        if (b) {
          any_allowed = true;
          break;
        }
      }
      const bool is_self_leaf = (c->sources.size() == 1 && c->sources[0] == cur.id);
      // Return directly when `id` factored over its underlying sources, or when contradictory (all-false).
      if (!any_allowed || !is_self_leaf) {
        out.push_back(std::move(c));
        continue;
      }
    }

    // Decompose conjunctions when the combined expression exceeded `kMaxCases` (returning nullopt or a self-leaf):
    // - `(a && b) != 0` or `(a & b) != 0` => `a != 0` AND `b != 0`
    // - `(a || b) == 0` or `(a | b) == 0` => `a == 0` AND `b == 0`
    bool decomposed = false;
    if (cur.id != 0 && cur.id < graph_.size()) {
      const ValueGraph::Node n = graph_.node(cur.id);
      if (n.kind == ValueGraph::Kind::Op) {
        const auto opc = static_cast<ghidra::OpCode>(n.opcode);
        const bool want_nonzero = (cur.differs && cur.value == 0) || (!cur.differs && cur.value != 0);
        const bool want_zero = (!cur.differs && cur.value == 0);

        if (want_nonzero && (opc == ghidra::CPUI_BOOL_AND || opc == ghidra::CPUI_INT_AND)) {
          work.push_back({0, 0, false, std::move(c), out.size(), true});
          work.push_back({n.b, 0, true, nullptr, 0, false});
          work.push_back({n.a, 0, true, nullptr, 0, false});
          decomposed = true;
        } else if (want_zero && (opc == ghidra::CPUI_BOOL_OR || opc == ghidra::CPUI_INT_OR)) {
          work.push_back({0, 0, false, std::move(c), out.size(), true});
          work.push_back({n.b, 0, false, nullptr, 0, false});
          work.push_back({n.a, 0, false, nullptr, 0, false});
          decomposed = true;
        }
      }
    }
    if (!decomposed && c) {
      out.push_back(std::move(c));
    }
  }
  return out;
}

const std::vector<uint64_t>* ValueFacts::eval_value_set(ValueId root) const {
  constexpr size_t kMaxValueSet = 64;
  constexpr size_t kMaxPairProduct = 256;
  constexpr size_t kMaxWalkNodes = 4096;

  if (root == 0 || root >= graph_.size()) return nullptr;
  if (auto it = value_set_cache_.find(root); it != value_set_cache_.end()) {
    return it->second ? &(*it->second) : nullptr;
  }

  struct Frame {
    ValueId id;
    bool expanded;
  };
  std::vector<Frame> stack;
  stack.push_back({root, false});
  size_t visited = 0;

  while (!stack.empty()) {
    const Frame f = stack.back();
    stack.pop_back();
    if (value_set_cache_.contains(f.id)) continue;
    if (++visited > kMaxWalkNodes) return nullptr;

    if (f.id == 0 || f.id >= graph_.size()) {
      value_set_cache_.emplace(f.id, std::nullopt);
      continue;
    }
    const ValueGraph::Node n = graph_.node(f.id);
    if (n.bits == 0 || n.bits > 64) {
      value_set_cache_.emplace(f.id, std::nullopt);
      continue;
    }
    if (n.kind == ValueGraph::Kind::Constant) {
      value_set_cache_.emplace(f.id, std::vector<uint64_t>{mask_bits(n.imm, n.bits)});
      continue;
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      if (auto cit = custom_values_.find(f.id);
          cit != custom_values_.end() && !cit->second.empty() && cit->second.size() <= kMaxValueSet) {
        value_set_cache_.emplace(f.id, cit->second);
      } else {
        value_set_cache_.emplace(f.id, std::nullopt);
      }
      continue;
    }

    const bool is_float_op = (n.opcode >= static_cast<uint32_t>(ghidra::CPUI_FLOAT_EQUAL) &&
                              n.opcode <= static_cast<uint32_t>(ghidra::CPUI_FLOAT_ROUND));
    if (is_float_op) {
      value_set_cache_.emplace(f.id, std::nullopt);
      continue;
    }

    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cond_id = static_cast<ValueId>(n.imm);
      if (auto cc = graph_.constant_of(cond_id)) {
        const ValueId live = (*cc != 0) ? n.a : n.b;
        if (!f.expanded && !value_set_cache_.contains(live)) {
          stack.push_back({f.id, true});
          stack.push_back({live, false});
          continue;
        }
        auto lit = value_set_cache_.find(live);
        value_set_cache_.emplace(f.id, (lit != value_set_cache_.end()) ? lit->second : std::nullopt);
        continue;
      }
      if (!f.expanded) {
        stack.push_back({f.id, true});
        if (!value_set_cache_.contains(n.a)) stack.push_back({n.a, false});
        if (n.b != n.a && !value_set_cache_.contains(n.b)) stack.push_back({n.b, false});
        continue;
      }
      auto ait = value_set_cache_.find(n.a);
      auto bit = value_set_cache_.find(n.b);
      if (ait == value_set_cache_.end() || !ait->second || bit == value_set_cache_.end() || !bit->second) {
        value_set_cache_.emplace(f.id, std::nullopt);
        continue;
      }
      std::vector<uint64_t> merged;
      merged.reserve(ait->second->size() + bit->second->size());
      merged.insert(merged.end(), ait->second->begin(), ait->second->end());
      merged.insert(merged.end(), bit->second->begin(), bit->second->end());
      std::sort(merged.begin(), merged.end());
      merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
      if (merged.size() > kMaxValueSet) {
        value_set_cache_.emplace(f.id, std::nullopt);
      } else {
        value_set_cache_.emplace(f.id, std::move(merged));
      }
      continue;
    }

    if (n.opcode == ValueGraph::kImageLoad) {
      if (!image_) {
        value_set_cache_.emplace(f.id, std::nullopt);
        continue;
      }
      if (!f.expanded) {
        stack.push_back({f.id, true});
        if (!value_set_cache_.contains(n.a)) stack.push_back({n.a, false});
        continue;
      }
      auto ait = value_set_cache_.find(n.a);
      if (ait == value_set_cache_.end() || !ait->second || ait->second->empty()) {
        value_set_cache_.emplace(f.id, std::nullopt);
        continue;
      }
      std::vector<uint64_t> out;
      out.reserve(ait->second->size());
      bool ok = true;
      for (uint64_t va : *ait->second) {
        auto v = image_(va, static_cast<unsigned>(n.imm));
        if (!v) {
          ok = false;
          break;
        }
        out.push_back(mask_bits(*v, n.bits));
      }
      if (!ok) {
        value_set_cache_.emplace(f.id, std::nullopt);
        continue;
      }
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
      if (out.size() > kMaxValueSet) {
        value_set_cache_.emplace(f.id, std::nullopt);
      } else {
        value_set_cache_.emplace(f.id, std::move(out));
      }
      continue;
    }

    if (n.a == 0) {
      value_set_cache_.emplace(f.id, std::nullopt);
      continue;
    }
    if (!f.expanded) {
      stack.push_back({f.id, true});
      if (!value_set_cache_.contains(n.a)) stack.push_back({n.a, false});
      if (n.b != 0 && n.b != n.a && !value_set_cache_.contains(n.b)) stack.push_back({n.b, false});
      continue;
    }

    auto ait = value_set_cache_.find(n.a);
    if (ait == value_set_cache_.end() || !ait->second || ait->second->empty()) {
      value_set_cache_.emplace(f.id, std::nullopt);
      continue;
    }
    std::vector<uint64_t> out;
    bool ok = true;
    if (n.b == 0) {
      out.reserve(ait->second->size());
      for (uint64_t va : *ait->second) {
        auto v = graph_.apply(f.id, va, 0, 0, image_);
        if (!v) {
          ok = false;
          break;
        }
        out.push_back(*v);
      }
    } else {
      auto bit = value_set_cache_.find(n.b);
      if (bit == value_set_cache_.end() || !bit->second || bit->second->empty() ||
          ait->second->size() > kMaxPairProduct / bit->second->size()) {
        value_set_cache_.emplace(f.id, std::nullopt);
        continue;
      }
      out.reserve(ait->second->size() * bit->second->size());
      for (uint64_t va : *ait->second) {
        for (uint64_t vb : *bit->second) {
          auto v = graph_.apply(f.id, va, vb, 0, image_);
          if (!v) {
            ok = false;
            break;
          }
          out.push_back(*v);
        }
        if (!ok) break;
      }
    }
    if (!ok) {
      value_set_cache_.emplace(f.id, std::nullopt);
      continue;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.size() > kMaxValueSet) {
      value_set_cache_.emplace(f.id, std::nullopt);
    } else {
      value_set_cache_.emplace(f.id, std::move(out));
    }
  }

  auto it = value_set_cache_.find(root);
  return (it != value_set_cache_.end() && it->second) ? &(*it->second) : nullptr;
}

std::vector<std::pair<ValueId, uint64_t>> ValueFacts::decided_by(ValueId id, uint64_t value) {
  std::vector<std::pair<ValueId, uint64_t>> out;
  const Apart* ap = apart(id);
  if (!ap || ap->from.empty() || ap->cases.empty()) return out;

  const size_t k = ap->from.size();
  std::vector<size_t> strides(k, 1);
  for (size_t i = k; i > 0; --i) {
    strides[i - 1] = (i == k) ? 1 : (strides[i] * ap->values[i].size());
  }

  std::vector<bool> seen(k, false);
  std::vector<bool> unique(k, true);
  std::vector<uint64_t> val(k, 0);
  size_t matches = 0;

  for (size_t r = 0; r < ap->cases.size(); ++r) {
    if (ap->cases[r] != value) continue;
    ++matches;
    for (size_t j = 0; j < k; ++j) {
      if (!unique[j]) continue;
      const size_t digit = (r / strides[j]) % ap->values[j].size();
      const uint64_t sv = ap->values[j][digit];
      if (!seen[j]) {
        seen[j] = true;
        val[j] = sv;
      } else if (val[j] != sv) {
        unique[j] = false;
      }
    }
  }

  if (matches == 0) return out;
  for (size_t j = 0; j < k; ++j) {
    if (seen[j] && unique[j]) {
      out.emplace_back(ap->from[j], val[j]);
    }
  }
  return out;
}

ValueId ValueFacts::with_known(ValueId id, const std::map<ValueId, uint64_t>& known,
                               std::unordered_map<ValueId, ValueId>& memo, const Constraints* path) {
  if (id == 0 || id >= graph_.size()) return id;
  if (graph_.node(id).kind == ValueGraph::Kind::Constant) return id;

  std::unordered_set<ValueId> path_sources;
  std::unordered_map<ValueId, uint64_t> path_forced;
  if (path && !path->empty()) {
    for (const auto& con : *path) {
      if (!con || con->sources.size() != con->sizes.size()) continue;
      for (ValueId s : con->sources) {
        path_sources.insert(s);
      }
    }
    // Solve each individually constrained source once (fast 1-source projection; never walks op DAGs).
    for (ValueId s : path_sources) {
      if (known.contains(s)) continue;
      if (auto vals = values(s, 1, path); vals && vals->size() == 1) {
        path_forced.emplace(s, (*vals)[0]);
      }
    }
  }

  auto shares_path_source = [&](ValueId v, size_t max_prod) -> bool {
    if (path_sources.empty() || v == 0 || v >= graph_.size()) return false;
    const auto* srcs = sources(v);
    if (!srcs) return false;
    bool hit = false;
    size_t prod = 1;
    for (ValueId s : *srcs) {
      if (path_sources.contains(s)) hit = true;
      const size_t d = source_domain_size(s);
      if (d == 0 || prod > max_prod / d) return false;
      prod *= d;
    }
    return hit;
  };

  auto try_fold_under_path = [&](ValueId v, size_t max_prod) -> ValueId {
    if (v == 0 || v >= graph_.size()) return v;
    const unsigned bits = graph_.bits(v);
    if (bits == 0 || bits > 64 || graph_.constant_of(v).has_value()) return v;
    if (!shares_path_source(v, max_prod)) return v;
    if (auto vals = values(v, 1, path); vals && vals->size() == 1) {
      return graph_.constant((*vals)[0], bits);
    }
    return v;
  };

  std::function<ValueId(ValueId, unsigned)> go = [&](ValueId cur, unsigned depth) -> ValueId {
    if (cur == 0 || cur >= graph_.size()) return cur;
    if (auto it = memo.find(cur); it != memo.end()) return it->second;
    if (depth > 512) return cur;

    // Copy `Node` by value because recursive `go(...)` calls can append to `graph_.nodes_` and reallocate.
    const ValueGraph::Node n = graph_.node(cur);
    if (auto kit = known.find(cur); kit != known.end() && n.bits <= 64) {
      const ValueId res = graph_.constant(kit->second, n.bits);
      memo.emplace(cur, res);
      return res;
    }
    if (auto pit = path_forced.find(cur); pit != path_forced.end() && n.bits <= 64) {
      const ValueId res = graph_.constant(pit->second, n.bits);
      memo.emplace(cur, res);
      return res;
    }
    if (n.kind == ValueGraph::Kind::Constant || n.kind == ValueGraph::Kind::Unknown) {
      memo.emplace(cur, cur);
      return cur;
    }

    ValueId res = cur;
    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cond_id = static_cast<ValueId>(n.imm);
      ValueId nc = go(cond_id, depth + 1);
      if (!graph_.constant_of(nc) && !path_sources.empty()) {
        nc = try_fold_under_path(nc, kMaxCases);
      }
      if (auto cv = graph_.constant_of(nc)) {
        res = go((*cv != 0) ? n.a : n.b, depth + 1);
      } else {
        const ValueId na = go(n.a, depth + 1);
        const ValueId nb = go(n.b, depth + 1);
        res = (nc == cond_id && na == n.a && nb == n.b) ? cur : graph_.select(nc, na, nb);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      ValueId na = go(n.a, depth + 1);
      if (!graph_.constant_of(na) && !path_sources.empty()) {
        na = try_fold_under_path(na, kMaxCases);
      }
      if (auto va = graph_.constant_of(na); va && image_) {
        if (auto val = image_(*va, static_cast<unsigned>(n.imm))) {
          res = graph_.constant(*val, n.bits);
        } else {
          res = (na == n.a) ? cur : graph_.image_load(na, static_cast<unsigned>(n.imm));
        }
      } else {
        res = (na == n.a) ? cur : graph_.image_load(na, static_cast<unsigned>(n.imm));
      }
    } else {
      ValueId na = go(n.a, depth + 1);
      ValueId nb = (n.b != 0) ? go(n.b, depth + 1) : 0;
      res = (na == n.a && nb == n.b) ? cur : graph_.op(n.opcode, na, nb, n.bits, n.imm);
      // If `res` itself is unbounded (`sources(res) == nullptr`), fold any maximal small finite child
      // constrained by `path` (e.g., `(s1 ^ s2) + %rcx` where `path` forces `s1 ^ s2 == 7`).
      if (!path_sources.empty() && !graph_.constant_of(res) && sources(res) == nullptr) {
        const ValueId fa = try_fold_under_path(na, 256);
        const ValueId fb = (nb != 0) ? try_fold_under_path(nb, 256) : 0;
        if (fa != na || fb != nb) {
          res = graph_.op(n.opcode, fa, fb, n.bits, n.imm);
        }
      }
    }

    memo.emplace(cur, res);
    return res;
  };

  ValueId root_res = go(id, 0);
  if (!path_sources.empty() && !graph_.constant_of(root_res)) {
    const ValueId folded = try_fold_under_path(root_res, kMaxCases);
    if (folded != root_res) {
      root_res = folded;
      memo[id] = root_res;
    }
  }
  return root_res;
}

}  // namespace karyo
