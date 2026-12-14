#include <karyo/pcode_lowering.hpp>
#include <karyo/value_facts.hpp>

#include <opcodes.hh>

#include <algorithm>
#include <bit>
#include <numeric>
#include <stdexcept>

namespace karyo {

namespace {

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

bool is_low_mask_of_width(uint64_t m, unsigned max_bits, unsigned& out_bits) {
  if (m == 0) return false;
  if (((m + 1u) & m) != 0) return false;
  const unsigned w = static_cast<unsigned>(std::popcount(m));
  if (w == 0 || w > max_bits) return false;
  out_bits = w;
  return true;
}

}  // namespace

ValueFacts::ValueFacts(ValueGraph& graph, ValueGraph::ImageRead image) : graph_(graph), image_(std::move(image)) {}

void ValueFacts::clear_caches() {
  sources_cache_.clear();
  cases_cache_.clear();
  apart_cache_.clear();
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
  if (n.kind == ValueGraph::Kind::Op) {
    if (is_boolean_pcode_op(n.opcode)) return 2;
    if (n.opcode == static_cast<uint32_t>(ghidra::CPUI_INT_AND)) {
      if (auto c = graph_.constant_of(n.b)) {
        unsigned w = 0;
        if (is_low_mask_of_width(*c, kMaxSourceBits, w)) {
          return size_t{1} << w;
        }
      }
    }
  }
  if (n.bits >= 1 && n.bits <= kMaxSourceBits) {
    return size_t{1} << n.bits;
  }
  return 0;
}

std::vector<uint64_t> ValueFacts::source_values(ValueId source) const {
  if (auto it = custom_values_.find(source); it != custom_values_.end()) {
    return it->second;
  }
  const size_t sz = source_domain_size(source);
  std::vector<uint64_t> out(sz);
  std::iota(out.begin(), out.end(), uint64_t{0});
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
  sources_cache_.clear();
  cases_cache_.clear();
  apart_cache_.clear();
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

    // Fallback leaf abstraction: if a wide sub-DAG produces a boolean flag, a <= 8-bit value,
    // or a low-bit-masked slice `x & ((1<<k)-1)` (`k <= 8`), treat `f.id` itself as a finite source.
    if (is_boolean_pcode_op(n.opcode)) {
      sources_cache_.emplace(f.id, std::vector<ValueId>{f.id});
      continue;
    }
    if (n.opcode == static_cast<uint32_t>(ghidra::CPUI_INT_AND)) {
      if (auto c = graph_.constant_of(n.b)) {
        unsigned w = 0;
        if (is_low_mask_of_width(*c, kMaxSourceBits, w)) {
          sources_cache_.emplace(f.id, std::vector<ValueId>{f.id});
          continue;
        }
      }
    }
    if (n.bits >= 1 && n.bits <= kMaxSourceBits) {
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

  std::unordered_map<ValueId, std::vector<uint64_t>> cols;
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
      cols.emplace(f.id, std::move(col));
      work_done_ += total;
      continue;
    }

    const ValueGraph::Node& n = graph_.node(f.id);
    if (n.kind == ValueGraph::Kind::Constant) {
      cols.emplace(f.id, std::vector<uint64_t>(total, n.imm));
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
      const auto& cc = cols.at(static_cast<ValueId>(n.imm));
      const auto& ca = cols.at(n.a);
      const auto& cb = cols.at(n.b);
      const unsigned cbits = graph_.bits(static_cast<ValueId>(n.imm));
      for (size_t r = 0; r < total; ++r) {
        col[r] = (mask_bits(cc[r], cbits) != 0) ? mask_bits(ca[r], n.bits) : mask_bits(cb[r], n.bits);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      const auto& ca = cols.at(n.a);
      for (size_t r = 0; r < total; ++r) {
        auto v = graph_.apply(f.id, ca[r], 0, 0, image_);
        if (!v) return false;
        col[r] = *v;
      }
    } else {
      const auto& ca = cols.at(n.a);
      const std::vector<uint64_t>* cb_ptr = (n.b != 0) ? &cols.at(n.b) : nullptr;
      for (size_t r = 0; r < total; ++r) {
        auto v = graph_.apply(f.id, ca[r], cb_ptr ? (*cb_ptr)[r] : 0, 0, image_);
        if (!v) return false;
        col[r] = *v;
      }
    }
    work_done_ += total;
    cols.emplace(f.id, std::move(col));
  }

  out = std::move(cols.at(id));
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
    if (n.kind == ValueGraph::Kind::Constant) {
      memo.emplace(cur, cur);
      return cur;
    }

    if (path && !path->empty() && n.bits <= 64) {
      if (auto vals = values(cur, 1, path); vals && vals->size() == 1) {
        const ValueId res = graph_.constant((*vals)[0], n.bits);
        memo.emplace(cur, res);
        return res;
      }
    }

    if (n.kind == ValueGraph::Kind::Unknown) {
      memo.emplace(cur, cur);
      return cur;
    }

    ValueId res = cur;
    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cond_id = static_cast<ValueId>(n.imm);
      const ValueId nc = go(cond_id, depth + 1);
      if (auto cv = graph_.constant_of(nc)) {
        res = go((*cv != 0) ? n.a : n.b, depth + 1);
      } else {
        const ValueId na = go(n.a, depth + 1);
        const ValueId nb = go(n.b, depth + 1);
        res = (nc == cond_id && na == n.a && nb == n.b) ? cur : graph_.select(nc, na, nb);
      }
    } else if (n.opcode == ValueGraph::kImageLoad) {
      const ValueId na = go(n.a, depth + 1);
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
      const ValueId na = go(n.a, depth + 1);
      const ValueId nb = (n.b != 0) ? go(n.b, depth + 1) : 0;
      res = (na == n.a && nb == n.b) ? cur : graph_.op(n.opcode, na, nb, n.bits, n.imm);
    }

    memo.emplace(cur, res);
    return res;
  };
  return go(id, 0);
}

}  // namespace karyo
