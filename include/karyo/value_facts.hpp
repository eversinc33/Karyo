#pragma once

#include <karyo/value_graph.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace karyo {

/// Column-vectorized bounded finite-domain reasoner over `ValueGraph` expressions (up to `kMaxCases`
/// source combinations) supporting path constraints, correlation-preserving decomposition (`apart`,
/// `decided_by`), and path-specialized expression simplification (`with_known`).
class ValueFacts {
 public:
  static constexpr size_t kMaxCases = 4096;
  static constexpr unsigned kMaxSourceBits = 8;

  struct Apart {
    std::vector<ValueId> from;
    std::vector<std::vector<uint64_t>> values;
    std::vector<uint64_t> cases;
  };

  struct Constraint {
    std::vector<ValueId> sources;
    std::vector<size_t> sizes;
    std::vector<bool> allowed;
    bool operator==(const Constraint&) const = default;
  };
  using Constraints = std::vector<std::shared_ptr<const Constraint>>;

  /// `image` MUST read ONLY immutable (`MemoryMutability::Constant`) bytes because results are cached globally.
  ValueFacts(ValueGraph& graph, ValueGraph::ImageRead image);

  const std::vector<ValueId>* sources(ValueId id);
  std::vector<uint64_t> source_values(ValueId source) const;
  const std::vector<uint64_t>* cases(ValueId id);
  const Apart* apart(ValueId id);

  /// Enumerates sorted distinct values of `id` under `path` constraints; returns `std::nullopt` if
  /// not finitely enumerable or if distinct value count exceeds `limit`.
  std::optional<std::vector<uint64_t>> values(ValueId id, size_t limit, const Constraints* path = nullptr);

  /// Builds a constraint restricting source combinations so `id == value` (or `id != value` when `differs`).
  std::shared_ptr<const Constraint> constraint_that(ValueId id, uint64_t value, bool differs);

  /// Like `constraint_that`, additionally decomposing top-level conjunctions (`AND`/`OR`) when
  /// the whole expression exceeds `kMaxCases`.
  Constraints constraints_that(ValueId id, uint64_t value, bool differs);

  /// Returns `(source_id, forced_value)` pairs that are uniquely forced whenever `id == value`.
  std::vector<std::pair<ValueId, uint64_t>> decided_by(ValueId id, uint64_t value);

  /// Registers the explicit finite domain for an `Unknown` (e.g. a join-way discriminator `{0, 1, 2}`).
  void set_values(ValueId unknown, std::vector<uint64_t> values);

  /// Clears a previously registered explicit finite domain for `unknown` (if any), invalidating
  /// dependent caches so widened loop-header PHIs fail closed to unbounded.
  void clear_values(ValueId unknown);

  /// Returns the registered explicit finite domain for `unknown`, or `nullptr` if unconstrained.
  const std::vector<uint64_t>* registered_values(ValueId unknown) const;

  /// Clears memoized query caches while preserving registered explicit `custom_values_` domains.
  void clear_caches();

  /// Proves whether `id` evaluates to a single constant (checking `constant_of`, `KnownBits`,
  /// finite-domain enumeration under `path`, exact 64-lane bit-parallel truth tables for pure
  /// bitwise cones, and — when `allow_smt` is true — probe-guarded Bitwuzla proofs for arbitrary
  /// mixed-arithmetic/bitwise cones at address/VIP/transfer boundaries).
  std::optional<uint64_t> prove_constant(ValueId id, const Constraints* path = nullptr, bool allow_smt = true);

  /// Collapses unbounded constant sub-expressions (e.g. MBA offsets over symbolic registers) inside
  /// `id` using `prove_constant`, leaving finitely-enumerable subtrees untouched.
  ValueId collapse_const_subexprs(ValueId id);

  /// Simplifies `id` under fixed `known` substitutions and optional `path` constraints.
  ValueId with_known(ValueId id, const std::map<ValueId, uint64_t>& known, std::unordered_map<ValueId, ValueId>& memo,
                     const Constraints* path = nullptr);

  uint64_t work_done() const { return work_done_; }
  uint64_t questions() const { return questions_; }
  uint64_t largest_question() const { return largest_question_; }

  struct KnownBits {
    uint64_t zero = 0;  // Bits provably 0 (within node width).
    uint64_t one = 0;   // Bits provably 1 (within node width).
  };

  /// Computes sound per-bit known-zero / known-one facts for `id` (within `graph_.bits(id)` <= 64).
  KnownBits known_bits(ValueId id) const;

 private:
  struct UncondConstEntry {
    std::optional<uint64_t> value;
    std::vector<ValueId> leaves;  // Empty when `value.has_value()` or `aborted`.
    bool aborted = false;
  };

  bool is_explicit_source(ValueId id) const;
  bool compute_cases(ValueId id, std::vector<uint64_t>& out);
  const std::vector<uint64_t>* eval_value_set(ValueId id) const;
  size_t source_domain_size(ValueId source) const;
  std::optional<uint64_t> try_prove_const_truth_table(ValueId id) const;
  std::optional<uint64_t> try_prove_const_smt(ValueId id, bool* out_used_domain = nullptr,
                                              std::vector<ValueId>* out_leaves = nullptr,
                                              bool* out_aborted = nullptr) const;

  ValueGraph& graph_;
  ValueGraph::ImageRead image_;
  std::unordered_map<ValueId, std::vector<uint64_t>> custom_values_;
  mutable std::unordered_map<ValueId, KnownBits> known_bits_cache_;
  std::unordered_map<ValueId, std::optional<std::vector<ValueId>>> sources_cache_;
  std::unordered_map<ValueId, std::optional<std::vector<uint64_t>>> cases_cache_;
  mutable std::unordered_map<ValueId, std::optional<std::vector<uint64_t>>> value_set_cache_;
  std::unordered_map<ValueId, std::optional<Apart>> apart_cache_;
  enum class ConstOracleKind : uint8_t {
    FastNonConst = 0,
    FullNonConst = 1,
    Const = 2,
  };
  struct ConstOracleEntry {
    ConstOracleKind kind = ConstOracleKind::FastNonConst;
    uint64_t value = 0;
  };
  std::unordered_map<ValueId, ConstOracleEntry> const_oracle_cache_;
  /// Eternal cache for pure bitvector tautologies/refutations independent of `custom_values_`.
  /// Negative entries store cone leaves so unrelated `WayPhi` domains never defeat caching.
  std::unordered_map<ValueId, UncondConstEntry> uncond_const_cache_;
  uint64_t work_done_ = 0;
  uint64_t questions_ = 0;
  uint64_t largest_question_ = 0;
};

}  // namespace karyo
