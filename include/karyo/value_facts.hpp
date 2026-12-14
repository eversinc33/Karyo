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

  /// Clears memoized query caches while preserving registered explicit `custom_values_` domains.
  void clear_caches();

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
  bool is_explicit_source(ValueId id) const;
  bool compute_cases(ValueId id, std::vector<uint64_t>& out);
  size_t source_domain_size(ValueId source) const;

  ValueGraph& graph_;
  ValueGraph::ImageRead image_;
  std::unordered_map<ValueId, std::vector<uint64_t>> custom_values_;
  mutable std::unordered_map<ValueId, KnownBits> known_bits_cache_;
  std::unordered_map<ValueId, std::optional<std::vector<ValueId>>> sources_cache_;
  std::unordered_map<ValueId, std::optional<std::vector<uint64_t>>> cases_cache_;
  std::unordered_map<ValueId, std::optional<Apart>> apart_cache_;
  uint64_t work_done_ = 0;
  uint64_t questions_ = 0;
  uint64_t largest_question_ = 0;
};

}  // namespace karyo
