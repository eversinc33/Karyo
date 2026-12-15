#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace karyo::lut {

inline constexpr uint64_t low_mask(unsigned bits) {
  return (bits == 0) ? 0u : ((bits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << bits) - 1u));
}

inline constexpr size_t kMaxLutInputs = 4;

/// Exact concrete domain of one LUT input (0..4 inputs per table).
struct LutDomain {
  unsigned width = 0;  // slice width (is_full_slice) or full value width (range/sparse)
  bool is_full_slice = false;
  uint64_t min_val = 0;
  uint64_t max_val = 0;
  std::vector<uint64_t> sparse_vals;  // sorted unique values when non-empty

  bool is_dense_full_slice() const { return sparse_vals.empty() && is_full_slice && width >= 1 && width < 64; }

  uint64_t domain_size() const {
    if (width == 0 || width > 64) return 0;
    if (!sparse_vals.empty()) return sparse_vals.size();
    if (is_full_slice) return (width < 64) ? (uint64_t{1} << width) : 0;
    if (max_val < min_val) return 0;
    const uint64_t diff = max_val - min_val;
    return (diff == std::numeric_limits<uint64_t>::max()) ? 0 : (diff + 1u);
  }

  uint64_t domain_val(uint64_t idx) const {
    if (!sparse_vals.empty()) return sparse_vals[static_cast<size_t>(idx)];
    return is_full_slice ? idx : (min_val + idx);
  }
};

/// Exact flattened truth table of a 0D/1D/2D/3D/4D LUT over the Cartesian product of `inputs`
/// (row-major: `inputs[0]` varies slowest, `inputs.back()` varies fastest).
struct LutSpec {
  unsigned out_bits = 0;
  std::vector<LutDomain> inputs;
  std::vector<uint64_t> values;
};

/// Exact bit-level constant facts and unsigned bounds across 100% of a table's entries.
struct LutKnownBits {
  uint64_t known_zero = 0;  // bit i == 1 iff bit i is 0 in every table entry
  uint64_t known_one = 0;   // bit i == 1 iff bit i is 1 in every table entry
  uint64_t min_val = 0;
  uint64_t max_val = 0;
};

/// Computes exact known-zero / known-one bits and unsigned `[min_val, max_val]` across all entries.
LutKnownBits analyze_known_bits(const std::vector<uint64_t>& values, unsigned out_bits);

/// Myhill-Nerode state-equivalence partition along one input axis (`state_input_idx`).
/// Two domain entries `i, j` are equivalent iff they produce identical outputs across 100% of
/// assignments to every other input.
struct StatePartition {
  uint32_t num_classes = 0;
  std::vector<uint32_t> idx_to_class;   // domain index `0..domain_size()-1` -> class id
  std::vector<uint64_t> class_rep_idx;  // class id -> representative domain index
};

StatePartition partition_state_axis(const LutSpec& spec, size_t state_input_idx);

/// Builds a reduced `LutSpec` with `state_input_idx` replaced by its `num_classes` Myhill-Nerode
/// equivalence classes (or eliminated completely when `num_classes == 1`).
LutSpec project_state_axis(const LutSpec& spec, size_t state_input_idx, const StatePartition& part);

/// IR-agnostic comparison predicate for synthesized expressions.
enum class CmpPred : uint8_t {
  Eq,
  Ne,
  ULt,
  ULe,
  UGt,
  UGe,
  SLt,
  SLe,
  SGt,
  SGe,
};

/// Single node in an IR-agnostic synthesized LUT expression DAG.
struct ExprNode {
  enum class Kind : uint8_t {
    Const,
    Input,  // inputs[imm] resized/sliced to `bits`
    Add,
    Sub,
    Mul,
    Neg,
    And,
    Or,
    Xor,
    Not,
    Shl,
    LShr,
    ZExt,
    Trunc,
    ICmp,
    Select,
  };

  Kind kind = Kind::Const;
  unsigned bits = 0;
  uint32_t a = 0;
  uint32_t b = 0;
  uint32_t c = 0;
  uint64_t imm = 0;
  CmpPred pred = CmpPred::Eq;
};

/// Self-contained IR-agnostic expression DAG synthesized by `synthesize()`.
struct Expr {
  std::vector<ExprNode> nodes;
  uint32_t root = 0;

  bool empty() const { return nodes.empty(); }
};

/// Evaluates `expr` concretely on `input_vals[0..num_inputs-1]`.
uint64_t eval_expr(const Expr& expr, const uint64_t* input_vals, size_t num_inputs);

/// Verifies `eval_expr(expr, ...) == spec.values[flat]` (masked by `out_mask`) across 100% of `spec`.
bool verify_expr(const LutSpec& spec, const Expr& expr, uint64_t out_mask = ~uint64_t{0});

/// Synthesizes a compact, 100%-verified IR-agnostic `Expr` matching `spec` across all entries.
std::optional<Expr> synthesize(const LutSpec& spec);

/// Synthesizes a compact, 100%-verified IR-agnostic `Expr` matching `(spec.values[i] & out_mask)`
/// on all bits in `out_mask` (bits outside `out_mask` are don't-care).
std::optional<Expr> synthesize_masked(const LutSpec& spec, uint64_t out_mask);

}  // namespace karyo::lut
