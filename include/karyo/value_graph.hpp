#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_map>
#include <vector>

namespace llvm {
class BasicBlock;
class ConstantFolder;
class IRBuilderDefaultInserter;
template <typename FolderTy, typename InserterTy>
class IRBuilder;
class Module;
template <typename T>
class SmallVectorImpl;
class Value;
}  // namespace llvm

namespace karyo {

using ValueId = uint32_t;  // 0 = invalid / none

/// Hash-consed pure P-Code expression DAG with algebraic canonicalization, constant folding
/// (delegated to `eval_pure_pcode_op` for <=64-bit ops, plus 128-bit `Wide` constant support),
/// conditional selects (`kSelect`), and immutable constant-image loads (`kImageLoad`).
class ValueGraph {
 public:
  enum class Kind : uint8_t { Constant, Unknown, Op };

  struct Node {
    Kind kind = Kind::Unknown;
    uint16_t bits = 0;
    uint32_t opcode = 0;  // SLEIGH OpCode, kSelect, or kImageLoad
    ValueId a = 0;
    ValueId b = 0;     // 0 for unary ops
    uint64_t imm = 0;  // Constant value; aux_bytes (SUBPIECE/PIECE); cond ValueId (kSelect); bytes (kImageLoad)
  };

  struct Wide {
    uint64_t hi = 0;
    uint64_t lo = 0;
    bool operator==(const Wide&) const = default;
  };

  static constexpr uint32_t kSelect = 0x10000;
  static constexpr uint32_t kImageLoad = 0x10001;

  using Given = std::function<std::optional<uint64_t>(ValueId)>;
  using ImageRead = std::function<std::optional<uint64_t>(uint64_t address, unsigned bytes)>;

  ValueGraph();

  /// Returns a deduplicated constant node of width `bits` in `[1, 64]`.
  ValueId constant(uint64_t value, unsigned bits);

  /// Returns a deduplicated constant node of width `bits` in `[1, 128]`.
  /// Widths <= 64 delegate to `constant`; widths in `[65, 128]` construct a canonical `CPUI_PIECE`.
  ValueId wide_constant(Wide value, unsigned bits);

  /// Allocates a unique fresh symbolic `Unknown` node of width `bits` in `[1, 512]`.
  ValueId unknown(unsigned bits);

  /// Constructs (or folds/canonicalizes/hash-conses) a pure SLEIGH P-Code op node.
  ValueId op(uint32_t opcode, ValueId a, ValueId b, unsigned out_bits, uint64_t aux_bytes = 0);

  /// Constructs a conditional select `(condition != 0) ? if_nonzero : if_zero`.
  ValueId select(ValueId condition, ValueId if_nonzero, ValueId if_zero);

  /// Constructs an immutable constant-image read of `bytes` in `{1, 2, 4, 8}` bytes at `address`.
  ValueId image_load(ValueId address, unsigned bytes);

  const Node& node(ValueId id) const { return nodes_[id]; }
  unsigned bits(ValueId id) const { return nodes_[id].bits; }
  size_t size() const { return nodes_.size(); }

  std::optional<uint64_t> constant_of(ValueId id) const;
  std::optional<Wide> wide_constant_of(ValueId id) const;

  /// Writes `size` little-endian bytes into `out` if `id` is a constant (`1 <= size <= 16`, `bits <= 128`).
  /// Zero-extends when `size * 8 > bits(id)` and truncates when `size * 8 < bits(id)`, matching `EvalState`
  /// byte storage semantics.
  bool extract_constant_bytes(ValueId id, uint8_t* out, uint32_t size) const;

  /// Evaluates `id` concretely (<= 64 bits) by supplying values for `Unknown` leaves.
  std::optional<uint64_t> evaluate(ValueId id, const std::function<uint64_t(ValueId)>& unknown_value) const;

  /// Evaluates `id` concretely (<= 64 bits) using partial `given` overrides and immutable `image` reads.
  std::optional<uint64_t> evaluate_given(ValueId id, const Given& given, const ImageRead& image) const;

  /// Evaluates the single node `id` given already-evaluated operand values `a`, `b`, `condition`.
  std::optional<uint64_t> apply(ValueId id, uint64_t a, uint64_t b, uint64_t condition, const ImageRead& image) const;

 private:
  struct OpKey {
    uint32_t opcode = 0;
    uint16_t bits = 0;
    ValueId a = 0;
    ValueId b = 0;
    uint64_t imm = 0;
    bool operator==(const OpKey&) const = default;
  };

  struct OpKeyHash {
    size_t operator()(const OpKey& k) const noexcept;
  };

  ValueId add_node(const Node& n);
  ValueId simplified(uint32_t opcode, ValueId a, ValueId b, unsigned out_bits, uint64_t aux_bytes);
  std::optional<ValueId> fold_wide_op(uint32_t opcode, ValueId a, ValueId b, unsigned out_bits, uint64_t aux_bytes);
  bool is_op(ValueId id, uint32_t opcode) const;

  std::vector<Node> nodes_;
  std::unordered_map<uint64_t, ValueId> constants_[65];
  std::unordered_map<OpKey, ValueId, OpKeyHash> ops_;
};

/// Lowers `id` to LLVM IR at `builder`, memoizing in `emitted`.
/// Uses `kTargetAS` and `mod.getDataLayout().getPointerSizeInBits(kTargetAS)` for `kImageLoad`.
/// If either un-emitted arm of a `kSelect` contains `kImageLoad` or a potentially trapping integer
/// division/remainder (`CPUI_INT_{DIV,REM,SDIV,SREM}`), lowers the select via a guarded diamond CFG
/// (`br i1` + `phi`) rather than speculatively evaluating the untaken arm, advancing `builder` to
/// the merge block and appending all newly created `BasicBlock`s to `created_bbs` when provided.
llvm::Value* emit_value(const ValueGraph& graph, ValueId id,
                        llvm::IRBuilder<llvm::ConstantFolder, llvm::IRBuilderDefaultInserter>& builder,
                        llvm::Module& mod, std::unordered_map<ValueId, llvm::Value*>& emitted,
                        const std::function<llvm::Value*(ValueId)>& unknown,
                        const std::function<llvm::Value*(ValueId, llvm::Value*)>& image_loaded = nullptr,
                        llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs = nullptr);

}  // namespace karyo
