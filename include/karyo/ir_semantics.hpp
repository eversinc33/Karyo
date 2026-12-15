#pragma once

#include <karyo/types.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/Support/KnownBits.h>

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llvm {
class AllocaInst;
class BasicBlock;
class BinaryOperator;
class CastInst;
class ExtractValueInst;
class Function;
class Instruction;
class IntrinsicInst;
class Value;
}  // namespace llvm

namespace karyo::ir {

inline constexpr unsigned kMaxFiniteEvalBits = 128;
inline constexpr unsigned kLocalAS = 0;

/// Masks `va` to 32 bits when `arch == Arch::X86`.
inline constexpr VA mask_va(uint64_t va, Arch arch) {
  return (arch == Arch::X86) ? (va & 0xFFFFFFFFULL) : va;
}

/// Returns `true` iff `bo` carries poison-generating flags (`nsw`, `nuw`, `exact`, or `disjoint`)
/// violated by `(a, b) -> res`.
bool has_poison_flags_violated(const llvm::BinaryOperator& bo, const llvm::APInt& a, const llvm::APInt& b,
                               const llvm::APInt& res);

/// Returns `true` iff `ci` carries poison-generating cast flags (`nneg`, `nuw`, or `nsw`).
bool has_cast_poison_flags(const llvm::CastInst& ci);

/// Evaluates `BinaryOperator` on concrete operands (`max_bits == 0` disables the upper bitwidth cap),
/// returning `std::nullopt` on UB, overshift (setting `saw_overshift`), or violated poison flags.
std::optional<llvm::APInt> eval_binary_inst(const llvm::BinaryOperator& bo, const llvm::APInt& a, const llvm::APInt& b,
                                            bool* saw_overshift = nullptr, unsigned max_bits = kMaxFiniteEvalBits);

/// Evaluates `CastInst` (`ZExt`, `SExt`, `Trunc`, `PtrToInt`, `IntToPtr`, `BitCast`), returning
/// `std::nullopt` on width mismatch or violated cast poison flags (`nneg`, `nuw`, `nsw`).
std::optional<llvm::APInt> eval_cast_inst(const llvm::CastInst& ci, const llvm::APInt& src, unsigned dst_bits,
                                          unsigned max_bits = kMaxFiniteEvalBits);

/// Evaluates an integer comparison predicate on equal-width `APInt` operands.
bool eval_icmp_op(llvm::CmpInst::Predicate pred, const llvm::APInt& a, const llvm::APInt& b);

/// Evaluates abstract `KnownBits` for an integer `BinaryOperator` on equal-width operands, setting
/// `out_may_be_poison = true` whenever poison flags (`nuw`, `nsw`, `exact`, `disjoint`) or
/// shift/division UB conditions cannot be ruled out from `(lhs, rhs)`. Never assumes unverified
/// poison flags when computing bits; returns all-unknown bits if the op is provably always poison/UB.
llvm::KnownBits eval_binary_known_bits(const llvm::BinaryOperator& bo, const llvm::KnownBits& lhs,
                                       const llvm::KnownBits& rhs, bool& out_may_be_poison);

/// Evaluates abstract `KnownBits` for an integer `CastInst` (`ZExt`, `SExt`, `Trunc`, `BitCast`),
/// setting `out_may_be_poison = true` whenever cast poison flags (`nneg`, `nuw`, `nsw`) cannot be
/// ruled out from `src`. Returns `std::nullopt` for unsupported casts or width mismatches.
std::optional<llvm::KnownBits> eval_cast_known_bits(const llvm::CastInst& ci, const llvm::KnownBits& src,
                                                    unsigned dst_bits, bool& out_may_be_poison);

/// Evaluates an integer `ICmp` predicate over equal-width `KnownBits`, returning the unique boolean
/// result when provably constant across all concrete values matching `(lhs, rhs)`.
std::optional<bool> eval_icmp_known_bits(llvm::CmpInst::Predicate pred, const llvm::KnownBits& lhs,
                                         const llvm::KnownBits& rhs);

/// Evaluates `ExtractValueInst` over `{u,s}{add,sub,mul}.with.overflow` intrinsics.
std::optional<llvm::APInt> eval_overflow_extract(const llvm::ExtractValueInst& ev, const llvm::APInt& a,
                                                 const llvm::APInt& b);

/// Evaluates scalar bit/integer LLVM intrinsics (`ctpop`, `ctlz`, `cttz`, `bswap`, `bitreverse`,
/// `smin`, `smax`, `umin`, `umax`, `abs`, `fshl`, `fshr`), honoring poison-flag arguments.
std::optional<llvm::APInt> eval_scalar_intrinsic(const llvm::IntrinsicInst& intr, const llvm::APInt& a,
                                                 const llvm::APInt* b = nullptr, const llvm::APInt* c = nullptr);

/// Collects all values in `F` that reach any `FreezeInst` operand via backward dataflow.
llvm::DenseSet<const llvm::Value*> collect_freeze_cone(const llvm::Function& F);

/// Returns the `!karyo.va` metadata address attached to `I`, if present.
std::optional<VA> instruction_va(const llvm::Instruction& I);

/// Returns the entry `!karyo.va` metadata address of `BB` from its first non-PHI tagged instruction.
std::optional<VA> block_entry_va(const llvm::BasicBlock& BB);

/// Creates a zero `APInt` sized to `dl.getIndexTypeSizeInBits(ptr->getType())`.
llvm::APInt gep_offset_apint(const llvm::DataLayout& dl, const llvm::Value* ptr);

/// Unwraps the integer operand of an `IntToPtrInst` or `ConstantExpr::IntToPtr`, or returns `nullptr`.
const llvm::Value* unwrap_inttoptr_operand(const llvm::Value* v);
llvm::Value* unwrap_inttoptr_operand(llvm::Value* v);

/// Extracts a `ConstantExpr::IntToPtr` constant address, masked for `arch`.
std::optional<VA> extract_const_inttoptr_va(const llvm::Value* v, Arch arch);

/// Extracts a constant target address from `IntToPtr` or constant-offset `GEPOperator`, masked for `arch`.
std::optional<VA> extract_const_target_va(const llvm::Value* ptr_val, const llvm::DataLayout& dl, Arch arch);

/// Unwraps constant-offset GEPs and `IntToPtr` around `ptr_op`, failing closed on signed offset overflow.
llvm::Value* unwrap_target_int_offset(llvm::Value* ptr_op, const llvm::DataLayout& dl, int64_t& extra_const);

/// Returns the pointer operand of a `LoadInst` or `StoreInst` matching `addrspace`, or `nullptr`.
llvm::Value* get_mem_ptr_if_as(llvm::Instruction* inst, unsigned addrspace, bool skip_volatile_atomic = false);

/// Lazily computes intra-function non-empty CFG reachability between instructions.
class CfgReachabilityCache {
 public:
  const llvm::DenseSet<const llvm::BasicBlock*>& non_empty_reachable_bbs(const llvm::BasicBlock* start);
  bool can_reach_inst(const llvm::Instruction* src, const llvm::Instruction* dst);

 private:
  std::unordered_map<const llvm::BasicBlock*, llvm::DenseSet<const llvm::BasicBlock*>> cache_;
};

llvm::ConstantRange compute_value_range_native(llvm::Value* v, const llvm::DataLayout& dl, unsigned depth,
                                               llvm::DenseSet<const llvm::Value*>* visiting = nullptr,
                                               const llvm::BasicBlock* ctx_bb = nullptr);

bool try_compute_unsigned_bounds(llvm::Value* v, const llvm::DataLayout& dl, uint64_t& out_lo, uint64_t& out_hi,
                                 unsigned depth = 8);

llvm::ConstantRange compute_value_range64(llvm::Value* v, const llvm::DataLayout& dl, Arch arch, unsigned depth = 8);

/// Summarizes all instructions in a function that may write to target virtual memory (`addrspace(1)`).
/// Precomputes CFG write-reachability during `collect()` so all queries are `const`-thread-safe.
struct TargetWriteSummary {
  struct ConstWrite {
    const llvm::Instruction* inst;
    VA va;
    uint64_t bytes;
  };

  struct UnknownWriteReach {
    llvm::DenseMap<const llvm::BasicBlock*, const llvm::Instruction*> first_write_in_bb;
    llvm::DenseSet<const llvm::BasicBlock*> strict_pred_has_write;

    bool empty() const { return first_write_in_bb.empty(); }
    void record(const llvm::Instruction* inst);
    void finalize();
    bool has_preceding_write(const llvm::Instruction* inst) const;
  };

  Arch arch = Arch::X86_64;
  std::vector<const llvm::Instruction*> unknown_writes;
  std::vector<const llvm::Instruction*> const_overlay_unknown_writes;
  std::vector<ConstWrite> const_writes;
  UnknownWriteReach unknown_reach;
  UnknownWriteReach const_overlay_unknown_reach;
  UnknownWriteReach const_write_reach;
  std::unordered_map<const llvm::BasicBlock*, llvm::DenseSet<const llvm::BasicBlock*>> const_write_succ_bbs;

  static TargetWriteSummary collect(const llvm::Function& F, Arch arch);
  bool may_alias_any(VA load_va, uint64_t load_bytes) const;
  bool has_preceding_unknown_write(const llvm::Instruction* load_inst, bool for_const_overlay = false) const;
  bool has_preceding_const_write(const llvm::Instruction* load_inst) const;
  bool write_may_precede(const llvm::Instruction* write_inst, const llvm::Instruction* load_inst) const;
  bool ranges_overlap(VA a_va, uint64_t a_bytes, VA b_va, uint64_t b_bytes) const;
  bool may_alias(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes) const;
  bool may_alias_const_overlay(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes) const;
};

/// Returns `true` iff `v` is a `PtrToIntOperator` (`PtrToIntInst` or `ConstantExpr`) whose result
/// integer bitwidth equals `dl.getPointerSizeInBits(pointer_as)`.
bool is_full_width_ptrtoint(const llvm::Value* v, const llvm::DataLayout& dl);

/// Options configuring read-only alloca provenance analysis.
struct AllocaProvenanceOptions {
  /// When non-zero, treat non-negative, non-wrapped integer values whose unsigned range is
  /// provably within `[0, max_bounded_offset]` as non-base offsets that cannot cancel `base_alloca`.
  uint64_t max_bounded_offset = 0;
  /// When set, allow non-volatile loads from `[base_alloca + off, off + sz)` with `off >= *caller_frame_min_offset`
  /// as caller-initialized non-base offsets, provided no store/atomic/mem-intrinsic on `base_alloca` can write
  /// into that byte range.
  std::optional<int64_t> caller_frame_min_offset = std::nullopt;
};

/// Read-only provenance proof produced by `analyze_alloca_provenance`.
struct AllocaProvenancePlan {
  bool derived = false;
  /// For commutative `BinaryOperator`s (`Add`, disjoint `Or`, alignment `And`) on the proven derivation
  /// graph, records `true` when operand 1 is the alloca-derived side and `false` when operand 0 is.
  llvm::DenseMap<const llvm::BinaryOperator*, bool> rhs_is_base;
};

/// Computes whether `val` is provably derived from `base_alloca` (or its full-width `ptrtoint`
/// `base_int`) on every control-flow arm, recording operand orientation for offset materialization.
AllocaProvenancePlan analyze_alloca_provenance(const llvm::Value* val, const llvm::AllocaInst* base_alloca,
                                               const llvm::Value* base_int, const llvm::DataLayout& dl,
                                               const AllocaProvenanceOptions& opts = {});

/// Returns true only when `val` is provably derived from `base_alloca` (or its full-width
/// `ptrtoint` `base_int`) on every control-flow arm, without base cancellation or mixed non-base arms.
bool must_derive_from_alloca(const llvm::Value* val, const llvm::AllocaInst* base_alloca, const llvm::Value* base_int,
                             const llvm::DataLayout& dl, const AllocaProvenanceOptions& opts = {});

}  // namespace karyo::ir
