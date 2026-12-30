#pragma once

#include <karyo/types.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/CallingConv.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/KnownBits.h>

#include <array>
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
class Module;
class Value;
}  // namespace llvm

namespace karyo::ir {

inline constexpr unsigned kMaxFiniteEvalBits = 128;
inline constexpr unsigned kLocalAS = 0;

/// Masks `va` to 32 bits when `arch == Arch::X86`.
inline constexpr VA mask_va(uint64_t va, Arch arch) {
  return (arch == Arch::X86) ? (va & 0xFFFFFFFFULL) : va;
}

/// Number of register-passed GPR arguments for x86-32 calling conventions (`thiscall`=1, `fastcall`/`vectorcall`=2).
inline constexpr int x86_cc_reg_arg_count(llvm::CallingConv::ID cc) {
  if (cc == llvm::CallingConv::X86_ThisCall) return 1;
  if (cc == llvm::CallingConv::X86_FastCall || cc == llvm::CallingConv::X86_VectorCall) return 2;
  return 0;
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

/// Returns a bitmask with the low `bw` bits set (0 for `bw == 0`, all-ones for `bw >= 64`).
inline constexpr uint64_t low_mask_u64(unsigned bw) {
  if (bw == 0) return 0;
  if (bw >= 64) return ~uint64_t{0};
  return (uint64_t{1} << bw) - 1;
}

/// Sign-extends `v` from `bw` bits (1..64) to 64 bits without signed-shift UB.
inline constexpr uint64_t sext_u64(uint64_t v, unsigned bw) {
  if (bw == 0) return 0;
  if (bw >= 64) return v;
  const uint64_t mask = low_mask_u64(bw);
  const uint64_t masked = v & mask;
  const uint64_t sign = uint64_t{1} << (bw - 1);
  return (masked & sign) ? (masked | ~mask) : masked;
}

/// Compact bitmask of LLVM poison-generating operator flags for fast `<= 64`-bit evaluation.
enum EvalFlags : uint8_t {
  kEvalNone = 0,
  kEvalNuw = 1,
  kEvalNsw = 2,
  kEvalExact = 4,
  kEvalDisjoint = 8,
  kEvalNNeg = 16,
};

/// Extracts `EvalFlags` from a `BinaryOperator` (or other `Instruction`) once outside hot loops.
inline uint8_t extract_binop_flags(const llvm::Instruction* I) {
  if (!I) return kEvalNone;
  uint8_t flags = kEvalNone;
  if (const auto* ob = llvm::dyn_cast<llvm::OverflowingBinaryOperator>(I)) {
    if (ob->hasNoUnsignedWrap()) flags |= kEvalNuw;
    if (ob->hasNoSignedWrap()) flags |= kEvalNsw;
  }
  if (const auto* peo = llvm::dyn_cast<llvm::PossiblyExactOperator>(I); peo && peo->isExact()) {
    flags |= kEvalExact;
  }
  if (const auto* pdo = llvm::dyn_cast<llvm::PossiblyDisjointInst>(I); pdo && pdo->isDisjoint()) {
    flags |= kEvalDisjoint;
  }
  return flags;
}

/// Extracts `EvalFlags` from a `CastInst` once outside hot loops.
inline uint8_t extract_cast_flags(const llvm::Instruction* I) {
  if (!I) return kEvalNone;
  uint8_t flags = kEvalNone;
  if (const auto* nni = llvm::dyn_cast<llvm::PossiblyNonNegInst>(I); nni && nni->hasNonNeg()) {
    flags |= kEvalNNeg;
  }
  if (const auto* trunc = llvm::dyn_cast<llvm::TruncInst>(I)) {
    if (trunc->hasNoUnsignedWrap()) flags |= kEvalNuw;
    if (trunc->hasNoSignedWrap()) flags |= kEvalNsw;
  }
  return flags;
}

/// Fast `<= 64`-bit concrete binary evaluator with exact poison/UB parity with `eval_binary_inst`.
inline std::optional<uint64_t> eval_binary_u64(unsigned opc, uint8_t flags, unsigned bw, uint64_t a, uint64_t b,
                                               bool* saw_overshift = nullptr) {
  if (bw == 0 || bw > 64) return std::nullopt;
  const uint64_t mask = low_mask_u64(bw);
  const uint64_t sign = uint64_t{1} << (bw - 1);
  a &= mask;
  b &= mask;

  switch (opc) {
    case llvm::Instruction::Add: {
      if ((flags & kEvalNuw) && a > mask - b) return std::nullopt;
      const uint64_t res = (a + b) & mask;
      if ((flags & kEvalNsw) && (((~(a ^ b)) & (a ^ res) & sign) != 0)) return std::nullopt;
      return res;
    }
    case llvm::Instruction::Sub: {
      if ((flags & kEvalNuw) && a < b) return std::nullopt;
      const uint64_t res = (a - b) & mask;
      if ((flags & kEvalNsw) && (((a ^ b) & (a ^ res) & sign) != 0)) return std::nullopt;
      return res;
    }
    case llvm::Instruction::Mul: {
      const __uint128_t uprod = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
      if ((flags & kEvalNuw) && uprod > mask) return std::nullopt;
      if (flags & kEvalNsw) {
        const __int128_t sa = static_cast<int64_t>(sext_u64(a, bw));
        const __int128_t sb = static_cast<int64_t>(sext_u64(b, bw));
        const __int128_t sprod = sa * sb;
        const __int128_t smin = -(static_cast<__int128_t>(1) << (bw - 1));
        const __int128_t smax = (static_cast<__int128_t>(1) << (bw - 1)) - 1;
        if (sprod < smin || sprod > smax) return std::nullopt;
      }
      return static_cast<uint64_t>(uprod) & mask;
    }
    case llvm::Instruction::UDiv:
      if (b == 0) return std::nullopt;
      if ((flags & kEvalExact) && (a % b) != 0) return std::nullopt;
      return a / b;
    case llvm::Instruction::SDiv: {
      if (b == 0 || (a == sign && b == mask)) return std::nullopt;
      const int64_t sa = static_cast<int64_t>(sext_u64(a, bw));
      const int64_t sb = static_cast<int64_t>(sext_u64(b, bw));
      if ((flags & kEvalExact) && (sa % sb) != 0) return std::nullopt;
      return static_cast<uint64_t>(sa / sb) & mask;
    }
    case llvm::Instruction::URem:
      if (b == 0) return std::nullopt;
      return a % b;
    case llvm::Instruction::SRem: {
      if (b == 0 || (a == sign && b == mask)) return std::nullopt;
      const int64_t sa = static_cast<int64_t>(sext_u64(a, bw));
      const int64_t sb = static_cast<int64_t>(sext_u64(b, bw));
      return static_cast<uint64_t>(sa % sb) & mask;
    }
    case llvm::Instruction::And:
      return a & b;
    case llvm::Instruction::Or:
      if ((flags & kEvalDisjoint) && (a & b) != 0) return std::nullopt;
      return a | b;
    case llvm::Instruction::Xor:
      return a ^ b;
    case llvm::Instruction::Shl: {
      if (b >= bw) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      const uint64_t res = (a << b) & mask;
      if ((flags & kEvalNuw) && ((res >> b) != a)) return std::nullopt;
      if (flags & kEvalNsw) {
        const int64_t sres = static_cast<int64_t>(sext_u64(res, bw));
        if ((static_cast<uint64_t>(sres >> b) & mask) != a) return std::nullopt;
      }
      return res;
    }
    case llvm::Instruction::LShr:
      if (b >= bw) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      if ((flags & kEvalExact) && (a & low_mask_u64(b)) != 0) return std::nullopt;
      return a >> b;
    case llvm::Instruction::AShr: {
      if (b >= bw) {
        if (saw_overshift) *saw_overshift = true;
        return std::nullopt;
      }
      if ((flags & kEvalExact) && (a & low_mask_u64(b)) != 0) return std::nullopt;
      if (b == 0) return a;
      const int64_t sa = static_cast<int64_t>(sext_u64(a, bw));
      return static_cast<uint64_t>(sa >> b) & mask;
    }
    default:
      return std::nullopt;
  }
}

/// Fast `<= 64`-bit concrete cast evaluator with exact poison parity with `eval_cast_inst`.
inline std::optional<uint64_t> eval_cast_u64(unsigned opc, uint8_t flags, unsigned src_bw, unsigned dst_bw,
                                             uint64_t src) {
  if (src_bw == 0 || src_bw > 64 || dst_bw == 0 || dst_bw > 64) return std::nullopt;
  const uint64_t src_mask = low_mask_u64(src_bw);
  const uint64_t dst_mask = low_mask_u64(dst_bw);
  src &= src_mask;
  if (flags & kEvalNNeg) {
    const uint64_t src_sign = uint64_t{1} << (src_bw - 1);
    if ((src & src_sign) != 0) return std::nullopt;
  }
  switch (opc) {
    case llvm::Instruction::ZExt:
      if (dst_bw < src_bw) return std::nullopt;
      return src;
    case llvm::Instruction::SExt:
      if (dst_bw < src_bw) return std::nullopt;
      return sext_u64(src, src_bw) & dst_mask;
    case llvm::Instruction::Trunc: {
      if (dst_bw > src_bw) return std::nullopt;
      const uint64_t res = src & dst_mask;
      if ((flags & kEvalNuw) && res != src) return std::nullopt;
      if ((flags & kEvalNsw) && (sext_u64(res, dst_bw) & src_mask) != src) return std::nullopt;
      return res;
    }
    case llvm::Instruction::PtrToInt:
    case llvm::Instruction::IntToPtr:
      return src & dst_mask;
    case llvm::Instruction::BitCast:
      if (dst_bw != src_bw) return std::nullopt;
      return src;
    default:
      return std::nullopt;
  }
}

/// Fast `<= 64`-bit integer comparison evaluator on operands of bitwidth `bw`.
inline bool eval_icmp_u64(llvm::CmpInst::Predicate pred, unsigned bw, uint64_t a, uint64_t b) {
  if (bw == 0 || bw > 64) return false;
  const uint64_t mask = low_mask_u64(bw);
  a &= mask;
  b &= mask;
  switch (pred) {
    case llvm::ICmpInst::ICMP_EQ:
      return a == b;
    case llvm::ICmpInst::ICMP_NE:
      return a != b;
    case llvm::ICmpInst::ICMP_UGT:
      return a > b;
    case llvm::ICmpInst::ICMP_UGE:
      return a >= b;
    case llvm::ICmpInst::ICMP_ULT:
      return a < b;
    case llvm::ICmpInst::ICMP_ULE:
      return a <= b;
    case llvm::ICmpInst::ICMP_SGT:
      return static_cast<int64_t>(sext_u64(a, bw)) > static_cast<int64_t>(sext_u64(b, bw));
    case llvm::ICmpInst::ICMP_SGE:
      return static_cast<int64_t>(sext_u64(a, bw)) >= static_cast<int64_t>(sext_u64(b, bw));
    case llvm::ICmpInst::ICMP_SLT:
      return static_cast<int64_t>(sext_u64(a, bw)) < static_cast<int64_t>(sext_u64(b, bw));
    case llvm::ICmpInst::ICMP_SLE:
      return static_cast<int64_t>(sext_u64(a, bw)) <= static_cast<int64_t>(sext_u64(b, bw));
    default:
      return false;
  }
}

/// Fast `<= 64`-bit funnel-shift (`fshl` / `fshr`) evaluator.
inline uint64_t eval_fsh_u64(bool is_fshl, unsigned bw, uint64_t a, uint64_t b, uint64_t c) {
  if (bw == 0 || bw > 64) return 0;
  const uint64_t mask = low_mask_u64(bw);
  a &= mask;
  b &= mask;
  c &= mask;
  const uint64_t amt = c % bw;
  if (amt == 0) return is_fshl ? a : b;
  if (is_fshl) {
    return ((a << amt) | (b >> (bw - amt))) & mask;
  }
  return ((a << (bw - amt)) | (b >> amt)) & mask;
}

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

/// Returns true iff `id` is one of the 6 `{u,s}{add,sub,mul}.with.overflow` intrinsics.
inline bool is_overflow_intrinsic(llvm::Intrinsic::ID id) {
  switch (id) {
    case llvm::Intrinsic::uadd_with_overflow:
    case llvm::Intrinsic::sadd_with_overflow:
    case llvm::Intrinsic::usub_with_overflow:
    case llvm::Intrinsic::ssub_with_overflow:
    case llvm::Intrinsic::umul_with_overflow:
    case llvm::Intrinsic::smul_with_overflow:
      return true;
    default:
      return false;
  }
}

bool is_overflow_intrinsic(const llvm::IntrinsicInst* ii);

/// Returns the number of scalar integer data arguments (`1`..`3`) for intrinsics supported by
/// `eval_scalar_intrinsic`, or `0` for unsupported intrinsics.
inline unsigned scalar_intrinsic_data_args(llvm::Intrinsic::ID id) {
  switch (id) {
    case llvm::Intrinsic::ctpop:
    case llvm::Intrinsic::bswap:
    case llvm::Intrinsic::bitreverse:
    case llvm::Intrinsic::ctlz:
    case llvm::Intrinsic::cttz:
    case llvm::Intrinsic::abs:
      return 1;
    case llvm::Intrinsic::smin:
    case llvm::Intrinsic::smax:
    case llvm::Intrinsic::umin:
    case llvm::Intrinsic::umax:
    case llvm::Intrinsic::sadd_sat:
    case llvm::Intrinsic::uadd_sat:
    case llvm::Intrinsic::ssub_sat:
    case llvm::Intrinsic::usub_sat:
      return 2;
    case llvm::Intrinsic::fshl:
    case llvm::Intrinsic::fshr:
      return 3;
    default:
      return 0;
  }
}

/// Validates integer result type and full argument count (including `immarg` poison flags on
/// `ctlz`/`cttz`/`abs`) and returns the number of evaluated data arguments (`1`..`3`), or `0`.
unsigned scalar_intrinsic_value_arity(const llvm::IntrinsicInst* ii);

/// Evaluates `ExtractValueInst` over `{u,s}{add,sub,mul}.with.overflow` intrinsics.
std::optional<llvm::APInt> eval_overflow_extract(const llvm::ExtractValueInst& ev, const llvm::APInt& a,
                                                 const llvm::APInt& b);

/// Evaluates scalar bit/integer LLVM intrinsics (`ctpop`, `ctlz`, `cttz`, `bswap`, `bitreverse`,
/// `smin`, `smax`, `umin`, `umax`, `abs`, `fshl`, `fshr`), honoring poison-flag arguments.
/// When `out_poison_flag_violated` is non-null, sets it to `true` iff `std::nullopt` was returned
/// because an explicit constant `i1 true` poison flag triggered (`ctlz(0, true)`, `cttz(0, true)`,
/// or `abs(INT_MIN, true)`).
std::optional<llvm::APInt> eval_scalar_intrinsic(const llvm::IntrinsicInst& intr, const llvm::APInt& a,
                                                 const llvm::APInt* b = nullptr, const llvm::APInt* c = nullptr,
                                                 bool* out_poison_flag_violated = nullptr);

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

/// Returns the pointer operand of a `LoadInst`, `StoreInst`, `AtomicRMWInst`, or
/// `AtomicCmpXchgInst` matching `addrspace`, or `nullptr`.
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
                                               const llvm::BasicBlock* ctx_bb = nullptr, bool strict_noundef = false);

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
  bool may_alias_const_overlay(const llvm::Instruction* load_inst, VA load_va, uint64_t load_bytes,
                               bool trust_const = false) const;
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

/// ABI-significant parameter attributes preserved across conservative linking, symbolization, and slicing.
inline constexpr std::array<llvm::Attribute::AttrKind, 11> kAbiParamAttrs = {
    llvm::Attribute::ByVal, llvm::Attribute::ByRef,     llvm::Attribute::StructRet,  llvm::Attribute::InReg,
    llvm::Attribute::SExt,  llvm::Attribute::ZExt,      llvm::Attribute::InAlloca,   llvm::Attribute::Preallocated,
    llvm::Attribute::Nest,  llvm::Attribute::SwiftSelf, llvm::Attribute::SwiftError,
};

/// ABI-significant return attributes preserved across conservative linking, symbolization, and slicing.
inline constexpr std::array<llvm::Attribute::AttrKind, 3> kAbiRetAttrs = {
    llvm::Attribute::SExt,
    llvm::Attribute::ZExt,
    llvm::Attribute::InReg,
};

/// Strips a leading `\x01` LLVM literal-mangling prefix from an external symbol name if present.
inline llvm::StringRef normalize_extern_sym_name(llvm::StringRef sym) {
  if (!sym.empty() && sym.front() == '\x01') return sym.drop_front(1);
  return sym;
}

/// Reads authoritative `[image_base, image_end)` bounds from `!karyo.image_bounds` named metadata if valid.
std::optional<std::pair<VA, VA>> read_image_bounds(const llvm::Module& mod);

/// Peels `xor i1 x, true` and `icmp eq/ne i1 x, 0/1` inversions from a boolean `i1` value,
/// setting `out_flipped` to the parity of stripped negations.
inline const llvm::Value* strip_bool_nots(const llvm::Value* v, bool& out_flipped, unsigned max_depth = 16) {
  out_flipped = false;
  for (unsigned depth = 0; depth < max_depth && v; ++depth) {
    if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v); bo && bo->getOpcode() == llvm::Instruction::Xor) {
      const llvm::Value* op0 = bo->getOperand(0);
      const llvm::Value* op1 = bo->getOperand(1);
      if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->getBitWidth() == 1 && c1->isOne()) {
        out_flipped = !out_flipped;
        v = op0;
        continue;
      }
      if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->getBitWidth() == 1 && c0->isOne()) {
        out_flipped = !out_flipped;
        v = op1;
        continue;
      }
    }
    if (const auto* ic = llvm::dyn_cast<llvm::ICmpInst>(v)) {
      const auto pred = ic->getPredicate();
      if (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE) {
        const llvm::Value* op0 = ic->getOperand(0);
        const llvm::Value* op1 = ic->getOperand(1);
        const llvm::Value* inner = nullptr;
        const llvm::ConstantInt* ci = nullptr;
        if (const auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1); c1 && c1->getBitWidth() == 1) {
          inner = op0;
          ci = c1;
        } else if (const auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0); c0 && c0->getBitWidth() == 1) {
          inner = op1;
          ci = c0;
        }
        if (inner && ci) {
          if ((pred == llvm::ICmpInst::ICMP_EQ) != ci->isOne()) out_flipped = !out_flipped;
          v = inner;
          continue;
        }
      }
    }
    break;
  }
  return v;
}

inline llvm::Value* strip_bool_nots(llvm::Value* v, bool& out_flipped, unsigned max_depth = 16) {
  return const_cast<llvm::Value*>(strip_bool_nots(static_cast<const llvm::Value*>(v), out_flipped, max_depth));
}

}  // namespace karyo::ir
