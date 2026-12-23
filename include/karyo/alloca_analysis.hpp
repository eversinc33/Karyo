#pragma once

#include <karyo/ir_semantics.hpp>
#include <karyo/types.hpp>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallVector.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace llvm {
class AllocaInst;
class BasicBlock;
class ConstantRange;
class DataLayout;
class DominatorTree;
class Function;
class GEPOperator;
class Instruction;
class LLVMContext;
class MDNode;
class Module;
class Type;
class Value;
}  // namespace llvm

namespace karyo::ir {

struct AllocaAnalysisOptions {
  bool require_constant_offsets = true;
  bool allow_clobber_range = false;
  bool allow_phi_select = false;
  bool allow_mixed_phi_select = false;
  bool allow_mem_transfer = false;
  bool check_access_in_bounds = true;
};

struct AllocaByteUse {
  llvm::Instruction* inst = nullptr;
  uint64_t offset = 0;
  uint64_t size = 0;
  bool has_const_offset = false;
};

struct AllocaSummary {
  llvm::AllocaInst* alloca_inst = nullptr;
  uint64_t alloc_bytes = 0;
  bool escaped = false;
  std::vector<llvm::Value*> ptr_values;
  std::vector<llvm::Instruction*> ptr_ops;
  std::vector<AllocaByteUse> loads;
  std::vector<AllocaByteUse> stores;
  std::vector<AllocaByteUse> memsets;
  std::vector<AllocaByteUse> clobber_ranges;
  std::vector<llvm::Instruction*> lifetimes;
  std::vector<llvm::Instruction*> mem_transfers;
};

/// Analyzes pointer uses of a static `AllocaInst` and classifies escape status and byte-range accesses.
AllocaSummary analyze_static_alloca(llvm::AllocaInst* ai, const llvm::DataLayout& dl,
                                    const AllocaAnalysisOptions& opts = {});

/// Returns a byte-size when `ty` is a non-scalable scalar integer or fixed vector up to 16 bytes,
/// or 0 otherwise (treating stores of larger/aggregate types conservatively as escaping).
unsigned alloca_forwardable_store_bytes(const llvm::Type* ty, const llvm::DataLayout& dl);

inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) {
  if ((b > 0 && a > std::numeric_limits<int64_t>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int64_t>::min() - b)) {
    return false;
  }
  out = a + b;
  return true;
}

bool alloca_range_in_index_bounds(const llvm::AllocaInst* ai, int64_t off, uint64_t len, const llvm::DataLayout& dl);

/// Returns true if static `AllocaInst` `ai` is referenced by any `lifetime.start`/`lifetime.end`
/// intrinsic, or if the enclosing function contains any lifetime intrinsic whose pointer argument
/// cannot be proven to belong to a distinct `AllocaInst`.
bool alloca_has_lifetime_intrinsics(const llvm::AllocaInst* ai);

/// Accumulates the signed/modular byte-offset range of `gep` into `acc` (of width `W`).
/// Returns `false` on unsupported aggregate indices, overflow, or unbounded/full ranges.
bool accumulate_gep_byte_range(const llvm::GEPOperator* gep, const llvm::DataLayout& dl, unsigned W,
                               const llvm::BasicBlock* ctx_bb, llvm::ConstantRange& acc,
                               const llvm::Instruction* strict_ctx_inst = nullptr,
                               const llvm::DominatorTree* strict_dt = nullptr);

/// Computes a conservative non-negative byte interval `[out_lo, out_hi_excl)` within static
/// alloca `uai` that may be accessed by an `access_sz`-byte memory operation through `ptr`.
/// Uses exact pointer-index-width `ConstantRange` arithmetic across GEP chains without peeling
/// `freeze` or crossing address spaces. Returns `true` when bounded (with `out_lo == out_hi_excl == 0`
/// if the access is strictly at negative offsets before byte 0); returns `false` on unbounded or
/// wrapping ranges.
bool resolve_alloca_gep_byte_range(const llvm::Value* ptr, const llvm::AllocaInst* uai, const llvm::DataLayout& dl,
                                   uint64_t access_sz, int64_t& out_lo, int64_t& out_hi_excl,
                                   const llvm::BasicBlock* ctx_bb = nullptr);

/// Returns true iff `inst` is an equality `ICmpInst` comparing `ai` (or an in-bounds constant
/// offset within `ai`, optionally via a single full-width `ptrtoint`) against null/zero when
/// null pointers are invalid in `ai`'s address space.
bool is_pure_non_escaping_alloca_null_check(const llvm::Instruction* inst, const llvm::AllocaInst* ai,
                                            const llvm::DataLayout& dl);

/// Escape classification for a static entry alloca under speculative load/store lowering.
enum class AllocaEscapeClass : uint8_t { Unescaped, PtrToIntOnly, DirectEscaped };

/// Classifies a static `addrspace(0)` entry alloca into `Unescaped`, `PtrToIntOnly`, or
/// `DirectEscaped` using a unified pointer use worklist.
AllocaEscapeClass classify_alloca_ptr_escapes(llvm::AllocaInst* ai, const llvm::DataLayout& dl);

/// Collects flow-sensitive escape instructions for `ai` (tracking pointer derivations as well as
/// `ptrtoint` values spilled back into `ai` and reloaded later along reachable CFG paths).
/// If a non-instruction / ConstantExpr use escapes globally, `ai` itself is included in the set.
std::unordered_set<llvm::Instruction*> collect_alloca_escape_points(llvm::AllocaInst* ai, const llvm::DataLayout& dl,
                                                                    CfgReachabilityCache* cfg_reach_cache = nullptr);

/// Returns true if an escape instruction can directly expose address bits of `ai` into control
/// flow or opaque values (e.g. `icmp`, `br`, `switch`, `udiv`/`sdiv`, calls), enabling an unrelated
/// `inttoptr` expression to alias `ai` without data-flow provenance from `ai`.
bool is_address_bits_exposed_escape(const llvm::Instruction* inst);

/// Collects instructions where address bits of `ai` may become exposed to control flow or
/// comparisons—including direct bit-exposing escapes and any reachable calls or reloaded-value
/// comparisons/branches/divisions/calls downstream of an escaping `StoreInst`.
std::unordered_set<llvm::Instruction*> collect_address_bits_exposed_points(
    llvm::AllocaInst* ai, const std::unordered_set<llvm::Instruction*>& escapes, CfgReachabilityCache& cfg_reach);

/// Returns true if memory access through `ptr` may alias an already-escaped local stack alloca `ai`.
/// Rejects disjoint segment spaces, other entry allocas/globals/arguments, bounded pure `IntToPtr`
/// derivations, and (when `!address_bits_exposed && !mem_escaped`) loads whose pointer provenance
/// cannot alias `ai`. Fails closed whenever `address_bits_exposed` is set or `mem_escaped` blocks
/// trusting memory loads.
bool ptr_may_alias_escaped_alloca(const llvm::Value* ptr, const llvm::AllocaInst* ai, const llvm::DataLayout& dl,
                                  bool address_bits_exposed = false, bool mem_escaped = true);

unsigned alloca_access_bytes(llvm::Type* t, const llvm::DataLayout& dl, unsigned max_bytes);

struct TrackedAllocasContext {
  std::vector<llvm::AllocaInst*> ordered;
  std::unordered_set<llvm::AllocaInst*> tracked;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> escapes;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> escaped_on_entry;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> mem_escapes;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> mem_escaped_on_entry;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::Instruction*>> bits_exposed_escapes;
  std::unordered_map<llvm::AllocaInst*, std::unordered_set<llvm::BasicBlock*>> bits_exposed_on_entry;

  void collect(llvm::Function& fn, const llvm::DataLayout& dl);
  bool resolve_ptr(llvm::Value* ptr, const llvm::DataLayout& dl, llvm::AllocaInst*& out_ai, int64_t& out_off) const;
  llvm::AllocaInst* find_underlying(llvm::Value* ptr) const;
};

/// Resolves bounded `select` trees (with scalar `i1` conditions) and bounded dynamic-index GEPs
/// over pointer casts and constant-offset GEPs into a finite list of tracked
/// `(AllocaInst*, byte_offset)` targets.
/// Does not peel `freeze` because freezing a poisoned select or GEP can yield an arbitrary address.
bool collect_bounded_ptr_targets(llvm::Value* ptr, const llvm::DataLayout& dl, const TrackedAllocasContext& tctx,
                                 llvm::SmallVectorImpl<std::pair<llvm::AllocaInst*, int64_t>>& out,
                                 int64_t extra_off = 0, unsigned depth = 0, const llvm::DominatorTree* dt = nullptr);

struct BinarySelectPtr {
  llvm::Value* cond = nullptr;
  llvm::AllocaInst* ai_t = nullptr;
  int64_t off_t = 0;
  llvm::AllocaInst* ai_f = nullptr;
  int64_t off_f = 0;
  unsigned num_selects = 0;
  bool chain_single_use = false;
};

/// Resolves a pointer expression built from a single scalar `i1` condition `cond` across
/// `select i1 cond, ptr_t, ptr_f` and/or nested GEPs with constant/`select i1 cond, C_t, C_f`
/// indices into exact tracked `(ai_t, off_t)` and `(ai_f, off_f)` targets using modular
/// pointer-index-width arithmetic. Rejects `UndefValue` (including `PoisonValue`) conditions.
/// When `ctx_bb` is non-null, `chain_single_use` is true iff every `SelectInst` encountered
/// and every intermediate pointer instruction at or downstream of a `SelectInst` lives in
/// `ctx_bb` and has `hasOneUse()`.
std::optional<BinarySelectPtr> try_resolve_binary_select_ptr(llvm::Value* ptr, const llvm::DataLayout& dl,
                                                             const TrackedAllocasContext& tctx,
                                                             const llvm::BasicBlock* ctx_bb = nullptr);

struct ProvenAllocaTargetRange {
  llvm::AllocaInst* ai = nullptr;
  int64_t lo = 0;
  int64_t hi_excl = 0;
};

/// Proves whether an `addrspace(1)` pointer `ptr` strictly derives from a single tracked static
/// entry `AllocaInst` (every control-flow arm derived from `ai` without base cancellation or mixed
/// external arms) AND whether an `access_sz`-byte access through `ptr` stays strictly within
/// `[0, alloc_bytes]` without wrapping or lifetime reuse. Fails closed (`std::nullopt`) otherwise.
std::optional<ProvenAllocaTargetRange> resolve_proven_as1_alloca_byte_range(
    const llvm::Value* ptr, uint64_t access_sz, const TrackedAllocasContext& tctx, const llvm::DataLayout& dl,
    const llvm::Instruction* ctx_inst = nullptr, const llvm::DominatorTree* dt = nullptr,
    llvm::DenseMap<const llvm::AllocaInst*, bool>* lifetime_cache = nullptr);

/// Canonical representation of `!karyo.local_frame` metadata.
struct LocalFrameMeta {
  VA stack_base = 0;
  VA stack_top = 0;
  VA frame_lo = 0;
  VA frame_hi = 0;
  std::string alloca_name;
};

bool parse_local_frame_meta(const llvm::MDNode* md, LocalFrameMeta& out, bool allow_empty_frame = false);
std::optional<LocalFrameMeta> get_local_frame_meta(const llvm::Function& fn, const llvm::Module* mod = nullptr,
                                                   bool allow_empty_frame = false);
llvm::MDNode* build_local_frame_md(llvm::LLVMContext& ctx, const LocalFrameMeta& meta);

}  // namespace karyo::ir
