#pragma once

#include <karyo/concolic_explorer.hpp>
#include <karyo/pcode_lowering.hpp>

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/CallingConv.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Value.h>

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llvm {
class AllocaInst;
class Function;
class LLVMContext;
class Type;
}  // namespace llvm

namespace karyo::concolic {

inline constexpr uint64_t kFnv1aOffset = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

std::string to_upper_ascii(std::string s);
std::string sanitize_ident(const std::string& s);
llvm::APInt load_le_apint(const uint8_t* bytes, uint32_t size);
void store_le_apint(uint8_t* dst, const llvm::APInt& val, uint32_t size);
bool in_va_ranges(VA va, const std::vector<std::pair<VA, VA>>& ranges);

class KnownSet {
 public:
  explicit KnownSet(size_t n = 0) : known_(n, false) {}

  bool known(size_t off, size_t len) const {
    if (off + len > known_.size()) return false;
    for (size_t i = 0; i < len; ++i) {
      if (!known_[off + i]) return false;
    }
    return true;
  }

  void mark(size_t off, size_t len, bool k) {
    if (off + len > known_.size()) known_.resize(off + len, false);
    for (size_t i = 0; i < len; ++i)
      known_[off + i] = k;
  }

  bool any(size_t off, size_t len) const {
    if (off >= known_.size()) return false;
    size_t end = std::min(off + len, known_.size());
    for (size_t i = off; i < end; ++i) {
      if (known_[i]) return true;
    }
    return false;
  }

  size_t size() const { return known_.size(); }

  bool operator==(const KnownSet& other) const = default;
  bool operator!=(const KnownSet& other) const = default;

 private:
  std::vector<bool> known_;
};

struct CompactReg {
  std::string name;
  uint64_t sleigh_off = 0;
  uint32_t size = 0;
  uint32_t compact_off = 0;
};

struct TwoVal {
  uint64_t v0 = 0;
  uint64_t v1 = 0;
  uint8_t bits = 0;        // 1..64
  uint64_t origin_id = 0;  // 0 = uncorrelated
  bool inverted = false;   // when origin_id != 0: false => (0->v0, 1->v1), true => (0->v1, 1->v0)

  uint64_t val_for(bool outcome) const { return (outcome ^ inverted) ? v1 : v0; }
  TwoVal strip_origin() const { return TwoVal{v0, v1, bits, 0, false}; }

  bool operator==(const TwoVal& o) const = default;
};

inline uint64_t twoval_mask(uint64_t v, unsigned bits) {
  return (bits >= 64) ? v : (v & ((1ULL << bits) - 1ULL));
}

inline std::optional<TwoVal> make_twoval_opt(uint64_t out0, uint64_t out1, unsigned bits, uint64_t origin_id = 0) {
  if (bits == 0 || bits > 64) return std::nullopt;
  out0 = twoval_mask(out0, bits);
  out1 = twoval_mask(out1, bits);
  if (out0 == out1) return std::nullopt;
  if (origin_id == 0) {
    if (out0 > out1) std::swap(out0, out1);
    return TwoVal{out0, out1, static_cast<uint8_t>(bits), 0, false};
  }
  if (out0 < out1) {
    return TwoVal{out0, out1, static_cast<uint8_t>(bits), origin_id, false};
  }
  return TwoVal{out1, out0, static_cast<uint8_t>(bits), origin_id, true};
}

enum class TwoValReconKind : uint8_t { None, Concrete, TwoVal };

struct TwoValReconResult {
  TwoValReconKind kind = TwoValReconKind::None;
  uint64_t concrete = 0;
  TwoVal tv{};
};

template <typename KeyT>
inline TwoValReconResult reconstruct_twoval_bytes(KeyT start, uint32_t sz, uint16_t pmask,
                                                  const std::array<uint8_t, 16>& pbytes,
                                                  const std::map<KeyT, std::pair<uint32_t, TwoVal>>& tv_map) {
  if (sz == 0 || sz > 8 || tv_map.empty()) return {};
  uint64_t val0 = 0;
  uint64_t val1 = 0;
  bool has_entry = false;
  KeyT first_key = 0;
  uint64_t common_oid = 0;

  for (uint32_t i = 0; i < sz; ++i) {
    if (((pmask >> i) & 1u) != 0) {
      uint64_t b = pbytes[i];
      val0 |= b << (i * 8);
      val1 |= b << (i * 8);
      continue;
    }
    KeyT bkey = start + i;
    auto it = tv_map.upper_bound(bkey);
    if (it == tv_map.begin()) return {};
    --it;
    KeyT ekey = it->first;
    uint32_t esz = it->second.first;
    const TwoVal& etv = it->second.second;
    if (bkey < ekey || bkey >= ekey + esz) return {};

    if (!has_entry) {
      has_entry = true;
      first_key = ekey;
      common_oid = etv.origin_id;
    } else if (ekey != first_key) {
      if (common_oid == 0 || etv.origin_id != common_oid) return {};
    }

    uint32_t boff = static_cast<uint32_t>(bkey - ekey);
    uint64_t b0 = (etv.val_for(false) >> (boff * 8)) & 0xFFULL;
    uint64_t b1 = (etv.val_for(true) >> (boff * 8)) & 0xFFULL;
    val0 |= b0 << (i * 8);
    val1 |= b1 << (i * 8);
  }

  if (!has_entry) return {};
  if (val0 == val1) {
    return TwoValReconResult{TwoValReconKind::Concrete, val0, {}};
  }
  auto tv = make_twoval_opt(val0, val1, sz * 8, common_oid);
  if (!tv) return {};
  return TwoValReconResult{TwoValReconKind::TwoVal, 0, *tv};
}

template <typename KeyT, typename ValT>
inline void erase_overlapping_range(std::map<KeyT, std::pair<uint32_t, ValT>>& m, KeyT start, uint32_t sz) {
  if (m.empty() || sz == 0) return;
  KeyT end = start + sz;
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    if (prev->first + prev->second.first > start) it = prev;
  }
  while (it != m.end() && it->first < end) {
    it = m.erase(it);
  }
}

template <typename KeyT>
inline bool has_exact_stack_ptr(const std::map<KeyT, std::pair<uint32_t, uint8_t>>& m, KeyT k, uint32_t sz) {
  auto it = m.find(k);
  return it != m.end() && it->second.first == sz && it->second.second != 0;
}

template <typename KeyT>
inline void erase_overlapping_twoval(std::map<KeyT, std::pair<uint32_t, TwoVal>>& m, KeyT start, uint32_t sz) {
  erase_overlapping_range(m, start, sz);
}

inline constexpr int kMaxCallArity = 32;
inline constexpr uint32_t kMaxStdcallPopBytes = static_cast<uint32_t>(kMaxCallArity) * 4u;

struct CallFrame {
  VA ret_va = 0;
  VA sp_at_push = 0;
  bool operator==(const CallFrame&) const = default;
};

struct ConcolicState {
  std::vector<uint8_t> regs;
  KnownSet reg_known;
  KnownSet reg_stack_taint;
  SymMemOverlay mem_ov;
  std::map<uint32_t, std::pair<uint32_t, TwoVal>> reg_twoval;
  std::map<VA, std::pair<uint32_t, TwoVal>> mem_twoval;
  std::map<uint32_t, std::pair<uint32_t, VA>> reg_iat_slot;
  std::map<VA, std::pair<uint32_t, VA>> mem_iat_slot;
  std::map<uint32_t, std::pair<uint32_t, uint8_t>> reg_stack_ptr;
  std::map<VA, std::pair<uint32_t, uint8_t>> mem_stack_ptr;
  uint8_t branch_tag = 0;
  bool writable_image_invalidated = false;
  bool stack_addr_escaped = false;
  bool sym_stack_ptr_spilled = false;
  std::vector<CallFrame> call_stack;
};

/// Erases tracked `mem_stack_ptr` slots overlapping `[lo, hi)` and sets `st.sym_stack_ptr_spilled`
/// if any entry overlapped so subsequent loads from those stack slots stay tainted.
inline void erase_stack_ptr_window(ConcolicState& st, VA lo, VA hi) {
  if (lo >= hi || st.mem_stack_ptr.empty()) return;
  auto it = st.mem_stack_ptr.lower_bound(lo);
  if (it != st.mem_stack_ptr.begin()) {
    auto prev = std::prev(it);
    if (prev->first + prev->second.first > lo) it = prev;
  }
  if (it != st.mem_stack_ptr.end() && it->first < hi) {
    st.sym_stack_ptr_spilled = true;
  }
  erase_overlapping_range(st.mem_stack_ptr, lo, static_cast<uint32_t>(std::min<uint64_t>(hi - lo, 0xFFFFFFFFULL)));
}

struct StateViewImpl final : public ConcolicStateView {
  const ConcolicState& st;
  const OverlayMap& base_mem;
  const std::unordered_map<std::string, std::pair<uint32_t, uint32_t>>& reg_lookup;
  VA teb_base = 0;
  bool writable_image_unknown = false;
  const std::vector<MemoryArenaSpec>* arenas = nullptr;
  bool symbolic_store_invalidates_writable = false;
  VA cur_pc = 0;

  StateViewImpl(const ConcolicState& s, const OverlayMap& bm,
                const std::unordered_map<std::string, std::pair<uint32_t, uint32_t>>& rl, VA tb, bool wiu = false,
                const std::vector<MemoryArenaSpec>* ar = nullptr, bool ssiw = false, VA pc_va = 0)
      : st(s),
        base_mem(bm),
        reg_lookup(rl),
        teb_base(tb),
        writable_image_unknown(wiu),
        arenas(ar),
        symbolic_store_invalidates_writable(ssiw),
        cur_pc(pc_va) {}

  bool in_arena(VA va) const {
    if (!arenas) return false;
    for (const auto& a : *arenas) {
      if (a.size > 0 && va >= a.base_va && va < a.base_va + a.size) return true;
    }
    return false;
  }

  std::optional<uint64_t> read_reg(const std::string& name) const override;
  std::optional<uint64_t> read_mem(VA va, uint32_t size) const override;
  VA pc() const override { return cur_pc; }
};

using NodeKey = ConcolicNodeKey;

struct ConcreteDeps {
  std::vector<std::pair<uint32_t, uint32_t>> regs;
  std::vector<std::pair<VA, uint32_t>> mems;
  bool had_symbolic_branch = false;
};

struct CachedInsn {
  InstructionInfo dis;
  SpecialInsnKind special = SpecialInsnKind::None;
  bool is_setcc = false;
  PCodeInsn pcode;
  LockedAtomicPlan atomic_plan;
};

struct CachedBlock {
  VA start_va = 0;
  std::vector<CachedInsn> insns;
  bool valid = false;
  bool has_indirect_transfer = false;
};

struct SymVal {
  llvm::Value* ir = nullptr;
  std::optional<llvm::APInt> cval;
  std::optional<TwoVal> twoval = std::nullopt;
  uint16_t partial_known_mask = 0;
  std::array<uint8_t, 16> partial_bytes{};
  std::optional<VA> iat_slot_va = std::nullopt;
  bool is_stack_ptr = false;
};

/// Result of sound stack-aliasing and range-narrowing analysis for a symbolic store address.
enum class StackStoreTargetKind : uint8_t {
  None = 0,       // Provably cannot alias local stack [stack_base, stack_arena_end)
  ExactSet = 1,   // Provably only touches a small set of stack VAs (each writes [va, va + sz))
  Range = 2,      // Provably only touches stack bytes inside [range_lo, range_hi)
  Unbounded = 3,  // May alias arbitrary bytes in [stack_base, stack_top)
};

struct StackStoreTarget {
  StackStoreTargetKind kind = StackStoreTargetKind::None;
  VA range_lo = 0;
  VA range_hi = 0;
  llvm::SmallVector<VA, 4> exact_vas;
};

/// Returns true if `addr_ir` may derive from a local stack address in `[stack_base, stack_arena_end)`.
bool may_alias_local_stack(llvm::Value* addr_ir, const ConcolicState& st, VA stack_base, VA stack_arena_end,
                           const llvm::AllocaInst* regs_alloca, const llvm::DataLayout& dl);

/// Soundly classifies which bytes of the local stack `[stack_base, stack_top)` a symbolic store
/// of width `store_size` at `addr_sv` may overwrite.
StackStoreTarget analyze_stack_store_target(const SymVal& addr_sv, uint32_t store_size, const ConcolicState& st,
                                            VA stack_base, VA stack_top, VA stack_arena_end,
                                            const llvm::AllocaInst* regs_alloca, const llvm::DataLayout& dl,
                                            const llvm::AllocaInst* stack_alloca = nullptr);

struct StateJoinContext {
  const OverlayMap& overlay;
  const std::vector<MemoryArenaSpec>& arenas;
  VA teb_base = 0;
  bool fresh_stack = true;
  bool writable_image_unknown = false;
  bool symbolic_store_invalidates_writable = false;
};

/// Sound lattice join `dst = dst |_| src` over concrete registers, `SymMemOverlay`,
/// correlated `TwoVal` entries, IAT slot provenance, stack-pointer taint, and invalidation flags.
void join_concolic_states(ConcolicState& dst, const ConcolicState& src, const StateJoinContext& jctx,
                          bool merge_branch_tag = false);

struct ResolvedCallPlan {
  llvm::Type* ret_ty = nullptr;
  int arity = 0;
  int x86_reg_arg_count = 0;
  llvm::CallingConv::ID cc = llvm::CallingConv::C;
  uint32_t stdcall_pop = 0;
};

/// Returns the LLVM return type for a call boundary (`i64` for 64-bit returns on x86).
llvm::Type* resolve_call_ret_ty(Arch arch, uint32_t ret_bits, llvm::LLVMContext& ctx, llvm::Type* iptr_ty);

/// Returns the number of register arguments (`ECX`/`EDX`) for an x86 LLVM calling convention.
int x86_cc_reg_arg_count(llvm::CallingConv::ID cc);

/// Maps an `X86CallingConv` hint to its initial LLVM calling convention and register-arg count.
void map_x86_calling_conv(X86CallingConv eff_cc, llvm::CallingConv::ID auto_fallback_cc, uint32_t& io_stdcall_pop,
                          llvm::CallingConv::ID& out_cc, int& out_reg_arg_count);

/// Finalizes x86 `stdcall` stack cleanup bytes or `Auto` -> `X86_StdCall` promotion for a known `arity`.
void finalize_x86_calling_conv(X86CallingConv eff_cc, int arity, bool allow_synth_pop, uint32_t& io_stdcall_pop,
                               llvm::CallingConv::ID& io_cc, int x86_reg_arg_count);

}  // namespace karyo::concolic
