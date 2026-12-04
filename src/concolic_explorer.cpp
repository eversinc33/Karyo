#include <karyo/concolic_explorer.hpp>
#include <karyo/emulator.hpp>
#include <karyo/finite_domain.hpp>
#include <karyo/func_summary.hpp>
#include <karyo/iat_binding.hpp>
#include <karyo/pcode_lowering.hpp>
#include <karyo/win32_abi_db.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>
#include <karyo/z3_engine.hpp>

#include <atomic>
#include <mutex>
#include <thread>

#include "opcodes.hh"

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/PassManager.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <deque>
#include <set>
#include <sstream>
#include <stdexcept>

namespace karyo {

namespace {

constexpr unsigned kTargetAS = 1;
constexpr unsigned kX64GsAS = 256;
constexpr unsigned kX86FsAS = 257;

constexpr uint64_t kFnv1aOffset = 14695981039346656037ULL;
constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

std::string to_upper_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string sanitize_ident(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out;
}

llvm::APInt load_le_apint(const uint8_t* bytes, uint32_t size) {
  llvm::APInt val(size * 8, 0);
  for (uint32_t i = 0; i < size; ++i) {
    llvm::APInt b(size * 8, bytes[i]);
    val |= (b << (i * 8));
  }
  return val;
}

void store_le_apint(uint8_t* dst, const llvm::APInt& val, uint32_t size) {
  for (uint32_t i = 0; i < size; ++i) {
    llvm::APInt shifted = val.lshr(i * 8);
    dst[i] = static_cast<uint8_t>(shifted.trunc(8).getZExtValue());
  }
}

bool in_va_ranges(VA va, const std::vector<std::pair<VA, VA>>& ranges) {
  for (const auto& [lo, hi] : ranges) {
    if (va >= lo && va < hi) return true;
  }
  return false;
}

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

}  // namespace

// ============================================================================
// SymMemOverlay
// ============================================================================

int16_t SymMemOverlay::get(VA va) const {
  auto it = pages_.find(va >> 8);
  if (it == pages_.end()) return kAbsent;
  return (*it->second)[va & 0xFF];
}

void SymMemOverlay::set(VA va, int16_t v) {
  uint64_t pk = va >> 8;
  auto it = pages_.find(pk);
  if (it == pages_.end()) {
    if (v == kAbsent) return;
    auto p = std::make_shared<Page>();
    p->fill(kAbsent);
    (*p)[va & 0xFF] = v;
    pages_.emplace(pk, std::move(p));
    return;
  }
  if ((*it->second)[va & 0xFF] == v) return;
  if (it->second.use_count() > 1) {
    it->second = std::make_shared<Page>(*it->second);
  }
  (*it->second)[va & 0xFF] = v;
}

bool SymMemOverlay::has_dirty_in_range(VA va, uint32_t size) const {
  for (uint32_t i = 0; i < size; ++i) {
    int16_t v = get(va + i);
    if (v >= 0 || v == kDirtySym) return true;
  }
  return false;
}

bool SymMemOverlay::operator==(const SymMemOverlay& other) const {
  if (pages_.size() != other.pages_.size()) return false;
  auto it1 = pages_.begin();
  auto it2 = other.pages_.begin();
  for (; it1 != pages_.end(); ++it1, ++it2) {
    if (it1->first != it2->first) return false;
    if (it1->second == it2->second) continue;
    if (*it1->second != *it2->second) return false;
  }
  return true;
}

bool SymMemOverlay::concrete_bytes_equal(const SymMemOverlay& other) const {
  auto page_has_concrete = [](const Page& p) {
    for (int16_t v : p) {
      if (v >= 0) return true;
    }
    return false;
  };
  auto it1 = pages_.begin();
  auto it2 = other.pages_.begin();
  while (it1 != pages_.end() || it2 != other.pages_.end()) {
    if (it1 != pages_.end() && (it2 == other.pages_.end() || it1->first < it2->first)) {
      if (page_has_concrete(*it1->second)) return false;
      ++it1;
    } else if (it2 != other.pages_.end() && (it1 == pages_.end() || it2->first < it1->first)) {
      if (page_has_concrete(*it2->second)) return false;
      ++it2;
    } else {
      if (it1->second != it2->second) {
        const Page& p1 = *it1->second;
        const Page& p2 = *it2->second;
        for (unsigned i = 0; i < 256; ++i) {
          if ((p1[i] >= 0 || p2[i] >= 0) && p1[i] != p2[i]) return false;
        }
      }
      ++it1;
      ++it2;
    }
  }
  return true;
}

bool SymMemOverlay::merge_from(const SymMemOverlay& other, const OverlayMap& base_mem, bool dst_writable_inv,
                               bool src_writable_inv, bool global_writable_unk,
                               const std::vector<MemoryArenaSpec>* arenas) {
  bool changed = false;
  auto it1 = pages_.begin();
  auto it2 = other.pages_.begin();

  auto in_arena = [&](VA va) -> bool {
    if (!arenas) return false;
    for (const auto& a : *arenas) {
      if (a.size > 0 && va >= a.base_va && va < a.base_va + a.size) return true;
    }
    return false;
  };

  auto base_byte = [&](VA va, uint8_t& out, bool writable_inv) -> bool {
    MemoryMutability mut = MemoryMutability::Mutable;
    auto b = base_mem.read_byte(va, &mut);
    if (!b || mut == MemoryMutability::Volatile) return false;
    if (mut == MemoryMutability::Mutable && (global_writable_unk || (writable_inv && !in_arena(va)))) return false;
    out = *b;
    return true;
  };

  auto merge_byte = [&](VA va, int16_t a, int16_t b) -> int16_t {
    if (a == b) return a;
    if (a == kAbsent) {
      uint8_t bb = 0;
      if (b >= 0 && base_byte(va, bb, dst_writable_inv) && bb == b) return a;
      return (b == kCleanSym) ? kCleanSym : kDirtySym;
    }
    if (b == kAbsent) {
      uint8_t bb = 0;
      if (a >= 0 && base_byte(va, bb, src_writable_inv) && bb == a) return a;
      return (a == kCleanSym) ? kCleanSym : kDirtySym;
    }
    if (a < 0 && b < 0) {
      return (a == kDirtySym || b == kDirtySym) ? kDirtySym : kCleanSym;
    }
    return kDirtySym;
  };

  while (it1 != pages_.end() || it2 != other.pages_.end()) {
    if (it1 != pages_.end() && (it2 == other.pages_.end() || it1->first < it2->first)) {
      VA base_va = it1->first << 8;
      const Page& p = *it1->second;
      bool need_mut = false;
      for (unsigned i = 0; i < 256; ++i) {
        if (p[i] == kAbsent || p[i] == kDirtySym || p[i] == kCleanSym) continue;
        if (merge_byte(base_va + i, p[i], kAbsent) != p[i]) {
          need_mut = true;
          break;
        }
      }
      if (need_mut) {
        changed = true;
        if (it1->second.use_count() > 1) {
          it1->second = std::make_shared<Page>(*it1->second);
        }
        Page& mp = *it1->second;
        for (unsigned i = 0; i < 256; ++i) {
          if (mp[i] != kAbsent) mp[i] = merge_byte(base_va + i, mp[i], kAbsent);
        }
      }
      ++it1;
    } else if (it2 != other.pages_.end() && (it1 == pages_.end() || it2->first < it1->first)) {
      VA base_va = it2->first << 8;
      const Page& op = *it2->second;
      auto np = std::make_shared<Page>();
      bool any_non_absent = false;
      for (unsigned i = 0; i < 256; ++i) {
        int16_t m = merge_byte(base_va + i, kAbsent, op[i]);
        (*np)[i] = m;
        if (m != kAbsent) any_non_absent = true;
      }
      if (any_non_absent) {
        changed = true;
        pages_.emplace_hint(it1, it2->first, std::move(np));
      }
      ++it2;
    } else {
      if (it1->second != it2->second) {
        VA base_va = it1->first << 8;
        const Page& p1 = *it1->second;
        const Page& p2 = *it2->second;
        bool need_mut = false;
        for (unsigned i = 0; i < 256; ++i) {
          if (p1[i] != p2[i] && merge_byte(base_va + i, p1[i], p2[i]) != p1[i]) {
            need_mut = true;
            break;
          }
        }
        if (need_mut) {
          changed = true;
          if (it1->second.use_count() > 1) {
            it1->second = std::make_shared<Page>(*it1->second);
          }
          Page& mp = *it1->second;
          for (unsigned i = 0; i < 256; ++i) {
            if (mp[i] != p2[i]) mp[i] = merge_byte(base_va + i, mp[i], p2[i]);
          }
        }
      }
      ++it1;
      ++it2;
    }
  }
  return changed;
}

void SymMemOverlay::invalidate_if(const std::function<bool(VA)>& pred) {
  for (auto& [page_idx, page_ptr] : pages_) {
    VA base_va = page_idx << 8;
    const Page& p = *page_ptr;
    bool need_mut = false;
    for (unsigned i = 0; i < 256; ++i) {
      if (p[i] >= 0 && pred(base_va + i)) {
        need_mut = true;
        break;
      }
    }
    if (!need_mut) continue;
    if (page_ptr.use_count() > 1) {
      page_ptr = std::make_shared<Page>(*page_ptr);
    }
    Page& mp = *page_ptr;
    for (unsigned i = 0; i < 256; ++i) {
      if (mp[i] >= 0 && pred(base_va + i)) {
        mp[i] = kCleanSym;
      }
    }
  }
}

// ============================================================================
// StateExpr & ConcolicStateView
// ============================================================================

std::shared_ptr<StateExpr> StateExpr::make_const(uint64_t val) {
  auto e = std::make_shared<StateExpr>();
  e->kind = StateExprKind::Const;
  e->imm = val;
  return e;
}

std::shared_ptr<StateExpr> StateExpr::make_reg(std::string name) {
  auto e = std::make_shared<StateExpr>();
  e->kind = StateExprKind::Reg;
  e->reg_name = std::move(name);
  return e;
}

std::shared_ptr<StateExpr> StateExpr::make_mem(std::shared_ptr<StateExpr> addr, uint32_t byte_width) {
  auto e = std::make_shared<StateExpr>();
  e->kind = StateExprKind::Mem;
  e->lhs = std::move(addr);
  e->byte_width = byte_width;
  return e;
}

std::shared_ptr<StateExpr> StateExpr::make_bin(StateExprKind kind, std::shared_ptr<StateExpr> a,
                                               std::shared_ptr<StateExpr> b) {
  auto e = std::make_shared<StateExpr>();
  e->kind = kind;
  e->lhs = std::move(a);
  e->rhs = std::move(b);
  return e;
}

std::optional<uint64_t> ConcolicStateView::eval(const StateExpr& expr) const {
  auto mask_width = [](uint64_t v, uint32_t byte_width) -> uint64_t {
    if (byte_width > 0 && byte_width < 8) {
      return v & ((1ULL << (byte_width * 8)) - 1ULL);
    }
    return v;
  };
  const unsigned bits = (expr.byte_width > 0 && expr.byte_width < 8) ? (expr.byte_width * 8u) : 64u;
  switch (expr.kind) {
    case StateExprKind::Const:
      return mask_width(expr.imm, expr.byte_width);
    case StateExprKind::Reg: {
      auto v = read_reg(expr.reg_name);
      if (!v) return std::nullopt;
      return mask_width(*v, expr.byte_width);
    }
    case StateExprKind::Mem: {
      if (!expr.lhs) return std::nullopt;
      auto addr = eval(*expr.lhs);
      if (!addr) return std::nullopt;
      return read_mem(*addr, expr.byte_width);
    }
    default: {
      if (!expr.lhs || !expr.rhs) return std::nullopt;
      auto a = eval(*expr.lhs);
      auto b = eval(*expr.rhs);
      if (!a || !b) return std::nullopt;
      uint64_t lhs_v = mask_width(*a, expr.byte_width);
      uint64_t rhs_v = mask_width(*b, expr.byte_width);
      uint64_t res = 0;
      switch (expr.kind) {
        case StateExprKind::Add:
          res = lhs_v + rhs_v;
          break;
        case StateExprKind::Sub:
          res = lhs_v - rhs_v;
          break;
        case StateExprKind::And:
          res = lhs_v & rhs_v;
          break;
        case StateExprKind::Or:
          res = lhs_v | rhs_v;
          break;
        case StateExprKind::Xor:
          res = lhs_v ^ rhs_v;
          break;
        case StateExprKind::Shl:
          res = (rhs_v >= bits) ? 0ULL : (lhs_v << rhs_v);
          break;
        case StateExprKind::LShr:
          res = (rhs_v >= bits) ? 0ULL : (lhs_v >> rhs_v);
          break;
        default:
          return std::nullopt;
      }
      return mask_width(res, expr.byte_width);
    }
  }
}

// ============================================================================
// Win32 / NTAPI / CRT Arity Table
// ============================================================================
// ConcolicExplorer Internal Engine
// ============================================================================

namespace {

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
inline void erase_overlapping_twoval(std::map<KeyT, std::pair<uint32_t, TwoVal>>& m, KeyT start, uint32_t sz) {
  erase_overlapping_range(m, start, sz);
}

struct ConcolicState {
  std::vector<uint8_t> regs;
  KnownSet reg_known;
  KnownSet reg_stack_taint;
  SymMemOverlay mem_ov;
  std::map<uint32_t, std::pair<uint32_t, TwoVal>> reg_twoval;
  std::map<VA, std::pair<uint32_t, TwoVal>> mem_twoval;
  std::map<uint32_t, std::pair<uint32_t, VA>> reg_iat_slot;
  std::map<VA, std::pair<uint32_t, VA>> mem_iat_slot;
  uint8_t branch_tag = 0;
  bool writable_image_invalidated = false;
  bool stack_addr_escaped = false;
};

struct StateViewImpl final : public ConcolicStateView {
  const ConcolicState& st;
  const OverlayMap& base_mem;
  const std::unordered_map<std::string, std::pair<uint32_t, uint32_t>>& reg_lookup;
  VA teb_base = 0;
  bool writable_image_unknown = false;
  const std::vector<MemoryArenaSpec>* arenas = nullptr;
  bool symbolic_store_invalidates_writable = false;

  StateViewImpl(const ConcolicState& s, const OverlayMap& bm,
                const std::unordered_map<std::string, std::pair<uint32_t, uint32_t>>& rl, VA tb, bool wiu = false,
                const std::vector<MemoryArenaSpec>* ar = nullptr, bool ssiw = false)
      : st(s),
        base_mem(bm),
        reg_lookup(rl),
        teb_base(tb),
        writable_image_unknown(wiu),
        arenas(ar),
        symbolic_store_invalidates_writable(ssiw) {}

  bool in_arena(VA va) const {
    if (!arenas) return false;
    for (const auto& a : *arenas) {
      if (a.size > 0 && va >= a.base_va && va < a.base_va + a.size) return true;
    }
    return false;
  }

  std::optional<uint64_t> read_reg(const std::string& name) const override {
    auto it = reg_lookup.find(to_upper_ascii(name));
    if (it == reg_lookup.end()) return std::nullopt;
    auto [off, sz] = it->second;
    if (sz > 8 || !st.reg_known.known(off, sz)) return std::nullopt;
    return load_le_apint(st.regs.data() + off, sz).getZExtValue();
  }

  std::optional<uint64_t> read_mem(VA va, uint32_t size) const override {
    if (size == 0 || size > 8) return std::nullopt;
    uint64_t acc = 0;
    for (uint32_t i = 0; i < size; ++i) {
      VA bva = va + i;
      int16_t ov = st.mem_ov.get(bva);
      uint8_t b = 0;
      if (ov != SymMemOverlay::kAbsent) {
        if (ov < 0) return std::nullopt;
        b = static_cast<uint8_t>(ov);
      } else {
        if (teb_base != 0 && bva >= teb_base && bva < teb_base + 0x2000 && !base_mem.is_mapped(bva, 1)) {
          return std::nullopt;
        }
        MemoryMutability mut = MemoryMutability::Mutable;
        auto mb = base_mem.read_byte(bva, &mut);
        if (!mb || mut == MemoryMutability::Volatile) return std::nullopt;
        if (mut == MemoryMutability::Mutable &&
            (writable_image_unknown ||
             (symbolic_store_invalidates_writable && st.writable_image_invalidated && !in_arena(bva)))) {
          return std::nullopt;
        }
        b = *mb;
      }
      acc |= static_cast<uint64_t>(b) << (i * 8);
    }
    return acc;
  }
};

using NodeKey = ConcolicNodeKey;

struct ConcreteDeps {
  std::vector<std::pair<uint32_t, uint32_t>> regs;
  std::vector<std::pair<VA, uint32_t>> mems;
  bool had_symbolic_branch = false;
};

enum class SpecialInsnKind : uint8_t {
  None = 0,
  Cpuid = 1,
  Rdtsc = 2,
  Rdtscp = 3,
  Trap = 4,
  SysInsn = 5,
  FastFail = 6,
};

struct CachedInsn {
  InstructionInfo dis;
  SpecialInsnKind special = SpecialInsnKind::None;
  bool is_setcc = false;
  PCodeInsn pcode;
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
};

class ExplorerSession {
 public:
  using BlockCacheMap = std::unordered_map<VA, std::shared_ptr<const CachedBlock>>;

  ExplorerSession(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh, OverlayMap overlay,
                  ConcolicOptions opts, BlockCacheMap& shared_block_cache)
      : image_(image),
        disasm_(disasm),
        sleigh_(&sleigh),
        overlay_(std::move(overlay)),
        opts_(std::move(opts)),
        arch_(image.arch()),
        ptr_bytes_(arch_ptr_size(image.arch())),
        ptr_bits_(arch_ptr_size(image.arch()) * 8),
        block_cache_(&shared_block_cache) {
    opts_.resume_session.reset();
    opts_.resume_module.reset();
    init_registers();
    init_iat_and_bounds();
  }

  VA entry_va() const { return opts_.entry_va; }

  void rebind_host(SleighEngine& main_sleigh, BlockCacheMap& main_cache) {
    sleigh_ = &main_sleigh;
    block_cache_ = &main_cache;
  }

  ConcolicReport run(std::shared_ptr<ConcolicSession> self_sess = nullptr) {
    fname_ = opts_.func_name;
    if (fname_.empty()) {
      std::ostringstream oss;
      oss << "sub_" << std::hex << opts_.entry_va;
      fname_ = oss.str();
    }

    raw_lm_ = std::make_unique<LiftedModule>(arch_, fname_, opts_.entry_va);
    ctx_ = &raw_lm_->context();
    mod_ = &raw_lm_->module();

    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);

    // Build standard Karyo ABI signature so PEPatcher & Z3Engine & verify_by_emulation work seamlessly
    llvm::FunctionType* fty = nullptr;
    if (arch_ == Arch::X86_64) {
      fty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty, iptr_ty, iptr_ty}, false);
    } else if (opts_.num_args == 0 && opts_.symbolic_regs.empty()) {
      fty = llvm::FunctionType::get(iptr_ty, {}, false);
    } else {
      fty = llvm::FunctionType::get(iptr_ty, {iptr_ty, iptr_ty}, false);
    }
    out_fn_ = llvm::Function::Create(fty, llvm::Function::ExternalLinkage, fname_, *mod_);
    out_fn_->addFnAttr("no-stack-arg-probe");
    if (arch_ == Arch::X86_64) {
      out_fn_->getArg(0)->setName("rcx");
      out_fn_->getArg(1)->setName("rdx");
      out_fn_->getArg(2)->setName("r8");
      out_fn_->getArg(3)->setName("r9");
    } else if (out_fn_->arg_size() == 2) {
      out_fn_->getArg(0)->setName("ecx");
      out_fn_->getArg(1)->setName("edx");
    }

    entry_bb_ = llvm::BasicBlock::Create(*ctx_, "entry", out_fn_);
    llvm::IRBuilder<> eb(entry_bb_);

    auto* reg_arr_ty = llvm::ArrayType::get(i8_ty, reg_buf_size_);
    out_regs_ = eb.CreateAlloca(reg_arr_ty, nullptr, "karyo_regs");
    out_regs_->setAlignment(llvm::Align(16));
    eb.CreateMemSet(out_regs_, eb.getInt8(0), reg_buf_size_, llvm::Align(16));

    // Setup promotable memory arenas (user-defined + synthetic concolic stack)
    arenas_ = opts_.arenas;
    stack_arena_end_ = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
    if (opts_.fresh_stack && opts_.stack_base < stack_arena_end_) {
      bool has_stack = false;
      for (const auto& a : arenas_) {
        if (opts_.stack_base >= a.base_va && stack_arena_end_ <= a.base_va + a.size) {
          has_stack = true;
          break;
        }
      }
      if (!has_stack) {
        arenas_.push_back(MemoryArenaSpec{"karyo_cstack", opts_.stack_base, stack_arena_end_ - opts_.stack_base});
      }
    }

    arena_allocas_.assign(arenas_.size(), llvm::WeakVH());
    for (size_t i = 0; i < arenas_.size(); ++i) {
      if (arenas_[i].size == 0) continue;
      auto* aty = llvm::ArrayType::get(i8_ty, arenas_[i].size);
      std::string aname =
          arenas_[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas_[i].name);
      auto* ai = eb.CreateAlloca(aty, nullptr, aname);
      ai->setAlignment(llvm::Align(16));
      eb.CreateMemSet(ai, eb.getInt8(0), arenas_[i].size, llvm::Align(16));
      arena_allocas_[i] = ai;
      if (aname == "karyo_cstack" || aname == "stack") {
        stack_alloca_idx_ = static_cast<int>(i);
      }
    }

    // Seed initial architectural state (concrete + symbolic ABI arguments)
    ConcolicState init_st = build_initial_state(eb);

    VA init_vpc = eval_vpc(init_st);
    uint64_t init_rsp = track_rsp_for(opts_.entry_va, init_st);
    NodeKey root_key = make_node_key(init_st, opts_.entry_va, init_vpc, init_rsp, 0);

    auto* root_bb = create_node_bb(root_key);
    node_bb_[root_key] = root_bb;
    node_entry_state_[root_key] = std::move(init_st);
    eb.CreateBr(root_bb);

    worklist_.push_back(root_key);
    in_queue_.insert(root_key);

    drain_worklist_and_z3_rounds(/*run_z3=*/true);
    return build_report(std::move(self_sess));
  }

  ConcolicReport resume(OverlayMap new_overlay, const ConcolicOptions& new_opts,
                        std::shared_ptr<ConcolicSession> self_sess) {
    overlay_ = std::move(new_overlay);
    summary_cache_.clear();
    opts_.call_boundary = new_opts.call_boundary;
    opts_.node_key = new_opts.node_key;
    opts_.max_nodes = new_opts.max_nodes;
    opts_.max_node_revisits = new_opts.max_node_revisits;
    opts_.max_node_splits = new_opts.max_node_splits;
    opts_.max_concrete_loop_iters = new_opts.max_concrete_loop_iters;
    opts_.optimize = new_opts.optimize;
    opts_.opt_level = new_opts.opt_level;
    opts_.opt_pipeline = new_opts.opt_pipeline;
    opts_.run_cobra_mba = new_opts.run_cobra_mba;
    opts_.fork_on_setcc = new_opts.fork_on_setcc;
    opts_.writable_image_unknown = new_opts.writable_image_unknown;
    opts_.symbolic_store_invalidates_writable = new_opts.symbolic_store_invalidates_writable;

    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    bool any_expanded = false;

    // Helper to recover newly-constant RSP in `site.st` via a lightweight probe on `raw_lm_`
    auto recover_constant_rsp_for_sites = [&]() {
      auto rsp_it = reg_by_name_.find(sp_reg_name_);
      if (rsp_it == reg_by_name_.end()) return;
      auto [rsp_coff, rsp_sz] = rsp_it->second;
      bool need_probe = false;
      for (const auto& [_, s] : indirect_sites_) {
        if (!s.st.reg_known.known(rsp_coff, rsp_sz)) {
          need_probe = true;
          break;
        }
      }
      if (!need_probe || out_fn_->size() > 8192) return;

      auto cloned = llvm::CloneModule(*mod_);
      auto* cfn = cloned->getFunction(out_fn_->getName());
      if (!cfn) return;
      llvm::AllocaInst* cregs = nullptr;
      for (auto& I : cfn->getEntryBlock()) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == "karyo_regs") {
          cregs = ai;
          break;
        }
      }
      if (!cregs) return;

      auto* ciptr_ty = llvm::Type::getIntNTy(cloned->getContext(), ptr_bits_);
      auto* probe_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(cloned->getContext()), {ciptr_ty}, false);
      auto probe_fn = cloned->getOrInsertFunction("__karyo_rsp_probe", probe_ty);
      for (auto& cbb : *cfn) {
        std::string bname = cbb.getName().str();
        auto sit = indirect_sites_.find(bname);
        if (sit == indirect_sites_.end() || sit->second.st.reg_known.known(rsp_coff, rsp_sz)) continue;
        llvm::IRBuilder<> pb(cbb.getTerminator());
        auto* gep = pb.CreateInBoundsGEP(pb.getInt8Ty(), cregs, pb.getInt64(rsp_coff));
        auto* ld = pb.CreateLoad(ciptr_ty, gep);
        auto* pcall = pb.CreateCall(probe_fn, {ld});
        pcall->setMetadata("karyo.rsp_site",
                           llvm::MDNode::get(cloned->getContext(), llvm::MDString::get(cloned->getContext(), bname)));
      }

      llvm::PassBuilder pb;
      llvm::LoopAnalysisManager lam;
      llvm::FunctionAnalysisManager fam;
      llvm::CGSCCAnalysisManager cgam;
      llvm::ModuleAnalysisManager mam;
      pb.registerModuleAnalyses(mam);
      pb.registerCGSCCAnalyses(cgam);
      pb.registerFunctionAnalyses(fam);
      pb.registerLoopAnalyses(lam);
      pb.crossRegisterProxies(lam, fam, cgam, mam);
      pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2).run(*cloned, mam);

      for (auto& cbb : *cfn) {
        for (auto& I : cbb) {
          auto* call = llvm::dyn_cast<llvm::CallInst>(&I);
          if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != "__karyo_rsp_probe") {
            continue;
          }
          auto* md = call->getMetadata("karyo.rsp_site");
          if (!md || md->getNumOperands() < 1) continue;
          auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0));
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
          if (!mds || !ci) continue;
          auto sit = indirect_sites_.find(mds->getString().str());
          if (sit == indirect_sites_.end()) continue;
          llvm::APInt rsp_ap(rsp_sz * 8, ci->getZExtValue());
          store_le_apint(sit->second.st.regs.data() + rsp_coff, rsp_ap, rsp_sz);
          sit->second.st.reg_known.mark(rsp_coff, rsp_sz, true);
        }
      }
    };

    recover_constant_rsp_for_sites();

    // 0. Direct per-site target injection (`site_targets` / `site_targets_by_name`).
    //    1 target -> direct branch (no SwitchInst, no `.fswdef`); >=2 targets -> closed SwitchInst.
    if (!new_opts.site_targets.empty() || !new_opts.site_targets_by_name.empty()) {
      std::map<std::string, std::vector<VA>> merged_by_bn;
      std::map<std::string, std::unordered_set<VA>> seen_by_bn;
      auto merge_site = [&](const std::string& bn, const std::vector<VA>& vas) {
        if (vas.empty() || !indirect_sites_.contains(bn)) return;
        auto& dst = merged_by_bn[bn];
        auto& seen = seen_by_bn[bn];
        for (VA v : vas) {
          if (seen.insert(v).second) dst.push_back(v);
        }
      };
      for (const auto& [sid, vas] : new_opts.site_targets) {
        if (auto it = site_id_to_bname_.find(sid); it != site_id_to_bname_.end()) {
          merge_site(it->second, vas);
        }
      }
      for (const auto& [bn, vas] : new_opts.site_targets_by_name) {
        merge_site(bn, vas);
      }
      std::vector<IndirectTargetSet> direct_tsets;
      for (auto& [bn, vas] : merged_by_bn) {
        if (vas.empty()) continue;
        IndirectTargetSet ts;
        ts.block_name = bn;
        ts.insn_va = indirect_sites_[bn].from_nk.addr;
        ts.targets = std::move(vas);
        ts.complete = true;
        direct_tsets.push_back(std::move(ts));
      }
      if (!direct_tsets.empty() && expand_target_sets(direct_tsets)) {
        any_expanded = true;
      }
    }

    // 1. Expand open `indirect_sites_` matched by updated `force_succ` entries
    std::vector<std::string> init_keys;
    init_keys.reserve(indirect_sites_.size());
    for (const auto& [k, _] : indirect_sites_) {
      init_keys.push_back(k);
    }
    for (const auto& bname : init_keys) {
      auto sit = indirect_sites_.find(bname);
      if (sit == indirect_sites_.end() || sit->second.is_tail_call) continue;
      auto fit = opts_.call_boundary.force_succ.find(sit->second.from_nk.addr);
      if (fit == opts_.call_boundary.force_succ.end() || fit->second.empty()) continue;

      std::vector<VA> new_vas;
      std::unordered_set<VA> dedup;
      for (VA va : fit->second) {
        if (!sit->second.forced_cases.contains(va) && dedup.insert(va).second) {
          new_vas.push_back(va);
        }
      }
      if (new_vas.empty()) continue;

      if (sit->second.parent_sw != nullptr) {
        llvm::SwitchInst* sw = sit->second.parent_sw;
        NodeKey fnk = sit->second.from_nk;
        ConcolicState base_st = sit->second.st;
        bool is_call_x = sit->second.is_call_xfer;
        std::string base_nm = sit->second.base_bb_name;
        for (VA v : new_vas) {
          sit->second.forced_cases.insert(v);
        }
        for (VA tgt_va : new_vas) {
          llvm::BasicBlock* case_bb =
              llvm::BasicBlock::Create(*ctx_, base_nm + ".fcase_" + std::to_string(tgt_va), out_fn_);
          node_fork_bbs_[fnk].push_back(case_bb);
          llvm::IRBuilder<> cb(case_bb);
          SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
          ExecStep cs;
          cs.dst_bb = case_bb;
          cs.st = base_st;
          handle_control_transfer(cs, case_sv, is_call_x, fnk, cb);
          sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
        }
        any_expanded = true;
      } else {
        JumpIndirectSite site = std::move(sit->second);
        indirect_sites_.erase(sit);
        llvm::BasicBlock* bb = site.bb;
        llvm::CallInst* jcall = site.call;
        llvm::Value* target_val = site.target_expr ? site.target_expr : jcall->getArgOperand(0);
        if (auto* term = bb->getTerminator()) term->eraseFromParent();
        jcall->eraseFromParent();

        std::string base_nm = bb->getName().str();
        llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_nm + ".fswdef", out_fn_);
        node_fork_bbs_[site.from_nk].push_back(def_bb);

        llvm::IRBuilder<> sb(bb);
        llvm::SwitchInst* sw = sb.CreateSwitch(target_val, def_bb, new_vas.size());

        {
          llvm::IRBuilder<> dfb(def_bb);
          auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
          uint64_t sid = next_site_id_++;
          auto* jty = llvm::FunctionType::get(dfb.getVoidTy(), {iptr_ty, iptr_ty, i64_ty}, false);
          auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
          auto* def_jcall = dfb.CreateCall(jfn, {target_val, llvm::ConstantInt::get(iptr_ty, site.from_nk.addr),
                                                 llvm::ConstantInt::get(i64_ty, sid)});
          std::string def_bname = def_bb->getName().str();
          def_jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, def_bname)));
          JumpIndirectSite def_site;
          def_site.site_id = sid;
          def_site.call = def_jcall;
          def_site.target_expr = target_val;
          def_site.bb = def_bb;
          def_site.from_nk = site.from_nk;
          def_site.st = site.st;
          def_site.is_tail_call = false;
          def_site.is_call_xfer = site.is_call_xfer;
          def_site.parent_sw = sw;
          def_site.base_bb_name = base_nm;
          def_site.forced_cases.insert(new_vas.begin(), new_vas.end());
          site_id_to_bname_[sid] = def_bname;
          indirect_sites_[def_bname] = std::move(def_site);

          ExecStep ds;
          ds.dst_bb = def_bb;
          ds.st = site.st;
          dfb.CreateRet(load_reg_arg(ds, ret_reg_name_.c_str(), dfb));
        }

        for (VA tgt_va : new_vas) {
          llvm::BasicBlock* case_bb =
              llvm::BasicBlock::Create(*ctx_, base_nm + ".fcase_" + std::to_string(tgt_va), out_fn_);
          node_fork_bbs_[site.from_nk].push_back(case_bb);
          llvm::IRBuilder<> cb(case_bb);
          SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
          ExecStep cs;
          cs.dst_bb = case_bb;
          cs.st = site.st;
          handle_control_transfer(cs, case_sv, site.is_call_xfer, site.from_nk, cb);
          sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
        }
        any_expanded = true;
      }
    }

    // 2. Harvest finite indirect jump & indirect call+ret targets folded in `new_opts.resume_module`
    if (const LiftedModule* cleaned = new_opts.resume_module.get()) {
      auto is_ret_like_tail = [](llvm::CallInst* call) -> bool {
        llvm::BasicBlock* pbb = call->getParent();
        if (!pbb) return false;
        for (const llvm::Instruction* cur = call->getNextNode(); cur != nullptr; cur = cur->getNextNode()) {
          if (llvm::isa<llvm::ReturnInst>(cur)) return true;
          if (auto* br = llvm::dyn_cast<llvm::BranchInst>(cur)) {
            if (!br->isUnconditional()) return false;
            llvm::BasicBlock* dst = br->getSuccessor(0);
            for (const auto& di : *dst) {
              if (!llvm::isa<llvm::PHINode>(&di) && !llvm::isa<llvm::ReturnInst>(&di)) return false;
            }
            return llvm::isa<llvm::ReturnInst>(dst->getTerminator());
          }
          if (cur->mayHaveSideEffects() || cur->mayReadOrWriteMemory()) return false;
        }
        return false;
      };

      std::unordered_map<std::string, std::pair<bool, std::vector<VA>>> per_site;
      for (const llvm::Function& cfn : cleaned->module()) {
        if (cfn.isDeclaration()) continue;
        for (const llvm::BasicBlock& cbb : cfn) {
          for (const llvm::Instruction& inst : cbb) {
            auto* call = const_cast<llvm::CallInst*>(llvm::dyn_cast<llvm::CallInst>(&inst));
            if (!call) continue;

            llvm::Value* target_expr = nullptr;
            bool is_ji = false;
            VA ji_from_va = 0;
            uint64_t ji_site_id = 0;
            bool is_ind_tail = false;

            if (call->getCalledFunction() && call->getCalledFunction()->getName() == "karyo.jump_indirect") {
              is_ji = true;
              target_expr = call->getArgOperand(0);
              if (call->arg_size() >= 2) {
                if (auto* cva = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1))) {
                  ji_from_va = cva->getZExtValue();
                }
              }
              if (call->arg_size() >= 3) {
                if (auto* csid = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(2))) {
                  ji_site_id = csid->getZExtValue();
                }
              }
            } else if (!call->getCalledFunction() && is_ret_like_tail(call)) {
              llvm::Value* callee = call->getCalledOperand();
              if (llvm::Operator::getOpcode(callee) == llvm::Instruction::IntToPtr) {
                is_ind_tail = true;
                target_expr = llvm::cast<llvm::Operator>(callee)->getOperand(0);
              }
            }
            if (!target_expr) continue;

            std::vector<std::string> matched_bnames;
            // Prefer metadata-proof explicit `site_id` operand first
            if (ji_site_id != 0) {
              if (auto id_it = site_id_to_bname_.find(ji_site_id); id_it != site_id_to_bname_.end()) {
                if (auto sit = indirect_sites_.find(id_it->second);
                    sit != indirect_sites_.end() &&
                    !opts_.call_boundary.force_succ.contains(sit->second.from_nk.addr)) {
                  matched_bnames.push_back(id_it->second);
                }
              }
            }
            if (matched_bnames.empty()) {
              if (auto* md = call->getMetadata("karyo.site"); md && md->getNumOperands() >= 1) {
                if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
                  std::string bn = mds->getString().str();
                  if (auto sit = indirect_sites_.find(bn);
                      sit != indirect_sites_.end() &&
                      !opts_.call_boundary.force_succ.contains(sit->second.from_nk.addr)) {
                    matched_bnames.push_back(bn);
                  }
                }
              }
            }
            if (matched_bnames.empty()) {
              size_t tail_site_count = 0;
              for (const auto& [_, s] : indirect_sites_) {
                if (s.is_tail_call && !opts_.call_boundary.force_succ.contains(s.from_nk.addr)) ++tail_site_count;
              }
              for (const auto& [bn, s] : indirect_sites_) {
                if (opts_.call_boundary.force_succ.contains(s.from_nk.addr)) continue;
                if (is_ji && !s.is_tail_call && s.parent_sw == nullptr && ji_from_va != 0 &&
                    s.from_nk.addr == ji_from_va) {
                  matched_bnames.push_back(bn);
                } else if (is_ind_tail && s.is_tail_call && tail_site_count == 1) {
                  matched_bnames.push_back(bn);
                }
              }
            }
            if (matched_bnames.empty()) continue;

            FiniteDomainOptions fd_opts;
            fd_opts.strict_01 = true;
            fd_opts.max_leaves = 14;
            fd_opts.max_targets = 64;
            fd_opts.reject_undef_poison_freeze = true;
            FiniteTargets ft = collect_finite_targets(target_expr, fd_opts);
            bool finite_ok = ft.is_proven();
            std::vector<VA> raw_tgts;
            if (finite_ok) {
              raw_tgts.reserve(ft.values.size());
              for (const llvm::APInt& ap : ft.values) {
                if (ap.getActiveBits() > 64) {
                  finite_ok = false;
                  raw_tgts.clear();
                  break;
                }
                raw_tgts.push_back(static_cast<VA>(ap.getZExtValue()));
              }
            }
            for (const std::string& bn : matched_bnames) {
              auto& entry = per_site[bn];
              if (entry.second.empty() && !entry.first) entry.first = true;
              if (!entry.first) continue;
              if (finite_ok) {
                for (VA va : raw_tgts) {
                  if (in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1)) {
                    entry.second.push_back(va);
                  }
                }
              } else {
                entry.first = false;
                entry.second.clear();
              }
            }
          }
        }
      }

      std::vector<IndirectTargetSet> tsets;
      for (auto& [bn, pr] : per_site) {
        if (!pr.first || pr.second.empty()) continue;
        std::sort(pr.second.begin(), pr.second.end());
        pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
        IndirectTargetSet its;
        its.block_name = bn;
        its.targets = std::move(pr.second);
        its.complete = true;
        tsets.push_back(std::move(its));
      }
      if (expand_target_sets(tsets)) {
        any_expanded = true;
      }
    }

    drain_worklist_and_z3_rounds(/*run_z3=*/any_expanded);
    return build_report(std::move(self_sess));
  }

 private:
  void drain_worklist_only() {
    max_nodes_unresolved_.clear();
    while (!worklist_.empty() && rep_.nodes_emitted < opts_.max_nodes) {
      NodeKey nk = worklist_.front();
      worklist_.pop_front();
      in_queue_.erase(nk);
      if (nk.vpc != 0) seen_vpcs_.insert(nk.vpc);
      emit_node(nk);
    }
    if (!worklist_.empty() && rep_.nodes_emitted >= opts_.max_nodes) {
      ++rep_.max_nodes_hits;
      for (const NodeKey& nk : worklist_) {
        max_nodes_unresolved_.push_back(ConcolicUnresolvedSite{nk.addr, nk.vpc, "max_nodes_cap"});
        if (auto it = node_bb_.find(nk); it != node_bb_.end() && !it->second->getTerminator()) {
          llvm::IRBuilder<> tb(it->second);
          emit_unexplored_terminator(nk.addr, tb);
        }
      }
    }
    rep_.unique_vstates = static_cast<uint32_t>(seen_vpcs_.size());

    // Seal any remaining unvisited placeholder blocks with a non-returning unexplored marker.
    for (auto& BB : *out_fn_) {
      if (!BB.getTerminator()) {
        VA bb_va = 0;
        for (const auto& [nk, nbb] : node_bb_) {
          if (nbb == &BB) {
            bb_va = nk.addr;
            break;
          }
        }
        llvm::IRBuilder<> tb(&BB);
        emit_unexplored_terminator(bb_va, tb);
      }
    }
    if (auto* unexp = mod_->getFunction("karyo.intrinsic.unexplored"); unexp && unexp->use_empty()) {
      unexp->eraseFromParent();
    }
  }

  bool expand_target_sets(const std::vector<IndirectTargetSet>& tsets) {
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    bool expanded = false;
    for (const auto& tset : tsets) {
      if (!tset.complete || tset.targets.empty()) continue;
      auto sit = indirect_sites_.find(tset.block_name);
      if (sit == indirect_sites_.end()) continue;
      if (!sit->second.is_call_xfer) {
        bool all_exec = std::all_of(tset.targets.begin(), tset.targets.end(),
                                    [&](VA va) { return in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1); });
        if (!all_exec) continue;
      }

      if (sit->second.is_tail_call) {
        // Only convert a speculative tail-call into internal CFG edges when every target classifies
        // as InternalCode (e.g. VM1 -> VM2 transition via `popfq; ret`).
        bool all_internal = std::all_of(tset.targets.begin(), tset.targets.end(), [&](VA va) {
          CallEffect dummy_eff;
          return classify_target(sit->second.st, true, va, /*is_call_or_jmp_out=*/false, dummy_eff) ==
                 TargetKind::InternalCode;
        });
        if (!all_internal) continue;
      }

      JumpIndirectSite site = std::move(sit->second);
      indirect_sites_.erase(sit);
      if (!site.is_tail_call && site.from_nk.addr != 0) {
        auto& dst_vec = rep_.resolved_indirect[site.from_nk.addr];
        for (VA tva : tset.targets) {
          if (std::find(dst_vec.begin(), dst_vec.end(), tva) == dst_vec.end()) {
            dst_vec.push_back(tva);
          }
        }
      }
      llvm::BasicBlock* bb = site.bb;
      llvm::CallInst* jcall = site.call;
      llvm::Value* target_val = site.target_expr ? site.target_expr : jcall->getArgOperand(0);

      if (site.is_tail_call) {
        if (rep_.external_calls > 0) --rep_.external_calls;
        if (rep_.vm_exits > 0) --rep_.vm_exits;
        while (!bb->empty()) {
          llvm::Instruction* last = &bb->back();
          bool done = (last == jcall);
          if (!last->getType()->isVoidTy()) {
            last->replaceAllUsesWith(llvm::PoisonValue::get(last->getType()));
          }
          last->eraseFromParent();
          if (done) break;
        }
      } else {
        if (auto* term = bb->getTerminator()) term->eraseFromParent();
        jcall->eraseFromParent();
      }

      auto emit_case_transfer = [&](llvm::BasicBlock* target_bb, VA tgt_va, llvm::IRBuilder<>& cb) {
        if (site.is_call_xfer) {
          SymVal case_sv{llvm::ConstantInt::get(iptr_ty, tgt_va), llvm::APInt(ptr_bits_, tgt_va)};
          ExecStep cs;
          cs.dst_bb = target_bb;
          cs.st = site.st;
          handle_control_transfer(cs, case_sv, /*is_call=*/true, site.from_nk, cb);
        } else {
          enqueue_target(site.from_nk, tgt_va, site.st, cb);
        }
      };

      if (tset.targets.size() == 1) {
        llvm::IRBuilder<> sb(bb);
        emit_case_transfer(bb, tset.targets[0], sb);
      } else {
        llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, bb->getName().str() + ".swdef", out_fn_);
        node_fork_bbs_[site.from_nk].push_back(def_bb);
        llvm::IRBuilder<> dfb(def_bb);
        dfb.CreateRet(llvm::ConstantInt::get(iptr_ty, 0));

        llvm::IRBuilder<> sb(bb);
        llvm::SwitchInst* sw = sb.CreateSwitch(target_val, def_bb, tset.targets.size());
        for (VA tgt_va : tset.targets) {
          llvm::BasicBlock* case_bb =
              llvm::BasicBlock::Create(*ctx_, bb->getName().str() + ".case_" + std::to_string(tgt_va), out_fn_);
          node_fork_bbs_[site.from_nk].push_back(case_bb);
          llvm::IRBuilder<> cb(case_bb);
          emit_case_transfer(case_bb, tgt_va, cb);
          sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
        }
      }
      expanded = true;
    }
    return expanded;
  }

  void drain_worklist_and_z3_rounds(bool run_z3) {
    drain_worklist_only();
    if (!run_z3) return;

    for (int z3_round = 0; z3_round < 128; ++z3_round) {
      if (indirect_sites_.empty() || out_fn_->size() > 16384 || rep_.nodes_emitted >= opts_.max_nodes) {
        break;
      }

      std::vector<IndirectTargetSet> tsets;
      {
        auto run_fast_clone_opt = [&](llvm::Module& m) {
          llvm::PassBuilder pb;
          llvm::LoopAnalysisManager lam;
          llvm::FunctionAnalysisManager fam;
          llvm::CGSCCAnalysisManager cgam;
          llvm::ModuleAnalysisManager mam;
          pb.registerModuleAnalyses(mam);
          pb.registerCGSCCAnalyses(cgam);
          pb.registerFunctionAnalyses(fam);
          pb.registerLoopAnalyses(lam);
          pb.crossRegisterProxies(lam, fam, cgam, mam);
          llvm::ModulePassManager mpm;
          constexpr const char* kFastClonePasses =
              "function(simplifycfg,sroa,early-cse,instcombine<no-verify-fixpoint>,sccp,gvn,"
              "correlated-propagation,simplifycfg)";
          if (auto err = pb.parsePassPipeline(mpm, kFastClonePasses)) {
            llvm::consumeError(std::move(err));
            pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O1).run(m, mam);
          } else {
            mpm.run(m, mam);
          }
        };
        auto cloned = llvm::CloneModule(*mod_);
        if (auto* cfn = cloned->getFunction(out_fn_->getName())) {
          run_fast_clone_opt(*cloned);
          if (out_fn_->size() <= 512 && scalarize_small_byte_allocas(*cfn)) {
            run_fast_clone_opt(*cloned);
          }

          std::unordered_map<std::string, std::pair<bool, std::vector<VA>>> per_site;
          for (llvm::BasicBlock& cbb : *cfn) {
            for (llvm::Instruction& inst : cbb) {
              auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
              if (!call) continue;
              auto* md = call->getMetadata("karyo.site");
              if (!md || md->getNumOperands() < 1) continue;
              auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0));
              if (!mds) continue;
              std::string bname = mds->getString().str();
              auto sit_it = indirect_sites_.find(bname);
              if (sit_it == indirect_sites_.end()) continue;

              llvm::Value* target_expr = nullptr;
              if (call->getCalledFunction() && call->getCalledFunction()->getName() == "karyo.jump_indirect") {
                target_expr = call->getArgOperand(0);
              } else if (sit_it->second.is_tail_call && !call->getCalledFunction()) {
                llvm::Value* callee = call->getCalledOperand();
                if (llvm::Operator::getOpcode(callee) == llvm::Instruction::IntToPtr) {
                  target_expr = llvm::cast<llvm::Operator>(callee)->getOperand(0);
                }
              }
              if (!target_expr) continue;

              auto& entry = per_site[bname];
              if (entry.second.empty() && !entry.first) entry.first = true;
              if (!entry.first) continue;
              FiniteDomainOptions fd_opts;
              fd_opts.strict_01 = true;
              fd_opts.max_leaves = 14;
              fd_opts.max_targets = 64;
              fd_opts.reject_undef_poison_freeze = true;
              FiniteTargets ft = collect_finite_targets(target_expr, fd_opts);
              bool finite_ok = ft.is_proven();
              std::vector<VA> tgts;
              if (finite_ok) {
                tgts.reserve(ft.values.size());
                for (const llvm::APInt& ap : ft.values) {
                  if (ap.getActiveBits() > 64) {
                    finite_ok = false;
                    tgts.clear();
                    break;
                  }
                  tgts.push_back(static_cast<VA>(ap.getZExtValue()));
                }
              }
              if (finite_ok) {
                for (VA va : tgts) {
                  if (in_va_ranges(va, exec_ranges_) && overlay_.is_mapped(va, 1)) {
                    entry.second.push_back(va);
                  }
                }
              } else {
                entry.first = false;
                entry.second.clear();
              }
            }
          }
          for (auto& [bname, pr] : per_site) {
            if (!pr.first || pr.second.empty()) continue;
            std::sort(pr.second.begin(), pr.second.end());
            pr.second.erase(std::unique(pr.second.begin(), pr.second.end()), pr.second.end());
            IndirectTargetSet its;
            its.block_name = bname;
            its.targets = std::move(pr.second);
            its.complete = true;
            tsets.push_back(std::move(its));
          }
        }
      }

      // Fallback to Z3 only if fast clone analysis resolved nothing and CFG is small
      if (tsets.empty() && mod_->getFunction("karyo.jump_indirect") != nullptr && out_fn_->size() <= 128) {
        tsets = Z3Engine::enumerate_indirect_targets(*raw_lm_, &overlay_, /*max_targets=*/32,
                                                     /*timeout_ms=*/1500);
      }

      if (!expand_target_sets(tsets)) break;
      drain_worklist_only();
    }
  }

  ConcolicReport build_report(std::shared_ptr<ConcolicSession> self_sess) {
    if (!auto_bound_syms_.empty()) {
      auto* nmd = mod_->getOrInsertNamedMetadata("karyo.extern_syms");
      nmd->clearOperands();
      auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
      for (const auto& [sym, va] : auto_bound_syms_) {
        llvm::Metadata* ops[2] = {llvm::MDString::get(*ctx_, sym),
                                  llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
        nmd->addOperand(llvm::MDNode::get(*ctx_, ops));
      }
    }

    auto out_lm = LiftedModule::from_bitcode(raw_lm_->to_bitcode(), arch_, opts_.entry_va);
    opt_resolved_sentinel_sites_.clear();
    opt_unresolved_sites_.clear();
    const bool do_regs_only = (opts_.opt_level == "regs_only");
    const bool do_full_opt = opts_.optimize && opts_.opt_level != "none" && !do_regs_only;
    if (do_full_opt || do_regs_only) {
      llvm::LLVMContext* saved_ctx = ctx_;
      llvm::Module* saved_mod = mod_;
      llvm::Function* saved_fn = out_fn_;
      llvm::BasicBlock* saved_ebb = entry_bb_;
      llvm::AllocaInst* saved_regs = out_regs_;
      std::vector<llvm::WeakVH> saved_arenas = arena_allocas_;

      struct RestoreGuard {
        ExplorerSession* self;
        llvm::LLVMContext* c;
        llvm::Module* m;
        llvm::Function* f;
        llvm::BasicBlock* e;
        llvm::AllocaInst* r;
        std::vector<llvm::WeakVH> a;
        ~RestoreGuard() {
          self->ctx_ = c;
          self->mod_ = m;
          self->out_fn_ = f;
          self->entry_bb_ = e;
          self->out_regs_ = r;
          self->arena_allocas_ = std::move(a);
        }
      } guard{this, saved_ctx, saved_mod, saved_fn, saved_ebb, saved_regs, std::move(saved_arenas)};

      ctx_ = &out_lm->context();
      mod_ = &out_lm->module();
      out_fn_ = mod_->getFunction(fname_);
      entry_bb_ = &out_fn_->getEntryBlock();
      out_regs_ = nullptr;
      arena_allocas_.assign(arenas_.size(), llvm::WeakVH());
      std::unordered_map<std::string, llvm::AllocaInst*> by_name;
      for (auto& I : *entry_bb_) {
        if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I)) {
          by_name[ai->getName().str()] = ai;
        }
      }
      if (auto it = by_name.find("karyo_regs"); it != by_name.end()) {
        out_regs_ = it->second;
      }
      for (size_t i = 0; i < arenas_.size(); ++i) {
        if (arenas_[i].size == 0) continue;
        std::string aname =
            arenas_[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas_[i].name);
        if (auto it = by_name.find(aname); it != by_name.end()) {
          arena_allocas_[i] = it->second;
        }
      }
      if (do_regs_only) {
        // Anchor non-register allocas so only `%karyo_regs` promotes to readable SSA registers.
        auto* keep_ty =
            llvm::FunctionType::get(llvm::Type::getVoidTy(*ctx_), {llvm::PointerType::get(*ctx_, 0)}, false);
        auto keep_fn = mod_->getOrInsertFunction("__karyo_keep_arena", keep_ty);
        std::vector<llvm::WeakVH> anchors;
        for (size_t i = 0; i < arena_allocas_.size(); ++i) {
          if (auto* ai = live_arena_alloca(i)) {
            llvm::IRBuilder<> kb(ai->getNextNode());
            anchors.push_back(kb.CreateCall(keep_fn, {ai}));
          }
        }
        out_lm->run_passes("function(sroa,simplifycfg)");
        for (const llvm::WeakVH& vh : anchors) {
          if (auto* kc = llvm::dyn_cast_or_null<llvm::CallInst>(vh); kc && kc->getParent()) {
            kc->eraseFromParent();
          }
        }
        if (auto* kf = mod_->getFunction("__karyo_keep_arena"); kf && kf->use_empty()) {
          kf->eraseFromParent();
        }
      } else {
        run_three_round_optimization(*out_lm);
      }
    }

    ConcolicReport out;
    out.module = std::move(out_lm);
    out.nodes_emitted = rep_.nodes_emitted;
    out.unique_nodes = static_cast<uint32_t>(node_bb_.size());
    out.unique_vstates = static_cast<uint32_t>(seen_vpcs_.size());
    out.external_calls = rep_.external_calls;
    out.vm_exits = rep_.vm_exits;
    out.merge_widens = rep_.merge_widens;
    out.fastfails = rep_.fastfails;
    out.split_cap_hits = rep_.split_cap_hits;
    out.revisit_cap_hits = rep_.revisit_cap_hits;
    out.max_nodes_hits = rep_.max_nodes_hits;
    out.vip_symbolized = rep_.vip_symbolized;
    out.first_vip_lost_va = rep_.first_vip_lost_va;
    out.first_rsp_lost_va = rep_.first_rsp_lost_va;
    out.resolved_indirect = rep_.resolved_indirect;
    out.unresolved_sites = rep_.unresolved_sites;
    out.unresolved_sites.insert(out.unresolved_sites.end(), max_nodes_unresolved_.begin(), max_nodes_unresolved_.end());
    out.unresolved_sites.insert(out.unresolved_sites.end(), opt_unresolved_sites_.begin(), opt_unresolved_sites_.end());
    for (const auto& [bname, site] : indirect_sites_) {
      if (!site.is_tail_call && opt_resolved_sentinel_sites_.contains(bname)) {
        ++out.vm_exits;
        continue;
      }
      out.unresolved_sites.push_back(ConcolicUnresolvedSite{site.from_nk.addr, site.from_nk.vpc,
                                                            site.is_tail_call ? "call_indirect" : "jump_indirect"});
      std::string ssa_nm;
      std::string expr_prev;
      if (site.target_expr) {
        {
          llvm::raw_string_ostream rso(ssa_nm);
          site.target_expr->printAsOperand(rso, /*PrintType=*/false);
          rso.flush();
        }
        {
          llvm::raw_string_ostream rso(expr_prev);
          site.target_expr->print(rso);
          rso.flush();
          while (!expr_prev.empty() && expr_prev.front() == ' ')
            expr_prev.erase(expr_prev.begin());
          if (expr_prev.size() > 160) expr_prev.resize(160);
        }
      }
      out.jump_indirect_sites.push_back(JumpIndirectSiteInfo{site.site_id, bname, site.from_nk.addr, site.from_nk.vpc,
                                                             site.from_nk.rsp, site.from_nk.state_hash,
                                                             site.is_call_xfer, site.is_tail_call, std::move(ssa_nm),
                                                             site.target_kind, site.two_vals, std::move(expr_prev)});
    }
    // Release Python callback closures held in `opts_` so ConcolicSession never creates a
    // reference cycle with caller-owned ConcolicResult/Project objects (`resume()` supplies fresh callbacks).
    opts_.node_key.custom_key_fn = {};
    opts_.call_boundary.custom_call_fn = {};
    opts_.call_boundary.custom_call_effect_fn = {};
    std::sort(out.jump_indirect_sites.begin(), out.jump_indirect_sites.end(),
              [](const JumpIndirectSiteInfo& a, const JumpIndirectSiteInfo& b) { return a.site_id < b.site_id; });
    out.ret_sites = rep_.ret_sites;

    std::map<NodeKey, uint32_t> nk_to_idx;
    out.places.reserve(node_bb_.size());
    for (const auto& [nk, _] : node_bb_) {
      uint32_t idx = static_cast<uint32_t>(out.places.size());
      nk_to_idx[nk] = idx;
      uint32_t rev = 0;
      if (auto rit = node_revisits_.find(nk); rit != node_revisits_.end()) rev = rit->second;
      out.places.push_back(ConcolicNodeInfo{nk.addr, nk.vpc, nk.rsp, nk.state_hash, nk.split_id, rev});
    }
    for (const auto& [src_nk, dst_set] : outgoing_edges_) {
      auto sit = nk_to_idx.find(src_nk);
      if (sit == nk_to_idx.end()) continue;
      for (const auto& dst_nk : dst_set) {
        auto dit = nk_to_idx.find(dst_nk);
        if (dit != nk_to_idx.end()) {
          out.edges.emplace_back(sit->second, dit->second);
        }
      }
    }
    out.session = std::move(self_sess);
    return out;
  }

  void init_registers() {
    auto add_reg = [&](const std::string& nm, uint32_t align = 8) {
      auto vn = sleigh_->register_varnode(nm);
      if (!vn) return;
      reg_buf_size_ = (reg_buf_size_ + align - 1) & ~(align - 1);
      uint32_t coff = reg_buf_size_;
      reg_buf_size_ += vn->size;
      compact_regs_.push_back(CompactReg{nm, vn->offset, vn->size, coff});
      reg_by_name_[to_upper_ascii(nm)] = {coff, vn->size};
    };

    if (arch_ == Arch::X86_64) {
      for (const char* r : state_gpr_order(Arch::X86_64)) {
        add_reg(r, 8);
        if (auto it = reg_by_name_.find(r); it != reg_by_name_.end()) {
          gpr64_compact_offs_.insert(it->second.first);
        }
      }
      for (const char* r : {ip_reg_name(Arch::X86_64), "GS_OFFSET", "FS_OFFSET", "rflags"}) {
        add_reg(r, 8);
      }
      for (uint32_t xi = 0; xi < X86SimdLayout::kMaxZmmRegs; ++xi) {
        std::string zmm_nm = "ZMM" + std::to_string(xi);
        std::string ymm_nm = "YMM" + std::to_string(xi);
        std::string xmm_nm = "XMM" + std::to_string(xi);
        if (sleigh_->register_varnode(zmm_nm)) {
          add_reg(zmm_nm.c_str(), X86SimdLayout::kZmmWidthBytes);
          if (auto it = reg_by_name_.find(zmm_nm); it != reg_by_name_.end()) {
            reg_by_name_[ymm_nm] = {it->second.first, X86SimdLayout::kYmmWidthBytes};
            reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
          }
        } else if (xi < X86SimdLayout::kMaxYmmRegs && sleigh_->register_varnode(ymm_nm)) {
          add_reg(ymm_nm.c_str(), X86SimdLayout::kYmmWidthBytes);
          if (auto it = reg_by_name_.find(ymm_nm); it != reg_by_name_.end()) {
            reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
          }
        } else if (xi < X86SimdLayout::kMaxYmmRegs) {
          add_reg(xmm_nm.c_str(), X86SimdLayout::kXmmWidthBytes);
        }
      }
      // Common sub-register aliases for `read_reg` / `initial_regs`
      auto alias_low = [&](const char* sub, const char* full, uint32_t sz, uint32_t delta = 0) {
        auto it = reg_by_name_.find(full);
        if (it != reg_by_name_.end()) reg_by_name_[sub] = {it->second.first + delta, sz};
      };
      alias_low("EAX", "RAX", 4);
      alias_low("AX", "RAX", 2);
      alias_low("AL", "RAX", 1);
      alias_low("AH", "RAX", 1, 1);
      alias_low("EBX", "RBX", 4);
      alias_low("ECX", "RCX", 4);
      alias_low("EDX", "RDX", 4);
      alias_low("ESI", "RSI", 4);
      alias_low("EDI", "RDI", 4);
      alias_low("EBP", "RBP", 4);
      alias_low("ESP", "RSP", 4);
      alias_low("R8D", "R8", 4);
      alias_low("R9D", "R9", 4);
      alias_low("R10D", "R10", 4);
      alias_low("R11D", "R11", 4);
      alias_low("R12D", "R12", 4);
      alias_low("R13D", "R13", 4);
      alias_low("R14D", "R14", 4);
      alias_low("R15D", "R15", 4);
    } else {
      for (const char* r : state_gpr_order(Arch::X86)) {
        add_reg(r, 4);
      }
      for (const char* r : {ip_reg_name(Arch::X86), "FS_OFFSET", "GS_OFFSET", "eflags"}) {
        add_reg(r, 4);
      }
      for (uint32_t xi = 0; xi < X86SimdLayout::kMaxX86VecRegs; ++xi) {
        std::string zmm_nm = "ZMM" + std::to_string(xi);
        std::string ymm_nm = "YMM" + std::to_string(xi);
        std::string xmm_nm = "XMM" + std::to_string(xi);
        if (sleigh_->register_varnode(zmm_nm)) {
          add_reg(zmm_nm.c_str(), X86SimdLayout::kZmmWidthBytes);
          if (auto it = reg_by_name_.find(zmm_nm); it != reg_by_name_.end()) {
            reg_by_name_[ymm_nm] = {it->second.first, X86SimdLayout::kYmmWidthBytes};
            reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
          }
        } else if (sleigh_->register_varnode(ymm_nm)) {
          add_reg(ymm_nm.c_str(), X86SimdLayout::kYmmWidthBytes);
          if (auto it = reg_by_name_.find(ymm_nm); it != reg_by_name_.end()) {
            reg_by_name_[xmm_nm] = {it->second.first, X86SimdLayout::kXmmWidthBytes};
          }
        } else {
          add_reg(xmm_nm.c_str(), X86SimdLayout::kXmmWidthBytes);
        }
      }
    }
    for (uint32_t si = 0; si < X86SimdLayout::kX87RegCount; ++si) {
      std::string st_nm = "ST" + std::to_string(si);
      if (sleigh_->register_varnode(st_nm)) {
        add_reg(st_nm.c_str(), X86SimdLayout::kX87WidthBytes);
      }
    }

    for (const char* fl : kX86AllFlagNames) {
      add_reg(fl, 1);
      if (is_x86_core_status_flag(fl)) {
        if (auto vn = sleigh_->register_varnode(fl)) {
          flag_sleigh_offsets_.insert(vn->offset);
        }
      }
    }

    // Reserve extra space for any rare on-demand SLEIGH register varnodes (e.g. x87/AVX-512/CR/DR)
    dynamic_reg_cursor_ = (reg_buf_size_ + 15) & ~15u;
    reg_buf_size_ = dynamic_reg_cursor_ + 2048;

    sp_reg_name_ = sp_reg_name(arch_);
    ret_reg_name_ = ret_reg_name(arch_);
  }

  void init_iat_and_bounds() {
    populate_iat_bindings(image_, synth_imports_, iat_imports_);

    image_lo_ = image_.image_base();
    image_hi_ = image_lo_;
    for (const auto& sec : image_.sections()) {
      uint64_t end = sec.va + std::max<uint64_t>(sec.virtual_size, sec.raw_size);
      end = (end + 0xFFFULL) & ~0xFFFULL;
      if (end > image_hi_) image_hi_ = end;
      if (has_perm(sec.perm, MemPerm::Exec)) {
        exec_ranges_.emplace_back(sec.va, end);
      }
    }
  }

  uint32_t resolve_reg_compact_off(uint64_t sleigh_off, uint32_t size) {
    for (const auto& cr : compact_regs_) {
      if (sleigh_off >= cr.sleigh_off && (sleigh_off + size) <= (cr.sleigh_off + cr.size)) {
        return cr.compact_off + static_cast<uint32_t>(sleigh_off - cr.sleigh_off);
      }
    }
    for (const auto& dr : dyn_regs_) {
      if (sleigh_off >= dr.sleigh_off && (sleigh_off + size) <= (dr.sleigh_off + dr.size)) {
        return dr.compact_off + static_cast<uint32_t>(sleigh_off - dr.sleigh_off);
      }
      if (sleigh_off < (dr.sleigh_off + dr.size) && dr.sleigh_off < (sleigh_off + size)) {
        throw std::runtime_error("ConcolicExplorer partially overlapping dynamic register access (sleigh_off=" +
                                 std::to_string(sleigh_off) + ", size=" + std::to_string(size) + ")");
      }
    }
    uint32_t off = dynamic_reg_cursor_;
    if (size > reg_buf_size_ || off > reg_buf_size_ - size) {
      throw std::runtime_error("ConcolicExplorer register buffer exhausted (sleigh_off=" + std::to_string(sleigh_off) +
                               ", size=" + std::to_string(size) + ")");
    }
    dynamic_reg_cursor_ += size;
    dyn_regs_.push_back(CompactReg{"", sleigh_off, size, off});
    return off;
  }

  ConcolicState build_initial_state(llvm::IRBuilder<>& eb) {
    ConcolicState st;
    st.regs.assign(reg_buf_size_, 0);
    st.reg_known = KnownSet(reg_buf_size_);
    st.reg_known.mark(0, reg_buf_size_, true);
    st.reg_stack_taint = KnownSet(reg_buf_size_);

    auto* i8_ty = eb.getInt8Ty();
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);

    auto set_concrete_reg = [&](const std::string& nm, uint64_t v) {
      auto it = reg_by_name_.find(to_upper_ascii(nm));
      if (it == reg_by_name_.end()) return;
      auto [off, sz] = it->second;
      if (sz > 8) return;
      llvm::APInt ap(sz * 8, v);
      store_le_apint(st.regs.data() + off, ap, sz);
      st.reg_known.mark(off, sz, true);
      bool is_stk = opts_.fresh_stack && sz == ptr_bytes_ && v >= opts_.stack_base && v < stack_arena_end_;
      st.reg_stack_taint.mark(off, sz, is_stk);
      auto* rty = llvm::Type::getIntNTy(*ctx_, sz * 8);
      eb.CreateStore(llvm::ConstantInt::get(rty, ap), eb.CreateInBoundsGEP(i8_ty, out_regs_, eb.getInt64(off)));
    };

    if (opts_.fresh_stack) {
      set_concrete_reg(sp_reg_name_, opts_.stack_top);
      // Push sentinel return address at `[stack_top]`
      for (uint32_t b = 0; b < ptr_bytes_; ++b) {
        uint8_t byte_v = static_cast<uint8_t>((opts_.sentinel_va >> (b * 8)) & 0xFF);
        st.mem_ov.set(opts_.stack_top + b, byte_v);
      }
      if (stack_alloca_idx_ >= 0 &&
          opts_.stack_top + ptr_bytes_ <= arenas_[stack_alloca_idx_].base_va + arenas_[stack_alloca_idx_].size) {
        uint64_t rel = opts_.stack_top - arenas_[stack_alloca_idx_].base_va;
        eb.CreateStore(llvm::ConstantInt::get(iptr_ty, opts_.sentinel_va),
                       eb.CreateInBoundsGEP(i8_ty, arena_allocas_[stack_alloca_idx_], eb.getInt64(rel)));
      }
    }

    if (opts_.teb_base != 0) {
      set_concrete_reg(arch_ == Arch::X86_64 ? "GS_OFFSET" : "FS_OFFSET", opts_.teb_base);
    }

    for (const auto& [rname, rval] : opts_.initial_regs) {
      set_concrete_reg(rname, rval);
    }

    // Mark symbolic input registers & bind LLVM function arguments
    std::vector<std::string> sym_regs = opts_.symbolic_regs;
    if (sym_regs.empty()) {
      if (arch_ == Arch::X86_64) {
        static const char* kDef64[4] = {"RCX", "RDX", "R8", "R9"};
        for (uint32_t i = 0; i < std::min<uint32_t>(opts_.num_args, 4); ++i) {
          sym_regs.emplace_back(kDef64[i]);
        }
      } else {
        static const char* kDef32[2] = {"ECX", "EDX"};
        for (uint32_t i = 0; i < std::min<uint32_t>(opts_.num_args, 2); ++i) {
          sym_regs.emplace_back(kDef32[i]);
        }
      }
    }

    std::unordered_set<std::string> explicit_init_or_arg;
    for (const auto& [rname, _] : opts_.initial_regs) {
      explicit_init_or_arg.insert(to_upper_ascii(rname));
    }
    explicit_init_or_arg.insert(sp_reg_name_);
    explicit_init_or_arg.insert("GS_OFFSET");
    explicit_init_or_arg.insert("FS_OFFSET");

    auto bind_arg_reg = [&](const char* rname, unsigned arg_idx) {
      auto it = reg_by_name_.find(rname);
      if (it == reg_by_name_.end() || arg_idx >= out_fn_->arg_size()) return;
      explicit_init_or_arg.insert(rname);
      auto [off, sz] = it->second;
      st.reg_known.mark(off, sz, false);
      llvm::Value* arg_v = out_fn_->getArg(arg_idx);
      if (sz > ptr_bytes_) {
        arg_v = eb.CreateZExt(arg_v, llvm::Type::getIntNTy(*ctx_, sz * 8));
      }
      eb.CreateStore(arg_v, eb.CreateInBoundsGEP(i8_ty, out_regs_, eb.getInt64(off)));
    };

    auto seed_entry_sym_reg = [&](const std::string& up, uint32_t reg_id) {
      auto it = reg_by_name_.find(up);
      if (it == reg_by_name_.end()) return;
      auto [off, sz] = it->second;
      st.reg_known.mark(off, sz, false);
      auto* rty = llvm::Type::getIntNTy(*ctx_, sz * 8);
      auto* fn_ty = llvm::FunctionType::get(iptr_ty, {eb.getInt32Ty()}, false);
      auto fn_cal = mod_->getOrInsertFunction("karyo.intrinsic.entry_reg", fn_ty);
      if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
        fdecl->setDoesNotAccessMemory();
        fdecl->setDoesNotThrow();
        fdecl->setWillReturn();
      }
      llvm::Value* ev = eb.CreateCall(fn_cal, {eb.getInt32(reg_id)});
      if (sz > ptr_bytes_) {
        ev = eb.CreateZExt(ev, rty);
      } else if (sz < ptr_bytes_) {
        ev = eb.CreateTrunc(ev, rty);
      }
      eb.CreateStore(ev, eb.CreateInBoundsGEP(i8_ty, out_regs_, eb.getInt64(off)));
    };

    uint32_t sym_id_seq = 100;
    for (const auto& sr : sym_regs) {
      std::string up = to_upper_ascii(sr);
      if (arch_ == Arch::X86_64) {
        if (up == "RCX" || up == "XMM0") {
          bind_arg_reg(up.c_str(), 0);
          continue;
        }
        if (up == "RDX" || up == "XMM1") {
          bind_arg_reg(up.c_str(), 1);
          continue;
        }
        if (up == "R8" || up == "XMM2") {
          bind_arg_reg(up.c_str(), 2);
          continue;
        }
        if (up == "R9" || up == "XMM3") {
          bind_arg_reg(up.c_str(), 3);
          continue;
        }
      } else {
        if (up == "ECX") {
          bind_arg_reg("ECX", 0);
          continue;
        }
        if (up == "EDX") {
          bind_arg_reg("EDX", 1);
          continue;
        }
      }
      explicit_init_or_arg.insert(up);
      seed_entry_sym_reg(up, ++sym_id_seq);
    }

    if (opts_.symbolic_non_arg_regs) {
      uint32_t gpr_idx = 0;
      for (const char* r : state_gpr_order(arch_)) {
        if (std::string_view(r) == sp_reg_name_) continue;
        ++gpr_idx;
        if (!explicit_init_or_arg.contains(r)) {
          seed_entry_sym_reg(r, gpr_idx);
        }
      }
      for (const char* fl : kX86CoreStatusFlags) {
        if (!explicit_init_or_arg.contains(fl)) {
          seed_entry_sym_reg(fl, ++sym_id_seq);
        }
      }
    }

    if (opts_.fresh_stack && opts_.symbolic_caller_stack_args) {
      VA caller_lo = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
      VA caller_hi = opts_.stack_top + (arch_ == Arch::X86_64 ? 0xA8ULL : 0x44ULL);
      for (VA a = caller_lo; a < caller_hi; ++a) {
        st.mem_ov.set(a, SymMemOverlay::kCleanSym);
      }
    }

    return st;
  }

  std::optional<uint64_t> read_reg_u64(const ConcolicState& st, const std::string& nm) const {
    auto it = reg_by_name_.find(to_upper_ascii(nm));
    if (it == reg_by_name_.end()) return std::nullopt;
    auto [off, sz] = it->second;
    if (sz > 8 || !st.reg_known.known(off, sz)) return std::nullopt;
    return load_le_apint(st.regs.data() + off, sz).getZExtValue();
  }

  bool is_writable_unknown(const ConcolicState& st) const {
    return opts_.writable_image_unknown || (opts_.symbolic_store_invalidates_writable && st.writable_image_invalidated);
  }

  void invalidate_writable_image(ConcolicState& st) const {
    st.writable_image_invalidated = true;
    st.mem_ov.invalidate_if([&](VA va) {
      if (opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL) {
        return false;
      }
      if (find_arena_index(va, 1) >= 0) return false;
      MemoryMutability mut = MemoryMutability::Mutable;
      if (overlay_.read_byte(va, &mut) && mut == MemoryMutability::Constant) return false;
      return true;
    });
    for (auto it = st.mem_twoval.begin(); it != st.mem_twoval.end();) {
      VA va = it->first;
      bool is_stack = opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL;
      if (!is_stack && find_arena_index(va, 1) < 0) {
        it = st.mem_twoval.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = st.mem_iat_slot.begin(); it != st.mem_iat_slot.end();) {
      VA va = it->first;
      bool is_stack = opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL;
      if (!is_stack && find_arena_index(va, 1) < 0) {
        it = st.mem_iat_slot.erase(it);
      } else {
        ++it;
      }
    }
  }

  bool is_local_stack_va(VA va) const { return opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_; }

  bool may_alias_local_stack(llvm::Value* addr_ir, const ConcolicState& st) const {
    if (!opts_.fresh_stack || !addr_ir) return false;
    llvm::SmallVector<llvm::Value*, 32> wl;
    llvm::DenseSet<llvm::Value*> vis;
    wl.push_back(addr_ir);
    vis.insert(addr_ir);
    size_t visited_nodes = 0;
    while (!wl.empty()) {
      llvm::Value* v = wl.pop_back_val();
      if (++visited_nodes > 256) return st.stack_addr_escaped;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        if (ci->getBitWidth() <= 64 && is_local_stack_va(ci->getZExtValue())) return true;
        continue;
      }
      if (llvm::isa<llvm::AllocaInst>(v)) {
        if (v != out_regs_) return true;
        continue;
      }
      if (llvm::isa<llvm::Argument>(v) || llvm::isa<llvm::Constant>(v)) continue;
      if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(v)) {
        llvm::Value* ptr = ld->getPointerOperand();
        uint64_t reg_off = 0;
        bool is_reg_load = false;
        if (ptr == out_regs_) {
          is_reg_load = true;
          reg_off = 0;
        } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr)) {
          if (gep->getPointerOperand() == out_regs_ && gep->getNumIndices() == 1) {
            if (auto* idx_ci = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1))) {
              is_reg_load = true;
              reg_off = idx_ci->getZExtValue();
            }
          }
        }
        if (is_reg_load) {
          uint64_t load_sz = mod_->getDataLayout().getTypeStoreSize(ld->getType());
          if (st.reg_stack_taint.any(reg_off, load_sz)) return true;
          continue;
        }
        if (st.stack_addr_escaped) return true;
        continue;
      }
      if (llvm::isa<llvm::CallBase>(v)) {
        if (st.stack_addr_escaped) return true;
        continue;
      }
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        for (llvm::Value* op : inst->operands()) {
          if (vis.insert(op).second) wl.push_back(op);
        }
        continue;
      }
      if (st.stack_addr_escaped) return true;
    }
    return false;
  }

  void invalidate_non_arena_mem_ov(ConcolicState& st, bool invalidate_stack = false) const {
    st.mem_ov.invalidate_if([&](VA va) {
      if (opts_.fresh_stack && va >= opts_.stack_base && va < stack_arena_end_ + 0x200ULL) {
        if (invalidate_stack && va < opts_.stack_top) return true;
        return false;
      }
      if (find_arena_index(va, 1) >= 0) return false;
      MemoryMutability mut = MemoryMutability::Mutable;
      if (overlay_.read_byte(va, &mut) && mut == MemoryMutability::Constant) return false;
      return true;
    });
  }

  bool read_concrete_mem(VA va, uint32_t size, const ConcolicState& st, llvm::APInt& out) const {
    if (size == 0 || size > 16) return false;
    llvm::APInt acc(size * 8, 0);
    for (uint32_t i = 0; i < size; ++i) {
      VA bva = va + i;
      int16_t ov = st.mem_ov.get(bva);
      uint8_t b = 0;
      if (ov != SymMemOverlay::kAbsent) {
        if (ov < 0) return false;
        b = static_cast<uint8_t>(ov);
      } else {
        if (opts_.teb_base != 0 && bva >= opts_.teb_base && bva < opts_.teb_base + 0x2000 &&
            !overlay_.is_mapped(bva, 1)) {
          return false;
        }
        MemoryMutability mut = MemoryMutability::Mutable;
        auto mb = overlay_.read_byte(bva, &mut);
        if (!mb || mut == MemoryMutability::Volatile) return false;
        if (mut == MemoryMutability::Mutable &&
            (opts_.writable_image_unknown || (opts_.symbolic_store_invalidates_writable &&
                                              st.writable_image_invalidated && find_arena_index(bva, 1) < 0))) {
          return false;
        }
        b = *mb;
      }
      acc |= (llvm::APInt(size * 8, b) << (i * 8));
    }
    out = std::move(acc);
    return true;
  }

  void read_partial_concrete_mem(VA va, uint32_t size, const ConcolicState& st, uint16_t& out_mask,
                                 std::array<uint8_t, 16>& out_bytes) const {
    out_mask = 0;
    if (size == 0 || size > 16) return;
    for (uint32_t i = 0; i < size; ++i) {
      VA bva = va + i;
      int16_t ov = st.mem_ov.get(bva);
      if (ov != SymMemOverlay::kAbsent) {
        if (ov >= 0) {
          out_mask |= static_cast<uint16_t>(1u << i);
          out_bytes[i] = static_cast<uint8_t>(ov);
        }
      } else {
        if (opts_.teb_base != 0 && bva >= opts_.teb_base && bva < opts_.teb_base + 0x2000 &&
            !overlay_.is_mapped(bva, 1)) {
          continue;
        }
        MemoryMutability mut = MemoryMutability::Mutable;
        auto mb = overlay_.read_byte(bva, &mut);
        if (!mb || mut == MemoryMutability::Volatile) continue;
        if (mut == MemoryMutability::Mutable &&
            (opts_.writable_image_unknown || (opts_.symbolic_store_invalidates_writable &&
                                              st.writable_image_invalidated && find_arena_index(bva, 1) < 0))) {
          continue;
        }
        out_mask |= static_cast<uint16_t>(1u << i);
        out_bytes[i] = *mb;
      }
    }
  }

  VA eval_vpc(const ConcolicState& st) const {
    if (!opts_.node_key.vpc_expr) return 0;
    StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                       opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                       opts_.symbolic_store_invalidates_writable);
    return view.eval(*opts_.node_key.vpc_expr).value_or(0);
  }

  uint64_t track_rsp_for(VA next_addr, const ConcolicState& st) const {
    bool track = opts_.node_key.track_rsp_always || in_va_ranges(next_addr, opts_.node_key.track_rsp_in_ranges);
    if (!track) return 0;
    return read_reg_u64(st, sp_reg_name_).value_or(0);
  }

  bool agrees_on_code_ptr_regs(const ConcolicState& prev, const ConcolicState& st) const {
    for (const auto& cr : compact_regs_) {
      if (cr.size != ptr_bytes_ || flag_sleigh_offsets_.contains(cr.sleigh_off)) continue;
      if (cr.compact_off + ptr_bytes_ > prev.reg_known.size() || cr.compact_off + ptr_bytes_ > st.reg_known.size()) {
        continue;
      }
      bool pk = prev.reg_known.known(cr.compact_off, ptr_bytes_);
      bool sk = st.reg_known.known(cr.compact_off, ptr_bytes_);
      if (!pk && !sk) continue;
      VA pv = pk ? load_le_apint(prev.regs.data() + cr.compact_off, ptr_bytes_).getZExtValue() : 0;
      VA sv = sk ? load_le_apint(st.regs.data() + cr.compact_off, ptr_bytes_).getZExtValue() : 0;
      bool p_code = pk && in_va_ranges(pv, exec_ranges_) && overlay_.is_mapped(pv, 1);
      bool s_code = sk && in_va_ranges(sv, exec_ranges_) && overlay_.is_mapped(sv, 1);
      if ((p_code || s_code) && (pk != sk || pv != sv)) return false;
    }
    return true;
  }

  bool agrees_on_full_concrete_state(const ConcolicState& prev, const ConcolicState& st) const {
    for (const auto& cr : compact_regs_) {
      if (flag_sleigh_offsets_.contains(cr.sleigh_off)) continue;
      if (cr.compact_off + cr.size > prev.reg_known.size() || cr.compact_off + cr.size > st.reg_known.size()) continue;
      for (uint32_t i = 0; i < cr.size; ++i) {
        uint32_t off = cr.compact_off + i;
        bool pk = prev.reg_known.known(off, 1);
        bool sk = st.reg_known.known(off, 1);
        if (pk != sk || (pk && prev.regs[off] != st.regs[off])) return false;
      }
    }
    if (!prev.mem_ov.concrete_bytes_equal(st.mem_ov)) return false;
    return true;
  }

  static bool states_equal(const ConcolicState& a, const ConcolicState& b) {
    if (a.mem_ov != b.mem_ov || a.writable_image_invalidated != b.writable_image_invalidated ||
        a.stack_addr_escaped != b.stack_addr_escaped || a.reg_stack_taint != b.reg_stack_taint ||
        a.reg_twoval != b.reg_twoval || a.mem_twoval != b.mem_twoval || a.reg_iat_slot != b.reg_iat_slot ||
        a.mem_iat_slot != b.mem_iat_slot || a.branch_tag != b.branch_tag) {
      return false;
    }
    if (a.reg_known.size() != b.reg_known.size()) return false;
    for (size_t i = 0; i < a.reg_known.size(); ++i) {
      bool ak = a.reg_known.known(i, 1);
      bool bk = b.reg_known.known(i, 1);
      if (ak != bk || (ak && a.regs[i] != b.regs[i])) return false;
    }
    return true;
  }

  NodeKey make_node_key(const ConcolicState& st, VA next_addr, VA cur_vpc, uint64_t rsp_key,
                        uint32_t split_id = 0) const {
    NodeKey nk;
    nk.addr = next_addr;
    nk.vpc = cur_vpc;
    nk.rsp = rsp_key;
    nk.split_id = split_id;

    StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                       opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                       opts_.symbolic_store_invalidates_writable);
    uint64_t h = kFnv1aOffset;

    bool in_disp =
        (opts_.node_key.vpc_expr && cur_vpc == 0) || in_va_ranges(next_addr, opts_.node_key.dispatcher_ranges);

    auto rsp_opt = read_reg_u64(st, sp_reg_name_);
    if (in_disp && rsp_opt && opts_.node_key.dispatcher_stack_window > 0 && *rsp_opt >= opts_.stack_base &&
        *rsp_opt <= stack_arena_end_) {
      uint64_t rsp = *rsp_opt;
      uint64_t hi = std::min<uint64_t>(rsp + opts_.node_key.dispatcher_stack_window, opts_.stack_top);
      uint64_t aligned = (rsp + (ptr_bytes_ - 1)) & ~static_cast<uint64_t>(ptr_bytes_ - 1);
      for (uint64_t a = aligned; a <= hi; a += ptr_bytes_) {
        if (auto v = view.read_mem(a, ptr_bytes_)) {
          bool keep = opts_.node_key.dispatcher_stack_value_ranges.empty()
                          ? (*v >= image_lo_ && *v < image_hi_)
                          : in_va_ranges(*v, opts_.node_key.dispatcher_stack_value_ranges);
          if (keep) {
            nk.disp_stack_vals.emplace_back(a, *v);
            h ^= a;
            h *= kFnv1aPrime;
            h ^= *v;
            h *= kFnv1aPrime;
          }
        }
      }
    } else {
      if (opts_.node_key.hash_tos_in_vm_ranges && rsp_opt) {
        if (auto tos = view.read_mem(*rsp_opt, ptr_bytes_)) {
          bool is_exec_code =
              (in_va_ranges(*tos, exec_ranges_) && overlay_.is_mapped(*tos, 1)) ||
              (!opts_.call_boundary.vm_ranges.empty() && in_va_ranges(*tos, opts_.call_boundary.vm_ranges));
          if (is_exec_code) {
            nk.has_tos = true;
            nk.tos = *tos;
            h ^= *tos;
            h *= kFnv1aPrime;
          }
        }
      }
      for (uint32_t idx = 0; idx < opts_.node_key.key_exprs.size(); ++idx) {
        const auto& ke = opts_.node_key.key_exprs[idx];
        if (!ke) continue;
        if (auto kv = view.eval(*ke)) {
          nk.key_expr_vals.emplace_back(idx, *kv);
          h ^= *kv;
          h *= kFnv1aPrime;
        }
      }
    }

    if (st.branch_tag != 0) {
      nk.branch_tag = st.branch_tag;
      h ^= static_cast<uint64_t>(st.branch_tag) * 0x9e3779b97f4a7c15ULL;
      h *= kFnv1aPrime;
    }

    if (!opts_.node_key.hash_regs_in_ranges.empty()) {
      for (const auto& cr : compact_regs_) {
        if (cr.size != ptr_bytes_ || cr.name == sp_reg_name_) continue;
        if (cr.compact_off + ptr_bytes_ > st.reg_known.size()) continue;
        if (!st.reg_known.known(cr.compact_off, ptr_bytes_)) continue;
        VA rv = load_le_apint(st.regs.data() + cr.compact_off, ptr_bytes_).getZExtValue();
        if (in_va_ranges(rv, opts_.node_key.hash_regs_in_ranges)) {
          nk.reg_range_vals.emplace_back(cr.compact_off, rv);
          h ^= (static_cast<uint64_t>(cr.compact_off) << 48) ^ rv;
          h *= kFnv1aPrime;
        }
      }
    }

    if (opts_.node_key.custom_key_fn) {
      h = opts_.node_key.custom_key_fn(view, next_addr, h);
      nk.has_custom_key = true;
      nk.custom_key = h;
    }
    nk.state_hash = h;
    return nk;
  }

  llvm::BasicBlock* create_node_bb(const NodeKey& nk) {
    std::ostringstream ss;
    ss << "bb_" << std::hex << nk.addr << "_" << nk.vpc << "_" << (nk.rsp & 0xFFFF) << "_" << (nk.state_hash & 0xFFFF);
    return llvm::BasicBlock::Create(*ctx_, ss.str(), out_fn_);
  }

  const CachedBlock& get_or_lift_block(VA start_va) {
    auto it = block_cache_->find(start_va);
    if (it != block_cache_->end()) return *it->second;

    auto cb_ptr = std::make_shared<CachedBlock>();
    CachedBlock& cb = *cb_ptr;
    cb.start_va = start_va;
    VA cur = start_va;
    constexpr size_t kMaxBlockInsns = 256;

    for (size_t i = 0; i < kMaxBlockInsns; ++i) {
      // Stop on 4-zero-byte padding (`00 00 00 00` -> `add [rax], al` runway)
      if (auto u32 = overlay_.read_uint(cur, 4); u32 && *u32 == 0) {
        break;
      }
      auto di = disasm_.decode_one(overlay_, cur);
      if (!di || di->length == 0) break;

      CachedInsn ci;
      ci.dis = *di;
      if (di->mnemonic == "int3" || di->mnemonic == "ud2" || di->mnemonic == "hlt") {
        ci.special = SpecialInsnKind::Trap;
        cb.insns.push_back(std::move(ci));
        break;
      }
      if (di->mnemonic == "int" && di->operands.size() == 1 && di->operands[0].type == "imm" &&
          di->operands[0].imm == 0x29) {
        ci.special = SpecialInsnKind::FastFail;
        cb.insns.push_back(std::move(ci));
        break;
      }
      if (di->mnemonic == "cpuid") {
        ci.special = SpecialInsnKind::Cpuid;
      } else if (di->mnemonic == "rdtsc") {
        ci.special = SpecialInsnKind::Rdtsc;
      } else if (di->mnemonic == "rdtscp") {
        ci.special = SpecialInsnKind::Rdtscp;
      } else if (di->mnemonic == "endbr64" || di->mnemonic == "endbr32" || di->mnemonic == "incsspq" ||
                 di->mnemonic == "incsspd" || di->mnemonic == "rdsspq" || di->mnemonic == "rdsspd") {
        ci.pcode.va = cur;
        ci.pcode.length = di->length;
      } else {
        if (di->mnemonic.size() >= 4 && di->mnemonic.rfind("set", 0) == 0 && di->operands.size() == 1 &&
            di->mnemonic != "setssbsy") {
          ci.is_setcc = true;
        }
        try {
          ci.pcode = sleigh_->lift_insn(overlay_, cur);
        } catch (const std::exception&) {
          if (di->is_branch || di->is_call || di->is_ret) {
            ci.special = SpecialInsnKind::Trap;
            cb.insns.push_back(std::move(ci));
            break;
          }
          ci.special = SpecialInsnKind::SysInsn;
          ci.pcode.va = cur;
          ci.pcode.length = di->length;
        }
      }

      bool term = di->is_branch || di->is_call || di->is_ret;
      cur += di->length;
      cb.insns.push_back(std::move(ci));
      if (term) break;
    }

    // Intra-block dead-flag & dead-unique elimination (conservatively keeps all flags live at exit
    // unless block ends in `ret`)
    if (!cb.insns.empty()) {
      eliminate_dead_block_temps(cb);
      for (const auto& ci : cb.insns) {
        for (const auto& op : ci.pcode.ops) {
          auto opc = static_cast<ghidra::OpCode>(op.opcode);
          if (opc == ghidra::CPUI_BRANCHIND || opc == ghidra::CPUI_RETURN) {
            cb.has_indirect_transfer = true;
            break;
          }
        }
        if (cb.has_indirect_transfer) break;
      }
      cb.valid = true;
    }

    return *block_cache_->emplace(start_va, std::move(cb_ptr)).first->second;
  }

  void eliminate_dead_block_temps(CachedBlock& cb) {
    struct FlatRef {
      size_t insn_i;
      size_t op_i;
      PCodeOp* op;
    };
    std::vector<FlatRef> flat;
    for (size_t i = 0; i < cb.insns.size(); ++i) {
      if (cb.insns[i].special != SpecialInsnKind::None) continue;
      for (size_t j = 0; j < cb.insns[i].pcode.ops.size(); ++j) {
        flat.push_back({i, j, &cb.insns[i].pcode.ops[j]});
      }
    }
    if (flat.empty()) return;

    // Note: in VMs, `push reg; ret` dispatches to another handler expecting flags preserved unless
    // overwritten, so ALWAYS assume flags are live at block exit (`live_flags = flag_sleigh_offsets_`)
    // and only prune overwritten intra-block flags and dead Unique temporaries!
    std::unordered_set<uint64_t> live_flags = flag_sleigh_offsets_;
    std::unordered_set<uint64_t> live_uniques;
    std::vector<bool> keep(flat.size(), true);

    auto is_pure = [](uint32_t opc) {
      switch (static_cast<ghidra::OpCode>(opc)) {
        case ghidra::CPUI_STORE:
        case ghidra::CPUI_BRANCH:
        case ghidra::CPUI_CBRANCH:
        case ghidra::CPUI_BRANCHIND:
        case ghidra::CPUI_CALL:
        case ghidra::CPUI_CALLIND:
        case ghidra::CPUI_CALLOTHER:
        case ghidra::CPUI_RETURN:
          return false;
        default:
          return true;
      }
    };

    for (int k = static_cast<int>(flat.size()) - 1; k >= 0; --k) {
      const PCodeOp& op = *flat[k].op;
      // Note: intra-instruction CBRANCH/BRANCH inside an instruction (like CMOVcc or lock cmpxchg)
      // means linear backward liveness across intra-branches could kill a def on one arm; guard against
      // killing flags/uniques inside instructions that contain intra-instruction branches!
      const auto& host_ops = cb.insns[flat[k].insn_i].pcode.ops;
      bool has_intra_br = false;
      for (const auto& hop : host_ops) {
        auto hopc = static_cast<ghidra::OpCode>(hop.opcode);
        if ((hopc == ghidra::CPUI_BRANCH || hopc == ghidra::CPUI_CBRANCH) && !hop.inputs.empty() &&
            hop.inputs[0].space == VarnodeSpace::Const) {
          has_intra_br = true;
          break;
        }
      }

      bool dead = false;
      if (!has_intra_br && is_pure(op.opcode) && op.output.has_value()) {
        const auto& out = *op.output;
        if (out.space == VarnodeSpace::Register && flag_sleigh_offsets_.contains(out.offset)) {
          if (!live_flags.contains(out.offset)) {
            dead = true;
          } else {
            live_flags.erase(out.offset);
          }
        } else if (out.space == VarnodeSpace::Unique) {
          if (!live_uniques.contains(out.offset)) {
            dead = true;
          } else {
            live_uniques.erase(out.offset);
          }
        }
      }

      if (dead) {
        keep[k] = false;
        continue;
      }

      if (has_intra_br) {
        live_flags.insert(flag_sleigh_offsets_.begin(), flag_sleigh_offsets_.end());
      }
      for (const auto& inp : op.inputs) {
        if (inp.space == VarnodeSpace::Register && flag_sleigh_offsets_.contains(inp.offset)) {
          live_flags.insert(inp.offset);
        } else if (inp.space == VarnodeSpace::Unique) {
          live_uniques.insert(inp.offset);
        }
      }
    }

    for (size_t i = 0; i < cb.insns.size(); ++i) {
      if (cb.insns[i].special != SpecialInsnKind::None) continue;
      std::vector<PCodeOp> filtered;
      filtered.reserve(cb.insns[i].pcode.ops.size());
      for (size_t k = 0; k < flat.size(); ++k) {
        if (flat[k].insn_i == i && keep[k]) {
          filtered.push_back(std::move(*flat[k].op));
        }
      }
      cb.insns[i].pcode.ops = std::move(filtered);
    }
  }

  int find_arena_index(VA va, uint32_t sz) const {
    for (size_t i = 0; i < arenas_.size(); ++i) {
      if (arena_allocas_[i] && va >= arenas_[i].base_va && (va - arenas_[i].base_va) + sz <= arenas_[i].size) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  void emit_unexplored_terminator(VA target_addr, llvm::IRBuilder<>& ir) {
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto* uty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty}, false);
    auto ufn = mod_->getOrInsertFunction("karyo.intrinsic.unexplored", uty);
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ufn.getCallee())) {
      fdecl->setDoesNotReturn();
      fdecl->setDoesNotThrow();
    }
    auto* ucall = ir.CreateCall(ufn, {llvm::ConstantInt::get(iptr_ty, target_addr)});
    ucall->setDoesNotReturn();
    ir.CreateUnreachable();
  }

  void emit_unexplored_cap_leaf(const NodeKey& from_nk, VA next_addr, VA next_vpc, const char* reason,
                                llvm::IRBuilder<>& ir) {
    llvm::BasicBlock* ubb = llvm::BasicBlock::Create(*ctx_, "cap_" + std::string(reason), out_fn_);
    node_fork_bbs_[from_nk].push_back(ubb);
    ir.CreateBr(ubb);
    llvm::IRBuilder<> ub(ubb);
    emit_unexplored_terminator(next_addr, ub);
    rep_.unresolved_sites.push_back(ConcolicUnresolvedSite{next_addr, next_vpc, reason});
  }

  void enqueue_target(const NodeKey& from_nk, VA next_addr, const ConcolicState& st, llvm::IRBuilder<>& ir) {
    VA next_vpc = eval_vpc(st);
    if (from_nk.vpc != 0 && next_vpc == 0) {
      rep_.vip_symbolized = true;
      if (rep_.first_vip_lost_va == 0) rep_.first_vip_lost_va = from_nk.addr;
    }
    uint64_t next_rsp = track_rsp_for(next_addr, st);
    bool rsp_tracked = opts_.node_key.track_rsp_always || in_va_ranges(next_addr, opts_.node_key.track_rsp_in_ranges);
    if (rsp_tracked && from_nk.rsp != 0 && next_rsp == 0 && rep_.first_rsp_lost_va == 0) {
      rep_.first_rsp_lost_va = from_nk.addr;
    }
    NodeKey tk = make_node_key(st, next_addr, next_vpc, next_rsp, 0);

    const bool in_disp_node =
        (opts_.node_key.vpc_expr && next_vpc == 0) || in_va_ranges(next_addr, opts_.node_key.dispatcher_ranges);

    // Guard dispatcher / indirect-transfer blocks against destructive widening:
    // if `st` disagrees with an existing split on any concrete control-flow dependency
    // (regs/mem read by the block, or `vpc`/`key_exprs`), route `st` to a fresh split so
    // neither path widens `VIP` or an indirect jump target to symbolic!
    auto preserves_key_exprs = [&](const ConcolicState& prev, const ConcolicState& cand_merged) -> bool {
      if (opts_.node_key.vpc_expr && eval_vpc(prev) != 0 && eval_vpc(cand_merged) == 0) {
        return false;
      }
      if (!in_disp_node) {
        StateViewImpl pv(prev, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                         opts_.symbolic_store_invalidates_writable);
        StateViewImpl mv(cand_merged, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                         opts_.symbolic_store_invalidates_writable);
        for (const auto& ke : opts_.node_key.key_exprs) {
          if (!ke) continue;
          if (pv.eval(*ke).has_value() && !mv.eval(*ke).has_value()) return false;
        }
      }
      return true;
    };

    // Check if all control-flow dependencies of split 0 are completely concrete in `st`
    // and split 0 took no symbolic branch (e.g. a concrete table-relocation or init loop):
    // grant `max_concrete_loop_iters` even outside `dispatcher_ranges`.
    bool is_concrete_loop = false;
    NodeKey base_tk = tk;
    base_tk.split_id = 0;
    if (auto dit = node_cf_deps_.find(base_tk); dit != node_cf_deps_.end() && !dit->second.had_symbolic_branch &&
                                                (!dit->second.regs.empty() || !dit->second.mems.empty())) {
      is_concrete_loop = true;
      for (const auto& [coff, sz] : dit->second.regs) {
        if (!st.reg_known.known(coff, sz)) {
          is_concrete_loop = false;
          break;
        }
      }
      if (is_concrete_loop) {
        for (const auto& [mva, sz] : dit->second.mems) {
          llvm::APInt sv;
          if (!read_concrete_mem(mva, sz, st, sv)) {
            is_concrete_loop = false;
            break;
          }
        }
      }
    }

    auto is_concrete_loop_reentry = [&]() -> bool {
      if (!is_concrete_loop || opts_.max_concrete_loop_iters == 0) return false;
      if (!node_bb_.contains(base_tk)) return false;
      if (from_nk.addr == next_addr || from_nk.split_id > 0) return true;
      // Bounded reachability from `base_tk` to `from_nk` detects multi-block concrete loop
      // back-edges while avoiding splitting acyclic diamond merges.
      std::vector<NodeKey> q;
      std::set<NodeKey> vis;
      q.push_back(base_tk);
      vis.insert(base_tk);
      constexpr size_t kMaxBfsNodes = 128;
      for (size_t qi = 0; qi < q.size() && vis.size() <= kMaxBfsNodes; ++qi) {
        auto oit = outgoing_edges_.find(q[qi]);
        if (oit == outgoing_edges_.end()) continue;
        for (const auto& nxt : oit->second) {
          if (nxt == from_nk) return true;
          if (vis.insert(nxt).second) {
            q.push_back(nxt);
          }
        }
      }
      return false;
    };

    const bool track_block_deps = in_disp_node || get_or_lift_block(next_addr).has_indirect_transfer;
    const bool allow_split = track_block_deps || is_concrete_loop_reentry();
    bool split_capped = false;
    if (opts_.max_node_revisits > 0 && allow_split) {
      auto agrees_on_deps = [&](const NodeKey& cand) -> bool {
        const ConcolicState& prev = node_entry_state_.at(cand);
        if (in_disp_node && !opts_.node_key.key_exprs.empty()) {
          StateViewImpl pv(prev, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                           opts_.symbolic_store_invalidates_writable);
          StateViewImpl sv(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown, &arenas_,
                           opts_.symbolic_store_invalidates_writable);
          for (const auto& ke : opts_.node_key.key_exprs) {
            if (!ke) continue;
            auto pkv = pv.eval(*ke);
            if (!pkv) continue;
            auto skv = sv.eval(*ke);
            if (!skv || *pkv != *skv) return false;
          }
        }
        auto dit = node_cf_deps_.find(cand);
        if (cand.split_id == 0 || dit == node_cf_deps_.end()) {
          if (!opts_.node_key.vpc_expr) {
            return agrees_on_full_concrete_state(prev, st);
          }
          if (!agrees_on_code_ptr_regs(prev, st)) return false;
          if (dit == node_cf_deps_.end()) return true;
        }
        for (const auto& [coff, sz] : dit->second.regs) {
          if (!prev.reg_known.known(coff, sz)) continue;
          if (!st.reg_known.known(coff, sz)) return false;
          if (std::memcmp(prev.regs.data() + coff, st.regs.data() + coff, sz) != 0) return false;
        }
        for (const auto& [mva, sz] : dit->second.mems) {
          llvm::APInt pv, sv;
          if (!read_concrete_mem(mva, sz, prev, pv)) continue;
          if (!read_concrete_mem(mva, sz, st, sv) || pv != sv) return false;
        }
        return true;
      };

      const uint32_t max_splits =
          is_concrete_loop ? std::max(opts_.max_node_splits, opts_.max_concrete_loop_iters) : opts_.max_node_splits;
      bool found = false;
      for (uint32_t sid = 0; sid < max_splits; ++sid) {
        tk.split_id = sid;
        if (!node_bb_.contains(tk) || agrees_on_deps(tk)) {
          found = true;
          break;
        }
      }
      if (!found) {
        // Soundness: NEVER wire back to concrete `split_id = 0`! Route into a dedicated widened
        // generalist slot `split_id = max_splits` if key_exprs survive, or mark `@karyo.intrinsic.unexplored`.
        tk.split_id = max_splits;
        split_capped = true;
      }
    }

    auto read_state_reg_u64 = [&](const ConcolicState& st_in, uint32_t off, uint32_t sz) -> std::optional<uint64_t> {
      if (sz == 0 || sz > 8 || !st_in.reg_known.known(off, sz)) return std::nullopt;
      return load_le_apint(st_in.regs.data() + off, sz).getZExtValue();
    };
    auto read_state_mem_u64 = [&](const ConcolicState& st_in, VA va, uint32_t sz) -> std::optional<uint64_t> {
      llvm::APInt ap;
      if (sz == 0 || sz > 8 || !read_concrete_mem(va, sz, st_in, ap)) return std::nullopt;
      return ap.getZExtValue();
    };
    auto join_states = [&](ConcolicState& dst, const ConcolicState& src) {
      // Join reg_twoval and mem_twoval using the lattice Concrete(c) <= TwoVal{v0,v1} <= Top.
      // Preserve `origin_id` only when every surviving entry of that origin has the exact same
      // join provenance (either both sides identical, or one side concrete matching a single
      // consistent outcome across all entries of that origin); otherwise strip `origin_id` to 0.
      enum class OriginJoinKind : uint8_t {
        BothSame = 0,
        DstTvSrcConst0 = 1,
        DstTvSrcConst1 = 2,
        SrcTvDstConst0 = 3,
        SrcTvDstConst1 = 4,
        Invalid = 5,
      };
      std::unordered_map<uint64_t, OriginJoinKind> origin_join_status;
      auto record_origin_join = [&](uint64_t oid, OriginJoinKind kind) {
        if (oid == 0) return;
        auto [it, ins] = origin_join_status.emplace(oid, kind);
        if (!ins && it->second != kind) {
          it->second = OriginJoinKind::Invalid;
        }
      };

      std::map<uint32_t, std::pair<uint32_t, TwoVal>> new_reg_tv;
      for (const auto& [off, ent] : dst.reg_twoval) {
        auto [sz, tv] = ent;
        if (auto sit = src.reg_twoval.find(off); sit != src.reg_twoval.end() && sit->second.first == sz) {
          const TwoVal& stv = sit->second.second;
          if (stv == tv) {
            new_reg_tv[off] = ent;
            record_origin_join(tv.origin_id, OriginJoinKind::BothSame);
          } else if (stv.v0 == tv.v0 && stv.v1 == tv.v1 && stv.bits == tv.bits) {
            new_reg_tv[off] = {sz, tv.strip_origin()};
          }
        } else if (auto sc = read_state_reg_u64(src, off, sz); sc && (*sc == tv.v0 || *sc == tv.v1)) {
          new_reg_tv[off] = ent;
          if (tv.origin_id != 0) {
            bool out = (*sc == tv.val_for(true));
            record_origin_join(tv.origin_id, out ? OriginJoinKind::DstTvSrcConst1 : OriginJoinKind::DstTvSrcConst0);
          }
        }
      }
      for (const auto& [off, ent] : src.reg_twoval) {
        if (new_reg_tv.contains(off)) continue;
        auto [sz, tv] = ent;
        if (auto dc = read_state_reg_u64(dst, off, sz); dc && (*dc == tv.v0 || *dc == tv.v1)) {
          new_reg_tv[off] = ent;
          if (tv.origin_id != 0) {
            bool out = (*dc == tv.val_for(true));
            record_origin_join(tv.origin_id, out ? OriginJoinKind::SrcTvDstConst1 : OriginJoinKind::SrcTvDstConst0);
          }
        }
      }

      std::map<VA, std::pair<uint32_t, TwoVal>> new_mem_tv;
      for (const auto& [va, ent] : dst.mem_twoval) {
        auto [sz, tv] = ent;
        if (auto sit = src.mem_twoval.find(va); sit != src.mem_twoval.end() && sit->second.first == sz) {
          const TwoVal& stv = sit->second.second;
          if (stv == tv) {
            new_mem_tv[va] = ent;
            record_origin_join(tv.origin_id, OriginJoinKind::BothSame);
          } else if (stv.v0 == tv.v0 && stv.v1 == tv.v1 && stv.bits == tv.bits) {
            new_mem_tv[va] = {sz, tv.strip_origin()};
          }
        } else if (auto sc = read_state_mem_u64(src, va, sz); sc && (*sc == tv.v0 || *sc == tv.v1)) {
          new_mem_tv[va] = ent;
          if (tv.origin_id != 0) {
            bool out = (*sc == tv.val_for(true));
            record_origin_join(tv.origin_id, out ? OriginJoinKind::DstTvSrcConst1 : OriginJoinKind::DstTvSrcConst0);
          }
        }
      }
      for (const auto& [va, ent] : src.mem_twoval) {
        if (new_mem_tv.contains(va)) continue;
        auto [sz, tv] = ent;
        if (auto dc = read_state_mem_u64(dst, va, sz); dc && (*dc == tv.v0 || *dc == tv.v1)) {
          new_mem_tv[va] = ent;
          if (tv.origin_id != 0) {
            bool out = (*dc == tv.val_for(true));
            record_origin_join(tv.origin_id, out ? OriginJoinKind::SrcTvDstConst1 : OriginJoinKind::SrcTvDstConst0);
          }
        }
      }

      for (auto& [off, ent] : new_reg_tv) {
        uint64_t oid = ent.second.origin_id;
        if (oid != 0) {
          auto it = origin_join_status.find(oid);
          if (it == origin_join_status.end() || it->second == OriginJoinKind::Invalid) {
            ent.second = ent.second.strip_origin();
          }
        }
      }
      for (auto& [va, ent] : new_mem_tv) {
        uint64_t oid = ent.second.origin_id;
        if (oid != 0) {
          auto it = origin_join_status.find(oid);
          if (it == origin_join_status.end() || it->second == OriginJoinKind::Invalid) {
            ent.second = ent.second.strip_origin();
          }
        }
      }
      if (opts_.fresh_stack) {
        size_t n = std::max(dst.reg_stack_taint.size(), src.reg_stack_taint.size());
        for (size_t i = 0; i < n; ++i) {
          if (src.reg_stack_taint.any(i, 1)) {
            dst.reg_stack_taint.mark(i, 1, true);
          }
        }
      }
      for (size_t i = 0; i < dst.reg_known.size(); ++i) {
        if (dst.reg_known.known(i, 1) && (!src.reg_known.known(i, 1) || dst.regs[i] != src.regs[i])) {
          dst.reg_known.mark(i, 1, false);
        }
      }
      dst.mem_ov.merge_from(src.mem_ov, overlay_,
                            opts_.symbolic_store_invalidates_writable && dst.writable_image_invalidated,
                            opts_.symbolic_store_invalidates_writable && src.writable_image_invalidated,
                            opts_.writable_image_unknown, &arenas_);
      dst.reg_twoval = std::move(new_reg_tv);
      dst.mem_twoval = std::move(new_mem_tv);
      for (auto it = dst.reg_iat_slot.begin(); it != dst.reg_iat_slot.end();) {
        auto sit = src.reg_iat_slot.find(it->first);
        if (sit == src.reg_iat_slot.end() || sit->second != it->second) {
          it = dst.reg_iat_slot.erase(it);
        } else {
          ++it;
        }
      }
      for (auto it = dst.mem_iat_slot.begin(); it != dst.mem_iat_slot.end();) {
        auto sit = src.mem_iat_slot.find(it->first);
        if (sit == src.mem_iat_slot.end() || sit->second != it->second) {
          it = dst.mem_iat_slot.erase(it);
        } else {
          ++it;
        }
      }
      dst.writable_image_invalidated = dst.writable_image_invalidated || src.writable_image_invalidated;
      dst.stack_addr_escaped = dst.stack_addr_escaped || src.stack_addr_escaped;
    };

    if (split_capped && !node_bb_.contains(tk)) {
      // Seed generalist widened slot by joining split 0's entry state with `st` so the loop
      // counter immediately widens to symbolic rather than starting concrete!
      NodeKey split0 = tk;
      split0.split_id = 0;
      if (auto s0_it = node_entry_state_.find(split0); s0_it != node_entry_state_.end()) {
        ConcolicState test_merged = s0_it->second;
        join_states(test_merged, st);
        if (!preserves_key_exprs(s0_it->second, test_merged)) {
          ++rep_.split_cap_hits;
          emit_unexplored_cap_leaf(from_nk, next_addr, next_vpc, "split_cap", ir);
          return;
        }
        incoming_edges_[tk][split0] = s0_it->second;
      }
    }

    auto& edge_map = incoming_edges_[tk];
    bool had_prev_edge = false;
    ConcolicState prev_edge_st;
    if (auto existing = edge_map.find(from_nk); existing != edge_map.end()) {
      had_prev_edge = true;
      prev_edge_st = existing->second;
      // Join multiple intra-node forks from the same `from_nk` instead of overwriting
      join_states(existing->second, st);
    } else {
      edge_map[from_nk] = st;
    }
    auto rollback_edge = [&]() {
      if (had_prev_edge) {
        edge_map[from_nk] = std::move(prev_edge_st);
      } else {
        outgoing_edges_[from_nk].erase(tk);
        edge_map.erase(from_nk);
      }
    };
    outgoing_edges_[from_nk].insert(tk);

    // Compute abstract join over all live incoming edges
    auto& edges = incoming_edges_[tk];
    ConcolicState merged = edges.begin()->second;
    for (auto it = std::next(edges.begin()); it != edges.end(); ++it) {
      const ConcolicState& es = it->second;
      join_states(merged, es);
      if (merged.branch_tag != es.branch_tag) merged.branch_tag = 0;
    }

    auto bb_it = node_bb_.find(tk);
    if (bb_it == node_bb_.end()) {
      llvm::BasicBlock* nbb = create_node_bb(tk);
      node_bb_[tk] = nbb;
      node_entry_state_[tk] = std::move(merged);
      if (in_queue_.insert(tk).second) worklist_.push_back(tk);
      ir.CreateBr(nbb);
    } else {
      ConcolicState& prev = node_entry_state_[tk];
      bool changed = !states_equal(prev, merged);
      if (changed) {
        if (!preserves_key_exprs(prev, merged)) {
          ++rep_.revisit_cap_hits;
          rollback_edge();
          emit_unexplored_cap_leaf(from_nk, next_addr, next_vpc, "key_widened", ir);
          return;
        }
        if (node_revisits_[tk] < opts_.max_node_revisits) {
          prev = std::move(merged);
          ++node_revisits_[tk];
          ++rep_.merge_widens;
          if (in_queue_.insert(tk).second) worklist_.push_back(tk);
        } else {
          ++rep_.revisit_cap_hits;
          rollback_edge();
          emit_unexplored_cap_leaf(from_nk, next_addr, next_vpc, "revisit_cap", ir);
          return;
        }
      }
      ir.CreateBr(bb_it->second);
    }
  }

  struct ExecStep {
    size_t insn_idx = 0;
    size_t op_idx = 0;
    uint32_t intra_forks_in_insn = 0;
    uint32_t intra_back_edges = 0;
    llvm::BasicBlock* dst_bb = nullptr;
    ConcolicState st;
    std::unordered_map<uint64_t, SymVal> uniques;
    llvm::DenseMap<uint32_t, std::pair<uint32_t, llvm::Value*>> reg_ssa_cache;
    llvm::DenseMap<VA, std::pair<uint32_t, llvm::Value*>> mem_ssa_cache;
  };

  void invalidate_mem_cache(ExecStep& s, VA va, uint32_t sz) {
    llvm::SmallVector<VA, 4> del;
    for (const auto& [kva, pair] : s.mem_ssa_cache) {
      uint32_t esz = pair.first;
      if (kva < va + sz && va < kva + esz) del.push_back(kva);
    }
    for (VA kva : del)
      s.mem_ssa_cache.erase(kva);
  }

  void invalidate_reg_cache(ExecStep& s, uint32_t off, uint32_t sz) {
    llvm::SmallVector<uint32_t, 4> del;
    for (const auto& [k, pair] : s.reg_ssa_cache) {
      uint32_t esz = pair.first;
      if (k < off + sz && off < k + esz) del.push_back(k);
    }
    for (uint32_t k : del)
      s.reg_ssa_cache.erase(k);
  }

  llvm::Value* load_reg_arg(const ExecStep& s, const char* rname, llvm::IRBuilder<>& ir) {
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto it = reg_by_name_.find(rname);
    if (it == reg_by_name_.end()) return llvm::ConstantInt::get(iptr_ty, 0);
    auto [off, sz] = it->second;
    if (s.st.reg_known.known(off, sz)) {
      return llvm::ConstantInt::get(*ctx_, load_le_apint(s.st.regs.data() + off, sz));
    }
    auto cit = s.reg_ssa_cache.find(off);
    if (cit != s.reg_ssa_cache.end() && cit->second.first == sz) {
      return cit->second.second;
    }
    return ir.CreateLoad(iptr_ty, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
  }

  void emit_arena_clobber_stores(int aidx, VA lo, VA hi, llvm::IRBuilder<>& ir,
                                 const std::vector<VA>* skip_slots = nullptr) {
    if (aidx < 0 || lo >= hi) return;
    llvm::AllocaInst* ai = live_arena_alloca(static_cast<size_t>(aidx));
    if (!ai) return;
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto* fn_ty = llvm::FunctionType::get(ir.getInt8Ty(), {iptr_ty}, false);
    auto rd_fn = mod_->getOrInsertFunction("karyo.intrinsic.mem_clobber_byte", fn_ty);
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(rd_fn.getCallee())) {
      fdecl->setOnlyReadsMemory();
      fdecl->setDoesNotThrow();
      fdecl->setWillReturn();
    }
    VA arena_base = arenas_[aidx].base_va;
    VA arena_end = arena_base + arenas_[aidx].size;
    VA start_va = std::max<VA>(lo, arena_base);
    VA end_va = std::min<VA>(hi, arena_end);
    for (VA p = start_va; p < end_va; ++p) {
      if (skip_slots && !skip_slots->empty()) {
        bool covered = false;
        for (VA sva : *skip_slots) {
          if (p >= sva && p < sva + ptr_bytes_) {
            covered = true;
            break;
          }
        }
        if (covered) continue;
      }
      auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), ai, ir.getInt64(p - arena_base));
      ir.CreateStore(ir.CreateCall(rd_fn, {llvm::ConstantInt::get(iptr_ty, p)}), gep);
    }
  }

  // An external call can write through any pointer argument. Mark the reachable data as
  // symbolic and emit opaque clobber stores into promoted arena allocas so neither concolic
  // stepping nor LLVM SROA/GVN fold stale pre-call values. Without an object size, use a
  // bounded window inside the containing arena/section.
  void clobber_pointer_memory(ConcolicState& st, const std::vector<VA>& args, llvm::IRBuilder<>& ir,
                              const std::vector<VA>* synced_slots = nullptr) {
    const uint64_t rsp = read_reg_u64(st, sp_reg_name_).value_or(0);
    for (VA p : args) {
      if (p == 0 || p == opts_.sentinel_va) continue;
      uint64_t lo = p;
      uint64_t hi = p;
      int aidx = find_arena_index(p, 1);
      if (aidx >= 0) {
        uint64_t win = (aidx == stack_alloca_idx_)
                           ? std::max<uint64_t>(0x100ULL, opts_.call_boundary.stack_out_param_sync_bytes)
                           : 0x100ULL;
        uint64_t arena_hi = arenas_[aidx].base_va + arenas_[aidx].size;
        if (aidx == stack_alloca_idx_ && opts_.fresh_stack) {
          arena_hi = std::min<uint64_t>(arena_hi, opts_.stack_top);
        }
        lo = std::max<uint64_t>(p, arenas_[aidx].base_va);
        hi = std::min<uint64_t>(p + win, arena_hi);
      } else {
        const SectionInfo* sec = image_.section_at(p);
        if (!sec || image_.is_readonly(p)) continue;
        lo = p;
        hi = std::min<uint64_t>(p + 0x400ULL, sec->va + sec->virtual_size);
      }
      if (rsp && lo <= rsp && rsp < hi) hi = rsp;
      if (lo >= hi) continue;
      erase_overlapping_twoval(st.mem_twoval, lo, static_cast<uint32_t>(std::min<uint64_t>(hi - lo, 0xFFFFFFFFULL)));
      erase_overlapping_range(st.mem_iat_slot, lo, static_cast<uint32_t>(std::min<uint64_t>(hi - lo, 0xFFFFFFFFULL)));
      for (uint64_t b = lo; b < hi; ++b) {
        st.mem_ov.set(b, SymMemOverlay::kDirtySym);
      }
      if (aidx >= 0) {
        emit_arena_clobber_stores(aidx, lo, hi, ir, (aidx == stack_alloca_idx_) ? synced_slots : nullptr);
      }
    }
  }

  std::vector<VA> collect_stack_sync_slots(const ConcolicState& st, const std::vector<VA>& ptr_args,
                                           VA rsp_at_call) const {
    std::vector<VA> slots;
    if (!opts_.fresh_stack || stack_alloca_idx_ < 0 || opts_.call_boundary.stack_out_param_sync_bytes == 0) {
      return slots;
    }
    if (rsp_at_call == 0) return slots;
    for (VA base_va : ptr_args) {
      if (base_va < opts_.stack_base || base_va < rsp_at_call || base_va >= opts_.stack_top) {
        continue;
      }
      for (uint64_t off = 0; off < opts_.call_boundary.stack_out_param_sync_bytes; off += ptr_bytes_) {
        VA slot_va = base_va + off;
        if (slot_va + ptr_bytes_ > opts_.stack_top) break;
        llvm::APInt cur_v;
        if (read_concrete_mem(slot_va, ptr_bytes_, st, cur_v)) {
          uint64_t cv = cur_v.getZExtValue();
          bool looks_like_code_or_ctx = (cv == opts_.sentinel_va) || (cv >= image_lo_ && cv < image_hi_) ||
                                        (find_arena_index(cv, 1) >= 0 && find_arena_index(cv, 1) != stack_alloca_idx_);
          if (looks_like_code_or_ctx) break;
        }
        if (std::find(slots.begin(), slots.end(), slot_va) == slots.end()) {
          slots.push_back(slot_va);
        }
      }
    }
    return slots;
  }

  void flush_stack_sync_slots(const ConcolicState& st, const std::vector<VA>& slots, llvm::IRBuilder<>& ir) {
    if (slots.empty() || stack_alloca_idx_ < 0) return;
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto* fn_ty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty, iptr_ty}, false);
    auto wr_fn = mod_->getOrInsertFunction("__karyo_ext_stack_write", fn_ty);

    for (VA sva : slots) {
      if (!st.mem_ov.has_dirty_in_range(sva, ptr_bytes_)) continue;
      uint64_t rel = sva - arenas_[stack_alloca_idx_].base_va;
      auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[stack_alloca_idx_], ir.getInt64(rel));
      auto* cur_v = ir.CreateLoad(iptr_ty, gep);
      ir.CreateCall(wr_fn, {llvm::ConstantInt::get(iptr_ty, sva), cur_v});
    }
  }

  void reload_stack_sync_slots(ConcolicState& st, const std::vector<VA>& slots, llvm::IRBuilder<>& ir) {
    if (slots.empty() || stack_alloca_idx_ < 0) return;
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto* fn_ty = llvm::FunctionType::get(iptr_ty, {iptr_ty}, false);
    auto rd_fn = mod_->getOrInsertFunction("__karyo_ext_stack_read", fn_ty);
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(rd_fn.getCallee())) {
      fdecl->setOnlyReadsMemory();
      fdecl->setDoesNotThrow();
      fdecl->setWillReturn();
    }

    for (VA sva : slots) {
      for (uint32_t b = 0; b < ptr_bytes_; ++b) {
        st.mem_ov.set(sva + b, SymMemOverlay::kCleanSym);
      }
      auto* opaque = ir.CreateCall(rd_fn, {llvm::ConstantInt::get(iptr_ty, sva)});
      uint64_t rel = sva - arenas_[stack_alloca_idx_].base_va;
      auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[stack_alloca_idx_], ir.getInt64(rel));
      ir.CreateStore(opaque, gep);
    }
  }

  enum class TargetKind {
    SentinelExit,
    NoopHelper,
    ExternalCall,
    InternalCode,
    IndirectCall,
  };

  bool is_security_check_cookie(VA target) const {
    const auto cookie_opt = image_.security_cookie_va();
    if (!cookie_opt || *cookie_opt == 0 || !overlay_.is_mapped(target, 8)) return false;
    const VA cookie_va = *cookie_opt;
    uint8_t b[9] = {};
    for (size_t i = 0; i < 9; ++i) {
      auto byte = overlay_.read_byte(target + i);
      if (!byte) {
        if (i < 8) return false;
        break;
      }
      b[i] = *byte;
    }
    if (arch_ == Arch::X86_64) {
      if (b[0] != 0x48 || (b[1] != 0x3B && b[1] != 0x39) || b[2] != 0x0D) return false;
      int32_t disp = 0;
      std::memcpy(&disp, b + 3, 4);
      if (static_cast<VA>(static_cast<int64_t>(target + 7) + static_cast<int64_t>(disp)) != cookie_va) return false;
      return b[7] == 0x75 || (b[7] == 0x0F && b[8] == 0x85);
    }
    if ((b[0] != 0x3B && b[0] != 0x39) || b[1] != 0x0D) return false;
    uint32_t addr = 0;
    std::memcpy(&addr, b + 2, 4);
    if (static_cast<VA>(addr) != cookie_va) return false;
    return b[6] == 0x75 || (b[6] == 0x0F && b[7] == 0x85);
  }

  const IATImportBinding* resolve_iat_load_target(const llvm::Value* v) const {
    if (!v || (iat_imports_.empty() && synth_imports_.empty())) return nullptr;
    auto unwrap_trivial = [](const llvm::Value* cur) -> const llvm::Value* {
      for (int depth = 0; depth < 16 && cur; ++depth) {
        if (auto* ci = llvm::dyn_cast<llvm::CastInst>(cur)) {
          switch (ci->getOpcode()) {
            case llvm::Instruction::BitCast:
            case llvm::Instruction::IntToPtr:
            case llvm::Instruction::PtrToInt:
            case llvm::Instruction::ZExt:
            case llvm::Instruction::SExt:
            case llvm::Instruction::Trunc:
              cur = ci->getOperand(0);
              continue;
            default:
              return cur;
          }
        }
        if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(cur)) {
          cur = fi->getOperand(0);
          continue;
        }
        if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(cur)) {
          switch (ce->getOpcode()) {
            case llvm::Instruction::BitCast:
            case llvm::Instruction::IntToPtr:
            case llvm::Instruction::PtrToInt:
            case llvm::Instruction::ZExt:
            case llvm::Instruction::SExt:
            case llvm::Instruction::Trunc:
              cur = ce->getOperand(0);
              continue;
            default:
              return cur;
          }
        }
        break;
      }
      return cur;
    };

    const llvm::Value* base = unwrap_trivial(v);
    if (!base) return nullptr;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(base)) {
      if (ci->getBitWidth() <= 64) {
        if (auto it = synth_imports_.find(ci->getZExtValue()); it != synth_imports_.end()) {
          return &it->second;
        }
      }
      return nullptr;
    }
    auto* ld = llvm::dyn_cast<llvm::LoadInst>(base);
    if (!ld || ld->getPointerAddressSpace() != kTargetAS) return nullptr;
    const llvm::Value* ptr = ld->getPointerOperand();
    for (int depth = 0; depth < 8 && ptr; ++depth) {
      if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(ptr)) {
        ptr = bc->getOperand(0);
      } else if (auto* fi = llvm::dyn_cast<llvm::FreezeInst>(ptr)) {
        ptr = fi->getOperand(0);
      } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr);
                 ce && ce->getOpcode() == llvm::Instruction::BitCast) {
        ptr = ce->getOperand(0);
      } else {
        break;
      }
    }
    std::optional<VA> slot_va;
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr); ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)); ci && ci->getBitWidth() <= 64) {
        slot_va = ci->getZExtValue();
      }
    } else if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr)) {
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(itp->getOperand(0)); ci && ci->getBitWidth() <= 64) {
        slot_va = ci->getZExtValue();
      }
    }
    if (!slot_va) return nullptr;
    if (auto it = iat_imports_.find(*slot_va); it != iat_imports_.end()) {
      return &it->second;
    }
    return nullptr;
  }

  void populate_iat_call_effect(const IATImportBinding& binding, CallEffect& out_eff) const {
    out_eff.symbol_name = "__karyo_iat_" + binding.name;
    out_eff.arity = -1;
    out_eff.stdcall_pop_bytes = binding.stdcall_bytes;
    if (auto sig = lookup_win32_api(binding.name)) {
      out_eff.arity = static_cast<int>(sig->num_args);
      if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0) {
        out_eff.stdcall_pop_bytes = sig->x86_stdcall_pop_bytes();
      }
      if (sig->is_noreturn) {
        out_eff.is_noreturn = true;
      }
    }
    if (opts_.call_boundary.noreturn_vas.contains(binding.synth_va) ||
        opts_.call_boundary.noreturn_vas.contains(binding.iat_va)) {
      out_eff.is_noreturn = true;
    }
  }

  TargetKind classify_target(const ConcolicState& st, bool has_target, VA target, bool is_call_or_jmp_out,
                             CallEffect& out_eff) {
    out_eff = CallEffect{};
    out_eff.arity = (arch_ == Arch::X86_64) ? 4 : 2;

    if (!has_target) return TargetKind::IndirectCall;
    if (target == opts_.sentinel_va) return TargetKind::SentinelExit;
    if (opts_.call_boundary.noop_vas.contains(target)) return TargetKind::NoopHelper;

    StateViewImpl view(st, overlay_, reg_by_name_, opts_.teb_base, opts_.writable_image_unknown,
                       opts_.symbolic_store_invalidates_writable ? &arenas_ : nullptr,
                       opts_.symbolic_store_invalidates_writable);
    if (opts_.call_boundary.custom_call_effect_fn) {
      if (auto ce = opts_.call_boundary.custom_call_effect_fn(view, target)) {
        out_eff = std::move(*ce);
        if (arch_ == Arch::X86 && out_eff.stdcall_pop_bytes == 0) {
          out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
        }
        if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
        if (!out_eff.symbol_name.empty()) auto_bound_syms_[out_eff.symbol_name] = target;
        return TargetKind::ExternalCall;
      }
    }
    if (opts_.call_boundary.custom_call_fn) {
      if (auto custom = opts_.call_boundary.custom_call_fn(view, target)) {
        out_eff.symbol_name = custom->first;
        out_eff.arity = custom->second;
        if (arch_ == Arch::X86) out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
        if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
        if (!out_eff.symbol_name.empty()) auto_bound_syms_[out_eff.symbol_name] = target;
        return TargetKind::ExternalCall;
      }
    }

    if (auto cit = opts_.call_boundary.custom_symbols.find(target); cit != opts_.call_boundary.custom_symbols.end()) {
      out_eff.symbol_name = cit->second.first;
      out_eff.arity = cit->second.second;
      if (arch_ == Arch::X86) {
        if (auto pit = opts_.call_boundary.custom_stdcall_pops.find(target);
            pit != opts_.call_boundary.custom_stdcall_pops.end()) {
          out_eff.stdcall_pop_bytes = pit->second;
        } else {
          out_eff.stdcall_pop_bytes = win32_stdcall_pop_bytes(out_eff.symbol_name);
        }
      }
      if (opts_.call_boundary.noreturn_vas.contains(target)) out_eff.is_noreturn = true;
      if (!out_eff.symbol_name.empty()) auto_bound_syms_[out_eff.symbol_name] = target;
      return TargetKind::ExternalCall;
    }

    if (auto iit = synth_imports_.find(target); iit != synth_imports_.end()) {
      populate_iat_call_effect(iit->second, out_eff);
      return TargetKind::ExternalCall;
    }

    if (opts_.call_boundary.noreturn_vas.contains(target)) {
      std::ostringstream ss;
      ss << "__karyo_va_" << std::hex << target;
      out_eff.symbol_name = ss.str();
      out_eff.arity = -1;
      out_eff.is_noreturn = true;
      return TargetKind::ExternalCall;
    }

    // Self-recursion (`target == entry_va` after initial entry)
    VA entry_lo = opts_.call_boundary.entry_va ? opts_.call_boundary.entry_va : opts_.entry_va;
    VA entry_hi = opts_.call_boundary.entry_end_va;
    bool in_entry_body = (entry_hi > entry_lo) ? (target > entry_lo && target < entry_hi)
                                               : (target > entry_lo && target < entry_lo + 0x400);
    if (is_call_or_jmp_out && target == entry_lo) {
      std::ostringstream ss;
      ss << "__karyo_va_" << std::hex << target;
      out_eff.symbol_name = ss.str();
      out_eff.arity = static_cast<int>(opts_.num_args);
      return TargetKind::ExternalCall;
    }

    auto apply_func_summary = [&](VA tgt, CallEffect& eff) {
      if (!overlay_.is_mapped(tgt, 1)) {
        eff.clobber_writable_image = true;
        return;
      }
      auto it = summary_cache_.find(tgt);
      if (it == summary_cache_.end()) {
        it = summary_cache_.emplace(tgt, summarize_function(disasm_, overlay_, tgt)).first;
      }
      const FunctionSummary& fs = it->second;
      if (!fs.analyzed) {
        eff.clobber_writable_image = true;
        return;
      }
      if (fs.is_noreturn) eff.is_noreturn = true;
      if (fs.writes_global_memory) eff.clobber_writable_image = true;
      if (arch_ == Arch::X86 && eff.stdcall_pop_bytes == 0 && fs.stdcall_pop_bytes > 0) {
        eff.stdcall_pop_bytes = fs.stdcall_pop_bytes;
      }
    };

    if (in_va_ranges(target, opts_.call_boundary.native_call_ranges) && !in_entry_body) {
      if (is_security_check_cookie(target)) return TargetKind::NoopHelper;
      std::ostringstream ss;
      ss << "__karyo_va_" << std::hex << target;
      out_eff.symbol_name = ss.str();
      out_eff.arity = -1;
      apply_func_summary(target, out_eff);
      return TargetKind::ExternalCall;
    }

    bool in_vm = opts_.call_boundary.vm_ranges.empty()
                     ? in_va_ranges(target, exec_ranges_)
                     : (in_va_ranges(target, opts_.call_boundary.vm_ranges) || in_entry_body);
    if (in_vm && overlay_.is_mapped(target, 1)) {
      return TargetKind::InternalCode;
    }
    if (in_va_ranges(target, exec_ranges_) && overlay_.is_mapped(target, 1)) {
      if (!opts_.call_boundary.vm_ranges.empty()) {
        if (is_security_check_cookie(target)) return TargetKind::NoopHelper;
        std::ostringstream ss;
        ss << "__karyo_va_" << std::hex << target;
        out_eff.symbol_name = ss.str();
        out_eff.arity = -1;
        apply_func_summary(target, out_eff);
        return TargetKind::ExternalCall;
      }
      return TargetKind::InternalCode;
    }
    return TargetKind::IndirectCall;
  }

  void pop_and_continue_after_call(ExecStep& s, const NodeKey& nk, llvm::Value* call_res, uint32_t extra_pop,
                                   llvm::IRBuilder<>& ir) {
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto sp_opt = read_reg_u64(s.st, sp_reg_name_);
    llvm::APInt ret_ap;
    if (sp_opt && read_concrete_mem(*sp_opt, ptr_bytes_, s.st, ret_ap)) {
      VA ret_addr = ret_ap.getZExtValue();
      uint64_t new_sp = *sp_opt + ptr_bytes_ + extra_pop;
      auto [sp_off, sp_sz] = reg_by_name_.at(sp_reg_name_);
      store_le_apint(s.st.regs.data() + sp_off, llvm::APInt(sp_sz * 8, new_sp), sp_sz);
      s.st.reg_known.mark(sp_off, sp_sz, true);
      invalidate_reg_cache(s, sp_off, sp_sz);
      ir.CreateStore(llvm::ConstantInt::get(iptr_ty, new_sp),
                     ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(sp_off)));
      if (ret_addr == opts_.sentinel_va) {
        ++rep_.vm_exits;
        ir.CreateRet(call_res);
      } else {
        enqueue_target(nk, ret_addr, s.st, ir);
      }
    } else {
      ++rep_.vm_exits;
      ir.CreateRet(call_res);
    }
  }

  int infer_stack_arity(const ConcolicState& st, VA sp_at_call, int min_arity) const {
    if (arch_ == Arch::X86_64) {
      int arity = std::max(4, min_arity);
      if (sp_at_call == 0) return arity;
      for (int a = arity; a < 12; ++a) {
        VA slot_va = sp_at_call + 0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL;
        if (opts_.fresh_stack && slot_va + 8ULL > opts_.stack_top) break;
        if (!st.mem_ov.has_dirty_in_range(slot_va, 8)) break;
        arity = a + 1;
      }
      return arity;
    }
    int arity = std::max(0, min_arity);
    if (sp_at_call == 0) return arity;
    for (int a = arity; a < 12; ++a) {
      VA slot_va = sp_at_call + 0x04ULL + static_cast<uint64_t>(a) * 4ULL;
      if (opts_.fresh_stack && slot_va + 4ULL > opts_.stack_top) break;
      if (!st.mem_ov.has_dirty_in_range(slot_va, 4)) break;
      arity = a + 1;
    }
    return arity;
  }

  void emit_external_call(ExecStep& s, const CallEffect& eff, const NodeKey& nk, llvm::IRBuilder<>& ir) {
    ++rep_.external_calls;
    const std::string& sym_name = eff.symbol_name;
    int arity = eff.arity;
    uint32_t stdcall_pop = eff.stdcall_pop_bytes;
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);

    if (auto* existing = mod_->getFunction(sym_name)) {
      arity = static_cast<int>(existing->arg_size());
    } else if (arity < 0) {
      if (arch_ == Arch::X86 && stdcall_pop > 0 && (stdcall_pop % 4u) == 0 && stdcall_pop <= 48u) {
        arity = static_cast<int>(stdcall_pop / 4u);
      } else {
        arity = infer_stack_arity(s.st, sp_at_call, arch_ == Arch::X86_64 ? 4 : 0);
      }
    } else if (arity > 12) {
      arity = 4;
    }

    std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
    auto* ext_ty = llvm::FunctionType::get(iptr_ty, arg_tys, false);
    auto ext_fn = mod_->getOrInsertFunction(sym_name, ext_ty);
    const bool use_x86_stdcall =
        (arch_ == Arch::X86 && stdcall_pop > 0 && static_cast<uint32_t>(arity) * 4u == stdcall_pop);
    if (use_x86_stdcall) {
      if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
        fdecl->setCallingConv(llvm::CallingConv::X86_StdCall);
      }
    }

    std::vector<llvm::Value*> call_args;
    std::vector<VA> ptr_args;
    std::vector<VA> stack_ptr_args;

    static const char* kWin64Regs[4] = {"RCX", "RDX", "R8", "R9"};
    for (int a = 0; a < arity; ++a) {
      if (arch_ == Arch::X86_64 && a < 4) {
        llvm::Value* av = load_reg_arg(s, kWin64Regs[a], ir);
        call_args.push_back(av);
        if (auto cv = read_reg_u64(s.st, kWin64Regs[a])) {
          ptr_args.push_back(*cv);
          if (*cv >= opts_.stack_base && *cv >= sp_at_call && *cv < opts_.stack_top) {
            stack_ptr_args.push_back(*cv);
          }
        }
      } else {
        uint64_t slot_off = (arch_ == Arch::X86_64) ? (0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL)
                                                    : (0x04ULL + static_cast<uint64_t>(a) * 4ULL);
        uint64_t slot_va = sp_at_call + slot_off;
        llvm::APInt sv;
        if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
          uint64_t u = sv.getZExtValue();
          call_args.push_back(llvm::ConstantInt::get(iptr_ty, u));
          ptr_args.push_back(u);
          if (u >= opts_.stack_base && u >= sp_at_call && u < opts_.stack_top) {
            stack_ptr_args.push_back(u);
          }
        } else if (sp_at_call && find_arena_index(slot_va, ptr_bytes_) >= 0) {
          int aidx = find_arena_index(slot_va, ptr_bytes_);
          uint64_t rel = slot_va - arenas_[aidx].base_va;
          auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
          call_args.push_back(ir.CreateLoad(iptr_ty, gep));
        } else if (sp_at_call) {
          auto* ptr =
              ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, slot_va), llvm::PointerType::get(*ctx_, kTargetAS));
          call_args.push_back(ir.CreateLoad(iptr_ty, ptr));
        } else {
          llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
          llvm::Value* dyn_addr = ir.CreateAdd(dyn_sp, llvm::ConstantInt::get(iptr_ty, slot_off));
          auto* ptr = ir.CreateIntToPtr(dyn_addr, llvm::PointerType::get(*ctx_, kTargetAS));
          call_args.push_back(ir.CreateLoad(iptr_ty, ptr));
        }
      }
    }

    auto sync_slots = collect_stack_sync_slots(s.st, stack_ptr_args, sp_at_call);
    flush_stack_sync_slots(s.st, sync_slots, ir);

    llvm::CallInst* res = ir.CreateCall(ext_fn, call_args);
    if (use_x86_stdcall) {
      res->setCallingConv(llvm::CallingConv::X86_StdCall);
    } else if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee());
               fdecl && fdecl->getCallingConv() == llvm::CallingConv::X86_StdCall) {
      res->setCallingConv(llvm::CallingConv::X86_StdCall);
    }
    if (eff.is_noreturn) {
      if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
        fdecl->setDoesNotReturn();
      }
      res->setDoesNotReturn();
      ir.CreateUnreachable();
      return;
    }

    clobber_pointer_memory(s.st, ptr_args, ir, &sync_slots);
    s.mem_ssa_cache.clear();
    if (eff.clobber_writable_image) {
      invalidate_writable_image(s.st);
    }
    for (const auto& [cva, csz] : eff.clobber_ranges) {
      if (csz == 0) continue;
      erase_overlapping_twoval(s.st.mem_twoval, cva, static_cast<uint32_t>(std::min<uint64_t>(csz, 0xFFFFFFFFULL)));
      erase_overlapping_range(s.st.mem_iat_slot, cva, static_cast<uint32_t>(std::min<uint64_t>(csz, 0xFFFFFFFFULL)));
      for (uint64_t b = 0; b < csz; ++b) {
        s.st.mem_ov.set(cva + b, SymMemOverlay::kDirtySym);
      }
      for (size_t i = 0; i < arenas_.size(); ++i) {
        VA abase = arenas_[i].base_va;
        VA aend = abase + arenas_[i].size;
        VA olo = std::max<VA>(cva, abase);
        VA ohi = std::min<VA>(cva + csz, aend);
        if (olo < ohi) {
          emit_arena_clobber_stores(static_cast<int>(i), olo, ohi, ir);
        }
      }
    }

    // Store return value in RAX/EAX and clobber volatile caller-saved GPRs in both concrete state
    // and `%karyo_regs` using unique opaque clobber intrinsics so SROA/SCCP/InstCombine cannot
    // forward stale pre-call values or fold clobbered registers to concrete constants.
    const uint64_t clobber_site_id = next_clobber_site_id_++;
    auto mark_sym_reg = [&](const char* rname) {
      auto it = reg_by_name_.find(rname);
      if (it == reg_by_name_.end()) return;
      auto [off, sz] = it->second;
      erase_overlapping_twoval(s.st.reg_twoval, off, sz);
      erase_overlapping_range(s.st.reg_iat_slot, off, sz);
      s.st.reg_known.mark(off, sz, false);
      invalidate_reg_cache(s, off, sz);
      if (sz > 0 && sz <= 16) {
        ir.CreateStore(emit_clobber_reg_value(off, sz, clobber_site_id, ir),
                       ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
      }
    };
    if (!eff.preserved_regs.empty()) {
      std::unordered_set<std::string> keep;
      for (const auto& pr : eff.preserved_regs)
        keep.insert(to_upper_ascii(pr));
      keep.insert(sp_reg_name_);
      for (const char* r : state_gpr_order(arch_)) {
        if (!keep.contains(r)) mark_sym_reg(r);
      }
    } else {
      for (const char* vr : volatile_gprs(arch_))
        mark_sym_reg(vr);
    }
    for (const char* fl : kX86CoreStatusFlags)
      mark_sym_reg(fl);

    auto [ret_off, ret_sz] = reg_by_name_.at(ret_reg_name_);
    ir.CreateStore(res, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(ret_off)));
    s.reg_ssa_cache[ret_off] = {ret_sz, res};

    reload_stack_sync_slots(s.st, sync_slots, ir);
    pop_and_continue_after_call(s, nk, res, stdcall_pop, ir);
  }

  void emit_indirect_call(ExecStep& s, llvm::Value* target_val, int arity, const NodeKey& nk, llvm::IRBuilder<>& ir,
                          bool is_tail_sentinel = false) {
    ConcolicState pre_call_st = s.st;
    ++rep_.external_calls;
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    VA sp_at_call = read_reg_u64(s.st, sp_reg_name_).value_or(0);
    if (arch_ == Arch::X86_64) {
      arity = infer_stack_arity(s.st, sp_at_call, arity);
    } else {
      arity = std::max(0, arity);
    }
    std::vector<llvm::Value*> args;
    std::vector<VA> ptr_args;
    if (arch_ == Arch::X86_64) {
      const char* regs[4] = {"RCX", "RDX", "R8", "R9"};
      for (int a = 0; a < arity && a < 4; ++a) {
        args.push_back(load_reg_arg(s, regs[a], ir));
        if (auto cv = read_reg_u64(s.st, regs[a])) ptr_args.push_back(*cv);
      }
      for (int a = 4; a < arity; ++a) {
        VA slot_off = 0x28ULL + static_cast<uint64_t>(a - 4) * 8ULL;
        VA slot_va = sp_at_call + slot_off;
        llvm::APInt sv;
        if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
          uint64_t u = sv.getZExtValue();
          args.push_back(llvm::ConstantInt::get(iptr_ty, u));
          ptr_args.push_back(u);
        } else if (sp_at_call && find_arena_index(slot_va, ptr_bytes_) >= 0) {
          int aidx = find_arena_index(slot_va, ptr_bytes_);
          uint64_t rel = slot_va - arenas_[aidx].base_va;
          auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
          args.push_back(ir.CreateLoad(iptr_ty, gep));
        } else if (sp_at_call) {
          auto* ptr =
              ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, slot_va), llvm::PointerType::get(*ctx_, kTargetAS));
          args.push_back(ir.CreateLoad(iptr_ty, ptr));
        } else {
          llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
          llvm::Value* dyn_addr = ir.CreateAdd(dyn_sp, llvm::ConstantInt::get(iptr_ty, slot_off));
          auto* ptr = ir.CreateIntToPtr(dyn_addr, llvm::PointerType::get(*ctx_, kTargetAS));
          args.push_back(ir.CreateLoad(iptr_ty, ptr));
        }
      }
    } else {
      for (int a = 0; a < arity; ++a) {
        VA slot_off = 0x04ULL + static_cast<uint64_t>(a) * 4ULL;
        VA slot_va = sp_at_call + slot_off;
        llvm::APInt sv;
        if (sp_at_call && read_concrete_mem(slot_va, ptr_bytes_, s.st, sv)) {
          uint64_t u = sv.getZExtValue();
          args.push_back(llvm::ConstantInt::get(iptr_ty, u));
          ptr_args.push_back(u);
        } else if (sp_at_call && find_arena_index(slot_va, ptr_bytes_) >= 0) {
          int aidx = find_arena_index(slot_va, ptr_bytes_);
          uint64_t rel = slot_va - arenas_[aidx].base_va;
          auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
          args.push_back(ir.CreateLoad(iptr_ty, gep));
        } else if (sp_at_call) {
          auto* ptr =
              ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, slot_va), llvm::PointerType::get(*ctx_, kTargetAS));
          args.push_back(ir.CreateLoad(iptr_ty, ptr));
        } else {
          llvm::Value* dyn_sp = load_reg_arg(s, sp_reg_name_.c_str(), ir);
          llvm::Value* dyn_addr = ir.CreateAdd(dyn_sp, llvm::ConstantInt::get(iptr_ty, slot_off));
          auto* ptr = ir.CreateIntToPtr(dyn_addr, llvm::PointerType::get(*ctx_, kTargetAS));
          args.push_back(ir.CreateLoad(iptr_ty, ptr));
        }
      }
    }

    auto sync_slots = collect_stack_sync_slots(s.st, ptr_args, sp_at_call);
    flush_stack_sync_slots(s.st, sync_slots, ir);

    // Direct LLVM indirect call. The Win64 ABI lowering handles register and stack arguments and
    // keeps the call opaque to the optimizer.
    std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
    auto* fty = llvm::FunctionType::get(iptr_ty, arg_tys, false);
    llvm::Value* fn_ptr = ir.CreateIntToPtr(target_val, llvm::PointerType::get(*ctx_, 0));
    llvm::CallInst* res = ir.CreateCall(fty, fn_ptr, args);
    if (is_tail_sentinel) {
      llvm::BasicBlock* jbb = ir.GetInsertBlock();
      std::string bname = jbb->getName().str();
      uint64_t sid = next_site_id_++;
      res->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
      site_id_to_bname_[sid] = bname;
      JumpIndirectSite tsite;
      tsite.site_id = sid;
      tsite.call = res;
      tsite.target_expr = target_val;
      tsite.bb = jbb;
      tsite.from_nk = nk;
      tsite.st = std::move(pre_call_st);
      tsite.is_tail_call = true;
      indirect_sites_[bname] = std::move(tsite);
    }
    clobber_pointer_memory(s.st, ptr_args, ir, &sync_slots);
    s.mem_ssa_cache.clear();

    const uint64_t clobber_site_id = next_clobber_site_id_++;
    auto mark_sym_reg = [&](const char* rname) {
      auto it = reg_by_name_.find(rname);
      if (it == reg_by_name_.end()) return;
      auto [off, sz] = it->second;
      erase_overlapping_twoval(s.st.reg_twoval, off, sz);
      erase_overlapping_range(s.st.reg_iat_slot, off, sz);
      s.st.reg_known.mark(off, sz, false);
      invalidate_reg_cache(s, off, sz);
      if (sz > 0 && sz <= 16) {
        ir.CreateStore(emit_clobber_reg_value(off, sz, clobber_site_id, ir),
                       ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
      }
    };
    for (const char* vr : volatile_gprs(arch_))
      mark_sym_reg(vr);
    for (const char* fl : kX86CoreStatusFlags)
      mark_sym_reg(fl);

    auto [ret_off, ret_sz] = reg_by_name_.at(ret_reg_name_);
    ir.CreateStore(res, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(ret_off)));
    s.reg_ssa_cache[ret_off] = {ret_sz, res};

    reload_stack_sync_slots(s.st, sync_slots, ir);
    pop_and_continue_after_call(s, nk, res, 0, ir);
  }

  void handle_control_transfer(ExecStep& s, const SymVal& target_sv, bool is_call, const NodeKey& nk,
                               llvm::IRBuilder<>& ir) {
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    VA target = target_sv.cval ? target_sv.cval->getZExtValue() : 0;
    bool has_target = target_sv.cval.has_value();

    if (!has_target) {
      if (target_sv.iat_slot_va) {
        if (auto iit = iat_imports_.find(*target_sv.iat_slot_va); iit != iat_imports_.end()) {
          target = iit->second.synth_va;
          has_target = true;
        }
      }
      if (!has_target) {
        if (const IATImportBinding* iat = resolve_iat_load_target(target_sv.ir)) {
          target = iat->synth_va;
          has_target = true;
        }
      }
    }

    if (!has_target) {
      if (auto fit = opts_.call_boundary.force_succ.find(nk.addr);
          fit != opts_.call_boundary.force_succ.end() && !fit->second.empty()) {
        llvm::BasicBlock* cur_bb = ir.GetInsertBlock();
        std::string base_name = cur_bb->getName().str();
        llvm::BasicBlock* def_bb = llvm::BasicBlock::Create(*ctx_, base_name + ".fswdef", out_fn_);
        node_fork_bbs_[nk].push_back(def_bb);
        llvm::SwitchInst* sw = ir.CreateSwitch(target_sv.ir, def_bb, fit->second.size());
        std::unordered_set<VA> seen_cases;
        for (VA tgt_va : fit->second) {
          if (!seen_cases.insert(tgt_va).second) continue;
          llvm::BasicBlock* case_bb =
              llvm::BasicBlock::Create(*ctx_, base_name + ".fcase_" + std::to_string(tgt_va), out_fn_);
          node_fork_bbs_[nk].push_back(case_bb);
          llvm::IRBuilder<> cb(case_bb);
          SymVal case_sv;
          case_sv.cval = llvm::APInt(ptr_bits_, tgt_va);
          case_sv.ir = llvm::ConstantInt::get(iptr_ty, tgt_va);
          ExecStep cs = s;
          cs.dst_bb = case_bb;
          handle_control_transfer(cs, case_sv, is_call, nk, cb);
          sw->addCase(llvm::ConstantInt::get(iptr_ty, tgt_va), case_bb);
        }
        {
          llvm::IRBuilder<> dfb(def_bb);
          auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
          uint64_t sid = next_site_id_++;
          auto* jty = llvm::FunctionType::get(dfb.getVoidTy(), {iptr_ty, iptr_ty, i64_ty}, false);
          auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
          auto* jcall = dfb.CreateCall(
              jfn, {target_sv.ir, llvm::ConstantInt::get(iptr_ty, nk.addr), llvm::ConstantInt::get(i64_ty, sid)});
          std::string def_bname = def_bb->getName().str();
          jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, def_bname)));
          JumpIndirectSite def_site;
          def_site.site_id = sid;
          def_site.call = jcall;
          def_site.target_expr = target_sv.ir;
          def_site.bb = def_bb;
          def_site.from_nk = nk;
          def_site.st = s.st;
          def_site.is_tail_call = false;
          def_site.is_call_xfer = is_call;
          if (target_sv.twoval) {
            def_site.target_kind = "two_val";
            def_site.two_vals = std::make_pair(target_sv.twoval->v0, target_sv.twoval->v1);
          } else if (target_sv.partial_known_mask != 0) {
            def_site.target_kind = "partial";
          }
          def_site.parent_sw = sw;
          def_site.base_bb_name = base_name;
          def_site.forced_cases = std::move(seen_cases);
          site_id_to_bname_[sid] = def_bname;
          indirect_sites_[def_bname] = std::move(def_site);
          dfb.CreateRet(load_reg_arg(s, ret_reg_name_.c_str(), dfb));
        }
        return;
      }
    }

    CallEffect eff;
    TargetKind kind = classify_target(s.st, has_target, target, /*is_call_or_jmp_out=*/true, eff);

    switch (kind) {
      case TargetKind::SentinelExit: {
        ++rep_.vm_exits;
        llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
        ir.CreateRet(rv);
        break;
      }
      case TargetKind::NoopHelper: {
        // Stack-probing helper like `__chkstk`: preserves all GPRs including RAX!
        llvm::Value* rv = load_reg_arg(s, ret_reg_name_.c_str(), ir);
        pop_and_continue_after_call(s, nk, rv, 0, ir);
        break;
      }
      case TargetKind::ExternalCall: {
        emit_external_call(s, eff, nk, ir);
        break;
      }
      case TargetKind::InternalCode: {
        enqueue_target(nk, target, s.st, ir);
        break;
      }
      case TargetKind::IndirectCall: {
        bool in_disp = in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges);
        if (is_call || (!in_disp && read_reg_u64(s.st, sp_reg_name_).has_value())) {
          // Check if `[RSP]` holds a concrete return address (either `call reg` or VMEXIT `jmp reg`
          // with pushed re-entry stub!)
          auto sp_opt = read_reg_u64(s.st, sp_reg_name_);
          llvm::APInt tos;
          if (sp_opt && read_concrete_mem(*sp_opt, ptr_bytes_, s.st, tos)) {
            VA ret_va = tos.getZExtValue();
            if (ret_va == opts_.sentinel_va || (ret_va >= image_lo_ && ret_va < image_hi_)) {
              emit_indirect_call(s, target_sv.ir, std::max<int>(4, opts_.num_args), nk, ir,
                                 ret_va == opts_.sentinel_va);
              break;
            }
          }
        }
        auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
        uint64_t sid = next_site_id_++;
        auto* jty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty, iptr_ty, i64_ty}, false);
        auto jfn = mod_->getOrInsertFunction("karyo.jump_indirect", jty);
        auto* jcall = ir.CreateCall(
            jfn, {target_sv.ir, llvm::ConstantInt::get(iptr_ty, nk.addr), llvm::ConstantInt::get(i64_ty, sid)});
        llvm::BasicBlock* jbb = ir.GetInsertBlock();
        std::string bname = jbb->getName().str();
        jcall->setMetadata("karyo.site", llvm::MDNode::get(*ctx_, llvm::MDString::get(*ctx_, bname)));
        site_id_to_bname_[sid] = bname;
        JumpIndirectSite site;
        site.site_id = sid;
        site.call = jcall;
        site.target_expr = target_sv.ir;
        site.bb = jbb;
        site.from_nk = nk;
        site.st = s.st;
        site.is_tail_call = false;
        site.is_call_xfer = is_call;
        if (target_sv.twoval) {
          site.target_kind = "two_val";
          site.two_vals = std::make_pair(target_sv.twoval->v0, target_sv.twoval->v1);
        } else if (target_sv.partial_known_mask != 0) {
          site.target_kind = "partial";
        }
        indirect_sites_[bname] = std::move(site);
        ir.CreateRet(load_reg_arg(s, ret_reg_name_.c_str(), ir));
        break;
      }
    }
  }

  void emit_node(const NodeKey& nk) {
    ++rep_.nodes_emitted;
    llvm::BasicBlock* dst_bb = node_bb_[nk];

    for (const auto& old_tk : outgoing_edges_[nk]) {
      incoming_edges_[old_tk].erase(nk);
    }
    outgoing_edges_[nk].clear();

    // Clear previous instructions on `dst_bb` first so its terminator drops any references to
    // intra-node fork blocks before those fork blocks are erased from the function.
    indirect_sites_.erase(dst_bb->getName().str());
    while (!dst_bb->empty()) {
      auto& inst = dst_bb->back();
      if (!inst.getType()->isVoidTy()) {
        inst.replaceAllUsesWith(llvm::PoisonValue::get(inst.getType()));
      }
      inst.eraseFromParent();
    }

    // Erase any intra-node fork blocks owned by a previous emission of `nk`
    if (auto fit = node_fork_bbs_.find(nk); fit != node_fork_bbs_.end()) {
      for (llvm::BasicBlock* fbb : fit->second) {
        indirect_sites_.erase(fbb->getName().str());
        while (!fbb->empty()) {
          auto& inst = fbb->back();
          if (!inst.getType()->isVoidTy()) {
            inst.replaceAllUsesWith(llvm::PoisonValue::get(inst.getType()));
          }
          inst.eraseFromParent();
        }
      }
      for (llvm::BasicBlock* fbb : fit->second) {
        fbb->eraseFromParent();
      }
      fit->second.clear();
    }

    const CachedBlock& blk = get_or_lift_block(nk.addr);
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    if (!blk.valid || blk.insns.empty()) {
      llvm::IRBuilder<> ir(dst_bb);
      ir.CreateRet(llvm::ConstantInt::get(iptr_ty, static_cast<uint64_t>(-1)));
      return;
    }

    const bool track_cf_deps = blk.has_indirect_transfer || (opts_.node_key.vpc_expr && nk.vpc == 0) ||
                               in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges) ||
                               (opts_.max_node_revisits > 0 && opts_.max_concrete_loop_iters > 0);
    ConcreteDeps* cf_deps = track_cf_deps ? &node_cf_deps_[nk] : nullptr;
    if (cf_deps) {
      cf_deps->regs.clear();
      cf_deps->mems.clear();
      cf_deps->had_symbolic_branch = false;
    }
    auto record_reg_dep = [&](uint32_t coff, uint32_t sz) {
      if (!cf_deps) return;
      for (const auto& p : cf_deps->regs) {
        if (p.first == coff && p.second == sz) return;
      }
      cf_deps->regs.emplace_back(coff, sz);
    };
    auto record_mem_dep = [&](VA va, uint32_t sz) {
      if (!cf_deps) return;
      for (const auto& p : cf_deps->mems) {
        if (p.first == va && p.second == sz) return;
      }
      cf_deps->mems.emplace_back(va, sz);
    };

    std::vector<ExecStep> stack;
    {
      ExecStep s0;
      s0.insn_idx = 0;
      s0.op_idx = 0;
      s0.dst_bb = dst_bb;
      s0.st = node_entry_state_[nk];
      stack.push_back(std::move(s0));
    }

    while (!stack.empty()) {
      ExecStep s = std::move(stack.back());
      stack.pop_back();
      llvm::IRBuilder<> ir(s.dst_bb);

      auto coerce_sv = [&](const SymVal& sv, unsigned dst_bits) -> SymVal {
        if (sv.cval) {
          llvm::APInt c = *sv.cval;
          if (c.getBitWidth() < dst_bits) c = c.zext(dst_bits);
          else if (c.getBitWidth() > dst_bits) c = c.trunc(dst_bits);
          return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
        }
        if (sv.twoval && dst_bits <= 64) {
          uint64_t r0 = twoval_mask(sv.twoval->val_for(false), dst_bits);
          uint64_t r1 = twoval_mask(sv.twoval->val_for(true), dst_bits);
          if (r0 == r1) {
            llvm::APInt c(dst_bits, r0);
            return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
          }
        }
        unsigned sb = sv.ir->getType()->getIntegerBitWidth();
        uint16_t pmask = 0;
        std::array<uint8_t, 16> pbytes{};
        if ((dst_bits % 8) == 0 && (sb % 8) == 0) {
          unsigned dst_bytes = dst_bits / 8;
          unsigned src_bytes = sb / 8;
          unsigned lim = std::min<unsigned>(dst_bytes, 16);
          for (unsigned b = 0; b < lim; ++b) {
            if (b < src_bytes) {
              if (b < 16 && ((sv.partial_known_mask >> b) & 1u)) {
                pmask |= static_cast<uint16_t>(1u << b);
                pbytes[b] = sv.partial_bytes[b];
              }
            } else {
              pmask |= static_cast<uint16_t>(1u << b);
              pbytes[b] = 0;
            }
          }
          if (dst_bytes > 0 && dst_bytes <= 16) {
            uint16_t full_mask = (dst_bytes == 16) ? 0xFFFFu : static_cast<uint16_t>((1u << dst_bytes) - 1u);
            if (pmask == full_mask) {
              llvm::APInt c = load_le_apint(pbytes.data(), dst_bytes);
              return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
            }
          }
        }
        llvm::Value* v = coerce_pcode_int(ir, sv.ir, dst_bits);
        std::optional<TwoVal> tv;
        if (sv.twoval && dst_bits <= 64) {
          tv = make_twoval_opt(sv.twoval->val_for(false), sv.twoval->val_for(true), dst_bits, sv.twoval->origin_id);
        }
        std::optional<VA> iat_slot = (dst_bits == ptr_bits_) ? sv.iat_slot_va : std::nullopt;
        return SymVal{v, std::nullopt, tv, pmask, pbytes, iat_slot};
      };

      auto mem_load = [&](const SymVal& addr_sv, uint32_t sz) -> SymVal {
        unsigned bits = sz * 8;
        auto* ty = llvm::Type::getIntNTy(*ctx_, bits);
        uint16_t pmask = 0;
        std::array<uint8_t, 16> pbytes{};
        if (addr_sv.cval) {
          VA va = addr_sv.cval->getZExtValue();
          // Preserve data loads from PE IAT slots (`mov rax, [__imp_Foo]`) as runtime loads
          // rather than folding them into Karyo's synthetic `0x7DF00xxx` stub addresses; still
          // resolve direct `call [__imp_Foo]` / `jmp [__imp_Foo]` instructions to the import.
          bool is_iat_data_load = (sz == ptr_bytes_ && iat_imports_.contains(va) &&
                                   !blk.insns[s.insn_idx].dis.is_call && !blk.insns[s.insn_idx].dis.is_branch);
          llvm::APInt cv;
          if (!is_iat_data_load && read_concrete_mem(va, sz, s.st, cv)) {
            record_mem_dep(va, sz);
            return SymVal{llvm::ConstantInt::get(*ctx_, cv), cv};
          }
          std::optional<VA> iat_slot;
          if (sz == ptr_bytes_ && iat_imports_.contains(va)) {
            iat_slot = va;
          } else if (!is_iat_data_load && sz == ptr_bytes_) {
            if (auto iit = s.st.mem_iat_slot.find(va); iit != s.st.mem_iat_slot.end() && iit->second.first == sz) {
              iat_slot = iit->second.second;
            }
          }
          if (!is_iat_data_load && sz <= 16) {
            read_partial_concrete_mem(va, sz, s.st, pmask, pbytes);
            if (pmask != 0) {
              uint32_t b = 0;
              while (b < sz) {
                if (!((pmask >> b) & 1u)) {
                  ++b;
                  continue;
                }
                uint32_t run = 1;
                while (b + run < sz && ((pmask >> (b + run)) & 1u))
                  ++run;
                record_mem_dep(va + b, run);
                b += run;
              }
            }
          }
          std::optional<TwoVal> recon_tv;
          if (!is_iat_data_load && sz <= 8) {
            TwoValReconResult recon = reconstruct_twoval_bytes(va, sz, pmask, pbytes, s.st.mem_twoval);
            if (recon.kind == TwoValReconKind::Concrete) {
              llvm::APInt c(bits, recon.concrete);
              return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
            }
            if (recon.kind == TwoValReconKind::TwoVal) {
              recon_tv = recon.tv;
            }
          }
          if (!is_iat_data_load) {
            if (auto cit = s.mem_ssa_cache.find(va); cit != s.mem_ssa_cache.end() && cit->second.first >= sz) {
              llvm::Value* cached = cit->second.second;
              if (cached->getType() != ty) cached = ir.CreateTrunc(cached, ty);
              return SymVal{cached, std::nullopt, recon_tv, pmask, pbytes, iat_slot};
            }
          }
          // Caller stack argument (`[entry_rsp + 0x28..]` on x64, `[entry_esp + 4..]` on x86)
          VA caller_lo = opts_.stack_top + (arch_ == Arch::X86_64 ? 0x28ULL : 0x04ULL);
          VA caller_hi = opts_.stack_top + 0x200ULL;
          if (opts_.fresh_stack && va >= caller_lo && va + sz <= caller_hi) {
            llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(mod_, llvm::Intrinsic::addressofreturnaddress,
                                                                      {llvm::PointerType::get(*ctx_, 0)});
            llvm::Value* base_p = ir.CreateCall(fn_aora, {});
            llvm::Value* base_i = ir.CreatePtrToInt(base_p, iptr_ty);
            llvm::Value* arg_i = ir.CreateAdd(base_i, llvm::ConstantInt::get(iptr_ty, va - opts_.stack_top));
            llvm::Value* arg_p = ir.CreateIntToPtr(arg_i, llvm::PointerType::get(*ctx_, 0));
            return SymVal{ir.CreateLoad(ty, arg_p), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
          }
          // TEB segment load (`gs:[off]` on x64, `fs:[off]` on x86)
          if (opts_.teb_base != 0 && va >= opts_.teb_base && va + sz <= opts_.teb_base + 0x2000) {
            unsigned seg_as = (arch_ == Arch::X86_64) ? kX64GsAS : kX86FsAS;
            auto* seg_ptr = ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, va - opts_.teb_base),
                                              llvm::PointerType::get(*ctx_, seg_as));
            return SymVal{
                ir.CreateAlignedLoad(ty, seg_ptr, llvm::Align(1)), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
          }
          int aidx = find_arena_index(va, sz);
          if (aidx >= 0) {
            uint64_t rel = va - arenas_[aidx].base_va;
            auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
            return SymVal{ir.CreateLoad(ty, gep), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
          }
          llvm::Value* ptr = ir.CreateIntToPtr(addr_sv.ir, llvm::PointerType::get(*ctx_, kTargetAS));
          return SymVal{ir.CreateLoad(ty, ptr), std::nullopt, recon_tv, pmask, pbytes, iat_slot};
        }
        llvm::Value* ptr = ir.CreateIntToPtr(addr_sv.ir, llvm::PointerType::get(*ctx_, kTargetAS));
        return SymVal{ir.CreateLoad(ty, ptr), std::nullopt, std::nullopt, pmask, pbytes};
      };

      auto mem_store = [&](const SymVal& addr_sv, const SymVal& val_sv, uint32_t sz) {
        if (opts_.fresh_stack && !s.st.stack_addr_escaped) {
          bool val_is_stk = false;
          if (val_sv.cval) {
            val_is_stk = (sz == ptr_bytes_ && val_sv.cval->getBitWidth() <= 64 &&
                          is_local_stack_va(val_sv.cval->getZExtValue()));
          } else if (sz >= ptr_bytes_) {
            val_is_stk = may_alias_local_stack(val_sv.ir, s.st);
          }
          if (val_is_stk) {
            bool concrete_to_local_stack =
                addr_sv.cval && val_sv.cval && is_local_stack_va(addr_sv.cval->getZExtValue());
            if (!concrete_to_local_stack) {
              s.st.stack_addr_escaped = true;
            }
          }
        }
        if (addr_sv.cval) {
          VA va = addr_sv.cval->getZExtValue();
          erase_overlapping_twoval(s.st.mem_twoval, va, sz);
          erase_overlapping_range(s.st.mem_iat_slot, va, sz);
          invalidate_mem_cache(s, va, sz);
          if (val_sv.cval) {
            for (uint32_t b = 0; b < sz; ++b) {
              uint8_t byte_v = static_cast<uint8_t>(val_sv.cval->lshr(b * 8).trunc(8).getZExtValue());
              s.st.mem_ov.set(va + b, byte_v);
            }
          } else {
            for (uint32_t b = 0; b < sz; ++b) {
              if (b < 16 && ((val_sv.partial_known_mask >> b) & 1u)) {
                s.st.mem_ov.set(va + b, val_sv.partial_bytes[b]);
              } else {
                s.st.mem_ov.set(va + b, SymMemOverlay::kDirtySym);
              }
            }
            s.mem_ssa_cache[va] = {sz, val_sv.ir};
            if (val_sv.twoval && sz <= 8) {
              s.st.mem_twoval[va] = {sz, *val_sv.twoval};
            }
            if (val_sv.iat_slot_va && sz == ptr_bytes_) {
              s.st.mem_iat_slot[va] = {sz, *val_sv.iat_slot_va};
            }
          }
          if (opts_.teb_base != 0 && va >= opts_.teb_base && va + sz <= opts_.teb_base + 0x2000) {
            unsigned seg_as = (arch_ == Arch::X86_64) ? kX64GsAS : kX86FsAS;
            auto* seg_ptr = ir.CreateIntToPtr(llvm::ConstantInt::get(iptr_ty, va - opts_.teb_base),
                                              llvm::PointerType::get(*ctx_, seg_as));
            ir.CreateAlignedStore(val_sv.ir, seg_ptr, llvm::Align(1));
            return;
          }
          if (opts_.fresh_stack && opts_.symbolic_caller_stack_args) {
            VA caller_lo = opts_.stack_top + ((arch_ == Arch::X86_64) ? 0x28ULL : 0x04ULL);
            VA caller_hi = opts_.stack_top + 0x200ULL;
            if (va >= caller_lo && va + sz <= caller_hi) {
              llvm::Function* fn_aora = llvm::Intrinsic::getDeclaration(mod_, llvm::Intrinsic::addressofreturnaddress,
                                                                        {llvm::PointerType::get(*ctx_, 0)});
              llvm::Value* sp_base = ir.CreatePtrToInt(ir.CreateCall(fn_aora, {}), iptr_ty);
              llvm::Value* arg_addr = ir.CreateAdd(sp_base, llvm::ConstantInt::get(iptr_ty, va - opts_.stack_top));
              llvm::Value* arg_ptr = ir.CreateIntToPtr(arg_addr, llvm::PointerType::get(*ctx_, 0));
              ir.CreateAlignedStore(val_sv.ir, arg_ptr, llvm::Align(1));
              return;
            }
          }
          int aidx = find_arena_index(va, sz);
          if (aidx >= 0) {
            uint64_t rel = va - arenas_[aidx].base_va;
            auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), arena_allocas_[aidx], ir.getInt64(rel));
            ir.CreateStore(val_sv.ir, gep);
            return;
          }
        } else {
          s.st.mem_twoval.clear();
          s.st.mem_iat_slot.clear();
          s.mem_ssa_cache.clear();
          bool alias_stack = may_alias_local_stack(addr_sv.ir, s.st);
          invalidate_non_arena_mem_ov(s.st, alias_stack);
          if (opts_.symbolic_store_invalidates_writable) {
            invalidate_writable_image(s.st);
          }
        }
        llvm::Value* ptr = ir.CreateIntToPtr(addr_sv.ir, llvm::PointerType::get(*ctx_, kTargetAS));
        ir.CreateStore(val_sv.ir, ptr);
      };

      auto read_vn = [&](const PCodeVarnode& vn) -> SymVal {
        unsigned bits = vn.size * 8;
        auto* ty = llvm::Type::getIntNTy(*ctx_, bits);
        switch (vn.space) {
          case VarnodeSpace::Const: {
            llvm::APInt c(bits, vn.offset);
            return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
          }
          case VarnodeSpace::Unique: {
            uint64_t key = (vn.offset << 8) | (vn.size & 0xFF);
            auto it = s.uniques.find(key);
            if (it != s.uniques.end()) return coerce_sv(it->second, bits);
            llvm::Value* opaque =
                emit_clobber_reg_value(static_cast<uint32_t>(vn.offset), vn.size, next_clobber_site_id_++, ir);
            return SymVal{opaque, std::nullopt};
          }
          case VarnodeSpace::Register: {
            uint32_t coff = resolve_reg_compact_off(vn.offset, vn.size);
            if (s.st.reg_known.known(coff, vn.size)) {
              record_reg_dep(coff, vn.size);
              llvm::APInt c = load_le_apint(s.st.regs.data() + coff, vn.size);
              return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
            }
            uint16_t pmask = 0;
            std::array<uint8_t, 16> pbytes{};
            if (vn.size <= 16) {
              for (uint32_t b = 0; b < vn.size; ++b) {
                if (s.st.reg_known.known(coff + b, 1)) {
                  pmask |= static_cast<uint16_t>(1u << b);
                  pbytes[b] = s.st.regs[coff + b];
                }
              }
              if (pmask != 0) {
                uint32_t b = 0;
                while (b < vn.size) {
                  if (!((pmask >> b) & 1u)) {
                    ++b;
                    continue;
                  }
                  uint32_t run = 1;
                  while (b + run < vn.size && ((pmask >> (b + run)) & 1u))
                    ++run;
                  record_reg_dep(coff + b, run);
                  b += run;
                }
              }
            }
            std::optional<TwoVal> tv;
            if (vn.size <= 8) {
              TwoValReconResult recon = reconstruct_twoval_bytes(coff, vn.size, pmask, pbytes, s.st.reg_twoval);
              if (recon.kind == TwoValReconKind::Concrete) {
                llvm::APInt c(bits, recon.concrete);
                return SymVal{llvm::ConstantInt::get(*ctx_, c), c};
              }
              if (recon.kind == TwoValReconKind::TwoVal) {
                tv = recon.tv;
              }
            }
            std::optional<VA> iat_slot;
            if (vn.size == ptr_bytes_) {
              if (auto iit = s.st.reg_iat_slot.find(coff);
                  iit != s.st.reg_iat_slot.end() && iit->second.first == vn.size) {
                iat_slot = iit->second.second;
              }
            }
            auto cit = s.reg_ssa_cache.find(coff);
            if (cit != s.reg_ssa_cache.end() && cit->second.first >= vn.size) {
              llvm::Value* cached = cit->second.second;
              if (cached->getType() != ty) cached = ir.CreateTrunc(cached, ty);
              return SymVal{cached, std::nullopt, tv, pmask, pbytes, iat_slot};
            }
            auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(coff));
            llvm::Value* ld = ir.CreateLoad(ty, gep);
            s.reg_ssa_cache[coff] = {vn.size, ld};
            return SymVal{ld, std::nullopt, tv, pmask, pbytes, iat_slot};
          }
          case VarnodeSpace::Ram: {
            llvm::APInt addr_ap(ptr_bits_, vn.offset);
            SymVal asv{llvm::ConstantInt::get(*ctx_, addr_ap), addr_ap};
            return mem_load(asv, vn.size);
          }
          default: {
            llvm::APInt z(bits, 0);
            return SymVal{llvm::ConstantInt::get(*ctx_, z), z};
          }
        }
      };

      auto write_vn = [&](const PCodeVarnode& vn, const SymVal& raw_sv) {
        SymVal sv = coerce_sv(raw_sv, vn.size * 8);
        switch (vn.space) {
          case VarnodeSpace::Unique: {
            uint64_t key = (vn.offset << 8) | (vn.size & 0xFF);
            s.uniques[key] = sv;
            break;
          }
          case VarnodeSpace::Register: {
            uint32_t coff = resolve_reg_compact_off(vn.offset, vn.size);
            erase_overlapping_twoval(s.st.reg_twoval, coff, vn.size);
            erase_overlapping_range(s.st.reg_iat_slot, coff, vn.size);
            if (sv.cval) {
              store_le_apint(s.st.regs.data() + coff, *sv.cval, vn.size);
              s.st.reg_known.mark(coff, vn.size, true);
              if (opts_.fresh_stack) {
                bool is_stk = (vn.size == ptr_bytes_ && sv.cval->getBitWidth() <= 64 &&
                               is_local_stack_va(sv.cval->getZExtValue()));
                s.st.reg_stack_taint.mark(coff, vn.size, is_stk);
              }
            } else {
              for (uint32_t b = 0; b < vn.size; ++b) {
                if (b < 16 && ((sv.partial_known_mask >> b) & 1u)) {
                  s.st.regs[coff + b] = sv.partial_bytes[b];
                  s.st.reg_known.mark(coff + b, 1, true);
                } else {
                  s.st.reg_known.mark(coff + b, 1, false);
                }
              }
              if (opts_.fresh_stack) {
                bool is_stk = (vn.size >= ptr_bytes_) && may_alias_local_stack(sv.ir, s.st);
                s.st.reg_stack_taint.mark(coff, vn.size, is_stk);
              }
              if (sv.twoval && vn.size <= 8) {
                s.st.reg_twoval[coff] = {vn.size, *sv.twoval};
              }
              if (sv.iat_slot_va && vn.size == ptr_bytes_) {
                s.st.reg_iat_slot[coff] = {vn.size, *sv.iat_slot_va};
              }
            }
            invalidate_reg_cache(s, coff, vn.size);
            s.reg_ssa_cache[coff] = {vn.size, sv.ir};
            auto idx_rip = reg_by_name_.find(ip_reg_name(arch_));
            if (idx_rip == reg_by_name_.end() || coff != idx_rip->second.first) {
              auto* gep = ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(coff));
              ir.CreateStore(sv.ir, gep);
            }
            // Apply shared sub-register write policy (x86-64 32-bit GPR writes zero-extend to 64 bits).
            const bool is_gpr64_base = gpr64_compact_offs_.contains(coff);
            const SubRegWritePlan wr_plan =
                plan_subreg_write(arch_, is_gpr64_base, is_gpr64_base ? 8u : vn.size, 0u, vn.size);
            if (wr_plan.policy == SubRegWritePolicy::ZeroExtendFull) {
              const uint32_t hi_off = coff + wr_plan.zero_hi_byte_offset;
              const uint32_t hi_sz = wr_plan.zero_hi_bytes;
              std::memset(s.st.regs.data() + hi_off, 0, hi_sz);
              s.st.reg_known.mark(hi_off, hi_sz, true);
              if (opts_.fresh_stack) s.st.reg_stack_taint.mark(hi_off, hi_sz, false);
              erase_overlapping_twoval(s.st.reg_twoval, hi_off, hi_sz);
              erase_overlapping_range(s.st.reg_iat_slot, hi_off, hi_sz);
              if (!sv.cval && sv.twoval) {
                s.st.reg_twoval[coff] = {wr_plan.parent_bytes, TwoVal{sv.twoval->v0, sv.twoval->v1, 64,
                                                                      sv.twoval->origin_id, sv.twoval->inverted}};
              }
              invalidate_reg_cache(s, hi_off, hi_sz);
              auto* gep_hi = ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(hi_off));
              ir.CreateStore(llvm::ConstantInt::get(llvm::Type::getIntNTy(*ctx_, hi_sz * 8), 0), gep_hi);
            }
            break;
          }
          case VarnodeSpace::Ram: {
            llvm::APInt addr_ap(ptr_bits_, vn.offset);
            SymVal asv{llvm::ConstantInt::get(*ctx_, addr_ap), addr_ap};
            mem_store(asv, sv, vn.size);
            break;
          }
          default:
            break;
        }
      };

      bool forked_or_terminated = false;

      for (; s.insn_idx < blk.insns.size() && !forked_or_terminated; ++s.insn_idx, s.op_idx = 0) {
        if (s.op_idx == 0) {
          s.intra_forks_in_insn = 0;
          s.intra_back_edges = 0;
        }
        const CachedInsn& cinsn = blk.insns[s.insn_idx];
        VA insn_next_va = cinsn.dis.va + cinsn.dis.length;
        bool has_more_insns = (s.insn_idx + 1 < blk.insns.size());

        if (s.op_idx == 0) {
          s.uniques.clear();
        }

        if (cinsn.special == SpecialInsnKind::Trap) {
          ir.CreateRet(llvm::ConstantInt::get(iptr_ty, 0));
          forked_or_terminated = true;
          break;
        }

        if (cinsn.special == SpecialInsnKind::FastFail) {
          ++rep_.fastfails;
          llvm::Value* code_v = load_reg_arg(s, arch_ == Arch::X86_64 ? "RCX" : "ECX", ir);
          auto* ff_ty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty}, false);
          auto ff_fn = mod_->getOrInsertFunction("karyo.intrinsic.fastfail", ff_ty);
          if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ff_fn.getCallee())) {
            fdecl->setDoesNotReturn();
            fdecl->setDoesNotThrow();
          }
          auto* ff_call = ir.CreateCall(ff_fn, {code_v});
          ff_call->setDoesNotReturn();
          ir.CreateUnreachable();
          forked_or_terminated = true;
          break;
        }

        if (cinsn.special == SpecialInsnKind::Cpuid) {
          auto* i32_ty = ir.getInt32Ty();
          auto* ret_ty = llvm::StructType::get(*ctx_, {i32_ty, i32_ty, i32_ty, i32_ty});
          auto* fn_ty = llvm::FunctionType::get(ret_ty, {i32_ty, i32_ty}, false);
          auto cpuid_fn = mod_->getOrInsertFunction("karyo.x86.cpuid", fn_ty);

          auto load_low32 = [&](const char* rname) -> llvm::Value* {
            auto [off, _] = reg_by_name_.at(rname);
            if (s.st.reg_known.known(off, 4)) {
              return llvm::ConstantInt::get(*ctx_, load_le_apint(s.st.regs.data() + off, 4));
            }
            return ir.CreateLoad(i32_ty, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
          };
          auto store_zext32 = [&](const char* rname, llvm::Value* v32) {
            auto [off, sz] = reg_by_name_.at(rname);
            erase_overlapping_twoval(s.st.reg_twoval, off, sz);
            erase_overlapping_range(s.st.reg_iat_slot, off, sz);
            s.st.reg_known.mark(off, sz, false);
            invalidate_reg_cache(s, off, sz);
            llvm::Value* ext = (sz == 8) ? ir.CreateZExt(v32, ir.getInt64Ty()) : v32;
            s.reg_ssa_cache[off] = {sz, ext};
            ir.CreateStore(ext, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
          };

          llvm::Value* res = ir.CreateCall(cpuid_fn, {load_low32(arch_ == Arch::X86_64 ? "RAX" : "EAX"),
                                                      load_low32(arch_ == Arch::X86_64 ? "RCX" : "ECX")});
          store_zext32(arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateExtractValue(res, 0));
          store_zext32(arch_ == Arch::X86_64 ? "RBX" : "EBX", ir.CreateExtractValue(res, 1));
          store_zext32(arch_ == Arch::X86_64 ? "RCX" : "ECX", ir.CreateExtractValue(res, 2));
          store_zext32(arch_ == Arch::X86_64 ? "RDX" : "EDX", ir.CreateExtractValue(res, 3));
          continue;
        }

        if (cinsn.special == SpecialInsnKind::Rdtsc || cinsn.special == SpecialInsnKind::Rdtscp) {
          auto store_zext32 = [&](const char* rname, llvm::Value* v32) {
            auto [off, sz] = reg_by_name_.at(rname);
            erase_overlapping_twoval(s.st.reg_twoval, off, sz);
            erase_overlapping_range(s.st.reg_iat_slot, off, sz);
            s.st.reg_known.mark(off, sz, false);
            invalidate_reg_cache(s, off, sz);
            llvm::Value* ext = (sz == 8) ? ir.CreateZExt(v32, ir.getInt64Ty()) : v32;
            s.reg_ssa_cache[off] = {sz, ext};
            ir.CreateStore(ext, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
          };
          if (cinsn.special == SpecialInsnKind::Rdtsc) {
            auto* fn_ty = llvm::FunctionType::get(ir.getInt64Ty(), {}, false);
            auto tsc_fn = mod_->getOrInsertFunction("karyo.x86.rdtsc", fn_ty);
            llvm::Value* tsc = ir.CreateCall(tsc_fn, {});
            store_zext32(arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateTrunc(tsc, ir.getInt32Ty()));
            store_zext32(arch_ == Arch::X86_64 ? "RDX" : "EDX",
                         ir.CreateTrunc(ir.CreateLShr(tsc, 32), ir.getInt32Ty()));
          } else {
            auto* i32_ty = ir.getInt32Ty();
            auto* ret_ty = llvm::StructType::get(*ctx_, {i32_ty, i32_ty, i32_ty});
            auto* fn_ty = llvm::FunctionType::get(ret_ty, {}, false);
            auto tscp_fn = mod_->getOrInsertFunction("karyo.x86.rdtscp", fn_ty);
            llvm::Value* res = ir.CreateCall(tscp_fn, {});
            store_zext32(arch_ == Arch::X86_64 ? "RAX" : "EAX", ir.CreateExtractValue(res, 0));
            store_zext32(arch_ == Arch::X86_64 ? "RDX" : "EDX", ir.CreateExtractValue(res, 1));
            store_zext32(arch_ == Arch::X86_64 ? "RCX" : "ECX", ir.CreateExtractValue(res, 2));
          }
          continue;
        }

        if (cinsn.special == SpecialInsnKind::SysInsn) {
          auto* fn_ty = llvm::FunctionType::get(iptr_ty, {iptr_ty}, false);
          auto sys_fn = mod_->getOrInsertFunction("karyo.x86.sys_insn", fn_ty);
          ir.CreateCall(sys_fn, {llvm::ConstantInt::get(iptr_ty, cinsn.dis.va)});
          s.mem_ssa_cache.clear();
          s.st.mem_twoval.clear();
          s.st.mem_iat_slot.clear();
          invalidate_writable_image(s.st);
          const uint64_t clobber_site_id = next_clobber_site_id_++;
          for (const auto& opnd : cinsn.dis.operands) {
            if (opnd.type == "reg" && (opnd.access == "write" || opnd.access == "readwrite")) {
              std::string rname = to_upper_ascii(opnd.reg);
              if (rname == "RFLAGS" || rname == "EFLAGS" || rname == "FLAGS") {
                for (const char* fl : kX86CoreStatusFlags) {
                  auto fit = reg_by_name_.find(fl);
                  if (fit == reg_by_name_.end()) continue;
                  auto [foff, fsz] = fit->second;
                  erase_overlapping_twoval(s.st.reg_twoval, foff, fsz);
                  s.st.reg_known.mark(foff, fsz, false);
                  invalidate_reg_cache(s, foff, fsz);
                  llvm::Value* fval = emit_clobber_reg_value(foff, fsz, clobber_site_id, ir);
                  s.reg_ssa_cache[foff] = {fsz, fval};
                  ir.CreateStore(fval, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(foff)));
                }
                continue;
              }
              auto rit = reg_by_name_.find(rname);
              if (rit != reg_by_name_.end()) {
                auto [off, sz] = rit->second;
                if (arch_ == Arch::X86_64 && sz == 4 && gpr64_compact_offs_.contains(off)) {
                  // 32-bit GPR writes in x86-64 zero-extend into the full 64-bit register.
                  erase_overlapping_twoval(s.st.reg_twoval, off, 8);
                  erase_overlapping_range(s.st.reg_iat_slot, off, 8);
                  s.st.reg_known.mark(off, 8, false);
                  invalidate_reg_cache(s, off, 8);
                  llvm::Value* lo32 = emit_clobber_reg_value(off, 4, next_clobber_site_id_++, ir);
                  llvm::Value* ext64 = ir.CreateZExt(lo32, ir.getInt64Ty());
                  s.reg_ssa_cache[off] = {8, ext64};
                  ir.CreateStore(ext64, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
                } else {
                  erase_overlapping_twoval(s.st.reg_twoval, off, sz);
                  erase_overlapping_range(s.st.reg_iat_slot, off, sz);
                  s.st.reg_known.mark(off, sz, false);
                  invalidate_reg_cache(s, off, sz);
                  if (sz > 0 && sz <= 16) {
                    llvm::Value* val = emit_clobber_reg_value(off, sz, next_clobber_site_id_++, ir);
                    s.reg_ssa_cache[off] = {sz, val};
                    ir.CreateStore(val, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off)));
                  } else if (sz > 16) {
                    for (uint32_t c = 0; c < sz; c += 16) {
                      uint32_t chunk = std::min<uint32_t>(16, sz - c);
                      llvm::Value* val = emit_clobber_reg_value(off + c, chunk, next_clobber_site_id_++, ir);
                      ir.CreateStore(val, ir.CreateInBoundsGEP(ir.getInt8Ty(), out_regs_, ir.getInt64(off + c)));
                    }
                  }
                }
              }
            }
          }
          continue;
        }

        const auto& ops = cinsn.pcode.ops;
        for (; s.op_idx < ops.size(); ++s.op_idx) {
          const PCodeOp& op = ops[s.op_idx];
          auto opc = static_cast<ghidra::OpCode>(op.opcode);

          auto read_rhs = [&](const SymVal& lhs) -> SymVal {
            return op.inputs[1] == op.inputs[0] ? lhs : read_vn(op.inputs[1]);
          };

          auto open_twoval_origin = [&](ExecStep& step, VA pc, uint32_t op_idx) -> uint64_t {
            auto [it, inserted] = twoval_site_origins_.emplace(std::make_pair(pc, op_idx), next_twoval_origin_id_);
            if (inserted) ++next_twoval_origin_id_;
            const uint64_t oid = it->second;
            for (auto& [off, ent] : step.st.reg_twoval) {
              if (ent.second.origin_id == oid) ent.second = ent.second.strip_origin();
            }
            for (auto& [va, ent] : step.st.mem_twoval) {
              if (ent.second.origin_id == oid) ent.second = ent.second.strip_origin();
            }
            for (auto& [ukey, sv] : step.uniques) {
              if (sv.twoval && sv.twoval->origin_id == oid) sv.twoval = sv.twoval->strip_origin();
            }
            return oid;
          };

          auto pin_twoval_origin = [&](ExecStep& fs, llvm::BasicBlock* bb, uint64_t oid, bool outcome) {
            if (oid == 0) return;
            llvm::IRBuilder<> pir(bb);
            auto idx_rip = reg_by_name_.find(ip_reg_name(arch_));

            std::vector<std::tuple<uint32_t, uint32_t, TwoVal>> reg_pins;
            for (auto it = fs.st.reg_twoval.begin(); it != fs.st.reg_twoval.end();) {
              if (it->second.second.origin_id == oid) {
                reg_pins.emplace_back(it->first, it->second.first, it->second.second);
                it = fs.st.reg_twoval.erase(it);
              } else {
                ++it;
              }
            }
            for (const auto& [coff, sz, tv] : reg_pins) {
              uint64_t c = tv.val_for(outcome);
              llvm::APInt cv(sz * 8, c);
              store_le_apint(fs.st.regs.data() + coff, cv, sz);
              fs.st.reg_known.mark(coff, sz, true);
              if (opts_.fresh_stack) {
                bool is_stk = (sz == ptr_bytes_ && is_local_stack_va(c));
                fs.st.reg_stack_taint.mark(coff, sz, is_stk);
              }
              invalidate_reg_cache(fs, coff, sz);
              if (idx_rip == reg_by_name_.end() || coff != idx_rip->second.first) {
                auto* gep = pir.CreateInBoundsGEP(pir.getInt8Ty(), out_regs_, pir.getInt64(coff));
                pir.CreateStore(llvm::ConstantInt::get(*ctx_, cv), gep);
              }
            }

            std::vector<std::tuple<VA, uint32_t, TwoVal>> mem_pins;
            for (auto it = fs.st.mem_twoval.begin(); it != fs.st.mem_twoval.end();) {
              if (it->second.second.origin_id == oid) {
                mem_pins.emplace_back(it->first, it->second.first, it->second.second);
                it = fs.st.mem_twoval.erase(it);
              } else {
                ++it;
              }
            }
            for (const auto& [va, sz, tv] : mem_pins) {
              uint64_t c = tv.val_for(outcome);
              for (uint32_t b = 0; b < sz; ++b) {
                fs.st.mem_ov.set(va + b, static_cast<uint8_t>((c >> (b * 8)) & 0xFFULL));
              }
              invalidate_mem_cache(fs, va, sz);
            }

            for (auto& [ukey, sv] : fs.uniques) {
              if (!sv.cval && sv.twoval && sv.twoval->origin_id == oid) {
                unsigned bw = sv.ir->getType()->getIntegerBitWidth();
                llvm::APInt cv(bw, sv.twoval->val_for(outcome));
                sv = SymVal{llvm::ConstantInt::get(*ctx_, cv), cv};
              }
            }
          };

          auto eval_bin = [&](auto ap_fn) {
            SymVal a = read_vn(op.inputs[0]);
            unsigned bw = a.ir->getType()->getIntegerBitWidth();
            SymVal b = coerce_sv(read_rhs(a), bw);
            if (a.cval && b.cval) {
              llvm::APInt r = ap_fn(*a.cval, *b.cval);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              return;
            }
            if ((opc == ghidra::CPUI_INT_XOR || opc == ghidra::CPUI_INT_SUB) && a.ir == b.ir) {
              llvm::APInt z(bw, 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
              return;
            }
            // Sound absorbing & identity algebraic folds so dead/cancelled symbolic values
            // (e.g. `0 & sym_CF`, `sym | ~0`, `0 * sym`, `sym + 0`) stay concrete instead of
            // polluting downstream registers, flags, and memory addresses.
            if (opc == ghidra::CPUI_INT_AND) {
              if ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero())) {
                llvm::APInt z(bw, 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
                return;
              }
              if ((a.cval && a.cval->isAllOnes()) || a.ir == b.ir) {
                write_vn(*op.output, b);
                return;
              }
              if (b.cval && b.cval->isAllOnes()) {
                write_vn(*op.output, a);
                return;
              }
            } else if (opc == ghidra::CPUI_INT_OR) {
              if ((a.cval && a.cval->isAllOnes()) || (b.cval && b.cval->isAllOnes())) {
                llvm::APInt ones = llvm::APInt::getAllOnes(bw);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, ones), ones});
                return;
              }
              if ((a.cval && a.cval->isZero()) || a.ir == b.ir) {
                write_vn(*op.output, b);
                return;
              }
              if (b.cval && b.cval->isZero()) {
                write_vn(*op.output, a);
                return;
              }
            } else if (opc == ghidra::CPUI_INT_MULT) {
              if ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero())) {
                llvm::APInt z(bw, 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
                return;
              }
              if (a.cval && a.cval->isOne()) {
                write_vn(*op.output, b);
                return;
              }
              if (b.cval && b.cval->isOne()) {
                write_vn(*op.output, a);
                return;
              }
            } else if (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_XOR) {
              if (a.cval && a.cval->isZero()) {
                write_vn(*op.output, b);
                return;
              }
              if (b.cval && b.cval->isZero()) {
                write_vn(*op.output, a);
                return;
              }
            } else if (opc == ghidra::CPUI_INT_SUB) {
              if (b.cval && b.cval->isZero()) {
                write_vn(*op.output, a);
                return;
              }
            }
            // TwoVal propagation through binary operations (correlated origin-tracking abstract domain)
            std::optional<TwoVal> out_tv;
            if (bw <= 64) {
              bool collapsed = false;
              llvm::APInt collapsed_val(bw, 0);
              auto eval_tv_pair = [&](const llvm::APInt& x0, const llvm::APInt& y0, const llvm::APInt& x1,
                                      const llvm::APInt& y1, uint64_t oid) {
                llvm::APInt r0 = ap_fn(x0, y0);
                llvm::APInt r1 = ap_fn(x1, y1);
                if (r0 == r1) {
                  collapsed = true;
                  collapsed_val = r0;
                } else {
                  out_tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, oid);
                }
              };
              if (a.twoval && b.cval) {
                eval_tv_pair(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval,
                             llvm::APInt(bw, a.twoval->val_for(true)), *b.cval, a.twoval->origin_id);
              } else if (a.cval && b.twoval) {
                eval_tv_pair(*a.cval, llvm::APInt(bw, b.twoval->val_for(false)), *a.cval,
                             llvm::APInt(bw, b.twoval->val_for(true)), b.twoval->origin_id);
              } else if (a.twoval && b.twoval && a.twoval->origin_id != 0 &&
                         a.twoval->origin_id == b.twoval->origin_id) {
                eval_tv_pair(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(bw, b.twoval->val_for(false)),
                             llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, b.twoval->val_for(true)),
                             a.twoval->origin_id);
              } else if (a.twoval && b.twoval && a.ir == b.ir) {
                eval_tv_pair(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(bw, a.twoval->val_for(false)),
                             llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, a.twoval->val_for(true)),
                             a.twoval->origin_id);
              } else if (a.twoval && b.twoval &&
                         (opc == ghidra::CPUI_INT_OR || opc == ghidra::CPUI_INT_AND || opc == ghidra::CPUI_INT_XOR ||
                          opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB || opc == ghidra::CPUI_INT_MULT ||
                          opc == ghidra::CPUI_INT_LEFT || opc == ghidra::CPUI_INT_RIGHT ||
                          opc == ghidra::CPUI_INT_SRIGHT || opc == ghidra::CPUI_INT_EQUAL ||
                          opc == ghidra::CPUI_INT_NOTEQUAL || opc == ghidra::CPUI_INT_LESS ||
                          opc == ghidra::CPUI_INT_SLESS || opc == ghidra::CPUI_INT_LESSEQUAL ||
                          opc == ghidra::CPUI_INT_SLESSEQUAL)) {
                const llvm::APInt a0(bw, a.twoval->v0), a1(bw, a.twoval->v1);
                const llvm::APInt b0(bw, b.twoval->v0), b1(bw, b.twoval->v1);
                const llvm::APInt combos[4] = {ap_fn(a0, b0), ap_fn(a0, b1), ap_fn(a1, b0), ap_fn(a1, b1)};
                llvm::SmallVector<llvm::APInt, 4> distinct;
                for (const auto& c : combos) {
                  if (std::find(distinct.begin(), distinct.end(), c) == distinct.end()) distinct.push_back(c);
                }
                if (distinct.size() == 1) {
                  collapsed = true;
                  collapsed_val = distinct[0];
                } else if (distinct.size() == 2) {
                  out_tv = make_twoval_opt(distinct[0].getZExtValue(), distinct[1].getZExtValue(), bw, 0);
                }
              } else if (opc == ghidra::CPUI_INT_AND) {
                if (a.cval && a.cval->popcount() == 1) {
                  uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                  out_tv = make_twoval_opt(0, a.cval->getZExtValue(), bw, oid);
                } else if (b.cval && b.cval->popcount() == 1) {
                  uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                  out_tv = make_twoval_opt(0, b.cval->getZExtValue(), bw, oid);
                }
              } else if (opc == ghidra::CPUI_INT_OR) {
                if (a.cval && (~(*a.cval)).popcount() == 1) {
                  uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                  out_tv = make_twoval_opt(a.cval->getZExtValue(), llvm::APInt::getAllOnes(bw).getZExtValue(), bw, oid);
                } else if (b.cval && (~(*b.cval)).popcount() == 1) {
                  uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                  out_tv = make_twoval_opt(b.cval->getZExtValue(), llvm::APInt::getAllOnes(bw).getZExtValue(), bw, oid);
                }
              }
              if (collapsed) {
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, collapsed_val), collapsed_val});
                return;
              }
            }
            // Online LLVM algebraic simplification (cancels `X ^ (A ^ X) -> A`, `(X + A) - X -> A`,
            // `(X ^ A) ^ A -> X`, etc. while building symbolic values, recovering `cval` immediately).
            unsigned llvm_bin_opc = 0;
            if (opc == ghidra::CPUI_INT_ADD) llvm_bin_opc = llvm::Instruction::Add;
            else if (opc == ghidra::CPUI_INT_SUB) llvm_bin_opc = llvm::Instruction::Sub;
            else if (opc == ghidra::CPUI_INT_XOR) llvm_bin_opc = llvm::Instruction::Xor;
            else if (opc == ghidra::CPUI_INT_AND) llvm_bin_opc = llvm::Instruction::And;
            else if (opc == ghidra::CPUI_INT_OR) llvm_bin_opc = llvm::Instruction::Or;
            if (llvm_bin_opc != 0) {
              if (llvm::Value* simp = llvm::simplifyBinOp(static_cast<llvm::Instruction::BinaryOps>(llvm_bin_opc), a.ir,
                                                          b.ir, mod_->getDataLayout())) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(simp)) {
                  write_vn(*op.output, SymVal{ci, ci->getValue()});
                  return;
                }
                write_vn(*op.output, SymVal{simp, std::nullopt, out_tv});
                return;
              }
            }
            llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
            write_vn(*op.output, SymVal{res, std::nullopt, out_tv});
          };

          auto eval_cmp = [&](llvm::CmpInst::Predicate pred) {
            SymVal a = read_vn(op.inputs[0]);
            unsigned bw = a.ir->getType()->getIntegerBitWidth();
            SymVal b = coerce_sv(read_rhs(a), bw);
            unsigned out_bits = op.output->size * 8;
            if (a.cval && b.cval) {
              bool r = llvm::ICmpInst::compare(*a.cval, *b.cval, pred);
              llvm::APInt rv(out_bits, r ? 1 : 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
              return;
            }
            if (a.ir == b.ir) {
              bool r = (pred == llvm::CmpInst::ICMP_EQ || pred == llvm::CmpInst::ICMP_ULE ||
                        pred == llvm::CmpInst::ICMP_SLE);
              llvm::APInt rv(out_bits, r ? 1 : 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
              return;
            }
            if ((pred == llvm::CmpInst::ICMP_ULT && b.cval && b.cval->isZero()) ||
                (pred == llvm::CmpInst::ICMP_ULE && a.cval && a.cval->isZero())) {
              bool r = (pred == llvm::CmpInst::ICMP_ULE);
              llvm::APInt rv(out_bits, r ? 1 : 0);
              write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
              return;
            }
            std::optional<TwoVal> out_tv;
            if (bw <= 64) {
              auto eval_cmp_tv = [&](const llvm::APInt& x0, const llvm::APInt& y0, const llvm::APInt& x1,
                                     const llvm::APInt& y1, uint64_t oid) -> bool {
                uint64_t r0 = llvm::ICmpInst::compare(x0, y0, pred) ? 1ULL : 0ULL;
                uint64_t r1 = llvm::ICmpInst::compare(x1, y1, pred) ? 1ULL : 0ULL;
                if (r0 == r1) {
                  llvm::APInt rv(out_bits, r0);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, rv), rv});
                  return true;
                }
                out_tv = make_twoval_opt(r0, r1, out_bits, oid);
                return false;
              };
              if (a.twoval && b.cval) {
                if (eval_cmp_tv(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval,
                                llvm::APInt(bw, a.twoval->val_for(true)), *b.cval, a.twoval->origin_id)) {
                  return;
                }
              } else if (a.cval && b.twoval) {
                if (eval_cmp_tv(*a.cval, llvm::APInt(bw, b.twoval->val_for(false)), *a.cval,
                                llvm::APInt(bw, b.twoval->val_for(true)), b.twoval->origin_id)) {
                  return;
                }
              } else if (a.twoval && b.twoval && a.twoval->origin_id != 0 &&
                         a.twoval->origin_id == b.twoval->origin_id) {
                if (eval_cmp_tv(llvm::APInt(bw, a.twoval->val_for(false)), llvm::APInt(bw, b.twoval->val_for(false)),
                                llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, b.twoval->val_for(true)),
                                a.twoval->origin_id)) {
                  return;
                }
              }
            }
            if (!out_tv) {
              uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
              out_tv = make_twoval_opt(0, 1, out_bits, oid);
            }
            llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
            write_vn(*op.output, SymVal{res, std::nullopt, out_tv});
          };

          switch (opc) {
            case ghidra::CPUI_COPY:
              write_vn(*op.output, read_vn(op.inputs[0]));
              break;

            case ghidra::CPUI_LOAD: {
              SymVal addr = coerce_sv(read_vn(op.inputs[1]), ptr_bits_);
              if (!addr.cval && addr.twoval &&
                  (opts_.fork_on_setcc || in_va_ranges(nk.addr, opts_.call_boundary.vm_ranges))) {
                uint64_t fork_oid = addr.twoval->origin_id;
                VA va0 = addr.twoval->val_for(false);
                VA va1 = addr.twoval->val_for(true);
                llvm::APInt val0, val1;
                if (read_concrete_mem(va0, op.output->size, s.st, val0) &&
                    read_concrete_mem(va1, op.output->size, s.st, val1)) {
                  if (val0 == val1) {
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, val0), val0});
                    break;
                  }
                  // Branchless 2-way concrete table load:
                  // fork cleanly into concrete `val0` (addr == va0) and `val1` (addr == va1),
                  // pinning all state values sharing `fork_oid` on each arm.
                  llvm::Value* cond_i1 = ir.CreateICmpEQ(addr.ir, llvm::ConstantInt::get(addr.ir->getType(), va1));
                  auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
                  auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
                  node_fork_bbs_[nk].push_back(t_bb);
                  node_fork_bbs_[nk].push_back(f_bb);
                  ir.CreateCondBr(cond_i1, t_bb, f_bb);

                  auto write_fork_out = [&](ExecStep& fs, llvm::BasicBlock* bb, const llvm::APInt& cv) {
                    llvm::IRBuilder<> fir(bb);
                    SymVal sv{llvm::ConstantInt::get(*ctx_, cv), cv};
                    if (op.output->space == VarnodeSpace::Unique) {
                      uint64_t key = (op.output->offset << 8) | (op.output->size & 0xFF);
                      fs.uniques[key] = sv;
                    } else if (op.output->space == VarnodeSpace::Register) {
                      uint32_t coff = resolve_reg_compact_off(op.output->offset, op.output->size);
                      erase_overlapping_twoval(fs.st.reg_twoval, coff, op.output->size);
                      erase_overlapping_range(fs.st.reg_iat_slot, coff, op.output->size);
                      store_le_apint(fs.st.regs.data() + coff, cv, op.output->size);
                      fs.st.reg_known.mark(coff, op.output->size, true);
                      invalidate_reg_cache(fs, coff, op.output->size);
                      fs.reg_ssa_cache[coff] = {op.output->size, sv.ir};
                      auto* gep = fir.CreateInBoundsGEP(fir.getInt8Ty(), out_regs_, fir.getInt64(coff));
                      fir.CreateStore(sv.ir, gep);
                      const bool is_gpr64_base = gpr64_compact_offs_.contains(coff);
                      const SubRegWritePlan wr_plan = plan_subreg_write(
                          arch_, is_gpr64_base, is_gpr64_base ? 8u : op.output->size, 0u, op.output->size);
                      if (wr_plan.policy == SubRegWritePolicy::ZeroExtendFull) {
                        const uint32_t hi_off = coff + wr_plan.zero_hi_byte_offset;
                        const uint32_t hi_sz = wr_plan.zero_hi_bytes;
                        std::memset(fs.st.regs.data() + hi_off, 0, hi_sz);
                        fs.st.reg_known.mark(hi_off, hi_sz, true);
                        erase_overlapping_twoval(fs.st.reg_twoval, hi_off, hi_sz);
                        erase_overlapping_range(fs.st.reg_iat_slot, hi_off, hi_sz);
                        invalidate_reg_cache(fs, hi_off, hi_sz);
                        auto* gep_hi = fir.CreateInBoundsGEP(fir.getInt8Ty(), out_regs_, fir.getInt64(hi_off));
                        fir.CreateStore(llvm::ConstantInt::get(llvm::Type::getIntNTy(*ctx_, hi_sz * 8), 0), gep_hi);
                      }
                    }
                  };

                  ExecStep ft = s;
                  ft.dst_bb = t_bb;
                  ft.reg_ssa_cache.clear();
                  ft.op_idx = s.op_idx + 1;
                  ft.st.branch_tag = 1;
                  pin_twoval_origin(ft, t_bb, fork_oid, /*outcome=*/true);
                  write_fork_out(ft, t_bb, val1);

                  ExecStep ff = std::move(s);
                  ff.dst_bb = f_bb;
                  ff.reg_ssa_cache.clear();
                  ff.op_idx += 1;
                  ff.st.branch_tag = 2;
                  pin_twoval_origin(ff, f_bb, fork_oid, /*outcome=*/false);
                  write_fork_out(ff, f_bb, val0);

                  stack.push_back(std::move(ff));
                  stack.push_back(std::move(ft));
                  forked_or_terminated = true;
                  break;
                }
              }
              write_vn(*op.output, mem_load(addr, op.output->size));
              break;
            }

            case ghidra::CPUI_STORE: {
              SymVal addr = coerce_sv(read_vn(op.inputs[1]), ptr_bits_);
              SymVal val = read_vn(op.inputs[2]);
              mem_store(addr, val, op.inputs[2].size);
              break;
            }

            case ghidra::CPUI_INT_ADD:
              eval_bin([](const auto& a, const auto& b) { return a + b; });
              break;
            case ghidra::CPUI_INT_SUB:
              eval_bin([](const auto& a, const auto& b) { return a - b; });
              break;
            case ghidra::CPUI_INT_MULT:
              eval_bin([](const auto& a, const auto& b) { return a * b; });
              break;
            case ghidra::CPUI_INT_DIV:
            case ghidra::CPUI_INT_SDIV:
            case ghidra::CPUI_INT_REM:
            case ghidra::CPUI_INT_SREM: {
              SymVal a = read_vn(op.inputs[0]);
              unsigned bw = a.ir->getType()->getIntegerBitWidth();
              SymVal b = coerce_sv(read_rhs(a), bw);
              if (a.cval && b.cval) {
                bool is_signed = (opc == ghidra::CPUI_INT_SDIV || opc == ghidra::CPUI_INT_SREM);
                bool defined = is_signed ? is_sdiv_defined(*a.cval, *b.cval) : is_udiv_defined(*b.cval);
                if (defined) {
                  llvm::APInt r = (opc == ghidra::CPUI_INT_DIV)    ? a.cval->udiv(*b.cval)
                                  : (opc == ghidra::CPUI_INT_SDIV) ? a.cval->sdiv(*b.cval)
                                  : (opc == ghidra::CPUI_INT_REM)  ? a.cval->urem(*b.cval)
                                                                   : a.cval->srem(*b.cval);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                  break;
                }
              }
              llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
              write_vn(*op.output, SymVal{res, std::nullopt});
              break;
            }
            case ghidra::CPUI_INT_AND:
              eval_bin([](const auto& a, const auto& b) { return a & b; });
              break;
            case ghidra::CPUI_INT_OR:
              eval_bin([](const auto& a, const auto& b) { return a | b; });
              break;
            case ghidra::CPUI_INT_XOR:
              eval_bin([](const auto& a, const auto& b) { return a ^ b; });
              break;
            case ghidra::CPUI_INT_LEFT:
            case ghidra::CPUI_INT_RIGHT:
            case ghidra::CPUI_INT_SRIGHT: {
              SymVal a = read_vn(op.inputs[0]);
              unsigned bw = a.ir->getType()->getIntegerBitWidth();
              SymVal b = coerce_sv(read_rhs(a), bw);
              auto eval_shift = [&](const llvm::APInt& lhs, const llvm::APInt& rhs) {
                if (opc == ghidra::CPUI_INT_LEFT) return eval_pcode_shl(lhs, rhs);
                if (opc == ghidra::CPUI_INT_RIGHT) return eval_pcode_lshr(lhs, rhs);
                return eval_pcode_ashr(lhs, rhs);
              };
              if (a.cval && b.cval) {
                llvm::APInt r = eval_shift(*a.cval, *b.cval);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else if (a.cval && (a.cval->isZero() || (opc == ghidra::CPUI_INT_SRIGHT && a.cval->isAllOnes()))) {
                write_vn(*op.output, a);
              } else if (b.cval) {
                if (opc != ghidra::CPUI_INT_SRIGHT && !is_shift_count_defined(*b.cval, bw)) {
                  llvm::APInt z(bw, 0);
                  write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, z), z});
                } else if (b.cval->isZero()) {
                  write_vn(*op.output, a);
                } else {
                  std::optional<TwoVal> tv;
                  if (a.twoval && bw <= 64) {
                    llvm::APInt r0 = eval_shift(llvm::APInt(bw, a.twoval->val_for(false)), *b.cval);
                    llvm::APInt r1 = eval_shift(llvm::APInt(bw, a.twoval->val_for(true)), *b.cval);
                    if (r0 == r1) {
                      write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                      break;
                    }
                    tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, a.twoval->origin_id);
                  }
                  llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
                  write_vn(*op.output, SymVal{res, std::nullopt, tv});
                }
              } else {
                std::optional<TwoVal> tv;
                if (bw <= 64) {
                  if (a.cval && b.twoval) {
                    llvm::APInt r0 = eval_shift(*a.cval, llvm::APInt(bw, b.twoval->val_for(false)));
                    llvm::APInt r1 = eval_shift(*a.cval, llvm::APInt(bw, b.twoval->val_for(true)));
                    if (r0 == r1) {
                      write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                      break;
                    }
                    tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, b.twoval->origin_id);
                  } else if (a.twoval && b.twoval && a.twoval->origin_id != 0 &&
                             a.twoval->origin_id == b.twoval->origin_id) {
                    llvm::APInt r0 = eval_shift(llvm::APInt(bw, a.twoval->val_for(false)),
                                                llvm::APInt(bw, b.twoval->val_for(false)));
                    llvm::APInt r1 =
                        eval_shift(llvm::APInt(bw, a.twoval->val_for(true)), llvm::APInt(bw, b.twoval->val_for(true)));
                    if (r0 == r1) {
                      write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                      break;
                    }
                    tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), bw, a.twoval->origin_id);
                  }
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
                write_vn(*op.output, SymVal{res, std::nullopt, tv});
              }
              break;
            }
            case ghidra::CPUI_INT_2COMP:
            case ghidra::CPUI_INT_NEGATE: {
              SymVal a = read_vn(op.inputs[0]);
              if (a.cval) {
                llvm::APInt r = (opc == ghidra::CPUI_INT_2COMP) ? -(*a.cval) : ~(*a.cval);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                unsigned bw = a.ir->getType()->getIntegerBitWidth();
                std::optional<TwoVal> tv;
                if (a.twoval && bw <= 64) {
                  uint64_t r0 = (opc == ghidra::CPUI_INT_2COMP) ? -a.twoval->val_for(false) : ~a.twoval->val_for(false);
                  uint64_t r1 = (opc == ghidra::CPUI_INT_2COMP) ? -a.twoval->val_for(true) : ~a.twoval->val_for(true);
                  tv = make_twoval_opt(r0, r1, bw, a.twoval->origin_id);
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir}, op.output->size);
                write_vn(*op.output, SymVal{res, std::nullopt, tv});
              }
              break;
            }
            case ghidra::CPUI_INT_ZEXT: {
              write_vn(*op.output, coerce_sv(read_vn(op.inputs[0]), op.output->size * 8));
              break;
            }
            case ghidra::CPUI_INT_SEXT: {
              SymVal a = read_vn(op.inputs[0]);
              unsigned out_bits = op.output->size * 8;
              if (a.cval) {
                llvm::APInt r = a.cval->sextOrTrunc(out_bits);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                std::optional<TwoVal> tv;
                if (a.twoval && out_bits <= 64) {
                  unsigned sb = a.twoval->bits;
                  llvm::APInt r0 = llvm::APInt(sb, a.twoval->val_for(false)).sextOrTrunc(out_bits);
                  llvm::APInt r1 = llvm::APInt(sb, a.twoval->val_for(true)).sextOrTrunc(out_bits);
                  if (r0 == r1) {
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r0), r0});
                    break;
                  }
                  tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), out_bits, a.twoval->origin_id);
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir}, op.output->size);
                write_vn(*op.output, SymVal{res, std::nullopt, tv});
              }
              break;
            }

            case ghidra::CPUI_INT_EQUAL:
              eval_cmp(llvm::CmpInst::ICMP_EQ);
              break;
            case ghidra::CPUI_INT_NOTEQUAL:
              eval_cmp(llvm::CmpInst::ICMP_NE);
              break;
            case ghidra::CPUI_INT_LESS:
              eval_cmp(llvm::CmpInst::ICMP_ULT);
              break;
            case ghidra::CPUI_INT_LESSEQUAL:
              eval_cmp(llvm::CmpInst::ICMP_ULE);
              break;
            case ghidra::CPUI_INT_SLESS:
              eval_cmp(llvm::CmpInst::ICMP_SLT);
              break;
            case ghidra::CPUI_INT_SLESSEQUAL:
              eval_cmp(llvm::CmpInst::ICMP_SLE);
              break;

            case ghidra::CPUI_INT_CARRY:
            case ghidra::CPUI_INT_SCARRY:
            case ghidra::CPUI_INT_SBORROW: {
              SymVal a = read_vn(op.inputs[0]);
              unsigned bw = a.ir->getType()->getIntegerBitWidth();
              SymVal b = coerce_sv(read_rhs(a), bw);
              unsigned out_bits = op.output->size * 8;
              if (a.cval && b.cval) {
                bool ov = false;
                if (opc == ghidra::CPUI_INT_CARRY) (void)a.cval->uadd_ov(*b.cval, ov);
                else if (opc == ghidra::CPUI_INT_SCARRY) (void)a.cval->sadd_ov(*b.cval, ov);
                else (void)a.cval->ssub_ov(*b.cval, ov);
                llvm::APInt r(out_bits, ov ? 1 : 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else if (((opc == ghidra::CPUI_INT_CARRY || opc == ghidra::CPUI_INT_SCARRY) &&
                          ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero()))) ||
                         (opc == ghidra::CPUI_INT_SBORROW && ((b.cval && b.cval->isZero()) || a.ir == b.ir))) {
                llvm::APInt r(out_bits, 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
                write_vn(*op.output, SymVal{res, std::nullopt, make_twoval_opt(0, 1, out_bits, oid)});
              }
              break;
            }

            case ghidra::CPUI_BOOL_NEGATE: {
              SymVal a = read_vn(op.inputs[0]);
              unsigned out_bits = op.output->size * 8;
              if (a.cval) {
                llvm::APInt r(out_bits, a.cval->isZero() ? 1 : 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                std::optional<TwoVal> tv;
                if (a.twoval) {
                  uint64_t r0 = (a.twoval->val_for(false) == 0) ? 1ULL : 0ULL;
                  uint64_t r1 = (a.twoval->val_for(true) == 0) ? 1ULL : 0ULL;
                  if (r0 == r1) {
                    llvm::APInt r(out_bits, r0);
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                    break;
                  }
                  tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
                } else {
                  uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                  tv = make_twoval_opt(0, 1, out_bits, oid);
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir}, op.output->size);
                write_vn(*op.output, SymVal{res, std::nullopt, tv});
              }
              break;
            }

            case ghidra::CPUI_BOOL_AND:
            case ghidra::CPUI_BOOL_OR:
            case ghidra::CPUI_BOOL_XOR: {
              SymVal a = read_vn(op.inputs[0]);
              SymVal b = read_rhs(a);
              unsigned out_bits = op.output->size * 8;
              auto eval_bool_op = [&](bool ba, bool bb) -> uint64_t {
                bool br = (opc == ghidra::CPUI_BOOL_AND) ? (ba && bb)
                                                         : (opc == ghidra::CPUI_BOOL_OR ? (ba || bb) : (ba != bb));
                return br ? 1ULL : 0ULL;
              };
              if (a.cval && b.cval) {
                llvm::APInt r(out_bits, eval_bool_op(!a.cval->isZero(), !b.cval->isZero()));
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else if (opc == ghidra::CPUI_BOOL_AND &&
                         ((a.cval && a.cval->isZero()) || (b.cval && b.cval->isZero()))) {
                llvm::APInt r(out_bits, 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else if (opc == ghidra::CPUI_BOOL_OR &&
                         ((a.cval && !a.cval->isZero()) || (b.cval && !b.cval->isZero()))) {
                llvm::APInt r(out_bits, 1);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else if (opc == ghidra::CPUI_BOOL_XOR && a.ir == b.ir) {
                llvm::APInt r(out_bits, 0);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                std::optional<TwoVal> tv;
                if (a.twoval && b.twoval && a.twoval->origin_id != 0 && a.twoval->origin_id == b.twoval->origin_id) {
                  uint64_t r0 = eval_bool_op(a.twoval->val_for(false) != 0, b.twoval->val_for(false) != 0);
                  uint64_t r1 = eval_bool_op(a.twoval->val_for(true) != 0, b.twoval->val_for(true) != 0);
                  if (r0 == r1) {
                    llvm::APInt r(out_bits, r0);
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                    break;
                  }
                  tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
                } else if (a.twoval && b.cval) {
                  bool bb = !b.cval->isZero();
                  uint64_t r0 = eval_bool_op(a.twoval->val_for(false) != 0, bb);
                  uint64_t r1 = eval_bool_op(a.twoval->val_for(true) != 0, bb);
                  if (r0 == r1) {
                    llvm::APInt r(out_bits, r0);
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                    break;
                  }
                  tv = make_twoval_opt(r0, r1, out_bits, a.twoval->origin_id);
                } else if (a.cval && b.twoval) {
                  bool ba = !a.cval->isZero();
                  uint64_t r0 = eval_bool_op(ba, b.twoval->val_for(false) != 0);
                  uint64_t r1 = eval_bool_op(ba, b.twoval->val_for(true) != 0);
                  if (r0 == r1) {
                    llvm::APInt r(out_bits, r0);
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
                    break;
                  }
                  tv = make_twoval_opt(r0, r1, out_bits, b.twoval->origin_id);
                } else {
                  uint64_t oid = open_twoval_origin(s, cinsn.dis.va, static_cast<uint32_t>(s.op_idx));
                  tv = make_twoval_opt(0, 1, out_bits, oid);
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {a.ir, b.ir}, op.output->size);
                write_vn(*op.output, SymVal{res, std::nullopt, tv});
              }
              break;
            }

            case ghidra::CPUI_SUBPIECE: {
              SymVal v = read_vn(op.inputs[0]);
              uint64_t low_byte = op.inputs[1].offset;
              uint32_t out_sz = op.output->size;
              unsigned out_bits = out_sz * 8;
              if (v.cval) {
                llvm::APInt shifted = (low_byte * 8 >= v.cval->getBitWidth())
                                          ? llvm::APInt(v.cval->getBitWidth(), 0)
                                          : v.cval->lshr(static_cast<unsigned>(low_byte * 8));
                llvm::APInt r = shifted.zextOrTrunc(out_bits);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                uint16_t pmask = 0;
                std::array<uint8_t, 16> pbytes{};
                unsigned v_bytes = v.ir->getType()->getIntegerBitWidth() / 8;
                if (out_sz > 0 && out_sz <= 16) {
                  for (uint32_t b = 0; b < out_sz; ++b) {
                    uint64_t sb = low_byte + b;
                    if (sb >= v_bytes) {
                      pmask |= static_cast<uint16_t>(1u << b);
                      pbytes[b] = 0;
                    } else if (sb < 16 && ((v.partial_known_mask >> sb) & 1u)) {
                      pmask |= static_cast<uint16_t>(1u << b);
                      pbytes[b] = v.partial_bytes[sb];
                    }
                  }
                  uint16_t full_mask = (out_sz == 16) ? 0xFFFFu : static_cast<uint16_t>((1u << out_sz) - 1u);
                  if (pmask == full_mask) {
                    llvm::APInt c = load_le_apint(pbytes.data(), out_sz);
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, c), c});
                    break;
                  }
                }
                std::optional<TwoVal> tv;
                if (v.twoval && out_bits <= 64) {
                  uint64_t r0 = (low_byte * 8 >= 64) ? 0ULL : (v.twoval->val_for(false) >> (low_byte * 8));
                  uint64_t r1 = (low_byte * 8 >= 64) ? 0ULL : (v.twoval->val_for(true) >> (low_byte * 8));
                  r0 = twoval_mask(r0, out_bits);
                  r1 = twoval_mask(r1, out_bits);
                  if (r0 == r1) {
                    llvm::APInt c(out_bits, r0);
                    write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, c), c});
                    break;
                  }
                  tv = make_twoval_opt(r0, r1, out_bits, v.twoval->origin_id);
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {v.ir}, out_sz, low_byte);
                write_vn(*op.output, SymVal{res, std::nullopt, tv, pmask, pbytes});
              }
              break;
            }

            case ghidra::CPUI_PIECE: {
              SymVal hi = read_vn(op.inputs[0]);
              SymVal lo = read_rhs(hi);
              uint32_t out_sz = op.output->size;
              uint32_t lo_sz = op.inputs[1].size;
              uint32_t hi_sz = op.inputs[0].size;
              unsigned out_bits = out_sz * 8;
              unsigned shift_bits = lo_sz * 8;
              if (hi.cval && lo.cval) {
                llvm::APInt r = eval_pcode_piece(*hi.cval, *lo.cval, out_bits, shift_bits);
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                uint16_t pmask = 0;
                std::array<uint8_t, 16> pbytes{};
                if (out_sz <= 16) {
                  for (uint32_t b = 0; b < lo_sz && b < out_sz; ++b) {
                    if (lo.cval) {
                      pmask |= static_cast<uint16_t>(1u << b);
                      pbytes[b] = static_cast<uint8_t>(lo.cval->lshr(b * 8).trunc(8).getZExtValue());
                    } else if (b < 16 && ((lo.partial_known_mask >> b) & 1u)) {
                      pmask |= static_cast<uint16_t>(1u << b);
                      pbytes[b] = lo.partial_bytes[b];
                    }
                  }
                  for (uint32_t b = 0; b < hi_sz && (lo_sz + b) < out_sz; ++b) {
                    uint32_t dst_b = lo_sz + b;
                    if (hi.cval) {
                      pmask |= static_cast<uint16_t>(1u << dst_b);
                      pbytes[dst_b] = static_cast<uint8_t>(hi.cval->lshr(b * 8).trunc(8).getZExtValue());
                    } else if (b < 16 && ((hi.partial_known_mask >> b) & 1u)) {
                      pmask |= static_cast<uint16_t>(1u << dst_b);
                      pbytes[dst_b] = hi.partial_bytes[b];
                    }
                  }
                }
                std::optional<TwoVal> tv;
                if (out_bits <= 64) {
                  auto eval_piece_tv = [&](const llvm::APInt& h0, const llvm::APInt& l0, const llvm::APInt& h1,
                                           const llvm::APInt& l1, uint64_t oid) {
                    llvm::APInt r0 = eval_pcode_piece(h0, l0, out_bits, shift_bits);
                    llvm::APInt r1 = eval_pcode_piece(h1, l1, out_bits, shift_bits);
                    tv = make_twoval_opt(r0.getZExtValue(), r1.getZExtValue(), out_bits, oid);
                  };
                  if (hi.cval && lo.twoval) {
                    eval_piece_tv(*hi.cval, llvm::APInt(lo_sz * 8, lo.twoval->val_for(false)), *hi.cval,
                                  llvm::APInt(lo_sz * 8, lo.twoval->val_for(true)), lo.twoval->origin_id);
                  } else if (hi.twoval && lo.cval) {
                    eval_piece_tv(llvm::APInt(hi_sz * 8, hi.twoval->val_for(false)), *lo.cval,
                                  llvm::APInt(hi_sz * 8, hi.twoval->val_for(true)), *lo.cval, hi.twoval->origin_id);
                  } else if (hi.twoval && lo.twoval && hi.twoval->origin_id != 0 &&
                             hi.twoval->origin_id == lo.twoval->origin_id) {
                    eval_piece_tv(llvm::APInt(hi_sz * 8, hi.twoval->val_for(false)),
                                  llvm::APInt(lo_sz * 8, lo.twoval->val_for(false)),
                                  llvm::APInt(hi_sz * 8, hi.twoval->val_for(true)),
                                  llvm::APInt(lo_sz * 8, lo.twoval->val_for(true)), hi.twoval->origin_id);
                  }
                }
                llvm::Value* res = lower_pure_pcode_op(ir, *mod_, op.opcode, {hi.ir, lo.ir}, out_sz, lo_sz);
                write_vn(*op.output, SymVal{res, std::nullopt, tv, pmask, pbytes});
              }
              break;
            }

            case ghidra::CPUI_POPCOUNT: {
              SymVal v = read_vn(op.inputs[0]);
              unsigned out_bits = op.output->size * 8;
              if (v.cval) {
                llvm::APInt r(out_bits, v.cval->popcount());
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                write_vn(*op.output,
                         SymVal{lower_pure_pcode_op(ir, *mod_, op.opcode, {v.ir}, op.output->size), std::nullopt});
              }
              break;
            }

            case ghidra::CPUI_LZCOUNT: {
              SymVal v = read_vn(op.inputs[0]);
              unsigned out_bits = op.output->size * 8;
              if (v.cval) {
                llvm::APInt r(out_bits, v.cval->countl_zero());
                write_vn(*op.output, SymVal{llvm::ConstantInt::get(*ctx_, r), r});
              } else {
                write_vn(*op.output,
                         SymVal{lower_pure_pcode_op(ir, *mod_, op.opcode, {v.ir}, op.output->size), std::nullopt});
              }
              break;
            }

            case ghidra::CPUI_BRANCH: {
              if (op.inputs[0].space == VarnodeSpace::Const) {
                int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
                if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
                  if (static_cast<size_t>(tidx) <= s.op_idx) {
                    if (s.intra_forks_in_insn > 0 || ++s.intra_back_edges > 65536u) {
                      emit_unexplored_cap_leaf(nk, cinsn.dis.va, nk.vpc, "symbolic_intra_loop", ir);
                      forked_or_terminated = true;
                      break;
                    }
                  }
                  s.op_idx = static_cast<size_t>(tidx) - 1;  // loop will ++s.op_idx
                  break;
                }
                if (static_cast<size_t>(tidx) >= ops.size()) {
                  s.op_idx = ops.size();
                  break;
                }
              }
              VA target = op.inputs[0].offset;
              if (target == insn_next_va && has_more_insns) {
                s.op_idx = ops.size();
                break;
              }
              llvm::APInt tap(ptr_bits_, target);
              handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                      /*is_call=*/false, nk, ir);
              forked_or_terminated = true;
              break;
            }

            case ghidra::CPUI_CBRANCH: {
              SymVal cond_sv = read_vn(op.inputs[1]);
              if (cond_sv.cval) {
                bool taken = !cond_sv.cval->isZero();
                if (!taken) break;
                if (op.inputs[0].space == VarnodeSpace::Const) {
                  int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
                  if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
                    if (static_cast<size_t>(tidx) <= s.op_idx) {
                      if (s.intra_forks_in_insn > 0 || ++s.intra_back_edges > 65536u) {
                        emit_unexplored_cap_leaf(nk, cinsn.dis.va, nk.vpc, "symbolic_intra_loop", ir);
                        forked_or_terminated = true;
                        break;
                      }
                    }
                    s.op_idx = static_cast<size_t>(tidx) - 1;
                    break;
                  }
                  s.op_idx = ops.size();
                  break;
                }
                VA target = op.inputs[0].offset;
                if (target == insn_next_va && has_more_insns) {
                  s.op_idx = ops.size();
                  break;
                }
                llvm::APInt tap(ptr_bits_, target);
                handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                        /*is_call=*/false, nk, ir);
                forked_or_terminated = true;
                break;
              }

              // Symbolic branch condition -> fork execution frame cleanly!
              if (cf_deps) cf_deps->had_symbolic_branch = true;
              llvm::Value* cond_i1 = ir.CreateICmpNE(cond_sv.ir, llvm::ConstantInt::get(cond_sv.ir->getType(), 0));
              auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
              auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
              node_fork_bbs_[nk].push_back(t_bb);
              node_fork_bbs_[nk].push_back(f_bb);
              ir.CreateCondBr(cond_i1, t_bb, f_bb);

              if (op.inputs[0].space == VarnodeSpace::Const) {
                int64_t tidx = static_cast<int64_t>(s.op_idx) + sext_pcode_rel(op.inputs[0]);
                if (tidx >= 0 && static_cast<size_t>(tidx) <= s.op_idx) {
                  // Backward intra-instruction P-Code loop (e.g. `REP MOVS`/`STOS`/`SCAS` with symbolic count):
                  // do not unroll infinitely on `stack`; emit an explicit unexplored cap leaf on the taken back-edge.
                  llvm::IRBuilder<> irt(t_bb);
                  emit_unexplored_cap_leaf(nk, cinsn.dis.va, nk.vpc, "symbolic_intra_loop", irt);
                  ExecStep ff = std::move(s);
                  ff.dst_bb = f_bb;
                  ff.reg_ssa_cache.clear();
                  ff.op_idx += 1;
                  ff.intra_forks_in_insn += 1;
                  stack.push_back(std::move(ff));
                } else {
                  ExecStep ft = s;
                  ft.dst_bb = t_bb;
                  ft.reg_ssa_cache.clear();
                  ft.intra_forks_in_insn += 1;
                  if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
                    ft.op_idx = static_cast<size_t>(tidx);
                  } else {
                    ft.insn_idx = s.insn_idx + 1;
                    ft.op_idx = 0;
                    ft.intra_forks_in_insn = 0;
                    ft.intra_back_edges = 0;
                  }
                  ExecStep ff = std::move(s);
                  ff.dst_bb = f_bb;
                  ff.reg_ssa_cache.clear();
                  ff.op_idx += 1;
                  ff.intra_forks_in_insn += 1;
                  stack.push_back(std::move(ff));
                  stack.push_back(std::move(ft));
                }
              } else {
                VA target = op.inputs[0].offset;
                if (target == insn_next_va && has_more_insns) {
                  // Intra-block conditional skip to next instruction (`CMOVcc`!)
                  ExecStep ft = s;
                  ft.dst_bb = t_bb;
                  ft.reg_ssa_cache.clear();
                  ft.insn_idx = s.insn_idx + 1;
                  ft.op_idx = 0;

                  ExecStep ff = std::move(s);
                  ff.dst_bb = f_bb;
                  ff.reg_ssa_cache.clear();
                  ff.op_idx += 1;
                  stack.push_back(std::move(ff));
                  stack.push_back(std::move(ft));
                } else {
                  // End-of-block conditional jump (`Jcc target` vs `insn_next_va`)
                  llvm::IRBuilder<> irt(t_bb);
                  llvm::APInt tap(ptr_bits_, target);
                  ExecStep ft = s;
                  ft.dst_bb = t_bb;
                  ft.reg_ssa_cache.clear();
                  handle_control_transfer(ft, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                          /*is_call=*/false, nk, irt);

                  llvm::IRBuilder<> irf(f_bb);
                  llvm::APInt fap(ptr_bits_, insn_next_va);
                  ExecStep ff = std::move(s);
                  ff.dst_bb = f_bb;
                  ff.reg_ssa_cache.clear();
                  handle_control_transfer(ff, SymVal{llvm::ConstantInt::get(*ctx_, fap), fap},
                                          /*is_call=*/false, nk, irf);
                }
              }
              forked_or_terminated = true;
              break;
            }

            case ghidra::CPUI_BRANCHIND: {
              SymVal target = coerce_sv(read_vn(op.inputs[0]), ptr_bits_);
              if (!target.cval && target.twoval) {
                uint64_t fork_oid = target.twoval->origin_id;
                VA va0 = target.twoval->val_for(false);
                VA va1 = target.twoval->val_for(true);
                llvm::Value* cond_i1 = ir.CreateICmpEQ(target.ir, llvm::ConstantInt::get(target.ir->getType(), va1));
                auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
                auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
                node_fork_bbs_[nk].push_back(t_bb);
                node_fork_bbs_[nk].push_back(f_bb);
                ir.CreateCondBr(cond_i1, t_bb, f_bb);

                llvm::IRBuilder<> irt(t_bb);
                llvm::APInt tap(ptr_bits_, va1);
                ExecStep ft = s;
                ft.dst_bb = t_bb;
                ft.reg_ssa_cache.clear();
                pin_twoval_origin(ft, t_bb, fork_oid, /*outcome=*/true);
                handle_control_transfer(ft, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                        /*is_call=*/false, nk, irt);

                llvm::IRBuilder<> irf(f_bb);
                llvm::APInt fap(ptr_bits_, va0);
                ExecStep ff = std::move(s);
                ff.dst_bb = f_bb;
                ff.reg_ssa_cache.clear();
                pin_twoval_origin(ff, f_bb, fork_oid, /*outcome=*/false);
                handle_control_transfer(ff, SymVal{llvm::ConstantInt::get(*ctx_, fap), fap},
                                        /*is_call=*/false, nk, irf);
                forked_or_terminated = true;
                break;
              }
              handle_control_transfer(s, target, /*is_call=*/false, nk, ir);
              forked_or_terminated = true;
              break;
            }

            case ghidra::CPUI_CALL: {
              // Note: SLEIGH's `CALL` already decremented RSP and stored `insn_next_va` at `[RSP]`!
              llvm::APInt tap(ptr_bits_, op.inputs[0].offset);
              handle_control_transfer(s, SymVal{llvm::ConstantInt::get(*ctx_, tap), tap},
                                      /*is_call=*/true, nk, ir);
              forked_or_terminated = true;
              break;
            }

            case ghidra::CPUI_CALLIND: {
              // Note: SLEIGH's `CALLIND` already decremented RSP and stored `insn_next_va` at `[RSP]`!
              SymVal target = coerce_sv(read_vn(op.inputs[0]), ptr_bits_);
              handle_control_transfer(s, target, /*is_call=*/true, nk, ir);
              forked_or_terminated = true;
              break;
            }

            case ghidra::CPUI_RETURN: {
              // Note: SLEIGH's `RET` already popped `[RSP]` into `op.inputs[0]` (`RIP`/`EIP`) and
              // incremented `RSP` — so if `RET` transfers to an external API/helper (VMProtect 3.x
              // `push ret_stub; push api_va; ret` VMEXIT), `[RSP]` now holds `ret_stub` and
              // `[RSP+4]` holds `arg0`, matching `handle_control_transfer`!
              SymVal target = coerce_sv(read_vn(op.inputs[0]), ptr_bits_);

              // Record CPUI_RETURN & stack-balance telemetry
              ConcolicRetSite rs;
              rs.ret_va = cinsn.dis.va;
              rs.from_vpc = nk.vpc;
              if (auto sp_after = read_reg_u64(s.st, sp_reg_name_)) {
                uint64_t sp_before = *sp_after - ptr_bytes_;
                rs.rsp_at_ret = sp_before;
                if (opts_.fresh_stack) {
                  rs.stack_top_delta = static_cast<int64_t>(sp_before - opts_.stack_top);
                }
              }
              if (target.cval) {
                VA tva = target.cval->getZExtValue();
                rs.target_va = tva;
                if (tva == opts_.sentinel_va) {
                  rs.outcome = "vm_exit_sentinel";
                } else if (overlay_.is_mapped(tva, 1)) {
                  rs.outcome = "internal_ret";
                } else {
                  rs.outcome = "unmapped";
                }
              } else {
                rs.outcome = "symbolic_indirect";
                if (target.ir) {
                  std::string prev;
                  llvm::raw_string_ostream rso(prev);
                  target.ir->print(rso);
                  rso.flush();
                  while (!prev.empty() && prev.front() == ' ')
                    prev.erase(prev.begin());
                  if (prev.size() > 160) prev.resize(160);
                  rs.target_expr_preview = std::move(prev);
                }
              }
              rep_.ret_sites.push_back(std::move(rs));

              if (target.cval && target.cval->getZExtValue() == opts_.sentinel_va) {
                ++rep_.vm_exits;
                ir.CreateRet(load_reg_arg(s, ret_reg_name_.c_str(), ir));
              } else if (!target.cval) {
                bool in_disp = in_va_ranges(nk.addr, opts_.node_key.dispatcher_ranges);
                handle_control_transfer(s, target, /*is_call=*/!in_disp, nk, ir);
              } else {
                handle_control_transfer(s, target, /*is_call=*/false, nk, ir);
              }
              forked_or_terminated = true;
              break;
            }

            case ghidra::CPUI_CALLOTHER: {
              uint32_t uidx = !op.inputs.empty() ? static_cast<uint32_t>(op.inputs[0].offset) : 0;
              std::string uname = sleigh_->userop_name(uidx);
              if (uname == "LOCK" || uname == "UNLOCK" || uname == "MFENCE" || uname == "SFENCE" || uname == "LFENCE" ||
                  uname == "PAUSE") {
                break;
              }
              if (uname == "swi" && op.inputs.size() >= 2 && op.inputs[1].space == VarnodeSpace::Const &&
                  op.inputs[1].offset == 0x29) {
                ++rep_.fastfails;
                llvm::Value* code_v = load_reg_arg(s, arch_ == Arch::X86_64 ? "RCX" : "ECX", ir);
                auto* ff_ty = llvm::FunctionType::get(ir.getVoidTy(), {iptr_ty}, false);
                auto ff_fn = mod_->getOrInsertFunction("karyo.intrinsic.fastfail", ff_ty);
                if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ff_fn.getCallee())) {
                  fdecl->setDoesNotReturn();
                  fdecl->setDoesNotThrow();
                }
                auto* ff_call = ir.CreateCall(ff_fn, {code_v});
                ff_call->setDoesNotReturn();
                ir.CreateUnreachable();
                forked_or_terminated = true;
                break;
              }
              std::vector<llvm::Value*> args;
              std::vector<llvm::Type*> arg_tys;
              for (size_t k = 1; k < op.inputs.size(); ++k) {
                SymVal v = read_vn(op.inputs[k]);
                args.push_back(v.ir);
                arg_tys.push_back(v.ir->getType());
              }
              std::string intr_name = "karyo.intrinsic." + uname;
              llvm::Type* rty =
                  op.output.has_value() ? llvm::Type::getIntNTy(*ctx_, op.output->size * 8) : ir.getVoidTy();
              auto* cty = llvm::FunctionType::get(rty, arg_tys, false);
              if (auto* existing = mod_->getFunction(intr_name); existing && existing->getFunctionType() != cty) {
                intr_name += ".r" + std::to_string(rty->isVoidTy() ? 0u : rty->getIntegerBitWidth());
                for (auto* at : arg_tys) {
                  intr_name += "_a" + std::to_string(at->isIntegerTy() ? at->getIntegerBitWidth() : 0u);
                }
              }
              auto callee = mod_->getOrInsertFunction(intr_name, cty);
              llvm::Value* cres = ir.CreateCall(callee, args);
              if (op.output.has_value()) {
                write_vn(*op.output, SymVal{cres, std::nullopt});
              }
              break;
            }

            default: {
              if (op.output.has_value() && !op.inputs.empty()) {
                llvm::SmallVector<llvm::Value*, 4> pure_ins;
                for (const auto& inp : op.inputs) {
                  pure_ins.push_back(read_vn(inp).ir);
                }
                if (llvm::Value* lowered = lower_pure_pcode_op(ir, *mod_, op.opcode, pure_ins, op.output->size)) {
                  write_vn(*op.output, SymVal{lowered, std::nullopt});
                  break;
                }
              }
              std::ostringstream oss;
              oss << "Unsupported P-Code opcode " << SleighEngine::opcode_name(op.opcode) << " (" << op.opcode
                  << ") at VA 0x" << std::hex << cinsn.dis.va;
              throw std::runtime_error(oss.str());
            }
          }
          if (forked_or_terminated) break;
        }

        if (!forked_or_terminated && opts_.fork_on_setcc && cinsn.is_setcc && !ops.empty()) {
          const auto& last_op = ops.back();
          if (last_op.output.has_value() && last_op.output->space == VarnodeSpace::Register &&
              last_op.output->size == 1) {
            SymVal dst_sv = read_vn(*last_op.output);
            if (!dst_sv.cval) {
              llvm::Value* cond_i1 = ir.CreateICmpNE(dst_sv.ir, llvm::ConstantInt::get(dst_sv.ir->getType(), 0));
              auto* t_bb = llvm::BasicBlock::Create(*ctx_, "forkT", out_fn_);
              auto* f_bb = llvm::BasicBlock::Create(*ctx_, "forkF", out_fn_);
              node_fork_bbs_[nk].push_back(t_bb);
              node_fork_bbs_[nk].push_back(f_bb);
              ir.CreateCondBr(cond_i1, t_bb, f_bb);

              uint32_t coff = resolve_reg_compact_off(last_op.output->offset, 1);
              auto write_reg8_const = [&](ExecStep& es, llvm::BasicBlock* bb, uint32_t off, uint8_t val) {
                erase_overlapping_twoval(es.st.reg_twoval, off, 1);
                erase_overlapping_range(es.st.reg_iat_slot, off, 1);
                es.st.regs[off] = val;
                es.st.reg_known.mark(off, 1, true);
                es.reg_ssa_cache.clear();
                llvm::IRBuilder<> bir(bb);
                llvm::Value* cv = llvm::ConstantInt::get(bir.getInt8Ty(), val);
                bir.CreateStore(cv, bir.CreateInBoundsGEP(bir.getInt8Ty(), out_regs_, bir.getInt64(off)));
              };
              auto write_flag_const = [&](ExecStep& es, llvm::BasicBlock* bb, const char* fname, uint8_t val) {
                auto fit = reg_by_name_.find(fname);
                if (fit == reg_by_name_.end() || fit->second.second != 1) return;
                write_reg8_const(es, bb, fit->second.first, val);
              };
              auto correlate_setcc_flags = [&](ExecStep& es, llvm::BasicBlock* bb, bool branch_val) {
                const std::string& m = cinsn.dis.mnemonic;
                if (m == "sete" || m == "setz") {
                  write_flag_const(es, bb, "ZF", branch_val ? 1 : 0);
                } else if (m == "setne" || m == "setnz") {
                  write_flag_const(es, bb, "ZF", branch_val ? 0 : 1);
                } else if (m == "setb" || m == "setc" || m == "setnae") {
                  write_flag_const(es, bb, "CF", branch_val ? 1 : 0);
                } else if (m == "setae" || m == "setnb" || m == "setnc") {
                  write_flag_const(es, bb, "CF", branch_val ? 0 : 1);
                } else if (m == "sets") {
                  write_flag_const(es, bb, "SF", branch_val ? 1 : 0);
                } else if (m == "setns") {
                  write_flag_const(es, bb, "SF", branch_val ? 0 : 1);
                } else if (m == "seto") {
                  write_flag_const(es, bb, "OF", branch_val ? 1 : 0);
                } else if (m == "setno") {
                  write_flag_const(es, bb, "OF", branch_val ? 0 : 1);
                } else if (m == "setp" || m == "setpe") {
                  write_flag_const(es, bb, "PF", branch_val ? 1 : 0);
                } else if (m == "setnp" || m == "setpo") {
                  write_flag_const(es, bb, "PF", branch_val ? 0 : 1);
                } else if ((m == "setbe" || m == "setna") && !branch_val) {
                  write_flag_const(es, bb, "CF", 0);
                  write_flag_const(es, bb, "ZF", 0);
                } else if ((m == "seta" || m == "setnbe") && branch_val) {
                  write_flag_const(es, bb, "CF", 0);
                  write_flag_const(es, bb, "ZF", 0);
                } else if ((m == "setle" || m == "setng") && !branch_val) {
                  write_flag_const(es, bb, "ZF", 0);
                } else if ((m == "setg" || m == "setnle") && branch_val) {
                  write_flag_const(es, bb, "ZF", 0);
                }
              };

              ExecStep ft = s;
              ft.dst_bb = t_bb;
              ft.st.branch_tag = 1;
              write_reg8_const(ft, t_bb, coff, 1);
              correlate_setcc_flags(ft, t_bb, true);
              ft.insn_idx = s.insn_idx + 1;
              ft.op_idx = 0;

              ExecStep ff = std::move(s);
              ff.dst_bb = f_bb;
              ff.st.branch_tag = 2;
              write_reg8_const(ff, f_bb, coff, 0);
              correlate_setcc_flags(ff, f_bb, false);
              ff.insn_idx = ff.insn_idx + 1;
              ff.op_idx = 0;

              stack.push_back(std::move(ff));
              stack.push_back(std::move(ft));
              forked_or_terminated = true;
              break;
            }
          }
        }
      }

      // Fallthrough at end of sequential non-branching block
      if (!forked_or_terminated && !s.dst_bb->getTerminator()) {
        VA fall_va = blk.insns.back().dis.va + blk.insns.back().dis.length;
        enqueue_target(nk, fall_va, s.st, ir);
      }
    }
  }

  void remap_ext_stack_helpers_and_frame(LiftedModule& lm) {
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
    auto* target_ptr_ty = llvm::PointerType::get(*ctx_, kTargetAS);

    // 0. Flag any non-volatile `addrspace(1)` load/store whose pointer still references the
    // synthetic stack `[stack_base, stack_top)` after Round-1/2 promotion, so an unpromoted
    // stack access is reported instead of silently reading an uninitialized `%karyo_local_frame`.
    if (opts_.fresh_stack && opts_.stack_base < opts_.stack_top) {
      auto references_synth_stack = [&](llvm::Value* v, auto& self, int depth) -> bool {
        if (depth > 8 || !v) return false;
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
          if (ci->getBitWidth() <= 64) {
            VA va = ci->getZExtValue();
            return va >= opts_.stack_base && va < opts_.stack_top;
          }
          return false;
        }
        if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
          for (llvm::Value* op : ce->operands()) {
            if (self(op, self, depth + 1)) return true;
          }
          return false;
        }
        if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
          for (llvm::Value* op : inst->operands()) {
            if (self(op, self, depth + 1)) return true;
          }
        }
        return false;
      };
      bool reported_unpromoted_stack = false;
      for (auto& BB : *out_fn_) {
        for (auto& I : BB) {
          llvm::Value* ptr = nullptr;
          if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I);
              ld && !ld->isVolatile() && ld->getPointerAddressSpace() == kTargetAS) {
            ptr = ld->getPointerOperand();
          } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I);
                     st && !st->isVolatile() && st->getPointerAddressSpace() == kTargetAS) {
            ptr = st->getPointerOperand();
          }
          if (ptr && references_synth_stack(ptr, references_synth_stack, 0)) {
            opt_unresolved_sites_.push_back(
                ConcolicUnresolvedSite{opts_.entry_va, 0, "unpromoted_synthetic_stack_access"});
            reported_unpromoted_stack = true;
            break;
          }
        }
        if (reported_unpromoted_stack) break;
      }
    }

    // 1. Replace `__karyo_ext_stack_read(va)` / `__karyo_ext_stack_write(va, val)` with `addrspace(1)`
    // loads/stores
    std::vector<llvm::CallInst*> helper_calls;
    for (auto& BB : *out_fn_) {
      for (auto& I : BB) {
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (auto* cf = ci->getCalledFunction()) {
            llvm::StringRef nm = cf->getName();
            if (nm == "__karyo_ext_stack_read" || nm == "__karyo_ext_stack_write") {
              helper_calls.push_back(ci);
            }
          }
        }
      }
    }
    for (auto* ci : helper_calls) {
      llvm::IRBuilder<> B(ci);
      // Keep these accesses volatile. The address is an integer-derived pointer into the local
      // frame, so LLVM alias analysis cannot prove that an external call does not modify it.
      // Volatile prevents mem2reg/DSE from folding a stale pre-call value across the call.
      if (ci->getCalledFunction()->getName() == "__karyo_ext_stack_read") {
        llvm::Value* p = B.CreateIntToPtr(ci->getArgOperand(0), target_ptr_ty);
        llvm::LoadInst* ld = B.CreateLoad(iptr_ty, p);
        ld->setVolatile(true);
        ci->replaceAllUsesWith(ld);
      } else {
        llvm::Value* p = B.CreateIntToPtr(ci->getArgOperand(0), target_ptr_ty);
        llvm::StoreInst* st = B.CreateStore(ci->getArgOperand(1), p);
        st->setVolatile(true);
      }
      ci->eraseFromParent();
    }
    if (auto* rd = mod_->getFunction("__karyo_ext_stack_read"); rd && rd->use_empty()) {
      rd->eraseFromParent();
    }
    if (auto* wr = mod_->getFunction("__karyo_ext_stack_write"); wr && wr->use_empty()) {
      wr->eraseFromParent();
    }

    // 2. If any synthetic stack addresses `[stack_base, stack_top)` survived SROA (e.g., stack
    // out-parameter buffers passed by pointer to Win32 APIs), materialize a compact local stack
    // alloca `%karyo_local_frame` so compiled COFF code uses real runtime stack memory!
    if (opts_.fresh_stack && opts_.stack_base < opts_.stack_top) {
      std::set<VA> live_stack_vas;
      for (auto& BB : *out_fn_) {
        for (auto& I : BB) {
          for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
            llvm::Value* opv = I.getOperand(oi);
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
              if (ci->getBitWidth() <= 64) {
                uint64_t v = ci->getZExtValue();
                if (v >= opts_.stack_base && v < opts_.stack_top) {
                  live_stack_vas.insert(v);
                }
              }
            } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(opv)) {
              if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
                  uint64_t v = ci->getZExtValue();
                  if (v >= opts_.stack_base && v < opts_.stack_top) {
                    live_stack_vas.insert(v);
                  }
                }
              }
            }
          }
        }
      }

      if (!live_stack_vas.empty()) {
        auto* ptr0_ty = llvm::PointerType::get(*ctx_, 0);
        llvm::AllocaInst* frame_alloca = nullptr;
        VA frame_lo = 0;

        // Reuse the live stack arena alloca whenever it covers all surviving synthetic stack VAs
        // so stack accesses are never split across two distinct allocas.
        if (stack_alloca_idx_ >= 0) {
          if (auto* live_stk = live_arena_alloca(static_cast<size_t>(stack_alloca_idx_))) {
            VA arena_lo = arenas_[stack_alloca_idx_].base_va;
            VA arena_hi = arena_lo + arenas_[stack_alloca_idx_].size;
            if (*live_stack_vas.begin() >= arena_lo && *live_stack_vas.rbegin() < arena_hi) {
              frame_alloca = live_stk;
              frame_lo = arena_lo;
            }
          }
        }

        llvm::IRBuilder<> eb(&out_fn_->getEntryBlock(), out_fn_->getEntryBlock().getFirstInsertionPt());
        if (!frame_alloca) {
          frame_lo = (*live_stack_vas.begin()) & ~0xFULL;
          VA frame_hi = ((*live_stack_vas.rbegin()) + 64ULL + 0xFULL) & ~0xFULL;
          uint64_t frame_sz = frame_hi - frame_lo;
          auto* frame_ty = llvm::ArrayType::get(i8_ty, frame_sz);
          frame_alloca = eb.CreateAlloca(frame_ty, nullptr, "karyo_local_frame");
          frame_alloca->setAlignment(llvm::Align(16));
        } else {
          eb.SetInsertPoint(frame_alloca->getNextNode());
        }
        llvm::Value* frame_base_int = eb.CreatePtrToInt(frame_alloca, iptr_ty, "local_frame_base");

        std::unordered_map<VA, llvm::Value*> stk_int_vals;
        for (VA sva : live_stack_vas) {
          stk_int_vals[sva] = eb.CreateAdd(frame_base_int, llvm::ConstantInt::get(iptr_ty, sva - frame_lo));
        }

        std::vector<llvm::Instruction*> to_erase;
        for (auto& BB : *out_fn_) {
          for (auto& I : BB) {
            if (&I == frame_base_int) continue;
            // Rewrite direct ConstantExpr::IntToPtr loads/stores into addrspace(0) GEPs on
            // `frame_alloca` instead of casting `frame_alloca` into addrspace(1).
            if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I); ld && ld->getPointerAddressSpace() == kTargetAS) {
              if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ld->getPointerOperand());
                  ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
                  VA v = ci->getZExtValue();
                  if (stk_int_vals.contains(v)) {
                    llvm::IRBuilder<> B(ld);
                    llvm::Value* gep =
                        B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                    auto* nld = B.CreateAlignedLoad(ld->getType(), gep, ld->getAlign(), ld->isVolatile());
                    ld->replaceAllUsesWith(nld);
                    to_erase.push_back(ld);
                    continue;
                  }
                }
              }
            } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I);
                       st && st->getPointerAddressSpace() == kTargetAS) {
              if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(st->getPointerOperand());
                  ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
                if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
                  VA v = ci->getZExtValue();
                  if (stk_int_vals.contains(v)) {
                    llvm::IRBuilder<> B(st);
                    llvm::Value* gep =
                        B.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                    B.CreateAlignedStore(st->getValueOperand(), gep, st->getAlign(), st->isVolatile());
                    to_erase.push_back(st);
                    continue;
                  }
                }
              }
            }

            auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(&I);
            auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
            for (unsigned oi = 0; oi < I.getNumOperands(); ++oi) {
              if (sw_inst && oi >= 2) continue;  // Never replace SwitchInst case constants
              if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) {
                continue;
              }
              llvm::Value* opv = I.getOperand(oi);
              if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(opv)) {
                if (ci->getBitWidth() == ptr_bits_) {
                  VA v = ci->getZExtValue();
                  if (auto sit = stk_int_vals.find(v); sit != stk_int_vals.end() && &I != sit->second) {
                    I.setOperand(oi, sit->second);
                  }
                }
              } else if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(opv)) {
                if (ce->getOpcode() == llvm::Instruction::IntToPtr) {
                  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))) {
                    VA v = ci->getZExtValue();
                    if (stk_int_vals.contains(v)) {
                      llvm::Value* gep =
                          eb.CreateInBoundsGEP(i8_ty, frame_alloca, llvm::ConstantInt::get(iptr_ty, v - frame_lo));
                      if (gep->getType() == ce->getType()) {
                        I.setOperand(oi, gep);
                      } else {
                        I.setOperand(oi, eb.CreateIntToPtr(stk_int_vals.at(v), ce->getType()));
                      }
                    }
                  }
                }
              }
            }
          }
        }
        for (llvm::Instruction* dead : to_erase) {
          dead->eraseFromParent();
        }

        // Convert any `addrspace(1)` loads/stores whose pointer is now derived from
        // `frame_base_int` (`ptrtoint %frame_alloca`) into `addrspace(0)` loads/stores so
        // `frame_alloca` is never accessed through `addrspace(1)`.
        auto derives_from_frame = [&](llvm::Value* v) -> bool {
          std::unordered_set<llvm::Value*> seen;
          std::vector<llvm::Value*> work{v};
          while (!work.empty()) {
            llvm::Value* cur = work.back();
            work.pop_back();
            if (!cur || !seen.insert(cur).second) continue;
            if (cur == frame_base_int || cur == frame_alloca) return true;
            if (auto* inst = llvm::dyn_cast<llvm::Instruction>(cur)) {
              if (llvm::isa<llvm::LoadInst>(inst) || llvm::isa<llvm::CallBase>(inst)) continue;
              for (llvm::Value* op : inst->operands()) {
                if (llvm::isa<llvm::Instruction>(op) || llvm::isa<llvm::Operator>(op)) {
                  work.push_back(op);
                }
              }
            }
          }
          return false;
        };
        std::vector<llvm::Instruction*> as_erase;
        for (auto& BB : *out_fn_) {
          for (auto& I : BB) {
            if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I); ld && ld->getPointerAddressSpace() == kTargetAS) {
              if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ld->getPointerOperand());
                  itp && derives_from_frame(itp->getOperand(0))) {
                llvm::IRBuilder<> B(ld);
                llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
                auto* nld = B.CreateAlignedLoad(ld->getType(), p0, ld->getAlign(), ld->isVolatile());
                ld->replaceAllUsesWith(nld);
                as_erase.push_back(ld);
              }
            } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I);
                       st && st->getPointerAddressSpace() == kTargetAS) {
              if (auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(st->getPointerOperand());
                  itp && derives_from_frame(itp->getOperand(0))) {
                llvm::IRBuilder<> B(st);
                llvm::Value* p0 = B.CreateIntToPtr(itp->getOperand(0), ptr0_ty);
                B.CreateAlignedStore(st->getValueOperand(), p0, st->getAlign(), st->isVolatile());
                as_erase.push_back(st);
              }
            }
          }
        }
        for (llvm::Instruction* dead : as_erase) {
          dead->eraseFromParent();
        }
      }
    }

    // 3. Prune unused declarations
    std::vector<llvm::Function*> dead_decls;
    for (auto& F : lm.module()) {
      if (F.isDeclaration() && F.use_empty()) dead_decls.push_back(&F);
    }
    for (auto* df : dead_decls)
      df->eraseFromParent();
  }

  struct SubBuffer {
    int parent_aidx = -1;
    VA lo = 0;
    VA hi = 0;
    llvm::WeakVH alloca_inst;

    llvm::AllocaInst* live_alloca() const {
      auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(alloca_inst);
      return (ai && ai->getParent()) ? ai : nullptr;
    }
  };

  llvm::AllocaInst* live_arena_alloca(size_t idx) const {
    if (idx >= arena_allocas_.size()) return nullptr;
    auto* ai = llvm::dyn_cast_or_null<llvm::AllocaInst>(arena_allocas_[idx]);
    return (ai && ai->getParent()) ? ai : nullptr;
  }

  std::vector<SubBuffer> precarve_ext_stack_subbuffers() {
    std::vector<SubBuffer> subs;
    if (stack_alloca_idx_ < 0) return subs;
    llvm::AllocaInst* stk_alloca = live_arena_alloca(static_cast<size_t>(stack_alloca_idx_));
    if (!stk_alloca) return subs;
    VA stk_base = arenas_[stack_alloca_idx_].base_va;
    VA stk_end = stk_base + arenas_[stack_alloca_idx_].size;
    const llvm::DataLayout& dl = mod_->getDataLayout();
    auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
    auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);

    // Collect constant stack VAs passed to `__karyo_ext_stack_write` (contiguous slots form buffers).
    std::set<VA> sync_vas;
    for (auto& BB : *out_fn_) {
      for (auto& I : BB) {
        if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&I)) {
          if (auto* cf = ci->getCalledFunction(); cf && cf->getName() == "__karyo_ext_stack_write") {
            if (auto* cva = llvm::dyn_cast<llvm::ConstantInt>(ci->getArgOperand(0))) {
              VA v = cva->getZExtValue();
              if (v >= stk_base && v + ptr_bytes_ <= stk_end) sync_vas.insert(v);
            }
          }
        }
      }
    }
    if (sync_vas.empty()) return subs;

    // Merge contiguous synced slots into `[lo, hi)` sub-buffer intervals.
    std::vector<std::pair<VA, VA>> intervals;
    for (VA v : sync_vas) {
      if (!intervals.empty() && v <= intervals.back().second) {
        intervals.back().second = std::max<VA>(intervals.back().second, v + ptr_bytes_);
      } else {
        intervals.emplace_back(v, std::min<VA>(stk_end, v + ptr_bytes_));
      }
    }

    size_t sub_idx = 0;
    for (auto [lo, hi] : intervals) {
      uint64_t sub_sz = hi - lo;
      uint64_t rel_lo = lo - stk_base;
      uint64_t rel_hi = hi - stk_base;
      llvm::IRBuilder<> eb(&out_fn_->getEntryBlock(), out_fn_->getEntryBlock().getFirstInsertionPt());
      auto* sub_alloca =
          eb.CreateAlloca(llvm::ArrayType::get(i8_ty, sub_sz), nullptr, "karyo_subbuf_" + std::to_string(sub_idx++));
      sub_alloca->setAlignment(llvm::Align(16));
      eb.CreateMemSet(sub_alloca, llvm::ConstantInt::get(i8_ty, 0), sub_sz, llvm::Align(16));

      // Re-home constant-offset GEPs on `%karyo_cstack` falling inside `[rel_lo, rel_hi)`.
      std::vector<llvm::GetElementPtrInst*> geps_to_move;
      for (llvm::User* u : stk_alloca->users()) {
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
          llvm::APInt ap(64, 0);
          if (gep->accumulateConstantOffset(dl, ap)) {
            int64_t off = ap.getSExtValue();
            if (off >= static_cast<int64_t>(rel_lo) && off < static_cast<int64_t>(rel_hi)) {
              geps_to_move.push_back(gep);
            }
          }
        }
      }
      for (llvm::GetElementPtrInst* gep : geps_to_move) {
        llvm::APInt ap(64, 0);
        gep->accumulateConstantOffset(dl, ap);
        uint64_t new_off = static_cast<uint64_t>(ap.getSExtValue()) - rel_lo;
        llvm::IRBuilder<> gb(gep);
        llvm::Value* new_gep = gb.CreateInBoundsGEP(i8_ty, sub_alloca, llvm::ConstantInt::get(i64_ty, new_off));
        gep->replaceAllUsesWith(new_gep);
        gep->eraseFromParent();
      }
      subs.push_back({stack_alloca_idx_, lo, hi, sub_alloca});
    }
    return subs;
  }

  void attach_induction_loops_to_subbuffers(const std::vector<SubBuffer>& subs) {
    if (subs.empty()) return;
    auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
    auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);

    struct IndAccess {
      llvm::Instruction* mem_inst = nullptr;
      llvm::PHINode* phi = nullptr;
      const SubBuffer* sub = nullptr;
    };
    std::vector<IndAccess> accesses;

    for (auto& BB : *out_fn_) {
      for (auto& I : BB) {
        llvm::Value* ptr_op = nullptr;
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (ld->getPointerAddressSpace() == kTargetAS) ptr_op = ld->getPointerOperand();
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (st->getPointerAddressSpace() == kTargetAS) ptr_op = st->getPointerOperand();
        }
        if (!ptr_op) continue;
        auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op);
        if (!itp) continue;
        auto* phi = llvm::dyn_cast<llvm::PHINode>(itp->getOperand(0));
        if (!phi || phi->getNumIncomingValues() < 2 || !phi->getType()->isIntegerTy()) continue;

        const SubBuffer* matched_sub = nullptr;
        bool all_ok = true;
        for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
          llvm::Value* iv = phi->getIncomingValue(pi);
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(iv)) {
            VA va = ci->getZExtValue();
            const SubBuffer* found = nullptr;
            for (const auto& sb : subs) {
              if (sb.live_alloca() && va >= sb.lo && va < sb.hi) {
                found = &sb;
                break;
              }
            }
            if (!found || (matched_sub && matched_sub != found)) {
              all_ok = false;
              break;
            }
            matched_sub = found;
          } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(iv);
                     bo && ((bo->getOpcode() == llvm::Instruction::Add &&
                             (bo->getOperand(0) == phi || bo->getOperand(1) == phi)) ||
                            (bo->getOpcode() == llvm::Instruction::Sub && bo->getOperand(0) == phi))) {
            // Inductive step `phi +/- step` (for Sub, only `phi - step`, never `step - phi`)
          } else {
            all_ok = false;
            break;
          }
        }
        if (all_ok && matched_sub) {
          accesses.push_back({&I, phi, matched_sub});
        }
      }
    }

    // Build a 0-based relative offset PHI for each matched induction PHI so
    // `remap_ext_stack_helpers_and_frame()` never rewrites the induction base to `%local_frame_base`.
    std::unordered_map<llvm::PHINode*, llvm::PHINode*> rel_phis;
    for (const auto& acc : accesses) {
      if (rel_phis.contains(acc.phi)) continue;
      llvm::IRBuilder<> pb(acc.phi);
      auto* rphi = pb.CreatePHI(i64_ty, acc.phi->getNumIncomingValues(), "karyo_sub_idx");
      rel_phis[acc.phi] = rphi;
      for (unsigned pi = 0; pi < acc.phi->getNumIncomingValues(); ++pi) {
        llvm::BasicBlock* ibb = acc.phi->getIncomingBlock(pi);
        llvm::Value* iv = acc.phi->getIncomingValue(pi);
        if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(iv)) {
          rphi->addIncoming(llvm::ConstantInt::get(i64_ty, ci->getZExtValue() - acc.sub->lo), ibb);
        } else if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(iv)) {
          llvm::Value* step = (bo->getOperand(0) == acc.phi) ? bo->getOperand(1) : bo->getOperand(0);
          llvm::IRBuilder<> sb(bo);
          llvm::Value* step64 =
              (step->getType() == i64_ty)
                  ? step
                  : ((arch_ == Arch::X86) ? sb.CreateSExtOrTrunc(step, i64_ty) : sb.CreateZExtOrTrunc(step, i64_ty));
          llvm::Value* next_r =
              (bo->getOpcode() == llvm::Instruction::Add) ? sb.CreateAdd(rphi, step64) : sb.CreateSub(rphi, step64);
          rphi->addIncoming(next_r, ibb);
        }
      }
    }

    for (const auto& acc : accesses) {
      auto* sub_ai = acc.sub->live_alloca();
      if (!sub_ai) continue;
      llvm::IRBuilder<> B(acc.mem_inst);
      llvm::Value* gep = B.CreateGEP(i8_ty, sub_ai, rel_phis.at(acc.phi));
      if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(acc.mem_inst)) {
        auto* nld = B.CreateAlignedLoad(ld->getType(), gep, ld->getAlign());
        ld->replaceAllUsesWith(nld);
        ld->eraseFromParent();
      } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(acc.mem_inst)) {
        B.CreateAlignedStore(st->getValueOperand(), gep, st->getAlign());
        st->eraseFromParent();
      }
    }
  }

  std::pair<bool, uint64_t> attach_dynamic_accesses_to_arenas(const std::vector<SubBuffer>& subs) {
    auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
    auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    const llvm::DataLayout& dl = mod_->getDataLayout();

    struct ArenaTarget {
      VA lo = 0;
      VA hi = 0;
      llvm::AllocaInst* ai = nullptr;
      int arena_idx = -1;
      bool is_subbuf = false;
    };
    std::vector<ArenaTarget> targets;
    for (const auto& sb : subs) {
      if (auto* ai = sb.live_alloca()) {
        targets.push_back({sb.lo, sb.hi, ai, sb.parent_aidx, true});
      }
    }
    for (size_t i = 0; i < arenas_.size(); ++i) {
      if (arenas_[i].size > 0) {
        if (auto* ai = live_arena_alloca(i)) {
          targets.push_back({arenas_[i].base_va, arenas_[i].base_va + arenas_[i].size, ai, static_cast<int>(i), false});
        }
      }
    }
    if (targets.empty()) return {false, 0};

    auto contains_va_in_range = [](llvm::Value* v, VA lo, VA hi, auto& self, int depth) -> bool {
      if (depth > 8) return false;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        if (ci->getBitWidth() <= 64) {
          VA va = ci->getZExtValue();
          return va >= lo && va < hi;
        }
        return false;
      }
      if (auto* inst = llvm::dyn_cast<llvm::Instruction>(v)) {
        if (llvm::isa<llvm::PHINode>(inst)) return false;
        for (llvm::Value* op : inst->operands()) {
          if (self(op, lo, hi, self, depth + 1)) return true;
        }
      }
      return false;
    };

    auto is_plausible_offset = [](llvm::Value* v, auto& self, int depth) -> bool {
      if (depth > 8) return false;
      if (llvm::isa<llvm::Argument>(v)) {
        return v->getType()->isIntegerTy();
      }
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        if (ci->getBitWidth() > 64) return false;
        int64_t sv = ci->getSExtValue();
        return sv >= -0x100000LL && sv <= 0x100000LL;
      }
      if (auto* ci = llvm::dyn_cast<llvm::CastInst>(v)) {
        auto opc = ci->getOpcode();
        if (opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) {
          return ci->getOperand(0)->getType()->getIntegerBitWidth() <= 32;
        }
        return false;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        auto opc = bo->getOpcode();
        if (opc == llvm::Instruction::And) {
          if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            return c1->getBitWidth() <= 64 && c1->getZExtValue() <= 0xFFFFULL;
          }
          if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(0))) {
            return c0->getBitWidth() <= 64 && c0->getZExtValue() <= 0xFFFFULL;
          }
          return false;
        }
        if (opc == llvm::Instruction::LShr || opc == llvm::Instruction::AShr) {
          if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            return sh->getBitWidth() <= 64 && sh->getZExtValue() > 0;
          }
          return false;
        }
        if (opc == llvm::Instruction::URem) {
          if (auto* dv = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            return dv->getBitWidth() <= 64 && dv->getZExtValue() > 0 && dv->getZExtValue() <= 0x10000ULL;
          }
          return false;
        }
        if (opc == llvm::Instruction::Shl) {
          if (auto* sh = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            return sh->getBitWidth() <= 64 && sh->getZExtValue() <= 4 && self(bo->getOperand(0), self, depth + 1);
          }
          return false;
        }
        if (opc == llvm::Instruction::Mul) {
          if (auto* mc = llvm::dyn_cast<llvm::ConstantInt>(bo->getOperand(1))) {
            int64_t mv = mc->getSExtValue();
            return mv >= -16 && mv <= 16 && self(bo->getOperand(0), self, depth + 1);
          }
          return false;
        }
        if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub || opc == llvm::Instruction::Xor ||
            opc == llvm::Instruction::Or) {
          return self(bo->getOperand(0), self, depth + 1) && self(bo->getOperand(1), self, depth + 1);
        }
        return false;
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        return self(sel->getTrueValue(), self, depth + 1) && self(sel->getFalseValue(), self, depth + 1);
      }
      return false;
    };

    auto can_derive = [&](llvm::Value* v, VA lo, VA hi, llvm::DenseSet<llvm::PHINode*>& active_phis, bool& has_base,
                          VA& min_base_va, auto& self, int depth) -> bool {
      if (depth > 16) return false;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        if (ci->getBitWidth() <= 64) {
          VA va = ci->getZExtValue();
          if (va >= lo && va < hi) {
            has_base = true;
            min_base_va = std::min(min_base_va, va);
            return true;
          }
        }
        return false;
      }
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        if (active_phis.contains(phi)) return true;
        if (!phi->getType()->isIntegerTy() || phi->getNumIncomingValues() < 1) return false;
        active_phis.insert(phi);
        bool ok = true;
        for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
          if (!self(phi->getIncomingValue(pi), lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
            ok = false;
            break;
          }
        }
        active_phis.erase(phi);
        return ok;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        auto opc = bo->getOpcode();
        bool is_add_like = (opc == llvm::Instruction::Add) ||
                           (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
        if (is_add_like) {
          llvm::Value* op0 = bo->getOperand(0);
          llvm::Value* op1 = bo->getOperand(1);
          if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
              is_plausible_offset(op1, is_plausible_offset, 0) &&
              self(op0, lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
            return true;
          }
          if (!contains_va_in_range(op0, lo, hi, contains_va_in_range, 0) &&
              is_plausible_offset(op0, is_plausible_offset, 0) &&
              self(op1, lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
            return true;
          }
          return false;
        }
        if (opc == llvm::Instruction::Sub) {
          llvm::Value* op0 = bo->getOperand(0);
          llvm::Value* op1 = bo->getOperand(1);
          if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
              is_plausible_offset(op1, is_plausible_offset, 0) &&
              self(op0, lo, hi, active_phis, has_base, min_base_va, self, depth + 1)) {
            return true;
          }
          return false;
        }
        return false;
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        return self(sel->getTrueValue(), lo, hi, active_phis, has_base, min_base_va, self, depth + 1) &&
               self(sel->getFalseValue(), lo, hi, active_phis, has_base, min_base_va, self, depth + 1);
      }
      if (auto* cast_i = llvm::dyn_cast<llvm::CastInst>(v)) {
        auto opc = cast_i->getOpcode();
        if ((opc == llvm::Instruction::ZExt || opc == llvm::Instruction::SExt) &&
            cast_i->getOperand(0)->getType()->getIntegerBitWidth() >= 32) {
          return self(cast_i->getOperand(0), lo, hi, active_phis, has_base, min_base_va, self, depth + 1);
        }
      }
      return false;
    };

    auto widen_step = [&](llvm::IRBuilder<>& sb, llvm::Value* step) -> llvm::Value* {
      if (step->getType() == i64_ty) return step;
      return (arch_ == Arch::X86) ? sb.CreateSExtOrTrunc(step, i64_ty) : sb.CreateZExtOrTrunc(step, i64_ty);
    };

    std::vector<llvm::DenseMap<llvm::Value*, llvm::Value*>> offset_caches(targets.size());

    auto build_offset = [&](size_t tidx, llvm::Value* v, auto& self) -> llvm::Value* {
      auto& cache = offset_caches[tidx];
      if (auto it = cache.find(v); it != cache.end()) return it->second;
      VA lo = targets[tidx].lo;
      VA hi = targets[tidx].hi;

      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        return llvm::ConstantInt::get(i64_ty, ci->getZExtValue() - lo);
      }
      if (auto* phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        llvm::IRBuilder<> pb(phi);
        auto* rphi = pb.CreatePHI(i64_ty, phi->getNumIncomingValues(), "karyo_arena_idx");
        cache[phi] = rphi;
        for (unsigned pi = 0; pi < phi->getNumIncomingValues(); ++pi) {
          llvm::Value* riv = self(tidx, phi->getIncomingValue(pi), self);
          rphi->addIncoming(riv, phi->getIncomingBlock(pi));
        }
        return rphi;
      }
      if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        llvm::IRBuilder<> sb(bo);
        auto opc = bo->getOpcode();
        bool is_add_like = (opc == llvm::Instruction::Add) ||
                           (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
        llvm::Value* op0 = bo->getOperand(0);
        llvm::Value* op1 = bo->getOperand(1);
        llvm::Value* res = nullptr;
        if (is_add_like) {
          llvm::DenseSet<llvm::PHINode*> ap;
          bool hb = false;
          VA mb = hi;
          if (!contains_va_in_range(op1, lo, hi, contains_va_in_range, 0) &&
              can_derive(op0, lo, hi, ap, hb, mb, can_derive, 0)) {
            res = sb.CreateAdd(self(tidx, op0, self), widen_step(sb, op1));
          } else {
            res = sb.CreateAdd(self(tidx, op1, self), widen_step(sb, op0));
          }
        } else {
          res = sb.CreateSub(self(tidx, op0, self), widen_step(sb, op1));
        }
        cache[bo] = res;
        return res;
      }
      if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
        llvm::IRBuilder<> sb(sel);
        llvm::Value* res = sb.CreateSelect(sel->getCondition(), self(tidx, sel->getTrueValue(), self),
                                           self(tidx, sel->getFalseValue(), self));
        cache[sel] = res;
        return res;
      }
      if (auto* cast_i = llvm::dyn_cast<llvm::CastInst>(v)) {
        llvm::Value* res = self(tidx, cast_i->getOperand(0), self);
        cache[cast_i] = res;
        return res;
      }
      return llvm::ConstantInt::get(i64_ty, 0);
    };

    bool stk_dyn_used = false;
    uint64_t stk_min_dyn_off = UINT64_MAX;

    std::vector<llvm::Instruction*> mem_insts;
    for (auto& BB : *out_fn_) {
      for (auto& I : BB) {
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (ld->getPointerAddressSpace() == kTargetAS) mem_insts.push_back(ld);
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (st->getPointerAddressSpace() == kTargetAS) mem_insts.push_back(st);
        }
      }
    }

    std::vector<llvm::Instruction*> remaining_mem;
    for (llvm::Instruction* mi : mem_insts) {
      llvm::Value* ptr_op = llvm::isa<llvm::LoadInst>(mi) ? llvm::cast<llvm::LoadInst>(mi)->getPointerOperand()
                                                          : llvm::cast<llvm::StoreInst>(mi)->getPointerOperand();
      int64_t extra_const_off = 0;
      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr_op)) {
        llvm::APInt ap(64, 0);
        if (gep->accumulateConstantOffset(dl, ap)) {
          extra_const_off = ap.getSExtValue();
          ptr_op = gep->getPointerOperand();
        }
      }
      auto* itp = llvm::dyn_cast<llvm::IntToPtrInst>(ptr_op);
      if (!itp) {
        remaining_mem.push_back(mi);
        continue;
      }
      llvm::Value* addr = itp->getOperand(0);
      bool matched = false;
      for (size_t ti = 0; ti < targets.size(); ++ti) {
        llvm::DenseSet<llvm::PHINode*> active_phis;
        bool has_base = false;
        VA min_base_va = targets[ti].hi;
        if (can_derive(addr, targets[ti].lo, targets[ti].hi, active_phis, has_base, min_base_va, can_derive, 0) &&
            has_base) {
          llvm::Value* rel_off = build_offset(ti, addr, build_offset);
          llvm::IRBuilder<> B(mi);
          if (extra_const_off != 0) {
            rel_off = B.CreateAdd(rel_off, llvm::ConstantInt::get(i64_ty, extra_const_off));
          }
          llvm::Value* gep = B.CreateGEP(i8_ty, targets[ti].ai, rel_off);
          if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(mi)) {
            auto* nld = B.CreateAlignedLoad(ld->getType(), gep, ld->getAlign());
            ld->replaceAllUsesWith(nld);
            ld->eraseFromParent();
          } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(mi)) {
            B.CreateAlignedStore(st->getValueOperand(), gep, st->getAlign());
            st->eraseFromParent();
          }
          if (!targets[ti].is_subbuf && targets[ti].arena_idx == stack_alloca_idx_) {
            stk_dyn_used = true;
            uint64_t base_off = min_base_va - targets[ti].lo;
            if (extra_const_off < 0 && static_cast<uint64_t>(-extra_const_off) < base_off) {
              base_off -= static_cast<uint64_t>(-extra_const_off);
            }
            stk_min_dyn_off = std::min(stk_min_dyn_off, base_off);
          }
          matched = true;
          break;
        }
      }
      if (!matched) {
        remaining_mem.push_back(mi);
      }
    }

    // Fallback for mixed/escaped pointers (e.g. `select %c, stack_va, %rcx`) that still feed
    // an `addrspace(1)` load/store: replace those arena VA constants with `ptrtoint(arena_ai) + off`
    // so LLVM alias analysis sees that the arena escapes and cannot fold stale loads across them.
    if (!remaining_mem.empty()) {
      llvm::DenseSet<llvm::Instruction*> cone_insts;
      std::deque<llvm::Value*> work;
      for (llvm::Instruction* mi : remaining_mem) {
        llvm::Value* ptr_op = llvm::isa<llvm::LoadInst>(mi) ? llvm::cast<llvm::LoadInst>(mi)->getPointerOperand()
                                                            : llvm::cast<llvm::StoreInst>(mi)->getPointerOperand();
        work.push_back(ptr_op);
      }
      while (!work.empty() && cone_insts.size() < 256) {
        llvm::Value* v = work.front();
        work.pop_front();
        auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
        if (!inst || !cone_insts.insert(inst).second) continue;
        for (llvm::Value* op : inst->operands()) {
          if (llvm::isa<llvm::Instruction>(op)) work.push_back(op);
        }
      }

      llvm::DenseMap<int, llvm::Value*> arena_base_ints;
      for (llvm::Instruction* inst : cone_insts) {
        auto* sw_inst = llvm::dyn_cast<llvm::SwitchInst>(inst);
        auto* intr_inst = llvm::dyn_cast<llvm::IntrinsicInst>(inst);
        for (unsigned oi = 0; oi < inst->getNumOperands(); ++oi) {
          if (sw_inst && oi >= 2) continue;
          if (intr_inst && oi < intr_inst->arg_size() && intr_inst->paramHasAttr(oi, llvm::Attribute::ImmArg)) continue;
          auto* ci = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(oi));
          if (!ci || ci->getBitWidth() != ptr_bits_) continue;
          VA va = ci->getZExtValue();
          for (const auto& tgt : targets) {
            if (tgt.is_subbuf) continue;
            if (tgt.arena_idx == stack_alloca_idx_ && !stk_dyn_used) continue;
            if (va >= tgt.lo && va < tgt.hi) {
              llvm::Value*& base_int = arena_base_ints[tgt.arena_idx];
              if (!base_int) {
                llvm::IRBuilder<> pb(tgt.ai->getNextNode());
                base_int = pb.CreatePtrToInt(tgt.ai, iptr_ty, "karyo_arena_base");
              }
              llvm::IRBuilder<> ab(llvm::cast<llvm::Instruction>(base_int)->getNextNode());
              llvm::Value* repl = ab.CreateAdd(base_int, llvm::ConstantInt::get(iptr_ty, va - tgt.lo));
              inst->setOperand(oi, repl);
              if (tgt.arena_idx == stack_alloca_idx_) {
                stk_dyn_used = true;
                stk_min_dyn_off = std::min<uint64_t>(stk_min_dyn_off, va - tgt.lo);
              }
              break;
            }
          }
        }
      }
    }

    return {stk_dyn_used, stk_min_dyn_off};
  }

  void compact_dynamic_stack_arena(uint64_t min_dyn_off) {
    if (stack_alloca_idx_ < 0) return;
    llvm::AllocaInst* stk_alloca = live_arena_alloca(static_cast<size_t>(stack_alloca_idx_));
    if (!stk_alloca) return;
    const llvm::DataLayout& dl = mod_->getDataLayout();
    uint64_t stk_size = arenas_[stack_alloca_idx_].size;
    uint64_t min_off = std::min(min_dyn_off, stk_size);

    std::vector<llvm::MemSetInst*> memsets;
    std::vector<llvm::GetElementPtrInst*> geps;
    std::vector<llvm::PtrToIntInst*> ptis;
    for (llvm::User* u : stk_alloca->users()) {
      if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(u)) {
        if (msi->getRawDest() != stk_alloca) return;
        memsets.push_back(msi);
      } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
        llvm::APInt ap(64, 0);
        if (gep->accumulateConstantOffset(dl, ap)) {
          int64_t off = ap.getSExtValue();
          if (off < 0) return;
          min_off = std::min<uint64_t>(min_off, static_cast<uint64_t>(off));
        } else if (gep->getNumIndices() != 1 || !gep->getSourceElementType()->isIntegerTy(8)) {
          return;
        }
        geps.push_back(gep);
      } else if (auto* pti = llvm::dyn_cast<llvm::PtrToIntInst>(u)) {
        ptis.push_back(pti);
      } else {
        return;
      }
    }

    uint64_t compact_lo_off = (min_off > 256 ? (min_off - 256) : 0) & ~0xFULL;
    if (compact_lo_off == 0 || compact_lo_off >= stk_size) return;
    uint64_t compact_sz = stk_size - compact_lo_off;

    auto* i8_ty = llvm::Type::getInt8Ty(*ctx_);
    auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
    llvm::IRBuilder<> eb(stk_alloca);
    auto* new_ai = eb.CreateAlloca(llvm::ArrayType::get(i8_ty, compact_sz), nullptr, "karyo_cstack_frame");
    new_ai->setAlignment(llvm::Align(16));
    eb.CreateMemSet(new_ai, llvm::ConstantInt::get(i8_ty, 0), compact_sz, llvm::Align(16));

    for (llvm::GetElementPtrInst* gep : geps) {
      llvm::APInt ap(64, 0);
      if (gep->accumulateConstantOffset(dl, ap)) {
        uint64_t new_off = static_cast<uint64_t>(ap.getSExtValue()) - compact_lo_off;
        llvm::IRBuilder<> gb(gep);
        llvm::Value* new_gep = gb.CreateInBoundsGEP(i8_ty, new_ai, llvm::ConstantInt::get(i64_ty, new_off));
        gep->replaceAllUsesWith(new_gep);
        gep->eraseFromParent();
      } else {
        llvm::Value* idx = gep->getOperand(1);
        llvm::IRBuilder<> gb(gep);
        llvm::Value* adj = gb.CreateSub(idx, llvm::ConstantInt::get(idx->getType(), compact_lo_off));
        gep->setOperand(0, new_ai);
        gep->setOperand(1, adj);
      }
    }
    for (llvm::PtrToIntInst* pti : ptis) {
      llvm::IRBuilder<> pb(pti->getNextNode());
      pti->setOperand(0, new_ai);
      llvm::Value* adj = pb.CreateSub(pti, llvm::ConstantInt::get(pti->getType(), compact_lo_off));
      pti->replaceUsesWithIf(adj, [&](llvm::Use& u) { return u.getUser() != adj; });
    }
    for (llvm::MemSetInst* msi : memsets) {
      msi->eraseFromParent();
    }
    stk_alloca->eraseFromParent();
    arena_allocas_[stack_alloca_idx_] = new_ai;
    arenas_[stack_alloca_idx_].base_va += compact_lo_off;
    arenas_[stack_alloca_idx_].size = compact_sz;
  }

  // Generic, sound intra-block byte-granular store-to-load forwarding for non-escaping allocas.
  // Handles misaligned overlapping stores (e.g. `store i64` at `+2` followed by `store i32` at
  // `+0` then `load i64` at `+0`) that LLVM's SROA/GVN leave unpromoted.
  static bool scalarize_small_byte_allocas(llvm::Function& fn) {
    if (fn.empty()) return false;
    const llvm::DataLayout& dl = fn.getParent()->getDataLayout();
    if (!dl.isLittleEndian()) return false;

    auto is_int_or_intvec = [](llvm::Type* ty, uint32_t& out_bytes) -> bool {
      if (auto* it = llvm::dyn_cast<llvm::IntegerType>(ty)) {
        if (it->getBitWidth() >= 8 && (it->getBitWidth() % 8) == 0) {
          out_bytes = it->getBitWidth() / 8;
          return true;
        }
      } else if (auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
        if (auto* et = llvm::dyn_cast<llvm::IntegerType>(vt->getElementType())) {
          if (et->getBitWidth() >= 8 && (et->getBitWidth() % 8) == 0) {
            out_bytes = (et->getBitWidth() * vt->getNumElements()) / 8;
            return true;
          }
        }
      }
      return false;
    };

    struct AllocaPlan {
      llvm::AllocaInst* ai = nullptr;
      uint64_t bytes = 0;
      std::vector<std::pair<llvm::LoadInst*, uint64_t>> loads;
      std::vector<std::pair<llvm::StoreInst*, uint64_t>> stores;
      std::vector<std::pair<llvm::MemSetInst*, uint64_t>> memsets;
      std::vector<llvm::Instruction*> lifetimes;
      std::vector<llvm::Instruction*> ptr_ops;
    };

    std::vector<AllocaPlan> plans;
    for (llvm::Instruction& inst : fn.getEntryBlock()) {
      auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&inst);
      if (!ai || !ai->isStaticAlloca() || !ai->getAllocatedType()->isAggregateType()) continue;
      auto asz = dl.getTypeAllocSize(ai->getAllocatedType());
      if (asz.isScalable()) continue;
      uint64_t alloc_bytes = asz.getFixedValue();
      if (alloc_bytes == 0 || alloc_bytes > 128) continue;

      AllocaPlan plan;
      plan.ai = ai;
      plan.bytes = alloc_bytes;
      bool ok = true;

      std::vector<llvm::Value*> work{ai};
      std::unordered_set<llvm::Value*> seen{ai};
      while (!work.empty() && ok) {
        llvm::Value* cur = work.back();
        work.pop_back();
        for (llvm::Use& u : cur->uses()) {
          llvm::User* usr = u.getUser();
          if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(usr)) {
            if (seen.insert(gep).second) {
              work.push_back(gep);
              plan.ptr_ops.push_back(gep);
            }
          } else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(usr)) {
            if (seen.insert(bc).second) {
              work.push_back(bc);
              plan.ptr_ops.push_back(bc);
            }
          } else if (auto* li = llvm::dyn_cast<llvm::LoadInst>(usr)) {
            uint32_t sz = 0;
            llvm::APInt off(dl.getIndexTypeSizeInBits(cur->getType()), 0);
            llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
            int64_t soff = off.getSExtValue();
            if (li->isVolatile() || li->getPointerOperand() != cur || base != ai ||
                !is_int_or_intvec(li->getType(), sz) || soff < 0 || static_cast<uint64_t>(soff) + sz > alloc_bytes) {
              ok = false;
              break;
            }
            plan.loads.emplace_back(li, static_cast<uint64_t>(soff));
          } else if (auto* si = llvm::dyn_cast<llvm::StoreInst>(usr)) {
            uint32_t sz = 0;
            llvm::APInt off(dl.getIndexTypeSizeInBits(cur->getType()), 0);
            llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
            int64_t soff = off.getSExtValue();
            if (si->isVolatile() || si->getPointerOperand() != cur || si->getValueOperand() == cur || base != ai ||
                !is_int_or_intvec(si->getValueOperand()->getType(), sz) || soff < 0 ||
                static_cast<uint64_t>(soff) + sz > alloc_bytes) {
              ok = false;
              break;
            }
            plan.stores.emplace_back(si, static_cast<uint64_t>(soff));
          } else if (auto* msi = llvm::dyn_cast<llvm::MemSetInst>(usr)) {
            auto* len_ci = llvm::dyn_cast<llvm::ConstantInt>(msi->getLength());
            llvm::APInt off(dl.getIndexTypeSizeInBits(cur->getType()), 0);
            llvm::Value* base = cur->stripAndAccumulateConstantOffsets(dl, off, /*AllowNonInbounds=*/true);
            int64_t soff = off.getSExtValue();
            if (msi->isVolatile() || msi->getRawDest() != cur || !len_ci || base != ai || soff < 0 ||
                static_cast<uint64_t>(soff) + len_ci->getZExtValue() > alloc_bytes) {
              ok = false;
              break;
            }
            plan.memsets.emplace_back(msi, static_cast<uint64_t>(soff));
          } else if (auto* ii = llvm::dyn_cast<llvm::IntrinsicInst>(usr)) {
            auto id = ii->getIntrinsicID();
            if (id == llvm::Intrinsic::lifetime_start || id == llvm::Intrinsic::lifetime_end) {
              plan.lifetimes.push_back(ii);
            } else {
              ok = false;
              break;
            }
          } else {
            ok = false;
            break;
          }
        }
      }
      if (ok && (!plan.loads.empty() || !plan.stores.empty() || !plan.memsets.empty()) &&
          !ai->getName().starts_with("karyo_regs") && plan.loads.size() + plan.stores.size() <= 128) {
        plans.push_back(std::move(plan));
      }
    }

    if (plans.empty()) return false;

    for (auto& plan : plans) {
      llvm::IRBuilder<> eb(plan.ai);
      auto* i8_ty = eb.getInt8Ty();
      std::vector<llvm::AllocaInst*> byte_ais(plan.bytes);
      for (uint64_t b = 0; b < plan.bytes; ++b) {
        byte_ais[b] = eb.CreateAlloca(i8_ty, nullptr);
      }

      for (auto [msi, off] : plan.memsets) {
        llvm::IRBuilder<> B(msi);
        uint64_t len = llvm::cast<llvm::ConstantInt>(msi->getLength())->getZExtValue();
        llvm::Value* v8 = msi->getValue();
        for (uint64_t b = 0; b < len; ++b) {
          B.CreateStore(v8, byte_ais[off + b]);
        }
        msi->eraseFromParent();
      }

      for (auto [si, off] : plan.stores) {
        llvm::IRBuilder<> B(si);
        llvm::Value* val = si->getValueOperand();
        uint32_t sz = 0;
        is_int_or_intvec(val->getType(), sz);
        if (val->getType()->isVectorTy()) {
          val = B.CreateBitCast(val, B.getIntNTy(sz * 8));
        }
        for (uint32_t b = 0; b < sz; ++b) {
          llvm::Value* bv = val;
          if (sz > 1) {
            if (b > 0) bv = B.CreateLShr(bv, b * 8);
            bv = B.CreateTrunc(bv, i8_ty);
          }
          B.CreateStore(bv, byte_ais[off + b]);
        }
        si->eraseFromParent();
      }

      for (auto [li, off] : plan.loads) {
        llvm::IRBuilder<> B(li);
        uint32_t sz = 0;
        is_int_or_intvec(li->getType(), sz);
        auto* wide_ty = B.getIntNTy(sz * 8);
        llvm::Value* acc = nullptr;
        for (uint32_t b = 0; b < sz; ++b) {
          llvm::Value* lb = B.CreateLoad(i8_ty, byte_ais[off + b]);
          if (sz == 1) {
            acc = lb;
          } else {
            llvm::Value* ext = B.CreateZExt(lb, wide_ty);
            if (b > 0) ext = B.CreateShl(ext, b * 8);
            acc = acc ? B.CreateOr(acc, ext) : ext;
          }
        }
        if (li->getType()->isVectorTy()) {
          acc = B.CreateBitCast(acc, li->getType());
        }
        li->replaceAllUsesWith(acc);
        li->eraseFromParent();
      }

      for (llvm::Instruction* ii : plan.lifetimes) {
        ii->eraseFromParent();
      }
      bool progress = true;
      while (progress) {
        progress = false;
        for (auto it = plan.ptr_ops.rbegin(); it != plan.ptr_ops.rend(); ++it) {
          if (*it && (*it)->use_empty()) {
            (*it)->eraseFromParent();
            *it = nullptr;
            progress = true;
          }
        }
      }
      if (plan.ai->use_empty()) {
        plan.ai->eraseFromParent();
      }
    }
    return true;
  }

  bool resolve_folded_constant_indirect_calls() {
    if (!out_fn_ || out_fn_->empty()) return false;
    auto* iptr_ty = llvm::Type::getIntNTy(*ctx_, ptr_bits_);
    ConcolicState empty_st;
    empty_st.regs.assign(reg_buf_size_, 0);
    empty_st.reg_known = KnownSet(reg_buf_size_);

    std::vector<llvm::CallInst*> to_erase;
    std::vector<llvm::Instruction*> maybe_dead_ptrs;
    std::unordered_set<std::string> candidate_sentinel_sites;
    const VA ptr_mask = (ptr_bits_ == 64) ? ~0ULL : ((1ULL << ptr_bits_) - 1ULL);
    const VA sentinel_masked = opts_.sentinel_va & ptr_mask;
    bool changed = false;

    for (llvm::BasicBlock& bb : *out_fn_) {
      for (llvm::Instruction& inst : bb) {
        auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
        if (!call) continue;
        if (call->getCalledFunction() && call->getCalledFunction()->getName() == "karyo.jump_indirect" &&
            call->arg_size() >= 1) {
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
              ci && ci->getBitWidth() <= 64 && (ci->getZExtValue() & ptr_mask) == sentinel_masked) {
            if (auto* md = call->getMetadata("karyo.site"); md && md->getNumOperands() >= 1) {
              if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
                candidate_sentinel_sites.insert(mds->getString().str());
              }
            }
            to_erase.push_back(call);
            changed = true;
          }
          continue;
        }
        if (call->getCalledFunction() != nullptr || call->getType() != iptr_ty) continue;
        llvm::Value* callee = call->getCalledOperand();
        if (!callee || llvm::Operator::getOpcode(callee) != llvm::Instruction::IntToPtr) continue;
        auto* ci = llvm::dyn_cast<llvm::ConstantInt>(llvm::cast<llvm::Operator>(callee)->getOperand(0));
        if (!ci || ci->getBitWidth() > 64) continue;

        VA target = ci->getZExtValue();
        CallEffect eff;
        TargetKind kind = classify_target(empty_st, /*has_target=*/true, target, /*is_call_or_jmp_out=*/true, eff);
        if (kind != TargetKind::ExternalCall || eff.symbol_name.empty()) continue;

        int arity = eff.arity;
        if (auto* existing = mod_->getFunction(eff.symbol_name)) {
          if (existing->getReturnType() != iptr_ty || existing->isVarArg()) continue;
          bool sig_ok = true;
          for (const llvm::Argument& arg : existing->args()) {
            if (arg.getType() != iptr_ty) {
              sig_ok = false;
              break;
            }
          }
          if (!sig_ok) continue;
          arity = static_cast<int>(existing->arg_size());
        } else if (arity < 0) {
          arity = static_cast<int>(call->arg_size());
        }
        arity = std::clamp(arity, 0, 12);

        bool args_ok = true;
        std::vector<llvm::Value*> call_args;
        call_args.reserve(static_cast<size_t>(arity));
        for (int a = 0; a < arity; ++a) {
          if (static_cast<unsigned>(a) < call->arg_size()) {
            llvm::Value* av = call->getArgOperand(static_cast<unsigned>(a));
            if (av->getType() != iptr_ty) {
              args_ok = false;
              break;
            }
            call_args.push_back(av);
          } else {
            call_args.push_back(llvm::ConstantInt::get(iptr_ty, 0));
          }
        }
        if (!args_ok) continue;

        std::vector<llvm::Type*> arg_tys(static_cast<size_t>(arity), iptr_ty);
        auto* ext_ty = llvm::FunctionType::get(iptr_ty, arg_tys, false);
        auto ext_fn = mod_->getOrInsertFunction(eff.symbol_name, ext_ty);

        llvm::IRBuilder<> B(call);
        llvm::CallInst* repl = B.CreateCall(ext_fn, call_args);
        if (eff.is_noreturn) {
          if (auto* fdecl = llvm::dyn_cast<llvm::Function>(ext_fn.getCallee())) {
            fdecl->setDoesNotReturn();
          }
          repl->setDoesNotReturn();
        }
        call->replaceAllUsesWith(repl);
        to_erase.push_back(call);
        if (auto* itp = llvm::dyn_cast<llvm::Instruction>(callee)) {
          maybe_dead_ptrs.push_back(itp);
        }
        changed = true;
      }
    }

    if (!changed) return false;
    for (llvm::CallInst* c : to_erase) {
      c->eraseFromParent();
    }
    if (!candidate_sentinel_sites.empty()) {
      for (llvm::BasicBlock& bb : *out_fn_) {
        for (llvm::Instruction& inst : bb) {
          auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
          if (!call || !call->getCalledFunction() || call->getCalledFunction()->getName() != "karyo.jump_indirect") {
            continue;
          }
          if (auto* md = call->getMetadata("karyo.site"); md && md->getNumOperands() >= 1) {
            if (auto* mds = llvm::dyn_cast<llvm::MDString>(md->getOperand(0))) {
              candidate_sentinel_sites.erase(mds->getString().str());
            }
          }
        }
      }
      opt_resolved_sentinel_sites_.insert(candidate_sentinel_sites.begin(), candidate_sentinel_sites.end());
    }
    if (auto* jfn = mod_->getFunction("karyo.jump_indirect"); jfn && jfn->use_empty()) {
      jfn->eraseFromParent();
    }
    for (llvm::Instruction* p : maybe_dead_ptrs) {
      if (p && p->use_empty()) p->eraseFromParent();
    }
    if (!auto_bound_syms_.empty()) {
      auto* nmd = mod_->getOrInsertNamedMetadata("karyo.extern_syms");
      nmd->clearOperands();
      auto* i64_ty = llvm::Type::getInt64Ty(*ctx_);
      for (const auto& [sym, va] : auto_bound_syms_) {
        llvm::Metadata* ops[2] = {llvm::MDString::get(*ctx_, sym),
                                  llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i64_ty, va))};
        nmd->addOperand(llvm::MDNode::get(*ctx_, ops));
      }
    }
    return true;
  }

  void run_three_round_optimization(LiftedModule& lm) {
    // Build a constant-folding overlay view where PE IAT slots are Volatile so data loads
    // from `[__imp_Foo]` are never folded into synthetic `0x7DF00xxx` stub addresses.
    OverlayMap fold_ov = overlay_;
    std::vector<uint8_t> dummy_ptr(ptr_bytes_, 0);
    for (const auto& [iat_va, _] : iat_imports_) {
      fold_ov.add_region(iat_va, dummy_ptr, MemoryMutability::Volatile, "iat_volatile");
    }

    // Pre-carve external-call stack buffers into small isolated sub-allocas and anchor
    // sub-buffers (plus live arenas when dynamic `addrspace(1)` accesses exist) during Round 1
    // so `%karyo_regs` scalarizes into SSA PHIs first, allowing dynamic arena accesses (e.g.
    // `rep stosb` or indexed stack buffers) to be re-homed onto their arena alloca before SROA.
    auto sub_bufs = precarve_ext_stack_subbuffers();
    auto* keep_ty = llvm::FunctionType::get(llvm::Type::getVoidTy(*ctx_), {llvm::PointerType::get(*ctx_, 0)}, false);
    auto keep_fn = mod_->getOrInsertFunction("__karyo_keep_subbuf", keep_ty);
    std::vector<llvm::WeakVH> keep_calls;
    bool has_dyn_as1 = false;
    for (auto& BB : *out_fn_) {
      for (auto& I : BB) {
        if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&I)) {
          if (ld->getPointerAddressSpace() == kTargetAS && !llvm::isa<llvm::Constant>(ld->getPointerOperand())) {
            has_dyn_as1 = true;
            break;
          }
        } else if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&I)) {
          if (st->getPointerAddressSpace() == kTargetAS && !llvm::isa<llvm::Constant>(st->getPointerOperand())) {
            has_dyn_as1 = true;
            break;
          }
        }
      }
      if (has_dyn_as1) break;
    }
    if (!sub_bufs.empty() || has_dyn_as1) {
      for (const auto& sb : sub_bufs) {
        if (auto* ai = sb.live_alloca()) {
          llvm::IRBuilder<> kb(ai->getNextNode());
          keep_calls.push_back(kb.CreateCall(keep_fn, {ai}));
        }
      }
      if (has_dyn_as1) {
        for (size_t i = 0; i < arena_allocas_.size(); ++i) {
          if (auto* ai = live_arena_alloca(i)) {
            llvm::IRBuilder<> kb(ai->getNextNode());
            keep_calls.push_back(kb.CreateCall(keep_fn, {ai}));
          }
        }
      }
    }

    auto promote_all_arenas = [&](bool allow_create_new) {
      for (size_t i = 0; i < arenas_.size(); ++i) {
        if (arenas_[i].size == 0) continue;
        std::string aname =
            arenas_[i].name.empty() ? ("karyo_arena_" + std::to_string(i)) : sanitize_ident(arenas_[i].name);
        if (!allow_create_new) {
          bool exists = false;
          for (auto& I : out_fn_->getEntryBlock()) {
            if (auto* ai = llvm::dyn_cast<llvm::AllocaInst>(&I); ai && ai->getName() == aname) {
              exists = true;
              break;
            }
          }
          if (!exists) continue;
        }
        lm.promote_memory_arena(arenas_[i].base_va, static_cast<uint32_t>(arenas_[i].size), aname,
                                /*zero_init=*/true);
      }
    };

    // Promote already-constant `addrspace(1)` accesses into existing arenas BEFORE Round-1 SROA
    // so SROA never drops stores whose loads are still in `addrspace(1)`.
    lm.fold_overlay_constants(fold_ov);
    promote_all_arenas(/*allow_create_new=*/true);

    // Round 1: Collapse straight-line handler blocks + SROA on `%karyo_regs` & unanchored arenas
    lm.run_passes("simplifycfg,sroa,early-cse,partial_reg_cleanup,instcombine,mba_simplify,instcombine,simplifycfg",
                  &fold_ov);

    // Attach pointer-induction loops and dynamic arena-derived `addrspace(1)` accesses to their
    // sub-buffer / arena allocas, then release the anchors for Round 2/3 optimization.
    attach_induction_loops_to_subbuffers(sub_bufs);
    auto [stk_dyn_used, stk_min_dyn_off] = attach_dynamic_accesses_to_arenas(sub_bufs);
    for (const llvm::WeakVH& vh : keep_calls) {
      if (auto* kc = llvm::dyn_cast_or_null<llvm::CallInst>(vh); kc && kc->getParent()) {
        kc->eraseFromParent();
      }
    }
    if (auto* kf = mod_->getFunction("__karyo_keep_subbuf"); kf && kf->use_empty()) {
      kf->eraseFromParent();
    }
    if (stk_dyn_used) {
      compact_dynamic_stack_arena(stk_min_dyn_off);
    }

    // Promote newly-constant `addrspace(1)` accesses into still-live arenas and
    // fold Constant `OverlayMap` loads (never recreating an already-scalarized zero-init arena!).
    lm.fold_overlay_constants(fold_ov);
    promote_all_arenas(/*allow_create_new=*/false);

    // Round 2: SROA on `%vmctx` & `%karyo_cstack` + byte-granular forwarding + GVN + DSE + MBA
    lm.forward_alloca_loads();
    std::string r2 = "sroa,early-cse,gvn,partial_reg_cleanup,instcombine,mba_simplify,simplifycfg,dse,adce,simplifycfg";
    if (opts_.run_cobra_mba) {
      r2 += ",cobra_mba,instcombine";
    }
    lm.run_passes(r2, &fold_ov);
    lm.fold_overlay_constants(fold_ov);

    // Remap external-call stack sync helpers & materialize compact local stack frame if needed
    remap_ext_stack_helpers_and_frame(lm);

    // Round 3: Collapse split 32/64-bit PHIs + full LLVM O3 (or custom `opt_pipeline`) +
    // byte-granular scalarization/forwarding for any misaligned overlapping non-escaping allocas.
    const std::string round3_pipe =
        opts_.opt_pipeline.empty() ? "cleanup_split_phis,default<O3>,mba_simplify,adce" : opts_.opt_pipeline;
    lm.run_passes(round3_pipe, &fold_ov);
    bool byte_changed = scalarize_small_byte_allocas(*out_fn_);
    byte_changed |= (lm.forward_alloca_loads() > 0);
    if (byte_changed) {
      lm.run_passes(round3_pipe, &fold_ov);
    }
    if (resolve_folded_constant_indirect_calls()) {
      lm.run_passes("dce,adce,simplifycfg", &fold_ov);
    }
  }

  const PEImage& image_;
  Disassembler& disasm_;
  SleighEngine* sleigh_ = nullptr;
  OverlayMap overlay_;
  ConcolicOptions opts_;
  std::string fname_;
  std::unique_ptr<LiftedModule> raw_lm_;
  Arch arch_;
  uint32_t ptr_bytes_;
  uint32_t ptr_bits_;

  uint32_t reg_buf_size_ = 0;
  uint32_t dynamic_reg_cursor_ = 0;
  std::vector<CompactReg> compact_regs_;
  std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> reg_by_name_;
  std::vector<CompactReg> dyn_regs_;
  std::unordered_set<uint32_t> gpr64_compact_offs_;
  std::unordered_set<uint64_t> flag_sleigh_offsets_;
  std::string sp_reg_name_;
  std::string ret_reg_name_;

  std::unordered_map<VA, IATImportBinding> synth_imports_;
  std::unordered_map<VA, IATImportBinding> iat_imports_;
  VA image_lo_ = 0;
  VA image_hi_ = 0;
  std::vector<std::pair<VA, VA>> exec_ranges_;

  llvm::LLVMContext* ctx_ = nullptr;
  llvm::Module* mod_ = nullptr;
  llvm::Function* out_fn_ = nullptr;
  llvm::BasicBlock* entry_bb_ = nullptr;
  llvm::AllocaInst* out_regs_ = nullptr;

  std::vector<MemoryArenaSpec> arenas_;
  std::vector<llvm::WeakVH> arena_allocas_;
  int stack_alloca_idx_ = -1;
  VA stack_arena_end_ = 0;

  BlockCacheMap* block_cache_ = nullptr;
  std::map<NodeKey, llvm::BasicBlock*> node_bb_;
  std::map<NodeKey, std::vector<llvm::BasicBlock*>> node_fork_bbs_;
  std::map<NodeKey, ConcreteDeps> node_cf_deps_;
  std::map<NodeKey, ConcolicState> node_entry_state_;
  std::map<NodeKey, std::map<NodeKey, ConcolicState>> incoming_edges_;
  std::map<NodeKey, std::set<NodeKey>> outgoing_edges_;
  std::map<NodeKey, uint32_t> node_revisits_;
  std::deque<NodeKey> worklist_;
  std::set<NodeKey> in_queue_;
  std::unordered_set<VA> seen_vpcs_;
  std::vector<ConcolicUnresolvedSite> max_nodes_unresolved_;

  struct JumpIndirectSite {
    uint64_t site_id = 0;
    llvm::CallInst* call = nullptr;
    llvm::Value* target_expr = nullptr;
    llvm::BasicBlock* bb = nullptr;
    NodeKey from_nk;
    ConcolicState st;
    bool is_tail_call = false;
    bool is_call_xfer = false;
    std::string target_kind = "symbolic";
    std::optional<std::pair<VA, VA>> two_vals;
    llvm::SwitchInst* parent_sw = nullptr;
    std::string base_bb_name{};
    std::unordered_set<VA> forced_cases{};
  };
  llvm::Value* emit_clobber_reg_value(uint32_t reg_off, uint32_t sz, uint64_t clobber_site_id, llvm::IRBuilder<>& ir) {
    unsigned bits = sz * 8;
    auto* clob_ty = llvm::Type::getIntNTy(*ctx_, bits);
    std::string fn_name = "karyo.intrinsic.clobber_reg.i" + std::to_string(bits);
    auto* fn_ty = llvm::FunctionType::get(clob_ty, {ir.getInt32Ty(), ir.getInt64Ty()}, false);
    auto fn_cal = mod_->getOrInsertFunction(fn_name, fn_ty);
    if (auto* fdecl = llvm::dyn_cast<llvm::Function>(fn_cal.getCallee())) {
      fdecl->setDoesNotAccessMemory();
      fdecl->setDoesNotThrow();
      fdecl->setWillReturn();
    }
    return ir.CreateCall(fn_cal, {ir.getInt32(reg_off), ir.getInt64(clobber_site_id)});
  }

  uint64_t next_site_id_ = 1;
  uint64_t next_clobber_site_id_ = 1;
  std::map<std::pair<VA, uint32_t>, uint64_t> twoval_site_origins_;
  uint64_t next_twoval_origin_id_ = 1;
  std::unordered_map<uint64_t, std::string> site_id_to_bname_;
  std::unordered_map<std::string, JumpIndirectSite> indirect_sites_;
  std::unordered_set<std::string> opt_resolved_sentinel_sites_;
  std::vector<ConcolicUnresolvedSite> opt_unresolved_sites_;
  std::unordered_map<VA, FunctionSummary> summary_cache_;
  std::map<std::string, VA> auto_bound_syms_;
  ConcolicReport rep_;
};

uint64_t compute_overlay_fingerprint(const OverlayMap& ov) {
  uint64_t h = kFnv1aOffset;
  h ^= ov.layer_count();
  h *= kFnv1aPrime;
  for (const auto& r : ov.regions()) {
    h ^= r.va;
    h *= kFnv1aPrime;
    h ^= r.data.size();
    h *= kFnv1aPrime;
    h ^= static_cast<uint64_t>(r.mutability);
    h *= kFnv1aPrime;
    for (uint8_t b : r.data) {
      h ^= b;
      h *= kFnv1aPrime;
    }
  }
  return h;
}

}  // namespace

struct ConcolicSession {
  std::unique_ptr<ExplorerSession> impl;
  std::atomic<bool> consumed{false};
};

struct ConcolicExplorer::Impl {
  std::unordered_map<VA, std::shared_ptr<const CachedBlock>> block_cache;
  uint64_t overlay_fp = 0;

  void sync_overlay(const OverlayMap& ov) {
    uint64_t fp = compute_overlay_fingerprint(ov);
    if (fp != overlay_fp) {
      block_cache.clear();
      overlay_fp = fp;
    }
  }
};

ConcolicExplorer::ConcolicExplorer(const PEImage& image, Disassembler& disasm, SleighEngine& sleigh)
    : image_(image), disasm_(disasm), sleigh_(sleigh), impl_(std::make_unique<Impl>()) {}

ConcolicExplorer::~ConcolicExplorer() = default;

void ConcolicExplorer::clear_cache() {
  impl_->block_cache.clear();
  impl_->overlay_fp = 0;
}

size_t ConcolicExplorer::cached_block_count() const {
  return impl_->block_cache.size();
}

ConcolicReport ConcolicExplorer::explore(const OverlayMap& overlay, const ConcolicOptions& opts) {
  impl_->sync_overlay(overlay);
  if (opts.resume_session) {
    if (opts.resume_session->consumed.exchange(true) || !opts.resume_session->impl) {
      throw std::invalid_argument(
          "ConcolicExplorer::explore: resume_from session was already consumed by a prior resume call");
    }
    VA prev_va = opts.resume_session->impl->entry_va();
    if (opts.entry_va != 0 && opts.entry_va != prev_va) {
      opts.resume_session->consumed.store(false);
      throw std::invalid_argument("ConcolicExplorer::explore: entry_va does not match resumed session entry_va");
    }
    auto next_sess = std::make_shared<ConcolicSession>();
    next_sess->impl = std::move(opts.resume_session->impl);
    next_sess->impl->rebind_host(sleigh_, impl_->block_cache);
    return next_sess->impl->resume(overlay, opts, next_sess);
  }
  if (opts.entry_va == 0) {
    throw std::invalid_argument("ConcolicExplorer::explore requires a non-zero entry_va");
  }
  auto sess = std::make_shared<ConcolicSession>();
  sess->impl = std::make_unique<ExplorerSession>(image_, disasm_, sleigh_, overlay, opts, impl_->block_cache);
  return sess->impl->run(sess);
}

std::vector<ConcolicReport> ConcolicExplorer::explore_batch(const OverlayMap& overlay,
                                                            const std::vector<ConcolicOptions>& batch_opts) {
  for (const auto& opts : batch_opts) {
    if (opts.entry_va == 0 && !opts.resume_session) {
      throw std::invalid_argument("ConcolicExplorer::explore_batch requires non-zero entry_va");
    }
  }
  impl_->sync_overlay(overlay);
  const size_t n = batch_opts.size();
  std::vector<ConcolicReport> out(n);
  if (n <= 1) {
    if (n == 1) {
      out[0] = explore(overlay, batch_opts[0]);
    }
    return out;
  }

  unsigned hw = std::thread::hardware_concurrency();
  size_t num_workers = std::min<size_t>(n, std::min<size_t>(4, hw ? hw : 4));
  std::vector<std::unordered_map<VA, std::shared_ptr<const CachedBlock>>> worker_caches(num_workers);
  for (size_t w = 0; w < num_workers; ++w) {
    worker_caches[w] = impl_->block_cache;
  }

  std::atomic<size_t> next_idx{0};
  std::exception_ptr first_err;
  std::mutex err_mu;
  std::vector<std::thread> threads;
  threads.reserve(num_workers);

  for (size_t w = 0; w < num_workers; ++w) {
    threads.emplace_back([&, w]() {
      try {
        SleighEngine worker_sleigh(image_.arch());
        auto& wcache = worker_caches[w];
        while (true) {
          size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= n) break;
          if (batch_opts[idx].resume_session) {
            if (batch_opts[idx].resume_session->consumed.exchange(true) || !batch_opts[idx].resume_session->impl) {
              throw std::invalid_argument("ConcolicExplorer::explore_batch: resume_from session was already consumed");
            }
            auto next_sess = std::make_shared<ConcolicSession>();
            next_sess->impl = std::move(batch_opts[idx].resume_session->impl);
            next_sess->impl->rebind_host(worker_sleigh, wcache);
            out[idx] = next_sess->impl->resume(overlay, batch_opts[idx], next_sess);
          } else {
            auto sess = std::make_shared<ConcolicSession>();
            sess->impl =
                std::make_unique<ExplorerSession>(image_, disasm_, worker_sleigh, overlay, batch_opts[idx], wcache);
            out[idx] = sess->impl->run(sess);
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    });
  }
  for (auto& t : threads)
    t.join();
  if (first_err) std::rethrow_exception(first_err);

  for (auto& wcache : worker_caches) {
    for (auto& [va, cb] : wcache) {
      impl_->block_cache.try_emplace(va, std::move(cb));
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (out[i].session && out[i].session->impl) {
      out[i].session->impl->rebind_host(sleigh_, impl_->block_cache);
    }
  }
  return out;
}

}  // namespace karyo
