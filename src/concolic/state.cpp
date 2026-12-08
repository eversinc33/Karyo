#include "state.hpp"

#include <karyo/ir_semantics.hpp>

#include <llvm/ADT/DenseSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <cctype>
#include <limits>

namespace karyo {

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

void SymMemOverlay::invalidate_if(const std::function<bool(VA)>& pred, int16_t sym_kind, bool mark_absent) {
  for (auto& [page_idx, page_ptr] : pages_) {
    VA base_va = page_idx << 8;
    const Page& p = *page_ptr;
    bool need_mut = false;
    for (unsigned i = 0; i < 256; ++i) {
      bool target_slot = (p[i] >= 0) || (mark_absent && p[i] == kAbsent);
      if (target_slot && pred(base_va + i)) {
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
      bool target_slot = (mp[i] >= 0) || (mark_absent && mp[i] == kAbsent);
      if (target_slot && pred(base_va + i)) {
        mp[i] = sym_kind;
      }
    }
  }
}

void SymMemOverlay::invalidate_range(VA lo, VA hi, int16_t sym_kind, bool mark_absent) {
  if (lo >= hi) return;
  if (!mark_absent && pages_.empty()) return;
  uint64_t lo_page = lo >> 8;
  uint64_t hi_page = (hi - 1) >> 8;
  if (!mark_absent) {
    for (auto it = pages_.lower_bound(lo_page); it != pages_.end() && it->first <= hi_page; ++it) {
      unsigned i_lo = (it->first == lo_page) ? static_cast<unsigned>(lo & 0xFF) : 0u;
      unsigned i_hi = (it->first == hi_page) ? static_cast<unsigned>((hi - 1) & 0xFF) + 1u : 256u;
      const Page& p = *it->second;
      bool need_mut = false;
      for (unsigned i = i_lo; i < i_hi; ++i) {
        if (p[i] >= 0) {
          need_mut = true;
          break;
        }
      }
      if (!need_mut) continue;
      if (it->second.use_count() > 1) {
        it->second = std::make_shared<Page>(*it->second);
      }
      Page& mp = *it->second;
      for (unsigned i = i_lo; i < i_hi; ++i) {
        if (mp[i] >= 0) mp[i] = sym_kind;
      }
    }
    return;
  }

  auto get_shared_sym_page = [](int16_t sk) -> PagePtr {
    static const PagePtr kDirtyPage = [] {
      auto p = std::make_shared<Page>();
      p->fill(kDirtySym);
      return p;
    }();
    static const PagePtr kCleanPage = [] {
      auto p = std::make_shared<Page>();
      p->fill(kCleanSym);
      return p;
    }();
    if (sk == kDirtySym) return kDirtyPage;
    if (sk == kCleanSym) return kCleanPage;
    return nullptr;
  };

  for (uint64_t pk = lo_page; pk <= hi_page; ++pk) {
    unsigned i_lo = (pk == lo_page) ? static_cast<unsigned>(lo & 0xFF) : 0u;
    unsigned i_hi = (pk == hi_page) ? static_cast<unsigned>((hi - 1) & 0xFF) + 1u : 256u;
    auto it = pages_.find(pk);
    if (it == pages_.end()) {
      if (i_lo == 0 && i_hi == 256) {
        if (PagePtr shared = get_shared_sym_page(sym_kind)) {
          pages_.emplace(pk, std::move(shared));
          continue;
        }
      }
      auto p = std::make_shared<Page>();
      p->fill(kAbsent);
      for (unsigned i = i_lo; i < i_hi; ++i) {
        (*p)[i] = sym_kind;
      }
      pages_.emplace(pk, std::move(p));
      continue;
    }
    const Page& p = *it->second;
    bool need_mut = false;
    for (unsigned i = i_lo; i < i_hi; ++i) {
      if (p[i] >= 0 || p[i] == kAbsent || (sym_kind == kDirtySym && p[i] == kCleanSym)) {
        need_mut = true;
        break;
      }
    }
    if (!need_mut) continue;
    if (it->second.use_count() > 1) {
      it->second = std::make_shared<Page>(*it->second);
    }
    Page& mp = *it->second;
    for (unsigned i = i_lo; i < i_hi; ++i) {
      if (mp[i] >= 0 || mp[i] == kAbsent || (sym_kind == kDirtySym && mp[i] == kCleanSym)) mp[i] = sym_kind;
    }
  }
}

// ============================================================================
// StateExpr, ConcolicStateView & ConcolicOptions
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

void ConcolicOptions::normalize_for_arch(Arch arch) {
  if (arch != Arch::X86) return;
  if (stack_base == kDefaultStackBase64) stack_base = kDefaultStackBase32;
  if (stack_top == kDefaultStackTop64) stack_top = kDefaultStackTop32;
  if (sentinel_va == kDefaultSentinelVa64) sentinel_va = kDefaultSentinelVa32;
  sentinel_va &= 0xFFFFFFFFULL;
  if (teb_base == kDefaultTebBase64) teb_base = kDefaultTebBase32;
}

// ============================================================================
// Internal State Helpers & Stack-Alias Range Analysis
// ============================================================================

namespace concolic {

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

std::optional<uint64_t> StateViewImpl::read_reg(const std::string& name) const {
  auto it = reg_lookup.find(to_upper_ascii(name));
  if (it == reg_lookup.end()) return std::nullopt;
  auto [off, sz] = it->second;
  if (sz > 8 || !st.reg_known.known(off, sz)) return std::nullopt;
  return load_le_apint(st.regs.data() + off, sz).getZExtValue();
}

std::optional<uint64_t> StateViewImpl::read_mem(VA va, uint32_t size) const {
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

bool may_alias_local_stack(llvm::Value* addr_ir, const ConcolicState& st, VA stack_base, VA stack_arena_end,
                           const llvm::AllocaInst* regs_alloca, const llvm::DataLayout& dl) {
  if (!addr_ir || stack_base >= stack_arena_end) return false;
  llvm::SmallVector<llvm::Value*, 32> wl;
  llvm::DenseSet<llvm::Value*> vis;
  wl.push_back(addr_ir);
  vis.insert(addr_ir);
  size_t visited_nodes = 0;
  while (!wl.empty()) {
    llvm::Value* v = wl.pop_back_val();
    if (++visited_nodes > 256) return true;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      if (ci->getBitWidth() <= 64) {
        VA cva = ci->getZExtValue();
        if (cva >= stack_base && cva < stack_arena_end) return true;
      }
      continue;
    }
    if (llvm::isa<llvm::AllocaInst>(v)) {
      if (v != regs_alloca) return true;
      continue;
    }
    if (llvm::isa<llvm::Argument>(v)) continue;
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      for (llvm::Value* op : ce->operands()) {
        if (vis.insert(op).second) wl.push_back(op);
      }
      continue;
    }
    if (llvm::isa<llvm::Constant>(v)) continue;
    if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(v)) {
      llvm::Value* ptr = ld->getPointerOperand();
      uint64_t reg_off = 0;
      bool is_reg_load = false;
      if (regs_alloca && ptr == regs_alloca) {
        is_reg_load = true;
        reg_off = 0;
      } else if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr)) {
        if (regs_alloca && gep->getPointerOperand() == regs_alloca && gep->getNumIndices() == 1) {
          if (auto* idx_ci = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1))) {
            is_reg_load = true;
            reg_off = idx_ci->getZExtValue();
          }
        }
      }
      if (is_reg_load) {
        uint64_t load_sz = dl.getTypeStoreSize(ld->getType());
        if (st.reg_stack_taint.any(reg_off, load_sz)) return true;
        continue;
      }
      if (st.stack_addr_escaped) return true;
      llvm::APInt const_off(dl.getIndexTypeSizeInBits(ptr->getType()), 0);
      llvm::Value* const_base = ptr->stripAndAccumulateConstantOffsets(dl, const_off, true);
      if (llvm::isa<llvm::AllocaInst>(const_base) && const_base != regs_alloca) {
        if (st.sym_stack_ptr_spilled) return true;
        continue;
      }
      llvm::Value* ubase = ptr->stripPointerCastsAndAliases();
      while (auto* gep = llvm::dyn_cast<llvm::GEPOperator>(ubase)) {
        ubase = gep->getPointerOperand()->stripPointerCastsAndAliases();
      }
      if (llvm::isa<llvm::AllocaInst>(ubase) && ubase != regs_alloca) {
        if (st.sym_stack_ptr_spilled || !st.mem_stack_ptr.empty()) return true;
        continue;
      }
      if (st.sym_stack_ptr_spilled || !st.mem_stack_ptr.empty()) {
        if (vis.insert(ptr).second) wl.push_back(ptr);
      }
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

namespace {

constexpr uint64_t kMaxBoundedOffset = 0x10000ULL;

// Computes sound unsigned [lo, hi] bounds for small non-negative index/offset expressions.
bool try_compute_small_unsigned_bounds(llvm::Value* v, const llvm::DataLayout& dl, uint64_t& out_lo, uint64_t& out_hi) {
  return ir::try_compute_unsigned_bounds(v, dl, out_lo, out_hi, 8) && out_hi <= kMaxBoundedOffset;
}

// Soundly narrows a stack-aliasing address expression to a byte interval [out_lo, out_hi)
// (with out_lo > out_hi meaning the expression provably does not touch the stack).
bool try_narrow_stack_addr(llvm::Value* v, uint32_t store_size, const ConcolicState& st, VA stack_base,
                           VA stack_arena_end, const llvm::AllocaInst* regs_alloca, const llvm::DataLayout& dl,
                           const llvm::AllocaInst* stack_alloca, VA& out_lo, VA& out_hi, int depth) {
  if (!v || depth > 10 || !v->getType()->isIntegerTy()) return false;
  unsigned bw = v->getType()->getIntegerBitWidth();
  if (bw == 0 || bw > 64) return false;
  const uint64_t bw_max = (bw == 64) ? std::numeric_limits<VA>::max() : ((1ULL << bw) - 1ULL);
  if (stack_alloca) {
    if (auto* pti = llvm::dyn_cast<llvm::PtrToIntOperator>(v); pti && ir::is_full_width_ptrtoint(pti, dl)) {
      llvm::APInt ap_off = ir::gep_offset_apint(dl, pti->getPointerOperand());
      llvm::Value* base = pti->getPointerOperand()->stripAndAccumulateConstantOffsets(dl, ap_off, true);
      if (base == stack_alloca) {
        int64_t rel = ap_off.getSExtValue();
        if (rel >= 0 && static_cast<uint64_t>(rel) <= std::numeric_limits<VA>::max() - stack_base) {
          VA va = stack_base + static_cast<uint64_t>(rel);
          if (va <= bw_max - store_size) {
            out_lo = va;
            out_hi = va + store_size;
            return true;
          }
        }
      }
    }
  }
  if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    VA va = ci->getZExtValue();
    if (va > bw_max - store_size) return false;
    if (depth == 0 && (va + store_size <= stack_base || va >= stack_arena_end)) {
      out_lo = 1;
      out_hi = 0;
      return true;
    }
    out_lo = va;
    out_hi = va + store_size;
    return true;
  }
  if (!may_alias_local_stack(v, st, stack_base, stack_arena_end, regs_alloca, dl)) {
    out_lo = 1;
    out_hi = 0;  // Empty stack range
    return true;
  }
  if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
    VA tlo = 1, thi = 0, flo = 1, fhi = 0;
    if (!try_narrow_stack_addr(sel->getTrueValue(), store_size, st, stack_base, stack_arena_end, regs_alloca, dl,
                               stack_alloca, tlo, thi, depth + 1) ||
        !try_narrow_stack_addr(sel->getFalseValue(), store_size, st, stack_base, stack_arena_end, regs_alloca, dl,
                               stack_alloca, flo, fhi, depth + 1)) {
      return false;
    }
    bool t_empty = (tlo >= thi);
    bool f_empty = (flo >= fhi);
    if (t_empty && f_empty) {
      out_lo = 1;
      out_hi = 0;
    } else if (depth > 0 && (t_empty || f_empty)) {
      // Do not drop an out-of-range arm before an outer Add/Sub could shift it into the stack.
      return false;
    } else if (t_empty) {
      out_lo = flo;
      out_hi = fhi;
    } else if (f_empty) {
      out_lo = tlo;
      out_hi = thi;
    } else {
      out_lo = std::min(tlo, flo);
      out_hi = std::max(thi, fhi);
    }
    return true;
  }
  if (auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
    auto opc = bo->getOpcode();
    bool is_add_like = (opc == llvm::Instruction::Add) ||
                       (opc == llvm::Instruction::Or && llvm::cast<llvm::PossiblyDisjointInst>(bo)->isDisjoint());
    const uint64_t max_const_disp = std::max<uint64_t>(kMaxBoundedOffset, stack_arena_end - stack_base);
    if (is_add_like) {
      auto try_base_plus_off = [&](llvm::Value* base_v, llvm::Value* off_v) -> bool {
        if (may_alias_local_stack(off_v, st, stack_base, stack_arena_end, regs_alloca, dl)) return false;
        VA blo = 1, bhi = 0;
        if (!try_narrow_stack_addr(base_v, store_size, st, stack_base, stack_arena_end, regs_alloca, dl, stack_alloca,
                                   blo, bhi, depth + 1) ||
            blo >= bhi) {
          return false;
        }
        // Handle small signed constant displacement (e.g. `base - 16` encoded as `add base, -16`).
        if (auto* off_ci = llvm::dyn_cast<llvm::ConstantInt>(off_v); off_ci && off_ci->getBitWidth() <= 64) {
          int64_t delta = off_ci->getSExtValue();
          if (delta >= -static_cast<int64_t>(max_const_disp) && delta <= static_cast<int64_t>(max_const_disp)) {
            if (delta < 0) {
              uint64_t mag = static_cast<uint64_t>(-delta);
              if (blo < mag) return false;
              out_lo = blo - mag;
              out_hi = bhi - mag;
              return true;
            }
            uint64_t mag = static_cast<uint64_t>(delta);
            if (bhi > bw_max - mag) return false;
            out_lo = blo + mag;
            out_hi = bhi + mag;
            return true;
          }
          return false;
        }
        uint64_t olo = 0, ohi = 0;
        if (!try_compute_small_unsigned_bounds(off_v, dl, olo, ohi)) return false;
        if (bhi > bw_max - ohi) return false;
        out_lo = blo + olo;
        out_hi = bhi + ohi;
        return true;
      };
      if (try_base_plus_off(bo->getOperand(0), bo->getOperand(1))) return true;
      if (try_base_plus_off(bo->getOperand(1), bo->getOperand(0))) return true;
      return false;
    }
    if (opc == llvm::Instruction::Sub) {
      llvm::Value* base_v = bo->getOperand(0);
      llvm::Value* off_v = bo->getOperand(1);
      if (may_alias_local_stack(off_v, st, stack_base, stack_arena_end, regs_alloca, dl)) return false;
      VA blo = 1, bhi = 0;
      if (!try_narrow_stack_addr(base_v, store_size, st, stack_base, stack_arena_end, regs_alloca, dl, stack_alloca,
                                 blo, bhi, depth + 1) ||
          blo >= bhi) {
        return false;
      }
      uint64_t olo = 0, ohi = 0;
      if (!try_compute_small_unsigned_bounds(off_v, dl, olo, ohi)) return false;
      if (blo < ohi) return false;
      out_lo = blo - ohi;
      out_hi = bhi - olo;
      return true;
    }
  }
  return false;
}

}  // namespace

StackStoreTarget analyze_stack_store_target(const SymVal& addr_sv, uint32_t store_size, const ConcolicState& st,
                                            VA stack_base, VA stack_top, VA stack_arena_end,
                                            const llvm::AllocaInst* regs_alloca, const llvm::DataLayout& dl,
                                            const llvm::AllocaInst* stack_alloca) {
  (void)stack_top;
  StackStoreTarget res;
  if (stack_base >= stack_arena_end || store_size == 0) return res;

  // 1. Exact two-valued address: only invalidate the 1 or 2 concrete target slots overlapping the stack.
  if (addr_sv.twoval) {
    for (VA v : {addr_sv.twoval->v0, addr_sv.twoval->v1}) {
      if (v <= std::numeric_limits<VA>::max() - store_size && v + store_size > stack_base && v < stack_arena_end) {
        res.exact_vas.push_back(v);
      }
    }
    if (!res.exact_vas.empty()) {
      res.kind = StackStoreTargetKind::ExactSet;
    }
    return res;
  }

  // 2. Alias check: if the address expression cannot derive from a local stack pointer, nothing to invalidate.
  if (!may_alias_local_stack(addr_sv.ir, st, stack_base, stack_arena_end, regs_alloca, dl)) {
    return res;
  }

  // 3. Sound structural narrowing (e.g. `select(c, heap, stack_slot)`, `base + (idx & mask)`).
  VA nlo = 1, nhi = 0;
  if (try_narrow_stack_addr(addr_sv.ir, store_size, st, stack_base, stack_arena_end, regs_alloca, dl, stack_alloca, nlo,
                            nhi, 0)) {
    if (nlo >= nhi) return res;
    VA clo = std::max(nlo, stack_base);
    VA chi = std::min(nhi, stack_arena_end);
    if (clo < chi) {
      res.kind = StackStoreTargetKind::Range;
      res.range_lo = clo;
      res.range_hi = chi;
    }
    return res;
  }

  // 4. Fallback: sound full local-stack invalidation `[stack_base, stack_arena_end)`.
  res.kind = StackStoreTargetKind::Unbounded;
  res.range_lo = stack_base;
  res.range_hi = stack_arena_end;
  return res;
}

void join_concolic_states(ConcolicState& dst, const ConcolicState& src, const StateJoinContext& jctx,
                          bool merge_branch_tag) {
  static const std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> kEmptyRegLookup;

  auto read_state_reg_u64 = [](const ConcolicState& st_in, uint32_t off, uint32_t sz) -> std::optional<uint64_t> {
    if (sz == 0 || sz > 8 || !st_in.reg_known.known(off, sz)) return std::nullopt;
    return load_le_apint(st_in.regs.data() + off, sz).getZExtValue();
  };
  auto read_state_mem_u64 = [&](const ConcolicState& st_in, VA va, uint32_t sz) -> std::optional<uint64_t> {
    StateViewImpl view(st_in, jctx.overlay, kEmptyRegLookup, jctx.teb_base, jctx.writable_image_unknown, &jctx.arenas,
                       jctx.symbolic_store_invalidates_writable);
    return view.read_mem(va, sz);
  };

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

  if (jctx.fresh_stack) {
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
  dst.mem_ov.merge_from(src.mem_ov, jctx.overlay,
                        jctx.symbolic_store_invalidates_writable && dst.writable_image_invalidated,
                        jctx.symbolic_store_invalidates_writable && src.writable_image_invalidated,
                        jctx.writable_image_unknown, &jctx.arenas);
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
  for (auto it = dst.reg_stack_ptr.begin(); it != dst.reg_stack_ptr.end();) {
    auto sit = src.reg_stack_ptr.find(it->first);
    bool bytes_ok = dst.reg_known.known(it->first, it->second.first);
    if (!bytes_ok || sit == src.reg_stack_ptr.end() || sit->second != it->second) {
      it = dst.reg_stack_ptr.erase(it);
    } else {
      ++it;
    }
  }
  auto has_sym_mem_bytes = [&](VA va, uint32_t sz) {
    for (uint32_t b = 0; b < sz; ++b) {
      if (dst.mem_ov.get(va + b) < 0) return true;
    }
    return false;
  };
  for (auto it = dst.mem_stack_ptr.begin(); it != dst.mem_stack_ptr.end();) {
    auto sit = src.mem_stack_ptr.find(it->first);
    bool bytes_ok = true;
    for (uint32_t b = 0; b < it->second.first; ++b) {
      int16_t v = dst.mem_ov.get(it->first + b);
      if (v < 0) {
        bytes_ok = false;
        break;
      }
    }
    if (!bytes_ok || sit == src.mem_stack_ptr.end() || sit->second != it->second) {
      if (has_sym_mem_bytes(it->first, it->second.first)) {
        dst.sym_stack_ptr_spilled = true;
      }
      it = dst.mem_stack_ptr.erase(it);
    } else {
      ++it;
    }
  }
  for (const auto& [va, ent] : src.mem_stack_ptr) {
    if (!dst.mem_stack_ptr.contains(va) && has_sym_mem_bytes(va, ent.first)) {
      dst.sym_stack_ptr_spilled = true;
    }
  }
  dst.writable_image_invalidated = dst.writable_image_invalidated || src.writable_image_invalidated;
  dst.stack_addr_escaped = dst.stack_addr_escaped || src.stack_addr_escaped;
  dst.sym_stack_ptr_spilled = dst.sym_stack_ptr_spilled || src.sym_stack_ptr_spilled;
  if (merge_branch_tag && dst.branch_tag != src.branch_tag) {
    dst.branch_tag = 0;
  }
  if (dst.call_stack != src.call_stack) {
    size_t common = 0;
    size_t lim = std::min(dst.call_stack.size(), src.call_stack.size());
    while (common < lim && dst.call_stack[common] == src.call_stack[common]) {
      ++common;
    }
    dst.call_stack.resize(common);
  }
}

llvm::Type* resolve_call_ret_ty(Arch arch, uint32_t ret_bits, llvm::LLVMContext& ctx, llvm::Type* iptr_ty) {
  return (arch == Arch::X86 && ret_bits == 64) ? static_cast<llvm::Type*>(llvm::Type::getInt64Ty(ctx)) : iptr_ty;
}

int x86_cc_reg_arg_count(llvm::CallingConv::ID cc) {
  if (cc == llvm::CallingConv::X86_ThisCall) return 1;
  if (cc == llvm::CallingConv::X86_FastCall) return 2;
  return 0;
}

void map_x86_calling_conv(X86CallingConv eff_cc, llvm::CallingConv::ID auto_fallback_cc, uint32_t& io_stdcall_pop,
                          llvm::CallingConv::ID& out_cc, int& out_reg_arg_count) {
  switch (eff_cc) {
    case X86CallingConv::Cdecl:
      out_cc = llvm::CallingConv::C;
      out_reg_arg_count = 0;
      io_stdcall_pop = 0;
      break;
    case X86CallingConv::StdCall:
      out_cc = llvm::CallingConv::X86_StdCall;
      out_reg_arg_count = 0;
      break;
    case X86CallingConv::ThisCall:
      out_cc = llvm::CallingConv::X86_ThisCall;
      out_reg_arg_count = 1;
      break;
    case X86CallingConv::FastCall:
      out_cc = llvm::CallingConv::X86_FastCall;
      out_reg_arg_count = 2;
      break;
    case X86CallingConv::Auto:
    default:
      out_cc = auto_fallback_cc;
      out_reg_arg_count = x86_cc_reg_arg_count(auto_fallback_cc);
      break;
  }
}

void finalize_x86_calling_conv(X86CallingConv eff_cc, int arity, bool allow_synth_pop, uint32_t& io_stdcall_pop,
                               llvm::CallingConv::ID& io_cc, int x86_reg_arg_count) {
  const int x86_stack_args = std::max(0, arity - x86_reg_arg_count);
  if (io_cc == llvm::CallingConv::X86_StdCall || io_cc == llvm::CallingConv::X86_ThisCall ||
      io_cc == llvm::CallingConv::X86_FastCall) {
    if (allow_synth_pop && io_stdcall_pop == 0 && x86_stack_args > 0) {
      io_stdcall_pop = static_cast<uint32_t>(x86_stack_args) * 4u;
    }
  } else if (eff_cc == X86CallingConv::Auto) {
    if (io_stdcall_pop > 0 && static_cast<uint32_t>(x86_stack_args) * 4u == io_stdcall_pop) {
      io_cc = llvm::CallingConv::X86_StdCall;
    }
  }
}

}  // namespace concolic
}  // namespace karyo
