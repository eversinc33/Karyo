#include "eval_walk.hpp"

#include <karyo/pcode_lowering.hpp>
#include <karyo/pcode_normalize.hpp>
#include <karyo/x86_reg_layout.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/ADT/APInt.h>

#include <opcodes.hh>

#include <algorithm>
#include <array>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace karyo::concolic {

namespace {

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

bool is_pure_intra_skip_opcode(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_LOAD:
    case ghidra::CPUI_STORE:
    case ghidra::CPUI_INT_DIV:
    case ghidra::CPUI_INT_SDIV:
    case ghidra::CPUI_INT_REM:
    case ghidra::CPUI_INT_SREM:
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
}

bool is_const_zero_vn(const PCodeVarnode& vn) {
  return vn.space == VarnodeSpace::Const && vn.offset == 0;
}

constexpr uint64_t kMaxStackBoundSpan = 0x4000ULL;
constexpr size_t kMaxStackBoundRanges = 16;
constexpr int kMaxStackBoundDepth = 10;

bool fits_signed_bits(__int128 v, unsigned bits) {
  if (bits == 0 || bits > 64) return false;
  const __int128 min_v = -(__int128{1} << (bits - 1));
  const __int128 max_v = (__int128{1} << (bits - 1)) - 1;
  return v >= min_v && v <= max_v;
}

bool in_stack_offset_span(__int128 lo, __int128 hi) {
  return lo <= hi && (hi - lo) <= static_cast<__int128>(kMaxStackBoundSpan);
}

bool const_to_signed_delta(uint64_t c, unsigned bits, int64_t& out_val) {
  if (bits == 0 || bits > 64) return false;
  const uint64_t m = mask_bits(c, bits);
  const uint64_t sign_bit = uint64_t{1} << (bits - 1);
  if (m & sign_bit) {
    const uint64_t full = mask_bits(~uint64_t{0}, bits);
    const uint64_t neg_mag = (full - m) + 1u;
    if (neg_mag <= kMaxStackBoundSpan) {
      out_val = -static_cast<int64_t>(neg_mag);
      return true;
    }
    return false;
  }
  if (m <= kMaxStackBoundSpan) {
    out_val = static_cast<int64_t>(m);
    return true;
  }
  return false;
}

bool merge_inclusive_ranges(std::vector<std::pair<VA, VA>>& ranges) {
  if (ranges.empty()) return false;
  std::sort(ranges.begin(), ranges.end());
  size_t w = 0;
  for (size_t i = 0; i < ranges.size(); ++i) {
    const auto [lo, hi] = ranges[i];
    if (lo > hi) return false;
    if (w == 0) {
      ranges[w++] = {lo, hi};
    } else {
      auto& prev = ranges[w - 1];
      if (lo <= prev.second || lo - prev.second == 1u) {
        if (hi > prev.second) prev.second = hi;
      } else {
        ranges[w++] = {lo, hi};
      }
    }
  }
  ranges.resize(w);
  return ranges.size() <= kMaxStackBoundRanges;
}

bool bound_offset_range(const ValueGraph& g, ValueId v, unsigned ptr_bits, int64_t& out_lo, int64_t& out_hi,
                        int depth) {
  if (depth > kMaxStackBoundDepth || v == 0 || v >= g.size()) return false;
  const ValueGraph::Node& vn = g.node(v);
  if (vn.bits == 0 || vn.bits > 64) return false;
  if (auto c = g.constant_of(v)) {
    int64_t sv = 0;
    if (!const_to_signed_delta(*c, vn.bits, sv)) return false;
    out_lo = out_hi = sv;
    return true;
  }
  if (vn.bits <= 12) {
    out_lo = 0;
    out_hi = static_cast<int64_t>((uint64_t{1} << vn.bits) - 1u);
    return true;
  }
  if (vn.kind != ValueGraph::Kind::Op) return false;

  if (vn.opcode == ValueGraph::kSelect) {
    int64_t t_lo = 0, t_hi = 0, f_lo = 0, f_hi = 0;
    if (!bound_offset_range(g, vn.a, ptr_bits, t_lo, t_hi, depth + 1) ||
        !bound_offset_range(g, vn.b, ptr_bits, f_lo, f_hi, depth + 1)) {
      return false;
    }
    const int64_t lo = std::min(t_lo, f_lo);
    const int64_t hi = std::max(t_hi, f_hi);
    if (!in_stack_offset_span(lo, hi)) return false;
    out_lo = lo;
    out_hi = hi;
    return true;
  }

  const auto vopc = static_cast<ghidra::OpCode>(vn.opcode);
  switch (vopc) {
    case ghidra::CPUI_COPY:
      return bound_offset_range(g, vn.a, ptr_bits, out_lo, out_hi, depth + 1);

    case ghidra::CPUI_INT_ZEXT: {
      const unsigned ib = g.bits(vn.a);
      if (ib == 0) return false;
      if (auto c = g.constant_of(vn.a)) {
        const uint64_t m = mask_bits(*c, ib);
        if (m <= kMaxStackBoundSpan) {
          out_lo = out_hi = static_cast<int64_t>(m);
          return true;
        }
        return false;
      }
      if (ib <= 12) {
        out_lo = 0;
        out_hi = static_cast<int64_t>((uint64_t{1} << ib) - 1u);
        return true;
      }
      int64_t sub_lo = 0, sub_hi = 0;
      if (bound_offset_range(g, vn.a, ptr_bits, sub_lo, sub_hi, depth + 1) && sub_lo >= 0) {
        out_lo = sub_lo;
        out_hi = sub_hi;
        return true;
      }
      return false;
    }

    case ghidra::CPUI_INT_SEXT: {
      const unsigned ib = g.bits(vn.a);
      if (ib == 0) return false;
      if (auto c = g.constant_of(vn.a)) {
        int64_t sv = 0;
        if (!const_to_signed_delta(*c, ib, sv)) return false;
        out_lo = out_hi = sv;
        return true;
      }
      if (ib <= 12) {
        out_lo = -(static_cast<int64_t>(uint64_t{1} << (ib - 1)));
        out_hi = static_cast<int64_t>((uint64_t{1} << (ib - 1)) - 1u);
        return true;
      }
      int64_t sub_lo = 0, sub_hi = 0;
      if (bound_offset_range(g, vn.a, ptr_bits, sub_lo, sub_hi, depth + 1) && fits_signed_bits(sub_lo, ib) &&
          fits_signed_bits(sub_hi, ib)) {
        out_lo = sub_lo;
        out_hi = sub_hi;
        return true;
      }
      return false;
    }

    case ghidra::CPUI_INT_AND: {
      auto try_mask = [&](ValueId m_id, ValueId x_id) -> bool {
        auto mask_opt = g.constant_of(m_id);
        if (!mask_opt) return false;
        const uint64_t full = mask_bits(~uint64_t{0}, vn.bits);
        const uint64_t m = mask_bits(*mask_opt, vn.bits);
        if (m <= kMaxStackBoundSpan) {
          out_lo = 0;
          out_hi = static_cast<int64_t>(m);
          return true;
        }
        // Negative alignment mask `~((1<<k)-1)` with `k <= 6` is monotone on signed two's complement.
        const uint64_t low = full ^ m;
        if (low <= 0x3FULL && (low & (low + 1u)) == 0) {
          int64_t a_lo = 0, a_hi = 0;
          if (!bound_offset_range(g, x_id, ptr_bits, a_lo, a_hi, depth + 1)) return false;
          const int64_t smask = ~static_cast<int64_t>(low);
          const int64_t lo = a_lo & smask;
          const int64_t hi = a_hi & smask;
          if (fits_signed_bits(lo, vn.bits) && fits_signed_bits(hi, vn.bits) && in_stack_offset_span(lo, hi)) {
            out_lo = lo;
            out_hi = hi;
            return true;
          }
        }
        return false;
      };
      return try_mask(vn.b, vn.a) || try_mask(vn.a, vn.b);
    }

    case ghidra::CPUI_INT_LEFT: {
      auto sh = g.constant_of(vn.b);
      if (!sh || *sh > 6u) return false;
      int64_t a_lo = 0, a_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1)) return false;
      const __int128 lo = static_cast<__int128>(a_lo) * (__int128{1} << *sh);
      const __int128 hi = static_cast<__int128>(a_hi) * (__int128{1} << *sh);
      if (!fits_signed_bits(lo, vn.bits) || !fits_signed_bits(hi, vn.bits) || !in_stack_offset_span(lo, hi)) {
        return false;
      }
      out_lo = static_cast<int64_t>(lo);
      out_hi = static_cast<int64_t>(hi);
      return true;
    }

    case ghidra::CPUI_INT_MULT: {
      auto try_mul = [&](ValueId c_id, ValueId x_id) -> bool {
        auto c_opt = g.constant_of(c_id);
        if (!c_opt) return false;
        int64_t mul = 0;
        if (!const_to_signed_delta(*c_opt, vn.bits, mul)) return false;
        if (mul == 0) {
          out_lo = out_hi = 0;
          return true;
        }
        if (mul < -64 || mul > 64) return false;
        int64_t a_lo = 0, a_hi = 0;
        if (!bound_offset_range(g, x_id, ptr_bits, a_lo, a_hi, depth + 1)) return false;
        const __int128 p1 = static_cast<__int128>(a_lo) * mul;
        const __int128 p2 = static_cast<__int128>(a_hi) * mul;
        const __int128 lo = std::min(p1, p2);
        const __int128 hi = std::max(p1, p2);
        if (!fits_signed_bits(lo, vn.bits) || !fits_signed_bits(hi, vn.bits) || !in_stack_offset_span(lo, hi)) {
          return false;
        }
        out_lo = static_cast<int64_t>(lo);
        out_hi = static_cast<int64_t>(hi);
        return true;
      };
      return try_mul(vn.b, vn.a) || try_mul(vn.a, vn.b);
    }

    case ghidra::CPUI_INT_2COMP: {
      int64_t a_lo = 0, a_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1)) return false;
      const __int128 lo = -static_cast<__int128>(a_hi);
      const __int128 hi = -static_cast<__int128>(a_lo);
      if (!fits_signed_bits(lo, vn.bits) || !fits_signed_bits(hi, vn.bits) || !in_stack_offset_span(lo, hi)) {
        return false;
      }
      out_lo = static_cast<int64_t>(lo);
      out_hi = static_cast<int64_t>(hi);
      return true;
    }

    case ghidra::CPUI_INT_NEGATE: {
      int64_t a_lo = 0, a_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1)) return false;
      const __int128 lo = -static_cast<__int128>(a_hi) - 1;
      const __int128 hi = -static_cast<__int128>(a_lo) - 1;
      if (!fits_signed_bits(lo, vn.bits) || !fits_signed_bits(hi, vn.bits) || !in_stack_offset_span(lo, hi)) {
        return false;
      }
      out_lo = static_cast<int64_t>(lo);
      out_hi = static_cast<int64_t>(hi);
      return true;
    }

    case ghidra::CPUI_INT_ADD:
    case ghidra::CPUI_INT_SUB: {
      int64_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1) ||
          !bound_offset_range(g, vn.b, ptr_bits, b_lo, b_hi, depth + 1)) {
        return false;
      }
      const bool sub = (vopc == ghidra::CPUI_INT_SUB);
      const __int128 lo = sub ? (static_cast<__int128>(a_lo) - b_hi) : (static_cast<__int128>(a_lo) + b_lo);
      const __int128 hi = sub ? (static_cast<__int128>(a_hi) - b_lo) : (static_cast<__int128>(a_hi) + b_hi);
      if (!fits_signed_bits(lo, vn.bits) || !fits_signed_bits(hi, vn.bits) || !in_stack_offset_span(lo, hi)) {
        return false;
      }
      out_lo = static_cast<int64_t>(lo);
      out_hi = static_cast<int64_t>(hi);
      return true;
    }

    default:
      return false;
  }
}

bool bound_stack_addr_ranges(const ValueGraph& g, ValueId v, ValueId stack_base_val, VA stack_base, VA stack_arena_end,
                             unsigned ptr_bits, std::vector<std::pair<VA, VA>>& out_ranges, int depth, int& budget) {
  if (depth > kMaxStackBoundDepth || --budget <= 0 || v == 0 || v >= g.size()) return false;
  if (g.bits(v) != ptr_bits) return false;

  if (auto sb = try_extract_stack_base_va(g, v, stack_base_val, stack_base, stack_arena_end, ptr_bits)) {
    out_ranges.push_back({*sb, *sb});
    return true;
  }
  if (auto c = g.constant_of(v); c && *c >= stack_base && *c < stack_arena_end) {
    out_ranges.push_back({*c, *c});
    return true;
  }

  const ValueGraph::Node& n = g.node(v);
  if (n.kind != ValueGraph::Kind::Op) return false;

  if (n.opcode == ValueGraph::kSelect) {
    std::vector<std::pair<VA, VA>> lhs, rhs;
    if (!bound_stack_addr_ranges(g, n.a, stack_base_val, stack_base, stack_arena_end, ptr_bits, lhs, depth + 1,
                                 budget) ||
        !bound_stack_addr_ranges(g, n.b, stack_base_val, stack_base, stack_arena_end, ptr_bits, rhs, depth + 1,
                                 budget)) {
      return false;
    }
    lhs.insert(lhs.end(), rhs.begin(), rhs.end());
    if (!merge_inclusive_ranges(lhs)) return false;
    out_ranges = std::move(lhs);
    return true;
  }

  const auto opc = static_cast<ghidra::OpCode>(n.opcode);
  auto try_shift = [&](ValueId base_id, ValueId off_id, bool subtract) -> bool {
    std::vector<std::pair<VA, VA>> base_ranges;
    if (!bound_stack_addr_ranges(g, base_id, stack_base_val, stack_base, stack_arena_end, ptr_bits, base_ranges,
                                 depth + 1, budget)) {
      return false;
    }
    auto shift_by_delta = [&](const std::vector<std::pair<VA, VA>>& br, int64_t d_lo, int64_t d_hi,
                              std::vector<std::pair<VA, VA>>& dest) -> bool {
      const __int128 bw_max = static_cast<__int128>(mask_bits(~uint64_t{0}, ptr_bits));
      for (const auto& [lo, hi] : br) {
        const __int128 nlo = subtract ? (static_cast<__int128>(lo) - d_hi) : (static_cast<__int128>(lo) + d_lo);
        const __int128 nhi = subtract ? (static_cast<__int128>(hi) - d_lo) : (static_cast<__int128>(hi) + d_hi);
        if (nlo < 0 || nhi > bw_max || nlo > nhi) {
          return false;
        }
        dest.push_back({static_cast<VA>(nlo), static_cast<VA>(nhi)});
      }
      return true;
    };
    // Exact constant shift has zero width expansion (e.g. ValueGraph-hoisted `stack_top - stack_base = 0xFFF0`).
    if (auto c = g.constant_of(off_id)) {
      const unsigned ob = g.bits(off_id);
      if (ob == 0 || ob > 64) return false;
      const uint64_t m = mask_bits(*c, ob);
      const uint64_t sign = (ob == 64) ? (uint64_t{1} << 63) : (uint64_t{1} << (ob - 1));
      const int64_t sv =
          (ob < 64 && (m & sign)) ? static_cast<int64_t>(m | ~mask_bits(~uint64_t{0}, ob)) : static_cast<int64_t>(m);
      constexpr int64_t kMaxConstShift = 0x200000;  // 2 MiB
      if (sv < -kMaxConstShift || sv > kMaxConstShift) return false;
      std::vector<std::pair<VA, VA>> shifted;
      if (!shift_by_delta(base_ranges, sv, sv, shifted) || !merge_inclusive_ranges(shifted)) return false;
      out_ranges = std::move(shifted);
      return true;
    }
    // Preserve disjointness when offset is a `kSelect` (e.g. `rsp - select(c, 0x10, 0x80)`).
    if (off_id != 0 && off_id < g.size()) {
      const ValueGraph::Node& on = g.node(off_id);
      if (on.kind == ValueGraph::Kind::Op && on.opcode == ValueGraph::kSelect) {
        int64_t t_lo = 0, t_hi = 0, f_lo = 0, f_hi = 0;
        if (bound_offset_range(g, on.a, ptr_bits, t_lo, t_hi, depth + 1) &&
            bound_offset_range(g, on.b, ptr_bits, f_lo, f_hi, depth + 1)) {
          std::vector<std::pair<VA, VA>> combined;
          if (shift_by_delta(base_ranges, t_lo, t_hi, combined) && shift_by_delta(base_ranges, f_lo, f_hi, combined) &&
              merge_inclusive_ranges(combined)) {
            out_ranges = std::move(combined);
            return true;
          }
        }
      }
    }
    int64_t d_lo = 0, d_hi = 0;
    if (!bound_offset_range(g, off_id, ptr_bits, d_lo, d_hi, depth + 1)) return false;
    std::vector<std::pair<VA, VA>> shifted;
    if (!shift_by_delta(base_ranges, d_lo, d_hi, shifted) || !merge_inclusive_ranges(shifted)) return false;
    out_ranges = std::move(shifted);
    return true;
  };

  switch (opc) {
    case ghidra::CPUI_COPY:
      return bound_stack_addr_ranges(g, n.a, stack_base_val, stack_base, stack_arena_end, ptr_bits, out_ranges,
                                     depth + 1, budget);

    case ghidra::CPUI_INT_ADD:
      return try_shift(n.a, n.b, /*subtract=*/false) || try_shift(n.b, n.a, /*subtract=*/false);

    case ghidra::CPUI_INT_SUB:
      return try_shift(n.a, n.b, /*subtract=*/true);

    case ghidra::CPUI_INT_AND: {
      auto try_align = [&](ValueId base_id, ValueId mask_id) -> bool {
        if ((stack_base & 0x0FULL) != 0) return false;
        auto c = g.constant_of(mask_id);
        if (!c) return false;
        const uint64_t full = mask_bits(~uint64_t{0}, ptr_bits);
        const uint64_t m = mask_bits(*c, ptr_bits);
        const uint64_t low = full ^ m;
        if (low > 0x3FULL || (low & (low + 1u)) != 0) return false;
        std::vector<std::pair<VA, VA>> sub;
        if (!bound_stack_addr_ranges(g, base_id, stack_base_val, stack_base, stack_arena_end, ptr_bits, sub, depth + 1,
                                     budget)) {
          return false;
        }
        std::vector<std::pair<VA, VA>> aligned;
        if (low <= 0x0FULL) {
          // `%karyo_cstack` is guaranteed Align(16), so `base % 16 == 0` makes `(base + r) & m` exact.
          for (const auto& [lo, hi] : sub) {
            const VA nlo = lo & m;
            const VA nhi = hi & m;
            if (nlo > nhi) return false;
            aligned.push_back({nlo, nhi});
          }
        } else {
          // Bits `[k-1:4]` of the runtime Align(16) stack base are unknown; widen soundly across all
          // possible `base mod (low + 1)` alignments: `lo & ~15 - (low & ~15) .. hi & ~15`.
          const uint64_t m16 = full ^ 0x0FULL;
          const uint64_t hi_unk = low & ~0x0FULL;
          for (const auto& [lo, hi] : sub) {
            const VA lo16 = lo & m16;
            const VA hi16 = hi & m16;
            if (lo16 < hi_unk || lo16 > hi16) return false;
            aligned.push_back({lo16 - hi_unk, hi16});
          }
        }
        if (!merge_inclusive_ranges(aligned)) return false;
        out_ranges = std::move(aligned);
        return true;
      };
      return try_align(n.a, n.b) || try_align(n.b, n.a);
    }

    case ghidra::CPUI_INT_OR: {
      auto try_or = [&](ValueId base_id, ValueId mask_id) -> bool {
        auto c = g.constant_of(mask_id);
        if (!c || *c > 0x3FULL) return false;
        const uint64_t or_val = *c;
        uint64_t fill_mask = 0;
        while (fill_mask < or_val)
          fill_mask = (fill_mask << 1) | 1u;
        std::vector<std::pair<VA, VA>> sub;
        if (!bound_stack_addr_ranges(g, base_id, stack_base_val, stack_base, stack_arena_end, ptr_bits, sub, depth + 1,
                                     budget)) {
          return false;
        }
        const uint64_t bw_max = mask_bits(~uint64_t{0}, ptr_bits);
        const bool align16_exact = (or_val <= 0x0FULL) && ((stack_base & fill_mask) == 0);
        std::vector<std::pair<VA, VA>> ored;
        for (const auto& [lo, hi] : sub) {
          VA nlo = lo;
          VA nhi = hi;
          if (align16_exact) {
            nlo = (lo == hi) ? (lo | or_val) : lo;
            nhi = (lo == hi) ? (hi | or_val) : (hi | fill_mask);
          } else {
            // Runtime stack bits above bit 3 are unknown; `x <= (x | or_val) <= x + or_val` holds universally.
            if (hi > bw_max - or_val) return false;
            nhi = hi + or_val;
          }
          if (nlo > nhi) return false;
          ored.push_back({nlo, nhi});
        }
        if (!merge_inclusive_ranges(ored)) return false;
        out_ranges = std::move(ored);
        return true;
      };
      return try_or(n.a, n.b) || try_or(n.b, n.a);
    }

    default:
      return false;
  }
}

/// Returns true iff `v` is provably restricted to `{0, 1}` or `{0, 1, ~0}` (`{-1, 0, 1}`) at width `bits`,
/// or when `only_zero_or_all_ones` is true, restricted to `{0, ~0}`.
bool is_mux_factor(const ValueGraph& g, ValueFacts& facts, const ValueFacts::Constraints* path_ptr, ValueId v,
                   unsigned bits, bool only_zero_or_all_ones) {
  if (v == 0 || v >= g.size() || bits == 0 || bits > 64) return false;
  const uint64_t full = mask_bits(~uint64_t{0}, bits);
  auto val_ok = [&](uint64_t x) -> bool {
    const uint64_t m = mask_bits(x, bits);
    if (only_zero_or_all_ones) return m == 0 || m == full;
    return m == 0 || m == 1 || m == full;
  };
  if (auto c = g.constant_of(v)) return val_ok(*c);

  auto is_syntactic_bool01 = [&](ValueId x, auto& self, int d) -> bool {
    if (d > 6 || x == 0 || x >= g.size()) return false;
    const ValueGraph::Node& xn = g.node(x);
    if (xn.bits == 1) return true;
    if (xn.kind != ValueGraph::Kind::Op) return false;
    if (xn.opcode == ValueGraph::kSelect) {
      auto ca = g.constant_of(xn.a);
      auto cb = g.constant_of(xn.b);
      return ca && cb && (*ca == 0 || *ca == 1) && (*cb == 0 || *cb == 1);
    }
    const auto xopc = static_cast<ghidra::OpCode>(xn.opcode);
    switch (xopc) {
      case ghidra::CPUI_COPY:
      case ghidra::CPUI_INT_ZEXT:
        return self(xn.a, self, d + 1);
      case ghidra::CPUI_INT_AND: {
        auto ca = g.constant_of(xn.a);
        auto cb = g.constant_of(xn.b);
        return (ca && *ca <= 1) || (cb && *cb <= 1);
      }
      case ghidra::CPUI_INT_EQUAL:
      case ghidra::CPUI_INT_NOTEQUAL:
      case ghidra::CPUI_INT_LESS:
      case ghidra::CPUI_INT_SLESS:
      case ghidra::CPUI_INT_LESSEQUAL:
      case ghidra::CPUI_INT_SLESSEQUAL:
      case ghidra::CPUI_BOOL_NEGATE:
      case ghidra::CPUI_BOOL_AND:
      case ghidra::CPUI_BOOL_OR:
      case ghidra::CPUI_BOOL_XOR:
        return true;
      default:
        return false;
    }
  };

  if (!only_zero_or_all_ones && is_syntactic_bool01(v, is_syntactic_bool01, 0)) {
    return true;
  }
  const ValueGraph::Node& vn = g.node(v);
  if (vn.kind == ValueGraph::Kind::Op) {
    const auto vopc = static_cast<ghidra::OpCode>(vn.opcode);
    if (vopc == ghidra::CPUI_INT_2COMP && is_syntactic_bool01(vn.a, is_syntactic_bool01, 0)) {
      return true;
    }
    if (vopc == ghidra::CPUI_INT_SEXT && g.bits(vn.a) == 1) {
      return true;
    }
  }
  if (auto vals = facts.values(v, only_zero_or_all_ones ? 2 : 3, path_ptr); vals && !vals->empty()) {
    for (uint64_t x : *vals) {
      if (!val_ok(x)) return false;
    }
    return true;
  }
  return false;
}

/// Returns true iff every operation in `root` that depends on `stack_base_val` is invariant under
/// substituting an arbitrary `Align(16)` runtime `%karyo_cstack` base address.
bool stack_base_ops_align16_safe(const ValueGraph& g, ValueFacts& facts, const ValueFacts::Constraints* path_ptr,
                                 ValueId root, ValueId stack_base_val, VA stack_base, unsigned ptr_bits) {
  if (stack_base_val == 0 || root == 0 || root >= g.size()) return true;
  std::unordered_map<ValueId, bool> deps;
  int budget = 512;
  auto visit = [&](ValueId v, auto& self, int depth) -> std::optional<bool> {
    if (v == 0 || v >= g.size()) return false;
    if (v == stack_base_val) return true;
    if (auto it = deps.find(v); it != deps.end()) return it->second;
    if (depth > 32 || --budget <= 0) return std::nullopt;
    const ValueGraph::Node& n = g.node(v);
    if (n.kind != ValueGraph::Kind::Op) {
      deps[v] = false;
      return false;
    }
    if (n.opcode == ValueGraph::kSelect) {
      auto dc = self(static_cast<ValueId>(n.imm), self, depth + 1);
      auto da = self(n.a, self, depth + 1);
      auto db = self(n.b, self, depth + 1);
      if (!dc || !da || !db || *dc) return std::nullopt;
      const bool d = *da || *db;
      deps[v] = d;
      return d;
    }
    auto da = self(n.a, self, depth + 1);
    auto db = (n.b != 0) ? self(n.b, self, depth + 1) : std::optional<bool>(false);
    if (!da || !db) return std::nullopt;
    const bool d = *da || *db;
    if (!d) {
      deps[v] = false;
      return false;
    }
    const auto opc = static_cast<ghidra::OpCode>(n.opcode);
    if (opc == ghidra::CPUI_COPY || opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB ||
        opc == ghidra::CPUI_INT_2COMP) {
      deps[v] = true;
      return true;
    }
    if (opc == ghidra::CPUI_INT_MULT) {
      const ValueId other_id = *da ? n.b : n.a;
      const bool other_dep = *da ? *db : *da;
      if (!other_dep && is_mux_factor(g, facts, path_ptr, other_id, n.bits, /*only_zero_or_all_ones=*/false)) {
        deps[v] = true;
        return true;
      }
    }
    if (opc == ghidra::CPUI_INT_AND) {
      const ValueId mask_id = *da ? n.b : n.a;
      const bool other_dep = *da ? *db : *da;
      if (!other_dep) {
        if ((stack_base & 0x0FULL) == 0) {
          if (auto c = g.constant_of(mask_id)) {
            const uint64_t full = mask_bits(~uint64_t{0}, ptr_bits);
            const uint64_t low = full ^ mask_bits(*c, ptr_bits);
            if (low <= 0x0FULL && (low & (low + 1u)) == 0) {
              deps[v] = true;
              return true;
            }
          }
        }
        if (is_mux_factor(g, facts, path_ptr, mask_id, n.bits, /*only_zero_or_all_ones=*/true)) {
          deps[v] = true;
          return true;
        }
      }
    }
    if (opc == ghidra::CPUI_INT_OR && (stack_base & 0x0FULL) == 0) {
      const ValueId mask_id = *da ? n.b : n.a;
      const bool other_dep = *da ? *db : *da;
      if (!other_dep) {
        if (auto c = g.constant_of(mask_id); c && *c <= 0x0FULL) {
          deps[v] = true;
          return true;
        }
      }
    }
    return std::nullopt;
  };
  return visit(root, visit, 0).has_value();
}

/// Attempts to bound a symbolic local-stack store address (including `kSelect`, nested `ADD`/`SUB`,
/// alignment `AND`, and small `OR`) to at most `kMaxStackBoundRanges` half-open `[lo, hi)` windows
/// whose total span is bounded by `kMaxStackBoundSpan`.
bool try_bound_stack_store_ranges(const ValueGraph& g, ValueId addr_id, uint32_t store_size, ValueId stack_base_val,
                                  VA stack_base, VA stack_arena_end, unsigned ptr_bits,
                                  std::vector<std::pair<VA, VA>>& out_ranges) {
  out_ranges.clear();
  if (addr_id == 0 || addr_id >= g.size() || store_size == 0) return false;
  std::vector<std::pair<VA, VA>> pts;
  int budget = 128;
  if (!bound_stack_addr_ranges(g, addr_id, stack_base_val, stack_base, stack_arena_end, ptr_bits, pts, 0, budget) ||
      pts.empty()) {
    return false;
  }
  const uint64_t bw_max = mask_bits(~uint64_t{0}, ptr_bits);
  std::vector<std::pair<VA, VA>> windows;
  windows.reserve(pts.size());
  for (const auto& [lo, hi] : pts) {
    if (lo < stack_base || hi >= stack_arena_end) return false;
    if (lo > bw_max - store_size || hi > bw_max - store_size) return false;
    const VA rlo = std::max(lo, stack_base);
    const VA rhi = std::min(hi + store_size, stack_arena_end);
    if (rlo >= rhi) return false;
    windows.push_back({rlo, rhi});
  }
  std::sort(windows.begin(), windows.end());
  size_t w = 0;
  for (const auto& [lo, hi] : windows) {
    if (w == 0) {
      windows[w++] = {lo, hi};
    } else if (lo <= windows[w - 1].second) {
      if (hi > windows[w - 1].second) windows[w - 1].second = hi;
    } else {
      windows[w++] = {lo, hi};
    }
  }
  windows.resize(w);
  if (windows.size() > kMaxStackBoundRanges) return false;
  uint64_t total_span = 0;
  for (const auto& [lo, hi] : windows) {
    const uint64_t span = hi - lo;
    if (span > kMaxStackBoundSpan - total_span) return false;
    total_span += span;
  }
  out_ranges = std::move(windows);
  return !out_ranges.empty();
}

template <typename V>
void erase_u64_pair_range(std::map<uint64_t, std::pair<uint32_t, V>>& m, uint64_t start, uint32_t sz) {
  if (m.empty() || sz == 0) return;
  const uint64_t end = (UINT64_MAX - start < sz) ? UINT64_MAX : (start + sz);
  auto it = m.lower_bound(start);
  if (it != m.begin()) {
    auto prev = std::prev(it);
    if (prev->first + prev->second.first > start) it = prev;
  }
  while (it != m.end() && it->first < end) {
    it = m.erase(it);
  }
}

}  // namespace

BlockEvaluator::BlockEvaluator(Context ctx, EvalState& state, WalkPathMeta& meta, std::map<uint64_t, EvalCell>& uniques,
                               std::vector<EvalEffect>& effects,
                               const std::map<uint64_t, std::pair<uint32_t, bool>>* init_unique_stack_ptr,
                               const std::map<uint64_t, std::pair<uint32_t, VA>>* init_unique_iat_slot,
                               bool init_atomic_active, ValueId init_atomic_old_val, ValueId init_atomic_new_val,
                               std::optional<VA> init_forced_store_va)
    : ctx_(std::move(ctx)),
      state_(state),
      meta_(meta),
      uniques_(uniques),
      effects_(effects),
      atomic_active_(init_atomic_active),
      atomic_old_val_(init_atomic_old_val),
      atomic_new_val_(init_atomic_new_val),
      init_forced_store_va_(init_forced_store_va) {
  if (init_unique_stack_ptr) init_unique_stack_ptr_ = *init_unique_stack_ptr;
  if (init_unique_iat_slot) init_unique_iat_slot_ = *init_unique_iat_slot;
}

ValueId BlockEvaluator::alloc_unknown(unsigned bits, UnknownOrigin origin) {
  const ValueId id = ctx_.graph.unknown(bits);
  ctx_.unknown_origins.emplace(id, origin);
  return id;
}

ValueId BlockEvaluator::materialize_for_symbolic(const EvalVal& v) {
  if (!ctx_.env.opts().fresh_stack || ctx_.stack_base_val == 0 || !v.is_stack_ptr || v.id == 0) return v.id;
  if (auto c = ctx_.graph.constant_of(v.id);
      c && ctx_.graph.bits(v.id) == ctx_.env.ptr_bits() && ctx_.env.is_local_stack_va(*c)) {
    return materialize_local_stack_ptr(ctx_.graph, ctx_.stack_base_val, *c, ctx_.env.opts().stack_base,
                                       ctx_.env.ptr_bits());
  }
  return v.id;
}

std::optional<uint64_t> BlockEvaluator::resolve_const(ValueId id, bool allow_smt) {
  if (auto c = ctx_.graph.constant_of(id)) return c;
  const ValueId exp = ctx_.expand_for_facts ? ctx_.expand_for_facts(id) : id;
  if (auto c = ctx_.graph.constant_of(exp)) return c;
  const ValueFacts::Constraints* cptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
  ValueId simp = exp;
  if (!ctx_.entry_known.empty() || cptr) {
    simp = ctx_.facts.with_known(exp, ctx_.entry_known, path_memo_, cptr);
    if (auto c = ctx_.graph.constant_of(simp)) return c;
  }
  return ctx_.facts.prove_constant(simp, cptr, allow_smt);
}

std::optional<VA> BlockEvaluator::resolve_mem_va(ValueId id) {
  if (auto c = resolve_const(id, /*allow_smt=*/true)) return *c;
  if (ctx_.stack_base_val != 0) {
    if (auto sb = try_extract_stack_base_va(ctx_.graph, id, ctx_.stack_base_val, ctx_.env.opts().stack_base,
                                            ctx_.env.stack_arena_end(), ctx_.env.ptr_bits())) {
      return *sb;
    }
    if (!ctx_.entry_known.empty() || !ctx_.entry_constraints.empty()) {
      const ValueId exp = ctx_.expand_for_facts ? ctx_.expand_for_facts(id) : id;
      const ValueFacts::Constraints* cptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
      const ValueId simp = ctx_.facts.with_known(exp, ctx_.entry_known, path_memo_, cptr);
      if (auto sb = try_extract_stack_base_va(ctx_.graph, simp, ctx_.stack_base_val, ctx_.env.opts().stack_base,
                                              ctx_.env.stack_arena_end(), ctx_.env.ptr_bits())) {
        return *sb;
      }
    }
  }
  return std::nullopt;
}

void BlockEvaluator::mark_stack_derived(ValueId id) {
  if (id != 0 && !ctx_.graph.constant_of(id)) {
    ctx_.stack_derived_values.insert(id);
  }
}

bool BlockEvaluator::is_stack_derived(const EvalVal& v) const {
  if (!ctx_.env.opts().fresh_stack || v.id == 0) return false;
  if (ctx_.graph.constant_of(v.id)) {
    return v.is_stack_ptr;
  }
  if (v.is_stack_ptr) return true;
  return is_stack_derived_value(ctx_.graph, ctx_.stack_derived_values, v.id);
}

bool BlockEvaluator::may_alias_local_stack(const EvalVal& addr) const {
  if (!ctx_.env.opts().fresh_stack || addr.id == 0) return false;
  if (addr.is_stack_ptr) return true;
  const VA stk_lo = ctx_.env.opts().stack_base;
  const VA stk_hi = ctx_.env.stack_arena_end();
  if (stk_lo >= stk_hi) return false;
  if (auto c = ctx_.graph.constant_of(addr.id)) {
    return *c >= stk_lo && *c < stk_hi;
  }

  std::vector<ValueId> wl{addr.id};
  std::unordered_set<ValueId> vis{addr.id};
  size_t visited = 0;
  while (!wl.empty()) {
    const ValueId cur = wl.back();
    wl.pop_back();
    if (++visited > 256) return true;
    if (cur == 0 || cur >= ctx_.graph.size()) continue;
    if (ctx_.stack_derived_values.contains(cur)) return true;

    const ValueGraph::Node& n = ctx_.graph.node(cur);
    if (n.kind == ValueGraph::Kind::Constant) {
      if (n.bits == ctx_.env.ptr_bits() && n.imm >= stk_lo && n.imm < stk_hi) return true;
      continue;
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      const bool any_stk_in_mem =
          meta_.stack_addr_escaped || meta_.sym_stack_ptr_spilled || !meta_.mem_stack_ptr.empty();
      auto oit = ctx_.unknown_origins.find(cur);
      if (oit == ctx_.unknown_origins.end()) {
        if (any_stk_in_mem) return true;
        continue;
      }
      switch (oit->second.kind) {
        case UnknownOrigin::Kind::StackBase:
          return true;
        case UnknownOrigin::Kind::EntryArg:
        case UnknownOrigin::Kind::EntryReg:
        case UnknownOrigin::Kind::UnreadUnique:
        case UnknownOrigin::Kind::WayPhi:
        case UnknownOrigin::Kind::MergePhi:
          continue;
        case UnknownOrigin::Kind::CallResult:
        case UnknownOrigin::Kind::CallClobberReg:
          if (meta_.stack_addr_escaped) return true;
          continue;
        case UnknownOrigin::Kind::OpaqueInsnClobberReg:
        case UnknownOrigin::Kind::EffectResult:
        case UnknownOrigin::Kind::OpaqueReg:
          if (any_stk_in_mem) return true;
          continue;
      }
      continue;
    }
    if (n.opcode == ValueGraph::kImageLoad) continue;
    if (n.a != 0 && vis.insert(n.a).second) wl.push_back(n.a);
    if (n.b != 0 && vis.insert(n.b).second) wl.push_back(n.b);
  }
  return false;
}

void BlockEvaluator::record_reg_dep(uint32_t coff, uint32_t sz) {
  if (!ctx_.cf_deps || sz == 0) return;
  for (const auto& p : ctx_.cf_deps->regs) {
    if (p.first == coff && p.second == sz) return;
  }
  ctx_.cf_deps->regs.emplace_back(coff, sz);
}

void BlockEvaluator::record_mem_dep(VA va, uint32_t sz) {
  if (!ctx_.cf_deps || sz == 0) return;
  for (const auto& p : ctx_.cf_deps->mems) {
    if (p.first == va && p.second == sz) return;
  }
  ctx_.cf_deps->mems.emplace_back(va, sz);
}

BlockEvaluator::EvalVal BlockEvaluator::coerce_val(const EvalVal& v, unsigned dst_bits) {
  if (v.id == 0) return EvalVal{ctx_.graph.constant(0, dst_bits)};
  const unsigned cur_bits = ctx_.graph.bits(v.id);
  if (cur_bits == dst_bits) return v;
  const ValueId coerced = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), v.id, 0, dst_bits);
  const bool keep_stk = v.is_stack_ptr && ctx_.env.opts().fresh_stack && dst_bits == ctx_.env.ptr_bits();
  if (is_stack_derived(v) && dst_bits >= ctx_.env.ptr_bits()) mark_stack_derived(coerced);
  std::optional<VA> keep_iat = (dst_bits == ctx_.env.ptr_bits()) ? v.iat_slot_va : std::nullopt;
  return EvalVal{coerced, keep_stk, keep_iat};
}

BlockEvaluator::EvalVal BlockEvaluator::read_unique(uint64_t off, uint32_t sz) {
  if (sz == 0) return EvalVal{ctx_.graph.constant(0, 8)};
  if (sz > EvalState::kMaxValueBytes) {
    throw std::runtime_error("BlockEvaluator::read_unique unsupported width " + std::to_string(sz));
  }
  EvalCell cells[EvalState::kMaxValueBytes];
  uint32_t i = 0;
  while (i < sz) {
    auto it = uniques_.find(off + i);
    if (it != uniques_.end() && it->second.kind != EvalCell::Unset && it->second.kind != EvalCell::Opaque) {
      cells[i] = it->second;
      ++i;
      continue;
    }
    uint32_t run = 1;
    while (i + run < sz) {
      auto nit = uniques_.find(off + i + run);
      if (nit != uniques_.end() && nit->second.kind != EvalCell::Unset && nit->second.kind != EvalCell::Opaque) {
        break;
      }
      ++run;
    }
    const uint64_t csid = ctx_.next_clobber_site_id++;
    const ValueId u = alloc_unknown(
        run * 8u, UnknownOrigin{UnknownOrigin::Kind::UnreadUnique, ctx_.node_id, 0, 0, off + i, run, csid});
    for (uint32_t b = 0; b < run; ++b) {
      cells[i + b] = EvalCell{u, static_cast<uint8_t>(b), 0, EvalCell::Part};
    }
    i += run;
  }
  auto val = EvalState::value_of(ctx_.graph, cells, sz);
  if (!val) {
    throw std::runtime_error("BlockEvaluator::read_unique failed to reassemble unique slice");
  }
  return EvalVal{*val, false, std::nullopt};
}

void BlockEvaluator::write_unique(uint64_t off, uint32_t sz, const EvalVal& v) {
  if (sz == 0) return;
  uint8_t cbytes[16];
  if (sz <= 16 && ctx_.graph.extract_constant_bytes(v.id, cbytes, sz)) {
    for (uint32_t i = 0; i < sz; ++i) {
      uniques_[off + i] = EvalCell{0, 0, cbytes[i], EvalCell::Known};
    }
    return;
  }
  for (uint32_t i = 0; i < sz; ++i) {
    uniques_[off + i] = EvalCell{v.id, static_cast<uint8_t>(i), 0, EvalCell::Part};
  }
}

BlockEvaluator::EvalVal BlockEvaluator::read_reg(uint32_t coff, uint32_t sz) {
  if (sz == 0 || sz > EvalState::kMaxValueBytes) {
    throw std::runtime_error("BlockEvaluator::read_reg invalid size " + std::to_string(sz));
  }
  EvalCell buf[EvalState::kMaxValueBytes];
  bool all_known = true;
  uint32_t known_run_start = 0;
  bool in_known_run = false;
  uint32_t i = 0;
  while (i < sz) {
    EvalCell c = state_.reg_cell(coff + i);
    if (c.kind == EvalCell::Unset) {
      // Untouched dynamic register bytes start zero-initialized.
      c = EvalCell{0, 0, 0, EvalCell::Known};
    } else if (c.kind == EvalCell::Opaque) {
      all_known = false;
      if (in_known_run) {
        record_reg_dep(coff + known_run_start, i - known_run_start);
        in_known_run = false;
      }
      uint32_t run = 1;
      while (i + run < sz && run < 8u && state_.reg_cell(coff + i + run).kind == EvalCell::Opaque) {
        ++run;
      }
      const uint64_t csid = ctx_.next_clobber_site_id++;
      const ValueId u = alloc_unknown(
          run * 8u, UnknownOrigin{UnknownOrigin::Kind::OpaqueReg, ctx_.node_id, 0, 0, coff + i, run, csid});
      // Memoize back into `state_` so repeated reads within this path share the same SSA value (`sub rax, rax == 0`).
      state_.write_reg(ctx_.graph, coff + i, run, u);
      for (uint32_t b = 0; b < run; ++b) {
        buf[i + b] = EvalCell{u, static_cast<uint8_t>(b), 0, EvalCell::Part};
      }
      i += run;
      continue;
    }
    if (c.kind == EvalCell::Known) {
      if (!in_known_run) {
        known_run_start = i;
        in_known_run = true;
      }
    } else {
      all_known = false;
      if (in_known_run) {
        record_reg_dep(coff + known_run_start, i - known_run_start);
        in_known_run = false;
      }
    }
    buf[i] = c;
    ++i;
  }
  if (in_known_run) {
    record_reg_dep(coff + known_run_start, sz - known_run_start);
  }
  auto val = EvalState::value_of(ctx_.graph, buf, sz);
  if (!val) {
    throw std::runtime_error("BlockEvaluator::read_reg failed to assemble register value");
  }
  const uint32_t pb = ctx_.env.ptr_bytes();
  bool is_stk = false;
  if (ctx_.env.opts().fresh_stack) {
    if (sz == pb) {
      if (auto it = meta_.reg_stack_ptr.find(coff); it != meta_.reg_stack_ptr.end() && it->second == sz) {
        is_stk = true;
      }
    }
    if (!is_stk && !all_known) {
      for (uint32_t k = 0; k < sz; ++k) {
        if (meta_.reg_stack_taint.contains(coff + k)) {
          mark_stack_derived(*val);
          break;
        }
      }
    }
  }
  std::optional<VA> iat_slot;
  if (sz == pb) {
    if (auto it = meta_.reg_iat_slot.find(coff); it != meta_.reg_iat_slot.end()) {
      iat_slot = it->second;
    }
  }
  return EvalVal{*val, is_stk, iat_slot};
}

void BlockEvaluator::write_reg(uint32_t coff, uint32_t sz, const EvalVal& raw_v) {
  if (sz == 0) return;
  const EvalVal v = coerce_val(raw_v, sz * 8u);
  const uint32_t pb = ctx_.env.ptr_bytes();

  erase_u32_range(meta_.reg_stack_ptr, coff, sz);
  erase_iat_u32(meta_.reg_iat_slot, coff, sz, pb);
  for (uint32_t i = 0; i < sz; ++i) {
    meta_.reg_stack_taint.erase(coff + i);
  }

  state_.write_reg(ctx_.graph, coff, sz, v.id);

  if (ctx_.env.opts().fresh_stack) {
    if (ctx_.graph.constant_of(v.id)) {
      if (v.is_stack_ptr && sz == pb) {
        meta_.reg_stack_ptr[coff] = sz;
        for (uint32_t i = 0; i < sz; ++i)
          meta_.reg_stack_taint.insert(coff + i);
      }
    } else if (sz > 1 && is_stack_derived(v)) {
      mark_stack_derived(v.id);
      for (uint32_t i = 0; i < sz; ++i)
        meta_.reg_stack_taint.insert(coff + i);
    }
  }
  if (v.iat_slot_va && sz == pb) {
    meta_.reg_iat_slot[coff] = *v.iat_slot_va;
  }

  // Apply shared x86/x86-64 sub-register write policy (32-bit GPR writes zero-extend to 64 bits on x86-64).
  const bool is_gpr64 = ctx_.env.layout().is_gpr64_base(coff);
  const SubRegWritePlan wr_plan = plan_subreg_write(ctx_.env.arch(), is_gpr64, is_gpr64 ? 8u : sz, 0u, sz);
  if (wr_plan.policy == SubRegWritePolicy::ZeroExtendFull) {
    const uint32_t hi_off = coff + wr_plan.zero_hi_byte_offset;
    const uint32_t hi_sz = wr_plan.zero_hi_bytes;
    state_.write_reg(ctx_.graph, hi_off, hi_sz, ctx_.graph.constant(0, hi_sz * 8u));
    erase_u32_range(meta_.reg_stack_ptr, hi_off, hi_sz);
    erase_iat_u32(meta_.reg_iat_slot, hi_off, hi_sz, pb);
    for (uint32_t i = 0; i < hi_sz; ++i)
      meta_.reg_stack_taint.erase(hi_off + i);
  }
}

std::optional<BlockEvaluator::EvalVal> BlockEvaluator::try_read_concrete_or_state_mem(VA va, uint32_t sz) {
  if (sz == 0 || sz > EvalState::kMaxValueBytes || UINT64_MAX - va < sz - 1) return std::nullopt;
  EvalCell cells[EvalState::kMaxValueBytes];
  bool all_known = true;
  uint32_t known_run_start = 0;
  bool in_known_run = false;
  for (uint32_t i = 0; i < sz; ++i) {
    EvalCell c = state_.mem_cell(va + i);
    if (c.kind == EvalCell::Opaque) return std::nullopt;
    if (c.kind == EvalCell::Unset) {
      auto b = ctx_.env.read_base_image_byte(va + i, meta_.writable_image_invalidated);
      if (!b) return std::nullopt;
      c = EvalCell{0, 0, *b, EvalCell::Known};
    }
    if (c.kind == EvalCell::Known) {
      if (!in_known_run) {
        known_run_start = i;
        in_known_run = true;
      }
    } else {
      all_known = false;
      if (in_known_run) {
        record_mem_dep(va + known_run_start, i - known_run_start);
        in_known_run = false;
      }
    }
    cells[i] = c;
  }
  if (in_known_run) {
    record_mem_dep(va + known_run_start, sz - known_run_start);
  }
  auto val = EvalState::value_of(ctx_.graph, cells, sz);
  if (!val) return std::nullopt;
  const uint32_t pb = ctx_.env.ptr_bytes();
  bool is_stk = false;
  if (ctx_.env.opts().fresh_stack && sz == pb) {
    if (auto it = meta_.mem_stack_ptr.find(va); it != meta_.mem_stack_ptr.end() && it->second == sz) {
      is_stk = true;
    } else if (!all_known && (meta_.sym_stack_ptr_spilled || meta_.stack_addr_escaped)) {
      if (ctx_.stack_derived_values.contains(*val)) is_stk = true;
    }
  }
  std::optional<VA> iat_slot;
  if (sz == pb) {
    if (auto it = meta_.mem_iat_slot.find(va); it != meta_.mem_iat_slot.end()) {
      iat_slot = it->second;
    }
  }
  return EvalVal{*val, is_stk, iat_slot};
}

BlockEvaluator::EvalVal BlockEvaluator::mem_load(const EvalVal& addr, uint32_t sz, VA insn_va) {
  const uint32_t pb = ctx_.env.ptr_bytes();
  const unsigned out_bits = sz * 8u;
  if (auto va_opt = resolve_mem_va(addr.id)) {
    const VA va = *va_opt;
    if (auto hit = try_read_concrete_or_state_mem(va, sz)) {
      return *hit;
    }
    // Unreadable from `EvalState` + constant/readable base image: emit ordered `EvalEffect::Load`.
    const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
    const ValueId res =
        alloc_unknown(out_bits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, 0, 0, sz, 0});
    EvalEffect eff;
    eff.kind = EvalEffect::Kind::Load;
    eff.insn_va = insn_va;
    eff.addr = ctx_.graph.constant(va, ctx_.env.ptr_bits());
    eff.size = sz;
    eff.result = res;
    eff.addr_is_stack_ptr = addr.is_stack_ptr || ctx_.env.is_local_stack_va(va);
    effects_.push_back(std::move(eff));

    std::optional<VA> iat_slot;
    if (sz == pb) {
      if (ctx_.env.iat_imports().contains(va)) {
        iat_slot = va;
      } else if (auto it = meta_.mem_iat_slot.find(va); it != meta_.mem_iat_slot.end()) {
        iat_slot = it->second;
      }
    }
    if (ctx_.env.opts().fresh_stack && sz >= pb && (meta_.stack_addr_escaped || meta_.sym_stack_ptr_spilled)) {
      mark_stack_derived(res);
    }
    return EvalVal{res, false, iat_slot};
  }

  // Symbolic address: if `finite_domain` is enabled and `ValueFacts` proves every possible address
  // lands strictly inside immutable `MemoryMutability::Constant` image memory untouched by `EvalState`,
  // represent as a pure `ValueGraph::kImageLoad` so jump tables and LUTs remain transparent.
  if (ctx_.env.opts().indirect.finite_domain && ctx_.env.opts().indirect.image_loads_in_walk &&
      ctx_.env.opts().indirect.max_rounds > 0 && (sz == 1 || sz == 2 || sz == 4 || sz == 8)) {
    const ValueId orig_exp = ctx_.expand_for_facts ? ctx_.expand_for_facts(addr.id) : addr.id;
    ValueId exp_addr = orig_exp;
    const ValueFacts::Constraints* path_ptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
    auto addrs = ctx_.facts.values(exp_addr, ValueFacts::kMaxCases, path_ptr);
    if (!addrs) {
      const ValueId collapsed = ctx_.facts.collapse_const_subexprs(exp_addr);
      if (collapsed != exp_addr) {
        exp_addr = collapsed;
        if (auto cva = ctx_.graph.constant_of(exp_addr)) {
          if (auto hit = try_read_concrete_or_state_mem(*cva, sz)) return *hit;
        }
        addrs = ctx_.facts.values(exp_addr, ValueFacts::kMaxCases, path_ptr);
      }
    }
    if (addrs && !addrs->empty()) {
      if (addrs->size() == 1) {
        if (auto hit = try_read_concrete_or_state_mem((*addrs)[0], sz)) return *hit;
      }
      bool all_const_image = true;
      for (VA a : *addrs) {
        if (!ctx_.env.is_immutable_constant_range(a, sz) || state_.has_written_mem(a, sz)) {
          all_const_image = false;
          break;
        }
      }
      if (all_const_image) {
        const ValueId lift_addr = (exp_addr != orig_exp) ? ctx_.facts.collapse_const_subexprs(addr.id) : addr.id;
        return EvalVal{ctx_.graph.image_load(lift_addr, sz), false, std::nullopt};
      }
    }
  }

  // General symbolic memory load: emit ordered `EvalEffect::Load`.
  const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
  const ValueId res =
      alloc_unknown(out_bits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, 0, 0, sz, 0});
  EvalEffect eff;
  eff.kind = EvalEffect::Kind::Load;
  eff.insn_va = insn_va;
  eff.addr = addr.id;
  eff.size = sz;
  eff.result = res;
  eff.addr_is_stack_ptr = is_stack_derived(addr);
  effects_.push_back(std::move(eff));
  if (ctx_.env.opts().fresh_stack && sz >= pb &&
      (meta_.stack_addr_escaped || meta_.sym_stack_ptr_spilled ||
       (!meta_.mem_stack_ptr.empty() && may_alias_local_stack(addr)))) {
    mark_stack_derived(res);
  }
  return EvalVal{res, false, std::nullopt};
}

void BlockEvaluator::check_stack_ptr_escape(const EvalVal& addr, const EvalVal& val, uint32_t sz) {
  if (!ctx_.env.opts().fresh_stack || meta_.stack_addr_escaped) return;
  if (!is_stack_derived(val)) return;
  const auto addr_c = resolve_mem_va(addr.id);
  if (!addr_c || !ctx_.env.is_local_stack_va(*addr_c)) {
    meta_.stack_addr_escaped = true;
  } else if (sz < ctx_.env.ptr_bytes() || !ctx_.graph.constant_of(val.id)) {
    meta_.sym_stack_ptr_spilled = true;
  }
}

void BlockEvaluator::invalidate_concrete_store_shadow(VA va, uint32_t sz, bool mark_opaque) {
  erase_iat_va(meta_.mem_iat_slot, va, sz, ctx_.env.ptr_bytes());
  bool had_partial = false;
  erase_va_range(meta_.mem_stack_ptr, va, sz, nullptr, &had_partial);
  if (ctx_.env.opts().fresh_stack && had_partial) {
    meta_.sym_stack_ptr_spilled = true;
  }
  if (mark_opaque && sz > 0) {
    if (va <= UINT64_MAX - sz) {
      state_.mark_mem_opaque(va, va + sz, /*mark_unset=*/true);
    } else {
      for (uint32_t b = 0; b < sz && va + b >= va; ++b) {
        state_.set_mem_cell(va + b, EvalCell{0, 0, 0, EvalCell::Opaque});
      }
    }
  }
}

void BlockEvaluator::invalidate_symbolic_store_mem(const EvalVal& addr, uint32_t sz) {
  meta_.mem_iat_slot.clear();
  const auto& opts = ctx_.env.opts();
  const VA stk_lo = opts.stack_base;
  const VA stk_top = opts.stack_top;
  const VA stk_end = ctx_.env.stack_arena_end();
  const VA stk_guard_hi = (UINT64_MAX - stk_end >= 0x200ULL) ? (stk_end + 0x200ULL) : UINT64_MAX;

  // Always mark populated non-arena, non-constant memory cells `Opaque`.
  state_.mark_mem_opaque_if([&](VA va) {
    if (opts.fresh_stack && va >= stk_lo && va < stk_guard_hi) return false;
    if (ctx_.env.find_arena_index(va, 1) >= 0) return false;
    if (ctx_.env.is_immutable_constant_range(va, 1)) return false;
    return true;
  });

  if (opts.fresh_stack && opts.memory.symbolic_store_invalidates_stack) {
    if (may_alias_local_stack(addr)) {
      auto invalidate_stk_win = [&](VA lo, VA hi) {
        if (lo >= hi) return;
        state_.mark_mem_opaque(lo, hi, /*mark_unset=*/true);
        bool overlapped = false;
        erase_va_range(meta_.mem_stack_ptr, lo, hi - lo, &overlapped);
        if (overlapped) meta_.sym_stack_ptr_spilled = true;
      };

      bool narrowed = false;
      ValueId exp_no_sb = ctx_.expand_for_facts ? ctx_.expand_for_facts(addr.id) : addr.id;
      const ValueFacts::Constraints* path_ptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
      if (!ctx_.entry_known.empty() || path_ptr != nullptr) {
        std::unordered_map<ValueId, ValueId> kn_memo;
        exp_no_sb = ctx_.facts.with_known(exp_no_sb, ctx_.entry_known, kn_memo, path_ptr);
      }
      if (stack_base_ops_align16_safe(ctx_.graph, ctx_.facts, path_ptr, exp_no_sb, ctx_.stack_base_val, stk_lo,
                                      ctx_.env.ptr_bits())) {
        ValueId exp_addr = exp_no_sb;
        if (ctx_.stack_base_val != 0) {
          std::map<ValueId, uint64_t> known_sb = ctx_.entry_known;
          known_sb[ctx_.stack_base_val] = opts.stack_base;
          std::unordered_map<ValueId, ValueId> sb_memo;
          exp_addr = ctx_.facts.with_known(exp_addr, known_sb, sb_memo, path_ptr);
        }
        if (auto addrs = ctx_.facts.values(exp_addr, 16, path_ptr); addrs && !addrs->empty()) {
          narrowed = true;
          for (VA sva : *addrs) {
            if (sva < stk_end && (UINT64_MAX - sva < sz || sva + sz > stk_lo)) {
              const VA lo = std::max(sva, stk_lo);
              const VA hi = (UINT64_MAX - sva < sz) ? stk_end : std::min(sva + sz, stk_end);
              invalidate_stk_win(lo, hi);
            }
          }
        }
      }
      if (!narrowed) {
        std::vector<std::pair<VA, VA>> ranges;
        if (try_bound_stack_store_ranges(ctx_.graph, addr.id, sz, ctx_.stack_base_val, stk_lo, stk_end,
                                         ctx_.env.ptr_bits(), ranges) ||
            (exp_no_sb != addr.id && try_bound_stack_store_ranges(ctx_.graph, exp_no_sb, sz, ctx_.stack_base_val,
                                                                  stk_lo, stk_end, ctx_.env.ptr_bits(), ranges))) {
          narrowed = true;
          for (const auto& [rlo, rhi] : ranges) {
            invalidate_stk_win(rlo, rhi);
          }
        }
      }
      if (!narrowed) {
        invalidate_stk_win(stk_lo, stk_top);
        const VA home_lo = stk_top + ctx_.env.ptr_bytes();
        invalidate_stk_win(home_lo, stk_end);
      }
    }
  }

  if (opts.memory.symbolic_store_invalidates_writable) {
    meta_.writable_image_invalidated = true;
  }
}

void BlockEvaluator::mem_store(const EvalVal& addr, const EvalVal& val, uint32_t sz, VA insn_va) {
  check_stack_ptr_escape(addr, val, sz);
  const uint32_t pb = ctx_.env.ptr_bytes();
  const ValueId eff_val = materialize_for_symbolic(val);
  if (auto va_opt = resolve_mem_va(addr.id)) {
    const VA va = *va_opt;
    invalidate_concrete_store_shadow(va, sz, /*mark_opaque=*/false);
    state_.write_mem(ctx_.graph, va, sz, val.id);
    if (ctx_.env.opts().fresh_stack && sz == pb) {
      if (ctx_.graph.constant_of(val.id) && val.is_stack_ptr) {
        meta_.mem_stack_ptr[va] = sz;
      }
    }
    if (val.iat_slot_va && sz == pb) {
      meta_.mem_iat_slot[va] = *val.iat_slot_va;
    }
    EvalEffect eff;
    eff.kind = EvalEffect::Kind::Store;
    eff.insn_va = insn_va;
    eff.addr = ctx_.graph.constant(va, ctx_.env.ptr_bits());
    eff.value = eff_val;
    eff.size = sz;
    eff.val_is_stack_ptr = val.is_stack_ptr;
    eff.addr_is_stack_ptr = addr.is_stack_ptr || ctx_.env.is_local_stack_va(va);
    effects_.push_back(std::move(eff));
    return;
  }

  invalidate_symbolic_store_mem(addr, sz);
  EvalEffect eff;
  eff.kind = EvalEffect::Kind::Store;
  eff.insn_va = insn_va;
  eff.addr = materialize_for_symbolic(addr);
  eff.value = eff_val;
  eff.size = sz;
  eff.val_is_stack_ptr = val.is_stack_ptr;
  eff.addr_is_stack_ptr = is_stack_derived(addr);
  effects_.push_back(std::move(eff));
}

void BlockEvaluator::invalidate_opaque_insn_side_effects(const CachedInsn& cinsn, bool always_invalidate_mem,
                                                         std::vector<EvalEffect::ClobberedReg>& out_clobbers) {
  meta_.mem_iat_slot.clear();
  bool writes_mem = false;
  for (const auto& opnd : cinsn.dis.operands) {
    if (opnd.type == "mem" && (opnd.access == "write" || opnd.access == "readwrite")) {
      writes_mem = true;
      break;
    }
  }
  if (writes_mem || always_invalidate_mem) {
    meta_.mem_stack_ptr.clear();
    if (ctx_.env.opts().fresh_stack) {
      meta_.sym_stack_ptr_spilled = true;
    }
    meta_.writable_image_invalidated = true;
    const auto& opts = ctx_.env.opts();
    state_.mark_mem_opaque_if([&](VA va) {
      if (ctx_.env.is_immutable_constant_range(va, 1)) return false;
      return true;
    });
    if (opts.fresh_stack) {
      if (opts.stack_base < opts.stack_top) {
        state_.mark_mem_opaque(opts.stack_base, opts.stack_top, /*mark_unset=*/true);
      }
      const VA home_lo = opts.stack_top + ctx_.env.ptr_bytes();
      if (home_lo < ctx_.env.stack_arena_end()) {
        state_.mark_mem_opaque(home_lo, ctx_.env.stack_arena_end(), /*mark_unset=*/true);
      }
    }
  }

  const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
  const uint64_t flag_csid = ctx_.next_clobber_site_id++;
  const uint32_t pb = ctx_.env.ptr_bytes();

  auto clobber_one_reg = [&](const std::string& raw_reg) {
    const std::string rname = to_upper_ascii(raw_reg);
    if (rname == "RFLAGS" || rname == "EFLAGS" || rname == "FLAGS") {
      for (const char* fl : kX86CoreStatusFlags) {
        auto slot = ctx_.env.layout().find_reg(fl);
        if (!slot) continue;
        const auto [foff, fsz] = *slot;
        const ValueId u = alloc_unknown(fsz * 8u, UnknownOrigin{UnknownOrigin::Kind::OpaqueInsnClobberReg, ctx_.node_id,
                                                                eff_idx, 0, foff, fsz, flag_csid});
        state_.write_reg(ctx_.graph, foff, fsz, u);
        out_clobbers.push_back({foff, fsz, flag_csid, u});
      }
      return;
    }
    auto slot = ctx_.env.layout().find_reg(rname);
    if (!slot) return;
    const auto [off, sz] = *slot;
    if (ctx_.env.arch() == Arch::X86_64 && sz == 4 && ctx_.env.layout().is_gpr64_base(off)) {
      const uint64_t csid = ctx_.next_clobber_site_id++;
      const ValueId lo32 = alloc_unknown(
          32, UnknownOrigin{UnknownOrigin::Kind::OpaqueInsnClobberReg, ctx_.node_id, eff_idx, 0, off, 4, csid});
      const ValueId ext64 = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), lo32, 0, 64);
      erase_u32_range(meta_.reg_stack_ptr, off, 8);
      erase_iat_u32(meta_.reg_iat_slot, off, 8, pb);
      for (uint32_t i = 0; i < 8; ++i)
        meta_.reg_stack_taint.erase(off + i);
      state_.write_reg(ctx_.graph, off, 8, ext64);
      out_clobbers.push_back({off, 4, csid, lo32});
    } else {
      erase_u32_range(meta_.reg_stack_ptr, off, sz);
      erase_iat_u32(meta_.reg_iat_slot, off, sz, pb);
      for (uint32_t i = 0; i < sz; ++i)
        meta_.reg_stack_taint.erase(off + i);
      uint32_t cur = 0;
      while (cur < sz) {
        const uint32_t chunk = next_clobber_chunk_size(sz - cur);
        const uint64_t csid = ctx_.next_clobber_site_id++;
        const ValueId u = alloc_unknown(chunk * 8u, UnknownOrigin{UnknownOrigin::Kind::OpaqueInsnClobberReg,
                                                                  ctx_.node_id, eff_idx, 0, off + cur, chunk, csid});
        state_.write_reg(ctx_.graph, off + cur, chunk, u);
        out_clobbers.push_back({off + cur, chunk, csid, u});
        cur += chunk;
      }
    }
  };

  for (const auto& opnd : cinsn.dis.operands) {
    if (opnd.type == "reg" && (opnd.access == "write" || opnd.access == "readwrite")) {
      clobber_one_reg(opnd.reg);
    }
  }
  for (const std::string& imp_reg :
       ctx_.env.disasm().implicit_written_regs(cinsn.dis.raw_bytes.data(), cinsn.dis.raw_bytes.size())) {
    clobber_one_reg(imp_reg);
  }
}

bool BlockEvaluator::step_special_insn(const CachedInsn& cinsn, BlockEvalStop& out_stop) {
  const bool is64 = (ctx_.env.arch() == Arch::X86_64);
  switch (cinsn.special) {
    case SpecialInsnKind::Trap:
      out_stop.kind = BlockEvalStop::Kind::Trap;
      out_stop.insn_va = cinsn.dis.va;
      return true;

    case SpecialInsnKind::FastFail: {
      const char* code_reg = is64 ? "RCX" : "ECX";
      auto slot = ctx_.env.layout().find_reg(code_reg);
      const EvalVal cv =
          slot ? read_reg(slot->first, slot->second) : EvalVal{ctx_.graph.constant(0, ctx_.env.ptr_bits())};
      out_stop.kind = BlockEvalStop::Kind::FastFail;
      out_stop.insn_va = cinsn.dis.va;
      out_stop.fastfail_code = cv.id;
      return true;
    }

    case SpecialInsnKind::ShadowStackNoop:
      return false;

    case SpecialInsnKind::Mfence:
    case SpecialInsnKind::Lfence:
    case SpecialInsnKind::Sfence: {
      EvalEffect eff;
      eff.kind = EvalEffect::Kind::Fence;
      eff.insn_va = cinsn.dis.va;
      eff.fence_ordering = (cinsn.special == SpecialInsnKind::Mfence)   ? llvm::AtomicOrdering::SequentiallyConsistent
                           : (cinsn.special == SpecialInsnKind::Lfence) ? llvm::AtomicOrdering::Acquire
                                                                        : llvm::AtomicOrdering::Release;
      effects_.push_back(std::move(eff));
      return false;
    }

    case SpecialInsnKind::Cpuid: {
      const char* r_ax = is64 ? "RAX" : "EAX";
      const char* r_bx = is64 ? "RBX" : "EBX";
      const char* r_cx = is64 ? "RCX" : "ECX";
      const char* r_dx = is64 ? "RDX" : "EDX";
      const auto slot_ax = ctx_.env.layout().find_reg(r_ax).value();
      const auto slot_bx = ctx_.env.layout().find_reg(r_bx).value();
      const auto slot_cx = ctx_.env.layout().find_reg(r_cx).value();
      const auto slot_dx = ctx_.env.layout().find_reg(r_dx).value();
      const EvalVal eax_in = read_reg(slot_ax.first, 4);
      const EvalVal ecx_in = read_reg(slot_cx.first, 4);

      if (!ctx_.env.opts().concrete_cpuid.empty()) {
        if (auto leaf = resolve_const(eax_in.id)) {
          std::optional<uint32_t> subleaf;
          if (auto sub = resolve_const(ecx_in.id)) subleaf = static_cast<uint32_t>(*sub);
          if (auto hit = lookup_cpuid(ctx_.env.opts().concrete_cpuid, static_cast<uint32_t>(*leaf), subleaf)) {
            write_reg(slot_ax.first, 4, EvalVal{ctx_.graph.constant((*hit)[0], 32)});
            write_reg(slot_bx.first, 4, EvalVal{ctx_.graph.constant((*hit)[1], 32)});
            write_reg(slot_cx.first, 4, EvalVal{ctx_.graph.constant((*hit)[2], 32)});
            write_reg(slot_dx.first, 4, EvalVal{ctx_.graph.constant((*hit)[3], 32)});
            return false;
          }
        }
      }
      const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
      EvalEffect eff;
      eff.kind = EvalEffect::Kind::Cpuid;
      eff.insn_va = cinsn.dis.va;
      eff.value = eax_in.id;
      eff.rhs = ecx_in.id;
      eff.extra_results.reserve(4);
      for (uint32_t sub = 0; sub < 4; ++sub) {
        eff.extra_results.push_back(
            alloc_unknown(32, UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, sub, 0, 4, 0}));
      }
      write_reg(slot_ax.first, 4, EvalVal{eff.extra_results[0]});
      write_reg(slot_bx.first, 4, EvalVal{eff.extra_results[1]});
      write_reg(slot_cx.first, 4, EvalVal{eff.extra_results[2]});
      write_reg(slot_dx.first, 4, EvalVal{eff.extra_results[3]});
      effects_.push_back(std::move(eff));
      return false;
    }

    case SpecialInsnKind::Rdtsc:
    case SpecialInsnKind::Rdtscp: {
      const char* r_ax = is64 ? "RAX" : "EAX";
      const char* r_dx = is64 ? "RDX" : "EDX";
      const char* r_cx = is64 ? "RCX" : "ECX";
      const auto slot_ax = ctx_.env.layout().find_reg(r_ax).value();
      const auto slot_dx = ctx_.env.layout().find_reg(r_dx).value();
      const auto slot_cx = ctx_.env.layout().find_reg(r_cx).value();
      if (ctx_.env.opts().concrete_tsc) {
        const uint64_t tsc = *ctx_.env.opts().concrete_tsc;
        write_reg(slot_ax.first, 4, EvalVal{ctx_.graph.constant(static_cast<uint32_t>(tsc), 32)});
        write_reg(slot_dx.first, 4, EvalVal{ctx_.graph.constant(static_cast<uint32_t>(tsc >> 32), 32)});
        if (cinsn.special == SpecialInsnKind::Rdtscp) {
          write_reg(slot_cx.first, 4, EvalVal{ctx_.graph.constant(0, 32)});
        }
        return false;
      }
      const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
      EvalEffect eff;
      eff.kind = (cinsn.special == SpecialInsnKind::Rdtsc) ? EvalEffect::Kind::Rdtsc : EvalEffect::Kind::Rdtscp;
      eff.insn_va = cinsn.dis.va;
      const uint32_t nres = (cinsn.special == SpecialInsnKind::Rdtsc) ? 2u : 3u;
      eff.extra_results.reserve(nres);
      for (uint32_t sub = 0; sub < nres; ++sub) {
        eff.extra_results.push_back(
            alloc_unknown(32, UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, sub, 0, 4, 0}));
      }
      write_reg(slot_ax.first, 4, EvalVal{eff.extra_results[0]});
      write_reg(slot_dx.first, 4, EvalVal{eff.extra_results[1]});
      if (nres == 3) write_reg(slot_cx.first, 4, EvalVal{eff.extra_results[2]});
      effects_.push_back(std::move(eff));
      return false;
    }

    case SpecialInsnKind::SysInsn: {
      EvalEffect eff;
      eff.kind = EvalEffect::Kind::SysInsn;
      eff.insn_va = cinsn.dis.va;
      invalidate_opaque_insn_side_effects(cinsn, /*always_invalidate_mem=*/true, eff.clobbered_regs);
      effects_.push_back(std::move(eff));
      return false;
    }

    case SpecialInsnKind::None:
      break;
  }
  return false;
}

bool BlockEvaluator::try_eval_pure_forward_skip(const std::vector<PCodeOp>& ops, size_t start_idx, size_t end_idx,
                                                ValueId cond_id, const LockedAtomicPlan& atomic_plan,
                                                std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr,
                                                std::map<uint64_t, std::pair<uint32_t, VA>>& unique_iat_slot) {
  if (end_idx <= start_idx || end_idx > ops.size() || (end_idx - start_idx) > 32) return false;
  for (size_t i = start_idx; i < end_idx; ++i) {
    if (atomic_active_ && atomic_plan.kind != LockedAtomicKind::None && i == atomic_plan.store_idx &&
        static_cast<ghidra::OpCode>(ops[i].opcode) == ghidra::CPUI_STORE) {
      continue;
    }
    if (!is_pure_intra_skip_opcode(ops[i].opcode)) return false;
    if (ops[i].output && ops[i].inputs.empty()) return false;
    if (ops[i].output && ops[i].output->space == VarnodeSpace::Ram) return false;
    for (const auto& inp : ops[i].inputs) {
      if (inp.space == VarnodeSpace::Ram) return false;
    }
  }

  // Evaluate `[start_idx, end_idx)` on a CoW fallthrough copy (taken when `cond_id == 0`).
  EvalState fall_state = state_;
  WalkPathMeta fall_meta = meta_;
  std::map<uint64_t, EvalCell> fall_uniques = uniques_;
  std::vector<EvalEffect> dummy_effects;
  BlockEvaluator fall_eval(ctx_, fall_state, fall_meta, fall_uniques, dummy_effects);

  const uint32_t pb = ctx_.env.ptr_bytes();
  const unsigned pbits = ctx_.env.ptr_bits();
  std::map<uint64_t, std::pair<uint32_t, bool>> u_stk = unique_stack_ptr;
  std::map<uint64_t, std::pair<uint32_t, VA>> u_iat = unique_iat_slot;
  auto read_u = [&](const PCodeVarnode& vn) -> EvalVal {
    EvalVal v = fall_eval.read_vn(vn);
    if (vn.space == VarnodeSpace::Unique && vn.size == pb) {
      if (auto it = u_stk.find(vn.offset); it != u_stk.end() && it->second.first == vn.size) v.is_stack_ptr = true;
      if (auto it = u_iat.find(vn.offset); it != u_iat.end() && it->second.first == vn.size)
        v.iat_slot_va = it->second.second;
    }
    return v;
  };
  auto write_u = [&](const PCodeVarnode& vn, const EvalVal& v) {
    fall_eval.write_vn(vn, v);
    if (vn.space == VarnodeSpace::Unique) {
      erase_u64_pair_range(u_stk, vn.offset, vn.size);
      erase_u64_pair_range(u_iat, vn.offset, vn.size);
      if (vn.size == pb) {
        if (v.is_stack_ptr) u_stk[vn.offset] = {vn.size, true};
        if (v.iat_slot_va) u_iat[vn.offset] = {vn.size, *v.iat_slot_va};
      }
    }
  };
  for (size_t i = start_idx; i < end_idx; ++i) {
    if (atomic_active_ && atomic_plan.kind != LockedAtomicKind::None && i == atomic_plan.store_idx &&
        static_cast<ghidra::OpCode>(ops[i].opcode) == ghidra::CPUI_STORE) {
      continue;
    }
    const PCodeOp& op = ops[i];
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if (!op.output.has_value()) continue;
    const uint32_t out_sz = op.output->size;
    const unsigned out_bits = out_sz * 8u;
    if (opc == ghidra::CPUI_COPY) {
      write_u(*op.output, read_u(op.inputs[0]));
      continue;
    }
    const EvalVal a = read_u(op.inputs[0]);
    EvalVal b{};
    uint64_t aux = 0;
    if (opc == ghidra::CPUI_SUBPIECE) {
      aux = op.inputs[1].offset;
    } else if (opc == ghidra::CPUI_PIECE) {
      b = read_u(op.inputs[1]);
      aux = op.inputs[1].size;
    } else if (op.inputs.size() >= 2) {
      b = (op.inputs[1] == op.inputs[0]) ? a : read_u(op.inputs[1]);
    }
    const bool both_const =
        ctx_.graph.constant_of(a.id).has_value() && (b.id == 0 || ctx_.graph.constant_of(b.id).has_value());
    const ValueId a_id = both_const ? a.id : fall_eval.materialize_for_symbolic(a);
    const ValueId b_id = (b.id == 0 || both_const) ? b.id : fall_eval.materialize_for_symbolic(b);
    const ValueId res = ctx_.graph.op(op.opcode, a_id, b_id, out_bits, aux);
    bool res_stk = false;
    if (ctx_.env.opts().fresh_stack && out_bits == pbits) {
      if (fall_eval.is_stack_derived(a) || fall_eval.is_stack_derived(b)) {
        if (ctx_.graph.constant_of(res)) res_stk = true;
        else fall_eval.mark_stack_derived(res);
      }
    }
    std::optional<VA> res_iat;
    if (out_bits == pbits && a.iat_slot_va &&
        (opc == ghidra::CPUI_INT_ZEXT || (opc == ghidra::CPUI_SUBPIECE && aux == 0))) {
      res_iat = a.iat_slot_va;
    }
    write_u(*op.output, EvalVal{res, res_stk, res_iat});
  }

  // Detect all differing register bytes (expanding full `ptr_bytes` whenever overlapping `reg_stack_ptr`
  // so concrete stack pointers materialize via `StackBase + rel` instead of leaking synthetic VA bytes).
  const EvalState skip_state = state_;
  std::vector<uint8_t> diff_reg(ctx_.env.layout().total_bytes(), 0);
  {
    EvalState probe = skip_state;
    probe.merge(
        ctx_.graph, fall_state,
        [&](bool memory, uint64_t at, uint32_t sz) -> ValueId {
          if (!memory) {
            for (uint32_t b = 0; b < sz && at + b < diff_reg.size(); ++b) {
              diff_reg[static_cast<size_t>(at + b)] = 1;
            }
          }
          return 0;
        },
        [&](bool memory, uint64_t at, uint32_t max_len) -> uint32_t {
          return memory ? max_len : ctx_.env.layout().run_limit_for_reg(at, max_len);
        });
    for (uint32_t off = 0; off < diff_reg.size(); ++off) {
      if (probe.reg_cell(off) != skip_state.reg_cell(off) ||
          (skip_state.reg_cell(off).kind == EvalCell::Opaque && fall_state.reg_cell(off).kind != EvalCell::Opaque)) {
        diff_reg[off] = 1;
      }
    }
  }
  auto expand_stk_slots = [&](const std::map<uint32_t, uint32_t>& sm) {
    for (const auto& [soff, ssz] : sm) {
      bool any = false;
      for (uint32_t b = 0; b < ssz && soff + b < diff_reg.size(); ++b) {
        if (diff_reg[soff + b]) {
          any = true;
          break;
        }
      }
      if (any) {
        for (uint32_t b = 0; b < ssz && soff + b < diff_reg.size(); ++b) {
          diff_reg[soff + b] = 1;
        }
      }
    }
  };
  expand_stk_slots(meta_.reg_stack_ptr);
  expand_stk_slots(fall_meta.reg_stack_ptr);

  auto read_arm_reg = [&](const EvalState& st_arm, const WalkPathMeta& m_arm, uint32_t coff, uint32_t sz,
                          bool& out_has_stk) -> std::optional<ValueId> {
    out_has_stk = false;
    EvalCell cells[8];
    for (uint32_t b = 0; b < sz; ++b) {
      EvalCell c = st_arm.reg_cell(coff + b);
      if (c.kind == EvalCell::Unset) c = EvalCell{0, 0, 0, EvalCell::Known};
      else if (c.kind == EvalCell::Opaque) return std::nullopt;
      cells[b] = c;
    }
    auto v = EvalState::value_of(ctx_.graph, cells, sz);
    if (!v) return std::nullopt;
    for (uint32_t b = 0; b < sz; ++b) {
      if (m_arm.reg_stack_taint.contains(coff + b)) {
        out_has_stk = true;
        break;
      }
    }
    if (ctx_.env.opts().fresh_stack && sz == pb) {
      if (auto it = m_arm.reg_stack_ptr.find(coff); it != m_arm.reg_stack_ptr.end() && it->second == sz) {
        out_has_stk = true;
        if (auto c = ctx_.graph.constant_of(*v); c && ctx_.env.is_local_stack_va(*c)) {
          return materialize_local_stack_ptr(ctx_.graph, ctx_.stack_base_val, *c, ctx_.env.opts().stack_base, pbits);
        }
      }
    }
    return *v;
  };

  // Pre-compute differing instruction-local `uniques_` and validate that any stack-pointer unique
  // differing across arms can be merged atomically before committing register mutations.
  std::set<uint64_t> all_uoffs;
  for (const auto& [off, _] : uniques_)
    all_uoffs.insert(off);
  for (const auto& [off, _] : fall_uniques)
    all_uoffs.insert(off);
  std::set<uint64_t> diff_uoffs;
  for (uint64_t off : all_uoffs) {
    const EvalCell sc = uniques_.contains(off) ? uniques_.at(off) : EvalCell{};
    const EvalCell fc = fall_uniques.contains(off) ? fall_uniques.at(off) : EvalCell{};
    if (sc != fc) diff_uoffs.insert(off);
  }
  auto merge_unique_ptr_prov = [&](const std::map<uint64_t, std::pair<uint32_t, bool>>& prov) {
    for (const auto& [uoff, p] : prov) {
      bool any = false;
      for (uint32_t b = 0; b < p.first; ++b) {
        if (diff_uoffs.contains(uoff + b)) {
          any = true;
          break;
        }
      }
      if (any) {
        for (uint32_t b = 0; b < p.first; ++b)
          diff_uoffs.insert(uoff + b);
      }
    }
  };
  merge_unique_ptr_prov(unique_stack_ptr);
  merge_unique_ptr_prov(u_stk);

  if (ctx_.env.opts().fresh_stack) {
    for (uint64_t off : diff_uoffs) {
      const bool s_is_stk = unique_stack_ptr.contains(off) && unique_stack_ptr.at(off).first == pb;
      const bool f_is_stk = u_stk.contains(off) && u_stk.at(off).first == pb;
      if (!s_is_stk && !f_is_stk) continue;
      bool any_skip_set = false;
      bool all_present = true;
      for (uint32_t b = 0; b < pb; ++b) {
        const EvalCell sc = uniques_.contains(off + b) ? uniques_.at(off + b) : EvalCell{};
        const EvalCell fc = fall_uniques.contains(off + b) ? fall_uniques.at(off + b) : EvalCell{};
        if (sc.kind != EvalCell::Unset) any_skip_set = true;
        if (sc.kind == EvalCell::Unset || sc.kind == EvalCell::Opaque || fc.kind == EvalCell::Unset ||
            fc.kind == EvalCell::Opaque) {
          all_present = false;
        }
      }
      if (!all_present && any_skip_set) {
        // Mixed Unset/Opaque stack-pointer unique: fall back cleanly to `MidBlockFork`.
        return false;
      }
    }
  }

  for (uint32_t off = 0; off < diff_reg.size();) {
    if (!diff_reg[off]) {
      ++off;
      continue;
    }
    const uint32_t lim = std::min<uint32_t>(8u, ctx_.env.layout().run_limit_for_reg(off, 8u));
    uint32_t sz = 1;
    while (sz < lim && off + sz < diff_reg.size() && diff_reg[off + sz]) {
      ++sz;
    }
    bool skip_stk = false;
    bool fall_stk = false;
    auto sv = read_arm_reg(skip_state, meta_, off, sz, skip_stk);
    auto fv = read_arm_reg(fall_state, fall_meta, off, sz, fall_stk);
    erase_u32_range(meta_.reg_stack_ptr, off, sz);
    erase_iat_u32(meta_.reg_iat_slot, off, sz, pb);
    if (!sv || !fv) {
      for (uint32_t b = 0; b < sz; ++b) {
        state_.set_reg_cell(off + b, EvalCell{0, 0, 0, EvalCell::Opaque});
      }
      if (ctx_.env.opts().fresh_stack && (skip_stk || fall_stk)) {
        for (uint32_t k = 0; k < sz; ++k)
          meta_.reg_stack_taint.insert(off + k);
      }
    } else {
      const ValueId sel = ctx_.graph.select(cond_id, *sv, *fv);
      state_.write_reg(ctx_.graph, off, sz, sel);
      if (ctx_.env.opts().fresh_stack && (skip_stk || fall_stk)) {
        mark_stack_derived(sel);
        for (uint32_t k = 0; k < sz; ++k)
          meta_.reg_stack_taint.insert(off + k);
      }
    }
    off += sz;
  }

  for (auto it = diff_uoffs.begin(); it != diff_uoffs.end();) {
    const uint64_t off = *it;
    const EvalCell sc0 = uniques_.contains(off) ? uniques_.at(off) : EvalCell{};
    const EvalCell fc0 = fall_uniques.contains(off) ? fall_uniques.at(off) : EvalCell{};
    // Check if `off` begins a `pb`-byte stack-pointer unique on either arm.
    const bool s_is_stk = unique_stack_ptr.contains(off) && unique_stack_ptr.at(off).first == pb;
    const bool f_is_stk = u_stk.contains(off) && u_stk.at(off).first == pb;
    if (ctx_.env.opts().fresh_stack && (s_is_stk || f_is_stk)) {
      bool all_present = true;
      EvalCell scells[8], fcells[8];
      for (uint32_t b = 0; b < pb; ++b) {
        const EvalCell sc = uniques_.contains(off + b) ? uniques_.at(off + b) : EvalCell{};
        const EvalCell fc = fall_uniques.contains(off + b) ? fall_uniques.at(off + b) : EvalCell{};
        if (sc.kind == EvalCell::Unset || sc.kind == EvalCell::Opaque || fc.kind == EvalCell::Unset ||
            fc.kind == EvalCell::Opaque) {
          all_present = false;
          break;
        }
        scells[b] = sc;
        fcells[b] = fc;
      }
      if (all_present) {
        auto sv = EvalState::value_of(ctx_.graph, scells, pb);
        auto fv = EvalState::value_of(ctx_.graph, fcells, pb);
        if (sv && fv) {
          ValueId sv_m = *sv;
          ValueId fv_m = *fv;
          if (s_is_stk) {
            if (auto c = ctx_.graph.constant_of(sv_m); c && ctx_.env.is_local_stack_va(*c)) {
              sv_m =
                  materialize_local_stack_ptr(ctx_.graph, ctx_.stack_base_val, *c, ctx_.env.opts().stack_base, pbits);
            }
          }
          if (f_is_stk) {
            if (auto c = ctx_.graph.constant_of(fv_m); c && ctx_.env.is_local_stack_va(*c)) {
              fv_m =
                  materialize_local_stack_ptr(ctx_.graph, ctx_.stack_base_val, *c, ctx_.env.opts().stack_base, pbits);
            }
          }
          const ValueId sel = ctx_.graph.select(cond_id, sv_m, fv_m);
          mark_stack_derived(sel);
          for (uint32_t b = 0; b < pb; ++b) {
            uniques_[off + b] = EvalCell{sel, static_cast<uint8_t>(b), 0, EvalCell::Part};
          }
          erase_u64_pair_range(unique_stack_ptr, off, pb);
          erase_u64_pair_range(unique_iat_slot, off, pb);
          while (it != diff_uoffs.end() && *it < off + pb)
            ++it;
          continue;
        }
      }
    }
    if (sc0.kind == EvalCell::Opaque || fc0.kind == EvalCell::Opaque) {
      uniques_[off] = EvalCell{0, 0, 0, EvalCell::Opaque};
      erase_u64_pair_range(unique_stack_ptr, off, 1);
      erase_u64_pair_range(unique_iat_slot, off, 1);
    } else if (sc0.kind == EvalCell::Unset) {
      uniques_[off] = fc0;
      if (auto sit = u_stk.find(off); sit != u_stk.end()) unique_stack_ptr[off] = sit->second;
      if (auto iit = u_iat.find(off); iit != u_iat.end()) unique_iat_slot[off] = iit->second;
    } else {
      auto sv = EvalState::value_of(ctx_.graph, &sc0, 1);
      auto fv = EvalState::value_of(ctx_.graph, &fc0, 1);
      if (sv && fv) {
        const ValueId sel = ctx_.graph.select(cond_id, *sv, *fv);
        uniques_[off] = EvalCell{sel, 0, 0, EvalCell::Part};
      }
      erase_u64_pair_range(unique_stack_ptr, off, 1);
      erase_u64_pair_range(unique_iat_slot, off, 1);
    }
    ++it;
  }
  return true;
}

bool BlockEvaluator::try_fork_setcc(const CachedInsn& cinsn, size_t insn_idx, BlockEvalStop& out_stop) {
  const auto& fp = ctx_.env.opts().fork_policy;
  if (!fp.fork_on_setcc || !cinsn.is_setcc || cinsn.pcode.ops.empty()) return false;
  if (!fp.setcc_ranges.empty() && !in_va_ranges(cinsn.dis.va, fp.setcc_ranges)) return false;
  const PCodeOp& last_op = cinsn.pcode.ops.back();
  if (!last_op.output.has_value() || last_op.output->space != VarnodeSpace::Register || last_op.output->size != 1) {
    return false;
  }
  const uint32_t coff = ctx_.env.layout().resolve_sleigh_off(last_op.output->offset, 1);
  const EvalVal dst = read_reg(coff, 1);
  if (resolve_const(dst.id).has_value()) return false;

  const ValueId exp_dst = ctx_.expand_for_facts ? ctx_.expand_for_facts(dst.id) : dst.id;
  out_stop.kind = BlockEvalStop::Kind::MidBlockFork;
  out_stop.insn_va = cinsn.dis.va;
  out_stop.insn_next_va = cinsn.dis.va + cinsn.dis.length;
  out_stop.branch_cond = dst.id;

  auto populate_arm = [&](BlockEvalStop::ForkArm& arm, uint8_t bit_val, uint8_t btag) {
    arm.insn_idx = insn_idx + 1;
    arm.op_idx = 0;
    arm.state = state_;
    arm.meta = meta_;
    arm.meta.branch_tag = btag;
    const uint32_t pb = ctx_.env.ptr_bytes();
    auto set_reg8 = [&](uint32_t off, uint8_t v) {
      erase_u32_range(arm.meta.reg_stack_ptr, off, 1);
      erase_iat_u32(arm.meta.reg_iat_slot, off, 1, pb);
      arm.meta.reg_stack_taint.erase(off);
      arm.state.write_reg(ctx_.graph, off, 1, ctx_.graph.constant(v, 8));
    };
    set_reg8(coff, bit_val);
    for (const auto& fl : x86_setcc_implied_flags(cinsn.dis.mnemonic, bit_val != 0)) {
      if (auto fit = ctx_.env.layout().find_reg(fl.name); fit && fit->second == 1) {
        set_reg8(fit->first, fl.value);
      }
    }
    arm.extra_constraints = ctx_.facts.constraints_that(exp_dst, bit_val, /*differs=*/false);
    for (const auto& [k, v] : ctx_.facts.decided_by(exp_dst, bit_val)) {
      arm.extra_known[k] = v;
    }
  };

  populate_arm(out_stop.true_arm, 1, 1);
  populate_arm(out_stop.false_arm, 0, 2);
  return true;
}

BlockEvaluator::EvalVal BlockEvaluator::read_vn(const PCodeVarnode& vn) {
  switch (vn.space) {
    case VarnodeSpace::Const: {
      const unsigned bits = vn.size * 8u;
      if (bits <= 64) {
        return EvalVal{ctx_.graph.constant(vn.offset, bits)};
      }
      return EvalVal{ctx_.graph.wide_constant({0, vn.offset}, bits)};
    }
    case VarnodeSpace::Unique:
      return read_unique(vn.offset, vn.size);
    case VarnodeSpace::Register: {
      const uint32_t coff = ctx_.env.layout().resolve_sleigh_off(vn.offset, vn.size);
      return read_reg(coff, vn.size);
    }
    case VarnodeSpace::Ram: {
      const EvalVal addr{ctx_.graph.constant(vn.offset, ctx_.env.ptr_bits()), ctx_.env.is_local_stack_va(vn.offset),
                         std::nullopt};
      return mem_load(addr, vn.size, cur_insn_va_ ? cur_insn_va_ : ctx_.node_addr);
    }
    default:
      return EvalVal{ctx_.graph.constant(0, vn.size * 8u)};
  }
}

void BlockEvaluator::write_vn(const PCodeVarnode& vn, const EvalVal& v) {
  switch (vn.space) {
    case VarnodeSpace::Unique:
      write_unique(vn.offset, vn.size, coerce_val(v, vn.size * 8u));
      break;
    case VarnodeSpace::Register: {
      const uint32_t coff = ctx_.env.layout().resolve_sleigh_off(vn.offset, vn.size);
      write_reg(coff, vn.size, v);
      break;
    }
    case VarnodeSpace::Ram: {
      const EvalVal addr{ctx_.graph.constant(vn.offset, ctx_.env.ptr_bits()), ctx_.env.is_local_stack_va(vn.offset),
                         std::nullopt};
      mem_store(addr, coerce_val(v, vn.size * 8u), vn.size, cur_insn_va_ ? cur_insn_va_ : ctx_.node_addr);
      break;
    }
    default:
      break;
  }
}

BlockEvalStop BlockEvaluator::evaluate(const CachedBlock& blk, size_t start_insn_idx, size_t start_op_idx) {
  BlockEvalStop stop;
  if (!blk.valid || blk.insns.empty()) {
    stop.kind = BlockEvalStop::Kind::Unexplored;
    stop.unexplored_va = blk.start_va;
    stop.unexplored_reason = "invalid_block";
    return stop;
  }

  const uint32_t pb = ctx_.env.ptr_bytes();
  const unsigned pbits = ctx_.env.ptr_bits();

  // Per-instruction unique provenance maps (seeded from mid-block continuation when `start_op_idx > 0`).
  std::map<uint64_t, std::pair<uint32_t, bool>> unique_stack_ptr = init_unique_stack_ptr_;
  std::map<uint64_t, std::pair<uint32_t, VA>> unique_iat_slot = init_unique_iat_slot_;
  std::optional<VA> forced_store_va = init_forced_store_va_;

  auto build_two_val_addr_eq_cond = [&](const EvalVal& addr, VA va1) -> ValueId {
    // Build branch condition `addr == rhs_va1`, using `StackBase + rel` when `va1` is local stack
    // so runtime comparisons match `ptrtoint(%karyo_cstack) + rel`.
    const bool va1_is_local_stk = ctx_.env.opts().fresh_stack && ctx_.stack_base_val != 0 &&
                                  ctx_.env.is_local_stack_va(va1) && is_stack_derived(addr);
    const ValueId rhs_va1 = va1_is_local_stk ? materialize_local_stack_ptr(ctx_.graph, ctx_.stack_base_val, va1,
                                                                           ctx_.env.opts().stack_base, pbits)
                                             : ctx_.graph.constant(va1, pbits);
    if (ctx_.graph.node(addr.id).kind == ValueGraph::Kind::Op &&
        ctx_.graph.node(addr.id).opcode == ValueGraph::kSelect) {
      return ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), addr.id, rhs_va1, 8);
    }
    const ValueId diff = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), addr.id, rhs_va1, pbits);
    return ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), diff, ctx_.graph.constant(0, pbits), 8);
  };

  auto expand_addr_for_two_val = [&](ValueId addr_id, const ValueFacts::Constraints*& out_path_ptr) -> ValueId {
    ValueId exp_addr = ctx_.expand_for_facts ? ctx_.expand_for_facts(addr_id) : addr_id;
    out_path_ptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
    if (ctx_.stack_base_val != 0) {
      std::map<ValueId, uint64_t> known_sb = ctx_.entry_known;
      known_sb[ctx_.stack_base_val] = ctx_.env.opts().stack_base;
      std::unordered_map<ValueId, ValueId> sb_memo;
      exp_addr = ctx_.facts.with_known(exp_addr, known_sb, sb_memo, out_path_ptr);
    }
    return exp_addr;
  };

  auto read_vn_with_uprov = [&](const PCodeVarnode& vn) -> EvalVal {
    EvalVal v = read_vn(vn);
    if (vn.space == VarnodeSpace::Unique && vn.size == pb) {
      if (auto it = unique_stack_ptr.find(vn.offset); it != unique_stack_ptr.end() && it->second.first == vn.size) {
        v.is_stack_ptr = it->second.second;
      }
      if (auto it = unique_iat_slot.find(vn.offset); it != unique_iat_slot.end() && it->second.first == vn.size) {
        v.iat_slot_va = it->second.second;
      }
    }
    return v;
  };

  auto write_vn_with_uprov = [&](const PCodeVarnode& vn, const EvalVal& v) {
    write_vn(vn, v);
    if (vn.space == VarnodeSpace::Unique) {
      erase_u64_pair_range(unique_stack_ptr, vn.offset, vn.size);
      erase_u64_pair_range(unique_iat_slot, vn.offset, vn.size);
      if (vn.size == pb) {
        if (v.is_stack_ptr) unique_stack_ptr[vn.offset] = {vn.size, true};
        if (v.iat_slot_va) unique_iat_slot[vn.offset] = {vn.size, *v.iat_slot_va};
      }
    }
  };

  for (size_t insn_idx = start_insn_idx; insn_idx < blk.insns.size(); ++insn_idx) {
    const size_t first_op = (insn_idx == start_insn_idx) ? start_op_idx : 0;
    if (first_op == 0) {
      uniques_.clear();
      unique_stack_ptr.clear();
      unique_iat_slot.clear();
      atomic_active_ = false;
      atomic_old_val_ = 0;
      atomic_new_val_ = 0;
    }

    const CachedInsn& cinsn = blk.insns[insn_idx];
    const VA insn_va = cinsn.dis.va;
    cur_insn_va_ = insn_va;
    const VA insn_next_va = cinsn.dis.va + cinsn.dis.length;
    const bool has_more_insns = (insn_idx + 1 < blk.insns.size());

    if (cinsn.special != SpecialInsnKind::None) {
      if (step_special_insn(cinsn, stop)) return stop;
      continue;
    }

    const auto& ops = cinsn.pcode.ops;
    uint32_t intra_back_edges = 0;
    const bool started_mid_insn = (first_op > 0);

    for (size_t op_idx = first_op; op_idx < ops.size(); ++op_idx) {
      const PCodeOp& op = ops[op_idx];
      const auto opc = static_cast<ghidra::OpCode>(op.opcode);

      switch (opc) {
        case ghidra::CPUI_COPY: {
          write_vn_with_uprov(*op.output, read_vn_with_uprov(op.inputs[0]));
          break;
        }

        case ghidra::CPUI_LOAD: {
          const LockedAtomicPlan& plan = cinsn.atomic_plan;
          if (atomic_active_ && plan.kind == LockedAtomicKind::Rmw) {
            if (plan.has_post_store_load(op_idx) && atomic_new_val_ != 0) {
              write_vn_with_uprov(*op.output, EvalVal{atomic_new_val_});
              break;
            }
            if (plan.has_pre_store_load(op_idx) && atomic_old_val_ != 0) {
              write_vn_with_uprov(*op.output, EvalVal{atomic_old_val_});
              break;
            }
          }

          const EvalVal addr = coerce_val(read_vn_with_uprov(op.inputs[1]), pbits);
          if (plan.kind != LockedAtomicKind::None && op_idx == plan.first_load_idx) {
            const auto addr_c = resolve_mem_va(addr.id);
            const bool local_stack_slot = addr_c && ctx_.env.is_local_stack_va(*addr_c) &&
                                          plan.width_bytes <= ctx_.env.stack_arena_end() - *addr_c;
            const bool is_private_local_stack =
                local_stack_slot &&
                (!meta_.stack_addr_escaped || !ctx_.env.opts().memory.symbolic_store_invalidates_stack);
            const int arena_idx = addr_c ? ctx_.env.find_arena_index(*addr_c, plan.width_bytes) : -1;
            const bool is_private_user_arena = arena_idx >= 0 && arena_idx != ctx_.env.stack_alloca_idx() &&
                                               ctx_.env.arenas()[static_cast<size_t>(arena_idx)].thread_private;
            if (!is_private_local_stack && !is_private_user_arena) {
              const uint32_t abytes = plan.width_bytes;
              const unsigned abits = abytes * 8u;
              const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
              auto invalidate_atomic_mem = [&]() {
                if (addr_c) {
                  invalidate_concrete_store_shadow(*addr_c, abytes, /*mark_opaque=*/true);
                } else {
                  invalidate_symbolic_store_mem(addr, abytes);
                }
              };
              const ValueId old_v = alloc_unknown(
                  abits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, 0, 0, abytes, 0});
              if (plan.kind == LockedAtomicKind::Rmw) {
                const EvalVal rhs_v = coerce_val(read_vn_with_uprov(plan.rmw_rhs), abits);
                const ValueId rhs_mat = materialize_for_symbolic(rhs_v);
                check_stack_ptr_escape(addr, rhs_v, abytes);
                invalidate_atomic_mem();
                EvalEffect eff;
                eff.kind = EvalEffect::Kind::AtomicRmw;
                eff.insn_va = insn_va;
                eff.addr = addr_c ? ctx_.graph.constant(*addr_c, pbits) : materialize_for_symbolic(addr);
                eff.rhs = rhs_mat;
                eff.size = abytes;
                eff.rmw_op = plan.rmw_op;
                eff.result = old_v;
                eff.val_is_stack_ptr = rhs_v.is_stack_ptr;
                eff.addr_is_stack_ptr = addr.is_stack_ptr || (addr_c && ctx_.env.is_local_stack_va(*addr_c));
                effects_.push_back(std::move(eff));

                atomic_old_val_ = old_v;
                switch (plan.rmw_op) {
                  case llvm::AtomicRMWInst::Xchg:
                    atomic_new_val_ = rhs_mat;
                    break;
                  case llvm::AtomicRMWInst::Add:
                    atomic_new_val_ = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), old_v, rhs_mat, abits);
                    break;
                  case llvm::AtomicRMWInst::Sub:
                    atomic_new_val_ = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), old_v, rhs_mat, abits);
                    break;
                  case llvm::AtomicRMWInst::And:
                    atomic_new_val_ = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), old_v, rhs_mat, abits);
                    break;
                  case llvm::AtomicRMWInst::Or:
                    atomic_new_val_ = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_OR), old_v, rhs_mat, abits);
                    break;
                  case llvm::AtomicRMWInst::Xor:
                    atomic_new_val_ = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_XOR), old_v, rhs_mat, abits);
                    break;
                  default:
                    atomic_new_val_ = rhs_mat;
                    break;
                }
                atomic_active_ = true;
                write_vn_with_uprov(*op.output, EvalVal{old_v});
                break;
              }
              const EvalVal exp_v = coerce_val(read_vn_with_uprov(plan.cmp_expected), abits);
              const EvalVal des_v = coerce_val(read_vn_with_uprov(plan.cmp_desired), abits);
              check_stack_ptr_escape(addr, des_v, abytes);
              invalidate_atomic_mem();
              EvalEffect eff;
              eff.kind = EvalEffect::Kind::AtomicCmpXchg;
              eff.insn_va = insn_va;
              eff.addr = addr_c ? ctx_.graph.constant(*addr_c, pbits) : materialize_for_symbolic(addr);
              eff.expected = materialize_for_symbolic(exp_v);
              eff.desired = materialize_for_symbolic(des_v);
              eff.size = abytes;
              eff.result = old_v;
              eff.val_is_stack_ptr = des_v.is_stack_ptr;
              eff.addr_is_stack_ptr = addr.is_stack_ptr || (addr_c && ctx_.env.is_local_stack_va(*addr_c));
              effects_.push_back(std::move(eff));
              atomic_old_val_ = old_v;
              atomic_active_ = true;
              write_vn_with_uprov(*op.output, EvalVal{old_v});
              break;
            }
          }

          // Check 2-valued concrete load when explicitly enabled by `fork_policy.fork_two_val_loads`.
          if (!resolve_mem_va(addr.id).has_value() && ctx_.env.opts().fork_policy.fork_two_val_loads) {
            const ValueFacts::Constraints* path_ptr = nullptr;
            const ValueId exp_addr = expand_addr_for_two_val(addr.id, path_ptr);
            if (auto vals = ctx_.facts.values(exp_addr, 2, path_ptr); vals && vals->size() == 2) {
              const VA va0 = (*vals)[0];
              const VA va1 = (*vals)[1];
              auto v0 = try_read_concrete_or_state_mem(va0, op.output->size);
              auto v1 = try_read_concrete_or_state_mem(va1, op.output->size);
              if (v0 && v1) {
                if (v0->id == v1->id && v0->is_stack_ptr == v1->is_stack_ptr && v0->iat_slot_va == v1->iat_slot_va) {
                  write_vn_with_uprov(*op.output, *v0);
                  break;
                }
                const ValueId eq_cond = build_two_val_addr_eq_cond(addr, va1);

                stop.kind = BlockEvalStop::Kind::MidBlockFork;
                stop.insn_va = insn_va;
                stop.insn_next_va = insn_next_va;
                stop.branch_cond = eq_cond;

                auto fill_load_arm = [&](BlockEvalStop::ForkArm& arm, VA chosen_va, const EvalVal& chosen_v,
                                         uint8_t btag) {
                  const bool mid_insn = (op_idx + 1 < ops.size());
                  arm.insn_idx = mid_insn ? insn_idx : (insn_idx + 1);
                  arm.op_idx = mid_insn ? (op_idx + 1) : 0;
                  arm.state = state_;
                  arm.meta = meta_;
                  arm.meta.branch_tag = btag;
                  if (mid_insn) {
                    arm.uniques = uniques_;
                    arm.unique_stack_ptr = unique_stack_ptr;
                    arm.unique_iat_slot = unique_iat_slot;
                    arm.atomic_active = atomic_active_;
                    arm.atomic_old_val = atomic_old_val_;
                    arm.atomic_new_val = atomic_new_val_;
                  }
                  std::vector<EvalEffect> no_eff;
                  BlockEvaluator arm_ev(ctx_, arm.state, arm.meta, arm.uniques, no_eff);
                  arm_ev.write_vn(*op.output, chosen_v);
                  if (mid_insn && op.output->space == VarnodeSpace::Unique) {
                    erase_u64_pair_range(arm.unique_stack_ptr, op.output->offset, op.output->size);
                    erase_u64_pair_range(arm.unique_iat_slot, op.output->offset, op.output->size);
                    if (op.output->size == pb) {
                      if (chosen_v.is_stack_ptr) arm.unique_stack_ptr[op.output->offset] = {op.output->size, true};
                      if (chosen_v.iat_slot_va) {
                        arm.unique_iat_slot[op.output->offset] = {op.output->size, *chosen_v.iat_slot_va};
                      }
                    }
                  }
                  arm.extra_constraints = ctx_.facts.constraints_that(exp_addr, chosen_va, /*differs=*/false);
                  for (const auto& [k, v] : ctx_.facts.decided_by(exp_addr, chosen_va)) {
                    if (k != ctx_.stack_base_val) arm.extra_known[k] = v;
                  }
                };
                fill_load_arm(stop.true_arm, va1, *v1, 1);
                fill_load_arm(stop.false_arm, va0, *v0, 2);
                return stop;
              }
            }
          }

          write_vn_with_uprov(*op.output, mem_load(addr, op.output->size, insn_va));
          break;
        }

        case ghidra::CPUI_STORE: {
          if (atomic_active_ && op_idx == cinsn.atomic_plan.store_idx) {
            break;
          }
          const EvalVal val = read_vn_with_uprov(op.inputs[2]);
          const uint32_t store_sz = op.inputs[2].size;
          if (forced_store_va && insn_idx == start_insn_idx && op_idx == start_op_idx) {
            const VA chosen_va = *forced_store_va;
            forced_store_va.reset();
            const bool chosen_is_local_stk = ctx_.env.opts().fresh_stack && ctx_.env.is_local_stack_va(chosen_va);
            const EvalVal forced_addr{ctx_.graph.constant(chosen_va, pbits), chosen_is_local_stk, std::nullopt};
            mem_store(forced_addr, val, store_sz, insn_va);
            break;
          }
          const EvalVal addr = coerce_val(read_vn_with_uprov(op.inputs[1]), pbits);
          if (!resolve_mem_va(addr.id).has_value() && ctx_.env.opts().indirect.finite_domain &&
              ctx_.env.opts().indirect.max_rounds > 0) {
            const ValueFacts::Constraints* path_ptr = nullptr;
            const ValueId exp_addr = expand_addr_for_two_val(addr.id, path_ptr);
            if (auto vals = ctx_.facts.values(exp_addr, 2, path_ptr); vals && vals->size() == 2) {
              const VA va0 = (*vals)[0];
              const VA va1 = (*vals)[1];
              const int a0 = ctx_.env.find_arena_index(va0, store_sz);
              const int a1 = ctx_.env.find_arena_index(va1, store_sz);
              const bool addr_is_select = ctx_.graph.node(addr.id).kind == ValueGraph::Kind::Op &&
                                          ctx_.graph.node(addr.id).opcode == ValueGraph::kSelect;
              if (a0 >= 0 && a1 >= 0 && (a0 == a1 || !is_stack_derived(addr) || addr_is_select)) {
                const ValueId eq_cond = build_two_val_addr_eq_cond(addr, va1);
                stop.kind = BlockEvalStop::Kind::MidBlockFork;
                stop.insn_va = insn_va;
                stop.insn_next_va = insn_next_va;
                stop.branch_cond = eq_cond;

                auto fill_store_arm = [&](BlockEvalStop::ForkArm& arm, VA chosen_va, uint8_t btag) {
                  arm.insn_idx = insn_idx;
                  arm.op_idx = op_idx;
                  arm.forced_store_va = chosen_va;
                  arm.state = state_;
                  arm.meta = meta_;
                  arm.meta.branch_tag = btag;
                  if (op_idx > 0) {
                    arm.uniques = uniques_;
                    arm.unique_stack_ptr = unique_stack_ptr;
                    arm.unique_iat_slot = unique_iat_slot;
                    arm.atomic_active = atomic_active_;
                    arm.atomic_old_val = atomic_old_val_;
                    arm.atomic_new_val = atomic_new_val_;
                  }
                  arm.extra_constraints = ctx_.facts.constraints_that(exp_addr, chosen_va, /*differs=*/false);
                  for (const auto& [k, v] : ctx_.facts.decided_by(exp_addr, chosen_va)) {
                    if (k != ctx_.stack_base_val) arm.extra_known[k] = v;
                  }
                };
                fill_store_arm(stop.true_arm, va1, 1);
                fill_store_arm(stop.false_arm, va0, 2);
                return stop;
              }
            }
          }
          mem_store(addr, val, store_sz, insn_va);
          break;
        }

        case ghidra::CPUI_INT_DIV:
        case ghidra::CPUI_INT_SDIV:
        case ghidra::CPUI_INT_REM:
        case ghidra::CPUI_INT_SREM: {
          const unsigned out_bits = op.output->size * 8u;
          const EvalVal a = coerce_val(read_vn_with_uprov(op.inputs[0]), out_bits);
          const EvalVal b = coerce_val((op.inputs[1] == op.inputs[0]) ? a : read_vn_with_uprov(op.inputs[1]), out_bits);
          const auto ca = resolve_const(a.id);
          const auto cb = resolve_const(b.id);
          const bool is_signed = (opc == ghidra::CPUI_INT_SDIV || opc == ghidra::CPUI_INT_SREM);
          if (ca && cb && out_bits <= 64) {
            if (auto folded = eval_pure_pcode_op(op.opcode, *ca, out_bits, *cb, out_bits, out_bits)) {
              write_vn_with_uprov(*op.output, EvalVal{ctx_.graph.constant(*folded, out_bits)});
              break;
            }
            stop.kind = BlockEvalStop::Kind::Trap;
            stop.insn_va = insn_va;
            return stop;
          }
          // Trap immediately on constant zero divisor (for both <=64-bit and >64-bit widths, even with symbolic `a`).
          if (cb && out_bits <= 64 && mask_bits(*cb, out_bits) == 0) {
            stop.kind = BlockEvalStop::Kind::Trap;
            stop.insn_va = insn_va;
            return stop;
          }
          if (out_bits > 64) {
            auto wb = ctx_.graph.wide_constant_of(b.id);
            if (wb && wb->hi == 0 && wb->lo == 0) {
              stop.kind = BlockEvalStop::Kind::Trap;
              stop.insn_va = insn_va;
              return stop;
            }
            if (out_bits <= 128 && wb) {
              if (auto wa = ctx_.graph.wide_constant_of(a.id)) {
                const uint64_t aw[2] = {wa->lo, wa->hi};
                const uint64_t bw[2] = {wb->lo, wb->hi};
                if (auto folded = eval_pure_pcode_op_apint(op.opcode, llvm::APInt(out_bits, aw),
                                                           llvm::APInt(out_bits, bw), out_bits)) {
                  const uint64_t rlo = folded->extractBitsAsZExtValue(64, 0);
                  const uint64_t rhi = folded->extractBitsAsZExtValue(out_bits - 64, 64);
                  write_vn_with_uprov(*op.output, EvalVal{ctx_.graph.wide_constant({rhi, rlo}, out_bits)});
                  break;
                }
                stop.kind = BlockEvalStop::Kind::Trap;
                stop.insn_va = insn_va;
                return stop;
              }
            }
          }
          // Non-trapping constant divisor (`b != 0` unsigned, or `b != 0 && b != -1` signed) stays pure.
          bool provably_safe = false;
          if (cb && out_bits <= 64) {
            const uint64_t all_ones = mask_bits(~uint64_t{0}, out_bits);
            const uint64_t b_m = mask_bits(*cb, out_bits);
            provably_safe = is_signed ? (b_m != 0 && b_m != all_ones) : (b_m != 0);
          }
          if (provably_safe) {
            const ValueId res =
                ctx_.graph.op(op.opcode, materialize_for_symbolic(a), ctx_.graph.constant(*cb, out_bits), out_bits);
            write_vn_with_uprov(*op.output, EvalVal{res});
            break;
          }
          // Potentially trapping symbolic division/remainder: emit non-hoistable ordered `EvalEffect::DivRem`.
          const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
          const ValueId res = alloc_unknown(out_bits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id,
                                                                    eff_idx, 0, 0, op.output->size, 0});
          EvalEffect eff;
          eff.kind = EvalEffect::Kind::DivRem;
          eff.insn_va = insn_va;
          eff.opcode = op.opcode;
          eff.value = materialize_for_symbolic(a);
          eff.rhs = materialize_for_symbolic(b);
          eff.size = op.output->size;
          eff.result = res;
          effects_.push_back(std::move(eff));
          write_vn_with_uprov(*op.output, EvalVal{res});
          break;
        }

        case ghidra::CPUI_BRANCH: {
          if (op.inputs[0].space == VarnodeSpace::Const) {
            const int64_t tidx = static_cast<int64_t>(op_idx) + sext_pcode_rel(op.inputs[0]);
            if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
              if (static_cast<size_t>(tidx) <= op_idx) {
                if (started_mid_insn || ++intra_back_edges > 65536u) {
                  stop.kind = BlockEvalStop::Kind::Unexplored;
                  stop.insn_va = insn_va;
                  stop.unexplored_va = insn_va;
                  stop.unexplored_reason = "symbolic_intra_loop";
                  return stop;
                }
              }
              op_idx = static_cast<size_t>(tidx) - 1;
              break;
            }
            if (tidx >= static_cast<int64_t>(ops.size())) {
              op_idx = ops.size();
              break;
            }
          }
          const VA target = op.inputs[0].offset;
          if (target == insn_next_va && (has_more_insns || op_idx + 1 < ops.size())) {
            op_idx = ops.size();
            break;
          }
          stop.kind = BlockEvalStop::Kind::Transfer;
          stop.insn_va = insn_va;
          stop.insn_next_va = insn_next_va;
          stop.xfer_kind = WalkIndirectXferKind::Jmp;
          stop.target_val = ctx_.graph.constant(target, pbits);
          return stop;
        }

        case ghidra::CPUI_CBRANCH: {
          const EvalVal cond_v = read_vn_with_uprov(op.inputs[1]);
          if (auto cc = resolve_const(cond_v.id)) {
            if (*cc == 0) break;
            if (op.inputs[0].space == VarnodeSpace::Const) {
              const int64_t tidx = static_cast<int64_t>(op_idx) + sext_pcode_rel(op.inputs[0]);
              if (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) {
                if (static_cast<size_t>(tidx) <= op_idx) {
                  if (started_mid_insn || ++intra_back_edges > 65536u) {
                    stop.kind = BlockEvalStop::Kind::Unexplored;
                    stop.insn_va = insn_va;
                    stop.unexplored_va = insn_va;
                    stop.unexplored_reason = "symbolic_intra_loop";
                    return stop;
                  }
                }
                op_idx = static_cast<size_t>(tidx) - 1;
                break;
              }
              op_idx = ops.size();
              break;
            }
            const VA target = op.inputs[0].offset;
            if (target == insn_next_va && (has_more_insns || op_idx + 1 < ops.size())) {
              op_idx = ops.size();
              break;
            }
            stop.kind = BlockEvalStop::Kind::Transfer;
            stop.insn_va = insn_va;
            stop.insn_next_va = insn_next_va;
            stop.xfer_kind = WalkIndirectXferKind::Jmp;
            stop.target_val = ctx_.graph.constant(target, pbits);
            return stop;
          }

          // Recognize `normalize_x86_div_overflow` guard: `CBRANCH(+2, ok); INT_DIV(_, 0, 0)`.
          if (op.inputs[0].space == VarnodeSpace::Const && sext_pcode_rel(op.inputs[0]) == 2 &&
              op_idx + 1 < ops.size() && ops[op_idx + 1].opcode == static_cast<uint32_t>(ghidra::CPUI_INT_DIV) &&
              ops[op_idx + 1].inputs.size() >= 2 && is_const_zero_vn(ops[op_idx + 1].inputs[0]) &&
              is_const_zero_vn(ops[op_idx + 1].inputs[1])) {
            EvalEffect eff;
            eff.kind = EvalEffect::Kind::TrapUnless;
            eff.insn_va = insn_va;
            eff.value = cond_v.id;
            effects_.push_back(std::move(eff));
            op_idx += 1;  // skip synthetic `INT_DIV(0, 0)`
            break;
          }

          if (ctx_.cf_deps) ctx_.cf_deps->had_symbolic_branch = true;

          // Intra-instruction relative `Const` CBRANCH.
          if (op.inputs[0].space == VarnodeSpace::Const) {
            const int64_t tidx = static_cast<int64_t>(op_idx) + sext_pcode_rel(op.inputs[0]);
            if (tidx >= 0 && static_cast<size_t>(tidx) <= op_idx) {
              // Symbolic backward intra-instruction loop (`REP MOVS`/`STOS`/`SCAS` with symbolic RCX).
              stop.kind = BlockEvalStop::Kind::MidBlockFork;
              stop.insn_va = insn_va;
              stop.insn_next_va = insn_next_va;
              stop.branch_cond = cond_v.id;
              stop.true_arm.is_unexplored = true;
              stop.true_arm.unexplored_va = insn_va;
              stop.true_arm.unexplored_reason = "symbolic_intra_loop";
              stop.false_arm.insn_idx = (op_idx + 1 < ops.size()) ? insn_idx : (insn_idx + 1);
              stop.false_arm.op_idx = (op_idx + 1 < ops.size()) ? (op_idx + 1) : 0;
              stop.false_arm.state = state_;
              stop.false_arm.meta = meta_;
              if (op_idx + 1 < ops.size()) {
                stop.false_arm.uniques = uniques_;
                stop.false_arm.unique_stack_ptr = unique_stack_ptr;
                stop.false_arm.unique_iat_slot = unique_iat_slot;
                stop.false_arm.atomic_active = atomic_active_;
                stop.false_arm.atomic_old_val = atomic_old_val_;
                stop.false_arm.atomic_new_val = atomic_new_val_;
              }
              const ValueId exp_c = ctx_.expand_for_facts ? ctx_.expand_for_facts(cond_v.id) : cond_v.id;
              stop.false_arm.extra_constraints = ctx_.facts.constraints_that(exp_c, 0, /*differs=*/false);
              for (const auto& [k, v] : ctx_.facts.decided_by(exp_c, 0))
                stop.false_arm.extra_known[k] = v;
              return stop;
            }
            const size_t skip_end =
                (tidx >= 0 && static_cast<size_t>(tidx) < ops.size()) ? static_cast<size_t>(tidx) : ops.size();
            if (try_eval_pure_forward_skip(ops, op_idx + 1, skip_end, cond_v.id, cinsn.atomic_plan, unique_stack_ptr,
                                           unique_iat_slot)) {
              op_idx = skip_end - 1;
              break;
            }
            stop.kind = BlockEvalStop::Kind::MidBlockFork;
            stop.insn_va = insn_va;
            stop.insn_next_va = insn_next_va;
            stop.branch_cond = cond_v.id;
            const ValueId exp_c = ctx_.expand_for_facts ? ctx_.expand_for_facts(cond_v.id) : cond_v.id;
            const ValueFacts::Constraints* cptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
            stop.true_arm.insn_idx = (skip_end < ops.size()) ? insn_idx : (insn_idx + 1);
            stop.true_arm.op_idx = (skip_end < ops.size()) ? skip_end : 0;
            stop.true_arm.state = state_;
            stop.true_arm.meta = meta_;
            if (skip_end < ops.size()) {
              stop.true_arm.uniques = uniques_;
              stop.true_arm.unique_stack_ptr = unique_stack_ptr;
              stop.true_arm.unique_iat_slot = unique_iat_slot;
              stop.true_arm.atomic_active = atomic_active_;
              stop.true_arm.atomic_old_val = atomic_old_val_;
              stop.true_arm.atomic_new_val = atomic_new_val_;
            }
            stop.true_arm.extra_constraints = ctx_.facts.constraints_that(exp_c, 0, /*differs=*/true);
            collect_nonzero_decided(ctx_.graph, ctx_.facts, exp_c, cptr, stop.true_arm.extra_known);

            stop.false_arm.insn_idx = (op_idx + 1 < ops.size()) ? insn_idx : (insn_idx + 1);
            stop.false_arm.op_idx = (op_idx + 1 < ops.size()) ? (op_idx + 1) : 0;
            stop.false_arm.state = state_;
            stop.false_arm.meta = meta_;
            if (op_idx + 1 < ops.size()) {
              stop.false_arm.uniques = uniques_;
              stop.false_arm.unique_stack_ptr = unique_stack_ptr;
              stop.false_arm.unique_iat_slot = unique_iat_slot;
              stop.false_arm.atomic_active = atomic_active_;
              stop.false_arm.atomic_old_val = atomic_old_val_;
              stop.false_arm.atomic_new_val = atomic_new_val_;
            }
            stop.false_arm.extra_constraints = ctx_.facts.constraints_that(exp_c, 0, /*differs=*/false);
            for (const auto& [k, v] : ctx_.facts.decided_by(exp_c, 0))
              stop.false_arm.extra_known[k] = v;
            return stop;
          }

          const VA target = op.inputs[0].offset;
          if (target == insn_next_va && (has_more_insns || op_idx + 1 < ops.size())) {
            // Intra-block conditional skip to next instruction (`CMOVcc`, even at end of cached block).
            if (try_eval_pure_forward_skip(ops, op_idx + 1, ops.size(), cond_v.id, cinsn.atomic_plan, unique_stack_ptr,
                                           unique_iat_slot)) {
              op_idx = ops.size();
              break;
            }
            stop.kind = BlockEvalStop::Kind::MidBlockFork;
            stop.insn_va = insn_va;
            stop.insn_next_va = insn_next_va;
            stop.branch_cond = cond_v.id;
            const ValueId exp_c = ctx_.expand_for_facts ? ctx_.expand_for_facts(cond_v.id) : cond_v.id;
            const ValueFacts::Constraints* cptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
            stop.true_arm.insn_idx = insn_idx + 1;
            stop.true_arm.op_idx = 0;
            stop.true_arm.state = state_;
            stop.true_arm.meta = meta_;
            stop.true_arm.extra_constraints = ctx_.facts.constraints_that(exp_c, 0, /*differs=*/true);
            collect_nonzero_decided(ctx_.graph, ctx_.facts, exp_c, cptr, stop.true_arm.extra_known);

            const bool false_mid = (op_idx + 1 < ops.size());
            stop.false_arm.insn_idx = false_mid ? insn_idx : (insn_idx + 1);
            stop.false_arm.op_idx = false_mid ? (op_idx + 1) : 0;
            stop.false_arm.state = state_;
            stop.false_arm.meta = meta_;
            if (false_mid) {
              stop.false_arm.uniques = uniques_;
              stop.false_arm.unique_stack_ptr = unique_stack_ptr;
              stop.false_arm.unique_iat_slot = unique_iat_slot;
              stop.false_arm.atomic_active = atomic_active_;
              stop.false_arm.atomic_old_val = atomic_old_val_;
              stop.false_arm.atomic_new_val = atomic_new_val_;
            }
            stop.false_arm.extra_constraints = ctx_.facts.constraints_that(exp_c, 0, /*differs=*/false);
            for (const auto& [k, v] : ctx_.facts.decided_by(exp_c, 0))
              stop.false_arm.extra_known[k] = v;
            return stop;
          }

          // End-of-block conditional jump (`Jcc target` vs `insn_next_va`).
          stop.kind = BlockEvalStop::Kind::CondBranch;
          stop.insn_va = insn_va;
          stop.insn_next_va = insn_next_va;
          stop.branch_cond = cond_v.id;
          stop.true_va = target;
          stop.false_va = insn_next_va;
          return stop;
        }

        case ghidra::CPUI_BRANCHIND: {
          const EvalVal target = coerce_val(read_vn_with_uprov(op.inputs[0]), pbits);
          stop.kind = BlockEvalStop::Kind::Transfer;
          stop.insn_va = insn_va;
          stop.insn_next_va = insn_next_va;
          stop.xfer_kind = WalkIndirectXferKind::Jmp;
          stop.target_val = target.id;
          stop.target_is_stack_ptr = target.is_stack_ptr;
          stop.target_iat_slot = target.iat_slot_va;
          return stop;
        }

        case ghidra::CPUI_CALL: {
          stop.kind = BlockEvalStop::Kind::Transfer;
          stop.insn_va = insn_va;
          stop.insn_next_va = insn_next_va;
          stop.xfer_kind = WalkIndirectXferKind::Call;
          stop.target_val = ctx_.graph.constant(op.inputs[0].offset, pbits);
          return stop;
        }

        case ghidra::CPUI_CALLIND: {
          const EvalVal target = coerce_val(read_vn_with_uprov(op.inputs[0]), pbits);
          stop.kind = BlockEvalStop::Kind::Transfer;
          stop.insn_va = insn_va;
          stop.insn_next_va = insn_next_va;
          stop.xfer_kind = WalkIndirectXferKind::Call;
          stop.target_val = target.id;
          stop.target_is_stack_ptr = target.is_stack_ptr;
          stop.target_iat_slot = target.iat_slot_va;
          return stop;
        }

        case ghidra::CPUI_RETURN: {
          const EvalVal target = coerce_val(read_vn_with_uprov(op.inputs[0]), pbits);
          WalkRetMeta rmeta;
          if (auto sp_after = state_.read_known_reg(ctx_.env.layout().sp_off(), pb)) {
            const uint64_t sp_before = mask_bits(*sp_after - pb, pbits);
            rmeta.rsp_at_ret = sp_before;
            if (ctx_.env.opts().fresh_stack) {
              rmeta.stack_top_delta = static_cast<int64_t>(sp_before - ctx_.env.opts().stack_top);
            }
          }
          stop.kind = BlockEvalStop::Kind::Transfer;
          stop.insn_va = insn_va;
          stop.insn_next_va = insn_next_va;
          stop.xfer_kind = WalkIndirectXferKind::Ret;
          stop.target_val = target.id;
          stop.target_is_stack_ptr = target.is_stack_ptr;
          stop.target_iat_slot = target.iat_slot_va;
          stop.ret_meta = rmeta;
          return stop;
        }

        case ghidra::CPUI_CALLOTHER: {
          const uint32_t uidx = !op.inputs.empty() ? static_cast<uint32_t>(op.inputs[0].offset) : 0;
          const std::string uname = ctx_.env.sleigh().userop_name(uidx);
          if (is_benign_pcode_userop(uname)) break;
          if (uname == "MFENCE" || uname == "LFENCE" || uname == "SFENCE") {
            EvalEffect eff;
            eff.kind = EvalEffect::Kind::Fence;
            eff.insn_va = insn_va;
            eff.fence_ordering = (uname == "MFENCE")   ? llvm::AtomicOrdering::SequentiallyConsistent
                                 : (uname == "LFENCE") ? llvm::AtomicOrdering::Acquire
                                                       : llvm::AtomicOrdering::Release;
            effects_.push_back(std::move(eff));
            break;
          }
          if ((uname == "LOCK" || uname == "UNLOCK") && cinsn.atomic_plan.kind != LockedAtomicKind::None) {
            break;
          }
          if (is_fastfail_pcode_userop(uname, op)) {
            const char* code_reg = (ctx_.env.arch() == Arch::X86_64) ? "RCX" : "ECX";
            auto slot = ctx_.env.layout().find_reg(code_reg);
            const EvalVal cv = slot ? read_reg(slot->first, slot->second) : EvalVal{ctx_.graph.constant(0, pbits)};
            stop.kind = BlockEvalStop::Kind::FastFail;
            stop.insn_va = insn_va;
            stop.fastfail_code = cv.id;
            return stop;
          }
          std::vector<ValueId> uargs;
          uargs.reserve(op.inputs.size() > 1 ? op.inputs.size() - 1 : 0);
          for (size_t k = 1; k < op.inputs.size(); ++k) {
            uargs.push_back(materialize_for_symbolic(read_vn_with_uprov(op.inputs[k])));
          }
          if (op.output.has_value() && is_pure_pcode_userop(uname) && uargs.size() == 2 &&
              ctx_.graph.bits(uargs[0]) == op.output->size * 8u && ctx_.graph.bits(uargs[1]) == op.output->size * 8u) {
            const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
            const ValueId res = alloc_unknown(
                op.output->size * 8u,
                UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, 0, 0, op.output->size, 0});
            EvalEffect eff;
            eff.kind = EvalEffect::Kind::PureUserop;
            eff.insn_va = insn_va;
            eff.userop_name = uname;
            eff.args = std::move(uargs);
            eff.size = op.output->size;
            eff.result = res;
            effects_.push_back(std::move(eff));
            write_vn_with_uprov(*op.output, EvalVal{res});
            break;
          }
          const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
          EvalEffect eff;
          eff.kind = EvalEffect::Kind::OpaqueUserop;
          eff.insn_va = insn_va;
          eff.userop_name = uname;
          eff.args = std::move(uargs);
          eff.size = op.output ? op.output->size : 0;
          if (op.output.has_value()) {
            eff.result = alloc_unknown(
                op.output->size * 8u,
                UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, 0, 0, op.output->size, 0});
          }
          invalidate_opaque_insn_side_effects(cinsn, /*always_invalidate_mem=*/!op.output.has_value(),
                                              eff.clobbered_regs);
          const ValueId res = eff.result;
          effects_.push_back(std::move(eff));
          if (op.output.has_value()) {
            write_vn_with_uprov(*op.output, EvalVal{res});
          }
          break;
        }

        default: {
          if (!op.output.has_value() || op.inputs.empty()) {
            std::ostringstream oss;
            oss << "Unsupported P-Code opcode " << SleighEngine::opcode_name(op.opcode) << " (" << op.opcode
                << ") at VA 0x" << std::hex << insn_va;
            throw std::runtime_error(oss.str());
          }
          const uint32_t out_sz = op.output->size;
          const unsigned out_bits = out_sz * 8u;
          const EvalVal a = read_vn_with_uprov(op.inputs[0]);
          EvalVal b{};
          uint64_t aux = 0;
          if (opc == ghidra::CPUI_SUBPIECE) {
            aux = op.inputs[1].offset;
          } else if (opc == ghidra::CPUI_PIECE) {
            b = (op.inputs[1] == op.inputs[0]) ? a : read_vn_with_uprov(op.inputs[1]);
            aux = op.inputs[1].size;
          } else if (op.inputs.size() >= 2) {
            b = (op.inputs[1] == op.inputs[0]) ? a : read_vn_with_uprov(op.inputs[1]);
          }

          const bool both_const =
              ctx_.graph.constant_of(a.id).has_value() && (b.id == 0 || ctx_.graph.constant_of(b.id).has_value());
          const ValueId a_id = both_const ? a.id : materialize_for_symbolic(a);
          const ValueId b_id = (b.id == 0 || both_const) ? b.id : materialize_for_symbolic(b);
          const ValueId res = ctx_.graph.op(op.opcode, a_id, b_id, out_bits, aux);

          // Propagate exact stack-pointer provenance on constant & symbolic arithmetic.
          bool out_stk = false;
          if (ctx_.env.opts().fresh_stack && out_bits == pbits) {
            const auto ca = ctx_.graph.constant_of(a.id);
            const auto cb = (b.id != 0) ? ctx_.graph.constant_of(b.id) : std::nullopt;
            const auto cr = ctx_.graph.constant_of(res);
            if (cr && ca && (b.id == 0 || cb)) {
              const uint64_t r = *cr;
              const uint64_t cb_val = cb.value_or(0);
              const bool has_cb = cb.has_value();
              const uint64_t neg_r = mask_bits(uint64_t{0} - r, pbits);
              const bool small_int = (r == 0 || r < 0x10000ULL || neg_r < 0x10000ULL);
              const bool a_loc = ctx_.env.is_local_stack_va(*ca);
              const bool b_loc = has_cb && ctx_.env.is_local_stack_va(cb_val);
              const bool r_loc = ctx_.env.is_local_stack_va(r);
              if (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB || opc == ghidra::CPUI_INT_XOR) {
                if (a.is_stack_ptr != b.is_stack_ptr) {
                  out_stk = true;
                } else if (a.is_stack_ptr && b.is_stack_ptr) {
                  out_stk = !(a_loc && b_loc) && (r_loc || !small_int);
                }
              } else if (opc == ghidra::CPUI_INT_AND) {
                auto is_small_mask = [&](uint64_t m) { return m < 0x10000ULL; };
                if (a.is_stack_ptr && b.is_stack_ptr) {
                  out_stk = (r != 0);
                } else if (a.is_stack_ptr && !b.is_stack_ptr) {
                  out_stk = has_cb && cb_val != 0 && !is_small_mask(cb_val);
                } else if (b.is_stack_ptr && !a.is_stack_ptr) {
                  out_stk = *ca != 0 && !is_small_mask(*ca);
                }
              } else if (opc == ghidra::CPUI_INT_OR) {
                const uint64_t all1 = mask_bits(~uint64_t{0}, pbits);
                out_stk = (a.is_stack_ptr || b.is_stack_ptr) && *ca != all1 && (!has_cb || cb_val != all1);
              } else if (opc == ghidra::CPUI_INT_MULT) {
                out_stk = (a.is_stack_ptr != b.is_stack_ptr) && *ca != 0 && (!has_cb || cb_val != 0);
              } else if (opc == ghidra::CPUI_INT_LEFT) {
                out_stk = a.is_stack_ptr && has_cb && cb_val < 4 && r != 0;
              } else if (opc == ghidra::CPUI_INT_2COMP || opc == ghidra::CPUI_INT_NEGATE) {
                out_stk = a.is_stack_ptr;
              } else if (opc == ghidra::CPUI_INT_ZEXT || opc == ghidra::CPUI_INT_SEXT) {
                out_stk = a.is_stack_ptr && ctx_.graph.bits(a.id) == pbits;
              } else if (opc == ghidra::CPUI_SUBPIECE) {
                out_stk = a.is_stack_ptr && aux == 0 && ctx_.graph.bits(a.id) == pbits;
              }
            } else if (!cr) {
              if (opc != ghidra::CPUI_INT_EQUAL && opc != ghidra::CPUI_INT_NOTEQUAL && opc != ghidra::CPUI_INT_LESS &&
                  opc != ghidra::CPUI_INT_LESSEQUAL && opc != ghidra::CPUI_INT_SLESS &&
                  opc != ghidra::CPUI_INT_SLESSEQUAL && opc != ghidra::CPUI_INT_CARRY &&
                  opc != ghidra::CPUI_INT_SCARRY && opc != ghidra::CPUI_INT_SBORROW) {
                if (is_stack_derived(a) || (b.id != 0 && is_stack_derived(b))) {
                  mark_stack_derived(res);
                  out_stk = true;
                }
              }
            }
          }

          std::optional<VA> out_iat;
          if (out_bits == pbits && a.iat_slot_va &&
              (opc == ghidra::CPUI_INT_ZEXT || (opc == ghidra::CPUI_SUBPIECE && aux == 0))) {
            out_iat = a.iat_slot_va;
          }

          write_vn_with_uprov(*op.output, EvalVal{res, out_stk, out_iat});
          break;
        }
      }
    }

    if (try_fork_setcc(cinsn, insn_idx, stop)) {
      return stop;
    }
  }

  // Sequential fallthrough at end of cached block.
  stop.kind = BlockEvalStop::Kind::Fallthrough;
  stop.insn_va = blk.insns.back().dis.va;
  stop.insn_next_va = blk.insns.back().dis.va + blk.insns.back().dis.length;
  stop.fallthrough_va = stop.insn_next_va;
  return stop;
}

}  // namespace karyo::concolic
