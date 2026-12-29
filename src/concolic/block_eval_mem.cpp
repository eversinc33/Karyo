#include "block_eval_internal.hpp"
#include "eval_walk.hpp"

#include <karyo/x86_reg_layout.hpp>

#include <opcodes.hh>

#include <algorithm>
#include <stdexcept>

namespace karyo::concolic {

namespace {

using block_eval_detail::erase_u64_pair_range;
using block_eval_detail::mask_bits;

constexpr uint64_t kMaxStackBoundSpan = 0x4000ULL;
constexpr size_t kMaxStackBoundRanges = 16;
constexpr int kMaxStackBoundDepth = 16;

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

bool bound_offset_range(const ValueGraph& g, ValueId v, unsigned ptr_bits, int64_t& out_lo, int64_t& out_hi, int depth,
                        int& budget) {
  if (depth > kMaxStackBoundDepth || --budget <= 0 || v == 0 || v >= g.size()) return false;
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
    if (!bound_offset_range(g, vn.a, ptr_bits, t_lo, t_hi, depth + 1, budget) ||
        !bound_offset_range(g, vn.b, ptr_bits, f_lo, f_hi, depth + 1, budget)) {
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
      return bound_offset_range(g, vn.a, ptr_bits, out_lo, out_hi, depth + 1, budget);

    case ghidra::CPUI_SUBPIECE: {
      const unsigned src_bits = g.bits(vn.a);
      if (vn.imm != 0 || src_bits < vn.bits) return false;
      int64_t a_lo = 0, a_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
      if (!fits_signed_bits(a_lo, vn.bits) || !fits_signed_bits(a_hi, vn.bits) || !in_stack_offset_span(a_lo, a_hi)) {
        return false;
      }
      out_lo = a_lo;
      out_hi = a_hi;
      return true;
    }

    case ghidra::CPUI_INT_OR:
    case ghidra::CPUI_INT_XOR: {
      int64_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget) ||
          !bound_offset_range(g, vn.b, ptr_bits, b_lo, b_hi, depth + 1, budget)) {
        return false;
      }
      if (a_lo < 0 || b_lo < 0) return false;
      const __int128 lo = (vopc == ghidra::CPUI_INT_OR) ? static_cast<__int128>(std::max(a_lo, b_lo)) : __int128{0};
      const __int128 hi = static_cast<__int128>(a_hi) + static_cast<__int128>(b_hi);
      if (!fits_signed_bits(lo, vn.bits) || !fits_signed_bits(hi, vn.bits) || !in_stack_offset_span(lo, hi)) {
        return false;
      }
      out_lo = static_cast<int64_t>(lo);
      out_hi = static_cast<int64_t>(hi);
      return true;
    }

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
      if (bound_offset_range(g, vn.a, ptr_bits, sub_lo, sub_hi, depth + 1, budget) && sub_lo >= 0) {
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
      if (bound_offset_range(g, vn.a, ptr_bits, sub_lo, sub_hi, depth + 1, budget) && fits_signed_bits(sub_lo, ib) &&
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
          if (!bound_offset_range(g, x_id, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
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
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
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
        if (!bound_offset_range(g, x_id, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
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
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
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
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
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
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget) ||
          !bound_offset_range(g, vn.b, ptr_bits, b_lo, b_hi, depth + 1, budget)) {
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
        if (bound_offset_range(g, on.a, ptr_bits, t_lo, t_hi, depth + 1, budget) &&
            bound_offset_range(g, on.b, ptr_bits, f_lo, f_hi, depth + 1, budget)) {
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
    if (!bound_offset_range(g, off_id, ptr_bits, d_lo, d_hi, depth + 1, budget)) return false;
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

constexpr uint8_t kCoeffZero = 1u << 0;
constexpr uint8_t kCoeffPos1 = 1u << 1;
constexpr uint8_t kCoeffNeg1 = 1u << 2;

/// Returns a bitmask of possible values of `v` inside `{0, +1, -1}` (or `{0, ~0}` when
/// `only_zero_or_all_ones` is true) at width `bits`, or `0` if not proven restricted to that set.
uint8_t mux_factor_mask(const ValueGraph& g, ValueFacts& facts, const ValueFacts::Constraints* path_ptr, ValueId v,
                        unsigned bits, bool only_zero_or_all_ones) {
  if (v == 0 || v >= g.size() || bits == 0 || bits > 64) return 0;
  const uint64_t full = mask_bits(~uint64_t{0}, bits);
  auto val_bit = [&](uint64_t x) -> uint8_t {
    const uint64_t m = mask_bits(x, bits);
    if (m == 0) return kCoeffZero;
    if (m == full) return kCoeffNeg1;
    if (!only_zero_or_all_ones && m == 1) return kCoeffPos1;
    return 0;
  };
  if (auto c = g.constant_of(v)) return val_bit(*c);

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
    return kCoeffZero | kCoeffPos1;
  }
  const ValueGraph::Node& vn = g.node(v);
  if (vn.kind == ValueGraph::Kind::Op) {
    const auto vopc = static_cast<ghidra::OpCode>(vn.opcode);
    if (vopc == ghidra::CPUI_INT_2COMP && is_syntactic_bool01(vn.a, is_syntactic_bool01, 0)) {
      return kCoeffZero | kCoeffNeg1;
    }
    if (vopc == ghidra::CPUI_INT_SEXT && g.bits(vn.a) == 1) {
      return kCoeffZero | kCoeffNeg1;
    }
  }
  if (auto vals = facts.values(v, only_zero_or_all_ones ? 2 : 3, path_ptr); vals && !vals->empty()) {
    uint8_t mask = 0;
    for (uint64_t x : *vals) {
      const uint8_t b = val_bit(x);
      if (b == 0) return 0;
      mask |= b;
    }
    return mask;
  }
  return 0;
}

struct StackBaseSafeResult {
  bool safe = false;
  bool saw_local = false;
  bool saw_caller = false;
};

/// Returns `{safe=true}` iff every operation in `root` depending on `stack_base_val` (local
/// `%karyo_cstack`, optionally `Align(16)`) or `caller_stack_base_val` (`addressofreturnaddress`,
/// unaligned) stays strictly inside the joint 5-pair affine lattice
/// `{(0,0), (+1,0), (-1,0), (0,+1), (0,-1)}` with root coefficients in `{(0,0), (+1,0), (0,+1)}`.
/// Tracking both bases jointly rejects cross-base sums/differences (`local + caller`,
/// `local - caller`) while permitting `select(c, local, caller)`.
StackBaseSafeResult stack_base_ops_align16_safe(const ValueGraph& g, ValueFacts& facts,
                                                const ValueFacts::Constraints* path_ptr, ValueId root,
                                                ValueId stack_base_val, ValueId caller_stack_base_val, VA stack_base,
                                                unsigned ptr_bits) {
  if ((stack_base_val == 0 && caller_stack_base_val == 0) || root == 0 || root >= g.size()) {
    return {true, false, false};
  }
  constexpr uint8_t kPairZero = 1u << 0;  // (0, 0)
  constexpr uint8_t kPairLPos = 1u << 1;  // (+1, 0)
  constexpr uint8_t kPairLNeg = 1u << 2;  // (-1, 0)
  constexpr uint8_t kPairCPos = 1u << 3;  // (0, +1)
  constexpr uint8_t kPairCNeg = 1u << 4;  // (0, -1)
  constexpr uint8_t kCallerBits = kPairCPos | kPairCNeg;

  auto negate_pairs = [](uint8_t m) -> uint8_t {
    uint8_t out = (m & kPairZero);
    if (m & kPairLPos) out |= kPairLNeg;
    if (m & kPairLNeg) out |= kPairLPos;
    if (m & kPairCPos) out |= kPairCNeg;
    if (m & kPairCNeg) out |= kPairCPos;
    return out;
  };
  auto add_pairs = [](uint8_t a, uint8_t b) -> std::optional<uint8_t> {
    struct Entry {
      uint8_t bit;
      int8_t l;
      int8_t c;
    };
    constexpr Entry kEntries[5] = {
        {kPairZero, 0, 0}, {kPairLPos, 1, 0}, {kPairLNeg, -1, 0}, {kPairCPos, 0, 1}, {kPairCNeg, 0, -1},
    };
    uint8_t out = 0;
    for (const auto& ea : kEntries) {
      if (!(a & ea.bit)) continue;
      for (const auto& eb : kEntries) {
        if (!(b & eb.bit)) continue;
        const int sl = ea.l + eb.l;
        const int sc = ea.c + eb.c;
        if (sl == 0 && sc == 0) out |= kPairZero;
        else if (sl == 1 && sc == 0) out |= kPairLPos;
        else if (sl == -1 && sc == 0) out |= kPairLNeg;
        else if (sl == 0 && sc == 1) out |= kPairCPos;
        else if (sl == 0 && sc == -1) out |= kPairCNeg;
        else return std::nullopt;
      }
    }
    return out;
  };
  auto mul_pairs = [&](uint8_t fm, uint8_t cm) -> uint8_t {
    uint8_t out = 0;
    if (fm & kCoeffZero) out |= kPairZero;
    if (fm & kCoeffPos1) out |= cm;
    if (fm & kCoeffNeg1) out |= negate_pairs(cm);
    return out;
  };

  std::unordered_map<ValueId, uint8_t> coeffs;
  bool saw_local = false;
  bool saw_caller = false;
  int budget = 512;
  auto visit = [&](ValueId v, auto& self, int depth) -> std::optional<uint8_t> {
    if (v == 0 || v >= g.size()) return kPairZero;
    if (stack_base_val != 0 && v == stack_base_val) {
      saw_local = true;
      return kPairLPos;
    }
    if (caller_stack_base_val != 0 && v == caller_stack_base_val) {
      saw_caller = true;
      return kPairCPos;
    }
    if (auto it = coeffs.find(v); it != coeffs.end()) return it->second;
    if (depth > 32 || --budget <= 0) return std::nullopt;
    const ValueGraph::Node& n = g.node(v);
    if (n.kind != ValueGraph::Kind::Op) {
      coeffs[v] = kPairZero;
      return kPairZero;
    }
    if (n.opcode == ValueGraph::kSelect) {
      auto dc = self(static_cast<ValueId>(n.imm), self, depth + 1);
      auto da = self(n.a, self, depth + 1);
      auto db = self(n.b, self, depth + 1);
      if (!dc || !da || !db || *dc != kPairZero) return std::nullopt;
      const uint8_t r = static_cast<uint8_t>(*da | *db);
      coeffs[v] = r;
      return r;
    }
    auto da = self(n.a, self, depth + 1);
    auto db = (n.b != 0) ? self(n.b, self, depth + 1) : std::optional<uint8_t>(kPairZero);
    if (!da || !db) return std::nullopt;
    if (*da == kPairZero && *db == kPairZero) {
      coeffs[v] = kPairZero;
      return kPairZero;
    }
    const auto opc = static_cast<ghidra::OpCode>(n.opcode);
    if (opc == ghidra::CPUI_COPY) {
      coeffs[v] = *da;
      return *da;
    }
    if (opc == ghidra::CPUI_INT_2COMP) {
      const uint8_t r = negate_pairs(*da);
      coeffs[v] = r;
      return r;
    }
    if (opc == ghidra::CPUI_INT_ADD) {
      auto r = add_pairs(*da, *db);
      if (!r) return std::nullopt;
      coeffs[v] = *r;
      return *r;
    }
    if (opc == ghidra::CPUI_INT_SUB) {
      auto r = add_pairs(*da, negate_pairs(*db));
      if (!r) return std::nullopt;
      coeffs[v] = *r;
      return *r;
    }
    if (opc == ghidra::CPUI_INT_MULT) {
      const bool a_zero = (*da == kPairZero);
      const bool b_zero = (*db == kPairZero);
      if (a_zero != b_zero) {
        const ValueId other_id = a_zero ? n.a : n.b;
        const uint8_t dep_c = a_zero ? *db : *da;
        const uint8_t fm = mux_factor_mask(g, facts, path_ptr, other_id, n.bits, /*only_zero_or_all_ones=*/false);
        if (fm != 0) {
          const uint8_t r = mul_pairs(fm, dep_c);
          coeffs[v] = r;
          return r;
        }
      }
    }
    if (opc == ghidra::CPUI_INT_AND) {
      const bool a_zero = (*da == kPairZero);
      const bool b_zero = (*db == kPairZero);
      if (a_zero != b_zero) {
        const ValueId mask_id = a_zero ? n.a : n.b;
        const uint8_t dep_c = a_zero ? *db : *da;
        if ((stack_base & 0x0FULL) == 0 && n.bits == ptr_bits && (dep_c & kCallerBits) == 0) {
          if (auto c = g.constant_of(mask_id)) {
            const uint64_t full = mask_bits(~uint64_t{0}, ptr_bits);
            const uint64_t low = full ^ mask_bits(*c, ptr_bits);
            if (low <= 0x0FULL && (low & (low + 1u)) == 0) {
              coeffs[v] = dep_c;
              return dep_c;
            }
          }
        }
        const uint8_t fm = mux_factor_mask(g, facts, path_ptr, mask_id, n.bits, /*only_zero_or_all_ones=*/true);
        if (fm != 0) {
          uint8_t r = 0;
          if (fm & kCoeffZero) r |= kPairZero;
          if (fm & kCoeffNeg1) r |= dep_c;
          coeffs[v] = r;
          return r;
        }
      }
    }
    if (opc == ghidra::CPUI_INT_OR && (stack_base & 0x0FULL) == 0 && n.bits == ptr_bits) {
      const bool a_zero = (*da == kPairZero);
      const bool b_zero = (*db == kPairZero);
      if (a_zero != b_zero) {
        const ValueId mask_id = a_zero ? n.a : n.b;
        const uint8_t dep_c = a_zero ? *db : *da;
        if ((dep_c & kCallerBits) == 0) {
          if (auto c = g.constant_of(mask_id); c && *c <= 0x0FULL) {
            coeffs[v] = dep_c;
            return dep_c;
          }
        }
      }
    }
    return std::nullopt;
  };
  auto rc = visit(root, visit, 0);
  const bool ok = rc.has_value() && ((*rc & (kPairLNeg | kPairCNeg)) == 0);
  return {ok, ok && saw_local, ok && saw_caller};
}

/// Replaces `stack_base_val` with `aligned_sb` inside `root` (bounded to 512 DAG nodes).
/// When `require_sole_stack_base_leaf` is true, aborts if any other `Unknown` leaf is encountered
/// (keeping intermediate register/memory writes zero-overhead on multi-leaf symbolic expressions).
/// When false (used at memory-address and constant-resolution boundaries), leaves other `Unknown`
/// nodes untouched so `ValueFacts::prove_constant` universally quantifies over them.
ValueId subst_align16_stack_base(ValueGraph& g, ValueId root, ValueId stack_base_val, ValueId aligned_sb,
                                 bool require_sole_stack_base_leaf, bool* out_found_sb) {
  if (out_found_sb) *out_found_sb = false;
  if (root == 0 || root >= g.size() || stack_base_val == 0) return root;
  constexpr size_t kMaxNodes = 512;
  struct Frame {
    ValueId id;
    bool expanded;
  };
  std::vector<Frame> stk;
  stk.push_back({root, false});
  std::unordered_map<ValueId, ValueId> memo;
  bool found_sb = false;
  size_t visited = 0;

  while (!stk.empty()) {
    const Frame f = stk.back();
    stk.pop_back();
    if (memo.contains(f.id)) continue;
    if (f.id == stack_base_val) {
      found_sb = true;
      memo.emplace(f.id, aligned_sb);
      continue;
    }
    if (f.id == 0 || f.id >= g.size()) {
      memo.emplace(f.id, f.id);
      continue;
    }
    const ValueGraph::Node n = g.node(f.id);
    if (n.kind == ValueGraph::Kind::Unknown) {
      if (require_sole_stack_base_leaf) {
        if (out_found_sb) *out_found_sb = false;
        return root;
      }
      memo.emplace(f.id, f.id);
      continue;
    }
    if (n.kind != ValueGraph::Kind::Op) {
      memo.emplace(f.id, f.id);
      continue;
    }
    if (n.opcode == ValueGraph::kImageLoad) {
      if (out_found_sb) *out_found_sb = false;
      return root;
    }
    if (!f.expanded) {
      if (++visited > kMaxNodes) {
        if (out_found_sb) *out_found_sb = false;
        return root;
      }
      stk.push_back({f.id, true});
      if (n.opcode == ValueGraph::kSelect) {
        const ValueId cid = static_cast<ValueId>(n.imm);
        if (n.b != 0 && !memo.contains(n.b)) stk.push_back({n.b, false});
        if (n.a != 0 && !memo.contains(n.a)) stk.push_back({n.a, false});
        if (cid != 0 && !memo.contains(cid)) stk.push_back({cid, false});
      } else {
        if (n.b != 0 && !memo.contains(n.b)) stk.push_back({n.b, false});
        if (n.a != 0 && !memo.contains(n.a)) stk.push_back({n.a, false});
      }
      continue;
    }

    ValueId rebuilt = f.id;
    if (n.opcode == ValueGraph::kSelect) {
      const ValueId cid = static_cast<ValueId>(n.imm);
      const ValueId nc = memo.at(cid);
      const ValueId na = memo.at(n.a);
      const ValueId nb = memo.at(n.b);
      if (nc != cid || na != n.a || nb != n.b) {
        rebuilt = g.select(nc, na, nb);
      }
    } else {
      const ValueId na = (n.a != 0) ? memo.at(n.a) : 0;
      const ValueId nb = (n.b != 0) ? memo.at(n.b) : 0;
      if (na != n.a || nb != n.b) {
        rebuilt = g.op(n.opcode, na, nb, n.bits, n.imm);
      }
    }
    memo.emplace(f.id, rebuilt);
  }

  if (out_found_sb) *out_found_sb = found_sb;
  auto it = memo.find(root);
  return (it != memo.end()) ? it->second : root;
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

}  // namespace

ValueId BlockEvaluator::materialize_stack_va(VA va) {
  const ValueId mat =
      materialize_stack_frame_ptr(ctx_.graph, ctx_.stack_base_val, ctx_.caller_stack_base_val, va, ctx_.env);
  mark_stack_derived(mat);
  return mat;
}

ValueId BlockEvaluator::materialize_for_symbolic(const EvalVal& v) {
  if (!ctx_.env.opts().fresh_stack || ctx_.stack_base_val == 0 || !v.is_stack_ptr || v.id == 0) return v.id;
  if (auto c = ctx_.graph.constant_of(v.id);
      c && ctx_.graph.bits(v.id) == ctx_.env.ptr_bits() && ctx_.env.is_stack_frame_va(*c)) {
    return materialize_stack_va(*c);
  }
  return v.id;
}

std::optional<BlockEvaluator::ProvenStackOrConst> BlockEvaluator::try_prove_align16_stack_or_const(
    ValueId id, bool allow_stack_ptr, bool allow_smt, bool require_sole_stack_base_leaf) {
  if (!ctx_.env.opts().fresh_stack || ctx_.stack_base_val == 0 || id == 0 || id >= ctx_.graph.size()) {
    return std::nullopt;
  }
  if (ctx_.graph.constant_of(id).has_value()) return std::nullopt;
  const unsigned bits = ctx_.graph.bits(id);
  if (bits == 0 || bits > 64) return std::nullopt;
  const unsigned pbits = ctx_.env.ptr_bits();
  const VA stk_base = ctx_.env.opts().stack_base;

  const ValueId exp = ctx_.expand_for_facts ? ctx_.expand_for_facts(id) : id;
  const ValueFacts::Constraints* cptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
  ValueId simp = exp;
  if (!ctx_.entry_known.empty() || cptr) {
    simp = ctx_.facts.with_known(exp, ctx_.entry_known, path_memo_, cptr);
    if (auto c = ctx_.graph.constant_of(simp)) return ProvenStackOrConst{false, false, *c};
  }

  const ValueId aligned_sb =
      ((stk_base & 0x0FULL) == 0)
          ? ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_AND), ctx_.stack_base_val,
                          ctx_.graph.constant(mask_bits(~uint64_t{0x0FULL}, pbits), pbits), pbits)
          : ctx_.stack_base_val;
  bool found_sb = false;
  const ValueId id_aligned = subst_align16_stack_base(ctx_.graph, simp, ctx_.stack_base_val, aligned_sb,
                                                      require_sole_stack_base_leaf, &found_sb);
  if (found_sb) {
    if (auto c = ctx_.facts.prove_constant(id_aligned, cptr, allow_smt)) {
      return ProvenStackOrConst{false, false, *c};
    }
    if (allow_stack_ptr && bits == pbits) {
      const ValueId delta_id =
          ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), id_aligned, aligned_sb, pbits);
      if (auto delta = ctx_.facts.prove_constant(delta_id, cptr, allow_smt)) {
        const VA va = mask_bits(stk_base + *delta, pbits);
        if (ctx_.env.is_local_stack_va(va)) {
          return ProvenStackOrConst{true, false, va};
        }
        return ProvenStackOrConst{true, true, *delta};
      }
    }
  }

  if (allow_stack_ptr && bits == pbits && ctx_.caller_stack_base_val != 0) {
    bool found_csb = false;
    (void)subst_align16_stack_base(ctx_.graph, simp, ctx_.caller_stack_base_val, ctx_.caller_stack_base_val,
                                   require_sole_stack_base_leaf, &found_csb);
    if (found_csb) {
      const ValueId delta_id =
          ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), simp, ctx_.caller_stack_base_val, pbits);
      if (auto delta = ctx_.facts.prove_constant(delta_id, cptr, allow_smt)) {
        const VA va = mask_bits(ctx_.env.opts().stack_top + *delta, pbits);
        if (ctx_.env.is_caller_stack_va(va, 1)) {
          return ProvenStackOrConst{true, false, va};
        }
      }
    }
  }
  return std::nullopt;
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
  if (auto c = ctx_.facts.prove_constant(simp, cptr, allow_smt)) return c;
  if (auto p = try_prove_align16_stack_or_const(simp, /*allow_stack_ptr=*/false, allow_smt,
                                                /*require_sole_stack_base_leaf=*/false);
      p && !p->is_stack_ptr) {
    return p->value;
  }
  return std::nullopt;
}

std::optional<VA> BlockEvaluator::resolve_mem_va(ValueId id) {
  if (auto c = resolve_const(id, /*allow_smt=*/true)) return *c;
  if (ctx_.stack_base_val != 0) {
    if (auto sb =
            try_extract_stack_frame_va(ctx_.graph, id, ctx_.stack_base_val, ctx_.caller_stack_base_val, ctx_.env)) {
      return *sb;
    }
    if (!ctx_.entry_known.empty() || !ctx_.entry_constraints.empty()) {
      const ValueId exp = ctx_.expand_for_facts ? ctx_.expand_for_facts(id) : id;
      const ValueFacts::Constraints* cptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
      const ValueId simp = ctx_.facts.with_known(exp, ctx_.entry_known, path_memo_, cptr);
      if (auto sb =
              try_extract_stack_frame_va(ctx_.graph, simp, ctx_.stack_base_val, ctx_.caller_stack_base_val, ctx_.env)) {
        return *sb;
      }
    }
    if (auto p = try_prove_align16_stack_or_const(id, /*allow_stack_ptr=*/true, /*allow_smt=*/true,
                                                  /*require_sole_stack_base_leaf=*/false);
        p && !p->is_out_of_frame) {
      return p->value;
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
        case UnknownOrigin::Kind::CallerStackBase:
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

void BlockEvaluator::record_mem_dep(VA va, uint32_t sz) {
  if (!ctx_.cf_deps || sz == 0) return;
  for (const auto& p : ctx_.cf_deps->mems) {
    if (p.first == va && p.second == sz) return;
  }
  ctx_.cf_deps->mems.emplace_back(va, sz);
}

void BlockEvaluator::materialize_partial_reg_stack_ptrs(EvalState& st, WalkPathMeta& meta, uint32_t coff,
                                                        uint32_t effective_sz) {
  if (!ctx_.env.opts().fresh_stack || ctx_.stack_base_val == 0 || effective_sz == 0 || meta.reg_stack_ptr.empty()) {
    return;
  }
  const uint32_t pb = ctx_.env.ptr_bytes();
  const uint64_t wr_end = static_cast<uint64_t>(coff) + effective_sz;
  auto it = meta.reg_stack_ptr.lower_bound(coff);
  if (it != meta.reg_stack_ptr.begin()) {
    auto prev = std::prev(it);
    if (static_cast<uint64_t>(prev->first) + prev->second > coff) it = prev;
  }
  while (it != meta.reg_stack_ptr.end() && it->first < wr_end) {
    const uint32_t base = it->first;
    const uint32_t bsz = it->second;
    const uint64_t base_end = static_cast<uint64_t>(base) + bsz;
    const bool is_partial = (coff > base) || (wr_end < base_end);
    if (is_partial && bsz == pb) {
      if (auto old_va = st.read_known_reg(base, pb); old_va && ctx_.env.is_stack_frame_va(*old_va)) {
        const ValueId mat = materialize_stack_va(*old_va);
        st.write_reg(ctx_.graph, base, pb, mat);
        for (uint32_t b = 0; b < pb; ++b) {
          meta.reg_stack_taint.insert(base + b);
        }
      }
    }
    ++it;
  }
}

void BlockEvaluator::materialize_partial_unique_stack_ptrs(
    std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr, uint64_t off, uint32_t sz) {
  if (!ctx_.env.opts().fresh_stack || ctx_.stack_base_val == 0 || sz == 0 || unique_stack_ptr.empty()) {
    return;
  }
  const uint32_t pb = ctx_.env.ptr_bytes();
  const uint64_t wr_end_incl = (UINT64_MAX - off < sz - 1) ? UINT64_MAX : (off + (sz - 1));
  auto it = unique_stack_ptr.lower_bound(off);
  if (it != unique_stack_ptr.begin()) {
    auto prev = std::prev(it);
    if (prev->second.first > 0) {
      const uint64_t prev_end_incl =
          (UINT64_MAX - prev->first < prev->second.first - 1) ? UINT64_MAX : (prev->first + (prev->second.first - 1));
      if (prev_end_incl >= off) it = prev;
    }
  }
  while (it != unique_stack_ptr.end() && it->first <= wr_end_incl) {
    const uint64_t base = it->first;
    const uint32_t bsz = it->second.first;
    const bool is_stk = it->second.second;
    if (is_stk && bsz == pb && UINT64_MAX - base >= bsz - 1) {
      const uint64_t base_end_incl = base + (bsz - 1);
      const bool is_partial = (off > base) || (wr_end_incl < base_end_incl);
      if (is_partial) {
        uint64_t old_va = 0;
        bool all_known = true;
        for (uint32_t b = 0; b < pb; ++b) {
          auto uit = uniques_.find(base + b);
          if (uit == uniques_.end() || uit->second.kind != EvalCell::Known) {
            all_known = false;
            break;
          }
          old_va |= static_cast<uint64_t>(uit->second.byte) << (b * 8u);
        }
        if (all_known && ctx_.env.is_stack_frame_va(old_va)) {
          const ValueId mat = materialize_stack_va(old_va);
          for (uint32_t b = 0; b < pb; ++b) {
            uniques_[base + b] = EvalCell{mat, static_cast<uint8_t>(b), 0, EvalCell::Part};
          }
        }
      }
    }
    ++it;
  }
}

BlockEvaluator::EvalVal BlockEvaluator::read_unique(
    uint64_t off, uint32_t sz, const std::map<uint64_t, std::pair<uint32_t, bool>>* unique_stack_ptr) {
  if (sz == 0) return EvalVal{ctx_.graph.constant(0, 8)};
  if (sz > EvalState::kMaxValueBytes) {
    throw std::runtime_error("BlockEvaluator::read_unique unsupported width " + std::to_string(sz));
  }
  bool overridden[EvalState::kMaxValueBytes] = {};
  EvalCell override_cells[EvalState::kMaxValueBytes];
  bool any_overridden = false;
  if (unique_stack_ptr && !unique_stack_ptr->empty() && ctx_.env.opts().fresh_stack && ctx_.stack_base_val != 0 &&
      UINT64_MAX - off >= sz - 1) {
    const uint32_t pb = ctx_.env.ptr_bytes();
    const uint64_t rd_end_incl = off + (sz - 1);
    auto it = unique_stack_ptr->lower_bound(off);
    if (it != unique_stack_ptr->begin()) {
      auto prev = std::prev(it);
      if (prev->second.first > 0 && prev->first + (prev->second.first - 1) >= off) it = prev;
    }
    while (it != unique_stack_ptr->end() && it->first <= rd_end_incl) {
      const uint64_t base = it->first;
      const uint32_t bsz = it->second.first;
      if (it->second.second && bsz == pb && !(off == base && sz == bsz)) {
        uint64_t old_va = 0;
        bool all_known = true;
        for (uint32_t b = 0; b < pb; ++b) {
          auto uit = uniques_.find(base + b);
          if (uit == uniques_.end() || uit->second.kind != EvalCell::Known) {
            all_known = false;
            break;
          }
          old_va |= static_cast<uint64_t>(uit->second.byte) << (b * 8u);
        }
        if (all_known && ctx_.env.is_stack_frame_va(old_va)) {
          const ValueId mat = materialize_stack_va(old_va);
          const uint64_t ov_lo = std::max(off, base);
          const uint64_t ov_hi_incl = std::min(rd_end_incl, base + (pb - 1));
          for (uint64_t pos = ov_lo; pos <= ov_hi_incl; ++pos) {
            overridden[pos - off] = true;
            override_cells[pos - off] = EvalCell{mat, static_cast<uint8_t>(pos - base), 0, EvalCell::Part};
            any_overridden = true;
            if (pos == UINT64_MAX) break;
          }
        }
      }
      ++it;
    }
  }
  EvalCell cells[EvalState::kMaxValueBytes];
  uint32_t i = 0;
  while (i < sz) {
    if (overridden[i]) {
      cells[i] = override_cells[i];
      ++i;
      continue;
    }
    auto it = uniques_.find(off + i);
    if (it != uniques_.end() && it->second.kind != EvalCell::Unset && it->second.kind != EvalCell::Opaque) {
      cells[i] = it->second;
      ++i;
      continue;
    }
    uint32_t run = 1;
    while (i + run < sz && !overridden[i + run]) {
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
  if (any_overridden) {
    mark_stack_derived(*val);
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

BlockEvaluator::EvalVal BlockEvaluator::read_unique_with_prov(
    uint64_t off, uint32_t sz, const std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr,
    const std::map<uint64_t, std::pair<uint32_t, VA>>& unique_iat_slot) {
  EvalVal v = read_unique(off, sz, &unique_stack_ptr);
  if (sz == ctx_.env.ptr_bytes()) {
    if (auto it = unique_stack_ptr.find(off); it != unique_stack_ptr.end() && it->second.first == sz) {
      v.is_stack_ptr = it->second.second;
    }
    if (auto it = unique_iat_slot.find(off); it != unique_iat_slot.end() && it->second.first == sz) {
      v.iat_slot_va = it->second.second;
    }
  }
  return v;
}

void BlockEvaluator::write_unique_with_prov(uint64_t off, uint32_t sz, const EvalVal& v,
                                            std::map<uint64_t, std::pair<uint32_t, bool>>& unique_stack_ptr,
                                            std::map<uint64_t, std::pair<uint32_t, VA>>& unique_iat_slot) {
  const uint32_t pb = ctx_.env.ptr_bytes();
  materialize_partial_unique_stack_ptrs(unique_stack_ptr, off, sz);
  erase_u64_pair_range(unique_stack_ptr, off, sz);
  erase_u64_pair_range(unique_iat_slot, off, sz);
  const EvalVal cv = coerce_val(v, sz * 8u);
  const auto c = ctx_.graph.constant_of(cv.id);
  const bool track_stk =
      ctx_.env.opts().fresh_stack && sz == pb && cv.is_stack_ptr && c.has_value() && ctx_.env.is_stack_frame_va(*c);
  const EvalVal store_v =
      (cv.is_stack_ptr && !track_stk) ? EvalVal{materialize_for_symbolic(cv), false, cv.iat_slot_va} : cv;
  write_unique(off, sz, store_v);
  if (track_stk) unique_stack_ptr[off] = {sz, true};
  if (sz == pb && cv.iat_slot_va) unique_iat_slot[off] = {sz, *cv.iat_slot_va};
}

ValueId BlockEvaluator::expand_addr_with_align16_sb(ValueId addr_id, const ValueFacts::Constraints*& out_path_ptr,
                                                    ValueId* out_exp_no_sb) {
  ValueId exp_no_sb = ctx_.expand_for_facts ? ctx_.expand_for_facts(addr_id) : addr_id;
  out_path_ptr = ctx_.entry_constraints.empty() ? nullptr : &ctx_.entry_constraints;
  if (!ctx_.entry_known.empty() || out_path_ptr != nullptr) {
    std::unordered_map<ValueId, ValueId> kn_memo;
    exp_no_sb = ctx_.facts.with_known(exp_no_sb, ctx_.entry_known, kn_memo, out_path_ptr);
  }
  if (out_exp_no_sb) *out_exp_no_sb = exp_no_sb;
  const StackBaseSafeResult sb_safe =
      stack_base_ops_align16_safe(ctx_.graph, ctx_.facts, out_path_ptr, exp_no_sb, ctx_.stack_base_val,
                                  ctx_.caller_stack_base_val, ctx_.env.opts().stack_base, ctx_.env.ptr_bits());
  if (sb_safe.safe && (sb_safe.saw_local || sb_safe.saw_caller)) {
    std::map<ValueId, uint64_t> known_sb = ctx_.entry_known;
    if (sb_safe.saw_local) known_sb[ctx_.stack_base_val] = ctx_.env.opts().stack_base;
    if (sb_safe.saw_caller) known_sb[ctx_.caller_stack_base_val] = ctx_.env.opts().stack_top;
    std::unordered_map<ValueId, ValueId> sb_memo;
    return ctx_.facts.with_known(exp_no_sb, known_sb, sb_memo, out_path_ptr);
  }
  return exp_no_sb;
}

std::optional<BlockEvaluator::EvalVal> BlockEvaluator::try_read_concrete_or_state_mem(VA va, uint32_t sz) {
  if (sz == 0 || sz > EvalState::kMaxValueBytes || UINT64_MAX - va < sz - 1) return std::nullopt;
  const uint32_t pb = ctx_.env.ptr_bytes();
  bool overridden[EvalState::kMaxValueBytes] = {};
  EvalCell override_cells[EvalState::kMaxValueBytes];
  bool any_overridden = false;
  if (ctx_.env.opts().fresh_stack && ctx_.stack_base_val != 0 && !meta_.mem_stack_ptr.empty()) {
    const VA rd_end_incl = va + (sz - 1);
    auto it = meta_.mem_stack_ptr.lower_bound(va);
    if (it != meta_.mem_stack_ptr.begin()) {
      auto prev = std::prev(it);
      if (prev->second > 0 && prev->first + (prev->second - 1) >= va) it = prev;
    }
    while (it != meta_.mem_stack_ptr.end() && it->first <= rd_end_incl) {
      const VA base = it->first;
      const uint32_t bsz = it->second;
      if (bsz == pb && !(va == base && sz == bsz)) {
        if (auto old_va = state_.read_known_mem(base, pb); old_va && ctx_.env.is_stack_frame_va(*old_va)) {
          const ValueId mat = materialize_stack_va(*old_va);
          const VA ov_lo = std::max(va, base);
          const VA ov_hi_incl = std::min(rd_end_incl, base + (pb - 1));
          for (VA pos = ov_lo; pos <= ov_hi_incl; ++pos) {
            overridden[pos - va] = true;
            override_cells[pos - va] = EvalCell{mat, static_cast<uint8_t>(pos - base), 0, EvalCell::Part};
            any_overridden = true;
            if (pos == UINT64_MAX) break;
          }
        }
      }
      ++it;
    }
  }
  EvalCell cells[EvalState::kMaxValueBytes];
  bool all_known = true;
  uint32_t known_run_start = 0;
  bool in_known_run = false;
  for (uint32_t i = 0; i < sz; ++i) {
    EvalCell c = overridden[i] ? override_cells[i] : state_.mem_cell(va + i);
    if (c.kind == EvalCell::Opaque) return std::nullopt;
    if (c.kind == EvalCell::Unset) {
      auto b =
          ctx_.env.read_base_image_byte(va + i, meta_.writable_image_invalidated, meta_.constant_memory_invalidated);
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
  bool is_stk = false;
  if (ctx_.env.opts().fresh_stack) {
    if (any_overridden) {
      mark_stack_derived(*val);
    } else if (sz == pb) {
      if (auto it = meta_.mem_stack_ptr.find(va); it != meta_.mem_stack_ptr.end() && it->second == sz) {
        is_stk = true;
      } else if (!all_known && (meta_.sym_stack_ptr_spilled || meta_.stack_addr_escaped)) {
        if (ctx_.stack_derived_values.contains(*val)) is_stk = true;
      }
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
  if (!meta_.constant_memory_invalidated && ctx_.env.opts().indirect.finite_domain &&
      ctx_.env.opts().indirect.image_loads_in_walk && ctx_.env.opts().indirect.max_rounds > 0 &&
      (sz == 1 || sz == 2 || sz == 4 || sz == 8)) {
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
  materialize_partial_mem_stack_ptrs(state_, meta_, ctx_.graph, ctx_.stack_derived_values, ctx_.stack_base_val,
                                     ctx_.caller_stack_base_val, ctx_.env, va, sz);
  erase_iat_va(meta_.mem_iat_slot, va, sz, ctx_.env.ptr_bytes());
  bool had_partial = false;
  erase_va_range(meta_.mem_stack_ptr, va, sz, nullptr, &had_partial);
  if (ctx_.env.opts().fresh_stack && had_partial) {
    meta_.sym_stack_ptr_spilled = true;
  }
  if (mark_opaque && sz > 0) {
    const bool caller_written = (sz <= 16);
    if (va <= UINT64_MAX - sz) {
      state_.mark_mem_opaque(va, va + sz, /*mark_unset=*/true, /*log=*/nullptr, caller_written);
    } else {
      const EvalCell opq = caller_written ? EvalCell::written_opaque() : EvalCell::bulk_opaque();
      for (uint32_t b = 0; b < sz && va + b >= va; ++b) {
        state_.set_mem_cell(va + b, opq);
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

  // Always mark populated non-arena, non-constant memory cells `Opaque` (materializing any
  // partially-clobbered concrete stack-frame pointers before erasing provenance).
  invalidate_mem_by_pred(
      state_, meta_, ctx_.graph, ctx_.stack_derived_values, ctx_.stack_base_val, ctx_.caller_stack_base_val, ctx_.env,
      [&](VA va) {
        if (opts.fresh_stack && va >= stk_lo && va < stk_guard_hi) return false;
        if (ctx_.env.find_arena_index(va, 1) >= 0) return false;
        if (!meta_.constant_memory_invalidated && ctx_.env.is_immutable_constant_range(va, 1)) return false;
        return true;
      },
      /*erase_iat=*/false);

  if (opts.fresh_stack && opts.memory.symbolic_store_invalidates_stack) {
    if (may_alias_local_stack(addr)) {
      auto invalidate_stk_win = [&](VA lo, VA hi, bool caller_written) {
        if (lo >= hi) return;
        materialize_partial_mem_stack_ptrs(state_, meta_, ctx_.graph, ctx_.stack_derived_values, ctx_.stack_base_val,
                                           ctx_.caller_stack_base_val, ctx_.env, lo, hi - lo);
        state_.mark_mem_opaque(lo, hi, /*mark_unset=*/true, /*log=*/nullptr, caller_written);
        bool overlapped = false;
        erase_va_range(meta_.mem_stack_ptr, lo, hi - lo, &overlapped);
        if (overlapped) meta_.sym_stack_ptr_spilled = true;
      };

      bool narrowed = false;
      ValueId exp_no_sb = 0;
      const ValueFacts::Constraints* path_ptr = nullptr;
      const ValueId exp_addr = expand_addr_with_align16_sb(addr.id, path_ptr, &exp_no_sb);
      if (auto addrs = ctx_.facts.values(exp_addr, 16, path_ptr); addrs && !addrs->empty()) {
        narrowed = true;
        const bool caller_written = (addrs->size() <= 4 && sz <= 16);
        for (VA sva : *addrs) {
          if (sva < stk_guard_hi && (UINT64_MAX - sva < sz || sva + sz > stk_lo)) {
            const VA lo = std::max(sva, stk_lo);
            const VA hi = (UINT64_MAX - sva < sz) ? stk_guard_hi : std::min(sva + sz, stk_guard_hi);
            invalidate_stk_win(lo, hi, caller_written);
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
          const bool caller_written = (sz <= 16 && ranges.size() == 1 && ranges[0].second > ranges[0].first &&
                                       (ranges[0].second - ranges[0].first) <= 16ULL);
          for (const auto& [rlo, rhi] : ranges) {
            invalidate_stk_win(rlo, rhi, caller_written);
          }
        }
      }
      if (!narrowed) {
        invalidate_stk_win(stk_lo, stk_top, /*caller_written=*/false);
        const VA home_lo = stk_top + ctx_.env.ptr_bytes();
        invalidate_stk_win(home_lo, stk_guard_hi, /*caller_written=*/false);
      }
    }
  }

  // Invalidate cached bytes in any user memory arena that `addr` may alias (never leaving stale
  // arena reads across symbolic-offset stores such as `vmctx + %sym_off`).
  const int stk_idx = opts.fresh_stack ? ctx_.env.stack_alloca_idx() : -1;
  const auto& arenas = ctx_.env.arenas();
  const unsigned pbits = ctx_.env.ptr_bits();
  const uint64_t pmask = (pbits >= 64) ? ~uint64_t{0} : ((uint64_t{1} << pbits) - 1);
  auto collect_arena_overlaps = [&](VA raw_va, uint32_t acc_sz, VA ar_lo, VA ar_hi,
                                    std::vector<std::pair<VA, VA>>& out) {
    if (acc_sz == 0 || ar_lo >= ar_hi) return;
    const VA va = raw_va & pmask;
    const auto add_win = [&](VA wlo, VA whi) {
      if (wlo < ar_hi && whi > ar_lo) {
        out.emplace_back(std::max(wlo, ar_lo), std::min(whi, ar_hi));
      }
    };
    if (va <= pmask - static_cast<uint64_t>(acc_sz)) {
      add_win(va, va + acc_sz);
    } else {
      // Address range wraps past `pmask` (e.g. x86-32 wrap or u64 wrap).
      const uint64_t tail = (pmask - va) + 1;
      add_win(va, (pbits >= 64) ? UINT64_MAX : (pmask + 1));
      if (acc_sz > tail) add_win(0, static_cast<uint64_t>(acc_sz) - tail);
    }
  };
  const ValueFacts::Constraints* arena_path_ptr = nullptr;
  ValueId arena_exp_addr = 0;
  ValueId arena_exp_no_sb = 0;
  std::optional<std::vector<uint64_t>> arena_exact_addrs;
  bool arena_exact_computed = false;
  auto ensure_arena_exact = [&]() {
    if (arena_exact_computed) return;
    arena_exact_computed = true;
    arena_exp_addr = expand_addr_with_align16_sb(addr.id, arena_path_ptr, &arena_exp_no_sb);
    if (auto vals = ctx_.facts.values(arena_exp_addr, 16, arena_path_ptr); vals && !vals->empty()) {
      arena_exact_addrs = std::move(*vals);
    }
  };
  auto may_alias_arena = [&](size_t ar_idx, VA ar_lo, VA ar_hi, bool assume_isolated) -> bool {
    if (auto c = ctx_.graph.constant_of(addr.id)) {
      std::vector<std::pair<VA, VA>> ov;
      collect_arena_overlaps(*c, sz, ar_lo, ar_hi, ov);
      return !ov.empty();
    }
    // Check if `[addr, addr + sz)` is mathematically proven to lie strictly inside another disjoint
    // arena without straddling past `o_hi` (restricting start addresses to `< o_hi - (sz - 1)`).
    if (sz > 0) {
      for (size_t j = 0; j < arenas.size(); ++j) {
        if (j == ar_idx || static_cast<int>(j) == stk_idx) continue;
        const auto& o = arenas[j];
        if (o.size < sz || o.base_va > UINT64_MAX - o.size) continue;
        const VA o_lo = o.base_va;
        const VA o_hi = o.base_va + o.size;
        if (o_hi <= ar_lo || o_lo >= ar_hi) {
          std::vector<std::pair<VA, VA>> tmp;
          if (try_bound_stack_store_ranges(ctx_.graph, addr.id, sz, 0, o_lo, o_hi - (sz - 1), pbits, tmp)) {
            return false;
          }
        }
      }
      if (opts.fresh_stack) {
        const VA stk_hi_bound =
            assume_isolated
                ? ((stk_guard_hi <= pmask - kMaxStackBoundSpan) ? (stk_guard_hi + kMaxStackBoundSpan) : pmask)
                : stk_guard_hi;
        if ((ar_hi <= stk_lo || ar_lo >= stk_hi_bound) && stk_hi_bound > stk_lo && stk_hi_bound - stk_lo >= sz) {
          std::vector<std::pair<VA, VA>> tmp;
          if (try_bound_stack_store_ranges(ctx_.graph, addr.id, sz, ctx_.stack_base_val, stk_lo,
                                           stk_hi_bound - (sz - 1), pbits, tmp)) {
            return false;
          }
        }
      }
    }
    if (!assume_isolated || ar_lo < 0x10000ULL) return true;
    // For `assume_isolated` arenas, only skip invalidation when `addr` is a strictly affine
    // `ADD`/`SUB` offset from a single non-arena entry root (`StackBase`/`CallerStackBase`/
    // `EntryArg`/`EntryReg`) with small constant displacements (`|disp| < 0x10000`), failing
    // closed on any shift/mul/cast/bitwise/select/phi/load/call or multi-root expression.
    size_t num_base_roots = 0;
    std::vector<std::pair<ValueId, unsigned>> wl{{addr.id, 0u}};
    while (!wl.empty()) {
      const auto [cur, depth] = wl.back();
      wl.pop_back();
      if (depth > 16u || cur == 0 || cur >= ctx_.graph.size()) return true;
      const ValueGraph::Node& n = ctx_.graph.node(cur);
      if (n.kind == ValueGraph::Kind::Constant) {
        const uint64_t u = n.imm & pmask;
        const uint64_t neg = (~u + 1) & pmask;
        if (u >= 0x10000ULL && neg >= 0x10000ULL) return true;
        continue;
      }
      if (n.kind == ValueGraph::Kind::Unknown) {
        auto oit = ctx_.unknown_origins.find(cur);
        if (oit == ctx_.unknown_origins.end()) return true;
        switch (oit->second.kind) {
          case UnknownOrigin::Kind::StackBase:
          case UnknownOrigin::Kind::CallerStackBase:
          case UnknownOrigin::Kind::EntryArg:
          case UnknownOrigin::Kind::EntryReg:
            if (++num_base_roots > 1) return true;
            continue;
          default:
            return true;
        }
      }
      const auto opc = static_cast<ghidra::OpCode>(n.opcode);
      if (n.kind == ValueGraph::Kind::Op && n.bits == pbits &&
          (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB) && n.a != 0 && n.b != 0) {
        wl.emplace_back(n.a, depth + 1u);
        wl.emplace_back(n.b, depth + 1u);
        continue;
      }
      return true;
    }
    return num_base_roots != 1;
  };
  auto invalidate_arena_win = [&](VA lo, VA hi, bool caller_written) {
    if (lo >= hi) return;
    materialize_partial_mem_stack_ptrs(state_, meta_, ctx_.graph, ctx_.stack_derived_values, ctx_.stack_base_val,
                                       ctx_.caller_stack_base_val, ctx_.env, lo, hi - lo);
    state_.mark_mem_opaque(lo, hi, /*mark_unset=*/true, /*log=*/nullptr, caller_written);
    bool overlapped = false;
    erase_va_range(meta_.mem_stack_ptr, lo, hi - lo, &overlapped);
    if (overlapped && opts.fresh_stack) meta_.sym_stack_ptr_spilled = true;
  };

  for (size_t i = 0; i < arenas.size(); ++i) {
    if (static_cast<int>(i) == stk_idx) continue;
    const auto& ar = arenas[i];
    if (ar.size == 0 || ar.base_va > UINT64_MAX - ar.size) continue;
    const VA ar_lo = ar.base_va;
    const VA ar_hi = ar.base_va + ar.size;
    if (!may_alias_arena(i, ar_lo, ar_hi, ar.assume_isolated)) continue;

    ensure_arena_exact();
    bool narrowed = false;
    if (arena_exact_addrs) {
      narrowed = true;
      const bool caller_written = (arena_exact_addrs->size() <= 4 && sz <= 16);
      std::vector<std::pair<VA, VA>> ovs;
      for (VA sva : *arena_exact_addrs) {
        collect_arena_overlaps(sva, sz, ar_lo, ar_hi, ovs);
      }
      for (const auto& [lo, hi] : ovs) {
        invalidate_arena_win(lo, hi, caller_written);
      }
    }
    if (!narrowed) {
      std::vector<std::pair<VA, VA>> ranges;
      if (try_bound_stack_store_ranges(ctx_.graph, addr.id, sz, /*stack_base_val=*/0, ar_lo, ar_hi, pbits, ranges) ||
          (arena_exp_no_sb != addr.id &&
           try_bound_stack_store_ranges(ctx_.graph, arena_exp_no_sb, sz, /*stack_base_val=*/0, ar_lo, ar_hi, pbits,
                                        ranges))) {
        narrowed = true;
        const bool caller_written = (sz <= 16 && ranges.size() == 1 && ranges[0].second > ranges[0].first &&
                                     (ranges[0].second - ranges[0].first) <= 16ULL);
        for (const auto& [rlo, rhi] : ranges) {
          invalidate_arena_win(rlo, rhi, caller_written);
        }
      }
    }
    if (!narrowed) {
      invalidate_arena_win(ar_lo, ar_hi, /*caller_written=*/false);
    }
  }

  if (opts.memory.symbolic_store_invalidates_writable) {
    meta_.writable_image_invalidated = true;
  }
}

void BlockEvaluator::mem_store(const EvalVal& addr, const EvalVal& raw_val, uint32_t sz, VA insn_va) {
  const uint32_t pb = ctx_.env.ptr_bytes();
  EvalVal val = raw_val;
  if (ctx_.env.opts().fresh_stack && ctx_.stack_base_val != 0 && sz <= 8 && !ctx_.graph.constant_of(val.id) &&
      is_stack_derived(val)) {
    if (auto proven = try_prove_align16_stack_or_const(val.id, /*allow_stack_ptr=*/(sz == pb), /*allow_smt=*/true,
                                                       /*require_sole_stack_base_leaf=*/true)) {
      if (!proven->is_out_of_frame) {
        val = EvalVal{ctx_.graph.constant(proven->value, sz * 8u), proven->is_stack_ptr, val.iat_slot_va};
      } else {
        const unsigned pbits = ctx_.env.ptr_bits();
        const ValueId canon = (proven->value == 0)
                                  ? ctx_.stack_base_val
                                  : ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), ctx_.stack_base_val,
                                                  ctx_.graph.constant(proven->value, pbits), pbits);
        mark_stack_derived(canon);
        val = EvalVal{canon, /*stk=*/false, val.iat_slot_va};
      }
    }
  }
  check_stack_ptr_escape(addr, val, sz);
  const ValueId eff_val = materialize_for_symbolic(val);
  if (auto va_opt = resolve_mem_va(addr.id)) {
    const VA va = *va_opt;
    invalidate_concrete_store_shadow(va, sz, /*mark_opaque=*/false);
    const auto vc = ctx_.graph.constant_of(val.id);
    const bool track_concrete_stk = ctx_.env.opts().fresh_stack && sz == pb && val.is_stack_ptr && vc.has_value() &&
                                    ctx_.env.is_stack_frame_va(*vc);
    state_.write_mem(ctx_.graph, va, sz, track_concrete_stk ? val.id : eff_val);
    if (track_concrete_stk) {
      meta_.mem_stack_ptr[va] = sz;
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
    const auto& opts = ctx_.env.opts();
    const uint32_t pb = ctx_.env.ptr_bytes();
    const VA ret_slot_hi = opts.stack_top + pb;
    const uint32_t sp_off = ctx_.env.layout().sp_off();

    bool non_sp_reg_has_stack = false;
    for (const auto& [roff, rsz] : meta_.reg_stack_ptr) {
      if (roff < sp_off || roff >= sp_off + pb) {
        non_sp_reg_has_stack = true;
        break;
      }
    }
    if (!non_sp_reg_has_stack) {
      for (uint32_t toff : meta_.reg_stack_taint) {
        if (toff < sp_off || toff >= sp_off + pb) {
          non_sp_reg_has_stack = true;
          break;
        }
      }
    }
    const bool preserve_ret_slot = opts.fresh_stack && !writes_mem && !meta_.stack_addr_escaped &&
                                   !meta_.sym_stack_ptr_spilled && !non_sp_reg_has_stack &&
                                   meta_.mem_stack_ptr.empty() &&
                                   (state_.read_known_mem(opts.stack_top, pb) == opts.sentinel_va);

    meta_.mem_stack_ptr.clear();
    if (opts.fresh_stack) {
      meta_.sym_stack_ptr_spilled = true;
    }
    meta_.writable_image_invalidated = true;
    if (cinsn.special == SpecialInsnKind::SysInsn || cinsn.dis.mnemonic == "syscall" ||
        cinsn.dis.mnemonic == "sysenter" || cinsn.dis.mnemonic == "int") {
      meta_.constant_memory_invalidated = true;
    }
    state_.mark_mem_opaque_if([&](VA va) {
      if (preserve_ret_slot && va >= opts.stack_top && va < ret_slot_hi) return false;
      if (!meta_.constant_memory_invalidated && ctx_.env.is_immutable_constant_range(va, 1)) return false;
      return true;
    });
    if (opts.fresh_stack) {
      if (preserve_ret_slot) {
        if (opts.stack_base < opts.stack_top) {
          state_.mark_mem_opaque(opts.stack_base, opts.stack_top, /*mark_unset=*/true);
        }
        if (ret_slot_hi < ctx_.env.stack_arena_end()) {
          state_.mark_mem_opaque(ret_slot_hi, ctx_.env.stack_arena_end(), /*mark_unset=*/true);
        }
      } else if (opts.stack_base < ctx_.env.stack_arena_end()) {
        state_.mark_mem_opaque(opts.stack_base, ctx_.env.stack_arena_end(), /*mark_unset=*/true);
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
      materialize_partial_reg_stack_ptrs(state_, meta_, off, sz);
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

}  // namespace karyo::concolic
