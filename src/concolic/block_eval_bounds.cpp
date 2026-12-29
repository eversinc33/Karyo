#include "block_eval_internal.hpp"
#include "eval_walk.hpp"

#include <opcodes.hh>

#include <algorithm>

namespace karyo::concolic::block_eval_detail {

namespace {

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

bool finish_offset_range(__int128 lo, __int128 hi, unsigned bits, int64_t& out_lo, int64_t& out_hi) {
  if (!fits_signed_bits(lo, bits) || !fits_signed_bits(hi, bits) || !in_stack_offset_span(lo, hi)) return false;
  out_lo = static_cast<int64_t>(lo);
  out_hi = static_cast<int64_t>(hi);
  return true;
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
      if (vn.imm != 0 || g.bits(vn.a) < vn.bits) return false;
      int64_t a_lo = 0, a_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
      return finish_offset_range(a_lo, a_hi, vn.bits, out_lo, out_hi);
    }

    case ghidra::CPUI_PIECE: {
      if (vn.imm == 0 || vn.imm > 8 || vn.b == 0) return false;
      const unsigned lo_bits = std::min<unsigned>(static_cast<unsigned>(vn.imm * 8u), vn.bits);
      int64_t h_lo = 0, h_hi = 0, l_lo = 0, l_hi = 0;
      if (lo_bits < vn.bits && (!bound_offset_range(g, vn.a, ptr_bits, h_lo, h_hi, depth + 1, budget) || h_lo < 0))
        return false;
      if (lo_bits <= 12) l_hi = static_cast<int64_t>((uint64_t{1} << lo_bits) - 1u);
      else if (g.bits(vn.b) != lo_bits || !bound_offset_range(g, vn.b, ptr_bits, l_lo, l_hi, depth + 1, budget) ||
               l_lo < 0)
        return false;
      if (lo_bits >= 64 && h_hi > 0) return false;
      const __int128 lo = (lo_bits < 64 ? (static_cast<__int128>(h_lo) << lo_bits) : 0) + l_lo;
      const __int128 hi = (lo_bits < 64 ? (static_cast<__int128>(h_hi) << lo_bits) : 0) + l_hi;
      return finish_offset_range(lo, hi, vn.bits, out_lo, out_hi);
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
      return finish_offset_range(lo, hi, vn.bits, out_lo, out_hi);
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
          return finish_offset_range(a_lo & smask, a_hi & smask, vn.bits, out_lo, out_hi);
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
      return finish_offset_range(lo, hi, vn.bits, out_lo, out_hi);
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
        return finish_offset_range(std::min(p1, p2), std::max(p1, p2), vn.bits, out_lo, out_hi);
      };
      return try_mul(vn.b, vn.a) || try_mul(vn.a, vn.b);
    }

    case ghidra::CPUI_INT_2COMP: {
      int64_t a_lo = 0, a_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
      return finish_offset_range(-static_cast<__int128>(a_hi), -static_cast<__int128>(a_lo), vn.bits, out_lo, out_hi);
    }

    case ghidra::CPUI_INT_NEGATE: {
      int64_t a_lo = 0, a_hi = 0;
      if (!bound_offset_range(g, vn.a, ptr_bits, a_lo, a_hi, depth + 1, budget)) return false;
      return finish_offset_range(-static_cast<__int128>(a_hi) - 1, -static_cast<__int128>(a_lo) - 1, vn.bits, out_lo,
                                 out_hi);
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
      return finish_offset_range(lo, hi, vn.bits, out_lo, out_hi);
    }

    default:
      return false;
  }
}

// Bounds `(v + add_bias) mod 2^vn.bits` as a signed stack offset in `[-kMaxStackBoundSpan, +kMaxStackBoundSpan]`,
// cancelling constant masking keys across `kSelect` arms and `ADD`/`SUB`-const nodes.
bool bound_biased_offset_range(const ValueGraph& g, ValueId v, unsigned ptr_bits, uint64_t add_bias, int64_t& out_lo,
                               int64_t& out_hi, int depth, int& budget) {
  if (depth > kMaxStackBoundDepth || --budget <= 0 || v == 0 || v >= g.size()) return false;
  const ValueGraph::Node& vn = g.node(v);
  if (vn.bits == 0 || vn.bits > 64) return false;
  const uint64_t bias = mask_bits(add_bias, vn.bits);
  if (bias == 0) return bound_offset_range(g, v, ptr_bits, out_lo, out_hi, depth, budget);
  if (auto c = g.constant_of(v)) {
    int64_t sv = 0;
    if (!const_to_signed_delta(mask_bits(*c + bias, vn.bits), vn.bits, sv)) return false;
    out_lo = out_hi = sv;
    return true;
  }
  if (vn.kind != ValueGraph::Kind::Op) return false;
  if (vn.opcode == ValueGraph::kSelect) {
    int64_t t_lo = 0, t_hi = 0, f_lo = 0, f_hi = 0;
    return bound_biased_offset_range(g, vn.a, ptr_bits, bias, t_lo, t_hi, depth + 1, budget) &&
           bound_biased_offset_range(g, vn.b, ptr_bits, bias, f_lo, f_hi, depth + 1, budget) &&
           finish_offset_range(std::min(t_lo, f_lo), std::max(t_hi, f_hi), vn.bits, out_lo, out_hi);
  }
  const auto vopc = static_cast<ghidra::OpCode>(vn.opcode);
  if (vopc == ghidra::CPUI_COPY) {
    return bound_biased_offset_range(g, vn.a, ptr_bits, bias, out_lo, out_hi, depth + 1, budget);
  }
  if (vopc == ghidra::CPUI_INT_ADD) {
    if (auto c = g.constant_of(vn.b)) {
      return bound_biased_offset_range(g, vn.a, ptr_bits, mask_bits(bias + *c, vn.bits), out_lo, out_hi, depth + 1,
                                       budget);
    }
    if (auto c = g.constant_of(vn.a)) {
      return bound_biased_offset_range(g, vn.b, ptr_bits, mask_bits(bias + *c, vn.bits), out_lo, out_hi, depth + 1,
                                       budget);
    }
  } else if (vopc == ghidra::CPUI_INT_SUB) {
    if (auto c = g.constant_of(vn.b)) {
      return bound_biased_offset_range(g, vn.a, ptr_bits, mask_bits(bias - *c, vn.bits), out_lo, out_hi, depth + 1,
                                       budget);
    }
    if (auto c = g.constant_of(vn.a)) {
      int64_t sc = 0, x_lo = 0, x_hi = 0;
      return const_to_signed_delta(mask_bits(*c + bias, vn.bits), vn.bits, sc) &&
             bound_offset_range(g, vn.b, ptr_bits, x_lo, x_hi, depth + 1, budget) &&
             finish_offset_range(static_cast<__int128>(sc) - x_hi, static_cast<__int128>(sc) - x_lo, vn.bits, out_lo,
                                 out_hi);
    }
  }
  int64_t b_delta = 0, v_lo = 0, v_hi = 0;
  return const_to_signed_delta(bias, vn.bits, b_delta) &&
         bound_offset_range(g, v, ptr_bits, v_lo, v_hi, depth + 1, budget) &&
         finish_offset_range(static_cast<__int128>(v_lo) + b_delta, static_cast<__int128>(v_hi) + b_delta, vn.bits,
                             out_lo, out_hi);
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
    if (auto c = g.constant_of(off_id)) {
      const unsigned ob = g.bits(off_id);
      if (ob == 0 || ob > 64) return false;
      const uint64_t m = mask_bits(*c, ob);
      const uint64_t sign = (ob == 64) ? (uint64_t{1} << 63) : (uint64_t{1} << (ob - 1));
      const int64_t sv =
          (ob < 64 && (m & sign)) ? static_cast<int64_t>(m | ~mask_bits(~uint64_t{0}, ob)) : static_cast<int64_t>(m);
      constexpr int64_t kMaxConstShift = 0x200000;
      if (sv < -kMaxConstShift || sv > kMaxConstShift) return false;
      std::vector<std::pair<VA, VA>> shifted;
      if (!shift_by_delta(base_ranges, sv, sv, shifted) || !merge_inclusive_ranges(shifted)) return false;
      out_ranges = std::move(shifted);
      return true;
    }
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
    case ghidra::CPUI_INT_SUB: {
      const bool is_sub = (opc == ghidra::CPUI_INT_SUB);
      if (try_shift(n.a, n.b, is_sub) || (!is_sub && try_shift(n.b, n.a, /*subtract=*/false))) return true;
      auto try_biased_inner = [&](ValueId inner_id, ValueId c_id) -> bool {
        auto c = g.constant_of(c_id);
        if (!c || inner_id == 0 || inner_id >= g.size()) return false;
        const ValueGraph::Node& in = g.node(inner_id);
        if (in.kind != ValueGraph::Kind::Op || in.bits != ptr_bits || in.opcode != ghidra::CPUI_INT_ADD) return false;
        const uint64_t bias = mask_bits(is_sub ? (uint64_t{0} - *c) : *c, ptr_bits);
        auto try_pair = [&](ValueId b_id, ValueId o_id) -> bool {
          std::vector<std::pair<VA, VA>> br;
          int64_t d_lo = 0, d_hi = 0;
          if (!bound_stack_addr_ranges(g, b_id, stack_base_val, stack_base, stack_arena_end, ptr_bits, br, depth + 1,
                                       budget) ||
              !bound_biased_offset_range(g, o_id, ptr_bits, bias, d_lo, d_hi, depth + 1, budget)) {
            return false;
          }
          const __int128 bw_max = static_cast<__int128>(mask_bits(~uint64_t{0}, ptr_bits));
          std::vector<std::pair<VA, VA>> shifted;
          for (const auto& [lo, hi] : br) {
            const __int128 nlo = static_cast<__int128>(lo) + d_lo;
            const __int128 nhi = static_cast<__int128>(hi) + d_hi;
            if (nlo < 0 || nhi > bw_max || nlo > nhi) return false;
            shifted.push_back({static_cast<VA>(nlo), static_cast<VA>(nhi)});
          }
          if (!merge_inclusive_ranges(shifted)) return false;
          out_ranges = std::move(shifted);
          return true;
        };
        return try_pair(in.a, in.b) || try_pair(in.b, in.a);
      };
      return try_biased_inner(n.a, n.b) || (!is_sub && try_biased_inner(n.b, n.a));
    }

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
          for (const auto& [lo, hi] : sub) {
            const VA nlo = lo & m;
            const VA nhi = hi & m;
            if (nlo > nhi) return false;
            aligned.push_back({nlo, nhi});
          }
        } else {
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

}  // namespace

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

}  // namespace karyo::concolic::block_eval_detail
