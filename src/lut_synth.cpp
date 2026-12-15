#include <karyo/lut_synth.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <tuple>
#include <utility>

namespace karyo::lut {

namespace {

bool eval_cmp(CmpPred pred, unsigned bits, uint64_t a, uint64_t b) {
  if (bits == 0 || bits > 64) return false;
  const uint64_t mask = low_mask(bits);
  a &= mask;
  b &= mask;
  auto to_signed = [&](uint64_t v) -> int64_t {
    if (bits >= 64) return static_cast<int64_t>(v);
    const uint64_t sign_bit = uint64_t{1} << (bits - 1u);
    if (v & sign_bit) v |= ~mask;
    return static_cast<int64_t>(v);
  };
  switch (pred) {
    case CmpPred::Eq:
      return a == b;
    case CmpPred::Ne:
      return a != b;
    case CmpPred::ULt:
      return a < b;
    case CmpPred::ULe:
      return a <= b;
    case CmpPred::UGt:
      return a > b;
    case CmpPred::UGe:
      return a >= b;
    case CmpPred::SLt:
      return to_signed(a) < to_signed(b);
    case CmpPred::SLe:
      return to_signed(a) <= to_signed(b);
    case CmpPred::SGt:
      return to_signed(a) > to_signed(b);
    case CmpPred::SGe:
      return to_signed(a) >= to_signed(b);
  }
  return false;
}

class ExprBuilder {
 public:
  uint32_t add_node(ExprNode n) {
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(n);
    return id;
  }

  uint32_t c(unsigned bits, uint64_t val) {
    ExprNode n;
    n.kind = ExprNode::Kind::Const;
    n.bits = bits;
    n.imm = val & low_mask(bits);
    return add_node(n);
  }

  uint32_t input(uint64_t idx, unsigned bits) {
    ExprNode n;
    n.kind = ExprNode::Kind::Input;
    n.bits = bits;
    n.imm = idx;
    return add_node(n);
  }

  uint32_t bin(ExprNode::Kind k, unsigned bits, uint32_t a, uint32_t b) {
    ExprNode n;
    n.kind = k;
    n.bits = bits;
    n.a = a;
    n.b = b;
    return add_node(n);
  }

  uint32_t un(ExprNode::Kind k, unsigned bits, uint32_t a) {
    ExprNode n;
    n.kind = k;
    n.bits = bits;
    n.a = a;
    return add_node(n);
  }

  uint32_t icmp(CmpPred pred, uint32_t a, uint32_t b) {
    ExprNode n;
    n.kind = ExprNode::Kind::ICmp;
    n.bits = 1;
    n.a = a;
    n.b = b;
    n.pred = pred;
    return add_node(n);
  }

  uint32_t select(unsigned bits, uint32_t cond, uint32_t t, uint32_t f) {
    ExprNode n;
    n.kind = ExprNode::Kind::Select;
    n.bits = bits;
    n.a = cond;
    n.b = t;
    n.c = f;
    return add_node(n);
  }

  uint32_t resize_u(uint32_t v, unsigned cur_bits, unsigned dst_bits) {
    if (cur_bits == dst_bits) return v;
    return (cur_bits < dst_bits) ? un(ExprNode::Kind::ZExt, dst_bits, v) : un(ExprNode::Kind::Trunc, dst_bits, v);
  }

  uint32_t widen_with_const_hi(uint32_t core, unsigned core_bits, unsigned out_bits, uint64_t hi_bits) {
    uint32_t res = resize_u(core, core_bits, out_bits);
    const uint64_t hi_mask = low_mask(out_bits) & ~low_mask(core_bits);
    if ((hi_bits & hi_mask) != 0) {
      res = bin(ExprNode::Kind::Or, out_bits, res, c(out_bits, hi_bits & hi_mask));
    }
    return res;
  }

  uint32_t emit_bool_2(uint8_t tt4, unsigned bits, uint32_t a, uint32_t b) {
    switch (tt4 & 0xFu) {
      case 0x0:
        return c(bits, 0);
      case 0x1:  // ~(a | b)
        return un(ExprNode::Kind::Not, bits, bin(ExprNode::Kind::Or, bits, a, b));
      case 0x2:  // ~a & b
        return bin(ExprNode::Kind::And, bits, un(ExprNode::Kind::Not, bits, a), b);
      case 0x3:  // ~a
        return un(ExprNode::Kind::Not, bits, a);
      case 0x4:  // a & ~b
        return bin(ExprNode::Kind::And, bits, a, un(ExprNode::Kind::Not, bits, b));
      case 0x5:  // ~b
        return un(ExprNode::Kind::Not, bits, b);
      case 0x6:  // a ^ b
        return bin(ExprNode::Kind::Xor, bits, a, b);
      case 0x7:  // ~(a & b)
        return un(ExprNode::Kind::Not, bits, bin(ExprNode::Kind::And, bits, a, b));
      case 0x8:  // a & b
        return bin(ExprNode::Kind::And, bits, a, b);
      case 0x9:  // ~(a ^ b)
        return un(ExprNode::Kind::Not, bits, bin(ExprNode::Kind::Xor, bits, a, b));
      case 0xA:  // b
        return b;
      case 0xB:  // ~a | b
        return bin(ExprNode::Kind::Or, bits, un(ExprNode::Kind::Not, bits, a), b);
      case 0xC:  // a
        return a;
      case 0xD:  // a | ~b
        return bin(ExprNode::Kind::Or, bits, a, un(ExprNode::Kind::Not, bits, b));
      case 0xE:  // a | b
        return bin(ExprNode::Kind::Or, bits, a, b);
      case 0xF:
        return c(bits, low_mask(bits));
      default:
        return c(bits, 0);
    }
  }

  /// Emits an exact affine combination `sum_i (coeffs[i] * (inputs[i] & masks[i])) + c0` at
  /// `width_bits`, canonicalizing `(-1) * zext(x_d) + (mask_d + r)` into `zext(~x_d) + r` when
  /// `masks[i]` covers the full `d`-bit slice and `width_bits > d`.
  uint32_t emit_affine(const std::vector<LutDomain>& domains, const std::vector<uint64_t>& coeffs,
                       const std::vector<uint64_t>& masks, uint64_t c0, unsigned width_bits) {
    const uint64_t wmask = low_mask(width_bits);
    uint64_t rem_c0 = c0 & wmask;

    std::vector<uint32_t> pos_terms;
    std::vector<uint32_t> neg_terms;
    for (size_t i = 0; i < domains.size(); ++i) {
      const uint64_t k = coeffs[i] & wmask;
      if (k == 0) continue;
      const LutDomain& in = domains[i];
      const uint64_t full_in = low_mask(in.width);
      const bool is_masked = (masks[i] & full_in) != full_in;
      if (!is_masked && k == wmask && in.is_full_slice && in.width < width_bits && rem_c0 >= full_in) {
        const uint32_t not_d = un(ExprNode::Kind::Not, in.width, input(i, in.width));
        pos_terms.push_back(un(ExprNode::Kind::ZExt, width_bits, not_d));
        rem_c0 -= full_in;
        continue;
      }
      uint32_t xv = input(i, width_bits);
      if (is_masked) xv = bin(ExprNode::Kind::And, width_bits, xv, c(width_bits, masks[i] & full_in));
      if (k == 1) {
        pos_terms.push_back(xv);
      } else if (k == wmask) {
        neg_terms.push_back(xv);
      } else {
        pos_terms.push_back(bin(ExprNode::Kind::Mul, width_bits, xv, c(width_bits, k)));
      }
    }

    std::optional<uint32_t> res;
    for (uint32_t t : pos_terms) {
      res = res ? bin(ExprNode::Kind::Add, width_bits, *res, t) : t;
    }
    for (uint32_t t : neg_terms) {
      res = res ? bin(ExprNode::Kind::Sub, width_bits, *res, t) : un(ExprNode::Kind::Neg, width_bits, t);
    }
    if (!res) return c(width_bits, rem_c0);
    if (rem_c0 != 0) res = bin(ExprNode::Kind::Add, width_bits, *res, c(width_bits, rem_c0));
    return *res;
  }

  /// Embeds a sub-expression `sub` whose `Input` indices are remapped via `sub_to_parent`,
  /// optionally substituting `override_axis` with an existing node `override_node` of width
  /// `override_bits`.
  uint32_t splice(const Expr& sub, const std::vector<uint64_t>& sub_to_parent,
                  std::optional<size_t> override_axis = std::nullopt, uint32_t override_node = 0,
                  unsigned override_bits = 0) {
    std::vector<uint32_t> id_map(sub.nodes.size(), 0);
    nodes_.reserve(nodes_.size() + sub.nodes.size());
    for (size_t k = 0; k < sub.nodes.size(); ++k) {
      ExprNode n = sub.nodes[k];
      switch (n.kind) {
        case ExprNode::Kind::Const:
          id_map[k] = add_node(n);
          break;
        case ExprNode::Kind::Input:
          if (override_axis && static_cast<size_t>(n.imm) == *override_axis) {
            id_map[k] = resize_u(override_node, override_bits, n.bits);
          } else {
            n.imm = sub_to_parent[static_cast<size_t>(n.imm)];
            id_map[k] = add_node(n);
          }
          break;
        case ExprNode::Kind::Neg:
        case ExprNode::Kind::Not:
        case ExprNode::Kind::ZExt:
        case ExprNode::Kind::Trunc:
          n.a = id_map[n.a];
          id_map[k] = add_node(n);
          break;
        case ExprNode::Kind::Add:
        case ExprNode::Kind::Sub:
        case ExprNode::Kind::Mul:
        case ExprNode::Kind::And:
        case ExprNode::Kind::Or:
        case ExprNode::Kind::Xor:
        case ExprNode::Kind::Shl:
        case ExprNode::Kind::LShr:
        case ExprNode::Kind::ICmp:
          n.a = id_map[n.a];
          n.b = id_map[n.b];
          id_map[k] = add_node(n);
          break;
        case ExprNode::Kind::Select:
          n.a = id_map[n.a];
          n.b = id_map[n.b];
          n.c = id_map[n.c];
          id_map[k] = add_node(n);
          break;
      }
    }
    return id_map[sub.root];
  }

  Expr finish(uint32_t root) { return Expr{std::move(nodes_), root}; }

 private:
  std::vector<ExprNode> nodes_;
};

std::optional<Expr> synthesize_internal(const LutSpec& spec);

struct AxisLayout {
  uint64_t outer_count = 1;
  uint64_t axis_size = 0;
  uint64_t inner_stride = 1;
  uint64_t block_stride = 0;
};

/// Validates that `spec.values.size()` equals the exact overflow-free Cartesian product of
/// `spec.inputs`, returning that product (or `std::nullopt` on invalid/overflowing specs).
std::optional<uint64_t> checked_total_size(const LutSpec& spec) {
  if (spec.out_bits == 0 || spec.out_bits > 64 || spec.values.empty()) return std::nullopt;
  uint64_t total = 1;
  for (const LutDomain& in : spec.inputs) {
    const uint64_t sz = in.domain_size();
    if (sz == 0 || total > spec.values.size() / sz) return std::nullopt;
    total *= sz;
  }
  if (spec.values.size() != total) return std::nullopt;
  return total;
}

/// Computes overflow-checked row-major strides around axis `ax` of `spec`.
std::optional<AxisLayout> compute_axis_layout(const LutSpec& spec, size_t ax) {
  if (ax >= spec.inputs.size() || !checked_total_size(spec)) return std::nullopt;
  AxisLayout out;
  out.axis_size = spec.inputs[ax].domain_size();
  for (size_t i = ax + 1; i < spec.inputs.size(); ++i) {
    const uint64_t d = spec.inputs[i].domain_size();
    if (d == 0 || out.inner_stride > spec.values.size() / d) return std::nullopt;
    out.inner_stride *= d;
  }
  for (size_t i = 0; i < ax; ++i) {
    const uint64_t d = spec.inputs[i].domain_size();
    if (d == 0 || out.outer_count > spec.values.size() / d) return std::nullopt;
    out.outer_count *= d;
  }
  if (out.axis_size == 0 || out.axis_size > spec.values.size() / out.inner_stride) return std::nullopt;
  out.block_stride = out.axis_size * out.inner_stride;
  if (out.block_stride == 0 || out.outer_count > spec.values.size() / out.block_stride ||
      out.outer_count * out.block_stride != spec.values.size()) {
    return std::nullopt;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Dimension-agnostic (1D/2D/3D) structural synthesizers
// ---------------------------------------------------------------------------

/// Eliminates any input axis that has no effect on the output (`num_classes == 1`).
std::optional<Expr> try_drop_degenerate_axis(const LutSpec& spec) {
  const size_t ndim = spec.inputs.size();
  if (ndim < 2) return std::nullopt;
  for (size_t ax = 0; ax < ndim; ++ax) {
    const StatePartition part = partition_state_axis(spec, ax);
    if (part.num_classes != 1) continue;
    const LutSpec red = project_state_axis(spec, ax, part);
    std::vector<uint64_t> map;
    map.reserve(ndim - 1);
    for (size_t k = 0; k < ndim; ++k) {
      if (k != ax) map.push_back(k);
    }
    if (auto sub = synthesize_internal(red)) {
      ExprBuilder B;
      return B.finish(B.splice(*sub, map));
    }
  }
  return std::nullopt;
}

/// Unified N-D (`1..4` full-slice inputs) affine synthesizer covering:
///   (a) full-width `sum(k_i * x_i) + c0 (mod 2^out_bits)`,
///   (b) narrow `d`-bit affine + aligned constant upper bits or wrap-safe base offset (`out_bits > d`), and
///   (c) masked-operand `sum(k_i * (x_i & m_i)) + c0 (mod 2^out_bits)`.
std::optional<Expr> try_synthesize_affine_nd(const LutSpec& spec) {
  const size_t ndim = spec.inputs.size();
  if (ndim == 0 || ndim > kMaxLutInputs) return std::nullopt;

  std::array<uint64_t, kMaxLutInputs> dims{};
  std::array<uint64_t, kMaxLutInputs> strides{};
  dims.fill(1);
  strides.fill(1);
  unsigned max_w = 0;
  for (size_t i = 0; i < ndim; ++i) {
    const LutDomain& in = spec.inputs[i];
    if (!in.is_dense_full_slice()) return std::nullopt;
    dims[i] = in.domain_size();
    if (dims[i] < 2) return std::nullopt;
    max_w = std::max(max_w, in.width);
  }
  uint64_t total = 1;
  for (size_t i = ndim; i > 0; --i) {
    strides[i - 1] = total;
    if (dims[i - 1] == 0 || total > spec.values.size() / dims[i - 1]) return std::nullopt;
    total *= dims[i - 1];
  }
  if (spec.values.size() != total) return std::nullopt;

  const uint64_t out_mask = low_mask(spec.out_bits);
  const uint64_t c0 = spec.values[0];
  auto check_affine = [&](const std::vector<uint64_t>& ks, const std::vector<uint64_t>& masks, uint64_t base_c0,
                          uint64_t mod_mask, uint64_t hi_mask, uint64_t hi_bits) -> bool {
    for (uint64_t flat = 0; flat < total; ++flat) {
      const uint64_t v = spec.values[static_cast<size_t>(flat)];
      if (hi_mask != 0 && (v & hi_mask) != hi_bits) return false;
      uint64_t sum = base_c0;
      uint64_t rem = flat;
      for (size_t i = 0; i < ndim; ++i) {
        const uint64_t coord = rem / strides[i];
        rem %= strides[i];
        sum += ks[i] * (coord & masks[i]);
      }
      if ((sum & mod_mask) != (v & mod_mask)) return false;
    }
    return true;
  };

  std::vector<uint64_t> full_masks(ndim);
  std::vector<uint64_t> ks(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    full_masks[i] = low_mask(spec.inputs[i].width);
    ks[i] = (spec.values[static_cast<size_t>(strides[i])] - c0) & out_mask;
  }

  // (a) Full-width exact affine.
  if (check_affine(ks, full_masks, c0, out_mask, 0, 0)) {
    ExprBuilder B;
    return B.finish(B.emit_affine(spec.inputs, ks, full_masks, c0, spec.out_bits));
  }

  // (b) Narrow `max_w`-bit affine + constant upper bits or wrap-safe base offset (`out_bits > max_w`).
  if (spec.out_bits > max_w) {
    const uint64_t d_mask = low_mask(max_w);
    const uint64_t hi_mask = out_mask & ~d_mask;
    const uint64_t hi_bits = c0 & hi_mask;
    const uint64_t c0_d = c0 & d_mask;
    std::vector<uint64_t> ks_d(ndim);
    for (size_t i = 0; i < ndim; ++i) {
      ks_d[i] = (spec.values[static_cast<size_t>(strides[i])] - c0_d) & d_mask;
    }
    if (check_affine(ks_d, full_masks, c0_d, d_mask, hi_mask, hi_bits)) {
      ExprBuilder B;
      const uint32_t core = B.emit_affine(spec.inputs, ks_d, full_masks, c0_d, max_w);
      return B.finish(B.widen_with_const_hi(core, max_w, spec.out_bits, hi_bits));
    }

    // Wrap-safe unaligned base offset: `((sum(k_i * x_i) + c0_d) & d_mask) + c_base (mod 2^out_bits)`.
    // Because `2^out_bits >= 2 * 2^max_w`, any valid arc of length `<= 2^max_w` leaves a unique
    // maximum circular gap among sorted unique output values.
    std::vector<uint64_t> uniq;
    uniq.reserve(spec.values.size());
    for (uint64_t v : spec.values)
      uniq.push_back(v & out_mask);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    if (uniq.size() >= 2 && uniq.size() <= (uint64_t{1} << max_w)) {
      size_t g_max = 0;
      uint64_t max_gap = 0;
      for (size_t g = 0; g < uniq.size(); ++g) {
        const uint64_t nxt = uniq[(g + 1) % uniq.size()];
        const uint64_t gap = (nxt - uniq[g]) & out_mask;
        if (gap > max_gap) {
          max_gap = gap;
          g_max = g;
        }
      }
      const uint64_t c_base = uniq[(g_max + 1) % uniq.size()];
      bool fits_arc = (c_base != 0);
      for (uint64_t v : uniq) {
        if (((v - c_base) & out_mask) > d_mask) {
          fits_arc = false;
          break;
        }
      }
      if (fits_arc) {
        const uint64_t shifted_c0 = (c0 - c_base) & d_mask;
        for (size_t i = 0; i < ndim; ++i) {
          ks_d[i] = (spec.values[static_cast<size_t>(strides[i])] - c0) & d_mask;
        }
        bool ok_offset = true;
        for (uint64_t flat = 0; flat < total; ++flat) {
          uint64_t sum_d = shifted_c0;
          uint64_t rem = flat;
          for (size_t i = 0; i < ndim; ++i) {
            const uint64_t coord = rem / strides[i];
            rem %= strides[i];
            sum_d += ks_d[i] * coord;
          }
          const uint64_t expect = ((sum_d & d_mask) + c_base) & out_mask;
          if (expect != (spec.values[static_cast<size_t>(flat)] & out_mask)) {
            ok_offset = false;
            break;
          }
        }
        if (ok_offset) {
          ExprBuilder B;
          const uint32_t core = B.emit_affine(spec.inputs, ks_d, full_masks, shifted_c0, max_w);
          const uint32_t wide = B.un(ExprNode::Kind::ZExt, spec.out_bits, core);
          return B.finish(B.bin(ExprNode::Kind::Add, spec.out_bits, wide, B.c(spec.out_bits, c_base)));
        }
      }
    }
  }

  // (c) Masked-operand full-width affine `sum(k_i * (x_i & m_i)) + c0`.
  std::vector<uint64_t> masks(ndim, 0);
  bool any_strict_mask = false;
  for (size_t i = 0; i < ndim; ++i) {
    for (unsigned j = 0; j < spec.inputs[i].width; ++j) {
      const uint64_t idx = (uint64_t{1} << j) * strides[i];
      if (spec.values[static_cast<size_t>(idx)] != c0) masks[i] |= (uint64_t{1} << j);
    }
    if (masks[i] == 0) return std::nullopt;
    if (masks[i] != full_masks[i]) any_strict_mask = true;
  }
  if (!any_strict_mask) return std::nullopt;

  std::array<std::array<uint64_t, 2>, kMaxLutInputs> cand_ks{};
  for (size_t i = 0; i < ndim; ++i) {
    const unsigned j0 = static_cast<unsigned>(std::countr_zero(masks[i]));
    const uint64_t delta = (spec.values[static_cast<size_t>((uint64_t{1} << j0) * strides[i])] - c0) & out_mask;
    if ((delta & low_mask(j0)) != 0) return std::nullopt;
    cand_ks[i][0] = (delta >> j0) & out_mask;
    cand_ks[i][1] = (0u - (((0u - delta) & out_mask) >> j0)) & out_mask;
  }
  const unsigned combos = 1u << ndim;
  for (unsigned bits = 0; bits < combos; ++bits) {
    bool zero_k = false;
    for (size_t i = 0; i < ndim; ++i) {
      ks[i] = cand_ks[i][(bits >> i) & 1u];
      if (ks[i] == 0) zero_k = true;
    }
    if (zero_k) continue;
    if (check_affine(ks, masks, c0, out_mask, 0, 0)) {
      ExprBuilder B;
      return B.finish(B.emit_affine(spec.inputs, ks, masks, c0, spec.out_bits));
    }
  }
  return std::nullopt;
}

/// Small-domain Shannon decomposition (`select` chain over axis `ax` with `2..max_vals` entries),
/// deduplicating identical `(ndim - 1)`-dimensional slices.
std::optional<Expr> try_shannon_axis_nd(const LutSpec& spec, size_t ax, uint64_t max_vals) {
  const size_t ndim = spec.inputs.size();
  if (ndim < 2 || ax >= ndim) return std::nullopt;
  const auto lay = compute_axis_layout(spec, ax);
  if (!lay) return std::nullopt;
  const LutDomain& flag_in = spec.inputs[ax];
  const uint64_t nf = lay->axis_size;
  if (nf < 2 || nf > max_vals) return std::nullopt;

  const uint64_t inner_stride = lay->inner_stride;
  const uint64_t outer_count = lay->outer_count;
  const uint64_t block_stride = lay->block_stride;
  const uint64_t slice_sz = outer_count * inner_stride;

  std::vector<uint64_t> other_axes;
  other_axes.reserve(ndim - 1);
  for (size_t i = 0; i < ndim; ++i) {
    if (i != ax) other_axes.push_back(i);
  }

  std::vector<std::vector<uint64_t>> uniq_slices;
  std::vector<uint64_t> slice_group(static_cast<size_t>(nf), 0);
  std::vector<uint64_t> group_counts;
  for (uint64_t fi = 0; fi < nf; ++fi) {
    std::vector<uint64_t> sl;
    sl.reserve(static_cast<size_t>(slice_sz));
    for (uint64_t o = 0; o < outer_count; ++o) {
      const size_t base = static_cast<size_t>(o * block_stride + fi * inner_stride);
      for (uint64_t k = 0; k < inner_stride; ++k) {
        sl.push_back(spec.values[base + static_cast<size_t>(k)]);
      }
    }
    int found = -1;
    for (size_t g = 0; g < uniq_slices.size(); ++g) {
      if (uniq_slices[g] == sl) {
        found = static_cast<int>(g);
        break;
      }
    }
    if (found < 0) {
      found = static_cast<int>(uniq_slices.size());
      uniq_slices.push_back(std::move(sl));
      group_counts.push_back(0);
    }
    slice_group[static_cast<size_t>(fi)] = static_cast<uint64_t>(found);
    ++group_counts[static_cast<size_t>(found)];
  }

  std::vector<Expr> group_exprs;
  group_exprs.reserve(uniq_slices.size());
  for (size_t g = 0; g < uniq_slices.size(); ++g) {
    LutSpec sub;
    sub.out_bits = spec.out_bits;
    for (uint64_t oa : other_axes)
      sub.inputs.push_back(spec.inputs[static_cast<size_t>(oa)]);
    sub.values = uniq_slices[g];
    auto sg = synthesize_internal(sub);
    if (!sg) return std::nullopt;
    group_exprs.push_back(std::move(*sg));
  }

  ExprBuilder SB;
  std::vector<uint32_t> group_roots(group_exprs.size(), 0);
  for (size_t g = 0; g < group_exprs.size(); ++g) {
    group_roots[g] = SB.splice(group_exprs[g], other_axes);
  }
  if (uniq_slices.size() == 1) return SB.finish(group_roots[0]);

  if (nf == 2) {
    uint32_t cond = 0;
    if (flag_in.is_dense_full_slice() && flag_in.width == 1) {
      cond = SB.input(ax, 1);
    } else {
      const uint32_t fv = SB.input(ax, flag_in.width);
      cond = SB.icmp(CmpPred::Eq, fv, SB.c(flag_in.width, flag_in.domain_val(1)));
    }
    return SB.finish(SB.select(spec.out_bits, cond, group_roots[slice_group[1]], group_roots[slice_group[0]]));
  }

  size_t def_g = 0;
  for (size_t g = 1; g < group_counts.size(); ++g) {
    if (group_counts[g] > group_counts[def_g]) def_g = g;
  }
  const uint32_t fv = SB.input(ax, flag_in.width);
  uint32_t acc = group_roots[def_g];
  for (uint64_t fi = 0; fi < nf; ++fi) {
    if (slice_group[static_cast<size_t>(fi)] == def_g) continue;
    const uint32_t eq = SB.icmp(CmpPred::Eq, fv, SB.c(flag_in.width, flag_in.domain_val(fi)));
    acc = SB.select(spec.out_bits, eq, group_roots[slice_group[static_cast<size_t>(fi)]], acc);
  }
  return SB.finish(acc);
}

/// Myhill-Nerode quotient factorization for 2D/3D tables: if an axis with >4 entries collapses to
/// 2..4 behavioral equivalence classes whose class index is itself 1D-synthesizable, factor it.
std::optional<Expr> try_quotient_nd(const LutSpec& spec) {
  const size_t ndim = spec.inputs.size();
  if (ndim < 2) return std::nullopt;
  std::vector<size_t> order(ndim);
  for (size_t i = 0; i < ndim; ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return spec.inputs[a].domain_size() < spec.inputs[b].domain_size(); });
  std::vector<uint64_t> id_map(ndim);
  for (size_t i = 0; i < ndim; ++i)
    id_map[i] = i;

  for (size_t ax : order) {
    if (spec.inputs[ax].domain_size() <= 4) continue;
    const StatePartition part = partition_state_axis(spec, ax);
    if (part.num_classes < 2 || part.num_classes > 4) continue;
    const unsigned cls_bits = std::max(1u, static_cast<unsigned>(std::bit_width(part.num_classes - 1u)));
    LutSpec cls_spec;
    cls_spec.out_bits = cls_bits;
    cls_spec.inputs.push_back(spec.inputs[ax]);
    cls_spec.values.assign(part.idx_to_class.begin(), part.idx_to_class.end());
    auto cls_expr = synthesize_internal(cls_spec);
    if (!cls_expr) continue;
    const LutSpec proj = project_state_axis(spec, ax, part);
    if (auto proj_expr = synthesize_internal(proj)) {
      ExprBuilder QB;
      const uint32_t cls_root = QB.splice(*cls_expr, {ax});
      const uint32_t root = QB.splice(*proj_expr, id_map, ax, cls_root, cls_bits);
      return QB.finish(root);
    }
  }
  return std::nullopt;
}

std::optional<Expr> try_shannon_or_quotient_nd(const LutSpec& spec) {
  const size_t ndim = spec.inputs.size();
  std::vector<size_t> order(ndim);
  for (size_t i = 0; i < ndim; ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return spec.inputs[a].domain_size() < spec.inputs[b].domain_size(); });
  for (size_t ax : order) {
    if (auto v = try_shannon_axis_nd(spec, ax, 4)) return v;
  }
  return try_quotient_nd(spec);
}

// ---------------------------------------------------------------------------
// 1D / 2D / 3D algebraic & Boolean synthesizers
// ---------------------------------------------------------------------------

std::optional<Expr> synthesize_1d(const LutSpec& spec) {
  const LutDomain& in = spec.inputs[0];
  const bool is_sparse = !in.sparse_vals.empty();
  const uint64_t n = in.domain_size();
  const uint64_t out_mask = low_mask(spec.out_bits);
  if (n == 0 || spec.values.size() != n) return std::nullopt;
  const uint64_t lo = in.domain_val(0);
  const uint64_t hi = in.domain_val(n - 1);

  ExprBuilder B;

  // 1. Constant table.
  const uint64_t first = spec.values[0];
  if (std::all_of(spec.values.begin(), spec.values.end(), [&](uint64_t v) { return v == first; })) {
    return B.finish(B.c(spec.out_bits, first));
  }

  // 2. Full bit-slice affine (full/narrow/masked) and unary bitwise `(x & keep) ^ inv | set1`.
  if (auto aff = try_synthesize_affine_nd(spec)) return aff;
  if (in.is_dense_full_slice() && n >= 2) {
    const unsigned d = in.width;
    const uint64_t c_xor = spec.values[0];
    bool is_xor = true;
    for (uint64_t x = 0; x < n; ++x) {
      if (((x ^ c_xor) & out_mask) != spec.values[static_cast<size_t>(x)]) {
        is_xor = false;
        break;
      }
    }
    if (is_xor) {
      return B.finish(B.bin(ExprNode::Kind::Xor, spec.out_bits, B.input(0, spec.out_bits), B.c(spec.out_bits, c_xor)));
    }

    uint64_t copy_mask = 0;
    uint64_t inv_mask = 0;
    uint64_t set1_mask = 0;
    bool bit_indep = true;
    for (unsigned j = 0; j < spec.out_bits; ++j) {
      bool all_zero = true, all_one = true, eq_xj = (j < d), eq_nxj = (j < d);
      for (uint64_t x = 0; x < n; ++x) {
        const bool out_b = ((spec.values[static_cast<size_t>(x)] >> j) & 1u) != 0;
        const bool in_b = (j < d) && (((x >> j) & 1u) != 0);
        if (out_b) all_zero = false;
        if (!out_b) all_one = false;
        if (eq_xj && out_b != in_b) eq_xj = false;
        if (eq_nxj && out_b == in_b) eq_nxj = false;
      }
      if (all_zero) continue;
      if (all_one) {
        set1_mask |= (uint64_t{1} << j);
      } else if (eq_xj) {
        copy_mask |= (uint64_t{1} << j);
      } else if (eq_nxj) {
        inv_mask |= (uint64_t{1} << j);
      } else {
        bit_indep = false;
        break;
      }
    }
    if (bit_indep) {
      const uint32_t xv = B.input(0, spec.out_bits);
      const uint64_t keep = copy_mask | inv_mask;
      uint32_t res =
          (keep == low_mask(d)) ? xv : B.bin(ExprNode::Kind::And, spec.out_bits, xv, B.c(spec.out_bits, keep));
      if (inv_mask != 0) res = B.bin(ExprNode::Kind::Xor, spec.out_bits, res, B.c(spec.out_bits, inv_mask));
      if (set1_mask != 0) res = B.bin(ExprNode::Kind::Or, spec.out_bits, res, B.c(spec.out_bits, set1_mask));
      return B.finish(res);
    }
  }

  // 3. Unique-value collection for 2-value predicates (`icmp` / bit-mask) or small select trees.
  std::vector<std::pair<uint64_t, uint64_t>> val_counts;
  for (uint64_t v : spec.values) {
    bool found = false;
    for (auto& [val, cnt] : val_counts) {
      if (val == v) {
        ++cnt;
        found = true;
        break;
      }
    }
    if (!found) {
      if (val_counts.size() >= 8) {
        val_counts.clear();
        break;
      }
      val_counts.emplace_back(v, 1u);
    }
  }

  const unsigned cmp_bits = in.width;

  if (val_counts.size() == 2) {
    uint64_t v0 = val_counts[0].first;
    uint64_t v1 = val_counts[1].first;
    if (v0 == 1 && v1 == 0) std::swap(v0, v1);

    // 3a. Single `icmp` predicate on `x` against a transition point `t`.
    std::vector<uint64_t> transitions{lo, hi};
    for (uint64_t i = 1; i < n; ++i) {
      if (spec.values[static_cast<size_t>(i)] != spec.values[static_cast<size_t>(i - 1)]) {
        transitions.push_back(in.domain_val(i));
        if (transitions.size() >= 8) break;
      }
    }
    static constexpr std::array<CmpPred, 10> kPreds = {
        CmpPred::Eq,  CmpPred::Ne,  CmpPred::ULt, CmpPred::ULe, CmpPred::UGt,
        CmpPred::UGe, CmpPred::SLt, CmpPred::SLe, CmpPred::SGt, CmpPred::SGe,
    };
    for (uint64_t t : transitions) {
      for (CmpPred pred : kPreds) {
        bool ok = true;
        for (uint64_t i = 0; i < n; ++i) {
          const bool c = eval_cmp(pred, cmp_bits, in.domain_val(i), t);
          if ((c ? v1 : v0) != spec.values[static_cast<size_t>(i)]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          const uint32_t cmp = B.icmp(pred, B.input(0, cmp_bits), B.c(cmp_bits, t));
          if (v1 == 1 && v0 == 0 && spec.out_bits == 1) return B.finish(cmp);
          if (v1 == 1 && v0 == 0) return B.finish(B.un(ExprNode::Kind::ZExt, spec.out_bits, cmp));
          return B.finish(B.select(spec.out_bits, cmp, B.c(spec.out_bits, v1), B.c(spec.out_bits, v0)));
        }
      }
    }

    // 3b. Single bit-mask test `(x & mask) == 0`.
    if (in.is_dense_full_slice()) {
      uint64_t zero_for_v1 = low_mask(in.width);
      uint64_t zero_for_v0 = low_mask(in.width);
      for (uint64_t i = 0; i < n; ++i) {
        const uint64_t x = in.domain_val(i);
        if (spec.values[static_cast<size_t>(i)] == v1) zero_for_v1 &= ~x;
        else zero_for_v0 &= ~x;
      }
      for (auto [mask, match_val, other_val] :
           {std::make_tuple(zero_for_v1, v1, v0), std::make_tuple(zero_for_v0, v0, v1)}) {
        if (mask == 0) continue;
        bool ok = true;
        for (uint64_t i = 0; i < n; ++i) {
          if ((((in.domain_val(i) & mask) == 0) ? match_val : other_val) != spec.values[static_cast<size_t>(i)]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          const uint32_t masked = B.bin(ExprNode::Kind::And, cmp_bits, B.input(0, cmp_bits), B.c(cmp_bits, mask));
          const uint32_t cmp = B.icmp(CmpPred::Eq, masked, B.c(cmp_bits, 0));
          if (match_val == 1 && other_val == 0 && spec.out_bits == 1) return B.finish(cmp);
          if (match_val == 0 && other_val == 1 && spec.out_bits == 1) {
            return B.finish(B.icmp(CmpPred::Ne, masked, B.c(cmp_bits, 0)));
          }
          return B.finish(B.select(spec.out_bits, cmp, B.c(spec.out_bits, match_val), B.c(spec.out_bits, other_val)));
        }
      }
    }
  }

  // 3c. Piecewise-constant step function with 2..4 contiguous runs over `[lo, hi]`.
  if (!is_sparse) {
    struct Run {
      uint64_t start;
      uint64_t end;
      uint64_t val;
    };
    std::vector<Run> runs;
    for (uint64_t i = 0; i < n; ++i) {
      const uint64_t xv_i = in.domain_val(i);
      const uint64_t v = spec.values[static_cast<size_t>(i)];
      if (!runs.empty() && runs.back().val == v) {
        runs.back().end = xv_i;
      } else {
        runs.push_back({xv_i, xv_i, v});
        if (runs.size() > 4) break;
      }
    }
    if (runs.size() >= 2 && runs.size() <= 4) {
      const uint32_t xv = B.input(0, cmp_bits);
      uint32_t acc = B.c(spec.out_bits, runs.back().val);
      for (int ri = static_cast<int>(runs.size()) - 2; ri >= 0; --ri) {
        const Run& r = runs[static_cast<size_t>(ri)];
        const uint32_t cond = (r.start == r.end) ? B.icmp(CmpPred::Eq, xv, B.c(cmp_bits, r.start))
                                                 : B.icmp(CmpPred::ULe, xv, B.c(cmp_bits, r.end));
        acc = B.select(spec.out_bits, cond, B.c(spec.out_bits, r.val), acc);
      }
      return B.finish(acc);
    }
  }

  // 4. Small decision-tree (`select` chain) when there are at most 4 non-default entries.
  if (!val_counts.empty()) {
    auto maj_it = std::max_element(val_counts.begin(), val_counts.end(),
                                   [](const auto& a, const auto& b) { return a.second < b.second; });
    const uint64_t def_val = maj_it->first;
    const uint64_t non_def = n - maj_it->second;
    if (non_def >= 1 && non_def <= 4) {
      const uint32_t xv = B.input(0, cmp_bits);
      uint32_t acc = B.c(spec.out_bits, def_val);
      for (uint64_t i = 0; i < n; ++i) {
        const uint64_t v = spec.values[static_cast<size_t>(i)];
        if (v == def_val) continue;
        const uint32_t eq = B.icmp(CmpPred::Eq, xv, B.c(cmp_bits, in.domain_val(i)));
        acc = B.select(spec.out_bits, eq, B.c(spec.out_bits, v), acc);
      }
      return B.finish(acc);
    }
  }

  return std::nullopt;
}

std::optional<Expr> synthesize_2d(const LutSpec& spec) {
  if (!checked_total_size(spec)) return std::nullopt;
  const LutDomain& in_a = spec.inputs[0];
  const LutDomain& in_b = spec.inputs[1];
  const uint64_t na = in_a.domain_size();
  const uint64_t nb = in_b.domain_size();
  const uint64_t out_mask = low_mask(spec.out_bits);

  auto at = [&](uint64_t a_idx, uint64_t b_idx) -> uint64_t {
    return spec.values[static_cast<size_t>(a_idx * nb + b_idx)];
  };

  ExprBuilder B;

  // 0. Constant table & degenerate axis elimination.
  const uint64_t first = at(0, 0);
  if (std::all_of(spec.values.begin(), spec.values.end(), [&](uint64_t v) { return v == first; })) {
    return B.finish(B.c(spec.out_bits, first));
  }
  if (auto deg = try_drop_degenerate_axis(spec)) return deg;

  if (!in_a.is_dense_full_slice() || !in_b.is_dense_full_slice()) {
    return try_shannon_or_quotient_nd(spec);
  }

  // 1. Equal-width bit-parallel Boolean synthesis with per-bit const 0/1 and input/output XOR masks.
  if (in_a.width == in_b.width && in_a.width <= 16) {
    const unsigned d = in_a.width;
    const uint64_t d_mask = low_mask(d);
    const uint64_t hi_mask = out_mask & ~d_mask;
    const uint64_t hi_bits = first & hi_mask;

    std::array<uint8_t, 16> bit_tt{};
    for (unsigned bit = 0; bit < d; ++bit) {
      const uint64_t b1 = uint64_t{1} << bit;
      bit_tt[bit] = static_cast<uint8_t>((((at(0, 0) >> bit) & 1u) << 0) | (((at(0, b1) >> bit) & 1u) << 1) |
                                         (((at(b1, 0) >> bit) & 1u) << 2) | (((at(b1, b1) >> bit) & 1u) << 3));
    }
    bool bit_indep = true;
    for (uint64_t a = 0; a < na && bit_indep; ++a) {
      for (uint64_t b = 0; b < nb; ++b) {
        const uint64_t v = at(a, b);
        if ((v & hi_mask) != hi_bits) {
          bit_indep = false;
          break;
        }
        uint64_t expect = 0;
        for (unsigned bit = 0; bit < d; ++bit) {
          const unsigned idx2 = static_cast<unsigned>((((a >> bit) & 1u) << 1) | ((b >> bit) & 1u));
          if ((bit_tt[bit] >> idx2) & 1u) expect |= (uint64_t{1} << bit);
        }
        if ((v & d_mask) != expect) {
          bit_indep = false;
          break;
        }
      }
    }
    if (bit_indep) {
      auto flip_tt4 = [](uint8_t tt, bool fa, bool fb, bool fo) -> uint8_t {
        uint8_t res = 0;
        for (unsigned idx = 0; idx < 4u; ++idx) {
          const unsigned src = idx ^ (fa ? 2u : 0u) ^ (fb ? 1u : 0u);
          unsigned bit_v = (tt >> src) & 1u;
          if (fo) bit_v ^= 1u;
          res |= static_cast<uint8_t>(bit_v << idx);
        }
        return res;
      };
      uint8_t base_tt4 = 0xFF;
      for (unsigned bit = 0; bit < d; ++bit) {
        if (bit_tt[bit] != 0x0 && bit_tt[bit] != 0xF) {
          base_tt4 = bit_tt[bit];
          break;
        }
      }
      if (base_tt4 != 0xFF) {
        uint64_t ma = 0, mb = 0, mo = 0, keep = 0, set1 = 0;
        bool single_family = true;
        for (unsigned bit = 0; bit < d; ++bit) {
          const uint8_t t = bit_tt[bit];
          if (t == 0x0) continue;
          if (t == 0xF) {
            set1 |= (uint64_t{1} << bit);
            continue;
          }
          keep |= (uint64_t{1} << bit);
          bool matched = false;
          for (int fo = 0; fo < 2 && !matched; ++fo) {
            for (int fa = 0; fa < 2 && !matched; ++fa) {
              for (int fb = 0; fb < 2 && !matched; ++fb) {
                if (flip_tt4(base_tt4, fa != 0, fb != 0, fo != 0) == t) {
                  if (fa) ma |= (uint64_t{1} << bit);
                  if (fb) mb |= (uint64_t{1} << bit);
                  if (fo) mo |= (uint64_t{1} << bit);
                  matched = true;
                }
              }
            }
          }
          if (!matched) {
            single_family = false;
            break;
          }
        }
        if (single_family) {
          uint32_t av = B.input(0, d);
          uint32_t bv = B.input(1, d);
          if (ma != 0) av = B.bin(ExprNode::Kind::Xor, d, av, B.c(d, ma));
          if (mb != 0) bv = B.bin(ExprNode::Kind::Xor, d, bv, B.c(d, mb));
          uint32_t core = B.emit_bool_2(base_tt4, d, av, bv);
          if (keep != d_mask) core = B.bin(ExprNode::Kind::And, d, core, B.c(d, keep));
          if (mo != 0) core = B.bin(ExprNode::Kind::Xor, d, core, B.c(d, mo));
          if (set1 != 0) core = B.bin(ExprNode::Kind::Or, d, core, B.c(d, set1));
          return B.finish(B.widen_with_const_hi(core, d, spec.out_bits, hi_bits));
        }
      }
    }
  }

  // 2. Exact 2D affine (full, narrow, or masked-operand).
  if (auto aff = try_synthesize_affine_nd(spec)) return aff;

  // 3. Equal-width product, carry-out, and 2-input `icmp` predicates.
  if (in_a.width == in_b.width) {
    const unsigned d = in_a.width;
    const uint64_t d_mask = low_mask(d);

    // 3a. Product: `(a * b)` full, low `d` bits, or high `d` bits.
    {
      bool prod_full = true, prod_lo = true, prod_hi = true;
      for (uint64_t a = 0; a < na && (prod_full || prod_lo || prod_hi); ++a) {
        for (uint64_t b = 0; b < nb; ++b) {
          const uint64_t v = at(a, b);
          const uint64_t p = a * b;
          if ((p & out_mask) != v) prod_full = false;
          if ((p & d_mask) != v) prod_lo = false;
          if (((p >> d) & out_mask) != v) prod_hi = false;
        }
      }
      if (prod_full) {
        return B.finish(
            B.bin(ExprNode::Kind::Mul, spec.out_bits, B.input(0, spec.out_bits), B.input(1, spec.out_bits)));
      }
      if (prod_lo) {
        const uint32_t m = B.bin(ExprNode::Kind::Mul, d, B.input(0, d), B.input(1, d));
        return B.finish(B.widen_with_const_hi(m, d, spec.out_bits, 0));
      }
      if (prod_hi) {
        const unsigned wide = std::max(spec.out_bits, d * 2u);
        const uint32_t m = B.bin(ExprNode::Kind::Mul, wide, B.input(0, wide), B.input(1, wide));
        const uint32_t hi_p = B.bin(ExprNode::Kind::LShr, wide, m, B.c(wide, d));
        return B.finish(B.widen_with_const_hi(hi_p, wide, spec.out_bits, 0));
      }
    }

    // 3b. 2-value tables: carry-out `(a + b + c) >= 2^d` (including `~a`/`~b`) or 2-input `icmp`.
    uint64_t v0 = first;
    std::optional<uint64_t> v1;
    bool two_vals = true;
    for (uint64_t v : spec.values) {
      if (v == v0) continue;
      if (!v1) {
        v1 = v;
      } else if (v != *v1) {
        two_vals = false;
        break;
      }
    }
    if (two_vals && v1) {
      auto try_carry_2d = [&](int inv_a, int inv_b) -> std::optional<Expr> {
        for (uint64_t cin : {uint64_t{0}, uint64_t{1}}) {
          for (auto [vt, vf] : {std::pair{*v1, v0}, std::pair{v0, *v1}}) {
            bool ok = true;
            for (uint64_t a = 0; a < na && ok; ++a) {
              const uint64_t ae = inv_a ? (a ^ d_mask) : a;
              for (uint64_t b = 0; b < nb; ++b) {
                const uint64_t be = inv_b ? (b ^ d_mask) : b;
                if ((((ae + be + cin) >= na) ? vt : vf) != at(a, b)) {
                  ok = false;
                  break;
                }
              }
            }
            if (ok) {
              const unsigned wide = std::max(spec.out_bits, d + 1u);
              uint32_t av = inv_a ? B.un(ExprNode::Kind::ZExt, wide, B.un(ExprNode::Kind::Not, d, B.input(0, d)))
                                  : B.input(0, wide);
              uint32_t bv = inv_b ? B.un(ExprNode::Kind::ZExt, wide, B.un(ExprNode::Kind::Not, d, B.input(1, d)))
                                  : B.input(1, wide);
              uint32_t sum = B.bin(ExprNode::Kind::Add, wide, av, bv);
              if (cin != 0) sum = B.bin(ExprNode::Kind::Add, wide, sum, B.c(wide, cin));
              const uint32_t cmp = B.icmp(CmpPred::UGe, sum, B.c(wide, na));
              if (vt == 1 && vf == 0) {
                return B.finish(spec.out_bits == 1 ? cmp : B.un(ExprNode::Kind::ZExt, spec.out_bits, cmp));
              }
              return B.finish(B.select(spec.out_bits, cmp, B.c(spec.out_bits, vt), B.c(spec.out_bits, vf)));
            }
          }
        }
        return std::nullopt;
      };

      if (auto r = try_carry_2d(0, 0)) return r;

      uint64_t cmp_vt = *v1;
      uint64_t cmp_vf = v0;
      if (v0 == 1 && *v1 == 0) {
        cmp_vt = 1;
        cmp_vf = 0;
      }
      static constexpr std::array<CmpPred, 10> kPreds = {
          CmpPred::Eq,  CmpPred::Ne,  CmpPred::ULt, CmpPred::ULe, CmpPred::UGt,
          CmpPred::UGe, CmpPred::SLt, CmpPred::SLe, CmpPred::SGt, CmpPred::SGe,
      };
      for (CmpPred pred : kPreds) {
        bool ok = true;
        for (uint64_t a = 0; a < na && ok; ++a) {
          for (uint64_t b = 0; b < nb; ++b) {
            if ((eval_cmp(pred, d, a, b) ? cmp_vt : cmp_vf) != at(a, b)) {
              ok = false;
              break;
            }
          }
        }
        if (ok) {
          const uint32_t cmp = B.icmp(pred, B.input(0, d), B.input(1, d));
          if (cmp_vt == 1 && cmp_vf == 0) {
            return B.finish(spec.out_bits == 1 ? cmp : B.un(ExprNode::Kind::ZExt, spec.out_bits, cmp));
          }
          return B.finish(B.select(spec.out_bits, cmp, B.c(spec.out_bits, cmp_vt), B.c(spec.out_bits, cmp_vf)));
        }
      }

      if (auto r = try_carry_2d(1, 0)) return r;
      if (auto r = try_carry_2d(0, 1)) return r;
      if (auto r = try_carry_2d(1, 1)) return r;
    }
  }

  // 4. General small-domain Shannon decomposition or Myhill-Nerode quotient.
  return try_shannon_or_quotient_nd(spec);
}

std::optional<Expr> synthesize_3d(const LutSpec& spec) {
  if (!checked_total_size(spec)) return std::nullopt;
  const LutDomain& i0 = spec.inputs[0];
  const LutDomain& i1 = spec.inputs[1];
  const LutDomain& i2 = spec.inputs[2];
  const uint64_t n0 = i0.domain_size();
  const uint64_t n1 = i1.domain_size();
  const uint64_t n2 = i2.domain_size();
  const uint64_t out_mask = low_mask(spec.out_bits);

  auto at = [&](uint64_t x0, uint64_t x1, uint64_t x2) -> uint64_t {
    return spec.values[static_cast<size_t>((x0 * n1 + x1) * n2 + x2)];
  };

  ExprBuilder B;

  // 0. Constant table & degenerate axis elimination.
  const uint64_t first = at(0, 0, 0);
  if (std::all_of(spec.values.begin(), spec.values.end(), [&](uint64_t v) { return v == first; })) {
    return B.finish(B.c(spec.out_bits, first));
  }
  if (auto deg = try_drop_degenerate_axis(spec)) return deg;

  if (!i0.is_dense_full_slice() || !i1.is_dense_full_slice() || !i2.is_dense_full_slice()) {
    return try_shannon_or_quotient_nd(spec);
  }

  // 1. Exact 3D affine (full, narrow, or masked-operand — also covers full-adder `a+b+c` and
  //    full-subtractor `a-b-c` sum digits).
  if (auto aff = try_synthesize_affine_nd(spec)) return aff;

  // 2. Full-adder carry-out `(a + b + cin) >> d` and full-subtractor borrow-out `(a <u b + bin)`
  //    (one 1-bit carry/borrow input + two `d`-bit digit inputs).
  auto try_carry_borrow_3d = [&](int c_pos, int a_pos, int b_pos) -> std::optional<Expr> {
    const LutDomain& in_c = spec.inputs[static_cast<size_t>(c_pos)];
    const LutDomain& in_a = spec.inputs[static_cast<size_t>(a_pos)];
    const LutDomain& in_b = spec.inputs[static_cast<size_t>(b_pos)];
    if (in_c.width != 1 || in_a.width != in_b.width || in_a.width < 2 || in_a.width >= 63) return std::nullopt;
    const unsigned d = in_a.width;
    const uint64_t nd = uint64_t{1} << d;

    auto val_cab = [&](uint64_t c, uint64_t a, uint64_t b) -> uint64_t {
      uint64_t coords[3];
      coords[c_pos] = c;
      coords[a_pos] = a;
      coords[b_pos] = b;
      return at(coords[0], coords[1], coords[2]);
    };

    bool add_carry = true, sub_borrow = true;
    for (uint64_t c = 0; c < 2 && (add_carry || sub_borrow); ++c) {
      for (uint64_t a = 0; a < nd && (add_carry || sub_borrow); ++a) {
        for (uint64_t b = 0; b < nd; ++b) {
          const uint64_t v = val_cab(c, a, b);
          if ((((a + b + c) >> d) & out_mask) != v) add_carry = false;
          if (((a < b + c) ? 1u : 0u) != v) sub_borrow = false;
        }
      }
    }
    if (add_carry) {
      const unsigned wide = std::max(spec.out_bits, d + 1u);
      const uint32_t s =
          B.bin(ExprNode::Kind::Add, wide, B.bin(ExprNode::Kind::Add, wide, B.input(a_pos, wide), B.input(b_pos, wide)),
                B.input(c_pos, wide));
      const uint32_t hi_p = B.bin(ExprNode::Kind::LShr, wide, s, B.c(wide, d));
      return B.finish(B.widen_with_const_hi(hi_p, wide, spec.out_bits, 0));
    }
    if (sub_borrow) {
      const unsigned wide = std::max(spec.out_bits, d + 1u);
      const uint32_t cmp = B.icmp(CmpPred::ULt, B.input(a_pos, wide),
                                  B.bin(ExprNode::Kind::Add, wide, B.input(b_pos, wide), B.input(c_pos, wide)));
      return B.finish(spec.out_bits == 1 ? cmp : B.un(ExprNode::Kind::ZExt, spec.out_bits, cmp));
    }
    return std::nullopt;
  };

  for (auto [cp, ap, bp] : {std::tuple{0, 1, 2}, std::tuple{0, 2, 1}, std::tuple{2, 0, 1}, std::tuple{2, 1, 0},
                            std::tuple{1, 0, 2}, std::tuple{1, 2, 0}}) {
    if (auto v = try_carry_borrow_3d(cp, ap, bp)) return v;
  }

  // 3. Equal-width bit-parallel 3-input Boolean synthesis with per-bit const 0/1 and input/output XOR masks,
  //    via exact Shannon expansion `(~x0 & f0(x1, x2)) | (x0 & f1(x1, x2))`.
  if (i0.width == i1.width && i1.width == i2.width && i0.width <= 16) {
    const unsigned d = i0.width;
    const uint64_t d_mask = low_mask(d);
    const uint64_t hi_mask = out_mask & ~d_mask;
    const uint64_t hi_bits = first & hi_mask;

    std::array<uint8_t, 16> bit_tt{};
    for (unsigned bit = 0; bit < d; ++bit) {
      const uint64_t b1 = uint64_t{1} << bit;
      uint8_t tt = 0;
      for (unsigned idx3 = 0; idx3 < 8u; ++idx3) {
        const uint64_t s0 = ((idx3 >> 2) & 1u) ? b1 : 0;
        const uint64_t s1 = ((idx3 >> 1) & 1u) ? b1 : 0;
        const uint64_t s2 = (idx3 & 1u) ? b1 : 0;
        if ((at(s0, s1, s2) >> bit) & 1u) tt |= static_cast<uint8_t>(1u << idx3);
      }
      bit_tt[bit] = tt;
    }
    bool bit_indep = true;
    for (uint64_t x0 = 0; x0 < n0 && bit_indep; ++x0) {
      for (uint64_t x1 = 0; x1 < n1 && bit_indep; ++x1) {
        for (uint64_t x2 = 0; x2 < n2; ++x2) {
          const uint64_t v = at(x0, x1, x2);
          if ((v & hi_mask) != hi_bits) {
            bit_indep = false;
            break;
          }
          uint64_t expect = 0;
          for (unsigned bit = 0; bit < d; ++bit) {
            const unsigned idx3 =
                static_cast<unsigned>((((x0 >> bit) & 1u) << 2) | (((x1 >> bit) & 1u) << 1) | ((x2 >> bit) & 1u));
            if ((bit_tt[bit] >> idx3) & 1u) expect |= (uint64_t{1} << bit);
          }
          if ((v & d_mask) != expect) {
            bit_indep = false;
            break;
          }
        }
      }
    }
    if (bit_indep) {
      auto flip_tt8 = [](uint8_t tt, bool f0, bool f1, bool f2, bool fo) -> uint8_t {
        uint8_t res = 0;
        for (unsigned idx = 0; idx < 8u; ++idx) {
          const unsigned src = idx ^ (f0 ? 4u : 0u) ^ (f1 ? 2u : 0u) ^ (f2 ? 1u : 0u);
          unsigned bit_v = (tt >> src) & 1u;
          if (fo) bit_v ^= 1u;
          res |= static_cast<uint8_t>(bit_v << idx);
        }
        return res;
      };
      int base_tt8 = -1;
      for (unsigned bit = 0; bit < d; ++bit) {
        if (bit_tt[bit] != 0x00u && bit_tt[bit] != 0xFFu) {
          base_tt8 = static_cast<int>(bit_tt[bit]);
          break;
        }
      }
      if (base_tt8 >= 0) {
        const uint8_t bt = static_cast<uint8_t>(base_tt8);
        uint64_t m0 = 0, m1 = 0, m2 = 0, mo = 0, keep = 0, set1 = 0;
        bool single_family = true;
        for (unsigned bit = 0; bit < d; ++bit) {
          const uint8_t t = bit_tt[bit];
          if (t == 0x00u) continue;
          if (t == 0xFFu) {
            set1 |= (uint64_t{1} << bit);
            continue;
          }
          keep |= (uint64_t{1} << bit);
          bool matched = false;
          for (int fo = 0; fo < 2 && !matched; ++fo) {
            for (int f0 = 0; f0 < 2 && !matched; ++f0) {
              for (int f1 = 0; f1 < 2 && !matched; ++f1) {
                for (int f2 = 0; f2 < 2 && !matched; ++f2) {
                  if (flip_tt8(bt, f0 != 0, f1 != 0, f2 != 0, fo != 0) == t) {
                    if (f0) m0 |= (uint64_t{1} << bit);
                    if (f1) m1 |= (uint64_t{1} << bit);
                    if (f2) m2 |= (uint64_t{1} << bit);
                    if (fo) mo |= (uint64_t{1} << bit);
                    matched = true;
                  }
                }
              }
            }
          }
          if (!matched) {
            single_family = false;
            break;
          }
        }
        if (single_family) {
          uint32_t v0 = B.input(0, d);
          uint32_t v1 = B.input(1, d);
          uint32_t v2 = B.input(2, d);
          if (m0 != 0) v0 = B.bin(ExprNode::Kind::Xor, d, v0, B.c(d, m0));
          if (m1 != 0) v1 = B.bin(ExprNode::Kind::Xor, d, v1, B.c(d, m1));
          if (m2 != 0) v2 = B.bin(ExprNode::Kind::Xor, d, v2, B.c(d, m2));
          const uint8_t f0_tt = bt & 0xFu;
          const uint8_t f1_tt = (bt >> 4) & 0xFu;
          uint32_t core = 0;
          if (f0_tt == f1_tt) {
            core = B.emit_bool_2(f0_tt, d, v1, v2);
          } else if (f1_tt == (static_cast<uint8_t>(~f0_tt) & 0xFu)) {
            core = B.bin(ExprNode::Kind::Xor, d, v0, B.emit_bool_2(f0_tt, d, v1, v2));
          } else {
            const uint32_t f0 = B.emit_bool_2(f0_tt, d, v1, v2);
            const uint32_t f1 = B.emit_bool_2(f1_tt, d, v1, v2);
            core = B.bin(ExprNode::Kind::Or, d, B.bin(ExprNode::Kind::And, d, B.un(ExprNode::Kind::Not, d, v0), f0),
                         B.bin(ExprNode::Kind::And, d, v0, f1));
          }
          if (keep != d_mask) core = B.bin(ExprNode::Kind::And, d, core, B.c(d, keep));
          if (mo != 0) core = B.bin(ExprNode::Kind::Xor, d, core, B.c(d, mo));
          if (set1 != 0) core = B.bin(ExprNode::Kind::Or, d, core, B.c(d, set1));
          return B.finish(B.widen_with_const_hi(core, d, spec.out_bits, hi_bits));
        }
      }
    }
  }

  // 4. Small-domain Shannon decomposition or Myhill-Nerode quotient.
  return try_shannon_or_quotient_nd(spec);
}

std::optional<Expr> synthesize_4d(const LutSpec& spec) {
  if (!checked_total_size(spec)) return std::nullopt;
  const uint64_t first = spec.values[0];
  if (std::all_of(spec.values.begin(), spec.values.end(), [&](uint64_t v) { return v == first; })) {
    ExprBuilder B;
    return B.finish(B.c(spec.out_bits, first));
  }
  if (auto deg = try_drop_degenerate_axis(spec)) return deg;
  if (auto aff = try_synthesize_affine_nd(spec)) return aff;
  return try_shannon_or_quotient_nd(spec);
}

std::optional<Expr> synthesize_internal(const LutSpec& spec) {
  if (!checked_total_size(spec)) return std::nullopt;
  if (spec.inputs.empty()) {
    ExprBuilder B;
    return B.finish(B.c(spec.out_bits, spec.values[0]));
  }
  if (spec.inputs.size() == 1) return synthesize_1d(spec);
  if (spec.inputs.size() == 2) return synthesize_2d(spec);
  if (spec.inputs.size() == 3) return synthesize_3d(spec);
  if (spec.inputs.size() == 4) return synthesize_4d(spec);
  return std::nullopt;
}

bool eval_expr_checked(const Expr& expr, const uint64_t* input_vals, size_t num_inputs, uint64_t& out_val) {
  if (expr.nodes.empty() || expr.root >= expr.nodes.size()) return false;
  std::vector<uint64_t> vals(expr.nodes.size(), 0);
  for (size_t i = 0; i < expr.nodes.size(); ++i) {
    const ExprNode& n = expr.nodes[i];
    if (n.bits == 0 || n.bits > 64) return false;
    const uint64_t m = low_mask(n.bits);
    switch (n.kind) {
      case ExprNode::Kind::Const:
        vals[i] = n.imm & m;
        break;
      case ExprNode::Kind::Input:
        if (n.imm >= num_inputs || !input_vals) return false;
        vals[i] = input_vals[static_cast<size_t>(n.imm)] & m;
        break;
      case ExprNode::Kind::Add:
        if (n.a >= i || n.b >= i) return false;
        vals[i] = (vals[n.a] + vals[n.b]) & m;
        break;
      case ExprNode::Kind::Sub:
        if (n.a >= i || n.b >= i) return false;
        vals[i] = (vals[n.a] - vals[n.b]) & m;
        break;
      case ExprNode::Kind::Mul:
        if (n.a >= i || n.b >= i) return false;
        vals[i] = (vals[n.a] * vals[n.b]) & m;
        break;
      case ExprNode::Kind::Neg:
        if (n.a >= i) return false;
        vals[i] = (0u - vals[n.a]) & m;
        break;
      case ExprNode::Kind::And:
        if (n.a >= i || n.b >= i) return false;
        vals[i] = (vals[n.a] & vals[n.b]) & m;
        break;
      case ExprNode::Kind::Or:
        if (n.a >= i || n.b >= i) return false;
        vals[i] = (vals[n.a] | vals[n.b]) & m;
        break;
      case ExprNode::Kind::Xor:
        if (n.a >= i || n.b >= i) return false;
        vals[i] = (vals[n.a] ^ vals[n.b]) & m;
        break;
      case ExprNode::Kind::Not:
        if (n.a >= i) return false;
        vals[i] = (~vals[n.a]) & m;
        break;
      case ExprNode::Kind::Shl:
        if (n.a >= i || n.b >= i || vals[n.b] >= n.bits) return false;
        vals[i] = (vals[n.a] << vals[n.b]) & m;
        break;
      case ExprNode::Kind::LShr:
        if (n.a >= i || n.b >= i || vals[n.b] >= n.bits) return false;
        vals[i] = (vals[n.a] >> vals[n.b]) & m;
        break;
      case ExprNode::Kind::ZExt:
      case ExprNode::Kind::Trunc:
        if (n.a >= i) return false;
        vals[i] = vals[n.a] & m;
        break;
      case ExprNode::Kind::ICmp:
        if (n.a >= i || n.b >= i) return false;
        vals[i] = eval_cmp(n.pred, expr.nodes[n.a].bits, vals[n.a], vals[n.b]) ? 1u : 0u;
        break;
      case ExprNode::Kind::Select:
        if (n.a >= i || n.b >= i || n.c >= i) return false;
        vals[i] = ((vals[n.a] & 1u) ? vals[n.b] : vals[n.c]) & m;
        break;
    }
  }
  out_val = vals[expr.root] & low_mask(expr.nodes[expr.root].bits);
  return true;
}

}  // namespace

LutKnownBits analyze_known_bits(const std::vector<uint64_t>& values, unsigned out_bits) {
  LutKnownBits kb;
  if (values.empty() || out_bits == 0 || out_bits > 64) return kb;
  const uint64_t mask = low_mask(out_bits);
  uint64_t all_ones = mask;
  uint64_t any_ones = 0;
  uint64_t mn = std::numeric_limits<uint64_t>::max();
  uint64_t mx = 0;
  for (uint64_t raw : values) {
    const uint64_t v = raw & mask;
    all_ones &= v;
    any_ones |= v;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  kb.known_one = all_ones;
  kb.known_zero = mask & ~any_ones;
  kb.min_val = mn;
  kb.max_val = mx;
  return kb;
}

StatePartition partition_state_axis(const LutSpec& spec, size_t state_input_idx) {
  StatePartition out;
  const auto lay = compute_axis_layout(spec, state_input_idx);
  if (!lay) return out;

  const uint64_t ns = lay->axis_size;
  const uint64_t inner_stride = lay->inner_stride;
  const uint64_t outer_count = lay->outer_count;
  const uint64_t block_stride = lay->block_stride;
  out.idx_to_class.resize(static_cast<size_t>(ns), 0);

  auto slices_equal = [&](uint64_t s1, uint64_t s2) -> bool {
    for (uint64_t o = 0; o < outer_count; ++o) {
      const size_t p1 = static_cast<size_t>(o * block_stride + s1 * inner_stride);
      const size_t p2 = static_cast<size_t>(o * block_stride + s2 * inner_stride);
      for (uint64_t k = 0; k < inner_stride; ++k) {
        if (spec.values[p1 + static_cast<size_t>(k)] != spec.values[p2 + static_cast<size_t>(k)]) {
          return false;
        }
      }
    }
    return true;
  };

  for (uint64_t s = 0; s < ns; ++s) {
    bool matched = false;
    for (uint32_t c = 0; c < out.num_classes; ++c) {
      if (slices_equal(s, out.class_rep_idx[c])) {
        out.idx_to_class[static_cast<size_t>(s)] = c;
        matched = true;
        break;
      }
    }
    if (!matched) {
      const uint32_t cid = out.num_classes++;
      out.idx_to_class[static_cast<size_t>(s)] = cid;
      out.class_rep_idx.push_back(s);
    }
  }
  return out;
}

LutSpec project_state_axis(const LutSpec& spec, size_t state_input_idx, const StatePartition& part) {
  LutSpec out;
  out.out_bits = spec.out_bits;
  const auto lay = compute_axis_layout(spec, state_input_idx);
  if (!lay || part.num_classes == 0 || part.class_rep_idx.size() < part.num_classes) return out;

  const uint64_t ns = lay->axis_size;
  const uint64_t nc = part.num_classes;
  const uint64_t inner_stride = lay->inner_stride;
  const uint64_t outer_count = lay->outer_count;
  const uint64_t block_stride = lay->block_stride;
  for (uint32_t c = 0; c < part.num_classes; ++c) {
    if (part.class_rep_idx[c] >= ns) return out;
  }
  if (nc > std::numeric_limits<size_t>::max() / inner_stride) return out;
  const uint64_t nc_inner = nc * inner_stride;
  if (outer_count > std::numeric_limits<size_t>::max() / nc_inner) return out;

  const bool drop_axis = (part.num_classes == 1);
  for (size_t i = 0; i < spec.inputs.size(); ++i) {
    if (i == state_input_idx) {
      if (!drop_axis) {
        LutDomain dom;
        const uint32_t n_cls = part.num_classes;
        const bool is_pow2 = (n_cls & (n_cls - 1u)) == 0;
        dom.width = is_pow2 ? static_cast<unsigned>(std::countr_zero(n_cls))
                            : static_cast<unsigned>(std::bit_width(n_cls - 1u));
        if (dom.width == 0) dom.width = 1;
        dom.is_full_slice = is_pow2;
        dom.min_val = 0;
        dom.max_val = n_cls - 1u;
        out.inputs.push_back(std::move(dom));
      }
    } else {
      out.inputs.push_back(spec.inputs[i]);
    }
  }

  out.values.reserve(static_cast<size_t>(outer_count * nc_inner));
  for (uint64_t o = 0; o < outer_count; ++o) {
    for (uint64_t c = 0; c < nc; ++c) {
      const uint64_t rep = part.class_rep_idx[static_cast<size_t>(c)];
      const size_t base = static_cast<size_t>(o * block_stride + rep * inner_stride);
      for (uint64_t k = 0; k < inner_stride; ++k) {
        out.values.push_back(spec.values[base + static_cast<size_t>(k)]);
      }
    }
  }
  return out;
}

uint64_t eval_expr(const Expr& expr, const uint64_t* input_vals, size_t num_inputs) {
  uint64_t out_val = 0;
  return eval_expr_checked(expr, input_vals, num_inputs, out_val) ? out_val : 0;
}

bool verify_expr(const LutSpec& spec, const Expr& expr, uint64_t out_mask) {
  if (expr.empty()) return false;
  const auto total_opt = checked_total_size(spec);
  if (!total_opt) return false;
  if (expr.root >= expr.nodes.size() || expr.nodes[expr.root].bits != spec.out_bits) return false;
  const uint64_t mask = out_mask & low_mask(spec.out_bits);

  std::array<uint64_t, kMaxLutInputs> cur{};
  const size_t n_in = spec.inputs.size();
  if (n_in > cur.size()) return false;

  const uint64_t total = *total_opt;
  for (uint64_t flat = 0; flat < total; ++flat) {
    uint64_t rem = flat;
    for (int i = static_cast<int>(n_in) - 1; i >= 0; --i) {
      const uint64_t sz = spec.inputs[static_cast<size_t>(i)].domain_size();
      cur[static_cast<size_t>(i)] = spec.inputs[static_cast<size_t>(i)].domain_val(rem % sz);
      rem /= sz;
    }
    uint64_t got = 0;
    if (!eval_expr_checked(expr, cur.data(), n_in, got)) return false;
    if ((got & mask) != (spec.values[static_cast<size_t>(flat)] & mask)) {
      return false;
    }
  }
  return true;
}

std::optional<Expr> synthesize(const LutSpec& spec) {
  auto res = synthesize_internal(spec);
  if (!res || !verify_expr(spec, *res)) return std::nullopt;
  return res;
}

std::optional<Expr> synthesize_masked(const LutSpec& spec, uint64_t out_mask) {
  if (!checked_total_size(spec)) return std::nullopt;
  const uint64_t full = low_mask(spec.out_bits);
  const uint64_t mask = out_mask & full;
  if (mask == 0) {
    ExprBuilder B;
    Expr z = B.finish(B.c(spec.out_bits, 0));
    return verify_expr(spec, z, mask) ? std::optional<Expr>(std::move(z)) : std::nullopt;
  }
  if (mask == full) return synthesize(spec);

  // Fast path: if every demanded bit is constant across 100% of table entries, fold immediately.
  const LutKnownBits kb = analyze_known_bits(spec.values, spec.out_bits);
  if ((mask & ~(kb.known_zero | kb.known_one)) == 0) {
    ExprBuilder B;
    Expr c = B.finish(B.c(spec.out_bits, kb.known_one & mask));
    return verify_expr(spec, c, mask) ? std::optional<Expr>(std::move(c)) : std::nullopt;
  }

  // Try synthesizing the shifted/masked slice when `mask` is a contiguous bitfield `[sh, sh + w)`.
  const unsigned sh = static_cast<unsigned>(std::countr_zero(mask));
  const uint64_t shifted = mask >> sh;
  if (shifted != 0 && ((shifted + 1u) & shifted) == 0) {
    const unsigned w = static_cast<unsigned>(std::popcount(shifted));
    LutSpec sub = spec;
    sub.out_bits = w;
    for (uint64_t& v : sub.values) {
      v = (v >> sh) & shifted;
    }
    if (auto sub_expr = synthesize(sub)) {
      ExprBuilder B;
      std::vector<uint64_t> id_map(spec.inputs.size());
      for (size_t i = 0; i < spec.inputs.size(); ++i)
        id_map[i] = i;
      uint32_t r = B.splice(*sub_expr, id_map);
      r = B.resize_u(r, w, spec.out_bits);
      if (sh > 0) r = B.bin(ExprNode::Kind::Shl, spec.out_bits, r, B.c(spec.out_bits, sh));
      Expr wrapped = B.finish(r);
      if (verify_expr(spec, wrapped, mask)) return wrapped;
    }
  }

  // Fallback: mask table values directly and synthesize at full `out_bits`.
  LutSpec masked = spec;
  for (uint64_t& v : masked.values)
    v &= mask;
  if (auto res = synthesize(masked); res && verify_expr(spec, *res, mask)) {
    return res;
  }
  return std::nullopt;
}

}  // namespace karyo::lut
