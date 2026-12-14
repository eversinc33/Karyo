#include <karyo/pcode_lowering.hpp>
#include <karyo/types.hpp>
#include <karyo/value_graph.hpp>

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>

#include <opcodes.hh>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace karyo {

namespace {

inline uint64_t mask_bits(uint64_t v, unsigned bits) {
  if (bits == 0) return 0;
  return (bits >= 64) ? v : (v & ((uint64_t{1} << bits) - 1u));
}

inline uint64_t mix64(uint64_t h, uint64_t k) noexcept {
  h ^= k + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

bool is_commutative_pcode_op(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_ADD:
    case ghidra::CPUI_INT_MULT:
    case ghidra::CPUI_INT_AND:
    case ghidra::CPUI_INT_OR:
    case ghidra::CPUI_INT_XOR:
    case ghidra::CPUI_INT_EQUAL:
    case ghidra::CPUI_INT_NOTEQUAL:
    case ghidra::CPUI_INT_CARRY:
    case ghidra::CPUI_INT_SCARRY:
    case ghidra::CPUI_BOOL_AND:
    case ghidra::CPUI_BOOL_OR:
    case ghidra::CPUI_BOOL_XOR:
      return true;
    default:
      return false;
  }
}

bool is_same_width_binop(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_ADD:
    case ghidra::CPUI_INT_SUB:
    case ghidra::CPUI_INT_MULT:
    case ghidra::CPUI_INT_AND:
    case ghidra::CPUI_INT_OR:
    case ghidra::CPUI_INT_XOR:
      return true;
    default:
      return false;
  }
}

bool is_same_width_unop(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_2COMP:
    case ghidra::CPUI_INT_NEGATE:
      return true;
    default:
      return false;
  }
}

bool is_shift_op(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_LEFT:
    case ghidra::CPUI_INT_RIGHT:
    case ghidra::CPUI_INT_SRIGHT:
      return true;
    default:
      return false;
  }
}

bool is_cmp_or_carry_op(uint32_t opcode) {
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_EQUAL:
    case ghidra::CPUI_INT_NOTEQUAL:
    case ghidra::CPUI_INT_LESS:
    case ghidra::CPUI_INT_LESSEQUAL:
    case ghidra::CPUI_INT_SLESS:
    case ghidra::CPUI_INT_SLESSEQUAL:
    case ghidra::CPUI_INT_CARRY:
    case ghidra::CPUI_INT_SCARRY:
    case ghidra::CPUI_INT_SBORROW:
      return true;
    default:
      return false;
  }
}

}  // namespace

size_t ValueGraph::OpKeyHash::operator()(const OpKey& k) const noexcept {
  uint64_t h = 0x517cc1b727220a95ULL;
  h = mix64(h, (static_cast<uint64_t>(k.opcode) << 16) | k.bits);
  h = mix64(h, (static_cast<uint64_t>(k.a) << 32) | k.b);
  h = mix64(h, k.imm);
  return static_cast<size_t>(h);
}

ValueGraph::ValueGraph() {
  // Slot 0 is reserved as invalid / none (`ValueId == 0`).
  nodes_.push_back(Node{});
}

ValueId ValueGraph::add_node(const Node& n) {
  const ValueId id = static_cast<ValueId>(nodes_.size());
  nodes_.push_back(n);
  return id;
}

bool ValueGraph::is_op(ValueId id, uint32_t opcode) const {
  return id != 0 && id < nodes_.size() && nodes_[id].kind == Kind::Op && nodes_[id].opcode == opcode;
}

ValueId ValueGraph::constant(uint64_t value, unsigned bits) {
  if (bits == 0 || bits > 64) {
    throw std::invalid_argument("ValueGraph::constant requires bits in [1, 64]");
  }
  const uint64_t masked = mask_bits(value, bits);
  auto& tbl = constants_[bits];
  if (auto it = tbl.find(masked); it != tbl.end()) {
    return it->second;
  }
  Node n;
  n.kind = Kind::Constant;
  n.bits = static_cast<uint16_t>(bits);
  n.imm = masked;
  const ValueId id = add_node(n);
  tbl.emplace(masked, id);
  return id;
}

ValueId ValueGraph::wide_constant(Wide value, unsigned bits) {
  if (bits == 0 || bits > 128) {
    throw std::invalid_argument("ValueGraph::wide_constant requires bits in [1, 128]");
  }
  if (bits <= 64) {
    return constant(value.lo, bits);
  }
  const unsigned hi_bits = bits - 64;
  const ValueId hi = constant(mask_bits(value.hi, hi_bits), hi_bits);
  const ValueId lo = constant(value.lo, 64);
  const OpKey key{static_cast<uint32_t>(ghidra::CPUI_PIECE), static_cast<uint16_t>(bits), hi, lo, 8};
  if (auto it = ops_.find(key); it != ops_.end()) {
    return it->second;
  }
  Node n;
  n.kind = Kind::Op;
  n.bits = static_cast<uint16_t>(bits);
  n.opcode = static_cast<uint32_t>(ghidra::CPUI_PIECE);
  n.a = hi;
  n.b = lo;
  n.imm = 8;
  const ValueId id = add_node(n);
  ops_.emplace(key, id);
  return id;
}

ValueId ValueGraph::unknown(unsigned bits) {
  if (bits == 0 || bits > 512) {
    throw std::invalid_argument("ValueGraph::unknown requires bits in [1, 512]");
  }
  Node n;
  n.kind = Kind::Unknown;
  n.bits = static_cast<uint16_t>(bits);
  return add_node(n);
}

std::optional<uint64_t> ValueGraph::constant_of(ValueId id) const {
  if (id == 0 || id >= nodes_.size()) return std::nullopt;
  const Node& n = nodes_[id];
  if (n.kind == Kind::Constant) return n.imm;
  return std::nullopt;
}

std::optional<ValueGraph::Wide> ValueGraph::wide_constant_of(ValueId id) const {
  if (id == 0 || id >= nodes_.size()) return std::nullopt;
  const Node& n = nodes_[id];
  if (n.kind == Kind::Constant) {
    return Wide{0, n.imm};
  }
  if (n.kind == Kind::Op && n.opcode == static_cast<uint32_t>(ghidra::CPUI_PIECE) && n.bits > 64 && n.bits <= 128 &&
      n.imm == 8) {
    auto hi = constant_of(n.a);
    auto lo = constant_of(n.b);
    if (hi && lo) {
      return Wide{mask_bits(*hi, n.bits - 64), *lo};
    }
  }
  return std::nullopt;
}

bool ValueGraph::extract_constant_bytes(ValueId id, uint8_t* out, uint32_t size) const {
  if (!out || size == 0 || size > 16) return false;
  auto w = wide_constant_of(id);
  if (!w) return false;
  uint8_t buf[16];
  std::memcpy(buf, &w->lo, 8);
  std::memcpy(buf + 8, &w->hi, 8);
  std::memcpy(out, buf, size);
  return true;
}

std::optional<ValueId> ValueGraph::fold_wide_op(uint32_t opcode, ValueId a, ValueId b, unsigned out_bits,
                                                uint64_t aux_bytes) {
  if (out_bits == 0 || out_bits > 128) return std::nullopt;
  auto wa = wide_constant_of(a);
  if (!wa) return std::nullopt;
  const auto opc = static_cast<ghidra::OpCode>(opcode);
  const unsigned a_bits = bits(a);

  if (opc == ghidra::CPUI_SUBPIECE) {
    if (aux_bytes >= 16 || aux_bytes * 8 >= a_bits) {
      return (out_bits <= 64) ? constant(0, out_bits) : wide_constant({0, 0}, out_bits);
    }
    const unsigned shift = static_cast<unsigned>(aux_bytes * 8);
    uint64_t lo = 0;
    uint64_t hi = 0;
    if (shift == 0) {
      lo = wa->lo;
      hi = wa->hi;
    } else if (shift < 64) {
      lo = (wa->lo >> shift) | (wa->hi << (64 - shift));
      hi = wa->hi >> shift;
    } else {
      lo = wa->hi >> (shift - 64);
      hi = 0;
    }
    if (out_bits <= 64) return constant(lo, out_bits);
    return wide_constant({mask_bits(hi, out_bits - 64), lo}, out_bits);
  }

  if (opc == ghidra::CPUI_INT_ZEXT) {
    if (out_bits <= 64) return constant(wa->lo, out_bits);
    return wide_constant({mask_bits(wa->hi, out_bits - 64), wa->lo}, out_bits);
  }

  if (opc == ghidra::CPUI_INT_NEGATE) {
    if (out_bits <= 64) return constant(~wa->lo, out_bits);
    return wide_constant({mask_bits(~wa->hi, out_bits - 64), ~wa->lo}, out_bits);
  }

  if (b == 0) return std::nullopt;
  auto wb = wide_constant_of(b);
  if (!wb) return std::nullopt;

  if (opc == ghidra::CPUI_PIECE) {
    const unsigned lo_bits = (aux_bytes >= 16) ? 128u : static_cast<unsigned>(aux_bytes * 8);
    __uint128_t v_hi = (static_cast<__uint128_t>(wa->hi) << 64) | wa->lo;
    __uint128_t v_lo = (static_cast<__uint128_t>(wb->hi) << 64) | wb->lo;
    __uint128_t lo_mask = (lo_bits >= 128) ? ~__uint128_t{0} : ((__uint128_t{1} << lo_bits) - 1);
    __uint128_t shifted_hi = (lo_bits >= 128) ? __uint128_t{0} : (v_hi << lo_bits);
    __uint128_t combined = shifted_hi | (v_lo & lo_mask);
    if (out_bits <= 64) return constant(static_cast<uint64_t>(combined), out_bits);
    const uint64_t rlo = static_cast<uint64_t>(combined);
    const uint64_t rhi = mask_bits(static_cast<uint64_t>(combined >> 64), out_bits - 64);
    return wide_constant({rhi, rlo}, out_bits);
  }

  if (opc == ghidra::CPUI_INT_AND || opc == ghidra::CPUI_INT_OR || opc == ghidra::CPUI_INT_XOR) {
    uint64_t rlo = 0, rhi = 0;
    if (opc == ghidra::CPUI_INT_AND) {
      rlo = wa->lo & wb->lo;
      rhi = wa->hi & wb->hi;
    } else if (opc == ghidra::CPUI_INT_OR) {
      rlo = wa->lo | wb->lo;
      rhi = wa->hi | wb->hi;
    } else {
      rlo = wa->lo ^ wb->lo;
      rhi = wa->hi ^ wb->hi;
    }
    if (out_bits <= 64) return constant(rlo, out_bits);
    return wide_constant({mask_bits(rhi, out_bits - 64), rlo}, out_bits);
  }

  if (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB) {
    __uint128_t va = (static_cast<__uint128_t>(wa->hi) << 64) | wa->lo;
    __uint128_t vb = (static_cast<__uint128_t>(wb->hi) << 64) | wb->lo;
    __uint128_t r = (opc == ghidra::CPUI_INT_ADD) ? (va + vb) : (va - vb);
    if (out_bits <= 64) return constant(static_cast<uint64_t>(r), out_bits);
    return wide_constant({mask_bits(static_cast<uint64_t>(r >> 64), out_bits - 64), static_cast<uint64_t>(r)},
                         out_bits);
  }

  return std::nullopt;
}

ValueId ValueGraph::simplified(uint32_t opcode, ValueId a, ValueId b, unsigned out_bits, uint64_t aux_bytes) {
  const auto opc = static_cast<ghidra::OpCode>(opcode);
  const auto ca = constant_of(a);
  const auto cb = constant_of(b);
  const bool has_ca = ca.has_value();
  const bool has_cb = cb.has_value();
  const uint64_t ca_v = has_ca ? *ca : 0ULL;
  const uint64_t cb_v = has_cb ? *cb : 0ULL;
  const unsigned a_bits = bits(a);
  const unsigned b_bits = (b != 0) ? bits(b) : 0;

  // 1. Constant folding via single-owner `eval_pure_pcode_op` (<= 64-bit) and `fold_wide_op` (<= 128-bit).
  if (has_ca && (b == 0 || has_cb) && a_bits <= 64 && b_bits <= 64 && out_bits <= 64) {
    if (auto folded = eval_pure_pcode_op(opcode, ca_v, a_bits, cb_v, b_bits, out_bits, aux_bytes)) {
      return constant(*folded, out_bits);
    }
  } else if ((a_bits > 64 || b_bits > 64 || out_bits > 64) && wide_constant_of(a) && (b == 0 || wide_constant_of(b))) {
    if (auto folded = fold_wide_op(opcode, a, b, out_bits, aux_bytes)) {
      return *folded;
    }
  }

  // 2. Width-preserving identities and algebraic cancellations (only when operand widths match `out_bits`).
  const bool same_w = (a_bits == out_bits) && (b == 0 || b_bits == out_bits);
  const uint64_t all_ones = (out_bits <= 64) ? mask_bits(~uint64_t{0}, out_bits) : 0;

  if (same_w && out_bits <= 64) {
    switch (opc) {
      case ghidra::CPUI_INT_ADD: {
        if (has_cb && cb_v == 0) return a;
        if (has_ca && ca_v == 0) return b;
        // Constant reassociation: `(x + c1) + c2 -> x + (c1 + c2)`
        if (has_cb && is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_ADD))) {
          const Node an = nodes_[a];
          if (auto c1 = constant_of(an.b)) {
            const ValueId sum_c = constant(mask_bits(*c1 + cb_v, out_bits), out_bits);
            return op(opcode, an.a, sum_c, out_bits);
          }
        }
        // `(x - y) + y -> x` and `y + (x - y) -> x`
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_SUB)) && nodes_[a].b == b) return nodes_[a].a;
        if (is_op(b, static_cast<uint32_t>(ghidra::CPUI_INT_SUB)) && nodes_[b].b == a) return nodes_[b].a;
        // `(-x) + x -> 0` and `x + (-x) -> 0`
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_2COMP)) && nodes_[a].a == b) return constant(0, out_bits);
        if (is_op(b, static_cast<uint32_t>(ghidra::CPUI_INT_2COMP)) && nodes_[b].a == a) return constant(0, out_bits);
        break;
      }

      case ghidra::CPUI_INT_SUB: {
        if (a == b) return constant(0, out_bits);
        if (has_cb) {
          if (cb_v == 0) return a;
          // Canonicalize `x - c` into `x + (-c)` so chains cancel uniformly.
          const ValueId neg_c = constant(mask_bits(uint64_t{0} - cb_v, out_bits), out_bits);
          return op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), a, neg_c, out_bits);
        }
        if (has_ca && ca_v == 0) {
          return op(static_cast<uint32_t>(ghidra::CPUI_INT_2COMP), b, 0, out_bits);
        }
        // `(x + y) - x -> y`, `(y + x) - x -> y`
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_ADD))) {
          const Node an = nodes_[a];
          if (an.a == b) return an.b;
          if (an.b == b) return an.a;
        }
        // `x - (x + y) -> -y`, `x - (y + x) -> -y`
        if (is_op(b, static_cast<uint32_t>(ghidra::CPUI_INT_ADD))) {
          const Node bn = nodes_[b];
          if (bn.a == a) return op(static_cast<uint32_t>(ghidra::CPUI_INT_2COMP), bn.b, 0, out_bits);
          if (bn.b == a) return op(static_cast<uint32_t>(ghidra::CPUI_INT_2COMP), bn.a, 0, out_bits);
        }
        // `(x + y) - (x + z) -> y - z`
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_ADD)) &&
            is_op(b, static_cast<uint32_t>(ghidra::CPUI_INT_ADD))) {
          const Node an = nodes_[a];
          const Node bn = nodes_[b];
          if (an.a == bn.a) return op(opcode, an.b, bn.b, out_bits);
          if (an.a == bn.b) return op(opcode, an.b, bn.a, out_bits);
          if (an.b == bn.a) return op(opcode, an.a, bn.b, out_bits);
          if (an.b == bn.b) return op(opcode, an.a, bn.a, out_bits);
        }
        break;
      }

      case ghidra::CPUI_INT_MULT: {
        if ((has_ca && ca_v == 0) || (has_cb && cb_v == 0)) return constant(0, out_bits);
        if (has_cb && cb_v == 1) return a;
        if (has_ca && ca_v == 1) return b;
        if (has_cb && is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_MULT))) {
          const Node an = nodes_[a];
          if (auto c1 = constant_of(an.b)) {
            const ValueId prod_c = constant(mask_bits(*c1 * cb_v, out_bits), out_bits);
            return op(opcode, an.a, prod_c, out_bits);
          }
        }
        break;
      }

      case ghidra::CPUI_INT_AND: {
        if (a == b) return a;
        if ((has_ca && ca_v == 0) || (has_cb && cb_v == 0)) return constant(0, out_bits);
        if (has_cb && cb_v == all_ones) return a;
        if (has_ca && ca_v == all_ones) return b;
        if (has_cb && is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_AND))) {
          const Node an = nodes_[a];
          if (auto c1 = constant_of(an.b)) {
            const ValueId mask_c = constant(*c1 & cb_v, out_bits);
            return op(opcode, an.a, mask_c, out_bits);
          }
        }
        break;
      }

      case ghidra::CPUI_INT_OR: {
        if (a == b) return a;
        if (has_cb && cb_v == 0) return a;
        if (has_ca && ca_v == 0) return b;
        if ((has_ca && ca_v == all_ones) || (has_cb && cb_v == all_ones)) return constant(all_ones, out_bits);
        if (has_cb && is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_OR))) {
          const Node an = nodes_[a];
          if (auto c1 = constant_of(an.b)) {
            const ValueId or_c = constant(*c1 | cb_v, out_bits);
            return op(opcode, an.a, or_c, out_bits);
          }
        }
        break;
      }

      case ghidra::CPUI_INT_XOR: {
        if (a == b) return constant(0, out_bits);
        if (has_cb && cb_v == 0) return a;
        if (has_ca && ca_v == 0) return b;
        if (has_cb && is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_XOR))) {
          const Node an = nodes_[a];
          if (auto c1 = constant_of(an.b)) {
            const ValueId xor_c = constant(*c1 ^ cb_v, out_bits);
            return op(opcode, an.a, xor_c, out_bits);
          }
        }
        // `(x ^ y) ^ x -> y`, `(y ^ x) ^ x -> y`, `x ^ (x ^ y) -> y`, `x ^ (y ^ x) -> y`
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_XOR))) {
          const Node an = nodes_[a];
          if (an.a == b) return an.b;
          if (an.b == b) return an.a;
        }
        if (is_op(b, static_cast<uint32_t>(ghidra::CPUI_INT_XOR))) {
          const Node bn = nodes_[b];
          if (bn.a == a) return bn.b;
          if (bn.b == a) return bn.a;
        }
        // `(x ^ y) ^ (x ^ z) -> y ^ z`
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_XOR)) &&
            is_op(b, static_cast<uint32_t>(ghidra::CPUI_INT_XOR))) {
          const Node an = nodes_[a];
          const Node bn = nodes_[b];
          if (an.a == bn.a) return op(opcode, an.b, bn.b, out_bits);
          if (an.a == bn.b) return op(opcode, an.b, bn.a, out_bits);
          if (an.b == bn.a) return op(opcode, an.a, bn.b, out_bits);
          if (an.b == bn.b) return op(opcode, an.a, bn.a, out_bits);
        }
        break;
      }

      case ghidra::CPUI_INT_NEGATE:
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_NEGATE))) return nodes_[a].a;
        break;
      case ghidra::CPUI_INT_2COMP:
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_2COMP))) return nodes_[a].a;
        break;
      default:
        break;
    }
  }

  // 3. Shifts (note: `b` keeps its own width `b_bits`, while `a` has width `out_bits`).
  if (a_bits == out_bits && out_bits <= 64 && is_shift_op(opcode)) {
    if (has_cb && cb_v == 0) return a;
    if (has_ca && ca_v == 0) return constant(0, out_bits);
    if (opc == ghidra::CPUI_INT_LEFT || opc == ghidra::CPUI_INT_RIGHT) {
      if (has_cb && cb_v >= out_bits) return constant(0, out_bits);
    } else if (opc == ghidra::CPUI_INT_SRIGHT) {
      if (has_ca && ca_v == all_ones) return constant(all_ones, out_bits);
    }
  }

  // 4. Comparisons, carries, and booleans (never fold `CPUI_FLOAT_EQUAL(x, x)` due to NaN).
  if (out_bits <= 64) {
    switch (opc) {
      case ghidra::CPUI_INT_EQUAL:
        if (a == b) return constant(1, out_bits);
        break;
      case ghidra::CPUI_INT_NOTEQUAL:
        if (a == b) return constant(0, out_bits);
        break;
      case ghidra::CPUI_INT_LESS:
        if (a == b || (has_cb && cb_v == 0)) return constant(0, out_bits);
        break;
      case ghidra::CPUI_INT_LESSEQUAL:
        if (a == b || (has_ca && ca_v == 0)) return constant(1, out_bits);
        break;
      case ghidra::CPUI_INT_SLESS:
        if (a == b) return constant(0, out_bits);
        break;
      case ghidra::CPUI_INT_SLESSEQUAL:
        if (a == b) return constant(1, out_bits);
        break;
      case ghidra::CPUI_INT_CARRY:
      case ghidra::CPUI_INT_SCARRY:
        if ((has_ca && ca_v == 0) || (has_cb && cb_v == 0)) return constant(0, out_bits);
        break;
      case ghidra::CPUI_INT_SBORROW:
        if (a == b || (has_cb && cb_v == 0)) return constant(0, out_bits);
        break;
      case ghidra::CPUI_BOOL_AND:
        if ((has_ca && ca_v == 0) || (has_cb && cb_v == 0)) return constant(0, out_bits);
        break;
      case ghidra::CPUI_BOOL_OR:
        if ((has_ca && ca_v != 0) || (has_cb && cb_v != 0)) return constant(1, out_bits);
        break;
      case ghidra::CPUI_BOOL_XOR:
        if (a == b) return constant(0, out_bits);
        break;
      case ghidra::CPUI_BOOL_NEGATE:
        if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_BOOL_NEGATE))) {
          const ValueId inner = nodes_[a].a;
          if (bits(inner) == out_bits && nodes_[inner].kind == Kind::Op && is_boolean_pcode_op(nodes_[inner].opcode)) {
            return inner;
          }
        }
        break;
      default:
        break;
    }
  }

  // 5. Extensions, SUBPIECE, and PIECE simplifications (work across arbitrary widths up to 512 bits).
  switch (opc) {
    case ghidra::CPUI_INT_ZEXT:
      if (a_bits == out_bits) return a;
      if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT))) {
        const ValueId inner = nodes_[a].a;
        if (bits(inner) <= a_bits && a_bits <= out_bits) {
          return op(opcode, inner, 0, out_bits);
        }
      }
      break;

    case ghidra::CPUI_INT_SEXT:
      if (a_bits == out_bits) return a;
      break;

    case ghidra::CPUI_SUBPIECE: {
      if (aux_bytes == 0 && a_bits == out_bits) return a;
      const uint64_t a_bytes_ceil = (static_cast<uint64_t>(a_bits) + 7u) / 8u;
      if (aux_bytes >= a_bytes_ceil || aux_bytes * 8 >= a_bits) {
        if (out_bits <= 64) return constant(0, out_bits);
        if (out_bits <= 128) return wide_constant({0, 0}, out_bits);
        return 0;
      }
      // From here on, `a_bits <= 512` guarantees `aux_bytes < 64`, so `aux_bytes * 8` cannot overflow.
      // `SUBPIECE(SUBPIECE(x, o1), o2)` -> `SUBPIECE(x, o1 + o2)` when slice stays within inner result.
      if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_SUBPIECE))) {
        const Node an = nodes_[a];
        if (an.imm <= 64 && aux_bytes * 8 + out_bits <= an.bits) {
          return op(opcode, an.a, 0, out_bits, an.imm + aux_bytes);
        }
      }
      // `SUBPIECE(PIECE(hi, lo, lo_bytes), o)` when slice stays strictly within `an.bits` (no truncated-bit leak).
      if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_PIECE))) {
        const Node an = nodes_[a];
        const uint64_t lo_bytes = an.imm;
        if (lo_bytes <= 64 && aux_bytes * 8 + out_bits <= an.bits) {
          if (aux_bytes * 8 + out_bits <= lo_bytes * 8) {
            return op(opcode, an.b, 0, out_bits, aux_bytes);
          }
          if (aux_bytes >= lo_bytes) {
            return op(opcode, an.a, 0, out_bits, aux_bytes - lo_bytes);
          }
        }
      }
      // `SUBPIECE(ZEXT(x), o)`
      if (is_op(a, static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT))) {
        const ValueId inner = nodes_[a].a;
        const unsigned ib = bits(inner);
        if (ib <= a_bits) {
          if (aux_bytes * 8 >= ib) {
            if (out_bits <= 64) return constant(0, out_bits);
            if (out_bits <= 128) return wide_constant({0, 0}, out_bits);
            return 0;
          }
          if (aux_bytes == 0 && out_bits == ib) return inner;
          if (aux_bytes * 8 + out_bits <= ib) return op(opcode, inner, 0, out_bits, aux_bytes);
        }
      }
      break;
    }

    case ghidra::CPUI_PIECE: {
      // Re-concatenating adjacent subpieces of the same value `x`:
      // `PIECE(SUBPIECE(x, o + lo_bytes), SUBPIECE(x, o), aux=lo_bytes)` -> `SUBPIECE(x, o, out_bits)`
      const uint64_t lo_bytes = aux_bytes;
      if (lo_bytes > 0 && lo_bytes <= 64) {
        const unsigned lo_bits = static_cast<unsigned>(lo_bytes * 8);
        if (b_bits == lo_bits && a_bits + lo_bits == out_bits &&
            is_op(a, static_cast<uint32_t>(ghidra::CPUI_SUBPIECE)) &&
            is_op(b, static_cast<uint32_t>(ghidra::CPUI_SUBPIECE))) {
          const Node an = nodes_[a];
          const Node bn = nodes_[b];
          if (an.a == bn.a && bn.imm <= 64 && an.imm == bn.imm + lo_bytes && bn.imm * 8 + out_bits <= bits(bn.a)) {
            return op(static_cast<uint32_t>(ghidra::CPUI_SUBPIECE), bn.a, 0, out_bits, bn.imm);
          }
        }
      }
      break;
    }

    default:
      break;
  }

  return 0;
}

ValueId ValueGraph::op(uint32_t opcode, ValueId a, ValueId b, unsigned out_bits, uint64_t aux_bytes) {
  if (a == 0 || a >= nodes_.size() || out_bits == 0 || out_bits > 512) {
    throw std::invalid_argument("ValueGraph::op invalid operand or output width");
  }
  if (b != 0 && b >= nodes_.size()) {
    throw std::invalid_argument("ValueGraph::op invalid second operand");
  }

  // Normalize operand widths for ops whose semantics coerce operands via ZExt/Trunc (matching `lower_pure_pcode_op`).
  if (is_same_width_binop(opcode)) {
    if (b == 0) throw std::invalid_argument("ValueGraph::op binary op missing rhs");
    if (bits(a) != out_bits) a = op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), a, 0, out_bits);
    if (bits(b) != out_bits) b = op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), b, 0, out_bits);
  } else if (is_same_width_unop(opcode)) {
    if (bits(a) != out_bits) a = op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), a, 0, out_bits);
  } else if (is_shift_op(opcode)) {
    if (b == 0) throw std::invalid_argument("ValueGraph::op shift missing rhs");
    if (bits(a) != out_bits) a = op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), a, 0, out_bits);
  } else if (is_cmp_or_carry_op(opcode)) {
    if (b == 0) throw std::invalid_argument("ValueGraph::op compare/carry missing rhs");
    if (bits(b) != bits(a)) b = op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), b, 0, bits(a));
  }

  // Canonicalize commutative operand order: put constants on RHS, otherwise smaller id on LHS.
  if (b != 0 && is_commutative_pcode_op(opcode)) {
    const bool a_const = (nodes_[a].kind == Kind::Constant);
    const bool b_const = (nodes_[b].kind == Kind::Constant);
    if ((a_const && !b_const) || (a_const == b_const && a > b)) {
      std::swap(a, b);
    }
  }

  if (ValueId s = simplified(opcode, a, b, out_bits, aux_bytes); s != 0) {
    return s;
  }

  const OpKey key{opcode, static_cast<uint16_t>(out_bits), a, b, aux_bytes};
  if (auto it = ops_.find(key); it != ops_.end()) {
    return it->second;
  }
  Node n;
  n.kind = Kind::Op;
  n.bits = static_cast<uint16_t>(out_bits);
  n.opcode = opcode;
  n.a = a;
  n.b = b;
  n.imm = aux_bytes;
  const ValueId id = add_node(n);
  ops_.emplace(key, id);
  return id;
}

ValueId ValueGraph::select(ValueId condition, ValueId if_nonzero, ValueId if_zero) {
  if (condition == 0 || condition >= nodes_.size() || if_nonzero == 0 || if_nonzero >= nodes_.size() || if_zero == 0 ||
      if_zero >= nodes_.size()) {
    throw std::invalid_argument("ValueGraph::select invalid operand");
  }
  const unsigned out_bits = bits(if_nonzero);
  if (out_bits != bits(if_zero)) {
    throw std::invalid_argument("ValueGraph::select mismatched arm widths");
  }
  if (if_nonzero == if_zero) return if_nonzero;
  if (auto c = constant_of(condition)) {
    return (*c != 0) ? if_nonzero : if_zero;
  }
  if (is_op(condition, static_cast<uint32_t>(ghidra::CPUI_BOOL_NEGATE))) {
    return select(nodes_[condition].a, if_zero, if_nonzero);
  }
  const OpKey key{kSelect, static_cast<uint16_t>(out_bits), if_nonzero, if_zero, condition};
  if (auto it = ops_.find(key); it != ops_.end()) {
    return it->second;
  }
  Node n;
  n.kind = Kind::Op;
  n.bits = static_cast<uint16_t>(out_bits);
  n.opcode = kSelect;
  n.a = if_nonzero;
  n.b = if_zero;
  n.imm = condition;
  const ValueId id = add_node(n);
  ops_.emplace(key, id);
  return id;
}

ValueId ValueGraph::image_load(ValueId address, unsigned bytes) {
  if (address == 0 || address >= nodes_.size() || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8)) {
    throw std::invalid_argument("ValueGraph::image_load requires valid address and bytes in {1,2,4,8}");
  }
  const unsigned out_bits = bytes * 8;
  const OpKey key{kImageLoad, static_cast<uint16_t>(out_bits), address, 0, bytes};
  if (auto it = ops_.find(key); it != ops_.end()) {
    return it->second;
  }
  Node n;
  n.kind = Kind::Op;
  n.bits = static_cast<uint16_t>(out_bits);
  n.opcode = kImageLoad;
  n.a = address;
  n.b = 0;
  n.imm = bytes;
  const ValueId id = add_node(n);
  ops_.emplace(key, id);
  return id;
}

std::optional<uint64_t> ValueGraph::apply(ValueId id, uint64_t a, uint64_t b, uint64_t condition,
                                          const ImageRead& image) const {
  if (id == 0 || id >= nodes_.size()) return std::nullopt;
  const Node& n = nodes_[id];
  if (n.bits == 0 || n.bits > 64) return std::nullopt;
  if (n.kind == Kind::Constant) return n.imm;
  if (n.kind != Kind::Op) return std::nullopt;

  if (n.opcode == kSelect) {
    const unsigned cb = bits(static_cast<ValueId>(n.imm));
    return (mask_bits(condition, cb) != 0) ? mask_bits(a, n.bits) : mask_bits(b, n.bits);
  }
  if (n.opcode == kImageLoad) {
    if (!image) return std::nullopt;
    const unsigned ab = bits(n.a);
    auto v = image(mask_bits(a, ab), static_cast<unsigned>(n.imm));
    if (!v) return std::nullopt;
    return mask_bits(*v, n.bits);
  }
  const unsigned ab = bits(n.a);
  const unsigned bb = (n.b != 0) ? bits(n.b) : 0;
  return eval_pure_pcode_op(n.opcode, a, ab, b, bb, n.bits, n.imm);
}

std::optional<uint64_t> ValueGraph::evaluate_given(ValueId id, const Given& given, const ImageRead& image) const {
  if (id == 0 || id >= nodes_.size() || nodes_[id].bits == 0 || nodes_[id].bits > 64) {
    return std::nullopt;
  }
  std::unordered_map<ValueId, std::optional<uint64_t>> memo;
  struct Frame {
    ValueId id;
    uint8_t stage;  // 0 = visit, 1 = combine (or select-branch after cond)
  };
  std::vector<Frame> stack;
  stack.push_back({id, 0});

  while (!stack.empty()) {
    const Frame f = stack.back();
    stack.pop_back();
    if (memo.contains(f.id)) continue;

    const Node& n = nodes_[f.id];
    if (f.stage == 0) {
      if (given) {
        if (auto g = given(f.id)) {
          memo.emplace(f.id, mask_bits(*g, n.bits));
          continue;
        }
      }
      if (n.kind == Kind::Constant) {
        memo.emplace(f.id, n.imm);
        continue;
      }
      if (n.kind == Kind::Unknown || n.bits == 0 || n.bits > 64) {
        memo.emplace(f.id, std::nullopt);
        continue;
      }
      if (n.opcode == kSelect) {
        const ValueId cond_id = static_cast<ValueId>(n.imm);
        stack.push_back({f.id, 1});
        if (!memo.contains(cond_id)) stack.push_back({cond_id, 0});
        continue;
      }
      if (n.opcode == kImageLoad) {
        stack.push_back({f.id, 1});
        if (!memo.contains(n.a)) stack.push_back({n.a, 0});
        continue;
      }
      stack.push_back({f.id, 1});
      if (n.b != 0 && !memo.contains(n.b)) stack.push_back({n.b, 0});
      if (!memo.contains(n.a)) stack.push_back({n.a, 0});
      continue;
    }

    if (n.opcode == kSelect) {
      const ValueId cond_id = static_cast<ValueId>(n.imm);
      const auto cv = memo[cond_id];
      if (!cv) {
        memo.emplace(f.id, std::nullopt);
        continue;
      }
      const ValueId chosen = (mask_bits(*cv, bits(cond_id)) != 0) ? n.a : n.b;
      if (f.stage == 1 && !memo.contains(chosen)) {
        stack.push_back({f.id, 2});
        stack.push_back({chosen, 0});
        continue;
      }
      const auto rv = memo[chosen];
      memo.emplace(f.id, rv ? std::optional<uint64_t>(mask_bits(*rv, n.bits)) : std::nullopt);
      continue;
    }

    if (n.opcode == kImageLoad) {
      const auto av = memo[n.a];
      if (!av) {
        memo.emplace(f.id, std::nullopt);
        continue;
      }
      memo.emplace(f.id, apply(f.id, *av, 0, 0, image));
      continue;
    }

    const auto av = memo[n.a];
    const auto bv = (n.b != 0) ? memo[n.b] : std::optional<uint64_t>(0);
    if (!av || !bv) {
      memo.emplace(f.id, std::nullopt);
      continue;
    }
    memo.emplace(f.id, apply(f.id, *av, *bv, 0, image));
  }

  auto it = memo.find(id);
  return (it != memo.end()) ? it->second : std::nullopt;
}

std::optional<uint64_t> ValueGraph::evaluate(ValueId id, const std::function<uint64_t(ValueId)>& unknown_value) const {
  return evaluate_given(
      id,
      [&](ValueId cur) -> std::optional<uint64_t> {
        if (nodes_[cur].kind == Kind::Unknown && unknown_value) {
          return unknown_value(cur);
        }
        return std::nullopt;
      },
      nullptr);
}

namespace {

bool is_may_trap_or_load_op(uint32_t opcode) {
  if (opcode == ValueGraph::kImageLoad) return true;
  switch (static_cast<ghidra::OpCode>(opcode)) {
    case ghidra::CPUI_INT_DIV:
    case ghidra::CPUI_INT_REM:
    case ghidra::CPUI_INT_SDIV:
    case ghidra::CPUI_INT_SREM:
      return true;
    default:
      return false;
  }
}

bool arm_needs_guard(const ValueGraph& graph, ValueId root, const std::unordered_map<ValueId, llvm::Value*>& emitted) {
  if (root == 0 || emitted.contains(root)) return false;
  std::unordered_set<ValueId> seen;
  std::vector<ValueId> work{root};
  while (!work.empty()) {
    const ValueId cur = work.back();
    work.pop_back();
    if (cur == 0 || cur >= graph.size() || emitted.contains(cur) || !seen.insert(cur).second) continue;
    const ValueGraph::Node& n = graph.node(cur);
    if (n.kind != ValueGraph::Kind::Op) continue;
    if (is_may_trap_or_load_op(n.opcode)) return true;
    if (n.opcode == ValueGraph::kSelect) {
      work.push_back(static_cast<ValueId>(n.imm));
      work.push_back(n.a);
      work.push_back(n.b);
    } else {
      if (n.a != 0) work.push_back(n.a);
      if (n.b != 0) work.push_back(n.b);
    }
  }
  return false;
}

llvm::Value* emit_value_impl(const ValueGraph& graph, ValueId id,
                             llvm::IRBuilder<llvm::ConstantFolder, llvm::IRBuilderDefaultInserter>& builder,
                             llvm::Module& mod, std::unordered_map<ValueId, llvm::Value*>& emitted,
                             const std::function<llvm::Value*(ValueId)>& unknown,
                             const std::function<llvm::Value*(ValueId, llvm::Value*)>& image_loaded,
                             llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs,
                             std::vector<ValueId>* scoped_inserts) {
  if (id == 0 || id >= graph.size()) return nullptr;
  if (auto it = emitted.find(id); it != emitted.end()) return it->second;

  auto record = [&](ValueId key, llvm::Value* val) {
    if (emitted.emplace(key, val).second && scoped_inserts) {
      scoped_inserts->push_back(key);
    }
  };

  // Iterative post-order lowering to avoid stack overflow on deep DAGs.
  // stage: 0 = visit, 1 = combine (pure/branchless), 2 = guarded diamond `kSelect` after cond emitted.
  struct Frame {
    ValueId id;
    uint8_t stage;
  };
  std::vector<Frame> stack;
  stack.push_back({id, 0});

  while (!stack.empty()) {
    const Frame f = stack.back();
    stack.pop_back();
    if (emitted.contains(f.id)) continue;

    const ValueGraph::Node& n = graph.node(f.id);
    if (n.kind == ValueGraph::Kind::Constant) {
      llvm::Type* ty = llvm::Type::getIntNTy(builder.getContext(), n.bits);
      record(f.id, llvm::ConstantInt::get(ty, n.imm));
      continue;
    }
    if (n.kind == ValueGraph::Kind::Unknown) {
      llvm::Value* uv = unknown ? unknown(f.id) : nullptr;
      if (!uv) {
        throw std::runtime_error("emit_value: missing unknown binding for ValueId " + std::to_string(f.id));
      }
      record(f.id, coerce_pcode_int(builder, uv, n.bits));
      continue;
    }
    if (auto w = graph.wide_constant_of(f.id)) {
      const uint64_t words[2] = {w->lo, w->hi};
      record(f.id, llvm::ConstantInt::get(builder.getContext(), llvm::APInt(n.bits, words)));
      continue;
    }

    if (f.stage == 0) {
      if (n.opcode == ValueGraph::kSelect) {
        const ValueId cond_id = static_cast<ValueId>(n.imm);
        if (arm_needs_guard(graph, n.a, emitted) || arm_needs_guard(graph, n.b, emitted)) {
          stack.push_back({f.id, 2});
          if (!emitted.contains(cond_id)) stack.push_back({cond_id, 0});
        } else {
          stack.push_back({f.id, 1});
          if (!emitted.contains(n.b)) stack.push_back({n.b, 0});
          if (!emitted.contains(n.a)) stack.push_back({n.a, 0});
          if (!emitted.contains(cond_id)) stack.push_back({cond_id, 0});
        }
      } else if (n.opcode == ValueGraph::kImageLoad) {
        stack.push_back({f.id, 1});
        if (!emitted.contains(n.a)) stack.push_back({n.a, 0});
      } else {
        stack.push_back({f.id, 1});
        if (n.b != 0 && !emitted.contains(n.b)) stack.push_back({n.b, 0});
        if (!emitted.contains(n.a)) stack.push_back({n.a, 0});
      }
      continue;
    }

    llvm::Value* res = nullptr;
    if (n.opcode == ValueGraph::kSelect && f.stage == 2) {
      const ValueId cond_id = static_cast<ValueId>(n.imm);
      llvm::Value* cv = emitted.at(cond_id);
      llvm::Value* cond_i1 =
          cv->getType()->isIntegerTy(1) ? cv : builder.CreateICmpNE(cv, llvm::ConstantInt::get(cv->getType(), 0));
      llvm::LLVMContext& ctx = builder.getContext();
      llvm::BasicBlock* split_bb = builder.GetInsertBlock();
      llvm::Function* fn = split_bb->getParent();
      llvm::BasicBlock* insert_before = split_bb->getNextNode();
      auto* then_bb = llvm::BasicBlock::Create(ctx, "sel_then", fn, insert_before);
      auto* else_bb = llvm::BasicBlock::Create(ctx, "sel_else", fn, insert_before);
      auto* merge_bb = llvm::BasicBlock::Create(ctx, "sel_merge", fn, insert_before);
      if (created_bbs) {
        created_bbs->push_back(then_bb);
        created_bbs->push_back(else_bb);
        created_bbs->push_back(merge_bb);
      }
      builder.CreateCondBr(cond_i1, then_bb, else_bb);

      std::vector<ValueId> arm_new;
      builder.SetInsertPoint(then_bb);
      llvm::Value* tv =
          emit_value_impl(graph, n.a, builder, mod, emitted, unknown, image_loaded, created_bbs, &arm_new);
      tv = coerce_pcode_int(builder, tv, n.bits);
      llvm::BasicBlock* then_end = builder.GetInsertBlock();
      builder.CreateBr(merge_bb);
      for (ValueId k : arm_new)
        emitted.erase(k);
      arm_new.clear();

      builder.SetInsertPoint(else_bb);
      llvm::Value* fv =
          emit_value_impl(graph, n.b, builder, mod, emitted, unknown, image_loaded, created_bbs, &arm_new);
      fv = coerce_pcode_int(builder, fv, n.bits);
      llvm::BasicBlock* else_end = builder.GetInsertBlock();
      builder.CreateBr(merge_bb);
      for (ValueId k : arm_new)
        emitted.erase(k);
      arm_new.clear();

      builder.SetInsertPoint(merge_bb);
      auto* phi = builder.CreatePHI(llvm::Type::getIntNTy(ctx, n.bits), 2);
      phi->addIncoming(tv, then_end);
      phi->addIncoming(fv, else_end);
      res = phi;
    } else if (n.opcode == ValueGraph::kSelect) {
      const ValueId cond_id = static_cast<ValueId>(n.imm);
      llvm::Value* cv = emitted.at(cond_id);
      llvm::Value* cond_i1 =
          cv->getType()->isIntegerTy(1) ? cv : builder.CreateICmpNE(cv, llvm::ConstantInt::get(cv->getType(), 0));
      llvm::Value* tv = coerce_pcode_int(builder, emitted.at(n.a), n.bits);
      llvm::Value* fv = coerce_pcode_int(builder, emitted.at(n.b), n.bits);
      res = builder.CreateSelect(cond_i1, tv, fv);
    } else if (n.opcode == ValueGraph::kImageLoad) {
      const unsigned ptr_bits = mod.getDataLayout().getPointerSizeInBits(kTargetAS);
      llvm::Value* addr_v = coerce_pcode_int(builder, emitted.at(n.a), ptr_bits);
      if (image_loaded) {
        res = image_loaded(f.id, addr_v);
      }
      if (!res) {
        llvm::Type* ptr_ty = llvm::PointerType::get(builder.getContext(), kTargetAS);
        llvm::Type* val_ty = llvm::Type::getIntNTy(builder.getContext(), n.bits);
        llvm::Value* ptr = builder.CreateIntToPtr(addr_v, ptr_ty);
        res = builder.CreateAlignedLoad(val_ty, ptr, llvm::Align(1));
      } else {
        res = coerce_pcode_int(builder, res, n.bits);
      }
    } else {
      if ((n.bits % 8u) != 0 && !is_boolean_pcode_op(n.opcode)) {
        throw std::runtime_error("emit_value: non-byte-multiple width " + std::to_string(n.bits) + " for opcode " +
                                 std::to_string(n.opcode));
      }
      llvm::SmallVector<llvm::Value*, 2> args;
      args.push_back(emitted.at(n.a));
      if (n.b != 0) args.push_back(emitted.at(n.b));
      const uint32_t out_bytes = (n.bits + 7u) / 8u;
      res = lower_pure_pcode_op(builder, mod, n.opcode, args, out_bytes, n.imm, created_bbs);
      if (!res) {
        throw std::runtime_error("emit_value: lower_pure_pcode_op failed for opcode " + std::to_string(n.opcode));
      }
      res = coerce_pcode_int(builder, res, n.bits);
    }
    record(f.id, res);
  }

  return emitted.at(id);
}

}  // namespace

llvm::Value* emit_value(const ValueGraph& graph, ValueId id,
                        llvm::IRBuilder<llvm::ConstantFolder, llvm::IRBuilderDefaultInserter>& builder,
                        llvm::Module& mod, std::unordered_map<ValueId, llvm::Value*>& emitted,
                        const std::function<llvm::Value*(ValueId)>& unknown,
                        const std::function<llvm::Value*(ValueId, llvm::Value*)>& image_loaded,
                        llvm::SmallVectorImpl<llvm::BasicBlock*>* created_bbs) {
  return emit_value_impl(graph, id, builder, mod, emitted, unknown, image_loaded, created_bbs, nullptr);
}

}  // namespace karyo
