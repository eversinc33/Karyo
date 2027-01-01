#include "block_eval_internal.hpp"
#include "eval_walk.hpp"

#include <karyo/pcode_lowering.hpp>
#include <karyo/pcode_normalize.hpp>
#include <karyo/x86_semantics.hpp>

#include <llvm/ADT/APInt.h>

#include <opcodes.hh>

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace karyo::concolic {

namespace {

using block_eval_detail::erase_u64_pair_range;
using block_eval_detail::mask_bits;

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

void BlockEvaluator::record_reg_dep(uint32_t coff, uint32_t sz) {
  if (!ctx_.cf_deps || sz == 0) return;
  for (const auto& p : ctx_.cf_deps->regs) {
    if (p.first == coff && p.second == sz) return;
  }
  ctx_.cf_deps->regs.emplace_back(coff, sz);
}

BlockEvaluator::EvalVal BlockEvaluator::coerce_val(const EvalVal& v, unsigned dst_bits) {
  if (v.id == 0) return EvalVal{ctx_.graph.constant(0, dst_bits)};
  const unsigned cur_bits = ctx_.graph.bits(v.id);
  if (cur_bits == dst_bits) return v;
  const ValueId src_id = materialize_for_symbolic(v);
  const ValueId coerced = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_ZEXT), src_id, 0, dst_bits);
  const bool keep_stk = v.is_stack_ptr && ctx_.env.opts().fresh_stack && dst_bits == ctx_.env.ptr_bits();
  if (is_stack_derived(v)) mark_stack_derived(coerced);
  std::optional<VA> keep_iat = (dst_bits == ctx_.env.ptr_bits()) ? v.iat_slot_va : std::nullopt;
  return EvalVal{coerced, keep_stk, keep_iat};
}

BlockEvaluator::EvalVal BlockEvaluator::eval_pure_op(uint32_t opcode, const EvalVal& a, const EvalVal& b,
                                                     unsigned out_bits, uint64_t aux) {
  const auto opc = static_cast<ghidra::OpCode>(opcode);
  const unsigned pbits = ctx_.env.ptr_bits();
  const bool fresh_stack = ctx_.env.opts().fresh_stack;
  auto ca = ctx_.graph.constant_of(a.id);
  auto cb = (b.id != 0) ? ctx_.graph.constant_of(b.id) : std::nullopt;
  bool a_stk = fresh_stack && a.is_stack_ptr;
  bool b_stk = fresh_stack && (b.id != 0) && b.is_stack_ptr;
  ValueId a_const_id = a.id;
  ValueId b_const_id = b.id;
  if (fresh_stack && ctx_.stack_base_val != 0) {
    if (!ca.has_value() && ctx_.graph.bits(a.id) == pbits) {
      if (auto sva =
              try_extract_stack_frame_va(ctx_.graph, a.id, ctx_.stack_base_val, ctx_.caller_stack_base_val, ctx_.env)) {
        ca = *sva;
        a_stk = true;
        a_const_id = ctx_.graph.constant(*sva, pbits);
      }
    }
    if (b.id != 0 && !cb.has_value() && ctx_.graph.bits(b.id) == pbits) {
      if (auto sva =
              try_extract_stack_frame_va(ctx_.graph, b.id, ctx_.stack_base_val, ctx_.caller_stack_base_val, ctx_.env)) {
        cb = *sva;
        b_stk = true;
        b_const_id = ctx_.graph.constant(*sva, pbits);
      }
    }
    if (ca.has_value() && a_stk && b.id != 0 && !cb.has_value() && !b_stk &&
        (opc == ghidra::CPUI_INT_LEFT || opc == ghidra::CPUI_INT_RIGHT || opc == ghidra::CPUI_INT_SRIGHT)) {
      if (auto sc = resolve_const(b.id, /*allow_smt=*/true)) {
        cb = *sc;
        b_const_id = ctx_.graph.constant(*sc, ctx_.graph.bits(b.id));
      }
    }
  }
  const uint64_t ca_v = ca.value_or(0);
  const uint64_t cb_v = cb.value_or(0);
  const bool both_const = ca.has_value() && (b.id == 0 || cb.has_value());
  const bool any_stk_const = both_const && (a_stk || b_stk) && ctx_.stack_base_val != 0;

  bool allow_const_fold = !any_stk_const;
  bool folded_is_stk = false;
  if (any_stk_const) {
    const bool a_valid =
        !a_stk || (ca.has_value() && ctx_.graph.bits(a.id) == pbits && ctx_.env.is_stack_frame_va(ca_v));
    const bool b_valid =
        !b_stk || (cb.has_value() && ctx_.graph.bits(b.id) == pbits && ctx_.env.is_stack_frame_va(cb_v));
    if (a_valid && b_valid) {
      const VA stk_base = ctx_.env.opts().stack_base;
      const bool align16 = ((stk_base & 0x0FULL) == 0);
      const uint64_t full_mask = mask_bits(~uint64_t{0}, pbits);

      switch (opc) {
        case ghidra::CPUI_INT_ADD:
          if (out_bits == pbits && (a_stk != b_stk)) {
            const uint64_t r = mask_bits(ca_v + cb_v, pbits);
            if (ctx_.env.is_stack_frame_va(r)) {
              allow_const_fold = true;
              folded_is_stk = true;
            }
          }
          break;

        case ghidra::CPUI_INT_SUB:
          if (out_bits == pbits && a_stk && !b_stk) {
            const uint64_t r = mask_bits(ca_v - cb_v, pbits);
            if (ctx_.env.is_stack_frame_va(r)) {
              allow_const_fold = true;
              folded_is_stk = true;
            }
          } else if (out_bits == pbits && a_stk && b_stk &&
                     ctx_.env.is_local_stack_va(ca_v) == ctx_.env.is_local_stack_va(cb_v)) {
            allow_const_fold = true;
            folded_is_stk = false;
          }
          break;

        case ghidra::CPUI_INT_AND:
          if (out_bits == pbits) {
            if (a_stk && b_stk) {
              if (ca_v == cb_v) {
                allow_const_fold = true;
                folded_is_stk = true;
              }
            } else if ((a_stk != b_stk) && align16) {
              const uint64_t stk_va = a_stk ? ca_v : cb_v;
              if (ctx_.env.is_local_stack_va(stk_va)) {
                const uint64_t m = mask_bits(a_stk ? cb_v : ca_v, pbits);
                const uint64_t cleared = full_mask ^ m;
                if (cleared <= 0x0FULL) {
                  const uint64_t r = stk_va & m;
                  if (ctx_.env.is_local_stack_va(r)) {
                    allow_const_fold = true;
                    folded_is_stk = true;
                  }
                } else if (m <= 0x0FULL) {
                  allow_const_fold = true;
                  folded_is_stk = false;
                }
              }
            }
          }
          break;

        case ghidra::CPUI_INT_OR:
          if (out_bits == pbits) {
            if (a_stk && b_stk) {
              if (ca_v == cb_v) {
                allow_const_fold = true;
                folded_is_stk = true;
              }
            } else if ((a_stk != b_stk) && align16) {
              const uint64_t stk_va = a_stk ? ca_v : cb_v;
              if (ctx_.env.is_local_stack_va(stk_va)) {
                const uint64_t m = mask_bits(a_stk ? cb_v : ca_v, pbits);
                if (m <= 0x0FULL) {
                  const uint64_t r = stk_va | m;
                  if (ctx_.env.is_local_stack_va(r)) {
                    allow_const_fold = true;
                    folded_is_stk = true;
                  }
                } else if (m == full_mask) {
                  allow_const_fold = true;
                  folded_is_stk = false;
                }
              }
            }
          }
          break;

        case ghidra::CPUI_INT_XOR:
          if (out_bits == pbits) {
            if (a_stk && b_stk) {
              if (ca_v == cb_v || (align16 && ctx_.env.is_local_stack_va(ca_v) && ctx_.env.is_local_stack_va(cb_v) &&
                                   ((ca_v ^ cb_v) <= 0x0FULL))) {
                allow_const_fold = true;
                folded_is_stk = false;
              }
            } else if ((a_stk != b_stk) && align16) {
              const uint64_t stk_va = a_stk ? ca_v : cb_v;
              if (ctx_.env.is_local_stack_va(stk_va)) {
                const uint64_t m = mask_bits(a_stk ? cb_v : ca_v, pbits);
                if (m <= 0x0FULL) {
                  const uint64_t r = stk_va ^ m;
                  if (ctx_.env.is_local_stack_va(r)) {
                    allow_const_fold = true;
                    folded_is_stk = true;
                  }
                }
              }
            }
          }
          break;

        case ghidra::CPUI_INT_MULT:
          if (out_bits == pbits && (a_stk != b_stk)) {
            const uint64_t c_other = mask_bits(a_stk ? cb_v : ca_v, pbits);
            if (c_other == 0) {
              allow_const_fold = true;
              folded_is_stk = false;
            } else if (c_other == 1) {
              allow_const_fold = true;
              folded_is_stk = true;
            }
          }
          break;

        case ghidra::CPUI_INT_LEFT:
        case ghidra::CPUI_INT_RIGHT:
          if (out_bits == pbits && a_stk && !b_stk) {
            if (cb_v == 0) {
              allow_const_fold = true;
              folded_is_stk = true;
            } else if (cb_v >= out_bits) {
              allow_const_fold = true;
              folded_is_stk = false;
            }
          }
          break;

        case ghidra::CPUI_INT_SRIGHT:
          if (out_bits == pbits && a_stk && !b_stk && cb_v == 0) {
            allow_const_fold = true;
            folded_is_stk = true;
          }
          break;

        case ghidra::CPUI_INT_ZEXT:
        case ghidra::CPUI_INT_SEXT:
          if (out_bits == pbits && a_stk) {
            allow_const_fold = true;
            folded_is_stk = true;
          }
          break;

        case ghidra::CPUI_SUBPIECE:
          if (out_bits == pbits && a_stk && aux == 0) {
            allow_const_fold = true;
            folded_is_stk = true;
          }
          break;

        case ghidra::CPUI_INT_EQUAL:
        case ghidra::CPUI_INT_NOTEQUAL:
          if (a_stk && b_stk && ctx_.env.is_local_stack_va(ca_v) == ctx_.env.is_local_stack_va(cb_v)) {
            allow_const_fold = true;
            folded_is_stk = false;
          } else if (a_stk != b_stk) {
            const uint64_t stk_va = a_stk ? ca_v : cb_v;
            const uint64_t c_other = mask_bits(a_stk ? cb_v : ca_v, pbits);
            if (ctx_.env.is_local_stack_va(stk_va) && c_other < (stk_va - stk_base)) {
              allow_const_fold = true;
              folded_is_stk = false;
            }
          }
          break;

        case ghidra::CPUI_INT_LESS:
          if (a_stk && b_stk && ctx_.env.is_local_stack_va(ca_v) == ctx_.env.is_local_stack_va(cb_v)) {
            allow_const_fold = true;
            folded_is_stk = false;
          } else if (a_stk && !b_stk && ctx_.env.is_local_stack_va(ca_v)) {
            const uint64_t c_other = mask_bits(cb_v, pbits);
            if (c_other <= (ca_v - stk_base)) {
              allow_const_fold = true;
              folded_is_stk = false;
            }
          } else if (!a_stk && b_stk && ctx_.env.is_local_stack_va(cb_v)) {
            const uint64_t c_other = mask_bits(ca_v, pbits);
            if (c_other < (cb_v - stk_base)) {
              allow_const_fold = true;
              folded_is_stk = false;
            }
          }
          break;

        case ghidra::CPUI_INT_LESSEQUAL:
          if (a_stk && b_stk && ctx_.env.is_local_stack_va(ca_v) == ctx_.env.is_local_stack_va(cb_v)) {
            allow_const_fold = true;
            folded_is_stk = false;
          } else if (a_stk && !b_stk && ctx_.env.is_local_stack_va(ca_v)) {
            const uint64_t c_other = mask_bits(cb_v, pbits);
            if (c_other < (ca_v - stk_base)) {
              allow_const_fold = true;
              folded_is_stk = false;
            }
          } else if (!a_stk && b_stk && ctx_.env.is_local_stack_va(cb_v)) {
            const uint64_t c_other = mask_bits(ca_v, pbits);
            if (c_other <= (cb_v - stk_base)) {
              allow_const_fold = true;
              folded_is_stk = false;
            }
          }
          break;

        case ghidra::CPUI_INT_CARRY:
          if (a_stk != b_stk) {
            const uint64_t stk_va = a_stk ? ca_v : cb_v;
            const uint64_t c_other = mask_bits(a_stk ? cb_v : ca_v, pbits);
            const VA stk_end = ctx_.env.stack_arena_end();
            if (ctx_.env.is_local_stack_va(stk_va) && stk_va <= full_mask && stk_va < stk_end &&
                c_other < (stk_end - stk_va) && c_other <= (full_mask - stk_va)) {
              allow_const_fold = true;
              folded_is_stk = false;
            }
          }
          break;

        default:
          break;
      }
    }
  }

  const bool fold_concrete = both_const && allow_const_fold;
  const ValueId a_id = fold_concrete ? a_const_id : materialize_for_symbolic(a);
  const ValueId b_id = (b.id == 0 || fold_concrete) ? b_const_id : materialize_for_symbolic(b);
  const ValueId res = ctx_.graph.op(opcode, a_id, b_id, out_bits, aux);

  if (fold_concrete && !any_stk_const && out_bits == pbits &&
      (opc == ghidra::CPUI_INT_ADD || opc == ghidra::CPUI_INT_SUB)) {
    const auto& rvas = ctx_.env.observed_reloc_vas();
    if (!rvas.empty()) {
      const bool ra = rvas.contains(ca_v);
      const bool rb = rvas.contains(cb_v);
      if (ra != rb && (opc == ghidra::CPUI_INT_ADD || ra)) {
        if (auto cr = ctx_.graph.constant_of(res)) {
          ctx_.env.record_reloc_va(*cr);
        }
      }
    }
  }

  std::optional<VA> out_iat;
  if (out_bits == pbits && a.iat_slot_va &&
      (opc == ghidra::CPUI_INT_ZEXT || (opc == ghidra::CPUI_SUBPIECE && aux == 0))) {
    out_iat = a.iat_slot_va;
  }

  // If symbolic simplification cancelled obfuscation back to `stack_base_val + const_rel` (local)
  // or `caller_stack_base_val + const_rel` (caller) inside its own region, recover the exact
  // concrete stack-frame VA without leaking synthetic address bits.
  if (fresh_stack && ctx_.stack_base_val != 0 && out_bits == pbits && !ctx_.graph.constant_of(res)) {
    if (auto sb_va =
            try_extract_stack_frame_va(ctx_.graph, res, ctx_.stack_base_val, ctx_.caller_stack_base_val, ctx_.env)) {
      return EvalVal{ctx_.graph.constant(*sb_va, pbits), /*stk=*/true, out_iat};
    }
  }

  bool out_stk = false;
  if (fresh_stack) {
    if (ctx_.graph.constant_of(res)) {
      out_stk = fold_concrete && any_stk_const && folded_is_stk && out_bits == pbits;
    } else if (opc != ghidra::CPUI_INT_EQUAL && opc != ghidra::CPUI_INT_NOTEQUAL && opc != ghidra::CPUI_INT_LESS &&
               opc != ghidra::CPUI_INT_LESSEQUAL && opc != ghidra::CPUI_INT_SLESS &&
               opc != ghidra::CPUI_INT_SLESSEQUAL && opc != ghidra::CPUI_INT_CARRY && opc != ghidra::CPUI_INT_SCARRY &&
               opc != ghidra::CPUI_INT_SBORROW) {
      if (is_stack_derived(a) || (b.id != 0 && is_stack_derived(b))) {
        mark_stack_derived(res);
        out_stk = (out_bits == pbits);
      }
    }
  }

  return EvalVal{res, out_stk, out_iat};
}

BlockEvaluator::EvalVal BlockEvaluator::read_reg(uint32_t coff, uint32_t sz) {
  if (sz == 0 || sz > EvalState::kMaxValueBytes) {
    throw std::runtime_error("BlockEvaluator::read_reg invalid size " + std::to_string(sz));
  }
  const uint32_t pb = ctx_.env.ptr_bytes();
  bool overridden[EvalState::kMaxValueBytes] = {};
  EvalCell override_cells[EvalState::kMaxValueBytes];
  bool any_overridden = false;
  if (ctx_.env.opts().fresh_stack && ctx_.stack_base_val != 0 && !meta_.reg_stack_ptr.empty()) {
    const uint64_t rd_end = static_cast<uint64_t>(coff) + sz;
    auto it = meta_.reg_stack_ptr.lower_bound(coff);
    if (it != meta_.reg_stack_ptr.begin()) {
      auto prev = std::prev(it);
      if (static_cast<uint64_t>(prev->first) + prev->second > coff) it = prev;
    }
    while (it != meta_.reg_stack_ptr.end() && it->first < rd_end) {
      const uint32_t base = it->first;
      const uint32_t bsz = it->second;
      if (bsz == pb && !(coff == base && sz == bsz)) {
        if (auto old_va = state_.read_known_reg(base, pb); old_va && ctx_.env.is_stack_frame_va(*old_va)) {
          const ValueId mat = materialize_stack_va(*old_va);
          const uint32_t ov_lo = std::max(coff, base);
          const uint32_t ov_hi = static_cast<uint32_t>(std::min(rd_end, static_cast<uint64_t>(base) + pb));
          for (uint32_t pos = ov_lo; pos < ov_hi; ++pos) {
            overridden[pos - coff] = true;
            override_cells[pos - coff] = EvalCell{mat, static_cast<uint8_t>(pos - base), 0, EvalCell::Part};
            any_overridden = true;
          }
        }
      }
      ++it;
    }
  }
  EvalCell buf[EvalState::kMaxValueBytes];
  bool all_known = true;
  uint32_t known_run_start = 0;
  bool in_known_run = false;
  uint32_t i = 0;
  while (i < sz) {
    EvalCell c = overridden[i] ? override_cells[i] : state_.reg_cell(coff + i);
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
      while (i + run < sz && run < 8u && !overridden[i + run] &&
             state_.reg_cell(coff + i + run).kind == EvalCell::Opaque) {
        ++run;
      }
      const uint64_t csid = ctx_.next_clobber_site_id++;
      const ValueId u = alloc_unknown(
          run * 8u, UnknownOrigin{UnknownOrigin::Kind::OpaqueReg, ctx_.node_id, 0, 0, coff + i, run, csid});
      // Memoize back into `state_` so repeated reads within this path share the same SSA value (`sub rax, rax == 0`).
      state_.write_reg(ctx_.graph, coff + i, run, u);
      if (ctx_.env.opts().fresh_stack) {
        for (uint32_t b = 0; b < run; ++b) {
          if (meta_.reg_stack_taint.contains(coff + i + b)) {
            mark_stack_derived(u);
            break;
          }
        }
      }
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
  bool is_stk = false;
  if (ctx_.env.opts().fresh_stack) {
    if (sz == pb && !any_overridden) {
      if (auto it = meta_.reg_stack_ptr.find(coff); it != meta_.reg_stack_ptr.end() && it->second == sz) {
        is_stk = true;
      }
    }
    if (any_overridden) {
      mark_stack_derived(*val);
    } else if (!is_stk && !all_known) {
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
  EvalVal v = coerce_val(raw_v, sz * 8u);
  const uint32_t pb = ctx_.env.ptr_bytes();
  if (ctx_.env.opts().fresh_stack && ctx_.stack_base_val != 0 && sz <= 8 && !ctx_.graph.constant_of(v.id) &&
      is_stack_derived(v)) {
    if (auto proven = try_prove_align16_stack_or_const(v.id, /*allow_stack_ptr=*/(sz == pb), /*allow_smt=*/true,
                                                       /*require_sole_stack_base_leaf=*/true)) {
      if (!proven->is_out_of_frame) {
        v = EvalVal{ctx_.graph.constant(proven->value, sz * 8u), proven->is_stack_ptr, v.iat_slot_va};
      } else {
        const unsigned pbits = ctx_.env.ptr_bits();
        const ValueId canon = (proven->value == 0)
                                  ? ctx_.stack_base_val
                                  : ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_ADD), ctx_.stack_base_val,
                                                  ctx_.graph.constant(proven->value, pbits), pbits);
        mark_stack_derived(canon);
        v = EvalVal{canon, /*stk=*/false, v.iat_slot_va};
      }
    }
  }

  // Compute sub-register write policy before erasing provenance so partial preserve-outer overwrites
  // materialize any overlapping concrete local-stack pointer instead of leaving raw synthetic bytes.
  const bool is_gpr64 = ctx_.env.layout().is_gpr64_base(coff);
  const SubRegWritePlan wr_plan = plan_subreg_write(ctx_.env.arch(), is_gpr64, is_gpr64 ? 8u : sz, 0u, sz);
  const uint32_t effective_sz = (wr_plan.policy == SubRegWritePolicy::ZeroExtendFull)
                                    ? (wr_plan.zero_hi_byte_offset + wr_plan.zero_hi_bytes)
                                    : sz;

  materialize_partial_reg_stack_ptrs(state_, meta_, coff, effective_sz);

  erase_u32_range(meta_.reg_stack_ptr, coff, sz);
  erase_iat_u32(meta_.reg_iat_slot, coff, sz, pb);
  for (uint32_t i = 0; i < sz; ++i) {
    meta_.reg_stack_taint.erase(coff + i);
  }

  const auto vc = ctx_.graph.constant_of(v.id);
  const bool track_concrete_stk =
      ctx_.env.opts().fresh_stack && sz == pb && v.is_stack_ptr && vc.has_value() && ctx_.env.is_stack_frame_va(*vc);
  const ValueId store_id = (v.is_stack_ptr && !track_concrete_stk) ? materialize_for_symbolic(v) : v.id;
  state_.write_reg(ctx_.graph, coff, sz, store_id);

  if (ctx_.env.opts().fresh_stack) {
    if (track_concrete_stk) {
      meta_.reg_stack_ptr[coff] = sz;
      for (uint32_t i = 0; i < sz; ++i)
        meta_.reg_stack_taint.insert(coff + i);
    } else if (!ctx_.graph.constant_of(store_id) && is_stack_derived(EvalVal{store_id, v.is_stack_ptr})) {
      mark_stack_derived(store_id);
      for (uint32_t i = 0; i < sz; ++i)
        meta_.reg_stack_taint.insert(coff + i);
    }
  }
  if (v.iat_slot_va && sz == pb) {
    meta_.reg_iat_slot[coff] = *v.iat_slot_va;
  }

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
      out_stop.fastfail_code = materialize_for_symbolic(cv);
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

      if (!ctx_.env.opts().concrete_cpuid.empty() &&
          !(ctx_.env.opts().fresh_stack && (eax_in.is_stack_ptr || ecx_in.is_stack_ptr))) {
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
      eff.value = materialize_for_symbolic(eax_in);
      eff.rhs = materialize_for_symbolic(ecx_in);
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
  std::map<uint64_t, std::pair<uint32_t, bool>> u_stk = unique_stack_ptr;
  std::map<uint64_t, std::pair<uint32_t, VA>> u_iat = unique_iat_slot;
  auto read_u = [&](const PCodeVarnode& vn) -> EvalVal {
    if (vn.space == VarnodeSpace::Unique) {
      return fall_eval.read_unique_with_prov(vn.offset, vn.size, u_stk, u_iat);
    }
    return fall_eval.read_vn(vn);
  };
  auto write_u = [&](const PCodeVarnode& vn, const EvalVal& v) {
    if (vn.space == VarnodeSpace::Unique) {
      fall_eval.write_unique_with_prov(vn.offset, vn.size, v, u_stk, u_iat);
      return;
    }
    fall_eval.write_vn(vn, v);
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
      b = (op.inputs[1] == op.inputs[0]) ? a : read_u(op.inputs[1]);
      aux = op.inputs[1].size;
    } else if (op.inputs.size() >= 2) {
      b = (op.inputs[1] == op.inputs[0]) ? a : read_u(op.inputs[1]);
    }
    write_u(*op.output, fall_eval.eval_pure_op(op.opcode, a, b, out_bits, aux));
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
  auto expand_stk_slots = [&](const std::map<uint32_t, uint32_t>& sm, const std::map<uint32_t, uint32_t>& other) {
    for (const auto& [soff, ssz] : sm) {
      auto oit = other.find(soff);
      bool any = (oit == other.end() || oit->second != ssz);
      for (uint32_t b = 0; b < ssz && soff + b < diff_reg.size() && !any; ++b) {
        if (diff_reg[soff + b]) {
          any = true;
        }
      }
      if (any) {
        for (uint32_t b = 0; b < ssz && soff + b < diff_reg.size(); ++b) {
          diff_reg[soff + b] = 1;
        }
      }
    }
  };
  expand_stk_slots(meta_.reg_stack_ptr, fall_meta.reg_stack_ptr);
  expand_stk_slots(fall_meta.reg_stack_ptr, meta_.reg_stack_ptr);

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
        if (auto c = ctx_.graph.constant_of(*v); c && ctx_.env.is_stack_frame_va(*c)) {
          return materialize_stack_va(*c);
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
  auto merge_unique_ptr_prov = [&](const std::map<uint64_t, std::pair<uint32_t, bool>>& prov,
                                   const std::map<uint64_t, std::pair<uint32_t, bool>>& other) {
    for (const auto& [uoff, p] : prov) {
      auto oit = other.find(uoff);
      bool any = (oit == other.end() || oit->second != p);
      for (uint32_t b = 0; b < p.first && !any; ++b) {
        if (diff_uoffs.contains(uoff + b)) {
          any = true;
        }
      }
      if (any) {
        for (uint32_t b = 0; b < p.first; ++b)
          diff_uoffs.insert(uoff + b);
      }
    }
  };
  merge_unique_ptr_prov(unique_stack_ptr, u_stk);
  merge_unique_ptr_prov(u_stk, unique_stack_ptr);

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
    const bool cond_stk = ctx_.env.opts().fresh_stack && is_stack_derived(EvalVal{cond_id, false});
    if (!sv || !fv) {
      for (uint32_t b = 0; b < sz; ++b) {
        state_.set_reg_cell(off + b, EvalCell::bulk_opaque());
      }
      if (ctx_.env.opts().fresh_stack && (skip_stk || fall_stk || cond_stk)) {
        for (uint32_t k = 0; k < sz; ++k)
          meta_.reg_stack_taint.insert(off + k);
      }
    } else {
      const ValueId sel = ctx_.graph.select(cond_id, *sv, *fv);
      state_.write_reg(ctx_.graph, off, sz, sel);
      if (ctx_.env.opts().fresh_stack && (skip_stk || fall_stk || cond_stk)) {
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
            if (auto c = ctx_.graph.constant_of(sv_m); c && ctx_.env.is_stack_frame_va(*c)) {
              sv_m = materialize_stack_va(*c);
            }
          }
          if (f_is_stk) {
            if (auto c = ctx_.graph.constant_of(fv_m); c && ctx_.env.is_stack_frame_va(*c)) {
              fv_m = materialize_stack_va(*c);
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
      uniques_[off] = EvalCell::bulk_opaque();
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
        if (ctx_.env.opts().fresh_stack &&
            (is_stack_derived(EvalVal{*sv, false}) || is_stack_derived(EvalVal{*fv, false}) ||
             is_stack_derived(EvalVal{cond_id, false}))) {
          mark_stack_derived(sel);
        }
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
  if (!fp.has(ConcolicOptions::ForkTrigger::Setcc) || !cinsn.is_setcc || cinsn.pcode.ops.empty()) return false;
  if (!fp.ranges.empty() && !in_va_ranges(cinsn.dis.va, fp.ranges)) return false;
  const PCodeOp& last_op = cinsn.pcode.ops.back();
  if (!last_op.output.has_value() || last_op.output->space != VarnodeSpace::Register || last_op.output->size != 1) {
    return false;
  }
  const uint32_t coff = ctx_.env.layout().resolve_sleigh_off(last_op.output->offset, 1);
  const EvalVal dst = read_reg(coff, 1);
  if (resolve_const(dst.id, /*allow_smt=*/true).has_value()) return false;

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
      materialize_partial_reg_stack_ptrs(arm.state, arm.meta, off, 1);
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
    // Build branch condition `addr == rhs_va1`, anchoring local-stack VAs to `StackBase + rel`
    // and caller-stack VAs to `CallerStackBase + rel` so runtime comparisons match lifted bases.
    const bool va1_is_stk_frame = ctx_.env.opts().fresh_stack && ctx_.stack_base_val != 0 &&
                                  ctx_.env.is_stack_frame_va(va1) && is_stack_derived(addr);
    const ValueId rhs_va1 = va1_is_stk_frame ? materialize_stack_va(va1) : ctx_.graph.constant(va1, pbits);
    if (ctx_.graph.node(addr.id).kind == ValueGraph::Kind::Op &&
        ctx_.graph.node(addr.id).opcode == ValueGraph::kSelect) {
      return ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), addr.id, rhs_va1, 8);
    }
    const ValueId diff = ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_SUB), addr.id, rhs_va1, pbits);
    return ctx_.graph.op(static_cast<uint32_t>(ghidra::CPUI_INT_EQUAL), diff, ctx_.graph.constant(0, pbits), 8);
  };

  auto expand_addr_for_two_val = [&](ValueId addr_id, const ValueFacts::Constraints*& out_path_ptr) -> ValueId {
    return expand_addr_with_align16_sb(addr_id, out_path_ptr);
  };

  auto read_vn_with_uprov = [&](const PCodeVarnode& vn) -> EvalVal {
    if (vn.space == VarnodeSpace::Unique) {
      return read_unique_with_prov(vn.offset, vn.size, unique_stack_ptr, unique_iat_slot);
    }
    return read_vn(vn);
  };

  auto write_vn_with_uprov = [&](const PCodeVarnode& vn, const EvalVal& v) {
    if (vn.space == VarnodeSpace::Unique) {
      write_unique_with_prov(vn.offset, vn.size, v, unique_stack_ptr, unique_iat_slot);
      return;
    }
    write_vn(vn, v);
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
              const bool old_may_be_stk =
                  ctx_.env.opts().fresh_stack && (meta_.stack_addr_escaped || meta_.sym_stack_ptr_spilled ||
                                                  (!meta_.mem_stack_ptr.empty() && may_alias_local_stack(addr)));
              if (old_may_be_stk) mark_stack_derived(old_v);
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

          // Check 2-valued concrete load when explicitly enabled by `fork_policy` (`"two_val_load"`).
          const auto& fp = ctx_.env.opts().fork_policy;
          if (!resolve_mem_va(addr.id).has_value() && fp.has(ConcolicOptions::ForkTrigger::TwoValLoad) &&
              (fp.ranges.empty() || in_va_ranges(insn_va, fp.ranges))) {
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
                  if (mid_insn && op.output->space == VarnodeSpace::Unique) {
                    arm_ev.write_unique_with_prov(op.output->offset, op.output->size, chosen_v, arm.unique_stack_ptr,
                                                  arm.unique_iat_slot);
                  } else {
                    arm_ev.write_vn(*op.output, chosen_v);
                  }
                  arm.extra_constraints = ctx_.facts.constraints_that(exp_addr, chosen_va, /*differs=*/false);
                  for (const auto& [k, v] : ctx_.facts.decided_by(exp_addr, chosen_va)) {
                    if (k != ctx_.stack_base_val && k != ctx_.caller_stack_base_val) arm.extra_known[k] = v;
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
            const bool chosen_is_stk = ctx_.env.opts().fresh_stack && ctx_.env.is_stack_frame_va(chosen_va);
            const EvalVal forced_addr{ctx_.graph.constant(chosen_va, pbits), chosen_is_stk, std::nullopt};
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
                    if (k != ctx_.stack_base_val && k != ctx_.caller_stack_base_val) arm.extra_known[k] = v;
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
          const auto ca = (ctx_.env.opts().fresh_stack && a.is_stack_ptr) ? std::nullopt : resolve_const(a.id);
          const auto cb = (ctx_.env.opts().fresh_stack && b.is_stack_ptr) ? std::nullopt : resolve_const(b.id);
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
          const bool div_stk = ctx_.env.opts().fresh_stack && (is_stack_derived(a) || is_stack_derived(b));
          if (provably_safe) {
            const ValueId res =
                ctx_.graph.op(op.opcode, materialize_for_symbolic(a), ctx_.graph.constant(*cb, out_bits), out_bits);
            if (div_stk) mark_stack_derived(res);
            write_vn_with_uprov(*op.output, EvalVal{res});
            break;
          }
          // Potentially trapping symbolic division/remainder: emit non-hoistable ordered `EvalEffect::DivRem`.
          const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
          const ValueId res = alloc_unknown(out_bits, UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id,
                                                                    eff_idx, 0, 0, op.output->size, 0});
          if (div_stk) mark_stack_derived(res);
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
          if (auto cc = resolve_const(cond_v.id, /*allow_smt=*/true)) {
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
            if (target == insn_next_va) {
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
            stop.fastfail_code = materialize_for_symbolic(cv);
            return stop;
          }
          std::vector<ValueId> uargs;
          uargs.reserve(op.inputs.size() > 1 ? op.inputs.size() - 1 : 0);
          for (size_t k = 1; k < op.inputs.size(); ++k) {
            uargs.push_back(materialize_for_symbolic(read_vn_with_uprov(op.inputs[k])));
          }
          llvm::SmallVector<uint32_t, 4> uarg_bytes;
          bool all_byte_aligned = op.output.has_value();
          if (all_byte_aligned) {
            uarg_bytes.reserve(uargs.size());
            for (ValueId ua : uargs) {
              const unsigned bits = ctx_.graph.bits(ua);
              if (bits == 0 || (bits % 8u) != 0) {
                all_byte_aligned = false;
                break;
              }
              uarg_bytes.push_back(bits / 8u);
            }
          }
          const bool pure_widths_ok =
              all_byte_aligned && pure_pcode_userop_supports_widths(uname, uarg_bytes, op.output->size);
          bool any_uarg_stk = false;
          if (ctx_.env.opts().fresh_stack) {
            for (ValueId ua : uargs) {
              if (is_stack_derived(EvalVal{ua, false})) {
                any_uarg_stk = true;
                break;
              }
            }
          }
          if (pure_widths_ok) {
            const uint32_t eff_idx = static_cast<uint32_t>(effects_.size());
            const ValueId res = alloc_unknown(
                op.output->size * 8u,
                UnknownOrigin{UnknownOrigin::Kind::EffectResult, ctx_.node_id, eff_idx, 0, 0, op.output->size, 0});
            if (any_uarg_stk) mark_stack_derived(res);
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
          const bool opaque_res_stk =
              ctx_.env.opts().fresh_stack &&
              (any_uarg_stk || meta_.stack_addr_escaped || meta_.sym_stack_ptr_spilled ||
               !meta_.mem_stack_ptr.empty() || !meta_.reg_stack_taint.empty() || !meta_.reg_stack_ptr.empty());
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
            if (opaque_res_stk) mark_stack_derived(eff.result);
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

          write_vn_with_uprov(*op.output, eval_pure_op(op.opcode, a, b, out_bits, aux));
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
