#include <karyo/pcode_normalize.hpp>
#include <karyo/x86_reg_layout.hpp>

#include "opcodes.hh"

#include <algorithm>
#include <cstddef>

namespace karyo {

namespace {

bool is_const_val(const PCodeVarnode& vn, uint64_t val) {
  return vn.space == VarnodeSpace::Const && vn.offset == val;
}

PCodeVarnode make_const_vn(uint64_t val, uint32_t sz) {
  PCodeVarnode vn;
  vn.space = VarnodeSpace::Const;
  vn.offset = val;
  vn.size = sz;
  return vn;
}

PCodeOp make_op(ghidra::OpCode opc, std::optional<PCodeVarnode> out, std::vector<PCodeVarnode> ins) {
  PCodeOp op;
  op.opcode = static_cast<uint32_t>(opc);
  op.output = std::move(out);
  op.inputs = std::move(ins);
  return op;
}

class UniqueAllocator {
 public:
  explicit UniqueAllocator(const std::vector<PCodeOp>& ops) {
    auto bump = [&](const PCodeVarnode& vn) {
      if (vn.space == VarnodeSpace::Unique) {
        const uint64_t end = (vn.offset + vn.size + 15ULL) & ~15ULL;
        if (end > next_uniq_) next_uniq_ = end;
      }
    };
    for (const auto& op : ops) {
      if (op.output) bump(*op.output);
      for (const auto& in : op.inputs) {
        bump(in);
      }
    }
  }

  PCodeVarnode alloc(uint32_t sz) {
    PCodeVarnode vn;
    vn.space = VarnodeSpace::Unique;
    vn.offset = next_uniq_;
    vn.size = sz;
    next_uniq_ += (sz + 15ULL) & ~15ULL;
    return vn;
  }

 private:
  uint64_t next_uniq_ = uint64_t{1} << 28;
};

bool has_branch_targeting(const std::vector<PCodeOp>& ops, int64_t target_idx) {
  for (size_t i = 0; i < ops.size(); ++i) {
    const auto opc = static_cast<ghidra::OpCode>(ops[i].opcode);
    if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !ops[i].inputs.empty() &&
        ops[i].inputs[0].space == VarnodeSpace::Const) {
      const int64_t target = static_cast<int64_t>(i) + sext_pcode_rel(ops[i].inputs[0]);
      if (target == target_idx) return true;
    }
  }
  return false;
}

bool is_of_reg(const PCodeVarnode& vn) {
  return vn.space == VarnodeSpace::Register && vn.offset == X86FlagOffsets::kOF && vn.size == 1;
}

bool is_cf_reg(const PCodeVarnode& vn) {
  return vn.space == VarnodeSpace::Register && vn.offset == X86FlagOffsets::kCF && vn.size == 1;
}

bool writes_overlap(const PCodeOp& op, const PCodeVarnode& vn) {
  if (!op.output || op.output->space != vn.space || op.output->size == 0 || vn.size == 0) return false;
  return op.output->offset < vn.offset + vn.size && vn.offset < op.output->offset + op.output->size;
}

/// Normalize SLEIGH's bit-by-bit intra-instruction loops for `bsf`, `bsr`, and `tzcnt` into
/// branchless pure P-Code using `CPUI_LZCOUNT`, preserving all surrounding SLEIGH flag writes,
/// memory loads, and partial/32-bit register writes.
void normalize_bitscan_loops(PCodeInsn& insn) {
  auto& ops = insn.ops;
  if (ops.size() < 6) return;

  // Locate a unique backward relative CPUI_BRANCH.
  int64_t back_idx = -1;
  int64_t loop_idx = -1;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i].opcode == ghidra::CPUI_BRANCH && !ops[i].inputs.empty() &&
        ops[i].inputs[0].space == VarnodeSpace::Const) {
      int64_t target = static_cast<int64_t>(i) + sext_pcode_rel(ops[i].inputs[0]);
      if (target >= 0 && target < static_cast<int64_t>(i)) {
        if (back_idx >= 0) return;  // More than one backward branch
        back_idx = static_cast<int64_t>(i);
        loop_idx = target;
      }
    }
  }
  if (back_idx < 0 || loop_idx < 0) return;

  const int64_t done_idx = back_idx + 1;

  // Require an exit CBRANCH inside [loop_idx, back_idx) targeting `done_idx`.
  int64_t exit_cb_idx = -1;
  for (int64_t i = loop_idx; i < back_idx; ++i) {
    if (ops[i].opcode == ghidra::CPUI_CBRANCH && ops[i].inputs.size() >= 2 &&
        ops[i].inputs[0].space == VarnodeSpace::Const) {
      int64_t target = i + sext_pcode_rel(ops[i].inputs[0]);
      if (target == done_idx) {
        if (exit_cb_idx >= 0) return;
        exit_cb_idx = i;
      } else {
        return;  // Unexpected branch inside loop
      }
    }
  }
  if (exit_cb_idx < 0) return;

  enum class ScanKind { None, Bsf, Bsr, Tzcnt };
  ScanKind kind = ScanKind::None;
  PCodeVarnode counter_vn{};
  PCodeVarnode src_vn{};

  // Pattern A (BSF):
  //   t1 = INT_RIGHT(src, u)
  //   t2 = INT_AND(t1, 1)
  //   ... exit CBRANCH on (t2 != 0) -> done_idx
  //   u = INT_ADD(u, 1)
  //   BRANCH -> loop_idx
  for (int64_t i = loop_idx; i < exit_cb_idx && kind == ScanKind::None; ++i) {
    if (ops[i].opcode == ghidra::CPUI_INT_RIGHT && ops[i].output && ops[i].inputs.size() == 2) {
      const PCodeVarnode& cand_src = ops[i].inputs[0];
      const PCodeVarnode& u = ops[i].inputs[1];
      const PCodeVarnode& shifted = *ops[i].output;
      if (u.size != 2 && u.size != 4 && u.size != 8) continue;
      if (cand_src.size != u.size) continue;
      bool found_and1 = false;
      for (int64_t j = i + 1; j < exit_cb_idx; ++j) {
        if (ops[j].opcode == ghidra::CPUI_INT_AND && ops[j].inputs.size() == 2 &&
            ((ops[j].inputs[0] == shifted && is_const_val(ops[j].inputs[1], 1)) ||
             (ops[j].inputs[1] == shifted && is_const_val(ops[j].inputs[0], 1)))) {
          found_and1 = true;
          break;
        }
      }
      bool found_inc = false;
      for (int64_t j = exit_cb_idx + 1; j < back_idx; ++j) {
        if (ops[j].opcode == ghidra::CPUI_INT_ADD && ops[j].output && *ops[j].output == u &&
            ops[j].inputs.size() == 2 &&
            ((ops[j].inputs[0] == u && is_const_val(ops[j].inputs[1], 1)) ||
             (ops[j].inputs[1] == u && is_const_val(ops[j].inputs[0], 1)))) {
          found_inc = true;
          break;
        }
      }
      if (found_and1 && found_inc) {
        kind = ScanKind::Bsf;
        counter_vn = u;
        src_vn = cand_src;
      }
    }
  }

  // Pattern B (BSR):
  //   t1 = INT_RIGHT(src, u)
  //   ... exit CBRANCH on (t1 != 0) -> done_idx
  //   u = INT_SUB(u, 1)  [or INT_ADD(u, -1)]
  //   BRANCH -> loop_idx
  for (int64_t i = loop_idx; i < exit_cb_idx && kind == ScanKind::None; ++i) {
    if (ops[i].opcode == ghidra::CPUI_INT_RIGHT && ops[i].output && ops[i].inputs.size() == 2) {
      const PCodeVarnode& cand_src = ops[i].inputs[0];
      const PCodeVarnode& u = ops[i].inputs[1];
      if (u.size != 2 && u.size != 4 && u.size != 8) continue;
      if (cand_src.size != u.size) continue;
      uint64_t all_ones = (u.size == 8) ? ~0ULL : ((1ULL << (u.size * 8)) - 1ULL);
      bool found_dec = false;
      for (int64_t j = exit_cb_idx + 1; j < back_idx; ++j) {
        if (ops[j].output && *ops[j].output == u && ops[j].inputs.size() == 2) {
          if (ops[j].opcode == ghidra::CPUI_INT_SUB && ops[j].inputs[0] == u && is_const_val(ops[j].inputs[1], 1)) {
            found_dec = true;
            break;
          }
          if (ops[j].opcode == ghidra::CPUI_INT_ADD &&
              ((ops[j].inputs[0] == u && is_const_val(ops[j].inputs[1], all_ones)) ||
               (ops[j].inputs[1] == u && is_const_val(ops[j].inputs[0], all_ones)))) {
            found_dec = true;
            break;
          }
        }
      }
      if (found_dec) {
        kind = ScanKind::Bsr;
        counter_vn = u;
        src_vn = cand_src;
      }
    }
  }

  // Pattern C (TZCNT):
  //   t0 = INT_AND(u2, 1)
  //   ... exit CBRANCH on (t0 != 0) -> done_idx
  //   u = INT_ADD(u, 1)
  //   t2 = INT_RIGHT(u2, 1)
  //   u2 = INT_OR(t2, 1 << (bw - 1))
  //   BRANCH -> loop_idx
  for (int64_t i = loop_idx; i < exit_cb_idx && kind == ScanKind::None; ++i) {
    if (ops[i].opcode == ghidra::CPUI_INT_AND && ops[i].output && ops[i].inputs.size() == 2 &&
        (is_const_val(ops[i].inputs[1], 1) || is_const_val(ops[i].inputs[0], 1))) {
      const PCodeVarnode& u2 = is_const_val(ops[i].inputs[1], 1) ? ops[i].inputs[0] : ops[i].inputs[1];
      if (u2.size != 2 && u2.size != 4 && u2.size != 8) continue;
      const uint64_t msb = 1ULL << (u2.size * 8 - 1);
      bool found_shift_or = false;
      bool found_inc = false;
      PCodeVarnode cand_u{};
      for (int64_t j = exit_cb_idx + 1; j < back_idx; ++j) {
        if (ops[j].opcode == ghidra::CPUI_INT_ADD && ops[j].output && ops[j].inputs.size() == 2 &&
            ops[j].output->size == u2.size &&
            ((*ops[j].output == ops[j].inputs[0] && is_const_val(ops[j].inputs[1], 1)) ||
             (*ops[j].output == ops[j].inputs[1] && is_const_val(ops[j].inputs[0], 1)))) {
          cand_u = *ops[j].output;
          found_inc = true;
        }
        if (ops[j].opcode == ghidra::CPUI_INT_OR && ops[j].output && *ops[j].output == u2 &&
            ops[j].inputs.size() == 2 && (is_const_val(ops[j].inputs[1], msb) || is_const_val(ops[j].inputs[0], msb))) {
          found_shift_or = true;
        }
      }
      if (found_inc && found_shift_or) {
        kind = ScanKind::Tzcnt;
        counter_vn = cand_u;
        src_vn = u2;
      }
    }
  }

  if (kind == ScanKind::None) return;

  // Include an immediately-preceding early-exit `CBRANCH -> done_idx` only when its condition is
  // defined as `CPUI_INT_EQUAL(src_vn, 0)` (directly or through `ZF = (src == 0); cond = (ZF == 1)` / `COPY`).
  int64_t rep_start = loop_idx;
  if (rep_start > 0 && ops[rep_start - 1].opcode == ghidra::CPUI_CBRANCH && ops[rep_start - 1].inputs.size() >= 2 &&
      ops[rep_start - 1].inputs[0].space == VarnodeSpace::Const &&
      (rep_start - 1) + sext_pcode_rel(ops[rep_start - 1].inputs[0]) == done_idx) {
    PCodeVarnode cur_vn = ops[rep_start - 1].inputs[1];
    bool is_zero_check = false;
    int64_t scan_end = rep_start - 2;
    for (int hop = 0; hop < 3 && !is_zero_check; ++hop) {
      int64_t def_idx = -1;
      for (int64_t k = scan_end; k >= 0; --k) {
        if (ops[k].output && *ops[k].output == cur_vn) {
          def_idx = k;
          break;
        }
      }
      if (def_idx < 0) break;
      const auto& dop = ops[static_cast<size_t>(def_idx)];
      if (dop.opcode == ghidra::CPUI_INT_EQUAL && dop.inputs.size() == 2 &&
          ((dop.inputs[0] == src_vn && is_const_val(dop.inputs[1], 0)) ||
           (dop.inputs[1] == src_vn && is_const_val(dop.inputs[0], 0)))) {
        is_zero_check = true;
      } else if (dop.opcode == ghidra::CPUI_COPY && dop.inputs.size() == 1) {
        cur_vn = dop.inputs[0];
        scan_end = def_idx - 1;
      } else if (dop.opcode == ghidra::CPUI_INT_EQUAL && dop.inputs.size() == 2 &&
                 (is_const_val(dop.inputs[1], 1) || is_const_val(dop.inputs[0], 1))) {
        cur_vn = is_const_val(dop.inputs[1], 1) ? dop.inputs[0] : dop.inputs[1];
        scan_end = def_idx - 1;
      } else {
        break;
      }
    }
    if (is_zero_check) {
      --rep_start;
    }
  }

  // Ensure no other relative branches jump into [rep_start, back_idx].
  for (size_t i = 0; i < ops.size(); ++i) {
    if (static_cast<int64_t>(i) >= rep_start && static_cast<int64_t>(i) <= back_idx) continue;
    if ((ops[i].opcode == ghidra::CPUI_BRANCH || ops[i].opcode == ghidra::CPUI_CBRANCH) && !ops[i].inputs.empty() &&
        ops[i].inputs[0].space == VarnodeSpace::Const) {
      int64_t target = static_cast<int64_t>(i) + sext_pcode_rel(ops[i].inputs[0]);
      if (target >= rep_start && target <= back_idx) return;
    }
  }

  UniqueAllocator uniq(ops);
  const uint32_t sz = counter_vn.size;
  const uint64_t bw = static_cast<uint64_t>(sz) * 8ULL;
  std::vector<PCodeOp> repl;
  auto emit = [&](ghidra::OpCode opc, PCodeVarnode out, std::vector<PCodeVarnode> ins) {
    repl.push_back(make_op(opc, std::move(out), std::move(ins)));
  };

  // Compute raw bit index (for non-zero input) via CPUI_LZCOUNT:
  //   BSR:   (bw - 1) - lzcount(src)
  //   BSF/TZCNT: (bw - 1) - lzcount(src & -src)
  PCodeVarnode lz_in = src_vn;
  if (kind == ScanKind::Bsf || kind == ScanKind::Tzcnt) {
    PCodeVarnode neg_src = uniq.alloc(sz);
    PCodeVarnode lsb = uniq.alloc(sz);
    emit(ghidra::CPUI_INT_2COMP, neg_src, {src_vn});
    emit(ghidra::CPUI_INT_AND, lsb, {src_vn, neg_src});
    lz_in = lsb;
  }
  PCodeVarnode lz = uniq.alloc(sz);
  PCodeVarnode idx = uniq.alloc(sz);
  emit(ghidra::CPUI_LZCOUNT, lz, {lz_in});
  emit(ghidra::CPUI_INT_SUB, idx, {make_const_vn(bw - 1, sz), lz});

  // Branchless zero-input handling matching SLEIGH semantics:
  //   BSF:   src == 0 ? 0      : idx
  //   BSR:   src == 0 ? bw - 1 : idx
  //   TZCNT: src == 0 ? bw     : idx
  PCodeVarnode is_zero = uniq.alloc(1);
  PCodeVarnode is_zero_ext = uniq.alloc(sz);
  PCodeVarnode zmask = uniq.alloc(sz);
  PCodeVarnode nzmask = uniq.alloc(sz);
  PCodeVarnode nz_part = uniq.alloc(sz);
  emit(ghidra::CPUI_INT_EQUAL, is_zero, {src_vn, make_const_vn(0, sz)});
  emit(ghidra::CPUI_INT_ZEXT, is_zero_ext, {is_zero});
  emit(ghidra::CPUI_INT_2COMP, zmask, {is_zero_ext});
  emit(ghidra::CPUI_INT_NEGATE, nzmask, {zmask});
  emit(ghidra::CPUI_INT_AND, nz_part, {idx, nzmask});

  if (kind == ScanKind::Bsf) {
    emit(ghidra::CPUI_COPY, counter_vn, {nz_part});
  } else {
    uint64_t zero_val = (kind == ScanKind::Bsr) ? (bw - 1) : bw;
    PCodeVarnode z_part = uniq.alloc(sz);
    emit(ghidra::CPUI_INT_AND, z_part, {make_const_vn(zero_val, sz), zmask});
    emit(ghidra::CPUI_INT_OR, counter_vn, {nz_part, z_part});
  }

  adjust_relative_pcode_branches_on_replace(ops, rep_start, back_idx, static_cast<int64_t>(repl.size()));

  ops.erase(ops.begin() + rep_start, ops.begin() + back_idx + 1);
  ops.insert(ops.begin() + rep_start, repl.begin(), repl.end());
}

/// Normalize one-bit `SHR` (`D0 /5`, `D1 /5`) so `OF` receives the pre-shift MSB (`operand s< 0`)
/// instead of SLEIGH's constant `0`.
void normalize_shr1_of(PCodeInsn& insn) {
  auto& ops = insn.ops;
  for (size_t i = 0; i + 1 < ops.size(); ++i) {
    if (ops[i].opcode != ghidra::CPUI_COPY || !ops[i].output || !is_of_reg(*ops[i].output) ||
        ops[i].inputs.size() != 1 || !is_const_val(ops[i].inputs[0], 0)) {
      continue;
    }

    auto make_of_sless = [](const PCodeVarnode& of_vn, const PCodeVarnode& operand) -> PCodeOp {
      return make_op(ghidra::CPUI_INT_SLESS, of_vn, {operand, make_const_vn(0, operand.size)});
    };

    const auto& next = ops[i + 1];
    if (next.opcode == ghidra::CPUI_INT_RIGHT && next.inputs.size() == 2 && is_const_val(next.inputs[1], 1)) {
      ops[i] = make_of_sless(*ops[i].output, next.inputs[0]);
      continue;
    }

    if (i + 2 < ops.size() && next.opcode == ghidra::CPUI_LOAD && next.output &&
        !has_branch_targeting(ops, static_cast<int64_t>(i + 1))) {
      const auto& sh = ops[i + 2];
      if (sh.opcode == ghidra::CPUI_INT_RIGHT && sh.inputs.size() == 2 && sh.inputs[0] == *next.output &&
          is_const_val(sh.inputs[1], 1)) {
        PCodeVarnode of_vn = *ops[i].output;
        PCodeOp load_op = std::move(ops[i + 1]);
        PCodeVarnode loaded_vn = *load_op.output;
        ops[i] = std::move(load_op);
        ops[i + 1] = make_of_sless(of_vn, loaded_vn);
        ++i;
      }
    }
  }
}

/// Normalize variable/immediate `RCL` and `RCR` (`C0/C1/D2/D3 /2` and `/3`) so `OF` is updated
/// whenever the masked rotate count (`COUNT & 0x3F` for 64-bit, `COUNT & 0x1F` for 8/16/32-bit)
/// equals 1 (`RCL`: `MSB(result) ^ CF`; `RCR`: `MSB(result) ^ MSB-1(result)`), preserving `OF`
/// otherwise.
void normalize_rcl_rcr_of(PCodeInsn& insn) {
  auto& ops = insn.ops;
  if (ops.size() < 8) return;

  int64_t cf_write_idx = -1;
  PCodeVarnode cf_vn{};
  for (size_t i = 0; i < ops.size(); ++i) {
    const auto opc = static_cast<ghidra::OpCode>(ops[i].opcode);
    if (opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH || opc == ghidra::CPUI_BRANCHIND ||
        opc == ghidra::CPUI_CALL || opc == ghidra::CPUI_CALLIND || opc == ghidra::CPUI_CALLOTHER ||
        opc == ghidra::CPUI_RETURN) {
      return;
    }
    if (ops[i].output && is_of_reg(*ops[i].output)) {
      return;
    }
    if (ops[i].output && is_cf_reg(*ops[i].output)) {
      cf_write_idx = static_cast<int64_t>(i);
      cf_vn = *ops[i].output;
    }
  }
  if (cf_write_idx < 0) return;

  auto find_last_def_before = [&](size_t before_idx, const PCodeVarnode& vn) -> int64_t {
    for (int64_t k = static_cast<int64_t>(before_idx) - 1; k >= 0; --k) {
      const auto& op = ops[static_cast<size_t>(k)];
      if (!writes_overlap(op, vn)) continue;
      if (*op.output == vn) return k;
      return -2;  // Partial overlap
    }
    return -1;
  };

  auto has_later_write = [&](size_t after_idx, const PCodeVarnode& vn) -> bool {
    for (size_t k = after_idx + 1; k < ops.size(); ++k) {
      if (writes_overlap(ops[k], vn)) return true;
    }
    return false;
  };

  enum class CountKind { NoMatch, ConstNonOne, ConstOne, Dynamic };
  auto classify_masked_count = [&](int64_t def_idx, const PCodeVarnode& vn, uint64_t expected_mask) -> CountKind {
    if (def_idx < 0 || has_later_write(static_cast<size_t>(def_idx), vn)) return CountKind::NoMatch;
    const auto& mop = ops[static_cast<size_t>(def_idx)];
    if (mop.opcode == ghidra::CPUI_COPY && mop.inputs.size() == 1 && mop.inputs[0].space == VarnodeSpace::Const) {
      return (mop.inputs[0].offset == 1) ? CountKind::ConstOne : CountKind::ConstNonOne;
    }
    if (mop.opcode == ghidra::CPUI_INT_AND && mop.inputs.size() == 2) {
      const bool rhs_is_mask = is_const_val(mop.inputs[1], expected_mask);
      const bool lhs_is_mask = is_const_val(mop.inputs[0], expected_mask);
      if (rhs_is_mask || lhs_is_mask) {
        const PCodeVarnode& other = rhs_is_mask ? mop.inputs[0] : mop.inputs[1];
        if (other.space == VarnodeSpace::Const) {
          return ((other.offset & expected_mask) == 1) ? CountKind::ConstOne : CountKind::ConstNonOne;
        }
        return CountKind::Dynamic;
      }
    }
    return CountKind::NoMatch;
  };

  bool matched = false;
  bool is_rcl = false;
  bool is_64 = false;
  uint32_t op_bytes = 0;
  PCodeVarnode masked_cnt{};
  bool is_const_one = false;
  PCodeVarnode wide_or_res{};

  for (size_t i = 0; i + 3 < ops.size(); ++i) {
    const auto opc0 = static_cast<ghidra::OpCode>(ops[i].opcode);
    if (opc0 != ghidra::CPUI_INT_LEFT && opc0 != ghidra::CPUI_INT_RIGHT) continue;
    if (!ops[i].output || ops[i].inputs.size() != 2) continue;

    const bool cand_rcl = (opc0 == ghidra::CPUI_INT_LEFT);
    const ghidra::OpCode opp_shift = cand_rcl ? ghidra::CPUI_INT_RIGHT : ghidra::CPUI_INT_LEFT;
    const PCodeVarnode& p1 = *ops[i].output;
    const PCodeVarnode& val = ops[i].inputs[0];
    const PCodeVarnode& cnt = ops[i].inputs[1];
    if (p1.space != VarnodeSpace::Unique || val.space != VarnodeSpace::Unique || cnt.space != VarnodeSpace::Unique) {
      continue;
    }

    const auto& op1 = ops[i + 1];
    if (op1.opcode != ghidra::CPUI_INT_SUB || !op1.output || op1.inputs.size() != 2) continue;
    if (op1.inputs[0].space != VarnodeSpace::Const || !(op1.inputs[1] == cnt)) continue;
    const uint64_t mod_bits = op1.inputs[0].offset;
    uint32_t cand_bytes = 0;
    if (mod_bits == 9) cand_bytes = 1;
    else if (mod_bits == 17) cand_bytes = 2;
    else if (mod_bits == 33) cand_bytes = 4;
    else if (mod_bits == 65) cand_bytes = 8;
    else continue;

    const PCodeVarnode& rem = *op1.output;
    const auto& op2 = ops[i + 2];
    if (op2.opcode != static_cast<uint32_t>(opp_shift) || !op2.output || op2.inputs.size() != 2) continue;
    if (!(op2.inputs[0] == val) || !(op2.inputs[1] == rem)) continue;
    const PCodeVarnode& p2 = *op2.output;

    const auto& op3 = ops[i + 3];
    if (op3.opcode != ghidra::CPUI_INT_OR || !op3.output || op3.inputs.size() != 2) continue;
    if (!((op3.inputs[0] == p1 && op3.inputs[1] == p2) || (op3.inputs[0] == p2 && op3.inputs[1] == p1))) continue;
    const PCodeVarnode& rot_out = *op3.output;

    if (cand_bytes < 8) {
      // 8/16/32-bit RCL/RCR rotates `(CF << B) | zext(dst)` in a 2*op_bytes wide Unique varnode.
      const uint32_t wide_bytes = cand_bytes * 2;
      const uint64_t bit_width = static_cast<uint64_t>(cand_bytes) * 8ULL;
      if (val.size != wide_bytes || !(rot_out == val)) continue;
      if (cf_write_idx <= static_cast<int64_t>(i + 3)) continue;
      if (has_later_write(i + 3, val)) continue;

      // Confirm `val` was packed with `CF << bit_width`.
      const int64_t val_def = find_last_def_before(i, val);
      if (val_def < 0 || ops[static_cast<size_t>(val_def)].opcode != ghidra::CPUI_INT_OR ||
          ops[static_cast<size_t>(val_def)].inputs.size() != 2) {
        continue;
      }
      auto is_cf_shifted = [&](const PCodeVarnode& cand_vn) -> bool {
        const int64_t sh_def = find_last_def_before(static_cast<size_t>(val_def), cand_vn);
        if (sh_def < 0) return false;
        const auto& sh_op = ops[static_cast<size_t>(sh_def)];
        if (sh_op.opcode != ghidra::CPUI_INT_LEFT || sh_op.inputs.size() != 2 ||
            !is_const_val(sh_op.inputs[1], bit_width)) {
          return false;
        }
        const int64_t z_def = find_last_def_before(static_cast<size_t>(sh_def), sh_op.inputs[0]);
        if (z_def < 0) return false;
        const auto& z_op = ops[static_cast<size_t>(z_def)];
        return z_op.opcode == ghidra::CPUI_INT_ZEXT && z_op.inputs.size() == 1 && is_cf_reg(z_op.inputs[0]);
      };
      const auto& vop = ops[static_cast<size_t>(val_def)];
      if (!is_cf_shifted(vop.inputs[0]) && !is_cf_shifted(vop.inputs[1])) continue;

      // Confirm `CF` is extracted from `val & (1ULL << bit_width)`.
      const auto& cf_op = ops[static_cast<size_t>(cf_write_idx)];
      if (cf_op.opcode != ghidra::CPUI_INT_NOTEQUAL || cf_op.inputs.size() != 2 ||
          (!is_const_val(cf_op.inputs[1], 0) && !is_const_val(cf_op.inputs[0], 0))) {
        continue;
      }
      const PCodeVarnode& cf_cmp_in = is_const_val(cf_op.inputs[1], 0) ? cf_op.inputs[0] : cf_op.inputs[1];
      const int64_t cf_and_def = find_last_def_before(static_cast<size_t>(cf_write_idx), cf_cmp_in);
      if (cf_and_def <= static_cast<int64_t>(i + 3)) continue;
      const auto& cf_and = ops[static_cast<size_t>(cf_and_def)];
      const uint64_t cf_bit_mask = uint64_t{1} << bit_width;
      if (cf_and.opcode != ghidra::CPUI_INT_AND || cf_and.inputs.size() != 2 ||
          !((cf_and.inputs[0] == val && is_const_val(cf_and.inputs[1], cf_bit_mask)) ||
            (cf_and.inputs[1] == val && is_const_val(cf_and.inputs[0], cf_bit_mask)))) {
        continue;
      }

      // Recover the masked count `(COUNT & 0x1F)` before `% 9` / `% 17` for 8/16-bit forms.
      PCodeVarnode cand_masked = cnt;
      int64_t masked_def = find_last_def_before(i, cnt);
      if (cand_bytes == 1 || cand_bytes == 2) {
        if (masked_def < 0) continue;
        const auto& rem_op = ops[static_cast<size_t>(masked_def)];
        if (rem_op.opcode != ghidra::CPUI_INT_REM || rem_op.inputs.size() != 2 ||
            !is_const_val(rem_op.inputs[1], mod_bits)) {
          continue;
        }
        cand_masked = rem_op.inputs[0];
        if (cand_masked.space != VarnodeSpace::Unique) continue;
        masked_def = find_last_def_before(static_cast<size_t>(masked_def), cand_masked);
      }
      const CountKind ckind = classify_masked_count(masked_def, cand_masked, 31);
      if (ckind == CountKind::ConstNonOne) return;
      if (ckind == CountKind::NoMatch) continue;

      matched = true;
      is_rcl = cand_rcl;
      is_64 = false;
      op_bytes = cand_bytes;
      masked_cnt = cand_masked;
      is_const_one = (ckind == CountKind::ConstOne);
      wide_or_res = val;
      break;
    }

    // 64-bit RCL/RCR rotates `val` (8B) and merges shifted `old_cf` into `rot_out` (`p1`).
    if (val.size != 8 || !(rot_out == p1) || i + 7 >= ops.size()) continue;
    if (cf_write_idx <= static_cast<int64_t>(i + 7)) continue;
    const auto& op4 = ops[i + 4];
    const auto& op5 = ops[i + 5];
    const auto& op6 = ops[i + 6];
    const auto& op7 = ops[i + 7];
    if (op4.opcode != ghidra::CPUI_INT_ZEXT || !op4.output || op4.output->size != 8 || op4.inputs.size() != 1) {
      continue;
    }
    const int64_t old_cf_def = find_last_def_before(i, op4.inputs[0]);
    if (old_cf_def < 0 || ops[static_cast<size_t>(old_cf_def)].opcode != ghidra::CPUI_COPY ||
        ops[static_cast<size_t>(old_cf_def)].inputs.size() != 1 ||
        !is_cf_reg(ops[static_cast<size_t>(old_cf_def)].inputs[0])) {
      continue;
    }
    if (op5.opcode != ghidra::CPUI_INT_SUB || !op5.output || op5.inputs.size() != 2) continue;
    const bool valid_cf_sh = cand_rcl ? (op5.inputs[0] == cnt && is_const_val(op5.inputs[1], 1))
                                      : (is_const_val(op5.inputs[0], 64) && op5.inputs[1] == cnt);
    if (!valid_cf_sh) continue;
    if (op6.opcode != ghidra::CPUI_INT_LEFT || !op6.output || op6.inputs.size() != 2 ||
        !(op6.inputs[0] == *op4.output) || !(op6.inputs[1] == *op5.output)) {
      continue;
    }
    if (op7.opcode != ghidra::CPUI_INT_OR || !op7.output || !(*op7.output == rot_out) || op7.inputs.size() != 2 ||
        !((op7.inputs[0] == rot_out && op7.inputs[1] == *op6.output) ||
          (op7.inputs[1] == rot_out && op7.inputs[0] == *op6.output))) {
      continue;
    }
    if (has_later_write(i + 7, rot_out)) continue;

    const int64_t masked_def = find_last_def_before(i, cnt);
    const CountKind ckind = classify_masked_count(masked_def, cnt, 63);
    if (ckind == CountKind::ConstNonOne) return;
    if (ckind == CountKind::NoMatch) continue;

    matched = true;
    is_rcl = cand_rcl;
    is_64 = true;
    op_bytes = 8;
    masked_cnt = cnt;
    is_const_one = (ckind == CountKind::ConstOne);
    wide_or_res = rot_out;
    break;
  }

  if (!matched) return;

  UniqueAllocator uniq(ops);
  PCodeVarnode of_vn;
  of_vn.space = VarnodeSpace::Register;
  of_vn.offset = X86FlagOffsets::kOF;
  of_vn.size = 1;
  of_vn.reg_name = "OF";

  PCodeVarnode res_vn = wide_or_res;
  if (!is_64) {
    res_vn = uniq.alloc(op_bytes);
    ops.push_back(make_op(ghidra::CPUI_SUBPIECE, res_vn, {wide_or_res, make_const_vn(0, 4)}));
  }

  PCodeVarnode msb = uniq.alloc(1);
  ops.push_back(make_op(ghidra::CPUI_INT_SLESS, msb, {res_vn, make_const_vn(0, op_bytes)}));

  PCodeVarnode new_of = is_const_one ? of_vn : uniq.alloc(1);
  if (is_rcl) {
    ops.push_back(make_op(ghidra::CPUI_INT_XOR, new_of, {msb, cf_vn}));
  } else {
    PCodeVarnode shl1 = uniq.alloc(op_bytes);
    PCodeVarnode msb_m1 = uniq.alloc(1);
    ops.push_back(make_op(ghidra::CPUI_INT_LEFT, shl1, {res_vn, make_const_vn(1, op_bytes)}));
    ops.push_back(make_op(ghidra::CPUI_INT_SLESS, msb_m1, {shl1, make_const_vn(0, op_bytes)}));
    ops.push_back(make_op(ghidra::CPUI_INT_XOR, new_of, {msb, msb_m1}));
  }

  if (!is_const_one) {
    PCodeVarnode is_one = uniq.alloc(1);
    PCodeVarnode mask = uniq.alloc(1);
    PCodeVarnode inv_mask = uniq.alloc(1);
    PCodeVarnode old_part = uniq.alloc(1);
    PCodeVarnode new_part = uniq.alloc(1);
    ops.push_back(make_op(ghidra::CPUI_INT_EQUAL, is_one, {masked_cnt, make_const_vn(1, masked_cnt.size)}));
    ops.push_back(make_op(ghidra::CPUI_INT_2COMP, mask, {is_one}));
    ops.push_back(make_op(ghidra::CPUI_INT_NEGATE, inv_mask, {mask}));
    ops.push_back(make_op(ghidra::CPUI_INT_AND, old_part, {of_vn, inv_mask}));
    ops.push_back(make_op(ghidra::CPUI_INT_AND, new_part, {new_of, mask}));
    ops.push_back(make_op(ghidra::CPUI_INT_OR, of_vn, {old_part, new_part}));
  }
}

/// Normalize `PUSHF`/`PUSHFD`/`PUSHFQ` so reserved bit 1 (`0x2`) is always set in the stored
/// flags image (`rflags`/`eflags`/`flags`), matching x86/x86-64 hardware.
void normalize_pushf_reserved_bit1(PCodeInsn& insn) {
  auto& ops = insn.ops;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i].opcode != ghidra::CPUI_STORE || ops[i].inputs.size() != 3) continue;
    const PCodeVarnode& val = ops[i].inputs[2];
    if (val.space != VarnodeSpace::Register) continue;
    if (val.reg_name != "rflags" && val.reg_name != "eflags" && val.reg_name != "flags") continue;

    const int64_t ins_idx = static_cast<int64_t>(i);
    adjust_relative_pcode_branches_on_insert(ops, ins_idx, 1);

    PCodeOp or_bit1 = make_op(ghidra::CPUI_INT_OR, val, {val, make_const_vn(2, val.size)});
    ops.insert(ops.begin() + ins_idx, std::move(or_bit1));
    ++i;
  }
}

/// Insert an explicit x86 `#DE` trap check after 2N-bit `CPUI_INT_DIV` / `CPUI_INT_SDIV` ops
/// whose quotient is subsequently narrowed via `SUBPIECE(q, 0)` to `N` bits, catching quotients
/// that overflow `N` unsigned/signed bits despite fitting in SLEIGH's 2N-bit intermediate register.
void normalize_x86_div_overflow(PCodeInsn& insn) {
  auto& ops = insn.ops;
  UniqueAllocator uniq(ops);
  for (size_t i = 0; i < ops.size(); ++i) {
    const auto opc = static_cast<ghidra::OpCode>(ops[i].opcode);
    if (opc != ghidra::CPUI_INT_DIV && opc != ghidra::CPUI_INT_SDIV) continue;
    if (!ops[i].output || ops[i].inputs.size() < 2) continue;
    const PCodeVarnode q = *ops[i].output;
    if (q.size != 2 && q.size != 4 && q.size != 8 && q.size != 16) continue;
    if (is_const_val(ops[i].inputs[0], 0) && is_const_val(ops[i].inputs[1], 0)) continue;

    const uint32_t narrow_sz = q.size / 2;
    bool has_narrow_subpiece = false;
    for (size_t k = i + 1; k < ops.size(); ++k) {
      if (ops[k].opcode == ghidra::CPUI_SUBPIECE && ops[k].inputs.size() == 2 && ops[k].inputs[0] == q &&
          is_const_val(ops[k].inputs[1], 0) && ops[k].output && ops[k].output->size == narrow_sz) {
        has_narrow_subpiece = true;
        break;
      }
    }
    if (!has_narrow_subpiece) continue;

    std::vector<PCodeOp> guard;
    if (opc == ghidra::CPUI_INT_DIV) {
      PCodeVarnode hi = uniq.alloc(narrow_sz);
      PCodeVarnode ok = uniq.alloc(1);
      PCodeVarnode trap_dummy = uniq.alloc(narrow_sz);
      guard.push_back(make_op(ghidra::CPUI_SUBPIECE, hi, {q, make_const_vn(narrow_sz, 4)}));
      guard.push_back(make_op(ghidra::CPUI_INT_EQUAL, ok, {hi, make_const_vn(0, narrow_sz)}));
      guard.push_back(make_op(ghidra::CPUI_CBRANCH, std::nullopt, {make_const_vn(2, 8), ok}));
      guard.push_back(
          make_op(ghidra::CPUI_INT_DIV, trap_dummy, {make_const_vn(0, narrow_sz), make_const_vn(0, narrow_sz)}));
    } else {
      PCodeVarnode lo = uniq.alloc(narrow_sz);
      PCodeVarnode lo_sext = uniq.alloc(q.size);
      PCodeVarnode ok = uniq.alloc(1);
      PCodeVarnode trap_dummy = uniq.alloc(narrow_sz);
      guard.push_back(make_op(ghidra::CPUI_SUBPIECE, lo, {q, make_const_vn(0, 4)}));
      guard.push_back(make_op(ghidra::CPUI_INT_SEXT, lo_sext, {lo}));
      guard.push_back(make_op(ghidra::CPUI_INT_EQUAL, ok, {lo_sext, q}));
      guard.push_back(make_op(ghidra::CPUI_CBRANCH, std::nullopt, {make_const_vn(2, 8), ok}));
      guard.push_back(
          make_op(ghidra::CPUI_INT_DIV, trap_dummy, {make_const_vn(0, narrow_sz), make_const_vn(0, narrow_sz)}));
    }

    const int64_t ins_idx = static_cast<int64_t>(i + 1);
    adjust_relative_pcode_branches_on_insert(ops, ins_idx, static_cast<int64_t>(guard.size()));
    ops.insert(ops.begin() + ins_idx, guard.begin(), guard.end());
    i += guard.size();
  }
}

/// Lowers direct `VarnodeSpace::Ram` operands inside `LOCK ... UNLOCK` instructions (such as
/// x86-64 RIP-relative `lock inc/dec/add/xchg/cmpxchg [rip+disp]`) into explicit `CPUI_LOAD` and
/// `CPUI_STORE` ops so `analyze_locked_atomic` recognizes them uniformly in all lifters.
void normalize_locked_ram_varnodes(PCodeInsn& insn, Arch arch, uint32_t lock_userop_idx, uint32_t unlock_userop_idx) {
  if (lock_userop_idx == UINT32_MAX || unlock_userop_idx == UINT32_MAX) return;
  auto& ops = insn.ops;
  bool has_lock = false;
  bool has_unlock = false;
  bool has_ram = false;
  for (const PCodeOp& op : ops) {
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if (opc == ghidra::CPUI_CALLOTHER && !op.inputs.empty() && op.inputs[0].space == VarnodeSpace::Const) {
      if (op.inputs[0].offset == lock_userop_idx) has_lock = true;
      else if (op.inputs[0].offset == unlock_userop_idx) has_unlock = true;
    }
    if (opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH || opc == ghidra::CPUI_CALL) continue;
    if (op.output && op.output->space == VarnodeSpace::Ram) has_ram = true;
    const size_t first_in = (opc == ghidra::CPUI_LOAD || opc == ghidra::CPUI_STORE) ? 1u : 0u;
    for (size_t k = first_in; k < op.inputs.size(); ++k) {
      if (op.inputs[k].space == VarnodeSpace::Ram) has_ram = true;
    }
  }
  if (!has_lock || !has_unlock || !has_ram) return;

  const uint32_t ptr_sz = (arch == Arch::X86_64) ? 8u : 4u;
  UniqueAllocator uniq(ops);
  for (size_t i = 0; i < ops.size(); ++i) {
    const auto opc = static_cast<ghidra::OpCode>(ops[i].opcode);
    if (opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH || opc == ghidra::CPUI_CALL) continue;
    const size_t first_in = (opc == ghidra::CPUI_LOAD || opc == ghidra::CPUI_STORE) ? 1u : 0u;
    bool needs_rewrite = (ops[i].output && ops[i].output->space == VarnodeSpace::Ram);
    for (size_t k = first_in; !needs_rewrite && k < ops[i].inputs.size(); ++k) {
      if (ops[i].inputs[k].space == VarnodeSpace::Ram) needs_rewrite = true;
    }
    if (!needs_rewrite) continue;

    PCodeOp mod_op = ops[i];
    std::vector<PCodeOp> expanded;
    for (size_t k = first_in; k < mod_op.inputs.size(); ++k) {
      if (mod_op.inputs[k].space == VarnodeSpace::Ram) {
        const PCodeVarnode ram_in = mod_op.inputs[k];
        const PCodeVarnode tmp = uniq.alloc(ram_in.size);
        expanded.push_back(
            make_op(ghidra::CPUI_LOAD, tmp, {make_const_vn(0, ptr_sz), make_const_vn(ram_in.offset, ptr_sz)}));
        mod_op.inputs[k] = tmp;
      }
    }
    if (mod_op.output && mod_op.output->space == VarnodeSpace::Ram) {
      const PCodeVarnode ram_out = *mod_op.output;
      const PCodeVarnode tmp = uniq.alloc(ram_out.size);
      mod_op.output = tmp;
      expanded.push_back(std::move(mod_op));
      expanded.push_back(make_op(ghidra::CPUI_STORE, std::nullopt,
                                 {make_const_vn(0, ptr_sz), make_const_vn(ram_out.offset, ptr_sz), tmp}));
    } else {
      expanded.push_back(std::move(mod_op));
    }

    const int64_t idx = static_cast<int64_t>(i);
    adjust_relative_pcode_branches_on_replace(ops, idx, idx, static_cast<int64_t>(expanded.size()));
    ops.erase(ops.begin() + idx);
    ops.insert(ops.begin() + idx, expanded.begin(), expanded.end());
    i += expanded.size() - 1;
  }
}

}  // namespace

int64_t sext_pcode_rel(const PCodeVarnode& vn) {
  if (vn.size > 0 && vn.size < 8) {
    const unsigned shift = 64u - vn.size * 8u;
    return static_cast<int64_t>(vn.offset << shift) >> shift;
  }
  return static_cast<int64_t>(vn.offset);
}

void adjust_relative_pcode_branches_on_replace(std::vector<PCodeOp>& ops, int64_t rep_start, int64_t rep_end,
                                               int64_t new_len) {
  const int64_t old_len = rep_end - rep_start + 1;
  const int64_t shift = new_len - old_len;
  for (size_t i = 0; i < ops.size(); ++i) {
    const int64_t idx = static_cast<int64_t>(i);
    if (idx >= rep_start && idx <= rep_end) continue;
    const auto opc = static_cast<ghidra::OpCode>(ops[i].opcode);
    if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !ops[i].inputs.empty() &&
        ops[i].inputs[0].space == VarnodeSpace::Const) {
      const int64_t cur_delta = sext_pcode_rel(ops[i].inputs[0]);
      const int64_t target = idx + cur_delta;
      if (idx < rep_start && target > rep_end) {
        ops[i].inputs[0].offset = static_cast<uint64_t>(cur_delta + shift);
        ops[i].inputs[0].size = 8;
      } else if (idx > rep_end && target <= rep_start) {
        ops[i].inputs[0].offset = static_cast<uint64_t>(cur_delta - shift);
        ops[i].inputs[0].size = 8;
      }
    }
  }
}

void adjust_relative_pcode_branches_on_insert(std::vector<PCodeOp>& ops, int64_t ins_idx, int64_t delta) {
  if (delta == 0) return;
  for (size_t j = 0; j < ops.size(); ++j) {
    const int64_t idx = static_cast<int64_t>(j);
    const auto opc = static_cast<ghidra::OpCode>(ops[j].opcode);
    if ((opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH) && !ops[j].inputs.empty() &&
        ops[j].inputs[0].space == VarnodeSpace::Const) {
      const int64_t cur_delta = sext_pcode_rel(ops[j].inputs[0]);
      const int64_t target = idx + cur_delta;
      if (idx < ins_idx && target >= ins_idx) {
        ops[j].inputs[0].offset = static_cast<uint64_t>(cur_delta + delta);
        ops[j].inputs[0].size = 8;
      } else if (idx >= ins_idx && target < ins_idx) {
        ops[j].inputs[0].offset = static_cast<uint64_t>(cur_delta - delta);
        ops[j].inputs[0].size = 8;
      }
    }
  }
}

/// Normalizes SLEIGH's SSE2/MMX packed shift P-Code (`PSLLD`/`PSLLQ`/`PSRAD` reg/mem forms):
/// - `PSLLQ` (2x64) and `PSLLD` (4x32 XMM / 2x32 MMX) erroneously shift each lane by the matching
///   lane of the count operand instead of the single 64-bit count in `SRC[63:0]`.
/// - `PSRAD` (4x32 XMM) passes the full 128-bit source operand as the shift count (wrongly saturating
///   whenever `SRC[127:64] != 0`) and repeats memory loads 4 times.
/// Snapshotting the 64-bit count into a unique before the first lane write also fixes self-aliasing
/// (`psllq/pslld/psrad xmm0, xmm0`).
void normalize_sse2_packed_shifts(PCodeInsn& insn, Arch arch) {
  auto& ops = insn.ops;
  if (ops.size() < 2) return;

  for (const PCodeOp& op : ops) {
    const auto opc = static_cast<ghidra::OpCode>(op.opcode);
    if (opc == ghidra::CPUI_BRANCH || opc == ghidra::CPUI_CBRANCH || opc == ghidra::CPUI_BRANCHIND ||
        opc == ghidra::CPUI_CALL || opc == ghidra::CPUI_CALLIND || opc == ghidra::CPUI_CALLOTHER ||
        opc == ghidra::CPUI_STORE) {
      return;
    }
  }

  auto is_simd_shift_dst = [&](const PCodeVarnode& vn, uint32_t total_bytes) -> bool {
    if (vn.space != VarnodeSpace::Register) return false;
    if (total_bytes == X86SimdLayout::kXmmWidthBytes) {
      if (vn.offset < X86SimdLayout::kYmmBase) return false;
      const uint64_t rel = vn.offset - X86SimdLayout::kYmmBase;
      return (rel % X86SimdLayout::kYmmStride) == 0 &&
             (rel / X86SimdLayout::kYmmStride) < X86SimdLayout::max_vec_regs(arch);
    }
    if (total_bytes == 8u) {
      if (vn.offset < X86SimdLayout::kMmxBase) return false;
      const uint64_t rel = vn.offset - X86SimdLayout::kMmxBase;
      return (rel % X86SimdLayout::kMmxStride) == 0 && (rel / X86SimdLayout::kMmxStride) < X86SimdLayout::kX87RegCount;
    }
    return false;
  };

  auto count_unique_uses = [&](const PCodeVarnode& u) -> size_t {
    size_t uses = 0;
    for (const PCodeOp& op : ops) {
      for (const PCodeVarnode& inp : op.inputs) {
        if (inp == u) ++uses;
      }
    }
    return uses;
  };

  // Pattern A: Lane-by-lane `CPUI_INT_LEFT` (`PSLLQ` 2x8B, `PSLLD` 4x4B XMM, `PSLLD` 2x4B MMX).
  std::vector<size_t> shl_idx;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i].opcode == ghidra::CPUI_INT_LEFT) shl_idx.push_back(i);
  }
  if ((shl_idx.size() == 2 || shl_idx.size() == 4) && ops[shl_idx[0]].output && ops[shl_idx[0]].inputs.size() == 2) {
    const PCodeVarnode dst0 = *ops[shl_idx[0]].output;
    const uint32_t lane_sz = dst0.size;
    const uint32_t total_bytes = lane_sz * static_cast<uint32_t>(shl_idx.size());
    const bool valid_shape = ((shl_idx.size() == 2 && lane_sz == 8) || (shl_idx.size() == 4 && lane_sz == 4) ||
                              (shl_idx.size() == 2 && lane_sz == 4)) &&
                             is_simd_shift_dst(dst0, total_bytes);
    if (valid_shape) {
      bool lanes_ok = true;
      for (size_t i = 0; i < shl_idx.size(); ++i) {
        const PCodeOp& sop = ops[shl_idx[i]];
        if (!sop.output || sop.inputs.size() != 2 || !(*sop.output == sop.inputs[0]) ||
            sop.output->space != VarnodeSpace::Register || sop.output->size != lane_sz ||
            sop.output->offset != dst0.offset + i * lane_sz || sop.inputs[1].size != lane_sz ||
            sop.inputs[1].space == VarnodeSpace::Const) {
          lanes_ok = false;
          break;
        }
      }
      if (lanes_ok) {
        const PCodeVarnode cnt0 = ops[shl_idx[0]].inputs[1];
        // Case A1: Consecutive register lanes `SRC[i * lane_sz]` (`psllq/pslld reg, reg`).
        if (cnt0.space == VarnodeSpace::Register) {
          bool reg_ok = true;
          for (size_t i = 0; i < shl_idx.size(); ++i) {
            const PCodeVarnode& ci = ops[shl_idx[i]].inputs[1];
            if (ci.space != VarnodeSpace::Register || ci.size != lane_sz || ci.offset != cnt0.offset + i * lane_sz) {
              reg_ok = false;
              break;
            }
          }
          if (reg_ok) {
            UniqueAllocator uniq(ops);
            PCodeVarnode src64 = cnt0;
            src64.size = 8;
            src64.reg_name.clear();
            const PCodeVarnode cnt64 = uniq.alloc(8);
            const size_t ins_pos = shl_idx[0];
            ops.insert(ops.begin() + static_cast<ptrdiff_t>(ins_pos), make_op(ghidra::CPUI_COPY, cnt64, {src64}));
            for (size_t idx : shl_idx) {
              ops[idx + 1].inputs[1] = cnt64;
            }
            return;
          }
        }
        // Case A2: Consecutive `SUBPIECE(wide_src, i * lane_sz)` (`psllq/pslld reg, mem`).
        if (cnt0.space == VarnodeSpace::Unique) {
          std::vector<size_t> sub_idx;
          PCodeVarnode wide_src{};
          bool sub_ok = true;
          for (size_t i = 0; i < shl_idx.size(); ++i) {
            const PCodeVarnode& ci = ops[shl_idx[i]].inputs[1];
            if (ci.space != VarnodeSpace::Unique || count_unique_uses(ci) != 1) {
              sub_ok = false;
              break;
            }
            int64_t def_i = -1;
            for (size_t j = 0; j < shl_idx[i]; ++j) {
              if (ops[j].output && *ops[j].output == ci) def_i = static_cast<int64_t>(j);
            }
            if (def_i < 0) {
              sub_ok = false;
              break;
            }
            const PCodeOp& dop = ops[static_cast<size_t>(def_i)];
            if (dop.opcode != ghidra::CPUI_SUBPIECE || dop.inputs.size() != 2 || dop.inputs[0].size < 8 ||
                !is_const_val(dop.inputs[1], i * lane_sz)) {
              sub_ok = false;
              break;
            }
            if (i == 0) {
              wide_src = dop.inputs[0];
            } else if (!(dop.inputs[0] == wide_src)) {
              sub_ok = false;
              break;
            }
            sub_idx.push_back(static_cast<size_t>(def_i));
          }
          if (sub_ok) {
            UniqueAllocator uniq(ops);
            const PCodeVarnode cnt64 = uniq.alloc(8);
            const size_t ins_pos = shl_idx[0];
            PCodeOp make_cnt = (wide_src.size == 8)
                                   ? make_op(ghidra::CPUI_COPY, cnt64, {wide_src})
                                   : make_op(ghidra::CPUI_SUBPIECE, cnt64, {wide_src, make_const_vn(0, 4)});
            ops.insert(ops.begin() + static_cast<ptrdiff_t>(ins_pos), std::move(make_cnt));
            for (size_t idx : shl_idx) {
              ops[idx + 1].inputs[1] = cnt64;
            }
            // Adjust indices past `ins_pos` and erase dead per-lane SUBPIECE ops in descending order.
            for (size_t& si : sub_idx) {
              if (si >= ins_pos) ++si;
            }
            std::sort(sub_idx.rbegin(), sub_idx.rend());
            for (size_t si : sub_idx) {
              ops.erase(ops.begin() + static_cast<ptrdiff_t>(si));
            }
            return;
          }
        }
        // Case A3: Consecutive direct `Ram(ram_base + i * lane_sz, lane_sz)` operands.
        if (cnt0.space == VarnodeSpace::Ram) {
          bool ram_ok = true;
          for (size_t i = 0; i < shl_idx.size(); ++i) {
            const PCodeVarnode& ci = ops[shl_idx[i]].inputs[1];
            if (ci.space != VarnodeSpace::Ram || ci.size != lane_sz || ci.offset != cnt0.offset + i * lane_sz) {
              ram_ok = false;
              break;
            }
          }
          if (ram_ok) {
            UniqueAllocator uniq(ops);
            PCodeVarnode ram64 = cnt0;
            ram64.size = 8;
            const PCodeVarnode cnt64 = uniq.alloc(8);
            const size_t ins_pos = shl_idx[0];
            ops.insert(ops.begin() + static_cast<ptrdiff_t>(ins_pos), make_op(ghidra::CPUI_COPY, cnt64, {ram64}));
            for (size_t idx : shl_idx) {
              ops[idx + 1].inputs[1] = cnt64;
            }
            return;
          }
        }
      }
    }
  }

  // Pattern B: `PSRAD xmm1, xmm2/m128` passing a 16-byte shift count (and repeating mem loads 4x).
  std::vector<size_t> sra_idx;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i].opcode == ghidra::CPUI_INT_SRIGHT) sra_idx.push_back(i);
  }
  if (sra_idx.size() == 4 && ops[sra_idx[0]].output && ops[sra_idx[0]].inputs.size() == 2) {
    const PCodeVarnode dst0 = *ops[sra_idx[0]].output;
    if (dst0.size == 4 && is_simd_shift_dst(dst0, X86SimdLayout::kXmmWidthBytes)) {
      const PCodeVarnode raw_cnt = ops[sra_idx[0]].inputs[1];
      bool sra_ok = (raw_cnt.size == 16 && raw_cnt.space != VarnodeSpace::Const);
      for (size_t i = 0; sra_ok && i < 4; ++i) {
        const PCodeOp& sop = ops[sra_idx[i]];
        if (!sop.output || sop.inputs.size() != 2 || !(*sop.output == sop.inputs[0]) ||
            sop.output->space != VarnodeSpace::Register || sop.output->size != 4 ||
            sop.output->offset != dst0.offset + i * 4 || !(sop.inputs[1] == raw_cnt)) {
          sra_ok = false;
        }
      }
      if (sra_ok && (raw_cnt.space == VarnodeSpace::Register || raw_cnt.space == VarnodeSpace::Ram)) {
        UniqueAllocator uniq(ops);
        PCodeVarnode lo64 = raw_cnt;
        lo64.size = 8;
        lo64.reg_name.clear();
        const PCodeVarnode cnt64 = uniq.alloc(8);
        const size_t ins_pos = sra_idx[0];
        ops.insert(ops.begin() + static_cast<ptrdiff_t>(ins_pos), make_op(ghidra::CPUI_COPY, cnt64, {lo64}));
        for (size_t idx : sra_idx) {
          ops[idx + 1].inputs[1] = cnt64;
        }
        return;
      }
      if (sra_ok && raw_cnt.space == VarnodeSpace::Unique) {
        bool has_first_load = false;
        for (size_t j = 0; j < sra_idx[0]; ++j) {
          if (ops[j].opcode == ghidra::CPUI_LOAD && ops[j].output && *ops[j].output == raw_cnt) {
            has_first_load = true;
            break;
          }
        }
        bool tail_only_uniques = has_first_load && (sra_idx[3] + 1 == ops.size());
        for (size_t j = sra_idx[0] + 1; tail_only_uniques && j < ops.size(); ++j) {
          if (j == sra_idx[1] || j == sra_idx[2] || j == sra_idx[3]) continue;
          if (ops[j].output && ops[j].output->space != VarnodeSpace::Unique) {
            tail_only_uniques = false;
          }
        }
        if (tail_only_uniques) {
          UniqueAllocator uniq(ops);
          const PCodeVarnode cnt64 = uniq.alloc(8);
          std::vector<PCodeOp> rebuilt;
          rebuilt.reserve(sra_idx[0] + 5);
          for (size_t j = 0; j < sra_idx[0]; ++j) {
            rebuilt.push_back(std::move(ops[j]));
          }
          rebuilt.push_back(make_op(ghidra::CPUI_SUBPIECE, cnt64, {raw_cnt, make_const_vn(0, 4)}));
          for (size_t idx : sra_idx) {
            PCodeOp sop = std::move(ops[idx]);
            sop.inputs[1] = cnt64;
            rebuilt.push_back(std::move(sop));
          }
          ops = std::move(rebuilt);
        }
      }
    }
  }
}

void normalize_pcode_insn(PCodeInsn& insn, Arch arch, uint32_t lock_userop_idx, uint32_t unlock_userop_idx) {
  normalize_bitscan_loops(insn);
  normalize_shr1_of(insn);
  normalize_rcl_rcr_of(insn);
  normalize_pushf_reserved_bit1(insn);
  normalize_x86_div_overflow(insn);
  normalize_sse2_packed_shifts(insn, arch);
  normalize_locked_ram_varnodes(insn, arch, lock_userop_idx, unlock_userop_idx);
}

}  // namespace karyo
