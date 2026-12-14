#include <karyo/pcode_normalize.hpp>
#include <karyo/x86_reg_layout.hpp>

#include "opcodes.hh"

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

void normalize_pcode_insn(PCodeInsn& insn, Arch arch, uint32_t lock_userop_idx, uint32_t unlock_userop_idx) {
  normalize_bitscan_loops(insn);
  normalize_shr1_of(insn);
  normalize_pushf_reserved_bit1(insn);
  normalize_x86_div_overflow(insn);
  normalize_locked_ram_varnodes(insn, arch, lock_userop_idx, unlock_userop_idx);
}

}  // namespace karyo
