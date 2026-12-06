#include <karyo/sleigh_engine.hpp>
#include <karyo/x86_reg_layout.hpp>

#include "loadimage.hh"
#include "opcodes.hh"
#include "sleigh.hh"
#include "xml.hh"

#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace karyo {

namespace {

class OverlayLoadImage final : public ghidra::LoadImage {
 public:
  OverlayLoadImage() : ghidra::LoadImage("karyo_overlay") {}

  void set_context(const OverlayMap* mem, VA target_va) {
    mem_ = mem;
    target_va_ = target_va;
  }

  void clear_context() {
    mem_ = nullptr;
    target_va_ = 0;
  }

  void loadFill(ghidra::uint1* ptr, ghidra::int4 size, const ghidra::Address& addr) override {
    if (!mem_) {
      throw ghidra::LowlevelError("No overlay attached to SLEIGH loader");
    }
    if (size <= 0) return;
    VA base = addr.getOffset();
    if (base == target_va_ && !mem_->read_byte(base)) {
      throw ghidra::LowlevelError("Unmapped instruction address");
    }
    std::memset(ptr, 0, static_cast<size_t>(size));
    for (ghidra::int4 i = 0; i < size; ++i) {
      auto b = mem_->read_byte(base + static_cast<VA>(i));
      if (b) {
        ptr[i] = *b;
      }
    }
  }

  std::string getArchType() const override { return "x86"; }
  void adjustVma(long /*adjust*/) override {}

 private:
  const OverlayMap* mem_ = nullptr;
  VA target_va_ = 0;
};

VarnodeSpace classify_space(const ghidra::AddrSpace* spc) {
  if (!spc) return VarnodeSpace::Other;
  switch (spc->getType()) {
    case ghidra::IPTR_CONSTANT:
      return VarnodeSpace::Const;
    case ghidra::IPTR_INTERNAL:
      return VarnodeSpace::Unique;
    case ghidra::IPTR_PROCESSOR: {
      const std::string& nm = spc->getName();
      if (nm == "register") return VarnodeSpace::Register;
      if (nm == "ram") return VarnodeSpace::Ram;
      return VarnodeSpace::Other;
    }
    default:
      return VarnodeSpace::Other;
  }
}

class KaryoPcodeEmit final : public ghidra::PcodeEmit {
 public:
  KaryoPcodeEmit(const ghidra::Sleigh& sleigh, std::vector<PCodeOp>& out) : sleigh_(sleigh), out_(out) {}

  void dump(const ghidra::Address& /*addr*/, ghidra::OpCode opc, ghidra::VarnodeData* outvar, ghidra::VarnodeData* vars,
            ghidra::int4 isize) override {
    PCodeOp op;
    op.opcode = static_cast<uint32_t>(opc);
    if (outvar) {
      op.output = convert_varnode(*outvar);
    }
    op.inputs.reserve(static_cast<size_t>(isize));
    for (ghidra::int4 i = 0; i < isize; ++i) {
      op.inputs.push_back(convert_varnode(vars[i]));
    }
    out_.push_back(std::move(op));
  }

 private:
  PCodeVarnode convert_varnode(const ghidra::VarnodeData& vn) const {
    PCodeVarnode out;
    out.space = classify_space(vn.space);
    out.offset = vn.offset;
    out.size = vn.size;
    if (out.space == VarnodeSpace::Register) {
      out.reg_name = sleigh_.getRegisterName(vn.space, vn.offset, static_cast<ghidra::int4>(vn.size));
    }
    return out;
  }

  const ghidra::Sleigh& sleigh_;
  std::vector<PCodeOp>& out_;
};

int64_t rel_pcode_delta(const PCodeVarnode& vn) {
  if (vn.size == 4) return static_cast<int32_t>(vn.offset);
  if (vn.size == 2) return static_cast<int16_t>(vn.offset);
  if (vn.size == 1) return static_cast<int8_t>(vn.offset);
  return static_cast<int64_t>(vn.offset);
}

bool is_const_val(const PCodeVarnode& vn, uint64_t val) {
  return vn.space == VarnodeSpace::Const && vn.offset == val;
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
      int64_t target = static_cast<int64_t>(i) + rel_pcode_delta(ops[i].inputs[0]);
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
      int64_t target = i + rel_pcode_delta(ops[i].inputs[0]);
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

  // Include an immediately-preceding early-exit `CBRANCH -> done_idx` (e.g. `if (src == 0) goto done`)
  // in the replaced region so the normalized instruction is completely branchless.
  int64_t rep_start = loop_idx;
  if (rep_start > 0 && ops[rep_start - 1].opcode == ghidra::CPUI_CBRANCH && ops[rep_start - 1].inputs.size() >= 2 &&
      ops[rep_start - 1].inputs[0].space == VarnodeSpace::Const &&
      (rep_start - 1) + rel_pcode_delta(ops[rep_start - 1].inputs[0]) == done_idx) {
    --rep_start;
  }

  // Ensure no other relative branches jump into [rep_start, back_idx].
  for (size_t i = 0; i < ops.size(); ++i) {
    if (static_cast<int64_t>(i) >= rep_start && static_cast<int64_t>(i) <= back_idx) continue;
    if ((ops[i].opcode == ghidra::CPUI_BRANCH || ops[i].opcode == ghidra::CPUI_CBRANCH) && !ops[i].inputs.empty() &&
        ops[i].inputs[0].space == VarnodeSpace::Const) {
      int64_t target = static_cast<int64_t>(i) + rel_pcode_delta(ops[i].inputs[0]);
      if (target >= rep_start && target <= back_idx) return;
    }
  }

  // Allocate fresh Unique varnode offsets disjoint from any existing unique varnodes in `ops`.
  uint64_t next_uniq = 0x10000000ULL;
  auto bump_uniq = [&](const PCodeVarnode& vn) {
    if (vn.space == VarnodeSpace::Unique) {
      uint64_t end = (vn.offset + vn.size + 15ULL) & ~15ULL;
      if (end > next_uniq) next_uniq = end;
    }
  };
  for (const auto& op : ops) {
    if (op.output) bump_uniq(*op.output);
    for (const auto& in : op.inputs)
      bump_uniq(in);
  }
  auto mk_uniq = [&](uint32_t sz) -> PCodeVarnode {
    PCodeVarnode vn;
    vn.space = VarnodeSpace::Unique;
    vn.offset = next_uniq;
    vn.size = sz;
    next_uniq += (sz + 15ULL) & ~15ULL;
    return vn;
  };
  auto mk_const = [](uint64_t val, uint32_t sz) -> PCodeVarnode {
    PCodeVarnode vn;
    vn.space = VarnodeSpace::Const;
    vn.offset = val;
    vn.size = sz;
    return vn;
  };

  const uint32_t sz = counter_vn.size;
  const uint64_t bw = static_cast<uint64_t>(sz) * 8ULL;
  std::vector<PCodeOp> repl;
  auto emit_op = [&](ghidra::OpCode opc, PCodeVarnode out, std::vector<PCodeVarnode> ins) {
    PCodeOp op;
    op.opcode = static_cast<uint32_t>(opc);
    op.output = std::move(out);
    op.inputs = std::move(ins);
    repl.push_back(std::move(op));
  };

  // Compute raw bit index (for non-zero input) via CPUI_LZCOUNT:
  //   BSR:   (bw - 1) - lzcount(src)
  //   BSF/TZCNT: (bw - 1) - lzcount(src & -src)
  PCodeVarnode lz_in = src_vn;
  if (kind == ScanKind::Bsf || kind == ScanKind::Tzcnt) {
    PCodeVarnode neg_src = mk_uniq(sz);
    PCodeVarnode lsb = mk_uniq(sz);
    emit_op(ghidra::CPUI_INT_2COMP, neg_src, {src_vn});
    emit_op(ghidra::CPUI_INT_AND, lsb, {src_vn, neg_src});
    lz_in = lsb;
  }
  PCodeVarnode lz = mk_uniq(sz);
  PCodeVarnode idx = mk_uniq(sz);
  emit_op(ghidra::CPUI_LZCOUNT, lz, {lz_in});
  emit_op(ghidra::CPUI_INT_SUB, idx, {mk_const(bw - 1, sz), lz});

  // Branchless zero-input handling matching SLEIGH semantics:
  //   BSF:   src == 0 ? 0      : idx
  //   BSR:   src == 0 ? bw - 1 : idx
  //   TZCNT: src == 0 ? bw     : idx
  PCodeVarnode is_zero = mk_uniq(1);
  PCodeVarnode is_zero_ext = mk_uniq(sz);
  PCodeVarnode zmask = mk_uniq(sz);
  PCodeVarnode nzmask = mk_uniq(sz);
  PCodeVarnode nz_part = mk_uniq(sz);
  emit_op(ghidra::CPUI_INT_EQUAL, is_zero, {src_vn, mk_const(0, sz)});
  emit_op(ghidra::CPUI_INT_ZEXT, is_zero_ext, {is_zero});
  emit_op(ghidra::CPUI_INT_2COMP, zmask, {is_zero_ext});
  emit_op(ghidra::CPUI_INT_NEGATE, nzmask, {zmask});
  emit_op(ghidra::CPUI_INT_AND, nz_part, {idx, nzmask});

  if (kind == ScanKind::Bsf) {
    emit_op(ghidra::CPUI_COPY, counter_vn, {nz_part});
  } else {
    uint64_t zero_val = (kind == ScanKind::Bsr) ? (bw - 1) : bw;
    PCodeVarnode z_part = mk_uniq(sz);
    emit_op(ghidra::CPUI_INT_AND, z_part, {mk_const(zero_val, sz), zmask});
    emit_op(ghidra::CPUI_INT_OR, counter_vn, {nz_part, z_part});
  }

  // Adjust any surviving relative branches that cross the replaced region.
  const int64_t old_len = back_idx - rep_start + 1;
  const int64_t shift = static_cast<int64_t>(repl.size()) - old_len;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (static_cast<int64_t>(i) >= rep_start && static_cast<int64_t>(i) <= back_idx) continue;
    if ((ops[i].opcode == ghidra::CPUI_BRANCH || ops[i].opcode == ghidra::CPUI_CBRANCH) && !ops[i].inputs.empty() &&
        ops[i].inputs[0].space == VarnodeSpace::Const) {
      int64_t cur_delta = rel_pcode_delta(ops[i].inputs[0]);
      int64_t target = static_cast<int64_t>(i) + cur_delta;
      if (static_cast<int64_t>(i) < rep_start && target > back_idx) {
        ops[i].inputs[0].offset = static_cast<uint64_t>(cur_delta + shift);
      } else if (static_cast<int64_t>(i) > back_idx && target < rep_start) {
        ops[i].inputs[0].offset = static_cast<uint64_t>(cur_delta - shift);
      }
    }
  }

  ops.erase(ops.begin() + rep_start, ops.begin() + back_idx + 1);
  ops.insert(ops.begin() + rep_start, repl.begin(), repl.end());
}

bool is_of_reg(const PCodeVarnode& vn) {
  return vn.space == VarnodeSpace::Register && vn.offset == X86FlagOffsets::kOF && vn.size == 1;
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
      PCodeOp op;
      op.opcode = static_cast<uint32_t>(ghidra::CPUI_INT_SLESS);
      op.output = of_vn;
      PCodeVarnode zero;
      zero.space = VarnodeSpace::Const;
      zero.offset = 0;
      zero.size = operand.size;
      op.inputs = {operand, zero};
      return op;
    };

    const auto& next = ops[i + 1];
    if (next.opcode == ghidra::CPUI_INT_RIGHT && next.inputs.size() == 2 && is_const_val(next.inputs[1], 1)) {
      ops[i] = make_of_sless(*ops[i].output, next.inputs[0]);
      continue;
    }

    if (i + 2 < ops.size() && next.opcode == ghidra::CPUI_LOAD && next.output) {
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
    for (size_t j = 0; j < ops.size(); ++j) {
      if ((ops[j].opcode == ghidra::CPUI_BRANCH || ops[j].opcode == ghidra::CPUI_CBRANCH) && !ops[j].inputs.empty() &&
          ops[j].inputs[0].space == VarnodeSpace::Const) {
        int64_t cur_delta = rel_pcode_delta(ops[j].inputs[0]);
        int64_t target = static_cast<int64_t>(j) + cur_delta;
        if (static_cast<int64_t>(j) < ins_idx && target >= ins_idx) {
          ops[j].inputs[0].offset = static_cast<uint64_t>(cur_delta + 1);
        } else if (static_cast<int64_t>(j) >= ins_idx && target < ins_idx) {
          ops[j].inputs[0].offset = static_cast<uint64_t>(cur_delta - 1);
        }
      }
    }

    PCodeOp or_bit1;
    or_bit1.opcode = static_cast<uint32_t>(ghidra::CPUI_INT_OR);
    or_bit1.output = val;
    PCodeVarnode bit1;
    bit1.space = VarnodeSpace::Const;
    bit1.offset = 2;
    bit1.size = val.size;
    or_bit1.inputs = {val, bit1};
    ops.insert(ops.begin() + ins_idx, std::move(or_bit1));
    ++i;
  }
}

}  // namespace

struct SleighEngine::Impl {
  OverlayLoadImage loader;
  ghidra::ContextInternal context_db;
  ghidra::DocumentStorage doc_storage;
  std::unique_ptr<ghidra::Sleigh> sleigh;
  std::vector<std::string> userops;
};

SleighEngine::SleighEngine(Arch arch, const std::string& spec_dir) : arch_(arch), impl_(std::make_unique<Impl>()) {
  const std::string sla_name = (arch == Arch::X86_64) ? "x86-64.sla" : "x86.sla";
  std::filesystem::path sla_path;

  // 1. Environment override `KARYO_SLEIGH_SPEC_DIR` (enables relocatable wheels / custom installs)
  if (const char* env_dir = std::getenv("KARYO_SLEIGH_SPEC_DIR"); env_dir && env_dir[0] != '\0') {
    std::filesystem::path cand = std::filesystem::path(env_dir) / sla_name;
    if (std::filesystem::exists(cand)) {
      sla_path = cand;
    }
  }
  // 2. Caller-provided / compiled-in spec_dir
  if (sla_path.empty() && !spec_dir.empty()) {
    std::filesystem::path cand = std::filesystem::path(spec_dir) / sla_name;
    if (std::filesystem::exists(cand)) {
      sla_path = cand;
    }
  }
  // 3. Relative to the loaded native library / executable (`sleigh_specs/` or `../sleigh_specs/`)
#if defined(__linux__) || defined(__APPLE__)
  if (sla_path.empty()) {
    static const int kModuleAnchor = 0;
    Dl_info dli{};
    if (dladdr(&kModuleAnchor, &dli) != 0 && dli.dli_fname) {
      std::filesystem::path lib_dir = std::filesystem::path(dli.dli_fname).parent_path();
      for (const auto& rel : {std::filesystem::path("sleigh_specs"), std::filesystem::path("../sleigh_specs"),
                              std::filesystem::path("karyo/sleigh_specs")}) {
        std::filesystem::path cand = lib_dir / rel / sla_name;
        if (std::filesystem::exists(cand)) {
          sla_path = cand;
          break;
        }
      }
    }
  }
#endif
  if (sla_path.empty()) {
    throw std::runtime_error("SLEIGH spec file not found: " + (std::filesystem::path(spec_dir) / sla_name).string());
  }

  impl_->sleigh = std::make_unique<ghidra::Sleigh>(&impl_->loader, &impl_->context_db);

  std::string xml = "<sleigh>" + sla_path.string() + "</sleigh>";
  std::istringstream ss(xml);
  ghidra::Document* doc = impl_->doc_storage.parseDocument(ss);
  impl_->doc_storage.registerTag(doc->getRoot());

  impl_->sleigh->initialize(impl_->doc_storage);

  // Apply standard Ghidra x86 / x86-64 pspec context defaults
  if (arch == Arch::X86_64) {
    impl_->context_db.setVariableDefault("addrsize", 2);
    impl_->context_db.setVariableDefault("opsize", 1);
    impl_->context_db.setVariableDefault("rexprefix", 0);
    impl_->context_db.setVariableDefault("longMode", 1);
  } else {
    impl_->context_db.setVariableDefault("addrsize", 1);
    impl_->context_db.setVariableDefault("opsize", 1);
  }

  impl_->sleigh->getUserOpNames(impl_->userops);
}

SleighEngine::~SleighEngine() = default;

PCodeInsn SleighEngine::lift_insn(const OverlayMap& mem, VA va) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto hex_va = [](VA a) {
    std::ostringstream oss;
    oss << "0x" << std::hex << a;
    return oss.str();
  };
  if (!mem.is_mapped(va, 1)) {
    throw std::runtime_error("SLEIGH cannot lift unmapped VA " + hex_va(va));
  }

  struct OverlayGuard {
    OverlayLoadImage& loader;
    explicit OverlayGuard(OverlayLoadImage& l, const OverlayMap* m, VA target) : loader(l) {
      loader.set_context(m, target);
    }
    ~OverlayGuard() { loader.clear_context(); }
  } overlay_guard(impl_->loader, &mem, va);
  impl_->sleigh->fastReset();

  PCodeInsn insn;
  insn.va = va;
  KaryoPcodeEmit emitter(*impl_->sleigh, insn.ops);

  ghidra::Address addr(impl_->sleigh->getDefaultCodeSpace(), va);
  try {
    ghidra::int4 len = impl_->sleigh->oneInstruction(emitter, addr);
    if (len <= 0 || !mem.is_mapped(va, static_cast<size_t>(len))) {
      throw std::runtime_error("SLEIGH instruction at " + hex_va(va) + " extends into unmapped memory");
    }
    insn.length = static_cast<uint32_t>(len);
  } catch (const ghidra::LowlevelError& e) {
    throw std::runtime_error("SLEIGH decode error at " + hex_va(va) + ": " + e.explain);
  }
  normalize_bitscan_loops(insn);
  normalize_shr1_of(insn);
  normalize_pushf_reserved_bit1(insn);
  return insn;
}

PCodeBlock SleighEngine::lift_block(const OverlayMap& mem, const BasicBlock& bb) {
  PCodeBlock block;
  block.start_va = bb.start_va;
  block.insns.reserve(bb.instructions.size());
  for (const auto& inst : bb.instructions) {
    block.insns.push_back(lift_insn(mem, inst.va));
  }
  return block;
}

std::string SleighEngine::register_name(uint64_t offset, uint32_t size) const {
  std::lock_guard<std::mutex> lock(mutex_);
  ghidra::AddrSpace* reg_space = impl_->sleigh->getSpaceByName("register");
  if (!reg_space) return "";
  return impl_->sleigh->getRegisterName(reg_space, offset, static_cast<ghidra::int4>(size));
}

std::optional<PCodeVarnode> SleighEngine::register_varnode(const std::string& name) const {
  std::lock_guard<std::mutex> lock(mutex_);
  try {
    const ghidra::VarnodeData& vn = impl_->sleigh->getRegister(name);
    PCodeVarnode out;
    out.space = VarnodeSpace::Register;
    out.offset = vn.offset;
    out.size = vn.size;
    out.reg_name = name;
    return out;
  } catch (const ghidra::LowlevelError&) {
    return std::nullopt;
  }
}

std::string SleighEngine::userop_name(uint32_t index) const {
  if (index < impl_->userops.size() && !impl_->userops[index].empty()) {
    return impl_->userops[index];
  }
  return "userop_" + std::to_string(index);
}

const char* SleighEngine::opcode_name(uint32_t opcode) {
  if (opcode >= static_cast<uint32_t>(ghidra::CPUI_MAX)) return "UNKNOWN";
  return ghidra::get_opname(static_cast<ghidra::OpCode>(opcode));
}

}  // namespace karyo
