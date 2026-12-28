#pragma once

#include <karyo/sleigh_engine.hpp>
#include <karyo/types.hpp>

#include <cstdint>
#include <vector>

namespace karyo {

/// Sign-extends a `VarnodeSpace::Const` relative P-Code branch offset (which SLEIGH may encode
/// narrower than 8 bytes on x86/x86-64) to a signed 64-bit P-Code op index delta.
int64_t sext_pcode_rel(const PCodeVarnode& vn);

/// Adjusts relative intra-instruction `Const` branch offsets after replacing `[rep_start, rep_end]`
/// with `new_len` ops, widening any adjusted branch offset varnode to 8 bytes to prevent overflow.
void adjust_relative_pcode_branches_on_replace(std::vector<PCodeOp>& ops, int64_t rep_start, int64_t rep_end,
                                               int64_t new_len);

/// Adjusts relative intra-instruction `Const` branch offsets after inserting `delta` ops at `ins_idx`,
/// widening any adjusted branch offset varnode to 8 bytes to prevent overflow.
void adjust_relative_pcode_branches_on_insert(std::vector<PCodeOp>& ops, int64_t ins_idx, int64_t delta);

/// Runs architecture-level P-Code normalizations on a decoded instruction (`bsf`/`bsr`/`tzcnt`
/// bitscan compression, `shr 1` `OF`, `pushf` reserved bit 1, `DIV`/`IDIV` `#DE` overflow traps,
/// SSE2/MMX packed shift count & self-alias normalization, and lowering direct `Ram` varnodes
/// inside `LOCK ... UNLOCK` instructions to explicit `LOAD`/`STORE`).
void normalize_pcode_insn(PCodeInsn& insn, Arch arch, uint32_t lock_userop_idx = UINT32_MAX,
                          uint32_t unlock_userop_idx = UINT32_MAX);

}  // namespace karyo
