# Worklog 012 — VMProtect 3.9.4 x64 Devirtualization: 32-Bit GPR ZEXT, Algebraic Absorbing Folds, and `TwoVal` 2-Way Table-Load Forking

**Date:** 2026-12-02

## Summary
Devirtualized a live **VMProtect 3.9.4 (x86-64)** binary (`vmp_loop_const_64.vmp.exe`, function `0x140001000`) end-to-end into a single branchless, `willreturn memory(none)` native LLVM IR block (`sum_{i=0..35} (i ^ (uint32_t)rcx)`) in **2.32s**, reducing dynamic instruction count from **961,092** to **63** (**15,255× reduction**) with 5/5 bit-exact Unicorn equivalence matches (`rcx ∈ {0, 1, 5, 10, 0x12345678}`).

Four generic, protector-agnostic `ConcolicExplorer` improvements in `src/concolic_explorer.cpp` made this possible:

1. **x86-64 32-bit GPR zero-extension invariant (`gpr64_compact_offs_`):**
   - Ghidra SLEIGH omits `ZEXT(32->64)` on certain 32-bit x86-64 memory/register ops (such as `xchg [mem], esi`), leaving stale upper-32-bit garbage in 64-bit GPRs (`0x2_7FF7FFC0`).
   - `ConcolicExplorer::write_vn` now unconditionally zeroes bytes `[coff+4 .. coff+7]` (in concrete state, `reg_known`, `reg_twoval`, and emitted IR) whenever `arch == X86_64 && vn.size == 4` targets a 64-bit GPR (`RAX..R15`).
2. **Sound algebraic absorbing & identity folds in P-Code evaluation:**
   - Added absorbing/identity constant folds for `INT_AND` (`0 & sym == 0`, `~0 & sym == sym`, `x & x == x`), `INT_OR` (`~0 | sym == ~0`, `0 | sym == sym`, `x | x == x`), `INT_MULT` (`0 * sym == 0`, `1 * sym == sym`), `INT_ADD`/`INT_XOR` (`+ 0`, `^ 0`), `INT_SUB` (`- 0`), shifts (`0 << sym == 0`, `0 >> sym == 0`, `~0 >>s sym == ~0`), overflow intrinsics (`carry(x, 0) == 0`, `sborrow(x, 0/x) == 0`), comparisons (`x == x`, `x <u 0`), and `BOOL_AND`/`BOOL_OR`/`BOOL_XOR`.
   - Prevents dead/cancelled symbolic flags (`0 & sym_CF`) from tainting registers and memory addresses during exploration.
3. **`TwoVal` 2-element flat-pair abstract domain & 2-way concrete table-load / indirect-branch forking:**
   - Introduced `TwoVal { v0, v1, bits }` on `SymVal` and `ConcolicState` (`reg_twoval`, `mem_twoval`) with lattice-preserving state joins (`Concrete(c) ⊔ TwoVal{v0, v1} = TwoVal{v0, v1}` when `c ∈ {v0, v1}`).
   - Created from single-bit masks (`and(sym, 2^k)` → `{0, 2^k}`, `or(sym, ~2^k)` → `{~2^k, ~0}` — handling VMP's `V_NOR`-synthesized masks too) and boolean/compare/carry ops (`{0, 1}`), and propagated soundly across arithmetic, shifts, unary ops, casts, registers, and concrete stack slots.
   - At `CPUI_LOAD` (within `vm_ranges` or when `fork_on_setcc` is enabled), if a symbolic address has `TwoVal{va0, va1}` and both addresses hold concrete values `val0 != val1`, `ConcolicExplorer` forks cleanly on `icmp eq addr, va1` (tagging `branch_tag = 1 / 2`) into concrete `val0` and `val1`. Also forks `CPUI_BRANCHIND` when the jump target has `TwoVal`.
4. **Intra-block byte-granular store-to-load forwarding (`forward_overlapping_alloca_loads`):**
   - Tracks non-escaping `AllocaInst`s at 1-byte granularity (`Const(u8)` or `Slice{src, byte_idx}`), reconstructing loaded integers from overlapping/misaligned stores (e.g. `store i64` at `+2` + `store i32` at `+0` + `load i64` at `+0`) that LLVM SROA/GVN leave unpromoted.
   - Eliminates VMP's unaligned RFLAGS stack-slot artifacts completely so LLVM O3 collapses the loop exit condition and vectorizes/unrolls the function to 63 instructions.

## Verification
- `ctest --test-dir build --output-on-failure`: **20/20 passed** (`6.83s`).
- `PYTHONPATH=build/python:python pytest tests/python -v`: **47/47 passed** (including 3 new regression tests in `tests/python/test_patcher_and_abi_hardening.py`: `test_concolic_x64_32bit_xchg_zero_extends_and_absorbing_folds`, `test_concolic_twoval_branchless_table_load_forks_vm_jcc_loop`, and `test_concolic_overlapping_misaligned_alloca_store_to_load_forwarding`).
- Live VMP 3.9.4 x64 (`vmp_loop_const_64.vmp.exe`): `0x140001000` devirtualized in `2.32s`, `vm_exits=2`, zero `karyo.jump_indirect`, zero `alloca`s, `961,092 -> 63` insns (**15,255× reduction**), patched PE verified 5/5 bit-exact against original VMP binary via Unicorn.
