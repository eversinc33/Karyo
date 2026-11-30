# 005 — Phase 4.5: Real-World Malware Hardening & Relocated-PE `verify_by_emulation`

**Date:** 2026-11-26  
**Status:** Complete & Verified (16/16 C++ tests, 10/10 Python E2E tests, 5 real-world malware binaries)

---

## 1. Summary of Consumer Dogfooding & What Was Built

We evaluated Karyo out-of-project (`/tmp/karyo_consumer_eval`) as an external consumer against 5 real-world malware binaries downloaded via VirusTotal:
- **Lumma Stealer** (`00f1a9c6185b346f8fdf03e7928facfc44fc63e6a847eb21fa0ecd7fb94bb7e3` & `ecabbeae6218b373f2d3a473d9f6add4ba5482ea3b97851c931197fb8993f8ef` — reproducing Ryan Weil's write-up).
- **ANELLDR (`AnelLoader`)** (`f333358850d641653ea2d6b58b921870125af1fe77268a6fdfeda3e7e0fb636d` `TurboActivate.dll` & `362b0959b639ab720b007110a1032320970dd252aa07fc8825bb48e8fdd14332` `JSFC.DLL`).
- **Remus Stealer** (`7620beaf22b5c883724eb2057fdd7790365cae649c45cb2c2ab4978714dc171f` — 64-bit PE32+ payload with `.data` indirect branches, custom CRC32 API hashing, and mixed quadratic MBA strings).

### Key Fixes & Subsystems Implemented
1. **Sound Cone-of-Influence + `DominatorTree` `Z3OpaquePred` (`src/z3_engine.cpp`):**
   - Replaced whole-function 4-iteration loop unrolling in `fold_opaque_predicates` with backward Cone-of-Influence expression translation constrained by `llvm::DominatorTree` (`BasicBlockEdge`) dominating guards, treating loop `PHINode`s and unconstrained memory as free symbolic bitvectors.
   - Eliminates unsound branch pruning on loops $>4$ iterations (fixing `WinMain` call loss) and drops 221-block Lumma `sub_4324DE` / 1,057-block `mw_main_routine` solve times from $>30\text{s}$ timeouts to `0.96s` / `8.73s`.
2. **Optimization-Block & Multi-Block Sub-Dispatcher `CFFUnflattenPass` (`src/llvm_lifter.cpp`):**
   - Added evaluation of `SelectInst` and `llvm.{uadd,sadd,usub,ssub,umul,smul}.with.overflow` trees (for signed binary-search CFF dispatchers like Lumma's `cmp eax, C; jnle`).
   - Added shared optimization-block / `LoopSimplify` backedge cloning (`opt_merge_pred`), critical-edge splitting into PHI merge blocks, and clean pre-demotion `RedirectPlan` computation so bypassing `found_disp` never injects `poison` into live sub-dispatcher or exit blocks.
   - Normalized `"instcombine"` $\rightarrow$ `"instcombine<no-verify-fixpoint>"` in `LiftedModule::run_passes` so LLVM 19 does not abort on non-convergent single-iteration fixpoint checks.
3. **`.data` `SelectInst` & Post-Loop Indirect Jump Recovery (`src/z3_engine.cpp`, `src/project.cpp`):**
   - Upgraded `resolve_indirect_jumps` probe pipeline with `partial_reg_cleanup,stack_promote,sroa,overlay_fold,sccp` and added recursive `SelectInst`-of-`ConstantInt` + overlay constant-load evaluation in both `enumerate_indirect_targets` (loop-independent IR scan) and `Z3Translator`.
   - Automatically recovers Remus Stealer's `.data` indirect jump tables (`0x1400304E0`: `5` $\rightarrow$ `26` blocks, `0` unresolved; `0x140030AC0`: `4` $\rightarrow$ `28` blocks, `0` unresolved; `0x140008EA0`: `6` $\rightarrow$ `38` blocks).
4. **Windows x86 / x64 ABI & PE Patcher Hardening (`src/pe_image.cpp`, `src/llvm_lifter.cpp`, `src/pe_patcher.cpp`):**
   - Simulated Windows loader IAT binding via deterministic synthetic VAs (`0x7DF00000 + idx * 16`), rewriting indirect IAT calls to `@__karyo_iat_<Name>` and applying Win32 `__stdcall` stack-cleanup deltas (`ESP += 4 + stdcall_bytes`, fixing `sub_42A9CE` `GetSystemMetrics` drift).
   - Promoted unread caller stack arguments (`[esp+4..]` on x86, `[rsp+0x28..]` on x64) via `ptrtoint(@llvm.addressofreturnaddress()) + rel_off` in `addrspace(1)` (preventing LLVM `BasicAA` from folding `+0x30` loads past the 8-byte return-address slot to `poison`) and added `XMM0..XMM15` register lifting.
   - Added `"no-stack-arg-probe"` on lifted functions, fixed 32-bit COFF leading-underscore unmangling for `___karyo_iat_*`, and added `.karyo` stubs for `__chkstk`, `karyo.call_indirect`, and `karyo.intrinsic.*`.
5. **Relocated-PE Input-Set Emulation Verification (`verify_by_emulation` / `InputCase` / CLI `verify-emu`):**
   - Added `PEPatcher::patch_pe_to_memory` (zero-disk-IO in-memory LIEF `.karyo` linking & relocation) + `PEImage::load_bytes` so `fn.verify_by_emulation(...)` and `exp.verify_by_emulation(...)` link and relocate candidate IR into a genuine in-memory PE image—preserving `.data`/`.rdata` globals, helper calls, jump tables, and optional IAT return stubs (`stub_iat=True`).
   - Added `karyo.InputCase` auto-marshaling `bytes`/`str` buffer arguments into scratch memory (`0x60000000`), binding Win64 (`rcx, rdx, r8, r9, [rsp+0x28]...`) / x86 (`[esp+4]...`) ABI slots, applying `mem` overrides, and verifying return values + `compare_mem` slices.
6. **Consumer Packaging & Ergonomics:**
   - Added `pyproject.toml`, auto-discovery of `build/python/_karyo_native*.so` in `karyo`, `.to_dict()` on `IRMetrics`, `extra_edges` / `max_blocks` (raised default `512` $\rightarrow$ `4096`) on `fn.cfg()` and `fn.lift()`, and updated `skills/karyo/SKILL.md`.

---

## 2. Verification Commands & Results

```bash
cmake --build build -j16
ctest --test-dir build --output-on-failure
PYTHONPATH=build/python:python:tests/python pytest tests/python -vv
PYTHONPATH=/home/evsc/Documents/repos/Karyo/python python3 /tmp/karyo_consumer_eval/scripts/09_reverify_all_real_malware.py
```

- **C++ Unit Tests:** `16/16` passed (`0` warnings).
- **Python E2E Tests:** `10/10` passed (including `test_phase4_5_hardening_e2e.py` verifying obfuscated `djb2` with mutable `.data` global seed + `.data` indirect jump table + Lumma-style optimization-block CFF + 6th Win64 stack argument).
- **Real-World Malware Re-Verification:**
  - **Lumma `WinMain` (`0x4281BD`):** `12` blocks $\rightarrow$ `1` block (`8` IR insns) preserving `mw_integrity_checks`, `mw_set_cnc`, `mw_main_routine`, and `ExitProcess`, patched cleanly via `patch_binary`.
  - **Lumma `sub_42A9CE`:** `31` blocks $\rightarrow$ `1` block in `0.08s`; `sub_4324DE`: `223` $\rightarrow$ `130` blocks in `0.96s`; `mw_main_routine` (`0x423630`): `1,063` $\rightarrow$ `657` blocks in `8.73s`.
  - **ANELLDR (`TurboActivate.dll`):** `0x10018C01` reduced `49/448` $\rightarrow$ `2/33` (`93%` reduction) in `0.11s` and patched cleanly via `patch_binary`.
  - **Remus Stealer (`7620beaf...`):** `0x1400304E0` (`5` $\rightarrow$ `26` blocks, `0` unresolved), `0x140030AC0` (`4` $\rightarrow$ `28` blocks, `0` unresolved), and 6-arg `0x1400313F0` verified equivalent via `exp.verify_by_emulation` with UTF-16LE `InputCase` buffers.

---

## 3. Next Steps (Phase 5 Backlog)

1. **Integrate Trail of Bits' `CoBRA` (`https://github.com/trailofbits/CoBRA`) for General / Non-Linear MBA Solving:**
   - Integrate `CoBRA` to synthesize simplified expressions for polynomial and mixed-product/non-linear MBAs (such as Remus Stealer's `(x | 0x5C90)*(x & 0x5C90) + ((x & 0x5C90) ^ 0x5C90)*(x & 0xA36F)` string decryptor MBA).
   - Expose as a composable pass/method (`passes.CoBRAMBA`, `ir.cobra_simplify()`) and JSON CLI tool call (`karyo cobra-simplify` / `karyo mba-simplify --engine cobra`), verified automatically via Z3 `verify_equiv` or `verify_by_emulation`.
2. **Optional `idalib` Bridge Addon:** Import/export function boundaries, symbols, comments, and deobfuscated `.karyo` patches with IDA Pro 9.x headless databases.
3. **Linux ELF (`x86` / `x86-64`) Loader & Patcher Support:** Generalize `PEImage`/`PEPatcher` behind an executable image interface using LIEF's ELF parser/builder and System V AMD64 ABI lifting.
