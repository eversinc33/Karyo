# Worklog 002 — Phase 2 LLVM Deobfuscation Passes, COFF Mini-Linker & PE Patcher

**Date:** 2026-11-26  
**Status:** Complete  
**Spec Reference:** [doc/spec/SPEC.md](../spec/SPEC.md)

---

## 1. What Was Built

1. **LLVM Deobfuscation Pass Helpers (`include/karyo/llvm_lifter.hpp`, `src/llvm_lifter.cpp`, `python/karyo/passes.py`):**
   - **`StackPromotionPass` (`stack_promote`):** Traces constant integer offsets derived from `karyo_stack` (`64 KB` local frame buffer seeded at offset `0xF000`) across `ptrtoint`, `add`/`sub`, `PHI`, and `inttoptr` chains, rewriting `addrspace(1)` stack loads/stores into `addrspace(0)` `inbounds` GEPs. Paired with `SROA` + `mem2reg`, this eliminates `push`/`pop` junk, shadow-space spills, and local stack frames completely (`0` loads, `0` stores).
   - **`PartialRegCleanupPass` (`partial_reg_cleanup`):** Simplifies redundant x86 partial-register bitmask overwrites (`AL` $\rightarrow$ `AX` $\rightarrow$ `EAX` clobbers and narrow `trunc` over masked `or`/`and` chains).
   - **`CFFUnflattenPass` (`cff_unflatten`):** Detects control-flow-flattening dispatchers (`SwitchInst` and cascading `ICmpInst` subgraphs driven by state `PHINode`s), concretely evaluates target case blocks for both constant incoming states and conditional `SelectInst(cond, C_true, C_false)` transitions (`CMOVcc` / `SimplifyCFG` diamonds), demotes non-state `PHINode`s via `llvm::DemotePHIToStack` before edge rewiring, and runs `mem2reg` + `simplifycfg` to reconstruct valid SSA dominance on the unflattened CFG.
   - **Intra-Block `inst_next` Branch Fix (`CMOVcc`, `REP`, etc.):** SLEIGH translates instructions like `CMOVZ` using a `CPUI_CBRANCH` targeting `Ram(insn_next_va)` (even when `insn_next_va` is inside the middle of a basic block rather than a block leader). Added lazy `inst_next` join blocks per instruction so mid-block `CMOVcc` lifts cleanly to an SSA diamond / `select`.
   - **Full `raw_state_abi` Marshaling:** `LLVMLifter::lift_cfg` now loads initial GPRs (`RAX..R15` on x64, `EAX..EDI` on x86) from `ptr %state` at entry and writes final GPRs back to `ptr %state` at exit when `opts.raw_state_abi = true`.

2. **COFF Mini-Linker, ABI Shim Generator & PE Patcher (`include/karyo/pe_patcher.hpp`, `src/pe_patcher.cpp`):**
   - Parses LLVM-emitted COFF `.obj` files in-memory via `llvm::object::COFFObjectFile`.
   - Injects a new executable `.karyo` section via `LIEF::PE::Binary::add_section` and lays out `.text`/`.rdata`/`.data`/`.bss`, 6-byte IAT jump thunks (`__karyo_iat_<name>`), and optional GPR-preserving ABI shims.
   - Resolves COFF relocations:
     - AMD64: `IMAGE_REL_AMD64_REL32`..`REL32_5`, `IMAGE_REL_AMD64_ADDR64` (+ `.reloc` `DIR64`), `IMAGE_REL_AMD64_ADDR32NB`.
     - I386: `IMAGE_REL_I386_REL32`, `IMAGE_REL_I386_DIR32` (+ `.reloc` `HIGHLOW`), `IMAGE_REL_I386_DIR32NB`.
     - Automatically links external calls to untouched binary routines (`__karyo_va_<hex>`) and imports.
   - **Zydis-Encoded GPR ABI Shim (`PEPatcher::build_raw_state_shim`):** Encodes a 16-byte stack-aligned (`sub rsp, 0xA8` on Win64: 32B shadow space + 128B `State64` + 8B alignment) wrapper that spills/restores all GPRs around `raw_state_abi` functions.
   - Writes 5-byte `JMP rel32` (or 14-byte `FF 25` absolute RIP jump if $>2\text{ GB}$) detour trampolines at each `original_va`.

3. **Python OOP API, CLI & Agent Skill Updates:**
   - Added `LiftedIR.{promote_stack,cleanup_partial_regs,unflatten_cff,simplify_mba}`, `passes.{StackPromote,PartialRegCleanup,CFFUnflatten,DEOBF_CFF_PIPELINE}`, `Project.patch_binary(...)`, `PatchReport`, and `karyo patch` / `karyo-cli patch`.
   - Synced [skills/karyo/SKILL.md](../../skills/karyo/SKILL.md).

---

## 2. Key Technical Notes & Lessons Learned
- **SLEIGH `inst_next` Targets in Mid-Block Instructions:** In Ghidra's `ia.sinc`, conditional instructions like `CMOVcc` branch to `inst_next` in the `ram` address space (`op.inputs[0].space == VarnodeSpace::Ram`, `offset == insn_next_va`) rather than `Const` relative P-Code indices. Checking `target == insn_next_va && has_next_insn_in_bb` prevents premature jumps to `exit_bb`.
- **SSA Dominance During CFF Unflattening:** When `mem2reg` runs before `cff_unflatten`, live registers modified across flattened cases become `PHINode`s in the dispatcher block. Calling `llvm::DemotePHIToStack` on all non-state `PHINode`s prior to bypassing the dispatcher—followed by `mem2reg`—guarantees valid SSA dominance without complex manual PHI reconstruction.
- **PE Section Mapping Size:** LIEF's `sec.content()` slices to `min(virtual_size, raw_size)` when a newly added section has `virtual_size < raw_size`. `PEImage::load_bytes` now maps `max({virtual_size, raw_size, span.size()})` zero-padded bytes to match the Windows PE loader.

---

## 3. Verification
- `cmake --build build -j$(nproc)` — **0 errors, 0 warnings**
- `ctest --test-dir build --output-on-failure` — **12/12 C++ tests passed (`0.55s`)**
- `PYTHONPATH=build/python:python pytest tests/python -vv` — **4/4 Python E2E tests passed (`1.16s`)**, including:
  - Differential Unicorn x86-64 execution of an OLLVM CFF + MBA + stack-junk + `.rdata` PE64 binary before and after `DEOBF_CFF_PIPELINE` + `patch_binary()` across 6 test vectors (100% identical `RAX` outputs + verified dynamic instruction reduction).
  - Differential Unicorn x86-64 execution of a non-standard ABI function (`R11 + RSI -> RAX & R13`, preserving `RCX`) using `raw_state_abi=True` + `use_raw_state_shim=True`.

---

## 4. Next Steps (Phase 3)
1. **LLVM IR $\rightarrow$ Z3 Lifter (`include/karyo/z3_lifter.hpp`, `src/z3_lifter.cpp`):**
   - Link system `libz3` (`z3++.h`) in `CMakeLists.txt`.
   - Translate LLVM scalar/bitvector instructions and `addrspace(1)` memory (`Array(BV64, BV8)` seeded by `OverlayMap` constants) into `z3::expr`.
2. **Equivalence Verifier (`verify_equiv`):**
   - Implement fast concrete random fuzzing (100 vectors) followed by Z3 `prove(out_a == out_b)` with counterexample extraction (`{"rcx": ..., "rdx": ...}`).
3. **Z3-Backed Deobfuscation Passes:**
   - `OpaquePredicatePass` (`z3_opaque_pred`): folds provably constant `i1` branch conditions into unconditional jumps.
   - `IndirectBranchResolvePass` (`z3_indirect_br`): bounded Z3 target enumeration feeding resolved targets back into `Disassembler::build_cfg(..., extra_edges)`.
