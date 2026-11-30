# Worklog 004 — Phase 4 Unicorn Micro-Emulator, VM Context Promotion & Futamura VM Devirtualization

**Date:** 2026-11-26  
**Status:** Complete  
**Spec Reference:** [doc/spec/SPEC.md](../spec/SPEC.md)

---

## 1. What Was Built

1. **Native Unicorn Micro-Emulator (`include/karyo/emulator.hpp`, `src/emulator.cpp`):**
   - Linked system `libunicorn.so.2` (`Unicorn 2.1.1`) directly into `karyo_core` using self-contained C ABI bindings (no external `-dev` header package required).
   - Maps PE sections + `OverlayMap` layers + isolated stack/sentinel return frames for both Windows x86 (`PE32`) and x86-64 (`PE32+`).
   - Supports bounded execution (`max_insns`, `timeout_us`), unpacker breakpoints (`stop_va`), decrypted memory slice capture (`snapshot_ranges` $\rightarrow$ `OverlayMap::add_region(..., MemoryMutability::Constant)`), PC execution traces, automatic `observed_indirect_edges` extraction at indirect branch sites, and multi-vector **differential testing** (`MicroEmulator::differential_test` / `proj.differential_test`).

2. **VM Context Promotion & Futamura Bytecode Specialization (`src/llvm_lifter.cpp`, `src/project.cpp`):**
   - **`VMContextPromotionPass` (`LiftedModule::promote_vm_context`):** Promotes constant and affine/masked (`base + idx*scale`, `or disjoint`, `GEP`) `addrspace(1)` accesses inside a VM register/context region (`[ctx_base_va, ctx_base_va + ctx_size)`) into local `addrspace(0)` `karyo_vm_ctx` allocas so LLVM `SROA` + `mem2reg` convert virtual registers (`VR0..VRn`) into pure SSA values.
   - **Futamura-Projection VM Loop Specializer (`LiftedModule::devirtualize_vm` / `"vm_devirt"`):**
     - Automatically identifies the VM dispatcher basic block (`disp_bb`) and Virtual Instruction Pointer (`vip_phi`) feeding `addrspace(1)` bytecode loads.
     - Iteratively specializes constant and conditional (`SelectInst` / `cmov`) VIP transitions into per-wave virtual-state subgraphs (`vstate_<vip>_w<wave>`), demoting non-VIP PHIs and escaping definitions to entry-block allocas to preserve strict SSA dominance across multi-arm virtual branches and halt exits.
     - Interleaves `overlay_fold`, `sccp`, `instcombine`, `simplifycfg`, `stack_promote`, `mba_simplify`, `z3_opaque_pred`, and `default<O2>` to collapse the entire VM interpreter loop, virtual stack/register file, and obfuscated handlers into native straight-line or structured x86-64 code.
   - **One-Shot Hybrid Orchestrator (`Project::devirtualize_function` / `fn.devirtualize`):**
     - Combines Unicorn concrete trace/snapshot seeding + iterative Z3 indirect-branch fallback enumeration (`LiftOptions::emit_indirect_fallback_intrinsic`) so even unexecuted virtual-branch handlers in indirect jump tables (`jmp [r15 + op*8]`) are 100% recovered before specialization.

3. **Python OOP API, CLI, Agent Skill & 3 Custom VM Test Suites:**
   - Exposed `fn.emulate(...)`, `fn.devirtualize(...)`, `ir.promote_vm_context(...)`, `ir.devirtualize_vm(...)`, `passes.VMDevirt`, `passes.DEOBF_VM_PIPELINE`, `proj.differential_test(...)`, and CLI commands `devirt` and `diff-test`.
   - Synced [skills/karyo/SKILL.md](../../skills/karyo/SKILL.md).
   - Built **3 distinct custom x86-64 Virtual Machines** tested end-to-end (devirtualize $\rightarrow$ Z3 equivalence / COFF compile $\rightarrow$ PE detour patch $\rightarrow$ Unicorn differential execution):
     1. **`StackVM` (`tests/cpp/test_phase4_vm_devirt.cpp`):** Custom 64-bit stack-based bytecode VM (`RSI` = VIP, `R12` = VSP on native stack) featuring an MBA-obfuscated `VMBA_ADD` handler (`(a ^ b) + 2*(a & b)`). Collapses to **1 basic block, 4 IR instructions, 0 loads/stores**, proven bit-exact equivalent via Z3 (`EquivStatus::Proven`) and 24-vector differential execution.
     2. **`RegTableVM` (`tests/python/test_phase4_vm_devirt_e2e.py`):** Register-based VM with `.data` `VMContext` (`VR0..VR7`), an 8-entry `.rdata` indirect handler jump table (`jmp [r15 + rax*8]`), and a conditional virtual jump opcode (`OP_JZ_VIP`). Recovers all handlers (including untaken virtual arms via Z3 fallback probes), promotes `VMContext`, and devirtualizes both virtual branches to `0` loads, `0` stores, and `0` switches.
     3. **`EncryptedBytecodeVM` (`tests/python/test_phase4_vm_devirt_e2e.py`):** Runtime XOR-encrypted bytecode unpacker stub + `StackVM`. Uses `fn.emulate(stop_va=vm_entry_va, snapshot_ranges=...)` to capture decrypted bytecode into a `Constant` `OverlayMap`, devirtualizes the VM to 1 native basic block, detour-patches `entry_fn` to bypass both unpacker and VM (>10x fewer instructions executed), and passes 24-vector differential testing.

---

## 2. Key Technical Notes for Future Agents
- **Cloning Halt (`ReturnInst`) Blocks in `devirtualize_vm`:** Dispatcher blocks often define SSA values (or `DemotePHIToStack` reloads) consumed directly by the VM's halt/exit block. Including `ReturnInst` blocks inside the cloned `body_blocks` subgraph—plus demoting any escaping instructions via `llvm::DemoteRegToStack` and scoping `vstate` caches per wave—guarantees valid SSA dominance even when the original dispatcher becomes unreachable and gets deleted by `SimplifyCFG`.
- **Iterative Z3 Handler Discovery After Partial Trace Seeding:** A concrete Unicorn run only exercises handlers along one input path (e.g., `rdx == 0` in `RegTableVM`). Lifting discovery probes with `emit_indirect_fallback_intrinsic = true` attaches `@karyo.jump_indirect` to the `SwitchInst` default arm so Z3 specifically solves for **unseen** handler table entries (`target != h0 && ...`) until UNSAT, then re-lifts cleanly without external intrinsics for COFF emission.
- **Module-Level vs. Function-Level Pass Pipelines:** `LiftedModule::run_passes` automatically splits module pipelines (`default<O1/O2/O3>`) from function pass segments so mixed pipelines like `"simplifycfg,adce,default<O2>"` execute seamlessly under LLVM 19's New PassManager.

---

## 3. Verification
- `cmake --build build -j16` — **0 errors, 0 warnings**
- `ctest --test-dir build --output-on-failure` — **16/16 C++ tests passed (`1.36s`)**
- `PYTHONPATH=build/python:python pytest tests/python -vv` — **8/8 Python E2E tests passed (`5.12s`)**

---

## 4. Next Steps (Phase 5)
1. **Optional IDA Pro (`idalib`) Bridge Addon:** Import function boundaries, switch idioms, and type metadata from `.i64` databases directly into Karyo's `Workspace` while reusing the exact same SLEIGH $\rightarrow$ LLVM 19 $\rightarrow$ Z3 $\rightarrow$ Patcher core.
2. **Linux ELF (`x86` / `x86-64`) Target Support:** Extend binary loader, SysV AMD64 ABI lifter conventions, ELF `.o` emission, and LIEF ELF section/detour patching.
