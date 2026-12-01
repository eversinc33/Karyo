# Tencent VM (TVM) — Architecture Research Notes

Research notes on the publicly documented architecture of **Tencent VM (TVM)** (commonly observed in `.tvm0` sections of Tencent-protected Windows PE32+ binaries and kernel drivers) and how its virtualization primitives map to **Karyo**'s devirtualization pipeline.

---

## 1. PE Layout & Entry Structure

- **`.tvm0` Section:** Virtualized bytecode streams, dispatcher loops, and native handler routines are consolidated in a custom `.tvm0` (or `.tvm`) PE section.
- **Trampolines:** Original function prologues are replaced with trampolines jumping into `.tvm0` VM entry stubs.
- **Monolithic `.pdata` Entry:** Instead of per-handler unwind records, TVM typically registers a single large `.pdata` `RUNTIME_FUNCTION` entry covering the entire VM dispatcher/handler region, paired with a custom SEH exception handler and `UWOP_SET_FPREG` (`rbp`).

---

## 2. Stack-Anchored VM Context (`rbp`-Relative)

- **Frame Setup:** On `VMENTER`, TVM allocates a local stack frame (commonly `sub rsp, 0x68` or similar) and anchors the frame pointer (`mov rbp, rsp`).
- **Context Layout:** Unlike VMs that keep virtual state in fixed `.data` globals or solely in scratch GPRs, TVM stores the guest architectural state on the **stack relative to `rbp`** (with guest GPRs `rax..r15` and `rflags` mirrored across structured `rbp+offset` slots, e.g. `rbp+0x00` and `rbp+0x90`).
- **Dispatcher & Handlers:** A central or threaded dispatcher fetches custom bytecode, decodes/decrypts opcodes and immediates (often using rolling keys, bit-rotations, and MBA expressions), and jumps to native handlers that mutate the `rbp`-relative guest context and advance the virtual instruction pointer (VIP).

---

## 3. Boxed Instructions (`VMEXIT` / `VMENTER`), SEH & CET

- **Boxed Native Instructions:** Instructions that are difficult or unsafe to emulate purely in bytecode (external calls, privileged/system instructions, complex floating-point/SIMD ops) are executed via **boxing**: restoring native registers from the `rbp` context (`VMEXIT`), running the native instruction(s), and re-capturing registers back into the VM context (`VMENTER`).
- **SEH & Virtual Unwinding:** TVM's custom exception handler maps virtualized non-volatile guest registers back into the Windows `CONTEXT` structure and performs a virtual unwind via phantom/dummy unwind records so native Windows SEH unwinding works seamlessly.
- **Intel CET Shadow-Stack Compatibility:** Modern TVM builds maintain CET shadow-stack balance (e.g., `ENDBR64`, `RDSSPQ`/`INCSSPQ` sequences and valid call/ret frame discipline) so kernel-mode shadow-stack checks do not raise `#CP` faults.

---

## 4. Prior Public Devirtualization Approaches

- **`tvm-devirt` (`jz0`):** Static analysis, abstract interpretation, and SMT-based handler semantic recovery + CFG reconstruction.
- **`tvm-recover` (`NeuroSaki987`):** Emphasizes **algebraic simplification** over heavy SMT queries (avoiding solver timeouts on MBA-heavy handlers), lifting recovered guest semantics to **LLVM IR** and recompiling clean native code back into a new PE section for IDA/Ghidra analysis.

---

## 5. Mapping TVM Primitives to Karyo

| TVM Primitive | Karyo Current Status | Gap / Needed Hardening |
| :--- | :--- | :--- |
| **Stack-anchored (`rbp`-relative) VM context** | `StackPromotionPass` promotes `karyo_stack` accesses; `ConcolicExplorer` supports fixed-VA `MemoryArena`s | Add `rbp`/`rsp`-relative `StateExpr` & stack-frame `MemoryArena` support in `ConcolicExplorer` (since context VA is on the stack, not a fixed `.data` VA) |
| **Rolling-key / MBA handler decoding** | `ConcolicConfig.node_key` (`vpc_expr`, `key_exprs`) + `CoBRAMBA` algebraic simplifier | Already well-aligned with `tvm-recover`'s algebraic-first approach |
| **Boxed native instructions (`VMEXIT` -> native -> `VMENTER`)** | `CallBoundarySpec` handles native call boundaries & `noop_vas` | Handle inline `VMEXIT`->native->`VMENTER` re-entry loops cleanly without misclassifying them as function exits |
| **CET & kernel instructions (`endbr64`, `rdsspq`, `incsspq`, `cr*`, `gs:`)** | `gs:`/`fs:`, `cpuid`, `rdtsc` lowered in `llvm_lifter.cpp` | Verify/add SLEIGH lowering for `endbr64` (NOP) and `rdsspq`/`incsspq` (no-op or intrinsic) so lifting/emulation doesn't stall |
| **Monolithic `.pdata` & PE32+ writeback** | `PEPatcher` merges `.pdata` + emits `DIR64` relocs + in-place `.text` placement | Ensure patching into a driver with a giant `.tvm0` `.pdata` entry preserves non-overlapping unwind entries cleanly |
| **Kernel-mode (`.sys`) imports & `DriverEntry`** | LIEF PE32+ loader + `synth_imports` | Ensure `ntoskrnl.exe` / `HAL.dll` imports and kernel-driver PE flags (`SUBSYSTEM_NATIVE`) round-trip cleanly in `PEPatcher` |

---

## 6. References

- Public TVM devirtualization research & toolchains: `tvm-devirt` (`jz0`), `tvm-recover` (`NeuroSaki987`), Back Engineering Labs / `k0mkc` analyses of `.tvm0` stack layout, SEH virtual unwinding, and CET compatibility.
