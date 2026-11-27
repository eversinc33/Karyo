---
name: karyo
description: Headless Windows PE (x86/x86-64) reverse engineering and deobfuscation using the Karyo OOP Python API and CLI. Use when analyzing, triaging, lifting to LLVM IR, folding constant overlays, experimenting with deobfuscation passes, or compiling Windows COFF object files from obfuscated PE binaries.
---

# Karyo Agent Playbook

Karyo is a headless, standalone C++20/Python deobfuscation framework targeting **Windows PE32 / PE32+ (x86 / x86-64)** binaries. It uses a local transactional SQLite workspace (`target.karyo/`)—**no MCP or background server is needed**. Write concise Python scripts directly against `import karyo`.

## 1. Progressive Disclosure Workflow (Save Context Tokens)

Never dump raw disassembly or full LLVM IR for an entire binary. Always follow this ladder:
1. **Initialize / Open Workspace:** `proj = karyo.create("target.exe", "target.karyo")` (or `karyo.open("target.karyo")`).
2. **Triage First:** Call `proj.triage(limit=10)` to rank functions by `obfuscation_score` (cyclomatic complexity, indirect branches, dispatcher fan-in, bitwise/MBA ratio).
3. **Inspect Structure Before IR:** Call `fn.cfg().outline()` for compact block/edge JSON before lifting.
4. **Experiment Transactionally:** Always wrap speculative deobfuscation passes and overlays inside `with proj.experiment("name") as exp:` so failed attempts auto-rollback cleanly.

## 2. Core OOP API Quick Reference

```python
import karyo
from karyo import passes

# Open or create workspace
proj = karyo.create("sample.exe", "sample.karyo")
# proj = karyo.open("sample.karyo")

# Triage obfuscated functions
for entry in proj.triage(limit=5):
    print(entry.to_dict())

fn = proj.func(0x140001000)  # by VA or function name
print(fn.cfg().outline())
```

### Transactional Experiments & Overlay Constant Folding

```python
# Baseline lift committed to main
with proj.experiment("baseline") as exp:
    base_ir = fn.lift(opt_pipeline="mem2reg,dce")
    exp.commit("Initial baseline lift")

# Speculative pass with constant OverlayMap (auto-rolls back unless committed)
with proj.experiment("fold_rodata_and_o2") as exp:
    ov = fn.overlay.clone()
    ov.add_const(0x140005000, b"\x37\x13\x00\x00\x00\x00\x00\x00", label="key_table")
    fn.save_overlay(ov)

    ir = fn.lift(overlay=ov, opt_pipeline=passes.DEOBF_STANDARD_PIPELINE)
    diff = exp.diff(fn)
    ok, err = ir.verify()

    if ok and diff.insns_delta < 0:
        exp.commit(f"Reduced IR insns by {-diff.insns_delta}")
    else:
        exp.rollback()
```

### Z3 Equivalence Verification, Opaque Predicates & Interleaved Indirect-Jump Recovery

```python
# 1. Baseline lift committed to main
with proj.experiment("baseline") as exp:
    fn.lift(opt_pipeline="mem2reg,stack_promote,sroa,dce")
    exp.commit("Baseline lift")

# 2. Speculative Z3 + CFF + MBA deobfuscation with mathematical proof gate!
with proj.experiment("z3_deobf") as exp:
    ir = fn.lift(opt_pipeline=passes.DEOBF_Z3_PIPELINE)
    proof = exp.verify_equiv(fn)  # Fuzz-then-prove via Z3!
    if proof.equivalent:
        exp.commit(f"Proven bit-exact equivalent ({proof.status})")
    else:
        print("Counterexample:", proof.counterexample)
        exp.rollback()

# 3. Interleaved CFG <-> LLVM <-> Z3 indirect jump recovery (jump tables / computed jumps)
res = fn.resolve_indirect_jumps()
print(res.cfg.outline(), res.resolved_edges)

# 4. Trail of Bits CoBRA MBA Simplification (standalone expression OR lifted IR)
mba = karyo.cobra_simplify(
    "((x | 0x5C90) * (x & 0x5C90)) + (((x & 0x5C90) ^ 0x5C90) * (x & 0xA36F))",
    bitwidth=16,
    verify_z3=True,
)
assert mba.simplified and mba.z3_proven  # -> "23696 * x"
```

### Micro-Emulation, VM Devirtualization & Differential Testing

```python
# 1. Concrete Unicorn micro-emulation (unpacking / decrypted VM bytecode snapshots)
emu = fn.emulate(
    regs={"rcx": 10, "rdx": 20},
    stop_va=0x140001025,                 # optional: stop right after unpacker stub
    snapshot_ranges=[(0x140003000, 128)], # capture decrypted VM bytecode!
)

# 2. One-shot VM Devirtualization (Unicorn trace/snapshots + Z3 indirect handler recovery
#    + VMContextPromotionPass + Futamura VIP specialization)
with proj.experiment("devirt_vm") as exp:
    dev = fn.devirtualize(
        vm_context_va=0x140004000,         # optional fixed VM context / virtual reg file VA
        vm_context_size=256,
        snapshot_ranges=[(0x140003000, 128)],
        unpack_stop_va=0x140001025,
    )
    ok, err = dev.ir.verify()
    if ok:
        exp.commit(f"Devirtualized {dev.vstates_specialized} VM instructions")

# 3. Validate equivalence via relocated-PE emulation BEFORE writing a patched .exe!
#    (`PEPatcher` links & relocates `deobf_ir` into an in-memory PE so globals, switch tables,
#    helper calls, and IAT stubs work identically to a patched binary!)
emu_eq = fn.verify_by_emulation(
    candidate=dev.ir,
    inputs=[
        karyo.InputCase(args=[b"RtlAllocateHeap\x00"]),
        karyo.InputCase(args=[b"CreateFileW\x00"]),
        karyo.InputCase(regs={"rcx": 0x500000, "rdx": 16}, mem={0x500000: b"payload_bytes___"}),
    ],
)
assert emu_eq.passed, emu_eq.to_dict()

# 4. Patch PE binary on disk & optionally run random-vector differential testing!
proj.patch_binary("sample_devirt.exe", [fn])
diff_test = proj.differential_test(fn, "sample_devirt.exe", num_vectors=32)
assert diff_test.passed, diff_test.to_dict()
```

### Compiling & Patching Deobfuscated Functions Back into PE Executables

```python
# Emit standalone Windows COFF (.obj)
coff_bytes = fn.compile_coff("out/sub_140001000.obj")

# Or recompile, link into a new `.karyo` section, resolve COFF relocations
# (`__karyo_va_*` / `__karyo_iat_*`), emit `.reloc` base relocations, and detour-patch:
report = proj.patch_binary("sample_deobf.exe", functions=[fn])
print(report.to_dict())

# For internal/obfuscated functions with non-standard register calling conventions:
with proj.experiment("custom_abi_fn") as exp:
    fn_custom.lift(raw_state_abi=True, opt_pipeline=passes.DEOBF_STANDARD_PIPELINE)
    exp.commit("Lifted with raw GPR state ABI")
proj.patch_binary("sample_deobf.exe", functions=[fn_custom], use_raw_state_shim=True)
```

## 3. CLI Quick Reference

```bash
PYTHONPATH=build/python:python python3 -m karyo init sample.exe sample.karyo
PYTHONPATH=build/python:python python3 -m karyo triage sample.karyo --limit 10
PYTHONPATH=build/python:python python3 -m karyo cfg sample.karyo 0x140001000
PYTHONPATH=build/python:python python3 -m karyo lift sample.karyo 0x140001000 --passes mem2reg,stack_promote,sroa,cff_unflatten,mba_simplify,default\<O2\>
PYTHONPATH=build/python:python python3 -m karyo compile sample.karyo 0x140001000 out.obj
PYTHONPATH=build/python:python python3 -m karyo patch sample.karyo sample_clean.exe 0x140001000
PYTHONPATH=build/python:python python3 -m karyo verify-equiv sample.karyo 0x140001000 HEAD~1 HEAD
PYTHONPATH=build/python:python python3 -m karyo resolve-cfg sample.karyo 0x140001000
PYTHONPATH=build/python:python python3 -m karyo devirt sample.karyo 0x140001000 --out-exe sample_devirt.exe
PYTHONPATH=build/python:python python3 -m karyo verify-emu sample.karyo 0x140001000 --arg-str RtlAllocateHeap --arg-str CreateFileW
PYTHONPATH=build/python:python python3 -m karyo cobra-simplify --expr "((x|23696)*(x&23696)) + (((x&23696)^23696)*(x&41839))" --bitwidth 16
PYTHONPATH=build/python:python python3 -m karyo cobra-simplify --workspace sample.karyo --va 0x140008EA0
PYTHONPATH=build/python:python python3 -m karyo diff-test sample.karyo 0x140001000 sample_devirt.exe
```

## 4. Built-in LLVM & Karyo Passes (`karyo.passes`)
- `passes.OverlayFold` (`"overlay_fold"`): Folds `addrspace(1)` target-memory loads from constant `OverlayMap` addresses into `ConstantInt`s.
- `passes.StackPromote` (`"stack_promote"`): Promotes constant-offset `RSP`/`ESP` (`karyo_stack`) accesses from `addrspace(1)` to `addrspace(0)` GEPs so `SROA` + `mem2reg` lift stack spills and `push`/`pop` junk into SSA registers.
- `passes.PartialRegCleanup` (`"partial_reg_cleanup"`): Simplifies redundant `AL`/`AX`/`EAX` partial-register bitmasks.
- `passes.CFFUnflatten` (`"cff_unflatten"`): Unflattens OLLVM/Polaris-style control-flow-flattening dispatchers (both `switch` and cascading `icmp` chains, handling unconditional and `select`/`cmov` conditional state transitions) while preserving SSA dominance.
- `passes.MBASimplify` (`"mba_simplify"`): Collapses linear Mixed Boolean-Arithmetic identities (e.g. `(x^y) + 2*(x&y) -> x+y`, `(x|y) - (x&y) -> x^y`) that stock LLVM `-O2` misses.
- `passes.CoBRAMBA` (`"cobra_mba"`): Runs Trail of Bits' 36-pass **CoBRA** MBA engine across lifted LLVM IR (handling linear, semilinear/constant-masked, polynomial, mixed-product, and narrowed `trunc` MBAs) with per-expression Z3 `QF_BV` / full-width equivalence verification (included automatically in `DEOBF_Z3_PIPELINE` and `DEOBF_VM_PIPELINE`, or callable via `ir.cobra_simplify()`).
- `passes.Z3OpaquePred` (`"z3_opaque_pred"`): Queries Z3 under exact path reachability constraints to fold provably constant (`AlwaysTrue` / `AlwaysFalse`) branches into unconditional jumps.
- `passes.Z3IndirectBr` (`"z3_indirect_br"`): Enumerates feasible `@karyo.jump_indirect` targets via Z3 + `OverlayMap` and rewrites resolved jumps into LLVM `SwitchInst`s.
- `passes.VMDevirt` (`"vm_devirt"`): Futamura-projection bytecode VM loop specializer over `Constant` `OverlayMap` VIP states (pair with `ir.promote_vm_context(...)` or `fn.devirtualize(...)`).
- Standard LLVM 19 passes: `Mem2Reg`, `SROA`, `InstCombine`, `GVN`, `SCCP`, `SimplifyCFG`, `ADCE`, `DCE`, `O1`, `O2`, `O3`.
- Preset pipelines: `passes.CLEAN_LIFT_PIPELINE`, `passes.DEOBF_STANDARD_PIPELINE`, `passes.DEOBF_CFF_PIPELINE`, `passes.DEOBF_Z3_PIPELINE`, `passes.DEOBF_VM_PIPELINE`.
