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

### Compiling Cleaned Function to Windows COFF (`.obj`)

```python
coff_bytes = fn.compile_coff("out/sub_140001000.obj")
```

## 3. CLI Quick Reference

```bash
PYTHONPATH=build/python:python python3 -m karyo init sample.exe sample.karyo
PYTHONPATH=build/python:python python3 -m karyo triage sample.karyo --limit 10
PYTHONPATH=build/python:python python3 -m karyo cfg sample.karyo 0x140001000
PYTHONPATH=build/python:python python3 -m karyo lift sample.karyo 0x140001000 --passes mem2reg,instcombine,overlay_fold,dce
PYTHONPATH=build/python:python python3 -m karyo compile sample.karyo 0x140001000 out.obj
```

## 4. Built-in LLVM & Karyo Passes (`karyo.passes`)
- `passes.OverlayFold` (`"overlay_fold"`): Folds `addrspace(1)` target-memory loads from constant `OverlayMap` addresses into `ConstantInt`s.
- `passes.MBASimplify` (`"mba_simplify"`): Collapses linear Mixed Boolean-Arithmetic identities (e.g. `(x^y) + 2*(x&y) -> x+y`, `(x|y) - (x&y) -> x^y`) that stock LLVM `-O2` misses.
- Standard LLVM 19 passes: `Mem2Reg`, `SROA`, `InstCombine`, `GVN`, `SCCP`, `SimplifyCFG`, `ADCE`, `DCE`, `O1`, `O2`, `O3`.
- Preset pipelines: `passes.CLEAN_LIFT_PIPELINE`, `passes.DEOBF_STANDARD_PIPELINE`.
