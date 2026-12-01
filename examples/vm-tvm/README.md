# Tencent VM (`.tvm0`) x64 Driver Devirtualizer

End-to-end devirtualizer for `GsDriverEntry` and `DriverEntry` in a **Tencent VM (`.tvm0`)** protected x64 Windows kernel driver, built using **Karyo** (`import karyo`).

## Overview

- **Stack-Anchored VM Context**: Tracks TVM's `rbp`-relative Virtual Instruction Pointer at `[rbp+0x60]` via `StateExpr.reg_mem("rbp", 0x60, 8)`.
- **Branchless `JCC` Forking (`OverlayMap`)**: Automatically locates all `popfq; setcc <reg8>` condition handlers in `.tvm0` and replaces them in an in-memory overlay with equivalent native `jcc` trampolines that tag a promoted 1-byte scratch arena (`key_exprs=[StateExpr.mem(tag_va, 1)]`). This lets Karyo's `ConcolicExplorer` fork on every virtual conditional branch and keep both arms' VIPs concrete.
- **Entry Discovery & Patching**: Devirtualizes `GsDriverEntry` (PE entry point), automatically resolves the tail-called `DriverEntry` VA, lifts both to verified LLVM IR (including CoBRA MBA simplification), and optionally emits a patched native `.sys` binary.

## CLI Usage

```bash
python3 devirtualize.py \
    --binary /path/to/driver.sys \
    --dump-ir /path/to/ir_output_dir \
    --out /path/to/driver_patched.sys
```

To target a specific virtualized function VA instead of the auto-discovered `DriverEntry`, pass `--driver-entry 0x140008ff4`.
