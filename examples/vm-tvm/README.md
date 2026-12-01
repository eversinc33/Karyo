# Tencent VM (`.tvm0`) x64 Devirtualizer

Generic, CLI-driven devirtualizer for **Tencent VM (`.tvm*`)** protected x64 Windows binaries and kernel drivers, built using **Karyo** (`import karyo`).

## Overview

- **Stack-Anchored VM Context**: Tracks TVM's `rbp`-relative Virtual Instruction Pointer at `[rbp+0x60]` via `StateExpr.reg_mem("rbp", 0x60, 8)`.
- **Branchless `JCC` Forking (`OverlayMap`)**: Automatically locates all `popfq; [REX] setcc <reg8>` condition handlers in `.tvm*` and replaces them in an in-memory overlay with equivalent native `jcc` trampolines that tag a promoted 1-byte scratch arena (`key_exprs=[StateExpr.mem(tag_va, 1)]`). This lets Karyo's `ConcolicExplorer` fork on every virtual conditional branch and keep both arms' VIPs concrete.
- **MBA Constant Shadow Relocation**: TVM reads its own `.tvm*` code bytes as RIP-relative MBA constant pools. Any RIP-relative read in `.tvm*` overlapping a patched `setcc` span is automatically redirected in the overlay to a shadow copy of the original unpatched bytes so handler arithmetic stays bit-exact.
- **Single-Function & Full-Binary (`--all`) Modes**: Defaults to devirtualizing `GsDriverEntry` + auto-discovered `DriverEntry`, or pass `--all` to batch-devirtualize every `.tvm*`-protected `.pdata` function in the binary and emit a patched native PE/driver.

## CLI Usage

```bash
# Devirtualize GsDriverEntry + DriverEntry
python3 devirtualize.py \
    --binary /path/to/driver.sys \
    --dump-ir /path/to/ir_output_dir \
    --out /path/to/driver_patched.sys

# Devirtualize ALL .tvm*-protected functions in batch
python3 devirtualize.py \
    --binary /path/to/driver.sys \
    --all --no-cobra \
    --dump-ir /path/to/ir_output_dir \
    --out /path/to/driver_all_patched.sys
```

To target a specific virtualized function VA, pass `--func 0x140008ff4`.
