# Tencent VM (`.tvm0`) x64 Devirtualizer

Generic, CLI-driven devirtualizer for **Tencent VM (`.tvm*`)** protected x64 Windows binaries and kernel drivers, built using **Karyo** (`import karyo`).

## Overview

- **Stack-Anchored VM Context**: Tracks TVM's `rbp`-relative Virtual Instruction Pointer at `[rbp+0x60]` via `StateExpr.reg_mem("rbp", 0x60, 8)`.
- **Native Branchless `SETcc` Forking**: Uses Karyo's `ConcolicConfig(fork_policy=ForkPolicy(fork_on_setcc=True))` to fork natively on TVM's branchless `setcc` condition handlers without patching `.tvm*` code (preserving self-reading RIP-relative MBA constants).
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

# Second pass: resolve dynamic API wrappers (`MmGetSystemRoutineAddress` globals) into real IAT imports
python3 resolve_apis.py \
    --binary /path/to/driver_all_patched.sys \
    --out /path/to/driver_all_apis.sys
```

To target a specific virtualized function VA, pass `--func 0x140008ff4`.
