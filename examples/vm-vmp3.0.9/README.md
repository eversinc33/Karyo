# VMProtect 3.0.9 (32-bit x86) Devirtualization Example

This directory contains the end-to-end devirtualizer for `devirtualizeme32_vmp_3.0.9_v1.exe` using Karyo's Python API and concolic explorer.

## Binary Layout & Analysis
- **VMENTER Location**: `0x40c890` jumps to `0x4869bb` (`.vmp0`).
- **Handler Island**: Inline `.text` handler region `[0x40c890, 0x40c90a)`.
- **VM State Registers**: `ESI` (Virtual Program Counter / VIP), `EDI`, `EBX`, `EBP`.
- **External Calls / CRT**: `sub_401000` (`swprintf_s` wrapper) and IAT functions (`GetTickCount`, `MessageBoxW`) are kept external via `native_call_ranges` and `custom_symbols` to prevent inlining CRT internals.
- **Mathematical Equivalence Note**:
  - VM obfuscation computes `2^46 / 2641271083 = 26642`.
  - Final check verifies `2^31 - 26642 = 2147457006`.

## Usage
```bash
python3 devirtualize.py --out-ir devirt.ll --out patched.exe
```
