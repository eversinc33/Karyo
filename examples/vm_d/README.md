# VM D (32-bit x86) Devirtualization Example

This directory contains an end-to-end 32-bit x86 devirtualization script using Karyo's Python API and concolic explorer.

## Binary Layout & Analysis
- **VM Entry Location**: `0x40c890` jumps into the VM executable section.
- **Handler Island**: Inline `.text` handler region `[0x40c890, 0x40c90a)`.
- **VM State Registers**: `ESI` (Virtual Program Counter / VIP), `EDI`, `EBX`, `EBP`.
- **External Calls / CRT**: `sub_401000` (`swprintf_s` wrapper) and IAT functions (`GetTickCount`, `MessageBoxW`) are kept external via `external_ranges` and `callee_effects` to prevent inlining CRT internals.
- **Mathematical Equivalence Note**:
  - VM obfuscation computes `2^46 / 2641271083 = 26642`.
  - Final check verifies `2^31 - 26642 = 2147457006`.

## Usage
```bash
python3 devirtualize.py --binary /path/to/sample.exe --out-ir devirt.ll --out patched.exe
```
