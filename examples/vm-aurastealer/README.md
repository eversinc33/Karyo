# AuraStealer (x64-vm) Devirtualizer

Complete, clean, CLI-driven end-to-end full-binary devirtualizer for **AuraStealer 1.8.0 (`x64-vm`)**, built using **Karyo** (`import karyo`).

## Overview

This tool automates the complete devirtualization of all VM-protected functions in AuraStealer samples without ever executing native Windows binaries on the host. It leverages:
1. **Zero-Boilerplate `.pdata` Inspection**: Automatically discovers all 113+ VM-protected function stubs by parsing PE exception directories and checking entry jump targets.
2. **Wildcard Pattern Scanning**: Locates `lock cmpxchg` VM dispatchers and CRT helpers (`__chkstk`, `memset`, `memcpy`).
3. **Fast-Path Watchpoint Bootstrap**: Determines dynamic VM layout (`ctx0`, `ctx1`, `lock_off`, `vip_off`, `tbl_off`, `rkey_off`, and handler table pointers) in under 20ms using Unicorn micro-emulation and memory watchpoints.
4. **Batch Concolic Exploration (`proj.explore_concolic_batch`)**: Translates SLEIGH P-Code into verified LLVM IR across all protected functions in parallel.
5. **Binary Patching & Verification**: Wipes original VM stubs and emits a fully devirtualized PE binary.

## CLI Usage

```bash
python3 devirtualize.py \
    --binary /path/to/sample/357 \
    --out /path/to/output_patched.exe \
    --workspace /path/to/sample.karyo \
    --dump-ir /path/to/ir_output_dir \
    --verify-djb2 0x140937baa
```
