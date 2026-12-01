# Worklog 011 — Native `fork_on_setcc` in `ConcolicExplorer` & Tencent VM (`.tvm0`) Devirtualization

**Date:** 2026-12-01  
**Goal:** Enable clean, zero-patch devirtualization of branchless-`JCC` VMs (such as Tencent VM `.tvm0` x64 drivers) directly inside `ConcolicExplorer`, and ship a generic CLI example (`examples/vm-tvm/devirtualize.py`).

## What Was Built
1. **Native Branchless `SETcc` Forking (`ConcolicOptions::fork_on_setcc`):**
   - Added `bool fork_on_setcc = false` to `ConcolicOptions` (`include/karyo/concolic_explorer.hpp`), bound in `src/python_module.cpp` and `python/karyo/types.py` (`ConcolicConfig`).
   - Added `uint8_t branch_tag = 0` to `ConcolicState` (mixed into `eval_state_hash` when non-zero, joined cleanly in `enqueue_target`).
   - Tagged x86 `SETcc` single-operand instructions in `CachedInsn::is_setcc`; when `fork_on_setcc` is enabled and a `SETcc` writes a symbolic byte to a register, `ConcolicExplorer` forks into `forkT` (`1`, `branch_tag=1`) and `forkF` (`0`, `branch_tag=2`) without mutating target code bytes (preserving self-reading RIP-relative MBA constant pools).
2. **Dispatcher `BRANCHIND` Guard:**
   - Updated `TargetKind::IndirectCall` in `src/concolic_explorer.cpp` so `!is_call` jumps inside `node_key.dispatcher_ranges` are not misclassified as function-pointer `IndirectCall`s when `[RSP]` happens to hold an in-image address.
3. **Generic Tencent VM (`.tvm0`) Example (`examples/vm-tvm/devirtualize.py`):**
   - Auto-discovers `.tvm*` and executable native sections, devirtualizes `GsDriverEntry` + `DriverEntry` by default or all `.tvm*`-protected `.pdata` functions with `--all`, verifies all lifted LLVM IR, and emits patched native PE/`.sys` binaries.
4. **Regression Test:**
   - Added `test_concolic_fork_on_setcc_resolves_branchless_vm_jcc` in `tests/python/test_patcher_and_abi_hardening.py`.

## Verification
- `cmake --build build -j8` — clean build, zero warnings.
- `ctest --test-dir build --output-on-failure` — **20/20 passed**.
- `PYTHONPATH=build/python:python pytest tests/python -v` — **41/41 passed**.
- Live Tencent VM (`.tvm0`) x64 kernel driver benchmark (`examples/vm-tvm/devirtualize.py --all --no-cobra`):
  - **71 / 71** `.tvm0`-protected functions devirtualized, `ir.verify()` passed, **71 / 71** clean exits in **29.82s** (`420.0ms/fn` avg), and all 71 functions patched into a native `.sys` binary.
  - `GsDriverEntry` (`0x14003b000`): 1 block, 3 insns (`90ms`).
  - `DriverEntry` (`0x140009758`): 5 blocks, 38 insns, 3 exits (`642ms` with CoBRA MBA).
