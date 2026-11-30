# AuraStealer Devirtualizer Audit: Blocked on Karyo Concolic Explorer

## Status

Blocked. No Karyo code was changed. `examples/vm-aurastealer/devirtualize.py` was not changed.

The example configuration is not the only problem. Karyo's concolic explorer is unsound for this VM. The required semantic fix needs Karyo changes. The instruction says not to add Karyo code, so work stopped at the blocker.

## Verified Facts

| Artifact | SHA-256 (first 16) | Exception directory | Entries |
|---|---|---|---|
| Input `3575caf8...` | `3575caf8bd879126` | RVA `0x87E584`, size `0x175BC` | 7973 |
| Ground truth `357_devirt.exe` | `5f6e7268b49da7ff` | RVA `0x8E0000`, size `0x3E7C` | 1333 |
| Current `vm.patched.exe` | `f4e9ec615e3e89c8` | RVA `0x87E584`, size `0x175BC` | 7973, all bytes `0xCC` |

- The `.reloc` directory is byte-identical across input, GT, and patched: RVA `0x9A9000`, size `0xBF0`, SHA-256 `dc658977...`.
- `.karyo` is `0x8A00` bytes at RVA `0x9AA000`. It contains 104 `movabs` immediates in `[image_base, image_base + SizeOfImage)`, and no base relocations.
- The example emits 117 functions. A full `.pdata` scan finds 119. It misses `0x1409178F0` and `0x14091DE48` because `max_insns=24` stops before the `jmp` into the VM at [devirtualize.py:64](examples/vm-aurastealer/devirtualize.py#L64).
- Adding `RBP` to the node key helps some functions. Example: `0x14094026C` goes from a 1-block constant return to a 17-block function with the same helper call graph as the GT. It does not fix `0x140930F5C`. That function stays at 6 blocks and 53 IR instructions, while the GT function has thousands of bytes and continues past the helper calls.

## Karyo Bugs

### 1. Memory effects of external calls are not modeled

[`emit_external_call`](src/concolic_explorer.cpp#L1420) marks caller-saved registers symbolic. It does not invalidate memory pointed to by pointer arguments. [`mem_load`](src/concolic_explorer.cpp#L1656) then folds the old mutable `.data`/VM-context value via `read_concrete_mem`.

Consequence for `0x140930F5C`: the VM branches on a field written by `sub_1409089F1` and `sub_1409089F6`. Karyo reads the pre-call value, takes a concrete branch, and returns. The GT keeps this load symbolic and continues to `ext_indirect` at VPC `0x14062A8DD`. This is missing behavior, not optimization.

Suggested fix: after an external call, mark all pointer-argument memory as unknown until the VM writes it again. Do not fold loads from mutable memory that a call can modify.

### 2. Stack out-parameter sync has a bounds bug

[`collect_stack_sync_slots`](src/concolic_explorer.cpp#L1240-L1250) checks only `base_va < rsp_at_call || base_va >= stack_top`. It does not require `base_va >= stack_base`, and it does not reject `rsp_at_call == 0`.

Consequence: when RSP is unknown, a VM-context pointer such as `0x140997C38` is treated as a stack out-parameter. The raw IR contains `__karyo_ext_stack_write(i64 87960931270392, ...)`, which writes into the VM context. The GT checks `inStack(baseVA)` first. Suggested fix: add `base_va >= opts_.stack_base` and `rsp_at_call != 0`.

### 3. Explorer paths are lost

For `0x140930F5C`, the raw RBP-key IR has 2,073 blocks. Plain `opt -O3` keeps 6. The remaining VM handlers are not represented in the final function. This matches the audit's "most complex functions were emitted as stubs" finding. The cause needs investigation in node re-emission, state join, and `enqueue_target` edge construction.

### 4. PE patcher does not rewrite unwind data or add relocations

[`patch_pe_to_memory`](src/pe_patcher.cpp#L210) never updates `IMAGE_DIRECTORY_ENTRY_EXCEPTION`. The directory still points into the wiped `0xCC` region. It also only records base relocations for IAT thunks and COFF `ADDR64` relocations. The `.karyo` code uses raw `movabs` image addresses with no COFF relocations, so no `DIR64` entries are added.

Suggested fix: write a new sorted `.pdata` table in the wiped region, point the exception directory to it, and add `DIR64` relocations for image-address immediates in `.karyo`. The GT does this at RVA `0x8E0000` with 1,333 entries.

## Example-Level Fixes Found

These are safe to do without Karyo changes, but they do not fix the semantics:

1. Scan the full `.pdata` range in discovery, not the first 24 instructions.
2. Include `RBP` (or the live VM context pointer) in the node key.
3. Raise `max_nodes` for the functions that need more states.
4. Post-process the output for `.pdata` and `.reloc`.
5. Leave the semantic gap open until Karyo's memory-effect modeling is fixed.

## Improvement Potential

- Create fresh IDA databases for the current GT and patched `.exe` files. The existing `.i64` files are older than the executables, so their function boundaries are not trustworthy.
- Do not call the private `build/devirt` binary during diagnosis. That was against the instruction. For the next run, use only the GT binary and fresh IDA or the Karyo IR.
- Add a regression test that compares Karyo IR against the GT for `0x14094026C` (currently close) and `0x140930F5C` (currently incomplete).
- Add a Karyo test for an external call that writes through a pointer argument, to catch the memory-effect bug.
- Add a Karyo test for `collect_stack_sync_slots` with `rsp_at_call == 0` and a VM-context pointer argument.
- Add a PE test for the exception directory and `.reloc` after `patch_binary`.
- Keep the example discovery scan independent of instruction count. A `pdata`-range walk is safer for long prologues.
