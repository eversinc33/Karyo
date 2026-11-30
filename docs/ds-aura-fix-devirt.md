# ds-aura-fix-devirt: reviewer notes

Branch: `ds-aura-fix-devirt`
Base: `main`
Status: core fixes and example changes are in place. Full parity is not yet reached.

## Scope

The branch fixes generic Karyo behavior and updates the AuraStealer example. No AuraStealer
addresses, offsets, or context values are hardcoded in the Karyo API. Context values, protected
ranges, and node-key expressions are configuration or example inputs.

## Core changes

### `src/concolic_explorer.cpp`

- External calls clobber memory reachable through pointer arguments
  (`clobber_pointer_memory`). Clobbering uses a bounded window in the containing arena or writable
  section and never marks the `[rsp]` return-address slot.
- Stack out-parameter sync rejects `rsp == 0` and pointers outside
  `[stack_base, stack_top)`.
- `__karyo_ext_stack_read/write` helpers are emitted as volatile loads/stores. The local frame is
  reached through integer-derived pointers, so LLVM alias analysis cannot see external writes.
- A symbolic `RET` is treated as a function-pointer VMEXIT: emit an indirect call and continue at
  the stacked return address. This restored the initterm tail and part of chromium.
- `NodeKey::call_ctx` is renamed `state_hash` and documented as the GT-devirt-style `callCtxOf`
  hash: dispatcher stack window, return address, and configured key expressions.
- `NodeKeySpec::full_state_hash` optionally mixes the full concrete register file and memory
  overlay into `state_hash`. It preserves paths for straight-line code but is expensive and
  explodes loop state; it is not the default.
- Floating-point p-code ops lower to native LLVM FP operations: `INT2FLOAT`, `FLOAT2FLOAT`,
  `TRUNC/CEIL/FLOOR/ROUND`, `NEG/ABS/SQRT`, `ADD/SUB/MULT/DIV`, and float compares.
  This SLEIGH version has no `FLOAT2INT` opcode; that case is not implemented.
  Float compares currently write a boolean condition, not the full x86 flag word.
- Indirect calls use normal LLVM indirect calls with register and stack arguments. The Win64 ABI
  lowering handles argument placement. The fixed four-register `karyo.call_indirect` stub is no
  longer emitted by this path, but the patcher stub remains for compatibility.

### `src/pe_patcher.cpp`

- When a wipe range is supplied, code, stubs, and the merged `.pdata` table are placed at the
  start of that range inside `.text`; no `.karyo` section is added. The dedicated-section path
  remains for callers that pass no wipe range.
- COFF `.pdata`/`.xdata` sections are retained, relocated, merged into one sorted runtime
  function table, and the exception directory is repointed at it.
- The `.text`/`.karyo` raw and virtual sizes are grown when the buffer exceeds the existing size.
- `mov r64, imm64` image addresses in the code buffer get DIR64 base relocations, but new
  `.reloc` entries are emitted only when `DYNAMIC_BASE` is set. AuraStealer has ASLR off, so the
  input's single `.reloc` is preserved.
- Unsupported `karyo.pcode.*` intrinsics resolve to the generic SM opcode stub.
- `trunc`/`truncf` libcalls resolve to SSE `roundsd`/`roundss` truncation stubs on x64. x86 uses
  the zero stub; x86 math lowering is not implemented.

### `python/karyo/project.py`

- Added `Project.suggest_wipe_ranges()`. It scans protected `.pdata` stubs for a direct jump into
  the earlier executable region and returns the range to wipe. `patch_binary()` uses this range
  when `wipe_ranges` is omitted. The heuristic is generic; callers can still pass an explicit
  range.

## Example changes

`examples/vm-aurastealer/devirtualize.py`

- Walks full stub prologues (256 instructions), not only the first 24.
- Models the whole VM context pool and seeds RBP.
- `max_nodes` raised to 200000; chromium needs more than 60000 nodes.
- Runs both `max_node_revisits=16` and `0`, then selects a result. The selection first prefers
  more distinct external targets, then the smaller graph when both reach the same set, then the
  larger graph when there are no external calls so loop convergence is kept.
- Correctly counts IR labels even when LLVM appends `; preds = ...` comments.
- Uses `Project.patch_binary()` without an explicit wipe range.

### Dual-run reviewer note

The dual-run and its selection rule are a workaround for the node re-emission path-loss bug.
They are example-only heuristics, not Karyo core. TO DISCUSS: keep them in the example, or move
them behind a Karyo option? The clean fix is immutable, versioned node emission with loop-header
merging.

## Reproduction

```bash
cd /home/evsc/Documents/repos/Karyo
cmake --build build -j$(nproc)

PYTHONPATH=build/python:python python3 examples/vm-aurastealer/devirtualize.py \
  --binary examples/vm-aurastealer/3575caf8bd87912689ebb1d13770990248f93c5d882db8c849bee02cb7c0abad \
  --out .tmp/run9_patched.exe \
  --workspace .tmp/run9.karyo \
  --dump-ir .tmp/run9_ir \
  --verify-djb2 0x140937baa
```

The last verified artifact is `.tmp/run9_auto.exe`. It was produced by patching the run9
workspace after the `trunc` stub change. The example now uses the same auto-wipe path.

## Verification

- C++ tests: 20/20 pass.
- Python tests: 15/15 pass.
- djb2 equivalence: 3/3 inputs pass, 126,654 vs 276 instructions.
- Patched PE sections: `.text`, `.rdata`, `.data`, `.pdata`, `.reloc`. No `.karyo`.
- One `.reloc` section, because ASLR is off.
- 110 sorted `.pdata` entries, no invalid ranges. Exception directory is inside `.text`.

## Parity against GT

Private harness: `.tmp/parity/parity_harness.py` (not committed).

- Total code: 178,348 bytes vs GT 226,698. Ratio 78.7%.
- Functions under 50% of GT: 18 / 119.
- Missing GT native call targets: 122.
- Chromium `0x140909D48`: 9,839 vs GT 10,410 (94.5%); all four GT helper calls reached.
- Initterm `0x14094015C`: 474 vs GT 407; 6 `GetProcAddress` and 2 indirect calls
  (GT: 5 and 2). One duplicate dynamic path remains.
- Resolver `0x140940A48`: 22,822 vs GT 29,137 (78%).
- Worst sizes:
  - `0x140933584`: 70 bytes vs 13,437 (17 missing targets).
  - `0x140930F5C`: 1,154 vs 6,315.
  - `0x1409235DF`: 2,826 vs 12,171.

## Caveats

- Full parity is not reached. The dominant blocker is still node re-emission: a revisited node
  drops its old fork blocks, and the new merged emission can take a narrower branch. The
  dual-run is a tested workaround, not a fix.
- `full_state_hash` preserves paths for non-loop functions but explodes loops and resolver
  states. With a 200k node cap, resolver still optimizes to a small wrong stub.
- Float p-code is not complete: no `FLOAT2INT` in this SLEIGH build, float compare flags are
  approximate, and x87/exotic ops still fall back to the zero `karyo.pcode.*` stub.
- `trunc`/`truncf` x86 fallback returns zero. Only x64 gets the SSE stub.
- The auto-wipe heuristic depends on `.pdata` stubs with direct jumps into an earlier executable
  region. It can miss other protection layouts; an explicit range remains available.
- With ASLR enabled, LIEF adds a second `.reloc` section next to the original. The AuraStealer
  sample is not affected because ASLR is off. Reusing the original `.reloc` is still open.
- The parity harness and run artifacts live under `.tmp/` and are not committed.

## Reviewer questions

1. Keep the dual-run in the example, or move it into Karyo behind an explicit option?
2. Accept the zero stub for unsupported p-code, or fail verification instead?
3. Is `Project.suggest_wipe_ranges()` the desired default, or should callers always pass an
   explicit range?
4. Should `full_state_hash` stay opt-in, or be removed until the loop-aware re-emission fix lands?
5. Do we need x86 math stubs, or is x64-only acceptable for this phase?
