# Karyo Improvement Roadmap

Non-bugfix architectural, performance, capability, verification, and ergonomics improvements for Karyo.

---

## 1. Architecture & Maintainability

- **Unify x86 P-Code $\rightarrow$ LLVM lowering:** [llvm_lifter.cpp](../src/llvm_lifter.cpp) and [concolic_explorer.cpp](../src/concolic_explorer.cpp) currently duplicate register layouts, flag handling, and P-Code op lowering, causing semantic drift (e.g., shifts, `CPUI_CALLOTHER`, `YMM`, `REP*`). Extracting a shared `x86_reg_layout` + `pcode_lowering` layer enforces the single-source-of-truth invariant in [SPEC.md](spec/SPEC.md).
- **Break up monolithic god files:** Split [concolic_explorer.cpp](../src/concolic_explorer.cpp) (5.7k LOC), [llvm_lifter.cpp](../src/llvm_lifter.cpp) (3.4k LOC), and [project.py](../python/karyo/project.py) (1.3k LOC) into focused modules (e.g., `passes/`, `concolic/sym_mem.cpp`, `concolic/call_boundary.cpp`, `concolic/post_opt.cpp`, `karyo/ir.py`, `karyo/function.py`, `karyo/experiment.py`).
- **Migrate [python_module.cpp](../src/python_module.cpp) (2.7k LOC raw CPython C-API) to `nanobind`:** Cuts ~1,500 lines of error-prone refcount/`PyArg_ParseTuple` boilerplate, provides automatic keyword arguments and exception translation, and can auto-generate `.pyi` type stubs alongside [py.typed](../python/karyo/py.typed).
- **Make Karyo passes real LLVM `PassInfoMixin` passes:** Registering `OverlayConstantFold`, `StackPromotion`, `PathSpecialize`, `CoBRAMBA`, etc. on LLVM's New PassManager lets them share cached `DominatorTree`/`LoopInfo`/`ScalarEvolution` analyses and compose cleanly with standard `function(...)` pipelines.
- **Unify the dual CLIs:** [cli_main.cpp](../src/cli_main.cpp) and [cli.py](../python/karyo/cli.py) currently emit incompatible JSON schemas. Consolidating onto one canonical CLI (or a shared schema contract) prevents drift for agent consumers.

---

## 2. Performance & Scalability on Real Binaries

- **Interval-indexed `OverlayMap`:** Replace the linear reverse scan in [overlay.cpp](../src/overlay.cpp) (currently $O(N_{\text{imports}})$ per byte read because each IAT entry is pushed as a separate region in [pe_image.cpp](../src/pe_image.cpp#L195)) with coalesced IAT regions or a sorted interval index.
- **Zero-copy shared block cache in `explore_batch`:** Store `std::shared_ptr<const CachedBlock>` instead of deep-copying the entire block cache per worker thread.
- **Algorithmic hot spots:**
  - Switch `cleanup_partial_regs`, `simplify_mba`, and `cleanup_split_phis` from full-module rescans per rewrite to worklists.
  - Reuse `PassBuilder` and analysis managers across `specialize_paths` iterations instead of reconstructing them up to 64× per function.
  - Use incremental monotone joins in `ConcolicExplorer::enqueue_target` ($O(|S|)$ instead of $O(\text{in\_degree}^2 \cdot |S|)$) and deduplicate identical ASTs in `Z3Translator::merge_incoming` to prevent $O(2^D)$ blowups.

---

## 3. Capabilities & Deobfuscation Power

- **Full SIMD/AVX (`YMM`/`ZMM`) & x87 FPU support:** Needed for modern packers, anti-cheats, and crypto routines (both lifters currently stop at 16-byte `XMM` and drop 80-bit x87 ops).
- **Lightweight interprocedural summaries (Mod/Ref & stack effects):** Summarizing internal helper functions (registers clobbered, pointer arguments written, stdcall stack delta, noreturn) improves precision in `ConcolicExplorer` and `Z3Engine` without manual per-call `CallBoundarySpec` hooks.
- **First-class `.pdata`/SEH & COFF symbolic relocations in `PEPatcher`:** Emit real COFF relocations from the lifter instead of relying on heuristic byte scanning in [pe_patcher.cpp](../src/pe_patcher.cpp#L1102-L1165), and generate valid `.pdata`/unwind info for patched functions and ABI shims so Windows x64 exception handling survives patching.
- **Win32 API signature database:** Ship a compact built-in table of common Win32 API arities, `__stdcall` pop bytes, `noreturn` flags, and pointer-out parameters (used by both `MicroEmulator` IAT stubs and `ConcolicExplorer`).

---

## 4. Lifter Verification

- **Differential lifter oracle (Unicorn vs. lifted+compiled COFF):** Property-based test generator that produces random x86/x64 instruction sequences (`SHL r, cl`, `CMOVcc`, `REP*`, `IDIV`, `AVX`, unaligned accesses), lifts and compiles them to COFF, and compares final registers, flags, and memory against Unicorn to continuously guard against lifter soundness regressions.

---

## 5. Packaging & Agent Ergonomics

- **Relocatable wheels (`scikit-build-core`):** [CMakeLists.txt](../CMakeLists.txt#L76) currently bakes `${CMAKE_CURRENT_SOURCE_DIR}/third_party/sleigh/specs` into `KARYO_SLEIGH_SPEC_DIR`. Bundling the `.sla` specs as package data with runtime discovery enables standalone `pip install` outside the source tree.
- **Structured diagnostics for agents:** Return structured machine-readable diagnostics (cap hits, skipped/unmodeled ops, unresolved indirect sites with exact VAs and causes, Z3 timeout reasons) consistently across all passes instead of `stderr` logs or silent fallbacks, so automated agents can reliably choose the next recovery step.
