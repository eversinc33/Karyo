"""OOP Python API for Karyo backed by the in-process C++20 engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from ._native_loader import _native
from .overlay import OverlayMap
from .types import (
    BreakpointHit,
    ConcolicConfig,
    ConcolicPlace,
    ConcolicRetSite,
    ConcolicResult,
    ConcolicUnresolvedSite,
    DifferentialTestResult,
    EmulationResult,
    ExperimentDiff,
    InputCase,
    JumpIndirectSiteInfo,
    MemWriteEvent,
    PatchedFunctionRecord,
    PatchReport,
    PDataEntry,
    TriageEntry,
    VectorDiffResult,
)


from .experiment import Experiment
from .function import Function
from .ir import LiftedIR


class Project:
    """Top-level OOP Karyo Project wrapping a Windows PE binary and SQLite workspace."""

    def __init__(self, handle: Any):
        self._handle = handle
        self._info = _native.project_info(handle)

    @property
    def arch(self) -> str:
        return self._info["arch"]

    @property
    def image_base(self) -> int:
        return self._info["image_base"]

    @property
    def entry_point(self) -> int:
        return self._info["entry_point"]

    @property
    def security_cookie_va(self) -> Optional[int]:
        return self._info.get("security_cookie_va")

    @property
    def path(self) -> str:
        return self._info["path"]

    @property
    def sha256(self) -> str:
        return self._info["sha256"]

    @property
    def workspace_dir(self) -> str:
        return self._info["workspace_dir"]

    @property
    def sections(self) -> List[Dict[str, Any]]:
        return _native.project_sections(self._handle)

    @property
    def imports(self) -> List[Dict[str, Any]]:
        return _native.project_imports(self._handle)

    @property
    def exports(self) -> List[Dict[str, Any]]:
        return _native.project_exports(self._handle)

    @property
    def pdata_entries(self) -> List[PDataEntry]:
        return [PDataEntry(**p) for p in _native.project_pdata_entries(self._handle)]

    @property
    def overlay(self) -> OverlayMap:
        return OverlayMap(_native.project_base_overlay(self._handle))

    @property
    def functions(self) -> List[Function]:
        return [Function(self, **f) for f in _native.project_functions(self._handle)]

    def func(self, va_or_name: Union[int, str]) -> Function:
        if isinstance(va_or_name, int):
            for f in self.functions:
                if f.va == va_or_name:
                    return f
            return Function(self, va_or_name, f"sub_{va_or_name:x}", 0, "user")
        for f in self.functions:
            if f.name == va_or_name:
                return f
        raise KeyError(f"Function not found: {va_or_name}")

    def func_containing(self, va: int) -> Optional[Function]:
        """Return the Function whose `.pdata` range or discovered `size_hint` contains `va`, or None."""
        target = int(va)
        for pd in self.pdata_entries:
            if pd.start_va <= target < pd.end_va:
                for f in self.functions:
                    if f.va == pd.start_va:
                        return f
                return Function(
                    self,
                    va=pd.start_va,
                    name=f"sub_{pd.start_va:x}",
                    size_hint=pd.end_va - pd.start_va,
                    source="pdata",
                )
        for f in self.functions:
            if f.size_hint > 0 and f.va <= target < f.va + f.size_hint:
                return f
        return None

    def add_function(self, va: int, name: Optional[str] = None, size_hint: int = 0) -> Function:
        """Register a function VA in the workspace so it appears in `functions` and `triage()`."""
        _native.project_add_function(self._handle, int(va), name or "", int(size_hint))
        return self.func(int(va))

    def triage(
        self,
        limit: int = 20,
        *,
        vas: Optional[Sequence[int]] = None,
        min_cc: int = 0,
        section: Optional[str] = None,
    ) -> List[TriageEntry]:
        """Rank functions by obfuscation score, optionally registering/filtering `vas`, `min_cc`, or `section`."""
        if vas is not None:
            existing = {f.va for f in self.functions}
            for v in vas:
                if int(v) not in existing:
                    self.add_function(int(v))
            entries = [TriageEntry(**r) for r in _native.project_triage(self._handle, max(len(self.functions), limit))]
            va_set = {int(v) for v in vas}
            entries = [e for e in entries if e.va in va_set]
        else:
            fetch = limit if (min_cc <= 0 and section is None) else max(limit, len(self.functions))
            entries = [TriageEntry(**r) for r in _native.project_triage(self._handle, fetch)]
        if min_cc > 0:
            entries = [e for e in entries if e.cyclomatic_complexity >= min_cc]
        if section is not None:
            sec = next((s for s in self.sections if s["name"] == section), None)
            if sec is None:
                return []
            lo, hi = sec["va"], sec["va"] + max(sec["virtual_size"], sec["raw_size"])
            entries = [e for e in entries if lo <= e.va < hi]
        return entries[:limit]

    @property
    def branch(self) -> str:
        return _native.ws_current_branch(self._handle)

    @property
    def head(self) -> str:
        return _native.ws_head_commit(self._handle)

    @property
    def branches(self) -> List[str]:
        return _native.ws_branches(self._handle)

    def history(self, limit: int = 50) -> List[Dict[str, Any]]:
        return _native.ws_history(self._handle, limit)

    def experiment(self, name: str) -> Experiment:
        return Experiment(self, name)

    def checkout(self, ref: str) -> None:
        _native.ws_checkout(self._handle, ref)

    def diff(self, fn: Union[int, Function], from_ref: str = "HEAD", to_ref: str = "") -> ExperimentDiff:
        va = fn.va if isinstance(fn, Function) else int(fn)
        return ExperimentDiff(**_native.ws_diff_function(self._handle, va, from_ref, to_ref))

    def _resolve_va(self, va_or_fn: Union[int, str, Function]) -> int:
        if isinstance(va_or_fn, int):
            return va_or_fn
        if isinstance(va_or_fn, Function):
            return va_or_fn.va
        return self.func(va_or_fn).va

    def disasm(
        self,
        va_or_fn: Union[int, str, Function],
        max_insns: int = 64,
        overlay: Optional[OverlayMap] = None,
    ) -> List[Dict[str, Any]]:
        va = self._resolve_va(va_or_fn)
        ov_handle = overlay._handle if overlay is not None else None
        return _native.project_disasm(self._handle, va, max_insns, ov_handle)

    def disasm_range(
        self,
        start_va: int,
        end_va: int,
        overlay: Optional[OverlayMap] = None,
    ) -> List[Dict[str, Any]]:
        """Linearly disassemble all instructions in `[start_va, end_va)`."""
        insns: List[Dict[str, Any]] = []
        va = int(start_va)
        end = int(end_va)
        while va < end:
            chunk = self.disasm(va, max_insns=64, overlay=overlay)
            if not chunk:
                break
            progressed = False
            for ins in chunk:
                if ins["va"] >= end:
                    break
                insns.append(ins)
                progressed = True
            if not progressed:
                break
            va = insns[-1]["va"] + insns[-1]["length"]
        return insns

    def show_disassembly(
        self,
        va_or_fn: Union[int, str, Function],
        *,
        max_insns: int = 64,
        mode: str = "linear",
        show_bytes: bool = True,
        overlay: Optional[OverlayMap] = None,
    ) -> str:
        va = self._resolve_va(va_or_fn)
        cfg_mode = 1 if mode == "cfg" else 0
        ov_handle = overlay._handle if overlay is not None else None
        return _native.project_show_disassembly(self._handle, va, max_insns, cfg_mode, 1 if show_bytes else 0, ov_handle)

    def find_bytes(
        self,
        pattern: bytes,
        *,
        section: Optional[str] = None,
        va_range: Optional[tuple[int, int]] = None,
        max_hits: int = 4096,
        overlay: Optional[OverlayMap] = None,
    ) -> List[int]:
        start_va = None
        end_va = None
        if section is not None:
            for s in self.sections:
                if s["name"] == section:
                    start_va = s["va"]
                    end_va = start_va + max(s["virtual_size"], s["raw_size"])
                    break
        if va_range is not None:
            start_va, end_va = va_range
        ov = overlay if overlay is not None else self.overlay
        return ov.find_bytes(pattern, start_va=start_va, end_va=end_va, max_hits=max_hits)

    def find_pattern(
        self,
        pattern: str,
        *,
        section: Optional[str] = None,
        va_range: Optional[tuple[int, int]] = None,
        max_hits: int = 4096,
        overlay: Optional[OverlayMap] = None,
    ) -> List[int]:
        start_va = None
        end_va = None
        if section is not None:
            for s in self.sections:
                if s["name"] == section:
                    start_va = s["va"]
                    end_va = start_va + max(s["virtual_size"], s["raw_size"])
                    break
        if va_range is not None:
            start_va, end_va = va_range
        ov = overlay if overlay is not None else self.overlay
        return ov.find_pattern(pattern, start_va=start_va, end_va=end_va, max_hits=max_hits)

    def emulate(
        self,
        va_or_fn: Union[int, str, Function],
        regs: Optional[Dict[str, int]] = None,
        stop_va: Optional[int] = None,
        max_insns: int = 100000,
        snapshot_ranges: Optional[List[tuple[int, int]]] = None,
        overlay: Optional[OverlayMap] = None,
        record_trace: bool = True,
        stack_args: Optional[Sequence[int]] = None,
        stub_iat: bool = False,
        map_teb_peb: bool = True,
        stack_base_override: Optional[int] = None,
        watch_write_ranges: Optional[Sequence[tuple[int, int]]] = None,
        max_write_events: int = 4096,
        stop_after_indirect_jumps: int = 0,
        break_on_pcs: Optional[Sequence[int]] = None,
        watch_pcs: Optional[Sequence[int]] = None,
        max_bp_hits: int = 256,
        capture_write_regs: bool = False,
        input_case: Optional[InputCase] = None,
    ) -> EmulationResult:
        va = self._resolve_va(va_or_fn)
        eff_overlay = overlay
        eff_regs: Optional[Dict[str, int]] = dict(regs) if regs is not None else None
        eff_stack_args: Optional[List[int]] = list(stack_args) if stack_args is not None else None
        eff_snaps: Optional[List[tuple[int, int]]] = (
            list(snapshot_ranges) if snapshot_ranges is not None else None
        )
        if input_case is not None:
            ic = input_case.to_native_dict()
            eff_overlay = (overlay if overlay is not None else self.overlay).clone()
            staged_regs: Dict[str, int] = {}
            staged_stack: List[int] = []
            win64_arg_regs = ("rcx", "rdx", "r8", "r9")
            next_scratch = 0x60000000
            for ai, aval in enumerate(ic["args"]):
                if isinstance(aval, (bytes, bytearray)):
                    arg_va = next_scratch
                    payload = bytes(aval) if aval else b"\x00"
                    eff_overlay.add_mutable(arg_va, payload, label="emu_arg_buf")
                    next_scratch = (next_scratch + len(payload) + 0xFF) & ~0xFF
                    bind_val = arg_va
                else:
                    bind_val = int(aval)
                if self.arch == "x86_64":
                    if ai < 4:
                        staged_regs[win64_arg_regs[ai]] = bind_val
                    else:
                        staged_stack.append(bind_val)
                else:
                    staged_stack.append(bind_val)
                    if ai == 0 and "ecx" not in ic["regs"]:
                        staged_regs["ecx"] = bind_val
                    if ai == 1 and "edx" not in ic["regs"]:
                        staged_regs["edx"] = bind_val
            staged_regs.update(ic["regs"])
            if eff_regs is not None:
                staged_regs.update(eff_regs)
            eff_regs = staged_regs
            staged_stack.extend(ic["stack_args"])
            if eff_stack_args is not None:
                staged_stack.extend(eff_stack_args)
            eff_stack_args = staged_stack if staged_stack else None
            for mva, mbytes in ic["mem"].items():
                eff_overlay.add_mutable(int(mva), bytes(mbytes), label="emu_case_mem")
            if ic["compare_mem"]:
                eff_snaps = list(eff_snaps or []) + list(ic["compare_mem"])

        ov_handle = eff_overlay._handle if eff_overlay is not None else None
        raw = _native.project_emulate_function(
            self._handle,
            va,
            ov_handle,
            eff_regs,
            stop_va,
            max_insns,
            eff_snaps,
            record_trace,
            list(eff_stack_args) if eff_stack_args is not None else None,
            stub_iat,
            1 if map_teb_peb else 0,
            stack_base_override,
            list(watch_write_ranges) if watch_write_ranges is not None else None,
            max_write_events,
            stop_after_indirect_jumps,
            list(break_on_pcs) if break_on_pcs is not None else None,
            list(watch_pcs) if watch_pcs is not None else None,
            max_bp_hits,
            1 if capture_write_regs else 0,
        )
        raw["mem_writes"] = [MemWriteEvent(**mw) for mw in raw.get("mem_writes", [])]
        raw["bp_hits"] = [BreakpointHit(**bh) for bh in raw.get("bp_hits", [])]
        return EmulationResult(**raw)

    @staticmethod
    def _build_concolic_result(mod: LiftedIR, raw: Dict[str, Any]) -> ConcolicResult:
        vip_lost = int(raw.get("first_vip_lost_va", 0))
        rsp_lost = int(raw.get("first_rsp_lost_va", 0))
        return ConcolicResult(
            ir=mod,
            nodes_emitted=int(raw["nodes_emitted"]),
            unique_vstates=int(raw["unique_vstates"]),
            external_calls=int(raw["external_calls"]),
            vm_exits=int(raw["vm_exits"]),
            merge_widens=int(raw["merge_widens"]),
            vip_symbolized=bool(raw["vip_symbolized"]),
            unique_nodes=int(raw.get("unique_nodes", 0)),
            fastfails=int(raw.get("fastfails", 0)),
            split_cap_hits=int(raw.get("split_cap_hits", 0)),
            revisit_cap_hits=int(raw.get("revisit_cap_hits", 0)),
            max_nodes_hits=int(raw.get("max_nodes_hits", 0)),
            first_vip_lost_va=vip_lost if vip_lost != 0 else None,
            first_rsp_lost_va=rsp_lost if rsp_lost != 0 else None,
            places=tuple(ConcolicPlace(**p) for p in raw.get("places", ())),
            edges=tuple((int(a), int(b)) for a, b in raw.get("edges", ())),
            unresolved_sites=tuple(
                ConcolicUnresolvedSite(**u) for u in raw.get("unresolved_sites", ())
            ),
            jump_indirect_sites=tuple(
                JumpIndirectSiteInfo(**s) for s in raw.get("jump_indirect_sites", ())
            ),
            ret_sites=tuple(ConcolicRetSite(**r) for r in raw.get("ret_sites", ())),
            resolved_indirect={
                int(k): [int(x) for x in v] for k, v in raw.get("resolved_indirect", {}).items()
            },
            _session=raw.get("session"),
        )

    def explore_concolic(
        self,
        config: ConcolicConfig,
        *,
        overlay: Optional[OverlayMap] = None,
        resume_from: Optional[ConcolicResult] = None,
        resume_ir: Optional[LiftedIR] = None,
        site_targets: Optional[Dict[Any, Sequence[int]]] = None,
    ) -> ConcolicResult:
        ov_handle = overlay._handle if overlay is not None else None
        cfg_dict = config.to_dict()
        if self.arch == "x86":
            if cfg_dict["stack_base"] == 0x5000000F0000:
                cfg_dict["stack_base"] = 0x500F0000
            if cfg_dict["stack_top"] == 0x500000100000:
                cfg_dict["stack_top"] = 0x50100000
            if cfg_dict["sentinel_va"] == 0x500000FFFF:
                cfg_dict["sentinel_va"] = 0x5000FFFF
        if site_targets is not None:
            merged = dict(cfg_dict.get("site_targets", {}))
            for k, v in site_targets.items():
                merged[k] = [int(x) for x in v]
            cfg_dict["site_targets"] = merged
        eff_resume = resume_from if resume_from is not None else config.resume_from
        if eff_resume is not None:
            if eff_resume._session is None:
                raise ValueError("resume_from ConcolicResult does not carry an active ConcolicSession")
            cfg_dict["resume_session"] = eff_resume._session
            eff_ir = resume_ir if resume_ir is not None else eff_resume.ir
            cfg_dict["resume_module"] = eff_ir._handle if eff_ir is not None else None
        elif resume_ir is not None:
            cfg_dict["resume_module"] = resume_ir._handle
        raw = _native.project_explore_concolic(self._handle, cfg_dict, ov_handle)
        va = config.entry_va or (
            eff_resume.ir._va
            if (eff_resume is not None and eff_resume.ir is not None and eff_resume.ir._va)
            else 0
        )
        mod = LiftedIR(raw["module"], project=self, va=va)
        return self._build_concolic_result(mod, raw)

    def explore_concolic_batch(
        self,
        configs: Sequence[ConcolicConfig],
        *,
        overlay: Optional[OverlayMap] = None,
    ) -> List[ConcolicResult]:
        ov_handle = overlay._handle if overlay is not None else None
        cfg_dicts = []
        for c in configs:
            cd = c.to_dict()
            if self.arch == "x86":
                if cd["stack_base"] == 0x5000000F0000:
                    cd["stack_base"] = 0x500F0000
                if cd["stack_top"] == 0x500000100000:
                    cd["stack_top"] = 0x50100000
                if cd["sentinel_va"] == 0x500000FFFF:
                    cd["sentinel_va"] = 0x5000FFFF
            cfg_dicts.append(cd)
        raw_list = _native.project_explore_concolic_batch(self._handle, cfg_dicts, ov_handle)
        out: List[ConcolicResult] = []
        for c, raw in zip(configs, raw_list):
            eff_va = c.entry_va or (
                c.resume_from.ir._va
                if (c.resume_from is not None and c.resume_from.ir is not None and c.resume_from.ir._va)
                else 0
            )
            mod = LiftedIR(raw["module"], project=self, va=eff_va)
            out.append(self._build_concolic_result(mod, raw))
        return out

    def patch_binary(
        self,
        output_path: Union[str, Path],
        functions: Iterable[Union[int, Function, LiftedIR, ConcolicResult]] = (),
        use_raw_state_shim: bool = False,
        wipe_ranges: Optional[Sequence[tuple[int, int]]] = None,
        extra_symbols: Optional[Dict[str, int]] = None,
        add_imports: Optional[Dict[str, Sequence[str]]] = None,
        raw_patches: Optional[Sequence[tuple[int, bytes]]] = None,
        import_rewrites: Optional[Dict[int, str]] = None,
    ) -> PatchReport:
        vas: List[int] = []
        for f in functions:
            if isinstance(f, Function):
                vas.append(f.va)
            elif isinstance(f, LiftedIR):
                if f._va != 0:
                    _native.ws_save_ir(self._handle, f._va, f._handle)
                vas.append(f._va)
            elif isinstance(f, ConcolicResult):
                if f.ir._va != 0:
                    _native.ws_save_ir(self._handle, f.ir._va, f.ir._handle)
                vas.append(f.ir._va)
            else:
                vas.append(int(f))
        raw = _native.project_patch_binary(
            self._handle,
            str(output_path),
            vas,
            use_raw_state_shim,
            list(wipe_ranges) if wipe_ranges is not None else None,
            dict(extra_symbols) if extra_symbols is not None else None,
            {dll: list(fns) for dll, fns in add_imports.items()} if add_imports is not None else None,
            [(int(va), bytes(b)) for va, b in raw_patches] if raw_patches is not None else None,
            {int(va): str(nm) for va, nm in import_rewrites.items()} if import_rewrites is not None else None,
        )
        recs = [PatchedFunctionRecord(**r) for r in raw["functions"]]
        return PatchReport(
            output_path=raw["output_path"],
            karyo_section_va=raw["karyo_section_va"],
            karyo_section_size=raw["karyo_section_size"],
            base_relocations_added=raw["base_relocations_added"],
            functions=recs,
            import_iat_vas=dict(raw.get("import_iat_vas", {})),
            import_thunk_vas=dict(raw.get("import_thunk_vas", {})),
            raw_patches_applied=int(raw.get("raw_patches_applied", 0)),
            import_rewrites_applied=int(raw.get("import_rewrites_applied", 0)),
        )

    def differential_test(
        self,
        fn: Union[int, Function],
        patched_pe_path: Union[str, Path],
        num_vectors: int = 24,
    ) -> DifferentialTestResult:
        va = fn.va if isinstance(fn, Function) else int(fn)
        raw = _native.project_differential_test_patched(
            self._handle, va, str(patched_pe_path), num_vectors
        )
        vec_results = tuple(VectorDiffResult(**r) for r in raw.pop("results", ()))
        return DifferentialTestResult(**raw, results=vec_results)


def create(
    binary_path: Union[str, Path],
    workspace_dir: Union[str, Path],
    *,
    discover_functions: bool = True,
) -> Project:
    return Project(
        _native.project_create(str(binary_path), str(workspace_dir), bool(discover_functions))
    )


def open(workspace_dir: Union[str, Path]) -> Project:
    return Project(_native.project_open(str(workspace_dir)))


def module_from_bitcode(bitcode: bytes, arch: str = "x86_64", entry_va: int = 0) -> LiftedIR:
    """Restore a LiftedIR from serialized LLVM bitcode."""
    return LiftedIR.from_bitcode(bitcode, arch=arch, entry_va=entry_va)


def module_from_ir(ir_text: str, arch: str = "x86_64", entry_va: int = 0) -> LiftedIR:
    """Parse a LiftedIR from textual LLVM IR."""
    return LiftedIR.from_ir(ir_text, arch=arch, entry_va=entry_va)


def from_raw_code(
    arch: str,
    image_base: int,
    code_va: int,
    code: bytes,
    workspace_dir: Union[str, Path],
) -> Project:
    return Project(_native.project_from_raw_code(arch, image_base, code_va, code, str(workspace_dir)))
