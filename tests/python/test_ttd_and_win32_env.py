"""End-to-end Python tests for Win32 Mini-OS (SEH/VEH) and native Time-Travel Debugging (TTD)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

import karyo
from karyo import (
    CaptureSpec,
    InjectSpec,
    PcHookSpec,
    TraceSnapshot,
    TtdSession,
    Win32EnvConfig,
)


def _align(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _build_pe64_with_imports(
    code: bytes,
    imports: Dict[str, List[str]],
    data: bytes = b"",
    *,
    image_base: int = 0x140000000,
) -> Tuple[bytes, int, int, Dict[str, int]]:
    """Build a minimal valid PE32+ binary with `.text`, `.rdata` (imports), and `.data`."""
    file_align = 0x200
    sec_align = 0x1000
    text_rva = 0x1000
    text_raw = code + b"\x00" * (_align(max(len(code), 1), file_align) - len(code))

    # Layout `.rdata`: Import descriptors -> INTs -> IATs -> Hint/Name + DLL names.
    rdata_rva = text_rva + _align(max(len(code), 1), sec_align)
    dll_list = list(imports.items())
    num_dlls = len(dll_list)
    desc_size = (num_dlls + 1) * 20

    # Reserve contiguous thunk tables per DLL (each terminated by 8 zero bytes).
    int_offsets: List[int] = []
    iat_offsets: List[int] = []
    cur = _align(desc_size, 8)
    for _, funcs in dll_list:
        int_offsets.append(cur)
        cur += (len(funcs) + 1) * 8
    for _, funcs in dll_list:
        iat_offsets.append(cur)
        cur += (len(funcs) + 1) * 8

    str_blob = bytearray()
    dll_name_rvas: List[int] = []
    hn_rvas: List[List[int]] = []
    str_base_off = cur
    for dll_name, funcs in dll_list:
        dll_name_rvas.append(rdata_rva + str_base_off + len(str_blob))
        str_blob.extend(dll_name.encode("ascii") + b"\x00")
        if len(str_blob) & 1:
            str_blob.append(0)
        f_rvas: List[int] = []
        for fn in funcs:
            f_rvas.append(rdata_rva + str_base_off + len(str_blob))
            str_blob.extend(b"\x00\x00" + fn.encode("ascii") + b"\x00")
            if len(str_blob) & 1:
                str_blob.append(0)
        hn_rvas.append(f_rvas)

    rdata = bytearray(str_base_off + len(str_blob))
    rdata[str_base_off:] = str_blob
    iat_va_map: Dict[str, int] = {}
    for idx, (_, funcs) in enumerate(dll_list):
        struct.pack_into(
            "<IIIII",
            rdata,
            idx * 20,
            rdata_rva + int_offsets[idx],
            0,
            0,
            dll_name_rvas[idx],
            rdata_rva + iat_offsets[idx],
        )
        for j, fn in enumerate(funcs):
            struct.pack_into("<Q", rdata, int_offsets[idx] + j * 8, hn_rvas[idx][j])
            struct.pack_into("<Q", rdata, iat_offsets[idx] + j * 8, hn_rvas[idx][j])
            iat_va_map[fn] = image_base + rdata_rva + iat_offsets[idx] + j * 8

    rdata_vsize = max(len(rdata), 1)
    rdata_raw = bytes(rdata) + b"\x00" * (_align(rdata_vsize, file_align) - len(rdata))

    data_rva = rdata_rva + _align(rdata_vsize, sec_align)
    data_vsize = max(len(data), 0x1000)
    data_raw = data + b"\x00" * (_align(max(len(data), 1), file_align) - len(data))

    image_size = data_rva + _align(data_vsize, sec_align)
    headers_size = 0x200

    buf = bytearray(headers_size)
    buf[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    # COFF header: AMD64, 3 sections, opt header size 0xF0.
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, 3, 0, 0, 0, 0xF0, 0x0022)
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)  # PE32+
    struct.pack_into("<I", buf, opt_off + 16, text_rva)  # AddressOfEntryPoint
    struct.pack_into("<Q", buf, opt_off + 24, image_base)
    struct.pack_into("<II", buf, opt_off + 32, sec_align, file_align)
    struct.pack_into("<HH", buf, opt_off + 40, 6, 0)
    struct.pack_into("<HH", buf, opt_off + 48, 6, 0)
    struct.pack_into("<II", buf, opt_off + 56, image_size, headers_size)
    struct.pack_into("<H", buf, opt_off + 68, 3)  # CUI
    struct.pack_into("<I", buf, opt_off + 108, 16)  # NumberOfRvaAndSizes
    # Import directory (index 1).
    struct.pack_into("<II", buf, opt_off + 112 + 8, rdata_rva, desc_size)

    sec_off = opt_off + 0xF0
    text_foff = headers_size
    rdata_foff = text_foff + len(text_raw)
    data_foff = rdata_foff + len(rdata_raw)
    sections = [
        (b".text\x00\x00\x00", len(code), text_rva, len(text_raw), text_foff, 0x60000020),
        (b".rdata\x00\x00", rdata_vsize, rdata_rva, len(rdata_raw), rdata_foff, 0x40000040),
        (b".data\x00\x00\x00", data_vsize, data_rva, len(data_raw), data_foff, 0xC0000040),
    ]
    for i, (name, vsz, rva, rsz, foff, chars) in enumerate(sections):
        off = sec_off + i * 40
        buf[off : off + 8] = name
        struct.pack_into("<IIIIIIHHI", buf, off + 8, vsz, rva, rsz, foff, 0, 0, 0, 0, chars)

    return bytes(buf) + text_raw + rdata_raw + data_raw, image_base + text_rva, image_base + data_rva, iat_va_map


def test_ttd_seek_reverse_queries_fork_and_lift_slice_e2e(tmp_path: Path) -> None:
    """Full CTF-style workflow: record -> find_bytes -> last_write -> seek -> fork -> lift_slice."""
    image_base = 0x140000000
    code_va = 0x140001000
    buf_va = 0x140002000

    # Code (includes a 3-iteration loop to cross multiple basic blocks / checkpoints):
    #   mov r10, buf_va               (10B)
    #   mov dword ptr [r10], 0x11111111 (7B)
    #   mov r11d, 3                   (6B)
    # loop:
    #   dec r11d                      (3B)
    #   jnz loop                      (2B)
    #   mov rax, rcx                  (3B)   <- input in rcx
    #   xor rax, 0x12345678           (6B: 48 35 78 56 34 12)
    #   add rax, 0x42                 (4B: 48 83 c0 42)
    #   mov [r10], rax                (3B)
    #   mov rdx, [r10]                (3B)
    #   mov rax, rdx                  (3B)
    #   ret                           (1B)
    code = bytearray()
    code += b"\x49\xba" + struct.pack("<Q", buf_va)
    code += b"\x41\xc7\x02" + struct.pack("<I", 0x11111111)
    code += b"\x41\xbb\x03\x00\x00\x00"
    code += b"\x41\xff\xcb"  # dec r11d
    code += b"\x75\xfb"  # jnz -5
    pc_after_init = code_va + len(code)
    code += b"\x48\x89\xc8"
    code += b"\x48\x35" + struct.pack("<I", 0x12345678)
    code += b"\x48\x83\xc0\x42"
    pc_second_write = code_va + len(code)
    code += b"\x49\x89\x02"
    pc_read = code_va + len(code)
    code += b"\x49\x8b\x12"
    code += b"\x48\x89\xd0"
    code += b"\xc3"

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(code), tmp_path / "ws")
    ov = proj.overlay.clone()
    ov.add_mutable(buf_va, b"\x00" * 0x100, label="scratch_buf")

    inp = 0xCAFEBABE
    expected = (inp ^ 0x12345678) + 0x42

    ttd = proj.record_ttd(
        code_va,
        overlay=ov,
        regs={"rcx": inp},
        checkpoint_interval=2,
        index_reads=True,
    )
    assert isinstance(ttd, TtdSession)
    assert ttd.halted_cleanly
    assert ttd.total_steps == 16
    assert ttd.checkpoint_count >= 2

    # 1) Find output bytes at final step and trace backwards with `last_write`.
    hits = ttd.find_bytes(struct.pack("<Q", expected), step=ttd.total_steps)
    assert buf_va in hits

    lw = ttd.last_write(buf_va, size=8, before_step=ttd.total_steps)
    assert lw is not None
    assert lw.pc == pc_second_write
    assert lw.old_value == 0x11111111
    assert lw.new_value == expected

    # Chain backwards to the earlier initialization write!
    prev_w = ttd.last_write(buf_va, size=4, before_step=lw.step)
    assert prev_w is not None
    assert prev_w.new_value == 0x11111111
    assert prev_w.step < lw.step

    # Check read history & pc_hits.
    lr = ttd.last_read(buf_va, size=8, before_step=ttd.total_steps)
    assert lr is not None
    assert lr.pc == pc_read
    assert lr.new_value == expected

    ph = ttd.prev_hit(pc_after_init, before_step=ttd.total_steps)
    assert ph is not None
    assert ph.pc == pc_after_init

    # 2) Seek & step forward/back without cursor drift.
    assert ttd.seek(lw.step)
    assert ttd.current_step == lw.step
    assert ttd.read_mem(buf_va, 4) == struct.pack("<I", 0x11111111)
    assert ttd.step_forward(1)
    assert ttd.read_mem(buf_va, 8) == struct.pack("<Q", expected)
    assert ttd.step_back(1)
    assert ttd.read_mem(buf_va, 4) == struct.pack("<I", 0x11111111)

    # 3) Fork execution from `ph.step` with a mutated `rcx` input!
    forked = ttd.fork_at(ph.step, regs={"rcx": 0x1000})
    assert forked.halted_cleanly
    fork_expected = (0x1000 ^ 0x12345678) + 0x42
    assert forked.regs_at(forked.total_steps)["rax"] == fork_expected
    # Original session remains completely untouched.
    assert ttd.regs_at(ttd.total_steps)["rax"] == expected

    # 4) Bridge directly into TraceLifter via `ttd.lift_slice` and verify IR concrete eval!
    slice_res = ttd.lift_slice(
        ph.step,
        lw.step + 1,
        injects=[InjectSpec.reg("x", "rcx", 64)],
        captures=[CaptureSpec.mem("out", buf_va, 64)],
    )
    assert slice_res.ok, slice_res.error
    assert slice_res.concrete_outputs["out"] == expected
    ev = slice_res.eval_concrete([0x2222])
    assert ev.ok and ev.outputs == [(0x2222 ^ 0x12345678) + 0x42]

    # Function.record_ttd convenience & TraceSnapshot.from_ttd.
    fn_ttd = proj.func(code_va).record_ttd(overlay=ov, regs={"rcx": inp})
    assert fn_ttd.halted_cleanly
    snap_via_from_ttd = TraceSnapshot.from_ttd(fn_ttd.snapshot_at(0))
    assert snap_via_from_ttd.entry_pc == code_va


def test_win32_env_stdio_virtualalloc_and_veh_int3_plus_lift_slice_fail_closed(tmp_path: Path) -> None:
    """Exercise Win32 Mini-OS (ReadFile/WriteFile/ExitProcess + VEH int3) in both emulate and TTD."""
    image_base = 0x140000000
    # Two-pass assembly so RIP-relative displacements to IAT slots and VEH handler are exact.
    imports = {
        "kernel32.dll": [
            "AddVectoredExceptionHandler",
            "GetStdHandle",
            "WriteFile",
            "ExitProcess",
        ]
    }
    dummy_code = b"\x90" * 0x100
    _, text_va, data_va, iat = _build_pe64_with_imports(dummy_code, imports, b"HelloTTD\n", image_base=image_base)

    # Build real x64 code:
    #   sub rsp, 0x38
    #   mov ecx, 1                       ; First = 1
    #   lea rdx, [rip + veh_handler]
    #   call [rip + iat(AddVectoredExceptionHandler)]
    #   mov eax, 0
    #   int3                             ; VEH advances Rip += 1 and sets Rax = 0x77
    #   mov [data_va + 0x20], eax
    #   mov ecx, -11                     ; STD_OUTPUT_HANDLE
    #   call [rip + iat(GetStdHandle)]
    #   mov rcx, rax                     ; hFile
    #   lea rdx, [rip + msg]             ; lpBuffer = data_va
    #   mov r8d, 9                       ; nNumberOfBytesToWrite
    #   lea r9, [rsp + 0x28]             ; lpNumberOfBytesWritten
    #   mov qword ptr [rsp + 0x20], 0    ; lpOverlapped = NULL
    #   call [rip + iat(WriteFile)]
    #   mov ecx, [data_va + 0x20]        ; uExitCode = 0x77
    #   call [rip + iat(ExitProcess)]
    # veh_handler:
    #   mov rax, [rcx + 8]               ; ContextRecord
    #   add qword ptr [rax + 0xF8], 1    ; ContextRecord->Rip += 1
    #   mov qword ptr [rax + 0x78], 0x77 ; ContextRecord->Rax = 0x77
    #   mov eax, 0xFFFFFFFF              ; EXCEPTION_CONTINUE_EXECUTION
    #   ret
    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    # Pre-calculate handler offset at 0x90.
    handler_off = 0x90
    handler_va = text_va + handler_off
    out_slot_va = data_va + 0x20

    code = bytearray()
    code += b"\x48\x83\xec\x38"  # sub rsp, 0x38
    code += b"\xb9\x01\x00\x00\x00"  # mov ecx, 1
    code += b"\x48\x8d\x15" + _rip_rel(text_va + len(code), 7, handler_va)  # lea rdx, [rip+handler]
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["AddVectoredExceptionHandler"])
    code += b"\x31\xc0"  # xor eax, eax
    int3_va = text_va + len(code)
    code += b"\xcc"  # int3
    code += b"\x48\xba" + struct.pack("<Q", out_slot_va)
    code += b"\x89\x02"  # mov [rdx], eax
    code += b"\xb9\xf5\xff\xff\xff"  # mov ecx, -11 (STD_OUTPUT_HANDLE)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["GetStdHandle"])
    code += b"\x48\x89\xc1"  # mov rcx, rax
    code += b"\x48\xba" + struct.pack("<Q", data_va)  # mov rdx, data_va
    code += b"\x41\xb8\x09\x00\x00\x00"  # mov r8d, 9
    code += b"\x4c\x8d\x4c\x24\x28"  # lea r9, [rsp+0x28]
    code += b"\x48\xc7\x44\x24\x20\x00\x00\x00\x00"  # mov qword ptr [rsp+0x20], 0
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["WriteFile"])
    code += b"\x48\xb8" + struct.pack("<Q", out_slot_va)
    code += b"\x8b\x08"  # mov ecx, [rax]
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["ExitProcess"])
    assert len(code) <= handler_off
    code += b"\x90" * (handler_off - len(code))

    # VEH handler
    code += b"\x48\x8b\x41\x08"  # mov rax, [rcx+8]
    code += b"\x48\x83\x80\xf8\x00\x00\x00\x01"  # add qword ptr [rax+0xF8], 1
    code += b"\x48\xc7\x40\x78\x77\x00\x00\x00"  # mov qword ptr [rax+0x78], 0x77
    code += b"\xb8\xff\xff\xff\xff"  # mov eax, -1
    code += b"\xc3"  # ret

    pe_bytes, text_va2, data_va2, _ = _build_pe64_with_imports(
        bytes(code), imports, b"HelloTTD\n", image_base=image_base
    )
    assert text_va2 == text_va and data_va2 == data_va

    pe_path = tmp_path / "mini_os.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    cfg = Win32EnvConfig(command_line="mini_os.exe --flag", enable_seh_veh=True)

    # 1) Direct MicroEmulator run with Win32EnvConfig
    emu = proj.emulate(text_va, win32_env=cfg, max_insns=5000)
    assert emu.halted_cleanly, emu.error
    assert emu.halted_at_noreturn
    assert emu.exit_code == 0x77
    assert emu.stdout_bytes == b"HelloTTD\n"
    assert len(emu.exceptions) == 1
    assert emu.exceptions[0].handled
    assert emu.exceptions[0].exception_address == int3_va
    assert emu.exceptions[0].kind == "veh"
    assert any(c.name == "WriteFile" for c in emu.api_calls)

    # 2) Native TTD recording over the exact same Win32 Mini-OS + VEH execution
    ttd = proj.record_ttd(text_va, win32_env=cfg, checkpoint_interval=4, max_insns=5000)
    assert ttd.halted_cleanly, ttd.error
    assert ttd.halted_at_noreturn
    assert ttd.exit_code == 0x77
    assert ttd.stdout_bytes == b"HelloTTD\n"
    assert len(ttd.exceptions) == 1
    assert ttd.calls("WriteFile")

    lw = ttd.last_write(out_slot_va, size=4, before_step=ttd.total_steps)
    assert lw is not None
    assert lw.new_value == 0x77

    # 3) `lift_slice` across the VEH exception MUST fail closed with ValueError naming the step!
    with pytest.raises(ValueError, match="exception"):
        ttd.lift_slice(
            0,
            ttd.total_steps,
            injects=[InjectSpec.reg("x", "rcx", 64)],
            captures=[CaptureSpec.reg("r", "rax", 64)],
        )


def test_ttd_lift_slice_replays_nondet_rdtsc_and_pc_hook(tmp_path: Path) -> None:
    """Verify `ttd.lift_slice` auto-synthesizes deterministic hooks for recorded `rdtsc` and `pc_hooks`."""
    image_base = 0x140000000
    code_va = 0x140001000
    helper_va = 0x140001040

    #   rdtsc           (2B: 0f 31)
    #   add rax, rcx    (3B: 48 01 c8)
    #   call helper_va  (5B: e8 ...)
    #   add rax, rcx    (3B: 48 01 c8)
    #   ret             (1B: c3)
    code = bytearray()
    code += b"\x0f\x31"
    code += b"\x48\x01\xc8"
    call_off = len(code)
    rel = (helper_va - (code_va + call_off + 5)) & 0xFFFFFFFF
    code += b"\xe8" + struct.pack("<I", rel)
    code += b"\x48\x01\xc8"
    code += b"\xc3"
    code += b"\x90" * (0x40 - len(code))
    code += b"\xc3"  # helper_va

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(code), tmp_path / "ws")

    def _helper_hook(ctx: Any) -> None:
        ctx.return_from_call(0x1000)

    ttd = proj.record_ttd(
        code_va,
        regs={"rcx": 0x55},
        pc_hooks=[PcHookSpec.from_callback(helper_va, _helper_hook)],
        concrete_tsc_base=0x2000000,
        concrete_tsc_stride=10,
    )
    assert ttd.halted_cleanly, ttd.error
    # Helper returns 0x1000, then `add rax, rcx` -> 0x1055.
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x1055
    # Verify rdtsc deterministic value right after step 1.
    assert ttd.regs_at(1)["rax"] == 0x2000000

    # Lift slice across both rdtsc and the hooked helper call!
    res = ttd.lift_slice(
        0,
        ttd.total_steps - 1,
        injects=[InjectSpec.reg("x", "rcx", 64)],
        captures=[CaptureSpec.reg("out", "rax", 64)],
        allow_tainted_hook_inputs=True,
    )
    assert res.ok, res.error
    assert res.concrete_outputs["out"] == 0x1055
    ev = res.eval_concrete([0x77])
    assert ev.ok and ev.outputs == [0x1077]


def test_capture_trace_snapshot_max_insns_zero_and_win32_dynamic_pages(tmp_path: Path) -> None:
    """Regression: max_insns=0 snapshots stack/TEB, and win32_env snapshots VirtualAlloc pages."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["VirtualAlloc"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x80, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    # sub rsp, 0x28; xor ecx, ecx; mov edx, 0x1000; mov r8d, 0x3000; mov r9d, 4; call [iat(VirtualAlloc)]
    # mov dword ptr [rax], 0xCAFEBABE; mov ecx, [rax]; bp_va: add rsp, 0x28; ret
    code = bytearray()
    code += b"\x48\x83\xec\x28"
    code += b"\x31\xc9"
    code += b"\xba\x00\x10\x00\x00"
    code += b"\x41\xb8\x00\x30\x00\x00"
    code += b"\x41\xb9\x04\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualAlloc"])
    code += b"\xc7\x00" + struct.pack("<I", 0xCAFEBABE)
    bp_va = text_va + len(code)
    code += b"\x8b\x08"  # mov ecx, [rax]
    code += b"\x48\x83\xc4\x28\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "valloc_snap.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    # 1) max_insns=0 must still snapshot stack and TEB.
    snap0 = proj.capture_trace_snapshot(text_va, max_insns=0, map_teb_peb=True)
    rsp0 = snap0.reg("rsp")
    assert rsp0 is not None
    assert snap0.read_mem(rsp0, 8) is not None

    # 2) win32_env dynamic VirtualAlloc page must be present in captured TraceSnapshot and readable in trace_observe.
    snap1 = proj.capture_trace_snapshot(text_va, win32_env=True, break_on_pcs=[bp_va], max_insns=2000)
    valloc_ptr = snap1.reg("rax")
    assert valloc_ptr is not None and valloc_ptr != 0
    assert snap1.read_mem(valloc_ptr, 4) == struct.pack("<I", 0xCAFEBABE)
    obs = proj.trace_observe(snap1, karyo.TraceStopSpec(max_steps=2))
    assert obs.final_regs["rcx"] == 0xCAFEBABE


def test_ttd_fork_retains_python_pc_hooks_and_cyclic_gc(tmp_path: Path) -> None:
    """Regression: TtdSession retains Python pc_hooks across fork_at() and collects cyclic closures."""
    import gc
    import weakref

    image_base = 0x140000000
    code_va = 0x140001000
    helper_va = 0x140001040

    # call helper_va; add rax, rcx; ret
    code = bytearray()
    rel = (helper_va - (code_va + 5)) & 0xFFFFFFFF
    code += b"\xe8" + struct.pack("<I", rel)
    code += b"\x48\x01\xc8\xc3"
    code += b"\x90" * (0x40 - len(code))
    # Unhooked helper returns rcx (so rcx+rcx = 2*rcx if hook is lost!)
    code += b"\x48\x89\xc8\xc3"

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(code), tmp_path / "ws")

    holder: Dict[str, Any] = {}

    def _hook(ctx: Any) -> None:
        _ = holder.get("self")
        ctx.return_from_call(0x1000)

    ttd = proj.record_ttd(code_va, regs={"rcx": 5}, pc_hooks={helper_va: _hook})
    holder["self"] = ttd
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x1005

    forked = ttd.fork_at(0, regs={"rcx": 7})
    assert forked.halted_cleanly, forked.error
    assert forked.regs_at(forked.total_steps)["rax"] == 0x1007

    # Cyclic closure referencing TtdSession must be collected cleanly by CPython GC.
    wref = weakref.ref(ttd._handle)
    del ttd, forked
    holder.clear()
    gc.collect()
    assert wref() is None


def test_ttd_seek_across_trap_flag_single_step(tmp_path: Path) -> None:
    """Regression: TtdSession::seek succeeds across EFLAGS.TF single-stepping."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["AddVectoredExceptionHandler"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x100, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    handler_off = 0x60
    handler_va = text_va + handler_off
    code = bytearray()
    code += b"\x48\x83\xec\x28"
    code += b"\xb9\x01\x00\x00\x00"
    code += b"\x48\x8d\x15" + _rip_rel(text_va + len(code), 7, handler_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["AddVectoredExceptionHandler"])
    code += b"\x31\xc0"  # xor eax, eax
    code += b"\x9c"  # pushfq
    code += b"\x48\x81\x0c\x24\x00\x01\x00\x00"  # or qword ptr [rsp], 0x100 (TF)
    code += b"\x9d"  # popfq
    code += b"\x90"  # nop (retires with TF=1 -> STATUS_SINGLE_STEP)
    code += b"\x48\x83\xc4\x28\xc3"
    code += b"\x90" * (handler_off - len(code))
    # VEH handler: ContextRecord->Rax = 0x555, return EXCEPTION_CONTINUE_EXECUTION
    code += b"\x48\x8b\x41\x08"
    code += b"\x48\xc7\x40\x78\x55\x05\x00\x00"
    code += b"\xb8\xff\xff\xff\xff\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "tf_ttd.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    ttd = proj.record_ttd(text_va, win32_env=True, checkpoint_interval=3, max_insns=2000)
    assert ttd.halted_cleanly, ttd.error
    assert len(ttd.exceptions) == 1
    assert ttd.exceptions[0].handled
    for step in range(ttd.total_steps + 1):
        assert ttd.seek(step), f"seek failed at step {step}"
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x555

    # Non-sequential direct seek(total_steps) from step 0 with a large checkpoint_interval must also succeed.
    ttd_wide = proj.record_ttd(text_va, win32_env=True, checkpoint_interval=100, max_insns=2000)
    assert ttd_wide.halted_cleanly, ttd_wide.error
    assert ttd_wide.seek(ttd_wide.total_steps)
    assert ttd_wide.regs_at(ttd_wide.total_steps)["rax"] == 0x555

    # Raw TF=1 fault without Win32Env: direct seek(total_steps) from step 0 must also succeed.
    raw_tf = b"\x9c\x48\x81\x0c\x24\x00\x01\x00\x00\x9d\x90\xc3"
    proj_raw = karyo.from_raw_code("x86_64", image_base, 0x140001000, raw_tf, tmp_path / "ws_raw_tf")
    ttd_raw = proj_raw.record_ttd(0x140001000, checkpoint_interval=100, max_insns=100)
    assert ttd_raw.stop_reason == "fault" and ttd_raw.total_steps >= 4
    assert ttd_raw.seek(ttd_raw.total_steps)


def test_ttd_fork_preserves_pe_iat_and_win32_env_mid_trace(tmp_path: Path) -> None:
    """Regression: fork_at() on a PE with IAT + Win32Env preserves imports and pre-fork VEH/VirtualAlloc."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["AddVectoredExceptionHandler", "VirtualAlloc"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x100, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    handler_off = 0x80
    handler_va = text_va + handler_off
    code = bytearray()
    code += b"\x48\x83\xec\x28"
    code += b"\xb9\x01\x00\x00\x00"
    code += b"\x48\x8d\x15" + _rip_rel(text_va + len(code), 7, handler_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["AddVectoredExceptionHandler"])
    code += b"\x31\xc9\xba\x00\x10\x00\x00\x41\xb8\x00\x30\x00\x00\x41\xb9\x04\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualAlloc"])
    mid_pc = text_va + len(code)
    code += b"\x48\x89\xc6"  # mov rsi, rax
    code += b"\xcc"  # int3 -> VEH sets Rax = rbx + 0x10, Rip += 1
    code += b"\x89\x06"  # mov [rsi], eax
    code += b"\x8b\x06"  # mov eax, [rsi]
    code += b"\x48\x83\xc4\x28\xc3"
    code += b"\x90" * (handler_off - len(code))
    # VEH: Rax = Context->Rbx + 0x10; Context->Rip += 1; return -1
    code += b"\x48\x8b\x41\x08"
    code += b"\x48\x8b\x90\x90\x00\x00\x00"  # mov rdx, [rax+0x90] (Rbx)
    code += b"\x48\x83\xc2\x10"
    code += b"\x48\x89\x50\x78"  # mov [rax+0x78], rdx (Rax)
    code += b"\x48\x83\x80\xf8\x00\x00\x00\x01"
    code += b"\xb8\xff\xff\xff\xff\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "fork_win32.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    ttd = proj.record_ttd(text_va, regs={"rbx": 0x20}, win32_env=True, max_insns=5000)
    assert ttd.halted_cleanly, ttd.error
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x30

    # Fork from step 1 (before VirtualAlloc IAT call) AND from mid_pc (after VirtualAlloc + VEH registration)!
    f1 = ttd.fork_at(1, regs={"rbx": 0x100})
    assert f1.halted_cleanly, f1.error
    assert f1.regs_at(f1.total_steps)["rax"] == 0x110

    mid_hit = ttd.pc_hits(mid_pc)[0]
    f2 = ttd.fork_at(mid_hit.step, regs={"rbx": 0x200})
    assert f2.halted_cleanly, f2.error
    assert f2.regs_at(f2.total_steps)["rax"] == 0x210


def test_ttd_cross_page_guard_fault_partial_write_determinism(tmp_path: Path) -> None:
    """Regression: cross-page fault partial write is identical across checkpoint intervals."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["AddVectoredExceptionHandler", "VirtualAlloc", "VirtualProtect"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x140, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    handler_off = 0xB0
    handler_va = text_va + handler_off
    code = bytearray()
    code += b"\x48\x83\xec\x38"
    code += b"\xb9\x01\x00\x00\x00"
    code += b"\x48\x8d\x15" + _rip_rel(text_va + len(code), 7, handler_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["AddVectoredExceptionHandler"])
    # Allocate 2 pages RW -> rbx
    code += b"\x31\xc9\xba\x00\x20\x00\x00\x41\xb8\x00\x30\x00\x00\x41\xb9\x04\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualAlloc"])
    code += b"\x48\x89\xc3"  # mov rbx, rax
    # VirtualProtect(rbx + 0x1000, 0x1000, PAGE_READWRITE | PAGE_GUARD = 0x104, rsp+0x28)
    code += b"\x48\x8d\x8b\x00\x10\x00\x00"  # lea rcx, [rbx+0x1000]
    code += b"\xba\x00\x10\x00\x00"
    code += b"\x41\xb8\x04\x01\x00\x00"
    code += b"\x4c\x8d\x4c\x24\x28"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualProtect"])
    # 8-byte store spanning [rbx+0xffc .. rbx+0x1003] (7 bytes: 48 89 83 fc 0f 00 00)
    code += b"\x48\xb8" + struct.pack("<Q", 0x1122334455667788)
    code += b"\x48\x89\x83\xfc\x0f\x00\x00"
    code += b"\x48\x89\xd8\x48\x83\xc4\x38\xc3"
    assert len(code) <= handler_off
    code += b"\x90" * (handler_off - len(code))
    # VEH: skip the 7-byte mov [rbx+0xffc], rax instruction
    code += b"\x48\x8b\x41\x08"
    code += b"\x48\x83\x80\xf8\x00\x00\x00\x07"
    code += b"\xb8\xff\xff\xff\xff\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "xpage_fault.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    t_small = proj.record_ttd(text_va, win32_env=True, checkpoint_interval=1, max_insns=5000)
    t_large = proj.record_ttd(text_va, win32_env=True, checkpoint_interval=1000, max_insns=5000)
    assert t_small.halted_cleanly and t_large.halted_cleanly
    ptr = t_small.regs_at(t_small.total_steps)["rax"]
    assert t_small.read_mem(ptr + 0xFFC, 4, step=t_small.total_steps) == t_large.read_mem(
        ptr + 0xFFC, 4, step=t_large.total_steps
    )
    assert t_large.read_mem(ptr + 0xFFC, 4, step=t_large.total_steps) == struct.pack("<I", 0x55667788)


def test_ttd_lift_slice_conditional_fallthrough_hook_and_caller_override(tmp_path: Path) -> None:
    """Regression: conditional no-op fallthrough pc_hooks stay aligned in lift_slice and caller overrides win."""
    image_base = 0x140000000
    code_va = 0x140001000

    #   mov rax, rcx         (3B)
    #   mov r8d, 3           (6B)
    # loop:
    #   add rax, 10          (4B)  <- hook_pc: only adds +1000 on hit_count == 3!
    #   dec r8d              (3B)
    #   jnz loop             (2B)
    #   ret                  (1B)
    code = bytearray()
    code += b"\x48\x89\xc8"
    code += b"\x41\xb8\x03\x00\x00\x00"
    hook_pc = code_va + len(code)
    code += b"\x48\x83\xc0\x0a"
    code += b"\x41\xff\xc8"
    code += b"\x75\xf7"
    code += b"\xc3"

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(code), tmp_path / "ws")

    def _cond_hook(ctx: Any) -> None:
        if ctx.hit_count == 3:
            ctx.write_reg("rax", ctx.read_reg("rax") + 1000)

    ttd = proj.record_ttd(code_va, regs={"rcx": 5}, pc_hooks={hook_pc: _cond_hook})
    assert ttd.halted_cleanly
    # Iter 1: 5+10=15, Iter 2: 15+10=25, Iter 3: (25+1000)+10=1035.
    assert ttd.regs_at(ttd.total_steps)["rax"] == 1035

    # Capture after iteration 1 (`hit 1` MUST NOT apply hit 3's +1000!).
    hits = ttd.pc_hits(hook_pc)
    assert len(hits) == 3
    res = ttd.lift_slice(
        0,
        hits[1].step,
        injects=[InjectSpec.reg("x", "rcx", 64)],
        captures=[CaptureSpec.reg("out", "rax", 64)],
        allow_tainted_hook_inputs=True,
    )
    assert res.ok, res.error
    assert res.concrete_outputs["out"] == 15

    # Caller pc_hooks override at `hook_pc` must NOT attach a duplicate synthesized hook.
    override_hits = 0

    def _override(ctx: Any) -> None:
        nonlocal override_hits
        override_hits += 1
        ctx.write_reg("rax", 77)

    res2 = ttd.lift_slice(
        0,
        hits[1].step,
        injects=[InjectSpec.reg("x", "rcx", 64)],
        captures=[CaptureSpec.reg("out", "rax", 64)],
        pc_hooks={hook_pc: _override},
        allow_tainted_hook_inputs=True,
    )
    assert res2.ok, res2.error
    assert override_hits == 1
    assert res2.concrete_outputs["out"] == 87


def test_win32_env_partial_virtual_protect_guard_clear_and_long_cmdline(tmp_path: Path) -> None:
    """Regression: partial VirtualProtect splits dyn_regions, guard hit clears is_guard, long GetCommandLineW is NUL-terminated."""
    image_base = 0x140000000
    imports = {
        "kernel32.dll": [
            "AddVectoredExceptionHandler",
            "VirtualAlloc",
            "VirtualProtect",
            "GetCommandLineW",
        ],
        "ucrtbase.dll": ["wcslen"],
    }
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x140, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    handler_off = 0xB0
    handler_va = text_va + handler_off
    code = bytearray()
    code += b"\x48\x83\xec\x38"
    code += b"\xb9\x01\x00\x00\x00"
    code += b"\x48\x8d\x15" + _rip_rel(text_va + len(code), 7, handler_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["AddVectoredExceptionHandler"])
    # Allocate 4 pages RW -> rbx
    code += b"\x31\xc9\xba\x00\x40\x00\x00\x41\xb8\x00\x30\x00\x00\x41\xb9\x04\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualAlloc"])
    code += b"\x48\x89\xc3"
    # Mark page 1 as PAGE_READWRITE | PAGE_GUARD (0x104) and page 2 as PAGE_EXECUTE_READ (0x20)
    code += b"\x48\x8d\x8b\x00\x10\x00\x00\xba\x00\x10\x00\x00\x41\xb8\x04\x01\x00\x00\x4c\x8d\x4c\x24\x28"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualProtect"])
    code += b"\x48\x8d\x8b\x00\x20\x00\x00\xba\x00\x10\x00\x00\x41\xb8\x20\x00\x00\x00\x4c\x8d\x4c\x24\x28"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualProtect"])
    # Trigger one-shot guard on page 1
    code += b"\x8b\x83\x00\x10\x00\x00"
    # Call wcslen(GetCommandLineW()) on a 1800-char command line (must be NUL-terminated without faulting!)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["GetCommandLineW"])
    code += b"\x48\x89\xc1"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["wcslen"])
    code += b"\x48\x83\xc4\x38\xc3"
    assert len(code) <= handler_off
    code += b"\x90" * (handler_off - len(code))
    # VEH: return EXCEPTION_CONTINUE_EXECUTION (-1)
    code += b"\xb8\xff\xff\xff\xff\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "partial_vp.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    cfg = Win32EnvConfig(command_line="A" * 1800, enable_seh_veh=True)
    emu = proj.emulate(text_va, win32_env=cfg, max_insns=5000)
    assert emu.halted_cleanly, emu.error
    assert emu.final_regs["rax"] == 0x500
    assert len(emu.exceptions) == 1 and emu.exceptions[0].handled
    # Page 1 guard cleared; page 2 is r-x; untouched pages 0 and 3 remain rw-.
    by_va = {r.va: r for r in emu.dynamic_regions}
    base_va = min(by_va)
    assert not by_va[base_va + 0x1000].is_guard
    assert by_va[base_va + 0x2000].perm == "r-x"
    assert by_va[base_va].perm == "rw-"
    assert by_va[base_va + 0x3000].perm == "rw-"


def test_ttd_loop_fault_no_stale_write_and_exact_old_value(tmp_path: Path) -> None:
    """Regression: faulting loop stores do not replay stale prior-iteration writes and preserve exact old_value."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["AddVectoredExceptionHandler", "VirtualAlloc", "VirtualProtect"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x200, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    handler_off = 0x140
    handler_va = text_va + handler_off
    code = bytearray()
    code += b"\x48\x83\xec\x38"
    code += b"\xb9\x01\x00\x00\x00"
    code += b"\x48\x8d\x15" + _rip_rel(text_va + len(code), 7, handler_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["AddVectoredExceptionHandler"])
    # Allocate 2 RW pages -> rbx
    code += b"\x31\xc9\xba\x00\x20\x00\x00\x41\xb8\x00\x30\x00\x00\x41\xb9\x04\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualAlloc"])
    code += b"\x48\x89\xc3"
    # Loop 2 iterations (r12d = 2):
    #   Iter 1: store1 [rbx+0x1000] = 0x11111111 (succeeds), store2 [rbx+0xffc] = 0x1122334455667788 (succeeds)
    #           then overwrite [rbx+0x1000] = 0xDEADBEEF and [rbx+0xffc] = 0x99887766
    #           then VirtualProtect(rbx+0x1000, 0x1000, PAGE_READWRITE | PAGE_GUARD = 0x104)
    #   Iter 2: store1 [rbx+0x1000] = 0x22222222 (faults on byte 0 -> VEH skips 6B, guard consumed -> re-protect below)
    #           Actually: guard is one-shot! So keep store1 and store2 in separate guard triggers:
    #           Let's protect page 1 before store1 (faults on byte 0, VEH skips 6B), then re-protect page 1,
    #           then store2 [rbx+0xffc] = 0x0102030405060708 (partial write 0x05060708 + fault on page 1 -> VEH skips 7B).
    # Easier: 2-iter loop over store1 (byte-0 guard fault on iter 2), followed by cross-page store2!
    code += b"\x41\xbc\x02\x00\x00\x00"  # mov r12d, 2
    code += b"\xb8\x11\x11\x11\x11"  # mov eax, 0x11111111
    loop_va = text_va + len(code)
    # store1 (6 bytes): mov dword ptr [rbx+0x1000], eax
    code += b"\x89\x83\x00\x10\x00\x00"
    code += b"\x41\xff\xcc"  # dec r12d
    jnz_pos = len(code)
    code += b"\x74\x00"  # jz after_loop (patched below)
    # Between iter 1 and iter 2: overwrite [rbx+0x1000] = 0xDEADBEEF, mark page 1 PAGE_GUARD, eax = 0x22222222
    code += b"\xc7\x83\x00\x10\x00\x00" + struct.pack("<I", 0xDEADBEEF)
    code += b"\x48\x8d\x8b\x00\x10\x00\x00\xba\x00\x10\x00\x00\x41\xb8\x04\x01\x00\x00\x4c\x8d\x4c\x24\x28"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualProtect"])
    code += b"\xb8\x22\x22\x22\x22"
    code += b"\xeb" + struct.pack("<b", loop_va - (text_va + len(code) + 2))
    after_loop_off = len(code)
    code[jnz_pos + 1] = after_loop_off - (jnz_pos + 2)
    # Now page 1 guard was consumed on iter 2; write sentinel 0x99887766 to [rbx+0xffc], re-arm PAGE_GUARD on page 1,
    # then execute cross-page 8B store at [rbx+0xffc] = 0x0102030405060708.
    code += b"\xc7\x83\xfc\x0f\x00\x00" + struct.pack("<I", 0x99887766)
    code += b"\x48\x8d\x8b\x00\x10\x00\x00\xba\x00\x10\x00\x00\x41\xb8\x04\x01\x00\x00\x4c\x8d\x4c\x24\x28"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualProtect"])
    code += b"\x48\xb8" + struct.pack("<Q", 0x0102030405060708)
    xpage_pc = text_va + len(code)
    code += b"\x48\x89\x83\xfc\x0f\x00\x00"  # 7 bytes
    code += b"\x48\x89\xd8\x48\x83\xc4\x38\xc3"
    assert len(code) <= handler_off
    code += b"\x90" * (handler_off - len(code))
    # VEH: if Context->Rip == loop_va -> Rip += 6; else Rip += 7; return -1
    code += b"\x48\x8b\x41\x08"  # mov rax, [rcx+8]
    code += b"\x48\xba" + struct.pack("<Q", loop_va)
    code += b"\x48\x39\x90\xf8\x00\x00\x00"  # cmp [rax+0xF8], rdx
    code += b"\x75\x0a"  # jne +10 (8B add + 2B jmp)
    code += b"\x48\x83\x80\xf8\x00\x00\x00\x06"  # add qword ptr [rax+0xF8], 6
    code += b"\xeb\x08"  # jmp +8
    code += b"\x48\x83\x80\xf8\x00\x00\x00\x07"  # add qword ptr [rax+0xF8], 7
    code += b"\xb8\xff\xff\xff\xff\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "loop_fault.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    t1 = proj.record_ttd(text_va, win32_env=True, checkpoint_interval=1, max_insns=5000)
    t2 = proj.record_ttd(text_va, win32_env=True, checkpoint_interval=1000, max_insns=5000)
    assert t1.halted_cleanly and t2.halted_cleanly
    ptr = t1.regs_at(t1.total_steps)["rax"]
    # Iter 2's skipped store at [ptr+0x1000] MUST NOT replay iter 1's stale 0x11111111!
    assert t1.read_mem(ptr + 0x1000, 4, step=t1.total_steps) == struct.pack("<I", 0xDEADBEEF)
    assert t2.read_mem(ptr + 0x1000, 4, step=t2.total_steps) == struct.pack("<I", 0xDEADBEEF)
    # Cross-page partial write at [ptr+0xffc] preserves exact non-zero old_value (0x99887766) and new_value (0x05060708).
    assert t1.read_mem(ptr + 0xFFC, 4, step=t1.total_steps) == struct.pack("<I", 0x05060708)
    assert t2.read_mem(ptr + 0xFFC, 4, step=t2.total_steps) == struct.pack("<I", 0x05060708)
    lw = t2.last_write(ptr + 0xFFC, size=4, before_step=t2.total_steps)
    assert lw is not None
    assert lw.pc == xpage_pc
    assert lw.old_value == 0x99887766
    assert lw.new_value == 0x05060708


def test_ttd_fork_slot_isolation_unbroken_cycle_and_clear_hooks(tmp_path: Path) -> None:
    """Regression: GC of cyclic parent does not wipe child's cloned hook slot, and pc_hooks=[] clears inherited hooks."""
    import gc
    import weakref

    image_base = 0x140000000
    code_va = 0x140001000
    helper_va = 0x140001040

    code = bytearray()
    rel = (helper_va - (code_va + 5)) & 0xFFFFFFFF
    code += b"\xe8" + struct.pack("<I", rel)
    code += b"\x48\x01\xc8\xc3"
    code += b"\x90" * (0x40 - len(code))
    code += b"\x48\x89\xc8\xc3"  # unhooked helper: rax = rcx

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(code), tmp_path / "ws")

    # 1) Unbroken cycle on a TtdSession is collected cleanly by CPython GC.
    def _make_cyclic_session() -> Any:
        holder: Dict[str, Any] = {}

        def _cycle_hook(ctx: Any) -> None:
            _ = holder.get("parent")
            ctx.return_from_call(0x1000)

        t_cyc = proj.record_ttd(code_va, regs={"rcx": 5}, pc_hooks={helper_va: _cycle_hook})
        holder["parent"] = t_cyc  # Unbroken reference cycle: t_cyc -> _cycle_hook -> holder -> t_cyc
        assert t_cyc.regs_at(t_cyc.total_steps)["rax"] == 0x1005
        return weakref.ref(t_cyc._handle)

    wref_cyc = _make_cyclic_session()
    gc.collect()
    assert wref_cyc() is None

    # 2) Parent and fork own independent cloned PyCallbackSlots, so collecting a cyclic parent
    #    (while keeping a sibling hook alive on f1 or t2) never wipes the live child's slot!
    def _shared_hook(ctx: Any) -> None:
        ctx.return_from_call(0x1000)

    def _make_parent_and_fork() -> Tuple[Any, TtdSession]:
        holder: Dict[str, Any] = {}
        shared_spec = PcHookSpec.from_callback(helper_va, _shared_hook)

        def _cycle_only(ctx: Any) -> None:
            _ = holder.get("parent")

        t1 = proj.record_ttd(
            code_va,
            regs={"rcx": 5},
            pc_hooks=[shared_spec, PcHookSpec.from_callback(code_va + 5, _cycle_only)],
        )
        holder["parent"] = t1  # Unbroken cycle on t1 via _cycle_only
        # Fork inherits shared_spec only (or via separate PcHookSpec clone) without referencing holder.
        f1 = t1.fork_at(0, regs={"rcx": 7}, pc_hooks=[shared_spec])
        assert f1.regs_at(f1.total_steps)["rax"] == 0x1007
        return weakref.ref(t1._handle), f1

    wref_t1, f1 = _make_parent_and_fork()
    gc.collect()
    assert wref_t1() is None

    # Child f1 still has a working cloned slot across further fork_at(pc_hooks=None)!
    f2 = f1.fork_at(0, regs={"rcx": 9})
    assert f2.halted_cleanly, f2.error
    assert f2.regs_at(f2.total_steps)["rax"] == 0x1009

    # Explicit empty pc_hooks=[] or {} clears inherited hooks so unhooked helper returns rcx (9 + 9 = 18).
    f3 = f1.fork_at(0, regs={"rcx": 9}, pc_hooks=[])
    assert f3.halted_cleanly, f3.error
    assert f3.regs_at(f3.total_steps)["rax"] == 18
    f4 = f1.fork_at(0, regs={"rcx": 11}, pc_hooks={})
    assert f4.halted_cleanly, f4.error
    assert f4.regs_at(f4.total_steps)["rax"] == 22


def test_ttd_snapshot_unmapped_page_not_ghosted_after_virtual_free(tmp_path: Path) -> None:
    """Regression: VirtualFree after fork_at does not leave freed pages ghosting in snapshot_at()."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["VirtualAlloc", "VirtualFree"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x100, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    code = bytearray()
    code += b"\x48\x83\xec\x28"
    code += b"\x31\xc9\xba\x00\x10\x00\x00\x41\xb8\x00\x30\x00\x00\x41\xb9\x04\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualAlloc"])
    code += b"\x48\x89\xc3"  # mov rbx, rax
    code += b"\xc7\x03\x78\x56\x34\x12"  # mov dword ptr [rbx], 0x12345678
    after_alloc_pc = text_va + len(code)
    code += b"\x48\x89\xd9\x31\xd2\x41\xb8\x00\x80\x00\x00"  # VirtualFree(rbx, 0, MEM_RELEASE=0x8000)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["VirtualFree"])
    code += b"\x48\x89\xd8\x48\x83\xc4\x28\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "vfree_ghost.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    ttd = proj.record_ttd(text_va, win32_env=True, max_insns=5000)
    assert ttd.halted_cleanly, ttd.error
    ptr = ttd.regs_at(ttd.total_steps)["rax"]
    after_alloc_step = ttd.pc_hits(after_alloc_pc)[0].step
    assert ttd.snapshot_at(after_alloc_step).read_mem(ptr, 4) == struct.pack("<I", 0x12345678)

    # Fork from after_alloc_step (so child's base_overlay includes the allocated page), then child frees it.
    child = ttd.fork_at(after_alloc_step)
    assert child.halted_cleanly, child.error
    assert child.read_mem(ptr, 4, step=child.total_steps) is None
    assert child.snapshot_at(child.total_steps).read_mem(ptr, 4) is None


def test_ttd_fork_inside_active_veh_handler(tmp_path: Path) -> None:
    """Regression: fork_at() while inside an active VEH handler returns cleanly via trampoline."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["AddVectoredExceptionHandler"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x100, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    handler_off = 0x60
    handler_va = text_va + handler_off
    code = bytearray()
    code += b"\x48\x83\xec\x28"
    code += b"\xb9\x01\x00\x00\x00"
    code += b"\x48\x8d\x15" + _rip_rel(text_va + len(code), 7, handler_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["AddVectoredExceptionHandler"])
    code += b"\xcc"  # int3
    code += b"\x48\x83\xc4\x28\xc3"
    code += b"\x90" * (handler_off - len(code))
    # VEH: Context->Rax = live rbx + 0x50; Context->Rip += 1; return -1
    code += b"\x48\x8b\x41\x08"  # mov rax, [rcx+8]
    veh_mid_pc = text_va + len(code)
    code += b"\x48\x8d\x53\x50"  # lea rdx, [rbx+0x50]
    code += b"\x48\x89\x50\x78"  # mov [rax+0x78], rdx
    code += b"\x48\x83\x80\xf8\x00\x00\x00\x01"
    code += b"\xb8\xff\xff\xff\xff\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "fork_veh.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    ttd = proj.record_ttd(text_va, regs={"rbx": 0x100}, win32_env=True, max_insns=5000)
    assert ttd.halted_cleanly, ttd.error
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x150

    veh_step = ttd.pc_hits(veh_mid_pc)[0].step
    forked = ttd.fork_at(veh_step, regs={"rbx": 0x300})
    assert forked.halted_cleanly, forked.error
    assert forked.regs_at(forked.total_steps)["rax"] == 0x350


def test_ttd_fork_preserves_open_virtual_file_handle(tmp_path: Path) -> None:
    """Regression: open CreateFileA handles and file contents survive TtdSession.fork_at()."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["CreateFileA", "ReadFile", "CloseHandle"]}
    path_bytes = b"C:\\secret.txt\x00"
    _, text_va, data_va, iat = _build_pe64_with_imports(b"\x90" * 0x140, imports, path_bytes, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    read_buf_va = data_va + 0x40
    nread_va = data_va + 0x80
    code = bytearray()
    code += b"\x48\x83\xec\x48"
    # CreateFileA(data_va, GENERIC_READ, 0, NULL, OPEN_EXISTING=3, 0, NULL)
    code += b"\x48\xb9" + struct.pack("<Q", data_va)
    code += b"\xba\x00\x00\x00\x80"
    code += b"\x45\x31\xc0\x45\x31\xc9"
    code += b"\x48\xc7\x44\x24\x20\x03\x00\x00\x00"
    code += b"\x48\xc7\x44\x24\x28\x00\x00\x00\x00"
    code += b"\x48\xc7\x44\x24\x30\x00\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["CreateFileA"])
    code += b"\x48\x89\xc3"  # mov rbx, rax (file handle)
    after_open_pc = text_va + len(code)
    # ReadFile(rbx, read_buf_va, 4, nread_va, NULL)
    code += b"\x48\x89\xd9"
    code += b"\x48\xba" + struct.pack("<Q", read_buf_va)
    code += b"\x41\xb8\x04\x00\x00\x00"
    code += b"\x49\xb9" + struct.pack("<Q", nread_va)
    code += b"\x48\xc7\x44\x24\x20\x00\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["ReadFile"])
    code += b"\x48\x89\xd9"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["CloseHandle"])
    code += b"\x48\xb8" + struct.pack("<Q", read_buf_va)
    code += b"\x8b\x00"  # mov eax, [read_buf_va]
    code += b"\x48\x83\xc4\x48\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, path_bytes, image_base=image_base)
    pe_path = tmp_path / "fork_vfile.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    cfg = Win32EnvConfig(virtual_files={"C:\\secret.txt": b"FLAG1234"})
    ttd = proj.record_ttd(text_va, win32_env=cfg, max_insns=5000)
    assert ttd.halted_cleanly, ttd.error
    expected = struct.unpack("<I", b"FLAG")[0]
    assert ttd.regs_at(ttd.total_steps)["rax"] == expected

    after_open_step = ttd.pc_hits(after_open_pc)[0].step
    forked = ttd.fork_at(after_open_step)
    assert forked.halted_cleanly, forked.error
    assert forked.regs_at(forked.total_steps)["rax"] == expected


def test_win32_env_pc_hook_override_and_observer_coalescing_in_lift_slice(tmp_path: Path) -> None:
    """Regression: user pc_hook overrides Win32Env identically in emulate & TTD, and observer hooks coalesce in lift_slice."""
    image_base = 0x140000000
    imports = {"kernel32.dll": ["GetCurrentProcessId"]}
    _, text_va, _, iat = _build_pe64_with_imports(b"\x90" * 0x80, imports, image_base=image_base)

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    # sub rsp, 0x28; rdtsc; mov rbx, rax; call [iat(GetCurrentProcessId)]; add rax, rbx; add rax, rsi; add rsp, 0x28; ret
    code = bytearray()
    code += b"\x48\x83\xec\x28"
    rdtsc_va = text_va + len(code)
    code += b"\x0f\x31"  # rdtsc
    code += b"\x48\x89\xc3"  # mov rbx, rax
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["GetCurrentProcessId"])
    code += b"\x48\x01\xd8"  # add rax, rbx
    code += b"\x48\x01\xf0"  # add rax, rsi
    code += b"\x48\x83\xc4\x28\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(bytes(code), imports, image_base=image_base)
    pe_path = tmp_path / "hook_override.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)
    stub_va = proj.imports[0]["stub_va"]

    # 1) Redirecting user pc_hook at IAT stub_va overrides Win32Env identically in emulate() and record_ttd().
    override = PcHookSpec.return_const(stub_va, 0x1337)
    emu = proj.emulate(text_va, regs={"rsi": 5}, win32_env=True, pc_hooks=[override])
    ttd = proj.record_ttd(
        text_va,
        regs={"rsi": 5},
        win32_env=True,
        pc_hooks=[override],
        concrete_tsc_base=0x10000,
    )
    assert emu.halted_cleanly and ttd.halted_cleanly
    assert len(emu.api_calls) == 0 and len(ttd.api_calls) == 0
    # `rdtsc` executes at step 1 (after `sub rsp, 0x28`), so TSC = base + 1 * default_stride (100).
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x10000 + 100 + 0x1337 + 5

    # 2) Observer (non-redirecting) pc_hooks at BOTH rdtsc_va and IAT stub_va coalesce cleanly in lift_slice()!
    observed: List[Tuple[int, int]] = []

    def _obs(ctx: Any) -> None:
        observed.append((int(ctx.pc), int(ctx.step)))

    cfg = Win32EnvConfig(process_id=0x2222)
    ttd_obs = proj.record_ttd(
        text_va,
        regs={"rsi": 10},
        win32_env=cfg,
        pc_hooks={rdtsc_va: _obs, stub_va: _obs},
        concrete_tsc_base=0x20000,
    )
    assert ttd_obs.halted_cleanly, ttd_obs.error
    assert observed == [(rdtsc_va, 1), (stub_va, 4)]
    assert ttd_obs.regs_at(ttd_obs.total_steps)["rax"] == 0x20000 + 100 + 0x2222 + 10

    slice_res = ttd_obs.lift_slice(
        0,
        ttd_obs.total_steps - 1,
        injects=[InjectSpec.reg("x", "rsi", 64)],
        captures=[CaptureSpec.reg("out", "rax", 64)],
        allow_tainted_hook_inputs=True,
    )
    assert slice_res.ok, slice_res.error
    assert slice_res.concrete_outputs["out"] == 0x20000 + 100 + 0x2222 + 10
    ev = slice_res.eval_concrete([0x40])
    assert ev.ok and ev.outputs == [0x20000 + 100 + 0x2222 + 0x40]


def test_kuser_shared_data_nt_system_root_and_fork_continuity(tmp_path: Path) -> None:
    """Regression: KUSER_SHARED_DATA.NtSystemRoot (+0x30) is UTF-16LE C:\\Windows, and fork_at clears parent BPs & keeps TSC/MXCSR."""
    image_base = 0x140000000
    code_va = 0x140001000
    scratch_va = 0x140002000

    #   mov r10, scratch_va
    #   mov dword ptr [r10], 0x3F80        ; custom MXCSR rounding/mask bits
    #   ldmxcsr dword ptr [r10]
    #   rdtsc                              ; step 3 -> tsc0
    #   mov rbx, rax
    #   bp_va:
    #   rdtsc                              ; step 5 -> tsc1 (must stay monotonic across fork_at!)
    #   sub rax, rbx                       ; delta = 2 * stride
    #   stmxcsr dword ptr [r10 + 4]
    #   mov ecx, dword ptr [r10 + 4]       ; verify MXCSR survived fork_at
    #   ret
    code = bytearray()
    code += b"\x49\xba" + struct.pack("<Q", scratch_va)
    code += b"\x41\xc7\x02\x80\x3f\x00\x00"  # mov dword ptr [r10], 0x3F80
    code += b"\x41\x0f\xae\x12"  # ldmxcsr [r10]
    code += b"\x0f\x31"  # rdtsc (step 3)
    code += b"\x48\x89\xc3"  # mov rbx, rax
    bp_va = code_va + len(code)
    code += b"\x0f\x31"  # rdtsc (step 5)
    code += b"\x48\x29\xd8"  # sub rax, rbx
    code += b"\x41\x0f\xae\x5a\x04"  # stmxcsr [r10+4]
    code += b"\x41\x8b\x4a\x04"  # mov ecx, [r10+4]
    code += b"\xc3"

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(code), tmp_path / "ws")
    ov = proj.overlay.clone()
    ov.add_mutable(scratch_va, b"\x00" * 0x100, label="scratch")

    # 1) Stop parent at bp_va via break_on_pcs, check KUSER_SHARED_DATA.NtSystemRoot (+0x30).
    ttd = proj.record_ttd(
        code_va,
        overlay=ov,
        break_on_pcs=[bp_va],
        concrete_tsc_base=0x10000,
        concrete_tsc_stride=50,
    )
    assert ttd.halted_cleanly and ttd.stop_reason == "breakpoint"
    nt_sys_root = ttd.read_mem(0x7FFE0030, 22, step=0)
    assert nt_sys_root == "C:\\Windows\x00".encode("utf-16-le")

    # 2) Fork from the breakpoint step: child MUST NOT stop at parent's break_on_pcs,
    #    MUST preserve MXCSR (0x3F80), and MUST keep RDTSC strictly monotonic (delta == 2 * 50 = 100)!
    child = ttd.fork_at(ttd.total_steps)
    assert child.halted_cleanly, child.error
    assert child.stop_reason == "ret"
    final_regs = child.regs_at(child.total_steps)
    assert final_regs["rax"] == 100
    assert (final_regs["rcx"] & 0xFFFF) == 0x3F80


def test_ttd_block_fast_query_rep_smc_and_throughput(tmp_path: Path) -> None:
    """Verify UC_HOOK_BLOCK fast query path matches exact steps on mid-TB ops, rep stosb, SMC, and 2M-step loops."""
    import time

    image_base = 0x140000000
    code_va = 0x140001000
    buf_va = 0x140002000
    smc_page_va = 0x140003000

    # 1) Multi-instruction TB + rep stosb + cross-page SMC (executes smc_page_va once so it is cached,
    #    then patches its imm32 from code_va and executes smc_page_va a second time!).
    # smc_page_va:
    #   mov eax, 0x12345678                  (5B)   <- patched to 0x42424242 before 2nd call
    #   mov dword ptr [r10 + 4], eax         (4B)
    #   ret                                  (1B)
    smc_code = b"\xb8" + struct.pack("<I", 0x12345678) + b"\x41\x89\x42\x04\xc3"
    post_smc_write_pc = smc_page_va + 5

    code = bytearray()
    code += b"\x49\xba" + struct.pack("<Q", buf_va)
    mid_write_pc = code_va + len(code)
    code += b"\x41\xc7\x02" + struct.pack("<I", 0x11111111)
    mid_read_pc = code_va + len(code)
    code += b"\x41\x8b\x02"
    code += b"\x4c\x89\xd7"  # mov rdi, r10
    code += b"\x48\x83\xc7\x10"  # add rdi, 0x10
    code += b"\xb9\x04\x00\x00\x00"  # mov ecx, 4
    code += b"\xb0\x5a"  # mov al, 0x5A
    rep_pc = code_va + len(code)
    code += b"\xf3\xaa"  # rep stosb
    code += b"\x49\xbb" + struct.pack("<Q", smc_page_va)
    code += b"\x41\xff\xd3"  # call r11 (1st call -> writes 0x12345678)
    code += b"\x41\xc7\x43\x01" + struct.pack("<I", 0x42424242)  # SMC patch smc_page_va+1
    code += b"\x41\xff\xd3"  # call r11 (2nd call -> writes 0x42424242)
    code += b"\xc3"

    proj = karyo.from_raw_code("x86_64", image_base, code_va, bytes(code), tmp_path / "ws_smc")
    ov = proj.overlay.clone()
    ov.add_mutable(buf_va, b"\x00" * 0x100, label="buf")
    ov.add_mutable(smc_page_va, smc_code.ljust(0x100, b"\x90"), label="smc_page")

    ttd = proj.record_ttd(
        code_va,
        overlay=ov,
        protect_ranges=[(smc_page_va, 0x1000, "rwx")],
        checkpoint_interval=4,
        index_reads=True,
    )
    assert ttd.halted_cleanly, ttd.error
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x42424242

    # Check mid-TB write/read exact step & PC fidelity against seek/regs_at!
    w1 = ttd.write_history(buf_va, size=4)
    assert len(w1) == 1 and w1[0].pc == mid_write_pc and w1[0].new_value == 0x11111111
    assert ttd.regs_at(w1[0].step)["rip"] == mid_write_pc

    r1 = ttd.read_history(buf_va, size=4)
    assert len(r1) == 1 and r1[0].pc == mid_read_pc and r1[0].new_value == 0x11111111
    assert ttd.regs_at(r1[0].step)["rip"] == mid_read_pc

    # Check rep stosb 4 byte writes have strictly increasing exact step numbers matching regs_at!
    rep_w = ttd.write_history(buf_va + 0x10, size=4)
    assert len(rep_w) == 4
    assert [ev.addr for ev in rep_w] == [buf_va + 0x10 + i for i in range(4)]
    assert [ev.step for ev in rep_w] == sorted({ev.step for ev in rep_w})
    for ev in rep_w:
        assert ev.pc == rep_pc
        assert ttd.regs_at(ev.step)["rip"] == rep_pc

    # Check both pre-SMC and post-SMC writes + pc_hits on smc_page_va!
    w_all = ttd.write_history(buf_va + 4, size=4)
    assert len(w_all) == 2
    assert [ev.new_value for ev in w_all] == [0x12345678, 0x42424242]
    w2 = ttd.last_write(buf_va + 4, size=4, before_step=ttd.total_steps)
    assert w2 is not None and w2.pc == post_smc_write_pc and w2.new_value == 0x42424242
    assert ttd.regs_at(w2.step)["rip"] == post_smc_write_pc
    smc_hits = ttd.pc_hits(smc_page_va)
    assert len(smc_hits) == 2
    for sh in smc_hits:
        assert ttd.regs_at(sh.step)["rip"] == smc_page_va

    # 2) Throughput & multi-interval accuracy on a ~2,000,000-step loop (non-SMC fast path).
    loop_code = bytearray()
    loop_code += b"\x49\xba" + struct.pack("<Q", buf_va)
    loop_code += b"\xb9" + struct.pack("<I", 500_000)  # mov ecx, 500_000 (~2M insns: 4 insns/iter)
    loop_code += b"\x31\xc0"  # xor eax, eax
    loop_head_va = code_va + len(loop_code)
    loop_code += b"\x83\xc0\x01"  # add eax, 1
    loop_code += b"\x41\x89\x02"  # mov [r10], eax (hot write every iter on same page)
    loop_code += b"\xff\xc9"  # dec ecx
    loop_code += b"\x75\xf6"  # jnz loop_head (-10)
    final_write_pc = code_va + len(loop_code)
    loop_code += b"\x41\x89\x42\x08"  # mov [r10+8], eax
    loop_code += b"\xc3"

    proj2 = karyo.from_raw_code("x86_64", image_base, code_va, bytes(loop_code), tmp_path / "ws_perf")
    ov2 = proj2.overlay.clone()
    ov2.add_mutable(buf_va, b"\x00" * 0x100, label="buf")

    t0 = time.monotonic()
    ttd2 = proj2.record_ttd(code_va, overlay=ov2, checkpoint_interval=100_000, max_insns=3_000_000)
    t_rec = time.monotonic() - t0
    assert ttd2.halted_cleanly and ttd2.total_steps > 2_000_000

    t1 = time.monotonic()
    lw_final = ttd2.last_write(buf_va + 8, size=4)
    hits_final = ttd2.pc_hits(final_write_pc)
    t_qry = time.monotonic() - t1
    assert lw_final is not None and lw_final.pc == final_write_pc and lw_final.new_value == 500_000
    assert len(hits_final) == 1 and hits_final[0].step == lw_final.step
    assert ttd2.regs_at(lw_final.step)["rip"] == final_write_pc
    # Full-trace pc_hits scan across all 20 intervals (2M steps) must stay fast (< 5s even under load).
    t2 = time.monotonic()
    all_loop_hits = ttd2.pc_hits(loop_head_va, limit=10)
    t_scan = time.monotonic() - t2
    assert len(all_loop_hits) == 10
    assert all_loop_hits[0].step == 3
    assert all_loop_hits[1].step == 7
    assert t_qry < 5.0 and t_scan < 5.0 and t_rec < 15.0


def test_win32_env_nt_query_anti_debug_and_ttd_direct_find_bytes(tmp_path: Path) -> None:
    """Verify Nt*/Zw* anti-debug shims (Process/Thread/System/Close/SetInfo/Version) and direct find_bytes."""
    image_base = 0x140000000
    imports = {
        "ntdll.dll": [
            "NtQueryInformationProcess",
            "NtQueryInformationThread",
            "NtQuerySystemInformation",
            "ZwClose",
            "NtSetInformationThread",
            "RtlGetVersion",
        ],
        "kernel32.dll": ["IsProcessorFeaturePresent"],
    }
    _, text_va, data_va, iat = _build_pe64_with_imports(
        b"\x90" * 0x200, imports, b"NEEDLE_DATA_1234", image_base=image_base
    )

    def _rip_rel(cur_va: int, insn_len: int, target_va: int) -> bytes:
        return struct.pack("<i", target_va - (cur_va + insn_len))

    out_buf = data_va + 0x40
    rlen_va = data_va + 0x140
    code = bytearray()
    code += b"\x48\x83\xec\x38"
    # 1) NtQueryInformationProcess(-1, 0xFFFF, out_buf, 8, rlen_va) -> STATUS_INVALID_INFO_CLASS (0xC0000003) -> r12d
    code += b"\x48\xc7\xc1\xff\xff\xff\xff"
    code += b"\xba\xff\xff\x00\x00"
    code += b"\x49\xb8" + struct.pack("<Q", out_buf)
    code += b"\x41\xb9\x08\x00\x00\x00"
    code += b"\x48\xb8" + struct.pack("<Q", rlen_va)
    code += b"\x48\x89\x44\x24\x20"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["NtQueryInformationProcess"])
    code += b"\x41\x89\xc4"  # mov r12d, eax
    # 2) NtQueryInformationThread(-2, 9 (StartAddr), out_buf, 8, rlen_va) -> [out_buf] == entry_point
    code += b"\x48\xc7\xc1\xfe\xff\xff\xff"
    code += b"\xba\x09\x00\x00\x00"
    code += b"\x49\xb8" + struct.pack("<Q", out_buf)
    code += b"\x41\xb9\x08\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["NtQueryInformationThread"])
    code += b"\x48\xb8" + struct.pack("<Q", out_buf)
    code += b"\x4c\x8b\x28"  # mov r13, [out_buf]
    # 3) NtQuerySystemInformation(35 (KernelDebugger), out_buf+0x10, 2, rlen_va) -> {0, 1}
    code += b"\xb9\x23\x00\x00\x00"
    code += b"\x48\xba" + struct.pack("<Q", out_buf + 0x10)
    code += b"\x41\xb8\x02\x00\x00\x00"
    code += b"\x49\xb9" + struct.pack("<Q", rlen_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["NtQuerySystemInformation"])
    # 4) NtQuerySystemInformation(73 (CodeIntegrity), out_buf+0x20, 8, rlen_va) -> {8, 1}
    code += b"\xb9\x49\x00\x00\x00"
    code += b"\x48\xba" + struct.pack("<Q", out_buf + 0x20)
    code += b"\x41\xb8\x08\x00\x00\x00"
    code += b"\x49\xb9" + struct.pack("<Q", rlen_va)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["NtQuerySystemInformation"])
    # 5) ZwClose(0xDEADBEEF) -> STATUS_INVALID_HANDLE (0xC0000008) -> r14d
    code += b"\xb9\xef\xbe\xad\xde"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["ZwClose"])
    code += b"\x41\x89\xc6"  # mov r14d, eax
    # 6) NtSetInformationThread(-2, 17, 1, 4) -> STATUS_INFO_LENGTH_MISMATCH (0xC0000004) -> r15d
    code += b"\x48\xc7\xc1\xfe\xff\xff\xff\xba\x11\x00\x00\x00\x41\xb8\x01\x00\x00\x00\x41\xb9\x04\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["NtSetInformationThread"])
    code += b"\x41\x89\xc7"  # mov r15d, eax
    # 7) RtlGetVersion(out_buf+0x40) + IsProcessorFeaturePresent(28 = PF_RDRAND) -> ebx
    code += b"\x48\xb9" + struct.pack("<Q", out_buf + 0x40)
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["RtlGetVersion"])
    code += b"\xb9\x1c\x00\x00\x00"
    code += b"\xff\x15" + _rip_rel(text_va + len(code), 6, iat["IsProcessorFeaturePresent"])
    code += b"\x89\xc3"  # mov ebx, eax
    code += b"\x44\x89\xe0\x48\x83\xc4\x38\xc3"

    pe_bytes, _, _, _ = _build_pe64_with_imports(
        bytes(code), imports, b"NEEDLE_DATA_1234", image_base=image_base
    )
    pe_path = tmp_path / "nt_queries.exe"
    pe_path.write_bytes(pe_bytes)
    proj = karyo.create(str(pe_path), str(tmp_path / "ws"), discover_functions=False)

    ttd = proj.record_ttd(text_va, win32_env=True, max_insns=5000)
    assert ttd.halted_cleanly, ttd.error
    regs = ttd.regs_at(ttd.total_steps)
    assert (regs["rax"] & 0xFFFFFFFF) == 0xC0000003
    assert regs["r13"] == text_va
    assert (regs["r14"] & 0xFFFFFFFF) == 0xC0000008
    assert (regs["r15"] & 0xFFFFFFFF) == 0xC0000004
    assert regs["rbx"] == 1
    assert ttd.read_mem(out_buf + 0x10, 2, step=ttd.total_steps) == b"\x00\x01"
    assert ttd.read_mem(out_buf + 0x20, 8, step=ttd.total_steps) == struct.pack("<II", 8, 1)
    assert ttd.read_mem(out_buf + 0x44, 16, step=ttd.total_steps) == struct.pack("<IIII", 10, 0, 19045, 2)

    # Direct range-clipped find_bytes & find_pattern without full snapshot copy.
    assert ttd.find_bytes(b"NEEDLE_DATA_1234", step=0, start_va=data_va, end_va=data_va + 0x100) == [data_va]
    assert ttd.find_bytes(b"NEEDLE_DATA_1234", step=0, start_va=text_va, end_va=text_va + 0x100) == []
    assert ttd.find_pattern("4E 45 ?? 44 4C 45", step=0, start_va=data_va, end_va=data_va + 0x100) == [data_va]


def test_pc_hook_context_step_parity_across_all_modes(tmp_path: Path) -> None:
    """Regression: PcHookContext.step reports identical 0-indexed step across emulate, TTD, and TraceLifter."""
    image_base = 0x140000000
    code_va = 0x140001000
    proj = karyo.from_raw_code("x86_64", image_base, code_va, b"\x90\x90\xc3", tmp_path / "ws")

    def _run_and_collect(fn_call: Any) -> List[int]:
        seen: List[int] = []

        def _hook(ctx: Any) -> None:
            seen.append(int(ctx.step))

        fn_call({code_va + 1: _hook})
        return seen

    assert _run_and_collect(lambda h: proj.emulate(code_va, record_trace=True, pc_hooks=h)) == [1]
    assert _run_and_collect(lambda h: proj.emulate(code_va, record_trace=False, pc_hooks=h)) == [1]
    assert _run_and_collect(lambda h: proj.record_ttd(code_va, pc_hooks=h)) == [1]
    snap = proj.capture_trace_snapshot(code_va, max_insns=0)
    assert _run_and_collect(
        lambda h: proj.trace_observe(snap, karyo.TraceStopSpec(max_steps=3), pc_hooks=h)
    ) == [1]


def test_pc_hook_return_from_call_with_stop_updates_entry_pc(tmp_path: Path) -> None:
    """Regression: return_from_call() followed by stop() updates entry_pc to the popped return address."""
    image_base = 0x140000000
    code_va = 0x140001000
    call_code = b"\xe8\x01\x00\x00\x00\xc3\xc3"
    ret_pc = code_va + 5
    callee_pc = code_va + 6
    proj = karyo.from_raw_code("x86_64", image_base, code_va, call_code, tmp_path / "ws_retstop")

    def _ret_and_stop(ctx: Any) -> None:
        ctx.return_from_call(0x777)
        ctx.stop()

    snap = proj.capture_trace_snapshot(code_va, pc_hooks={callee_pc: _ret_and_stop})
    assert snap.entry_pc == ret_pc
    assert snap.reg("rax") == 0x777

    ttd = proj.record_ttd(code_va, pc_hooks={callee_pc: _ret_and_stop})
    assert ttd.halted_cleanly, ttd.error
    assert ttd.regs_at(ttd.total_steps)["rip"] == ret_pc
    assert ttd.regs_at(ttd.total_steps)["rax"] == 0x777

    snap0 = proj.capture_trace_snapshot(code_va, max_insns=0)
    obs = proj.trace_observe(snap0, karyo.TraceStopSpec(max_steps=10), pc_hooks={callee_pc: _ret_and_stop})
    assert obs.stop_reason == "hook_stop", obs.error
    assert obs.final_pc == ret_pc
    assert obs.final_regs["rip"] == ret_pc
    assert obs.final_regs["rax"] == 0x777

    oracle = proj.concrete_oracle(snap0, pc_hooks={callee_pc: _ret_and_stop})
    oracle.advance_to(karyo.TraceStopSpec(max_steps=10))
    assert oracle.entry_pc == ret_pc
    assert oracle.snapshot().entry_pc == ret_pc
    assert oracle.snapshot().reg("rax") == 0x777

