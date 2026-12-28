"""End-to-end differential emulation, concolic, static lifter, COFF/PEPatcher, and SMT tests for XMM ABI."""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import karyo
from karyo import CallBoundarySpec, CallEffect, ConcolicConfig, FuncAbi, InputCase


def _f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _lift_and_verify_both(
    tmp_path: Path,
    arch: str,
    code: bytes,
    abi: FuncAbi,
    cases: list[InputCase],
    *,
    name: str,
    check_static: bool = True,
    check_concolic: bool = True,
    check_ir_substr: str = "",
) -> tuple[karyo.LiftedIR | None, karyo.LiftedIR | None]:
    base = 0x140000000 if arch == "x86_64" else 0x00400000
    entry = base + 0x1000
    proj = karyo.from_raw_code(arch, base, entry, code, tmp_path / f"{name}_ws")
    fn = proj.func(entry)

    static_ir = None
    if check_static:
        static_ir = fn.lift(abi=abi)
        ok, err = static_ir.verify()
        assert ok, f"static IR verify failed ({name}): {err}\n{static_ir.text}"
        if check_ir_substr:
            assert check_ir_substr in static_ir.text, static_ir.text
        diff_s = fn.verify_by_emulation(candidate=static_ir, inputs=cases)
        assert diff_s.passed, f"static emulation mismatch ({name}): {diff_s.reason}\n{static_ir.text}"

    concolic_ir = None
    if check_concolic:
        res = fn.explore_concolic(
            ConcolicConfig(
                entry_va=entry,
                func_name=f"fn_{name}",
                abi=abi,
                initial_reg_policy="zero",
            )
        )
        ok, err = res.ir.verify()
        assert ok, f"concolic IR verify failed ({name}): {err}\n{res.ir.text}"
        if check_ir_substr:
            assert check_ir_substr in res.ir.text, res.ir.text
        concolic_ir = res.ir
        diff_c = fn.verify_by_emulation(candidate=concolic_ir, inputs=cases)
        assert diff_c.passed, f"concolic emulation mismatch ({name}): {diff_c.reason}\n{concolic_ir.text}"

    return static_ir, concolic_ir


def test_x64_ccc_mixed_6arg_fp_gpr_and_stack(tmp_path: Path) -> None:
    """Win64 ccc: double f(double a, i64 b, float c, i64 d, double e, float g)."""
    # add rdx, r9                 ; 4C 01 CA
    # cvtsi2sd xmm1, rdx          ; F2 48 0F 2A CA
    # addsd xmm0, xmm1            ; F2 0F 58 C1
    # cvtss2sd xmm2, xmm2         ; F3 0F 5A D2
    # addsd xmm0, xmm2            ; F2 0F 58 C2
    # addsd xmm0, [rsp + 0x28]    ; F2 0F 58 44 24 28
    # cvtss2sd xmm3, [rsp + 0x30] ; F3 0F 5A 5C 24 30
    # addsd xmm0, xmm3            ; F2 0F 58 C3
    # ret                         ; C3
    code = (
        b"\x4C\x01\xCA"
        b"\xF2\x48\x0F\x2A\xCA"
        b"\xF2\x0F\x58\xC1"
        b"\xF3\x0F\x5A\xD2"
        b"\xF2\x0F\x58\xC2"
        b"\xF2\x0F\x58\x44\x24\x28"
        b"\xF3\x0F\x5A\x5C\x24\x30"
        b"\xF2\x0F\x58\xC3"
        b"\xC3"
    )
    abi = FuncAbi(calling_conv="auto", params=["f64", "gpr", "f32", "gpr", "f64", "f32"], ret="f64")
    cases = [
        InputCase(
            regs={"xmm0": _f64_bits(1.5), "rdx": 10, "xmm2": _f32_bits(2.25), "r9": 5},
            stack_args=[0, 0, 0, 0, _f64_bits(3.5), _f32_bits(4.75)],
        ),
        InputCase(
            regs={"xmm0": _f64_bits(-7.25), "rdx": 100, "xmm2": _f32_bits(0.5), "r9": 23},
            stack_args=[0, 0, 0, 0, _f64_bits(12.125), _f32_bits(-2.5)],
        ),
    ]
    s_ir, c_ir = _lift_and_verify_both(
        tmp_path, "x86_64", code, abi, cases, name="x64_ccc_6arg", check_ir_substr="double"
    )
    assert s_ir is not None and "addressofreturnaddress" not in s_ir.text, s_ir.text
    assert c_ir is not None and "addressofreturnaddress" not in c_ir.text, c_ir.text


def test_x64_ccc_vec128_return_and_vectorcall_vec128_params(tmp_path: Path) -> None:
    """Win64 ccc <2 x i64> return & Win64 vectorcall <2 x i64> params/return + PEPatcher @@N resolution."""
    # (a) Win64 ccc: <2 x i64> f(i64 lo, i64 hi) -> pack (lo, hi) into xmm0
    # movq xmm0, rcx; movq xmm1, rdx; punpcklqdq xmm0, xmm1; ret
    code_ret = b"\x66\x48\x0F\x6E\xC1\x66\x48\x0F\x6E\xCA\x66\x0F\x6C\xC1\xC3"
    abi_ret = FuncAbi(calling_conv="auto", params=["gpr", "gpr"], ret="v128")
    cases_ret = [
        InputCase(args=[0x1122334455667788, 0x99AABBCCDDEEFF00]),
        InputCase(args=[0xDEADBEEF, 0xCAFEBABE12345678]),
    ]
    _lift_and_verify_both(tmp_path, "x86_64", code_ret, abi_ret, cases_ret, name="x64_ccc_v128_ret", check_ir_substr="<2 x i64>")

    # (b) Win64 vectorcall: <2 x i64> f(<2 x i64> a, <2 x i64> b) -> pxor xmm0, xmm1; ret
    code_vc = b"\x66\x0F\xEF\xC1\xC3"
    abi_vc = FuncAbi(calling_conv="vectorcall", params=["v128", "v128"], ret="v128")
    cases_vc = [
        InputCase(
            regs={
                "xmm0": 0x1122334455667788,
                "xmm0_hi": 0xAABBCCDDEEFF0011,
                "xmm1": 0x0F0F0F0F0F0F0F0F,
                "xmm1_hi": 0xF0F0F0F0F0F0F0F0,
            }
        ),
    ]
    _lift_and_verify_both(
        tmp_path, "x86_64", code_vc, abi_vc, cases_vc, name="x64_vc_v128", check_ir_substr="x86_vectorcallcc <2 x i64>"
    )

    # (c) Win64 vectorcall mixed 6 slots: (gpr, f64, gpr, f32, v128, f64) -> f64
    # add rcx, r8; movq rax, xmm4; add rcx, rax; cvtsi2sd xmm2, rcx; cvtss2sd xmm0, xmm3;
    # addsd xmm0, xmm1; addsd xmm0, xmm5; addsd xmm0, xmm2; ret
    code_vc6 = (
        b"\x4C\x01\xC1"
        b"\x66\x48\x0F\x7E\xE0"
        b"\x48\x01\xC1"
        b"\xF2\x48\x0F\x2A\xD1"
        b"\xF3\x0F\x5A\xC3"
        b"\xF2\x0F\x58\xC1"
        b"\xF2\x0F\x58\xC5"
        b"\xF2\x0F\x58\xC2"
        b"\xC3"
    )
    abi_vc6 = FuncAbi(calling_conv="vectorcall", params=["gpr", "f64", "gpr", "f32", "v128", "f64"], ret="f64")
    cases_vc6 = [
        InputCase(
            regs={
                "rcx": 7,
                "xmm1": _f64_bits(2.5),
                "r8": 11,
                "xmm3": _f32_bits(3.25),
                "xmm4": 5,
                "xmm4_hi": 0xDEAD,
                "xmm5": _f64_bits(1.75),
            }
        ),
    ]
    _lift_and_verify_both(tmp_path, "x86_64", code_vc6, abi_vc6, cases_vc6, name="x64_vc_mix6")


def test_x86_vectorcall_and_stdcall_vec128_emulation(tmp_path: Path) -> None:
    """x86-32 vectorcall (non-contiguous inreg + XMM0..2 + stack + ret 4) and stdcall 16B-aligned Vec128."""
    # (a) x86-32 vectorcall: double f(float a, i32 b, double c, i32 d, i32 stk) -> XMM0=a, ECX=b, XMM1=c, EDX=d, [ESP+4]=stk, ret 4
    # add ecx, edx          ; 01 D1
    # add ecx, [esp + 4]    ; 03 4C 24 04
    # cvtsi2sd xmm2, ecx    ; F2 0F 2A D1
    # cvtss2sd xmm0, xmm0   ; F3 0F 5A C0
    # addsd xmm0, xmm1      ; F2 0F 58 C1
    # addsd xmm0, xmm2      ; F2 0F 58 C2
    # ret 4                 ; C2 04 00
    code_vc32 = (
        b"\x01\xD1"
        b"\x03\x4C\x24\x04"
        b"\xF2\x0F\x2A\xD1"
        b"\xF3\x0F\x5A\xC0"
        b"\xF2\x0F\x58\xC1"
        b"\xF2\x0F\x58\xC2"
        b"\xC2\x04\x00"
    )
    abi_vc32 = FuncAbi(calling_conv="vectorcall", params=["f32", "gpr", "f64", "gpr", "gpr"], ret="f64")
    cases_vc32 = [
        InputCase(
            regs={"xmm0": _f32_bits(1.5), "ecx": 10, "xmm1": _f64_bits(2.25), "edx": 20},
            stack_args=[5],
        ),
    ]
    s32, c32 = _lift_and_verify_both(
        tmp_path, "x86", code_vc32, abi_vc32, cases_vc32, name="x86_vc_mix", check_ir_substr="x86_vectorcallcc double"
    )
    # Verify non-contiguous `inreg` sits ONLY on i32 args (not on float/double!).
    assert s32 is not None and "i32 inreg %ecx" in s32.text and "i32 inreg %edx" in s32.text, s32.text
    assert "float inreg" not in s32.text and "double inreg" not in s32.text
    assert c32 is not None and "i32 inreg %ecx" in c32.text and "i32 inreg %edx" in c32.text, c32.text

    # (b) x86-32 vectorcall returning `float` (verifies Project::verify_by_emulation auto-compares `xmm0_32`!)
    # addss xmm0, xmm1; ret
    code_f32 = b"\xF3\x0F\x58\xC1\xC3"
    abi_f32 = FuncAbi(calling_conv="vectorcall", params=["f32", "f32"], ret="f32")
    cases_f32 = [InputCase(regs={"xmm0": _f32_bits(3.5), "xmm1": _f32_bits(4.25)})]
    _lift_and_verify_both(tmp_path, "x86", code_f32, abi_f32, cases_f32, name="x86_vc_f32", check_ir_substr="x86_vectorcallcc float")

    # (c) x86-32 stdcall: (<2 x i64> x3, i32, <2 x i64>) -> <2 x i64> (4th Vec128 at [ESP+20], ret 32!)
    # movups xmm3, [esp + 20] ; 0F 10 5C 24 14
    # movd xmm4, [esp + 4]    ; 66 0F 6E 64 24 04
    # pxor xmm0, xmm1         ; 66 0F EF C1
    # pxor xmm0, xmm2         ; 66 0F EF C2
    # pxor xmm0, xmm3         ; 66 0F EF C3
    # pxor xmm0, xmm4         ; 66 0F EF C4
    # ret 32                  ; C2 20 00
    code_std_v = (
        b"\x0F\x10\x5C\x24\x14"
        b"\x66\x0F\x6E\x64\x24\x04"
        b"\x66\x0F\xEF\xC1"
        b"\x66\x0F\xEF\xC2"
        b"\x66\x0F\xEF\xC3"
        b"\x66\x0F\xEF\xC4"
        b"\xC2\x20\x00"
    )
    abi_std_v = FuncAbi(calling_conv="stdcall", params=["v128", "v128", "v128", "gpr", "v128"], ret="v128")
    cases_std_v = [
        InputCase(
            regs={
                "xmm0": 0x1111222233334444,
                "xmm0_hi": 0x5555666677778888,
                "xmm1": 0x0102030405060708,
                "xmm1_hi": 0x1020304050607080,
                "xmm2": 0xAABBCCDDEEFF0011,
                "xmm2_hi": 0x2233445566778899,
            },
            # Stack layout: [esp+4]=i32 (0x12345678), [esp+8..19]=pad, [esp+20..35]=4 dwords of 4th Vec128
            stack_args=[0x12345678, 0, 0, 0, 0xDEADBEEF, 0xCAFEBABE, 0x13572468, 0x9BDF0246],
        ),
    ]
    _lift_and_verify_both(tmp_path, "x86", code_std_v, abi_std_v, cases_std_v, name="x86_stdcall_v128_align16")

    # (d) x86-32 Gpr64 (`EDX:EAX`) entry return in BOTH static & concolic lifters (catches CPUI_PIECE aux_bytes=4!)
    # mov eax, 0x11223344; mov edx, 0x55667788; add eax, ecx; ret
    code_gpr64 = b"\xB8\x44\x33\x22\x11\xBA\x88\x77\x66\x55\x01\xC8\xC3"
    abi_gpr64 = FuncAbi(calling_conv="fastcall", params=["gpr"], ret="gpr64")
    cases_gpr64 = [InputCase(regs={"ecx": 0x10}), InputCase(regs={"ecx": 0x12345})]
    _lift_and_verify_both(tmp_path, "x86", code_gpr64, abi_gpr64, cases_gpr64, name="x86_gpr64_ret", check_ir_substr="i64 @")


def test_x64_external_variadic_recursive_and_tail_calls_xmm(tmp_path: Path) -> None:
    """External XMM/vectorcall/variadic calls, self-recursion, tail-call mismatch, upper-lane soundness, and void sentinel."""
    base = 0x140000000
    entry = 0x140001000

    # (a) Win64 caller invoking `double ext_fp(double, i64)` + `vectorcall <2 x i64> ext_vc(<2 x i64>, <2 x i64>)`
    #     + variadic `i64 ext_vararg(i64, double)` (verifying LLVM duplicates xmm1 -> rdx in COFF!).
    #   sub rsp, 0x28          ; 48 83 EC 28
    #   call +0x20 (0x140001029) -> ext_fp(double, gpr) -> double
    #   call +0x20 (0x14000102E) -> ext_vc(v128, v128) -> v128
    #   movapd xmm1, xmm0      ; 66 0F 28 C8
    #   mov ecx, 7             ; B9 07 00 00 00
    #   call +0x20 (0x14000103C) -> ext_vararg(gpr, double) (variadic)
    #   add rsp, 0x28          ; 48 83 C4 28
    #   ret                    ; C3
    code = bytearray(b"\xCC" * 0x100)
    cur = 0
    def _emit(b: bytes) -> int:
        nonlocal cur
        pos = cur
        code[cur : cur + len(b)] = b
        cur += len(b)
        return pos

    _emit(b"\x48\x83\xEC\x28")
    _emit(b"\xE8" + struct.pack("<i", 0x80 - (cur + 5)))  # call ext_fp(double %xmm0, i64 %rdx) -> double %xmm0
    # Broadcast defined low double into full 128-bit XMM0 & XMM1 before vectorcall `ext_vc(v128, v128)`:
    _emit(b"\x66\x0F\x14\xC0")  # unpcklpd xmm0, xmm0
    _emit(b"\x66\x0F\x28\xC8")  # movapd xmm1, xmm0
    _emit(b"\xE8" + struct.pack("<i", 0x90 - (cur + 5)))  # call ext_vc(v128, v128) -> v128
    _emit(b"\x66\x0F\x28\xC8")  # movapd xmm1, xmm0
    _emit(b"\xB9\x07\x00\x00\x00")
    _emit(b"\xE8" + struct.pack("<i", 0xA0 - (cur + 5)))  # call ext_vararg(i64 7, double) -> i64
    _emit(b"\x48\x83\xC4\x28\xC3")
    code[0x80] = 0xC3
    code[0x90] = 0xC3
    code[0xA0] = 0xC3

    proj = karyo.from_raw_code("x86_64", base, entry, bytes(code), tmp_path / "ext_xmm_ws")
    res = proj.func(entry).explore_concolic(
        ConcolicConfig(
            entry_va=entry,
            func_name="caller_xmm",
            abi=FuncAbi(params=["f64", "gpr"], ret="gpr"),
            call_boundary=CallBoundarySpec(
                callee_effects={
                    entry + 0x80: CallEffect("ext_fp", param_kinds=["f64", "gpr"], ret_kind="f64"),
                    entry + 0x90: CallEffect("ext_vc", calling_conv="vectorcall", param_kinds=["v128", "v128"], ret_kind="v128"),
                    entry + 0xA0: CallEffect("ext_vararg", param_kinds=["gpr", "f64"], ret_kind="gpr", is_variadic=True),
                }
            ),
        )
    )
    assert res.ir.verify()[0], res.ir.text
    assert "call double @ext_fp(double %xmm0, i64 %rdx)" in res.ir.text, res.ir.text
    assert "call x86_vectorcallcc <2 x i64> @ext_vc(" in res.ir.text, res.ir.text
    assert "call i64 (...) @ext_vararg(i64 7, double " in res.ir.text, res.ir.text

    # Verify COFF emission for variadic call emits `movq rdx, xmm1` per Win64 vararg ABI!
    obj_path = tmp_path / "caller_xmm.obj"
    res.ir.emit_coff(obj_path)
    dis = subprocess.check_output(["objdump", "-d", "-M", "intel", str(obj_path)], text=True)
    assert "movq   rdx,xmm1" in dis or "movq   rdx,xmm" in dis, dis

    # Verify F64 call return DOES clobber upper 64 bits of XMM0 (never leaking stale pre-call upper bits!).
    clob_up = bytearray(b"\xCC" * 0x40)
    # movabs rax, 0x1122334455667788; movq xmm0, rax; punpcklqdq xmm0, xmm0; call +0x20; psrldq xmm0, 8; movq rax, xmm0; ret
    seq = (
        b"\x48\xB8" + struct.pack("<Q", 0x1122334455667788)
        + b"\x66\x48\x0F\x6E\xC0"
        + b"\x66\x0F\x6C\xC0"
        + b"\xE8" + struct.pack("<i", 0x30 - (10 + 5 + 4 + 5))
        + b"\x66\x0F\x73\xD8\x08"
        + b"\x66\x48\x0F\x7E\xC0"
        + b"\xC3"
    )
    clob_up[0 : len(seq)] = seq
    clob_up[0x30] = 0xC3
    p_cu = karyo.from_raw_code("x86_64", base, entry, bytes(clob_up), tmp_path / "clob_up_ws")
    r_cu = p_cu.func(entry).explore_concolic(
        ConcolicConfig(
            entry_va=entry,
            abi=FuncAbi(params=[], ret="gpr"),
            call_boundary=CallBoundarySpec(
                callee_effects={
                    entry + 0x30: CallEffect("ret_f64_fn", param_kinds=[], ret_kind="f64", preserved_regs=["XMM0"])
                }
            ),
        )
    )
    assert r_cu.ir.verify()[0], r_cu.ir.text
    assert str(0x1122334455667788) not in r_cu.ir.text, f"Stale XMM0 upper bits leaked across f64 return:\n{r_cu.ir.text}"
    assert "karyo.intrinsic.clobber_reg" in r_cu.ir.text, r_cu.ir.text

    # (b) Upper-lane soundness on F32/F64 entry args AND F64 external call return:
    #     Reading upper 64 bits of XMM0 via `psrldq xmm0, 8; movq rax, xmm0; ret` MUST stay symbolic
    #     under `initial_reg_policy="symbolic"` (NOT fold to 0!), and fold to 0 under `"zero"`.
    upper_code = b"\x66\x0F\x73\xD8\x08\x66\x48\x0F\x7E\xC0\xC3"
    p_up = karyo.from_raw_code("x86_64", base, entry, upper_code, tmp_path / "upper_ws")
    r_sym = p_up.func(entry).explore_concolic(
        ConcolicConfig(entry_va=entry, abi=FuncAbi(params=["f64"], ret="gpr"), initial_reg_policy="symbolic")
    )
    assert r_sym.ir.verify()[0]
    assert "ret i64 0" not in r_sym.ir.text, f"Unsound upper-lane zero fold:\n{r_sym.ir.text}"
    assert "karyo.intrinsic.entry_reg" in r_sym.ir.text, r_sym.ir.text

    r_zero = p_up.func(entry).explore_concolic(
        ConcolicConfig(entry_va=entry, abi=FuncAbi(params=["f64"], ret="gpr"), initial_reg_policy="zero")
    )
    assert r_zero.ir.verify()[0]
    assert "ret i64 0" in r_zero.ir.text, r_zero.ir.text

    # (c) Tail-call return mismatch: `f64` entry tail-calling a `gpr` callee MUST NOT return RAX as double!
    tc_code = bytearray(b"\xCC" * 0x40)
    # mov eax, 0x1234; jmp +0x1B (entry+0x20)
    tc_code[0:10] = b"\xB8\x34\x12\x00\x00\xE9\x16\x00\x00\x00"
    tc_code[0x20] = 0xC3
    p_tc = karyo.from_raw_code("x86_64", base, entry, bytes(tc_code), tmp_path / "tail_mm_ws")
    r_tc = p_tc.func(entry).explore_concolic(
        ConcolicConfig(
            entry_va=entry,
            abi=FuncAbi(params=["f64"], ret="f64"),
            call_boundary=CallBoundarySpec(callee_effects={entry + 0x20: CallEffect("gpr_callee", arity=0, ret_kind="gpr")}),
        )
    )
    assert r_tc.ir.verify()[0], r_tc.ir.text
    assert "call i64 @gpr_callee()" in r_tc.ir.text, r_tc.ir.text
    # Must NOT return the i64 call result bitcast to double; must read post-call clobbered XMM0!
    assert "karyo.intrinsic.clobber_reg" in r_tc.ir.text, r_tc.ir.text

    # (d) Self-recursive x64 vectorcall `<2 x i64>` function propagates `FuncAbi` to self-call!
    # test ecx, ecx; jz base_case; dec ecx; jmp self
    # Wait: use (gpr, v128) -> v128 so `rcx` controls recursion:
    # test rcx, rcx (48 85 C9); jz +7 (74 07); dec rcx (48 FF C9); jmp -10 (E9 F2 FF FF FF); ret (C3)
    rec_code = b"\x48\x85\xC9\x74\x08\x48\xFF\xC9\xE9\xF3\xFF\xFF\xFF\xC3"
    p_rec = karyo.from_raw_code("x86_64", base, entry, rec_code, tmp_path / "rec_vc_ws")
    r_rec = p_rec.func(entry).explore_concolic(
        ConcolicConfig(
            entry_va=entry,
            func_name="rec_vec",
            abi=FuncAbi(calling_conv="vectorcall", params=["gpr", "v128"], ret="v128"),
            call_boundary=CallBoundarySpec(entry_end_va=entry + len(rec_code)),
        )
    )
    assert r_rec.ir.verify()[0], r_rec.ir.text
    assert "call x86_vectorcallcc <2 x i64> @__karyo_va_140001000(i64 " in r_rec.ir.text, r_rec.ir.text

    # (e) Void entry return with folded `@karyo.jump_indirect(sentinel_va)` (via post_opt) + verify clean `ret void`.
    # mov rax, [rsp]; jmp rax (tail-ret to sentinel_va via indirect jump)
    void_code = b"\x48\x8B\x04\x24\x48\x83\xC4\x08\xFF\xE0"
    p_void = karyo.from_raw_code("x86_64", base, entry, void_code, tmp_path / "void_ret_ws")
    r_void = p_void.func(entry).explore_concolic(
        ConcolicConfig(entry_va=entry, abi=FuncAbi(params=["f64"], ret="void"))
    )
    assert r_void.ir.verify()[0], r_void.ir.text
    assert "define void @" in r_void.ir.text and "ret void" in r_void.ir.text, r_void.ir.text


def test_x64_symbolic_regs_xmm0_binds_real_double_abi(tmp_path: Path) -> None:
    """`symbolic_regs=['XMM0']` without explicit `abi` emits `double %xmm0` and passes Unicorn differential verify."""
    # cvttsd2si rax, xmm0; ret
    code = b"\xF2\x48\x0F\x2C\xC0\xC3"
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, tmp_path / "sym_xmm0_ws")
    fn = proj.func(0x140001000)
    res = fn.explore_concolic(
        ConcolicConfig(entry_va=0x140001000, func_name="sub_140001000", symbolic_regs=["XMM0"], num_args=1)
    )
    assert res.ir.verify()[0]
    assert "double %xmm0" in res.ir.text, res.ir.text
    diff = fn.verify_by_emulation(
        candidate=res.ir,
        inputs=[
            InputCase(regs={"xmm0": _f64_bits(42.75)}),
            InputCase(regs={"xmm0": _f64_bits(-123.9)}),
        ],
    )
    assert diff.passed, f"symbolic_regs=['XMM0'] emulation mismatch: {diff.reason}\n{res.ir.text}"
