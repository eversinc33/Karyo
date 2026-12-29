import struct
import warnings
import pytest
import karyo


def _build_minimal_pe64(tmp_path, code: bytes, rdata: bytes = b"karyo\x00", name: str = "sample.exe"):
    """Build a minimal valid relocatable PE32+ (.text @ RVA 0x1000, .rdata @ RVA 0x2000) with zero external deps."""
    buf = bytearray(0x600)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)
    buf[0x80:0x84] = b"PE\x00\x00"
    coff = 0x84
    struct.pack_into("<H", buf, coff + 0, 0x8664)  # AMD64
    struct.pack_into("<H", buf, coff + 2, 2)       # 2 sections (.text, .rdata)
    struct.pack_into("<H", buf, coff + 16, 0xF0)   # SizeOfOptionalHeader
    struct.pack_into("<H", buf, coff + 18, 0x0022) # EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE
    opt = coff + 20
    struct.pack_into("<H", buf, opt + 0, 0x020B)   # PE32+ magic
    struct.pack_into("<I", buf, opt + 16, 0x1000)  # AddressOfEntryPoint
    struct.pack_into("<I", buf, opt + 20, 0x1000)  # BaseOfCode
    struct.pack_into("<Q", buf, opt + 24, 0x140000000)  # ImageBase
    struct.pack_into("<I", buf, opt + 32, 0x1000)  # SectionAlignment
    struct.pack_into("<I", buf, opt + 36, 0x200)   # FileAlignment
    struct.pack_into("<H", buf, opt + 48, 6)       # MajorSubsystemVersion
    struct.pack_into("<I", buf, opt + 56, 0x3000)  # SizeOfImage
    struct.pack_into("<I", buf, opt + 60, 0x200)   # SizeOfHeaders
    struct.pack_into("<H", buf, opt + 68, 3)       # Subsystem CUI
    struct.pack_into("<H", buf, opt + 70, 0x0040)  # DYNAMIC_BASE
    struct.pack_into("<I", buf, opt + 108, 16)     # NumberOfRvaAndSizes

    s0 = opt + 0xF0
    buf[s0 : s0 + 5] = b".text"
    struct.pack_into("<IIII", buf, s0 + 8, 0x200, 0x1000, 0x200, 0x200)
    struct.pack_into("<I", buf, s0 + 36, 0x60000020)
    buf[0x200 : 0x200 + len(code)] = code

    s1 = s0 + 40
    buf[s1 : s1 + 6] = b".rdata"
    struct.pack_into("<IIII", buf, s1 + 8, 0x200, 0x2000, 0x200, 0x400)
    struct.pack_into("<I", buf, s1 + 36, 0x40000040)
    buf[0x400 : 0x400 + len(rdata)] = rdata

    out = tmp_path / name
    out.write_bytes(bytes(buf))
    return out


def test_raw_state_abi_stack_param_opt_in_and_preserves_indexed_stack(tmp_path):
    # mov rax, [rsp + rcx*8]; mov [rsp + rdx*8], rax; ret
    code = bytes([0x48, 0x8B, 0x04, 0xCC, 0x48, 0x89, 0x04, 0xD4, 0xC3])
    proj = karyo.from_raw_code("x86_64", 0x140000000, 0x140001000, code, str(tmp_path / "ws"))
    fn = proj.func(0x140001000)

    # Default raw_state_abi=True remains 1-arg (opt-in, not default)
    ir_default = fn.lift(raw_state_abi=True)
    sig_default = next(line for line in ir_default.text.splitlines() if line.startswith("define "))
    assert "ptr %state)" in sig_default
    assert "%karyo_stack" not in sig_default

    # Opt-in stack_param=True produces `(ptr noalias %state, ptr %karyo_stack)` and preserves
    # indexed RSP loads/stores across aggressive optimization without folding to poison/undef.
    ir_stack = fn.lift(
        raw_state_abi=True,
        stack_param=True,
        opt_pipeline="mem2reg,instcombine,gvn,dse,dce",
    )
    text = ir_stack.text
    sig_stack = next(line for line in text.splitlines() if line.startswith("define "))
    assert "ptr noalias %state, ptr %karyo_stack)" in sig_stack
    assert "alloca [65536 x i8]" not in text
    assert " undef" not in text
    assert "poison" not in text
    assert "load i64, ptr addrspace(1)" in text
    assert "store i64" in text and "ptr addrspace(1)" in text

    # stack_param=True without raw_state_abi=True fails closed
    with pytest.raises((ValueError, RuntimeError)):
        fn.lift(raw_state_abi=False, stack_param=True)

    # 2-arg stack_param IR is rejected cleanly by 1-arg raw_state_shim verification
    with pytest.raises((ValueError, RuntimeError)):
        fn.verify_by_emulation(candidate=ir_stack, use_raw_state_shim=True)


def test_readfile_large_stack_struct_clobber_default_and_explicit_cap(tmp_path):
    body = bytearray()
    body += bytes([0x48, 0x81, 0xEC, 0x48, 0x02, 0x00, 0x00])
    body += bytes([0xC7, 0x84, 0x24, 0x28, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00])
    body += bytes([0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00])
    body += bytes([0x48, 0x8D, 0x54, 0x24, 0x28])
    body += bytes([0x41, 0xB8, 0x04, 0x02, 0x00, 0x00])
    body += bytes([0x4C, 0x8D, 0x8C, 0x24, 0x30, 0x02, 0x00, 0x00])
    call_off = len(body)
    call_target_off = 0x80
    rel32 = call_target_off - (call_off + 5)
    body += b"\xE8" + struct.pack("<i", rel32)
    body += bytes([0x8B, 0x84, 0x24, 0x28, 0x02, 0x00, 0x00])
    body += bytes([0x48, 0x81, 0xC4, 0x48, 0x02, 0x00, 0x00, 0xC3])
    code = bytes(body).ljust(0x90, b"\x90")

    va_entry = 0x140001000
    va_readfile = va_entry + call_target_off
    proj = karyo.from_raw_code("x86_64", 0x140000000, va_entry, code, str(tmp_path / "ws_rf"))
    fn = proj.func(va_entry)

    # 1. ReadFile with concrete len arg 516 -> post-call load at offset 512 is preserved!
    eff_rf = {va_readfile: karyo.CallEffect("__karyo_iat_ReadFile", arity=5)}
    dev_rf = fn.explore_concolic(
        config=karyo.ConcolicConfig(
            entry_va=va_entry,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(callee_effects=eff_rf),
        )
    )
    assert "load i32" in dev_rf.ir.text
    assert "ret i64 0" not in dev_rf.ir.text

    # 2. Unknown API (no length arg) with default stack_out_param_sync_bytes=0 -> full-frame clobber
    #    also preserves the load at offset 512!
    eff_unk = {va_readfile: karyo.CallEffect("__karyo_ext_fill_msg", arity=5)}
    dev_unk = fn.explore_concolic(
        config=karyo.ConcolicConfig(
            entry_va=va_entry,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(callee_effects=eff_unk),
        )
    )
    assert "load i32" in dev_unk.ir.text

    # 3. Unknown API with explicit caller cap stack_out_param_sync_bytes=0x100 still honors explicit cap.
    dev_cap = fn.explore_concolic(
        config=karyo.ConcolicConfig(
            entry_va=va_entry,
            num_args=1,
            call_boundary=karyo.CallBoundarySpec(callee_effects=eff_unk, stack_out_param_sync_bytes=0x100),
        )
    )
    assert "load i32" not in dev_cap.ir.text


def test_iat_callee_effects_auto_populates_x64_fp_math_abi(tmp_path):
    # Use PEPatcher.add_imports to create a real PE32+ importing sin, pow, __stdio_common_vfprintf.
    base_exe = _build_minimal_pe64(tmp_path, code=b"\xC3", name="base_iat.exe")
    p0 = karyo.create(str(base_exe), str(tmp_path / "ws0"), discover_functions=False)
    imp_exe = tmp_path / "with_imports.exe"
    p0.patch_binary(
        str(imp_exe),
        functions=[],
        add_imports={"ucrtbase.dll": ["sin", "pow", "__stdio_common_vfprintf"]},
    )

    proj = karyo.create(str(imp_exe), str(tmp_path / "ws_iat"), discover_functions=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eff = proj.iat_callee_effects()

    by_sym = {ce.symbol_name: ce for ce in eff.values()}
    assert by_sym["__karyo_iat_sin"].param_kinds == ["f64"]
    assert by_sym["__karyo_iat_sin"].ret_kind == "f64"
    assert by_sym["__karyo_iat_pow"].param_kinds == ["f64", "f64"]
    assert by_sym["__karyo_iat_pow"].ret_kind == "f64"
    assert by_sym["__karyo_iat___stdio_common_vfprintf"].arity == 5

    # Overriding arity to a different count clears stale param_kinds cleanly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eff_ov = proj.iat_callee_effects(arities={"pow": 3})
    by_sym_ov = {ce.symbol_name: ce for ce in eff_ov.values()}
    assert by_sym_ov["__karyo_iat_pow"].arity == 3
    assert by_sym_ov["__karyo_iat_pow"].param_kinds == []


def test_aslr_reloc_rip_relative_value_rebased_emulation(tmp_path):
    # Function at 0x140001000:
    #   lea rax, [rip + 0xFF9]  (next_pc = 0x140001007 -> target = 0x140002000 in .rdata)
    #   ret
    # .rdata at 0x140002000: "karyo\0"
    code = bytes([0x48, 0x8D, 0x05, 0xF9, 0x0F, 0x00, 0x00, 0xC3])
    exe = _build_minimal_pe64(tmp_path, code=code, rdata=b"karyo\x00", name="aslr_lea.exe")
    proj = karyo.create(str(exe), str(tmp_path / "ws_aslr"), discover_functions=False)
    fn = proj.add_function(0x140001000, name="ret_str")

    for tag, ir in [
        ("static", fn.lift()),
        ("concolic", fn.explore_concolic(config=karyo.ConcolicConfig(entry_va=0x140001000)).ir),
    ]:
        patched = tmp_path / f"rebased_{tag}.exe"
        proj.patch_binary(str(patched), [ir])

        # Verify patched PE at BOTH original ImageBase and shifted ASLR base via Unicorn!
        from unicorn import Uc, UC_ARCH_X86, UC_MODE_64
        from unicorn.x86_const import UC_X86_REG_RAX, UC_X86_REG_RSP

        raw = patched.read_bytes()
        pe_off = struct.unpack_from("<I", raw, 0x3C)[0]
        nsec = struct.unpack_from("<H", raw, pe_off + 6)[0]
        optsz = struct.unpack_from("<H", raw, pe_off + 20)[0]
        opt = pe_off + 24
        old_base = struct.unpack_from("<Q", raw, opt + 24)[0]
        size_of_image = (struct.unpack_from("<I", raw, opt + 56)[0] + 0xFFF) & ~0xFFF
        hdr = struct.unpack_from("<I", raw, opt + 60)[0]
        reloc_rva, reloc_sz = struct.unpack_from("<II", raw, opt + 112 + 5 * 8)

        secs = []
        for i in range(nsec):
            s = opt + optsz + 40 * i
            vsz, rva, rsz, raw_off = struct.unpack_from("<IIII", raw, s + 8)
            secs.append((rva, max(vsz, rsz), rsz, raw_off))

        for load_base in (old_base, 0x7FF65A2B0000):
            img = bytearray(size_of_image)
            img[:hdr] = raw[:hdr]
            for rva, vsz, rsz, raw_off in secs:
                n = min(rsz, vsz, len(raw) - raw_off)
                if n > 0:
                    img[rva : rva + n] = raw[raw_off : raw_off + n]
            if reloc_rva and reloc_sz:
                p = reloc_rva
                end = reloc_rva + reloc_sz
                while p + 8 <= end:
                    page, blk = struct.unpack_from("<II", img, p)
                    if blk < 8:
                        break
                    for i in range((blk - 8) // 2):
                        ent = struct.unpack_from("<H", img, p + 8 + 2 * i)[0]
                        if (ent >> 12) == 10:
                            r = page + (ent & 0xFFF)
                            v = struct.unpack_from("<Q", img, r)[0]
                            struct.pack_into("<Q", img, r, (v + load_base - old_base) & ((1 << 64) - 1))
                    p += blk

            mu = Uc(UC_ARCH_X86, UC_MODE_64)
            mu.mem_map(load_base, len(img))
            mu.mem_write(load_base, bytes(img))
            ret_va = 0x7FFB20000000
            stk_va = 0x00C400000000
            mu.mem_map(ret_va, 0x1000)
            mu.mem_map(stk_va, 0x10000)
            rsp = stk_va + 0x8000 - 8
            mu.mem_write(rsp, struct.pack("<Q", ret_va))
            mu.reg_write(UC_X86_REG_RSP, rsp)
            mu.emu_start(load_base + 0x1000, ret_va, count=10000)
            got = mu.reg_read(UC_X86_REG_RAX)
            assert got == load_base + 0x2000, f"{tag} at {load_base:#x}: got {got:#x}, want {load_base + 0x2000:#x}"
            assert bytes(mu.mem_read(got, 5)) == b"karyo"
