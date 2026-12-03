"""Differential lifter oracle: compares native Unicorn execution against Karyo lifted+compiled PE patches."""

from __future__ import annotations

import random
import struct
import zlib
from pathlib import Path
from typing import List, Tuple

import pytest
import karyo
from karyo import InputCase


def _build_minimal_pe64(text_code: bytes) -> bytes:
    """Build a minimal valid 64-bit Windows PE image with a single .text section at RVA 0x1000."""
    from test_phase2_patching_e2e import build_pe64

    return build_pe64(text_code)


# Tricky x86-64 sequences targeting known lifter edge cases:
# Every sequence takes Win64 args (rcx, rdx, r8, r9) and returns result in rax.
ORACLE_CASES_X64: List[Tuple[str, bytes]] = [
    (
        "shl_shr_sar_variable_cl_and_zero",
        bytes([
            0x48, 0x89, 0xC8,              # mov rax, rcx
            0x48, 0x89, 0xD1,              # mov rcx, rdx (shift count in cl!)
            0x48, 0xD3, 0xE0,              # shl rax, cl
            0x4C, 0x31, 0xC0,              # xor rax, r8
            0x48, 0xD3, 0xE8,              # shr rax, cl
            0x4C, 0x01, 0xC8,              # add rax, r9
            0x48, 0xD3, 0xF8,              # sar rax, cl
            0xC3,                          # ret
        ]),
    ),
    (
        "oversized_8bit_and_16bit_shifts",
        bytes([
            0x48, 0x89, 0xC8,              # mov rax, rcx
            0x48, 0x89, 0xD1,              # mov rcx, rdx
            0xD2, 0xE0,                    # shl al, cl (cl >= 8 must zero al, not LLVM poison!)
            0x66, 0xD3, 0xE8,              # shr ax, cl (cl >= 16 must zero ax)
            0x48, 0x0F, 0xB7, 0xC0,        # movzx rax, ax
            0xC3,                          # ret
        ]),
    ),
    (
        "cmovcc_and_block_end_cmov",
        bytes([
            0x48, 0x89, 0xC8,              # mov rax, rcx
            0x48, 0x39, 0xD1,              # cmp rcx, rdx
            0x49, 0x0F, 0x47, 0xC0,        # cmova rax, r8
            0x49, 0x0F, 0x4E, 0xC1,        # cmovle rax, r9
            0xC3,                          # ret
        ]),
    ),
    (
        "partial_regs_al_ah_ax_eax_bswap_rol",
        bytes([
            0x48, 0x89, 0xC8,              # mov rax, rcx
            0x00, 0xD0,                    # add al, dl
            0x30, 0xF4,                    # xor ah, dh
            0x66, 0x01, 0xD0,              # add ax, dx
            0x48, 0x0F, 0xC8,              # bswap rax
            0x48, 0xC1, 0xC0, 0x0D,        # rol rax, 13
            0x48, 0xC1, 0xC8, 0x05,        # ror rax, 5
            0xC3,                          # ret
        ]),
    ),
    (
        "stack_spill_imul_and_mba_identity",
        bytes([
            0x53,                          # push rbx
            0x48, 0x89, 0xCB,              # mov rbx, rcx
            0x48, 0x31, 0xD3,              # xor rbx, rdx
            0x48, 0x89, 0xC8,              # mov rax, rcx
            0x48, 0x21, 0xD0,              # and rax, rdx
            0x48, 0x01, 0xC0,              # add rax, rax
            0x48, 0x01, 0xD8,              # add rax, rbx  ; (rcx ^ rdx) + 2*(rcx & rdx) == rcx + rdx
            0x49, 0x0F, 0xAF, 0xC0,        # imul rax, r8
            0x4C, 0x31, 0xC8,              # xor rax, r9
            0x5B,                          # pop rbx
            0xC3,                          # ret
        ]),
    ),
]


@pytest.mark.parametrize("name,code", ORACLE_CASES_X64, ids=[c[0] for c in ORACLE_CASES_X64])
def test_differential_lifter_oracle_x64(tmp_path: Path, name: str, code: bytes) -> None:
    """Verify lifted + optimized + COFF-patched execution matches native Unicorn across randomized inputs."""
    exe = tmp_path / f"oracle_{name}.exe"
    exe.write_bytes(_build_minimal_pe64(code))
    proj = karyo.create(exe, tmp_path / f"ws_{name}")
    fn = proj.func(0x140001000)

    rng = random.Random(0xC0FFEE ^ (zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF))
    # Include boundary shift counts (0, 1, 7, 8, 15, 16, 31, 32, 63, 64) + random 64-bit values
    edge_counts = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 0xFF]
    inputs: List[InputCase] = []
    for c in edge_counts:
        inputs.append(
            InputCase(
                args=[
                    rng.getrandbits(64),
                    c,
                    rng.getrandbits(64),
                    rng.getrandbits(64),
                ]
            )
        )
    for _ in range(12):
        inputs.append(
            InputCase(
                args=[
                    rng.getrandbits(64),
                    rng.getrandbits(64),
                    rng.getrandbits(64),
                    rng.getrandbits(64),
                ]
            )
        )

    with proj.experiment(f"oracle_{name}") as exp:
        ir = fn.lift(opt_pipeline="mem2reg,instcombine,mba_simplify,dce")
        ok, err = ir.verify()
        assert ok, err
        eq = exp.verify_by_emulation(fn, inputs=inputs)
        assert eq.passed, f"Differential oracle mismatch for {name}: {eq.reason}"
        exp.commit("verified")
