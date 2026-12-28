#!/usr/bin/env python3
"""Generate Karyo's compact sorted read-only Win32/WDK/NTDLL/CRT ABI database.

Sources (merged in strict precedence order):
  1. Official Microsoft Win32Metadata & WDKMetadata (Windows.Win32.winmd,
     Windows.Wdk.winmd) — authoritative parameter counts, calling conventions,
     variadic flags, exact x86 by-value stack byte sizes (including 64-bit
     scalars and by-value structs/unions), and [DoesNotReturn] attributes.
  2. MinGW-w64 x86 import libraries (`*.a`) or module definition files (`*.def`)
     — authoritative x86 `__fastcall` (`@Name@N`) correction for kernel/HAL
     exports (e.g. `IofCompleteRequest`, `KfRaiseIrql`) plus extra x86 `@N`
     stdcall/fastcall exports not in `.winmd` (e.g. `ntdll`/`ntoskrnl`).
  3. MinGW-w64 C headers (parsed with `clang -Xclang -ast-dump=json`) — exact
     CRT `cdecl` parameter counts, variadic flags, and `noreturn` attributes
     across standard C, Win32, and WDK headers.

  4. MinGW-w64 x64 WDK/SEH headers (parsed with `clang -target x86_64-w64-mingw32
     -Xclang -ast-dump=json`) — lower-precedence pass that fills x64-only
     WDK/WDM/SEH APIs and upgrades unknown-arity entries without overwriting
     exact x86 `stdcall`/`fastcall` `stack_bytes`.

Usage:
  python3 scripts/generate_win32_abi_db.py \\
      --fetch-nuget /tmp/winmd_cache \\
      --mingw-lib32-dir /usr/i686-w64-mingw32/lib \\
      --mingw-include-dir /usr/share/mingw-w64/include \\
      --out src/win32_abi_db_table.inc

  # Offline merge of x64 WDK/SEH headers and gaps into an existing table:
  python3 scripts/generate_win32_abi_db.py \\
      --base-inc src/win32_abi_db_table.inc \\
      --mingw-include-dir /usr/share/mingw-w64/include \\
      --out src/win32_abi_db_table.inc
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import struct
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_WIN32_METADATA_VER = "71.0.45-preview"
DEFAULT_WDK_METADATA_VER = "0.13.25-experimental"

K_UNKNOWN_ARITY = 0xFF
K_MAX_VALID_STACK_BYTES = 256
K_FLAG_STDCALL = 1 << 0
K_FLAG_FASTCALL = 1 << 1
K_FLAG_NORETURN = 1 << 2
K_FLAG_VARIADIC = 1 << 3
K_FLAG_X64_ONLY = 1 << 4

# Documented non-returning Win32/NT/MSVC-CRT APIs whose upstream `.winmd` / MinGW
# header declarations omit `[DoesNotReturnAttribute]` / `DECLSPEC_NORETURN`.
NORETURN_METADATA_GAPS: Set[str] = {
    "FatalAppExitA",
    "FatalAppExitW",
    "PsTerminateSystemThread",
    "RaiseException",
    "RaiseFailFastException",
    "RtlExitUserProcess",
    "RtlExitUserThread",
    "RtlRaiseException",
    "RtlRaiseStatus",
    "RtlRestoreContext",
    "_CxxThrowException",
    "_amsg_exit",
    "_invalid_parameter_noinfo_noreturn",
    "_invoke_watson",
    "quick_exit",
    "terminate",
    "unexpected",
}

# Exact arity overrides for the handful of MSVC runtime/EH exports not declared
# in MinGW's C11 headers (or macro-aliased in Windows headers).
RUNTIME_ARITY_GAPS: Dict[str, Tuple[int, str, int, bool]] = {
    # name -> (num_args, cc, x86_stack_bytes, is_noreturn)
    "_CxxThrowException": (2, "stdcall", 8, True),
    "_amsg_exit": (1, "cdecl", 0, True),
    "_invalid_parameter_noinfo_noreturn": (0, "cdecl", 0, True),
    "_invoke_watson": (5, "cdecl", 0, True),
    "quick_exit": (1, "cdecl", 0, True),
    "terminate": (0, "cdecl", 0, True),
    "unexpected": (0, "cdecl", 0, True),
    "RtlCopyMemory": (3, "stdcall", 12, False),
    "RtlMoveMemory": (3, "stdcall", 12, False),
    "RtlZeroMemory": (2, "stdcall", 8, False),
    "__acrt_iob_func": (1, "cdecl", 0, False),
    "__stdio_common_vfprintf": (5, "cdecl", 0, False),
    "__stdio_common_vfwprintf": (5, "cdecl", 0, False),
    "__stdio_common_vfscanf": (5, "cdecl", 0, False),
    "__stdio_common_vfwscanf": (5, "cdecl", 0, False),
    "__stdio_common_vfprintf_s": (5, "cdecl", 0, False),
    "__stdio_common_vfwprintf_s": (5, "cdecl", 0, False),
    "__stdio_common_vfprintf_p": (5, "cdecl", 0, False),
    "__stdio_common_vfwprintf_p": (5, "cdecl", 0, False),
    "__stdio_common_vsprintf": (6, "cdecl", 0, False),
    "__stdio_common_vswprintf": (6, "cdecl", 0, False),
    "__stdio_common_vsscanf": (6, "cdecl", 0, False),
    "__stdio_common_vswscanf": (6, "cdecl", 0, False),
    "__stdio_common_vsprintf_s": (6, "cdecl", 0, False),
    "__stdio_common_vswprintf_s": (6, "cdecl", 0, False),
    "__stdio_common_vsprintf_p": (6, "cdecl", 0, False),
    "__stdio_common_vswprintf_p": (6, "cdecl", 0, False),
    "__stdio_common_vsnprintf_s": (7, "cdecl", 0, False),
    "__stdio_common_vsnwprintf_s": (7, "cdecl", 0, False),
}

# Exact arity overrides for WDK exports absent from MinGW-w64 headers and
# upstream WDK metadata (e.g. Code Integrity `ci.dll` and undocumented `ntoskrnl` helpers).
WDK_ARITY_GAPS: Dict[str, Tuple[int, str, int, bool]] = {
    # name -> (num_args, cc, x86_stack_bytes, is_noreturn)
    "CiFreePolicyInfo": (1, "stdcall", 4, False),
    "CiValidateFileObject": (8, "stdcall", 32, False),
    "PsGetProcessPeb": (1, "stdcall", 4, False),
}

# Non-import static runtime / GUID archives in MinGW-w64 lib32.
SKIP_MINGW_LIBS: Set[str] = {
    "libamstrmid.a",
    "libcrtdll.a",
    "libdelayimp.a",
    "libdinput.a",
    "libdinput8.a",
    "libdloadhelper.a",
    "libdmoguids.a",
    "libdxerr8.a",
    "libdxerr9.a",
    "libdxguid.a",
    "libgcc.a",
    "libgdiplus.a",
    "libgmon.a",
    "libksguid.a",
    "liblargeint.a",
    "libmfuuid.a",
    "libmingw32.a",
    "libmingwex.a",
    "libmingwthrd.a",
    "libmoldname.a",
    "libpthread.a",
    "libscrnsave.a",
    "libscrnsavw.a",
    "libstdc++.a",
    "libstrmiids.a",
    "libuuid.a",
    "libwbemuuid.a",
    "libwinpthread.a",
    "libwmcodecdspuuid.a",
}


@dataclass
class ApiRecord:
    num_args: int = K_UNKNOWN_ARITY
    is_stdcall: bool = False
    is_fastcall: bool = False
    is_noreturn: bool = False
    is_variadic: bool = False
    is_x64_only: bool = False
    stack_bytes: int = 0

    def flags(self) -> int:
        f = 0
        if self.is_stdcall:
            f |= K_FLAG_STDCALL
        if self.is_fastcall:
            f |= K_FLAG_FASTCALL
        if self.is_noreturn:
            f |= K_FLAG_NORETURN
        if self.is_variadic:
            f |= K_FLAG_VARIADIC
        if self.is_x64_only:
            f |= K_FLAG_X64_ONLY
        return f


# ---------------------------------------------------------------------------
# Pure-Python ECMA-335 `.winmd` reader
# ---------------------------------------------------------------------------


def _parse_compressed_uint(buf: bytes, pos: int) -> Tuple[int, int]:
    b0 = buf[pos]
    if (b0 & 0x80) == 0:
        return b0, pos + 1
    if (b0 & 0xC0) == 0x80:
        return ((b0 & 0x3F) << 8) | buf[pos + 1], pos + 2
    return (
        ((b0 & 0x1F) << 24)
        | (buf[pos + 1] << 16)
        | (buf[pos + 2] << 8)
        | buf[pos + 3],
        pos + 4,
    )


class WinMD:
    def __init__(self, path: pathlib.Path) -> None:
        self.data = path.read_bytes()
        self._parse_pe()
        self._parse_metadata()

    def _rva_to_off(self, rva: int) -> int:
        for va, vsz, raw, rsz in self.sections:
            if va <= rva < va + max(vsz, rsz):
                return raw + (rva - va)
        raise ValueError(f"Unmapped RVA {rva:#x}")

    def _parse_pe(self) -> None:
        d = self.data
        if d[:2] != b"MZ":
            raise ValueError("Not a PE/.winmd file")
        pe_off = struct.unpack_from("<I", d, 0x3C)[0]
        if d[pe_off : pe_off + 4] != b"PE\0\0":
            raise ValueError("Missing PE signature")
        nsec = struct.unpack_from("<H", d, pe_off + 6)[0]
        opt_sz = struct.unpack_from("<H", d, pe_off + 20)[0]
        opt_off = pe_off + 24
        magic = struct.unpack_from("<H", d, opt_off)[0]
        dd_off = opt_off + (96 if magic == 0x10B else 112)
        cli_rva, _ = struct.unpack_from("<II", d, dd_off + 14 * 8)
        sec_off = opt_off + opt_sz
        self.sections: List[Tuple[int, int, int, int]] = []
        for i in range(nsec):
            vsz, va, rsz, raw = struct.unpack_from("<IIII", d, sec_off + i * 40 + 8)
            self.sections.append((va, vsz, raw, rsz))
        cli_off = self._rva_to_off(cli_rva)
        md_rva, _ = struct.unpack_from("<II", d, cli_off + 8)
        self.md_off = self._rva_to_off(md_rva)

    def _parse_metadata(self) -> None:
        d = self.data
        o = self.md_off
        if d[o : o + 4] != b"BSJB":
            raise ValueError("Missing ECMA-335 BSJB metadata root")
        vlen = struct.unpack_from("<I", d, o + 12)[0]
        o += 16 + vlen
        _, nstreams = struct.unpack_from("<HH", d, o)
        o += 4
        streams: Dict[str, Tuple[int, int]] = {}
        for _ in range(nstreams):
            soff, ssz = struct.unpack_from("<II", d, o)
            o += 8
            end = d.index(b"\0", o)
            name = d[o:end].decode("ascii")
            o = self.md_off + (((end - self.md_off) + 4) & ~3)
            streams[name] = (self.md_off + soff, ssz)

        self.strings_off = streams["#Strings"][0]
        self.blob_off = streams["#Blob"][0]
        to, _ = streams["#~"]
        _, _, _, heap_sizes, _, valid, _ = struct.unpack_from("<IBBBBQQ", d, to)
        si = 4 if (heap_sizes & 1) else 2
        gi = 4 if (heap_sizes & 2) else 2
        bi = 4 if (heap_sizes & 4) else 2

        pos = to + 24
        rc = [0] * 64
        for t in range(64):
            if (valid >> t) & 1:
                rc[t] = struct.unpack_from("<I", d, pos)[0]
                pos += 4
        self.row_counts = rc

        def tidx(t: int) -> int:
            return 4 if rc[t] >= 65536 else 2

        def cidx(tables: Sequence[Optional[int]], bits: int) -> int:
            mx = max((rc[t] for t in tables if t is not None), default=0)
            return 4 if mx >= (1 << (16 - bits)) else 2

        res_scope = cidx([0x00, 0x1A, 0x23, 0x01], 2)
        td_or_ref = cidx([0x02, 0x01, 0x1B], 2)
        has_const = cidx([0x04, 0x08, 0x17], 2)
        has_cattr = cidx(
            [
                0x06, 0x04, 0x01, 0x02, 0x08, 0x09, 0x0A, 0x00, 0x0E, 0x17, 0x14,
                0x11, 0x1A, 0x1B, 0x20, 0x23, 0x26, 0x27, 0x28, 0x2A, 0x2C, 0x2B,
            ],
            5,
        )
        cattr_type = cidx([None, None, 0x06, 0x0A, None], 3)
        has_marshal = cidx([0x04, 0x08], 1)
        has_declsec = cidx([0x02, 0x06, 0x20], 2)
        mref_parent = cidx([0x02, 0x01, 0x1A, 0x06, 0x1B], 3)
        has_sem = cidx([0x14, 0x17], 1)
        mdef_or_ref = cidx([0x06, 0x0A], 1)
        mem_fwd = cidx([0x04, 0x06], 1)
        impl = cidx([0x26, 0x23, 0x27], 2)
        t_or_mdef = cidx([0x02, 0x06], 1)

        schemas: Dict[int, List[int]] = {
            0x00: [2, si, gi, gi, gi],
            0x01: [res_scope, si, si],
            0x02: [4, si, si, td_or_ref, tidx(0x04), tidx(0x06)],
            0x04: [2, si, bi],
            0x06: [4, 2, 2, si, bi, tidx(0x08)],
            0x08: [2, 2, si],
            0x09: [tidx(0x02), td_or_ref],
            0x0A: [mref_parent, si, bi],
            0x0B: [2, has_const, bi],
            0x0C: [has_cattr, cattr_type, bi],
            0x0D: [has_marshal, bi],
            0x0E: [2, has_declsec, bi],
            0x0F: [2, 4, tidx(0x02)],
            0x10: [4, tidx(0x04)],
            0x11: [bi],
            0x12: [tidx(0x02), tidx(0x14)],
            0x14: [2, si, td_or_ref],
            0x15: [tidx(0x02), tidx(0x17)],
            0x17: [2, si, bi],
            0x18: [2, tidx(0x06), has_sem],
            0x19: [tidx(0x02), mdef_or_ref, mdef_or_ref],
            0x1A: [si],
            0x1B: [bi],
            0x1C: [2, mem_fwd, si, tidx(0x1A)],
            0x1D: [4, tidx(0x04)],
            0x20: [4, 2, 2, 2, 2, 4, bi, si, si],
            0x23: [2, 2, 2, 2, 4, bi, si, si, bi],
            0x26: [4, si, bi],
            0x27: [4, 4, si, si, impl],
            0x28: [4, 4, si, impl],
            0x29: [tidx(0x02), tidx(0x02)],
            0x2A: [2, 2, t_or_mdef, si],
            0x2B: [mdef_or_ref, bi],
            0x2C: [tidx(0x2A), td_or_ref],
        }
        self.tables: Dict[int, Tuple[int, int, List[int]]] = {}
        for t in range(64):
            if rc[t] == 0:
                continue
            cols = schemas[t]
            rsz = sum(cols)
            self.tables[t] = (pos, rsz, cols)
            pos += rsz * rc[t]

    def row(self, t: int, idx: int) -> List[int]:
        base, rsz, cols = self.tables[t]
        o = base + (idx - 1) * rsz
        d = self.data
        out: List[int] = []
        for c in cols:
            out.append(struct.unpack_from("<H" if c == 2 else "<I", d, o)[0])
            o += c
        return out

    def get_str(self, off: int) -> str:
        if off == 0:
            return ""
        s = self.strings_off + off
        return self.data[s : self.data.index(b"\0", s)].decode("utf-8", errors="replace")

    def get_blob(self, off: int) -> bytes:
        if off == 0:
            return b""
        o = self.blob_off + off
        sz, o = _parse_compressed_uint(self.data, o)
        return self.data[o : o + sz]


@dataclass
class WinMDExport:
    name: str
    dll: str
    num_args: int
    is_cdecl: bool
    is_fastcall: bool
    is_vararg: bool
    x86_stack_bytes: int
    arch_mask: int
    is_noreturn: bool


def parse_winmd_exports(
    path: pathlib.Path,
    extra_resolvers: Sequence[Callable[[List[Tuple[str, str]]], Optional[Tuple[int, int]]]] = (),
) -> Tuple[List[WinMDExport], Callable[[List[Tuple[str, str]]], Optional[Tuple[int, int]]]]:
    w = WinMD(path)
    ntd, nfd = w.row_counts[0x02], w.row_counts[0x04]

    class_layout: Dict[int, Tuple[int, int]] = {}
    for i in range(1, w.row_counts[0x0F] + 1):
        pack, csz, parent = w.row(0x0F, i)
        class_layout[parent] = (pack, csz)
    field_layout: Dict[int, int] = {}
    for i in range(1, w.row_counts[0x10] + 1):
        off, fidx = w.row(0x10, i)
        field_layout[fidx] = off

    td_rows = [None] + [w.row(0x02, i) for i in range(1, ntd + 1)]
    td_info: Dict[int, Tuple[int, str, str, int, int, int]] = {}
    for i in range(1, ntd + 1):
        flags, ni, nsi, ext, fl, _ = td_rows[i]  # type: ignore[misc]
        fl_end = td_rows[i + 1][4] if i < ntd else nfd + 1  # type: ignore[index]
        td_info[i] = (flags, w.get_str(nsi), w.get_str(ni), ext, fl, fl_end)

    nested_children: Dict[Tuple[int, str], int] = {}
    is_nested_td: Set[int] = set()
    for i in range(1, w.row_counts[0x29] + 1):
        nc, enc = w.row(0x29, i)
        is_nested_td.add(nc)
        nested_children[(enc, td_info[nc][2])] = nc

    top_td: Dict[Tuple[str, str], List[int]] = {}
    for i in range(1, ntd + 1):
        if i in is_nested_td:
            continue
        _, ns, nm, _, _, _ = td_info[i]
        top_td.setdefault((ns, nm), []).append(i)

    tr_rows: List[Optional[Tuple[int, str, str]]] = [None]
    for i in range(1, w.row_counts[0x01] + 1):
        rs, tn, tns = w.row(0x01, i)
        tr_rows.append((rs, w.get_str(tns), w.get_str(tn)))

    md_noreturn: Set[int] = set()
    md_arch: Dict[int, int] = {}
    td_arch: Dict[int, int] = {}
    for i in range(1, w.row_counts[0x0C] + 1):
        parent, ctype, val_i = w.row(0x0C, i)
        ptag, pidx = parent & 0x1F, parent >> 5
        if (ctype & 7) != 3:
            continue
        mpar, _, _ = w.row(0x0A, ctype >> 3)
        mptag, mpidx = mpar & 7, mpar >> 3
        if mptag == 1 and mpidx < len(tr_rows) and tr_rows[mpidx] is not None:
            aname = tr_rows[mpidx][2]  # type: ignore[index]
        elif mptag == 0 and mpidx in td_info:
            aname = td_info[mpidx][2]
        else:
            continue
        if aname == "DoesNotReturnAttribute" and ptag == 0:
            md_noreturn.add(pidx)
        elif aname == "SupportedArchitectureAttribute":
            blob = w.get_blob(val_i)
            if len(blob) >= 6:
                am = struct.unpack_from("<I", blob, 2)[0]
                if ptag == 0:
                    md_arch[pidx] = am
                elif ptag == 3:
                    td_arch[pidx] = am

    size_cache: Dict[int, Tuple[int, int]] = {}

    def resolve_td(td_idx: int, visiting: Set[int]) -> Tuple[int, int]:
        if td_idx in size_cache:
            return size_cache[td_idx]
        if td_idx in visiting:
            return (4, 4)
        visiting.add(td_idx)
        flags, _, _, ext, fl_start, fl_end = td_info[td_idx]
        et, ei = ext & 3, ext >> 2
        if et == 1 and ei < len(tr_rows) and tr_rows[ei] is not None:
            ename = tr_rows[ei][2]  # type: ignore[index]
        elif et == 0 and ei in td_info:
            ename = td_info[ei][2]
        else:
            ename = ""

        # Interfaces, classes, and delegates are pointer-sized on x86.
        if (flags & 0x20) or ename not in ("ValueType", "Enum"):
            size_cache[td_idx] = (4, 4)
            visiting.remove(td_idx)
            return (4, 4)

        if ename == "Enum":
            res = (4, 4)
            for fidx in range(fl_start, fl_end):
                ff, _, fs = w.row(0x04, fidx)
                if not (ff & 0x10):
                    res, _ = parse_type(w.get_blob(fs), 1, visiting)
                    break
            size_cache[td_idx] = res
            visiting.remove(td_idx)
            return res

        layout = flags & 0x18
        pack, explicit_sz = class_layout.get(td_idx, (0, 0))
        if pack == 0:
            pack = 8
        fields: List[Tuple[int, int, int]] = []
        for fidx in range(fl_start, fl_end):
            ff, _, fs = w.row(0x04, fidx)
            if ff & 0x10:
                continue
            (fsz, faln), _ = parse_type(w.get_blob(fs), 1, visiting)
            fields.append((fidx, fsz, faln))

        max_aln = 1
        if layout == 0x10:  # ExplicitLayout (union / explicit offsets)
            end_off = 0
            for fidx, fsz, faln in fields:
                eff = min(faln, pack)
                max_aln = max(max_aln, eff)
                end_off = max(end_off, field_layout.get(fidx, 0) + fsz)
            sz = max(end_off, explicit_sz) or 1
            sz = (sz + max_aln - 1) // max_aln * max_aln
        else:  # SequentialLayout
            cur = 0
            for _, fsz, faln in fields:
                eff = min(faln, pack)
                max_aln = max(max_aln, eff)
                cur = (cur + eff - 1) // eff * eff + fsz
            sz = max(cur, explicit_sz) or 1
            sz = (sz + max_aln - 1) // max_aln * max_aln

        res = (sz, max_aln)
        size_cache[td_idx] = res
        visiting.remove(td_idx)
        return res

    def resolve_tr_to_td(tr_idx: int) -> Optional[int]:
        row = tr_rows[tr_idx]
        if row is None:
            return None
        rs, ns, nm = row
        if (rs & 3) == 3:
            enc_td = resolve_tr_to_td(rs >> 2)
            return nested_children.get((enc_td, nm)) if enc_td is not None else None
        cands = top_td.get((ns, nm), [])
        if not cands:
            return None
        for c in cands:
            if td_arch.get(c, 7) & 1:
                return c
        return cands[0]

    def resolve_tr(tr_idx: int, visiting: Set[int]) -> Tuple[int, int]:
        td = resolve_tr_to_td(tr_idx)
        if td is not None:
            return resolve_td(td, visiting)
        chain: List[Tuple[str, str]] = []
        cur = tr_idx
        while True:
            rs, ns, nm = tr_rows[cur]  # type: ignore[misc]
            chain.append((ns, nm))
            if (rs & 3) == 3:
                cur = rs >> 2
            else:
                break
        chain.reverse()
        for res_fn in extra_resolvers:
            r = res_fn(chain)
            if r is not None:
                return r
        if len(chain) == 1 and chain[0] == ("System", "Guid"):
            return (16, 4)
        return (4, 4)

    def external_resolver(chain: List[Tuple[str, str]]) -> Optional[Tuple[int, int]]:
        ns, nm = chain[0]
        cands = top_td.get((ns, nm), [])
        if not cands:
            return None
        td: Optional[int] = next((c for c in cands if td_arch.get(c, 7) & 1), cands[0])
        for _, child_nm in chain[1:]:
            if td is None:
                return None
            td = nested_children.get((td, child_nm))
        return resolve_td(td, set()) if td is not None else None

    def parse_type(blob: bytes, pos: int, visiting: Set[int]) -> Tuple[Tuple[int, int], int]:
        t = blob[pos]
        pos += 1
        while t in (0x1F, 0x20, 0x45):
            if t in (0x1F, 0x20):
                _, pos = _parse_compressed_uint(blob, pos)
            t = blob[pos]
            pos += 1
        if t == 0x01:
            return (0, 1), pos
        if t in (0x02, 0x04, 0x05):
            return (1, 1), pos
        if t in (0x03, 0x06, 0x07):
            return (2, 2), pos
        if t in (0x08, 0x09, 0x0C):
            return (4, 4), pos
        if t in (0x0A, 0x0B, 0x0D):
            return (8, 8), pos
        if t in (0x0E, 0x18, 0x19, 0x1C):
            return (4, 4), pos
        if t in (0x0F, 0x10):
            _, pos = parse_type(blob, pos, visiting)
            return (4, 4), pos
        if t == 0x11:
            tok, pos = _parse_compressed_uint(blob, pos)
            tag, idx = tok & 3, tok >> 2
            if tag == 0:
                return resolve_td(idx, visiting), pos
            if tag == 1:
                return resolve_tr(idx, visiting), pos
            return (4, 4), pos
        if t == 0x12:
            _, pos = _parse_compressed_uint(blob, pos)
            return (4, 4), pos
        if t == 0x14:
            (esz, ealn), pos = parse_type(blob, pos, visiting)
            _, pos = _parse_compressed_uint(blob, pos)  # rank
            nsizes, pos = _parse_compressed_uint(blob, pos)
            tot = 1
            for _ in range(nsizes):
                s, pos = _parse_compressed_uint(blob, pos)
                tot *= s
            nlo, pos = _parse_compressed_uint(blob, pos)
            for _ in range(nlo):
                _, pos = _parse_compressed_uint(blob, pos)
            return (esz * tot, ealn), pos
        if t == 0x1D:
            _, pos = parse_type(blob, pos, visiting)
            return (4, 4), pos
        if t == 0x1B:
            cc = blob[pos]
            pos += 1
            if cc & 0x10:
                _, pos = _parse_compressed_uint(blob, pos)
            pc, pos = _parse_compressed_uint(blob, pos)
            _, pos = parse_type(blob, pos, visiting)
            for _ in range(pc):
                _, pos = parse_type(blob, pos, visiting)
            return (4, 4), pos
        raise ValueError(f"Unsupported ECMA-335 element type {t:#x}")

    exports: List[WinMDExport] = []
    for i in range(1, w.row_counts[0x1C] + 1):
        mflags, mfwd, iname_i, iscope = w.row(0x1C, i)
        if (mfwd & 1) != 1:
            continue
        md_idx = mfwd >> 1
        _, _, _, md_name_i, sig_i, _ = w.row(0x06, md_idx)
        imp_name = w.get_str(iname_i) or w.get_str(md_name_i)
        if not imp_name or not _is_valid_ascii_symbol(imp_name):
            continue
        dll_name = w.get_str(w.row(0x1A, iscope)[0]).lower()
        cc_flag = (mflags & 0x0700) >> 8
        sig = w.get_blob(sig_i)
        sig_cc = sig[0]
        pos = 1
        if sig_cc & 0x10:
            _, pos = _parse_compressed_uint(sig, pos)
        pcount, pos = _parse_compressed_uint(sig, pos)
        is_vararg = (sig_cc & 0x0F) == 0x05
        _, pos = parse_type(sig, pos, set())  # return type
        stack_b = 0
        for _ in range(pcount):
            (psz, _), pos = parse_type(sig, pos, set())
            stack_b += (psz + 3) & ~3
        is_cdecl = (cc_flag == 2) or is_vararg
        is_fastcall = (cc_flag == 5) and not is_cdecl
        exports.append(
            WinMDExport(
                name=imp_name,
                dll=dll_name,
                num_args=pcount,
                is_cdecl=is_cdecl,
                is_fastcall=is_fastcall,
                is_vararg=is_vararg,
                x86_stack_bytes=0 if is_cdecl else (max(0, stack_b - 8) if is_fastcall else stack_b),
                arch_mask=md_arch.get(md_idx, 7),
                is_noreturn=(md_idx in md_noreturn),
            )
        )
    return exports, external_resolver


# ---------------------------------------------------------------------------
# MinGW-w64 lib32 `.def` / `.a` and header AST loaders
# ---------------------------------------------------------------------------


def _is_valid_ascii_symbol(name: str) -> bool:
    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name))


def _is_valid_x86_stack_bytes(n: int) -> bool:
    return n >= 0 and (n % 4) == 0 and n <= K_MAX_VALID_STACK_BYTES


def _read_ar_symbols(lib_path: pathlib.Path) -> List[str]:
    d = lib_path.read_bytes()
    if not d.startswith(b"!<arch>\n") or len(d) < 68:
        return []
    hdr = d[8:68]
    if hdr[:16].strip() != b"/":
        return []
    size = int(hdr[48:58].strip())
    body = d[68 : 68 + size]
    if len(body) < 4:
        return []
    nsyms = struct.unpack_from(">I", body, 0)[0]
    return [s.decode("ascii", errors="ignore") for s in body[4 + 4 * nsyms :].split(b"\0", nsyms)[:nsyms]]


def _parse_def_file(def_path: pathlib.Path) -> List[Tuple[str, str, int]]:
    out: List[Tuple[str, str, int]] = []
    in_exports = False
    for raw_line in def_path.read_text(errors="ignore").splitlines():
        line = raw_line.split(";", 1)[0].strip()
        if not line:
            continue
        if line.upper() == "EXPORTS":
            in_exports = True
            continue
        if not in_exports or line.upper().startswith(("LIBRARY", "NAME", "SECTIONS", "VERSION")):
            continue
        parts = line.split()
        if any(p.upper() == "DATA" for p in parts[1:]):
            continue
        tok = parts[0].strip('"').split("=", 1)[0].strip()
        m = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)@(\d+)$", tok)
        if m:
            n = int(m.group(2))
            if _is_valid_x86_stack_bytes(n):
                out.append((m.group(1), "fastcall", n))
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)@(\d+)$", tok)
        if m:
            n = int(m.group(2))
            if _is_valid_x86_stack_bytes(n):
                out.append((m.group(1), "stdcall", n))
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok):
            out.append((tok, "cdecl", 0))
    return out


def load_mingw_lib32(lib_dir: pathlib.Path) -> Dict[str, Set[Tuple[str, int]]]:
    """Loads x86 export calling conventions & `@N` sizes from `.def` or `.a` files."""
    syms: Dict[str, Set[Tuple[str, int]]] = collections.defaultdict(set)
    defs = sorted(lib_dir.glob("*.def"))
    if defs:
        for df in defs:
            for nm, cc, n in _parse_def_file(df):
                if _is_valid_ascii_symbol(nm):
                    syms[nm].add((cc, n))
        return syms

    for lib in sorted(lib_dir.glob("lib*.a")):
        if lib.name in SKIP_MINGW_LIBS:
            continue
        raw_syms = _read_ar_symbols(lib)
        imp_set = {s[6:] for s in raw_syms if s.startswith("__imp_")}
        if not imp_set:
            continue
        for sym in raw_syms:
            # Require both code thunk `sym` and `__imp_<sym>` to exclude DATA exports.
            if sym not in imp_set:
                continue
            m = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)@(\d+)$", sym)
            if m:
                n = int(m.group(2))
                if _is_valid_x86_stack_bytes(n):
                    syms[m.group(1)].add(("fastcall", n))
                continue
            m = re.match(r"^_([A-Za-z_][A-Za-z0-9_]*)@(\d+)$", sym)
            if m:
                n = int(m.group(2))
                if _is_valid_x86_stack_bytes(n):
                    syms[m.group(1)].add(("stdcall", n))
                continue
            m = re.match(r"^_([A-Za-z_][A-Za-z0-9_]*)$", sym)
            if m:
                nm = m.group(1)
                if not nm.startswith(("__imp_", "__head_", "_head_")):
                    syms[nm].add(("cdecl", 0))
    return syms


def load_clang_header_decls(include_dir: pathlib.Path) -> Dict[str, Tuple[int, bool, bool, str, bool]]:
    """Parses standard CRT, Win32, and WDK MinGW headers via clang JSON AST."""
    hdr_sets = [
        (
            "crt",
            ["-std=c11"],
            """
#define _CRT_SECURE_NO_WARNINGS
#define __USE_MINGW_ANSI_STDIO 0
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#include <process.h>
#include <malloc.h>
#include <math.h>
#include <ctype.h>
#include <time.h>
#include <io.h>
#include <fcntl.h>
#include <signal.h>
#include <setjmp.h>
#include <assert.h>
#include <errno.h>
#include <memory.h>
#include <search.h>
#include <direct.h>
#include <sys/stat.h>
#include <share.h>
#include <locale.h>
#include <mbstring.h>
#include <float.h>
""",
        ),
        (
            "win32",
            [],
            """
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winternl.h>
#include <rpc.h>
""",
        ),
        (
            "ddk",
            ["-isystem", str(include_dir / "ddk")],
            """
#define _X86_
#include <ddk/ntifs.h>
""",
        ),
    ]
    funcs: Dict[str, Tuple[int, bool, bool, str, bool]] = {}
    for tag, extra, code in hdr_sets:
        p = subprocess.run(
            [
                "clang",
                "-x",
                "c",
                "-",
                "-target",
                "i686-w64-mingw32",
                "-isystem",
                str(include_dir),
                "-fsyntax-only",
                "-Xclang",
                "-ast-dump=json",
                "-w",
                *extra,
            ],
            input=code,
            text=True,
            capture_output=True,
        )
        if p.returncode != 0:
            print(f"[warn] clang header parse ({tag}) failed: {p.stderr[:300]}", file=sys.stderr)
            continue
        ast = json.loads(p.stdout)
        for node in ast.get("inner", []):
            if node.get("kind") != "FunctionDecl":
                continue
            name = node.get("name", "")
            if not _is_valid_ascii_symbol(name):
                continue
            is_static = node.get("storageClass") == "static"
            params = [c for c in node.get("inner", []) if c.get("kind") == "ParmVarDecl"]
            attrs = [c.get("kind", "") for c in node.get("inner", []) if c.get("kind", "").endswith("Attr")]
            qual = node.get("type", {}).get("qualType", "")
            is_nr = any("NoReturn" in a or "Noreturn" in a for a in attrs) or ("__attribute__((noreturn))" in qual)
            is_va = bool(node.get("variadic")) or "(...)" in qual or ", ...)" in qual
            if "__attribute__((stdcall))" in qual:
                cc = "stdcall"
            elif "__attribute__((fastcall))" in qual:
                cc = "fastcall"
            else:
                cc = "cdecl"
            prev = funcs.get(name)
            if prev is None:
                funcs[name] = (len(params), is_va, is_nr, cc, is_static)
            else:
                nr = prev[2] or is_nr
                if prev[4] and not is_static:
                    funcs[name] = (len(params), is_va, nr, cc, False)
                else:
                    funcs[name] = (prev[0], prev[1], nr, prev[3], prev[4])
    return funcs


def load_clang_x64_wdk_header_decls(include_dir: pathlib.Path) -> Dict[str, Tuple[int, bool, bool]]:
    """Parses x64 WDK/WDM/SEH MinGW headers via clang JSON AST.

    Restricts collected declarations to `<ddk/...>` and `<excpt.h>` (using
    `spellingLoc` when present so macro expansions such as `C_ASSERT` in
    `ntdef.h` are excluded) and skips `static`, `inline`, and implicit compiler
    builtin declarations.
    """
    code = """
#define _AMD64_
#define RUN_WPP
#include <excpt.h>
#include <ddk/ntifs.h>
#include <ddk/wdm.h>
"""
    p = subprocess.run(
        [
            "clang",
            "-x",
            "c",
            "-",
            "-target",
            "x86_64-w64-mingw32",
            "-isystem",
            str(include_dir),
            "-isystem",
            str(include_dir / "ddk"),
            "-fsyntax-only",
            "-Xclang",
            "-ast-dump=json",
            "-w",
        ],
        input=code,
        text=True,
        capture_output=True,
    )
    if p.returncode != 0:
        print(f"[warn] clang x64 WDK/SEH header parse failed: {p.stderr[:300]}", file=sys.stderr)
        return {}

    ast = json.loads(p.stdout)
    funcs: Dict[str, Tuple[int, bool, bool]] = {}
    cur_file = ""
    for node in ast.get("inner", []):
        loc = node.get("loc", {})
        if "file" in loc:
            cur_file = loc["file"]
        elif "expansionLoc" in loc and "file" in loc["expansionLoc"]:
            cur_file = loc["expansionLoc"]["file"]
        if node.get("kind") != "FunctionDecl":
            continue
        decl_file = loc.get("spellingLoc", {}).get("file") or loc.get("file") or cur_file
        norm_file = decl_file.replace("\\", "/")
        if "/ddk/" not in norm_file and not norm_file.endswith("/excpt.h"):
            continue
        if node.get("isImplicit") or node.get("storageClass") == "static" or node.get("inline"):
            continue
        name = node.get("name", "")
        if not _is_valid_ascii_symbol(name):
            continue
        params = [c for c in node.get("inner", []) if c.get("kind") == "ParmVarDecl"]
        attrs = [c.get("kind", "") for c in node.get("inner", []) if c.get("kind", "").endswith("Attr")]
        qual = node.get("type", {}).get("qualType", "")
        is_nr = any("NoReturn" in a or "Noreturn" in a for a in attrs) or ("__attribute__((noreturn))" in qual)
        is_va = bool(node.get("variadic")) or "(...)" in qual or ", ...)" in qual
        prev = funcs.get(name)
        if prev is None:
            funcs[name] = (len(params), is_va, is_nr)
        else:
            funcs[name] = (prev[0], prev[1] or is_va, prev[2] or is_nr)
    return funcs


def load_base_inc(inc_path: pathlib.Path) -> Tuple[Dict[str, ApiRecord], Optional[str]]:
    """Loads existing entries and the `// Sources:` comment from a generated `.inc` table."""
    text = inc_path.read_text(encoding="utf-8")
    sources_match = re.search(r"^// Sources:\s*(.+)$", text, re.MULTILINE)
    sources_line = sources_match.group(1).strip() if sources_match else None

    names_match = re.search(r"static constexpr char kWin32ApiNames\[\]\s*=\s*(.*?);", text, re.DOTALL)
    if not names_match:
        raise ValueError(f"{inc_path}: could not locate kWin32ApiNames[]")
    pool_parts = re.findall(r'"([^"]*)"', names_match.group(1))
    pool = "".join(pool_parts).encode("ascii").replace(b"\\0", b"\0")

    entries_match = re.search(r"static constexpr PackedWin32ApiEntry kWin32ApiEntries\[\]\s*=\s*\{(.*?)\};", text, re.DOTALL)
    if not entries_match:
        raise ValueError(f"{inc_path}: could not locate kWin32ApiEntries[]")

    records: Dict[str, ApiRecord] = {}
    for off_s, nargs_s, flg_s, sb_s in re.findall(r"\{(\d+),(\d+),(\d+),(\d+)\}", entries_match.group(1)):
        off = int(off_s)
        end = pool.index(b"\0", off)
        name = pool[off:end].decode("ascii")
        if name in records:
            raise ValueError(f"{inc_path}: duplicate entry {name!r}")
        flg = int(flg_s)
        records[name] = ApiRecord(
            num_args=int(nargs_s),
            is_stdcall=bool(flg & K_FLAG_STDCALL),
            is_fastcall=bool(flg & K_FLAG_FASTCALL),
            is_noreturn=bool(flg & K_FLAG_NORETURN),
            is_variadic=bool(flg & K_FLAG_VARIADIC),
            is_x64_only=bool(flg & K_FLAG_X64_ONLY),
            stack_bytes=int(sb_s),
        )
    validate_records(records)
    return records, sources_line


def fetch_nuget_winmds(
    cache_dir: pathlib.Path,
    win32_ver: str,
    wdk_ver: str,
) -> Tuple[pathlib.Path, pathlib.Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "microsoft.windows.sdk.win32metadata",
            win32_ver,
            "Windows.Win32.winmd",
        ),
        (
            "microsoft.windows.wdk.win32metadata",
            wdk_ver,
            "Windows.Wdk.winmd",
        ),
    ]
    paths: List[pathlib.Path] = []
    for pkg, ver, member in specs:
        out_winmd = cache_dir / member
        if not out_winmd.is_file():
            url = f"https://api.nuget.org/v3-flatcontainer/{pkg}/{ver}/{pkg}.{ver}.nupkg"
            nupkg = cache_dir / f"{pkg}.{ver}.nupkg"
            if not nupkg.is_file():
                print(f"Downloading {url} ...", file=sys.stderr)
                urllib.request.urlretrieve(url, nupkg)
            with zipfile.ZipFile(nupkg) as zf:
                match = next(i for i in zf.infolist() if i.filename.endswith(member))
                out_winmd.write_bytes(zf.read(match.filename))
        paths.append(out_winmd)
    return paths[0], paths[1]


# ---------------------------------------------------------------------------
# Merge & C++ table emission
# ---------------------------------------------------------------------------


def merge_sources(
    win32_exports: Sequence[WinMDExport],
    wdk_exports: Sequence[WinMDExport],
    mingw_syms: Dict[str, Set[Tuple[str, int]]],
    hdr_decls: Dict[str, Tuple[int, bool, bool, str, bool]],
    x64_wdk_decls: Dict[str, Tuple[int, bool, bool]],
    base_records: Optional[Dict[str, ApiRecord]] = None,
) -> Tuple[Dict[str, ApiRecord], Dict[str, int]]:
    records: Dict[str, ApiRecord] = {}
    stats: Dict[str, int] = collections.Counter()

    if base_records is not None:
        for name, r in base_records.items():
            records[name] = ApiRecord(
                num_args=r.num_args,
                is_stdcall=r.is_stdcall,
                is_fastcall=r.is_fastcall,
                is_noreturn=r.is_noreturn,
                is_variadic=r.is_variadic,
                stack_bytes=r.stack_bytes,
                is_x64_only=r.is_x64_only,
            )
        stats["from_base_inc"] = len(records)
    else:
        # 1. Authoritative Microsoft Win32Metadata + WDKMetadata exports.
        by_name: Dict[str, List[WinMDExport]] = collections.defaultdict(list)
        for exp in list(win32_exports) + list(wdk_exports):
            by_name[exp.name].append(exp)

        for name, exps in by_name.items():
            # Prefer x86-compatible overloads for x86 stack byte sizes; fail closed if
            # two unrelated exports with the same name disagree on arity/convention.
            x86_exps = [e for e in exps if e.arch_mask & 1]
            cand = x86_exps if x86_exps else exps
            sigs = {(e.num_args, e.is_cdecl, e.is_fastcall, e.is_vararg, e.x86_stack_bytes) for e in cand}
            if len(sigs) > 1:
                # Allow x64-only vs ARM64-only variants when num_args and calling conv agree.
                arities = {(e.num_args, e.is_cdecl, e.is_fastcall, e.is_vararg) for e in cand}
                if len(arities) != 1 or x86_exps:
                    stats["winmd_ambiguous_skipped"] += 1
                    continue
            e = cand[0]
            is_nr = any(x.is_noreturn for x in exps)
            hdr = hdr_decls.get(name)
            has_nonstatic_hdr = hdr is not None and not hdr[4]
            if hdr is not None and hdr[2]:
                is_nr = True
            if name in NORETURN_METADATA_GAPS:
                is_nr = True

            rec = ApiRecord(
                num_args=K_UNKNOWN_ARITY if e.is_vararg else min(e.num_args, 254),
                is_stdcall=not e.is_cdecl and not e.is_fastcall,
                is_fastcall=e.is_fastcall,
                is_noreturn=is_nr,
                is_variadic=e.is_vararg,
                stack_bytes=0 if e.is_cdecl else min(e.x86_stack_bytes, K_MAX_VALID_STACK_BYTES),
            )

            # Correct x86 `__fastcall` exports (`@Name@N` in MinGW ntoskrnl/hal, or `FASTCALL` in WDK
            # headers such as `ObfDereferenceObjectWithTag` / `IoReadPartitionTable`) that ECMA-335
            # ImplMap encodes only as `CallConvWinapi`.
            ms = mingw_syms.get(name)
            if rec.is_stdcall:
                if ms and len(ms) == 1:
                    mcc, mn = next(iter(ms))
                    if mcc == "fastcall":
                        rec.is_stdcall = False
                        rec.is_fastcall = True
                        rec.stack_bytes = max(0, mn - 8)
                        stats["winmd_fastcall_corrected"] += 1
                elif has_nonstatic_hdr and hdr[3] == "fastcall" and (ms is None or any(mcc == "fastcall" for mcc, _ in ms)):
                    rec.is_stdcall = False
                    rec.is_fastcall = True
                    rec.stack_bytes = max(0, rec.stack_bytes - 8)
                    stats["winmd_fastcall_corrected"] += 1

            records[name] = rec
            stats["from_winmd"] += 1

        # 2. Augment with unambiguous MinGW-w64 x86 exports not present in WinMD.
        for name, ccn_set in mingw_syms.items():
            if name in records:
                continue
            if len(ccn_set) != 1:
                stats["mingw_ambiguous_skipped"] += 1
                continue
            cc, raw_n = next(iter(ccn_set))
            hdr = hdr_decls.get(name)
            has_nonstatic_hdr = hdr is not None and not hdr[4]

            if cc in ("stdcall", "fastcall"):
                eff_cc = cc
                pop_b = raw_n if cc == "stdcall" else max(0, raw_n - 8)
                num_args = K_UNKNOWN_ARITY
                is_nr = name in NORETURN_METADATA_GAPS
                if has_nonstatic_hdr:
                    h_args, h_va, h_nr, h_cc, _ = hdr  # type: ignore[misc]
                    is_nr = is_nr or h_nr
                    if not h_va:
                        if (
                            cc == "stdcall"
                            and h_cc == "fastcall"
                            and h_args >= 2
                            and raw_n >= (h_args - 2) * 4
                            and raw_n < h_args * 4
                        ):
                            # `gendef` disassembles undecorated DLL `FASTCALL` exports (`ret N`) as
                            # `stdcall @N` (e.g. `InterlockedPushListSList`: 4 args, `ret 8`).
                            eff_cc = "fastcall"
                            pop_b = raw_n
                            num_args = min(h_args, 254)
                            stats["mingw_gendef_fastcall_corrected"] += 1
                        elif h_cc == cc:
                            min_pop = h_args * 4 if cc == "stdcall" else max(0, h_args - 2) * 4
                            if pop_b >= min_pop:
                                num_args = min(h_args, 254)
                if num_args == K_UNKNOWN_ARITY:
                    if eff_cc == "stdcall" and raw_n == 0:
                        num_args = 0
                    elif eff_cc == "fastcall" and raw_n == 0:
                        num_args = 0
                    elif eff_cc == "fastcall" and raw_n == 4:
                        num_args = 1
                records[name] = ApiRecord(
                    num_args=num_args,
                    is_stdcall=(eff_cc == "stdcall"),
                    is_fastcall=(eff_cc == "fastcall"),
                    is_noreturn=is_nr,
                    is_variadic=False,
                    stack_bytes=min(pop_b, K_MAX_VALID_STACK_BYTES),
                )
                stats["from_mingw_stdcall_fc"] += 1
            elif cc == "cdecl":
                if has_nonstatic_hdr:
                    h_args, h_va, h_nr, _, _ = hdr  # type: ignore[misc]
                    records[name] = ApiRecord(
                        num_args=K_UNKNOWN_ARITY if h_va else min(h_args, 254),
                        is_stdcall=False,
                        is_fastcall=False,
                        is_noreturn=(h_nr or name in NORETURN_METADATA_GAPS),
                        is_variadic=h_va,
                        stack_bytes=0,
                    )
                    stats["from_mingw_cdecl_hdr"] += 1
                elif name in NORETURN_METADATA_GAPS:
                    records[name] = ApiRecord(
                        num_args=K_UNKNOWN_ARITY,
                        is_stdcall=False,
                        is_fastcall=False,
                        is_noreturn=True,
                        is_variadic=False,
                        stack_bytes=0,
                    )
                    stats["from_mingw_cdecl_noreturn"] += 1

        # 3. Mirror exact arities across matching `Nt*` / `Zw*` NT syscall pairs.
        for name, r in list(records.items()):
            if r.num_args != K_UNKNOWN_ARITY or r.is_variadic:
                continue
            if not (name.startswith("Nt") or name.startswith("Zw")) or len(name) <= 2:
                continue
            peer_name = ("Zw" if name.startswith("Nt") else "Nt") + name[2:]
            peer = records.get(peer_name)
            if (
                peer is not None
                and peer.num_args != K_UNKNOWN_ARITY
                and not peer.is_variadic
                and peer.is_stdcall == r.is_stdcall
                and peer.is_fastcall == r.is_fastcall
                and peer.stack_bytes == r.stack_bytes
            ):
                r.num_args = peer.num_args
                r.is_noreturn = r.is_noreturn or peer.is_noreturn
                stats["nt_zw_mirrored"] += 1

    # 4. Fill missing x64 WDK/WDM/SEH APIs and upgrade unknown-arity entries
    # without overwriting authoritative x86 stdcall/fastcall stack_bytes.
    for name, (h_args, h_va, h_nr) in x64_wdk_decls.items():
        if name in records:
            r = records[name]
            r.is_noreturn = r.is_noreturn or h_nr
            if r.num_args == K_UNKNOWN_ARITY and not r.is_variadic and not h_va:
                min_stdcall = h_args * 4
                min_fastcall = max(0, h_args - 2) * 4
                if (not r.is_stdcall or r.stack_bytes >= min_stdcall) and (
                    not r.is_fastcall or r.stack_bytes >= min_fastcall
                ):
                    r.num_args = min(h_args, 254)
                    stats["from_x64_wdk_upgraded"] += 1
        else:
            records[name] = ApiRecord(
                num_args=K_UNKNOWN_ARITY if h_va else min(h_args, 254),
                is_stdcall=False,
                is_fastcall=False,
                is_noreturn=(h_nr or name in NORETURN_METADATA_GAPS),
                is_variadic=h_va,
                is_x64_only=(not h_va),
                stack_bytes=0,
            )
            stats["from_x64_wdk_hdr"] += 1

    # 5. Fill documented MSVC runtime/EH, macro-alias, and WDK gaps.
    for gap_stat, gaps in (
        ("from_runtime_gaps", RUNTIME_ARITY_GAPS),
        ("from_wdk_gaps", WDK_ARITY_GAPS),
    ):
        for name, (nargs, cc, sbytes, nr) in gaps.items():
            if name in records:
                r = records[name]
                if r.num_args == K_UNKNOWN_ARITY and not r.is_variadic:
                    r.num_args = nargs
                r.is_noreturn = r.is_noreturn or nr
            else:
                records[name] = ApiRecord(
                    num_args=nargs,
                    is_stdcall=(cc == "stdcall"),
                    is_fastcall=(cc == "fastcall"),
                    is_noreturn=nr,
                    is_variadic=False,
                    stack_bytes=sbytes,
                )
                stats[gap_stat] += 1

    validate_records(records)
    return records, dict(stats)


def validate_records(records: Dict[str, ApiRecord]) -> None:
    """Enforces ABI invariants on every generated record before emitting C++."""
    for name, r in records.items():
        if not _is_valid_ascii_symbol(name):
            raise ValueError(f"Invalid symbol name: {name!r}")
        if r.is_stdcall and r.is_fastcall:
            raise ValueError(f"{name}: cannot be both stdcall and fastcall")
        if r.is_variadic:
            if r.num_args != K_UNKNOWN_ARITY or r.is_stdcall or r.is_fastcall or r.stack_bytes != 0:
                raise ValueError(f"{name}: invalid variadic record {r}")
        if not _is_valid_x86_stack_bytes(r.stack_bytes):
            raise ValueError(f"{name}: invalid stack_bytes={r.stack_bytes}")
        if r.is_x64_only and (r.is_stdcall or r.is_fastcall or r.stack_bytes != 0):
            raise ValueError(f"{name}: x64-only record cannot claim x86 stdcall/fastcall/stack_bytes {r}")
        if not r.is_stdcall and not r.is_fastcall and r.stack_bytes != 0:
            raise ValueError(f"{name}: cdecl record has nonzero stack_bytes={r.stack_bytes}")
        if r.num_args != K_UNKNOWN_ARITY:
            if r.is_stdcall and r.stack_bytes < r.num_args * 4:
                raise ValueError(f"{name}: stdcall stack_bytes={r.stack_bytes} < num_args*4 ({r.num_args * 4})")
            if r.is_fastcall and r.stack_bytes < max(0, r.num_args - 2) * 4:
                raise ValueError(
                    f"{name}: fastcall stack_bytes={r.stack_bytes} < max(0, num_args-2)*4 ({max(0, r.num_args - 2) * 4})"
                )


def emit_cpp_table(
    records: Dict[str, ApiRecord],
    out_path: pathlib.Path,
    sources_line: str,
) -> Tuple[int, int]:
    sorted_names = sorted(records.keys(), key=lambda s: s.encode("ascii"))

    # Build flat null-terminated ASCII string pool and packed entry rows.
    pool_chunks: List[str] = []
    entries: List[Tuple[int, int, int, int]] = []
    offset = 0
    cur_line = ""
    for name in sorted_names:
        rec = records[name]
        entries.append((offset, rec.num_args, rec.flags(), rec.stack_bytes))
        piece = name + "\\0"
        if len(cur_line) + len(piece) > 104:
            pool_chunks.append(f'    "{cur_line}"')
            cur_line = piece
        else:
            cur_line += piece
        offset += len(name) + 1
    if cur_line:
        pool_chunks.append(f'    "{cur_line}"')

    lines: List[str] = [
        "// GENERATED FILE — DO NOT EDIT BY HAND.",
        "// Regenerate with: python3 scripts/generate_win32_abi_db.py",
        f"// Sources: {sources_line}",
        f"// Entries: {len(entries)} | Name pool bytes: {offset}",
        "// clang-format off",
        "",
        "struct PackedWin32ApiEntry {",
        "  uint32_t name_off;",
        "  uint8_t num_args;",
        "  uint8_t flags;",
        "  uint16_t stack_bytes;",
        "};",
        "static_assert(sizeof(PackedWin32ApiEntry) == 8);",
        "",
        f"inline constexpr uint8_t kWin32FlagStdcall = {K_FLAG_STDCALL}u;",
        f"inline constexpr uint8_t kWin32FlagFastcall = {K_FLAG_FASTCALL}u;",
        f"inline constexpr uint8_t kWin32FlagNoreturn = {K_FLAG_NORETURN}u;",
        f"inline constexpr uint8_t kWin32FlagVariadic = {K_FLAG_VARIADIC}u;",
        f"inline constexpr uint8_t kWin32FlagX64Only = {K_FLAG_X64_ONLY}u;",
        "",
        f"inline constexpr size_t kWin32ApiNamesSize = {offset}u;",
        "static constexpr char kWin32ApiNames[] =",
    ]
    lines.extend(pool_chunks[:-1])
    lines.append(pool_chunks[-1] + ";")
    lines.append("")
    lines.append("static constexpr PackedWin32ApiEntry kWin32ApiEntries[] = {")
    # Pack 4 entries per line to keep file compact while readable.
    row_buf: List[str] = []
    for off, nargs, flg, sb in entries:
        row_buf.append(f"{{{off},{nargs},{flg},{sb}}}")
        if len(row_buf) == 6:
            lines.append("    " + ", ".join(row_buf) + ",")
            row_buf.clear()
    if row_buf:
        lines.append("    " + ", ".join(row_buf) + ",")
    lines.append("};")
    lines.append("")
    lines.append("// clang-format on")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return len(entries), offset


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--win32-winmd", type=pathlib.Path, help="Path to Windows.Win32.winmd")
    ap.add_argument("--wdk-winmd", type=pathlib.Path, help="Path to Windows.Wdk.winmd")
    ap.add_argument("--fetch-nuget", type=pathlib.Path, help="Cache dir to fetch official NuGet .winmd packages")
    ap.add_argument("--win32-version", default=DEFAULT_WIN32_METADATA_VER)
    ap.add_argument("--wdk-version", default=DEFAULT_WDK_METADATA_VER)
    ap.add_argument("--mingw-lib32-dir", type=pathlib.Path, help="MinGW-w64 lib32 dir with *.def or lib*.a")
    ap.add_argument("--mingw-include-dir", type=pathlib.Path, help="MinGW-w64 include dir for clang header AST")
    ap.add_argument("--base-inc", type=pathlib.Path, help="Existing generated .inc table used as high-precedence base")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("src/win32_abi_db_table.inc"))
    args = ap.parse_args(argv)

    win32_path, wdk_path = args.win32_winmd, args.wdk_winmd
    if args.fetch_nuget:
        win32_path, wdk_path = fetch_nuget_winmds(args.fetch_nuget, args.win32_version, args.wdk_version)

    x64_wdk_decls = load_clang_x64_wdk_header_decls(args.mingw_include_dir) if args.mingw_include_dir else {}

    base_records: Optional[Dict[str, ApiRecord]] = None
    win32_exports: List[WinMDExport] = []
    wdk_exports: List[WinMDExport] = []
    mingw_syms: Dict[str, Set[Tuple[str, int]]] = {}
    hdr_decls: Dict[str, Tuple[int, bool, bool, str, bool]] = {}

    if win32_path and wdk_path:
        win32_exports, win32_res = parse_winmd_exports(win32_path)
        wdk_exports, _ = parse_winmd_exports(wdk_path, extra_resolvers=[win32_res])
        mingw_syms = load_mingw_lib32(args.mingw_lib32_dir) if args.mingw_lib32_dir else {}
        hdr_decls = load_clang_header_decls(args.mingw_include_dir) if args.mingw_include_dir else {}
        sources_line = (
            f"Microsoft.Windows.SDK.Win32Metadata ({args.win32_version}), "
            f"Microsoft.Windows.WDK.Win32Metadata ({args.wdk_version})"
            + (", MinGW-w64 lib32 import metadata" if mingw_syms else "")
            + (", MinGW-w64 C/WDK headers (clang AST)" if hdr_decls else "")
            + (", MinGW-w64 x64 WDK/SEH headers (clang AST)" if x64_wdk_decls else "")
        )
    elif args.base_inc:
        base_records, base_sources = load_base_inc(args.base_inc)
        sources_line = base_sources or f"base ({args.base_inc.name})"
        x64_tag = "MinGW-w64 x64 WDK/SEH headers (clang AST)"
        if x64_wdk_decls and x64_tag not in sources_line:
            sources_line = f"{sources_line}, {x64_tag}"
    else:
        ap.error("Provide --win32-winmd and --wdk-winmd, --fetch-nuget <cache_dir>, or --base-inc <path>")

    records, stats = merge_sources(win32_exports, wdk_exports, mingw_syms, hdr_decls, x64_wdk_decls, base_records)
    n_entries, pool_bytes = emit_cpp_table(records, args.out, sources_line)
    rodata_kb = (pool_bytes + n_entries * 8) / 1024.0
    print(
        f"Generated {args.out}: {n_entries} entries, {pool_bytes} name bytes "
        f"(~{rodata_kb:.1f} KiB .rodata) | stats={stats}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
