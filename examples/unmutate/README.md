# Generic Code Mutation Remover (`unmutate.py`)

Simple, protector-agnostic CLI example built on **Karyo** (`import karyo`) for reverse engineers analyzing unpacked Windows x86 / x86-64 binaries protected with native **code mutation** (junk arithmetic, dead flag/bit-twiddling, jump chains, and opaque branches).

Because `unmutate.py` relies purely on Karyo's generic CFG exploration, SLEIGH $\rightarrow$ LLVM IR lifting, standard optimization/deobfuscation passes, and PE re-emission—with no protector-specific patterns or handlers—it works generically across obfuscators and protectors.

## Workflow

1. **Build the Karyo Docker image once** (from the repository root):
   ```bash
   docker build -t karyo .
   ```
2. **Unpack the target PE & rebuild imports** (if packed), placing it in your current working directory.
3. **Explore, lift, optimize, and patch mutated functions** via Docker (mounting `$PWD` to `/work`):
   ```bash
   # Target specific mutated function VAs (x64)
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" karyo \
       python3 /opt/karyo/examples/unmutate/unmutate.py \
       --binary /work/unpacked.exe \
       --func 0x1406158ca 0x140615a88 0x140614459 \
       --out /work/unmutated.exe

   # 32-bit x86 functions using custom / MSVC LTCG register arguments (`eax`, `ecx`, ...)
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" karyo \
       python3 /opt/karyo/examples/unmutate/unmutate.py \
       --binary /work/unpacked_x86.exe \
       --func 0x49d251 0x4df7f6 0x4e107d --raw-state \
       --out /work/unmutated_x86.exe

   # Auto-discover up to 5 mutated functions in executable sections
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" karyo \
       python3 /opt/karyo/examples/unmutate/unmutate.py \
       --binary /work/unpacked.exe \
       --auto 5 \
       --out /work/unmutated.exe
   ```
4. **Inspect the output PE in IDA Pro / Hex-Rays:** `unmutate.py` prints each `original_va -> body=<.karyo VA>` mapping; jump to the `.karyo` body (or follow the detour from `original_va`) for clean decompiled C.

## Options

| Flag | Description |
| :--- | :--- |
| `--binary PATH` | Input unpacked PE32 / PE32+ executable (required). |
| `--func VA [...]` | One or more mutated function VAs (hex or decimal). |
| `--auto [N]` | Auto-discover up to `N` mutated native function candidates when `--func` is omitted (default `10`). |
| `--out PATH` | Emit patched PE with cleaned native code in `.karyo` and entry detours. |
| `--dump-ir DIR` | Save cleaned LLVM `.ll` IR files per function. |
| `--raw-state` | Lift with `raw_state_abi=True` and patch with `use_raw_state_shim=True` (preserves non-standard x86-32 LTCG/`__usercall` register inputs). |
| `--abi CC` | Optional explicit x86 calling convention (`cdecl`, `stdcall`, `fastcall`, `thiscall`; pair with `--num-args`). |
| `--smt` | Use `DEOBF_SMT_PIPELINE` (Bitwuzla + CoBRA) instead of `DEOBF_STANDARD_PIPELINE`. |
| `--resolve-indirect` | Run iterative indirect-jump CFG recovery before lifting (also enabled automatically if unresolved indirect branches are detected). |
| `--concolic` | Use concolic exploration (auto-inlines outlined mutation gadgets, scattered `.text` code caves, and x86-32 `__chkstk`; also triggered automatically as fallback). |
| `--only-sound` | Strict fail-closed mode: refuse to patch x86-32 functions with unproven indirect-call ABIs (e.g. when you plan to execute or emulate the patched binary). |

> **Static analysis vs. executable patches:** By default, `unmutate.py` optimizes for **static analysis coverage** in IDA Pro / Hex-Rays—when an x86-32 indirect call's exact calling convention / stack-pop count cannot be proven, it falls back to default `cdecl` lowering (logged as `[concolic/analysis]`) so the function still decompiles cleanly for human inspection, even though that call site may not execute safely at runtime. Pass `--only-sound` to skip such functions and emit only ABI-verified, runnable patches.

## Validation Summary

Tested end-to-end across **15 distinct real-world unpacked Windows malware samples** (7 x86-32 + 8 x86-64, spanning MSVC, MinGW, and Delphi toolchains, multiple protector eras, custom/renamed section layouts, and `.fptable`), unmutated with `unmutate.py`, and audited in IDA Pro 9.2 Hex-Rays (**45/45 `CLEAN`** — zero decompiler warnings, zero remaining mutation junk, every function concretely interpretable) plus Unicorn differential emulation:

| # | Sample (SHA-256 prefix) | Arch | Toolchain / Layout | Unmutated Functions & Interpreted Semantics (3/3 `CLEAN` in Hex-Rays) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `751a2dea98572de3` | x86 | PE32 (2018) | `0x7c7540` (XOR+ROL `strcmp`), `0x7c76a1` (`LzmaDec_WriteRem`), `0x7e5e3c` (`LzmaDec_DecodeReal`) [`--raw-state`] |
| 2 | `b4b88ce4be234961` | x86 | PE32 (2020) | `0x4e3b4f` (`VirtualBox`/`VMware`/`Parallels` anti-VM scan), `0x56404a` (XOR+ROL `strcmp`), `0x4c1f4e` (`LzmaDec_WriteRem`) [`--raw-state`] |
| 3 | `50688b5a4d526d45` | x86 | PE32 (`.fptable`) | `0x49d251` (RC5-32/15 encrypt), `0x4df7f6` (encrypted-limb RSA bignum mul), `0x4e107d` (RC5-32/15 4-block decrypt) [`--raw-state`] |
| 4 | `5a2d63f9a60ec5a2` | x64 | PE32+ (multi-section) | `0x1406158ca` (XOR anti-VM signature scan), `0x140615a88` (XOR+ROL `strcmp`), `0x140614459` (standalone `LzmaDecode`) |
| 5 | `8b7c383b917dcca3` | x64 | PE32+ (multi-section + `.fptable`) | `0x14022511b` (`QEMU`/`Oracle`/`innotek`/`VirtualBox`/`VMware`/`Parallels` anti-VM scan), `0x1402255fb` (PE base reloc applier), `0x14022579d` (XOR+ROL `strcmp`) |
| 6 | `c8c7906ca57a3894` | x86 | PE32 (MinGW) | `0x4a0972` (`VirtualBox`/`VMware`/`Parallels` anti-VM scan), `0x4a138c` (`LzmaDec_WriteRem`), `0x4a37db` (XOR+ROL `strcmp`) [`--raw-state`] |
| 7 | `d5b34f228eaea411` | x86 | PE32 (MSVC 14.10) | `0x6ee51e` (`VirtualBox`/`VMware`/`Parallels` anti-VM scan), `0x717bb6` (XOR+ROL `strcmp`), `0x8a03b9` (XOR+ROL `stricmp`) [`--raw-state`] |
| 8 | `3dc3ff3e0ce6de9b` | x86 | PE32 (Delphi) | `0x6b8b43` (XOR+ROL `strcmp`), `0x8c7a47` (UTF-16LE `VS_VERSIONINFO` `"FileVersion"` scanner), `0x928fa4` (`VirtualBox`/`VMware`/`Parallels` anti-VM scan) [`--raw-state`] |
| 9 | `a1fdda1094144b25` | x86 | PE32 (Delphi `CODE`) | `0x68e502` (UTF-16LE `VS_VERSIONINFO` `"FileVersion"` scanner), `0x6b4c6d` (XOR+ROL `stricmp`), `0x709620` (standalone `LzmaDecode`) [`--raw-state`] |
| 10 | `5fd81a58c6bb9c59` | x64 | PE32+ (MSVC 14.44) | `0x14004b8c0` (RC5-32/15 encrypt w/ masked subkeys), `0x1403d4544` (`LzmaDec_WriteRem`), `0x1403d47f1` (`LzmaDec_TryDummy`) |
| 11 | `b25c4d9504e10972` | x64 | PE32+ (MSVC 14.0) | `0x14075e8a0` (standalone `LzmaDecode`), `0x14075fd4c` (XOR+ROL DLL name decrypt + `LoadLibraryA`), `0x140760596` (PE base reloc applier) |
| 12 | `8e14ca0d21c49f3f` | x64 | PE32+ (multi-section) | `0xd302a6` (standalone `LzmaDecode`), `0xd31e4a` (XOR+ROL module name decrypt + `GetModuleHandleA`), `0xd31f4e` (PE base reloc applier) |
| 13 | `3ca9d84b78a43ac6` | x64 | PE32+ (`.fptable`, DLL `0x180000000`) | `0x1801a108d` (x64 SEH stack-wipe + `ContextRecord->Rip` redirect), `0x18036ada6` (standalone `LzmaDecode`), `0x18036cace` (PE base reloc applier) |
| 14 | `bbb2b329ecc1394e` | x64 | PE32+ (MSVC 14.29) | `0x1402e5876` (lazy-cached XOR+ROL blob decryptor), `0x1405c6c20` (standalone `LzmaDecode`), `0x1405c88fc` (PE base reloc applier) |
| 15 | `e9b0ad35e141a14d` | x64 | PE32+ (custom sections `.EDEN0`/`.EDEN1`) | `0x14033fff0` (masked-descriptor XOR+ROL blob decryptor), `0x1406cc775` (standalone `LzmaDecode`), `0x1406ce417` (PE base reloc applier) |
