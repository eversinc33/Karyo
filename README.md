<p align="center">
  <img src="docs/logo.png" alt="KARYO Logo" style="width: 300px">
  <h1 align="center">Karyo</h1>
  <p align="center"><a href="README.zh-Hans-CN.md">简体中文</a></p>
  <p align="center">Agent-first binary lifter and bin2bin devirtualization/deobfuscation framework.</p>
</p>

<p align="center">
  <a href="https://github.com/eversinc33/Karyo/actions"><img src="https://github.com/eversinc33/Karyo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/version-0.1-blue" alt="C++">
  <a href="https://github.com/eversinc33/Karyo/blob/main/LICENSE"><img src="https://img.shields.io/github/license/eversinc33/Karyo?style=flat&colorA=222222&colorB=58A6FF" alt="License"></a>
  <img src="https://img.shields.io/badge/core-c++-blue" alt="C++">
  <img src="https://img.shields.io/badge/API-python-blue" alt="Python">
</p>

**Karyo** is an **Agent-First** devirtualization, deobfuscation and binary lifting framework, integrating LLVM, SLEIGH, Bitwuzla, CoBRA and Unicorn, targeting Windows x86 (32 and 64bit) PEs. Lifting puts you back on the same level that compile-time obfuscators are working on, and Karyo is designed to make this as friction-less as possible.

### Features & Architecture

Karyo models deobfuscation as a programmable lifting pipeline (x86 -> P-Code -> LLVM) and works as a bin2bin deobfuscation **framework**—not a one-click out-of-the-box unpacker or devirtualizer, but a set of composable C++/Python primitives for writing target-specific hooks, custom IR passes, overlays, and binary patches.

- **Python API:** Agents use the framework by writing python scripts using the Karyo API.
- **Transactional Workspace (`state.sqlite`):** Every deobfuscation pass happens inside an `experiment` branch. Agents can inspect lifted LLVM IR, verify equivalence, and `commit` or `rollback` at any step. This enables an explorative/experimental approach.
- **SLEIGH -> LLVM 19 Lifter:** Lifts x86/x64 instructions via Ghidra P-Code into LLVM IR, preserving exact instruction semantics.
- **Layered `OverlayMap`:** Layer virtual memory snapshots (e.g., decrypted bytecode, unpacked `.data`, or runtime-initialized VM handler tables) on top of the original image.
- **VPC-Sensitive Concolic Explorer:** Explores virtualized or obfuscated functions with a configurable `NodeKey` to lift VM handlers into flat LLVM IR.
- **Deobfuscation Passes & CoBRA MBA:** Includes various common deobfuscation passes and Trail of Bits' `CoBRA` MBA simplifier.
- **Various binary manipulation primitives** to aid in writing simpler deobfuscation passes and patching binaries.
- **Formal & Differential Verification (`Bitwuzla` + `Unicorn`):** Proves IR equivalence via `smt.verify_equiv` (`QF_BV` + `Array` + `UF`) and runs side-by-side Unicorn emulation (`verify_by_emulation`) against the original binary.
- **bin2bin:** Compiles LLVM IR to Windows COFF and places deobfuscated code in-place (or in a fallback section), adjusting relocations.

### Getting started

#### 1. Build the Docker image

Karyo bundles LLVM 19, LIEF, Zydis, Unicorn, Bitwuzla, SLEIGH, and CoBRA inside a single Docker image so there are no host dependency issues:

```bash
git clone https://github.com/eversinc33/Karyo.git
cd Karyo
docker build -t karyo .
```

#### 2. Install the agent skill

The skill contains the documentation for your agent to use **Karyo** (including how to run the container with a mounted persistent workspace). Copy [`skills/karyo/SKILL.md`](skills/karyo/SKILL.md) into your agent's skills directory.

#### 3. Use it 

Prompt your agent, e.g.:

> Load the `karyo` skill and fold the string encryption in `sample.exe`

or

> Devirtualize the anti-cheat driver `sample.sys`

### Examples

[examples](examples/) contains Karyo-script examples.

* Devirtualizer for a VMProtect 3.0.9 (x86) crackme ([`examples/vm-vmp3.0.9/devirtualize.py`](examples/vm-vmp3.0.9/devirtualize.py))
* Devirtualizer for VMProtect 3.9.4 (x64) single VM ([`examples/vm-vmp3.9.4/devirtualize.py`](examples/vm-vmp3.9.4/devirtualize.py))
* Devirtualizer for the AuraStealer VM 1.8.1 (x64) ([`examples/vm-aurastealer/devirtualize.py`](examples/vm-aurastealer/devirtualize.py))
* Devirtualizer & dynamic API resolver for Tencent VM (`.tvm0`, x64) binaries & kernel drivers ([`examples/vm-tvm/devirtualize.py`](examples/vm-tvm/devirtualize.py), [`examples/vm-tvm/resolve_apis.py`](examples/vm-tvm/resolve_apis.py))
* XOR string-table decoder & optimizer ([`examples/structured-ir-xor-fold/solve.py`](examples/structured-ir-xor-fold/solve.py))

Devirtualized Tencent VM DriverEntry for ACE:

![](./docs/tvm.jpeg)

### Disclaimer

**Karyo** is experimental software, and as any software, not free of bugs. Feel free to [report bugs and request features via GitHub Issues](https://github.com/eversinc33/Karyo/issues). Please include a minimal reproducer (or the sample) and the relevant logs.

### License and Attribution

All original material in this repository is licensed under the [MIT License](LICENSE), except for the vendored third-party modules under `third_party/`, which retain their respective licenses:

- [`third_party/sleigh/`](third_party/sleigh/) (Ghidra SLEIGH) — **Apache License 2.0** ([`LICENSE`](third_party/sleigh/LICENSE))
- [`third_party/cobra/`](third_party/cobra/) (Trail of Bits CoBRA) — **Apache License 2.0** ([`LICENSE`](third_party/cobra/LICENSE))

External system dependencies linked at build time include LLVM 19 (Apache-2.0 with LLVM Exception), LIEF (Apache-2.0), Zydis (MIT), Bitwuzla (MIT), SQLite3 (Public Domain), zstd (BSD-3-Clause), nanobind (BSD-3-Clause), and Unicorn Engine (**GPL-2.0-only**). Karyo is distributed as source code only (build locally via `Dockerfile` or CMake) rather than pre-built binaries or images.
