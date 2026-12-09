<p align="center">
  <img src="docs/logo.png" alt="KARYO Logo" style="width: 300px">
  <h1 align="center">Karyo</h1>
  <p align="center"><a href="README.md">English</a></p>
  <p align="center">以智能体为核心（Agent-first）的二进制提升器与 bin2bin 反虚拟化/反混淆框架。</p>
</p>

<p align="center">
  <a href="https://github.com/eversinc33/Karyo/actions"><img src="https://img.shields.io/github/actions/workflow/status/eversinc33/Karyo/ci.yml?style=flat&colorA=222222&colorB=3FB950" alt="CI"></a>
  <a href="https://github.com/eversinc33/Karyo/blob/main/LICENSE"><img src="https://img.shields.io/github/license/eversinc33/Karyo?style=flat&colorA=222222&colorB=58A6FF" alt="License"></a>
  <img src="https://img.shields.io/badge/core-c++-blue" alt="C++">
  <img src="https://img.shields.io/badge/API-python-blue" alt="Python">
</p>

**Karyo** 是一个 **Agent-First（智能体优先）** 的反虚拟化、反混淆与二进制提升（Binary Lifting）框架，集成了 LLVM、SLEIGH、Z3、CoBRA 和 Unicorn，面向 Windows x86（32 位与 64 位）PE 文件。将机器码提升至中间表示（IR）能让你与所对抗的混淆器站在同一抽象层级上，而 Karyo 的设计目标正是让这一过程尽可能低摩擦、高可控。

除本 README 外，Karyo 的其余代码完全由 Google 的 `Gemini 4` 生成。

### 特性与架构

Karyo 将反混淆建模为一条可编程的提升流水线（x86 -> SLEIGH -> LLVM），作为一个 bin2bin 反混淆**框架**工作——它不是一个开箱即用的“一键脱壳/反虚拟化”工具，而是一组可组合的 C++/Python 原语，用于编写针对特定目标的钩子（hook）、自定义 IR Pass、内存覆盖层（overlay）以及二进制补丁。

- **Python API：** 智能体通过调用 Karyo API 编写 Python 脚本来驱动整个分析与反混淆流程。
- **事务性工作区（`state.sqlite`）：** 每次反混淆尝试都在独立的 `experiment` 分支中执行。智能体可在任意步骤检查提升后的 LLVM IR、验证语义等价性，并执行 `commit`（提交）或 `rollback`（回滚），支持探索式/实验式工作流。
- **SLEIGH -> LLVM 19 提升器：** 通过 Ghidra SLEIGH 将 x86/x64 指令精准提升为 LLVM IR，完整保留底层指令语义。
- **分层 `OverlayMap`：** 可在原始镜像之上叠加虚拟内存快照（例如解密后的字节码、脱壳后的 `.data` 段，或运行时初始化的 VM Handler 表）。
- **VPC 感知的混合符号执行器（Concolic Explorer）：** 通过可配置的 `NodeKey` 探索虚拟化或混淆函数，将 VM Handler 展开并提升为扁平化的 LLVM IR。
- **反混淆 Pass 与 CoBRA MBA 化简：** 内置多种常用反混淆 Pass，并集成 Trail of Bits 的 `CoBRA` MBA（混合布尔算术）化简器。
- **丰富的二进制操作原语：** 便于编写简洁的反混淆 Pass 以及对目标二进制进行打补丁操作。
- **形式化与差分验证（`Z3` + `Unicorn`）：** 通过 `z3.verify_equiv`（`QF_BV` + `Array` + `UF`）证明 IR 等价性，并通过 Unicorn 并行模拟执行（`verify_by_emulation`）与原始二进制进行对照验证。
- **bin2bin 重编译与回写：** 将优化后的 LLVM IR 编译为 Windows COFF 目标文件，将反混淆后的代码原地回写（或写入新增节区）并自动修正重定位。

### 快速开始

#### 1. 构建 Docker 镜像

Karyo 将 LLVM 19、LIEF、Zydis、Unicorn、Z3、SLEIGH 和 CoBRA 全部打包进单一 Docker 镜像中，避免宿主机环境依赖问题：

```bash
git clone https://github.com/eversinc33/Karyo.git
cd Karyo
docker build -t karyo .
```

#### 2. 安装智能体 Skill

Skill 文档包含了供智能体使用 **Karyo** 的完整说明（包括如何挂载持久化工作区运行容器）。请将 [`skills/karyo/SKILL.md`](skills/karyo/SKILL.md) 复制到你的智能体 skills 目录中。

#### 3. 开始使用

向你的智能体发送提示词，例如：

> 加载 `karyo` skill，并对 `sample.exe` 中的字符串加密进行常量折叠

或者：

> 对反作弊驱动 `sample.sys` 进行反虚拟化

### 示例

[examples](examples/) 目录包含了多个 Karyo 脚本示例：

* VMProtect 3.0.9 (x86) CrackMe 反虚拟化脚本（[`examples/vm-vmp3.0.9/devirtualize.py`](examples/vm-vmp3.0.9/devirtualize.py)）
* VMProtect 3.9.4 (x64) 反虚拟化脚本（[`examples/vm-vmp3.9.4/devirtualize.py`](examples/vm-vmp3.9.4/devirtualize.py)）
* AuraStealer VM 1.8.1 (x64) 反虚拟化脚本（[`examples/vm-aurastealer/devirtualize.py`](examples/vm-aurastealer/devirtualize.py)）
* 腾讯虚拟化保护（Tencent VM，`.tvm0`，x64）二进制及内核驱动的反虚拟化与动态 API 解析脚本（[`examples/vm-tvm/devirtualize.py`](examples/vm-tvm/devirtualize.py)、[`examples/vm-tvm/resolve_apis.py`](examples/vm-tvm/resolve_apis.py)）
* 基于结构化 IR 的 XOR 字符串表解密与优化示例（[`examples/structured-ir-xor-fold/solve.py`](examples/structured-ir-xor-fold/solve.py)）

反虚拟化后的 ACE 驱动 Tencent VM `DriverEntry` 效果展示：

![](./docs/tvm.jpeg)

### 免责声明

**Karyo** 目前为实验性软件，与任何软件一样难免存在缺陷。欢迎通过 [GitHub Issues](https://github.com/eversinc33/Karyo/issues) 反馈 Bug 或提出功能建议，提交时请尽量附上最小复现用例（或样本）及相关日志。

### 许可证与致谢

本仓库中所有原创内容均采用 [MIT 许可证](LICENSE) 发布；`third_party/` 目录下的第三方源码模块保留其原有许可证：

- [`third_party/sleigh/`](third_party/sleigh/)（Ghidra SLEIGH）— **Apache License 2.0**（[`LICENSE`](third_party/sleigh/LICENSE)）
- [`third_party/cobra/`](third_party/cobra/)（Trail of Bits CoBRA）— **Apache License 2.0**（[`LICENSE`](third_party/cobra/LICENSE)）

构建时链接的外部系统依赖包括：LLVM 19（Apache-2.0 with LLVM Exception）、LIEF（Apache-2.0）、Zydis（MIT）、Z3（MIT）、SQLite3（Public Domain）、zstd（BSD-3-Clause）、nanobind（BSD-3-Clause）以及 Unicorn Engine（**GPL-2.0-only**）。Karyo 仅以源代码形式分发（请通过 `Dockerfile` 或 CMake 在本地构建），不提供预编译二进制文件或镜像。
