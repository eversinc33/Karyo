<p align="center">
  <img src="docs/logo.png" alt="KARYO Logo" style="width: 300px">
  <h1 align="center">Karyo</h1>
  <p align="center"><a href="README.md">English</a></p>
  <p align="center">以智能体为核心（Agent-first）的二进制提升器与 bin2bin 反虚拟化/反混淆框架。</p>
</p>

<p align="center">
  <a href="https://github.com/eversinc33/Karyo/actions"><img src="https://github.com/eversinc33/Karyo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/version-0.2.2-blue" alt="Version">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="Version">
  <img src="https://img.shields.io/badge/core-c++-blue" alt="C++">
  <img src="https://img.shields.io/badge/API-python-blue" alt="Python">
</p>

**Karyo** 是一个 **Agent-First（智能体优先）** 的反虚拟化、反混淆与二进制提升（Binary Lifting）框架，集成了 LLVM、SLEIGH、Bitwuzla、CoBRA 和 Unicorn，面向 Windows x86（32 位与 64 位）PE 文件。将机器码提升至中间表示（IR）能让你与所对抗的混淆器站在同一抽象层级上，而 Karyo 的设计目标正是让这一过程尽可能低摩擦、高可控。

### Android 静态分析（本分支）

Windows 运行 `karyo-android.cmd app.apk`，默认输出 JSON。支持 APK、多 DEX、四种 ABI 的 ELF 共享库、指定函数反汇编及 IL2CPP 元数据文件关联。[安装、使用及限制](docs/android.md)。

如需 ARM LLVM IR，先运行 `python -m pip install ".[arm-llvm]"`，再运行 `python -m karyo_android libdemo.so --symbol sum_two --llvm > sum.ll`。分析 APK 时将 `libdemo.so` 换成 `app.apk --member lib/arm64-v8a/libdemo.so`。验证后的 IR 默认接收两个形参（`i32` R0/R1 或 `i64` X0/X1），可用 `--arg-count N` 增加 R2/R3 或 X2..X7，不推断 C 签名。只分析有限指令范围内的整数返回值，默认要求路径无环，不执行目标代码，不使用 JIT 或 Windows PE 后端。

将 `--llvm` 换成 `--decompile` 可输出定宽整数伪代码。`unroll=0` 仍拒绝环；`--unroll N`（1..64）在固定栈限制内约束每条迹的基本块访问次数。未开启 `path_split` 时，沿途条件和间接目标必须可静态确定。`--inline-depth N`（1..8）可内联选中字节范围内已知的 ARM32/Thumb/AArch64 本地直接调用及已证明单一目标的本地间接调用。可写 global scratch 合流保留任一前驱可能写过的每个字节，包含内联 callee 的跨调用写入；除非每条 incoming 都提供可相等或 PHI 合并的 IR 字节值，否则该字节保持未知，读取沿用 `partial prior store` 拒绝，绝不回退 ELF/BSS 初值。嵌套合流与单前驱 copy 保留 may-write 记录；后续 store 定义全部所读字节才恢复可读，部分覆盖仍拒绝。各路均已定义的字节 PHI 与不同从未写入地址的未重定位 ELF/BSS 初值读取保留。寄存器/stack 规则与 `_unroll` 每迹无 join 的行为不变。不新增 public API、按前驱补初值、完整跨函数 ABI/全局运行态建模或通用所有路径等价求解。间接地址事实可跨可达基本块传播，只有所有到达路径均已定义时才合并，最多 8 个值。`CALL`/`CALLIND` 的 callee 边接收调用点尚存的已证明整数常量，同一 physical callee 合并全部入边，仅对每条 incoming 均已定义的绑定保留最多 8 值的完整并集。显式 `inline_depth=1..8` 时，仅 local direct `CALL` 或完整 singleton local `CALLIND`，且 continuation 为不同于 target 的已列出 `IMARK`，才按有界 physical callsite 栈匹配 `RETURN`，将 callee 当前整数事实送回对应 continuation。所有 context 仍共享同一 physical block 的 incoming env，完整合流最多 8 值，晚到 unknown/backedge 会撤销 indirect、LOAD 和 mode proof。默认深度 0、未知/多目标/非 local 调用及 target 与 continuation 重合时仍清空 continuation 事实，已建模 callee 没有 return 则不会凭空到达 continuation。这里只路由整数事实，不恢复旧 caller 值、不假设 saved registers、不引入 ABI return summaries。physical/context 状态及所有 工作共享既有预算，Graph/lifter 仍在输出前校验 inline depth、return link、SP 和 ISA，不新增 public API、完整跨函数 ABI 或栈参数，失败不返回部分 IR。`CALLOTHER` 默认清空整数事实；仅精确的 SLEIGH `setISAMode()` 形状（无输出，唯一输入为名称恰为 `setISAMode` 的常量 userop 编号，无其它参数），且同一有限集合分析证明 TB 的完整值集合恰为当前 listing 固定 ISA bit（ARM 为 `{0}`、Thumb 为 `{1}`）时才保留。Graph 与 lifter 共享已证明的 P-Code index，迟到入边或回边使证明失效时撤销旧记录。除匹配 return 例外外，缺少模式上下文、TB 缺失/未知/mixed/不匹配、重叠写入和未知 userop 仍使事实失效，非 return 路径拒绝；`call_site` 不再是跳过全部模式效应的理由。return 保留原 symbolic-link 例外。显式启用 inline 时，只有与匹配 RETURN 位于同一真实 IMARK 的精确模式效应，才可在 TB 不可用或完整值集合为 {0,1} 时转发 callee 当前整数事实，但不记作固定 ISA 证明；最终 lifter 仍在输出前核验保存的 call-site link 和 SP。已知错误 TB、未匹配或混入 root 的 return、其它指令或 effect 形状和深度零保持保守，未建模 callee 入边也不得借用外层返回上下文。有限标量子集新增双已知有限操作数的精确 `INT_EQUAL`/`INT_NOTEQUAL`，不猜测 unknown 比较。仅投影整数结果，不建立完整模式状态，不支持跨模式或多 ISA 混合 listing。只有不含 `CALLOTHER`、`LOAD` 或间接转移的纯直接分支图可跳过常量分析；mode-only 图仍须在原预算内计算证明。掩码索引分析支持 `INT_AND` 的一个未知整数与一个已证明有限 mask 集合：在共享工作预算内保留输出位宽下最多 8 值的完整子掩码并集。无环间接跳转通过显式条件分派保留所有已证明的本地目标。只读表可从完整的有限地址集（最多 8 个）读取小端值，每个字节必须唯一映射、文件支持且未重定位；IR 按真实地址选择，不猜测索引范围。未知、越出指令范围或超限的候选以及多目标 `CALLIND` 均报错；外部调用与未建模的 ISA 模式切换仍不支持。仅 `--native` 和 `emit_android_object()` 需要在 `PYTHONPATH` 中加入新构建的 `_karyo_native` 所在目录；`emit_android_object(llvm_ir)` 可生成可重定位的 AArch64/ARM/Thumb ELF 目标文件，不链接也不执行。参见 [tiny_vm 示例](docs/android.md#示例静态展开自编的-tiny_vm)。

未新增 public API。`unroll>0` 允许含环图中存在完整已证明、最多 8 个目标的 `BRANCHIND`。每次到达分派点，先用共享 LLVM 前缀静态探针证明实际 SSA 目标是否为常量；若是，仅走对应的已证明候选，绝非猜首个或末个目标。若仍为 symbolic 完整有限目标，必须 `path_split=True`（`--path-split`），按原真实整数目标相等比较的 `br i1` 分派链拆为全部候选的独立路径。每条迹的 visits 与 state 独立，仅在对应分派边具体化完全同一 SSA 目标值的副本，不推断窄视图未知高位，后续写入正常覆盖。仅现有含环 `_unroll` + `path_split` 路径新增精确条件边事实，复用间接边特化路径。符号 `CBRANCH` 仍为真实 `br i1`，两个子路径独立。沿真实比较边传播布尔真值与等值整数常量，仅特化 exact SSA identity 的同值状态项（包括真实 `COPY` 副本）。支持布尔 `zext`/`sext`、`i1 xor`/not，以及 `eq` taken / `ne` fallthrough 证明的常量相等（左右对称）。仅实际符号 `CBRANCH` 子路径上，LLVM `i1` AND=true 推导两操作数均为 true，OR=false 推导两操作数均为 false，可沿上述包装与 literal `eq`/`ne` 事实嵌套传播；AND=false / OR=true 不猜操作数，不等于任意整数位运算反演，`BRANCHIND` 不变。一般 n-bit 非零值不猜成 1，`trunc` 窄视图不反推宽寄存器未知高位，覆盖写入自然替换事实。全部轨迹共享原有 1024 个输出块（含分派链块）、100000 个操作和 LLVM 前缀探针、边事实推导与所有 pending 事实处理共用的 500000 个工作单元预算。任一路超限、无限循环或预算耗尽，整次调用抛出 `ValueError`，不输出部分 IR。不新增 SMT 路径约束、任意不等式范围、循环不变式或通用不可行路径证明。这些精确事实可支持更多 handler 内 flag 驱动的常量地址并消除一类伪超限轨迹，其它实际不可行超限迹仍可能导致整次调用被保守拒绝。现有单目标规则、只读表、掩码和完整性要求不变，多目标 `CALLIND` 与未建模 ISA 效果仍拒绝。

可选 `.[arm-smt]` 提供 `solve_projection()` / `find_input_for_return()`，以及比较两份返回值投影的 `verify_projection(reference_ir, candidate_ir)`，输出等价性、反例与逐路径回归输入；`--native --smt` 会先证明清理前后等价。可选 `.[arm-emu]` 提供 `emulate_projection()` 与显式 `verify_projection(..., emulate=True)`，只校验离线发射的 AArch64/ARM/Thumb 投影，代码 RX 与私有栈 RW 隔离，验证实际返回和指令预算。默认仍为静态，不执行目标样本或 JIT。

### 特性与架构

Karyo 将反混淆建模为一条可编程、可迭代的流水线（**x86/x64 -> SLEIGH P-Code -> Direct-SSA LLVM 19 IR -> Windows COFF -> 重构 PE**）。它不是开箱即用的“一键脱壳/反虚拟化”工具，而是一组可组合的 C++/Python 原语，用于编写针对特定目标的探索钩子、结构化 IR 编辑、自定义 Pass 流水线、内存覆盖层以及二进制补丁：

- **智能体优先的 Python API（`nanobind`）：** 直接面向进程内 C++20 核心编写简洁、带类型标注的 Python 脚本（`import karyo`），并配套开箱即用的智能体操作手册 [`skills/karyo/SKILL.md`](skills/karyo/SKILL.md)。
- **事务性工作区（`state.sqlite` + 内容寻址对象存储）：** 每次变换都在显式的 `experiment()` 分支内执行，自动记录 IR 指标变化、快照，支持 `commit` 与 `rollback`，专为“尝试—验证—迭代”的智能体工作流而设计。
- **纯 P-Code 混合符号执行器与 Direct-SSA 提升器：** 直接在 SLEIGH P-Code 层探索混淆函数及自研/商业虚拟机（VMP、TVM、AuraStealer 等）——基于哈希去重表达式 DAG（`ValueGraph`）、写时复制字节粒度状态（`EvalState`）、有限域/`KnownBits` 推理器（`ValueFacts`）与分阶段拓扑菱形/循环合并——随后单遍生成干净的 SSA LLVM IR，彻底消除寄存器 alloca 噪声。支持可配置 `NodeKey`/VPC 追踪、可编程调用边界、批量探索（`explore_concolic_batch`）以及用于交互式间接跳转解析的增量续跑（`ConcolicSession.resume()`）。
- **结构化 IR 图与原子化事务编辑：** 通过带缓存的 SSA/CFG/支配树/强连通分量视图（`ir.graph()`）检查提升后的 LLVM IR，使用 `ir.eval_boolean_cone` 求解布尔锥，并在带验证与回滚保护的 `with ir.edit() as tx:` 事务中执行多指令重写——告别脆弱的 IR 文本正则解析与替换。
- **可组合反混淆 Pass 库（27 个 LLVM NewPM Pass）、原生 LLVM Pass 插件与 CoBRA MBA：** 将标准 LLVM 19 Pass、用户编译的原生 C++ LLVM 19 Pass 插件（`karyo.load_pass_plugin("my_pass.so")`）、原生 IR 区域切片（`ir.extract_region`）以及 Karyo 原生反混淆 Pass 自由组合，涵盖基数无关的查表合成与多数字融合（`fold_luts`）、最大不动点 Hoare 循环不变量证明（`prove_loop_invariants`）、`SF xor OF` 有符号比较还原（`flag_compare_fold`）、覆盖层常量/选择加载折叠（`overlay_fold`）、相关分支与有限集传播（`branch_cond_prop`、`finite_set_prop`）、CFF 分发器特化（`path_specialize`）、代数 MBA 化简（`mba_simplify`）、基于 Bitwuzla 的不透明谓词/分支比较/间接跳转恢复（`smt_opaque_pred`、`smt_branch_cmp`、`smt_indirect_br`）以及 Trail of Bits 的 **CoBRA** MBA 引擎（`cobra_mba`）。
- **分层 `OverlayMap` 与快速路径 Unicorn 微模拟：** 以显式的 `Constant`/`Mutable`/`Volatile` 内存策略在原始 PE 镜像之上叠加运行时快照（解密后的字节码、脱壳后的 `.data`、已解析的 Handler 表），并配合快速路径 Unicorn 断点/观察点、TEB/PEB 初始化与通配符特征扫描（`find_pattern`）。
- **形式化（`Bitwuzla`）与差分（`Unicorn`）验证：** 只读 Bitwuzla SMT 引擎提供对循环免疫的影响锥（Cone-of-Influence）切片与按输出等价性证明（`smt.verify_equiv`），辅以重定位 PE 上的 Unicorn 并行差分测试（`verify_by_emulation`），支持自动封送 `InputCase` 缓冲区及 ABI 检查。
- **ASLR 安全的 bin2bin COFF 代码生成与 PE 修补：** 将化简后的 LLVM IR 直接编译为带原生重定位的 Windows COFF（`.obj`），支持 Win64/x86 ABI 适配桩、非破坏性导入表扩展（`add_imports` / `import_rewrites`）、`.pdata`/`.reloc` 更新以及原地（`wipe_ranges`）或 `.karyo` 节区跳转修补。

### 快速开始

[Windows x64 原生构建](docs/windows-native.md)（仅适用于已备好 SDK 的环境）。

#### 1. 构建 Docker 镜像

Karyo 将 LLVM 19（包含用于编译自定义原生 LLVM Pass 插件的 `g++` 与 `llvm-19-dev`）、LIEF、Zydis、Unicorn、Bitwuzla、SLEIGH 和 CoBRA 全部打包进单一 Docker 镜像中，避免宿主机环境依赖问题：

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

[examples](examples/) 目录包含了多个 Karyo 脚本示例。

反虚拟化后的 ACE 驱动 Tencent VM `DriverEntry` 效果展示：

![](./docs/tvm.jpeg)

带全局变量的 VMP Ultimate 3.12 switch-case 效果展示：

![](./docs/vmp.jpeg)

### 免责声明

**Karyo** 目前为实验性软件，与任何软件一样难免存在缺陷。欢迎通过 [GitHub Issues](https://github.com/eversinc33/Karyo/issues) 反馈 Bug 或提出功能建议，提交时请尽量附上最小复现用例（或样本），并让你的智能体生成一份问题摘要。

使用 Karyo 仍然需要一点动手能力和可用的 AI 订阅。作者仅支持恶意软件分析用途——其他用途（DRM、反作弊、其他商业加壳/保护软件）相关请求将被忽略。

另外，如果你在意安全性，请在虚拟机中运行 Karyo。作为一个约 50k LoC、由 LLM 生成的项目，请默认存在内存破坏类漏洞，理论上可能在提升器中触发代码执行。

### 许可证与致谢

本仓库中所有原创内容均采用 [MIT 许可证](LICENSE) 发布；`third_party/` 目录下的第三方源码模块保留其原有许可证：

- [`third_party/sleigh/`](third_party/sleigh/)（Ghidra SLEIGH）— **Apache License 2.0**（[`LICENSE`](third_party/sleigh/LICENSE)）
- [`third_party/cobra/`](third_party/cobra/)（Trail of Bits CoBRA）— **Apache License 2.0**（[`LICENSE`](third_party/cobra/LICENSE)）

构建时链接的外部系统依赖包括：LLVM 19（Apache-2.0 with LLVM Exception）、LIEF（Apache-2.0）、Zydis（MIT）、Bitwuzla（MIT）、SQLite3（Public Domain）、zstd（BSD-3-Clause）、nanobind（BSD-3-Clause）以及 Unicorn Engine（**GPL-2.0-only**）。Karyo 仅以源代码形式分发（请通过 `Dockerfile` 或 CMake 在本地构建），不提供预编译二进制文件或镜像。
