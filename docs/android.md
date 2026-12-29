# Android 文件静态分析

在电脑上读取 ELF 共享库、DEX 或 APK，默认不要求手机、ADB、Docker 或 Karyo 原生扩展。入口是独立的 `karyo_android` 包。分析只读文件，不加载执行库，不向磁盘解压 APK，不修改原文件；原始 ELF 修补只写新输出路径，保留源文件。原 `karyo` 的 PE 工作区和 LLVM 提升流程不处理 Android 输入。

## 运行

Python 3.10+。在仓库根目录运行。建议在虚拟环境中安装可选依赖：

```console
python -m pip install ".[android]"
python -m karyo_android app.apk > report.json
python -m karyo_android classes.dex
python -m karyo_android libdemo.so --symbol sum_two --count 8
python -m karyo_android app.apk --member lib/arm64-v8a/libdemo.so --symbol sum_two
python -m karyo_android libil2cpp.so --metadata global-metadata.dat
```

Windows 已安装 pyelftools 和 Capstone 5 时也可直接从源码运行，无需安装整个包：

```bat
karyo-android.cmd --help
karyo-android.cmd "D:\samples\example.apk" > report.json
```

默认输出 JSON。文件、参数或格式错误向 stderr 报告，退出码为 2。包内必要文件损坏、库架构与目录冲突时整次分析报错，不返回看似完整的部分结果。

## Python API

```python
from karyo_android import Limits, analyze

report = analyze("app.apk", limits=Limits(max_entries=20_000))
for lib in report["libraries"]:
    print(lib["source"], lib["abi"], lib["needed"])
for dex in report["dex"]:
    for method in dex["methods"]:
        print(dex["source"], method["class"], method["name"], method["descriptor"])
print(report["il2cpp"], report["warnings"])
```

- **APK**：按内容识别 ZIP 形式的输入，不验证应用签名或清单。检查根目录 `classes*.dex`、`lib/<abi>/*.so` 以及按文件名匹配的 `global-metadata.dat`。DEX 按序号排列，不合并重复定义。不支持的 ABI 目录会提示并跳过。若没有任何可分析的库或 DEX，则报错。每次分析一个包，不跨拆分包合并。
- **资源限制**：默认最多 65,535 个 ZIP 条目，选中成员或单文件各 256 MiB，所选内容累计 512 MiB。只读取 stored/deflate 的未加密目标成员。拒绝重复或不规范的路径。限制针对输入字节，不是进程内存上限。
- **DEX**：标准小端 035、037、038、039、040。只列定义的类和方法，保留重载签名。支持 MUTF-8，核对 DEX 头部校验值。不反编译 Java，不验证方法字节码，不支持 CompactDEX、041。
- **ELF**：小端 ET_DYN，按机器类型和字长标记 x86、x86_64、armeabi-v7a、arm64-v8a。ABI 是架构标签，不证明产物来自 Android。按 PT_LOAD 报告映射，读取依赖和动态符号名。无动态符号节时有明确提示，空列表不代表没有导入导出。
- **指令**：一次指定 `--symbol` 或 `--va`，按顺序最多读取 `--count` 条（默认 16，最多 4096）。多库 APK 必须用 `--member` 指定目标，其余库仍输出索引。VA 是链接时虚拟地址，不是文件偏移或运行时地址。`file_offset` 从所属 ELF 开头计算。仅接受有文件数据的可执行映射。ARM32 函数符号按地址低位区分模式，直接指定偶数 VA 时需 `--mode arm` 或 `--mode thumb`。无符号或符号重名时选 VA。线性列表不是 CFG 或源码。
- **IL2CPP**：每个 `libil2cpp.so` 与同一 APK 内唯一的 `global-metadata.dat` 建立来源关联。单独 SO 用 `--metadata` 显式配对，不自动搜寻磁盘。只核对公共头魔数、版本和首个表的基本范围，不证明同一构建，不恢复 C# 方法地址。状态有 `missing`、`ambiguous`、`invalid_header`、`unknown_version`、`header_recognized`。已识别版本为 16、19 到 24、27、29、31。

## 可选：ARM 整数返回值的 LLVM IR 与伪代码

`arm-llvm` 已包含 `android` 的依赖。用 `--symbol` 或 `--va` 选择入口，多库 APK 还要指定 `--member`。`--llvm` 让标准输出只包含经 LLVM 验证的 `.ll` 文本，不含 JSON。

```console
python -m pip install ".[arm-llvm]"
python -m karyo_android libdemo.so --symbol sum_two --llvm > sum.ll
python -m karyo_android app.apk --member lib/arm64-v8a/libdemo.so --va 0x1000 --llvm > entry.ll
```

Python 仍返回报告，只有选中的库新增 `llvm_ir` 字段：

```python
from karyo_android import analyze

report = analyze("libdemo.so", symbol="sum_two", lift=True)
print(report["libraries"][0]["llvm_ir"])
```

IR 函数默认用前两个通用寄存器作形参：ARM/Thumb 为两个 `i32`（R0、R1），返回 R0；AArch64 为两个 `i64`（X0、X1），返回 X0。`arg_count=2..4`（ARM/Thumb）或 `2..8`（AArch64）可按 AAPCS 顺序加入 R2/R3 或 X2..X7 形参，返回寄存器仍是 R0/X0，其余寄存器仍视为未知。IR 只描述整数返回值，不恢复 C 签名或完整机器状态，不执行目标代码，也不使用 JIT 或 Windows PE 后端。

`--count` 覆盖的指令范围内，默认要求所有可达路径无环。返回前必须恢复栈指针并返回到原始链接地址。只支持入口栈指针下方 64 KiB 内偏移固定的私有栈、文件映射且不可写的只读全局段常量 load，以及可写全局段的初始值读取和函数内 scratch store/load。整数按小端字节读写：可以从已保存的 64 位整数里读一个字节，也可以用两次 32 位写入拼出 64 位结果。无符号/有符号除法与取模仅支持非零常量除数；符号除数、零除、有符号 `INT_MIN / -1` 溢出，以及非常量被除数除以 -1 均拒绝。读取的每个字节必须在所有到达路径上都有定义；可写全局仅在该字节于所有到达路径上均从未写入且未重定位时读取 ELF 初始文件值（BSS 为 0）。SSA `_join` 保留任一前驱出现的全局字节 may-write 记录；若不是每条 incoming 都提供可相等或 PHI 合并的 IR 字节值，该字节标为未知，后续读取沿用 `partial prior store` 拒绝，不为缺值前驱补 ELF/BSS 初值。合流、嵌套合流与单前驱 copy 均不得将 may-written 变回 never-written；后续 store 完整覆盖所读全部字节可恢复可读，部分覆盖仍拒绝。不同的从未写入地址仍可读取未重定位的 ELF/BSS 初值，各路均已定义的不同字节仍按原规则生成 PHI。寄存器/stack 合流和 `_unroll` 每迹无 join 的原行为不变。重定位目标初值读取、部分写入后读取、只读全局写入和未映射地址会拒绝。栈地址、返回地址和未知寄存器的保存值只能按原位置和宽度完整恢复。默认遇到调用、非常量除数除法/取模、堆内存访问、未知的结果或分支条件、缺失的目标或截断路径时会报错，不输出部分 IR；ARM32/Thumb/AArch64 的已知本地直接调用，以及已证明单一目标的本地间接调用，可通过 `inline_depth` 显式内联；已证明单一目标的间接跳转无需内联开关，详见下文。原生清理前，`!karyo.va` 标注块终结指令对应的链接时地址。

### 展开、原生分析与输出选择

掩码索引可通过完整有限域证明后参与只读表读取。对未知整数 `x`，`x & 3` 的完整候选集为 `{0, 1, 2, 3}`，`x & 5` 为 `{0, 1, 4, 5}`，`x & 0` 为 `{0}`；多个已知 mask 取全部子掩码的完整并集。并集超过 8 个值时整个绑定变为未知，不截取前 8 个值；共享工作预算耗尽则报错，不输出部分 IR。有限索引证明不豁免下述只读表的逐字节映射、文件支持、不可写和未重定位要求。

安装 `.[arm-llvm]` 即可提升、静态展开、内联已知本地直接调用和生成定宽整数伪代码。以下选项都会隐式启用提升，无需另设 `lift=True`：

- `unroll=N` / `--unroll N`：默认 0，仍拒绝含环图。取 1 到 64 时，N 限制每条迹中每个基本块的访问次数，不是指令数或回边数。无环图仍按原方式处理。未开启 `path_split` 时，含环图沿途的条件和间接目标必须可静态确定，并在固定私有栈、指令范围和展开预算内返回。`unroll>0` 允许图中存在完整已证明、不超过 8 个目标的 `BRANCHIND`，按下述逐次分派规则处理；未新增 public API。
- `path_split=True` / `--path-split`：默认关闭，必须配合 `unroll>0`。符号 `CBRANCH` 仍保留真实 LLVM `br i1`，两个子路径的轨迹与状态独立。完整有限但仍为 symbolic 的 `BRANCHIND` 目标也必须开启此选项，以整数相等比较的 `br i1` 分派链拆成全部候选的独立路径。每条迹拥有独立的 visits 与 state。间接分派边仅把与被比较目标完全相同的 SSA 状态值具体化为该边的已证明地址，覆盖 SLEIGH 的 PC 副本；不推断窄寄存器视图的未知高位，后续写入照常覆盖该值。仅现有含环 `_unroll` + `path_split` 路径新增精确条件边事实，复用间接边特化路径：沿真实比较边传播布尔真值与等值整数常量，仅特化 exact SSA identity 的同值状态项（包括真实 `COPY` 副本）。支持布尔 `zext`/`sext`、`i1 xor`/not，以及 `eq` taken / `ne` fallthrough 证明的常量相等（左右操作数对称）。仅实际符号 `CBRANCH` 子路径上，LLVM `i1` AND=true 推导两操作数均为 true，OR=false 推导两操作数均为 false，可沿上述包装与 literal `eq`/`ne` 事实嵌套传播；AND=false / OR=true 不猜操作数，不等于任意整数位运算反演，`BRANCHIND` 不变。一般 n-bit 非零值不猜成 1，`trunc` 窄视图不反推宽寄存器的未知高位，覆盖写入自然替换事实。每条迹分别受 `unroll` 访问上限约束；全部轨迹共享原有 1024 个 LLVM 输出块（含分派链块）、100000 个操作和 500000 个工作单元预算（由 LLVM 前缀探针、边事实推导与所有 pending 事实处理共用），不按候选重置。任一条迹超限、无限循环或预算耗尽，整次调用抛出 `ValueError`，不输出部分 IR。不新增 SMT 路径约束、任意不等式范围、循环不变式或通用不可行路径证明。这些精确事实可支持更多 handler 内 flag 驱动的常量地址并消除一类伪超限轨迹，其它实际不可行的超限迹仍可能导致整次调用被保守拒绝。
- `inline_depth=N` / `--inline-depth N`：默认 0，禁用调用内联。ARM32/Thumb/AArch64 在 1 到 8 时，内联所选字节范围内可解析的本地直接 `BL`/`BLX` 调用，以及已静态证明单一目标的本地间接调用（如 AArch64 `BLR`）；调用目标、调用后的续点和被调用函数的返回路径都必须在 `--count` 选中的指令中；保存的链接寄存器必须按调用点恢复，栈指针必须回到调用前状态。用 `--symbol` 选择且 `inline_depth>0` 时，解码范围会越过符号声明的 `st_size`，直到 `--count` 或可执行映射边界，以便包含后续本地调用目标；无符号选择仍按 `--count`。每个调用点使用独立的上下文，因此同一个辅助函数被多处调用不会串边。内联 callee 可能发生的跨调用全局写入同样受上述逐字节 may-write 合流约束；这不新增 public API、按前驱补初值、完整跨函数 ABI/全局运行态建模或通用所有路径等价求解。深度超限、无法解析的间接分支/调用、外部调用和未知返回地址仍报错，不输出部分 IR。
- 间接目标恢复：沿可达 P-Code 基本块传播有界整数集合，汇合时只合并所有到达路径均已定义的绑定。每个绑定最多 8 个不同值，更大的集合或通常的未知输入使整个绑定变为未知，绝不截断后挑选部分目标。未知操作数的唯一例外是 `INT_AND`：恰有一个未知整数操作数，另一个操作数是已证明完整的有限 mask 集合时，在输出位宽下枚举每个 mask 的全部 submask，仅在完整并集不超过 8 个值时保留该绑定，每个枚举候选均计入共享工作预算。零 mask、稀疏 mask、高位 mask 和交换输入均适用。两个操作数都为有限已知集合时仍精确计算 Cartesian 积，不扩张为任意 submask；其它含未知输入的操作仍未知。已有地址常量运算按操作数的有限组合求值，每个结果按输出位宽截断。所有目标必须精确命中选中字节范围内的指令边界，任一候选越界或不落在边界上即拒绝。寄存器或临时变量的重叠写入使原绑定失效，每条指令清除私有临时变量。`CALL`/`CALLIND` 的 callee 边接收调用点尚存的已证明整数常量，同一 physical callee 合并全部入边，仅对每条 incoming 均已定义的绑定保留最多 8 值的完整并集。显式 `inline_depth=1..8` 时，仅 local direct `CALL` 或完整 singleton local `CALLIND`，且 continuation 为不同于 target 的已列出 `IMARK`，才按有界 physical callsite 栈匹配 `RETURN`，将 callee 当前整数事实送回对应 continuation。所有 context 仍共享同一 physical block 的 incoming env，完整合流最多 8 值，晚到 unknown/backedge 会撤销 indirect、LOAD 和 mode proof。默认深度 0、未知/多目标/非 local 调用及 target 与 continuation 重合时仍清空 continuation 事实，已建模 callee 没有 return 则不会凭空到达 continuation。这里只路由整数事实，不恢复旧 caller 值、不假设 saved registers、不引入 ABI return summaries。physical/context 状态及所有 工作共享既有预算，Graph/lifter 仍在输出前校验 inline depth、return link、SP 和 ISA，不新增 public API、完整跨函数 ABI 或栈参数，失败不返回部分 IR。`CALLOTHER` 默认清空整数事实；仅精确的 SLEIGH `setISAMode()` 形状（无输出，唯一输入为名称恰为 `setISAMode` 的常量 userop 编号，无其它参数），且同一有限集合分析证明 TB 的完整值集合恰为当前 listing 固定 ISA bit（ARM 为 `{0}`、Thumb 为 `{1}`）时才保留。Graph 与 lifter 共享已证明的 P-Code index，迟到入边或回边使证明失效时撤销旧记录。除匹配 return 例外外，缺少模式上下文、TB 缺失/未知/mixed/不匹配、重叠写入和未知 userop 仍使事实失效，非 return 路径拒绝；`call_site` 不再是跳过全部模式效应的理由。return 保留原 symbolic-link 例外。显式启用 inline 时，只有与匹配 RETURN 位于同一真实 IMARK 的精确模式效应，才可在 TB 不可用或完整值集合为 {0,1} 时转发 callee 当前整数事实，但不记作固定 ISA 证明；最终 lifter 仍在输出前核验保存的 call-site link 和 SP。已知错误 TB、未匹配或混入 root 的 return、其它指令或 effect 形状和深度零保持保守，未建模 callee 入边也不得借用外层返回上下文。有限标量子集新增双已知有限操作数的精确 `INT_EQUAL`/`INT_NOTEQUAL`，不猜测 unknown 比较。仅投影整数结果，不建立完整模式状态，不支持跨模式或多 ISA 混合 listing。只有不含 `CALLOTHER`、`LOAD` 或间接转移的纯直接分支图可跳过常量分析；mode-only 图仍须在原预算内计算证明。循环回边或迟到前驱使事实失效后，已发现边仍保留到不动点，最终未证明的目标报错。分析最多 8192 个块、500000 个操作/状态/值组合/表字节读取工作单元，超限即报错。
- 有限多目标跳转：`BRANCHIND`（如 `BR`）可把已证明的有限本地目标集转换为整数相等比较与 LLVM `br i1` 分派链，无需 `inline_depth`，保留真实目标值和每个目标对应的 SSA 前驱，不从多个候选中猜一个。最后一个目标由集合穷尽性保证，不补造默认目标；分派块也计入 1024 个输出块上限。间接调用（如 `BLR`）仍要求单一目标及显式开启内联。`unroll>0` 时，含环图也允许完整已证明、最多 8 个 `BRANCHIND` 目标。每次到达分派点，先用共享的 LLVM 前缀静态探针证明实际 SSA 目标是否为常量；若为常量，仅走与之匹配的已证明候选，绝非猜首个或末个目标。若仍为 symbolic，则必须 `path_split=True`，按原真实整数目标的相等比较生成 `br i1` 分派链，为全部候选建立独立路径，不用候选序号代替目标值。现有单目标规则不变，含环条件分支仅增加上述精确条件边事实。不假设寄存器跨调用保留，不忽略尚未建模的 AArch32 ISA 模式切换效果，不是通用目标集合恢复或循环不变式证明。
- 有限只读表：当 `LOAD` 的地址已在所有到达路径上被完整证明为最多 8 个值时，可读取 1/2/4/8 字节的小端表项。每个候选的全部字节必须位于唯一映射、文件支持、不可写且未重定位的区域；任一候选未知、越界、地址位宽回绕、部分重叠映射、含 BSS 字节、可写或重定位时，整个加载事实失效，绝不只保留能读的表项。表项先作为无符号整数，再由现有 P-Code 的符号扩展/加法等处理相对偏移。提升结果使用真实 SSA 地址的整数相等比较和 `select`，不保留运行时内存读取，不根据表长度猜测输入索引范围。ARM 写 PC 产生的 `setISAMode()` 也必须满足上述固定 ISA 的同模式证明，否则非 return 路径仍拒绝。普通常量/BSS/scratch 读取、只读表、掩码与完整性规则不变；含环多目标必须满足上述正展开界与逐次探针/路径拆分契约。未证明完整有限域的符号索引、多目标 `CALLIND`、未建模 ISA 效果和重定位符号求值仍不支持。不根据表长度猜索引，也不做通用路径约束证明。
- `arg_count=N` / `--arg-count N`：默认 2。ARM/Thumb 可设为 2 到 4，AArch64 可设为 2 到 8；按 AAPCS 参数寄存器顺序追加 `i32`/`i64` 形参，返回寄存器不变。超出架构上限、非整数或范围外取值报错。
- `native=True` / `--native`：将提升后的 IR 交给 Karyo C++ 后端分析和简化。选中库的 `llvm_ir` 改为清理后的 IR，`native` 包含清理前后统计（`before`、`after`）、输入块（`input_blocks`）和调度器候选（`dispatcher_candidates`）。原生清理和目标文件发射都会将优化内部生成的 `switch` 用 LLVM 标准 `LowerSwitchPass` 降回分支后再验证，不扩大外部 IR 输入白名单。
- `decompile=True` / `--decompile`：从最终的 `llvm_ir` 生成 `pseudocode`。Python 保留报告及这些字段。命令行的 `--decompile` 和 `--llvm` 互斥，分别只打印伪代码或 IR。省略两者则输出 JSON，可用 `--native` 查看统计。
- `smt=True` / `--smt`：可选 `.[arm-smt]` 依赖（z3-solver），将已验证的 IR 编码为定宽位向量约束并枚举有界无环路径；报告中新增 `smt` 字段（`status`、`model`、`path`、`bits`）。`solve_projection(llvm_ir, constraints=..., timeout_ms=2000)` 支持 `x0 == 4`、`return == 12` 等约束；`find_input_for_return(llvm_ir, target)` 反向求 AAPCS 参数；`render_model(result)` 输出十六进制赋值。仅纯 SMT 约束求解，不执行样本或 IR；含环图、不支持指令、未知或超时结果报错。
- `emulate_projection(llvm_ir, args=..., max_instructions=4096, stack_size=4096, stdin=())`：可选 `.[arm-emu]` 依赖（unicorn），先由 `_karyo_native.emit_android_object` 离线发射已验证无环投影的 ELF `.text`，再按 AAPCS 参数做 AArch64/ARM/Thumb 数值验证。仅映射 RX 代码、返回标记页与独立的 RW 私有栈（默认 4 KiB，可设 4096..65536 字节），代码不允许写入，栈不允许执行。返回 `{'status': 'ok', 'return': ..., 'bits': ..., 'instructions': ...}`，其中 `instructions` 是实际执行数；预算内未到达真实返回标记或栈未平衡时报错，不把中途寄存器当结果。拒绝机器码重定位、外部数据段依赖、全局变量、外部调用、含环图、非法选项及非空 `stdin`；展开元数据不映射。默认关闭，不执行目标样本字节或 IR，不使用 JIT。
- 全局 overlay：提升时从 ELF `PT_LOAD` 建立稀疏视图（含 `memsz` 范围内的 BSS 地址），并解析 `.rela`/`.rel`、`DT_RELA`/`DT_REL`/`DT_JMPREL` 重定位目标。不可写段的常量 load 折叠为常量；可写段仅在目标未被重定位且所读字节于所有到达路径上均从未写入时读取 ELF 初始文件值（BSS 为 0），支持函数内 store 后 load 并按上述逐字节 may-write 规则合流；内联 callee 的可能写入同样适用，未知 may-written 字节不得回退初值。每个访问字节均要求唯一映射；重定位目标、部分写入后读取、只读段写入、未映射地址、堆和运行时内存都拒绝；存在 packed RELR 时保守地把所有可写段视为重定位目标。该 overlay 是静态输入，不表示跨函数持久全局状态、动态重定位后的值或堆已被建模。
- 重定位清单：`read_elf` 报告中的 `relocations` 列出去重后的动态重定位条目（`va`、`type`、`symbol`、`name`、`kind`），其中 GOT/COPY 类型按 `.dynsym` 索引关联导入或导出符号名，其余类型 `kind` 为 `other`；即使未启用 `lift` 也会返回静态解析结果，packed RELR 不逐槽展开。

只有 `native=True` / `--native` 要求从当前源码新构建的 `_karyo_native` 提供 `analyze_android_ir`，缺失或版本不匹配时报错；`smt=True` 要求 `.[arm-smt]` 的 `z3-solver`，缺失时报错；`emulate_projection` 要求 `.[arm-emu]` 的 `unicorn` 与匹配的 `emit_android_object` 绑定，缺失时报错。将构建目录下的 `python` 和源码目录 `python` 加入 `PYTHONPATH`。例如，构建目录为 `build` 时，Windows CMD 用 `set "PYTHONPATH=build\python;python"`，Linux 用 `export PYTHONPATH=build/python:python`。

### 去虚拟化闭环：等价性、反例与输入回归

`verify_projection(reference_ir, candidate_ir, constraints=(), timeout_ms=2000, emulate=False, max_instructions=4096)` 复用同一 SMT 位向量编码器，把两份 IR 的第 N 个形参绑定到同一个输入，不依赖函数名或 SSA 名字相同。目标 triple、参数数量、参数和返回位宽必须匹配。可传参考投影的参数约束，如 `x1 == 0`，比较操作 `<`、`<=`、`>`、`>=` 按有符号位向量解释，数字等值按位宽取模。不接受返回值约束来缩小证明范围，矛盾的参数前提也报错，避免空集上声称等价。

```python
import json
from pathlib import Path
from karyo_android import verify_projection

reference = Path("before.ll").read_text(encoding="utf-8")
candidate = Path("after.ll").read_text(encoding="utf-8")
proof = verify_projection(reference, candidate)
print(json.dumps(proof, indent=2))
```

- `status` 为 `equivalent` 或 `different`，`bits` 为返回位宽。
- `paths` 给出两边静态路径数和可行路径交集数。每个可行交集都有一条 `regressions` 输入模型，附两边的路径与预期返回值，数值都以无符号十进制字符串保存。
- 不等价时 `counterexample` 给出一条可回放的差异输入；等价时为 `None`。返回值证明不包含完整寄存器、内存状态或 lifter 本身的正确性，也不是自动 handler 识别。
- 可选 `verify_projection(reference, candidate, emulate=True)` 需要同时安装 `.[arm-smt,arm-emu]` 及匹配的原生发射绑定，逐条回归输入核对两边离线投影机器码与 SMT 预期值，并附 `emulation`。数值不符或预算耗尽整次报错；数值回归不代替全输入域的等价性证明。读取器不会自动开启它。
- `analyze(..., native=True, smt=True)` 或 CLI `--native --smt` 在输出清理后的 IR 前，自动静态证明清理前后返回值等价，报告增加 `smt_equivalence`；差异、不支持的指令或未知结果整次报错，不返回未验证的清理结果。
- 每份图最多 64 条路径、256 块，展开编码共享 100,000 次操作上限；等价性最多 256 对路径组合，约束最多 256 条。`timeout_ms`（1..30000）由整次求解的所有 solver 检查共享，不按路径重置。`add nuw`/`add nsw` 会产生显式的无符号/有符号无溢出义务，在参数约束和该指令已达路径前缀下证明后才接受，不直接擦掉标记；返回值筛选不能掩盖溢出，其它尚未支持的 poison flags 仍拒绝。移位越界、零除、有符号除法/余数溢出均 fail closed，定义域先于返回值约束检查；只支持明确编码的整数指令子集，遇到其它纯 intrinsic 也报错，不近似。

### 生成 ELF 目标文件

`emit_android_object(llvm_ir)` 把已验证的 Android ARM 整数返回值投影交给同一份 `_karyo_native` 的 LLVM AArch64/ARM 后端，返回可重定位 ELF 目标文件字节。AArch64、ARM 和 Thumb triple 分别生成对应 ELF64/ELF32 目标文件；只包含投影函数的整数运算、分支和返回，不包含链接、符号重定位到具体镜像、APK 重打包或执行目标代码。缺少 `emit_android_object` 绑定时报错，不静默回退。

```python
from karyo_android import analyze, emit_android_object

lib = analyze("libdemo.so", symbol="sum_two", lift=True)["libraries"][0]
object_bytes = emit_android_object(lib["llvm_ir"])
open("sum_two.o", "wb").write(object_bytes)
```

### 示例：静态展开自编的 tiny_vm

[tiny_vm.S](../examples/android/tiny_vm.S) 将四个操作码放在寄存器中，使用一个固定的私有栈槽。调度块访问五次，最后一次读到结束标记。按上文配置原生扩展后，在仓库根目录运行：

```console
clang --target=aarch64-linux-android24 -c examples/android/tiny_vm.S -o tiny_vm.o
ld.lld -shared tiny_vm.o -o tiny_vm.so
python -m karyo_android tiny_vm.so --symbol tiny_vm --count 19 --unroll 5 --native --decompile
```

```python
from karyo_android import analyze

report = analyze("tiny_vm.so", symbol="tiny_vm", count=19, unroll=5,
                 native=True, decompile=True)
lib = report["libraries"][0]
print(lib["pseudocode"])
print(lib["native"]["before"], lib["native"]["after"])
```

伪代码的返回表达式为 `(x0 + x1) ^ x1`。本例的 17 → 1 指静态展开后的 LLVM IR 有 17 个基本块，原生清理后剩 1 个，不是原始机器码的块数变化。调度器候选中的状态 PHI 只是线索，不能证明存在 VM。这是整数返回值投影，不是通用 VM 或 Java 反编译器。

## ELF 原始修补

`patch_elf(data, patches)` 对文件中的 `PT_LOAD` 文件映射范围做原始字节替换，返回新 `bytes`，不修改输入。每个补丁是 `(va, bytes)`；VA 必须唯一落在单个段的 `filesz` 范围内，跨段、未映射、BSS 零填充区、空补丁、重叠补丁和非法类型都会报错。该函数不重定位、不重建符号、不校验修补后的控制流，也不执行目标代码。

`write_patched_elf(source, output, patches, overwrite=False)` 先在同一目录写临时文件并 `fsync`，再用原子替换生成输出，返回原始与修补后 SHA-256、文件大小和逐补丁文件偏移。默认拒绝覆盖已有输出，且拒绝让输出路径等于源路径；需要覆盖时显式传 `overwrite=True`。

```python
from karyo_android import patch_elf, replace_apk_library, write_patched_elf

patched = patch_elf(open("libdemo.so", "rb").read(), [(0x1100, bytes.fromhex("4000008b"))])
report = write_patched_elf("libdemo.so", "libdemo.patched.so", [(0x1100, bytes.fromhex("4000008b"))])
print(report["original_sha256"], report["patched_sha256"], report["patches"])
apk_report = replace_apk_library("demo.apk", "demo.patched.apk",
                                 "lib/arm64-v8a/libdemo.so", [(0x1100, bytes.fromhex("4000008b"))])
print(apk_report["original_apk_sha256"], apk_report["patched_library_sha256"])
```

`replace_apk_library(source, output, member, patches, overwrite=False, compression=ZIP_DEFLATED)` 在内存中对指定 APK `lib/.../*.so` 条目的 ELF 字节应用同一套 `patch_elf` 校验，再逐条重建 ZIP 到同目录临时文件并 `fsync` 后原子替换输出。保留成员顺序、注释、时间戳、外部属性与 ZIP 归档注释；只支持 `ZIP_STORED` 与 `ZIP_DEFLATED`，加密、重复成员名、不支持的压缩方式、缺失成员、输出等于源路径，以及默认拒绝覆盖已有输出都会报错。报告返回 APK 与库的原始/修补 SHA-256、文件大小和逐补丁偏移。这不是 Android 签名或 apksigner 重签，也不重定位、不重建符号、不执行目标代码。

## 回归测试

在仓库根目录用 Windows CMD 运行，包含可选 ARM LLVM 测试：

```bat
python -m pip install pytest ".[arm-llvm]"
set "PYTHONPATH=python"
python -m pytest tests/android -q
```

独立的 `android-static` CI 任务在 Windows 和 Linux 上分别安装 `.[android]` 与 `.[arm-llvm]`，不依赖 C++ 后端，也不验证 `--native`。只装 `.[android]` 时，依赖未安装的可选测试模块会跳过。ARM 测试用 LLVM 常量传播核对结果，不执行样本或生成的 IR。样例由测试在内存或临时目录生成。Unity 样例只覆盖元数据头与配对状态。原生 C++ 与 Windows Python 套件需要另行构建上游依赖。
