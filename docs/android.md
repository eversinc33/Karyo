# Android 文件静态分析

在电脑上读取 ELF 共享库、DEX 或 APK，不要求手机、ADB、Docker 或 Karyo 原生扩展。入口是独立的 `karyo_android` 包。只读文件，不加载执行库，不向磁盘解压 APK，不修改原文件。原 `karyo` 的 PE 工作区和 LLVM 提升流程不处理 Android 输入。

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

## 可选：将 ARM 整数返回值提升为 LLVM IR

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

IR 函数固定用前两个通用寄存器作形参：ARM/Thumb 为两个 `i32`（R0、R1），返回 R0；AArch64 为两个 `i64`（X0、X1），返回 X0。IR 只描述整数返回值，不恢复 C 签名或完整机器状态，不执行目标代码，也不使用 JIT 或 Windows PE 后端。

`--count` 覆盖的指令范围内，所有可达路径都必须无环、恢复栈指针并返回到原始链接地址。只支持入口栈指针下方 64 KiB 内偏移固定的私有栈。整数按小端字节读写：可以从已保存的 64 位整数里读一个字节，也可以用两次 32 位写入拼出 64 位结果。读取的每个字节必须在所有到达路径上都有定义。栈地址、返回地址和未知寄存器的保存值只能按原位置和宽度完整恢复。遇到调用、除法、全局或堆内存访问、未知的结果或分支条件、缺失的目标或截断路径时会报错，不输出部分 IR。`!karyo.va` 标注块终结指令对应的链接时地址。

## 回归测试

在仓库根目录用 Windows CMD 运行，包含可选 ARM LLVM 测试：

```bat
python -m pip install pytest ".[arm-llvm]"
set "PYTHONPATH=python"
python -m pytest tests/android -q
```

独立的 `android-static` CI 任务在 Windows 和 Linux 上分别安装 `.[android]` 与 `.[arm-llvm]`，不依赖 C++ 后端。只装 `.[android]` 时，依赖未安装的可选测试模块会跳过。ARM 测试用 LLVM 常量传播核对结果，不执行样本或生成的 IR。样例由测试在内存或临时目录生成。Unity 样例只覆盖元数据头与配对状态。原生 C++ 与 Windows Python 套件需要另行构建上游依赖。
