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

成功时标准输出仅含 JSON。文件、参数或格式错误向 stderr 报告，退出码为 2。包内必要文件损坏、库架构与目录冲突时整次分析报错，不返回看似完整的部分结果。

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

## 回归测试

Windows CMD，在仓库根目录，先安装 pytest 和 Android 可选依赖：

```bat
set "PYTHONPATH=python"
python -m pytest tests/android -q
```

样例由测试在内存或临时目录生成。Unity 样例只覆盖元数据头与配对状态。原生 C++ 与 Windows Python 套件需要另行构建上游依赖。
