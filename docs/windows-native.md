# Windows x64 native build with LLVM 19

This recipe rebuilds `_karyo_native` and `karyo_tests` on a **prepared host**.
It does not install dependencies. The SDKs and patched third-party sources
under `.deps/` and `.tmp/` are not part of a checkout.

## Prerequisites

Use a VS 2022 x64 Native Tools Command Prompt with the Windows SDK, DIA SDK,
CMake 3.24 or later and Ninja. The reference layout uses these local inputs:

| Location | Required contents |
| --- | --- |
| `.deps/llvm-19.1.7` | LLVM C++ SDK for `x86_64-pc-windows-msvc`, including `clang-cl`, `lld-link`, headers, libraries and `LLVMConfig.cmake` |
| `.deps/LIEF-0.17.1-win64`, `.deps/zydis-4.1.1`, `.deps/gtest-mt` | Static LIEF, Zydis with Zycore, and GoogleTest 1.16.0 |
| `.deps/msvc-sdk` | SQLite 3.49.2, zstd 1.5.7, zlib 1.3.1 and pkgconf 2.5.1 |
| `.deps/bz-msvc` | Bitwuzla 0.9.1, CaDiCaL 2.1.2, `bitwuzla.pc`, GMP 6.3.0 and MPFR 4.2.2 import libraries and runtime DLLs |
| `.deps/unicorn-sdk` | `include/unicorn/unicorn.h`, `lib/unicorn.lib` and `lib/unicorn.dll` for Unicorn 2.1.4 |
| `.tmp/arm-env`, `.deps/native-python` | x64 CPython 3.12 environment with pytest and development files, plus staged nanobind 2.9.2 and Unicorn 2.1.4 bindings |

Match the MSVC C++ ABI and static CRT (`/MT`) across static C++ libraries.
The GNU C++ Bitwuzla archive is not interchangeable. The local dependency
build in `.tmp/bz19/CMakeLists.txt` uses SymFPU and expects GMP and MPFR
headers and import libraries in its install prefix **before** building.
Its patched Bitwuzla sources use `mpz_class::get_str()` to avoid freeing
GMP-allocated strings through a different CRT. Rebuilding Karyo does not
apply these fixes or rebuild that SDK.

## Configure and build

Run from the repository root in a VS 2022 x64 Native Tools Command Prompt
(`cmd.exe`). The environment changes apply only to this shell. Use a fresh
build directory when changing compilers or SDKs.

```cmd
set "PATH=%CD%\.deps\llvm-19.1.7\bin;%PATH%"
set "CC=clang-cl"
set "CXX=clang-cl"
set "ROOT=%CD%"
set "ROOT=%ROOT:\=/%"
set "PY=.tmp\arm-env\Scripts\python.exe"
cmake -S . -B .tmp\native-llvm19 -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo ^
  "-Dnanobind_DIR=%ROOT%/.deps/native-python/nanobind/cmake" ^
  "-DUNICORN_LIBRARY=%ROOT%/.deps/unicorn-sdk/lib/unicorn.lib" ^
  "-DPython_EXECUTABLE=%ROOT%/.tmp/arm-env/Scripts/python.exe" ^
  -DKARYO_BUILD_DEVTOOLS=OFF -DLIEF_SHARED_LIBS=OFF ^
  "-DCMAKE_PROJECT_karyo_INCLUDE=%ROOT%/cmake/windows-native.cmake" ^
  "-DGTest_DIR=%ROOT%/.deps/gtest-mt/lib/cmake/GTest" ^
  -DCMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE=PRE_TEST
cmake --build .tmp\native-llvm19 --target _karyo_native karyo_tests -j2
```

The optional [CMake fragment](../cmake/windows-native.cmake) configures
`CMAKE_PREFIX_PATH` and pkg-config for the `.deps/` layout and selects `/MT`.
Default builds are unchanged. It redirects LLVM's `diaguids.lib` reference
to the host DIA SDK, removes ELF rpath options, supplies Unicorn headers,
adjusts SLEIGH and Cobra compile flags and links LLVM components for the test
plugin. It stages `unicorn.dll`, `libgmp-10.dll`, `libmpfr-6.dll`,
`libgcc_s_seh-1.dll`, `zlib.dll`, `zstd.dll` and `sqlite3.dll` beside each
output before linking. Check these files first if the extension fails to load.

## Static Workspace smoke tests

Building `karyo_tests.exe` does not run CTest. In the same shell, run these
three static C++ tests:

```cmd
ctest --test-dir .tmp\native-llvm19 --output-on-failure --no-tests=error -R "^WorkspaceTest[.](ExperimentCommitRollbackAndDiff|GetBlobRejectsPathTraversalAndMalformedHashes|RawCodeBlobPersistenceAndIntegrity)$"
```

Expect three passes. Confirm the Python extension comes from this build, then run only
[the Unicode path test](../tests/python/test_karyo_e2e.py):

```cmd
set "PYTHONPATH=.tmp\native-llvm19\python;python;.deps\native-python"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
"%PY%" -c "from pathlib import Path; import _karyo_native as n; p = Path(n.__file__).resolve(); print(p); assert p.parent == Path('.tmp/native-llvm19/python').resolve() and p.suffix == '.pyd'"
"%PY%" -m pytest -q -p no:cacheprovider tests/python/test_karyo_e2e.py::test_workspace_unicode_path_roundtrip
```

Expect `1 passed`. Opening a missing workspace must leave its directory absent.
The test then creates a Unicode workspace, checks `state.sqlite` and compressed
objects, reopens it and reads back the original bytes without executing them.
These checks do not run the full Python or C++ suites.

## ASan + UBSan and differential fuzzing

Use a separate build directory in the same prepared x64 developer shell.
Do not reconfigure an existing non-sanitized build or reuse its object files.
The Windows fragment resolves the compiler's matching static ASan and ASan C++
runtimes and links them into instrumented executables and modules. These runtimes
already provide the UBSan handlers. Adding `ubsan_standalone` as well introduces
duplicate sanitizer definitions. The fragment also preserves frame pointers,
exports the test plugin entry point and stages dependencies for `karyo-fuzzer`.
The prebuilt SDK libraries are not rebuilt or instrumented by this recipe.

```cmd
cmake -S . -B .tmp\native-llvm19-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo ^
  "-DUNICORN_LIBRARY=%ROOT%/.deps/unicorn-sdk/lib/unicorn.lib" ^
  "-DCMAKE_PROJECT_karyo_INCLUDE=%ROOT%/cmake/windows-native.cmake" ^
  "-DGTest_DIR=%ROOT%/.deps/gtest-mt/lib/cmake/GTest" ^
  -DKARYO_ENABLE_SANITIZERS=ON -DKARYO_BUILD_PYTHON=OFF ^
  -DKARYO_BUILD_DEVTOOLS=ON -DLIEF_SHARED_LIBS=OFF ^
  -DCMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE=PRE_TEST
cmake --build .tmp\native-llvm19-asan -j1
set "ASAN_OPTIONS=halt_on_error=1:quarantine_size_mb=32:detect_leaks=0:abort_on_error=1:malloc_context_size=1"
set "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1"
ctest --test-dir .tmp\native-llvm19-asan --output-on-failure --no-tests=error -j1
.tmp\native-llvm19-asan\karyo-fuzzer.exe --arch x86_64 --duration 60 --jobs 2
.tmp\native-llvm19-asan\karyo-fuzzer.exe --arch x86 --duration 60 --jobs 2
```

The environment assignments affect only this shell. Start with one compilation
job on memory-constrained hosts. A linked plugin, a compiler canary or a partial
test selection is not evidence that the complete sanitizer and fuzzer gates pass.
Keep the full logs and actual exit codes, including any sanitizer finding.
