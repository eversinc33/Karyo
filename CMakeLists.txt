cmake_minimum_required(VERSION 3.24)
project(karyo VERSION 0.5.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(KARYO_BUILD_TESTS "Build C++ unit tests" ON)
option(KARYO_BUILD_PYTHON "Build CPython native extension module" ON)
option(KARYO_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

set(KARYO_SANITIZER_COMPILE_FLAGS "")
set(KARYO_SANITIZER_LINK_FLAGS "")
if(KARYO_ENABLE_SANITIZERS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(KARYO_SANITIZER_COMPILE_FLAGS
      -fsanitize=address,undefined
      -fno-omit-frame-pointer
      -fno-sanitize-recover=all
    )
    set(KARYO_SANITIZER_LINK_FLAGS -fsanitize=address,undefined)
    message(STATUS "Karyo sanitizers enabled: AddressSanitizer + UndefinedBehaviorSanitizer")
  else()
    message(WARNING "KARYO_ENABLE_SANITIZERS is only supported on GCC and Clang")
  endif()
endif()

# ---------------------------------------------------------------------------
# External dependencies (system-installed)
# ---------------------------------------------------------------------------
find_package(LLVM REQUIRED CONFIG)
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} in ${LLVM_CMAKE_DIR}")

find_package(LIEF REQUIRED)
find_package(zydis REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZSTD REQUIRED IMPORTED_TARGET libzstd)
pkg_check_modules(Z3 REQUIRED IMPORTED_TARGET z3)
find_library(UNICORN_LIBRARY NAMES unicorn libunicorn.so.2 REQUIRED)
message(STATUS "Found Unicorn library: ${UNICORN_LIBRARY}")

# Link against shared LLVM library if available, otherwise individual components
if(TARGET LLVM)
  set(KARYO_LLVM_LIBS LLVM)
else()
  llvm_map_components_to_libnames(KARYO_LLVM_LIBS
    Core Passes Support IRReader BitWriter BitReader Target TargetParser
    X86CodeGen X86AsmParser X86Desc X86Info Analysis TransformUtils ScalarOpts
    InstCombine IPO MC
  )
endif()

# ---------------------------------------------------------------------------
# Vendored minimal Ghidra SLEIGH (libsla) & Trail of Bits CoBRA MBA Solver
# ---------------------------------------------------------------------------
add_subdirectory(third_party/sleigh)
add_subdirectory(third_party/cobra)

# ---------------------------------------------------------------------------
# Core library: karyo_core
# ---------------------------------------------------------------------------
add_library(karyo_core STATIC
  src/overlay.cpp
  src/pe_image.cpp
  src/pe_runtime_stubs.cpp
  src/pe_patcher.cpp
  src/iat_binding.cpp
  src/coff_symbols.cpp
  src/disasm.cpp
  src/func_summary.cpp
  src/win32_abi_db.cpp
  src/emulator.cpp
  src/sleigh_engine.cpp
  src/x86_semantics.cpp
  src/pcode_lowering.cpp
  src/intrinsics.cpp
  src/llvm_lifter.cpp
  src/llvm_passes.cpp
  src/passes/memory_passes.cpp
  src/passes/localize_stack_frame.cpp
  src/passes/reg_phi_passes.cpp
  src/passes/path_specialize.cpp
  src/passes/mba_simplify.cpp
  src/passes/branch_cond_prop.cpp
  src/passes/dead_alloca.cpp
  src/passes/finite_set_prop.cpp
  src/passes/scalarize_allocas.cpp
  src/passes/ir_cleanup_passes.cpp
  src/passes/indirect_branch_pass.cpp
  src/finite_domain.cpp
  src/ir_verbs.cpp
  src/cobra_mba.cpp
  src/z3_ir_eval.cpp
  src/z3/concrete_eval.cpp
  src/z3/translator.cpp
  src/z3/verify_equiv.cpp
  src/z3/opaque_predicates.cpp
  src/z3/indirect_branches.cpp
  src/concolic/state.cpp
  src/concolic/post_opt.cpp
  src/concolic/indirect.cpp
  src/concolic/call_boundary.cpp
  src/concolic/step.cpp
  src/concolic/explorer.cpp
  src/workspace.cpp
  src/project.cpp
)

set_source_files_properties(src/cobra_mba.cpp PROPERTIES
  COMPILE_OPTIONS "-std=c++23;-Wno-missing-field-initializers"
)

target_include_directories(karyo_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LLVM_INCLUDE_DIRS}
)

target_compile_definitions(karyo_core
  PUBLIC
    KARYO_SLEIGH_SPEC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/third_party/sleigh/specs"
)

target_link_libraries(karyo_core
  PUBLIC
    karyo_sleigh
    karyo_cobra
    LIEF::LIEF
    Zydis::Zydis
    SQLite::SQLite3
    PkgConfig::ZSTD
    PkgConfig::Z3
    ${UNICORN_LIBRARY}
    ${KARYO_LLVM_LIBS}
)

target_compile_options(karyo_core PRIVATE
  -Wall -Wextra -Wno-unused-parameter
  ${KARYO_SANITIZER_COMPILE_FLAGS}
)
target_link_options(karyo_core PUBLIC ${KARYO_SANITIZER_LINK_FLAGS})

# ---------------------------------------------------------------------------
# Native CLI: karyo-cli
# ---------------------------------------------------------------------------
add_executable(karyo-cli src/cli_main.cpp)
target_compile_options(karyo-cli PRIVATE ${KARYO_SANITIZER_COMPILE_FLAGS})
target_link_libraries(karyo-cli PRIVATE karyo_core)

# ---------------------------------------------------------------------------
# Developer tools (devtools/)
# ---------------------------------------------------------------------------
option(KARYO_BUILD_DEVTOOLS "Build developer fuzzing and analysis tools" ON)
if(KARYO_BUILD_DEVTOOLS)
  add_executable(karyo-fuzzer devtools/lifter_fuzzer.cpp)
  target_compile_options(karyo-fuzzer PRIVATE ${KARYO_SANITIZER_COMPILE_FLAGS})
  target_link_libraries(karyo-fuzzer PRIVATE karyo_core)
endif()

# ---------------------------------------------------------------------------
# Python C++20 native extension: _karyo_native (nanobind)
# ---------------------------------------------------------------------------
if(KARYO_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  if(NOT DEFINED nanobind_DIR)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      OUTPUT_VARIABLE _nb_cmake_dir
      RESULT_VARIABLE _nb_res
      ERROR_QUIET
    )
    if(NOT _nb_res EQUAL 0 AND EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python3")
      execute_process(
        COMMAND "${CMAKE_SOURCE_DIR}/.venv/bin/python3" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE _nb_cmake_dir
        RESULT_VARIABLE _nb_res
        ERROR_QUIET
      )
    endif()
    if(_nb_res EQUAL 0 AND EXISTS "${_nb_cmake_dir}")
      set(nanobind_DIR "${_nb_cmake_dir}")
    endif()
  endif()
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_karyo_native NB_STATIC src/python_module.cpp)
  target_compile_options(_karyo_native PRIVATE ${KARYO_SANITIZER_COMPILE_FLAGS})
  target_link_libraries(_karyo_native PRIVATE karyo_core)
  set_target_properties(_karyo_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
  )
endif()

# ---------------------------------------------------------------------------
# C++ Unit Tests (GoogleTest)
# ---------------------------------------------------------------------------
if(KARYO_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)

  add_executable(karyo_tests
    tests/cpp/test_pe_and_overlay.cpp
    tests/cpp/test_disasm_and_cfg.cpp
    tests/cpp/test_sleigh_and_llvm.cpp
    tests/cpp/test_workspace_experiments.cpp
    tests/cpp/test_phase2_passes_and_patcher.cpp
    tests/cpp/test_phase3_z3_engine.cpp
    tests/cpp/test_phase4_vm_devirt.cpp
    tests/cpp/test_phase5_cobra_mba.cpp
  )
  target_compile_options(karyo_tests PRIVATE ${KARYO_SANITIZER_COMPILE_FLAGS})
  target_link_libraries(karyo_tests PRIVATE karyo_core GTest::gtest_main)
  include(GoogleTest)
  if(KARYO_ENABLE_SANITIZERS)
    gtest_discover_tests(karyo_tests
      PROPERTIES ENVIRONMENT "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/cmake/lsan.supp"
    )
  else()
    gtest_discover_tests(karyo_tests)
  endif()
endif()
