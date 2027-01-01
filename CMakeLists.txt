cmake_minimum_required(VERSION 3.24)
project(karyo VERSION 0.3.0 LANGUAGES CXX C)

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
foreach(_bz_pc_dir "${CMAKE_SOURCE_DIR}/.deps/bitwuzla/lib/pkgconfig" "/opt/bitwuzla/lib/pkgconfig")
  if(EXISTS "${_bz_pc_dir}")
    if(WIN32)
      set(_karyo_pc_sep ";")
    else()
      set(_karyo_pc_sep ":")
    endif()
    if(DEFINED ENV{PKG_CONFIG_PATH} AND NOT "$ENV{PKG_CONFIG_PATH}" STREQUAL "")
      set(ENV{PKG_CONFIG_PATH} "$ENV{PKG_CONFIG_PATH}${_karyo_pc_sep}${_bz_pc_dir}")
    else()
      set(ENV{PKG_CONFIG_PATH} "${_bz_pc_dir}")
    endif()
  endif()
endforeach()
pkg_check_modules(BITWUZLA REQUIRED IMPORTED_TARGET bitwuzla)
find_library(UNICORN_LIBRARY NAMES unicorn libunicorn.so.2 REQUIRED)
message(STATUS "Found Unicorn library: ${UNICORN_LIBRARY}")

# Link against shared LLVM library if available, otherwise individual components
if(TARGET LLVM)
  set(KARYO_LLVM_LIBS LLVM)
else()
  llvm_map_components_to_libnames(KARYO_LLVM_LIBS
    Core Passes Support IRReader BitWriter BitReader Linker Target TargetParser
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
# Core libraries: strict acyclic DAG aggregated by karyo_core
# ---------------------------------------------------------------------------
function(karyo_configure_lib target)
  target_compile_options(${target} PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    ${KARYO_SANITIZER_COMPILE_FLAGS}
  )
  target_link_options(${target} PUBLIC ${KARYO_SANITIZER_LINK_FLAGS})
endfunction()

add_library(karyo_base STATIC
  src/overlay.cpp
  src/pe_image.cpp
  src/abi_spec.cpp
  src/coff_symbols.cpp
  src/win32_abi_db.cpp
  src/disasm.cpp
  src/func_summary.cpp
  src/sleigh_engine.cpp
  src/pcode_normalize.cpp
  src/x86_semantics.cpp
  src/pcode_lowering.cpp
  src/pcode_userop_lowering.cpp
  src/intrinsics.cpp
)
target_include_directories(karyo_base
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LLVM_INCLUDE_DIRS}
)
target_compile_definitions(karyo_base
  PUBLIC
    KARYO_SLEIGH_SPEC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/third_party/sleigh/specs"
)
target_link_libraries(karyo_base
  PUBLIC
    karyo_sleigh
    LIEF::LIEF
    Zydis::Zydis
    ${KARYO_LLVM_LIBS}
)
if(WIN32)
  target_link_libraries(karyo_base PUBLIC ws2_32)
endif()
karyo_configure_lib(karyo_base)

add_library(karyo_ir_analysis STATIC
  src/ir_semantics.cpp
  src/alloca_analysis.cpp
  src/finite_domain.cpp
  src/finite_domain_structural.cpp
  src/iat_binding.cpp
  src/lut_synth.cpp
  src/ir_diag_sites.cpp
  src/ir_diag_memory.cpp
  src/ir_diag_loads.cpp
)
target_link_libraries(karyo_ir_analysis
  PUBLIC
    karyo_base
)
karyo_configure_lib(karyo_ir_analysis)

add_library(karyo_smt STATIC
  src/smt_ir_eval.cpp
  src/smt/cone_slice.cpp
  src/smt/concrete_eval.cpp
  src/smt/translator.cpp
  src/smt/verify_equiv.cpp
  src/smt/opaque_predicates.cpp
  src/smt/branch_comparisons.cpp
  src/smt/indirect_branches.cpp
)
target_link_libraries(karyo_smt
  PUBLIC
    karyo_ir_analysis
    PkgConfig::BITWUZLA
)
if(NOT WIN32)
  foreach(_bz_libdir IN LISTS BITWUZLA_LIBRARY_DIRS)
    target_link_options(karyo_smt PUBLIC "LINKER:-rpath,${_bz_libdir}")
  endforeach()
else()
  get_filename_component(_karyo_deps_bz_abs "${CMAKE_SOURCE_DIR}/.deps/bitwuzla" ABSOLUTE)
  foreach(_bz_libdir IN LISTS BITWUZLA_LIBRARY_DIRS)
    get_filename_component(_bz_bindir "${_bz_libdir}/../bin" ABSOLUTE)
    if(IS_DIRECTORY "${_bz_bindir}")
      cmake_path(IS_PREFIX _karyo_deps_bz_abs "${_bz_bindir}" NORMALIZE _is_local_bz)
      if(_is_local_bz)
        file(GLOB _bz_dlls "${_bz_bindir}/*.dll")
      else()
        file(GLOB _bz_dlls "${_bz_bindir}/*bitwuzla*.dll")
      endif()
      if(_bz_dlls)
        file(COPY ${_bz_dlls} DESTINATION "${CMAKE_BINARY_DIR}")
        if(KARYO_BUILD_PYTHON)
          file(COPY ${_bz_dlls} DESTINATION "${CMAKE_BINARY_DIR}/python")
        endif()
      endif()
    endif()
  endforeach()
endif()
karyo_configure_lib(karyo_smt)

add_library(karyo_passes STATIC
  src/lifter/lifted_module.cpp
  src/lifter/coff_codegen.cpp
  src/lifter/llvm_lifter.cpp
  src/llvm_passes.cpp
  src/passes/overlay_fold.cpp
  src/passes/fold_const_overlay_loops.cpp
  src/passes/stack_arena_promote.cpp
  src/passes/promote_symbolic_stack_window.cpp
  src/passes/forward_alloca_loads.cpp
  src/passes/dead_alloca_stores.cpp
  src/passes/fold_luts.cpp
  src/passes/fold_luts_analysis.cpp
  src/passes/fold_luts_fusion.cpp
  src/passes/localize_stack_frame.cpp
  src/passes/attach_provenance_allocas.cpp
  src/passes/compact_stack_frame.cpp
  src/passes/reg_phi_passes.cpp
  src/passes/path_specialize.cpp
  src/passes/mba_simplify.cpp
  src/passes/mba_linear_solver.cpp
  src/passes/mba_split_limbs_and_ivs.cpp
  src/passes/branch_cond_prop.cpp
  src/passes/branch_cond_prop_cones.cpp
  src/passes/branch_cond_prop_cfg.cpp
  src/passes/dead_alloca.cpp
  src/passes/finite_set_prop.cpp
  src/passes/cone_eval.cpp
  src/passes/flag_compare_fold.cpp
  src/passes/scalarize_allocas.cpp
  src/passes/ir_cleanup_passes.cpp
  src/passes/indirect_branch_pass.cpp
  src/passes/opaque_predicate_pass.cpp
  src/passes/branch_comparison_pass.cpp
  src/passes/cfg_rewrite.cpp
  src/passes/region_slice.cpp
  src/passes/loop_invariants.cpp
  src/ir_verbs.cpp
  src/cobra_mba.cpp
)
set_source_files_properties(src/cobra_mba.cpp PROPERTIES
  COMPILE_OPTIONS "-std=c++23;-Wno-missing-field-initializers"
)
target_link_libraries(karyo_passes
  PUBLIC
    karyo_smt
    karyo_ir_analysis
    karyo_base
    karyo_cobra
)
karyo_configure_lib(karyo_passes)

add_library(karyo_emulator STATIC
  src/emulator.cpp
  src/emulator/uc_setup.cpp
  src/emulator/win32_env.cpp
  src/emulator/win32_api_dispatch.cpp
  src/emulator/seh_dispatch.cpp
  src/emulator/ttd_record.cpp
  src/emulator/ttd_query.cpp
)
target_link_libraries(karyo_emulator
  PUBLIC
    karyo_base
    ${UNICORN_LIBRARY}
    PkgConfig::ZSTD
)
karyo_configure_lib(karyo_emulator)

add_library(karyo_patcher STATIC
  src/pe_runtime_stubs.cpp
  src/pe_patcher.cpp
)
target_link_libraries(karyo_patcher
  PUBLIC
    karyo_base
)
karyo_configure_lib(karyo_patcher)

add_library(karyo_workspace STATIC
  src/workspace.cpp
)
target_link_libraries(karyo_workspace
  PUBLIC
    karyo_base
    SQLite::SQLite3
    PkgConfig::ZSTD
)
karyo_configure_lib(karyo_workspace)

add_library(karyo_concolic STATIC
  src/concolic/value_graph.cpp
  src/concolic/eval_state.cpp
  src/concolic/value_facts.cpp
  src/concolic/value_facts_const.cpp
  src/concolic/eval_walk_env.cpp
  src/concolic/block_eval.cpp
  src/concolic/block_eval_bounds.cpp
  src/concolic/block_eval_mem.cpp
  src/concolic/eval_walk.cpp
  src/concolic/eval_walk_join.cpp
  src/concolic/eval_walk_calls.cpp
  src/concolic/abi_marshal.cpp
  src/concolic/eval_lift.cpp
  src/concolic/state.cpp
  src/concolic/post_opt.cpp
  src/concolic/site_mem_bundle.cpp
  src/concolic/site_probe.cpp
  src/concolic/site_probe_utils.cpp
  src/concolic/walk_profile.cpp
  src/concolic/explorer.cpp
)
target_link_libraries(karyo_concolic
  PUBLIC
    karyo_passes
    karyo_smt
    karyo_ir_analysis
    karyo_emulator
    karyo_base
)
karyo_configure_lib(karyo_concolic)

add_library(karyo_trace_lifter STATIC
  src/trace/pcode_cache.cpp
  src/trace/stepper.cpp
  src/trace/observers.cpp
  src/trace/taint_lift.cpp
  src/trace/taint_simplify.cpp
  src/trace/concrete_oracle.cpp
)
target_link_libraries(karyo_trace_lifter
  PUBLIC
    karyo_passes
    karyo_ir_analysis
    karyo_emulator
    karyo_base
)
karyo_configure_lib(karyo_trace_lifter)

add_library(karyo_project STATIC
  src/project.cpp
)
target_link_libraries(karyo_project
  PUBLIC
    karyo_concolic
    karyo_trace_lifter
    karyo_patcher
    karyo_emulator
    karyo_workspace
    karyo_passes
    karyo_smt
    karyo_base
)
karyo_configure_lib(karyo_project)

add_library(karyo_core INTERFACE)
target_link_libraries(karyo_core INTERFACE karyo_project)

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
    if(NOT _nb_res EQUAL 0)
      if(WIN32 AND EXISTS "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
        set(_karyo_venv_py "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
      elseif(EXISTS "${CMAKE_SOURCE_DIR}/.venv/bin/python3")
        set(_karyo_venv_py "${CMAKE_SOURCE_DIR}/.venv/bin/python3")
      else()
        set(_karyo_venv_py "")
      endif()
      if(_karyo_venv_py)
        execute_process(
          COMMAND "${_karyo_venv_py}" -m nanobind --cmake_dir
          OUTPUT_STRIP_TRAILING_WHITESPACE
          OUTPUT_VARIABLE _nb_cmake_dir
          RESULT_VARIABLE _nb_res
          ERROR_QUIET
        )
      endif()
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
  if(WIN32)
    set_target_properties(_karyo_native PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
    )
  endif()
endif()

# ---------------------------------------------------------------------------
# C++ Unit Tests (GoogleTest)
# ---------------------------------------------------------------------------
if(KARYO_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)

  add_library(karyo_test_pass_plugin MODULE
    tests/cpp/test_pass_plugin.cpp
  )
  target_include_directories(karyo_test_pass_plugin PRIVATE ${LLVM_INCLUDE_DIRS})
  if(TARGET LLVM)
    target_link_libraries(karyo_test_pass_plugin PRIVATE LLVM)
  endif()
  target_compile_options(karyo_test_pass_plugin PRIVATE
    -Wall -Wextra -Wno-unused-parameter
    ${KARYO_SANITIZER_COMPILE_FLAGS}
  )
  target_link_options(karyo_test_pass_plugin PRIVATE ${KARYO_SANITIZER_LINK_FLAGS})

  add_executable(karyo_tests
    tests/cpp/test_pe_and_overlay.cpp
    tests/cpp/test_disasm_and_cfg.cpp
    tests/cpp/test_sleigh_and_llvm.cpp
    tests/cpp/test_workspace_experiments.cpp
    tests/cpp/test_phase2_passes_and_patcher.cpp
    tests/cpp/test_phase3_smt_engine.cpp
    tests/cpp/test_phase4_vm_devirt.cpp
    tests/cpp/test_pcode_eval_primitives.cpp
    tests/cpp/test_eval_walk.cpp
    tests/cpp/test_phase5_cobra_mba.cpp
    tests/cpp/test_ir_diag_sites.cpp
    tests/cpp/test_ir_diag_memory.cpp
    tests/cpp/test_ir_diag_loads.cpp
    tests/cpp/test_project_discovery.cpp
    tests/cpp/test_region_slice_and_loop_invariants.cpp
    tests/cpp/test_trace_lifter.cpp
    tests/cpp/test_win32_env_and_ttd.cpp
    tests/cpp/test_xmm_abi.cpp
    tests/cpp/test_general_pass_upgrades.cpp
    tests/cpp/test_report_fixes.cpp
  )
  add_dependencies(karyo_tests karyo_test_pass_plugin)
  target_compile_definitions(karyo_tests PRIVATE
    KARYO_TEST_PASS_PLUGIN_PATH="$<TARGET_FILE:karyo_test_pass_plugin>"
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
