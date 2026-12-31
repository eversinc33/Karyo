# Opt in via CMAKE_PROJECT_karyo_INCLUDE. See docs/windows-native.md for the SDK layout.
if(NOT (WIN32 AND MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_SIZEOF_VOID_P EQUAL 8))
  message(FATAL_ERROR "The Windows native SDK requires an x64 clang-cl developer prompt")
endif()

set(_karyo_sdk "${CMAKE_CURRENT_SOURCE_DIR}/.deps")
list(PREPEND CMAKE_PREFIX_PATH
  "${_karyo_sdk}/llvm-19.1.7" "${_karyo_sdk}/LIEF-0.17.1-win64"
  "${_karyo_sdk}/zydis-4.1.1" "${_karyo_sdk}/msvc-sdk")
find_program(PKG_CONFIG_EXECUTABLE pkgconf PATHS "${_karyo_sdk}/msvc-sdk/bin" NO_DEFAULT_PATH REQUIRED)
set(ENV{PKG_CONFIG_PATH} "${_karyo_sdk}/bz-msvc/lib/pkgconfig;${_karyo_sdk}/msvc-sdk/lib/pkgconfig")
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
add_compile_options(/bigobj /utf-8)
add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)

# project() runs before find_package() and the target declarations.
function(karyo_windows_targets)
  # The LLVM binary distribution exports its build machine's absolute DIA path.
  if(TARGET LLVMDebugInfoPDB)
    get_target_property(pdb_deps LLVMDebugInfoPDB INTERFACE_LINK_LIBRARIES)
    find_library(host_dia diaguids PATHS "$ENV{VSINSTALLDIR}/DIA SDK/lib/amd64" NO_DEFAULT_PATH REQUIRED)
    list(TRANSFORM pdb_deps REPLACE "^.*/diaguids[.]lib$" "${host_dia}")
    set_property(TARGET LLVMDebugInfoPDB PROPERTY INTERFACE_LINK_LIBRARIES "${pdb_deps}")
  endif()
  if(TARGET karyo_test_pass_plugin)
    target_link_options(karyo_test_pass_plugin PRIVATE /EXPORT:llvmGetPassPluginInfo)
    if(NOT TARGET LLVM)
      target_link_libraries(karyo_test_pass_plugin PRIVATE LLVMCore LLVMPasses)
    endif()
  endif()

  # lld-link interprets the ELF rpath argument as a filename.
  foreach(prop LINK_OPTIONS INTERFACE_LINK_OPTIONS)
    get_property(opts TARGET karyo_smt PROPERTY ${prop})
    list(FILTER opts EXCLUDE REGEX "^LINKER:-rpath,")
    set_property(TARGET karyo_smt PROPERTY ${prop} "${opts}")
  endforeach()
  get_filename_component(uc_libdir "${UNICORN_LIBRARY}" DIRECTORY)
  # Derive the include directory from the import library, not a cached find_path result.
  get_filename_component(uc_headers "${uc_libdir}/../include" ABSOLUTE)
  if(NOT EXISTS "${uc_headers}/unicorn/unicorn.h")
    message(FATAL_ERROR "Missing Unicorn headers for ${UNICORN_LIBRARY} in ${uc_headers}")
  endif()
  target_include_directories(karyo_emulator SYSTEM PUBLIC "${uc_headers}")

  # Limit the all-ones literal and missing <array> workarounds to the affected sources.
  set_property(SOURCE third_party/sleigh/src/address.cc TARGET_DIRECTORY karyo_sleigh
    APPEND PROPERTY COMPILE_OPTIONS -Wno-error=c++11-narrowing)
  set_property(SOURCE third_party/cobra/lib/core/OrchestratorPasses.cpp TARGET_DIRECTORY karyo_cobra
    APPEND PROPERTY COMPILE_OPTIONS /FIarray)
  get_source_file_property(opts src/cobra_mba.cpp COMPILE_OPTIONS)
  list(TRANSFORM opts REPLACE "^-std=c[+][+]23$" "/std:c++latest")
  set_source_files_properties(src/cobra_mba.cpp PROPERTIES COMPILE_OPTIONS "${opts}")

  if(KARYO_ENABLE_SANITIZERS)
    execute_process(
      COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-resource-dir
      OUTPUT_VARIABLE sanitizer_resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
    set(sanitizer_search_dirs
      "${sanitizer_resource_dir}/lib/windows"
      "${sanitizer_resource_dir}/lib/x86_64-pc-windows-msvc")
    find_file(asan_runtime NAMES clang_rt.asan-x86_64.lib
      PATHS ${sanitizer_search_dirs} NO_DEFAULT_PATH NO_CACHE REQUIRED)
    find_file(asan_cxx_runtime NAMES clang_rt.asan_cxx-x86_64.lib
      PATHS ${sanitizer_search_dirs} NO_DEFAULT_PATH NO_CACHE REQUIRED)
    get_property(karyo_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(tgt IN LISTS karyo_targets)
      get_property(compile_opts TARGET ${tgt} PROPERTY COMPILE_OPTIONS)
      if(NOT "-fsanitize=address,undefined" IN_LIST compile_opts)
        continue()
      endif()
      list(TRANSFORM compile_opts REPLACE "^-fno-omit-frame-pointer$" "/clang:-fno-omit-frame-pointer")
      # The prebuilt LIEF static library emits /FAILIFMISMATCH:annotate_string=0
      # and annotate_vector=0; clang-cl's MSVC STL headers emit 1 when ASan is
      # enabled. Align that ABI metadata without disabling ASan/UBSan instrumentation.
      list(APPEND compile_opts "/D_DISABLE_STL_ANNOTATION")
      set_property(TARGET ${tgt} PROPERTY COMPILE_OPTIONS "${compile_opts}")
      foreach(prop LINK_OPTIONS INTERFACE_LINK_OPTIONS)
        get_property(link_opts TARGET ${tgt} PROPERTY ${prop})
        list(FILTER link_opts EXCLUDE REGEX "^-fsanitize=address,undefined$")
        set_property(TARGET ${tgt} PROPERTY ${prop} "${link_opts}")
      endforeach()
      get_property(target_type TARGET ${tgt} PROPERTY TYPE)
      if(target_type MATCHES "^(EXECUTABLE|MODULE_LIBRARY|SHARED_LIBRARY)$")
        # The static ASan runtime already contains the UBSan handlers.
        target_link_libraries(${tgt} PRIVATE "${asan_runtime}" "${asan_cxx_runtime}")
        target_link_options(${tgt} PRIVATE /INFERASANLIBS:NO /INCREMENTAL:NO
          "/wholearchive:${asan_runtime}" "/wholearchive:${asan_cxx_runtime}")
      endif()
    endforeach()
    # ASan frame instrumentation exceeds the PE default 1 MB stack reserve in
    # deep recursive analysis tests. Increase only the instrumented test binary.
    if(TARGET karyo_tests)
      target_link_options(karyo_tests PRIVATE /STACK:2097152)
    endif()
  endif()

  # CPython loads extension dependencies from the module directory, not PATH.
  set(runtime_files
    "${uc_libdir}/unicorn.dll"
    "${_karyo_sdk}/bz-msvc/bin/libgmp-10.dll" "${_karyo_sdk}/bz-msvc/bin/libmpfr-6.dll"
    "${_karyo_sdk}/bz-msvc/bin/libgcc_s_seh-1.dll"
    "${_karyo_sdk}/msvc-sdk/bin/zlib.dll" "${_karyo_sdk}/msvc-sdk/bin/zstd.dll"
    "${_karyo_sdk}/msvc-sdk/bin/sqlite3.dll")
  foreach(tgt _karyo_native karyo_tests karyo-fuzzer)
    if(TARGET ${tgt})
      set_property(TARGET ${tgt} APPEND PROPERTY LINK_DEPENDS ${runtime_files})
      add_custom_command(TARGET ${tgt} PRE_LINK
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${runtime_files} "$<TARGET_FILE_DIR:${tgt}>" VERBATIM)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER CALL karyo_windows_targets)
