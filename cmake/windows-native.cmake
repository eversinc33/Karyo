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
  if(TARGET karyo_test_pass_plugin AND NOT TARGET LLVM)
    target_link_libraries(karyo_test_pass_plugin PRIVATE LLVMCore LLVMPasses)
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

  # CPython loads extension dependencies from the module directory, not PATH.
  set(runtime_files
    "${uc_libdir}/unicorn.dll"
    "${_karyo_sdk}/bz-msvc/bin/libgmp-10.dll" "${_karyo_sdk}/bz-msvc/bin/libmpfr-6.dll"
    "${_karyo_sdk}/bz-msvc/bin/libgcc_s_seh-1.dll"
    "${_karyo_sdk}/msvc-sdk/bin/zlib.dll" "${_karyo_sdk}/msvc-sdk/bin/zstd.dll"
    "${_karyo_sdk}/msvc-sdk/bin/sqlite3.dll")
  foreach(tgt _karyo_native karyo_tests)
    if(TARGET ${tgt})
      set_property(TARGET ${tgt} APPEND PROPERTY LINK_DEPENDS ${runtime_files})
      add_custom_command(TARGET ${tgt} PRE_LINK
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${runtime_files} "$<TARGET_FILE_DIR:${tgt}>" VERBATIM)
    endif()
  endforeach()
endfunction()
cmake_language(DEFER CALL karyo_windows_targets)
