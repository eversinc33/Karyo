cmake_minimum_required(VERSION 3.24)

file(GLOB COBRA_CORE_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/lib/core/*.cpp"
)

add_library(karyo_cobra STATIC
  ${COBRA_CORE_SOURCES}
  lib/verify/SmtVerifier.cpp
  lib/llvm/MBADetector.cpp
  lib/llvm/IRReconstructor.cpp
  lib/llvm/CobraPass.cpp
  parser/ExprParser.cpp
)

set_target_properties(karyo_cobra PROPERTIES
  CXX_STANDARD 23
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(karyo_cobra
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/parser
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/shims
    ${CMAKE_CURRENT_SOURCE_DIR}/lib/core
    ${CMAKE_CURRENT_SOURCE_DIR}/lib/llvm
    ${LLVM_INCLUDE_DIRS}
)

separate_arguments(_cobra_llvm_defs NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_options(karyo_cobra PRIVATE ${_cobra_llvm_defs})

target_compile_definitions(karyo_cobra
  PUBLIC
    COBRA_HAS_SMT=1
)

target_link_libraries(karyo_cobra
  PUBLIC
    PkgConfig::BITWUZLA
    ${KARYO_LLVM_LIBS}
)

target_compile_options(karyo_cobra PRIVATE -O2 -Wno-unused-parameter -Wno-missing-field-initializers)
