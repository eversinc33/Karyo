find_package(ZLIB REQUIRED)

set(SLEIGH_SOURCES
  src/xml.cc
  src/marshal.cc
  src/space.cc
  src/float.cc
  src/address.cc
  src/pcoderaw.cc
  src/translate.cc
  src/opcodes.cc
  src/globalcontext.cc
  src/sleigh.cc
  src/pcodeparse.cc
  src/pcodecompile.cc
  src/sleighbase.cc
  src/slghsymbol.cc
  src/slghpatexpress.cc
  src/slghpattern.cc
  src/semantics.cc
  src/context.cc
  src/slaformat.cc
  src/compression.cc
  src/filemanage.cc
  src/loadimage.cc
  src/memstate.cc
  src/emulate.cc
  src/opbehavior.cc
)

add_library(karyo_sleigh STATIC ${SLEIGH_SOURCES})
target_include_directories(karyo_sleigh SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(karyo_sleigh PUBLIC ZLIB::ZLIB)
if(WIN32)
  target_compile_definitions(karyo_sleigh PRIVATE _WINDOWS)
endif()
set_target_properties(karyo_sleigh PROPERTIES
  CXX_STANDARD 17
  POSITION_INDEPENDENT_CODE ON
)
# Silence third-party compiler warnings from upstream Ghidra SLEIGH C++ sources
target_compile_options(karyo_sleigh PRIVATE -w)
