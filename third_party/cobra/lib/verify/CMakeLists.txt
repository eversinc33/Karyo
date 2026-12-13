add_library(cobra-verify STATIC
    SmtVerifier.cpp
)
set_target_properties(cobra-verify PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(cobra-verify PUBLIC cobra-core PkgConfig::BITWUZLA)
target_include_directories(cobra-verify PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
