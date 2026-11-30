cmake_minimum_required(VERSION 3.14)
project(edgetam.cpp VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ggml options — enable Metal on Apple
option(EDGETAM_METAL "Enable Metal backend" ON)
if(APPLE AND EDGETAM_METAL)
    set(GGML_METAL ON CACHE BOOL "" FORCE)
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
endif()

add_subdirectory(ggml)

# edgetam static library
add_library(edgetam STATIC edgetam.cpp edgetam.h)
target_include_directories(edgetam PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/stb
)
target_link_libraries(edgetam PUBLIC ggml)
target_compile_features(edgetam PUBLIC cxx_std_14)

# Examples (only when top-level)
option(EDGETAM_BUILD_EXAMPLES "Build example executables" ON)
if(EDGETAM_BUILD_EXAMPLES AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    add_subdirectory(examples)
endif()

# install
include(GNUInstallDirs)

install(TARGETS edgetam
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES edgetam.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/edgetam.pc.in
    ${CMAKE_CURRENT_BINARY_DIR}/edgetam.pc
    @ONLY
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/edgetam.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
