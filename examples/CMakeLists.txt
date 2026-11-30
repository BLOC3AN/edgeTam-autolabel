# Example executables for edgetam.cpp

# Quantization tool (no GUI dependency)
add_executable(edgetam_quantize quantize.cpp)
target_link_libraries(edgetam_quantize PRIVATE ggml)

# Per-stage EdgeTAM encoder profiler (no GUI dependency)
add_executable(edgetam_profile profile_edgetam.cpp)
target_link_libraries(edgetam_profile PRIVATE edgetam)

# SDL2 + ImGui are optional — build only if SDL2 is found.
find_package(SDL2 QUIET)

if(SDL2_FOUND)
    add_subdirectory(third-party)

    add_executable(edgetam_label edgetam_label.cpp)
    target_link_libraries(edgetam_label PRIVATE edgetam imgui-sdl2 SDL2::SDL2)
else()
    message(STATUS "SDL2 not found — skipping GUI examples")
endif()
