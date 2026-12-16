cmake_minimum_required(VERSION 3.20)
project(coh2_fastsim_hooks LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(coh2_fastsim_bridge SHARED
    src/coh2_frame_bridge.cpp
    src/hook_util.cpp
    src/player_frame_history.cpp
    src/session_bootstrap.cpp
    src/gym_second_seat.cpp
)

target_include_directories(coh2_fastsim_bridge PRIVATE src)
option(COH2_GYM_TACTICAL "Build the optional tactical sidecar bridge" OFF)
option(COH2_GYM_VISIBLE_DUEL "Allow the private 1x duel launcher on the visible desktop" OFF)
if(COH2_GYM_TACTICAL)
    set(tactical_tree "${CMAKE_SOURCE_DIR}/build/tactical")
    if(COH2_GYM_VISIBLE_DUEL)
        set(tactical_tree "${CMAKE_SOURCE_DIR}/build/realtime_tactical")
    endif()
    if(NOT CMAKE_BINARY_DIR STREQUAL tactical_tree)
        message(FATAL_ERROR "Use the dedicated tactical build tree: ${tactical_tree}")
    endif()
    target_compile_definitions(coh2_fastsim_bridge PRIVATE COH2_GYM_TACTICAL=1)
endif()
if(COH2_GYM_VISIBLE_DUEL)
    target_compile_definitions(coh2_fastsim_bridge PRIVATE COH2_GYM_VISIBLE_DUEL=1)
endif()
target_compile_definitions(coh2_fastsim_bridge PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
    _WINSOCKAPI_
    COH2AILAB_CONTROL_PIPE_PREFIX="COH2AILAB_LOOP_CTL_"
    COH2AILAB_CAPABILITY_BRIDGE=1
    COH2AILAB_MAIN_MODULE_GRAPHICS_IAT=1
    COH2AILAB_SESSION_LOOP=1
    COH2_FASTSIM_ENABLE=1
)

if(MSVC)
    target_compile_options(coh2_fastsim_bridge PRIVATE /utf-8 /O2)
endif()

target_link_libraries(coh2_fastsim_bridge PRIVATE d3d9 d3d11 dxgi winmm psapi user32)
set_target_properties(coh2_fastsim_bridge PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin/Release"
    OUTPUT_NAME "coh2_fastsim_bridge"
)
