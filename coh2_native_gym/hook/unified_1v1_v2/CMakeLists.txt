cmake_minimum_required(VERSION 3.20)
project(native_unified_1v1_v2 LANGUAGES C CXX)
option(COH2_GYM_VISIBLE_DUEL "Private realtime build" OFF)
set(variant unified_1v1_v2)
if(COH2_GYM_VISIBLE_DUEL)
    set(variant realtime_unified_1v1_v2)
endif()
get_filename_component(tree "${CMAKE_CURRENT_SOURCE_DIR}/../build/${variant}" ABSOLUTE)
if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_BINARY_DIR STREQUAL tree OR COH2_GYM_TACTICAL OR COH2_GYM_P5 OR COH2_GYM_P6)
    message(FATAL_ERROR "Dedicated x64 MSVC build in ${tree} required")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# The Python adapter is identical in both variants. The visible DLL has its own path.
foreach(module u_reader u_roster u_scar u_worker)
    configure_file(runtime/${module}.py python/${module}.py COPYONLY)
endforeach()

add_library(coh2_fastsim_bridge SHARED
    native/coh2_frame_bridge.cpp
    native/hook_util.cpp
    native/player_frame_history.cpp
    native/session_bootstrap.cpp
    native/gym_second_seat.cpp
)

target_include_directories(coh2_fastsim_bridge PRIVATE native)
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

target_link_libraries(coh2_fastsim_bridge PRIVATE d3d9 d3d11 dxgi winmm psapi user32)
set_target_properties(coh2_fastsim_bridge PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin/Release"
    OUTPUT_NAME "coh2_fastsim_bridge"
)

add_executable(joint_ppo ppo.cpp)
add_executable(joint_test test.cpp)
foreach(t coh2_fastsim_bridge joint_ppo joint_test)
    target_compile_features(${t} PRIVATE cxx_std_20)
    target_compile_definitions(${t} PRIVATE COH2_GYM_UNIFIED=1 NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    target_include_directories(${t} PRIVATE native "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../coh2_sim_lab")
    target_compile_options(${t} PRIVATE /utf-8 /fp:precise /O2)
endforeach()
add_custom_target(fingerprint ALL DEPENDS coh2_fastsim_bridge
    COMMAND "${Python3_EXECUTABLE}" -B -c "import hashlib,pathlib,sys; p=pathlib.Path(sys.argv[1]);p.with_suffix('.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest())" "$<TARGET_FILE:coh2_fastsim_bridge>" VERBATIM)
include(CTest)
if(BUILD_TESTING)
    # Disposable deterministic inputs, separate from training anchors and public weights.
    set(test_dir "${tree}/offline")
    add_custom_target(offline_inputs ALL
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/offline_inputs.py" "${test_dir}"
        VERBATIM)
    add_test(NAME joint_native COMMAND joint_test "${test_dir}")
    foreach(side soviet german)
        add_test(NAME gradient_${side} COMMAND joint_ppo --test "${test_dir}/${side}.bin")
    endforeach()
    set_tests_properties(joint_native gradient_soviet gradient_german PROPERTIES WORKING_DIRECTORY "${test_dir}")
endif()
