cmake_minimum_required(VERSION 3.21)
project(zsplat LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(ZSPLAT_ZTENSOR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ztensor"
    CACHE PATH "Path to the ztensor source checkout")
if(NOT EXISTS "${ZSPLAT_ZTENSOR_SOURCE_DIR}/include/ztensor/zt/Tensor.h")
    message(FATAL_ERROR
        "ztensor sources missing in ${ZSPLAT_ZTENSOR_SOURCE_DIR}. "
        "Run 'git submodule update --init third_party/ztensor' or set "
        "-DZSPLAT_ZTENSOR_SOURCE_DIR=/path/to/ztensor.")
endif()

set(BUILD_TESTS_DEFAULT OFF)
set(BUILD_EXAMPLES_DEFAULT OFF)
add_subdirectory("${ZSPLAT_ZTENSOR_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ztensor"
                 EXCLUDE_FROM_ALL)

add_library(zsplat
    src/Colmap.cpp
    src/GaussianCloud.cpp
    src/PinholeCamera.cpp)
add_library(zsplat::zsplat ALIAS zsplat)
target_compile_features(zsplat PUBLIC cxx_std_17)
target_include_directories(zsplat PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_link_libraries(zsplat PUBLIC zt::ztensor)
# Strict warnings, mirroring ztensor's configuration (build tree only).
target_link_libraries(zsplat PRIVATE $<BUILD_INTERFACE:zt::warnings>)

option(ZSPLAT_BUILD_EXAMPLES "Build zsplat examples" ON)
if(ZSPLAT_BUILD_EXAMPLES)
    add_executable(zsplat_basic examples/basic.cpp)
    add_executable(zsplat_pinhole examples/pinhole_camera.cpp)
    add_executable(zsplat_colmap_check examples/colmap_check.cpp)
    target_link_libraries(zsplat_basic PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_pinhole PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_colmap_check PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_basic PRIVATE zt::warnings)
    target_link_libraries(zsplat_pinhole PRIVATE zt::warnings)
    target_link_libraries(zsplat_colmap_check PRIVATE zt::warnings)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(GTest CONFIG REQUIRED)
    add_executable(zsplat_tests
        tests/test_colmap.cpp
        tests/test_gaussian_cloud.cpp
        tests/test_pinhole_camera.cpp)
    target_link_libraries(zsplat_tests PRIVATE zsplat::zsplat GTest::gtest_main)
    target_link_libraries(zsplat_tests PRIVATE zt::warnings)
    include(GoogleTest)
    gtest_discover_tests(zsplat_tests)
endif()
