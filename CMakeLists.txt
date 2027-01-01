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

# Vendored PLY parser (MIT); kept out of the strict-warning scope on
# purpose so upstream sources stay pristine.
add_library(zsplat_miniply STATIC third_party/miniply/miniply.cpp)
target_compile_features(zsplat_miniply PUBLIC cxx_std_17)

add_library(zsplat
    src/Colmap.cpp
    src/GaussianCloud.cpp
    src/Init.cpp
    src/PinholeCamera.cpp
    src/Ply.cpp
    src/kernel/Adam.cpp
    src/kernel/Density.cpp
    src/kernel/Photometric.cpp
    src/kernel/Raster.cpp
    src/raster/Raster.cpp
    src/raster/Surface.cpp
    src/density/Density.cpp
    src/density/DensityBudget.cpp
    src/density/DensityStorage.cpp
    src/density/Vanilla.cpp
    src/density/Igs.cpp
    src/density/Mcmc.cpp
    src/density/Mrnf.cpp
    src/training/TrainingSchedule.cpp
    src/training/Appearance.cpp
    src/training/Training.cpp
    src/training/TrainingCheckpoint.cpp
    src/training/TrainingLoss.cpp)
add_library(zsplat::zsplat ALIAS zsplat)
target_compile_features(zsplat PUBLIC cxx_std_17)
target_include_directories(zsplat PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_include_directories(zsplat PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniply")
target_link_libraries(zsplat PUBLIC zt::ztensor)
target_link_libraries(zsplat PRIVATE zsplat_miniply)
# Strict warnings, mirroring ztensor's configuration (build tree only).
target_link_libraries(zsplat PRIVATE $<BUILD_INTERFACE:zt::warnings>)

# CUDA rasterization and densification backends, enabled together with ztensor's CUDA module.
# CUB ships with the CUDA toolkit and comes along with CUDA::cudart's
# interface include directories.
if(BUILD_CUDA_MODULE)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    find_package(CUDAToolkit REQUIRED)
    target_sources(zsplat PRIVATE
        src/kernel/cuda/AppearanceCUDA.cu
        src/kernel/cuda/AdamCUDA.cu
        src/kernel/cuda/PhotometricCUDA.cu
        src/kernel/cuda/RasterCUDA.cu
        src/kernel/cuda/SurfaceCUDA.cu
        src/kernel/cuda/MapCUDA.cpp
        src/kernel/cuda/StatisticsCUDA.cu
        src/kernel/cuda/TopologyCUDA.cu
        src/kernel/cuda/VanillaCUDA.cu
        src/kernel/cuda/LegacyCUDA.cu
        src/kernel/cuda/IgsCUDA.cu
        src/kernel/cuda/McmcCUDA.cu
        src/kernel/cuda/MrnfCUDA.cu)
    # Preserve the tensor path's separate multiply/add rounding.
    set_source_files_properties(src/kernel/cuda/AdamCUDA.cu
                                src/kernel/cuda/PhotometricCUDA.cu PROPERTIES
        COMPILE_OPTIONS "$<$<CUDA_COMPILER_ID:NVIDIA>:--fmad=false>;$<$<CUDA_COMPILER_ID:Clang>:-ffp-contract=off>")
    target_link_libraries(zsplat PRIVATE CUDA::cudart)
endif()

option(ZSPLAT_BUILD_EXAMPLES "Build zsplat examples" ON)
option(ZSPLAT_BUILD_VIEWER "Build the Qt/Vulkan Gaussian viewer" OFF)
if(TARGET CUDA::nvjpeg AND (ZSPLAT_BUILD_EXAMPLES OR ZSPLAT_BUILD_VIEWER))
    add_library(zsplat_colmap_training STATIC src/training/ColmapTraining.cpp
                src/training/cuda/JpegCUDA.cu)
    target_include_directories(zsplat_colmap_training
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src/training"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(zsplat_colmap_training PUBLIC zsplat::zsplat
                          PRIVATE CUDA::nvjpeg CUDA::cudart zt::warnings)
endif()

if(ZSPLAT_BUILD_EXAMPLES)
    add_executable(zsplat_basic examples/basic.cpp)
    add_executable(zsplat_pinhole examples/pinhole_camera.cpp)
    add_executable(zsplat_colmap_check examples/colmap_check.cpp)
    add_executable(zsplat_ply_check examples/ply_check.cpp)
    add_executable(zsplat_init_check examples/init_check.cpp)
    target_link_libraries(zsplat_basic PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_pinhole PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_colmap_check PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_ply_check PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_init_check PRIVATE zsplat::zsplat)
    target_link_libraries(zsplat_basic PRIVATE zt::warnings)
    target_link_libraries(zsplat_pinhole PRIVATE zt::warnings)
    target_link_libraries(zsplat_colmap_check PRIVATE zt::warnings)
    target_link_libraries(zsplat_ply_check PRIVATE zt::warnings)
    target_link_libraries(zsplat_init_check PRIVATE zt::warnings)
    if(BUILD_CUDA_MODULE)
        add_executable(zsplat_render_outputs examples/render_outputs.cpp)
        target_link_libraries(zsplat_render_outputs PRIVATE
                              zsplat::zsplat zt::warnings)
        add_executable(zsplat_render_check examples/render_check.cpp)
        target_link_libraries(zsplat_render_check PRIVATE
                              zsplat::zsplat CUDA::cudart zt::warnings)
        if(TARGET zsplat_colmap_training)
            add_executable(zsplat_train examples/train.cpp)
            target_link_libraries(zsplat_train PRIVATE zsplat_colmap_training zt::warnings)
        endif()
    endif()
endif()

option(ZSPLAT_BUILD_TRAINING_PROBE "Build the Linux CUDA allocation probe" OFF)
if(ZSPLAT_BUILD_TRAINING_PROBE)
    if(NOT TARGET zsplat_colmap_training OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
       OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR BUILD_SHARED_LIBS)
        message(FATAL_ERROR "The probe needs Linux LP64, static libraries, CUDA and nvJPEG examples")
    endif()
    target_compile_definitions(zsplat PRIVATE ZSPLAT_TRAINING_TRACE)
    add_executable(zsplat_training_probe
        scripts/training_probe/main.cpp scripts/training_probe/Trace.cpp)
    target_include_directories(zsplat_training_probe PRIVATE src)
    target_compile_definitions(zsplat_training_probe PRIVATE ZSPLAT_TRAINING_TRACE)
    target_link_libraries(zsplat_training_probe PRIVATE
        zsplat_colmap_training CUDA::nvjpeg CUDA::cudart zt::warnings)
    add_executable(zsplat_dssim_probe scripts/training_probe/dssim.cpp)
    add_executable(zsplat_adam_probe scripts/training_probe/adam.cu)
    foreach(probe zsplat_dssim_probe zsplat_adam_probe)
        target_include_directories(${probe} PRIVATE src)
        target_link_libraries(${probe} PRIVATE zsplat::zsplat CUDA::cudart zt::warnings)
    endforeach()
    # Observe both sides of the pinned ztensor pool without replacing it.
    foreach(symbol _ZN2zt11CUDA_MallocEmi _ZN2zt9CUDA_FreeEPvi cudaMallocAsync cudaFreeAsync)
        target_link_options(zsplat_training_probe PRIVATE "LINKER:--wrap=${symbol}")
    endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(GTest CONFIG REQUIRED)
    add_executable(zsplat_tests
        tests/test_colmap.cpp
        tests/test_gaussian_cloud.cpp
        tests/test_kernel.cpp
        tests/test_init.cpp
        tests/test_pinhole_camera.cpp
        tests/test_ply.cpp
        tests/density/test_density.cpp
        tests/density/test_igs.cpp
        tests/training/test_jpeg_cache.cpp
        tests/training/test_correction_loss.cpp
        tests/training/test_chroma.cpp
        tests/training/test_training.cpp)
    target_include_directories(zsplat_tests PRIVATE src tests)
    if(BUILD_CUDA_MODULE)
        target_sources(zsplat_tests PRIVATE
            tests/training/test_adam_cuda.cpp
            tests/training/test_photometric_cuda.cpp
            tests/density/test_legacy.cpp
            tests/density/test_mcmc.cpp
            tests/density/test_mrnf.cpp
            tests/density/test_vanilla.cpp
            tests/raster/test_warp_gradients.cu
            tests/raster/test_raster.cpp)
    endif()
    if(TARGET zsplat_colmap_training)
        target_sources(zsplat_tests PRIVATE tests/training/test_jpeg_prefetch.cpp)
        target_link_libraries(zsplat_tests PRIVATE zsplat_colmap_training CUDA::nvjpeg)
    endif()
    target_link_libraries(zsplat_tests PRIVATE zsplat::zsplat GTest::gtest_main)
    target_link_libraries(zsplat_tests PRIVATE zt::warnings)
    include(GoogleTest)
    gtest_discover_tests(zsplat_tests)
endif()

if(ZSPLAT_BUILD_VIEWER)
    add_subdirectory(src/viewer)
endif()
