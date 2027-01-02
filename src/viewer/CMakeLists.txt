find_package(Vulkan REQUIRED)
find_package(Qt6 6.2 REQUIRED COMPONENTS Widgets Network)
find_program(ZSPLAT_GLSLC glslc REQUIRED)

set(shader_headers)
foreach(shader project.comp sort.comp merge.comp composite.comp depth.comp normal.comp screen.vert screen.frag overlay.frag
               lines.vert lines.frag radix/count.comp radix/scan.comp radix/scatter.comp)
    string(REPLACE "." "_" name "${shader}")
    string(REPLACE "/" "_" name "${name}")
    set(shader_environment vulkan1.0)
    if(shader MATCHES "^radix/")
        set(shader_environment vulkan1.1)
    endif()
    set(input "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/${name}.h")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${ZSPLAT_GLSLC}" --target-env=${shader_environment} -O
                "${input}" -o "${output}.spv"
        COMMAND "${CMAKE_COMMAND}" -DINPUT=${output}.spv -DOUTPUT=${output}
                -DNAME=${name} -P "${CMAKE_CURRENT_SOURCE_DIR}/EmbedShader.cmake"
        DEPENDS "${input}" shaders/bindings.glsl shaders/camera.glsl shaders/lens.glsl
                shaders/radix/common.glsl EmbedShader.cmake
        VERBATIM)
    list(APPEND shader_headers "${output}")
endforeach()

add_library(zsplat_viewer_vulkan STATIC VulkanContext.cpp GaussianRaster.cpp
            ${shader_headers})
target_include_directories(zsplat_viewer_vulkan PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(zsplat_viewer_vulkan PUBLIC zsplat::zsplat Vulkan::Vulkan
                      PRIVATE zt::warnings)

add_executable(zsplat_viewer Main.cpp Lens.cpp Language.cpp Inspector.cpp Viewport.cpp ViewportOverlay.cpp Welcome.cpp McpServer.cpp)
set_target_properties(zsplat_viewer PROPERTIES AUTOMOC ON)
find_program(ZSPLAT_LRELEASE NAMES lrelease-qt6 lrelease6 lrelease
             HINTS /usr/lib64/qt6/bin /usr/lib/qt6/bin)
if(ZSPLAT_LRELEASE)
    set(viewer_qm "${CMAKE_CURRENT_BINARY_DIR}/zh_CN.qm")
    add_custom_command(OUTPUT "${viewer_qm}"
        COMMAND "${ZSPLAT_LRELEASE}" "${CMAKE_CURRENT_SOURCE_DIR}/translations/zh_CN.ts"
                -qm "${viewer_qm}"
        DEPENDS translations/zh_CN.ts VERBATIM)
    target_compile_definitions(zsplat_viewer PRIVATE ZSPLAT_VIEWER_QM)
    qt_add_resources(zsplat_viewer viewer_language PREFIX "/translations"
                     BASE "${CMAKE_CURRENT_BINARY_DIR}" FILES "${viewer_qm}")
else()
    qt_add_resources(zsplat_viewer viewer_language PREFIX "/" FILES translations/zh_CN.ts)
endif()
qt_add_resources(zsplat_viewer viewer_icons PREFIX "/" FILES
    icons/folder.svg icons/camera.svg icons/frame.svg icons/guides.svg
    icons/down.svg icons/up.svg)
target_link_libraries(zsplat_viewer PRIVATE zsplat_viewer_vulkan Qt6::Widgets Qt6::Network zt::warnings)

# Keep Vulkan-only builds independent of the NVIDIA driver at link time.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_path(ZSPLAT_NVML_INCLUDE_DIR nvml.h
              HINTS ${CUDAToolkit_INCLUDE_DIRS} /usr/local/cuda/include)
    if(ZSPLAT_NVML_INCLUDE_DIR)
        target_include_directories(zsplat_viewer SYSTEM PRIVATE ${ZSPLAT_NVML_INCLUDE_DIR})
        target_compile_definitions(zsplat_viewer PRIVATE ZSPLAT_VIEWER_NVML)
    endif()
endif()

add_executable(zsplat_viewer_check Check.cpp)
target_link_libraries(zsplat_viewer_check PRIVATE zsplat_viewer_vulkan zt::warnings)
set_target_properties(zsplat_viewer zsplat_viewer_check PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
if(BUILD_CUDA_MODULE)
    add_executable(zsplat_geometry_check GeometryCheck.cpp)
    target_link_libraries(zsplat_geometry_check PRIVATE
                          zsplat_viewer_vulkan Qt6::Gui zt::warnings)
    set_target_properties(zsplat_geometry_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
    target_compile_definitions(zsplat_viewer_check PRIVATE ZSPLAT_VIEWER_CHECK_CUDA)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_sources(zsplat_viewer_vulkan PRIVATE ModelExchange.cpp cuda/PackModelCUDA.cu)
        target_link_libraries(zsplat_viewer_vulkan PRIVATE CUDA::cudart)
        add_executable(zsplat_viewer_interop_check InteropCheck.cpp)
        target_link_libraries(zsplat_viewer_interop_check PRIVATE
                              zsplat_viewer_vulkan CUDA::cudart zt::warnings)
        set_target_properties(zsplat_viewer_interop_check PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
        if(TARGET zsplat_colmap_training)
            find_package(Threads REQUIRED)
            target_sources(zsplat_viewer PRIVATE TrainingPanel.cpp TrainingSession.cpp)
            target_compile_definitions(zsplat_viewer PRIVATE ZSPLAT_VIEWER_TRAINING)
            target_link_libraries(zsplat_viewer PRIVATE zsplat_colmap_training
                                  CUDA::cudart Threads::Threads)
        endif()
    endif()
endif()
