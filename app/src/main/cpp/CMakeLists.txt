cmake_minimum_required(VERSION 3.22)
project(vqa_jni CXX C)

set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp)

# Debug 变体下 AGP 传 -O0，llama.cpp 会慢几十倍；强制 -O3（放在 -O0 之后，优先生效）
add_compile_options(-O3)

# 交叉编译时 ggml 的 GGML_NATIVE 为 OFF，默认只开基线 NEON；
# 显式打开骁龙 8+ 支持的 dotprod / i8mm，Q4_K 矩阵乘快数倍。
# VQA_SVE=ON 时加 SVE/SVE2/bf16（天玑 9000 等 ARMv9 且系统暴露 SVE 的机型；
# 会在 ggml repack 里启用 __ARM_FEATURE_SVE + MATMUL_INT8 内核）。注意：不支持 SVE 的 CPU 上会 SIGILL。
option(VQA_SVE "启用 ARM SVE/SVE2 编译选项（需 CPU 支持 SVE）" OFF)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    if(VQA_SVE)
        set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+i8mm+fp16+sve+sve2+bf16" CACHE STRING "" FORCE)
    else()
        set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+i8mm+fp16" CACHE STRING "" FORCE)
    endif()
    message(STATUS "VQA: ARM arch=${GGML_CPU_ARM_ARCH}")
endif()

# Vulkan 后端：视觉编码与解码都走 Adreno GPU。
# NDK 自带 Vulkan 头文件/libvulkan.so，只差 glslc（NDK shader-tools）和 SPIRV-Headers。
option(VQA_VULKAN "使用 Vulkan 后端" ON)
if(VQA_VULKAN AND ANDROID)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)

    get_filename_component(_vqa_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
    list(APPEND CMAKE_PREFIX_PATH "${_vqa_root}/third_party/spirv-prefix")
    set(SPIRV-Headers_DIR "${_vqa_root}/third_party/spirv-prefix/share/cmake/SPIRV-Headers"
        CACHE PATH "SPIRV-Headers config" FORCE)
    # NDK 没带 vulkan.hpp（C++ 绑定），用 Vulkan-Headers 的头文件
    set(Vulkan_INCLUDE_DIR "${_vqa_root}/third_party/Vulkan-Headers/include"
        CACHE PATH "Vulkan headers" FORCE)

    # 默认链接系统 libvulkan.so：Mali（天玑/Exynos 等）系统驱动自带完整 Vulkan，直接用系统 loader。
    # Adreno 老驱动只报 Vulkan 1.1（ggml 量化 shader 编不过），需 -DvqaBundledLoader=ON
    # 改用随 APK 打包的 Mesa Turnip + 通用 loader（libvqa_vulkan.so）。
    option(VQA_BUNDLED_VULKAN_LOADER "使用随包 Turnip/通用 loader（仅 Adreno 需要）" OFF)
    if(VQA_BUNDLED_VULKAN_LOADER)
        set(Vulkan_LIBRARY "${_vqa_root}/app/src/main/jniLibs/arm64-v8a/libvqa_vulkan.so"
            CACHE FILEPATH "Bundled Vulkan loader (Turnip)" FORCE)
    else()
        find_library(VQA_SYSTEM_VULKAN vulkan REQUIRED)
        set(Vulkan_LIBRARY "${VQA_SYSTEM_VULKAN}"
            CACHE FILEPATH "System Vulkan loader" FORCE)
    endif()
    message(STATUS "VQA: Vulkan loader=${Vulkan_LIBRARY} (bundled=${VQA_BUNDLED_VULKAN_LOADER})")

    if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        set(_vqa_glslc "${CMAKE_ANDROID_NDK}/shader-tools/windows-x86_64/glslc.exe")
    else()
        set(_vqa_glslc "${CMAKE_ANDROID_NDK}/shader-tools/linux-x86_64/glslc")
    endif()
    set(Vulkan_GLSLC_EXECUTABLE "${_vqa_glslc}" CACHE FILEPATH "" FORCE)
    message(STATUS "VQA: Vulkan ON, glslc=${Vulkan_GLSLC_EXECUTABLE}")
endif()

# 只编库：不要 common / 工具 / 服务端 / 测试；mtmd 独立编（内置 helper）
set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD     ON  CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP          OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)

# KleidiAI：ARM 优化微内核（Q4_K / Q8_0 矩阵乘，运行时按 CPU 特性选择）。默认 OFF：
# 实测天玑 9000（SVE 128-bit）上 Q4_K KleidiAI 内核不匹配（要求 32 字节 SVE），无可测收益。
# 想试可在 gradle 传 -PvqaKleidiai=ON；源码可放 third_party/kleidiai-src，否则配置时 FetchContent 拉取。
option(VQA_KLEIDIAI "启用 KleidiAI 优化内核（实验）" OFF)
set(GGML_CPU_KLEIDIAI ${VQA_KLEIDIAI} CACHE BOOL "" FORCE)
get_filename_component(_vqa_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
if(EXISTS "${_vqa_root}/third_party/kleidiai-src")
    set(FETCHCONTENT_SOURCE_DIR_KLEIDIAI "${_vqa_root}/third_party/kleidiai-src" CACHE PATH "" FORCE)
endif()

add_subdirectory(${LLAMA_DIR} ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

# Turnip 的 ICD 引用了 Wayland/X11 WSI 符号（Android 上没有，也永不调用），
# 但它以 BIND_NOW 链接，加载时符号必须全部可解析。桩库必须随 libvqa.so 一起
# 进全局符号作用域，所以链接成 libvqa 的依赖。
add_library(turnip_wsi_stub SHARED turnip_wsi_stub.c)

add_library(vqa SHARED llama_bridge.cpp)
target_link_libraries(vqa PRIVATE mtmd llama ggml android log neuralnetworks turnip_wsi_stub)
if(VQA_VULKAN)
    target_include_directories(vqa PRIVATE "${Vulkan_INCLUDE_DIR}")
endif()
target_compile_features(vqa PRIVATE cxx_std_17)
set_target_properties(vqa PROPERTIES CXX_VISIBILITY_PRESET hidden)
