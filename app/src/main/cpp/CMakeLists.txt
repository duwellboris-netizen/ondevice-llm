cmake_minimum_required(VERSION 3.22)
project(vqa_jni CXX C)

set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp)

# Debug 变体下 AGP 传 -O0，llama.cpp 会慢几十倍；强制 -O3（放在 -O0 之后，优先生效）
add_compile_options(-O3)

# 交叉编译时 ggml 的 GGML_NATIVE 为 OFF，默认只开基线 NEON；
# 显式打开骁龙 8+ 支持的 dotprod / i8mm，Q4_K 矩阵乘快数倍
if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+i8mm+fp16" CACHE STRING "" FORCE)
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

add_subdirectory(${LLAMA_DIR} ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

add_library(vqa SHARED llama_bridge.cpp)
target_link_libraries(vqa PRIVATE mtmd llama ggml android log)
target_compile_features(vqa PRIVATE cxx_std_17)
set_target_properties(vqa PROPERTIES CXX_VISIBILITY_PRESET hidden)
