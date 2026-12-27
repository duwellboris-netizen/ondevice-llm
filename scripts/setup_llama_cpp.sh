#!/usr/bin/env bash
# 拉取构建依赖：llama.cpp（固定 b12855 + Android/Vulkan 补丁）、Vulkan-Headers、SPIRV-Headers（固定 commit）。
# 用法：bash scripts/setup_llama_cpp.sh
set -euo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="$DIR/third_party/llama.cpp"
PATCH="$DIR/scripts/patches/llama-b12855-android-vulkan.patch"
TAG=b12855

if [ ! -d "$TARGET/.git" ]; then
    mkdir -p "$DIR/third_party"
    echo "克隆 llama.cpp $TAG -> $TARGET"
    git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$TARGET"
else
    echo "已存在: $TARGET ($(git -C "$TARGET" describe --tags --always 2>/dev/null || echo unknown))"
fi

# 补丁内容：Vulkan 1.1 设备兼容（Adreno 系统驱动）、Vulkan 初始化异常改为 ERROR 日志并返回
# nullptr（否则 C++ 异常会穿透 JNI 导致进程直接退出）、shader 目标环境降到 SPIR-V 1.3。
if [ -f "$PATCH" ]; then
    if git -C "$TARGET" apply --check "$PATCH" 2>/dev/null; then
        git -C "$TARGET" apply "$PATCH"
        echo "已应用补丁: $(basename "$PATCH")"
    elif git -C "$TARGET" apply --reverse --check "$PATCH" 2>/dev/null; then
        echo "补丁已应用: $(basename "$PATCH")"
    else
        echo "警告: 补丁无法应用（本地已有改动？），请检查 $TARGET" >&2
        exit 1
    fi
fi

# Vulkan 编译所需的头文件（固定 commit；源码不入库）
VULKAN_HEADERS_COMMIT=27673755cc88467e5d201001df7152475275a97f
SPIRV_HEADERS_COMMIT=7944ae8122329d77f6618b5984bd95335828eb1a

fetch_pinned() {
    local name="$1" url="$2" commit="$3" target="$4"
    if [ ! -d "$target/.git" ]; then
        echo "克隆 $name -> $target"
        git clone "$url" "$target"
        git -C "$target" checkout --detach "$commit" >/dev/null 2>&1
    else
        echo "已存在: $target ($(git -C "$target" rev-parse --short HEAD 2>/dev/null || echo unknown))"
    fi
}

fetch_pinned "Vulkan-Headers" "https://github.com/KhronosGroup/Vulkan-Headers" \
    "$VULKAN_HEADERS_COMMIT" "$DIR/third_party/Vulkan-Headers"
fetch_pinned "SPIRV-Headers" "https://github.com/KhronosGroup/SPIRV-Headers" \
    "$SPIRV_HEADERS_COMMIT" "$DIR/third_party/SPIRV-Headers"

echo "完成: $(git -C "$TARGET" describe --tags --always)"
