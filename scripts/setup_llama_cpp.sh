#!/usr/bin/env bash
# 拉取 App 内嵌推理（JNI）所用 llama.cpp，固定到已验证的 b12855。
# 用法：bash scripts/setup_llama_cpp.sh
set -euo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="$DIR/third_party/llama.cpp"
TAG=b12855

if [ -d "$TARGET/.git" ]; then
    echo "已存在: $TARGET ($(git -C "$TARGET" describe --tags --always 2>/dev/null || echo unknown))"
    exit 0
fi

mkdir -p "$DIR/third_party"
echo "克隆 llama.cpp $TAG -> $TARGET"
git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$TARGET"
echo "完成: $(git -C "$TARGET" describe --tags --always)"
