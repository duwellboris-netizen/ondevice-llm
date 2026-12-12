#!/data/data/com.termux/files/usr/bin/bash
# 实验 02：图像 token 阶梯 —— 延迟 vs 细节 的权衡
# 用法：bash 02_image_tokens.sh [cpu|gpu|compare]
# 产物：~/bench/results/02_image_tokens.txt（追加累积）
# 每档记录：墙钟 / 视觉编码耗时 / 峰值 RSS / 回答原文
set -u

MODE="${1:-compare}"
MODEL=~/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
MMPROJ=~/models/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf
IMG=~/bench/assets/test_scene.png
CPU_BIN=~/llama.cpp/build/bin/llama-mtmd-cli
GPU_BIN=~/llama.cpp/build-vulkan/bin/llama-mtmd-cli
OUT=~/bench/results/02_image_tokens.txt
PROMPT="请用中文描述这张图片：有哪些形状、颜色、位置和文字？"
NT=96
mkdir -p ~/bench/results
TOKENS="128 256 512 1024 default"

run_one() {
  local tag="$1" bin="$2" ntok="$3"
  local extra=()
  [ -n "$ntok" ] && extra=(--image-min-tokens "$ntok" --image-max-tokens "$ntok")
  local t0 t1 peak=0 pid rc v tmp=~/bench/results/.m2_tmp.txt
  echo "----- [$tag tokens=${ntok:-default}] -----"
  t0=$(date +%s%N)
  "$bin" -m "$MODEL" --mmproj "$MMPROJ" --image "$IMG" \
    -p "$PROMPT" -n "$NT" -t 4 -c 2048 -b 512 -ub 128 "${extra[@]}" > "$tmp" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    v=$(awk '/VmHWM/{print $2}' /proc/$pid/status 2>/dev/null)
    [ -n "${v:-}" ] && [ "$v" -gt "$peak" ] && peak=$v
    sleep 0.2
  done
  wait "$pid"; rc=$?
  t1=$(date +%s%N)
  echo "exit=$rc 墙钟=$(( (t1-t0)/1000000 ))ms 峰值RSS=$(( peak/1024 ))MB"
  grep -oE 'mtmd batch encoding done in [0-9]+ ms' "$tmp" | sed 's/^/  /'
  echo "  回答:"
  awk '/mtmd batch encoding done/{f=1;next} f' "$tmp" | sed 's/^/    /'
}

run_cpu() {
  echo "===== [CPU] 图像 token 阶梯 ====="
  for n in $TOKENS; do
    [ "$n" = default ] && n=""
    run_one CPU "$CPU_BIN" "$n"
  done
}

run_gpu() {
  if [ ! -x "$GPU_BIN" ]; then echo "[跳过] 无 build-vulkan llama-mtmd-cli"; return; fi
  echo "===== [GPU] 图像 token 阶梯 (ngl=99) ====="
  for n in $TOKENS; do
    [ "$n" = default ] && n=""
    run_one GPU "$GPU_BIN" "$n"
  done
}

{
  echo
  echo "=============================================="
  echo "实验 02 图像 token 阶梯 | 模式: $MODE | $(date)"
  echo "模型: Qwen2.5-VL-3B Q4_K_M + mmproj Q8_0"
  echo "------------------------------------------------"
  case "$MODE" in
    cpu) run_cpu ;;
    gpu) run_gpu ;;
    compare) run_cpu; echo; run_gpu ;;
    *) echo "未知模式: $MODE（用 cpu|gpu|compare）"; exit 1 ;;
  esac
  echo "--- 结束 ---"
} 2>&1 | tee -a "$OUT"
rm -f ~/bench/results/.m2_tmp.txt
