#!/data/data/com.termux/files/usr/bin/bash
# 实验 01：单图视觉问答冒烟测试（llama-mtmd-cli）
# 用法：bash 01_vlm_smoke.sh [cpu|gpu|compare]   (默认 compare)
# 产物：~/bench/results/01_vlm_smoke.txt（追加累积）
# 指标：首次输出耗时(TTFT, 墙钟) / 总耗时 / 峰值 RSS / llama 自带 pp,tg 速率
set -u

MODE="${1:-compare}"
MODEL=~/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
MMPROJ=~/models/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf
IMG=~/bench/assets/test_scene.png
CPU_BIN=~/llama.cpp/build/bin/llama-mtmd-cli
GPU_BIN=~/llama.cpp/build-vulkan/bin/llama-mtmd-cli
OUT=~/bench/results/01_vlm_smoke.txt
PROMPT="请用中文描述这张图片：有哪些形状、颜色、位置和文字？"
NT=128
mkdir -p ~/bench/results

# 运行并在后台采样 VmHWM（峰值常驻内存）
run_measured() {
  local tag="$1"; shift
  local t0 t1 peak=0 pid rc v
  t0=$(date +%s%N)
  "$@" > ~/bench/results/.m0_tmp.txt 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    v=$(awk '/VmHWM/{print $2}' /proc/$pid/status 2>/dev/null)
    [ -n "${v:-}" ] && [ "$v" -gt "$peak" ] && peak=$v
    sleep 0.2
  done
  wait "$pid"; rc=$?
  t1=$(date +%s%N)
  echo "----- [$tag] exit=$rc 墙钟=$(( (t1-t0)/1000000 ))ms 峰值RSS=$(( peak/1024 ))MB -----"
  cat ~/bench/results/.m0_tmp.txt
}

run_cpu() {
  echo "===== [CPU] llama-mtmd-cli 单图 ====="
  run_measured CPU "$CPU_BIN" -m "$MODEL" --mmproj "$MMPROJ" --image "$IMG" \
    -p "$PROMPT" -n "$NT" -t 4 -c 2048 -b 512 -ub 128 --perf
}

run_gpu() {
  echo "===== [GPU] llama-mtmd-cli 单图 (ngl=99, ub=128) ====="
  if [ ! -x "$GPU_BIN" ]; then echo "[跳过] 无 build-vulkan llama-mtmd-cli"; return; fi
  run_measured GPU "$GPU_BIN" -m "$MODEL" --mmproj "$MMPROJ" --image "$IMG" \
    -p "$PROMPT" -n "$NT" -t 4 -c 2048 -b 512 -ub 128 -ngl 99 --perf
}

{
  echo
  echo "=============================================="
  echo "实验 01 单图 VQA 冒烟 | 模式: $MODE | $(date)"
  echo "模型: Qwen2.5-VL-3B-Instruct Q4_K_M + mmproj Q8_0"
  echo "图片: test_scene.png (800x600 合成几何图)"
  echo "提示词: $PROMPT"
  echo "=============================================="
  case "$MODE" in
    cpu) run_cpu ;;
    gpu) run_gpu ;;
    compare) run_cpu; echo; run_gpu ;;
    *) echo "未知模式: $MODE（用 cpu|gpu|compare）"; exit 1 ;;
  esac
  echo "--- 结束 ---"
} 2>&1 | tee -a "$OUT"
rm -f ~/bench/results/.m0_tmp.txt
