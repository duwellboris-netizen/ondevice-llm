#!/data/data/com.termux/files/usr/bin/bash
# 实验 00：长文本推理 CPU vs GPU 对比
# 用法：bash 00_longtext_cpu_gpu.sh [cpu|gpu|cpu-ub|interleave|all]   (默认 all)
# gpu 依赖 ~/llama.cpp/build-vulkan（GGML_VULKAN=ON）+ Turnip ICD
# cpu-ub：用与 gpu 相同的 ubatch 复测 CPU，保证对比公平
# 结果：results/00_longtext_cpu_gpu.txt（追加累积，一个实验一个文件）
set -u

MODE="${1:-all}"
MODEL=~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
CPU_BIN=~/llama.cpp/build/bin/llama-bench
GPU_BIN=~/llama.cpp/build-vulkan/bin/llama-bench
OUT=~/bench/results/00_longtext_cpu_gpu.txt
mkdir -p ~/bench/results

run_cpu() {
  echo "===== [CPU] 上下文缩放 (t=4) ====="
  for c in 2048 4096 8192; do
    echo "----- prompt $c -----"
    $CPU_BIN -m "$MODEL" -p "$c" -n 128 -t 4 -r 3
  done
}

# Turnip/Adreno 730 在「查询数 × 上下文长度 > ~0.5M」的 attention dispatch 上会 GPU hang
# （device lost），因此按上下文收紧 ubatch。实测阈值：
#   p2048 ub256 / p4096 ub128 可跑；ub512(p2048)、ub256(p4096) 必挂
ub_for_ctx() {
  case "$1" in
    2048) echo 256 ;;
    4096) echo 128 ;;
    8192) echo 64 ;;
    *)    echo 256 ;;
  esac
}

run_gpu() {
  echo "===== [GPU] 上下文缩放 (ngl=99, t=4, Turnip Adreno 730) ====="
  if [ -x "$GPU_BIN" ]; then
    for c in 2048 4096 8192; do
      ub=$(ub_for_ctx "$c")
      echo "----- prompt $c (ub=$ub) -----"
      $GPU_BIN -m "$MODEL" -p "$c" -n 128 -t 4 -ngl 99 -ub "$ub" -b 2048 -r 3
    done
  else
    echo "[跳过] build-vulkan 未编译，需先 cmake -DGGML_VULKAN=ON 编译后再跑 gpu 模式"
  fi
}

# 与 GPU 同 ubatch 的 CPU 复测：GPU 被迫用小 ubatch，CPU 用默认 512 不公平
run_cpu_matched() {
  echo "===== [CPU] 与 GPU 相同的 ubatch 复测 (t=4) ====="
  for c in 2048 4096 8192; do
    ub=$(ub_for_ctx "$c")
    echo "----- prompt $c (ub=$ub) -----"
    $CPU_BIN -m "$MODEL" -p "$c" -n 128 -t 4 -ub "$ub" -b 2048 -r 3
  done
}

# 同一上下文内 CPU/GPU 交替跑，均衡热状态（整轮约 1 小时，避免顺序偏置）
run_interleave() {
  echo "===== [INTERLEAVE] 同上下文交替 CPU/GPU，ub 按上下文缩放 ====="
  if [ ! -x "$GPU_BIN" ]; then
    echo "[跳过] 无 build-vulkan"
    return
  fi
  for c in 2048 4096 8192; do
    ub=$(ub_for_ctx "$c")
    echo "----- prompt $c (ub=$ub) | GPU -----"
    $GPU_BIN -m "$MODEL" -p "$c" -n 128 -t 4 -ngl 99 -ub "$ub" -b 2048 -r 3
    echo "----- prompt $c (ub=$ub) | CPU -----"
    $CPU_BIN -m "$MODEL" -p "$c" -n 128 -t 4 -ub "$ub" -b 2048 -r 3
  done
}

{
  echo
  echo "=============================================="
  echo "实验 00 运行记录 | 模式: $MODE | $(date)"
  echo "模型: qwen2.5-1.5b-instruct-q4_k_m.gguf"
  echo "硬件: Snapdragon 8+ Gen 1 / Adreno 730 / 12GB"
  echo "=============================================="
  case "$MODE" in
    cpu) run_cpu ;;
    gpu) run_gpu ;;
    cpu-ub) run_cpu_matched ;;
    interleave) run_interleave ;;
    all) run_cpu; echo; run_gpu ;;
    *)  echo "未知模式: $MODE（用 cpu|gpu|cpu-ub|all）"; exit 1 ;;
  esac
  echo "--- 结束 ---"
} 2>&1 | tee -a "$OUT"
