#!/data/data/com.termux/files/usr/bin/bash
# 实验 03：常驻 llama-server 的真实请求延迟（VLM，单图）
# 用法：bash 03_server_latency.sh [start|bench|stop]
#   start  启动常驻服务（Vulkan, ngl=99），图像 token 由 IMG_TOKENS 指定（默认 512）
#   bench  连发 3 次请求，测量 TTFT / 总时长 / 输出
#   stop   停止服务
# 产物：~/bench/results/03_server_latency.txt
set -u

BIN=~/llama.cpp/build-vulkan/bin/llama-server
MODEL=~/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
MMPROJ=~/models/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf
IMG=~/bench/assets/test_scene.png
PORT=8080
URL="http://127.0.0.1:$PORT"
OUT=~/bench/results/03_server_latency.txt
PROMPT="请用中文描述这张图片：有哪些形状、颜色、位置和文字？"
MAXTOK=40
IMG_TOKENS=${IMG_TOKENS:-512}
mkdir -p ~/bench/results

start_server() {
  if curl -s "$URL/health" | grep -q '"ok"'; then echo "[server] 已在运行"; return; fi
  echo "[server] 启动中…"
  setsid nohup "$BIN" -m "$MODEL" --mmproj "$MMPROJ" \
    -c 4096 -ngl 99 -t 4 -b 512 -ub 128 \
    --image-min-tokens "$IMG_TOKENS" --image-max-tokens "$IMG_TOKENS" \
    --host 127.0.0.1 --port "$PORT" \
    > ~/bench/server.log 2>&1 < /dev/null &
  for i in $(seq 1 90); do
    curl -s "$URL/health" 2>/dev/null | grep -q '"ok"' && { echo "[server] 就绪 ($i s)"; return; }
    sleep 1
  done
  echo "[server] 启动超时，看 ~/bench/server.log"
}

stop_server() {
  pkill -f 'llama-server.*--port 8080' && echo "[server] 已停止"
}

make_req() {
  local b64
  b64=$(base64 -w0 "$IMG")
  printf '{"messages":[{"role":"user","content":[{"type":"text","text":"%s"},{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}}]}],"max_tokens":%d,"temperature":0,"stream":true}\n' \
    "$PROMPT" "$b64" "$MAXTOK" > ~/bench/req.json
}

bench() {
  start_server
  make_req
  echo "===== 请求体 $(wc -c < ~/bench/req.json) 字节 | max_tokens=$MAXTOK ====="
  for i in 1 2 3; do
    local t0 t1 first="" ans=~/bench/results/.m3_ans.txt
    : > "$ans"
    t0=$(date +%s%N)
    curl -sN "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d @$HOME/bench/req.json \
      | while IFS= read -r line; do
          case "$line" in
            data:*'"content":"'*)
              if [ -z "$first" ]; then
                first=1
                echo "  首字TTFT=$(( ($(date +%s%N)-t0)/1000000 ))ms"
              fi
              printf '%s' "$line" | sed 's/.*"content":"//; s/".*//' >> "$ans"
              ;;
          esac
        done
    t1=$(date +%s%N)
    echo "----- [请求 $i] 总时长=$(( (t1-t0)/1000000 ))ms -----"
    cat "$ans"; echo
  done
}

case "${1:-bench}" in
  start) start_server ;;
  stop) stop_server ;;
  bench)
    {
      echo
      echo "=============================================="
      echo "实验 03 常驻服务延迟 | $(date)"
      echo "Vulkan ngl=99 | 图像 $IMG_TOKENS token | 输出上限 $MAXTOK token"
      echo "=============================================="
      bench
      echo "--- 结束 ---"
    } 2>&1 | tee -a "$OUT"
    ;;
  *) echo "用法: $0 [start|bench|stop]"; exit 1 ;;
esac
