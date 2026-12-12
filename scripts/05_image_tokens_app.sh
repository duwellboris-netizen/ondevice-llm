#!/usr/bin/env bash
# 05 图像 token 档位：App 实拍 → 常驻 llama-server 端到端延迟
#
# 用法: bash scripts/05_image_tokens_app.sh [档位...]   （默认 128 256 512）
#       RUNS=2 控制每档点几次「重拍」（每次另含启动自动拍的一帧）
# 前提: adb 已连接；SSH 免密到 Termux（见 CLAUDE.md）
# 输出: results/05_image_tokens_app.txt（追加）
set -u

TOKENS=${TOKENS:-"128 256 512"}
RUNS=${RUNS:-2}
PKG=com.ondevice.vqa
METRICS=/sdcard/Android/data/$PKG/files/metrics.txt
OUT=${OUT:-results/05_image_tokens_app.txt}
SSH=(ssh -p 8022 -i "$HOME/.ssh/id_ed25519_phone" -o IdentitiesOnly=yes \
     -o StrictHostKeyChecking=no u0_a242@localhost)

cd "$(dirname "$0")/.." || exit 1
adb devices | grep -q "device$" || { echo "adb 未连接"; exit 1; }

tap_retake() {
  local bounds x1 y1 x2 y2
  bounds=$(adb shell "uiautomator dump /sdcard/ui.xml >/dev/null 2>&1; cat /sdcard/ui.xml" \
    | grep -o 'text="重拍"[^>]*bounds="\[[0-9]*,[0-9]*\]\[[0-9]*,[0-9]*\]"' \
    | grep -o '\[[0-9]*,[0-9]*\]\[[0-9]*,[0-9]*\]')
  [ -z "$bounds" ] && { echo "找不到重拍按钮"; return 1; }
  x1=$(echo "$bounds" | sed -E 's/\[([0-9]+),.*/\1/')
  y1=$(echo "$bounds" | sed -E 's/\[[0-9]+,([0-9]+)\].*/\1/')
  x2=$(echo "$bounds" | sed -E 's/.*\[([0-9]+),[0-9]+\]$/\1/')
  y2=$(echo "$bounds" | sed -E 's/.*,([0-9]+)\]$/\1/')
  adb shell input tap $(( (x1 + x2) / 2 )) $(( (y1 + y2) / 2 ))
}

restart_server() {
  local tok=$1
  # 必须按 PID 杀 + 确认进程真的换了（start 模式检测到在运行会跳过重启）
  "${SSH[@]}" "pids=\$(pgrep -x llama-server); [ -n \"\$pids\" ] && kill \$pids; sleep 3; \
    IMG_TOKENS=$tok bash ~/bench/03_server_latency.sh start > ~/bench/start\${tok}.log 2>&1 & \
    for i in \$(seq 1 60); do curl -s 127.0.0.1:8080/health | grep -q '\"ok\"' && break; sleep 1; done; \
    pgrep -x llama-server >/dev/null && echo server_up"
}

echo "=== 05 图像 token 档位 | $(date '+%F %T') ===" | tee -a "$OUT"

for tok in $TOKENS; do
  echo "--- 档位 $tok ---" | tee -a "$OUT"
  restart_server "$tok" | tail -1
  adb shell "rm -f $METRICS"
  adb shell am force-stop $PKG
  adb shell am start -n $PKG/.MainActivity >/dev/null
  sleep 22   # 启动后自动拍一帧并完成推理
  for _ in $(seq 1 "$RUNS"); do
    tap_retake >/dev/null 2>&1
    sleep 22
  done
  adb shell "cat $METRICS" > /tmp/metrics_05.txt 2>/dev/null
  cat /tmp/metrics_05.txt | tee -a "$OUT"
  echo "  prompt tokens: $("${SSH[@]}" "grep 'prompt eval time' ~/bench/server.log | tail -1" \
    | sed 's/.*prompt eval time = *//')" | tee -a "$OUT"
  python scripts/analyze_metrics.py /tmp/metrics_05.txt 2>/dev/null | tee -a "$OUT"
  echo | tee -a "$OUT"
done
