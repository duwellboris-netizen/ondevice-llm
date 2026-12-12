#!/usr/bin/env bash
# 04 稳定性：App 连续 N 帧拍照问答（PC 端脚本，走 adb 自动点「重拍」）
#
# 用法: bash scripts/04_app_stability.sh [次数=20] [间隔秒=30]
# 前提: 手机已连接 adb；Termux 里 llama-server 常驻（03 脚本 start）
# 输出: results/04_app_stability.txt（追加），并打印 p50/p95 统计
set -u

N=${1:-20}
INTERVAL=${2:-30}
PKG=com.ondevice.vqa
METRICS=/sdcard/Android/data/$PKG/files/metrics.txt
OUT=${OUT:-results/04_app_stability.txt}

cd "$(dirname "$0")/.." || exit 1
adb devices | grep -q "device$" || { echo "adb 未连接"; exit 1; }

# 「重拍」按钮坐标从界面实时取，避免分辨率变化后点空
tap_retake() {
  local bounds
  bounds=$(adb shell "uiautomator dump /sdcard/ui.xml >/dev/null 2>&1; cat /sdcard/ui.xml" \
    | grep -o 'text="重拍"[^>]*bounds="\[[0-9]*,[0-9]*\]\[[0-9]*,[0-9]*\]"' \
    | grep -o '\[[0-9]*,[0-9]*\]\[[0-9]*,[0-9]*\]')
  if [ -z "$bounds" ]; then echo "找不到重拍按钮"; return 1; fi
  local x1 y1 x2 y2
  x1=$(echo "$bounds" | sed -E 's/\[([0-9]+),.*/\1/')
  y1=$(echo "$bounds" | sed -E 's/\[[0-9]+,([0-9]+)\].*/\1/')
  x2=$(echo "$bounds" | sed -E 's/.*\[([0-9]+),[0-9]+\]$/\1/')
  y2=$(echo "$bounds" | sed -E 's/.*,([0-9]+)\]$/\1/')
  adb shell input tap $(( (x1 + x2) / 2 )) $(( (y1 + y2) / 2 ))
}

echo "=== 04 App 稳定性 $N 帧 | $(date '+%F %T') ===" | tee -a "$OUT"

adb shell "rm -f $METRICS"
adb shell am force-stop $PKG
adb shell am start -n $PKG/.MainActivity >/dev/null
echo "等待首帧（约 25s）…"
sleep 25

for i in $(seq 1 "$N"); do
  tap_retake >/dev/null 2>&1
  sleep "$INTERVAL"
  adb devices | grep -q "device$" || echo "  !! 第 $i 帧后 adb 掉线" | tee -a "$OUT"
  echo "  run=$i $(date +%T)"
done

adb shell "cat $METRICS" > /tmp/metrics_04.txt 2>/dev/null
{
  echo "----- metrics（<epoch_ms> ok ttft=<ms> total=<ms> chars=<n>）-----"
  cat /tmp/metrics_04.txt
  echo "----- 统计 -----"
  python scripts/analyze_metrics.py /tmp/metrics_04.txt 2>/dev/null || true
  echo
} | tee -a "$OUT"
