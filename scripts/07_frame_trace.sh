#!/usr/bin/env bash
# 07 FrameTrace：跑 N 帧，采集全链路 trace（阶段耗时 + 资源快照）→ P50/P95/P99 + 慢帧归因
#
# 设备：vivo X80（唯一开发目标）；数据来自 App 的 files/trace.jsonl
# 用法: FRAMES=10 bash scripts/07_frame_trace.sh
# 前提: adb 已连接；App 已安装并有相机权限、模型在 files/models/
# 输出: results/07_frame_trace.jsonl（原始 trace） + results/07_frame_trace.txt（分析报告）
set -u

FRAMES=${FRAMES:-10}
PKG=com.ondevice.vqa
OUT=${OUT:-results/07_frame_trace.txt}
JSONL=${JSONL:-results/07_frame_trace.jsonl}
cd "$(dirname "$0")/.." || exit 1
adb devices | grep -q "device$" || { echo "adb 未连接"; exit 1; }

adb shell "svc power stayon true" >/dev/null 2>&1 || true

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

adb shell "am force-stop $PKG" >/dev/null 2>&1
adb shell "rm -f /sdcard/Android/data/$PKG/files/trace.jsonl"
MSYS_NO_PATHCONV=1 adb shell "am start -n $PKG/.MainActivity" >/dev/null 2>&1
sleep 32                                   # 模型加载 + 自动拍的第一帧
for i in $(seq 1 $((FRAMES - 1))); do
    tap_retake || break
    sleep 13
done
adb shell "am force-stop $PKG" >/dev/null 2>&1

adb exec-out cat "/sdcard/Android/data/$PKG/files/trace.jsonl" > "$JSONL"
echo "已采集 $(wc -l < "$JSONL") 帧 -> $JSONL"
python scripts/analyze_trace.py "$JSONL" --out "$OUT"
