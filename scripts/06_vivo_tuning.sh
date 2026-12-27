#!/usr/bin/env bash
# 06 vivo X80 运行时调参：调试属性（setprop）扫描 + 分阶段耗时统计
#
# 设备：vivo X80 (V2183A / 天玑 9000 / Mali-G710 / 12 GB / Android 16)，App 本地引擎（全 CPU）
# 用法: bash scripts/06_vivo_tuning.sh [base|props|all]   （默认 base）
#   base : 默认参数测一帧（记录各阶段耗时与解码 ms/tok）
#   props: 依次设置 debug.vqa.* 测线程/ubatch/flash/affinity
# 前提: adb 已连接；App 已安装、模型已在 /sdcard/Android/data/com.ondevice.vqa/files/models/
#       vivo 熄屏会断 adb，脚本开头会设置屏幕常亮
# 输出: results/06_vivo_tuning.txt（追加）
set -u

MODE="${1:-base}"
PKG=com.ondevice.vqa
ACT="$PKG/.MainActivity"
OUT=${OUT:-results/06_vivo_tuning.txt}
WAIT=${WAIT:-32}

cd "$(dirname "$0")/.." || exit 1
adb devices | grep -q "device$" || { echo "adb 未连接"; exit 1; }

adb shell "svc power stayon true" >/dev/null 2>&1 || true

set_props() {   # 先清空全部调试属性，再设置传入的 key value
    adb shell "setprop debug.vqa.affinity ''; setprop debug.vqa.verbose 0; \
      setprop debug.vqa.threads 0; setprop debug.vqa.threads_batch 0; \
      setprop debug.vqa.ubatch 0; setprop debug.vqa.nbatch 0; setprop debug.vqa.flash ''" >/dev/null 2>&1
    while [ $# -ge 2 ]; do
        adb shell "setprop debug.vqa.$1 $2" >/dev/null 2>&1
        shift 2
    done
}

measure() {
    local label="$1"
    adb shell "am force-stop $PKG" >/dev/null 2>&1
    adb logcat -c
    MSYS_NO_PATHCONV=1 adb shell "am start -n $ACT" >/dev/null 2>&1
    sleep "$WAIT"
    echo "===== $label ($(date '+%H:%M:%S')) ====="
    adb logcat -d -s LlamaJNI:I llama:I VQA:I 2>&1 \
        | grep -E "cparams|affinity|chunk . eval|image slice encoded|image decoded|prompt eval|describe done|VQA " \
        | sed 's/^.*LlamaJNI: //; s/^.*llama   : //; s/^.*VQA     : //' | tail -9
    adb shell "am force-stop $PKG" >/dev/null 2>&1
}

{
    echo
    echo "===== 06 vivo X80 运行时调参 | 模式: $MODE | $(date) ====="
    case "$MODE" in
        base)
            set_props
            measure "base"
            ;;
        props)
            set_props; measure "base"
            set_props threads 5; measure "threads=5"
            set_props threads 6; measure "threads=6"
            set_props threads 8; measure "threads=8"
            set_props threads 4 threads_batch 8; measure "threads_batch=8"
            set_props ubatch 64; measure "ubatch=64"
            set_props ubatch 128; measure "ubatch=128"
            set_props ubatch 512; measure "ubatch=512"
            set_props flash 1; measure "flash=on"
            set_props flash 0; measure "flash=off"
            set_props affinity 4-7; measure "affinity=4-7"
            set_props; adb logcat -c
            ;;
        all) set_props; measure "base" ;;
        *) echo "未知模式: $MODE（用 base|props|all）"; exit 1 ;;
    esac
    echo "--- 结束 ---"
} 2>&1 | tee -a "$OUT"
