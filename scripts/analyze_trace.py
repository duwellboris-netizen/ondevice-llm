#!/usr/bin/env python3
"""FrameTrace v1 分析：P50/P95/P99 统计 + 慢帧资源归因。

数据来源：App 外部目录 files/trace.jsonl（每帧一行 JSON）。
用法：
    python scripts/analyze_trace.py [trace.jsonl] [--out report.txt]
    不给文件时自动用 `adb exec-out cat /sdcard/Android/data/com.ondevice.vqa/files/trace.jsonl` 读取。

慢帧判定：native.decode_ms / generated > SLOW_RATIO * P50（默认 1.5 倍）。
归因规则（阈值见 RULES，可按设备调整）：
    thermal>=2 / batt_temp>=38 / low_mem / avail_mb<1500 / load1>=8
    majflt_delta>=50 / cpu_busy>=70% / big_mhz_p50<2600（cpu4-7 频点中位数，满频 2850/3050）
"""
import json
import statistics
import subprocess
import sys

TRACE_ADB = "/sdcard/Android/data/com.ondevice.vqa/files/trace.jsonl"
SLOW_RATIO = 1.5
RULES = {
    "thermal>=2": lambda f: int(f.get("thermal", 0)) >= 2,
    "batt_temp>=38C": lambda f: float(f.get("batt_temp_c", 0)) >= 38.0,
    "low_mem": lambda f: bool(f.get("low_mem", False)),
    "avail<1500MB": lambda f: int(f.get("avail_mb", 99999)) < 1500,
    "load1>=8": lambda f: float(f.get("load1", 0)) >= 8.0,
    "majflt_delta>=50": lambda f: int(f.get("majflt_delta", 0)) >= 50,
    "cpu_busy>=70%": lambda f: float(f.get("cpu_busy", 0)) >= 70.0,
    "big_mhz_p50<2600": lambda f: 0 < float(f.get("big_mhz_p50", 9999)) < 2600,
}


def pct(xs, p):
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


def load_trace(path):
    if path:
        text = open(path, encoding="utf-8").read()
    else:
        out = subprocess.run(["adb", "exec-out", "cat", TRACE_ADB],
                             capture_output=True, text=True, encoding="utf-8")
        if out.returncode != 0 or not out.stdout.strip():
            sys.exit("读取失败：请确认 adb 已连接，或手动传 trace.jsonl 路径")
        text = out.stdout
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def derive(frame, prev):
    """从原始 trace 推导归因用的衍生字段（写回 frame）。"""
    rs, re_ = frame.get("res_s") or {}, frame.get("res_e") or {}
    for k in ("thermal", "batt_temp_c", "low_mem", "avail_mb", "load1", "plugged"):
        frame[k] = re_.get(k, rs.get(k))
    frame["majflt_delta"] = int(re_.get("majflt", 0)) - int(rs.get("majflt", 0))
    d_total = int(re_.get("cpu_total", 0)) - int(rs.get("cpu_total", 0))
    d_idle = int(re_.get("cpu_idle", 0)) - int(rs.get("cpu_idle", 0))
    frame["cpu_busy"] = 100.0 * (1 - d_idle / d_total) if d_total > 0 else 0.0
    freqs = [f for f in (re_.get("big_mhz") or []) if f]
    frame["big_mhz_p50"] = statistics.median(freqs) if freqs else 9999
    n = frame.get("native") or {}
    gen = int(n.get("generated", 0))
    frame["decode_ms_per_tok"] = (float(n.get("decode_ms", 0)) / gen) if gen > 0 else float("nan")


def main():
    args = sys.argv[1:]
    out_path = None
    if "--out" in args:
        i = args.index("--out")
        out_path = args[i + 1]
        args = args[:i] + args[i + 2:]
    path = args[0] if args else None

    frames = load_trace(path)
    if not frames:
        sys.exit("没有可分析的帧")

    lines = []
    def p(s=""):
        lines.append(s)
        print(s)

    ok = [f for f in frames if f.get("ok") == 1]
    errs = [f for f in frames if f.get("ok") != 1]
    p(f"帧数: {len(frames)}  ok: {len(ok)}  err: {len(errs)}  成功率: {100.0 * len(ok) / len(frames):.1f}%")

    for f in ok:
        derive(f, None)
    # decode 先验（用所有 ok 帧的 P50 定慢帧阈值）
    dpt = [f["decode_ms_per_tok"] for f in ok if f["decode_ms_per_tok"] == f["decode_ms_per_tok"]]
    if not dpt:
        sys.exit("没有含 native trace 的成功帧（可能走的是 HTTP 引擎）")
    p50 = pct(dpt, 50)
    slow_th = SLOW_RATIO * p50

    def row(name, vals):
        if not vals:
            return
        p(f"  {name:22s} p50={pct(vals,50):8.1f}  p95={pct(vals,95):8.1f}  p99={pct(vals,99):8.1f}  max={max(vals):8.1f}")

    p("\n== 分阶段耗时（ms，除注明外）==")
    row("ttft_ms", [f.get("ttft_ms", 0) for f in ok])
    row("total_ms", [f.get("total_ms", 0) for f in ok])
    row("capture_ms", [f.get("capture_ms", 0) for f in ok])
    row("preprocess_ms", [f.get("preprocess_ms", 0) for f in ok])
    row("native.tokenize_ms", [f["native"].get("tokenize_ms", 0) for f in ok if f.get("native")])
    row("native.chunk0_ms", [f["native"].get("chunk0_ms", 0) for f in ok if f.get("native")])
    row("native.chunk1_ms(图像)", [f["native"].get("chunk1_ms", 0) for f in ok if f.get("native")])
    row("native.chunk2_ms(文本)", [f["native"].get("chunk2_ms", 0) for f in ok if f.get("native")])
    row("native.prompt_ms", [f["native"].get("prompt_ms", 0) for f in ok if f.get("native")])
    row("native.decode_ms", [f["native"].get("decode_ms", 0) for f in ok if f.get("native")])
    row("decode_ms/tok", dpt)
    row("chars", [f.get("chars", 0) for f in ok])

    p(f"\n== 慢帧判定：decode_ms/tok > {SLOW_RATIO:.1f} × P50({p50:.1f}) = {slow_th:.1f} ms/tok ==")
    slow = [f for f in ok if f["decode_ms_per_tok"] == f["decode_ms_per_tok"] and f["decode_ms_per_tok"] > slow_th]
    fast = [f for f in ok if f["decode_ms_per_tok"] == f["decode_ms_per_tok"] and f["decode_ms_per_tok"] <= slow_th]
    p(f"慢帧 {len(slow)}/{len(ok)} ({100.0 * len(slow) / len(ok):.0f}%)，快帧中位 {pct([f['decode_ms_per_tok'] for f in fast], 50):.1f} ms/tok")

    def avg(fs, key):
        vals = [float(f.get(key, 0) or 0) for f in fs]
        return statistics.mean(vals) if vals else float("nan")

    if slow:
        p("\n== 快帧 vs 慢帧资源均值 ==")
        p(f"  {'指标':18s} {'快帧':>10s} {'慢帧':>10s}")
        for k in ("decode_ms_per_tok", "thermal", "batt_temp_c", "avail_mb", "low_mem",
                  "load1", "majflt_delta", "cpu_busy", "big_mhz_p50"):
            p(f"  {k:18s} {avg(fast,k):10.2f} {avg(slow,k):10.2f}")

        p("\n== 慢帧明细与自动归因 ==")
        for f in slow:
            hits = [name for name, fn in RULES.items() if fn(f)]
            why = ", ".join(hits) if hits else "无明显资源异常（待查）"
            p(f"  seq={f.get('seq')} decode={f['decode_ms_per_tok']:.1f}ms/tok ttft={f.get('ttft_ms')}ms "
              f"thermal={f.get('thermal')} temp={f.get('batt_temp_c')} avail={f.get('avail_mb')}MB "
              f"load1={f.get('load1')} majflt+{f.get('majflt_delta')} busy={f.get('cpu_busy'):.0f}% "
              f"big={f.get('big_mhz_p50'):.0f}MHz => {why}")
        # 归因汇总
        cnt = {}
        for f in slow:
            for name, fn in RULES.items():
                if fn(f):
                    cnt[name] = cnt.get(name, 0) + 1
        p("\n慢帧归因命中统计: " + (", ".join(f"{k}×{v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])) or "无"))
    if errs:
        p(f"\n== 错误帧（{len(errs)}）==")
        for f in errs[:10]:
            p(f"  seq={f.get('seq')} total={f.get('total_ms')}ms")
    p("\n提示：慢帧集中在同一时段且伴随上述资源异常时，先治理环境（清后台/降温/内存）再复测。")

    if out_path:
        with open(out_path, "w", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + "\n")
        print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
