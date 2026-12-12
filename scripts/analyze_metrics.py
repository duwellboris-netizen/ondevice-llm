#!/usr/bin/env python3
"""统计 App 端 metrics.txt（首字 TTFT / 总耗时 / 失败率）。

用法: python scripts/analyze_metrics.py metrics.txt
行格式: <epoch_ms> ok ttft=16615 total=19128 chars=35
        <epoch_ms> err total=xxxx msg=...
"""
import re
import sys


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main(path):
    ok_ttft, ok_total, ok_chars, errs = [], [], [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        if "ok ttft=" in line or re.search(r"\bok\b", line):
            m = re.search(r"ttft=(\d+) total=(\d+) chars=(\d+)", line)
            if m:
                ok_ttft.append(int(m.group(1)))
                ok_total.append(int(m.group(2)))
                ok_chars.append(int(m.group(3)))
                continue
        errs.append(line)

    n = len(ok_ttft) + len(errs)
    print(f"runs={n} ok={len(ok_ttft)} err={len(errs)}")
    if ok_ttft:
        for name, xs in (("ttft_ms", ok_ttft), ("total_ms", ok_total), ("chars", ok_chars)):
            print(f"{name}: min={min(xs)} p50={pct(xs,50):.0f} p95={pct(xs,95):.0f} max={max(xs)}")
    for e in errs:
        print("ERR:", e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "metrics.txt")
