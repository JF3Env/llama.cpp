#!/usr/bin/env python3
"""Compare two builds from repeated test-backend-ops perf logs.

Usage: perf-compare.py OLD.log[,OLD.log...] NEW.log[,NEW.log...] [param...]
The params name the columns, such as hsk nb type_K type_V. A case is only reported as faster or slower when the
ranges of the two builds do not overlap.
"""
import re
import statistics
import sys


def read(paths):
    cases = {}
    for path in paths.split(","):
        for line in open(path, errors="replace"):
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            m = re.search(r"^\s*(\w+)\((.*)\):\s+\d+ runs -\s*([\d.]+) us/run", line)
            if m:
                cases.setdefault((m[1], m[2]), []).append(float(m[3]))
    return cases


old, new = read(sys.argv[1]), read(sys.argv[2])
params = sys.argv[3:]

print(" ".join(f"{p:>7}" for p in params), "|      old us  spread |      new us  spread | speed")
ratios = []
for case in old:
    if case not in new:
        continue
    o, n = old[case], new[case]
    names = [re.search(rf"(?:^|,){p}=([^,]+)", case[1]) for p in params]
    mo, mn = statistics.mean(o), statistics.mean(n)
    ratios.append(mo / mn)
    verdict = "faster" if max(n) < min(o) else "slower" if min(n) > max(o) else "-"
    spread = [100 * (max(x) - min(x)) / statistics.mean(x) for x in (o, n)]
    print(" ".join(f"{m[1] if m else '?':>7}" for m in names),
          f"| {mo:11.1f}  {spread[0]:5.1f}% | {mn:11.1f}  {spread[1]:5.1f}% | {100 * (mo / mn - 1):+6.1f}% {verdict}")
print(f"{len(ratios)} cases, geometric mean {100 * (statistics.geometric_mean(ratios) - 1):+.1f}%")
