#!/usr/bin/env python3
# 3-round-average league table from round logs. Usage: avg_table.py <N>
# Reads FFA lines from r{N-2}.log, r{N-1}.log, r{N}.log in models/.
import argparse
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int)
ap.add_argument("--dir", default=None)
a = ap.parse_args()
d = a.dir or os.environ.get("BIG2_MODELS_DIR") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "big2-models"))
n = a.n
tot = {}
cnt = {}
for k in (n - 2, n - 1, n):
    p = os.path.join(d, f"r{k}.log")
    if not os.path.exists(p):
        print(f"(missing r{k}.log, skipping)")
        continue
    txt = open(p).read()
    ms = re.findall(r"FFA over \d+: A=(\d+).*?B=(\d+).*?C=(\d+).*?D=(\d+)", txt)
    if not ms:
        print(f"(no FFA line in r{k}.log, skipping)")
        continue
    a, b, c, dd = (int(x) for x in ms[-1])
    for m, v in zip("ABCD", (a, b, c, dd)):
        tot[m] = tot.get(m, 0) + v
        cnt[m] = cnt.get(m, 0) + 1
print(f"== 3-round average table (rounds {n - 2}-{n}) ==")
for m in sorted(tot, key=lambda m: -tot[m] / cnt[m]):
    print(f"  {m}: {tot[m] / cnt[m]:.1f}")
