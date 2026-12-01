"""Tỉ lệ chết theo vùng 256 px lúc học của lượt 9 màn, so giữa các đoạn bước tổng (docs/more-levels.md, Mục 8.6).

    python experiments/more_levels_analysis/zone_hazards.py 3-1 5-1 5-2 7-1

d_z = số lượt kết thúc (không chạm cờ) trong vùng z / số lượt tới vùng z; tích (1 − d_z) xấp xỉ tỉ lệ chạm cờ.
In các vùng có d_z ≥ 0,10 ở đoạn cuối, kèm d_z ở các đoạn trước.
"""
import csv
import sys
from collections import defaultdict

import numpy as np

RUN = "runs/more-levels/nine-from-scratch"
W = 256
SEGS = [(6.5e6, 7.25e6), (7.25e6, 8.01e6), (8.01e6, 9.01e6), (9.01e6, 1.0e7)]
FLAG_X = {r["level"]: int(r["x"]) for r in csv.DictReader(open("runs/level-lengths/level-lengths.csv"))}
eps = defaultdict(list)
for e in csv.DictReader(open(f"{RUN}/episodes.csv")):
    eps[e["level"]].append((int(e["global_step"]), int(e["x_end"] or 0), int(e["flag"])))


def hazards(rows, nz):
    arr, dead = np.zeros(nz), np.zeros(nz)
    for _, x, f in rows:
        z = min(x // W, nz - 1)
        arr[: z + 1] += 1
        if not f:
            dead[z] += 1
    return np.where(arr > 0, dead / np.maximum(arr, 1), np.nan), arr


for lv in sys.argv[1:]:
    nz = FLAG_X[lv] // W + 1
    res = []
    for a, b in SEGS:
        rows = [r for r in eps[lv] if a < r[0] <= b]
        d, arr = hazards(rows, nz)
        res.append((d, arr, len(rows), np.mean([r[2] for r in rows]) if rows else float("nan")))
    print(f"\n{lv} (cờ ở x {FLAG_X[lv]}): số lượt / chạm cờ theo đoạn: " + "; ".join(
        f"{a / 1e6:.2f}–{b / 1e6:.2f}M: {n} / {fl:.2f}" for (a, b), (_, _, n, fl) in zip(SEGS, res)))
    print("| vùng x | " + " | ".join(f"d_z {a / 1e6:.2f}–{b / 1e6:.2f}M" for a, b in SEGS) + " | lượt tới vùng, đoạn cuối |")
    print("|---|" + "---|" * (len(SEGS) + 1))
    d_last = res[-1][0]
    for z in np.argsort(-np.nan_to_num(d_last))[:6]:
        if not d_last[z] >= 0.10:
            continue
        print(f"| {z * W}–{z * W + W - 1} | " + " | ".join(f"{r[0][z]:.2f}" for r in res) + f" | {int(res[-1][1][z])} |")
