"""Đường chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) của lượt 9 màn ở các mốc, và phần bước trong chặng 3."""
import csv

import numpy as np

run = "runs/more-levels/nine-from-scratch"
prog = list(csv.DictReader(open(f"{run}/progress.csv")))
al = list(csv.DictReader(open(f"{run}/allocation.csv")))
L = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "7-1"]
g = np.array([int(r["global_step"]) for r in prog])
marks = [1.5e6, 2.5e6, 3.0e6, 3.5e6, 4.0e6, 4.5e6, 5.0e6, 5.5e6, 6.0e6, 6.5e6]
print("| Màn | " + " | ".join(f"{m / 1e6:.1f}M" for m in marks) + " | phần bước chặng 3 | bước riêng thêm ở chặng 3 |")
print("|---|" + "---|" * (len(marks) + 2))
ga = np.array([int(r["global_step"]) for r in al])
for lv in L:
    f = np.array([float(r[f"flag_rate_{lv}"] or "nan") for r in prog])
    ok = np.isfinite(f)
    fs = np.convolve(np.where(ok, f, 0), np.ones(9), "same") / np.maximum(np.convolve(ok.astype(float), np.ones(9), "same"), 1)
    vals = [fs[min(int(np.searchsorted(g, m)), len(g) - 1)] for m in marks]
    st = np.array([int(r[f"steps_{lv}"]) for r in al])
    s3 = st[ga > 4004352].sum()
    tot3 = sum(np.array([int(r[f"steps_{x}"]) for r in al])[ga > 4004352].sum() for x in L)
    print(f"| {lv} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | {s3 / tot3:.0%} | {s3 / 1e3:.0f}k |")
