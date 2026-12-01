"""Khoảng cách giữa điểm chấm (200 lượt, seed 7 + 11) và chạm cờ lúc học cuối lượt (100 lượt gần nhất, trung bình 5 dòng
cuối) ở lượt 8 màn (runs/8-levels/from-scratch-10m), và ở checkpoint 6.501.888 của lượt 9 màn nếu đã chấm xong."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def train_flag(run, levels):
    rows = list(csv.DictReader(open(Path(run) / "progress.csv")))
    out = {}
    for lv in levels:
        v = [float(r[f"flag_rate_{lv}"]) for r in rows[-5:] if r.get(f"flag_rate_{lv}")]
        out[lv] = float(np.mean(v)) if v else float("nan")
    return out


old_lv = ["1-1", "2-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]
tf = train_flag("runs/8-levels/from-scratch-10m", old_lv)
print("lượt 8 màn, 9.998.336: màn | lúc học | chấm | chênh")
gaps = []
for lv in old_lv:
    f = n = 0
    for s in (7, 11):
        p = Path(f"runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed{s}/deaths-{lv}/deaths.json")
        if p.exists():
            d = json.load(open(p))
            f += sum(e["cause"] == "flag" for e in d)
            n += len(d)
    if n:
        gaps.append(f / n - tf[lv])
        print(f"{lv} | {tf[lv]:.2f} | {f / n:.2f} | {f / n - tf[lv]:+.2f}")
print(f"chênh trung bình {np.mean(gaps):+.3f}, độ lệch {np.std(gaps):.3f}")

nine = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "7-1"]
tf9 = train_flag("runs/more-levels/nine-from-scratch", nine)
print("\nlượt 9 màn, 6.501.888: màn | lúc học | chấm | chênh")
gaps = []
for lv in nine:
    f = n = 0
    for s in (7, 11):
        p = Path(f"runs/more-levels/nine-from-scratch/eval/100-seed{s}_006501888_{lv}.json")
        if p.exists():
            d = json.load(open(p))
            f += round(d["flag_rate"] * len(d["x_pos"]))
            n += len(d["x_pos"])
    if n:
        gaps.append(f / n - tf9[lv])
        print(f"{lv} | {tf9[lv]:.2f} | {f / n:.2f} ({n} lượt) | {f / n - tf9[lv]:+.2f}")
if gaps:
    print(f"chênh trung bình {np.mean(gaps):+.3f}, độ lệch {np.std(gaps):.3f}")
