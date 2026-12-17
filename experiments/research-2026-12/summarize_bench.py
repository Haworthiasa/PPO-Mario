"""Tốc độ ổn định của mỗi lượt đo trong runs/research/bench/train-*: bỏ 4 dòng đầu (khởi động forkserver, CUDA).
Cột sps của progress.csv là trung bình từ đầu lượt, nên thời điểm của dòng k là t_k = bước_k / sps_k."""
import csv
import json
import sys
from pathlib import Path

out = {}
for d in sorted(Path(sys.argv[1]).glob("train-*")):
    rows = list(csv.DictReader(open(d / "progress.csv")))
    if len(rows) < 8:
        continue
    t = [int(r["global_step"]) / float(r["sps"]) for r in rows]
    s = [int(r["global_step"]) for r in rows]
    j = 4
    out[d.name[6:]] = {"steady_sps": round((s[-1] - s[j]) / (t[-1] - t[j]), 1),
                       "overall_sps": float(rows[-1]["sps"]), "steps": s[-1]}
print(json.dumps(out, indent=1))
