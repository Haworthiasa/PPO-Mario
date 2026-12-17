"""Hình cho một nhóm của đợt so sánh: (trái) tỉ lệ chạm cờ lúc học theo bước, trung bình trượt 5 dòng, mỗi lượt một
đường mảnh, trung bình nhánh một đường đậm; (phải) Y từng seed (chấm) và trung bình nhánh (gạch).
    python research/plot_abl.py runs/research/abl-1-1 <ra.png> control,stack1,stack2,size64,size96,ep4 [nửa dải 95%] [ghi chú dải]"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out, order = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
curves, ys = defaultdict(list), defaultdict(list)
for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "progress.csv").exists()):
    arm, seed = d.name.rsplit("-s", 1)
    rows = list(csv.DictReader(open(d / "progress.csv")))
    s = np.array([int(r["global_step"]) for r in rows]); f = np.array([float(r["flag_rate"]) for r in rows])
    if len(f) >= 5:
        f = np.convolve(f, np.ones(5) / 5, mode="valid"); s = s[4:]
    curves[arm].append((s, f))
    y = 0
    for sd in (7, 11):
        e = d / "eval" / f"100-seed{sd}_000614400.json"
        if not e.exists():
            y = None; break
        j = json.loads(e.read_text()); y += round(j["flag_rate"] * j["episodes"])
    if y is not None:
        ys[arm].append((int(seed), y))
arms = [a for a in order if a in curves]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
for i, arm in enumerate(arms):
    c = COLORS[order.index(arm) % len(COLORS)]
    for s, f in curves[arm]:
        a.plot(s / 1e3, f, color=c, lw=0.8, alpha=0.35)
    n = min(len(s) for s, _ in curves[arm])
    mean = np.mean([f[:n] for _, f in curves[arm]], axis=0)
    a.plot(curves[arm][0][0][:n] / 1e3, mean, color=c, lw=2, label=f"{arm} ({len(curves[arm])} seed)")
a.axhline(0.8, color="#c2c2c2", lw=0.8, ls="--")
a.set_xlabel("bước (nghìn)", color=INK2); a.set_ylabel("tỉ lệ chạm cờ lúc học (trượt 5)", color=INK2)
a.set_ylim(0, 1.02); a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
a.spines[["top", "right"]].set_visible(False); a.legend(frameon=False, fontsize=9, loc="upper left")
a.set_title(f"Màn {root.name.replace('abl-', '')}: tỉ lệ chạm cờ lúc học", loc="left", color=INK, fontsize=10)
band = float(sys.argv[4]) if len(sys.argv) > 4 else None  # nửa dải 95% của hiệu so với đối chứng (luật đã chốt)
if band and ys.get("control"):
    cm = np.mean([y for _, y in ys["control"]])
    b.axhspan(cm - band, cm + band, color="#f0f0f0", zorder=0)
    note = sys.argv[5] if len(sys.argv) > 5 else "gạch của nhánh ra ngoài dải = khác thật"
    b.text(0.02, 0.02, f"dải xám: đối chứng ± {band:g}.\n{note}".replace(".\n", "\n").replace(".", ","),
           transform=b.transAxes, ha="left", va="bottom", fontsize=8, color=INK2)
for i, arm in enumerate(arms):
    c = COLORS[order.index(arm) % len(COLORS)]
    pts = ys.get(arm, [])
    if not pts:
        continue
    vals = [y for _, y in pts]
    sc = np.mean([sd for sd, _ in pts])
    xs = [i + 0.06 * (sd - sc) for sd, _ in pts]  # lệch ngang theo seed, quanh tâm, để chấm trùng giá trị vẫn thấy đủ
    b.scatter(xs, vals, s=48, color=c, edgecolor="#ffffff", linewidth=2, zorder=3)
    b.hlines(np.mean(vals), i - 0.28, i + 0.28, color=INK, lw=2, zorder=4)
    b.text(i + 0.32, np.mean(vals), f"{np.mean(vals):.0f}", va="center", fontsize=9, color=INK)
b.set_xticks(range(len(arms))); b.set_xticklabels(arms, rotation=30, ha="right")
b.set_ylabel("Y (cờ / 200)", color=INK2); b.grid(axis="y", color=GRID, lw=0.8); b.set_axisbelow(True)
b.spines[["top", "right"]].set_visible(False)
b.set_title("Y cuối (chấm = từng seed, gạch = trung bình)", loc="left", color=INK, fontsize=10)
fig.tight_layout(); fig.savefig(out, dpi=150)
print("ghi", out)
