"""Hình tốc độ: (trái) trình giả lập riêng theo số môi trường; (phải) cả vòng học theo biến thể.
    python research/plot_bench.py runs/research/bench <ra.png>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), sys.argv[2]
env = json.loads((root / "env.json").read_text())
train = json.loads((root / "train.json").read_text())
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
rows = [r for r in env if r["size"] == 84]
a.plot([r["num_envs"] for r in rows], [r["agent_steps_per_s"] for r in rows], color=BLUE, lw=2, marker="o", ms=6)
for r in rows:
    if r["num_envs"] in (1, 8, 16, 32):
        a.annotate(f'{r["agent_steps_per_s"]:.0f}', (r["num_envs"], r["agent_steps_per_s"]),
                   textcoords="offset points", xytext=(0, 8), ha="center", color=INK, fontsize=9)
a.set_xlabel("số môi trường song song")
a.set_ylabel("bước tác tử mỗi giây")
a.set_title("Trình giả lập riêng (1-1, hành động ngẫu nhiên)", color=INK, fontsize=10, loc="left")
a.grid(axis="y", color=GRID, lw=0.8); a.set_ylim(0, None); a.spines[["top", "right"]].set_visible(False)

order = ["nature-16x256", "nature-8x512", "nature-32x128", "nature-size64", "nature-size96", "nature-epochs4",
         "impala-16x256"]
names = [k for k in order if k in train]
vals = [train[k]["steady_sps"] for k in names]
y = range(len(names))
b.barh(list(y), vals, color=[ORANGE if k.startswith("impala") else BLUE for k in names], height=0.6)
for i, v in zip(y, vals):
    b.text(v + 8, i, f"{v:.0f}", va="center", color=INK, fontsize=9)
b.set_yticks(list(y)); b.set_yticklabels(names); b.invert_yaxis()
b.set_xlabel("bước mỗi giây (ổn định, cả thu dữ liệu và cập nhật)")
b.set_title("Cả vòng học, 1-1, mỗi biến thể 102.400 bước, chạy một mình", color=INK, fontsize=10, loc="left")
b.grid(axis="x", color=GRID, lw=0.8); b.spines[["top", "right"]].set_visible(False)
b.set_axisbelow(True); b.set_xlim(0, max(vals) * 1.12)
fig.tight_layout()
fig.savefig(out, dpi=150)
print("ghi", out)
