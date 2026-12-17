"""Hình quét NOOP: mỗi màn một hàng ô, mỗi mạng một dải; ô = số lượt HỎNG trong 10 lượt lấy mẫu ở giá trị NOOP đó
(0 = trắng xám, càng nhiều lượt hỏng càng xanh đậm); dấu × trên ô = lượt argmax (chẩn đoán) cũng hỏng.
    python research/plot_noop.py runs/research/noop <ra.png>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

root, out = Path(sys.argv[1]), sys.argv[2]
ramp = ["#f2f2f2", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#2370cd",
        "#1757ac", "#0e3d7e"]
cmap, norm = ListedColormap(ramp), BoundaryNorm([i - 0.5 for i in range(12)], 11)
nets = [("old", "Nature 8 màn (bản nộp 8/8)"), ("impala", "IMPALA 8 màn 10M")]
levels = ["1-4", "5-2", "3-1"]
fig, axes = plt.subplots(len(levels), 1, figsize=(11, 1.55 * len(levels) + 0.8), squeeze=False)
for ax, lv in zip(axes[:, 0], levels):
    grid, greedy_fail, totals = [], [], []
    for key, _ in nets:
        f = root / f"{key}-{lv}" / "sweep.json"
        rows = json.loads(f.read_text()) if f.exists() else []
        fails = [sum(1 for r in rows if not r["greedy"] and r["noop_steps"] == n and r["cause"] != "flag")
                 for n in range(31)]
        gf = [any(r["greedy"] and r["noop_steps"] == n and r["cause"] != "flag" for r in rows) for n in range(31)]
        ns = sum(1 for r in rows if not r["greedy"])
        grid.append(fails); greedy_fail.append(gf); totals.append((ns - sum(fails), ns))
    ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
    for i, gf in enumerate(greedy_fail):
        for n, bad in enumerate(gf):
            if bad:
                ax.text(n, i, "×", ha="center", va="center", fontsize=9,
                        color="#ffffff" if grid[i][n] >= 6 else "#191919")
    ax.set_yticks(range(len(nets)))
    ax.set_yticklabels([f"{lab}  ({k}/{n} cờ)" for (_, lab), (k, n) in zip(nets, totals)], fontsize=9)
    ax.set_xticks(range(0, 31, 2)); ax.tick_params(colors="#666666", labelsize=8)
    ax.set_title(f"Màn {lv}", loc="left", fontsize=10, color="#191919")
    for s in ax.spines.values():
        s.set_visible(False)
for ax in axes[:-1, 0]:
    ax.tick_params(labelbottom=False)
fig.subplots_adjust(hspace=0.35)
axes[-1, 0].set_xlabel("số bước NOOP đầu lượt (0–30, như evaluate.py)", color="#666666")
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[:, 0], ticks=[0, 2, 4, 6, 8, 10],
                  fraction=0.025, pad=0.01)
cb.set_label("lượt hỏng / 10", color="#666666")
fig.suptitle("Quét NOOP: lượt hỏng theo pha xuất phát (× = lượt argmax cũng hỏng, chỉ để chẩn đoán)",
             x=0.01, ha="left", fontsize=10, color="#191919")
fig.savefig(out, dpi=150, bbox_inches="tight")
print("ghi", out)
