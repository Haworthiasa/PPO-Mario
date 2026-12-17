"""Biểu đồ so sánh ba mạng 2-3 tốt nhất (gộp 380 lượt chấm), chỉ đọc tệp trong runs/, không huấn luyện, không chấm.

    python experiments/top3_2_3_figure.py        # ghi docs/reports/figures/2-3-top3.png

Ba mạng, mọi mạng 2.457.600 bước, tập hành động right_only:
  - IMPALA Target-H seed 1: runs/2-3/tuning/impala-ro-g92-targeth-2.46m-seed1 (một chặng, IMPALA-CNN, γ 0,92)
  - bản nộp: runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1 rồi ro-cont-gamma95sharp-2.46m-seed1 (hai chặng)
  - P1 seed 1: runs/2-3/tuning/ro-one-stage-p1-2.46m-seed1 (một chặng, lịch β nhiều đoạn)
Lợi tức được chia cho hệ số thưởng của từng lượt (env.weights[0]) để ba mạng cùng một thang.
"""
import csv
import glob
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "runs" / "2-3" / "tuning"
ES = ROOT / "runs" / "eval-seeds"
OUT = ROOT / "docs" / "reports" / "figures" / "2-3-top3.png"

# Bảng màu phân loại của nhóm (mario_ppo/plot.py), ba ô đầu theo thứ tự cố định; đã chạy bộ kiểm tra bảng màu.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SWITCH = 1_843_200

NETS = [
    dict(name="IMPALA Target-H seed 1", short="IMPALA Target-H", color=SERIES[0],
         runs=[T / "impala-ro-g92-targeth-2.46m-seed1"], seeds=ES / "2-3-impala-ro-g92-targeth-s1"),
    dict(name="Bản nộp (right_only 2 chặng, seed 1)", short="Bản nộp", color=SERIES[1],
         runs=[T / "ro-batch2048-restart-1.84m-seed1", T / "ro-cont-gamma95sharp-2.46m-seed1"],
         seeds=ES / "2-3-ro-g95sharp-2.46m-seed1"),
    dict(name="P1 một chặng seed 1", short="P1", color=SERIES[2],
         runs=[T / "ro-one-stage-p1-2.46m-seed1"], seeds=ES / "2-3-ro-one-stage-p1-2.46m-seed1"),
]


def load_progress(run_dirs):
    cols = {}
    for d in run_dirs:
        weight = yaml.safe_load(open(d / "config.yaml"))["env"]["weights"][0]
        last = max(cols["global_step"]) if cols else -1
        for row in csv.DictReader(open(d / "progress.csv")):
            step = int(row["global_step"])
            if step <= last:
                continue
            for k in ("global_step", "flag_rate", "x_pos", "ep_return", "entropy", "ent_coef", "approx_kl", "lr"):
                v = float(row[k]) if row[k] not in ("", "nan") else math.nan
                if k == "ep_return":
                    v /= weight
                cols.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in cols.items()}


def load_evals(run_dirs):
    out = {}
    for d in run_dirs:
        for p in glob.glob(str(d / "eval" / "100-seed7_*.json")):
            step = re.search(r"_(\d{9})\.json$", p).group(1)
            q = d / "eval" / f"100-seed11_{step}.json"
            if q.exists():
                a, b = json.load(open(p)), json.load(open(q))
                out[int(step)] = round(a["flag_rate"] * 100) + round(b["flag_rate"] * 100)
    return dict(sorted(out.items()))


def load_seeds(d):
    vals = {}
    for p in glob.glob(str(d / "*.json")):
        js = json.load(open(p))
        if js.get("episodes") == 20:
            vals[int(re.search(r"seed(\d+)", Path(p).name).group(1))] = round(js["flag_rate"] * 20)
    return vals


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def smooth(y, w=15):
    if len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.concatenate([np.full(w // 2, y[0]), y, np.full(w - 1 - w // 2, y[-1])])
    return np.convolve(pad, k, mode="valid")


for net in NETS:
    net["p"] = load_progress(net["runs"])
    net["ev"] = load_evals(net["runs"])
    net["s10"] = load_seeds(net["seeds"])
    final = net["ev"][2_457_600]
    net["Y"] = final
    net["pooled"] = final + sum(net["s10"].values()) - net["s10"][7]

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "axes.edgecolor": AXIS})
fig, axes = plt.subplots(2, 4, figsize=(17, 8.6), dpi=140, facecolor=SURFACE)
fig.subplots_adjust(left=0.045, right=0.985, top=0.785, bottom=0.08, wspace=0.28, hspace=0.62)


def style(ax, title, note, ylabel=None, steps=True):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.03, note, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    if steps:
        ax.axvline(SWITCH, color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M"))
        ax.set_xlabel("bước tác tử", fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)


# 1. Tỉ lệ chạm cờ lúc học + số chấm 200 lượt.
ax = axes[0, 0]
for i, net in enumerate(NETS):
    p = net["p"]
    ax.plot(p["global_step"], p["flag_rate"], color=net["color"], linewidth=1.6)
    for step, k in net["ev"].items():
        lo, hi = wilson(k, 200)
        ax.errorbar(step + (i - 1) * 25_000, k / 200, yerr=[[k / 200 - lo], [hi - k / 200]], fmt="o", markersize=7,
                    color=net["color"], markeredgecolor=SURFACE, markeredgewidth=1.5, elinewidth=1.2, capsize=0)
ax.axhline(0.8, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
ax.text(30_000, 0.81, "ngưỡng 0,8", fontsize=8, color=MUTED, va="bottom")
ax.set_ylim(0, 1.02)
style(ax, "Tỉ lệ chạm cờ", "đường: 100 lượt gần nhất lúc học · chấm: 200 lượt chấm, khoảng tin cậy 95%")

# 2. x cuối lượt.
ax = axes[0, 1]
for net in NETS:
    ax.plot(net["p"]["global_step"], smooth(net["p"]["x_pos"]), color=net["color"], linewidth=1.6)
ax.axhline(3593, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
ax.text(30_000, 3540, "cờ, x = 3593", fontsize=8, color=MUTED, va="top")
style(ax, "Vị trí x cuối lượt", "trung bình trượt 15 điểm ghi")

# 3. Lợi tức, cùng thang thưởng.
ax = axes[0, 2]
for net in NETS:
    ax.plot(net["p"]["global_step"], smooth(net["p"]["ep_return"]), color=net["color"], linewidth=1.6)
style(ax, "Lợi tức của lượt", "chia cho hệ số thưởng của lượt (0,8 · 1 rồi 0,5 · 1) để cùng một thang")

# 4. Entropy.
ax = axes[0, 3]
for net in NETS:
    ax.plot(net["p"]["global_step"], smooth(net["p"]["entropy"]), color=net["color"], linewidth=1.6)
ax.axhline(0.185, xmin=SWITCH / 2_457_600, color=SERIES[0], linewidth=1, linestyle=(0, (4, 3)))
ax.text(2_457_600, 0.13, "mục tiêu Target-H 0,185 (IMPALA)", fontsize=8, color=INK2, ha="right", va="top")
ax.set_ylim(0, 1.7)
style(ax, "Entropy của chính sách", "nat; tối đa ln 5 = 1,61 với 5 hành động right_only")

# 5. Hệ số entropy β.
ax = axes[1, 0]
for net in NETS:
    ax.plot(net["p"]["global_step"], net["p"]["ent_coef"], color=net["color"], linewidth=1.2)
ax.axhline(0, color=AXIS, linewidth=1)
style(ax, "Hệ số entropy β", "β < 0 làm chính sách sắc hơn")

# 6. approx KL.
ax = axes[1, 1]
for net in NETS:
    ax.plot(net["p"]["global_step"], smooth(net["p"]["approx_kl"]), color=net["color"], linewidth=1.6)
ax.axhline(0.02, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
style(ax, "approx KL mỗi lần cập nhật", "trung bình trượt 15 điểm ghi · vạch đứt: mục tiêu KL 0,02")

# 7. Tốc độ học.
ax = axes[1, 2]
for net in NETS:
    ax.plot(net["p"]["global_step"], net["p"]["lr"] * 1e4, color=net["color"], linewidth=1.6)
style(ax, "Tốc độ học", "× 1e-4; luật KL, trần giảm tuyến tính về 0 theo total_steps")

# 8. Lệnh chấm của đề với 10 seed chấm.
ax = axes[1, 3]
order = [2026] + list(range(1, 10))
for i, net in enumerate(NETS):
    xs = np.arange(len(order)) + (i - 1) * 0.22
    ys = [net["s10"][s] for s in order]
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=8, color=net["color"],
            markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.axhline(16, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
ax.text(-0.4, 16.1, "ngưỡng 16/20", fontsize=8, color=MUTED, va="bottom")
ax.set_xticks(range(len(order)), [str(s) for s in order])
ax.set_ylim(14.5, 20.6)
ax.set_yticks(range(15, 21))
style(ax, "Lệnh chấm của đề, 10 seed chấm", "chạm cờ trên 20 lượt, mỗi seed chấm một cột", steps=False)
ax.set_xlabel("seed chấm", fontsize=8, color=MUTED)

# Đầu hình: tiêu đề, chú giải và bảng số.
fig.text(0.045, 0.955, "Ba mạng 2-3 tốt nhất: ngang nhau khi gộp 380 lượt chấm", fontsize=15, fontweight="bold",
         color=INK, va="center")
fig.text(0.045, 0.922, "Mọi mạng 2.457.600 bước, tập hành động right_only.", fontsize=10, color=INK2, va="center")
fig.text(0.045, 0.899, "Vạch chấm dọc: 1.843.200 bước (bản nộp sang chặng 2; hai mạng kia vào pha cuối của lịch β).",
         fontsize=10, color=INK2, va="center")
handles = [matplotlib.lines.Line2D([], [], color=n["color"], linewidth=2.5, marker="o", markersize=7,
                                   markeredgecolor=SURFACE) for n in NETS]
fig.legend(handles, [n["name"] for n in NETS], loc="upper left", bbox_to_anchor=(0.04, 0.885), ncol=3,
           frameon=False, fontsize=10, labelcolor=INK2, handlelength=2.2, columnspacing=2.5)
header = ["", "200 lượt (seed 7+11)", "Đề (seed 2026)", "10 seed (thấp nhất)", "Gộp 380"]
rows = [[n["short"], f"{n['Y']}/200", f"{n['s10'][2026]}/20", f"{sum(n['s10'].values())}/200 ({min(n['s10'].values())})",
         f"{n['pooled']}/380 = {n['pooled'] / 380:.3f}"] for n in NETS]
colx = [0.635, 0.715, 0.79, 0.855, 0.93]
for j, h in enumerate(header):
    fig.text(colx[j], 0.962, h, fontsize=8.5, color=MUTED, va="center", ha="left" if j == 0 else "center")
for i, r in enumerate(rows):
    y = 0.938 - i * 0.022
    fig.text(colx[0] - 0.012, y, "●", fontsize=9, color=NETS[i]["color"], va="center", ha="center")
    for j, v in enumerate(r):
        fig.text(colx[j], y, v, fontsize=9, color=INK, va="center", ha="left" if j == 0 else "center",
                 fontweight="bold" if j == 4 else "normal")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor=SURFACE)
print("wrote", OUT)
for n in NETS:
    print(n["short"].encode("ascii", "replace").decode(), "Y", n["Y"], "10seed", sum(n["s10"].values()), "pooled", n["pooled"], "evals", n["ev"])
