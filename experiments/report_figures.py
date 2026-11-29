"""Hình cho báo cáo cuối kỳ (docs/report/report.md). Chỉ đọc tệp của các lượt đã chạy, không huấn luyện.

    python experiments/report_figures.py            # ghi mọi hình vào docs/report/figures/
    python experiments/report_figures.py curves     # chỉ một hình: curves, deaths, runs-2-3, multi-level

- curves: đường cong học của ba mạng nộp (lợi tức, x, tỉ lệ chạm cờ lúc học, entropy, approx KL, tỉ lệ cắt).
- deaths: bản đồ từng màn (bay ngang bằng RAM như experiments/level_map.py, chỉ để vẽ) và chỗ chết của mạng nộp cũ
  và mới, 100 lượt seed 7 ở checkpoint nộp.
- runs-2-3: điểm chấm Y và tổng số bước của mọi lượt 2-3 sau đợt tối ưu.
- multi-level: tỉ lệ chạm cờ lúc học theo màn của lượt tám màn, và điểm chấm ở checkpoint cuối.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "docs" / "report" / "figures"
# Bảng màu phân loại mặc định (thứ tự cố định), chữ và lưới trung tính.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY, INK, INK2, MUTED, GRID = "#a3a198", "#2b2a27", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 8.5, "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "legend.frameon": False, "svg.fonttype": "path"})


def read(run):
    return list(csv.DictReader(open(ROOT / run / "progress.csv", encoding="utf-8")))


def col(rows, name):
    return np.array([float(r[name]) if r.get(name) not in (None, "") else np.nan for r in rows])


def smooth(y, n):
    if n <= 1:
        return y
    k = np.ones(n) / n
    pad = np.concatenate([np.full(n - 1, y[0]), y])
    return np.convolve(pad, k, mode="valid")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)


# ---------------------------------------------------------------------------------------------------------------
SUBMITTED = [  # (nhãn, màn, [(lượt, hệ số nhân lợi tức)])
    ("1-1", "1-1", [("runs/1-1/confirm/c1-e0-f1-g0-seed4", 1.0)]),
    ("4-1", "4-1", [("runs/4-1/tuning/fast-819k", 1.0)]),
    ("2-3", "2-3", [("runs/2-3/tuning/batch2048-restart-1.84m-seed1", 1.0),
                    ("runs/2-3/tuning/cont-gamma95-2.46m-seed1", 2.0)]),  # chặng 2 thưởng × 0,5: nhân lại 2
]


def fig_curves():
    panels = [("ep_return", "Lợi tức của lượt (trung bình 100 lượt)", None),
              ("x_pos", "x cuối lượt (trung bình 100 lượt)", None),
              ("flag_rate", "Tỉ lệ chạm cờ lúc học (100 lượt)", None),
              ("entropy", "Entropy của chính sách (nat)", None),
              ("approx_kl", "approx KL mỗi lần cập nhật", 0.02),
              ("clipfrac", "Tỉ lệ cắt", None)]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.9), dpi=150)
    for (key, title, ref), ax in zip(panels, axes.flat):
        for i, (label, level, parts) in enumerate(SUBMITTED):
            xs, ys = [], []
            for run, scale in parts:
                rows = read(run)
                per_level = key in ("ep_return", "x_pos", "flag_rate")
                y = col(rows, f"{key}_{level}" if per_level else key)
                x = col(rows, "global_step") / 1e6
                if key == "ep_return":
                    y = y * scale
                n = max(1, round(40960 / (int(rows[1]["global_step"]) - int(rows[0]["global_step"]))))
                if per_level:  # đầu lượt nối tiếp: cửa sổ 100 lượt gần như rỗng, bỏ
                    keep = col(rows, f"episodes_{level}") >= 30
                    x, y = x[keep], y[keep]
                else:
                    y = smooth(y, n)
                xs.append(x)
                ys.append(y)
            x, y = np.concatenate(xs), np.concatenate(ys)
            ax.plot(x, y, color=C[i], linewidth=1.2, label=label)
        if ref is not None:
            ax.axhline(ref, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
            ax.annotate("mục tiêu KL 0,02", (2.55, ref), xytext=(0, 4), textcoords="offset points",
                        color=MUTED, fontsize=7, ha="right")
        ax.axvline(1.8432, color=GRID, linewidth=0.8, linestyle=(0, (1, 2)))
        ax.set_title(title)
        ax.set_xlim(0, 2.6)
        style(ax)
        if key == "approx_kl":
            ax.set_ylim(0, 0.06)
    for ax in axes[1]:
        ax.set_xlabel("bước tác tử (triệu)")
    axes[0, 0].legend(loc="lower right", fontsize=7.5, handlelength=1.4)
    fig.tight_layout(pad=0.4, h_pad=0.8, w_pad=0.6)
    save(fig, "curves")


# ---------------------------------------------------------------------------------------------------------------
DEATHS = [  # (màn, cờ, [(nhãn, tệp chấm 100 lượt seed 7, màu)])
    ("1-1", 3161, [("cũ (1,20M)", "runs/1-1/run-1/eval/100-seed7_001200128.json", GRAY),
                   ("mới (0,61M)", "runs/1-1/confirm/c1-e0-f1-g0-seed4/eval/100-seed7_000614400.json", C[0])]),
    ("4-1", 3593, [("cũ (1,20M)", "runs/4-1/from-scratch/eval/100-seed7_001200128.json", GRAY),
                   ("mới (0,82M)", "runs/4-1/tuning/fast-819k/eval/100-seed7_000819200.json", C[1])]),
    ("2-3", 3593, [("cũ (2,80M)", "runs/2-3/from-scratch-3m/eval/100-seed7_002801664.json", GRAY),
                   ("mới (2,46M)", "runs/2-3/tuning/cont-gamma95-2.46m-seed1/eval/100-seed7_002457600.json",
                    C[2])]),
]


def fig_deaths():
    from level_map import fly_map

    fig = plt.figure(figsize=(7.1, 4.5), dpi=150)
    n = len(DEATHS)
    h_map, h_dots, gap = 0.165, 0.105, 0.035
    left, width = 0.215, 0.775
    for k, (level, flag_x, nets) in enumerate(DEATHS):
        img, _, _ = fly_map(level)
        top = 0.985 - k * (h_map + h_dots + gap + 0.01)
        ax_m = fig.add_axes([left, top - h_map, width, h_map])
        ax_m.imshow(img[32:232, :flag_x + 64], aspect="auto", extent=(0, flag_x + 64, 0, 1), interpolation="nearest")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for s in ax_m.spines.values():
            s.set_visible(False)
        fig.text(left - 0.012, top - h_map / 2, f"Màn {level}", ha="right", va="center", fontsize=9, color=INK,
                 fontweight="bold")
        ax_d = fig.add_axes([left, top - h_map - h_dots, width, h_dots], sharex=ax_m)
        for row, (label, path, color) in enumerate(nets):
            xs = json.load(open(ROOT / path, encoding="utf-8"))["x_pos"]
            dead = sorted(x for x in xs if x < flag_x)
            stack = {}
            y0 = 1 - row
            for x in dead:
                b = x // 48
                j = stack.get(b, 0)
                stack[b] = j + 1
                ax_d.plot(b * 48 + 24, y0 + 0.17 * j - 0.25, "o", color=color, markersize=3.6,
                          markeredgecolor="white", markeredgewidth=0.4)
            yt = top - h_map - h_dots * (0.33 + 0.45 * row) + 0.002
            fig.text(left - 0.006, yt, "●", ha="right", va="center", fontsize=7, color=color)
            fig.text(left - 0.022, yt, f"{label}: chết {len(dead)}/100", ha="right", va="center", fontsize=6.8,
                     color=INK2)
        ax_d.set_ylim(-0.6, 1.6)
        ax_d.set_yticks([])
        ax_d.set_xlim(0, flag_x + 64)
        for s in ("left", "top", "right"):
            ax_d.spines[s].set_visible(False)
        ax_d.tick_params(length=0, labelsize=7)
        ax_d.set_xticks(range(500, flag_x + 1, 500))
        if k == n - 1:
            ax_d.set_xlabel("x trong màn (điểm ảnh)")
    save(fig, "deaths")


# ---------------------------------------------------------------------------------------------------------------
RUNS_2_3 = [  # (nhãn, tổng bước, seed 7, seed 11, nhóm)
    ("cấu hình 1-1 (tối ưu)", 1228800, 67, 66, "c"), ("B: 2.048 mẫu/cập nhật", 1228800, 75, 66, "c"),
    ("C: B + bắt đầu lại", 1228800, 79, 77, "c"), ("C dài", 1843200, 84, 83, "c"),
    ("C dài, entropy âm", 1843200, 85, 81, "x"), ("γ 0,95 nối từ 1,23M", 1843200, 86, 82, "x"),
    ("γ 0,95 nối ngắn", 2150400, 88, 83, "x"), ("γ 0,9 nối (đối chứng)", 2457600, 85, 84, "x"),
    ("γ 0,95 nối (nộp)", 2457600, 88, 87, "s"), ("γ 0,97 nối", 2457600, 85, 84, "x"),
    ("bản nộp cũ, train.py", 2801664, 86, 87, "o"),
]


def fig_runs_2_3():
    fig, a1 = plt.subplots(figsize=(7.1, 2.35), dpi=150)
    n = len(RUNS_2_3)
    for i, (label, steps, s7, s11, g) in enumerate(RUNS_2_3):
        yy = n - 1 - i
        y = (s7 + s11) / 2
        color = {"c": C[0], "x": GRAY, "s": C[2], "o": INK2}[g]
        a1.plot([62, y], [yy, yy], color=GRID, linewidth=0.8, zorder=1)
        a1.plot(y, yy, "o", color=color, markersize=5.5 if g != "s" else 7, markeredgecolor="white",
                markeredgewidth=0.6, zorder=3)
        a1.annotate(f"{y:.1f}%  ·  {steps / 1e6:.2f}M bước".replace(".", ","), (y, yy), xytext=(6, 0), textcoords="offset points",
                    fontsize=6.6, color=INK2, va="center")
    a1.set_yticks(range(n))
    a1.set_yticklabels([r[0] for r in RUNS_2_3][::-1], fontsize=6.8, color=INK2)
    a1.axvline(80, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    a1.set_xlim(62, 100)
    a1.set_xticks([65, 70, 75, 80, 85, 90])
    a1.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    a1.set_title("Màn 2-3: Y = tỉ lệ chạm cờ khi chấm 100 lượt seed 7 và 100 lượt seed 11, ở checkpoint cuối")
    a1.tick_params(length=0)
    a1.spines["left"].set_visible(False)
    style(a1)
    a1.grid(axis="y", visible=False)
    a1.grid(axis="x", color=GRID, linewidth=0.6)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    save(fig, "runs-2-3")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.close(fig)
    print("đã ghi", OUT / f"{name}.svg")


FIGS = {"curves": fig_curves, "deaths": fig_deaths, "runs-2-3": fig_runs_2_3}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
