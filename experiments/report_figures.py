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
PAPER = ROOT / "docs" / "paper" / "figures"
# Bảng màu phân loại mặc định (thứ tự cố định), chữ và lưới trung tính.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY, INK, INK2, MUTED, GRID = "#a3a198", "#2b2a27", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 8.5, "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "legend.frameon": False, "svg.fonttype": "path",
                     "pdf.fonttype": 42})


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
                    ("runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1", 2.0)]),  # chặng 2 thưởng × 0,5: nhân lại 2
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
                   ("mới (2,46M)", "runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1/eval/100-seed7_002457600.json",
                    C[2])]),
]


def fig_deaths():
    from level_map import fly_map

    fig = plt.figure(figsize=(7.1, 3.8), dpi=150)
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
    ("γ 0,95 nối (nộp 29/11)", 2457600, 88, 87, "c"), ("γ 0,97 nối", 2457600, 85, 84, "x"),
    ("γ 0,95 + entropy −0,004 (nộp)", 2457600, 93, 90, "s"), ("như trên, bắt đầu lại xa hơn", 2457600, 94, 92, "x"),
    ("nối tiếp, làm sắc thêm", 2764800, 94, 88, "x"),
    ("bản nộp cũ, train.py", 2801664, 86, 87, "o"),
]


def fig_runs_2_3():
    fig, a1 = plt.subplots(figsize=(7.1, 2.85), dpi=150)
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


# ---------------------------------------------------------------------------------------------------------------
OLD8 = "runs/8-levels/from-scratch-10m"
NINE = "runs/more-levels/nine-from-scratch"
SCRATCH8 = "runs/more-levels/eight-from-scratch"
BRANCH = "runs/more-levels/eight-from-old-4m"
ML_LEVELS = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "2-1", "7-1"]


def _rate_eval(path):
    return json.load(open(ROOT / path, encoding="utf-8"))["flag_rate"]


def _rate_deaths(path):
    eps = json.load(open(ROOT / path, encoding="utf-8"))
    return sum(e["cause"] == "flag" for e in eps) / len(eps)


def _final_rates():
    """Chạm cờ khi chấm (100 lượt seed 7 + 100 lượt seed 11) ở checkpoint cuối của ba mạng nhiều màn."""
    old = {lv: np.mean([_rate_deaths(f"{OLD8}/eval/step-009998336-100ep-seed{s}/deaths-{lv}/deaths.json")
                        for s in (7, 11)]) for lv in ["1-1", "2-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]}
    nine = {lv: np.mean([_rate_eval(f"{NINE}/eval/100-seed{s}_009999360_{lv}.json") for s in (7, 11)])
            for lv in ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "7-1"]}
    branch = {lv: np.mean([_rate_eval(f"{BRANCH}/eval/100-seed{s}_009998336_{lv}.json") for s in (7, 11)])
              for lv in ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4"]}
    return old, nine, branch


def _pit_pass(xs, flags):
    """Hố sau đám bọ đen của 5-2 (x 2.336–2.495): (số lượt qua, số lượt tới)."""
    reach = [(x, f) for x, f in zip(xs, flags) if f or x >= 2336]
    passed = [1 for x, f in reach if f or x >= 2496]
    return len(passed), len(reach)


def _pit_profile(path):
    eps = json.load(open(ROOT / path, encoding="utf-8"))["episodes"]
    return _pit_pass([e["x_end"] for e in eps], [e["flag"] for e in eps])


def fig_multi_level():
    old, nine, branch = _final_rates()
    fig = plt.figure(figsize=(7.1, 2.55), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.95, 1.35], wspace=0.42)

    # (a) chấm cuối theo màn của ba mạng
    a = fig.add_subplot(gs[0])
    nets = [("8 màn đầu (6/8)", old, GRAY, "o"), ("9 màn (6/9)", nine, C[3], "s"),
            ("nhánh từ 4M (8/8)", branch, C[0], "D")]
    for i, lv in enumerate(ML_LEVELS):
        y = len(ML_LEVELS) - 1 - i
        a.axhline(y, color=GRID, linewidth=0.5, zorder=0)
        for label, rates, color, m in nets:
            if lv in rates:
                a.plot(rates[lv], y, m, color=color, markersize=4.6 if m != "D" else 4.2, markeredgecolor="white",
                       markeredgewidth=0.5, zorder=3 if m == "D" else 2, label=label if i == 0 else None)
    a.axvline(0.8, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    a.set_yticks(range(len(ML_LEVELS)))
    a.set_yticklabels(ML_LEVELS[::-1], fontsize=7, color=INK2)
    a.set_xlim(0, 1.02)
    a.set_xticks([0, 0.4, 0.8, 1.0])
    a.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    a.set_title("(a) Chạm cờ khi chấm, 200 lượt")
    a.tick_params(length=0)
    a.spines["left"].set_visible(False)
    a.legend(loc="upper left", fontsize=6.2, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)

    # (b) lần đầu gặp hố 5-2 quyết định: tỉ lệ qua hố ở các checkpoint (50 lượt seed 7, cách lấy mẫu như evaluate.py)
    b = fig.add_subplot(gs[1])
    steps = [("002002944", 2.0), ("003002368", 3.0), ("004001792", 4.0)]
    series = [("8 màn đầu", OLD8, GRAY), ("8 màn từ đầu (bỏ dở)", SCRATCH8, C[7])]
    for label, run, color in series:
        xs, ys, ns = [], [], []
        for tag, m in steps:
            p, n = _pit_profile(f"{run}/eval/profile-early/5-2-{tag}-seed7.json")
            if n >= 5:
                xs.append(m), ys.append(p / n), ns.append(n)
        p, n = _pit_profile(f"{run}/eval/profile-6m5/5-2-seed7.json")
        xs.append(6.5), ys.append(p / n), ns.append(n)
        if run == OLD8:  # checkpoint cuối của lượt 8 màn đầu: 100 lượt seed 7 + 100 lượt seed 11
            eps = sum((json.load(open(ROOT / f"{OLD8}/eval/step-009998336-100ep-seed{s}/deaths-5-2/deaths.json",
                                      encoding="utf-8")) for s in (7, 11)), [])
            p, n = _pit_pass([e["x_pos"] for e in eps], [e["cause"] == "flag" for e in eps])
            xs.append(10.0), ys.append(p / n), ns.append(n)
        b.plot(xs, ys, "-o", color=color, linewidth=1.2, markersize=3.6, markeredgecolor="white",
               markeredgewidth=0.5, label=label)
    br = [json.load(open(ROOT / f"{BRANCH}/eval/100-seed{s}_009998336_5-2.json", encoding="utf-8"))["x_pos"]
          for s in (7, 11)]
    xs_b = br[0] + br[1]
    p, n = _pit_pass(xs_b, [x >= 3193 for x in xs_b])
    b.plot([10.0], [p / n], "D", color=C[0], markersize=4.6, markeredgecolor="white", markeredgewidth=0.5,
           label="nhánh từ 4M, cuối")
    b.annotate("nhánh tách ở 4M", (4.0, 0.94), xytext=(4.5, 0.77), fontsize=6.2, color=C[0],
               arrowprops=dict(arrowstyle="-", color=C[0], linewidth=0.6))
    b.set_ylim(-0.04, 1.06)
    b.set_xlim(1.5, 10.5)
    b.set_xticks([2, 4, 6.5, 10])
    b.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",") + "M")
    b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    b.set_title("(b) 5-2: tỉ lệ qua hố sau bọ đen")
    style(b)
    b.legend(loc="center right", fontsize=6.0, handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)

    # (c) nhánh từ 4M lúc học: các màn khó, so với lượt 8 màn đầu ở cùng bước tổng
    c = fig.add_subplot(gs[2])
    rb, ro = read(BRANCH), read(OLD8)
    for k, (lv, color) in enumerate([("3-1", C[1]), ("5-1", C[2]), ("5-2", C[0]), ("1-4", C[4])]):
        for rows, ls, lw, lab in [(ro, (0, (2, 1.5)), 0.9, None), (rb, "-", 1.3, lv)]:
            if f"flag_rate_{lv}" not in rows[0]:
                continue
            x = col(rows, "global_step") / 1e6
            y = col(rows, f"flag_rate_{lv}")
            keep = (x >= 4.0) & (col(rows, f"episodes_{lv}") >= 30)  # đầu mỗi lần nối tiếp: cửa sổ gần rỗng, bỏ
            x, y = x[keep], smooth(y[keep], 25)
            c.plot(x, y, color=color, linewidth=lw, linestyle=ls, label=lab, alpha=1 if ls == "-" else 0.75)
    for s in (4.5, 5.5, 6.5, 8.0):
        c.axvline(s, color=GRID, linewidth=0.8, linestyle=(0, (1, 2)))
    c.axhline(0.8, color=MUTED, linewidth=0.8, linestyle=(0, (3, 2)))
    c.set_xlim(4.0, 10.0)
    c.set_ylim(0, 1.0)
    c.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    c.set_xlabel("bước tác tử (triệu)")
    c.set_title("(c) Chạm cờ lúc học, nhánh từ 4M")
    style(c)
    c.legend(loc="lower right", fontsize=6.3, ncol=2, handlelength=1.3, columnspacing=0.8, borderaxespad=0.1)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.9, bottom=0.17)
    save(fig, "multi-level")


def fig_pit_frames():
    """Khung hình ở hố sau đám bọ đen của 5-2, hai mạng ở cùng checkpoint 6.500.352 (video ghi bằng
    experiments/more_levels_analysis/replay_video.py từ lượt chấm seed 7 đã ghi)."""
    import imageio.v3 as iio

    new = iio.imread(ROOT / f"{SCRATCH8}/eval/videos/5-2-6m5-new-pit-fall.mp4")
    old = iio.imread(ROOT / f"{SCRATCH8}/eval/videos/5-2-6m5-old-flag.mp4")
    n = len(new)
    eps = json.load(open(ROOT / f"{OLD8}/eval/profile-6m5/5-2-seed7.json", encoding="utf-8"))["episodes"]
    e = next(e for e in eps if e["episode"] == 2)
    k = next(i for i, t in enumerate(e["trace"]) if t[0] >= 2330)
    base = (e["noop"] + k) * 4
    rows = [("Mạng 8 màn đầu, 6,5M: nảy cao qua khối gạch", old, [base - 16, base + 4, base + 28, base + 60]),
            ("Mạng 8 màn từ đầu, 6,5M: nảy thấp, đâm vào khối gạch, rơi", new, [n - 64, n - 52, n - 28, n - 14])]
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.55), dpi=150)
    for r, (title, video, idx) in enumerate(rows):
        for j, i in enumerate(idx):
            ax = axes[r, j]
            ax.imshow(video[min(i, len(video) - 1)][24:], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(GRID)
        axes[r, 0].set_title(title, loc="left", fontsize=7.5, color=INK, x=0.0)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01, wspace=0.03, hspace=0.16)
    save(fig, "pit-5-2")


MULTI_ORDER = ["1-1", "4-1", "3-1", "3-2", "5-1", "5-2", "6-1", "1-4", "2-1"]


def _deaths_old8(lv):
    """x cuối của các lượt hỏng, lượt tám màn đầu, checkpoint cuối (100 lượt seed 7 + 100 lượt seed 11)."""
    eps = sum((json.load(open(ROOT / f"{OLD8}/eval/step-009998336-100ep-seed{s}/deaths-{lv}/deaths.json",
                              encoding="utf-8")) for s in (7, 11)), [])
    return [e["x_pos"] for e in eps if e["cause"] != "flag"], len(eps), max(e["x_pos"] for e in eps)


def _deaths_branch(lv):
    """Như trên cho nhánh từ 4M. Tệp chấm chỉ ghi x cuối và tỉ lệ chạm cờ: lượt hỏng là các x nhỏ nhất."""
    xs_all, dead = [], []
    for s in (7, 11):
        d = json.load(open(ROOT / f"{BRANCH}/eval/100-seed{s}_009998336_{lv}.json", encoding="utf-8"))
        xs = sorted(d["x_pos"])
        dead += xs[:len(xs) - round(d["flag_rate"] * len(xs))]
        xs_all += xs
    return dead, len(xs_all), max(xs_all)


def fig_deaths_multi():
    """Chỗ chết khi chấm (200 lượt) của mạng tám màn đầu (xám) và nhánh từ 4M (màu), mỗi màn một ô."""
    from level_map import fly_map

    fig = plt.figure(figsize=(7.1, 4.75), dpi=150)
    ncol, nrow = 2, 5
    cw, gap_x, left0 = 0.47, 0.045, 0.012
    rh = 0.985 / nrow
    h_title, h_map, h_dots = 0.032, 0.072, 0.072
    cap = 7  # mỗi khoảng 48 điểm ảnh chồng tối đa 7 chấm, phần còn lại ghi số
    for k, lv in enumerate(MULTI_ORDER):
        r, cidx = divmod(k, ncol)
        left = left0 + cidx * (cw + gap_x)
        top = 0.995 - r * rh
        nets = []
        if lv != "1-4":
            nets.append(("8 màn đầu", *_deaths_old8(lv), GRAY))
        if lv != "2-1":
            nets.append(("nhánh 4M", *_deaths_branch(lv), C[0]))
        end = max(n[3] for n in nets) + 48
        img, _, _ = fly_map(lv)
        end = min(end, img.shape[1])
        ax_m = fig.add_axes([left, top - h_title - h_map, cw, h_map])
        ax_m.imshow(img[32:232, :end], aspect="auto", extent=(0, end, 0, 1), interpolation="nearest")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for s in ax_m.spines.values():
            s.set_visible(False)
        parts = [f"{lab} chết {len(dead)}/{n}" for lab, dead, n, _, _ in nets]
        fig.text(left, top - 0.004, f"Màn {lv}", ha="left", va="top", fontsize=8.2, color=INK, fontweight="bold")
        fig.text(left + cw, top - 0.0055, "  ·  ".join(parts), ha="right", va="top", fontsize=6.6, color=INK2)
        ax_m.set_xlim(0, end)
        ax_d = fig.add_axes([left, top - h_title - h_map - h_dots, cw, h_dots])
        for row, (lab, dead, n, _, color) in enumerate(nets):
            y0 = 1 if (len(nets) == 2 and row == 0) else 0
            bins = {}
            for x in dead:
                bins[x // 48] = bins.get(x // 48, 0) + 1
            for b, cnt in bins.items():
                for j in range(min(cnt, cap)):
                    ax_d.plot(b * 48 + 24, y0 + 0.13 * j - 0.3, "o", color=color, markersize=2.6,
                              markeredgecolor="white", markeredgewidth=0.3)
                if cnt > cap:
                    ax_d.annotate(f"+{cnt - cap}", (b * 48 + 24, y0 + 0.13 * (cap - 1) - 0.3), xytext=(3, 0),
                                  textcoords="offset points", fontsize=5.6, color=INK2, va="center")
        ax_d.set_ylim(-0.45, 1.75)
        ax_d.set_yticks([])
        ax_d.set_xlim(0, end)
        for s in ("left", "top", "right"):
            ax_d.spines[s].set_visible(False)
        ax_d.spines["bottom"].set_color(GRID)
        ax_d.tick_params(length=0, labelsize=5.8, colors=MUTED, pad=1)
        ax_d.set_xticks(range(1000, end, 1000))
    # chú thích ở ô trống cuối
    left = left0 + (cw + gap_x)
    top = 0.995 - 4 * rh
    for j, (lab, color) in enumerate([("lượt tám màn đầu, checkpoint 9.998.336 (hàng trên)", GRAY),
                                      ("nhánh từ 4M (mạng 8/8), checkpoint 9.998.336 (hàng dưới)", C[0])]):
        fig.text(left + 0.012, top - 0.03 - 0.03 * j, "●", color=color, fontsize=8, va="center")
        fig.text(left + 0.035, top - 0.03 - 0.03 * j, lab, color=INK2, fontsize=6.8, va="center")
    fig.text(left + 0.012, top - 0.12, "Mỗi chấm là một lượt hỏng ở x cuối của nó, gộp theo 48 điểm ảnh;\n"
             "200 lượt mỗi màn (100 seed 7 + 100 seed 11). Trục: x trong màn.\n"
             "1-4 chỉ có ở nhánh; 2-1 chỉ có ở lượt đầu.", color=MUTED, fontsize=6.3, va="top", linespacing=1.4)
    save(fig, "deaths-multi")


def save(fig, name):
    if OUT.exists():  # bản nháp docs/report đã xóa ngày 04/12/2026; chỉ ghi svg/png khi thư mục còn
        fig.savefig(OUT / f"{name}.svg")
        fig.savefig(OUT / f"{name}.png", dpi=110)
    PAPER.mkdir(parents=True, exist_ok=True)  # bản vector cho bài báo LaTeX (docs/paper/)
    fig.savefig(PAPER / f"{name}.pdf")
    plt.close(fig)
    print("đã ghi", PAPER / f"{name}.pdf")


FIGS = {"curves": fig_curves, "deaths": fig_deaths, "runs-2-3": fig_runs_2_3, "multi-level": fig_multi_level,
        "pit-5-2": fig_pit_frames, "deaths-multi": fig_deaths_multi}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
