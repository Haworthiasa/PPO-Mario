"""Hình cho báo cáo màn 2-3 sau đợt chạy lại 05–06/12/2026 (chỉ đọc tệp trong runs/, không huấn luyện, không chấm).

    python experiments/report_2_3_figures.py            # ghi các hình docs/reports/figures/2-3-*.png

Mỗi tệp là một hình riêng (một đại lượng hoặc một hướng thí nghiệm):
1. 2-3-curve-{return,x,flag,entropy,kl,clipfrac}.png: đường cong học của mạng nộp (đề bài, Mục 6.3).
2. 2-3-training-{base,ro,impala,onestage}.png: tỉ lệ chạm cờ lúc học của các lượt, mỗi hướng thí nghiệm một hình.
3. 2-3-eval-{stage1,final}.png: số chấm (200 lượt, seed 7 + 11) sau chặng 1 và ở cuối, kèm khoảng tin cậy 95%.
4. 2-3-ten-seeds.png: lệnh chấm của đề với 10 seed chấm (2026, 1–9) cho các mạng ứng viên.
5. 2-3-deaths-compare.png: bản đồ 2-3 và số lượt chết theo vùng x của các mạng cuối.

Cần matplotlib (pip install matplotlib). Ảnh bản đồ là docs/report-bestpaper/figures/map-2-3.png.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "runs" / "2-3" / "tuning"
OUT = ROOT / "docs" / "reports" / "figures"

# Bảng màu phân loại của nhóm (mario_ppo/plot.py), gán cố định theo hướng thí nghiệm; xám là đối chứng.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY, INK, INK2, MUTED, GRID, AXIS = "#a3a198", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
DASHES = ["solid", (0, (4, 2)), (0, (1, 1.5))]
SWITCH = 1.8432  # triệu bước: mốc chuyển sang chặng 2
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.titlesize": 10.5, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 150, "savefig.dpi": 150,
})

# Chuỗi lượt (chặng 1, chặng 2); một chặng chỉ có một phần. Hệ số thứ hai nhân lợi tức của chặng 2 (thưởng × 0,5 ở chặng 2).
CHAINS = {
    "base-orig": ("Lượt gốc của nhóm, seed 1 (bản nộp 05/12)",
                  ["batch2048-restart-1.84m-seed1", "cont-gamma95sharp-2.46m-seed1"]),
    "base-rerun": ("Seed 1 chạy lại", ["rerun-batch2048-restart-1.84m-seed1", "rerun-cont-gamma95sharp-2.46m-seed1"]),
    "base-s2": ("Seed 2", ["batch2048-restart-1.84m-seed2", "cont-gamma95sharp-2.46m-seed2"]),
    "ro-s1": ("Seed 1 (bản nộp từ 06/12)", ["ro-batch2048-restart-1.84m-seed1", "ro-cont-gamma95sharp-2.46m-seed1"]),
    "ro-s2": ("Seed 2", ["ro-batch2048-restart-1.84m-seed2", "ro-cont-gamma95sharp-2.46m-seed2"]),
    "ro-s3": ("Seed 3", ["ro-batch2048-restart-1.84m-seed3", "ro-cont-gamma95sharp-2.46m-seed3"]),
    "imp-s1": ("Seed 1", ["impala-batch2048-restart-1.84m-seed1", "impala-cont-gamma95sharp-2.46m-seed1"]),
    "imp-s2": ("Seed 2", ["impala-batch2048-restart-1.84m-seed2", "impala-cont-gamma95sharp-2.46m-seed2"]),
    "one-s1": ("Seed 1", ["batch2048-restart-2.46m-seed1"]),
    "one-s2": ("Seed 2", ["batch2048-restart-2.46m-seed2"]),
}
GROUPS = [  # (tên hướng, màu, các chuỗi)
    ("Cấu hình nộp 05/12 (simple, Nature-CNN)", GRAY, ["base-orig", "base-rerun", "base-s2"]),
    ("Đổi hành động: right_only", BLUE, ["ro-s1", "ro-s2", "ro-s3"]),
    ("Đổi kiến trúc: IMPALA-CNN", ORANGE, ["imp-s1", "imp-s2"]),
    ("Một chặng (chặng 1 kéo tới 2,46M, không đổi γ)", AQUA, ["one-s1", "one-s2"]),
]
CHOSEN = "ro-s1"


def vn(v, nd=2):
    return f"{v:.{nd}f}".replace(".", ",")


def read(run):
    with open(T / run / "progress.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def column(rows, name):
    return np.array([float(r[name]) if r.get(name) not in (None, "", "nan") else np.nan for r in rows])


def smooth(y, n):
    if n <= 1:
        return y
    pad = np.concatenate([np.full(n - 1, y[0]), y])
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def chain_series(key, chain, return_scale=True):
    """(x triệu bước, y) nối các phần của chuỗi. Số theo lượt chơi bỏ các dòng mà cửa sổ 100 lượt còn dưới 30 lượt."""
    xs, ys = [], []
    for i, run in enumerate(CHAINS[chain][1]):
        rows = read(run)
        x, y = column(rows, "global_step") / 1e6, column(rows, key)
        if key in ("ep_return", "x_pos", "flag_rate"):
            keep = column(rows, "episodes") >= 30
            x, y = x[keep], y[keep]
            if key == "ep_return" and return_scale and i == 1:
                y = y * 2.0
        else:
            y = smooth(y, 20)  # 20 lần cập nhật = 40.960 bước
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def graded(run, step):
    """(số lượt chạm cờ, số lượt) của lần chấm 100 lượt seed 7 + 100 lượt seed 11 ở bước `step`; None nếu chưa chấm."""
    got, n = 0, 0
    for seed in (7, 11):
        p = T / run / "eval" / f"100-seed{seed}_{step:09d}.json"
        if not p.exists():
            return None
        r = json.loads(p.read_text(encoding="utf-8"))
        got += round(r["flag_rate"] * r["episodes"])
        n += r["episodes"]
    return got, n


def final_y(chain):
    parts = CHAINS[chain][1]
    g = graded(parts[-1], 2457600)
    return g[0] / g[1]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def style(ax, ygrid=True, xgrid=False):
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def mfmt(v, _=None):
    return f"{v:g}".replace(".", ",")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"ghi {OUT / name}")


# ---------------------------------------------------------------------------------------------------------------
CURVES = [  # (cột, tên tệp, tiêu đề, chú thích dưới tiêu đề, nhãn trục tung)
    ("ep_return", "return", "lợi tức của lượt", "trung bình 100 lượt huấn luyện gần nhất; chặng 2 nhân 2 để cùng thang "
     "với chặng 1 (chặng 2 nhân thưởng với 0,5)", "lợi tức"),
    ("x_pos", "x", "vị trí x cuối lượt", "trung bình 100 lượt huấn luyện gần nhất; cờ ở x = 3593", "x (điểm ảnh)"),
    ("flag_rate", "flag", "tỉ lệ chạm cờ lúc học", "100 lượt huấn luyện gần nhất, chỉ tính lượt đi từ đầu màn",
     "tỉ lệ chạm cờ"),
    ("entropy", "entropy", "entropy của chính sách", "trung bình trượt 20 lần cập nhật; tập right_only có 5 hành động, "
     "entropy tối đa ln 5 = 1,61 nat", "entropy (nat)"),
    ("approx_kl", "kl", "approxKL mỗi lần cập nhật", "trung bình trượt 20 lần cập nhật; luật tốc độ học nhắm KL = 0,02",
     "approxKL"),
    ("clipfrac", "clipfrac", "tỉ lệ cắt", "trung bình trượt 20 lần cập nhật; phần mẫu bị cắt ở ε = 0,15",
     "tỉ lệ cắt"),
]


def fig_submission_curves():
    """Mỗi đại lượng một hình riêng, chỉ mạng nộp (right_only seed 1, hai chặng)."""
    for key, fname, title, sub, ylabel in CURVES:
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        x, y = chain_series(key, CHOSEN)
        ax.plot(x, y, color=BLUE, linewidth=1.8)
        if key == "flag_rate":
            ax.axhline(0.8, color=INK2, linewidth=0.9, linestyle=(0, (1, 3)))
            ax.text(0.03, 0.815, "ngưỡng vượt màn 80%", color=INK2, fontsize=8.5)
            ax.set_ylim(0, 1.02)
            ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
        else:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        if key == "approx_kl":
            ax.axhline(0.02, color=INK2, linewidth=0.9, linestyle=(0, (1, 3)))
            ax.text(2.45, 0.0212, "KL đích 0,02", color=INK2, fontsize=8.5, va="bottom", ha="right")
            ax.set_ylim(0, 0.04)
        if key in ("entropy", "clipfrac", "ep_return", "x_pos"):
            ax.set_ylim(bottom=0)
        ax.axvline(SWITCH, color=MUTED, linewidth=0.9, linestyle=(0, (1, 2)))
        ax.text(SWITCH + 0.02, 0.02, "chuyển chặng", transform=ax.get_xaxis_transform(), color=INK2, fontsize=8.5)
        ax.set_xlim(0, 2.5)
        ax.xaxis.set_major_formatter(mfmt)
        ax.set_xlabel("bước tác tử (triệu)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Màn 2-3, mạng nộp (right_only seed 1): {title}", pad=20)
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
        style(ax)
        fig.tight_layout()
        save(fig, f"2-3-curve-{fname}.png")


# ---------------------------------------------------------------------------------------------------------------
LEGEND_SHORT = {"base-orig": "seed 1 gốc (bản nộp 05/12)", "base-rerun": "seed 1 chạy lại",
                "ro-s1": "seed 1 (bản nộp từ 06/12)"}
GROUP_FILES = ["base", "ro", "impala", "onestage"]


def fig_compare_training():
    """Mỗi hướng thí nghiệm một hình riêng: các seed của hướng đó, nền xám nhạt là 3 lượt của cấu hình nộp 05/12."""
    for k, (name, color, chains) in enumerate(GROUPS):
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        if k > 0:
            for chain in GROUPS[0][2]:
                x, y = chain_series("flag_rate", chain)
                ax.plot(x, y, color=GRID, linewidth=1.2, zorder=1,
                        label="cấu hình nộp 05/12 (3 lượt, để so)" if chain == GROUPS[0][2][0] else None)
        for i, chain in enumerate(chains):
            x, y = chain_series("flag_rate", chain)
            lw = 2.2 if chain == CHOSEN else 1.5
            ax.plot(x, y, color=color, linewidth=lw, linestyle=DASHES[i], zorder=3,
                    label=f"{LEGEND_SHORT.get(chain, CHAINS[chain][0].lower())}: chấm {vn(final_y(chain), 3)}")
        ax.axhline(0.8, color=INK2, linewidth=0.9, linestyle=(0, (1, 3)), zorder=2)
        ax.text(0.03, 0.815, "ngưỡng 80%", color=INK2, fontsize=8.5)
        if k < 3:
            ax.axvline(SWITCH, color=MUTED, linewidth=0.9, linestyle=(0, (1, 2)), zorder=2)
            ax.text(SWITCH + 0.02, 0.02, "chuyển chặng", color=INK2, fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(0, 2.5)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
        ax.xaxis.set_major_formatter(mfmt)
        ax.set_xlabel("bước tác tử (triệu)")
        ax.set_ylabel("chạm cờ lúc học (100 lượt gần nhất)")
        n_items = len(chains) + (1 if k > 0 else 0)
        ax.set_title(f"Màn 2-3, {name}: tỉ lệ chạm cờ lúc học", pad=14 + 16 * math.ceil(n_items / 2))
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=2.4, fontsize=8.8,
                  columnspacing=1.2, borderaxespad=0.2)
        style(ax)
        fig.tight_layout()
        save(fig, f"2-3-training-{GROUP_FILES[k]}.png")


# ---------------------------------------------------------------------------------------------------------------
def fig_compare_eval():
    """Hai hình riêng: số chấm sau chặng 1 và số chấm cuối (200 lượt, seed 7 + 11, khoảng tin cậy 95%)."""
    rows = []  # (nhãn, màu, chuỗi hoặc None cho dòng tiêu đề của hướng)
    short = {"base-orig": "seed 1, lượt gốc của nhóm (bản nộp 05/12)", "base-rerun": "seed 1, chạy lại trên máy mới",
             "base-s2": "seed 2", "ro-s1": "seed 1 (bản nộp từ 06/12)"}
    for final, fname, title in [(False, "stage1", "sau chặng 1 (1.843.200 bước)"),
                                (True, "final", "mạng cuối (2.457.600 bước)")]:
        rows = []
        for name, color, chains in GROUPS:
            keep = [c for c in chains if final or len(CHAINS[c][1]) > 1]  # một chặng không có điểm sau chặng 1
            if not keep:
                continue
            rows.append((name, color, None))
            rows += [(short.get(c, CHAINS[c][0].lower()), color, c) for c in keep]
        ypos = -np.arange(len(rows), dtype=float)
        fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(rows) + 1.6))
        for (label, color, chain), y in zip(rows, ypos):
            if chain is None:
                continue
            parts = CHAINS[chain][1]
            k, n = graded(parts[-1], 2457600) if final else graded(parts[0], 1843200)
            lo, hi = wilson(k, n)
            ax.plot([lo, hi], [y, y], color=color, linewidth=2.2, solid_capstyle="round", alpha=0.5)
            big = chain == CHOSEN and final
            ax.plot(k / n, y, "o", color=color, markersize=12 if big else 8, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3)
            ax.text(min(hi, 0.995) + 0.006, y, f"{k}/{n}" + ("  ← bản nộp" if big else ""), va="center",
                    fontsize=9, color=INK if big else INK2, fontweight="bold" if big else "normal")
        ax.axvline(0.8, color=INK2, linewidth=0.9, linestyle=(0, (1, 3)))
        ax.set_xlim(0.70, 1.08)
        ax.set_xticks([0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
        ax.set_yticks(ypos)
        ax.set_yticklabels([lab for lab, _, _ in rows], fontsize=9.5, color=INK)
        for tick, (_, _, chain) in zip(ax.get_yticklabels(), rows):
            if chain is None or (chain == CHOSEN and final):
                tick.set_fontweight("bold")
        ax.set_ylim(ypos[-1] - 0.6, 0.6)
        ax.set_xlabel("tỉ lệ chạm cờ khi chấm (200 lượt, seed 7 + 11); vạch ngang = khoảng tin cậy 95%; "
                      "đường chấm = ngưỡng 80%", fontsize=9)
        ax.set_title(f"Màn 2-3: số chấm {title}", pad=10)
        style(ax, ygrid=False, xgrid=True)
        fig.tight_layout()
        save(fig, f"2-3-eval-{fname}.png")


# ---------------------------------------------------------------------------------------------------------------
def fig_ten_seeds():
    nets = [("right_only seed 1 (bản nộp từ 06/12)", "2-3-ro-g95sharp-2.46m-seed1"),
            ("Cấu hình nộp 05/12, seed 2", "2-3-g95sharp-2.46m-seed2"),
            ("IMPALA-CNN seed 1", "2-3-impala-g95sharp-2.46m-seed1"),
            ("Lượt B (bản nộp 05/12 – 06/12)", "2-3-g95sharp-2.46m"),
            ("Lượt D8 (bản nộp 29/11 – 05/12)", "2-3-g95-2.46m")]
    seeds = [2026] + list(range(1, 10))
    grid = np.zeros((len(nets), len(seeds)))
    for i, (_, d) in enumerate(nets):
        for j, s in enumerate(seeds):
            r = json.loads((ROOT / "runs" / "eval-seeds" / d / f"20-seed{s}.json").read_text(encoding="utf-8"))
            grid[i, j] = round(r["flag_rate"] * r["episodes"])
    cmap = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#9cc3ef", "#2a78d6", "#0d3d7a"])
    fig, ax = plt.subplots(figsize=(12, 3.9))
    ax.imshow(grid, cmap=cmap, vmin=13, vmax=20, aspect="auto")
    for i in range(len(nets)):
        for j in range(len(seeds)):
            v = int(grid[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10.5,
                    color="white" if v >= 18 else INK, fontweight="bold" if v < 16 else "normal")
            if v < 16:
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, fill=False, edgecolor=INK,
                                           linewidth=1.8))
        tot, low = int(grid[i].sum()), int(grid[i].min())
        ax.text(len(seeds) - 0.3, i, f"{tot}/200   thấp nhất {low}", va="center", fontsize=10,
                color=INK, fontweight="bold" if i == 0 else "normal")
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([f"{s}\n(lệnh của đề)" if s == 2026 else str(s) for s in seeds])
    ax.set_yticks(range(len(nets)))
    ax.set_yticklabels([n for n, _ in nets], color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlabel("seed chấm (20 lượt mỗi seed, evaluate.py nguyên bản)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(-0.5, len(seeds) + 2.2)
    ax.set_title("Màn 2-3: lệnh chấm của đề với 10 seed chấm (số lượt chạm cờ trên 20; ô viền đậm: dưới 16/20, "
                 "tức dưới ngưỡng 80%)", fontsize=11.5)
    save(fig, "2-3-ten-seeds.png")


# ---------------------------------------------------------------------------------------------------------------
def fig_deaths():
    BIN, FLAG = 128, 3590
    rows = []
    for name, color, chains in GROUPS:
        short = name.split(":")[-1].split("(")[0].strip()
        for chain in chains:
            run = CHAINS[chain][1][-1]
            xs = []
            for seed in (7, 11):
                r = json.loads((T / run / "eval" / f"100-seed{seed}_002457600.json").read_text(encoding="utf-8"))
                xs += r["x_pos"]
            rows.append((f"{short}, {CHAINS[chain][0].split(' (')[0].lower()}", chain, xs, color))
    nb = math.ceil(3600 / BIN)
    grid = np.zeros((len(rows), nb))
    for i, (_, _, xs, _) in enumerate(rows):
        for x in xs:
            if x < FLAG:
                grid[i, min(x // BIN, nb - 1)] += 1
    img = plt.imread(ROOT / "docs" / "report-bestpaper" / "figures" / "map-2-3.png")
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, len(rows) * 0.42], hspace=0.10)
    m = fig.add_subplot(gs[0])
    m.imshow(img, aspect="auto", extent=(0, img.shape[1], 0, 1), interpolation="nearest")
    m.set_xlim(0, nb * BIN)
    m.axis("off")
    h = fig.add_subplot(gs[1], sharex=m)
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe0f6", "#6fa3e3", "#2a78d6", "#0d3d7a"])
    h.imshow(grid, cmap=cmap, vmin=0, vmax=12, aspect="auto", extent=(0, nb * BIN, len(rows), 0),
             interpolation="nearest")
    for i in range(len(rows)):
        for j in range(nb):
            v = int(grid[i, j])
            if v >= 2:
                h.text(j * BIN + BIN / 2, i + 0.5, str(v), ha="center", va="center", fontsize=9,
                       color="white" if v >= 7 else INK)
        flags = sum(1 for x in rows[i][2] if x >= FLAG)
        h.text(nb * BIN + 40, i + 0.5, f"cờ {flags}/200", va="center", fontsize=9.5, color=INK,
               fontweight="bold" if rows[i][1] == CHOSEN else "normal")
        h.add_patch(plt.Rectangle((-110, i + 0.12), 60, 0.76, color=rows[i][3], clip_on=False))
    for i in range(1, len(rows)):
        h.axhline(i, color=GRID, linewidth=0.6)
    for x0, x1, lab in [(1664, 2080, "đoạn cá"), (2304, 2592, "hố lên bục cao")]:
        h.plot([x0, x0, x1, x1], [-0.05, -0.2, -0.2, -0.05], color=INK2, linewidth=1.0, clip_on=False)
        h.text((x0 + x1) / 2, -0.25, lab, ha="center", va="bottom", fontsize=9, color=INK2)
    h.set_yticks(np.arange(len(rows)) + 0.5)
    h.set_yticklabels([r[0] for r in rows], fontsize=9.5, color=INK)
    h.get_yticklabels()[[r[1] for r in rows].index(CHOSEN)].set_fontweight("bold")
    h.tick_params(axis="y", pad=62)
    h.set_xticks(range(0, nb * BIN + 1, 512))
    h.set_xlabel(f"x trong màn (điểm ảnh); số trong ô: lượt chết hoặc hết giờ trong khoảng {BIN} điểm ảnh, "
                 "trên 200 lượt chấm (seed 7 + 11), chỉ ghi khi ≥ 2")
    for s in h.spines.values():
        s.set_visible(False)
    m.set_title("Màn 2-3: chỗ hỏng của các mạng cuối (2.457.600 bước) trong thí nghiệm so sánh", loc="left",
                fontsize=12)
    save(fig, "2-3-deaths-compare.png")


if __name__ == "__main__":
    fig_submission_curves()
    fig_compare_training()
    fig_compare_eval()
    fig_ten_seeds()
    fig_deaths()
