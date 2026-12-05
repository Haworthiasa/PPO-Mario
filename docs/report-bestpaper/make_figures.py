"""Hình cho bài báo docs/report-bestpaper/report-bestpaper.tex (theo bảng màu và kiểu chữ của skill bestpaper-writing). Chỉ đọc tệp của các lượt đã chạy, không huấn luyện, không chấm.

    python docs/report-rl/make_figures.py          # Python có matplotlib; ghi PDF vào docs/report-rl/figures/

Ảnh bản đồ figures/map-<màn>.png được ghi một lần bằng experiments/level_map.fly_map (cho Mario bay ngang bằng RAM,
chỉ để vẽ), cắt hàng 32–232 và tới x cờ + 64.
"""
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
LM = Path("C:/Users/dungbui/AppData/Local/Programs/MiKTeX/fonts/opentype/public/lm")
for f in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf"):
    if (LM / f).exists():
        font_manager.fontManager.addfont(str(LM / f))

# Bảng màu phân loại mặc định (thứ tự cố định); chữ, lưới trung tính.
BLUE, ORANGE, AQUA, YELLOW = "#0072B2", "#8C8C8C", "#009E73", "#E69F00"  # ours, thử bị loại, đối chứng, phụ
GRAY, INK, INK2, MUTED, GRID = "#D55E00", "#111111", "#444444", "#8a8a8a", "#e6e6e6"  # GRAY = cấu hình cũ / lượt đầu (prior)
PURPLE = "#CC79A7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 6.4, "mathtext.fontset": "dejavusans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 7.2, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "legend.frameon": False, "legend.fontsize": 6.6, "pdf.fonttype": 42, "axes.formatter.use_locale": False,
})
SEQ = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe3f0", "#7fb4d6", "#0072B2", "#003a5c"])


def vn(v, nd=1):
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{v:.{nd}f}".replace(".", ",")


def fmt_m(v, _=None):
    return f"{v:g}".replace(".", ",")


def style(ax, ygrid=True):
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def read(run):
    return list(csv.DictReader(open(ROOT / run / "progress.csv", encoding="utf-8")))


def col(rows, name):
    return np.array([float(r[name]) if r.get(name) not in (None, "") else np.nan for r in rows])


def smooth(y, n):
    if n <= 1:
        return y
    pad = np.concatenate([np.full(n - 1, y[0]), y])
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def evals(run, seed=7, level=None):
    """[(bước, tỉ lệ chạm cờ)] của các tệp chấm 100 lượt trong eval/ của một lượt."""
    out = []
    for p in glob.glob(str(ROOT / run / "eval" / f"100-seed{seed}_*.json")):
        m = re.search(r"_(\d{9})(?:_(\d-\d))?\.json$", p)
        if not m or (m.group(2) or None) != level:
            continue
        out.append((int(m.group(1)), json.load(open(p, encoding="utf-8"))["flag_rate"]))
    return sorted(out)


def y_at(run, step, level=None):
    """Y: trung bình seed 7 và 11 nếu có cả hai, không thì chỉ seed 7."""
    v = [r for s in (7, 11) for (st, r) in evals(run, s, level) if st == step]
    return float(np.mean(v)) if v else np.nan


def xs_at(run, step, seed=7):
    p = ROOT / run / "eval" / f"100-seed{seed}_{step:09d}.json"
    return json.load(open(p, encoding="utf-8"))["x_pos"]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("đã ghi", OUT / f"{name}.pdf")


# ---------------------------------------------------------------------------------------------------------------
# Các lượt một màn. (nhãn, thư mục, bước của checkpoint được chấm, nhóm: L=LTD, O=cấu hình cũ, X=thử không chọn,
# S=nộp, C=đối chứng, offset bước nếu lượt nối tiếp từ màn khác)
ONE = {
    "1-1": dict(flag=3161, runs=[
        ("M2: cấu hình O", "runs/1-1/run-1", 1200128, "O", 0),
        ("cơ sở O, lịch 0,61M", "runs/1-1/tuning/a0-b0-c0-d0", 614400, "C", 0),
        ("+ $\\gamma$ 0,97", "runs/1-1/tuning/a0-b1-c0-d1", 614400, "X", 0),
        ("F4: A + $\\gamma$ 0,97", "runs/1-1/tuning/a1-b1-c0-d0", 614400, "X", 0),
        ("F2: W = A + D", "runs/1-1/tuning/a1-b0-c0-d1", 614400, "C", 0),
        ("F5: O, đối chứng", "runs/1-1/tuning-2/control", 614400, "C", 0),
        *[(f"F: {d}", f"runs/1-1/tuning-2/{d}", 614400, "C", 0) for d in
          ["c0-e0-f0-g0", "c0-e0-f1-g1", "c0-e1-f0-g1", "c0-e1-f1-g0", "c1-e0-f0-g1", "c1-e1-f0-g0", "c1-e1-f1-g1"]],
        ("F: c1-e0-f1-g0 (seed 2)", "runs/1-1/tuning-2/c1-e0-f1-g0", 614400, "C", 0),
        ("S3", "runs/1-1/confirm/c1-e0-f1-g0-seed3", 614400, "C", 0),
        ("của chúng tôi", "runs/1-1/confirm/c1-e0-f1-g0-seed4", 614400, "S", 0),
        ("S5", "runs/1-1/confirm/c1-e0-f1-g0-seed5", 614400, "C", 0),
    ]),
    "4-1": dict(flag=3593, runs=[
        ("T2: O, từ đầu", "runs/4-1/from-scratch", 1200128, "O", 0),
        ("cơ sở O, chuyển giao", "runs/4-1/transfer", 2502656, "X", 1200128),
        ("của chúng tôi, trần 4e-4", "runs/4-1/tuning/best-seed1", 614400, "C", 0),
        ("T4: nộp", "runs/4-1/tuning/fast-819k", 819200, "S", 0),
    ]),
    "2-3": dict(flag=3593, runs=[
        ("D1: O, 1,2M", "runs/2-3/from-scratch", 1200128, "O", 0),
        ("D2: O, 3M", "runs/2-3/from-scratch-3m", 2801664, "O", 0),
        ("D3: N", "runs/2-3/tuning/best-seed1", 1228800, "X", 0),
        ("D4: B", "runs/2-3/tuning/batch2048-seed1", 1228800, "X", 0),
        ("D5: C = B + bắt đầu lại", "runs/2-3/tuning/batch2048-restart-seed1", 1228800, "C", 0),
        ("D6: C, 1,84M", "runs/2-3/tuning/batch2048-restart-1.84m-seed1", 1843200, "C", 0),
        ("D7: D6, entropy âm", "runs/2-3/tuning/batch2048-restart-1.84m-sharp-seed1", 1843200, "X", 0),
        ("D10: $\\gamma$ 0,95 từ 1,23M", "runs/2-3/tuning/cont-gamma95-from1.23m-1.84m-seed1", 1843200, "X", 0),
        ("D11: $\\gamma$ 0,95, nối ngắn", "runs/2-3/tuning/cont-gamma95-2.15m-seed1", 2150400, "C", 0),
        ("đối chứng: $\\gamma$ 0,9 nối (đối chứng)", "runs/2-3/tuning/cont-control-2.46m-seed1", 2457600, "C", 0),
        ("D12: $\\gamma$ 0,97 nối", "runs/2-3/tuning/cont-gamma97-2.46m-seed1", 2457600, "X", 0),
        ("D8: $\\gamma$ 0,95 nối", "runs/2-3/tuning/cont-gamma95-2.46m-seed1", 2457600, "C", 0),
        ("+ entropy −0,004, nộp", "runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1", 2457600, "S", 0),
    ]),
}
# Nhánh LTD (1-1): bước, tỉ lệ chạm cờ theo lệnh của đề (20 lượt seed 2026), đọc từ origin/LTD:docs/results/*.json.
LTD = [(0.5, 0.00, "CNN nhỏ"), (0.3, 0.05, None), (0.7, 0.05, None), (1.0, 0.00, None),
       (1.0, 0.30, "cấu hình mới"), (2.0, 0.75, "cấu hình mới")]
GROUP = {"O": (GRAY, "o", "cấu hình cũ O"), "X": (ORANGE, "o", "thử, bị loại"), "C": (AQUA, "o", "đối chứng / ứng viên"),
         "S": (BLUE, "*", "mạng nộp")}


def fig_teaser():
    """Hình 1: điểm chấm của mọi lượt theo số bước (3 màn) và mạng 8 màn theo từng màn."""
    fig = plt.figure(figsize=(7.05, 1.72))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.32)
    for k, lv in enumerate(["1-1", "4-1", "2-3"]):
        ax = fig.add_subplot(gs[k])
        seen = set()
        for label, run, step, g, off in ONE[lv]["runs"]:
            y = y_at(run, step)
            color, m, name = GROUP[g]
            ax.plot((step - off) / 1e6, y, m, color=color, markersize=9 if g == "S" else 4.2,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=4 if g == "S" else 3,
                    label=name if name not in seen else None)
            seen.add(name)
        if lv == "1-1":
            for i, (s, r, _) in enumerate(LTD):
                ax.plot(s, r, "D", color="white", markeredgecolor=INK2, markersize=3.6, markeredgewidth=0.8,
                        zorder=2, label="cấu hình B0, 20 lượt" if i == 0 else None)
        ax.axhline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(0, {"1-1": 2.15, "4-1": 1.4, "2-3": 3.1}[lv])
        ax.xaxis.set_major_formatter(fmt_m)
        ax.yaxis.set_major_formatter(lambda v, _: vn(v))
        ax.set_xlabel("bước tác tử (triệu)")
        ax.set_title(f"({'abc'[k]}) Màn {lv}")
        style(ax)
        if k == 0:
            ax.set_ylabel("tỉ lệ chạm cờ khi chấm")
            hs, ls = ax.get_legend_handles_labels()
            fig.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=5, fontsize=6.6,
                       handletextpad=0.3, columnspacing=1.4, markerscale=0.9)
    # (d) mạng nhiều màn
    ax = fig.add_subplot(gs[3])
    old, nine, branch = final_rates()
    levels = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "2-1"]
    for i, lv in enumerate(levels):
        for rates, color, m, lab in [(old, GRAY, "o", "8 màn đầu: 6/8"), (branch, BLUE, "D", "nhánh từ 4M: 8/8")]:
            if lv in rates:
                ax.plot(i, rates[lv], m, color=color, markersize=4.4 if m == "o" else 4.0, markeredgecolor="white",
                        markeredgewidth=0.5, zorder=3 if m == "D" else 2, label=lab if i == 0 else None)
    ax.axhline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels, fontsize=6.4)
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(lambda v, _: vn(v))
    ax.set_title("(d) Một mạng nhiều màn, 200 lượt")
    ax.annotate("2-1 bị thay\nbằng 1-4", (8, old["2-1"]), xytext=(5.6, 0.28), fontsize=6.1, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6))
    style(ax)
    ax.legend(loc="lower left", fontsize=6.1, handletextpad=0.2, labelspacing=0.2, borderaxespad=0.0)
    save(fig, "teaser")


# ---------------------------------------------------------------------------------------------------------------
SUBMITTED = [("1-1", BLUE, [("runs/1-1/confirm/c1-e0-f1-g0-seed4", 1.0)]),
             ("4-1", ORANGE, [("runs/4-1/tuning/fast-819k", 1.0)]),
             ("2-3", AQUA, [("runs/2-3/tuning/batch2048-restart-1.84m-seed1", 1.0),
                            ("runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1", 2.0)])]


def fig_curves():
    """Đường cong học (đề yêu cầu): lợi tức, x, chạm cờ, entropy, approxKL, tỉ lệ cắt của ba mạng nộp."""
    panels = [("ep_return", "(a) Lợi tức của lượt"), ("x_pos", "(b) x cuối lượt"),
              ("flag_rate", "(c) Tỉ lệ chạm cờ lúc học"), ("entropy", "(d) Entropy (nat)"),
              ("approx_kl", "(e) approxKL mỗi lần cập nhật"), ("clipfrac", "(f) Tỉ lệ cắt")]
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 2.6))
    for (key, title), ax in zip(panels, axes.flat):
        for level, color, parts in SUBMITTED:
            xs, ys = [], []
            for run, scale in parts:
                rows = read(run)
                per_level = key in ("ep_return", "x_pos", "flag_rate")
                y = col(rows, f"{key}_{level}" if per_level else key)
                x = col(rows, "global_step") / 1e6
                if key == "ep_return":
                    y = y * scale
                if per_level:
                    keep = col(rows, f"episodes_{level}") >= 30
                    x, y = x[keep], y[keep]
                else:
                    n = max(1, round(40960 / (int(rows[1]["global_step"]) - int(rows[0]["global_step"]))))
                    y = smooth(y, n)
                xs.append(x)
                ys.append(y)
            ax.plot(np.concatenate(xs), np.concatenate(ys), color=color, linewidth=1.1, label=level)
        if key == "approx_kl":
            ax.axhline(0.02, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
            ax.text(2.55, 0.0215, "KL$^\\star$ = 0,02", color=INK2, fontsize=6.2, ha="right", va="bottom")
            ax.set_ylim(0, 0.05)
        if key == "flag_rate":
            ax.axhline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.axvline(1.8432, color=GRID, linewidth=0.8, linestyle=(0, (1, 2)))
        ax.set_title(title)
        ax.set_xlim(0, 2.55)
        ax.xaxis.set_major_formatter(fmt_m)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("bước tác tử (triệu)")
    axes[0, 0].legend(loc="lower right", handlelength=1.4)
    fig.tight_layout(pad=0.3, h_pad=0.7, w_pad=0.8)
    save(fig, "curves")


# ---------------------------------------------------------------------------------------------------------------
# Hình riêng cho từng màn: (a) điểm chấm theo checkpoint của các lượt chính; (b) bản đồ + số lượt chết theo vùng 256
# điểm ảnh ở từng checkpoint của đường dẫn tới mạng nộp.
LEVEL_FIG = {
    "1-1": dict(curves=[("cơ sở O", "runs/1-1/run-1", GRAY, "-", 0),
                        ("cơ sở O, lịch 0,61M", "runs/1-1/tuning/a0-b0-c0-d0", GRAY, (0, (2, 1.5)), 0),
                        ("+ $\\gamma$ 0,97", "runs/1-1/tuning/a0-b1-c0-d1", ORANGE, "-", 0),
                        ("của chúng tôi", "runs/1-1/confirm/c1-e0-f1-g0-seed4", BLUE, "-", 0)],
                rows=[("runs/1-1/confirm/c1-e0-f1-g0-seed4", s) for s in (102400, 204800, 307200, 409600, 512000, 614400)]
                + [("runs/1-1/run-1", 1200128)], old_label="cơ sở, 1,2M", xlim=2.1, ltd=True),
    "4-1": dict(curves=[("cơ sở O", "runs/4-1/from-scratch", GRAY, "-", 0),
                        ("cơ sở O, chuyển giao", "runs/4-1/transfer", ORANGE, "-", 1200128),
                        ("của chúng tôi, trần 4e-4", "runs/4-1/tuning/best-seed1", AQUA, "-", 0),
                        ("của chúng tôi", "runs/4-1/tuning/fast-819k", BLUE, "-", 0)],
                rows=[("runs/4-1/tuning/fast-819k", s) for s in (204800, 307200, 409600, 512000, 614400, 819200)]
                + [("runs/4-1/from-scratch", 1200128)], old_label="cơ sở, 1,2M", xlim=1.33, ltd=False),
    "2-3": dict(curves=[("cơ sở O", "runs/2-3/from-scratch-3m", GRAY, "-", 0),
                        ("cấu hình của 1-1", "runs/2-3/tuning/best-seed1", ORANGE, "-", 0),
                        ("+ bắt đầu lại", "runs/2-3/tuning/batch2048-restart-1.84m-seed1", BLUE, "-", 0)],
                extra=[("+ $\\gamma$ 0,95", "runs/2-3/tuning/cont-gamma95-2.46m-seed1", 2457600, AQUA, "D"),
                       ("+ entropy −0,004", "runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1", 2457600, BLUE, "*"),
                       ("đối chứng: $\\gamma$ 0,9", "runs/2-3/tuning/cont-control-2.46m-seed1", 2457600, GRAY, "s")],
                rows=[("runs/2-3/tuning/batch2048-restart-1.84m-seed1", s) for s in (409600, 819200, 1228800, 1638400,
                                                                                     1843200)]
                + [("runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1", 2457600), ("runs/2-3/from-scratch-3m", 2801664)],
                old_label="cơ sở, 2,8M", xlim=3.05, ltd=False),
}
BIN = 256


def steepest(points):
    """Cặp checkpoint liên tiếp có điểm chấm tăng nhiều nhất."""
    best = None
    for (s0, r0), (s1, r1) in zip(points, points[1:]):
        if best is None or r1 - r0 > best[2]:
            best = (s0, s1, r1 - r0)
    return best


def fig_level(lv):
    cfg = LEVEL_FIG[lv]
    flag = ONE[lv]["flag"]
    fig = plt.figure(figsize=(7.05, 1.98))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.75], wspace=0.13)
    # (a) điểm chấm theo checkpoint
    a = fig.add_subplot(gs[0])
    sub_pts = None
    for label, run, color, ls, off in cfg["curves"]:
        pts = [(s - off, r) for s, r in evals(run)]
        a.plot([p[0] / 1e6 for p in pts], [p[1] for p in pts], linestyle=ls, marker="o", color=color,
               linewidth=1.1 if color == BLUE else 0.9, markersize=2.6, markeredgewidth=0, label=label)
        if color == BLUE:
            sub_pts = pts
    for label, run, step, color, m in cfg.get("extra", []):
        a.plot(step / 1e6, y_at(run, step), m, color=color, markersize=8 if m == "*" else 3.8, markeredgecolor="white",
               markeredgewidth=0.5, label=label, zorder=4)
    if cfg["ltd"]:
        for i, (s, r, _) in enumerate(LTD[1:]):
            a.plot(s, r, "D", color="white", markeredgecolor=INK2, markersize=3.4, markeredgewidth=0.8,
                   label="cấu hình B0, 20 lượt" if i == 0 else None, zorder=3)
    s0, s1, d = steepest(sub_pts)
    a.axvspan(s0 / 1e6, s1 / 1e6, color=BLUE, alpha=0.10, linewidth=0)
    a.text((s0 + s1) / 2e6, 1.0, f"+{vn(d, 2)}", color=INK2, fontsize=6.4, ha="center", va="bottom")
    a.axhline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
    a.set_ylim(-0.03, 1.08)
    a.set_xlim(0, cfg["xlim"])
    a.xaxis.set_major_formatter(fmt_m)
    a.yaxis.set_major_formatter(lambda v, _: vn(v))
    a.set_xlabel("bước tác tử (triệu)")
    a.set_title("(a) Chạm cờ khi chấm")
    a.set_ylabel("100 lượt, seed 7")
    style(a)
    a.legend(loc="center right" if cfg["ltd"] else "lower right", fontsize=5.9, handlelength=1.5,
             labelspacing=0.15, borderaxespad=0.0)

    # (b) bản đồ + bảng nhiệt chỗ chết
    sub = gs[1].subgridspec(2, 1, height_ratios=[0.62, 1.0], hspace=0.04)
    m = fig.add_subplot(sub[0])
    img = plt.imread(OUT / f"map-{lv}.png")
    m.imshow(img, aspect="auto", extent=(0, img.shape[1], 0, 1), interpolation="nearest")
    m.set_xlim(0, flag + 64)
    m.set_xticks([])
    m.set_yticks([])
    for s in m.spines.values():
        s.set_visible(False)
    m.set_title(f"(b) Màn {lv}: số lượt chết theo vùng, ở từng checkpoint")
    h = fig.add_subplot(sub[1])
    nb = int(np.ceil(flag / BIN))
    grid, labels = [], []
    for run, step in cfg["rows"]:
        xs = xs_at(run, step)
        dead = [x for x in xs if x < flag]
        c = np.bincount(np.minimum(np.array(dead, dtype=int) // BIN, nb - 1), minlength=nb) if dead else np.zeros(nb)
        grid.append(c)
        tag = cfg["old_label"] if (run, step) == cfg["rows"][-1] else f"{fmt_m(round(step / 1e6, 2))}M"
        labels.append(f"{tag} · cờ {100 - len(dead)}")
    grid = np.array(grid, dtype=float)
    vmax = max(20.0, grid.max())
    h.imshow(grid, aspect="auto", cmap=SEQ, vmin=0, vmax=vmax, extent=(0, nb * BIN, len(grid), 0),
             interpolation="nearest")
    for i in range(len(grid)):
        for j in range(nb):
            v = int(grid[i, j])
            if v >= 3:
                h.text(j * BIN + BIN / 2, i + 0.5, str(v), ha="center", va="center", fontsize=5.6, clip_on=True,
                       color="white" if v > 0.45 * vmax else INK)
    h.axhline(len(grid) - 1, color="white", linewidth=1.4)
    h.set_yticks(np.arange(len(grid)) + 0.5)
    h.set_yticklabels(labels, fontsize=5.8)
    h.yaxis.tick_right()
    h.set_xlim(0, flag + 64)
    h.set_xticks(range(0, flag + 1, 512))
    h.tick_params(labelsize=6)
    h.set_xlabel("x trong màn (điểm ảnh); số trong ô: lượt chết / 100, chỉ ghi khi $\\geq$ 3")
    for s in h.spines.values():
        s.set_visible(False)
    save(fig, f"level-{lv}")
    return s0, s1, d


# ---------------------------------------------------------------------------------------------------------------
OLD8 = "runs/8-levels/from-scratch-10m"
NINE = "runs/more-levels/nine-from-scratch"
BRANCH = "runs/more-levels/eight-from-old-4m"


def _deaths_rate(path):
    eps = json.load(open(ROOT / path, encoding="utf-8"))
    return sum(e["cause"] == "flag" for e in eps) / len(eps)


def _eval_rate(path):
    return json.load(open(ROOT / path, encoding="utf-8"))["flag_rate"]


def final_rates():
    old = {lv: np.mean([_deaths_rate(f"{OLD8}/eval/step-009998336-100ep-seed{s}/deaths-{lv}/deaths.json")
                        for s in (7, 11)]) for lv in ["1-1", "2-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]}
    nine = {lv: np.mean([_eval_rate(f"{NINE}/eval/100-seed{s}_009999360_{lv}.json") for s in (7, 11)])
            for lv in ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "7-1"]}
    branch = {lv: np.mean([_eval_rate(f"{BRANCH}/eval/100-seed{s}_009998336_{lv}.json") for s in (7, 11)])
              for lv in ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4"]}
    return old, nine, branch


def fig_multi():
    fig = plt.figure(figsize=(7.05, 1.88))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.3)
    # (a) mạng hai màn so với mạng một màn cùng họ cấu hình O, theo bước riêng của từng màn
    a = fig.add_subplot(gs[0])
    joint = read("runs/1-1+4-1/from-scratch")
    for lv, color, single in [("1-1", BLUE, "runs/1-1/run-1"), ("4-1", ORANGE, "runs/4-1/from-scratch")]:
        x = col(joint, "global_step") / 2e6
        y = col(joint, f"flag_rate_{lv}")
        keep = col(joint, f"episodes_{lv}") >= 30
        a.plot(x[keep], smooth(y[keep], 5), color=color, linewidth=1.1, label=f"{lv}, mạng 2 màn")
        rows = read(single)
        a.plot(col(rows, "global_step") / 1e6, smooth(col(rows, "flag_rate"), 5), color=color, linewidth=0.9,
               linestyle=(0, (2, 1.5)), label=f"{lv}, mạng 1 màn")
    a.axhline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
    a.set_xlim(0, 1.5)
    a.set_ylim(0, 1.02)
    a.xaxis.set_major_formatter(fmt_m)
    a.yaxis.set_major_formatter(lambda v, _: vn(v))
    a.set_xlabel("bước riêng của màn (triệu)")
    a.set_title("(a) Mạng 2 màn, lúc học")
    style(a)
    a.legend(loc="lower right", fontsize=5.9, handlelength=1.6, labelspacing=0.15, borderaxespad=0.0)

    # (b) điểm chấm cuối theo màn của ba mạng nhiều màn
    b = fig.add_subplot(gs[1])
    old, nine, branch = final_rates()
    levels = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "2-1", "7-1"]
    nets = [("8 màn đầu (6/8)", old, GRAY, "o"), ("9 màn (6/9)", nine, YELLOW, "s"),
            ("nhánh từ 4M (8/8)", branch, BLUE, "D")]
    for i, lv in enumerate(levels):
        for k, (label, rates, color, mk) in enumerate(nets):
            if lv in rates:
                b.plot(i + (k - 1) * 0.18, rates[lv], mk, color=color, markersize=3.9, markeredgecolor="white",
                       markeredgewidth=0.4, label=label if lv == "1-1" else None, zorder=3 if mk == "D" else 2)
    b.axhline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
    b.set_xticks(range(len(levels)))
    b.set_xticklabels(levels, fontsize=6.2)
    b.set_ylim(-0.03, 1.03)
    b.yaxis.set_major_formatter(lambda v, _: vn(v))
    b.set_title("(b) Khi chấm, 200 lượt")
    style(b)
    b.legend(loc="lower left", fontsize=5.9, handletextpad=0.2, labelspacing=0.15, borderaxespad=0.0)

    # (c) 2-1 ở lượt 8 màn đầu: chạm cờ và số lượt đứng trước tường x 3026 tới hết giờ
    c = fig.add_subplot(gs[2])
    pts = []
    for d in sorted(glob.glob(str(ROOT / OLD8 / "eval" / "step-*-100ep-seed7" / "deaths-2-1" / "deaths.json"))):
        step = int(re.search(r"step-(\d{9})", d).group(1))
        eps = json.load(open(d, encoding="utf-8"))
        flags = sum(e["cause"] == "flag" for e in eps)
        wall = sum(e["cause"] != "flag" and 2978 <= e["x_pos"] <= 3099 for e in eps)
        pts.append((step / 1e6, flags, wall))
    pts = [p for p in pts if p[0] >= 6.0]
    xs = [p[0] for p in pts]
    c.plot(xs, [p[1] for p in pts], "-o", color=BLUE, linewidth=1.1, markersize=3.2, markeredgewidth=0,
           label="chạm cờ")
    c.plot(xs, [p[2] for p in pts], "-s", color=ORANGE, linewidth=1.1, markersize=3.0, markeredgewidth=0,
           label="đứng trước tường tới hết giờ")
    for x, f, w in pts:
        if f >= 20:
            c.text(x, f + 3, str(f), fontsize=6.2, color=INK2, ha="center")
        if w >= 50:
            c.text(x - 0.05, w + 3, str(w), fontsize=6.2, color=INK2, ha="right")
    c.set_ylim(0, 85)
    c.set_xlim(5.9, 10.2)
    c.xaxis.set_major_formatter(fmt_m)
    c.set_xlabel("bước tác tử (triệu)")
    c.set_ylabel("số lượt / 100")
    c.set_title("(c) 2-1 ở mạng 8 màn đầu")
    style(c)
    c.legend(loc="upper left", fontsize=5.9, handlelength=1.6, labelspacing=0.15, borderaxespad=0.0)
    save(fig, "multi")
    return pts


# ---------------------------------------------------------------------------------------------------------------
FLAGX = {"1-1": 3161, "3-1": 3193, "3-2": 3337, "4-1": 3593, "5-1": 3177, "5-2": 3193, "6-1": 2969, "1-4": 2244,
         "2-1": 3193}


def deaths_8(lv):
    """x cuối của các lượt hỏng khi chấm 200 lượt (seed 7 + 11) ở checkpoint cuối: (lượt đầu 8a, nhánh 8b)."""
    a = b = None
    if lv != "1-4":
        a = [e["x_pos"] for s in (7, 11)
             for e in json.load(open(ROOT / f"{OLD8}/eval/step-009998336-100ep-seed{s}/deaths-{lv}/deaths.json",
                                     encoding="utf-8")) if e["cause"] != "flag"]
    if lv != "2-1":
        b = [x for s in (7, 11) for x in json.load(open(ROOT / f"{BRANCH}/eval/100-seed{s}_009998336_{lv}.json",
                                                        encoding="utf-8"))["x_pos"] if x < FLAGX[lv] - 10]
    return a, b


def fig_eight_deaths():
    """Chỗ chết của hai mạng tám màn, mỗi màn một ô: bản đồ và số lượt hỏng theo vùng 128 điểm ảnh."""
    levels = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "2-1"]
    fig = plt.figure(figsize=(7.05, 4.6))
    gs = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.2)
    for k, lv in enumerate(levels):
        flag = FLAGX[lv]
        sub = gs[k // 3, k % 3].subgridspec(2, 1, height_ratios=[0.55, 1.0], hspace=0.03)
        m = fig.add_subplot(sub[0])
        img = plt.imread(OUT / f"map-{lv}.png")
        m.imshow(img, aspect="auto", extent=(0, img.shape[1], 0, 1), interpolation="nearest")
        m.set_xlim(0, flag + 64)
        m.set_xticks([])
        m.set_yticks([])
        for s in m.spines.values():
            s.set_visible(False)
        a, b = deaths_8(lv)
        parts = []
        if a is not None:
            parts.append(f"đầu {len(a)}")
        if b is not None:
            parts.append(f"nhánh {len(b)}")
        m.set_title(f"{lv} · hỏng /200: " + ", ".join(parts), fontsize=7.0)
        h = fig.add_subplot(sub[1])
        bins = np.arange(0, flag + 128, 128)
        top = 1
        if b is not None:
            cb, _ = np.histogram(b, bins)
            h.bar(bins[:-1] + 64, cb, width=118, color=BLUE, linewidth=0)
            top = max(top, cb.max())
        if a is not None:
            ca, _ = np.histogram(a, bins)
            h.bar(bins[:-1] + 64, -ca, width=118, color=GRAY, linewidth=0)
            top = max(top, ca.max())
        h.axhline(0, color=MUTED, linewidth=0.5)
        lim = max(4, top) * 1.08
        h.set_ylim(-lim, lim)
        h.set_xlim(0, flag + 64)
        h.set_xticks(range(0, flag + 1, 1000))
        h.tick_params(labelsize=6)
        h.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
        h.set_yticks([-int(lim // 1), 0, int(lim // 1)] if lim >= 2 else [0])
        for s in ("top", "right"):
            h.spines[s].set_visible(False)
        h.grid(axis="y", color=GRID, linewidth=0.4)
        h.set_axisbelow(True)
    fig.text(0.5, 0.005, "x trong màn (điểm ảnh). Cột xanh phía trên: nhánh từ 4M (8/8). Cột xám phía dưới: lượt "
             "tám màn đầu (6/8). Mỗi cột là số lượt hỏng trong vùng 128 điểm ảnh.", ha="center", fontsize=6.8,
             color=INK2)
    save(fig, "eight-deaths")


def fig_branch():
    """Chạm cờ lúc học của các màn khó trong nhánh từ 4M, so với lượt tám màn đầu ở cùng bước tổng."""
    fig, c = plt.subplots(figsize=(3.4, 2.05))
    rb, ro = read(BRANCH), read(OLD8)
    for lv, color in [("3-1", PURPLE), ("5-1", AQUA), ("5-2", BLUE), ("1-4", YELLOW)]:
        for rows, ls, lw, lab in [(ro, (0, (2, 1.5)), 0.8, None), (rb, "-", 1.2, lv)]:
            if f"flag_rate_{lv}" not in rows[0]:
                continue
            x = col(rows, "global_step") / 1e6
            y = col(rows, f"flag_rate_{lv}")
            keep = (x >= 4.0) & (col(rows, f"episodes_{lv}") >= 30)
            c.plot(x[keep], smooth(y[keep], 25), color=color, linewidth=lw, linestyle=ls, label=lab)
    for s in (4.5, 5.5, 6.5, 8.0):
        c.axvline(s, color=GRID, linewidth=0.8, linestyle=(0, (1, 2)))
    c.axhline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
    c.set_xlim(4.0, 10.0)
    c.set_ylim(0, 1.0)
    c.xaxis.set_major_formatter(fmt_m)
    c.yaxis.set_major_formatter(lambda v, _: vn(v))
    c.set_xlabel("bước tác tử (triệu)")
    c.set_title("Chạm cờ lúc học, nhánh từ 4M")
    style(c)
    c.legend(loc="lower right", fontsize=6.2, ncol=2, handlelength=1.4, columnspacing=0.8, borderaxespad=0.0)
    save(fig, "branch")


def fig_wall_frames():
    """Bốn khung hình từ video lượt 0 (100 lượt seed 7) của mạng 8 màn đầu, checkpoint cuối, màn 2-1."""
    frames = [(1250, "(a) bước 284: bay qua lò xo"), (1400, "(b) bước 321: nhảy sát tường"),
              (6000, "(c) bước 1.471: vẫn đứng ở x 3026"), (8080, "(d) hết giờ sau 1.976 bước")]
    fig, axes = plt.subplots(1, 4, figsize=(7.05, 1.95))
    for ax, (n, title) in zip(axes, frames):
        ax.imshow(plt.imread(OUT / f"wall-frame-{n}.png"), interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=7.2, fontweight="normal")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.9, bottom=0.0, wspace=0.03)
    save(fig, "wall-frames")


# ---------------------------------------------------------------------------------------------------------------
# Hình mới cho bản viết theo skill bestpaper-writing.
SCRATCH8 = "runs/more-levels/eight-from-scratch"


def _pit_pass(xs, flags):
    """Hố sau đám bọ đen của 5-2 (x 2.336–2.495): (số lượt qua, số lượt tới)."""
    reach = [(x, f) for x, f in zip(xs, flags) if f or x >= 2336]
    passed = [1 for x, f in reach if f or x >= 2496]
    return len(passed), len(reach)


def _pit_profile(path):
    p = ROOT / path
    if not p.exists():
        return None
    eps = json.load(open(p, encoding="utf-8"))["episodes"]
    return _pit_pass([e["x_end"] for e in eps], [e["flag"] for e in eps])


def pit_series():
    out = {}
    for name, run in [("8a", OLD8), ("8s", SCRATCH8)]:
        pts = []
        for tag, m in [("002002944", 2.0), ("003002368", 3.0), ("004001792", 4.0)]:
            r = _pit_profile(f"{run}/eval/profile-early/5-2-{tag}-seed7.json")
            if r and r[1] >= 5:
                pts.append((m, r[0], r[1]))
        r = _pit_profile(f"{run}/eval/profile-6m5/5-2-seed7.json")
        if r:
            pts.append((6.5, r[0], r[1]))
        if name == "8a":
            eps = sum((json.load(open(ROOT / f"{OLD8}/eval/step-009998336-100ep-seed{s}/deaths-5-2/deaths.json",
                                      encoding="utf-8")) for s in (7, 11)), [])
            p, n = _pit_pass([e["x_pos"] for e in eps], [e["cause"] == "flag" for e in eps])
            pts.append((10.0, p, n))
        out[name] = pts
    xs = sum((json.load(open(ROOT / f"{BRANCH}/eval/100-seed{s}_009998336_5-2.json", encoding="utf-8"))["x_pos"]
              for s in (7, 11)), [])
    p, n = _pit_pass(xs, [x >= 3193 for x in xs])
    out["8b"] = [(10.0, p, n)]
    return out


def fig_diagnosis():
    """Hình 1: thêm bước không sửa chỗ khó; đưa dữ liệu đúng chỗ thì sửa."""
    fig = plt.figure(figsize=(7.05, 2.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.1], wspace=0.3)
    # (a) 2-3
    a = fig.add_subplot(gs[0])
    series = [("cơ sở O", "runs/2-3/from-scratch-3m", GRAY, 1.0),
              ("cấu hình của 1-1", "runs/2-3/tuning/best-seed1", ORANGE, 0.9),
              ("+ bắt đầu lại", "runs/2-3/tuning/batch2048-restart-1.84m-seed1", BLUE, 1.3)]
    for label, run, color, lw in series:
        pts = evals(run)
        a.plot([p[0] / 1e6 for p in pts], [p[1] for p in pts], "-", color=color, lw=lw, marker="o", ms=2.2,
               mew=0, label=label)
    d2 = [p for p in evals("runs/2-3/from-scratch-3m") if p[0] >= 2.05e6]
    a.axvspan(d2[0][0] / 1e6, d2[-1][0] / 1e6, color=GRAY, alpha=0.08, lw=0)
    a.text(2.55, 0.08, "10 checkpoint cuối\nphẳng (p = 0,77)", fontsize=5.4, color=GRAY, ha="center")
    a.plot(2.4576, y_at("runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1", 2457600), "*", color=BLUE, ms=8.5,
           mec="white", mew=0.5, zorder=5, label="+ γ 0,95, entropy âm")
    a.axhline(0.8, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    a.set_xlim(0, 3.1)
    a.set_ylim(0, 1.0)
    a.xaxis.set_major_formatter(fmt_m)
    a.yaxis.set_major_formatter(lambda v, _: vn(v))
    a.set_xlabel("bước tác tử (triệu)")
    a.set_ylabel("chạm cờ khi chấm")
    a.set_title("(a) 2-3: thêm bước hay đổi chỗ")
    style(a)
    a.legend(loc="upper left", fontsize=5.4, handlelength=1.4, labelspacing=0.15, borderaxespad=0.0)
    # (b) 5-2
    b = fig.add_subplot(gs[1])
    ps = pit_series()
    for name, color, label in [("8a", GRAY, "lượt A"), ("8s", ORANGE, "lượt B (học lại)")]:
        pts = ps[name]
        b.plot([p[0] for p in pts], [p[1] / p[2] for p in pts], "-o", color=color, lw=1.1, ms=3, mew=0, label=label)
    p = ps["8b"][0]
    b.plot(p[0], p[1] / p[2], "D", color=BLUE, ms=4.5, mec="white", mew=0.5, zorder=5, label="nhánh từ A ở 4M")
    b.annotate("0 lần qua dù nhận\nkhoảng 1,19M bước riêng", (4.0, 0.0), xytext=(2.1, 0.16), fontsize=5.4,
               color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    b.set_xlim(1.5, 10.5)
    b.set_ylim(-0.04, 1.05)
    b.set_xticks([2, 3, 4, 6.5, 10])
    b.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    b.set_xlabel("bước tác tử (triệu)")
    b.set_ylabel("qua hố / lượt tới hố")
    b.set_title("(b) 5-2: lần đầu gặp hố")
    style(b)
    b.legend(loc="center right", fontsize=5.6, handlelength=1.4, labelspacing=0.15, borderaxespad=0.0)
    # (c) tám màn
    c = fig.add_subplot(gs[2])
    old, nine, branch = final_rates()
    levels = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "2-1/1-4"]
    for i, lv in enumerate(levels):
        o = old["2-1"] if lv == "2-1/1-4" else old[lv]
        bb = branch["1-4"] if lv == "2-1/1-4" else branch[lv]
        c.plot([i, i], [o, bb], color=GRID, lw=1.2, zorder=1)
        c.plot(i, o, "o", color=GRAY, ms=4, mec="white", mew=0.4, zorder=2, label="lượt A: 6/8" if i == 0 else None)
        c.plot(i, bb, "D", color=BLUE, ms=4, mec="white", mew=0.4, zorder=3, label="nhánh từ A ở 4M: 8/8" if i == 0 else None)
    c.axhline(0.8, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    c.set_xticks(range(len(levels)))
    c.set_xticklabels([lv.replace("/", "\n") for lv in levels], fontsize=5.4)
    c.set_ylim(-0.03, 1.05)
    c.yaxis.set_major_formatter(lambda v, _: vn(v))
    c.set_title("(c) Một mạng, 200 lượt mỗi màn")
    style(c)
    c.legend(loc="lower left", fontsize=5.6, handletextpad=0.2, labelspacing=0.15, borderaxespad=0.0)
    save(fig, "diagnosis")
    return ps


def fig_multi_bp():
    """Hình cuối: (a) 2 màn so với 1 màn; (b) bức tường 2-1; (c) các màn khó trong nhánh 8b."""
    fig = plt.figure(figsize=(7.05, 1.9))
    gs = fig.add_gridspec(1, 3, wspace=0.3)
    a = fig.add_subplot(gs[0])
    joint = read("runs/1-1+4-1/from-scratch")
    for lv, color, single in [("1-1", BLUE, "runs/1-1/run-1"), ("4-1", AQUA, "runs/4-1/from-scratch")]:
        x = col(joint, "global_step") / 2e6
        y = col(joint, f"flag_rate_{lv}")
        keep = col(joint, f"episodes_{lv}") >= 30
        a.plot(x[keep], smooth(y[keep], 5), color=color, lw=1.1, label=f"{lv}, mạng 2 màn")
        rows = read(single)
        a.plot(col(rows, "global_step") / 1e6, smooth(col(rows, "flag_rate"), 5), color=color, lw=0.9,
               ls=(0, (2, 1.5)), label=f"{lv}, mạng 1 màn")
    a.axhline(0.8, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    a.set_xlim(0, 1.5)
    a.set_ylim(0, 1.02)
    a.xaxis.set_major_formatter(fmt_m)
    a.yaxis.set_major_formatter(lambda v, _: vn(v))
    a.set_xlabel("bước riêng của màn (triệu)")
    a.set_title("(a) Trộn hai màn, lúc học")
    style(a)
    a.legend(loc="lower right", fontsize=5.6, handlelength=1.6, labelspacing=0.15, borderaxespad=0.0)
    b = fig.add_subplot(gs[1])
    pts = []
    for d in sorted(glob.glob(str(ROOT / OLD8 / "eval" / "step-*-100ep-seed7" / "deaths-2-1" / "deaths.json"))):
        step = int(re.search(r"step-(\d{9})", d).group(1))
        eps = json.load(open(d, encoding="utf-8"))
        pts.append((step / 1e6, sum(e["cause"] == "flag" for e in eps),
                    sum(e["cause"] != "flag" and 2978 <= e["x_pos"] <= 3099 for e in eps)))
    pts = [p for p in pts if p[0] >= 6.0]
    b.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=BLUE, lw=1.1, ms=3, mew=0, label="chạm cờ")
    b.plot([p[0] for p in pts], [p[2] for p in pts], "-s", color=GRAY, lw=1.1, ms=2.8, mew=0,
           label="đứng trước tường tới hết giờ")
    for x, f, w in pts:
        if f >= 20:
            b.text(x, f + 3, str(f), fontsize=5.8, color=INK2, ha="center")
        if w >= 50:
            b.text(x - 0.06, w + 3, str(w), fontsize=5.8, color=INK2, ha="right")
    b.set_ylim(0, 85)
    b.set_xlim(5.9, 10.2)
    b.xaxis.set_major_formatter(fmt_m)
    b.set_xlabel("bước tác tử (triệu)")
    b.set_ylabel("số lượt / 100")
    b.set_title("(b) 2-1 trong lượt A")
    style(b)
    b.legend(loc="upper left", fontsize=5.6, handlelength=1.6, labelspacing=0.15, borderaxespad=0.0)
    c = fig.add_subplot(gs[2])
    rb, ro = read(BRANCH), read(OLD8)
    for lv, color in [("3-1", PURPLE), ("5-1", AQUA), ("5-2", BLUE), ("1-4", YELLOW)]:
        for rows, ls, lw, lab in [(ro, (0, (2, 1.5)), 0.8, None), (rb, "-", 1.2, lv)]:
            if f"flag_rate_{lv}" not in rows[0]:
                continue
            x = col(rows, "global_step") / 1e6
            y = col(rows, f"flag_rate_{lv}")
            keep = (x >= 4.0) & (col(rows, f"episodes_{lv}") >= 30)
            c.plot(x[keep], smooth(y[keep], 25), color=color, lw=lw, ls=ls, label=lab)
    for s_ in (4.5, 5.5, 6.5, 8.0):
        c.axvline(s_, color=GRID, lw=0.8, ls=(0, (1, 2)))
    c.axhline(0.8, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    c.set_xlim(4.0, 10.0)
    c.set_ylim(0, 1.0)
    c.xaxis.set_major_formatter(fmt_m)
    c.yaxis.set_major_formatter(lambda v, _: vn(v))
    c.set_xlabel("bước tác tử (triệu)")
    c.set_title("(c) Nhánh từ 4M, lúc học")
    style(c)
    c.legend(loc="lower right", fontsize=5.6, ncol=2, handlelength=1.4, columnspacing=0.8, borderaxespad=0.0)
    save(fig, "multi")
    return pts


if __name__ == "__main__":
    fig_curves()
    for lv in ("1-1", "4-1", "2-3"):
        print(lv, "tăng mạnh nhất giữa hai checkpoint:", fig_level(lv))
    print("hố 5-2:", fig_diagnosis())
    print("2-1:", fig_multi_bp())
