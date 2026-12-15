"""Hình cho báo cáo hai cột A4 (docs/report-v2). Chỉ đọc tệp của các lượt đã chạy, không huấn luyện, không chấm.

    source .venv/bin/activate && python docs/report-v2/make_figures.py   # ghi PDF + PNG vào docs/report-v2/figures/

Hình: curves (đường cong học), xhist (x cuối của lượt hỏng), gamma (ảnh hưởng của gamma).
Nguồn số của hình gamma: docs/reports/report-2-1.md (mục 110-126) và docs/optimize-1-1.md (mục 7.1).
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
MAPS = ROOT / "docs" / "report-rl" / "figures"

# Phông: TeX Gyre Heros nếu tìm thấy, không thì DejaVu Sans.
for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-*.otf"):
    font_manager.fontManager.addfont(f)
FONT = "TeX Gyre Heros" if any(f.name == "TeX Gyre Heros" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"

# Mỗi màn một màu (cùng bảng với docs/report-rl/make_figures.py), nhất quán ở mọi hình.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, INK2, MUTED, GRID = "#a3a198", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
LEVEL_COLOR = {"1-1": BLUE, "4-1": ORANGE, "2-3": AQUA}
plt.rcParams.update({
    "font.family": [FONT, "DejaVu Sans"], "font.size": 7, "mathtext.fontset": "dejavusans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "axes.linewidth": 0.5, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "axes.labelsize": 6.8, "axes.labelpad": 1.5,
    "axes.titlesize": 7, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "axes.titlepad": 3, "legend.frameon": False, "legend.fontsize": 6.3, "pdf.fonttype": 42,
    "axes.formatter.use_locale": False,
})


def vn(v, nd=1):
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{v:.{nd}f}".replace(".", ",")


def fmt_m(v, _=None):
    return f"{v:g}".replace(".", ",")


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def read(run):
    return list(csv.DictReader(open(ROOT / run / "progress.csv", encoding="utf-8")))


def col(rows, name):
    return np.array([float(r[name]) if r.get(name) not in (None, "") else np.nan for r in rows])


def smooth(y, n):
    if n <= 1:
        return y
    pad = np.concatenate([np.full(n - 1, y[0]), y])
    return np.convolve(pad, np.ones(n) / n, mode="valid")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("đã ghi", OUT / f"{name}.pdf")


# ---------------------------------------------------------------------------------------------------------------
# Hình 1: đường cong học của ba mạng nộp. (màn, thư mục, hệ số nhân ep_return). Chặng 2 của 2-3 có trọng số thưởng x0,5.
CURVES = [("1-1", [("runs/1-1/confirm/c1-e0-f1-g0-seed4", 1.0)]),
          ("4-1", [("runs/4-1/tuning/fast-819k", 1.0)]),
          ("2-3", [("runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1", 1.0),
                   ("runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1", 2.0)])]
STAGE2_AT = 1.8432


def fig_curves():
    panels = [("ep_return", "(a) Lợi tức"), ("x_pos", "(b) x cuối lượt"),
              ("flag_rate", "(c) Tỉ lệ chạm cờ lúc học"), ("entropy", "(d) Entropy (nat)"),
              ("approx_kl", "(e) approxKL"), ("clipfrac", "(f) Tỉ lệ cắt")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.32, hspace=0.62))
    for (key, title), ax in zip(panels, axes.flat):
        for level, parts in CURVES:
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
            ax.plot(np.concatenate(xs), np.concatenate(ys), color=LEVEL_COLOR[level], linewidth=1.0,
                    label=level)
        if key == "approx_kl":
            ax.axhline(0.02, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
            ax.set_ylim(0, 0.05)
        if key == "flag_rate":
            ax.axhline(0.8, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
            ax.set_ylim(-0.02, 1.02)
        ax.axvline(STAGE2_AT, color=MUTED, linewidth=0.6, linestyle=(0, (1, 2)))
        if key == "ep_return":
            ax.text(STAGE2_AT + 0.04, 0.02, "chặng 2", transform=ax.get_xaxis_transform(), color=INK2, fontsize=5.8,
                    ha="left", va="bottom")
        ax.set_title(title)
        ax.set_xlim(0, 2.46)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.xaxis.set_major_formatter(fmt_m)
        ax.yaxis.set_major_formatter(lambda v, _: fmt_m(v))
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("bước tác tử (triệu)")
    axes[0, 2].legend(loc="lower right", handlelength=1.2, borderaxespad=0.2, labelspacing=0.25)
    save(fig, "curves")


# ---------------------------------------------------------------------------------------------------------------
# Hình 2: x cuối của lượt hỏng.
def xs_of(paths):
    out = []
    for p in paths:
        out += json.load(open(ROOT / p, encoding="utf-8"))["x_pos"]
    return np.array(out, dtype=float)


def pool(run, step, evaldir):
    return ([f"{run}/eval/100-seed{s}_{step:09d}.json" for s in (7, 11)]
            + sorted(str(p.relative_to(ROOT)) for p in (ROOT / evaldir).glob("20-seed*.json") if p.name != "20-seed7.json"))  # 20-seed7 = 20 lượt đầu của 100-seed7


XHIST = {
    "1-1": dict(flag=3161, early=["runs/1-1/confirm/c1-e0-f1-g0-seed4/eval/100-seed7_000307200.json"], early_lab="0,31M",
                final=pool("runs/1-1/confirm/c1-e0-f1-g0-seed4", 614400, "runs/eval-seeds/1-1-new-seed4")),
    "4-1": dict(flag=3593, early=["runs/4-1/tuning/fast-819k/eval/100-seed7_000409600.json"], early_lab="0,41M",
                final=pool("runs/4-1/tuning/fast-819k", 819200, "runs/eval-seeds/4-1-fast-819k")),
    "2-3": dict(flag=3593,
                early=[f"runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1/eval/100-seed{s}_001843200.json"
                       for s in (7, 11)], early_lab="1,84M",
                final=pool("runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1", 2457600,
                           "runs/eval-seeds/2-3-ro-g95sharp-2.46m-seed1")),
}
BINW = 64


def fig_xhist():
    fig = plt.figure(figsize=(7.0, 2.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.07], hspace=0.04, wspace=0.28)
    for i, (lv, cfg) in enumerate(XHIST.items()):
        ax = fig.add_subplot(gs[0, i])
        flag = cfg["flag"]
        edges = np.arange(0, np.ceil(flag / BINW) * BINW + 1, BINW)
        res = {}
        for tag, paths in (("early", cfg["early"]), ("final", cfg["final"])):
            x = xs_of(paths)
            fail = x[x < flag - 5]
            h, _ = np.histogram(fail, bins=edges)
            res[tag] = (len(x), len(fail), h, fail)
            top = np.argsort(-h, kind="stable")[:3]
            print(f"{lv} {tag}: {len(fail)}/{len(x)} hỏng; top3 bin: "
                  + ", ".join(f"[{int(edges[j])},{int(edges[j] + BINW)}) = {int(h[j])}" for j in top))
        ne, fe, he, _ = res["early"]
        nf, ff, hf, xf = res["final"]
        ax.stairs(he, edges, fill=True, color=GRAY, alpha=0.45, linewidth=0)
        ax.stairs(he, edges, color=MUTED, linewidth=0.6)
        ax.stairs(hf, edges, fill=True, color=LEVEL_COLOR[lv], alpha=0.55, linewidth=0)
        ax.stairs(hf, edges, color=LEVEL_COLOR[lv], linewidth=0.9)
        ax.set_xlim(0, flag)
        ax.set_title(lv)
        ax.text(0.98, 0.97, f"{cfg['early_lab']}: {fe}/{ne} thất bại", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.2, color=INK2)
        ax.text(0.98, 0.87, f"nộp (▼): {ff}/{nf} thất bại", transform=ax.transAxes, ha="right", va="top", fontsize=6.2,
                color=LEVEL_COLOR[lv], fontweight="bold")
        ax.margins(y=0.0)
        ymax = max(he.max(), hf.max()) * 1.3
        # lượt thất bại của checkpoint nộp: mỗi lượt một tam giác dưới trục, để thấy rõ dù chỉ vài lượt
        ax.plot(xf, np.full(len(xf), -0.07 * ymax), 'v', ms=3.2, color=LEVEL_COLOR[lv], mec='white', mew=0.3,
                clip_on=False, zorder=4)
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_ylim(-0.13 * ymax, ymax)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4, min_n_ticks=2))
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= ymax])
        ax.yaxis.set_major_formatter(lambda v, _: fmt_m(v))
        if i == 0:
            ax.set_ylabel("số lượt thất bại")
        style(ax)
        # dải bản đồ màn dưới trục x
        mp = MAPS / f"map-{lv}.png"
        bx = fig.add_subplot(gs[1, i])
        if mp.exists():
            img = plt.imread(mp)
            bx.imshow(img, extent=[0, img.shape[1], 0, 1], aspect="auto")
            bx.set_xlim(0, flag)
        bx.set_yticks([])
        bx.xaxis.set_major_formatter(lambda v, _: fmt_m(v))
        bx.tick_params(axis="x", length=2, labelsize=6.3)
        for sp in bx.spines.values():
            sp.set_visible(False)
        bx.set_xlabel("x cuối lượt (điểm ảnh)")
    save(fig, "xhist")


# ---------------------------------------------------------------------------------------------------------------
# Hình 3: ảnh hưởng của gamma. Số lấy từ:
#  (a) docs/reports/report-2-1.md: chạm cờ trên 200 lượt chấm; γ 0,9 seed 1 và 2: 83 và 83; γ 0,97: 149 và 147.
#  (b) docs/optimize-1-1.md mục 7.1, cột Y (tỉ lệ chạm cờ 200 lượt, seed 7 + 11): đối chứng a0-b0-c0-d0 0,610;
#      a0-b1-c0-d1 (γ 0,97, thưởng x0,3, 16x256) 0,145.
GAMMA_A = {"0,9": [83, 83], "0,97": [149, 147]}
GAMMA_B = {"đối chứng\nγ 0,9": 0.610, "γ 0,97\n(thưởng ×0,3)": 0.145}


def fig_gamma():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.5), gridspec_kw=dict(wspace=0.35, width_ratios=[1, 1]))
    cols = [GRAY, "#7b5ea7"]  # không dùng màu của màn
    # (a)
    for k, ((g, v), c) in enumerate(zip(GAMMA_A.items(), cols)):
        rate = np.array(v) / 200
        a.bar(k, rate.mean(), width=0.62, color=c, alpha=0.5, linewidth=0)
        a.scatter([k - 0.1, k + 0.1], rate, s=12, color=c, edgecolor=INK2, linewidth=0.5, zorder=3)
        a.text(k, rate.mean() + 0.05, vn(rate.mean(), 2), ha="center", va="bottom", fontsize=6.2, color=INK2)
    a.set_xticks([0, 1])
    a.set_xticklabels([f"γ {g}" for g in GAMMA_A])
    a.set_title("(a) 2-1: tường lò xo")
    a.set_ylabel("tỉ lệ chạm cờ")
    # (b)
    for k, ((lab, v), c) in enumerate(zip(GAMMA_B.items(), cols)):
        b.bar(k, v, width=0.62, color=c, alpha=0.5, linewidth=0)
        b.text(k, v + 0.03, vn(v, 3), ha="center", va="bottom", fontsize=6.2, color=INK2)
    b.set_xticks([0, 1])
    b.set_xticklabels(list(GAMMA_B), fontsize=5.8)
    b.set_title("(b) 1-1")
    for ax in (a, b):
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.6, 1.6)
        ax.yaxis.set_major_formatter(lambda v, _: fmt_m(v))
        style(ax)
    save(fig, "gamma")


if __name__ == "__main__":
    print("phông:", FONT)
    fig_curves()
    fig_xhist()
    fig_gamma()
