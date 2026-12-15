"""Hình cho báo cáo hai cột A4 (docs/report-v2). Chỉ đọc tệp của các lượt đã chạy, không huấn luyện, không chấm.

    source .venv/bin/activate && python docs/report-v2/make_figures.py   # ghi PDF + PNG vào docs/report-v2/figures/

Hình: curves (đường cong học), xhist (x cuối của lượt hỏng), gamma (ảnh hưởng của gamma), path23 (đường đi của Y trên 2-3).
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
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelsize": 6.8, "axes.labelpad": 1.5,
    "axes.titlesize": 7.5, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "axes.titlepad": 3, "legend.frameon": False, "legend.fontsize": 6.8, "pdf.fonttype": 42,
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
KL_YMAX = 0.04


FLAG_X = {"1-1": 3161, "4-1": 3593, "2-3": 3593}


def fig_curves():
    panels = [("ep_return", "(a) Lợi tức"), ("x_pos", "(b) Quãng đường (% chiều dài màn)"),
              ("flag_rate", "(c) Tỉ lệ chạm cờ lúc huấn luyện"), ("entropy", "(d) Entropy (nat)"),
              ("approx_kl", "(e) approxKL"), ("clipfrac", "(f) Tỉ lệ cắt")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.0), gridspec_kw=dict(wspace=0.30, hspace=0.55, top=0.90, left=0.045, right=0.995, bottom=0.12))
    for (key, title), ax in zip(panels, axes.flat):
        ax.axvspan(STAGE2_AT, 2.46, color=LEVEL_COLOR["2-3"], alpha=0.06, linewidth=0, zorder=0)
        for level, parts in CURVES:
            xs, ys = [], []
            for run, scale in parts:
                rows = read(run)
                per_level = key in ("ep_return", "x_pos", "flag_rate")
                y = col(rows, f"{key}_{level}" if per_level else key)
                x = col(rows, "global_step") / 1e6
                if key == "ep_return":
                    y = y * scale
                if key == "x_pos":
                    y = y / FLAG_X[level] * 100
                if per_level:
                    keep = col(rows, f"episodes_{level}") >= 30
                    x, y = x[keep], y[keep]
                else:
                    n = max(1, round(40960 / (int(rows[1]["global_step"]) - int(rows[0]["global_step"]))))
                    y = smooth(y, n)
                xs.append(x)
                ys.append(y)
            xc, yc = np.concatenate(xs), np.concatenate(ys)
            if key == "approx_kl":
                print("approxKL max (đã làm trơn)", level, float(np.nanmax(yc)))
            ax.plot(xc, yc, color=LEVEL_COLOR[level], linewidth=1.0, label=level, zorder=3)
        ax.axvline(STAGE2_AT, color=MUTED, linewidth=0.5, linestyle=(0, (1, 2)), zorder=1)
        ax.set_xlim(0, 2.46)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.xaxis.set_major_formatter(fmt_m)
        ax.yaxis.set_major_formatter(lambda v, _: fmt_m(v))
        if key == "ep_return":
            ax.text(STAGE2_AT - 0.04, 0.03, "chặng 2 (2-3)", transform=ax.get_xaxis_transform(), color=INK2,
                    fontsize=6.5, ha="right", va="bottom")
        if key == "x_pos":
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 25, 50, 75, 100])
        if key == "flag_rate":
            ax.set_ylim(-0.02, 1.05)
            ax.axhline(0.8, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
            ax.set_yticks([0, 0.5, 0.8, 1])
            ax.text(0.9, 0.82, "ngưỡng 0,8", color=INK2, fontsize=6.5, ha="left", va="bottom",
                    bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.8))
        if key == "entropy":
            ax.set_ylim(0, 2.05)
            lns = [(np.log(5), "ln 5"), (np.log(7), "ln 7")]
            for v, _ in lns:
                ax.axhline(v, color=GRID, linewidth=0.6, zorder=1)
            ax.set_yticks([0, 1] + [v for v, _ in lns])
            ax.set_yticklabels(["0", "1"] + [t for _, t in lns])
        if key == "approx_kl":
            ax.axhline(0.03, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
            ax.axhline(0.02, color=MUTED, linewidth=0.5, linestyle=(0, (1, 1.5)), zorder=1)
            ax.set_ylim(0, KL_YMAX)
            ax.set_yticks([0, 0.01, 0.02, 0.03, 0.04])
            ax.text(0.04, 0.03, "target_kl 0,03", color=INK2, fontsize=6.5, ha="left", va="bottom")
            ax.text(2.42, 0.0205, "0,02", color=MUTED, fontsize=6.5, ha="right", va="bottom",
                    bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))
        ax.set_title(title)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("bước tác tử (triệu)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.5, 1.02))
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


ZONES = {"1-1": (2432, 2496, "hố cầu thang"), "4-1": (1984, 2272, "ống + Lakitu"), "2-3": (2304, 2592, "hố bệ cao")}


def cluster(x, gap=40):
    """Gộp các x cách nhau dưới `gap` điểm ảnh (tính từ điểm đầu của cụm) thành một dấu: (x trung bình, số lượt)."""
    out, cur = [], []
    for v in np.sort(x):
        if cur and v - cur[0] >= gap:
            out.append((float(np.mean(cur)), len(cur)))
            cur = []
        cur.append(v)
    if cur:
        out.append((float(np.mean(cur)), len(cur)))
    return out


def fig_xhist():
    fig = plt.figure(figsize=(7.0, 2.7))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.14], hspace=0.10, wspace=0.30, left=0.055, right=0.995, top=0.96, bottom=0.12)
    for i, (lv, cfg) in enumerate(XHIST.items()):
        ax = fig.add_subplot(gs[0, i])
        flag = cfg["flag"]
        edges = np.arange(0, np.ceil(flag / BINW) * BINW + 1, BINW)
        res = {}
        for tag, paths in (("early", cfg["early"]), ("final", cfg["final"])):
            x = xs_of(paths)
            fail = x[x < flag - 5]
            h, _ = np.histogram(fail, bins=edges)
            res[tag] = (len(x), len(fail), h / len(x) * 100, fail)  # tỉ lệ % số lượt, so sánh được giữa hai lần chấm
            top = np.argsort(-h, kind="stable")[:3]
            print(f"{lv} {tag}: {len(fail)}/{len(x)} hỏng; top3 bin: "
                  + ", ".join(f"[{int(edges[j])},{int(edges[j] + BINW)}) = {int(h[j])}" for j in top))
        ne, fe, he, _ = res["early"]
        nf, ff, hf, xf = res["final"]
        color = LEVEL_COLOR[lv]
        z0, z1, zlab = ZONES[lv]
        ax.axvspan(z0, z1, color=color, alpha=0.08, linewidth=0, zorder=0)
        ax.stairs(he, edges, fill=True, color=GRAY, alpha=0.45, linewidth=0)
        ax.stairs(he, edges, color=MUTED, linewidth=0.6)
        ax.stairs(hf, edges, fill=True, color=color, alpha=0.55, linewidth=0)
        ax.stairs(hf, edges, color=color, linewidth=0.9)
        ax.set_xlim(0, flag + 80)
        ax.set_title(lv)
        ymax = max(he.max(), hf.max()) * 1.55
        # nhãn vùng: đặt ngay trên cột cao nhất trong vùng
        inzone = (edges[:-1] >= z0 - BINW) & (edges[:-1] < z1)
        ztop = max(he[inzone].max(), hf[inzone].max()) if inzone.any() else 0
        zx = z0 + 30 if ZALIGN[lv] == "left" else (z0 + z1) / 2
        ax.text(zx, ztop + 0.03 * ymax, zlab, ha=ZALIGN[lv], va="bottom", fontsize=6.5, color=INK2,
                zorder=5, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
        ax.text(0.02, 0.98, f"■ {cfg['early_lab']}: {fe}/{ne} ({vn(100 * fe / ne)}%)", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.5, color=MUTED)
        ax.text(0.02, 0.87, f"■ cuối cùng (▼): {ff}/{nf} ({vn(100 * ff / nf)}%)", transform=ax.transAxes, ha="left",
                va="top", fontsize=6.5, color=color, fontweight="bold")
        # lượt thất bại của checkpoint nộp: tam giác dưới trục; các x cách nhau dưới 40 điểm ảnh gộp thành một dấu
        ty = -0.07 * ymax
        for cx, k in cluster(xf):
            ax.plot([cx], [ty], "v", ms=3.6, color=color, mec="white", mew=0.3, clip_on=False, zorder=4)
            if k > 1:
                ax.text(cx, ty - 0.055 * ymax, f"×{k}", fontsize=6.5, color=color, ha="center", va="top", clip_on=False)
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_ylim(-0.27 * ymax, ymax)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, min_n_ticks=2))
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= ymax * 0.8])
        ax.yaxis.set_major_formatter(lambda v, _: fmt_m(v))
        ax.set_ylabel("tỉ lệ thất bại (%)")
        style(ax)
        # dải bản đồ màn dưới trục x
        mp = MAPS / f"map-{lv}.png"
        bx = fig.add_subplot(gs[1, i])
        if mp.exists():
            img = plt.imread(mp)
            bx.imshow(img, extent=[0, img.shape[1], 0, 1], aspect="auto")
        bx.set_xlim(0, flag + 80)
        bx.set_yticks([])
        bx.xaxis.set_major_formatter(lambda v, _: fmt_m(v))
        bx.tick_params(axis="x", length=2, labelsize=6.5)
        for sp in bx.spines.values():
            sp.set_visible(False)
        bx.set_xlabel("x cuối lượt (điểm ảnh)")
    save(fig, "xhist")


ZALIGN = {"1-1": "center", "4-1": "center", "2-3": "left"}


# ---------------------------------------------------------------------------------------------------------------
# Hình 3: ảnh hưởng của gamma. Số lấy từ:
#  (a) docs/reports/report-2-1.md: chạm cờ trên 200 lượt chấm; γ 0,9 seed 1 và 2: 83 và 83; γ 0,97: 149 và 147.
#  (b) docs/optimize-1-1.md mục 7.1, cột Y (tỉ lệ chạm cờ 200 lượt, seed 7 + 11): đối chứng a0-b0-c0-d0 0,610;
#      a0-b1-c0-d1 (γ 0,97, thưởng x0,3, 16x256) 0,145.
GAMMA_A = {"0,9": [83, 83], "0,97": [149, 147]}
GAMMA_B = {"đối chứng\nγ = 0,9": 0.610, "γ = 0,97\n(phần thưởng\n×0,3)": 0.145}


def fig_gamma():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.95), sharey=True, gridspec_kw=dict(wspace=0.10, left=0.125, right=0.995, top=0.80, bottom=0.2))
    cols = [GRAY, "#7b5ea7"]  # không dùng màu của màn
    # (a)
    means = []
    for k, ((g, v), c) in enumerate(zip(GAMMA_A.items(), cols)):
        rate = np.array(v) / 200
        means.append(rate.mean())
        a.bar(k, rate.mean(), width=0.5, color=c, alpha=0.5, linewidth=0)
        a.scatter([k - 0.1, k + 0.1], rate, s=12, color=c, edgecolor=INK2, linewidth=0.5, zorder=3)
        a.text(k, rate.max() + 0.03, vn(rate.mean(), 3), ha="center", va="bottom", fontsize=6.5, color=INK2)
    a.set_xticks([0, 1])
    a.set_xticklabels([f"γ = {g}" for g in GAMMA_A])
    a.set_title("(a) 2-1: tường lò xo,\n2 seed", fontsize=7)
    a.set_ylabel("tỉ lệ chạm cờ")
    a.text(0.5, 0.17, f"×{vn(means[1] / means[0])}", ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
    # (b)
    vals = list(GAMMA_B.values())
    for k, ((lab, v), c) in enumerate(zip(GAMMA_B.items(), cols)):
        b.bar(k, v, width=0.5, color=c, alpha=0.5, linewidth=0, hatch="////" if k == 1 else None,
              edgecolor=c if k == 1 else None)
        b.scatter([k], [v], s=12, color=c, edgecolor=INK2, linewidth=0.5, zorder=3)
        b.text(k, v + 0.03, vn(v, 3), ha="center", va="bottom", fontsize=6.5, color=INK2)
    b.set_xticks([0, 1])
    b.set_xticklabels(list(GAMMA_B), fontsize=6.5)
    b.set_title("(b) 1-1, 1 cặp lần chạy*", fontsize=7)
    b.text(0.5, 0.35, f"÷{vn(vals[0] / vals[1])}", ha="center", va="center", fontsize=7, fontweight="bold", color=INK)
    for ax in (a, b):
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.6, 1.6)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(lambda v, _: fmt_m(v))
        style(ax)
    b.tick_params(axis="y", length=0)
    save(fig, "gamma")


# ---------------------------------------------------------------------------------------------------------------
# Hình 4: đường đi của Y trên 2-3 (thay bảng). Số lấy từ docs (tỉ lệ chạm cờ trên 200 lượt chấm), như trong brief.
PATH23 = [("Cấu hình 1-1 (1,23M)", 0.665), ("+ lô 16×128, trần 8·10⁻⁴", 0.705), ("+ FailureRestart", 0.780),
          ("kéo dài lịch tới 1,84M", 0.835), ("chặng 2: γ = 0,95,\nphần thưởng ×0,5 (2,46M)", 0.875),
          ("+ entropy −0,004", 0.915), ("+ right_only (máy B)", 0.955)]
PATH23_BASE = 0.60
PATH23_RO = [0.955, 0.945, 0.895]
PATH23_SIMPLE = [0.915, 0.95, 0.81]


def fig_path23():
    fig, ax = plt.subplots(figsize=(3.35, 2.5))
    fig.subplots_adjust(left=0.30, right=0.995, top=0.95, bottom=0.14)
    color = LEVEL_COLOR["2-3"]
    n = len(PATH23)
    prev = PATH23_BASE
    for r, (lab, y) in enumerate(PATH23):
        row = n - 1 - r  # hàng đầu ở trên cùng
        weak = r in (4, 6)
        ax.barh(row, y - prev, left=prev, height=0.62, color=color, alpha=0.55 if r else 0.3, linewidth=0.5,
                edgecolor=color, hatch="////" if weak else None)
        dy = y - prev
        txt = f"{vn(y, 3)}" if r == 0 else f"+{vn(dy, 3)}"
        ax.text(y + 0.006, row, txt, ha="left", va="center", fontsize=6.5, color=INK, zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85))
        prev = y
    # đối chứng γ 0,9 ở hàng 5: vạch xám trong thanh, nhãn bên trái thanh
    row5 = n - 1 - 4
    ax.plot([0.845, 0.845], [row5 - 0.31, row5 + 0.31], color=INK2, linewidth=1.3, zorder=4)
    ax.text(0.826, row5, "đối chứng γ = 0,9", fontsize=6.5, color=INK2, ha="right", va="center", zorder=6,
            bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9))
    # ba lần chạy của mỗi bộ hành động (hàng 7), hai dải chấm riêng dưới thanh
    yr, ys = -0.75, -1.2
    ax.scatter(PATH23_RO, [yr] * 3, s=8, color=color, edgecolor=INK2, linewidth=0.3, zorder=5)
    ax.scatter(PATH23_SIMPLE, [ys] * 3, s=8, color=GRAY, edgecolor=INK2, linewidth=0.3, zorder=5)
    ax.text(0.797, yr, "right_only", fontsize=6.5, color=INK2, ha="right", va="center")
    ax.text(0.797, ys, "simple", fontsize=6.5, color=INK2, ha="right", va="center")
    ax.text(0.9975, -1.72, "chưa có ý nghĩa thống kê", fontsize=6.5, color=INK2, ha="right", va="center",
            style="italic")
    ax.axvline(0.8, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    ax.text(0.8, n - 0.35, "ngưỡng 0,8", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for lab, _ in reversed(PATH23)], fontsize=6.5, linespacing=0.95)
    ax.set_ylim(-2.0, n - 0.45)
    ax.set_xlim(0.60, 1.00)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.xaxis.set_major_formatter(lambda v, _: fmt_m(v))
    ax.set_xlabel("Y (tỉ lệ chạm cờ, 200 lượt)")
    ax.set_yticks(ax.get_yticks())
    ax.grid(axis="x", color=GRID, linewidth=0.4)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    save(fig, "path23")


if __name__ == "__main__":
    print("phông:", FONT)
    fig_curves()
    fig_xhist()
    fig_gamma()
    fig_path23()
