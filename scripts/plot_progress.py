"""Vẽ đường cong học và tóm tắt số liệu của một lần chạy.

Dùng:
    python scripts/plot_progress.py runs/1-1/baseline-s1 [--window 10] [--phase 500000]

Đọc progress.csv, evals.csv và mọi eval-*.json (kết quả evaluate.py) trong run_dir.
Ghi hình vào <run_dir>/figs/ và in bảng tóm tắt theo từng giai đoạn.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
S1, S2 = "#2a78d6", "#eb6834"  # slot 1: lượt train; slot 2: đánh giá chính thức
FLAG_X = 3161  # x cuối khi chạm cờ ở 1-1

METRICS = [
    ("ep_return", "Lợi tức lượt (thô)"),
    ("x_pos", "Vị trí x cuối lượt"),
    ("flag_rate", "Tỉ lệ chạm cờ"),
    ("entropy", "Entropy chính sách"),
    ("approx_kl", "approxKL"),
    ("clipfrac", "Tỉ lệ cắt"),
    ("value_loss", "Mất mát critic"),
    ("ep_length", "Độ dài lượt (bước tác tử)"),
]


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))


def load_official(run):
    rows = []
    for f in sorted(run.glob("eval-*.json")):
        d = json.loads(f.read_text())
        rows.append(d)
    return sorted(rows, key=lambda d: d["global_step"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--window", type=int, default=10, help="số lần cập nhật để làm trơn")
    p.add_argument("--phase", type=int, default=500_000, help="độ dài mỗi giai đoạn trong bảng tóm tắt")
    a = p.parse_args()
    run = Path(a.run_dir)
    out = run / "figs"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(run / "progress.csv")
    official = load_official(run)

    # ---- hình 1: đường cong học, mỗi ô một đại lượng ----
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), facecolor=SURFACE)
    for ax, (col, title) in zip(axes.flat, METRICS):
        style(ax, title)
        ax.plot(df.global_step, df[col], color=S1, alpha=0.25, linewidth=1)
        ax.plot(df.global_step, df[col].rolling(a.window, min_periods=1).mean(), color=S1, linewidth=2,
                label=f"lượt train (trung bình trượt {a.window} lần cập nhật)")
        if col == "flag_rate" and official:
            ax.axhline(0.8, color=MUTED, linestyle="--", linewidth=1)
            ax.text(df.global_step.iloc[-1], 0.75, "ngưỡng 0,8", color=INK2, fontsize=8, ha="right")
            ax.plot([d["global_step"] for d in official], [d["flag_rate"] for d in official], "o",
                    color=S2, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
                    label="đánh giá chính thức (20 lượt, seed 2026)")
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), fontsize=7.5, frameon=True, facecolor=SURFACE, edgecolor=GRID, labelcolor=INK2)
        if col == "x_pos":
            ax.axhline(FLAG_X, color=MUTED, linestyle="--", linewidth=1)
            ax.text(df.global_step.iloc[0], FLAG_X + 40, "cờ (x = 3161)", color=INK2, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Số bước tác tử", color=INK2, fontsize=9)
    fig.suptitle(f"Đường cong học: {run}", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150, facecolor=SURFACE)

    # ---- hình 2: vị trí x cuối các lượt thất bại trong đánh giá chính thức ----
    if official:
        fig, axes = plt.subplots(1, len(official), figsize=(4 * len(official), 3.2), facecolor=SURFACE,
                                 sharey=True, squeeze=False)
        bins = list(range(0, FLAG_X + 200, 200))
        for ax, d in zip(axes[0], official):
            style(ax, f"bước {d['global_step'] / 1e6:.2f}M: flag_rate {d['flag_rate']:.2f}")
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            fails = [x for x in d["x_pos"] if x < FLAG_X]
            ax.hist(fails, bins=bins, color=S1, edgecolor=SURFACE, linewidth=2)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.set_xlabel("x cuối của lượt thất bại", color=INK2, fontsize=9)
        axes[0][0].set_ylabel("số lượt", color=INK2, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "fail_x_hist.png", dpi=150, facecolor=SURFACE)

    # ---- bảng tóm tắt theo giai đoạn ----
    df["phase"] = (df.global_step - 1) // a.phase
    cols = ["sps", "ep_return", "x_pos", "flag_rate", "entropy", "approx_kl", "clipfrac", "value_loss",
            "ep_length"]
    g = df.groupby("phase")[cols].mean()
    g.index = [f"{i * a.phase / 1e6:.1f}-{(i + 1) * a.phase / 1e6:.1f}M" for i in g.index]
    pd.set_option("display.width", 200)
    print(g.round(4).to_string())
    print("\napprox_kl max:", df.approx_kl.max().round(4), "at", int(df.global_step[df.approx_kl.idxmax()]))
    print("clipfrac max:", df.clipfrac.max().round(4), "at", int(df.global_step[df.clipfrac.idxmax()]))
    first = df[df.flag_rate > 0].global_step.min()
    print("first flag (train):", first)
    for d in official:
        fails = sorted(x for x in d["x_pos"] if x < FLAG_X)
        print(f"official {d['global_step']}: flag_rate {d['flag_rate']}, fails x = {fails}")
    print("figs ->", out)


if __name__ == "__main__":
    main()
