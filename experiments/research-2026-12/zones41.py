"""4-1: tỉ lệ chết có điều kiện theo vùng (vùng lấy từ runs/level-maps/4-1.json), chỉ đọc JSON chấm có sẵn.
python zones41.py <du-lieu dir>
"""
import json, sys, glob, os
import numpy as np
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else "."
G = os.path.join(D, "abl-4-1")
FLAG = 3593
# vùng cố định, gộp ranh giới của ba giai đoạn trong runs/level-maps/4-1.json
ZONES = [
    ("A 384-576", 384, 576),
    ("B 1248-1344", 1248, 1344),
    ("C 1760-1984 ống x~1840", 1760, 1984),
    ("D 1984-2272 ống x~2050 + Lakitu", 1984, 2272),
    ("E 2368-2496", 2368, 2496),
    ("F 2592-2720 ống x~2640", 2592, 2720),
    ("G 2784-2944 hố x~2900", 2784, 2944),
    ("H 3008-3136", 3008, 3136),
]
runs = sorted(r for r in os.listdir(G) if os.path.isdir(os.path.join(G, r)))


def xs(run, step, seeds):
    out = []
    for s in seeds:
        f = os.path.join(G, run, "eval", f"100-seed{s}_{step}.json")
        if os.path.exists(f):
            out += json.load(open(f))["x_pos"]
    return np.array(out)


def zone_stats(x):
    """died/reached per zone; 'other' = failures outside all zones."""
    res = []
    for _, a, b in ZONES:
        reached = np.sum(x >= a)
        died = np.sum((x >= a) & (x < b) & (x < FLAG - 3))
        res.append((died, reached))
    fails = x[x < FLAG - 3]
    inz = np.zeros(len(fails), bool)
    for _, a, b in ZONES:
        inz |= (fails >= a) & (fails < b)
    return res, int((~inz).sum()), len(x)


def cost(died, reached):
    # -log(1-rate) with a 0.5 continuity correction
    r = (died + 0.5) / (reached + 1.0) if died == 0 else died / reached
    return -np.log(max(1e-9, 1 - r)) if died > 0 else 0.0


STEPS = [("307k", "000307200", (7,)), ("410k", "000409600", (7,)), ("614k", "000614400", (7, 11))]

print("== gộp 24 lượt: tỉ lệ chết có điều kiện theo vùng (chết / tới được)")
hdr = "%-34s" % "vùng" + "".join("%16s" % s for s, _, _ in STEPS)
print(hdr)
pooled = {}
for lab, step, seeds in STEPS:
    tot = np.zeros((len(ZONES), 2)); oth = 0; n = 0
    for r in runs:
        res, o, k = zone_stats(xs(r, step, seeds))
        tot += np.array(res); oth += o; n += k
    pooled[lab] = (tot, oth, n)
for i, (name, _, _) in enumerate(ZONES):
    row = "%-34s" % name
    for lab, _, _ in STEPS:
        d, rch = pooled[lab][0][i]
        row += "%7d/%-5d %3.0f%%" % (d, rch, 100 * d / rch) if rch else "%16s" % "-"
    print(row)
print("%-34s" % "ngoài các vùng" + "".join("%16s" % ("%d" % pooled[l][1]) for l, _, _ in STEPS))
print("%-34s" % "số lượt chấm" + "".join("%16s" % ("%d" % pooled[l][2]) for l, _, _ in STEPS))

# per-run at 614k: Y, per-zone cost, decomposition of between-run variance of total log-deficit
Y, C, names = [], [], []
for r in runs:
    x = xs(r, "000614400", (7, 11))
    res, o, k = zone_stats(x)
    Y.append(int(np.sum(x >= FLAG - 3)))
    C.append([cost(d, rch) for d, rch in res] + [-np.log(1 - min(0.999, o / max(1, k)))])
    names.append(r)
Y = np.array(Y); C = np.array(C)
tot = C.sum(1)
print("\n== 614k, theo lượt: phần chi phí -log(1-p) của từng vùng; phần đóng góp vào phương sai giữa các lượt")
print("Spearman(tổng chi phí, Y) = %.2f" % stats.spearmanr(tot, Y)[0])
labels = [z[0] for z in ZONES] + ["ngoài vùng"]
for j, lab in enumerate(labels):
    share = np.cov(C[:, j], tot)[0, 1] / np.var(tot, ddof=1)
    rho = stats.spearmanr(C[:, j], Y)[0] if C[:, j].std() > 0 else float("nan")
    print("%-34s chi phí TB %.3f  phần phương sai %5.1f%%  Spearman với Y %+.2f" % (lab, C[:, j].mean(), 100 * share, rho))

tail = Y < 150; good = Y >= 180
print("\n== 614k, lượt Y<150 (%s) so với lượt Y>=180 (%d lượt): tỉ lệ chết có điều kiện theo vùng, trung vị theo lượt"
      % (", ".join("%s %d" % (n, y) for n, y in zip(names, Y) if y < 150), good.sum()))
for j, (name, a, b) in enumerate(ZONES):
    rt = [];
    for r in runs:
        res, _, _ = zone_stats(xs(r, "000614400", (7, 11)))
        d, rch = res[j]; rt.append(d / rch if rch else np.nan)
    rt = np.array(rt)
    p = stats.mannwhitneyu(rt[tail], rt[good], alternative="two-sided").pvalue
    print("%-34s Y<150: %s   Y>=180 trung vị %4.1f%% (max %4.1f%%)   MW p %.3f"
          % (name, " ".join("%4.1f%%" % (100 * v) for v in rt[tail]), 100 * np.nanmedian(rt[good]), 100 * np.nanmax(rt[good]), p))

# 410k: which zone's rate predicts final Y? (early signal)
print("\n== 410k (seed 7): tỉ lệ chết có điều kiện theo vùng, Spearman với Y cuối (24 lượt)")
for j, (name, a, b) in enumerate(ZONES):
    rt = []
    for r in runs:
        res, _, _ = zone_stats(xs(r, "000409600", (7,)))
        d, rch = res[j]; rt.append(d / rch if rch >= 5 else np.nan)
    rt = np.array(rt); ok = ~np.isnan(rt)
    print("%-34s n=%2d  trung vị %4.1f%%  Spearman %+.2f" % (name, ok.sum(), 100 * np.nanmedian(rt), stats.spearmanr(rt[ok], Y[ok])[0]))
