"""1-4, lượt IMPALA 8 màn: theo từng đoạn 1M bước, lượt học từ đầu màn (restart=0) chết ở x 2224-2236 (chỗ khóa pha khi chấm)."""
import csv, sys
from collections import defaultdict
f = sys.argv[1]
W = 1_000_000
st = defaultdict(lambda: [0, 0, 0, 0, defaultdict(int)])  # starts, flags, deaths, deaths@2224-2236, length hist of those
rs = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(f)):
    if r["level"] != "1-4":
        continue
    w = int(r["global_step"]) // W
    if r["restart"] == "1":
        rs[w][0] += 1; rs[w][1] += int(r["flag"]); continue
    s = st[w]; s[0] += 1; s[1] += int(r["flag"])
    if not int(r["flag"]):
        s[2] += 1
        x = int(r["x_end"])
        if 2224 <= x <= 2236:
            s[3] += 1; s[4][int(r["length"])] += 1
print("đoạn   lượt từ đầu  chạm cờ  chết  chết ở x 2224-2236 (phần trong số chết)  độ dài hay gặp nhất | lượt bắt đầu lại, chạm cờ")
for w in sorted(st):
    s = st[w]; top = sorted(s[4].items(), key=lambda kv: -kv[1])[:3]
    print("%2d-%2dM  %6d  %6.2f  %5d  %5d (%4.0f%%)  %s | %5d %5.2f" % (w, w + 1, s[0], s[1] / max(1, s[0]), s[2], s[3], 100 * s[3] / max(1, s[2]),
          ", ".join("%d×%d" % kv for kv in top), rs[w][0], rs[w][1] / max(1, rs[w][0])))

# --- mốc của cú sụp (08, mục 9): khối 20 lượt từ đầu màn của 1-4, 5-2 và 3-1 theo 50k bước, bước đổi tốc độ học, phần bước 1-4
import os
import numpy as np
run = os.path.dirname(os.path.abspath(f))
E = [r for r in csv.DictReader(open(f)) if r["restart"] == "0"]


def series(lv):
    rr = [r for r in E if r["level"] == lv]
    return (np.array([int(r["global_step"]) for r in rr]), np.array([int(r["flag"]) for r in rr]),
            np.array([int(r["length"]) for r in rr]), np.array([int(r["x_end"]) for r in rr]))


g, fl, L, x = series("1-4")
lock = (fl == 0) & (x >= 2224) & (x <= 2236) & (L == 187)
print("\nlượt chết 187 bước ở x 2224-2236 đầu tiên:", g[lock][:4])
idx = np.flatnonzero((g > 5.2e6) & (g < 5.6e6))
print("1-4, khối 20 lượt từ đầu màn (bước của lượt cuối: chạm cờ/20, số lượt 187 bước):")
for k in range(idx[0], idx[-1] + 1, 20):
    sl = slice(k, min(k + 20, idx[-1] + 1))
    print("  %d  %d/%d  %d" % (g[sl][-1], fl[sl].sum(), len(fl[sl]), lock[sl].sum()))
for lv in ("5-2", "3-1"):
    gg, ff, _, _ = series(lv)
    print(lv, "chạm cờ/lượt theo 50k bước từ 5,15M:",
          [(int(a / 1e3), int(ff[(gg >= a) & (gg < a + 5e4)].sum()), int(((gg >= a) & (gg < a + 5e4)).sum())) for a in np.arange(5.15e6, 5.6e6, 5e4)])
prev = None
for r in csv.DictReader(open(os.path.join(run, "progress.csv"))):
    lr = float(r["lr"]); gs = int(r["global_step"])
    if 4.5e6 <= gs <= 6.2e6 and prev and abs(lr - prev) / prev > 0.05:
        print("tốc độ học đổi ở bước %d: %.3g -> %.3g" % (gs, prev, lr))
    prev = lr
A = list(csv.DictReader(open(os.path.join(run, "allocation.csv"))))
ga = np.array([int(a["global_step"]) for a in A]); s14 = np.array([int(a["steps_1-4"]) for a in A])
tot = np.array([sum(int(a[k]) for k in a if k.startswith("steps_")) for a in A])
for lo, hi in [(3.0e6, 5.0e6), (5.3e6, 5.4e6), (5.4e6, 5.5e6)]:
    m = (ga >= lo) & (ga < hi)
    print("phần bước 1-4 ở %.1f-%.1fM: %.3f" % (lo / 1e6, hi / 1e6, s14[m].sum() / tot[m].sum()))
sh = [s14[(ga >= lo) & (ga < lo + 1e5)].sum() / tot[(ga >= lo) & (ga < lo + 1e5)].sum() for lo in np.arange(3.0e6, 5.3e6, 2.5e4)]
print("dải phần bước 1-4 của các cửa sổ 100k trong 3,0-5,4M: %.3f-%.3f" % (min(sh), max(sh)))
