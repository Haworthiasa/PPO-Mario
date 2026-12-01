"""Chặng 1 của lượt 9 màn: q_150 của từng màn, chi phí theo luật, và so 7 màn cũ với lượt 8 màn ở cùng số bước riêng.

x và chạm cờ lấy từ progress.csv (100 lượt gần nhất), làm mượt 9 dòng; bước riêng cộng từ allocation.csv.
Lượt 8 màn: 2.002.944 bước đầu chia đều (1/8), sau đó cột steps_<màn> của allocation.csv.
"""
import csv
import math
import sys

import numpy as np

NEW = sys.argv[1]
OLD = "runs/8-levels/from-scratch-10m"
FLAG_X = {r["level"]: int(r["x"]) for r in csv.DictReader(open("runs/level-lengths/level-lengths.csv"))}


def curves(run, levels, eq=None):
    prog = list(csv.DictReader(open(f"{run}/progress.csv")))
    alloc = {int(r["global_step"]): r for r in csv.DictReader(open(f"{run}/allocation.csv"))}
    own = {lv: 0.0 for lv in levels}
    out = {lv: ([], [], []) for lv in levels}
    prev = 0
    for r in prog:
        g = int(r["global_step"]); d = g - prev; prev = g
        a = alloc.get(g) if (eq is None or g > eq) else None
        for lv in levels:
            own[lv] += int(a[f"steps_{lv}"]) if a else d / len(levels)
            out[lv][0].append(own[lv])
            out[lv][1].append(float(r[f"x_pos_{lv}"] or "nan"))
            out[lv][2].append(float(r[f"flag_rate_{lv}"] or "nan"))
    res = {}
    for lv in levels:
        o, x, f = (np.array(v) for v in out[lv])
        def sm(v):
            if len(v) < 9:
                return v
            ok = np.isfinite(v)
            return np.convolve(np.where(ok, v, 0), np.ones(9), "same") / np.maximum(np.convolve(ok.astype(float), np.ones(9), "same"), 1)
        res[lv] = (o, sm(x), sm(f))
    return res


new_levels = [k[6:] for k in next(csv.DictReader(open(f"{NEW}/allocation.csv"))) if k.startswith("steps_")]
new = curves(NEW, new_levels)
old_levels = ["1-1", "2-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]
old = curves(OLD, old_levels, eq=2002944)
last = int(list(csv.DictReader(open(f"{NEW}/progress.csv")))[-1]["global_step"])
print(f"lượt {NEW}, bước cuối {last:,}\n")
print("| Màn | Bước riêng | q cuối | chạm cờ cuối | q_150 | chi phí theo luật | lượt 8 màn ở cùng bước riêng: q / chạm cờ |")
print("|---|---|---|---|---|---|---|")
for lv in new_levels:
    o, x, f = new[lv]
    q = x / FLAG_X[lv]
    at = 150e3 if o[-1] >= 150e3 else o[-1]
    q150 = float(np.interp(at, o, q))
    c = math.exp(15.30 - 3.96 * q150)
    tag = "" if o[-1] >= 150e3 else f" (ở {o[-1] / 1e3:.0f}k)"
    cmp = "–"
    if lv in old:
        oo, ox, of = old[lv]
        cmp = f"{np.interp(o[-1], oo, ox) / FLAG_X[lv]:.2f} / {np.interp(o[-1], oo, of):.2f}"
    print(f"| {lv} | {o[-1] / 1e3:.0f}k | {q[-1]:.2f} | {f[-1]:.2f} | {q150:.2f}{tag} | {c / 1e6:.2f}M | {cmp} |")
prog = list(csv.DictReader(open(f"{NEW}/progress.csv")))
print(f"\nsps cuối {float(prog[-1]['sps']):.0f}; explained variance cuối {float(prog[-1]['explained_var']):.2f}; "
      f"KL trung bình {np.mean([float(r['approx_kl']) for r in prog]):.4f}")
