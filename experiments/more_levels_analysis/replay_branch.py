"""Phát lại luật chia bước cho một nhánh mới tách từ lượt 8 màn ở bước 2.002.944, trần 10M tổng.

Màn cũ (trừ 2-1): đường học thật f_l(bước riêng) của lượt 8 màn (làm mượt, max tích lũy), mỗi màn đã có 250.368
bước riêng ở điểm tách. 2-1 (γ 0,97 từ điểm tách) và màn mới: đường logistic giả định, f(c) = 0,8 với c là chi phí
(bước riêng kể từ điểm tách), trần 0,95, độ dốc s = 0,15 c. Luật (8): chia theo 1 - f, sàn, trần, chia lại phần dư.
"""
import csv
import itertools
import math

import numpy as np

RUN = "runs/8-levels/from-scratch-10m"
L = ["1-1", "2-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]
EQ = 2002944
END = 9997824
prog = list(csv.DictReader(open(f"{RUN}/progress.csv")))
alloc = {int(r["global_step"]): r for r in csv.DictReader(open(f"{RUN}/allocation.csv"))}
own = {l: 0.0 for l in L}
xs = {l: [] for l in L}
fs = {l: [] for l in L}
prev = 0
for r in prog:
    g = int(r["global_step"]); d = g - prev; prev = g
    a = alloc.get(g) if g > EQ else None
    for l in L:
        own[l] += int(a[f"steps_{l}"]) if a else d / 8
        xs[l].append(own[l]); fs[l].append(float(r[f"flag_rate_{l}"] or 0))
curve = {}
for l in L:
    f = np.convolve(fs[l], np.ones(9) / 9, mode="same")
    curve[l] = (np.array(xs[l]), np.maximum.accumulate(f))
OWN0 = EQ / 8


def logistic(c):
    s = 0.15 * c
    m = c - 1.674 * s
    return lambda o: 0.95 / (1 + math.exp(-(o - m) / s))


def make_f(level, cost):
    if level in curve and level != "2-1":
        X, F = curve[level]
        return lambda o: float(np.interp(OWN0 + o, X, F))
    lg = logistic(cost)
    return lg


def replay(levels, costs, floor=0.03, cap=0.35, batch=2304, target=0.8):
    f = {l: make_f(l, costs.get(l)) for l in levels}
    o = {l: 0.0 for l in levels}
    g = EQ
    done = {}
    n = len(levels)
    while g + batch <= END:
        fr = {l: f[l](o[l]) for l in levels}
        w = {l: 1 - fr[l] for l in levels}
        s0 = sum(w.values()) or 1
        s = {l: floor + (1 - n * floor) * w[l] / s0 for l in levels}
        for _ in range(6):
            over = {l: s[l] - cap for l in levels if s[l] > cap}
            if not over:
                break
            ex = sum(over.values())
            for l in over:
                s[l] = cap
            free = [l for l in levels if s[l] < cap]
            tot = sum(s[l] for l in free)
            for l in free:
                s[l] += ex * s[l] / tot
        for l in levels:
            o[l] += s[l] * batch
        g += batch
        for l in levels:
            if l not in done and f[l](o[l]) >= target:
                done[l] = g
    final = {l: f[l](o[l]) for l in levels}
    return done, final, o


old7 = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]
cases = []
for c21 in (1.5e6, 2.0e6, 2.5e6):
    for c14 in (0.6e6, 0.9e6):
        cases.append(("8 cũ + 1-4", old7 + ["2-1", "1-4"], {"2-1": c21, "1-4": c14}))
cases.append(("8 cũ", old7 + ["2-1"], {"2-1": 2.0e6}))
cases.append(("7 cũ + 1-4 (bỏ 2-1)", old7 + ["1-4"], {"1-4": 0.9e6}))
for c71 in (1.2e6, 2.0e6, 2.7e6):
    cases.append(("7 cũ + 1-4 + 7-1 (thay 2-1)", old7 + ["1-4", "7-1"], {"1-4": 0.9e6, "7-1": c71}))
cases.append(("8 cũ + 1-4 + 7-1", old7 + ["2-1", "1-4", "7-1"], {"2-1": 2.0e6, "1-4": 0.9e6, "7-1": 2.0e6}))
print("tập màn | chi phí giả định (bước riêng từ điểm tách) | số màn >= 0,8 ở 9.997.824 | màn về cuối (bước) | màn chưa tới (f cuối)")
for name, lv, costs in cases:
    done, final, o = replay(lv, costs)
    last = max(done, key=done.get) if done else "-"
    miss = ", ".join(f"{l} {final[l]:.2f}" for l in lv if l not in done)
    cs = ", ".join(f"{k} {v / 1e6:.1f}M" for k, v in costs.items())
    print(f"{name} | {cs} | {len(done)}/{len(lv)} | {last} ({done.get(last, 0) / 1e6:.2f}M) | {miss or '–'}")
