"""Phát lại phần còn lại của lượt 9 màn, từ trạng thái thật ở bước 4.004.352 tới 9.999.360.

Màn cũ: đường của lượt 8 màn kéo giãn theo hệ số chậm k (f_mới(o) = f_cũ(o / k)), bắt đầu từ số bước riêng thật.
1-4, 7-1: đường logistic với chi phí c, bắt đầu từ số bước riêng thật. Luật (8), sàn 3%, trần thay đổi.
"""
import csv
import math
import sys

import numpy as np

sys.argv = ["x", "runs/more-levels/nine-from-scratch"]
src = open("experiments/more_levels_analysis/replay_branch.py", encoding="utf-8").read().split("def logistic")[0]
ns = {}
exec(src, ns)
curve = ns["curve"]
al = list(csv.DictReader(open("runs/more-levels/nine-from-scratch/allocation.csv")))
L = [k[6:] for k in al[0] if k.startswith("steps_")]
own0 = {lv: float(sum(int(r[f"steps_{lv}"]) for r in al)) for lv in L}
G0, END, B = int(al[-1]["global_step"]), 9999360, 4608


def logistic(c):
    s = 0.15 * c
    m = c - 1.674 * s
    return lambda o: 0.95 / (1 + math.exp(-(o - m) / s))


def run(k, c71, c14, cap=0.35, floor=0.03, drop=()):
    f = {}
    for lv in L:
        if lv in curve:
            X, F = curve[lv]
            f[lv] = (lambda X, F: (lambda o: float(np.interp(o / k, X, F))))(X, F)
    f["7-1"], f["1-4"] = logistic(c71), logistic(c14)
    act = [lv for lv in L if lv not in drop]
    o = dict(own0)
    g, done = G0, {}
    while g + B <= END:
        n = len(act)
        w = {lv: 1 - f[lv](o[lv]) for lv in act}
        s0 = sum(w.values()) or 1
        s = {lv: floor + (1 - n * floor) * w[lv] / s0 for lv in act}
        for _ in range(6):
            over = {lv: s[lv] - cap for lv in act if s[lv] > cap}
            if not over:
                break
            ex = sum(over.values())
            for lv in over:
                s[lv] = cap
            free = [lv for lv in act if s[lv] < cap]
            tot = sum(s[lv] for lv in free)
            for lv in free:
                s[lv] += ex * s[lv] / tot
        for lv in act:
            o[lv] += s[lv] * B
        g += B
        for lv in act:
            if lv not in done and f[lv](o[lv]) >= 0.8:
                done[lv] = g
    fin = {lv: f[lv](o[lv]) for lv in act}
    return done, fin, act


print("bước riêng thật ở 4.004.352:", ", ".join(f"{lv} {v / 1e3:.0f}k" for lv, v in own0.items()))
print("\nk (chậm) | 7-1 c | trần | bỏ | số màn ≥ 0,8 | màn chưa tới (f cuối) | màn cuối tới 0,8")
for k in (1.0, 1.2, 1.4, 1.6):
    for c71 in (1.1e6, 1.5e6, 2.0e6):
        for cap, drop in ((0.35, ()), (0.45, ()), (0.35, ("7-1",))):
            done, fin, act = run(k, c71, 0.5e6, cap=cap, drop=drop)
            miss = ", ".join(f"{lv} {fin[lv]:.2f}" for lv in act if lv not in done)
            last = max(done, key=done.get) if done else "-"
            print(f"{k} | {c71 / 1e6:.1f}M | {cap} | {'7-1' if drop else '–'} | {len(done)}/{len(act)} | {miss or '–'} | "
                  f"{last} {done.get(last, 0) / 1e6:.2f}M")
