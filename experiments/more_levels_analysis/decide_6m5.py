"""Quyết định ở 6,5M (docs/more-levels.md, Mục 7): phát lại phần còn lại với cả 9 màn, k ước lại từng màn.

Màn cũ: f(o) = f_cũ(o / k_màn) (k bình phương nhỏ nhất theo q, như fit_k.py, trên toàn bộ số liệu tới giờ).
7-1: logistic, chi phí c chọn để f(bước riêng hiện tại) = tỉ lệ chạm cờ lúc học đo được (làm mượt). 1-4: như vậy.
"""
import csv
import math
import sys

import numpy as np

SP = "experiments/more_levels_analysis/"
sys.argv = ["x", "runs/more-levels/nine-from-scratch"]
ns = {}
exec(open(SP + "stage1_compare.py").read().split("last = int(")[0], ns)
new, old, FX = ns["new"], ns["old"], ns["FLAG_X"]
ns2 = {}
exec(open(SP + "replay_from4m.py").read().split("def run(")[0], ns2)
curve, L, own0, G0, END, B, logistic = (ns2[k] for k in ("curve", "L", "own0", "G0", "END", "B", "logistic"))

ks = np.linspace(0.7, 2.5, 181)
kfit = {}
for lv in ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]:
    o, x, f = new[lv]
    oo, ox, of = old[lv]
    m = o >= 100e3
    err = [np.mean((x[m] / FX[lv] - np.interp(o[m] / k, oo, ox / FX[lv])) ** 2) for k in ks]
    kfit[lv] = float(ks[int(np.argmin(err))])


def calib(lv):
    o, x, f = new[lv]
    fn, on = float(np.mean(f[-5:])), float(o[-1])
    best = None
    for c in np.linspace(0.2e6, 5e6, 481):
        v = logistic(c)(on)
        if best is None or abs(v - fn) < best[1]:
            best = (c, abs(v - fn))
    return best[0], fn, on


c71, f71, o71 = calib("7-1")
c14, f14, o14 = calib("1-4")


def run(dk=0.0, cap=0.35, floor=0.03):
    f = {}
    for lv in L:
        if lv in curve:
            X, F = curve[lv]
            k = kfit[lv] + dk
            f[lv] = (lambda X, F, k: (lambda o: float(np.interp(o / k, X, F))))(X, F, k)
    f["7-1"], f["1-4"] = logistic(c71), logistic(c14)
    o = dict(own0)
    g, done = G0, {}
    while g + B <= END:
        n = len(L)
        w = {lv: 1 - f[lv](o[lv]) for lv in L}
        s0 = sum(w.values()) or 1
        s = {lv: floor + (1 - n * floor) * w[lv] / s0 for lv in L}
        for _ in range(6):
            over = {lv: s[lv] - cap for lv in L if s[lv] > cap}
            if not over:
                break
            ex = sum(over.values())
            for lv in over:
                s[lv] = cap
            free = [lv for lv in L if s[lv] < cap]
            tot = sum(s[lv] for lv in free)
            for lv in free:
                s[lv] += ex * s[lv] / tot
        for lv in L:
            o[lv] += s[lv] * B
        g += B
        for lv in L:
            if lv not in done and f[lv](o[lv]) >= 0.8:
                done[lv] = g
    return done, {lv: f[lv](o[lv]) for lv in L}


print(f"trạng thái ở {G0:,}: " + ", ".join(f"{lv} {own0[lv] / 1e3:.0f}k" for lv in L))
print("k ước lại: " + ", ".join(f"{lv} {v:.2f}" for lv, v in kfit.items()))
print(f"7-1: chạm cờ lúc học {f71:.2f} ở {o71 / 1e3:.0f}k → c = {c71 / 1e6:.2f}M; 1-4: {f14:.2f} ở {o14 / 1e3:.0f}k → "
      f"c = {c14 / 1e6:.2f}M")
for dk in (-0.1, 0.0, 0.1):
    done, fin = run(dk)
    miss = ", ".join(f"{lv} {fin[lv]:.2f}" for lv in L if lv not in done)
    print(f"k {dk:+.1f}: {len(done)}/9 màn tới 0,8 lúc học ở 9.999.360; chưa tới: {miss or '–'}")

# Xác suất đạt ≥ 8/9 khi chấm, theo Monte Carlo trên ba nguồn không chắc:
#   k của từng màn ~ chuẩn quanh k ước được, độ lệch 0,10 (cỡ nửa khoảng k ở Mục 7);
#   chi phí 7-1 ~ × logchuẩn, độ lệch 20%;
#   điểm chấm = chạm cờ lúc học cuối + d, d ~ chuẩn(0,05; 0,05) mỗi màn (phép thử 1: chấm cao hơn lúc học 0,05 trung bình).
rng = np.random.default_rng(0)
base_k = dict(kfit)
counts = []
for _ in range(300):
    for lv in base_k:
        kfit[lv] = max(0.7, base_k[lv] + rng.normal(0, 0.10))
    c_save = c71
    c71 = c_save * math.exp(rng.normal(0, 0.2))
    done, fin = run(0.0)
    c71 = c_save
    ev = {lv: fin[lv] + rng.normal(0.05, 0.05) for lv in L}
    counts.append(sum(v >= 0.8 for v in ev.values()))
kfit.update(base_k)
counts = np.array(counts)
print("phân phối số màn ≥ 0,8 khi chấm: " + ", ".join(f"{n}: {np.mean(counts == n):.0%}" for n in range(5, 10)))
print(f"P(≥ 8/9) = {np.mean(counts >= 8):.0%}; P(9/9) = {np.mean(counts == 9):.0%}")
