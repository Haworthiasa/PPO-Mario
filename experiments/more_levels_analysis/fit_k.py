"""Hệ số chậm k của từng màn: tìm k để q_mới(o) ≈ q_cũ(o / k) trên cả đoạn o ∈ [100k, cuối] (bình phương nhỏ nhất).
Dùng đường đã làm mượt 9 dòng, không lấy max tích lũy (tránh thiên lệch lên). Thêm khoảng k cho sai số tổng ≤ 1,2 × tối thiểu."""
import sys

import numpy as np

sys.argv = ["x", "runs/more-levels/nine-from-scratch"]
src = open("experiments/more_levels_analysis/stage1_compare.py").read().split("last = int(")[0]
ns = {}
exec(src, ns)
new, old, FX = ns["new"], ns["old"], ns["FLAG_X"]
ks = np.linspace(0.7, 2.2, 151)
print("màn | k tốt nhất theo q | khoảng (sai số ≤ 1,2 × nhỏ nhất) | k theo chạm cờ")
allk = []
for lv in ["1-1", "6-1", "4-1", "3-2", "3-1", "5-1", "5-2"]:
    o, x, f = new[lv]
    oo, ox, of = old[lv]
    m = o >= 100e3
    qn, fn, on = x[m] / FX[lv], f[m], o[m]
    errq = [np.mean((qn - np.interp(on / k, oo, ox / FX[lv])) ** 2) for k in ks]
    errf = [np.mean((fn - np.interp(on / k, oo, of)) ** 2) for k in ks]
    i = int(np.argmin(errq))
    ok = ks[np.array(errq) <= 1.2 * errq[i]]
    kf = ks[int(np.argmin(errf))]
    allk.append(ks[i])
    print(f"{lv} | {ks[i]:.2f} | {ok.min():.2f}–{ok.max():.2f} | {kf:.2f}")
print(f"trung vị k theo q: {np.median(allk):.2f}")
