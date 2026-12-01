"""Kiểm tính nhất quán của phép phát lại ở 6,5M: f_mô_hình(bước riêng hiện tại) có khớp chạm cờ lúc học đo được không.

k_q: k bình phương nhỏ nhất theo q (như decide_6m5.py). k_f: như vậy nhưng theo tỉ lệ chạm cờ. k_c: k sao cho
F_cũ(o_hiện_tại / k) = chạm cờ hiện tại (làm mượt, 5 dòng cuối).
"""
import numpy as np

SP = "experiments/more_levels_analysis/"
ns = {}
exec(open(SP + "decide_6m5.py").read().split("def calib(")[0], ns)
new, old, FX, curve, kfit = ns["new"], ns["old"], ns["FX"], ns["curve"], ns["kfit"]
ks = np.linspace(0.5, 2.5, 201)
print("| Màn | bước riêng | chạm cờ đo | k_q | f mô hình với k_q | k_f | k_c | lượt 8 màn ở cùng bước riêng |")
print("|---|---|---|---|---|---|---|---|")
out = {}
for lv in ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]:
    o, x, f = new[lv]
    X, F = curve[lv]
    on, fn = float(o[-1]), float(np.mean(f[-5:]))
    m = o >= 100e3
    ok = np.isfinite(f)
    errf = [np.nanmean((f[m & ok] - np.interp(o[m & ok] / k, X, F)) ** 2) for k in ks]
    kf = float(ks[int(np.argmin(errf))])
    kc = float(ks[int(np.argmin([abs(np.interp(on / k, X, F) - fn) for k in ks]))])
    out[lv] = (kf, kc)
    print(f"| {lv} | {on / 1e3:.0f}k | {fn:.2f} | {kfit[lv]:.2f} | {np.interp(on / kfit[lv], X, F):.2f} | {kf:.2f} | "
          f"{kc:.2f} | {np.interp(on, X, F):.2f} |")
print("KF =", {lv: round(v[0], 2) for lv, v in out.items()})
print("KC =", {lv: round(v[1], 2) for lv, v in out.items()})
