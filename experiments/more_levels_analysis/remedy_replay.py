"""Phát lại 3,5M bước còn lại từ trạng thái thật ở 6.501.888 với cách chia bước khác (hướng khắc phục A2).

Cùng mô hình như decide_6m5.py (màn cũ: đường lượt 8 màn kéo giãn theo k; 7-1, 1-4: logistic qua điểm đo được).
Cách chia:
  fail  : luật (8) hiện tại, trọng số 1 - f (sàn, trần như cấu hình)
  gap   : trọng số max(0, 0,9 - f), tức màn đã tới 0,9 chỉ còn sàn (Mục 1: bỏ 2-1 + cách này còn 6,41M thay vì 7,42M)
Không mô hình hóa việc quên: màn đã thạo chỉ giữ sàn thì có thể tụt, phép phát lại không thấy điều đó.
"""
import math

import numpy as np

SP = "experiments/more_levels_analysis/"
KC = {'1-1': 1.84, '3-1': 1.32, '3-2': 0.63, '4-1': 1.28, '5-1': 1.29, '5-2': 1.04, '6-1': 1.3}
src = open(SP + "decide_6m5.py", encoding="utf-8").read().split("for dk in (-0.1, 0.0, 0.1):")[0]
ns = {}
exec(src, ns)
curve, L, own0, G0, END, B, logistic = (ns[k] for k in ("curve", "L", "own0", "G0", "END", "B", "logistic"))
KQ = dict(ns["kfit"])
c71, c14 = ns["c71"], ns["c14"]


def run(kf, c7, mode, floor, cap):
    f = {lv: (lambda X, F, k: (lambda o: float(np.interp(o / k, X, F))))(*curve[lv], kf[lv]) for lv in kf}
    f["7-1"], f["1-4"] = logistic(c7), logistic(c14)
    o = dict(own0)
    g, n = G0, len(L)
    while g + B <= END:
        fv = {lv: f[lv](o[lv]) for lv in L}
        w = {lv: (1 - fv[lv]) if mode == "fail" else max(0.0, 0.9 - fv[lv]) for lv in L}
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
    return {lv: f[lv](o[lv]) for lv in L}


def mc(kbase, mode, floor, cap, dm, ds, n=300):
    rng = np.random.default_rng(0)
    cnt = []
    for _ in range(n):
        kf = {lv: max(0.5, v + rng.normal(0, 0.10)) for lv, v in kbase.items()}
        fin = run(kf, c71 * math.exp(rng.normal(0, 0.2)), mode, floor, cap)
        cnt.append(sum(fin[lv] + rng.normal(dm, ds) >= 0.8 for lv in L))
    cnt = np.array(cnt)
    return np.mean(cnt >= 8), np.mean(cnt == 9), np.mean(cnt)


print("| Cách chia | k | d | P(≥ 8/9) | P(9/9) | số màn kỳ vọng |")
print("|---|---|---|---|---|---|")
for mode, floor, cap in (("fail", 0.03, 0.35), ("gap", 0.03, 0.35), ("gap", 0.03, 0.25)):
    for kn, kb in (("k_q", KQ), ("k_c", KC)):
        for dm, ds in ((0.05, 0.05), (0.015, 0.027)):
            p8, p9, m = mc(kb, mode, floor, cap, dm, ds)
            print(f"| {mode}, sàn {floor}, trần {cap} | {kn} | {dm} | {p8:.0%} | {p9:.0%} | {m:.1f} |", flush=True)
