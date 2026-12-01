"""Dự đoán ghi trước cho chặng 4 (phương án A): chạm cờ lúc học của từng màn ở 7,25M, 8,0M và 9.999.360,
cùng phần bước, với cách chia max(0, 0,9 − f), sàn 3%, trần 0,35; k theo q (k_q) và k qua điểm đo (k_c)."""
import numpy as np

SP = "experiments/more_levels_analysis/"
src = open(SP + "remedy_replay.py", encoding="utf-8").read().split("def run(")[0]
ns = {}
exec(src, ns)
curve, L, own0, G0, END, B, logistic, KQ, KC, c71, c14 = (
    ns[k] for k in ("curve", "L", "own0", "G0", "END", "B", "logistic", "KQ", "KC", "c71", "c14"))
MARKS = (7252992, 8004096, END)


def run(kf, floor=0.03, cap=0.35, target=0.9):
    f = {lv: (lambda X, F, k: (lambda o: float(np.interp(o / k, X, F))))(*curve[lv], kf[lv]) for lv in kf}
    f["7-1"], f["1-4"] = logistic(c71), logistic(c14)
    o, g, n, snap, sh = dict(own0), G0, len(L), {}, None
    while g + B <= END:
        fv = {lv: f[lv](o[lv]) for lv in L}
        w = {lv: max(0.0, target - fv[lv]) for lv in L}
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
        sh = sh or dict(s)
        for lv in L:
            o[lv] += s[lv] * B
        g += B
        for m in MARKS:
            if g == m:
                snap[m] = {lv: f[lv](o[lv]) for lv in L}
    return snap, sh


for name, kb in (("k_q", KQ), ("k_c", KC)):
    snap, sh = run(kb)
    print(f"\n{name}: | Màn | phần bước đầu chặng | " + " | ".join(f"{m:,}" for m in MARKS) + " |")
    for lv in L:
        print(f"| {lv} | {sh[lv]:.0%} | " + " | ".join(f"{snap[m][lv]:.2f}" for m in MARKS) + " |")
