"""Phát lại cách chia bước cho lượt 8 màn (bỏ 7-1): tách nhánh từ bước 2.002.944 của lượt 8 màn, thay 2-1 bằng 1-4,
chạy tới 9.998.336 (docs/more-levels.md, Mục 10).

    python experiments/more_levels_analysis/replay_eight.py

Khác replay_branch.py (Mục 6) ở hai chỗ, theo bài học của lượt 9 màn (Mục 8.7.2):
- Tiến bộ của một màn tính theo **bước riêng nhân tốc độ học** W = Σ bước riêng · lr/2e-4, không theo bước riêng: bước
  cuối lượt (lr gần 0) gần như không dạy được.
- Sau chỗ cuối của đường học thật (W lớn nhất lượt 8 màn đã có), có hai giả định: "đi ngang" (giữ giá trị cuối) và
  "theo đà" (giữ độ dốc của 100k W cuối, tối đa 0,95).
Đường học: lượt 8 màn cho 7 màn cũ (tỉ lệ chạm cờ lúc học, làm mượt 9 dòng, max tích lũy, theo W); lượt 9 màn cho 1-4
(theo W, nhân hệ số chi phí c14). Chia bước bằng đúng level_shares và allocation_weights của train_joint.py.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mario_ppo.train_joint import allocation_weights, level_shares  # noqa: E402

LR0 = 2e-4
T_END = 9_998_336
EQ = 2_002_944
CHUNK = 4096 * 24


def curves(run, levels, eq_steps):
    prog = list(csv.DictReader(open(f"{run}/progress.csv")))
    alloc = {int(r["global_step"]): r for r in csv.DictReader(open(f"{run}/allocation.csv"))}
    W = {lv: 0.0 for lv in levels}
    ws, fs = {lv: [] for lv in levels}, {lv: [] for lv in levels}
    prev = 0
    for r in prog:
        g = int(r["global_step"])
        d, prev = g - prev, g
        frac = float(r["lr"]) / LR0
        a = alloc.get(g) if g > eq_steps else None
        for lv in levels:
            own = int(a[f"steps_{lv}"]) if a else d / len(levels)
            W[lv] += own * frac
            ws[lv].append(W[lv])
            v = r.get(f"flag_rate_{lv}")
            fs[lv].append(float(v) if v not in ("", None) else 0.0)
    out = {}
    for lv in levels:
        f = np.convolve(fs[lv], np.ones(9) / 9, mode="same")
        out[lv] = (np.array(ws[lv]), np.maximum.accumulate(f))
    return out


OLD = curves("runs/8-levels/from-scratch-10m", ["1-1", "2-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"], EQ)
NINE = curves("runs/more-levels/nine-from-scratch", ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "7-1"], 0)


def make_f(lv, mode, c14):
    X, F = NINE["1-4"] if lv == "1-4" else OLD[lv]
    if lv == "1-4":
        X = X * c14
    tail = X > X[-1] - 100e3
    slope = max(0.0, np.polyfit(X[tail], F[tail], 1)[0]) if tail.sum() > 3 else 0.0

    def f(w):
        if w <= X[-1]:
            return float(np.interp(w, X, F))
        return float(F[-1]) if mode == "đi ngang" else float(min(0.95, F[-1] + slope * (w - X[-1])))
    return f


def W_at_branch(lv, scratch=False):
    """W của màn ở bước 2.002.944. Chạy từ đầu (scratch): 1-4 cũng có 1/8 số bước của 2M đầu, như mọi màn."""
    if lv == "1-4" and not scratch:
        return 0.0
    X, _ = OLD["1-1" if lv == "1-4" else lv]
    return float(X[int(np.searchsorted(OLD_STEPS, EQ))])


OLD_STEPS = np.array([int(r["global_step"]) for r in csv.DictReader(open("runs/8-levels/from-scratch-10m/progress.csv"))])


def replay(levels, floor, cap, target, mode="đi ngang", c14=1.0, scratch=False):
    f = {lv: make_f(lv, mode, c14) for lv in levels}
    W = {lv: W_at_branch(lv, scratch) for lv in levels}
    own = {lv: 0.0 for lv in levels}
    reach, w8 = {}, {}
    g = EQ
    while g + CHUNK <= T_END:
        fr = [f[lv](W[lv]) for lv in levels]
        share = level_shares(allocation_weights(fr, [99] * len(levels), 20, target), floor, cap)
        frac = 1 - (g + CHUNK / 2) / T_END
        for lv, s in zip(levels, share):
            own[lv] += s * CHUNK
            W[lv] += s * CHUNK * frac
        g += CHUNK
        for lv in levels:
            if lv not in reach and f[lv](W[lv]) >= 0.8:
                reach[lv] = g
        if g <= 8_000_000:
            w8 = dict(W)
    final = {lv: f[lv](W[lv]) for lv in levels}
    return final, W, own, reach, w8


if __name__ == "__main__":
    old8 = ["1-1", "2-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1"]
    fin, W, own, reach, _ = replay(old8, 0.06, 0.30, 1.0)
    print("Kiểm mô hình: phát lại lượt 8 màn cũ (luật (8), sàn 6%, trần 30%) so với số thật")
    for lv in ["2-1", "5-1", "5-2"]:
        print(f"  {lv}: W phát lại {W[lv] / 1e3:.0f}k (thật {OLD[lv][0][-1] / 1e3:.0f}k), "
              f"bước riêng {own[lv] / 1e3:.0f}k + 250k")
    eight = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4"]
    options = [("O1 luật (8), sàn 3%, trần 35%", 0.03, 0.35, 1.0),
               ("O2 target 0,9, sàn 3%, trần 35%", 0.03, 0.35, 0.9),
               ("O3 target 0,9, sàn 3%, trần 45%", 0.03, 0.45, 0.9)]
    scratch = "--scratch" in sys.argv  # chạy từ đầu: 2M đầu chia đều 8 màn có 1-4 (Mục 10)
    print(f"\n{'Chạy từ đầu' if scratch else 'Tách nhánh ở 2.002.944'}")
    print("| Cách chia | Giả định sau đường thật | c14 | W 5-1 / 5-2 / 1-4 (cuối) | W 5-2 tới 8M | "
          "5-1 / 5-2 / 1-4 cuối lúc học | 5-2 tới 0,8 | số màn ≥ 0,8 lúc học |")
    print("|---|---|---|---|---|---|---|---|")
    for name, fl, cap, tg in options:
        for mode in ("đi ngang", "theo đà"):
            for c14 in (1.0, 1.5):
                fin, W, own, reach, w8 = replay(eight, fl, cap, tg, mode, c14, scratch)
                n = sum(v >= 0.8 for v in fin.values())
                print(f"| {name} | {mode} | {c14} | {W['5-1'] / 1e3:.0f}k / {W['5-2'] / 1e3:.0f}k / "
                      f"{W['1-4'] / 1e3:.0f}k | {w8['5-2'] / 1e3:.0f}k | {fin['5-1']:.2f} / {fin['5-2']:.2f} / "
                      f"{fin['1-4']:.2f} | {reach.get('5-2', 0) / 1e6:.2f}M | {n}/8 |")
    print(f"\nLượt 8 màn cũ, thật: W 5-1 {OLD['5-1'][0][-1] / 1e3:.0f}k, 5-2 {OLD['5-2'][0][-1] / 1e3:.0f}k; "
          f"chạm cờ lúc học cuối (làm mượt, max) 5-1 {OLD['5-1'][1][-1]:.2f}, 5-2 {OLD['5-2'][1][-1]:.2f}")
