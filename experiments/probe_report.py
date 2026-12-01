"""Bảng kết quả của một lượt nhiều màn nối tiếp (docs/more-levels.md): bước riêng, tiến độ, chi phí đoán, điểm chấm.

    python experiments/probe_report.py runs/more-levels/probe1-gamma97 \
        [--base runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed{}]

- Bước riêng của từng màn: cộng cột steps_<màn> của allocation.csv.
- q_150: x trung bình (100 lượt huấn luyện gần nhất, làm mượt 9 dòng) chia x của cờ, khi màn vừa có 150 nghìn bước riêng
  trong lượt này. Chi phí đoán theo luật của lượt 8 màn: ln c = 15,30 − 3,96 q_150 (docs/more-levels.md, Mục 2).
- Điểm chấm: checkpoint cuối, 100 lượt seed 7 + 100 lượt seed 11 (eval/100-seed*_<bước>_<màn>.json). Cột "trước" là
  mạng xuất phát (thư mục deaths-<màn>/deaths.json của --base, nếu có).
- Chỗ chết lúc học: các lượt không chạm cờ trong 1/3 cuối của lượt (episodes.csv), ba khoảng 128 điểm ảnh đông nhất.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

FLAG_X = {r["level"]: int(r["x"]) for r in csv.DictReader(open("runs/level-lengths/level-lengths.csv"))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--base", default="runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed{}")
    p.add_argument("--known-2-3", type=float, default=2.0e6, help="chi phí một màn đã biết của 2-3")
    args = p.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    levels = [str(level) for level in cfg["levels"]]
    prog = list(csv.DictReader(open(run / "progress.csv")))
    alloc = {int(r["global_step"]): r for r in csv.DictReader(open(run / "allocation.csv"))}
    own = {level: 0.0 for level in levels}
    xs = {level: [] for level in levels}
    for r in prog:
        a = alloc.get(int(r["global_step"]))
        for level in levels:
            own[level] += int(a[f"steps_{level}"]) if a else 0
            xs[level].append((own[level], float(r[f"x_pos_{level}"] or "nan"), float(r[f"flag_rate_{level}"] or "nan")))
    last = int(prog[-1]["global_step"])
    tag = f"{last:09d}"

    def evals(level):
        out = {}
        for s in (7, 11):
            f = run / "eval" / f"100-seed{s}_{tag}_{level}.json"
            if f.exists():
                d = json.load(open(f))
                out[s] = (round(d["flag_rate"] * len(d["x_pos"])), len(d["x_pos"]), float(np.mean(d["x_pos"])))
        return out

    def base(level):
        flags = n = 0
        for s in (7, 11):
            f = Path(args.base.format(s)) / f"deaths-{level}" / "deaths.json"
            if f.exists():
                d = json.load(open(f))
                flags += sum(e["cause"] == "flag" for e in d)
                n += len(d)
        return (flags, n) if n else None

    eps = list(csv.DictReader(open(run / "episodes.csv"))) if (run / "episodes.csv").exists() else []
    first = int(prog[0]["global_step"])
    cut = first + 2 * (last - first) / 3

    print(f"lượt {run}, bước {first:,} → {last:,}\n")
    print("| Màn | Bước riêng | x/cờ đầu → cuối | Chạm cờ lúc học, cuối | q_150 | Chi phí đoán | Chấm (7 + 11) | Trước | "
          "Chỗ chết lúc học (1/3 cuối) |")
    print("|---|---|---|---|---|---|---|---|---|")
    law = {}
    for level in levels:
        rows = xs[level]
        o = np.array([r[0] for r in rows])
        x = np.array([r[1] for r in rows])
        fr = np.array([r[2] for r in rows])
        ok = np.isfinite(x)
        xm = np.convolve(np.where(ok, x, 0), np.ones(9), mode="same") / np.maximum(
            np.convolve(ok.astype(float), np.ones(9), mode="same"), 1)
        q0 = x[ok][0] / FLAG_X[level] if ok.any() else float("nan")
        q1 = xm[-1] / FLAG_X[level]
        q150 = float(np.interp(150e3, o, xm) / FLAG_X[level]) if o[-1] >= 150e3 else float("nan")
        c = float(np.exp(15.30 - 3.96 * q150)) if np.isfinite(q150) else float("nan")
        law[level] = c
        ev = evals(level)
        tot = sum(v[0] for v in ev.values()), sum(v[1] for v in ev.values())
        b = base(level)
        dead = Counter(int(e["x_end"]) // 128 * 128 for e in eps
                       if e["level"] == level and int(e["global_step"]) >= cut and e["flag"] == "0")
        nd = sum(dead.values())
        where = ", ".join(f"{k}–{k + 127}: {v / nd:.0%}" for k, v in dead.most_common(3)) if nd else "–"
        print(f"| {level} | {own[level] / 1e3:.0f}k | {q0:.2f} → {q1:.2f} | {fr[np.isfinite(fr)][-1]:.2f} | "
              f"{q150:.2f} | {c / 1e6:.2f}M | {tot[0]}/{tot[1]} | {f'{b[0]}/{b[1]}' if b else '–'} | {where} |")
    if np.isfinite(law.get("2-3", float("nan"))):
        k = args.known_2_3 / law["2-3"]
        print(f"\nHệ số sửa đo ở 2-3: chi phí đã biết {args.known_2_3 / 1e6:.1f}M / luật {law['2-3'] / 1e6:.2f}M = {k:.2f}")
        print("Chi phí đoán đã sửa: " + ", ".join(f"{level} {law[level] * k / 1e6:.2f}M" for level in levels
                                                     if np.isfinite(law[level])))
    lr = [float(r["lr"]) for r in prog]
    kl = [float(r["approx_kl"]) for r in prog]
    print(f"\ntốc độ học trung bình {np.mean(lr):.2e}, KL trung bình {np.mean(kl):.4f}, "
          f"sps cuối {float(prog[-1]['sps']):.0f}, explained variance cuối {float(prog[-1]['explained_var']):.2f}")


if __name__ == "__main__":
    main()
