"""Bảng tổng kết của lượt nhiều màn chạy theo chặng (docs/more-levels.md, Mục 7–8).

    python experiments/final_more_levels.py --runs runs/more-levels/nine-from-scratch [runs/more-levels/eight-after-6m5] \
        --eval-dir <thư mục eval của chặng cuối> [--base runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed{}]

- Bước riêng của từng màn: cộng cột steps_<màn> của allocation.csv qua mọi thư mục (theo thứ tự).
- "Tới 0,8 lúc học": số bước riêng (và bước tổng) khi tỉ lệ chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng)
  lần đầu ≥ 0,8.
- Chấm: checkpoint cuối, 100 lượt seed 7 + 100 lượt seed 11 (eval/100-seed*_<bước>_<màn>.json).
- "Lượt 8 màn": checkpoint cuối 9.998.336 của runs/8-levels/from-scratch-10m, cùng 200 lượt (deaths-<màn>/deaths.json).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--base", default="runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed{}")
    a = p.parse_args()
    own, rows = {}, []
    for run in a.runs:
        prog = list(csv.DictReader(open(Path(run) / "progress.csv")))
        alloc = {int(r["global_step"]): r for r in csv.DictReader(open(Path(run) / "allocation.csv"))}
        levels = [k[len("flag_rate_"):] for k in prog[0] if k.startswith("flag_rate_")]
        for r in prog:
            g = int(r["global_step"])
            al = alloc.get(g)
            for lv in levels:
                own[lv] = own.get(lv, 0.0) + (int(al[f"steps_{lv}"]) if al else 0)
            rows.append((g, {lv: (own[lv], float(r[f"flag_rate_{lv}"] or "nan")) for lv in levels}))
    last = rows[-1][0]
    tag = f"{last:09d}"
    all_levels = list(own)
    print(f"đường huấn luyện: {' → '.join(a.runs)}; bước cuối {last:,}\n")
    print("| Màn | Bước riêng | Tới 0,8 lúc học (bước riêng / bước tổng) | Chạm cờ lúc học, cuối | Chấm (7 + 11) | x trung bình | "
          "Lượt 8 màn (chấm) |")
    print("|---|---|---|---|---|---|---|")
    passed = 0
    for lv in all_levels:
        seq = [(g, d[lv]) for g, d in rows if lv in d]
        g_arr = np.array([s[0] for s in seq])
        o_arr = np.array([s[1][0] for s in seq])
        f_arr = np.array([s[1][1] for s in seq])
        ok = np.isfinite(f_arr)
        fs = np.convolve(np.where(ok, f_arr, 0), np.ones(9), "same") / np.maximum(
            np.convolve(ok.astype(float), np.ones(9), "same"), 1)
        hit = np.argmax(fs >= 0.8) if (fs >= 0.8).any() else None
        reach = f"{o_arr[hit] / 1e3:.0f}k / {g_arr[hit] / 1e6:.2f}M" if hit is not None else "chưa"
        flags = n = 0
        xs = []
        for s in (7, 11):
            fpath = Path(a.eval_dir) / f"100-seed{s}_{tag}_{lv}.json"
            if fpath.exists():
                d = json.load(open(fpath))
                flags += round(d["flag_rate"] * len(d["x_pos"]))
                n += len(d["x_pos"])
                xs += list(d["x_pos"])
        score = f"{flags}/{n}" if n else "–"
        if n and flags / n >= 0.8:
            passed += 1
            score = f"**{score}**"
        bf = bn = 0
        for s in (7, 11):
            fpath = Path(a.base.format(s)) / f"deaths-{lv}" / "deaths.json"
            if fpath.exists():
                d = json.load(open(fpath))
                bf += sum(e["cause"] == "flag" for e in d)
                bn += len(d)
        base = f"{bf}/{bn}" if bn else "–"
        print(f"| {lv} | {own[lv] / 1e3:.0f}k | {reach} | {fs[-1]:.2f} | {score} | {np.mean(xs):.0f} | {base} |"
              if xs else f"| {lv} | {own[lv] / 1e3:.0f}k | {reach} | {fs[-1]:.2f} | – | – | {base} |")
    print(f"\nSố màn ≥ 0,8 khi chấm (200 lượt): {passed}/{len(all_levels)}")


if __name__ == "__main__":
    main()
