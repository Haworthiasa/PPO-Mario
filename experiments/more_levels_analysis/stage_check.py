"""Kiểm cuối một chặng của lượt 9 màn (docs/more-levels.md, Mục 8.6) và áp luật quên.

    python experiments/more_levels_analysis/stage_check.py <bước tổng đầu chặng>

In theo từng màn: chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) ở đầu và cuối chặng, bước riêng thêm và phần
bước trong chặng (allocation.csv). Luật quên: một trong năm màn 1-1, 3-2, 4-1, 6-1, 1-4 có chạm cờ lúc học dưới 0,70 ở
dòng cuối thì chặng sau dùng sàn 5% (configs/group-9-levels-gap-floor5.yaml) và giữ tới hết.
"""
import csv
import sys

import numpy as np

RUN = "runs/more-levels/nine-from-scratch"
L = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4", "7-1"]
GUARD = ["1-1", "3-2", "4-1", "6-1", "1-4"]


def smoothed(rows, lv):
    f = np.array([float(r[f"flag_rate_{lv}"] or "nan") for r in rows])
    ok = np.isfinite(f)
    return np.convolve(np.where(ok, f, 0), np.ones(9), "same") / np.maximum(
        np.convolve(ok.astype(float), np.ones(9), "same"), 1)


def main():
    start = int(sys.argv[1])
    prog = list(csv.DictReader(open(f"{RUN}/progress.csv")))
    al = list(csv.DictReader(open(f"{RUN}/allocation.csv")))
    g = np.array([int(r["global_step"]) for r in prog])
    before = [r for r in prog if int(r["global_step"]) <= start]  # đầu chặng: chỉ làm mượt trên các dòng trước mốc
    prog = [r for r in prog if int(r["global_step"]) > start]     # cửa sổ 100 lượt bắt đầu lại sau mỗi lần nối tiếp
    seg = [r for r in al if int(r["global_step"]) > start]
    tot = sum(int(r[f"steps_{lv}"]) for r in seg for lv in L) or 1
    print(f"chặng {start:,} → {g[-1]:,} ({len(seg)} đoạn thu, {tot:,} bước)")
    print("| Màn | chạm cờ đầu chặng | cuối chặng | bước riêng thêm | phần bước | phần mục tiêu cuối |")
    print("|---|---|---|---|---|---|")
    low = []
    for lv in L:
        fs, f0 = smoothed(prog, lv), smoothed(before, lv)[-1]
        add = sum(int(r[f"steps_{lv}"]) for r in seg)
        print(f"| {lv} | {f0:.2f} | {fs[-1]:.2f} | {add / 1e3:.0f}k | {add / tot:.0%} | "
              f"{float(seg[-1][f'share_{lv}']):.0%} |" if seg else f"| {lv} | {f0:.2f} | {fs[-1]:.2f} | – | – | – |")
        if lv in GUARD and fs[-1] < 0.70:
            low.append(f"{lv} {fs[-1]:.2f}")
    if low:
        print("LUẬT QUÊN BÁO: " + ", ".join(low) + " → chặng sau dùng configs/group-9-levels-gap-floor5.yaml (sàn 5%)")
    else:
        print("luật quên không báo: cả năm màn ≥ 0,70 → giữ sàn hiện tại")


if __name__ == "__main__":
    main()
