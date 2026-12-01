"""Tỉ lệ chết lúc học ở các điểm hẹp (đã thấy khi chấm) của lượt 9 màn, theo từng khoảng 0,5M bước tổng.

    python experiments/more_levels_analysis/spot_hazards.py

d = số lượt kết thúc (không chạm cờ) trong khoảng x / số lượt tới đầu khoảng x. In kèm số lượt tới khoảng.
Các điểm lấy từ ảnh khung hình chết của death_look.py ở checkpoint cuối (docs/more-levels.md, Mục 9).
"""
import csv
from collections import defaultdict

RUN = "runs/more-levels/nine-from-scratch"
SPOTS = {
    "5-2": [("Búa Bro sau ống cây ăn thịt", 1856, 2016), ("hố sau đám bọ đen", 2336, 2496),
            ("bậc thang cuối, rùa bay", 2912, 3072)],
    "5-1": [("đám Goomba + rùa sau hố", 1920, 2016), ("hai ống cây ăn thịt", 2592, 2688),
            ("đoạn 2800–2899", 2800, 2912), ("đoạn 1700–1799", 1696, 1808)],
}
W = 500_000
eps = defaultdict(list)
for e in csv.DictReader(open(f"{RUN}/episodes.csv")):
    if e["level"] in SPOTS:
        eps[e["level"]].append((int(e["global_step"]), int(e["x_end"] or 0), int(e["flag"])))

for lv, spots in SPOTS.items():
    rows = eps[lv]
    last = max(s for s, _, _ in rows)
    print(f"\n{lv}: d tại từng điểm theo khoảng 0,5M bước tổng (d / số lượt tới điểm); cột cuối: chạm cờ trung bình")
    print("| bước tổng | " + " | ".join(name for name, _, _ in spots) + " | chạm cờ |")
    print("|---|" + "---|" * (len(spots) + 1))
    t = 2_000_000
    while t < last:
        w = [(x, f) for s, x, f in rows if t < s <= t + W]
        cells = []
        for _, a, b in spots:
            reach = [(x, f) for x, f in w if x >= a or f]
            dead = [1 for x, f in reach if not f and a <= x < b]
            cells.append(f"{len(dead) / len(reach):.2f} ({len(reach)})" if reach else "–")
        fl = sum(f for _, f in w) / len(w) if w else float("nan")
        print(f"| {t / 1e6:.1f}–{(t + W) / 1e6:.1f}M | " + " | ".join(cells) + f" | {fl:.2f} |")
        t += W
