"""Bảng kết quả phép đo kỹ năng theo nhóm màn 6-4 (docs/more-levels.md, Mục 12). Không huấn luyện, chỉ đọc tệp.

    python experiments/skill_probe_report.py

Đọc `episodes.csv` và các tệp chấm của hai nhánh (runs/more-levels/skill-6-4-from-new8, ...-from-old8), in:
  1. số chính: số bước tới khi tỉ lệ chạm cờ lúc học (100 lượt gần nhất) lần đầu >= 0,3 (và 0,1, 0,5), tỉ số tăng tốc;
  2. chấm checkpoint cuối (100 lượt seed 7 + 100 lượt seed 11);
  3. q (x trung bình / 2.244) và tỉ lệ chạm cờ lúc học theo từng 25 nghìn bước;
  4. tỉ lệ chết theo vùng Z1–Z7 (số lượt chết trong vùng / số lượt tới vùng) ở 1/3 đầu và 1/3 cuối phép đo.
Bước tính từ điểm xuất phát 9.998.336 (bước riêng trên 6-4).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END, FLAG_X = 9_998_336, 10_297_344, 2244
ARMS = {"mới (từ 8/8, đã học 1-4)": "runs/more-levels/skill-6-4-from-new8",
        "cũ (từ 8 màn cũ)": "runs/more-levels/skill-6-4-from-old8"}
ZONES = [("Z1 hố 1", 0, 256), ("Z2 thanh lửa trần", 256, 400), ("Z3 hố 2", 400, 500), ("Z4 hố 3, thanh lửa", 500, 700),
         ("Z5 hành lang", 700, 1150), ("Z6 đoạn thấp", 1150, 1556), ("Z7 cuối, Bowser", 1556, 10_000)]
BIN = 25_000


def episodes(run):
    rows = list(csv.DictReader(open(ROOT / run / "episodes.csv", encoding="utf-8")))
    return [(int(r["global_step"]) - START, int(r["x_end"]), int(r["flag"])) for r in rows if r["level"] == "6-4"]


def first_reach(eps, level, window=100):
    flags = [f for _, _, f in eps]
    for i in range(window - 1, len(eps)):
        if sum(flags[i - window + 1:i + 1]) / window >= level:
            return eps[i][0]
    return None


def eval_rate(run):
    out = []
    for s in (7, 11):
        f = ROOT / run / f"eval/100-seed{s}_{END:09d}_6-4.json"
        out.append(json.load(open(f))["flag_rate"] if f.exists() else None)
    return out


def zone_table(eps):
    total = END - START
    parts = [("1/3 đầu", [e for e in eps if e[0] < total / 3]), ("1/3 cuối", [e for e in eps if e[0] >= 2 * total / 3])]
    rows = []
    for name, lo, hi in ZONES:
        cells = []
        for _, part in parts:
            reach = [e for e in part if e[1] >= lo or e[2]]
            die = [e for e in reach if not e[2] and lo <= e[1] < hi]
            cells.append(f"{len(die) / len(reach):.2f} ({len(reach)})" if reach else "–")
        rows.append((name, cells))
    return rows


def main():
    data = {name: episodes(run) for name, run in ARMS.items() if (ROOT / run / "episodes.csv").exists()}
    print("## Số chính: bước riêng tới tỉ lệ chạm cờ lúc học (100 lượt gần nhất)\n")
    print("| Nhánh | Số lượt | tới 0,1 | **tới 0,3** | tới 0,5 | Chạm cờ lúc học, 100 lượt cuối | Chấm seed 7 / 11 | **Chấm 200 lượt** |")
    print("|---|---|---|---|---|---|---|---|")
    reach = {}
    for name, eps in data.items():
        t = [first_reach(eps, v) for v in (0.1, 0.3, 0.5)]
        reach[name] = t[1]
        last = sum(f for _, _, f in eps[-100:]) / min(100, len(eps))
        ev = eval_rate(ARMS[name])
        evs = " / ".join("chưa chấm" if v is None else f"{v:.2f}" for v in ev)
        both = f"{sum(ev) / 2:.3f}" if None not in ev else "–"
        print(f"| {name} | {len(eps)} | " + " | ".join("không tới" if v is None else f"{v:,}" for v in t)
              + f" | {last:.2f} | {evs} | {both} |")
    if len(reach) == 2:
        new, old = reach.values()
        if new is None:
            print("\nTỉ số tăng tốc: nhánh mới không tới 0,3")
        else:
            print(f"\nTỉ số tăng tốc T_cũ / T_mới = {'≥ ' if old is None else ''}"
                  f"{(old if old is not None else END - START) / new:.2f}")

    print("\n## q (x trung bình / 2.244) / tỉ lệ chạm cờ lúc học, theo từng 25 nghìn bước\n")
    nb = (END - START + BIN - 1) // BIN
    print("| Nhánh | " + " | ".join(f"{i * 25}–{(i + 1) * 25}k" for i in range(nb)) + " |")
    print("|---|" + "---|" * nb)
    for name, eps in data.items():
        cells = []
        for i in range(nb):
            b = [e for e in eps if i * BIN <= e[0] < (i + 1) * BIN]
            cells.append(f"{sum(min(x, FLAG_X) for _, x, _ in b) / len(b) / FLAG_X:.2f} / {sum(f for *_, f in b) / len(b):.2f}"
                         if b else "–")
        print(f"| {name} | " + " | ".join(cells) + " |")

    print("\n## Tỉ lệ chết theo vùng (số lượt tới vùng trong ngoặc)\n")
    names = list(data)
    print("| Vùng | x | " + " | ".join(f"{n}: 1/3 đầu | {n}: 1/3 cuối" for n in names) + " |")
    print("|---|---|" + "---|---|" * len(names))
    tables = {n: zone_table(data[n]) for n in names}
    for k, (zname, lo, hi) in enumerate(ZONES):
        cells = []
        for n in names:
            cells += tables[n][k][1]
        print(f"| {zname} | {lo}–{hi if hi < 10_000 else 'cờ'} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
