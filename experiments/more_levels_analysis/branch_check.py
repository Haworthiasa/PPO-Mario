"""Kiểm cuối một chặng của nhánh 8 màn đi tiếp từ checkpoint 4M của lượt 8 màn cũ (docs/more-levels.md, Mục 11).

    python experiments/more_levels_analysis/branch_check.py <bước tổng đầu chặng> [thư mục nhánh]

In cho từng màn:
- chạm cờ lúc học và q = x trung bình / x của cờ, trung bình 9 dòng KẾT THÚC tại mốc kiểm (cùng cửa sổ với
  eight_check.py); với 7 màn chung, so với lượt 8 màn cũ ở cùng bước tổng (cùng đường tới 4M, cùng lưới 4.096 mẫu);
- phần bước trong chặng và bước riêng tính từ 4M (allocation.csv);
- màn đã từng ≥ 0,9 chưa (trung bình 9 dòng tại một dòng bất kỳ của nhánh) và có bị quên không (luật quên: từng ≥ 0,9
  mà ở mốc kiểm dưới 0,70).
Với 5-2: tỉ lệ chết lúc học ở ba chỗ hẹp (episodes.csv), trong chặng này: số lượt chết trong khoảng x / số lượt tới
đầu khoảng. Với 1-4: chạm cờ lúc học theo bước riêng tính từ 4M.
"""
import csv
import sys

import numpy as np

RUN = "runs/more-levels/eight-from-old-4m"
OLD = "runs/8-levels/from-scratch-10m"
L = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4"]
BRANCH_START = 4_001_792
FLAG_X = {r["level"]: int(r["x"]) for r in csv.DictReader(open("runs/level-lengths/level-lengths.csv"))}
SPOTS_52 = [("Búa Bro", 1856, 2016), ("hố sau đám bọ đen", 2336, 2496), ("bậc thang cuối", 2912, 3072)]
K = 9


def values(rows, name):
    return np.array([float(r.get(name) or "nan") for r in rows])


def trailing(v, idx):
    w = v[max(0, idx - K + 1): idx + 1]
    return float(np.nanmean(w)) if np.isfinite(w).any() else float("nan")


def rolling_max(v):
    return max((trailing(v, i) for i in range(K - 1, len(v))), default=float("nan"))


def main():
    start = int(sys.argv[1])
    run = sys.argv[2] if len(sys.argv) > 2 else RUN
    full = list(csv.DictReader(open(f"{run}/progress.csv")))
    new = [r for r in full if int(r["global_step"]) > start]
    end = int(new[-1]["global_step"])
    old = list(csv.DictReader(open(f"{OLD}/progress.csv")))
    go = np.array([int(r["global_step"]) for r in old])
    i = min(int(np.searchsorted(go, end)), len(old) - 1)
    if go[i] != end:
        print(f"CẢNH BÁO: lượt cũ không có dòng ở đúng bước {end:,}; dùng dòng {int(go[i]):,}")
    al_all = list(csv.DictReader(open(f"{run}/allocation.csv")))
    al = [r for r in al_all if int(r["global_step"]) > start]
    tot = sum(sum(int(r.get(f"steps_{lv}") or 0) for lv in L) for r in al) or 1
    lr_at = 1 - end / 9_998_336
    print(f"chặng {start:,} → {end:,} ({len(new)} dòng); lượt cũ ở {int(go[i]):,}; tốc độ học còn {lr_at:.0%} của 2e-4")
    print("| màn | chạm cờ nhánh / cũ | q nhánh / cũ | phần bước chặng | bước riêng từ 4M | từng ≥ 0,9 |")
    print("|---|---|---|---|---|---|")
    forget, last = [], len(new) - 1
    for lv in L:
        f_new = trailing(values(new, f"flag_rate_{lv}"), last)
        q_new = trailing(values(new, f"x_pos_{lv}"), last) / FLAG_X[lv]
        share = sum(int(r.get(f"steps_{lv}") or 0) for r in al) / tot
        own = sum(int(r.get(f"steps_{lv}") or 0) for r in al_all)
        ever = rolling_max(values(full, f"flag_rate_{lv}")) >= 0.9
        if lv in [c.replace("flag_rate_", "") for c in old[0] if c.startswith("flag_rate_")]:
            f_old = trailing(values(old, f"flag_rate_{lv}"), i)
            q_old = trailing(values(old, f"x_pos_{lv}"), i) / FLAG_X[lv]
            cmp = f"{f_new:.2f} / {f_old:.2f} | {q_new:.2f} / {q_old:.2f}"
        else:
            cmp = f"{f_new:.2f} / – | {q_new:.2f} / –"
        if ever and f_new < 0.70:
            forget.append(lv)
        print(f"| {lv} | {cmp} | {share:.0%} | {own / 1e3:.0f}k | {'có' if ever else 'chưa'} |")
    print(f"luật quên: {'BÁO (' + ', '.join(forget) + ')' if forget else 'không báo'}")
    try:
        eps = [e for e in csv.DictReader(open(f"{run}/episodes.csv"))
               if e["level"] == "5-2" and int(e["global_step"]) > start]
    except FileNotFoundError:
        eps = []
    if eps:
        xs = [(int(e["x_end"] or 0), int(e["flag"])) for e in eps]
        parts = []
        for name, a, b in SPOTS_52:
            reach = sum(1 for x, f in xs if f or x >= a)
            die = sum(1 for x, f in xs if not f and a <= x < b)
            parts.append(f"{name} {die}/{reach} ({die / reach:.2f})" if reach else f"{name} –")
        print(f"5-2 trong chặng ({len(xs)} lượt, chạm cờ {sum(f for _, f in xs)}): " + "; ".join(parts))
    stuck_check(run, start, end, full, al, tot)


def zones(rows):
    """{vùng 256 px: (số lượt chết trong vùng, số lượt tới đầu vùng)} của danh sách (x cuối, chạm cờ)."""
    out = {}
    for z in range(0, max((x for x, _ in rows), default=0) + 1, 256):
        reach = sum(1 for x, f in rows if f or x >= z)
        die = sum(1 for x, f in rows if not f and z <= x < z + 256)
        if reach:
            out[z] = (die, reach)
    return out


def stuck_check(run, start, end, full, al, tot):
    """Luật kẹt (Mục 11.6): vùng 256 px chết ≥ 0,6 với ≥ 100 lượt tới trong chặng, không giảm so với khoảng dài bằng
    chặng ngay trước; chạm cờ của màn tăng < 0,05 trong chặng; phần bước của màn ≥ 20%."""
    try:
        eps = list(csv.DictReader(open(f"{run}/episodes.csv")))
    except FileNotFoundError:
        return
    prev_start = max(BRANCH_START, start - (end - start))
    first = next((k for k, r in enumerate(full) if int(r["global_step"]) > start), 0)
    flagged = []
    for lv in L:
        cur = [(int(e["x_end"] or 0), int(e["flag"])) for e in eps
               if e["level"] == lv and start < int(e["global_step"]) <= end]
        prev = [(int(e["x_end"] or 0), int(e["flag"])) for e in eps
                if e["level"] == lv and prev_start < int(e["global_step"]) <= start]
        zc, zp = zones(cur), zones(prev)
        fl = values(full, f"flag_rate_{lv}")
        gain = trailing(fl, len(full) - 1) - trailing(fl, first + K - 1) if len(full) > first + K else float("nan")
        share = sum(int(r.get(f"steps_{lv}") or 0) for r in al) / tot
        for z, (d, n) in zc.items():
            rate = d / n
            p = zp.get(z)
            prate = p[0] / p[1] if p and p[1] else float("nan")
            if rate >= 0.6 and n >= 100 and not (prate - rate > 0.05):
                note = "KẸT" if gain < 0.05 and share >= 0.20 else "vùng nguy (chưa đủ điều kiện kẹt)"
                flagged.append(f"{lv} x {z}–{z + 255}: {d}/{n} ({rate:.2f}; trước {prate:.2f}); chạm cờ tăng "
                               f"{gain:+.2f}, phần bước {share:.0%} → {note}")
    print("luật kẹt: " + ("; ".join(flagged) if flagged else "không có vùng nào ≥ 0,6 với ≥ 100 lượt tới"))


if __name__ == "__main__":
    main()
