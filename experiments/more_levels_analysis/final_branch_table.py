"""Bảng chấm checkpoint cuối của nhánh 8 màn từ 4M (docs/more-levels.md, Mục 11), so với chấm cuối của lượt 8 màn cũ.

    python experiments/more_levels_analysis/final_branch_table.py

Nhánh: runs/more-levels/eight-from-old-4m/eval/100-seed{7,11}_009998336_<màn>.json (evaluate.py).
Lượt cũ: runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed{7,11}/deaths-<màn>/deaths.json (cùng 100 lượt,
cùng seed; mỗi phần tử có cause = 'flag' khi chạm cờ).
"""
import json
from pathlib import Path

NEW = Path("runs/more-levels/eight-from-old-4m/eval")
OLD = Path("runs/8-levels/from-scratch-10m/eval")
L = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4"]


def new_rate(lv, s):
    p = NEW / f"100-seed{s}_009998336_{lv}.json"
    return json.loads(p.read_text())["flag_rate"] if p.exists() else None


def old_rate(lv, s):
    p = OLD / f"step-009998336-100ep-seed{s}" / f"deaths-{lv}" / "deaths.json"
    if not p.exists():
        return None
    eps = json.loads(p.read_text())
    return sum(e["cause"] == "flag" for e in eps) / len(eps)


def fmt(v):
    return "–" if v is None else f"{v:.2f}"


passed = 0
print("| Màn | Nhánh seed 7 | Nhánh seed 11 | **Nhánh (200 lượt)** | Lượt cũ (200 lượt) | ≥ 0,8 |")
print("|---|---|---|---|---|---|")
for lv in L:
    n7, n11 = new_rate(lv, 7), new_rate(lv, 11)
    o = [old_rate(lv, s) for s in (7, 11)]
    nm = None if None in (n7, n11) else (n7 + n11) / 2
    om = None if None in o else sum(o) / 2
    ok = nm is not None and nm >= 0.8
    passed += ok
    print(f"| {lv} | {fmt(n7)} | {fmt(n11)} | **{fmt(nm)}** | {fmt(om)} | {'có' if ok else 'không'} |")
o21 = [old_rate("2-1", s) for s in (7, 11)]
print(f"| (2-1, chỉ lượt cũ) | | | | {fmt(None if None in o21 else sum(o21) / 2)} | |")
print(f"số màn ≥ 0,8: {passed}/8")
