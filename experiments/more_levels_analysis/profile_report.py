"""Tóm tắt tệp của policy_profile.py theo từng điểm chết (docs/more-levels.md, Mục 9).

    python experiments/more_levels_analysis/profile_report.py <tệp.json> [<tệp.json> ...]

Với mỗi điểm: số lượt chết; trong các lượt đó, tỉ lệ "cứu" được khi từ T − k bước
    greedy   luôn chọn hành động mạnh nhất (1 lượt mỗi k),
    sample   lấy mẫu lại (4 lượt mỗi k),
và độ chắc của chính sách trong khoảng x của điểm: entropy trung bình, xác suất hành động mạnh nhất, phần bước lấy mẫu
trúng hành động không phải mạnh nhất. So lượt chết với lượt qua được cùng khoảng x.
"""
import json
import sys
from collections import defaultdict

import numpy as np

SPOTS = {
    "5-2": [("Búa Bro", 1856, 2016), ("hố sau đám bọ đen", 2336, 2496), ("bậc thang cuối", 2912, 3072)],
    "5-1": [("Goomba + rùa sau hố", 1920, 2016), ("hai ống cây ăn thịt", 2592, 2688), ("x 2800–2911", 2800, 2912),
            ("x 1696–1807", 1696, 1808)],
}


def spot_of(lv, x):
    for name, a, b in SPOTS[lv]:
        if a <= x < b:
            return name
    return "chỗ khác"


def window(trace, a, b, last=None):
    rows = [t for t in trace if a - 96 <= t[0] < b]
    if last is not None:
        rows = trace[-last:]
    if not rows:
        return None
    arr = np.array(rows, dtype=float)
    return arr[:, 1].mean(), arr[:, 2].mean(), 1 - arr[:, 3].mean(), len(rows)


for path in sys.argv[1:]:
    d = json.load(open(path))
    lv, eps = d["level"], d["episodes"]
    print(f"\n=== {path}: {lv}, {sum(e['flag'] for e in eps)}/{len(eps)} chạm cờ ===")
    by = defaultdict(list)
    for e in eps:
        if not e["flag"]:
            by[spot_of(lv, e["x_end"])].append(e)
    ks = sorted({int(k) for e in eps if not e["flag"] for k in e.get("rescue", {})})
    print("| điểm | chết | " + " | ".join(f"cứu greedy k={k}" for k in ks) + " | " +
          " | ".join(f"cứu lấy mẫu k={k}" for k in ks) + " |")
    print("|---|---|" + "---|" * (2 * len(ks)))
    for name in [s[0] for s in SPOTS[lv]] + ["chỗ khác"]:
        es = by.get(name, [])
        if not es:
            continue
        g = [np.mean([e["rescue"][str(k)]["greedy"]["passed"] for e in es if str(k) in e["rescue"]]) for k in ks]
        s = [np.mean([e["rescue"][str(k)]["sample"]["passed"] for e in es if str(k) in e["rescue"]]) for k in ks]
        print(f"| {name} | {len(es)} | " + " | ".join(f"{v:.0%}" for v in g) + " | " +
              " | ".join(f"{v:.0%}" for v in s) + " |")
    print("\nđộ chắc trong khoảng x của điểm (từ x đầu − 96): entropy / p(mạnh nhất) / phần bước lấy mẫu lệch mạnh nhất")
    for name, a, b in SPOTS[lv]:
        died = [window(e["trace"], a, b) for e in eps if not e["flag"] and a <= e["x_end"] < b]
        passed = [window(e["trace"], a, b) for e in eps if e["flag"] or e["x_end"] >= b]
        died, passed = [w for w in died if w], [w for w in passed if w]
        f = lambda ws: (" / ".join(f"{np.mean([w[i] for w in ws]):.2f}" for i in range(3)) + f" ({len(ws)} lượt)"
                        if ws else "–")
        print(f"  {name}: lượt chết {f(died)}; lượt qua {f(passed)}")
    allw = [window(e["trace"], 0, 10 ** 6) for e in eps]
    print("  cả màn: " + " / ".join(f"{np.mean([w[i] for w in allw]):.2f}" for i in range(3)))
    # 16 bước cuối của lượt chết so với cả lượt
    last16 = [window(e["trace"], 0, 0, last=16) for e in eps if not e["flag"] and len(e["trace"]) >= 16]
    if last16:
        print("  16 bước cuối của lượt chết: " + " / ".join(f"{np.mean([w[i] for w in last16]):.2f}" for i in range(3)))
