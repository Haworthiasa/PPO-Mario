import json, sys
from pathlib import Path
from scipy import stats
D = Path("abl-4-1")
cl = [(1700, 2000), (2000, 2700), (2700, 3100)]
rows = {}
for d in sorted(p for p in D.iterdir() if p.is_dir()):
    xs = []
    for sd in (7, 11):
        j = json.loads((d / "eval" / f"100-seed{sd}_000614400.json").read_text())
        xs += [x for x in j["x_pos"] if x < 3590]
    c = [sum(lo <= x < hi for x in xs) for lo, hi in cl]
    rows[d.name] = (len(xs), c)
    print(f"{d.name:12s} fails {len(xs):3d}  1700-2000 {c[0]:3d}  2000-2700 {c[1]:3d}  2700-3100 {c[2]:3d}")
for k, (lo, hi) in enumerate(cl):
    a = [rows[n][1][k] for n in rows if n.startswith("stack1")]
    c = [rows[n][1][k] for n in rows if n.startswith("control")]
    ka = [rows[n][1][k] for n in rows if n.startswith("kloff")]
    print(f"cluster {lo}-{hi}: per-run fail COUNTS stack1 {a} control {c} kloff {ka}; "
          f"MW stack1 vs control p {stats.mannwhitneyu(a, c, alternative='two-sided').pvalue:.3f}")
