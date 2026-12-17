"""2-3: thời điểm cất cánh (chặng 1) so với Y cuối, chỉ đọc progress.csv và JSON chấm có sẵn.
python takeoff23.py <runs/2-3/tuning>
"""
import csv, json, os, re, sys
import numpy as np
from scipy import stats

T = sys.argv[1]
FINAL = 2457600


def cfg(run):
    txt = open(os.path.join(T, run, "config.yaml"), encoding="utf-8").read()
    m = re.search(r"^resume:\s*(\S+)", txt, re.M)
    res = m.group(1) if m else "null"
    arch = re.search(r"arch:\s*(\S+)", txt)
    return res, (arch.group(1) if arch else "nature")


def root(run):
    """lineage root (from-scratch run) following resume:"""
    chain = [run]
    while True:
        res, _ = cfg(chain[-1])
        if res == "null":
            return chain
        prev = res.split("/")[-3]
        if not os.path.isdir(os.path.join(T, prev)):
            return chain + ["?" + prev]
        chain.append(prev)


def Y(run, step=FINAL):
    tot = 0
    for s in (7, 11):
        f = os.path.join(T, run, "eval", f"100-seed{s}_{step:09d}.json")
        if not os.path.exists(f):
            return None
        tot += round(json.load(open(f))["flag_rate"] * 100)
    return tot


def takeoff(run, thr):
    rows = list(csv.DictReader(open(os.path.join(T, run, "progress.csv"))))
    s = np.array([int(r["global_step"]) for r in rows]); f = np.array([float(r["flag_rate"]) for r in rows])
    fm = np.convolve(f, np.ones(5) / 5, mode="valid"); sm = s[4:]
    hit = np.flatnonzero(fm >= thr)
    return (int(sm[hit[0]]) if len(hit) else None), float(fm[np.argmin(abs(sm - 1843200))]) if sm[-1] >= 1843200 else None


rows = []
EXCL = set(sys.argv[2:])
for run in sorted(os.listdir(T)):
    if not os.path.isdir(os.path.join(T, run)):
        continue
    y = Y(run)
    if y is None:
        continue
    chain = root(run)
    r0 = chain[-1]
    if r0 in EXCL:
        continue
    if r0.startswith("?"):
        print("skip (root missing):", run, chain); continue
    t05, f184 = takeoff(r0, 0.5)
    t03, _ = takeoff(r0, 0.3)
    _, arch = cfg(r0)
    rows.append((run, r0, len(chain), arch, y, t03, t05, f184))

print("%-40s %-40s %s %-7s %4s %8s %8s %6s" % ("lượt cuối (2,46M)", "gốc từ đầu", "chặng", "mạng", "Y", "t0.3", "t0.5", "cờ@1.84M"))
for r in rows:
    print("%-40s %-40s %5d %-7s %4d %8s %8s %6s" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], "%.2f" % r[7] if r[7] is not None else "-"))

ok = [r for r in rows if r[6] is not None]
y = np.array([r[4] for r in ok]); t = np.array([r[6] for r in ok]); t3 = np.array([r[5] for r in ok])
print("\nn = %d lượt có Y ở 2,46M (gốc khác nhau: %d)" % (len(ok), len(set(r[1] for r in ok))))
print("Spearman(t0.5, Y) = %+.2f (p %.3f); Spearman(t0.3, Y) = %+.2f" % (*stats.spearmanr(t, y), stats.spearmanr(t3, y)[0]))
f = np.array([r[7] for r in ok if r[7] is not None]); yf = np.array([r[4] for r in ok if r[7] is not None])
print("Spearman(cờ lúc học ở 1,84M, Y) = %+.2f (n %d)" % (stats.spearmanr(f, yf)[0], len(f)))
# one row per root (avoid counting a shared stage 1 twice)
seen = {}
for r in ok:
    seen.setdefault(r[1], []).append(r)
uy = np.array([np.mean([q[4] for q in v]) for v in seen.values()]); ut = np.array([v[0][6] for v in seen.values()])
print("mỗi gốc một điểm (Y trung bình các nhánh): n %d, Spearman %+.2f (p %.3f)" % (len(uy), *stats.spearmanr(ut, uy)))
print("Y: trung bình %.1f, độ lệch %.1f" % (y.mean(), y.std(ddof=1)))
