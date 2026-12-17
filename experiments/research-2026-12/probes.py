"""Zero-compute exploratory probes on existing research data (no training, no eval).
Usage: python probes.py <du-lieu dir>"""
import csv, json, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from scipy import stats

D = Path(sys.argv[1])
FLAG = {"abl-4-1": 3593, "abl-1-1": 3161}
rng = np.random.default_rng(0)


def runs(g):
    rows = {}
    for line in (D / g / "summary.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith('{"run"'):
            r = json.loads(line); rows[r["run"]] = r
    return rows


def ev(g, run, seed, step="000614400"):
    f = D / g / run / "eval" / f"100-seed{seed}_{step}.json"
    return json.loads(f.read_text()) if f.exists() else None


def train_flag_at(g, run, step):
    rows = list(csv.DictReader(open(D / g / run / "progress.csv")))
    s = np.array([int(r["global_step"]) for r in rows]); f = np.array([float(r["flag_rate"]) for r in rows])
    fm = np.convolve(f, np.ones(5) / 5, mode="valid"); sm = s[4:]
    i = int(np.argmin(abs(sm - step)))
    return fm[i], fm, sm


print("=" * 70, "\nPROBE 1: takeoff time vs final Y (4-1, 24 runs)")
R = runs("abl-4-1")
names = sorted(R)
Y = np.array([R[n]["Y"] for n in names]); T05 = np.array([R[n]["t05"] for n in names])
rho, p = stats.spearmanr(T05, Y); r, pp = stats.pearsonr(T05, Y)
print(f"Spearman(t05, Y) = {rho:+.2f} (p {p:.4f}); Pearson {r:+.2f} (p {pp:.4f})")
order = np.argsort(-T05)
print("latest takeoffs:", [(names[i], int(T05[i] / 1e3), int(Y[i])) for i in order[:6]])
print("lowest Y:", sorted([(int(Y[i]), names[i], int(T05[i] / 1e3)) for i in range(len(names))])[:5])
# still rising at the end? slope of smoothed train flag rate over the last ~100k steps
print("end-of-run slope of training flag rate (per 100k steps) and final level:")
sl = {}
for n in names:
    _, fm, sm = train_flag_at("abl-4-1", n, 614400)
    m = sm >= sm[-1] - 102400
    sl[n] = np.polyfit(sm[m] / 1e5, fm[m], 1)[0]
S = np.array([sl[n] for n in names])
print(f"  Spearman(slope, Y) = {stats.spearmanr(S, Y)[0]:+.2f}; tail runs (Y<150):",
      [(n, round(sl[n], 3), R[n]["Y"]) for n in names if R[n]["Y"] < 150],
      f"; median slope of runs Y>=180: {np.median([sl[n] for n in names if R[n]['Y'] >= 180]):.3f}")
# partial: does arm still matter after t05? residual of Y on t05
b = np.polyfit(T05 / 1e3, Y, 1); res = Y - np.polyval(b, T05 / 1e3)
print(f"  Y ~ t05 fit: Y = {b[1]:.1f} {b[0]:+.3f}*t05(k); residual sd {res.std(ddof=2):.1f} vs raw sd {Y.std(ddof=1):.1f}")
for arm in ("control", "kloff", "stack1", "kl02", "kl045"):
    idx = [i for i, n in enumerate(names) if n.startswith(arm + "-")]
    print(f"  {arm:8s} mean t05 {np.mean(T05[idx]) / 1e3:5.0f}k  mean residual {np.mean(res[idx]):+5.1f}")

print("=" * 70, "\nPROBE 4: training vs eval noise in Y")
for g in ("abl-4-1", "abl-1-1"):
    RR = runs(g); arms = defaultdict(list)
    ev_var = []; d711 = []
    for n, r in RR.items():
        a, b7 = ev(g, n, 7), ev(g, n, 11)
        y7, y11 = round(a["flag_rate"] * 100), round(b7["flag_rate"] * 100)
        arms[r["arm"]].append(y7 + y11)
        p_ = (y7 + y11) / 200; ev_var.append(200 * p_ * (1 - p_)); d711.append(y7 - y11)
    ss = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in arms.values()); df = sum(len(v) - 1 for v in arms.values())
    tot = ss / df; e = np.mean(ev_var)
    print(f"{g}: pooled var(Y) {tot:.0f} (sd {np.sqrt(tot):.1f}, df {df}); binomial eval var {e:.1f} (sd {np.sqrt(e):.1f}); "
          f"training sd ~ {np.sqrt(max(tot - e, 0)):.1f}; eval share {e / tot:.0%}")
    d = np.array(d711)
    print(f"   seed7 - seed11 per run: mean {d.mean():+.1f}, sd {d.std(ddof=1):.1f} "
          f"(binomial predicts sd {np.sqrt(np.mean(ev_var) ) :.1f})")

print("=" * 70, "\nPROBE 2: where failed episodes end (x_pos), seed 7 + 11 at 614k")
bins = np.arange(0, 3700, 128)
def fails(g, run, step="000614400", seeds=(7, 11)):
    out = []
    for sd in seeds:
        j = ev(g, run, sd, step)
        if j: out += [x for x in j["x_pos"] if x < FLAG[g] - 3]
    return out
allf = []
for n in names:
    allf += fails("abl-4-1", n)
h = Counter((x // 64) * 64 for x in allf)
print(f"4-1 all arms: {len(allf)} failed episodes of {len(names) * 200}; top 64px bins (x_start: count):")
print("  ", sorted(h.items(), key=lambda kv: -kv[1])[:12])
# define clusters from the pooled histogram
clusters = [(0, 1700), (1700, 2000), (2000, 2700), (2700, 3100), (3100, 3593)]
print("clusters:", clusters)
def share(xs):
    c = [sum(lo <= x < hi for x in xs) for lo, hi in clusters]
    return c
print(f"  {'group':22s} {'fails':>5s} " + " ".join(f"{lo}-{hi}".rjust(10) for lo, hi in clusters))
groups = {"tail runs (Y<150)": [n for n in names if R[n]["Y"] < 150],
          "good runs (Y>=180)": [n for n in names if R[n]["Y"] >= 180]}
for arm in ("control", "kloff", "stack1", "kl02", "kl045"):
    groups[arm] = [n for n in names if n.startswith(arm + "-")]
for gname, ns in groups.items():
    xs = sum((fails("abl-4-1", n) for n in ns), [])
    c = share(xs)
    print(f"  {gname:22s} {len(xs):5d} " + " ".join(f"{v:4d} ({v / max(len(xs), 1):3.0%})".rjust(10) for v in c)
          + f"   per run: {len(xs) / len(ns):.0f}")
# chi-square stack1 vs control over clusters
c1 = share(sum((fails("abl-4-1", n) for n in groups["stack1"]), []))
c0 = share(sum((fails("abl-4-1", n) for n in groups["control"]), []))
chi = stats.chi2_contingency(np.array([c0, c1]) + 0)
print(f"  stack1 vs control death-location distribution: chi2 {chi[0]:.1f}, df {chi[2]}, p {chi[1]:.3f} "
      "(episodes within a run are not independent -> optimistic)")
print("learning order (seed 7 only, pooled over 24 runs): failures by cluster at 307k / 410k / 614k")
for step in ("000307200", "000409600", "000614400"):
    xs = sum((fails("abl-4-1", n, step, (7,)) for n in names), [])
    c = share(xs)
    print(f"  {step}: {len(xs):5d} fails  " + " ".join(f"{v:5d}" for v in c))

print("=" * 70, "\nPROBE 3: is failure locked to NOOP phase? (seed 7 + 11 at 614k, permutation test)")
def noop_lock(g, run, nperm=4000):
    ep = []
    for sd in (7, 11):
        j = ev(g, run, sd)
        ep += [(nz, x < FLAG[g] - 3) for nz, x in zip(j["noop_steps"], j["x_pos"])]
    nz = np.array([e[0] for e in ep]); f = np.array([e[1] for e in ep], dtype=float)
    if f.sum() == 0:
        return None
    def stat(ff):
        s = 0.0
        for v in np.unique(nz):
            m = nz == v; k = m.sum(); s += (ff[m].sum() - k * ff.mean()) ** 2 / k
        return s
    s0 = stat(f); null = np.array([stat(rng.permutation(f)) for _ in range(nperm)])
    full = [int(v) for v in np.unique(nz) if (nz == v).sum() >= 4 and f[nz == v].mean() == 1.0]
    return (s0 / null.mean(), (null >= s0).mean(), int(f.sum()), full)
for g in ("abl-4-1", "abl-1-1"):
    RR = runs(g); out = []
    for n in sorted(RR):
        o = noop_lock(g, n)
        if o: out.append((n, RR[n]["Y"]) + o)
    sig = [o for o in out if o[3] < 0.01]
    print(f"{g}: runs with >=1 failure {len(out)}; locked at p<0.01: {len(sig)}")
    for o in sorted(out, key=lambda o: o[3])[:8]:
        print(f"   {o[0]:12s} Y {o[1]:3d} fails {o[4]:3d}  stat/null {o[2]:.2f}  p {o[3]:.4f}  NOOP always failing (n>=4): {o[5]}")

print("=" * 70, "\nPROBE 5: free stop signal = training flag rate at 410k vs Y (42 runs)")
for g in ("abl-4-1", "abl-1-1"):
    RR = runs(g); tf, s7, yy, nn = [], [], [], []
    for n in sorted(RR):
        v, _, _ = train_flag_at(g, n, 409600)
        tf.append(v); s7.append(RR[n]["s7_410k"]); yy.append(RR[n]["Y"]); nn.append(n)
    tf, s7, yy = map(np.array, (tf, s7, yy))
    print(f"{g}: Spearman(train flag@410k, Y) {stats.spearmanr(tf, yy)[0]:+.2f}; "
          f"Spearman(seed7 eval@410k, Y) {stats.spearmanr(s7, yy)[0]:+.2f}; corr(train, eval) {stats.spearmanr(tf, s7)[0]:+.2f}")
    for thr in (0.2, 0.3, 0.4):
        stop = tf < thr
        print(f"   stop if train flag@410k < {thr}: stops {stop.sum():2d}, catches Y<150 {int((stop & (yy < 150)).sum())}/"
              f"{int((yy < 150).sum())}, wrong stops Y>=180 {int((stop & (yy >= 180)).sum())}")
