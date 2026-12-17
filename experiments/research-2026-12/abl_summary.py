"""Bảng kết quả một nhóm của đợt so sánh (runs/research/abl-1-1 hoặc abl-4-1): mỗi lượt một dòng, rồi mỗi nhánh
một dòng so với đối chứng chạy cùng đợt.

Thước đo (đã chốt trước khi chạy, xem 08-thi-nghiem-moi.md, Mục "Luật quyết định"):
  Y      = cờ trên 200 lượt chấm (seed 7 × 100 + seed 11 × 100) ở checkpoint cuối 614.400 bước
  Đề     = cờ trên 20 lượt seed 2026 (lệnh của đề)
  t0.5, t0.8 = bước đầu tiên mà trung bình trượt 5 dòng của tỉ lệ chạm cờ lúc học (progress.csv) đạt 0,5 / 0,8
  s7@307k, s7@410k = cờ trên 100 lượt seed 7 ở hai checkpoint giữa (để kiểm luật dừng sớm của agent G)
  Cơ chế: số epoch thực chạy trung bình, phần lần cập nhật bị target_kl dừng sớm, KL trung bình ở 25–75% lượt.
"""
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/research/abl-1-1")
GROUP = ROOT.name.replace("abl-", "")
FINAL = "000614400"
# σ đo trước khi chạy: (độ lệch chuẩn, bậc tự do). 1-1: 4 lượt cũ c1-e0-f1-g0 (seed 2–5). 4-1: σ gộp của nhóm
# (báo cáo 03, 9,6 cờ/200, 14 bậc tự do); 4-1 chưa có số đo t0.5/t0.8 cũ.
# ĐÍNH CHÍNH 17/12: báo cáo 03 ghi 20 bậc tự do (từ 14 nhóm ở 1-1 và 2-3, không có 4-1). Đợt 08 đã chạy với 14;
# tính lại với 20 thì dải 95% của 4-1 là ±21,2 thay vì ±23,0, kết luận không đổi. Giữ 14 để tái lập đúng summary.txt.
PRIOR = {"1-1": {"Y": (9.0, 3), "t08": (24203, 3), "t05": (36800, 3)},
         "4-1": {"Y": (9.6, 14)}}.get(GROUP, {})


def flags(d, n, seed, step):
    f = d / "eval" / f"{n}-seed{seed}_{step}.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    return round(j["flag_rate"] * j["episodes"])


def first(fr, th):
    for i in range(4, len(fr)):
        if sum(v for _, v in fr[i - 4:i + 1]) / 5 >= th:
            return fr[i][0]
    return None


def cfg_int(d, key, default):
    for line in (d / "config.yaml").read_text().splitlines():
        if line.strip().startswith(key + ":"):
            return int(line.split(":")[1].strip())
    return default


rows = []
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    if not (d / "progress.csv").exists():
        continue
    pr = list(csv.DictReader(open(d / "progress.csv")))
    fr = [(int(r["global_step"]), float(r["flag_rate"])) for r in pr]
    full = cfg_int(d, "update_epochs", 10) * cfg_int(d, "num_minibatches", 16)
    mb = [float(r["minibatch_updates"]) for r in pr]
    mid = pr[len(pr) // 4: 3 * len(pr) // 4]
    s7, s11 = flags(d, 100, 7, FINAL), flags(d, 100, 11, FINAL)
    arm, seed = d.name.rsplit("-s", 1)
    rows.append({"run": d.name, "arm": arm, "seed": int(seed),
                 "Y": None if s7 is None or s11 is None else s7 + s11, "de": flags(d, 20, 2026, FINAL),
                 "s7_307k": flags(d, 100, 7, "000307200"), "s7_410k": flags(d, 100, 7, "000409600"),
                 "t05": first(fr, 0.5), "t08": first(fr, 0.8), "last_step": fr[-1][0] if fr else 0,
                 "train_flag_end": round(sum(v for _, v in fr[-5:]) / 5, 3) if len(fr) >= 5 else None,
                 "eff_epochs": round(st.mean(mb) / cfg_int(d, "num_minibatches", 16), 2) if mb else None,
                 "early_stop_share": round(sum(m < full for m in mb) / len(mb), 2) if mb else None,
                 "kl_mid": round(st.mean(float(r["approx_kl"]) for r in mid), 4) if mid else None,
                 "sps": float(pr[-1]["sps"]) if pr else None,
                 "failed": (d / "FAILED").exists()})

print(f"== nhóm {GROUP}: từng lượt")
for r in rows:
    print(json.dumps(r, ensure_ascii=False))

by = defaultdict(list)
for r in rows:
    if r["Y"] is not None:
        by[r["arm"]].append(r)
ctrl = by.get("control", [])


def pooled(metric, vals):
    """σ gộp: số đo trước (nếu có) + các lượt đối chứng mới."""
    sd0, df0 = PRIOR.get(metric, (None, 0))
    ss, df = (sd0 ** 2 * df0 if sd0 else 0.0), df0
    if len(vals) >= 2:
        ss += st.variance(vals) * (len(vals) - 1)
        df += len(vals) - 1
    return (math.sqrt(ss / df), df) if df else (None, 0)


print("\n== từng nhánh (so với đối chứng mới chạy cùng đợt)"
      + (" | LUẬT ĐỢT 08: σ trước 9,6 + đối chứng, ngưỡng 1,96. Thí nghiệm 5 KHÔNG dùng khối này,"
         " xem khối Thí nghiệm 5 bên dưới" if GROUP == "4-1" else ""))
sig = {}
for metric in ("Y", "t05", "t08"):
    vals = [r[metric] for r in ctrl if r[metric] is not None]
    sig[metric] = pooled(metric, vals)
    print(f"σ gộp {metric}: {sig[metric][0] and round(sig[metric][0], 1)} (bậc tự do {sig[metric][1]})")

for arm, rs in sorted(by.items(), key=lambda kv: (kv[0] != "control", kv[0])):
    out = {"arm": arm, "n": len(rs), "Y": [r["Y"] for r in rs], "de": [r["de"] for r in rs],
           "t05": [r["t05"] for r in rs], "t08": [r["t08"] for r in rs],
           "eff_epochs": [r["eff_epochs"] for r in rs], "early_stop_share": [r["early_stop_share"] for r in rs],
           "kl_mid": [r["kl_mid"] for r in rs]}
    out["Y_mean"] = round(st.mean(out["Y"]), 1)
    if arm != "control" and ctrl:
        for metric in ("Y", "t05", "t08"):
            a = [r[metric] for r in rs]
            c = [r[metric] for r in ctrl]
            sd, df = sig[metric]
            if sd is None or any(v is None for v in a + c):
                # lượt chưa từng đạt ngưỡng: không lấy trung bình, chỉ ghi
                out[f"verdict_{metric}"] = "có lượt không đạt ngưỡng; xem từng lượt"
                continue
            dm = st.mean(a) - st.mean(c)
            se = sd * math.sqrt(1 / len(a) + 1 / len(c))
            sign_ok = metric == "Y" or all((v - st.mean(c)) * dm > 0 for v in a)
            out[f"d{metric}"] = round(dm, 1)
            out[f"band95_{metric}"] = round(1.96 * se, 1)
            out[f"verdict_{metric}"] = ("khác thật" if abs(dm) > 1.96 * se and sign_ok else
                                        "dấu hiệu" if abs(dm) > se else "không phân biệt được")
    print(json.dumps(out, ensure_ascii=False))

if GROUP == "4-1":
    # Thí nghiệm 5 (đợt theo sau, luật chốt 17/12 trước khi chạy, xem 08): σ gộp TRONG đợt từ mọi nhánh 4-1
    # (không dùng số đo trước), ngưỡng t hai phía 97,5% với đúng bậc tự do; kèm phép Mann–Whitney chính xác.
    import itertools
    T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
            11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
            20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
            29: 2.045, 30: 2.042}

    def mann_whitney_p(a, c):
        """p hai phía chính xác của Mann–Whitney (hoán vị mọi cách chia), tính hòa bằng hạng trung bình."""
        allv = a + c
        order = sorted(range(len(allv)), key=lambda i: allv[i])
        rank = [0.0] * len(allv)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and allv[order[j + 1]] == allv[order[i]]:
                j += 1
            for k in range(i, j + 1):
                rank[order[k]] = (i + j) / 2 + 1
            i = j + 1
        mean_r = (len(allv) + 1) / 2 * len(a)
        obs = abs(sum(rank[:len(a)]) - mean_r)
        combos = list(itertools.combinations(range(len(allv)), len(a)))
        hit = sum(abs(sum(rank[i] for i in cb) - mean_r) >= obs - 1e-9 for cb in combos)
        return hit / len(combos)

    ss = sum(st.variance([r["Y"] for r in rs]) * (len(rs) - 1) for rs in by.values() if len(rs) >= 2)
    dfw = sum(len(rs) - 1 for rs in by.values() if len(rs) >= 2)
    sw = math.sqrt(ss / dfw) if dfw else None
    print(f"\n== Thí nghiệm 5 (đợt theo sau): σ gộp trong đợt {sw and round(sw, 1)} (bậc tự do {dfw}), "
          f"ngưỡng t {T975.get(dfw, 1.96)}")
    cY = [r["Y"] for r in ctrl]
    for arm in ("stack1", "kloff", "kl02", "kl045"):
        rs = by.get(arm, [])
        if not rs or not cY or sw is None:
            continue
        a = [r["Y"] for r in rs]
        dm = st.mean(a) - st.mean(cY)
        se = sw * math.sqrt(1 / len(a) + 1 / len(cY))
        tc = T975.get(dfw, 1.96)
        verdict = "khác thật" if abs(dm) > tc * se else "dấu hiệu" if abs(dm) > se else "không phân biệt được"
        tail = lambda v: sum(x < 150 for x in v)
        print(json.dumps({"arm": arm, "n": len(a), "n_control": len(cY), "Y": a, "Y_mean": round(st.mean(a), 1),
                          "control_mean": round(st.mean(cY), 1), "dY": round(dm, 1), "se": round(se, 1),
                          "d_over_se": round(dm / se, 2), "band95": round(tc * se, 1), "verdict": verdict,
                          "median": st.median(a), "control_median": st.median(cY),
                          "mann_whitney_p": round(mann_whitney_p(a, cY), 3),
                          "runs_below_150": tail(a), "control_runs_below_150": tail(cY)}, ensure_ascii=False))
    print("\n== luật dừng sớm của agent G áp cho 4-1 (ngoài kế hoạch gốc): dừng nếu s7@410k < 50")
    for r in rows:
        if r["Y"] is not None:
            stop = r["s7_410k"] is not None and r["s7_410k"] < 50
            print(f"{r['run']:14s} Y {r['Y']:3d}  s7@410k {r['s7_410k']}  dừng {'CÓ' if stop else '-'}")

if GROUP == "1-1":
    print("\n== luật dừng sớm của agent G (1-1): dừng nếu s7@410k < 50, hoặc s7@307k < 20")
    for r in rows:
        if r["Y"] is None:
            continue
        stop410 = r["s7_410k"] is not None and r["s7_410k"] < 50
        stop307 = r["s7_307k"] is not None and r["s7_307k"] < 20
        print(f"{r['run']:14s} Y {r['Y']:3d}  s7@307k {r['s7_307k']}  s7@410k {r['s7_410k']}  "
              f"dừng@410k {'CÓ' if stop410 else '-'}  dừng@307k {'CÓ' if stop307 else '-'}")
