"""Kiểm độ vững của luật ở 6,5M: chạy lại phần phát lại + Monte Carlo của decide_6m5.py với k và độ chênh chấm khác.

  python decide_alt.py kq [d_mean d_sd]  # k như luật đã chốt (bình phương nhỏ nhất theo q)
  python decide_alt.py kc [d_mean d_sd]  # k sao cho mô hình đi qua chạm cờ đo được ở 6,5M (như cách lấy c của 7-1)
  python decide_alt.py kf [d_mean d_sd]  # k bình phương nhỏ nhất theo chạm cờ thay vì theo q
d: điểm chấm = chạm cờ lúc học cuối + chuẩn(d_mean, d_sd); luật đã chốt dùng 0,05 / 0,05.
"""
import sys

SP = "experiments/more_levels_analysis/"
KC = {'1-1': 1.84, '3-1': 1.32, '3-2': 0.63, '4-1': 1.28, '5-1': 1.29, '5-2': 1.04, '6-1': 1.3}
KF = {'1-1': 1.49, '3-1': 1.53, '3-2': 0.72, '4-1': 1.61, '5-1': 1.52, '5-2': 0.96, '6-1': 1.56}
which = sys.argv[1]
dm, ds = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("0.05", "0.05")
src = open(SP + "decide_6m5.py", encoding="utf-8").read()
head, tail = src.split("for dk in (-0.1, 0.0, 0.1):")
assert "rng.normal(0.05, 0.05)" in tail
tail = tail.replace("rng.normal(0.05, 0.05)", f"rng.normal({dm}, {ds})")
ns = {}
exec(head, ns)
if which != "kq":
    ns["kfit"].update(KC if which == "kc" else KF)
print(f"== k {which}, d ~ chuẩn({dm}; {ds}): " + ", ".join(f"{lv} {v:.2f}" for lv, v in ns["kfit"].items()))
exec("for dk in (-0.1, 0.0, 0.1):" + tail, ns)
