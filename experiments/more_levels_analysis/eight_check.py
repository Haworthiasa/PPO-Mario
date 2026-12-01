"""Kiểm cuối một chặng của lượt 8 màn chạy từ đầu (docs/more-levels.md, Mục 10) và áp các luật ghi trước.

    python experiments/more_levels_analysis/eight_check.py <bước tổng đầu chặng>

So từng màn với lượt 8 màn cũ ở cùng bước tổng (cùng lưới đoạn thu 4.096 mẫu từ bước 0, nên các mốc trùng nhau):
- chạm cờ lúc học (100 lượt gần nhất của progress.csv);
- q = x trung bình lúc học / x của cờ.
Cả hai lượt dùng CÙNG một cửa sổ: trung bình 9 dòng KẾT THÚC tại mốc kiểm (lượt mới: 9 dòng cuối của chặng; lượt cũ:
dòng ở mốc và 8 dòng trước nó). Không dùng cửa sổ có tâm, vì ở cuối chặng nó chỉ còn 5 dòng thật, còn ở lượt cũ nó lấy
cả 4 dòng sau mốc.
Luật "chậm" (dừng để phân tích lại): có ít nhất hai màn cũ mà chạm cờ thấp hơn lượt cũ quá 0,15, hoặc q thấp hơn quá
0,10. Luật quên: một màn đã từng ≥ 0,9 (trung bình 9 dòng kết thúc tại một dòng bất kỳ) mà ở mốc kiểm dưới 0,70 thì từ
chặng sau dùng sàn 5%. Với 1-4 ở cuối chặng 1: q ≥ 0,6 là kỳ vọng, q < 0,3 là ngưỡng báo động.
"""
import csv
import sys

import numpy as np

NEW = "runs/more-levels/eight-from-scratch"
OLD = "runs/8-levels/from-scratch-10m"
L = ["1-1", "3-1", "3-2", "4-1", "5-1", "5-2", "6-1", "1-4"]
FLAG_X = {r["level"]: int(r["x"]) for r in csv.DictReader(open("runs/level-lengths/level-lengths.csv"))}
K = 9


def values(rows, name):
    return np.array([float(r.get(name) or "nan") for r in rows])


def trailing(v, idx):
    """Trung bình K dòng kết thúc tại idx (bỏ ô trống)."""
    w = v[max(0, idx - K + 1): idx + 1]
    return float(np.nanmean(w)) if np.isfinite(w).any() else float("nan")


def rolling_max(v):
    return max((trailing(v, i) for i in range(K - 1, len(v))), default=float("nan"))


def main():
    global NEW
    start = int(sys.argv[1])
    if len(sys.argv) > 2:  # chỉ để kiểm script: so một lượt khác (ví dụ chính lượt cũ) với lượt cũ
        NEW = sys.argv[2]
    full = list(csv.DictReader(open(f"{NEW}/progress.csv")))
    new = [r for r in full if int(r["global_step"]) > start]
    old = list(csv.DictReader(open(f"{OLD}/progress.csv")))
    end = int(new[-1]["global_step"])
    go = np.array([int(r["global_step"]) for r in old])
    i = int(np.searchsorted(go, end))
    if i >= len(old) or go[i] != end:
        print(f"CẢNH BÁO: lượt cũ không có dòng ở đúng bước {end:,}; dùng dòng {int(go[min(i, len(go) - 1)]):,}")
        i = min(i, len(old) - 1)
    try:  # chặng 1 không có allocation.csv: mỗi màn cố định trên 2 môi trường, tức 1/8 số bước
        al = [r for r in csv.DictReader(open(f"{NEW}/allocation.csv")) if int(r["global_step"]) > start]
    except FileNotFoundError:
        al = [{f"steps_{lv}": 1 for lv in L}]
    tot = sum(sum(int(r.get(f"steps_{lv}") or 0) for lv in L) for r in al) or 1
    print(f"chặng {start:,} → {end:,} ({len(new)} dòng); lượt cũ ở {int(go[i]):,}; cửa sổ {K} dòng kết thúc tại mốc")
    print("| màn | chạm cờ mới / cũ | q mới / cũ | phần bước trong chặng | từng ≥ 0,9 |")
    print("|---|---|---|---|---|")
    slow, forget = [], []
    last = len(new) - 1
    for lv in L:
        f_new = trailing(values(new, f"flag_rate_{lv}"), last)
        q_new = trailing(values(new, f"x_pos_{lv}"), last) / FLAG_X[lv]
        share = sum(int(r.get(f"steps_{lv}") or 0) for r in al) / tot
        ever = rolling_max(values(full, f"flag_rate_{lv}")) >= 0.9
        if lv != "1-4":
            f_old = trailing(values(old, f"flag_rate_{lv}"), i)
            q_old = trailing(values(old, f"x_pos_{lv}"), i) / FLAG_X[lv]
            if f_new < f_old - 0.15 or q_new < q_old - 0.10:
                slow.append(lv)
            cmp = f"{f_new:.2f} / {f_old:.2f} | {q_new:.2f} / {q_old:.2f}"
        else:
            note = " (báo động: q < 0,3)" if q_new < 0.3 else (" (thấp hơn kỳ vọng 0,6, vẫn đi tiếp)" if q_new < 0.6
                                                                 else "")
            cmp = f"{f_new:.2f} / – | {q_new:.2f}{note} / –"
        if ever and f_new < 0.70:
            forget.append(lv)
        print(f"| {lv} | {cmp} | {share:.0%} | {'có' if ever else 'chưa'} |")
    if len(new) < K:
        print(f"CẢNH BÁO: chặng chỉ có {len(new)} dòng, ít hơn {K}")
    print(f"luật chậm: {'BÁO (' + ', '.join(slow) + '): dừng, phân tích lại' if len(slow) >= 2 else 'không báo'}"
          f"{' (một màn: ' + slow[0] + ')' if len(slow) == 1 else ''}")
    print(f"luật quên: {'BÁO (' + ', '.join(forget) + '): chặng sau sàn 5%' if forget else 'không báo'}")


if __name__ == "__main__":
    main()
