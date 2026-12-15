"""Tạo evals.csv cho các lần chạy nộp từ các tệp eval/100-seed<S>_<bước>.json đã có.

Các lần chạy nộp đặt eval_episodes: 0 nên train_joint.py không tự ghi evals.csv. Thay vào đó nhóm
đánh giá riêng 100 lượt ở mỗi checkpoint theo giao thức của evaluate.py (NOOP 0-30 bước đầu lượt,
lấy mẫu hành động, không mẹo huấn luyện). Script này ghép các tệp đó thành evals.csv với đúng các cột
mà train_joint.py ghi: global_step, level, flag_rate, x_pos (x cuối mỗi lượt, cách nhau bởi dấu cách).

Mặc định dùng seed 7 (có ở mọi checkpoint), nên mỗi (checkpoint, màn) đúng một dòng như train_joint.py.

  python experiments/make_evals_csv.py              # bốn lần chạy nộp
  python experiments/make_evals_csv.py <run_dir>... # thư mục khác
"""
import csv
import glob
import json
import os
import re
import sys

SUBMITTED_RUNS = [
    "runs/1-1/confirm/c1-e0-f1-g0-seed4",
    "runs/4-1/tuning/fast-819k",
    "runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1",
    "runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1",
]
SEED = 7
PATTERN = re.compile(rf"^100-seed{SEED}_(\d+)\.json$")


def make(run_dir):
    rows = []
    for path in glob.glob(os.path.join(run_dir, "eval", f"100-seed{SEED}_*.json")):
        match = PATTERN.match(os.path.basename(path))
        if not match:
            continue
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        step = int(match.group(1))
        if int(res["global_step"]) != step:
            raise ValueError(f"{path}: global_step {res['global_step']} khác tên tệp {step}")
        if len(res["x_pos"]) != res["episodes"]:
            raise ValueError(f"{path}: {len(res['x_pos'])} giá trị x_pos cho {res['episodes']} lượt")
        rows.append({"global_step": step, "level": res["level"], "flag_rate": res["flag_rate"],
                     "x_pos": " ".join(map(str, res["x_pos"]))})
    if not rows:
        raise SystemExit(f"{run_dir}: không có tệp eval/100-seed{SEED}_*.json")
    rows.sort(key=lambda r: (r["global_step"], r["level"]))
    out = os.path.join(run_dir, "evals.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["global_step", "level", "flag_rate", "x_pos"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{out}: {len(rows)} dòng, " + ", ".join(f"{r['global_step']}={r['flag_rate']:.2f}" for r in rows))


if __name__ == "__main__":
    for run in sys.argv[1:] or SUBMITTED_RUNS:
        make(run)
