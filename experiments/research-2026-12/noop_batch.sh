#!/usr/bin/env bash
# Quét đủ 31 giá trị NOOP × 10 lượt lấy mẫu (+1 lượt argmax mỗi giá trị, chỉ để chẩn đoán) cho hai mạng 8 màn
# ở 1-4, 5-2, 3-1, bằng experiments/noop_sweep.py có sẵn. Chỉ chấm, không huấn luyện.
#   bash research/noop_batch.sh
set -u
cd "$(dirname "$0")/.."
PY="$HOME/PPO-Mario-wsl/.venv/bin/python"
OUT=runs/research/noop
OLD=docs/8-levels/8-levels.pt
NEW=$HOME/PPO-Mario-wsl/runs/8-levels/impala-opt-10m-seed1/checkpoints/step_009998336.pt
mkdir -p "$OUT"
pids=()
for lv in 1-4 5-2 3-1; do
  for spec in "old|$OLD" "impala|$NEW"; do
    IFS='|' read -r name ck <<< "$spec"
    d=$OUT/$name-$lv
    [ -f "$d/sweep.txt" ] && continue
    mkdir -p "$d"
    OMP_NUM_THREADS=2 nice -n 5 "$PY" experiments/noop_sweep.py --ckpt "$ck" --level "$lv" --per-noop 10 --seed 7 \
      --out-dir "$d" > "$d/log.txt" 2>&1 &
    pids+=($!)
  done
done
wait "${pids[@]}"
echo "$(date '+%F %T') noop xong"
