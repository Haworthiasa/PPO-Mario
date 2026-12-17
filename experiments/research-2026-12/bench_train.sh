#!/usr/bin/env bash
# Đo tốc độ cả vòng học (thu dữ liệu + cập nhật PPO) ở 1-1, mỗi biến thể 102.400 bước, chạy LẦN LƯỢT và một mình trên máy.
#   bash research/bench_train.sh
# Kết quả: runs/research/bench/train-<tên>/progress.csv, và bảng tóm tắt runs/research/bench/train.json.
set -u
cd "$(dirname "$0")/.."
PY="$HOME/PPO-Mario-wsl/.venv/bin/python"
CFG=configs/group-1-1-fast.yaml
ROOT=runs/research/bench
mkdir -p "$ROOT"
COMMON="algo.total_steps=102400 checkpoint_every=10000000 seed=1"
run() {
  local name=$1; shift
  local dir=$ROOT/train-$name
  [ -f "$dir/progress.csv" ] && [ "$(tail -1 "$dir/progress.csv" | cut -d, -f1)" = "102400" ] && return 0
  rm -rf "$dir"; mkdir -p "$dir"
  { git rev-parse HEAD; git status --porcelain mario_ppo configs; git diff HEAD -- mario_ppo; } > "$dir/code-version.txt"
  echo "$(date '+%F %T') bench $name: $*"
  "$PY" -u -m mario_ppo.train_joint --config "$CFG" run_dir="$dir" $COMMON "$@" > "$dir/train.log" 2>&1
}
run nature-16x256
run impala-16x256 model.arch=impala
run nature-8x512 algo.num_envs=8 algo.num_steps=512
run nature-32x128 algo.num_envs=32 algo.num_steps=128
run nature-size64 env.size=64 model.obs_size=64
run nature-size96 env.size=96 model.obs_size=96
run nature-epochs4 algo.update_epochs=4
"$PY" research/summarize_bench.py "$ROOT" > "$ROOT/train.json"
echo "$(date '+%F %T') bench xong"
