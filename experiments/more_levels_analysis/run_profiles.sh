#!/usr/bin/env bash
# Chạy policy_profile.py cho 5-1 và 5-2: checkpoint cuối của lượt 9 màn (seed 7 và 11) và của lượt 8 màn (seed 7).
# Chỉ dùng CPU, mỗi tiến trình một luồng. Chạy từ gốc repo trong WSL:
#   bash experiments/more_levels_analysis/run_profiles.sh
set -u
cd "$(dirname "$0")/../.."
P=experiments/more_levels_analysis/policy_profile.py
N=runs/more-levels/nine-from-scratch
O=runs/8-levels/from-scratch-10m
mkdir -p "$N/eval/profile" "$O/eval/profile"
run() {  # ckpt level seed out
  OMP_NUM_THREADS=1 ~/.venvs/mario-ppo/bin/python "$P" --ckpt "$1" --level "$2" --seed "$3" --episodes 100 \
    --rescue 6 16 40 --resample 4 --out "$4" > "$4.log" 2>&1
}
run "$N/checkpoints/step_009999360.pt" 5-2 7 "$N/eval/profile/5-2-seed7.json" &
run "$N/checkpoints/step_009999360.pt" 5-2 11 "$N/eval/profile/5-2-seed11.json" &
run "$N/checkpoints/step_009999360.pt" 5-1 7 "$N/eval/profile/5-1-seed7.json" &
run "$N/checkpoints/step_009999360.pt" 5-1 11 "$N/eval/profile/5-1-seed11.json" &
run "$O/checkpoints/step_009998336.pt" 5-2 7 "$O/eval/profile/5-2-seed7.json" &
run "$O/checkpoints/step_009998336.pt" 5-1 7 "$O/eval/profile/5-1-seed7.json" &
wait
echo "xong: $(ls $N/eval/profile/*.json $O/eval/profile/*.json 2>/dev/null | wc -l) tệp"
