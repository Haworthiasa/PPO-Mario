#!/usr/bin/env bash
# Lượt 2-3 nối tiếp từ checkpoint 1,84M của lượt C (docs/optimize-1-1.md, Mục 28): học chuyển giao từ checkpoint của
# chính nhóm (đề bài, Mục 3.4). Cấu hình C (nền B + bắt đầu lại từ chỗ hỏng), seed 1, GPU; chỉ chấm checkpoint cuối.
#   bash experiments/start_2-3_cont.sh gamma95 [tổng bước] [nền]   # γ 0,95, thưởng × 0,5 để giữ thang giá trị
#   bash experiments/start_2-3_cont.sh control [tổng bước] [nền]   # như lượt C, chỉ học thêm
#   bash experiments/start_2-3_cont.sh gamma95sharp [tổng bước] [nền]   # γ 0,95 như trên, thêm hệ số entropy −0,004
#     cố định cả chặng để chính sách sắc hơn (docs/optimize-1-1.md, Mục 29, phương án B)
#   bash experiments/start_2-3_cont.sh gamma95sharp-r12 [tổng bước] [nền]   # như gamma95sharp, bắt đầu lại từ 12 bước
#     trở lên trước chỗ chết: lưu mỗi 24 bước, tuổi bản lưu 12..48, mỗi điểm dùng 8 lần (Mục 30, phương án H1)
#   bash experiments/start_2-3_cont.sh sharp4-lr 2764800 b246   # nối từ lượt B, làm sắc tiếp (Mục 31)
# Tổng bước mặc định 2.457.600. Nền mặc định c184 = checkpoint 1.843.200 của lượt C dài; c123 = checkpoint 1.228.800
# của lượt C (runs/2-3/tuning/batch2048-restart-seed1), khi đó thư mục thêm "-from1.23m" (Mục 28.5).
set -eu
cd "$(dirname "$0")/.."
arm=${1:?cần gamma95, gamma95sharp, gamma95sharp-r12, sharp4-lr, gamma97 hoặc control}
STEPS=${2:-2457600}
case "${3:-c184}" in
  c184) BASE=runs/2-3/tuning/batch2048-restart-1.84m-seed1/checkpoints/step_001843200.pt; BASE_STEP=1843200; TAG="" ;;
  c123) BASE=runs/2-3/tuning/batch2048-restart-seed1/checkpoints/step_001228800.pt; BASE_STEP=1228800; TAG="-from1.23m" ;;
  b246) BASE=runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1/checkpoints/step_002457600.pt; BASE_STEP=2457600; TAG="-fromB" ;;
  *) echo "nền không hợp lệ: $3"; exit 1 ;;
esac
[ -f "$BASE" ] || { echo "không có $BASE"; exit 1; }
case "$STEPS" in *[!0-9]*|"") echo "số bước không hợp lệ: $STEPS"; exit 1 ;; esac
if [ "$STEPS" -le "$BASE_STEP" ] || [ $((STEPS % 102400)) -ne 0 ]; then echo "tổng bước phải > $BASE_STEP và chia hết cho 102400"; exit 1; fi
case "$arm" in
  gamma95) ARM_OVER="algo.gamma=0.95 env.weights=[0.5,0.5,1.0,0.0,0.0] env.flag_bonus=1.0" ;;
  gamma97) ARM_OVER="algo.gamma=0.97 env.weights=[0.3,0.3,0.6,0.0,0.0] env.flag_bonus=0.6" ;;   # thưởng × (1 − 0,97)/(1 − 0,9)
  # β cố định: ent_coef = ent_coef_final, vì lịch β tính theo bộ đếm bước tổng (Mục 29.3).
  gamma95sharp) ARM_OVER="algo.gamma=0.95 env.weights=[0.5,0.5,1.0,0.0,0.0] env.flag_bonus=1.0 algo.ent_coef=-0.004 algo.ent_coef_final=-0.004" ;;
  gamma95sharp-r12) ARM_OVER="algo.gamma=0.95 env.weights=[0.5,0.5,1.0,0.0,0.0] env.flag_bonus=1.0 algo.ent_coef=-0.004 algo.ent_coef_final=-0.004"
    RESTART_ARM="env.failure_restart.backup_every=24 env.failure_restart.min_age=12 env.failure_restart.max_uses=8" ;;
  # Nối từ lượt B (nền b246) tới 2.764.800 bước: lr_max 1,8e-3 để trần đầu chặng là 2e-4 như chặng của B
  # (1,8e-3 × (1 − 2.457.600/2.764.800) = 2e-4), β −0,004 cố định như B (Mục 31).
  sharp4-lr) ARM_OVER="algo.gamma=0.95 env.weights=[0.5,0.5,1.0,0.0,0.0] env.flag_bonus=1.0 algo.ent_coef=-0.004 algo.ent_coef_final=-0.004 algo.lr_control.lr_max=1.8e-3" ;;
  control) ARM_OVER="" ;;
  *) echo "nhánh không hợp lệ: $arm"; exit 1 ;;
esac
DIR="runs/2-3/tuning/cont-$arm$TAG-$(awk -v s="$STEPS" 'BEGIN { printf "%.2fm", s / 1e6 }')-seed1"
if [ -f "$DIR.pid" ] && kill -0 "$(cat "$DIR.pid")" 2>/dev/null; then echo "lượt $DIR đang chạy"; exit 0; fi
if pgrep -f "[m]ario_ppo.train_joint" > /dev/null; then echo "đang có lượt huấn luyện khác; không chạy"; exit 1; fi
bash experiments/check_rules.sh > /dev/null || { echo "kiểm luật báo sai; không chạy"; exit 1; }
OVER=$("$HOME/.venvs/mario-ppo/bin/python" -c \
  "import sys; sys.path.insert(0, 'experiments'); from tuning2_report import overrides; print(overrides('c1-e0-f1-g0'))")
case "$OVER" in *"algo.num_steps=256"*"algo.lr_control.lr_max=4e-4"*) ;; *) echo "khóa ghi đè không như mong đợi: $OVER"; exit 1;; esac
OVER=$(echo "$OVER" | sed -e 's/algo.num_steps=256/algo.num_steps=128/' -e 's/algo.lr_control.lr_max=4e-4/algo.lr_control.lr_max=8e-4/')
OVER="$OVER algo.num_minibatches=8"
[ -n "$ARM_OVER" ] && OVER="$OVER $ARM_OVER"
RESTART="env.failure_restart.prob=0.5 env.failure_restart.pool=4 env.failure_restart.max_uses=4"
RESTART="$RESTART env.failure_restart.backup_every=16 env.failure_restart.min_age=6 env.failure_restart.max_age=48"
RESTART="$RESTART env.failure_restart.min_time=100 env.failure_restart.spares=3"
# Khóa bắt đầu lại riêng của nhánh đặt sau, nên ghi đè các giá trị chung ở trên.
[ -n "${RESTART_ARM:-}" ] && RESTART="$RESTART $RESTART_ARM"
echo "$(date '+%F %T') nối từ $BASE, nhánh $arm, tổng $STEPS bước; khóa ghi đè: $OVER; thêm: seed=1 resume=$BASE $RESTART" >> "$DIR.log"
OVER="$OVER" setsid -f nohup bash experiments/run_single_arm.sh 2-3 "$DIR" configs/group-2-3-tuning.yaml "$STEPS" \
  "seed=1 resume=$BASE $RESTART" >> "$DIR.log" 2>&1 < /dev/null
sleep 3
echo "đã bắt đầu $DIR, nhóm $(cat "$DIR.pid")"
