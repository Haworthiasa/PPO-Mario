#!/usr/bin/env bash
# Huấn luyện MỘT lượt nhiều màn trên GPU rồi chấm checkpoint cuối trên mọi màn của lượt (CPU, 100 lượt seed 7 và
# 100 lượt seed 11, chạy song song 8 lần chấm một lúc, mỗi lần một luồng). Gọi từ experiments/start_more_levels.sh.
#   setsid -f nohup bash experiments/run_more_levels.sh <thư mục lượt> <cấu hình> "<khóa thêm>" >> <thư mục>.log 2>&1
# Pid của script ở <thư mục lượt>.pid; dừng hẳn cả nhóm: kill -TERM -- -$(cat <thư mục lượt>.pid)
set -u
cd "$(dirname "$0")/.."
PY_GPU="$HOME/.venvs/mario-ppo-gpu/bin/python"
PY_CPU="$HOME/.venvs/mario-ppo/bin/python"
dir=$1; cfg=$2; extra=${3:-}
echo $$ > "$dir.pid"
total=$(grep -E '^\s*total_steps:' "$cfg" | head -1 | sed -e 's/.*: *//' -e 's/_//g')
final="$dir/checkpoints/step_$(printf '%09d' "$total").pt"
if [ -f "$final" ]; then
  echo "$(date '+%F %T') bỏ qua huấn luyện $dir (đã có $final)"
else
  # Lượt đã có progress.csv chỉ được chạy tiếp khi khóa thêm có resume=<checkpoint của chính lượt đó>.
  if [ -e "$dir/progress.csv" ] && [[ "$extra" != *resume=* ]]; then
    echo "$(date '+%F %T') DỪNG: $dir có progress.csv nhưng chưa có $final (muốn chạy tiếp thì thêm resume=...)"
    rm -f "$dir.pid"; exit 1
  fi
  mkdir -p "$dir"
  cv="$dir/code-version.txt"; [ -e "$cv" ] && cv="$dir/code-version-$(date '+%Y%m%d-%H%M%S').txt"
  { git rev-parse HEAD; git status --porcelain mario_ppo configs; git diff HEAD -- mario_ppo; echo "khóa thêm: $extra"; } > "$cv"
  echo "$(date '+%F %T') bắt đầu $dir: --config $cfg $extra"
  set -f
  # shellcheck disable=SC2086
  "$PY_GPU" -u -m mario_ppo.train_joint --config "$cfg" run_dir="$dir" $extra > "$dir/train.log" 2>&1 &
  set +f
  echo $! > "$dir/train.pid"
  wait $!
  code=$?
  echo "$(date '+%F %T') kết thúc $dir, mã thoát $code"
  if [ $code -eq 0 ] && [ ! -f "$final" ] && [[ "$extra" == *stop_at_step=* ]]; then
    # dừng có chủ ý ở một mốc giữa lượt (stop_at_step): không chấm, vì chỉ chấm checkpoint cuối
    echo "$(date '+%F %T') dừng ở mốc của chặng ($extra), chưa chấm: $dir"; rm -f "$dir.pid"; exit 0
  fi
  if [ $code -ne 0 ] || [ ! -f "$final" ]; then echo "DỪNG: $dir không tới $final"; rm -f "$dir.pid"; exit 1; fi
fi
mkdir -p "$dir/eval"
tag=$(basename "$final" .pt | sed 's/step_//')
levels=$(grep -E '^levels:' "$cfg" | sed -e 's/.*\[//' -e 's/\].*//' -e 's/[",]/ /g')
# Chỉ chấm checkpoint cuối (29/11/2026): mỗi màn 100 lượt seed 7 và 100 lượt seed 11.
# Mỗi lần chấm một luồng: evaluate.py không đặt số luồng nên torch mặc định 12 luồng/tiến trình; 6 tiến trình như thế
# làm tải CPU lên 34 trên 12 lõi và chậm hẳn (lần đầu ở probe1: sau 50 phút chưa xong đợt 6 lần chấm đầu).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 7 11; do for l in $levels; do
  out="$dir/eval/100-seed${s}_${tag}_$l.json"
  [ -f "$out" ] || echo "$l $s $out"
done; done | xargs -P 8 -L 1 bash -c \
  '"$0" -m mario_ppo.evaluate --ckpt "'"$final"'" --level "$1" --episodes 100 --seed "$2" --out "$3" > /dev/null 2>&1' "$PY_CPU"
echo "$(date '+%F %T') chấm xong $dir (checkpoint cuối, $(ls "$dir"/eval/100-seed*_"$tag"_*.json | wc -l) tệp)"
rm -f "$dir.pid"
