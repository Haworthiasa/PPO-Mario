#!/usr/bin/env bash
# Đợt thí nghiệm so sánh cho báo cáo (research_notes/phan-tich-sau-2026-12/08-thi-nghiem-moi.md).
# Mỗi dòng của research/abl_jobs.txt là "nhóm tên seed khóa=giá_trị ...", nhóm là 1-1 hoặc 4-1:
#   1-1: configs/group-1-1-fast.yaml (cấu hình nộp 1-1, 614.400 bước)
#   4-1: research/cfg-4-1-614k.yaml (đúng cấu hình của runs/4-1/tuning/best-seed1, 614.400 bước)
# Hai lượt huấn luyện chạy song song; một vòng chấm riêng chấm các lượt đã xong bằng evaluate.py nguyên bản (CPU).
# Có thể thêm dòng vào abl_jobs.txt khi đợt đang chạy.
#   setsid nohup bash research/abl_batch.sh >> runs/research/batch.log 2>&1 < /dev/null &
#   bash research/abl_stop.sh      (dừng cả đợt)
set -u
cd "$(dirname "$0")/.."
PY="$HOME/PPO-Mario-wsl/.venv/bin/python"
JOBS=research/abl_jobs.txt
FINAL=000614400
PAR=${PAR:-2}
BASE=runs/research
mkdir -p "$BASE"
echo $$ > "$BASE/batch.pid"
rm -f "$BASE/ALL_TRAIN_DONE" "$BASE/BATCH_DONE"

cfg_of() { case $1 in 1-1) echo configs/group-1-1-fast.yaml;; 4-1) echo research/cfg-4-1-614k.yaml;; esac; }

train_worker() {
  while true; do
    local line="" l g name seed overrides
    while read -r l; do
      [ -z "$l" ] && continue; [ "${l:0:1}" = "#" ] && continue
      read -r g name _ <<< "$l"
      mkdir -p "$BASE/abl-$g"
      if mkdir "$BASE/abl-$g/$name" 2>/dev/null; then line=$l; break; fi
    done < "$JOBS"
    [ -z "$line" ] && return 0
    read -r g name seed overrides <<< "$line"
    local dir=$BASE/abl-$g/$name cfg; cfg=$(cfg_of "$g")
    { git rev-parse HEAD; git status --porcelain mario_ppo configs research; git diff HEAD -- mario_ppo; } > "$dir/code-version.txt"
    echo "$g" > "$dir/LEVEL"
    echo "$(date '+%F %T') [w$1] bắt đầu $g/$name seed=$seed $overrides"
    # shellcheck disable=SC2086
    "$PY" -u -m mario_ppo.train_joint --config "$cfg" run_dir="$dir" seed="$seed" $overrides > "$dir/train.log" 2>&1
    local code=$?
    if [ $code -eq 0 ] && [ -f "$dir/checkpoints/step_$FINAL.pt" ]; then
      touch "$dir/TRAIN_DONE"; echo "$(date '+%F %T') [w$1] xong $g/$name"
    else
      touch "$dir/FAILED"; echo "$(date '+%F %T') [w$1] LỖI $g/$name (mã $code)"
    fi
  done
}

ev() {  # $1 dir, $2 step, $3 episodes, $4 seed
  local f="$1/eval/$3-seed$4_$2.json" lv; lv=$(cat "$1/LEVEL")
  [ -f "$f" ] && return 0
  [ -f "$1/checkpoints/step_$2.pt" ] || return 0
  OMP_NUM_THREADS=2 nice -n 10 "$PY" -m mario_ppo.evaluate --ckpt "$1/checkpoints/step_$2.pt" --level "$lv" \
    --episodes "$3" --seed "$4" --out "$f.tmp" > /dev/null 2>&1 && mv "$f.tmp" "$f"
}

eval_loop() {
  while true; do
    local did=0 all=0
    [ -f "$BASE/ALL_TRAIN_DONE" ] && all=1   # đọc TRƯỚC khi quét, để không bỏ sót lượt xong ngay lúc cuối
    for d in "$BASE"/abl-*/*/; do
      d=${d%/}
      [ -f "$d/TRAIN_DONE" ] || continue
      [ -f "$d/EVAL_DONE" ] && continue
      mkdir -p "$d/eval"
      ev "$d" $FINAL 100 7; ev "$d" $FINAL 100 11; ev "$d" $FINAL 20 2026
      ev "$d" 000409600 100 7; ev "$d" 000307200 100 7
      touch "$d/EVAL_DONE"; did=1
      echo "$(date '+%F %T') [eval] chấm xong $d"
    done
    if [ $did -eq 0 ]; then
      [ $all -eq 1 ] && return 0
      sleep 60
    fi
  done
}

eval_loop &
EVAL_PID=$!
pids=()
for i in $(seq 1 "$PAR"); do train_worker "$i" & pids+=($!); sleep 20; done
wait "${pids[@]}"
touch "$BASE/ALL_TRAIN_DONE"
echo "$(date '+%F %T') huấn luyện xong mọi lượt; chờ vòng chấm"
wait $EVAL_PID
for g in 1-1 4-1; do
  [ -d "$BASE/abl-$g" ] && "$PY" research/abl_summary.py "$BASE/abl-$g" > "$BASE/abl-$g/summary.txt" 2>&1
done
touch "$BASE/BATCH_DONE"
echo "$(date '+%F %T') xong cả đợt"
