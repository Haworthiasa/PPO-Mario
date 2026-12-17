#!/usr/bin/env bash
# Phụ cho vòng chấm của abl_batch.sh (vòng đó chấm tuần tự một tiến trình nên bị tụt lại sau huấn luyện).
# Chấm song song tối đa $N tệp còn thiếu của các lượt đã huấn luyện xong; ghi vào tệp tạm riêng rồi đổi tên, bỏ qua
# tệp đã có hoặc đang được vòng chính chấm. Vòng chính thấy tệp đã có thì bỏ qua và đánh dấu EVAL_DONE như thường.
#   setsid nohup bash research/eval_helper.sh >> runs/research/eval_helper.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
PY="$HOME/PPO-Mario-wsl/.venv/bin/python"
BASE=runs/research
N=${N:-3}
FINAL=000614400
echo $$ > "$BASE/eval_helper.pid"
one() {  # dir step episodes seed
  local f="$1/eval/$3-seed$4_$2.json" lv; lv=$(cat "$1/LEVEL")
  OMP_NUM_THREADS=2 nice -n 10 "$PY" -m mario_ppo.evaluate --ckpt "$1/checkpoints/step_$2.pt" --level "$lv" \
    --episodes "$3" --seed "$4" --out "$f.h.tmp" > /dev/null 2>&1
  [ -f "$f" ] || mv "$f.h.tmp" "$f"; rm -f "$f.h.tmp"
  echo "$(date '+%F %T') chấm $f"
}
while true; do
  all=0; [ -f "$BASE/ALL_TRAIN_DONE" ] && all=1
  todo=()
  # Đi từ cuối danh sách, ngược chiều vòng chính (vòng chính đi từ đầu), để hai bên ít khi chấm trùng một tệp.
  mapfile -t dirs < <(ls -d "$BASE"/abl-*/*/ 2>/dev/null | sort -r)
  for d in "${dirs[@]}"; do
    d=${d%/}
    [ -f "$d/TRAIN_DONE" ] && [ ! -f "$d/EVAL_DONE" ] || continue
    for spec in "$FINAL 100 7" "$FINAL 100 11" "$FINAL 20 2026" "000409600 100 7" "000307200 100 7"; do
      read -r st ep sd <<< "$spec"
      f="$d/eval/$ep-seed${sd}_$st.json"
      [ -f "$f" ] && continue
      [ -f "$d/checkpoints/step_$st.pt" ] || continue
      pgrep -f -- "--out $f" > /dev/null && continue
      todo+=("$d|$st|$ep|$sd")
    done
  done
  if [ ${#todo[@]} -eq 0 ]; then
    [ $all -eq 1 ] && break
    sleep 60; continue
  fi
  for t in "${todo[@]}"; do
    IFS='|' read -r d st ep sd <<< "$t"
    f="$d/eval/$ep-seed${sd}_$st.json"
    [ -f "$f" ] && continue
    pgrep -f -- "--out $f" > /dev/null && continue
    mkdir -p "$d/eval"
    while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do sleep 5; done
    one "$d" "$st" "$ep" "$sd" &
    sleep 2
  done
  wait
done
echo "$(date '+%F %T') eval_helper xong"
