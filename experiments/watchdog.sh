#!/usr/bin/env bash
# Canh máy trong lúc một lượt chạy (trong WSL). Mỗi 30 giây đọc nhiệt độ GPU (nvidia-smi) và mỗi 2 phút kiểm máy còn
# cắm sạc (Win32_Battery.BatteryStatus = 2). Nếu GPU ≥ 87 °C hoặc máy chạy pin: tạm dừng cả nhóm tiến trình của lượt
# (SIGSTOP, không mất gì) và ghi dòng TRIGGER. Cho chạy tiếp (SIGCONT) khi GPU ≤ 70 °C và đã cắm sạc lại.
# Tự thoát khi lượt không còn chạy.
#   setsid -f nohup bash experiments/watchdog.sh <thư mục lượt>.pid >> <thư mục lượt>.watchdog.log 2>&1 < /dev/null
set -u
PIDFILE=$1
HOT=${HOT:-87}; COOL=${COOL:-70}
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
paused=0; n=0; ac=1
echo "$(date '+%F %T') canh nhóm $(cat "$PIDFILE"), dừng khi GPU ≥ $HOT °C hoặc chạy pin"
while [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; do
  pg=$(cat "$PIDFILE")
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  t=${t:-0}
  if [ $((n % 4)) -eq 0 ]; then
    s=$("$PS" -NoProfile -Command "(Get-CimInstance Win32_Battery).BatteryStatus" 2>/dev/null | tr -d '\r ')
    if [ "$s" = "2" ] || [ -z "$s" ]; then ac=1; else ac=0; fi
  fi
  n=$((n + 1))
  if [ $paused -eq 0 ] && { [ "$t" -ge "$HOT" ] || [ $ac -eq 0 ]; }; then
    kill -STOP -- "-$pg" && paused=1
    echo "$(date '+%F %T') TRIGGER: GPU $t °C, cắm sạc=$ac; đã tạm dừng nhóm $pg"
  elif [ $paused -eq 1 ] && [ "$t" -le "$COOL" ] && [ $ac -eq 1 ]; then
    kill -CONT -- "-$pg" && paused=0
    echo "$(date '+%F %T') GPU $t °C, cắm sạc=$ac; cho nhóm $pg chạy tiếp"
  fi
  [ $((n % 20)) -eq 0 ] && echo "$(date '+%F %T') GPU $t °C, cắm sạc=$ac, tạm dừng=$paused"
  sleep 30
done
echo "$(date '+%F %T') lượt không còn chạy; thôi canh"
