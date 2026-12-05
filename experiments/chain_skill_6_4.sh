#!/usr/bin/env bash
# Chạy lần lượt hai nhánh của phép đo kỹ năng 6-4 (docs/more-levels.md, Mục 12), mỗi lúc chỉ một lượt huấn luyện:
# nhánh mới (từ mạng 8/8) rồi nhánh cũ (từ mạng 8 màn cũ). Mỗi nhánh: học 299.008 bước trên GPU, rồi chấm checkpoint
# cuối 100 lượt seed 7 và 100 lượt seed 11 (run_more_levels.sh). Nhánh sau chỉ bắt đầu khi nhánh trước đã chấm xong.
#   setsid -f nohup bash experiments/chain_skill_6_4.sh >> runs/more-levels/skill-6-4-chain.log 2>&1 < /dev/null
# Dừng hẳn: kill -TERM $(cat runs/more-levels/skill-6-4-chain.pid), rồi dừng nhánh đang chạy:
#   kill -TERM -- -$(cat runs/more-levels/skill-6-4-from-<new8|old8>.pid)
set -u
cd "$(dirname "$0")/.."
PIDF=runs/more-levels/skill-6-4-chain.pid
echo $$ > "$PIDF"
for arm in new8 old8; do
  name=skill64-${arm%8}
  dir=runs/more-levels/skill-6-4-from-$arm
  if ls "$dir"/eval/100-seed11_010297344_6-4.json > /dev/null 2>&1; then
    echo "$(date '+%F %T') $dir đã chấm xong, bỏ qua"; continue
  fi
  echo "$(date '+%F %T') bắt đầu $name"
  bash experiments/start_more_levels.sh "$name" || { echo "$(date '+%F %T') DỪNG: không bắt đầu được $name"; rm -f "$PIDF"; exit 1; }
  sleep 10
  while [ -f "$dir.pid" ] && kill -0 "$(cat "$dir.pid")" 2>/dev/null; do sleep 30; done
  if [ ! -f "$dir/eval/100-seed11_010297344_6-4.json" ]; then
    echo "$(date '+%F %T') DỪNG: $dir không có kết quả chấm"; rm -f "$PIDF"; exit 1
  fi
  echo "$(date '+%F %T') xong $name"
done
echo "$(date '+%F %T') xong cả hai nhánh"
rm -f "$PIDF"
