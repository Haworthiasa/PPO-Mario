#!/usr/bin/env bash
# Bắt đầu một lượt của hướng "một mạng, nhiều màn nhất có thể" (docs/more-levels.md), trong WSL, tách khỏi phiên:
#   bash experiments/start_more_levels.sh probe1
# Mỗi lúc chỉ một lượt huấn luyện. Chạy kèm script canh máy (experiments/watchdog.sh).
set -eu
cd "$(dirname "$0")/.."
case "${1:?cần tên lượt, ví dụ probe1}" in
  probe1) DIR=runs/more-levels/probe1-gamma97; CFG=configs/group-more-levels-cont.yaml; EXTRA=""; SEC="## 4" ;;
  nine) DIR=runs/more-levels/nine-from-scratch; CFG=configs/group-9-levels.yaml; EXTRA=""; SEC="## 7" ;;
  # chặng 1 của lượt 9 màn: dừng cứng ở 1,5M (dừng thật ở 1.502.208 = 326 × 4.608) để đo q_150 của 7-1 (Mục 7)
  nine-stage1) DIR=runs/more-levels/nine-from-scratch; CFG=configs/group-9-levels.yaml; EXTRA="stop_at_step=1500000"; SEC="Chặng 1" ;;
  # chặng 2: chạy tiếp từ checkpoint của chặng 1, dừng cứng ở 4.004.352 (Mục 7, "Các chặng còn lại")
  nine-stage2) DIR=runs/more-levels/nine-from-scratch; CFG=configs/group-9-levels.yaml
    EXTRA="resume=runs/more-levels/nine-from-scratch/checkpoints/step_001502208.pt stop_at_step=4000000"
    SEC="Các chặng còn lại" ;;
  # chặng 3 với cả 9 màn (Dũng chọn giữ 5-2, 30/11/2026): nối tiếp 4.004.352, dừng cứng ở 6.501.888
  nine-stage3) DIR=runs/more-levels/nine-from-scratch; CFG=configs/group-9-levels.yaml
    EXTRA="resume=runs/more-levels/nine-from-scratch/checkpoints/step_004004352.pt stop_at_step=6500000"
    SEC="Chặng 3 (9 màn" ;;
  # chặng 4 (cuối), sau luật ở 6,5M (Mục 7): giữ 9 màn, hoặc bỏ 5-2 (8 màn, thư mục mới vì cột theo màn đổi).
  # Cả hai nối tiếp checkpoint 6.501.888 và chạy tới 9.999.360, rồi chấm checkpoint cuối (run_more_levels.sh).
  nine-stage4) DIR=runs/more-levels/nine-from-scratch; CFG=configs/group-9-levels.yaml
    EXTRA="resume=runs/more-levels/nine-from-scratch/checkpoints/step_006501888.pt"; SEC="Chặng 3 (9 màn" ;;
  # chặng 4 theo phương án A (Mục 8.6): nối tiếp checkpoint mới nhất của lượt 9 màn với cấu hình cho trước,
  # dừng cứng ở mốc cho trước (hoặc "end" = chạy tới total_steps rồi chấm checkpoint cuối), ví dụ:
  #   bash experiments/start_more_levels.sh nine-next configs/group-9-levels-gap.yaml 7250000
  nine-next) DIR=runs/more-levels/nine-from-scratch; CFG=${2:?cần cấu hình}; STOP=${3:?cần mốc dừng hoặc end}
    [ -f "$CFG" ] || { echo "không có $CFG"; exit 1; }
    LAST=$(ls "$DIR"/checkpoints/step_*.pt | sort | tail -n 1)
    EXTRA="resume=$LAST"
    if [ "$STOP" != end ]; then EXTRA="$EXTRA stop_at_step=$STOP"; fi
    SEC="### 8.6 Chặng 4" ;;
  # lượt 8 màn chạy từ đầu (Mục 10): chặng 1 (0 → 2.002.944) mỗi màn cố định trên 2 môi trường như 2M đầu của lượt
  # 8 màn cũ; các chặng sau nối tiếp checkpoint mới nhất của chính lượt này với khối allocation; dừng cứng ở mốc cho
  # trước, hoặc "end" = tới 9.998.336 rồi chấm checkpoint cuối.
  #   bash experiments/start_more_levels.sh eight-scratch 2000000   # rồi 4000000, 6500000, 8000000, end
  # Cấu hình chọn theo BƯỚC của checkpoint mới nhất, không theo việc đã có checkpoint hay chưa: chặng 1 bị ngắt (ví dụ
  # còn checkpoint 500k) thì chạy lại vẫn nối tiếp bằng cấu hình cố định, chỉ từ 2.002.944 mới bật allocation.
  eight-scratch) DIR=runs/more-levels/eight-from-scratch; STOP=${2:?cần mốc dừng hoặc end}
    LAST=$(ls "$DIR"/checkpoints/step_*.pt 2>/dev/null | sort | tail -n 1 || true)
    STEP=0
    if [ -n "$LAST" ]; then STEP=$((10#$(basename "$LAST" .pt | sed 's/^step_//'))); fi
    if [ "$STEP" -lt 2002944 ]; then
      [ "$STOP" = 2000000 ] || { echo "chưa xong chặng 1 (checkpoint mới nhất ở bước $STEP): mốc dừng phải là 2000000"; exit 1; }
      CFG=configs/group-8-levels-scratch-0-2m.yaml; EXTRA="stop_at_step=2000000"
      if [ -n "$LAST" ]; then EXTRA="resume=$LAST $EXTRA"; fi
    else
      CFG=configs/group-8-levels-scratch.yaml; EXTRA="resume=$LAST"
      if [ "$STOP" != end ]; then EXTRA="$EXTRA stop_at_step=$STOP"; fi
    fi
    SEC="## 10. Lượt 8 màn chạy từ đầu" ;;
  # nhánh 8 màn đi tiếp từ checkpoint 4M của lượt 8 màn cũ, 2-1 thay bằng 1-4 (Mục 11): chặng đầu nối tiếp checkpoint
  # 4.001.792 của lượt cũ, các chặng sau nối tiếp checkpoint mới nhất của chính nhánh; cấu hình mặc định
  # configs/group-8-levels-old4m.yaml, hoặc tệp cho trước khi phải can thiệp giữa các chặng theo luật ở Mục 11:
  #   bash experiments/start_more_levels.sh old4m 5000000 [cấu hình]   # rồi 6500000, 8000000, end
  old4m) DIR=runs/more-levels/eight-from-old-4m; STOP=${2:?cần mốc dừng hoặc end}
    CFG=${3:-configs/group-8-levels-old4m.yaml}; [ -f "$CFG" ] || { echo "không có $CFG"; exit 1; }
    LAST=$(ls "$DIR"/checkpoints/step_*.pt 2>/dev/null | sort | tail -n 1 || true)
    [ -n "$LAST" ] || LAST=runs/8-levels/from-scratch-10m/checkpoints/step_004001792.pt
    EXTRA="resume=$LAST"
    if [ "$STOP" != end ]; then EXTRA="$EXTRA stop_at_step=$STOP"; fi
    SEC="## 11. Nhánh 8 màn từ checkpoint 4M" ;;
  # phép đo kỹ năng theo nhóm màn (Mục 12): học riêng 6-4 trong 299.008 bước, nhánh mới từ mạng 8/8 (đã học 1-4),
  # nhánh cũ từ mạng 8 màn cũ (chưa học 1-4); chạy lần lượt bằng experiments/chain_skill_6_4.sh
  skill64-new) DIR=runs/more-levels/skill-6-4-from-new8; CFG=configs/group-6-4-skill-probe.yaml
    EXTRA="resume=runs/more-levels/eight-from-old-4m/checkpoints/step_009998336.pt"; SEC="## 12. Phép đo kỹ năng" ;;
  skill64-old) DIR=runs/more-levels/skill-6-4-from-old8; CFG=configs/group-6-4-skill-probe.yaml
    EXTRA="resume=runs/8-levels/from-scratch-10m/checkpoints/step_009998336.pt"; SEC="## 12. Phép đo kỹ năng" ;;
  # phương án A (Mục 13): mạng mở rộng, nối tiếp mạng 8/8 và học thêm 2-1 với γ riêng; chặng đầu nối tiếp checkpoint
  # 9.998.336 của mạng 8/8, chặng sau nối tiếp checkpoint mới nhất của chính lượt này; dừng cứng ở mốc cho trước,
  # hoặc "end" = tới 13.998.080 rồi chấm checkpoint cuối:
  #   bash experiments/start_more_levels.sh plus21 11500000   # rồi end nếu luật ở Mục 13 cho đi tiếp
  plus21) DIR=runs/more-levels/plus-2-1-per-level-gamma; STOP=${2:?cần mốc dừng hoặc end}
    CFG=configs/group-8-plus-2-1-per-level-gamma.yaml
    LAST=$(ls "$DIR"/checkpoints/step_*.pt 2>/dev/null | sort | tail -n 1 || true)
    [ -n "$LAST" ] || LAST=runs/more-levels/eight-from-old-4m/checkpoints/step_009998336.pt
    EXTRA="resume=$LAST"
    if [ "$STOP" != end ]; then EXTRA="$EXTRA stop_at_step=$STOP"; fi
    SEC="## 13. Phương án A" ;;
  eight-stage4) DIR=runs/more-levels/eight-after-6m5; CFG=configs/group-9-levels-drop-5-2.yaml
    EXTRA="resume=runs/more-levels/nine-from-scratch/checkpoints/step_006501888.pt"; SEC="Chặng 3 (9 màn" ;;
  # chặng 3 nếu bỏ 5-2 ở 4,0M (phương án Claude đề xuất, không dùng vì Dũng chọn giữ 9 màn): 8 màn, nối tiếp checkpoint 4.004.352, dừng cứng ở 6.501.888 để áp luật bỏ 7-1
  eight-stage3) DIR=runs/more-levels/eight-after-4m; CFG=configs/group-9-levels-drop-5-2.yaml
    EXTRA="stop_at_step=6500000"; SEC="Kết quả chặng 2" ;;
  *) echo "lượt không hợp lệ: $1"; exit 1 ;;
esac
grep -q "$SEC" docs/more-levels.md || { echo "chưa có phân tích trước khi chạy (docs/more-levels.md, $SEC)"; exit 1; }
if [ -f "$DIR.pid" ] && kill -0 "$(cat "$DIR.pid")" 2>/dev/null; then echo "lượt $DIR đang chạy"; exit 0; fi
if pgrep -f "[m]ario_ppo.train_joint" > /dev/null; then echo "đang có lượt huấn luyện khác; không chạy"; exit 1; fi
bash experiments/check_rules.sh > /dev/null || { echo "kiểm luật báo sai; không chạy"; exit 1; }
mkdir -p "$(dirname "$DIR")"
echo "$(date '+%F %T') bắt đầu $DIR với $CFG $EXTRA" >> "$DIR.log"
setsid -f nohup bash experiments/run_more_levels.sh "$DIR" "$CFG" "$EXTRA" >> "$DIR.log" 2>&1 < /dev/null
sleep 3
setsid -f nohup bash experiments/watchdog.sh "$DIR.pid" >> "$DIR.watchdog.log" 2>&1 < /dev/null
echo "đã bắt đầu $DIR, nhóm $(cat "$DIR.pid")"
