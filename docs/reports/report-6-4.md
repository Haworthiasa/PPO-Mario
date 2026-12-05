# Báo cáo màn 6-4

Cập nhật lần cuối: 3/12/2026. Màn 6-4 có hai lượt huấn luyện. Cả hai là hai nhánh của **phép đo kỹ năng theo nhóm màn** (`docs/more-levels.md`, Mục 12): học riêng 6-4 trong 299.008 bước, nối tiếp hai mạng nhiều màn của nhóm. Chỉ checkpoint cuối (bước 10.297.344) được chấm: 100 lượt seed 7 và 100 lượt seed 11.

Quy ước như các báo cáo màn khác (`report-3-4.md`): **số chấm** là kết quả của `evaluate.py`; **chạm cờ lúc học** tính trên các lượt huấn luyện trong `episodes.csv`; $q$ là x trung bình lúc học chia x của cờ. 6-4 là màn lâu đài, không có cột cờ: "chạm cờ" là lúc môi trường báo qua màn (`flag_get`), ở x khoảng 2.244 theo `runs/level-lengths/level-lengths.csv`. Ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 100 lượt, seed 11 | 20 lượt, seed 2026 |
|---|---|---|---|---|
| Mạng 8/8 học tiếp riêng 6-4 | `runs/more-levels/skill-6-4-from-new8`, bước 10.297.344 | 10/100 | 6/100 | chưa chấm |
| Mạng 8 màn cũ học tiếp riêng 6-4 | `runs/more-levels/skill-6-4-from-old8`, bước 10.297.344 | 1/100 | 1/100 | chưa chấm |

Màn 6-4 chưa vượt ngưỡng 0,8. Không có checkpoint nộp; hai mạng này chỉ là phép đo, ngoài đường 10M của mạng kết quả.

## 2. Các lượt chạy có huấn luyện 6-4

| Lượt chạy | Mạng xuất phát | Bước trên 6-4 | Cấu hình | Chạm cờ lúc học, 100 lượt cuối |
|---|---|---|---|---|
| `runs/more-levels/skill-6-4-from-new8` | mạng 8/8, bước 9.998.336 (đã học 1-4) | 299.008 | `configs/group-6-4-skill-probe.yaml`: 16 × 256, GPU, seed 1, γ 0,9, λ 1,0, tốc độ học 2e-4 không đổi, entropy 0,01 không đổi | 0,05 |
| `runs/more-levels/skill-6-4-from-old8` | mạng 8 màn cũ, bước 9.998.336 (chưa học 1-4) | 299.008 | như trên | 0,00 |

Lý do từng thông số ở `docs/more-levels.md`, Mục 12.

## 3. Đường cong học

$q$ / chạm cờ lúc học, mỗi ô 25 nghìn bước (`python experiments/skill_probe_report.py`):

| Nhánh | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–150k | 150–175k | 175–200k | 200–225k | 225–250k | 250–275k | 275–299k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| từ 8/8 | 0,19 / 0 | 0,40 / 0 | 0,43 / 0 | 0,44 / 0,01 | 0,44 / 0 | 0,45 / 0 | 0,46 / 0 | 0,42 / 0 | 0,44 / 0,01 | 0,50 / 0,06 | 0,45 / 0,03 | 0,43 / 0,05 |
| từ 8 màn cũ | 0,14 / 0 | 0,19 / 0 | 0,18 / 0 | 0,26 / 0 | 0,45 / 0 | 0,59 / 0,01 | 0,70 / 0,01 | 0,69 / 0,01 | 0,66 / 0,01 | 0,85 / 0,02 | 0,50 / 0 | 0,49 / 0 |

## 4. Mario hỏng ở đâu

### Bản đồ

`docs/reports/figures/castle-1-4-vs-6-4-map.png` (1-4 ở trên, 6-4 ở dưới, đoạn x 0–1.556).
- Hình và vị trí hố của 6-4 giống hệt 1-4: hố lava ở x 208–240, 420–465, 515–560.
- 6-4 thêm vật cản: thanh lửa treo trần ở x ≈ 370 và 600, lửa nhảy lên từ hố 2 và hố 3, một thanh lửa dài ở x ≈ 1.280, và hai thanh lửa x ≈ 790 và 970 đổi chỗ trên/dưới so với 1-4.

### Trước khi học 6-4 (20 lượt, seed 2026)

- Mạng 8/8 chết 20/20 ở x 326–329, chạm thanh lửa treo trần ở x ≈ 370.
- Mạng 8 màn cũ chết ở hố lava đầu (x trung bình 237).
- Nguồn: `runs/more-levels/eight-from-old-4m/eval/unseen-levels-20ep-seed2026/` và `docs/more-levels.md`, Mục 11.10.

### Sau 299k bước (100 lượt seed 7, `experiments/death_look.py`)

| Khoảng x | Từ 8/8 | Từ 8 màn cũ | Ở đó có gì |
|---|---|---|---|
| 400–599 | 12 | 3 | hố 2, hố 3, thanh lửa x 600 |
| 900–999 | **47** | **59** | hành lang thấp, thanh lửa trên khối trần quay xuống (x 931–938); phải đứng chờ |
| 1.100–1.399 | 24 | 16 | đoạn thấp, thanh lửa |
| ≥ 1.900 | 7 | 21 | cuối màn, Bowser |
| qua màn | 10 | 1 | |

Ảnh ở `runs/more-levels/skill-6-4-from-<new8|old8>/eval/death-look-seed7/`. Gộp 200 lượt chấm, ở đoạn cuối (x ≥ 1.556): mạng từ 8/8 qua 16/36 lượt tới đó (0,44), mạng từ 8 màn cũ qua 2/47 (0,04).

## 5. Đọc kết quả

- **Kỹ năng của 1-4 chuyển sang ở những đoạn giống hệt.** Ở đầu màn, mạng từ 8/8 qua ngay; mạng cũ mất khoảng 100 nghìn bước. Ở đoạn Bowser: 0,44 so với 0,04.
- **Vật cản mới thì không có lợi gì.** Hành lang thấp có thanh lửa chặn cả hai mạng như nhau.
- Chi phí để 6-4 tới 0,8 chưa biết; với cả hai mạng, nó lớn hơn 300 nghìn bước.

## 6. Điều chưa biết

- Mới có một seed huấn luyện cho mỗi nhánh.
- Vì sao mạng từ 8/8 đứng yên ở hành lang thấp khoảng 200 nghìn bước lúc học. Giả thuyết là entropy chính sách thấp (0,08–0,09), chưa kiểm.
- Đoạn x > 1.556 chưa có bản đồ: Mario bay qua màn chỉ tới x 1.538.

## 7. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 3/12/2026 | Tạo báo cáo từ phép đo kỹ năng theo nhóm màn (`docs/more-levels.md`, Mục 12): hai nhánh học riêng 6-4 trong 299.008 bước, chấm checkpoint cuối 0,08 (từ 8/8) và 0,01 (từ 8 màn cũ). |
