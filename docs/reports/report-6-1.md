# Báo cáo màn 6-1

Cập nhật lần cuối: 1/12/2026: thêm mạng 8 màn nhánh từ 4M (nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới bước 9.998.336, `runs/more-levels/eight-from-old-4m`; chỉ chấm checkpoint cuối; mạng được **8/8 màn ≥ 0,8**, 6-1 được 198/200), Mục 1, 2, 3, 4 và 7. Lần trước: 30/11/2026: thêm lượt 9 màn (một mạng học chung 9 màn từ đầu, `runs/more-levels/nine-from-scratch`, học tới bước 9.999.360; chấm checkpoint 6.501.888 và checkpoint cuối; mạng cuối được 6/9 màn ≥ 0,8, có 6-1), Mục 2, 3, 4 và 7. Trước đó: 29/11/2026: thêm phép thử 1 (một mạng 14 màn nối tiếp lượt 8 màn, `runs/more-levels/probe1-gamma97`; chỉ checkpoint cuối được chấm), Mục 2 và 4. Trước đó: 24/11/2026, 10:30. Lượt 8 màn đã kết thúc ở bước 9.998.336; 10 checkpoint của nó đã được chấm 100 lượt seed 7 trên 6-1, 2 checkpoint đã được chấm theo lệnh của đề. Checkpoint cuối đã được chấm thêm 100 lượt seed 11.

Quy ước: **bước** là bước tác tử. **Số chấm** là kết quả của `evaluate.py` (100 lượt seed 7 để ra quyết định, 20 lượt seed 2026 là đúng lệnh chấm của đề). **Số lúc huấn luyện** là tỉ lệ chạm cờ của 100 lượt huấn luyện gần nhất trong `progress.csv`; hai loại số có thể lệch nhau hơn 10 điểm. Cờ của 6-1 ở x = 2969; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 20 lượt, seed 2026 |
|---|---|---|---|
| Một mạng 8 màn (cao nhất theo 100 lượt) | `runs/8-levels/from-scratch-10m`, bước 9.003.008 | 100/100 | chưa chấm |
| Một mạng 8 màn | `runs/8-levels/from-scratch-10m`, bước 9.900.032 | 99/100 | 20/20 |
| Một mạng 8 màn (checkpoint cuối) | `runs/8-levels/from-scratch-10m`, bước 9.998.336 | 99/100 | 20/20 |
| Một mạng 8 màn nhánh từ 4M (checkpoint cuối; 8/8 màn ≥ 0,8) | `runs/more-levels/eight-from-old-4m`, bước 9.998.336 | 99/100 (seed 11: 99/100) | chưa chấm |

Ở checkpoint cuối (bước 9.998.336), mạng 8 màn đạt 99/100 theo 100 lượt seed 7 và 20/20 theo lệnh chấm. Màn 6-1 vượt ngưỡng 0,8 ở mạng này. Checkpoint cao nhất theo 100 lượt là bước 9.003.008 (100/100). Màn 6-1 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

Mạng 8 màn nhánh từ 4M (1/12/2026) là mạng đầu tiên của nhóm qua cả 8 màn của nó. Ở 6-1 nó được 198/200 = 99%, bằng checkpoint cuối của mạng 8 màn cũ (198/200) với ít hơn khoảng 71k bước riêng (Mục 4). Nó chưa được chấm theo lệnh của đề.

## 2. Các lượt chạy có huấn luyện 6-1

Mọi lượt đều dùng seed 1, 8 môi trường × 512 bước, γ = 0,9, bộ hành động `simple`.

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 6-1 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/multi-level/restart-test` | 8 | 372.736 (nối tiếp mạng 2 màn) | 46.592 | 1,4e-4 | 0% |
| `runs/8-levels/from-scratch-10m` | 8 | 9.998.336 | 975.805 | 2e-4 giảm về 0 | 97% |
| `runs/more-levels/probe1-gamma97` (phép thử 1; GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 53.263 thêm | luật KL, trần 4e-4 giảm về 0 | 89% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 747k (7,5%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 95% (làm mượt 9 dòng) |
| `runs/more-levels/eight-from-old-4m` (mạng 8 màn nhánh từ 4M; GPU, 16 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002 như lượt 8 màn cũ) | 8 | 5.996.544 (nối tiếp lượt 8 màn cũ ở bước 4.001.792, tới 9.998.336; theo chặng) | 462.575 thêm (904.426 tính cả 441.851 bước của lượt cũ tới 4M) | đi tiếp lịch 2e-4 giảm về 0 của lượt cũ (1,2e-4 ở 4M); KL mục tiêu 0,03 | 99% (làm mượt 9 dòng) |

- Ở lượt 8 màn, mỗi màn chạy trên một môi trường tới bước 2.002.944, nên 6-1 nhận 1/8 số bước đó. Sau đó phần bước chia theo tỉ lệ hỏng lúc huấn luyện (sàn 6%, trần 30%, ghi trong `allocation.csv`): 6-1 nhận 9% số bước của chặng này (9% ở triệu bước thứ 3, 9% ở triệu bước thứ 7, 7% ở triệu bước thứ 10).
- Bước riêng trên 6-1 = 1/8 của 2.002.944 bước đầu cộng dồn cột `steps_6-1` của `allocation.csv`.
- Lượt thử nối tiếp lấy mạng 2 màn (1-1 và 4-1) ở bước 2.904.064 rồi cho học 8 màn 1-1, 4-1, 2-1, 3-1, 3-2, 5-1, 6-1, 8-1, mỗi màn một môi trường, tốc độ học 1,4e-4. Nó bị dừng tay sau 372.736 bước; chỉ còn `progress.csv` và `summary.txt`, checkpoint đã xóa.
- Phép thử 1 học chung 8 màn cũ và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`), nên 6-1 chỉ nhận 3,5% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; thiết kế ở `docs/more-levels.md`, Mục 4.
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 6-1 nhận 7,5% số bước (8,7% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác, kể cả 6-1, 5–6%.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.
- Mạng 8 màn nhánh từ 4M nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (trọng số và optimizer), bỏ 2-1 và thêm 1-4: tập màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4. Tổng bước trên đường là 4.001.792 của lượt cũ cộng 5.996.544 của nhánh, tức 9.998.336 ≤ 10M. γ, λ, clip, tốc độ học, entropy và các mẹo như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng.
- Bước chia theo luật `target` 0,9, sàn 4%, trần 30% (`configs/group-8-levels-old4m.yaml`); chặng cuối 8.003.584 → 9.998.336 dùng sàn 6% (`configs/group-8-levels-old4m-final.yaml`). Nhánh chạy theo chặng, dừng ở 4.501.504 → 5.500.928 → 6.500.352 → 8.003.584 → 9.998.336 để kiểm theo luật ghi trước; không luật nào báo. 6-1 nhận 7,7% số bước của nhánh (7,5–8,5% mỗi chặng). Chi tiết ở `docs/more-levels.md`, Mục 11.

## 3. Đường cong học

![Tỉ lệ chạm cờ lúc huấn luyện của màn 6-1 qua các lượt chạy](figures/6-1-training.png)

Hình vẽ bằng `python experiments/level_curves.py 6-1`.

- **Màn 6-1 chạm 50% sớm nhất trong tám màn.** Số lúc huấn luyện lần đầu khác 0 ở 0,74 triệu bước (0,09 triệu bước riêng), chạm 50% ở 1,88 triệu (0,23 triệu riêng), chạm 80% lần đầu ở 3,94 triệu (0,44 triệu riêng).
- **Hai lần tụt sâu:** xuống 32% ở 3,43 triệu bước, sau khi đã lên tới 78% trong khoảng 2–3 triệu bước; và xuống 37% ở 7,59 triệu bước, sau khi đã lên tới 89–92% trong khoảng 4–7 triệu bước. Nó chỉ ở yên trên 80% từ 7,79 triệu bước (0,79 triệu bước riêng). Cuối lượt 97%; 50 dòng cuối nằm trong khoảng 97–99%.
- Lượt thử nối tiếp (mạng đã học 1-1 và 4-1) và lượt 8 màn ở cùng 46.592 bước riêng trên 6-1 (bước 372.736 của lượt 8 màn): x trung bình lúc huấn luyện 1640 so với 1072, cả hai chưa chạm cờ.
- **Lượt 9 màn (tới 9.999.360).** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,05; 2,5M 0,18; 3,0M 0,55; 3,5M 0,64; 4,0M 0,81; 4,5M 0,77; 5,0M 0,72; 5,5M 0,85; 6,0M 0,90; 6,5M 0,79; 7,25M 0,86; 8,0M 0,91; 9,0M 0,84; 9.999.360 0,95. Nó tới 0,8 lúc học lần đầu ở 404k bước riêng (4,00M bước tổng), sớm hơn lượt 8 màn một chút (0,44 triệu bước riêng), rồi dao động trong khoảng 0,72–0,90 tới 6,5M và 0,84–0,95 sau đó.
- Hệ số chậm k = 1,03, tức q (x trung bình lúc học chia x của cờ) lên gần bằng lượt 8 màn tính theo bước riêng; k ước trên toàn bộ số liệu tới 6,5M. Nhưng ở cùng khoảng 567k bước riêng, lượt 8 màn chạm cờ lúc học 0,88, lượt 9 màn 0,79.
- **Mạng 8 màn nhánh từ 4M.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) ở 4,5M / 5,5M / 6,5M / 8,0M / 9.998.336 bước tổng: 0,70 / 0,86 / 0,79 / 0,87 / 0,99; lượt 8 màn cũ ở cùng mốc: 0,80 / 0,89 / 0,89 / 0,89 / 0,97. Tính trên 100 lượt học gần nhất trong `episodes.csv`, nó tới 0,8 ở 5,07M bước tổng rồi không xuống dưới 0,77: **không có lần tụt sâu nào** như lần xuống 37% ở 7,59M của lượt 8 màn cũ (lần tụt ở 3,43M nằm trong đoạn hai lượt dùng chung, trước 4M). Chạm cờ của mọi lượt học trong 8,0–9,0M là 0,89, trong 9,0–10M là 0,96.

Giới hạn: mỗi lượt chỉ một seed, và trong lượt 8 màn phần bước của từng màn đổi theo thời gian cùng lúc với tốc độ học và hệ số entropy. Các nhận xét trên là quan sát, chưa phải kết luận về nguyên nhân.

## 4. Số chấm theo checkpoint

### Một mạng 8 màn (`runs/8-levels/from-scratch-10m`)

| Bước | 1,90M | 2,00M | 3,40M | 3,50M | 6,20M | 6,30M | 8,00M | 9,00M | 9,90M | 9,998M (cuối) |
|---|---|---|---|---|---|---|---|---|---|---|
| Bước riêng trên 6-1 | 237.568 | 250.368 | 378.374 | 391.011 | 631.829 | 639.644 | 810.568 | 902.425 | 969.506 | 975.805 |
| Chạm cờ /100 (seed 7) | 53 | 72 | 60 | 63 | 82 | 88 | 92 | 100 | 99 | 99 |
| Chạm cờ /100 (seed 11) | – | – | – | – | – | – | – | – | – | 99 |
| x trung bình (seed 7) | 2496 | 2737 | 2522 | 2666 | 2820 | 2909 | 2924 | 2969 | 2944 | 2944 |
| Chạm cờ /20 (seed 2026) | – | – | – | – | – | – | – | – | 20 | 20 |

- Checkpoint cuối được chấm kiểm tra thêm 100 lượt seed 11: 99/100 (99 chạm cờ, 1 rơi hố). Gộp với seed 7: 198/200 = 99,0%, khoảng tin cậy 95% 96,4–99,7% (công thức Wilson). Tệp ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed11/deaths-6-1/`. Video lượt chạm cờ đầu tiên theo lệnh chấm: `runs/8-levels/from-scratch-10m/eval/step-009998336-20ep-seed2026/videos/6-1.mp4`.
- Từ bước 6,30M tới cuối lượt, số chạm cờ /100 tăng từ 88 lên 99.
- Hai checkpoint cách nhau khoảng 100 nghìn bước có thể chênh 19 điểm (bước 1,90M và 2,00M: 53 và 72), nên không đọc xu hướng từ một checkpoint đơn lẻ.

### Lượt thử nối tiếp (`runs/multi-level/restart-test`)

Chưa chấm trên 6-1, và không chấm lại được vì checkpoint đã xóa. Số lúc huấn luyện ở cuối lượt (sau 46.592 bước riêng): chạm cờ 0%, x trung bình 1640.

### Phép thử 1: một mạng 14 màn, γ 0,97 (`runs/more-levels/probe1-gamma97`, 29/11/2026)

Nối tiếp checkpoint cuối của lượt 8 màn rồi học chung 14 màn trong 1.505.280 bước. Chỉ checkpoint cuối được chấm. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 4–6.

| | Điểm xuất phát (lượt 8 màn, bước 9.998.336) | Phép thử 1, bước 11.503.616 (cuối) |
|---|---|---|
| Bước riêng trên 6-1 | 975.805 | 1.029.068 (thêm 53.263) |
| Chạm cờ /100 (seed 7) | 99 | 98 |
| Chạm cờ /100 (seed 11) | 99 | 96 |
| Gộp 200 lượt | 198/200 | 194/200 |
| x trung bình (seed 7) | 2944 | 2960 |
| Chạm cờ lúc huấn luyện, cuối lượt | 97% | 89% |

- **6-1 mất 4 lượt trên 200, ít nhất trong sáu màn đã thạo, và vẫn trên ngưỡng (97,0%).** Dự đoán ghi trước cho sáu màn đã thạo (1-1, 3-1, 3-2, 4-1, 5-1, 6-1) là trung bình ≥ 0,85 và không màn nào dưới 0,70. Thật: 1.089/1.200 = 0,91 (trước 0,97), thấp nhất 5-1 0,745. Theo luật đọc đã chốt, γ 0,97 dùng được cho mạng nhiều màn.
- Critic quen γ mới sau khoảng 5 lần cập nhật (explained variance 0,52 → 0,88), còn các màn cũ tụt dần trong 300–600 nghìn bước đầu của phép thử rồi lên lại. Nguyên nhân chính vì vậy có lẽ là sáu màn mới cùng chen vào, không phải γ. Phép thử không tách được hai nguyên nhân vì không chạy đối chứng γ 0,9.
- Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_6-1.json` và `100-seed11_011503616_6-1.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

Một mạng học chung 9 màn từ đầu, học tới bước 9.999.360 theo chặng (Mục 2). Chỉ hai checkpoint được chấm, mỗi checkpoint 100 lượt seed 7 và 100 lượt seed 11: `step_006501888.pt` (lúc lượt tạm dừng chờ quyết) và checkpoint cuối `step_009999360.pt`. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 7 và Mục 8.

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 6-1 | khoảng 567k (8,7% số bước tới đó) | khoảng 747k (7,5% của lượt) |
| Chạm cờ /100 (seed 7) | 64 | 94 |
| Chạm cờ /100 (seed 11) | 68 | 96 |
| Gộp 200 lượt | 132/200 = 66% | 190/200 = 95% |
| x trung bình (200 lượt) | 2796 | 2935 |
| x xa nhất (200 lượt) | 2969 | 2969 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,79 | 0,95 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 190/200 = 95%, vượt ngưỡng 0,8.** Hơn 6.501.888 58 lượt. Thấp hơn checkpoint cuối của lượt 8 màn (198/200, bước 9.998.336, 975.805 bước riêng).
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** Ở 6.501.888, 6-1 chấm thấp hơn lúc học 0,13 (0,66 so với 0,79); 4-1 và 1-4 cũng thấp hơn 0,10–0,13, nên lúc đó "đã thạo lúc học" chưa chắc vững khi chấm. Ở checkpoint cuối hai số bằng nhau (0,95). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_6-1.json`, `100-seed11_006501888_6-1.json` (6.501.888), `100-seed7_009999360_6-1.json` và `100-seed11_009999360_6-1.json` (checkpoint cuối).

### Mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`)

Nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, rồi học chung 8 màn tới bước 9.998.336 (Mục 2). Chỉ checkpoint cuối `step_009998336.pt` được chấm, mỗi seed 100 lượt (seed 7 và seed 11). Điểm xuất phát được chấm cùng cách trước khi chạy. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 11.

| | Điểm xuất phát (lượt 8 màn cũ, bước 4.001.792) | Nhánh, bước 9.998.336 (cuối) | Lượt 8 màn cũ, bước 9.998.336 (cuối) |
|---|---|---|---|
| Bước riêng trên 6-1 | 441.851 | 904.426 (thêm 462.575) | 975.805 |
| Chạm cờ /100 (seed 7) | 58 | 99 | 99 |
| Chạm cờ /100 (seed 11) | 54 | 99 | 99 |
| Gộp 200 lượt | 112/200 = 56% | **198/200 = 99%** | 198/200 = 99% |
| x trung bình (200 lượt) | 2704 | 2965 | 2947 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,80 | 0,99 | 0,97 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm | 20 |

- **Cả mạng: 8/8 màn ≥ 0,8 khi chấm**, mạng đầu tiên của nhóm qua cả 8 màn của nó: 1-1 0,985; 3-1 0,87; 3-2 0,955; 4-1 0,98; 5-1 0,91; 5-2 0,835; 6-1 0,99; 1-4 0,965. Lượt 8 màn cũ được 6/8 (trượt 5-2 0,75 và 2-1 0,04), lượt 9 màn 6/9.
- **6-1: 198/200 = 99%** (khoảng tin cậy 95% 96,4–99,7%, Wilson), bằng mạng 8 màn cũ và cao nhất trong 8 màn của nhánh.
- **Điểm chấm so với chạm cờ lúc học:** 0,99 so với 0,99. Trung bình trên 8 màn của nhánh, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,021).
- **Chỗ hỏng khi chấm** (2 lượt trên 200): x 2387 và x 2663, mỗi chỗ một lượt. Không lượt nào hỏng ở x 2802–2810, chỗ mạng 8 màn cũ rơi hố 9 lượt ở bước 6,30M (Mục 5). Lúc học, ở chặng cuối chỉ vùng x 2304–2559 có tỉ lệ chết 0,03; các vùng khác thấp hơn.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`, seed chấm 2026 và 1–9) chưa chạy: theo quy trình nó chạy sau một kết quả tốt; đang chờ Dũng duyệt.
- Tệp ở `runs/more-levels/eight-from-old-4m/eval/100-seed7_009998336_6-1.json` và `100-seed11_009998336_6-1.json`; điểm xuất phát ở `runs/8-levels/from-scratch-10m/eval/ckpt-4m/`.

## 5. Mario hỏng ở đâu

### Lý do kết thúc lượt theo checkpoint (100 lượt seed 7)

| Bước | Chạm cờ | Chết vì địch | Rơi hố |
|---|---|---|---|
| 2,00M | 72 | 12 | 16 |
| 3,40M | 60 | 28 | 12 |
| 3,50M | 63 | 12 | 25 |
| 6,20M | 82 | 10 | 8 |
| 6,30M | 88 | 2 | 10 |
| 8,00M | 92 | 1 | 7 |
| 9,00M | 100 | 0 | 0 |
| 9,90M | 99 | 1 | 0 |
| 9,998M | 99 | 1 | 0 |

Lý do đọc từ trạng thái trình giả lập bằng `experiments/death_look.py`, cùng các lượt với `evaluate.py`. "Chết vì địch" là chết khi còn trong màn hình (địch, cây ăn thịt, đạn); "hết giờ" là đồng hồ của trò chơi về 0, thường do Mario kẹt trước một vật cản. Checkpoint 1,90M chỉ có tệp của `evaluate.py`, không có lý do.

### Chỗ kết thúc ở checkpoint cuối (bước 9.998.336, 1 lượt hỏng trên 100)

| Khoảng x | Số lượt | Lý do kết thúc | x cuối cụ thể |
|---|---|---|---|
| 500–599 | 1 | 1 chạm địch | 513 |

Bảng đủ ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed7/deaths-6-1/look.txt`.

- Ở bước 6,30M, 9 trên 12 lượt hỏng là rơi hố ở x 2802–2810, cách cờ (x = 2969) khoảng 160 điểm ảnh. Ở checkpoint cuối không còn lượt nào hỏng ở đó; chỉ còn 1 lượt chạm địch ở x = 513.
- Chưa xem khung hình các lượt hỏng của mạng 8 màn ở 6-1.

## 6. Mạng không học 6-1 thì chơi 6-1 thế nào

| Mạng | Chạm cờ ở 6-1 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 408 | 645 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | chưa chấm | – | – |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 388 | 498 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 476 | 1138 |

Không mạng nào chạm cờ ở 6-1 khi chưa học màn này; x xa nhất là 1138.

## 7. Điều chưa biết

- Vì sao số lúc huấn luyện của 6-1 tụt sâu hai lần (xuống 32% và 37%). Mạng 8 màn nhánh từ 4M, đi tiếp từ checkpoint 4M của cùng lượt, không có lần tụt sâu nào sau 4M (100 lượt học gần nhất ≥ 0,77 từ khi tới 0,8). Chưa biết vì sao lần tụt ở 7,59M của lượt cũ không lặp lại ở nhánh.
- Một mạng chỉ học 6-1 cần bao nhiêu bước để vượt ngưỡng: chưa có lượt một màn nào cho 6-1, nên chưa so được học chung với học riêng như ở 1-1 và 4-1.
- Mọi kết quả mới có một seed huấn luyện.
- Vì sao ở lượt 9 màn điểm chấm của 6-1 ở 6.501.888 (66%) thấp hơn chạm cờ lúc học (0,79), dù q lên gần bằng lượt 8 màn (k = 1,03). Chạm cờ lúc học của 6-1 ở lượt này cũng dao động (0,72–0,90 sau khi đã tới 0,8), giống hai lần tụt ở lượt 8 màn. Chạy tiếp tới 9.999.360 thì 6-1 ở 0,84–0,95 lúc học ở các mốc đo từ 7,25M, và checkpoint cuối chấm 190/200 = 95%.
- Mạng 8 màn nhánh từ 4M (198/200 ở 6-1) chưa được chấm theo lệnh của đề; phép thử 20 lượt với 10 seed chấm đang chờ Dũng duyệt.

Các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 8. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 24/11/2026 | Tạo báo cáo từ lượt 8 màn (đã kết thúc) và lượt thử nối tiếp. |
| 24/11/2026 | Thêm lần chấm kiểm tra 100 lượt seed 11 ở checkpoint cuối của lượt 8 màn (99/100, gộp hai seed 198/200) và đường dẫn video quay bằng lệnh chấm. |
| 29/11/2026 | Thêm phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; 6-1 được 194/200 so với 198/200 ở điểm xuất phát): đầu báo cáo, Mục 2, Mục 4. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 6-1 được 132/200 = 66% (seed 7: 64, seed 11: 68), dưới ngưỡng dù chạm cờ lúc học 0,79 và đã tới 0,8 ở 404k bước riêng; k = 1,03. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 6-1 được 190/200 = 95% (seed 7: 94, seed 11: 96), vượt ngưỡng; chạm cờ lúc học 0,95; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 1/12/2026 | Thêm mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`: nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới 9.998.336; chỉ chấm checkpoint cuối): 6-1 được 198/200 = 99% (seed 7: 99, seed 11: 99), bằng mạng 8 màn cũ; chạm cờ lúc học 0,99, 904.426 bước riêng, không có lần tụt sâu nào sau 4M; cả mạng 8/8 màn ≥ 0,8. Chỗ hỏng khi chấm: 2 lượt (x 2387, x 2663). Phép thử 20 lượt với 10 seed chấm chờ Dũng duyệt. Mục 1: thêm dòng của mạng này. Đầu báo cáo, Mục 1, 2, 3, 4 và 7. |
