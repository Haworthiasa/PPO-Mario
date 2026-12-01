# Báo cáo màn 3-2

Cập nhật lần cuối: 1/12/2026: thêm mạng 8 màn nhánh từ 4M (nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới bước 9.998.336, `runs/more-levels/eight-from-old-4m`; chỉ chấm checkpoint cuối; mạng được **8/8 màn ≥ 0,8**, 3-2 được 191/200), Mục 1, 2, 3, 4 và 7. Lần trước: 30/11/2026: thêm lượt 9 màn (một mạng học chung 9 màn từ đầu, `runs/more-levels/nine-from-scratch`, học tới bước 9.999.360; chấm checkpoint 6.501.888 và checkpoint cuối; mạng cuối được 6/9 màn ≥ 0,8, có 3-2), Mục 1, 2, 3, 4 và 7. Trước đó: 29/11/2026: thêm phép thử 1 (một mạng 14 màn nối tiếp lượt 8 màn, `runs/more-levels/probe1-gamma97`; chỉ checkpoint cuối được chấm), Mục 2 và 4. Trước đó: 24/11/2026, 10:30. Lượt 8 màn đã kết thúc ở bước 9.998.336; 10 checkpoint của nó đã được chấm 100 lượt seed 7 trên 3-2, 2 checkpoint đã được chấm theo lệnh của đề. Checkpoint cuối đã được chấm thêm 100 lượt seed 11.

Quy ước: **bước** là bước tác tử. **Số chấm** là kết quả của `evaluate.py` (100 lượt seed 7 để ra quyết định, 20 lượt seed 2026 là đúng lệnh chấm của đề). **Số lúc huấn luyện** là tỉ lệ chạm cờ của 100 lượt huấn luyện gần nhất trong `progress.csv`; hai loại số có thể lệch nhau hơn 10 điểm. Cờ của 3-2 ở x = 3337; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 20 lượt, seed 2026 |
|---|---|---|---|
| Một mạng 8 màn (cao nhất theo 100 lượt) | `runs/8-levels/from-scratch-10m`, bước 9.900.032 | 98/100 | 20/20 |
| Một mạng 8 màn (checkpoint cuối) | `runs/8-levels/from-scratch-10m`, bước 9.998.336 | 96/100 | 20/20 |
| Một mạng 9 màn học từ đầu (lượt 9 màn, checkpoint cuối) | `runs/more-levels/nine-from-scratch`, bước 9.999.360 | 98/100 (seed 11: 100/100) | chưa chấm |
| Một mạng 8 màn nhánh từ 4M (checkpoint cuối; 8/8 màn ≥ 0,8) | `runs/more-levels/eight-from-old-4m`, bước 9.998.336 | 95/100 (seed 11: 96/100) | chưa chấm |

Ở checkpoint cuối (bước 9.998.336), mạng 8 màn đạt 96/100 theo 100 lượt seed 7 và 20/20 theo lệnh chấm. Màn 3-2 vượt ngưỡng 0,8 ở mạng này. Checkpoint cao nhất theo 100 lượt là bước 9.900.032 (98/100). Màn 3-2 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

Checkpoint cuối của lượt 9 màn (bước 9.999.360, khoảng 670k bước riêng) bằng checkpoint 9.900.032 của mạng 8 màn theo seed 7 (98/100). Gộp hai seed nó được 198/200 = 99%, cao hơn checkpoint cuối của mạng 8 màn (194/200). Nó chưa được chấm theo lệnh của đề (Mục 4).

Mạng 8 màn nhánh từ 4M (1/12/2026, khoảng 1.024k bước riêng) là mạng đầu tiên của nhóm qua cả 8 màn của nó. Ở 3-2 nó được 191/200 = 95,5%, vượt ngưỡng nhưng thấp hơn một chút so với lượt 9 màn (198/200) và mạng 8 màn cũ (194/200) (Mục 4). Kết quả tốt nhất ở 3-2 vẫn là checkpoint cuối của lượt 9 màn.

## 2. Các lượt chạy có huấn luyện 3-2

Mọi lượt đều dùng seed 1, 8 môi trường × 512 bước, γ = 0,9, bộ hành động `simple`.

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 3-2 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/multi-level/restart-test` | 8 | 372.736 (nối tiếp mạng 2 màn) | 46.592 | 1,4e-4 | 1% |
| `runs/8-levels/from-scratch-10m` | 8 | 9.998.336 | 999.830 | 2e-4 giảm về 0 | 99% |
| `runs/more-levels/probe1-gamma97` (phép thử 1; GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 56.684 thêm | luật KL, trần 4e-4 giảm về 0 | 94% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 670k (6,7%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 93% (làm mượt 9 dòng) |
| `runs/more-levels/eight-from-old-4m` (mạng 8 màn nhánh từ 4M; GPU, 16 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002 như lượt 8 màn cũ) | 8 | 5.996.544 (nối tiếp lượt 8 màn cũ ở bước 4.001.792, tới 9.998.336; theo chặng) | 538.220 thêm (1.023.537 tính cả 485.317 bước của lượt cũ tới 4M) | đi tiếp lịch 2e-4 giảm về 0 của lượt cũ (1,2e-4 ở 4M); KL mục tiêu 0,03 | 92% (làm mượt 9 dòng) |

- Ở lượt 8 màn, mỗi màn chạy trên một môi trường tới bước 2.002.944, nên 3-2 nhận 1/8 số bước đó. Sau đó phần bước chia theo tỉ lệ hỏng lúc huấn luyện (sàn 6%, trần 30%, ghi trong `allocation.csv`): 3-2 nhận 9% số bước của chặng này (13% ở triệu bước thứ 3, 8% ở triệu bước thứ 7, 8% ở triệu bước thứ 10).
- Bước riêng trên 3-2 = 1/8 của 2.002.944 bước đầu cộng dồn cột `steps_3-2` của `allocation.csv`.
- Lượt thử nối tiếp lấy mạng 2 màn (1-1 và 4-1) ở bước 2.904.064 rồi cho học 8 màn 1-1, 4-1, 2-1, 3-1, 3-2, 5-1, 6-1, 8-1, mỗi màn một môi trường, tốc độ học 1,4e-4. Nó bị dừng tay sau 372.736 bước; chỉ còn `progress.csv` và `summary.txt`, checkpoint đã xóa.
- Phép thử 1 học chung 8 màn cũ và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`), nên 3-2 chỉ nhận 3,8% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; thiết kế ở `docs/more-levels.md`, Mục 4.
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 3-2 nhận 6,7% số bước (8,0% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác, kể cả 3-2, 5–6%.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.
- Mạng 8 màn nhánh từ 4M nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (trọng số và optimizer), bỏ 2-1 và thêm 1-4: tập màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4. Tổng bước trên đường là 4.001.792 của lượt cũ cộng 5.996.544 của nhánh, tức 9.998.336 ≤ 10M. γ, λ, clip, tốc độ học, entropy và các mẹo như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng.
- Bước chia theo luật `target` 0,9, sàn 4%, trần 30% (`configs/group-8-levels-old4m.yaml`); chặng cuối 8.003.584 → 9.998.336 dùng sàn 6% (`configs/group-8-levels-old4m-final.yaml`). Nhánh chạy theo chặng, dừng ở 4.501.504 → 5.500.928 → 6.500.352 → 8.003.584 → 9.998.336 để kiểm theo luật ghi trước; không luật nào báo. 3-2 nhận 9,0% số bước của nhánh (6–12% mỗi chặng; 12% ở chặng 6,5–8,0M, lúc nó tụt). Chi tiết ở `docs/more-levels.md`, Mục 11.

## 3. Đường cong học

![Tỉ lệ chạm cờ lúc huấn luyện của màn 3-2 qua các lượt chạy](figures/3-2-training.png)

Hình vẽ bằng `python experiments/level_curves.py 3-2`.

- **Màn 3-2 kết thúc với số lúc huấn luyện cao nhất trong tám màn (99%).** Số lúc huấn luyện lần đầu khác 0 ở 0,55 triệu bước (0,07 triệu bước riêng), chạm 50% ở 3,06 triệu (0,39 triệu riêng), chạm 80% lần đầu ở 4,37 triệu (0,52 triệu riêng), ở yên trên 80% từ 7,50 triệu (0,79 triệu riêng). Cuối lượt 99%; 50 dòng cuối nằm trong khoảng 96–99%.
- **Một lần tụt mạnh quanh mốc 2 triệu bước:** từ 29% xuống 3%. Số chấm cũng tụt cùng lúc: 28/100 ở bước 1,90M, 3/100 ở bước 2,00M (Mục 4). Checkpoint 2,00M có trước lúc đổi cách chia bước, nên lần tụt này không do việc đổi đó.
- Lượt thử nối tiếp (mạng đã học 1-1 và 4-1) và lượt 8 màn ở cùng 46.592 bước riêng trên 3-2 (bước 372.736 của lượt 8 màn): x trung bình lúc huấn luyện 2214 so với 974, chạm cờ 1% so với 0%.
- **Lượt 9 màn (tới 9.999.360) học 3-2 nhanh hơn lượt 8 màn tính theo bước riêng.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,01; 2,5M 0,59; 3,0M 0,63; 3,5M 0,69; 4,0M 0,77; 4,5M 0,83; 5,0M 0,76; 5,5M 0,89; 6,0M 0,89; 6,5M 0,90; 7,25M 0,96; 8,0M 0,90; 9,0M 0,90; 9.999.360 0,93. Nó tới 0,8 lúc học lần đầu ở 374k bước riêng (4,01M bước tổng), sớm hơn lượt 8 màn (0,52 triệu bước riêng). Từ 5,5M, mọi mốc trên đều ≥ 0,89.
- Hệ số chậm k = 0,80: q (x trung bình lúc học chia x của cờ) của lượt 9 màn ở o bước riêng xấp xỉ q của lượt 8 màn ở o/k, ước trên toàn bộ số liệu tới 6,5M. k < 1 nghĩa là mỗi bước riêng dạy được nhiều hơn lượt 8 màn. Ở cùng khoảng 520k bước riêng, lượt 8 màn chạm cờ lúc học 0,78, lượt 9 màn 0,90.
- **Mạng 8 màn nhánh từ 4M.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) ở 4,5M / 5,5M / 6,5M / 8,0M / 9.998.336 bước tổng: 0,71 / 0,79 / 0,81 / 0,89 / 0,92; lượt 8 màn cũ ở cùng mốc: 0,84 / 0,81 / 0,72 / 0,91 / 0,99. Chạm cờ của mọi lượt học trong 8,0–9,0M là 0,89, trong 9,0–10M là 0,91.
- **Nhánh có một lần tụt mạnh ngay đầu chặng 6,5–8,0M.** Chạm cờ của các lượt học trong 6,5–6,75M chỉ 0,52; 100 lượt học gần nhất (`episodes.csv`) thấp nhất 0,35 ở 6,61M. Trong 6,5–6,75M, 52/177 lượt tới x 2048 chết ở x 2067–2075, gần chỗ x 2012–2077 mà mạng 8 màn cũ rơi hố 10 lượt ở bước 6,30M (Mục 5). Ở 7,0–7,25M nó đã lên lại 0,81. Ở chặng cuối, vùng x 2048–2303 còn chết 0,03 lúc học, và 100 lượt học gần nhất không xuống dưới 0,83.

Giới hạn: mỗi lượt chỉ một seed, và trong lượt 8 màn phần bước của từng màn đổi theo thời gian cùng lúc với tốc độ học và hệ số entropy. Các nhận xét trên là quan sát, chưa phải kết luận về nguyên nhân.

## 4. Số chấm theo checkpoint

### Một mạng 8 màn (`runs/8-levels/from-scratch-10m`)

| Bước | 1,90M | 2,00M | 3,40M | 3,50M | 6,20M | 6,30M | 8,00M | 9,00M | 9,90M | 9,998M (cuối) |
|---|---|---|---|---|---|---|---|---|---|---|
| Bước riêng trên 3-2 | 237.568 | 250.368 | 421.392 | 433.436 | 680.015 | 689.224 | 838.202 | 920.100 | 990.724 | 999.830 |
| Chạm cờ /100 (seed 7) | 28 | 3 | 62 | 56 | 61 | 75 | 85 | 94 | 98 | 96 |
| Chạm cờ /100 (seed 11) | – | – | – | – | – | – | – | – | – | 98 |
| x trung bình (seed 7) | 2222 | 1808 | 2878 | 2833 | 2683 | 3000 | 3072 | 3264 | 3310 | 3250 |
| Chạm cờ /20 (seed 2026) | – | – | – | – | – | – | – | – | 20 | 20 |

- Checkpoint cuối được chấm kiểm tra thêm 100 lượt seed 11: 98/100 (98 chạm cờ, 2 chạm địch). Gộp với seed 7: 194/200 = 97,0%, khoảng tin cậy 95% 93,6–98,6% (công thức Wilson). Tệp ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed11/deaths-3-2/`. Video lượt chạm cờ đầu tiên theo lệnh chấm: `runs/8-levels/from-scratch-10m/eval/step-009998336-20ep-seed2026/videos/3-2.mp4`.
- Từ bước 6,30M tới cuối lượt, số chạm cờ /100 tăng từ 75 lên 96.
- Hai checkpoint cách nhau khoảng 100 nghìn bước có thể chênh 25 điểm (bước 1,90M và 2,00M: 28 và 3), nên không đọc xu hướng từ một checkpoint đơn lẻ.

### Lượt thử nối tiếp (`runs/multi-level/restart-test`)

Chưa chấm trên 3-2, và không chấm lại được vì checkpoint đã xóa. Số lúc huấn luyện ở cuối lượt (sau 46.592 bước riêng): chạm cờ 1%, x trung bình 2214.

### Phép thử 1: một mạng 14 màn, γ 0,97 (`runs/more-levels/probe1-gamma97`, 29/11/2026)

Nối tiếp checkpoint cuối của lượt 8 màn rồi học chung 14 màn trong 1.505.280 bước. Chỉ checkpoint cuối được chấm. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 4–6.

| | Điểm xuất phát (lượt 8 màn, bước 9.998.336) | Phép thử 1, bước 11.503.616 (cuối) |
|---|---|---|
| Bước riêng trên 3-2 | 999.830 | 1.056.514 (thêm 56.684) |
| Chạm cờ /100 (seed 7) | 96 | 92 |
| Chạm cờ /100 (seed 11) | 98 | 94 |
| Gộp 200 lượt | 194/200 | 186/200 |
| x trung bình (seed 7) | 3250 | 3237 |
| Chạm cờ lúc huấn luyện, cuối lượt | 99% | 94% |

- **3-2 mất 8 lượt trên 200 nhưng vẫn trên ngưỡng (93,0%).** Dự đoán ghi trước cho sáu màn đã thạo (1-1, 3-1, 3-2, 4-1, 5-1, 6-1) là trung bình ≥ 0,85 và không màn nào dưới 0,70. Thật: 1.089/1.200 = 0,91 (trước 0,97), thấp nhất 5-1 0,745. Theo luật đọc đã chốt, γ 0,97 dùng được cho mạng nhiều màn.
- Chạm cờ lúc học của 3-2 theo từng 150 nghìn bước của phép thử: 0,96 (0–150k), 0,81 (300–450k), 0,70 (450–600k), 0,93 (900–1.050k), 0,96 (1.350–1.500k). Nó tụt trong 300–600 nghìn bước đầu rồi lên lại hẳn.
- Critic quen γ mới sau khoảng 5 lần cập nhật (explained variance 0,52 → 0,88), nhanh hơn nhiều so với lúc các màn cũ tụt. Nguyên nhân chính vì vậy có lẽ là sáu màn mới cùng chen vào, không phải γ. Phép thử không tách được hai nguyên nhân vì không chạy đối chứng γ 0,9.
- Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_3-2.json` và `100-seed11_011503616_3-2.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

Một mạng học chung 9 màn từ đầu, học tới bước 9.999.360 theo chặng (Mục 2). Chỉ hai checkpoint được chấm, mỗi checkpoint 100 lượt seed 7 và 100 lượt seed 11: `step_006501888.pt` (lúc lượt tạm dừng chờ quyết) và checkpoint cuối `step_009999360.pt`. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 7 và Mục 8.

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 3-2 | khoảng 520k (8,0% số bước tới đó) | khoảng 670k (6,7% của lượt) |
| Chạm cờ /100 (seed 7) | 95 | 98 |
| Chạm cờ /100 (seed 11) | 95 | 100 |
| Gộp 200 lượt | 190/200 = 95% | 198/200 = 99% |
| x trung bình (200 lượt) | 3272 | 3321 |
| x xa nhất (200 lượt) | 3337 | 3337 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,90 | 0,93 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 198/200 = 99%, vượt ngưỡng 0,8.** Hơn 6.501.888 8 lượt. Ở 6.501.888 nó đã gần bằng checkpoint cuối của lượt 8 màn (194/200, bước 9.998.336, 999.830 bước riêng) với khoảng một nửa số bước riêng; ở checkpoint cuối nó cao hơn, với khoảng 2/3 số bước riêng.
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** 3-2 chấm cao hơn lúc học ở cả hai checkpoint (0,95 so với 0,90; 0,99 so với 0,93). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_3-2.json`, `100-seed11_006501888_3-2.json` (6.501.888), `100-seed7_009999360_3-2.json` và `100-seed11_009999360_3-2.json` (checkpoint cuối).

### Mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`)

Nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, rồi học chung 8 màn tới bước 9.998.336 (Mục 2). Chỉ checkpoint cuối `step_009998336.pt` được chấm, mỗi seed 100 lượt (seed 7 và seed 11). Điểm xuất phát được chấm cùng cách trước khi chạy. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 11.

| | Điểm xuất phát (lượt 8 màn cũ, bước 4.001.792) | Nhánh, bước 9.998.336 (cuối) | Lượt 8 màn cũ, bước 9.998.336 (cuối) |
|---|---|---|---|
| Bước riêng trên 3-2 | 485.317 | 1.023.537 (thêm 538.220) | 999.830 |
| Chạm cờ /100 (seed 7) | 87 | 95 | 96 |
| Chạm cờ /100 (seed 11) | 88 | 96 | 98 |
| Gộp 200 lượt | 175/200 = 87,5% | **191/200 = 95,5%** | 194/200 = 97% |
| x trung bình (200 lượt) | 3162 | 3279 | 3275 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,70 | 0,92 | 0,99 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm | 20 |

- **Cả mạng: 8/8 màn ≥ 0,8 khi chấm**, mạng đầu tiên của nhóm qua cả 8 màn của nó: 1-1 0,985; 3-1 0,87; 3-2 0,955; 4-1 0,98; 5-1 0,91; 5-2 0,835; 6-1 0,99; 1-4 0,965. Lượt 8 màn cũ được 6/8 (trượt 5-2 0,75 và 2-1 0,04), lượt 9 màn 6/9.
- **3-2: 191/200 = 95,5%** (khoảng tin cậy 95% 91,7–97,6%, Wilson), vượt ngưỡng. Ngang mạng 8 màn cũ (194/200) với số bước riêng gần bằng; thấp hơn lượt 9 màn (198/200, khoảng 670k bước riêng).
- **Điểm chấm so với chạm cờ lúc học:** 0,955 so với 0,92. Trung bình trên 8 màn của nhánh, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,021).
- **Chỗ hỏng khi chấm** (9 lượt trên 200), không chỗ nào quá 3 lượt:
  - x 1987–2000: 3 lượt, chỗ mạng 8 màn cũ rơi hố ở x 1988 (Mục 5); thêm 1 lượt ở x 1874.
  - x 2702–2841: 3 lượt (2702, 2840, 2841).
  - x 1017 và x 1250: mỗi chỗ 1 lượt.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`, seed chấm 2026 và 1–9) chưa chạy: theo quy trình nó chạy sau một kết quả tốt; đang chờ Dũng duyệt.
- Tệp ở `runs/more-levels/eight-from-old-4m/eval/100-seed7_009998336_3-2.json` và `100-seed11_009998336_3-2.json`; điểm xuất phát ở `runs/8-levels/from-scratch-10m/eval/ckpt-4m/`.

## 5. Mario hỏng ở đâu

### Lý do kết thúc lượt theo checkpoint (100 lượt seed 7)

| Bước | Chạm cờ | Chết vì địch | Rơi hố |
|---|---|---|---|
| 2,00M | 3 | 29 | 68 |
| 3,40M | 62 | 21 | 17 |
| 3,50M | 56 | 30 | 14 |
| 6,20M | 61 | 30 | 9 |
| 6,30M | 75 | 15 | 10 |
| 8,00M | 85 | 5 | 10 |
| 9,00M | 94 | 1 | 5 |
| 9,90M | 98 | 2 | 0 |
| 9,998M | 96 | 3 | 1 |

Lý do đọc từ trạng thái trình giả lập bằng `experiments/death_look.py`, cùng các lượt với `evaluate.py`. "Chết vì địch" là chết khi còn trong màn hình (địch, cây ăn thịt, đạn); "hết giờ" là đồng hồ của trò chơi về 0, thường do Mario kẹt trước một vật cản. Checkpoint 1,90M chỉ có tệp của `evaluate.py`, không có lý do.

### Chỗ kết thúc ở checkpoint cuối (bước 9.998.336, 4 lượt hỏng trên 100)

| Khoảng x | Số lượt | Lý do kết thúc | x cuối cụ thể |
|---|---|---|---|
| 400–499 | 1 | 1 chạm địch | 496 |
| 1100–1199 | 2 | 2 chạm địch | 1105 |
| 1900–1999 | 1 | 1 rơi hố | 1988 |

Bảng đủ ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed7/deaths-3-2/look.txt`.

- Ở bước 6,30M, chỗ đông nhất là x 2012–2077 với 10 lượt rơi hố. Ở checkpoint cuối không còn lượt nào hỏng ở đó.
- Checkpoint cuối còn 4 lượt hỏng: x = 496 (chạm địch), x = 1105 (2 lượt chạm địch), x = 1988 (rơi hố).
- Chưa xem khung hình các lượt hỏng của mạng 8 màn ở 3-2.

## 6. Mạng không học 3-2 thì chơi 3-2 thế nào

| Mạng | Chạm cờ ở 3-2 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 425 | 1107 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | 0/20 | 264 | 660 |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 341 | 1104 |
| Một mạng 2 màn 1-1 và 4-1, bước 1.503.232 | 0/20 | 694 | 1876 |
| Một mạng 2 màn 1-1 và 4-1, bước 1.900.544 | 0/20 | 772 | 2082 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 840 | 1312 |

Không mạng nào chạm cờ ở 3-2 khi chưa học màn này. Mạng 2 màn 1-1 và 4-1 đi xa nhất (x trung bình 694–840, xa nhất 2082), xa hơn cả ba mạng một màn.

## 7. Điều chưa biết

- Vì sao số chấm và số lúc huấn luyện của 3-2 cùng tụt mạnh quanh mốc 2 triệu bước.
- Một mạng chỉ học 3-2 cần bao nhiêu bước để vượt ngưỡng: chưa có lượt một màn nào cho 3-2, nên chưa so được học chung với học riêng như ở 1-1 và 4-1.
- Mọi kết quả mới có một seed huấn luyện.
- Vì sao lượt 9 màn học 3-2 nhanh hơn lượt 8 màn tính theo bước riêng (k = 0,80), trong khi sáu màn cũ còn lại chậm hơn hoặc ngang (k 1,03–1,51). Hai lượt khác nhau nhiều thứ cùng lúc (tập màn, 18 × 256 so với 8 × 512, luật chia bước từ bước 0, đổi màn sau mỗi lượt chơi), nên chưa tách được nguyên nhân.
- Vì sao ở mạng 8 màn nhánh từ 4M, 3-2 tụt mạnh ngay sau lần nối tiếp ở 6.500.352 (0,35 theo 100 lượt học gần nhất, chết dồn ở x 2067–2075) rồi lên lại trong khoảng 500k bước tổng. Chưa xem khung hình. Mạng 8 màn cũ cũng có lần tụt quanh mốc 2 triệu bước (ý đầu của mục này).
- Mạng 8 màn nhánh từ 4M chưa được chấm theo lệnh của đề; phép thử 20 lượt với 10 seed chấm đang chờ Dũng duyệt.

Các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 8. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 24/11/2026 | Tạo báo cáo từ lượt 8 màn (đã kết thúc) và lượt thử nối tiếp. |
| 24/11/2026 | Thêm lần chấm kiểm tra 100 lượt seed 11 ở checkpoint cuối của lượt 8 màn (98/100, gộp hai seed 194/200) và đường dẫn video quay bằng lệnh chấm. |
| 29/11/2026 | Thêm phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; 3-2 được 186/200 so với 194/200 ở điểm xuất phát): đầu báo cáo, Mục 2, Mục 4. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 3-2 được 190/200 = 95% (seed 7: 95, seed 11: 95), chạm cờ lúc học 0,90, tới 0,8 lúc học ở 374k bước riêng, k = 0,80. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 3-2 được 198/200 = 99% (seed 7: 98, seed 11: 100), chạm cờ lúc học 0,93; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Mục 1: thêm dòng checkpoint cuối của lượt 9 màn (bằng checkpoint 9.900.032 của mạng 8 màn theo seed 7, cao hơn checkpoint cuối của nó khi gộp hai seed). Đầu báo cáo, Mục 1, 2, 3 và 4. |
| 1/12/2026 | Thêm mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`: nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới 9.998.336; chỉ chấm checkpoint cuối): 3-2 được 191/200 = 95,5% (seed 7: 95, seed 11: 96), chạm cờ lúc học 0,92, 1.023.537 bước riêng; cả mạng 8/8 màn ≥ 0,8. Thêm lần tụt lúc học đầu chặng 6,5–8,0M (0,35, chết ở x 2067–2075) và chỗ hỏng khi chấm (9 lượt). Phép thử 20 lượt với 10 seed chấm chờ Dũng duyệt. Mục 1: thêm dòng của mạng này; kết quả tốt nhất ở 3-2 vẫn là lượt 9 màn. Đầu báo cáo, Mục 1, 2, 3, 4 và 7. |
