# Báo cáo màn 5-1

Cập nhật lần cuối: 1/12/2026: thêm mạng 8 màn nhánh từ 4M (nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới bước 9.998.336, `runs/more-levels/eight-from-old-4m`; chỉ chấm checkpoint cuối; mạng được **8/8 màn ≥ 0,8**, 5-1 được 182/200, cao nhất hiện có), Mục 1, 2, 3, 4 và 7. Lần trước: 30/11/2026: thêm lượt 9 màn (một mạng học chung 9 màn từ đầu, `runs/more-levels/nine-from-scratch`, học tới bước 9.999.360; chấm checkpoint 6.501.888 và checkpoint cuối; mạng cuối được 6/9 màn ≥ 0,8, 5-1 trượt), Mục 2, 3, 4 và 7. Trước đó: 29/11/2026: thêm phép thử 1 (một mạng 14 màn nối tiếp lượt 8 màn, `runs/more-levels/probe1-gamma97`; chỉ checkpoint cuối được chấm), Mục 2 và 4. Trước đó: 24/11/2026, 10:30. Lượt 8 màn đã kết thúc ở bước 9.998.336; 10 checkpoint của nó đã được chấm 100 lượt seed 7 trên 5-1, 2 checkpoint đã được chấm theo lệnh của đề. Checkpoint cuối đã được chấm thêm 100 lượt seed 11.

Quy ước: **bước** là bước tác tử. **Số chấm** là kết quả của `evaluate.py` (100 lượt seed 7 để ra quyết định, 20 lượt seed 2026 là đúng lệnh chấm của đề). **Số lúc huấn luyện** là tỉ lệ chạm cờ của 100 lượt huấn luyện gần nhất trong `progress.csv`; hai loại số có thể lệch nhau hơn 10 điểm. Cờ của 5-1 ở x = 3177; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 20 lượt, seed 2026 |
|---|---|---|---|
| Một mạng 8 màn | `runs/8-levels/from-scratch-10m`, bước 9.900.032 | 84/100 | 17/20 |
| Một mạng 8 màn (checkpoint cuối) | `runs/8-levels/from-scratch-10m`, bước 9.998.336 | 91/100 | 16/20 |
| Một mạng 8 màn nhánh từ 4M (checkpoint cuối; 8/8 màn ≥ 0,8) | `runs/more-levels/eight-from-old-4m`, bước 9.998.336 | 90/100 (seed 11: 92/100) | chưa chấm |

Ở checkpoint cuối (bước 9.998.336), mạng 8 màn đạt 91/100 theo 100 lượt seed 7 và 16/20 theo lệnh chấm. Màn 5-1 vượt ngưỡng 0,8 ở mạng này. Màn 5-1 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

Mạng 8 màn nhánh từ 4M (1/12/2026) là mạng đầu tiên của nhóm qua cả 8 màn của nó. Ở 5-1 nó được 182/200 = 91% khi gộp seed 7 và 11, cao nhất trong các mạng đã chấm 200 lượt (mạng 8 màn cũ 179/200, lượt 9 màn 137/200), nhưng chỉ hơn mạng 8 màn cũ 3 lượt, trong độ nhiễu (Mục 4). Nó chưa được chấm theo lệnh của đề.

## 2. Các lượt chạy có huấn luyện 5-1

Mọi lượt đều dùng seed 1, 8 môi trường × 512 bước, γ = 0,9, bộ hành động `simple`.

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 5-1 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/multi-level/restart-test` | 8 | 372.736 (nối tiếp mạng 2 màn) | 46.592 | 1,4e-4 | 0% |
| `runs/8-levels/from-scratch-10m` | 8 | 9.998.336 | 1.311.858 | 2e-4 giảm về 0 | 88% |
| `runs/more-levels/probe1-gamma97` (phép thử 1; GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 82.005 thêm | luật KL, trần 4e-4 giảm về 0 | 64% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 1.454k (14,5%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 63% (làm mượt 9 dòng) |
| `runs/more-levels/eight-from-old-4m` (mạng 8 màn nhánh từ 4M; GPU, 16 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002 như lượt 8 màn cũ) | 8 | 5.996.544 (nối tiếp lượt 8 màn cũ ở bước 4.001.792, tới 9.998.336; theo chặng) | 1.169.737 thêm (1.695.449 tính cả 525.712 bước của lượt cũ tới 4M) | đi tiếp lịch 2e-4 giảm về 0 của lượt cũ (1,2e-4 ở 4M); KL mục tiêu 0,03 | 90% (làm mượt 9 dòng) |

- Ở lượt 8 màn, mỗi màn chạy trên một môi trường tới bước 2.002.944, nên 5-1 nhận 1/8 số bước đó. Sau đó phần bước chia theo tỉ lệ hỏng lúc huấn luyện (sàn 6%, trần 30%, ghi trong `allocation.csv`): 5-1 nhận 13% số bước của chặng này (14% ở triệu bước thứ 3, 14% ở triệu bước thứ 7, 12% ở triệu bước thứ 10).
- Bước riêng trên 5-1 = 1/8 của 2.002.944 bước đầu cộng dồn cột `steps_5-1` của `allocation.csv`.
- Lượt thử nối tiếp lấy mạng 2 màn (1-1 và 4-1) ở bước 2.904.064 rồi cho học 8 màn 1-1, 4-1, 2-1, 3-1, 3-2, 5-1, 6-1, 8-1, mỗi màn một môi trường, tốc độ học 1,4e-4. Nó bị dừng tay sau 372.736 bước; chỉ còn `progress.csv` và `summary.txt`, checkpoint đã xóa.
- Phép thử 1 học chung 8 màn cũ và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`), nên 5-1 nhận 5,4% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; thiết kế ở `docs/more-levels.md`, Mục 4.
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 5-1 nhận 14,5% số bước (13,9% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác 5–6%; 5-1 nhận 62k bước riêng.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.
- Mạng 8 màn nhánh từ 4M nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (trọng số và optimizer), bỏ 2-1 và thêm 1-4: tập màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4. Tổng bước trên đường là 4.001.792 của lượt cũ cộng 5.996.544 của nhánh, tức 9.998.336 ≤ 10M. γ, λ, clip, tốc độ học, entropy và các mẹo như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng.
- Bước chia theo luật `target` 0,9, sàn 4%, trần 30% (`configs/group-8-levels-old4m.yaml`); chặng cuối 8.003.584 → 9.998.336 dùng sàn 6% (`configs/group-8-levels-old4m-final.yaml`). Nhánh chạy theo chặng, dừng ở 4.501.504 → 5.500.928 → 6.500.352 → 8.003.584 → 9.998.336 để kiểm theo luật ghi trước; không luật nào báo. 5-1 nhận 19,5% số bước của nhánh (17–21% mỗi chặng), nhiều thứ hai sau 5-2; ở lượt 8 màn cũ, sau 4M nó nhận 13%. Chi tiết ở `docs/more-levels.md`, Mục 11.

## 3. Đường cong học

![Tỉ lệ chạm cờ lúc huấn luyện của màn 5-1 qua các lượt chạy](figures/5-1-training.png)

Hình vẽ bằng `python experiments/level_curves.py 5-1`.

- **Màn 5-1 đi lên chậm và đều.** Số lúc huấn luyện lần đầu khác 0 ở 2,15 triệu bước (0,27 triệu bước riêng), chạm 50% ở 5,66 triệu (0,76 triệu riêng), chạm 80% lần đầu ở 8,08 triệu (1,08 triệu riêng), ở yên trên 80% từ 9,27 triệu (1,23 triệu riêng).
- Cao nhất 93% ở 9,67 triệu bước, cuối lượt 88%; 50 dòng cuối nằm trong khoảng 84–90%. Đường cong vẫn đang lên khi tốc độ học về 0.
- Lượt thử nối tiếp (mạng đã học 1-1 và 4-1) và lượt 8 màn ở cùng 46.592 bước riêng trên 5-1 (bước 372.736 của lượt 8 màn): x trung bình lúc huấn luyện 919 so với 635, cả hai chưa chạm cờ.
- **Lượt 9 màn (tới 9.999.360) học 5-1 chậm hơn lượt 8 màn tính theo bước riêng.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,00; 2,5M 0,00; 3,0M 0,02; 3,5M 0,08; 4,0M 0,05; 4,5M 0,16; 5,0M 0,23; 5,5M 0,28; 6,0M 0,22; 6,5M 0,44; 7,25M 0,50; 8,0M 0,49; 9,0M 0,45; 9.999.360 0,63. Nó chạm 0,8 ở 9,02M bước tổng (1.393k bước riêng), nhưng đó là nhiễu: ngay sau khi nối tiếp chặng 4d, cửa sổ 100 lượt được đếm lại từ đầu nên chỉ có vài lượt. Cuối lượt 0,63; chưa tới 0,8. Lượt 8 màn tới 0,8 lần đầu sau 1,08 triệu bước riêng.
- Hệ số chậm k = 1,39: q (x trung bình lúc học chia x của cờ) của lượt 9 màn ở o bước riêng xấp xỉ q của lượt 8 màn ở o/k, ước trên toàn bộ số liệu tới 6,5M. k > 1 nghĩa là mỗi bước riêng dạy được ít hơn lượt 8 màn. Ở cùng khoảng 903k bước riêng, lượt 8 màn chạm cờ lúc học 0,49, lượt 9 màn 0,44.
- **Mạng 8 màn nhánh từ 4M.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) ở 4,5M / 5,5M / 6,5M / 8,0M / 9.998.336 bước tổng: 0,13 / 0,38 / 0,66 / 0,68 / 0,90; lượt 8 màn cũ ở cùng mốc: 0,29 / 0,36 / 0,54 / 0,72 / 0,89. Tính trên 100 lượt học gần nhất trong `episodes.csv`, nó tới 0,8 lần đầu ở 8,08M bước tổng (khoảng 1.335k bước riêng), rồi còn tụt về 0,62 ở 8,25M. Chạm cờ của mọi lượt học trong 8,0–9,0M là 0,76, trong 9,0–10M là 0,84: vẫn đang lên khi tốc độ học về 0, như ở lượt 8 màn cũ.
- Vùng chết lớn nhất lúc học là x 1792–2047. Tỉ lệ chết ở đó theo chặng 4,0–4,5M / 4,5–5,5M / 5,5–6,5M / 6,5–8,0M / 8,0–10M: 0,30 / 0,31 / 0,20 / 0,13 / 0,10. Ở chặng cuối chỉ còn thêm vùng x 512–767 (0,04) có tỉ lệ chết từ 0,03 trở lên.

Giới hạn: mỗi lượt chỉ một seed, và trong lượt 8 màn phần bước của từng màn đổi theo thời gian cùng lúc với tốc độ học và hệ số entropy. Các nhận xét trên là quan sát, chưa phải kết luận về nguyên nhân.

## 4. Số chấm theo checkpoint

### Một mạng 8 màn (`runs/8-levels/from-scratch-10m`)

| Bước | 1,90M | 2,00M | 3,40M | 3,50M | 6,20M | 6,30M | 8,00M | 9,00M | 9,90M | 9,998M (cuối) |
|---|---|---|---|---|---|---|---|---|---|---|
| Bước riêng trên 5-1 | 237.568 | 250.368 | 440.852 | 456.458 | 829.574 | 840.644 | 1.075.487 | 1.195.864 | 1.301.247 | 1.311.858 |
| Chạm cờ /100 (seed 7) | 0 | 1 | 18 | 19 | 63 | 64 | 74 | 87 | 84 | 91 |
| Chạm cờ /100 (seed 11) | – | – | – | – | – | – | – | – | – | 88 |
| x trung bình (seed 7) | 1476 | 1580 | 2152 | 2241 | 2468 | 2689 | 2877 | 2916 | 2922 | 3051 |
| Chạm cờ /20 (seed 2026) | – | – | – | – | – | – | – | – | 17 | 16 |

- Checkpoint cuối được chấm kiểm tra thêm 100 lượt seed 11: 88/100 (88 chạm cờ, 12 chạm địch). Gộp với seed 7: 179/200 = 89,5%, khoảng tin cậy 95% 84,5–93,0% (công thức Wilson). Tệp ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed11/deaths-5-1/`. Video lượt chạm cờ đầu tiên theo lệnh chấm: `runs/8-levels/from-scratch-10m/eval/step-009998336-20ep-seed2026/videos/5-1.mp4`.
- Từ bước 6,30M tới cuối lượt, số chạm cờ /100 tăng từ 64 lên 91.
- Hai checkpoint cách nhau khoảng 100 nghìn bước có thể chênh 7 điểm (bước 9,90M và 9,998M: 84 và 91), nên không đọc xu hướng từ một checkpoint đơn lẻ.

### Lượt thử nối tiếp (`runs/multi-level/restart-test`)

Chưa chấm trên 5-1, và không chấm lại được vì checkpoint đã xóa. Số lúc huấn luyện ở cuối lượt (sau 46.592 bước riêng): chạm cờ 0%, x trung bình 919.

### Phép thử 1: một mạng 14 màn, γ 0,97 (`runs/more-levels/probe1-gamma97`, 29/11/2026)

Nối tiếp checkpoint cuối của lượt 8 màn rồi học chung 14 màn trong 1.505.280 bước. Chỉ checkpoint cuối được chấm. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 4–6.

| | Điểm xuất phát (lượt 8 màn, bước 9.998.336) | Phép thử 1, bước 11.503.616 (cuối) |
|---|---|---|
| Bước riêng trên 5-1 | 1.311.858 | 1.393.863 (thêm 82.005) |
| Chạm cờ /100 (seed 7) | 91 | 74 |
| Chạm cờ /100 (seed 11) | 88 | 75 |
| Gộp 200 lượt | 179/200 | 149/200 |
| x trung bình (seed 7) | 3051 | 2863 |
| Chạm cờ lúc huấn luyện, cuối lượt | 88% | 64% |

- **5-1 tụt 30 lượt trên 200 (179 → 149, tức 74,5%) và không còn vượt ngưỡng 0,8.** Đây là màn thấp nhất trong sáu màn đã thạo (1-1, 3-1, 3-2, 4-1, 5-1, 6-1). Luật đọc chốt trước đòi trung bình ≥ 0,85 và không màn nào dưới 0,70, nên kết luận chung vẫn đạt: trung bình 1.089/1.200 = 0,91 (trước 0,97), γ 0,97 dùng được cho mạng nhiều màn.
- Chạm cờ lúc học của 5-1 theo từng 150 nghìn bước của phép thử: 0,93 (0–150k), 0,50 (300–450k), 0,53 (450–600k), 0,70 (900–1.050k), 0,68 (1.350–1.500k). Như các màn cũ khác, nó tụt mạnh trong 300–600 nghìn bước đầu, nhưng chỉ hồi về khoảng 0,68 (3-2 hồi về 0,96, 4-1 về 0,82).
- Critic quen γ mới sau khoảng 5 lần cập nhật (explained variance 0,52 → 0,88), nhanh hơn nhiều so với lúc các màn cũ tụt. Nguyên nhân chính vì vậy có lẽ là sáu màn mới cùng chen vào, không phải γ. Phép thử không tách được hai nguyên nhân vì không chạy đối chứng γ 0,9.
- Phép thử 1 quá trần 10M bước của nhóm nên chỉ là phép đo. Lượt tiếp đề xuất (`docs/more-levels.md`, Mục 6, sửa 30/11/2026) tách nhánh từ bước 2.002.944 của lượt 8 màn, trước khi 5-1 bị phép thử này làm tụt, và học 7 màn cũ cùng 1-4. Lượt này không chạy: Dũng chọn lượt 9 màn học từ đầu thay cho nó (`docs/more-levels.md`, Mục 7).
- Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_5-1.json` và `100-seed11_011503616_5-1.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

Một mạng học chung 9 màn từ đầu, học tới bước 9.999.360 theo chặng (Mục 2). Chỉ hai checkpoint được chấm, mỗi checkpoint 100 lượt seed 7 và 100 lượt seed 11: `step_006501888.pt` (lúc lượt tạm dừng chờ quyết) và checkpoint cuối `step_009999360.pt`. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 7 và Mục 8.

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 5-1 | khoảng 903k (13,9% số bước tới đó) | khoảng 1.454k (14,5% của lượt) |
| Chạm cờ /100 (seed 7) | 50 | 71 |
| Chạm cờ /100 (seed 11) | 51 | 66 |
| Gộp 200 lượt | 101/200 = 50,5% | 137/200 = 68,5% |
| x trung bình (200 lượt) | 2618 | 2855 |
| x xa nhất (200 lượt) | 3177 | 3177 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,44 | 0,63 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 137/200 = 68,5%, chưa vượt ngưỡng 0,8.** Hơn 6.501.888 36 lượt, nhưng kém checkpoint cuối của lượt 8 màn (179/200, bước 9.998.336, 1.311.858 bước riêng) dù có nhiều bước riêng hơn.
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** 5-1 chấm cao hơn lúc học ở cả hai checkpoint (0,505 so với 0,44; 0,685 so với 0,63). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- **Chỗ hỏng ở checkpoint cuối** (63 lượt hỏng trên 200, vùng 256 điểm ảnh): x 2560–2815 18 lượt, x 1792–2047 16 lượt, x 2304–2559 9 lượt.
- **Lúc học, hai vùng đầu giảm chậm.** Tỉ lệ chết lúc học $d_z$ (số lượt chết trong vùng chia số lượt tới vùng) ở 6,5–7,25M / 7,25–8,0M / 8,0–9,0M / 9,0–10,0M bước tổng: vùng 1792–2047 0,20 / 0,21 / 0,16 / 0,14; vùng 2560–2815 0,15 / 0,17 / 0,11 / 0,15.
- **Chặng 4d: 5-1 lên dù ít bước.** Nó chỉ nhận khoảng 6% số bước (62k bước riêng), nhưng chạm cờ lúc học đi 0,45 → 0,63.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_5-1.json`, `100-seed11_006501888_5-1.json` (6.501.888), `100-seed7_009999360_5-1.json` và `100-seed11_009999360_5-1.json` (checkpoint cuối).

### Mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`)

Nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, rồi học chung 8 màn tới bước 9.998.336 (Mục 2). Chỉ checkpoint cuối `step_009998336.pt` được chấm, mỗi seed 100 lượt (seed 7 và seed 11). Điểm xuất phát được chấm cùng cách trước khi chạy. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 11.

| | Điểm xuất phát (lượt 8 màn cũ, bước 4.001.792) | Nhánh, bước 9.998.336 (cuối) | Lượt 8 màn cũ, bước 9.998.336 (cuối) |
|---|---|---|---|
| Bước riêng trên 5-1 | 525.712 | 1.695.449 (thêm 1.169.737) | 1.311.858 |
| Chạm cờ /100 (seed 7) | 25 | 90 | 91 |
| Chạm cờ /100 (seed 11) | 29 | 92 | 88 |
| Gộp 200 lượt | 54/200 = 27% | **182/200 = 91%** | 179/200 = 89,5% |
| x trung bình (200 lượt) | 2347 | 3025 | 3045 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,21 | 0,90 | 0,89 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm | 16 |

- **Cả mạng: 8/8 màn ≥ 0,8 khi chấm**, mạng đầu tiên của nhóm qua cả 8 màn của nó: 1-1 0,985; 3-1 0,87; 3-2 0,955; 4-1 0,98; 5-1 0,91; 5-2 0,835; 6-1 0,99; 1-4 0,965. Lượt 8 màn cũ được 6/8 (trượt 5-2 0,75 và 2-1 0,04), lượt 9 màn 6/9.
- **5-1: 182/200 = 91%** (khoảng tin cậy 95% 86,2–94,2%, Wilson), cách ngưỡng khoảng 5 lần sai số chuẩn. Dự đoán ghi trước là P(≥ 0,8) khoảng 0,80. So với mạng 8 màn cũ, nhánh có thêm khoảng 380k bước riêng trên 5-1 mà chỉ hơn 3 lượt trên 200.
- **Điểm chấm so với chạm cờ lúc học:** 0,91 so với 0,90. Trung bình trên 8 màn của nhánh, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,021).
- **Chỗ hỏng khi chấm** (18 lượt trên 200), theo các điểm ở Mục 5 (lượt chết ở điểm / lượt tới điểm, gộp seed 7 và 11):

  | Điểm | Mạng 8 màn cũ | Mạng 9 màn | Nhánh từ 4M |
  |---|---|---|---|
  | x 1920–2015 (ba Goomba rồi rùa xanh) | 1/192 (0,5%) | 11/183 (6%) | 7/190 (4%) |
  | x 2592–2687 (hai ống có cây ăn thịt) | 6/187 (3%) | 13/159 (8%) | 1/183 (0,5%) |
  | x 2800–2911 (rùa có cánh trước bậc thang) | 2/181 (1%) | 6/143 (4%) | 0/182 |
  | x 1696–1807 (trước hố thứ hai) | 0/193 | 3/191 (2%) | 0/193 |
  | Phần còn lại | sống 0,94 | sống 0,84 | sống 0,95 |
  | **Chạm cờ** | 179/200 | 137/200 | 182/200 |

  - Hai điểm ở cuối màn (hai ống có cây ăn thịt, rùa có cánh) gần như sạch: 1 lượt chết. Bảy lượt chết ở x 1920–2015 đều ở x 1945–1948.
  - 10 lượt chết còn lại: x 702–713 (6 lượt; chỗ mạng 8 màn cũ chết vì địch 6 lượt ở bước 6,30M), x 1847–1852 (3 lượt; mạng 8 màn cũ có 1 lượt rơi hố ở x 1845), x 810 (1 lượt).
  - Chưa xem khung hình, chưa chấm đủ 31 giá trị NOOP ở mạng này.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`, seed chấm 2026 và 1–9) chưa chạy: theo quy trình nó chạy sau một kết quả tốt; đang chờ Dũng duyệt.
- Tệp ở `runs/more-levels/eight-from-old-4m/eval/100-seed7_009998336_5-1.json` và `100-seed11_009998336_5-1.json`; điểm xuất phát ở `runs/8-levels/from-scratch-10m/eval/ckpt-4m/`.

## 5. Mario hỏng ở đâu

### Lý do kết thúc lượt theo checkpoint (100 lượt seed 7)

| Bước | Chạm cờ | Chết vì địch | Rơi hố |
|---|---|---|---|
| 2,00M | 1 | 57 | 42 |
| 3,40M | 18 | 49 | 33 |
| 3,50M | 19 | 62 | 19 |
| 6,20M | 63 | 29 | 8 |
| 6,30M | 64 | 31 | 5 |
| 8,00M | 74 | 20 | 6 |
| 9,00M | 87 | 12 | 1 |
| 9,90M | 84 | 16 | 0 |
| 9,998M | 91 | 8 | 1 |

Lý do đọc từ trạng thái trình giả lập bằng `experiments/death_look.py`, cùng các lượt với `evaluate.py`. "Chết vì địch" là chết khi còn trong màn hình (địch, cây ăn thịt, đạn); "hết giờ" là đồng hồ của trò chơi về 0, thường do Mario kẹt trước một vật cản. Checkpoint 1,90M chỉ có tệp của `evaluate.py`, không có lý do.

### Chỗ kết thúc ở checkpoint cuối (bước 9.998.336, 9 lượt hỏng trên 100)

| Khoảng x | Số lượt | Lý do kết thúc | x cuối cụ thể |
|---|---|---|---|
| 600–699 | 1 | 1 chạm địch | 645 |
| 700–799 | 2 | 2 chạm địch | 703 |
| 1800–1899 | 1 | 1 rơi hố | 1845 |
| 2100–2199 | 2 | 2 chạm địch | 2129–2132 |
| 2500–2599 | 1 | 1 chạm địch | 2516 |
| 2600–2699 | 2 | 2 chạm địch | 2613–2673 |

Bảng đủ ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed7/deaths-5-1/look.txt`.

- Ở bước 6,30M các lượt hỏng rải khắp màn; hai chỗ đông nhất là x 702–704 (6 lượt chạm địch) và x 2805–2881 (7 lượt chạm địch).
- Checkpoint cuối còn 9 lượt hỏng (8 chạm địch, 1 rơi hố), không chỗ nào quá 2 lượt. Ở x 2805–2881 không còn lượt nào; ở x = 703 còn 2.
- Chưa xem khung hình các lượt hỏng của mạng 8 màn ở 5-1.

### Mạng 9 màn, checkpoint cuối 9.999.360 (phân tích 30/11/2026)

Chi tiết và cách làm ở `docs/more-levels.md`, Mục 9. Ảnh khung hình chết ở `runs/more-levels/nine-from-scratch/eval/deaths-5-1-seed{7,11}/`; bản đồ có tỉ lệ chết ở `figures/5-1-map.png`.

| Điểm | Thứ giết Mario | Mạng 8 màn (chết / tới, 200 lượt) | Mạng 9 màn |
|---|---|---|---|
| x 1920–2015 | Sau một hố: ba Goomba rồi một rùa xanh; Mario giẫm Goomba rồi bật vào rùa | 1/192 (0,5%) | 11/183 (6%) |
| x 2592–2687 | Hai ống có cây ăn thịt; Mario đáp lên ống đúng lúc cây trồi lên | 6/187 (3%) | 13/159 (8%) |
| x 2800–2911 | Rùa có cánh trước bậc thang | 2/181 (1%) | 6/143 (4%) |
| Phần còn lại | Rải rác khắp màn | sống 0,94 | sống 0,84 |

- **Không có điểm nghẽn.** Mạng 9 màn kém mạng 8 màn ở mọi điểm, và lúc học mọi tỉ lệ chết còn đang giảm khi lượt hết.
- **Chết hoàn toàn do lấy mẫu.** Chấm đủ 31 giá trị NOOP (`noop-sweep-5-1/`): lấy mẫu 223/310 = 71,9%, nhưng luôn chọn hành động mạnh nhất thì chạm cờ ở cả 31/31. Không giá trị NOOP nào hỏng hẳn (thấp nhất 3/10). Phép cứu (`policy_profile.py`): lấy mẫu lại từ 40 bước trước lúc chết cứu được 78–91% số lượt chết.
- Mạng 9 màn kém chắc hơn mạng 8 màn: entropy trên cả màn 0,28 so với 0,18, phần bước lấy mẫu lệch hành động mạnh nhất 11% so với 7%.

## 6. Mạng không học 5-1 thì chơi 5-1 thế nào

| Mạng | Chạm cờ ở 5-1 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 403 | 940 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | 0/20 | 493 | 807 |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 229 | 705 |
| Một mạng 2 màn 1-1 và 4-1, bước 1.503.232 | 0/20 | 352 | 1762 |
| Một mạng 2 màn 1-1 và 4-1, bước 1.900.544 | 0/20 | 378 | 812 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 443 | 716 |

Không mạng nào chạm cờ ở 5-1 khi chưa học màn này; x xa nhất là 1762 (một lượt của mạng 2 màn ở bước 1.503.232).

## 7. Điều chưa biết

- Đường cong lúc huấn luyện vẫn đi lên khi tốc độ học về 0. Ở 2-3, dấu hiệu này đi cùng việc thiếu bước (điều 9, Mục 14 của `docs/nhat-ky-trong-tu.md`); ở 5-1 chưa thử chạy thêm. Mạng 8 màn nhánh từ 4M cũng vậy (chạm cờ mọi lượt học 0,76 ở 8,0–9,0M, 0,84 ở 9,0–10M).
- Vì sao mạng 8 màn nhánh từ 4M, với thêm khoảng 380k bước riêng trên 5-1 so với mạng 8 màn cũ (1.695k so với 1.312k, phần lớn ở 4,5–8M khi tốc độ học còn cao), chỉ chấm hơn 3 lượt trên 200 (182 so với 179). Hai mạng khác nhau ở cả tập màn (1-4 thay 2-1), cách chia bước và 16 × 256 trên GPU, nên chưa tách được nguyên nhân.
- Mạng 8 màn nhánh từ 4M chưa được chấm theo lệnh của đề; phép thử 20 lượt với 10 seed chấm đang chờ Dũng duyệt.
- Một mạng chỉ học 5-1 cần bao nhiêu bước để vượt ngưỡng: chưa có lượt một màn nào cho 5-1, nên chưa so được học chung với học riêng như ở 1-1 và 4-1.
- Mọi kết quả mới có một seed huấn luyện.
- Vì sao lượt 9 màn học 5-1 chậm hơn lượt 8 màn tính theo q (k = 1,39), dù chạm cờ lúc học ở cùng bước riêng chỉ kém một chút (0,44 so với 0,49). Hai lượt khác nhau nhiều thứ cùng lúc (tập màn, 18 × 256 so với 8 × 512, luật chia bước từ bước 0, đổi màn sau mỗi lượt chơi), nên chưa tách được nguyên nhân. Chạy tiếp tới 9.999.360 thì 5-1 vẫn chưa tới 0,8: 0,63 lúc học (mốc 0,8 ở 9,02M là nhiễu ngay sau khi nối tiếp), 137/200 khi chấm.
- Vì sao ở chặng 4d 5-1 lên 0,45 → 0,63 với chỉ 62k bước riêng, trong khi ở chặng 4c, với 20% số bước, nó chỉ lên ít: trung bình mọi lượt 0,41 → 0,49, còn số làm mượt cuối chặng 0,49 → 0,45 (`docs/more-levels.md`, Mục 8.6). Phỏng đoán: tốc độ học và entropy giảm làm chính sách bớt ngẫu nhiên (Mục 8.7.2 của `docs/more-levels.md`); chưa kiểm.

Các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 8. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 24/11/2026 | Tạo báo cáo từ lượt 8 màn (đã kết thúc) và lượt thử nối tiếp. |
| 24/11/2026 | Thêm lần chấm kiểm tra 100 lượt seed 11 ở checkpoint cuối của lượt 8 màn (88/100, gộp hai seed 179/200) và đường dẫn video quay bằng lệnh chấm. |
| 29/11/2026 | Thêm phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; 5-1 tụt từ 179/200 xuống 149/200, dưới ngưỡng): đầu báo cáo, Mục 2, Mục 4. |
| 30/11/2026 | Sửa câu về lượt tiếp ở Mục 4 theo trần 10M bước của nhóm. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 5-1 được 101/200 = 50,5% (seed 7: 50, seed 11: 51), chạm cờ lúc học 0,44, k = 1,39. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 5-1 được 137/200 = 68,5% (seed 7: 71, seed 11: 66), chạm cờ lúc học 0,63; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Thêm chỗ hỏng khi chấm và tỉ lệ chết lúc học của hai vùng chính. Sửa câu "chờ Dũng duyệt" về lượt tách nhánh. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Phân tích kĩ mạng 9 màn ở checkpoint cuối (`docs/more-levels.md`, Mục 9): khung hình chết, bản đồ `figures/5-1-map.png`, tỉ lệ chết lúc học ở từng điểm, phép cứu, chấm đủ 31 giá trị NOOP (71,9%; chọn hành động mạnh nhất 31/31). Mục 5. |
| 1/12/2026 | Thêm mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`: nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới 9.998.336; chỉ chấm checkpoint cuối): 5-1 được 182/200 = 91% (seed 7: 90, seed 11: 92), cao nhất hiện có; chạm cờ lúc học 0,90, 1.695.449 bước riêng; cả mạng 8/8 màn ≥ 0,8. Thêm bảng chỗ hỏng khi chấm theo các điểm ở Mục 5 cho ba mạng, và tỉ lệ chết lúc học ở vùng x 1792–2047 theo chặng. Phép thử 20 lượt với 10 seed chấm chờ Dũng duyệt. Đầu báo cáo, Mục 1, 2, 3, 4 và 7. |
