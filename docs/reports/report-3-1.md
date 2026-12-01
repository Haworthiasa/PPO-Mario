# Báo cáo màn 3-1

Cập nhật lần cuối: 1/12/2026: thêm mạng 8 màn nhánh từ 4M (nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới bước 9.998.336, `runs/more-levels/eight-from-old-4m`; chỉ chấm checkpoint cuối; mạng được **8/8 màn ≥ 0,8**, 3-1 được 174/200, thấp hơn mạng 8 màn cũ), Mục 1, 2, 3, 4 và 7. Lần trước: 30/11/2026: thêm lượt 9 màn (một mạng học chung 9 màn từ đầu, `runs/more-levels/nine-from-scratch`, học tới bước 9.999.360; chấm checkpoint 6.501.888 và checkpoint cuối; mạng cuối được 6/9 màn ≥ 0,8, có 3-1), Mục 2, 3, 4 và 7. Trước đó: 29/11/2026: thêm phép thử 1 (một mạng 14 màn nối tiếp lượt 8 màn, `runs/more-levels/probe1-gamma97`; chỉ checkpoint cuối được chấm), Mục 2 và 4. Trước đó: 24/11/2026, 10:30. Lượt 8 màn đã kết thúc ở bước 9.998.336; 10 checkpoint của nó đã được chấm 100 lượt seed 7 trên 3-1, 2 checkpoint đã được chấm theo lệnh của đề. Checkpoint cuối đã được chấm thêm 100 lượt seed 11.

Quy ước: **bước** là bước tác tử. **Số chấm** là kết quả của `evaluate.py` (100 lượt seed 7 để ra quyết định, 20 lượt seed 2026 là đúng lệnh chấm của đề). **Số lúc huấn luyện** là tỉ lệ chạm cờ của 100 lượt huấn luyện gần nhất trong `progress.csv`; hai loại số có thể lệch nhau hơn 10 điểm. Cờ của 3-1 ở x = 3193; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 20 lượt, seed 2026 |
|---|---|---|---|
| Một mạng 8 màn | `runs/8-levels/from-scratch-10m`, bước 9.900.032 | 97/100 | 20/20 |
| Một mạng 8 màn (checkpoint cuối) | `runs/8-levels/from-scratch-10m`, bước 9.998.336 | 97/100 | 20/20 |
| Một mạng 8 màn nhánh từ 4M (checkpoint cuối; 8/8 màn ≥ 0,8) | `runs/more-levels/eight-from-old-4m`, bước 9.998.336 | 87/100 (seed 11: 87/100) | chưa chấm |

Ở checkpoint cuối (bước 9.998.336), mạng 8 màn đạt 97/100 theo 100 lượt seed 7 và 20/20 theo lệnh chấm. Màn 3-1 vượt ngưỡng 0,8 ở mạng này. Màn 3-1 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

Mạng 8 màn nhánh từ 4M (1/12/2026) là mạng đầu tiên của nhóm qua cả 8 màn của nó, nhưng ở 3-1 nó chỉ được 174/200 = 87%, thấp hơn mạng 8 màn cũ (197/200) dù có nhiều bước riêng hơn (Mục 4). Kết quả tốt nhất ở 3-1 vẫn là mạng 8 màn cũ.

## 2. Các lượt chạy có huấn luyện 3-1

Mọi lượt đều dùng seed 1, 8 môi trường × 512 bước, γ = 0,9, bộ hành động `simple`.

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 3-1 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/multi-level/restart-test` | 8 | 372.736 (nối tiếp mạng 2 màn) | 46.592 | 1,4e-4 | 0% |
| `runs/8-levels/from-scratch-10m` | 8 | 9.998.336 | 1.244.155 | 2e-4 giảm về 0 | 93% |
| `runs/more-levels/probe1-gamma97` (phép thử 1; GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 65.261 thêm | luật KL, trần 4e-4 giảm về 0 | 84% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 1.466k (14,7%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 94% (làm mượt 9 dòng) |
| `runs/more-levels/eight-from-old-4m` (mạng 8 màn nhánh từ 4M; GPU, 16 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002 như lượt 8 màn cũ) | 8 | 5.996.544 (nối tiếp lượt 8 màn cũ ở bước 4.001.792, tới 9.998.336; theo chặng) | 997.942 thêm (1.547.362 tính cả 549.420 bước của lượt cũ tới 4M) | đi tiếp lịch 2e-4 giảm về 0 của lượt cũ (1,2e-4 ở 4M); KL mục tiêu 0,03 | 89% (làm mượt 9 dòng) |

- Ở lượt 8 màn, mỗi màn chạy trên một môi trường tới bước 2.002.944, nên 3-1 nhận 1/8 số bước đó. Sau đó phần bước chia theo tỉ lệ hỏng lúc huấn luyện (sàn 6%, trần 30%, ghi trong `allocation.csv`): 3-1 nhận 12% số bước của chặng này (14% ở triệu bước thứ 3, 11% ở triệu bước thứ 7, 10% ở triệu bước thứ 10).
- Bước riêng trên 3-1 = 1/8 của 2.002.944 bước đầu cộng dồn cột `steps_3-1` của `allocation.csv`.
- Lượt thử nối tiếp lấy mạng 2 màn (1-1 và 4-1) ở bước 2.904.064 rồi cho học 8 màn 1-1, 4-1, 2-1, 3-1, 3-2, 5-1, 6-1, 8-1, mỗi màn một môi trường, tốc độ học 1,4e-4. Nó bị dừng tay sau 372.736 bước; chỉ còn `progress.csv` và `summary.txt`, checkpoint đã xóa.
- Phép thử 1 học chung 8 màn cũ và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`), nên 3-1 chỉ nhận 4,3% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; thiết kế ở `docs/more-levels.md`, Mục 4.
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 3-1 nhận 14,7% số bước (14,3% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%. 3-1 nhận 12–18% số bước của mỗi chặng.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác 5–6%.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.
- Mạng 8 màn nhánh từ 4M nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (trọng số và optimizer), bỏ 2-1 và thêm 1-4: tập màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4. Tổng bước trên đường là 4.001.792 của lượt cũ cộng 5.996.544 của nhánh, tức 9.998.336 ≤ 10M. γ, λ, clip, tốc độ học, entropy và các mẹo như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng.
- Bước chia theo luật `target` 0,9, sàn 4%, trần 30% (`configs/group-8-levels-old4m.yaml`); chặng cuối 8.003.584 → 9.998.336 dùng sàn 6% (`configs/group-8-levels-old4m-final.yaml`). Nhánh chạy theo chặng, dừng ở 4.501.504 → 5.500.928 → 6.500.352 → 8.003.584 → 9.998.336 để kiểm theo luật ghi trước; không luật nào báo. 3-1 nhận 16,6% số bước của nhánh (14–19% mỗi chặng), nhiều thứ ba sau 5-2 và 5-1. Chi tiết ở `docs/more-levels.md`, Mục 11.

## 3. Đường cong học

![Tỉ lệ chạm cờ lúc huấn luyện của màn 3-1 qua các lượt chạy](figures/3-1-training.png)

Hình vẽ bằng `python experiments/level_curves.py 3-1`.

- **Màn 3-1 bắt đầu muộn rồi đi lên đều.** Số lúc huấn luyện lần đầu khác 0 ở 2,29 triệu bước (0,29 triệu bước riêng), chạm 50% ở 5,30 triệu (0,74 triệu riêng), chạm 80% lần đầu ở 6,16 triệu (0,84 triệu riêng).
- **Chỉ ở yên trên 80% từ 8,86 triệu bước** (1,13 triệu bước riêng). Giữa 6 và 8 triệu bước nó dao động trong khoảng 61–80%. Cuối lượt 93%; 50 dòng cuối nằm trong khoảng 92–94%.
- Lượt thử nối tiếp (mạng đã học 1-1 và 4-1) và lượt 8 màn ở cùng 46.592 bước riêng trên 3-1 (bước 372.736 của lượt 8 màn): x trung bình lúc huấn luyện 681 so với 685, cả hai chưa chạm cờ.
- **Lượt 9 màn (tới 9.999.360) học 3-1 chậm hơn lượt 8 màn tính theo bước riêng.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,00; 2,5M 0,00; 3,0M 0,02; 3,5M 0,03; 4,0M 0,03; 4,5M 0,05; 5,0M 0,16; 5,5M 0,10; 6,0M 0,09; 6,5M 0,42; 7,25M 0,65; 8,0M 0,51; 9,0M 0,84; 9.999.360 0,94. Nó ở dưới 0,16 tới 6,0M, rồi tới 0,8 lúc học lần đầu ở 1.307k bước riêng (8,87M bước tổng); lượt 8 màn tới đó sau 0,84 triệu bước riêng.
- Chạm cờ trung bình mọi lượt học theo từng đoạn 6,5–7,25M / 7,25–8,0M / 8,0–9,0M / 9,0–10,0M bước tổng: 0,36 / 0,46 / 0,66 / 0,88. Ở đoạn cuối không vùng 256 điểm ảnh nào có tỉ lệ chết lúc học (số lượt chết trong vùng chia số lượt tới vùng) từ 0,10 trở lên.
- Hệ số chậm k = 1,20: q (x trung bình lúc học chia x của cờ) của lượt 9 màn ở o bước riêng xấp xỉ q của lượt 8 màn ở o/k, ước trên toàn bộ số liệu tới 6,5M. k > 1 nghĩa là mỗi bước riêng dạy được ít hơn lượt 8 màn. Ở cùng khoảng 930k bước riêng, lượt 8 màn chạm cờ lúc học 0,74, lượt 9 màn 0,42.
- **Mạng 8 màn nhánh từ 4M.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) ở 4,5M / 5,5M / 6,5M / 8,0M / 9.998.336 bước tổng: 0,22 / 0,60 / 0,60 / 0,82 / 0,89; lượt 8 màn cũ ở cùng mốc: 0,12 / 0,71 / 0,62 / 0,78 / 0,93. Tính trên 100 lượt học gần nhất trong `episodes.csv`, nó tới 0,8 lần đầu ở 7,13M bước tổng (khoảng 1.064k bước riêng), rồi còn tụt về 0,56 (7,47M) và 0,61 (8,76M). Chạm cờ của mọi lượt học trong 8,0–9,0M là 0,76, trong 9,0–10M là 0,87.
- Tỉ lệ chết lúc học ở x 2944–3071 (số lượt chết ở đó chia số lượt tới x 2944) theo chặng 4,0–4,5M / 4,5–5,5M / 5,5–6,5M / 6,5–8,0M / 8,0–9,0M / 9,0–10M: 0,63 / 0,37 / 0,16 / 0,10 / 0,03 / 0,10. Chỗ này giảm đều tới 9M, rồi tăng lại ở 1M bước cuối.

Giới hạn: mỗi lượt chỉ một seed, và trong lượt 8 màn phần bước của từng màn đổi theo thời gian cùng lúc với tốc độ học và hệ số entropy. Các nhận xét trên là quan sát, chưa phải kết luận về nguyên nhân.

## 4. Số chấm theo checkpoint

### Một mạng 8 màn (`runs/8-levels/from-scratch-10m`)

| Bước | 1,90M | 2,00M | 3,40M | 3,50M | 6,20M | 6,30M | 8,00M | 9,00M | 9,90M | 9,998M (cuối) |
|---|---|---|---|---|---|---|---|---|---|---|
| Bước riêng trên 3-1 | 237.568 | 250.368 | 459.919 | 474.770 | 840.890 | 853.806 | 1.045.130 | 1.146.843 | 1.237.343 | 1.244.155 |
| Chạm cờ /100 (seed 7) | 0 | 0 | 1 | 11 | 52 | 66 | 84 | 84 | 97 | 97 |
| Chạm cờ /100 (seed 11) | – | – | – | – | – | – | – | – | – | 100 |
| x trung bình (seed 7) | 1145 | 1383 | 1826 | 1936 | 2711 | 2768 | 2981 | 3055 | 3173 | 3174 |
| Chạm cờ /20 (seed 2026) | – | – | – | – | – | – | – | – | 20 | 20 |

- Checkpoint cuối được chấm kiểm tra thêm 100 lượt seed 11: 100/100 (100 chạm cờ). Gộp với seed 7: 197/200 = 98,5%, khoảng tin cậy 95% 95,7–99,5% (công thức Wilson). Tệp ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed11/deaths-3-1/`. Video lượt chạm cờ đầu tiên theo lệnh chấm: `runs/8-levels/from-scratch-10m/eval/step-009998336-20ep-seed2026/videos/3-1.mp4`.
- Từ bước 6,30M tới cuối lượt, số chạm cờ /100 tăng từ 66 lên 97.
- Hai checkpoint cách nhau khoảng 100 nghìn bước có thể chênh 14 điểm (bước 6,20M và 6,30M: 52 và 66), nên không đọc xu hướng từ một checkpoint đơn lẻ.

### Lượt thử nối tiếp (`runs/multi-level/restart-test`)

Chưa chấm trên 3-1, và không chấm lại được vì checkpoint đã xóa. Số lúc huấn luyện ở cuối lượt (sau 46.592 bước riêng): chạm cờ 0%, x trung bình 681.

### Phép thử 1: một mạng 14 màn, γ 0,97 (`runs/more-levels/probe1-gamma97`, 29/11/2026)

Nối tiếp checkpoint cuối của lượt 8 màn rồi học chung 14 màn trong 1.505.280 bước. Chỉ checkpoint cuối được chấm. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 4–6.

| | Điểm xuất phát (lượt 8 màn, bước 9.998.336) | Phép thử 1, bước 11.503.616 (cuối) |
|---|---|---|
| Bước riêng trên 3-1 | 1.244.155 | 1.309.416 (thêm 65.261) |
| Chạm cờ /100 (seed 7) | 97 | 94 |
| Chạm cờ /100 (seed 11) | 100 | 95 |
| Gộp 200 lượt | 197/200 | 189/200 |
| x trung bình (seed 7) | 3174 | 3102 |
| Chạm cờ lúc huấn luyện, cuối lượt | 93% | 84% |

- **3-1 mất 8 lượt trên 200 nhưng vẫn trên ngưỡng (94,5%).** Dự đoán ghi trước cho sáu màn đã thạo (1-1, 3-1, 3-2, 4-1, 5-1, 6-1) là trung bình ≥ 0,85 và không màn nào dưới 0,70. Thật: 1.089/1.200 = 0,91 (trước 0,97), thấp nhất 5-1 0,745. Theo luật đọc đã chốt, γ 0,97 dùng được cho mạng nhiều màn.
- Critic quen γ mới sau khoảng 5 lần cập nhật (explained variance 0,52 → 0,88), còn các màn cũ tụt dần trong 300–600 nghìn bước đầu của phép thử rồi lên lại. Nguyên nhân chính vì vậy có lẽ là sáu màn mới cùng chen vào, không phải γ. Phép thử không tách được hai nguyên nhân vì không chạy đối chứng γ 0,9.
- Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_3-1.json` và `100-seed11_011503616_3-1.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

Một mạng học chung 9 màn từ đầu, học tới bước 9.999.360 theo chặng (Mục 2). Chỉ hai checkpoint được chấm, mỗi checkpoint 100 lượt seed 7 và 100 lượt seed 11: `step_006501888.pt` (lúc lượt tạm dừng chờ quyết) và checkpoint cuối `step_009999360.pt`. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 7 và Mục 8.

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 3-1 | khoảng 930k (14,3% số bước tới đó) | khoảng 1.466k (14,7% của lượt) |
| Chạm cờ /100 (seed 7) | 35 | 92 |
| Chạm cờ /100 (seed 11) | 39 | 91 |
| Gộp 200 lượt | 74/200 = 37% | 183/200 = 91,5% |
| x trung bình (200 lượt) | 2530 | 3080 |
| x xa nhất (200 lượt) | 3193 | 3193 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,42 | 0,94 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 183/200 = 91,5%, vượt ngưỡng 0,8.** Hơn 6.501.888 109 lượt. Thấp hơn checkpoint cuối của lượt 8 màn (197/200, bước 9.998.336, 1.244.155 bước riêng) dù có nhiều bước riêng hơn.
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** 3-1 chấm thấp hơn lúc học ở cả hai checkpoint (0,37 so với 0,42; 0,915 so với 0,94). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_3-1.json`, `100-seed11_006501888_3-1.json` (6.501.888), `100-seed7_009999360_3-1.json` và `100-seed11_009999360_3-1.json` (checkpoint cuối).

### Mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`)

Nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, rồi học chung 8 màn tới bước 9.998.336 (Mục 2). Chỉ checkpoint cuối `step_009998336.pt` được chấm, mỗi seed 100 lượt (seed 7 và seed 11). Điểm xuất phát được chấm cùng cách trước khi chạy. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 11.

| | Điểm xuất phát (lượt 8 màn cũ, bước 4.001.792) | Nhánh, bước 9.998.336 (cuối) | Lượt 8 màn cũ, bước 9.998.336 (cuối) |
|---|---|---|---|
| Bước riêng trên 3-1 | 549.420 | 1.547.362 (thêm 997.942) | 1.244.155 |
| Chạm cờ /100 (seed 7) | 17 | 87 | 97 |
| Chạm cờ /100 (seed 11) | 14 | 87 | 100 |
| Gộp 200 lượt | 31/200 = 15,5% | **174/200 = 87%** | 197/200 = 98,5% |
| x trung bình (200 lượt) | 2527 | 3118 | 3183 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,13 | 0,89 | 0,93 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm | 20 |

- **Cả mạng: 8/8 màn ≥ 0,8 khi chấm**, mạng đầu tiên của nhóm qua cả 8 màn của nó: 1-1 0,985; 3-1 0,87; 3-2 0,955; 4-1 0,98; 5-1 0,91; 5-2 0,835; 6-1 0,99; 1-4 0,965. Lượt 8 màn cũ được 6/8 (trượt 5-2 0,75 và 2-1 0,04), lượt 9 màn 6/9.
- **3-1: 174/200 = 87%, qua ngưỡng nhưng thấp hơn mạng 8 màn cũ 11,5 điểm** (197/200), dù có thêm khoảng 300k bước riêng (1.547.362 so với 1.244.155). Khoảng tin cậy 95% 81,6–91,0% (Wilson); cách ngưỡng khoảng 2,9 lần sai số chuẩn. Dự đoán ghi trước cho 3-1 là P(≥ 0,8) khoảng 0,92.
- **Điểm chấm so với chạm cờ lúc học:** 0,87 so với 0,89. Trung bình trên 8 màn của nhánh, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,021).
- **Chỗ hỏng khi chấm** (26 lượt trên 200):

  | Khoảng x | Số lượt | x cuối cụ thể |
  |---|---|---|
  | 2944–3071 | **19** (chết / tới: 19/193 = 10%) | 2946, rồi 18 lượt ở 2973–3003 |
  | 2304–2815 | 2 | 2338, 2685 |
  | 1152–1919 | 4 | 1202, 1401, 1403, 1796 |
  | 512–639 | 1 | 523 |

  - 19/26 lượt hỏng dồn ở x 2944–3071, 18 lượt trong đó ở x 2973–3003. Ở đây mạng 8 màn cũ chỉ hỏng 1/198 lượt tới được (x 2994, chạm địch; Mục 5). Bỏ chỗ này thì tỉ lệ sống qua phần còn lại của màn là khoảng 0,965.
  - 19 lượt đó rải trên 11 giá trị NOOP, không dồn vào vài thời điểm bắt đầu.
  - Lúc học, tỉ lệ chết ở x 2944–3071 là 0,03 ở 8,0–9,0M rồi 0,10 ở 9,0–10M (Mục 3), khớp với lúc chấm. Chưa xem khung hình nên chưa biết thứ giết Mario ở đây.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`, seed chấm 2026 và 1–9) chưa chạy: theo quy trình nó chạy sau một kết quả tốt; đang chờ Dũng duyệt.
- Tệp ở `runs/more-levels/eight-from-old-4m/eval/100-seed7_009998336_3-1.json` và `100-seed11_009998336_3-1.json`; điểm xuất phát ở `runs/8-levels/from-scratch-10m/eval/ckpt-4m/`.

## 5. Mario hỏng ở đâu

### Lý do kết thúc lượt theo checkpoint (100 lượt seed 7)

| Bước | Chạm cờ | Chết vì địch | Rơi hố |
|---|---|---|---|
| 2,00M | 0 | 74 | 26 |
| 3,40M | 1 | 89 | 10 |
| 3,50M | 11 | 81 | 8 |
| 6,20M | 52 | 40 | 8 |
| 6,30M | 66 | 27 | 7 |
| 8,00M | 84 | 16 | 0 |
| 9,00M | 84 | 16 | 0 |
| 9,90M | 97 | 2 | 1 |
| 9,998M | 97 | 3 | 0 |

Lý do đọc từ trạng thái trình giả lập bằng `experiments/death_look.py`, cùng các lượt với `evaluate.py`. "Chết vì địch" là chết khi còn trong màn hình (địch, cây ăn thịt, đạn); "hết giờ" là đồng hồ của trò chơi về 0, thường do Mario kẹt trước một vật cản. Checkpoint 1,90M chỉ có tệp của `evaluate.py`, không có lý do.

### Chỗ kết thúc ở checkpoint cuối (bước 9.998.336, 3 lượt hỏng trên 100)

| Khoảng x | Số lượt | Lý do kết thúc | x cuối cụ thể |
|---|---|---|---|
| 2300–2399 | 2 | 2 chạm địch | 2338–2339 |
| 2900–2999 | 1 | 1 chạm địch | 2994 |

Bảng đủ ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed7/deaths-3-1/look.txt`.

- Ở checkpoint cuối còn 3 lượt hỏng, đều chạm địch: 2 lượt ở x = 2338–2339 và 1 lượt ở x = 2994. Hai chỗ này cũng có lượt hỏng ở bước 6,30M (7 lượt ở x 2338–2339, 3 lượt ở x 2960–2994).
- Ở bước 6,30M còn ba chỗ đông khác: x = 781 (6 lượt rơi hố), x 1070–1081 (3 lượt chạm địch), x 2641–2675 (7 lượt chạm địch). Ở checkpoint cuối không còn lượt nào hỏng ở ba chỗ đó.
- Chưa xem khung hình các lượt hỏng của mạng 8 màn ở 3-1.

## 6. Mạng không học 3-1 thì chơi 3-1 thế nào

| Mạng | Chạm cờ ở 3-1 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 536 | 962 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | chưa chấm | – | – |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 460 | 594 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 491 | 608 |

Không mạng nào chạm cờ ở 3-1 khi chưa học màn này; x xa nhất là 962.

## 7. Điều chưa biết

- Vì sao 3-1 phải tới 2,29 triệu bước (0,29 triệu bước riêng) mới chạm cờ lần đầu, muộn hơn 3-2 và 6-1.
- Một mạng chỉ học 3-1 cần bao nhiêu bước để vượt ngưỡng: chưa có lượt một màn nào cho 3-1, nên chưa so được học chung với học riêng như ở 1-1 và 4-1.
- Mọi kết quả mới có một seed huấn luyện.
- Vì sao lượt 9 màn học 3-1 chậm hơn lượt 8 màn tính theo bước riêng (k = 1,20). Hai lượt khác nhau nhiều thứ cùng lúc (tập màn, 18 × 256 so với 8 × 512, luật chia bước từ bước 0, đổi màn sau mỗi lượt chơi), nên chưa tách được nguyên nhân. Chạy tiếp tới 9.999.360 thì 3-1 tới 0,8: lúc học ở 8,87M bước tổng (1.307k bước riêng), kết thúc ở 0,94; chấm checkpoint cuối 183/200 = 91,5%.
- Vì sao mạng 8 màn nhánh từ 4M chấm 3-1 thấp hơn mạng 8 màn cũ (87% so với 98,5%) dù có nhiều bước riêng hơn (1.547k so với 1.244k). Hai mạng chung 4M bước đầu; sau đó khác ở tập màn (1-4 thay 2-1), cách chia bước và 16 × 256 trên GPU. 19/26 lượt hỏng dồn ở x 2946–3003, và lúc học tỉ lệ chết ở đó tăng lại trong 1M bước cuối (0,03 → 0,10). Chưa xem khung hình ở chỗ này.
- Mạng 8 màn nhánh từ 4M chưa được chấm theo lệnh của đề; phép thử 20 lượt với 10 seed chấm đang chờ Dũng duyệt.

Các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 8. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 24/11/2026 | Tạo báo cáo từ lượt 8 màn (đã kết thúc) và lượt thử nối tiếp. |
| 24/11/2026 | Thêm lần chấm kiểm tra 100 lượt seed 11 ở checkpoint cuối của lượt 8 màn (100/100, gộp hai seed 197/200) và đường dẫn video quay bằng lệnh chấm. |
| 29/11/2026 | Thêm phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; 3-1 được 189/200 so với 197/200 ở điểm xuất phát): đầu báo cáo, Mục 2, Mục 4. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 3-1 được 74/200 = 37% (seed 7: 35, seed 11: 39), chạm cờ lúc học 0,42, k = 1,20. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 3-1 được 183/200 = 91,5% (seed 7: 92, seed 11: 91), vượt ngưỡng; chạm cờ lúc học 0,94, tới 0,8 lúc học ở 1.307k bước riêng; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 1/12/2026 | Thêm mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`: nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới 9.998.336; chỉ chấm checkpoint cuối): 3-1 được 174/200 = 87% (seed 7: 87, seed 11: 87), qua ngưỡng nhưng thấp hơn mạng 8 màn cũ (197/200) dù có 1.547.362 bước riêng; chạm cờ lúc học 0,89; cả mạng 8/8 màn ≥ 0,8. Chỗ hỏng khi chấm: 19/26 lượt ở x 2946–3003. Phép thử 20 lượt với 10 seed chấm chờ Dũng duyệt. Mục 1: thêm dòng của mạng này; kết quả tốt nhất ở 3-1 vẫn là mạng 8 màn cũ. Đầu báo cáo, Mục 1, 2, 3, 4 và 7. |
