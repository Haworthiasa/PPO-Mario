# Báo cáo màn 4-1

Cập nhật lần cuối: 1/12/2026: thêm mạng 8 màn nhánh từ 4M (nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới bước 9.998.336, `runs/more-levels/eight-from-old-4m`; chỉ chấm checkpoint cuối; mạng được **8/8 màn ≥ 0,8**, 4-1 được 196/200), Mục 1, 2, 3, 4 và 7. Lần trước: 30/11/2026: thêm lượt 9 màn (một mạng học chung 9 màn từ đầu, `runs/more-levels/nine-from-scratch`, học tới bước 9.999.360; chấm checkpoint 6.501.888 và checkpoint cuối; mạng cuối được 6/9 màn ≥ 0,8, có 4-1), Mục 2, 3, 4 và 7. Trước đó: 29/11/2026: thêm phép thử 1 (một mạng 14 màn nối tiếp lượt 8 màn, `runs/more-levels/probe1-gamma97`; chỉ checkpoint cuối được chấm), Mục 2 và 4. Trước đó: 29/11/2026, 03:00: **đổi bản nộp** sang lượt "ít bước" (`runs/4-1/tuning/fast-819k`). Trước đó: 28/11/2026, 12:35. Thêm lượt 4-1 "ít bước" (`runs/4-1/tuning/fast-819k`, 819.200 bước, GPU, Y 0,98). Trước đó: 28/11/2026, 07:05 (lượt `runs/4-1/tuning/best-seed1`, 614.400 bước); 24/11/2026, 10:30. Lượt 8 màn đã kết thúc ở bước 9.998.336; 10 checkpoint của nó đã được chấm 100 lượt seed 7 trên 4-1, 2 checkpoint đã được chấm theo lệnh của đề. Checkpoint cuối đã được chấm thêm 100 lượt seed 11.

Quy ước: **bước** là bước tác tử. **Số chấm** là kết quả của `evaluate.py` (100 lượt seed 7 để ra quyết định, 20 lượt seed 2026 là đúng lệnh chấm của đề). **Số lúc huấn luyện** là tỉ lệ chạm cờ của 100 lượt huấn luyện gần nhất trong `progress.csv`; hai loại số có thể lệch nhau hơn 10 điểm. Cờ của 4-1 ở x = 3593; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 20 lượt, seed 2026 |
|---|---|---|---|
| Chỉ học 4-1 (bản nộp cũ, tới 28/11/2026) | `runs/4-1/from-scratch`, bước 1.200.128 | 96/100 | 20/20 |
| Chuyển giao từ mạng 1-1 | `runs/4-1/transfer`, bước 2.502.656 (1.302.528 bước trên 4-1) | 81/100 | 17/20 |
| Một mạng 2 màn (1-1 và 4-1) | `runs/1-1+4-1/from-scratch`, bước 2.904.064 | 99/100 | 20/20 |
| Một mạng 8 màn | `runs/8-levels/from-scratch-10m`, bước 9.900.032 | 100/100 | 20/20 |
| Một mạng 8 màn (checkpoint cuối) | `runs/8-levels/from-scratch-10m`, bước 9.998.336 | 100/100 | 20/20 |
| Một mạng 8 màn nhánh từ 4M (checkpoint cuối; 8/8 màn ≥ 0,8) | `runs/more-levels/eight-from-old-4m`, bước 9.998.336 | 98/100 (seed 11: 98/100) | chưa chấm |

| **Chỉ học 4-1, "ít bước" (`c1-e0-f1-g1`; bản nộp từ 29/11/2026, `submission/4-1.pt`, cấu hình `configs/group-4-1-fast.yaml`)** | `runs/4-1/tuning/fast-819k`, bước 819.200 | **96/100 (seed 11: 100/100)** | **19/20**; 10 seed chấm × 20 lượt: 197/200, cả 10 lần ≥ 19/20 |
| Chỉ học 4-1, cấu hình tối ưu từ 1-1 (`c1-e0-f1-g0`) | `runs/4-1/tuning/best-seed1`, bước 614.400 | 83/100 (seed 11: 83/100) | chưa chấm |

Màn 4-1 đã vượt ngưỡng ở cả bảy mạng.
- **Bản nộp mới (29/11/2026, theo quyết định của Dũng):** mạng "ít bước". Nó bằng bản nộp cũ ở seed 7 (96 so với 96) với 68% số bước, và được 100/100 ở seed 11.
- **Chấm lại bằng đúng lệnh của đề** trên `submission/4-1.pt`: 19/20, trùng với lần chấm seed 2026 trước đó. Kết quả ghi ở `submission/ket-qua-4-1.json` và `submission/4-1.mp4`.
- **So với bản nộp cũ:** bản cũ được 20/20 ở lệnh của đề. Một lượt chênh lệch nằm trong độ nhiễu của 20 lượt. Gộp 10 seed chấm, mạng mới được 98,5%.
- **Chạy lại được:** `train_joint.py`, `env.py` và `wrappers.py` được commit cùng lần đổi này. Các thay đổi sau lượt này chỉ chạy khi cấu hình có khóa tương ứng.
- Bản nộp cũ vẫn ở `runs/4-1/from-scratch/checkpoints/step_001200128.pt`.
- **Mạng 8 màn nhánh từ 4M (1/12/2026):** 196/200 = 98% khi gộp seed 7 và 11, ngang bản nộp (96 + 100) và mạng 8 màn cũ (199/200). Mạng này qua cả 8 màn của nó (Mục 4). Bản nộp 4-1 không đổi.

## 2. Các lượt chạy có huấn luyện 4-1

Mọi lượt đều dùng seed 1, 8 môi trường × 512 bước, γ = 0,9, bộ hành động `simple`.

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 4-1 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/4-1/transfer` | 1 | 1.302.528 (nối tiếp mạng 1-1, bộ đếm từ 1.200.128 tới 2.502.656) | 1.302.528 | 1,2e-4 giảm về 0,9e-4 | 84% |
| `runs/4-1/from-scratch` | 1 | 1.200.128 | 1.200.128 | 2e-4 giảm về 0 | 96% |
| `runs/1-1+4-1/from-scratch` | 2 | 3.002.368 | 1.501.184 | 2e-4 giảm về 0 | 100% |
| `runs/multi-level/restart-test` | 8 | 372.736 (nối tiếp mạng 2 màn) | 46.592 thêm | 1,4e-4 | 86% |
| `runs/8-levels/from-scratch-10m` | 8 | 9.998.336 | 945.995 | 2e-4 giảm về 0 | 95% |
| `runs/4-1/tuning/best-seed1` (GPU, 16 × 256, λ 0,95, entropy 0,01 → 0,001) | 1 | 614.400 | 614.400 | luật KL, trần 4e-4 giảm về 0 | 74% |
| `runs/4-1/tuning/fast-819k` (GPU, 16 × 256, λ 0,95, entropy 0,01 → 0,001) | 1 | 819.200 | 819.200 | luật KL, trần **6e-4** giảm về 0 | 97% |
| `runs/more-levels/probe1-gamma97` (phép thử 1; GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 59.034 thêm | luật KL, trần 4e-4 giảm về 0 | 89% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 869k (8,7%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 92% (làm mượt 9 dòng) |
| `runs/more-levels/eight-from-old-4m` (mạng 8 màn nhánh từ 4M; GPU, 16 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002 như lượt 8 màn cũ) | 8 | 5.996.544 (nối tiếp lượt 8 màn cũ ở bước 4.001.792, tới 9.998.336; theo chặng) | 448.598 thêm (899.180 tính cả 450.582 bước của lượt cũ tới 4M) | đi tiếp lịch 2e-4 giảm về 0 của lượt cũ (1,2e-4 ở 4M); KL mục tiêu 0,03 | 98% (làm mượt 9 dòng) |

- Lượt chuyển giao nạp checkpoint 1-1 ở bước 1.200.128 bằng `resume=`, nên nối tiếp cả bộ đếm bước và lịch tốc độ học (lịch tính cho 6,2 triệu bước). Nó không có lịch entropy. Trong báo cáo này "bước trên 4-1" của lượt đó bằng bộ đếm trừ 1.200.128.
- Lượt học từ đầu khác lượt chuyển giao ở bốn thứ cùng lúc: cách khởi tạo, tốc độ học, độ dài lịch, lịch entropy (0,01 giảm về 0,002).
- Ở lượt 8 màn, 4-1 nhận 1/8 số bước tới bước 2.002.944 (mỗi màn một môi trường); sau đó phần bước chia theo tỉ lệ hỏng lúc huấn luyện (sàn 6%, trần 30%, ghi trong `allocation.csv`) nên 4-1 chỉ nhận 8–11% số bước của mỗi triệu bước, 9% của cả chặng.
- Phép thử 1 học chung 8 màn cũ và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`), nên 4-1 chỉ nhận 3,9% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; thiết kế ở `docs/more-levels.md`, Mục 4.
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 4-1 nhận 8,7% số bước (10,4% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác, kể cả 4-1, 5–6%.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.
- Mạng 8 màn nhánh từ 4M nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (trọng số và optimizer), bỏ 2-1 và thêm 1-4: tập màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4. Tổng bước trên đường là 4.001.792 của lượt cũ cộng 5.996.544 của nhánh, tức 9.998.336 ≤ 10M. γ, λ, clip, tốc độ học, entropy và các mẹo như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng.
- Bước chia theo luật `target` 0,9, sàn 4%, trần 30% (`configs/group-8-levels-old4m.yaml`); chặng cuối 8.003.584 → 9.998.336 dùng sàn 6% (`configs/group-8-levels-old4m-final.yaml`). Nhánh chạy theo chặng, dừng ở 4.501.504 → 5.500.928 → 6.500.352 → 8.003.584 → 9.998.336 để kiểm theo luật ghi trước; không luật nào báo. 4-1 nhận 7,5% số bước của nhánh (6–10% mỗi chặng). Chi tiết ở `docs/more-levels.md`, Mục 11.

## 3. Đường cong học

![Tỉ lệ chạm cờ lúc huấn luyện của màn 4-1 qua các lượt chạy](figures/4-1-training.png)

Hình vẽ bằng `python experiments/level_curves.py 4-1`.

- **Theo tổng số bước, càng nhiều màn thì 4-1 càng chậm đạt ngưỡng.** Số lúc huấn luyện chạm 80% lần đầu ở 0,86 triệu bước (lượt một màn học từ đầu), 1,26 triệu (lượt 2 màn), 4,70 triệu (lượt 8 màn). Lượt chuyển giao chạm 80% sau 0,85 triệu bước trên 4-1.
- **Theo số bước riêng trên 4-1 thì ngược lại.** Lượt 8 màn chạm 80% sau 0,51 triệu bước riêng, lượt 2 màn sau 0,63 triệu, lượt chuyển giao sau 0,85 triệu, lượt một màn học từ đầu sau 0,86 triệu. Đây là cùng kiểu quan sát với màn 1-1 (`report-1-1.md`, Mục 3).
- **Lượt chuyển giao dừng thấp nhất.** 50 dòng cuối của nó nằm trong khoảng 77–87%, kết thúc ở 84%; tốc độ học lúc dừng còn 0,9e-4. Lượt một màn học từ đầu nằm trong khoảng 92–99% ở 50 dòng cuối và kết thúc ở 96%; lượt 2 màn kết thúc ở 100%.
- **Lượt 8 màn tới 80% muộn rồi ở yên trên đó từ 6,18 triệu bước** (0,65 triệu bước riêng). Nó kết thúc ở 95%; 50 dòng cuối nằm trong khoảng 92–95%.
- **Thêm màn mới đột ngột làm 4-1 tụt.** Ở lượt thử nối tiếp, số lúc huấn luyện của 4-1 đi từ mức cao nhất 98,6% xuống 86% sau 373 nghìn bước; số chấm từ 99/100 xuống 83/100 rồi 89/100.
- **Lượt 9 màn (tới 9.999.360) học 4-1 chậm hơn lượt 8 màn tính theo bước riêng.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,00; 2,5M 0,09; 3,0M 0,04; 3,5M 0,14; 4,0M 0,20; 4,5M 0,45; 5,0M 0,67; 5,5M 0,71; 6,0M 0,70; 6,5M 0,84; 7,25M 0,82; 8,0M 0,91; 9,0M 0,86; 9.999.360 0,92. Nó tới 0,8 lúc học lần đầu ở 674k bước riêng (6,47M bước tổng), rồi ở 0,82–0,92 ở các mốc sau; lượt 8 màn tới 0,8 sau 0,51 triệu bước riêng.
- Hệ số chậm k = 1,51, lớn nhất trong bảy màn cũ: q (x trung bình lúc học chia x của cờ) của lượt 9 màn ở o bước riêng xấp xỉ q của lượt 8 màn ở o/k, ước trên toàn bộ số liệu tới 6,5M. k > 1 nghĩa là mỗi bước riêng dạy được ít hơn lượt 8 màn. Ở cùng khoảng 677k bước riêng, lượt 8 màn chạm cờ lúc học 0,92, lượt 9 màn 0,84.
- **Mạng 8 màn nhánh từ 4M.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) ở 4,5M / 5,5M / 6,5M / 8,0M / 9.998.336 bước tổng: 0,68 / 0,89 / 0,84 / 0,85 / 0,98; lượt 8 màn cũ ở cùng mốc: 0,74 / 0,87 / 0,90 / 0,93 / 0,94. Tính trên 100 lượt học gần nhất trong `episodes.csv`, nó tới 0,8 ở 4,59M (khoảng 62k bước riêng sau 4M), rồi không xuống dưới 0,76. Chạm cờ của mọi lượt học trong 8,0–9,0M là 0,90, trong 9,0–10M là 0,95.
- Ở chặng đầu của nhánh (4,0–4,5M), hai vùng x 2560–2815 và x 2816–3071 có tỉ lệ chết lúc học 0,21 và 0,14; ở chặng cuối không vùng 256 điểm ảnh nào có tỉ lệ chết từ 0,03 trở lên.

Giới hạn: mỗi lượt chỉ một seed và các lượt khác nhau nhiều thứ cùng lúc (số màn, số bước, cách khởi tạo, tốc độ học, lịch entropy), nên các nhận xét trên là quan sát, chưa phải kết luận về nguyên nhân.

## 4. Số chấm theo checkpoint

### Lượt chuyển giao (`runs/4-1/transfer`)

| Bước trên 4-1 | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1,0M | 1,1M | 1,2M | 1,3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 1 | 10 | 31 | 54 | 60 | 56 | 80 | 71 | 84 | 82 | 83 | 74 | 81 |
| Chạm cờ /20 (seed 2026) | 2 | 1 | 9 | 7 | 9 | 13 | 13 | 14 | 15 | 15 | 16 | 17 | 17 |

### Lượt học từ đầu (`runs/4-1/from-scratch`)

| Bước | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1,0M | 1,1M | 1,2M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 0 | 2 | 4 | 14 | 22 | 53 | 55 | 84 | 81 | 90 | 98 | **96** |
| Chạm cờ /20 (seed 2026) | 0 | 1 | 3 | 2 | 5 | 10 | 12 | 15 | 17 | 19 | 19 | **20** |

Tệp `submission/ket-qua-4-1.json` ghi 20/20.

### Lượt dùng cấu hình tối ưu từ 1-1 (`runs/4-1/tuning/best-seed1`)

Cấu hình `c1-e0-f1-g0` của đợt tối ưu 1-1 (`docs/optimize-1-1.md`, Mục 9.5 và 10), chỉ đổi màn: `configs/group-4-1-tuning.yaml` cộng các khóa ghi đè trong `runs/transfer/choice.log`. Seed 1, GPU, 614.400 bước, 38 phút.

| Bước | 102k | 205k | 307k | 410k | 512k | 614k | 614k, seed 11 |
|---|---|---|---|---|---|---|---|
| Lượt mới, chạm cờ /100 (seed 7) | 1 | 7 | 35 | 51 | 75 | **83** | **83** |
| Bản nộp ở bước gần nhất | 0 | 2 | 4 | 14 | 22 | 53 | – |

- Y (gộp 200 lượt) = **0,83**, qua ngưỡng 0,8 với khoảng nửa số bước của bản nộp. Bản nộp tới mức này ở khoảng 800k bước (84/100 ở 802.816).
- Dự đoán ghi trước là 0,72, khoảng 0,55–0,90; giả thuyết "giảm nửa số bước" cho khoảng 0,90. Thực tế nằm giữa hai số.
- Vùng ống có cây ăn thịt và gai Lakitu (x 1984–2272) giết 19/193 = 9,8% số lượt tới được. Dự đoán là ≤ 15%; bản nộp ở 602k là 27%. Hai vùng còn đáng kể: x 1760–1952 (7/200) và x 2592–2720 (7/173).
- Quãng đường M = 18,1 (đã tính trước 18,4). Mô hình quãng đường đoán 55%, thực tế 83%. Cấu hình mới hiệu quả hơn trên mỗi bước đi, giống ở 1-1.

### Lượt "ít bước" (`runs/4-1/tuning/fast-819k`, 28/11)

Cấu hình `c1-e0-f1-g1` (trần tốc độ học 6e-4), 819.200 bước. Số bước chọn bằng mô hình hàm mũ ở `docs/optimize-1-1.md`, Mục 13. Seed 1, GPU, huấn luyện 63 phút.

| Bước | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 819k, seed 11 |
|---|---|---|---|---|---|---|---|---|---|
| Lượt "ít bước", chạm cờ /100 (seed 7) | 0 | 0 | 21 | 46 | 81 | 80 | 94 | **96** | **100** |
| x trung bình (seed 7) | 1475 | 1942 | 2548 | 2857 | 3284 | 3290 | 3467 | 3508 | |
| M | 2,7 | 6,5 | 10,3 | 14,1 | 17,8 | 21,5 | 24,7 | 26,5 | |
| Lượt 614k (`best-seed1`) | 1 | 7 | 35 | 51 | 75 | 83 | | | |
| Bản nộp ở bước gần nhất | 0 | 2 | 4 | 14 | 22 | 53 | 55 | 84 | |

- **Y (gộp 200 lượt) = 0,98.** Dự đoán ghi trước là 0,96 (0,90–0,98). Theo cách đọc đã chốt (Y ≥ 0,95), lượt này đạt chất lượng bản nộp với 68% số bước.
- **Vùng ống có cây ăn thịt và gai Lakitu (x 1984–2272): 0/198.** Dự đoán là ≤ 4%; lượt 614k là 9,8%, bản nộp ở 602k là 27%.
- Chỉ có 4 lượt hỏng trên 200: hai lượt ở x = 535 (vùng 384–576), hai lượt ở x 2406–2417 (vùng 2368–2496).
- KL mỗi đoạn 102k: 0,013 / 0,023 / 0,023 / 0,023 / 0,023 / 0,022 / 0,016 / 0,006. KL bão hòa ở 0,023 như dự kiến (Mục 9.4 của tài liệu tối ưu). Tốc độ học nằm sát trần (6e-4 giảm tuyến tính về 0) suốt lượt: trung bình từng đoạn 5,2e-4 / 4,9e-4 / 4,1e-4 / 3,4e-4 / 2,6e-4 / 1,9e-4 / 1,1e-4 / 3,9e-5.
- **Chấm đúng lệnh của đề (20 lượt) với 10 seed chấm** (`experiments/eval_seeds.sh`, `runs/eval-seeds/4-1-fast-819k/`):

  | Seed chấm | 2026 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Gộp |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | Chạm cờ /20 | 19 | 20 | 20 | 19 | 20 | 20 | 20 | 19 | 20 | 20 | **197/200 (98,5%)** |

  Cả 10 lần đều qua ngưỡng 16/20. Với tỉ lệ gộp 98,5%, xác suất một lần chấm 20 lượt đạt ≥ 16/20 là gần 1 (tính theo phân phối nhị thức). Video của lần chấm seed 2026 ở `runs/eval-seeds/4-1-fast-819k/4-1.mp4`.
- Ở 512k–614k, lượt này thấp hơn lượt 614k một chút (80–81 so với 75–83) vì lịch của nó dài hơn: entropy và tốc độ học còn cao hơn ở cùng số bước.

### Một mạng 2 màn (`runs/1-1+4-1/from-scratch`), cột 4-1

| Bước | 0,5M | 1,0M | 1,2M | 1,5M | 2,0M | 2,5M | 2,9M | 3,0M |
|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 9 | 40 | 71 | 84 | 88 | 97 | **99** | 99 |
| Chạm cờ /20 (seed 2026) | 1 | 8 | 14 | 16 | 18 | 20 | **20** | 20 |

Bảng đủ 30 checkpoint ở Mục 10 của `docs/nhat-ky-trong-tu.md`.

### Lượt thử nối tiếp (`runs/multi-level/restart-test`)

| Bước sau khi thêm 6 màn mới | 0 | 24.576 | 106.496 | 208.896 | 372.736 |
|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 99 | 99 | 98 | 83 | 89 |

### Một mạng 8 màn (`runs/8-levels/from-scratch-10m`)

| Bước | 1,90M | 2,00M | 3,40M | 3,50M | 6,20M | 6,30M | 8,00M | 9,00M | 9,90M | 9,998M (cuối) |
|---|---|---|---|---|---|---|---|---|---|---|
| Bước riêng trên 4-1 | 237.568 | 250.368 | 396.022 | 400.857 | 654.344 | 659.158 | 788.945 | 866.294 | 937.460 | 945.995 |
| Chạm cờ /100 (seed 7) | 26 | 30 | 58 | 68 | 91 | 77 | 94 | 95 | 100 | 100 |
| Chạm cờ /100 (seed 11) | – | – | – | – | – | – | – | – | – | 99 |
| x trung bình (seed 7) | 2572 | 2715 | 2920 | 3176 | 3474 | 3318 | 3504 | 3549 | 3593 | 3593 |
| Chạm cờ /20 (seed 2026) | – | – | – | – | – | – | – | – | 20 | 20 |

- Checkpoint cuối được chấm kiểm tra thêm 100 lượt seed 11: 99/100 (99 chạm cờ, 1 chạm địch). Gộp với seed 7: 199/200 = 99,5%, khoảng tin cậy 95% 97,2–99,9% (công thức Wilson). Tệp ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed11/deaths-4-1/`. Video lượt chạm cờ đầu tiên theo lệnh chấm: `runs/8-levels/from-scratch-10m/eval/step-009998336-20ep-seed2026/videos/4-1.mp4`.
- Từ bước 6,30M tới cuối lượt, số chạm cờ /100 tăng từ 77 lên 100.
- Hai checkpoint cách nhau khoảng 100 nghìn bước có thể chênh 14 điểm (bước 6,20M và 6,30M: 91 và 77), nên không đọc xu hướng từ một checkpoint đơn lẻ.
- Checkpoint cuối của mạng 8 màn đạt 100/100 với 945.995 bước riêng trên 4-1, ít hơn số bước của bản nộp (1.200.128). Hai mạng khác nhau ở nhiều thứ cùng lúc (số màn, cách chia bước, tổng số bước), nên đây chỉ là quan sát.

### Phép thử 1: một mạng 14 màn, γ 0,97 (`runs/more-levels/probe1-gamma97`, 29/11/2026)

Nối tiếp checkpoint cuối của lượt 8 màn rồi học chung 14 màn trong 1.505.280 bước. Chỉ checkpoint cuối được chấm. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 4–6.

| | Điểm xuất phát (lượt 8 màn, bước 9.998.336) | Phép thử 1, bước 11.503.616 (cuối) |
|---|---|---|
| Bước riêng trên 4-1 | 945.995 | 1.005.029 (thêm 59.034) |
| Chạm cờ /100 (seed 7) | 100 | 94 |
| Chạm cờ /100 (seed 11) | 99 | 87 |
| Gộp 200 lượt | 199/200 | 181/200 |
| x trung bình (seed 7) | 3593 | 3509 |
| Chạm cờ lúc huấn luyện, cuối lượt | 95% | 89% |

- **4-1 mất 18 lượt trên 200, nhiều thứ hai trong sáu màn đã thạo (sau 5-1), nhưng vẫn trên ngưỡng (90,5%).** Dự đoán ghi trước cho sáu màn đã thạo (1-1, 3-1, 3-2, 4-1, 5-1, 6-1) là trung bình ≥ 0,85 và không màn nào dưới 0,70. Thật: 1.089/1.200 = 0,91 (trước 0,97), thấp nhất 5-1 0,745. Theo luật đọc đã chốt, γ 0,97 dùng được cho mạng nhiều màn.
- Chạm cờ lúc học của 4-1 theo từng 150 nghìn bước của phép thử: 1,00 (0–150k), 0,94 (300–450k), 0,73 (450–600k), 0,86 (900–1.050k), 0,82 (1.350–1.500k). Nó tụt trong 300–600 nghìn bước đầu rồi lên lại một phần.
- Critic quen γ mới sau khoảng 5 lần cập nhật (explained variance 0,52 → 0,88), nhanh hơn nhiều so với lúc các màn cũ tụt. Nguyên nhân chính vì vậy có lẽ là sáu màn mới cùng chen vào, không phải γ. Phép thử không tách được hai nguyên nhân vì không chạy đối chứng γ 0,9.
- Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_4-1.json` và `100-seed11_011503616_4-1.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

Một mạng học chung 9 màn từ đầu, học tới bước 9.999.360 theo chặng (Mục 2). Chỉ hai checkpoint được chấm, mỗi checkpoint 100 lượt seed 7 và 100 lượt seed 11: `step_006501888.pt` (lúc lượt tạm dừng chờ quyết) và checkpoint cuối `step_009999360.pt`. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 7 và Mục 8.

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 4-1 | khoảng 677k (10,4% số bước tới đó) | khoảng 869k (8,7% của lượt) |
| Chạm cờ /100 (seed 7) | 75 | 95 |
| Chạm cờ /100 (seed 11) | 72 | 94 |
| Gộp 200 lượt | 147/200 = 73,5% | 189/200 = 94,5% |
| x trung bình (200 lượt) | 3233 | 3527 |
| x xa nhất (200 lượt) | 3593 | 3593 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,84 | 0,92 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 189/200 = 94,5%, vượt ngưỡng 0,8.** Hơn 6.501.888 42 lượt. Thấp hơn checkpoint cuối của lượt 8 màn (199/200, bước 9.998.336, 945.995 bước riêng).
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** Ở 6.501.888, 4-1 chấm thấp hơn lúc học 0,105 (0,735 so với 0,84); 6-1 và 1-4 cũng thấp hơn 0,10–0,13, nên lúc đó "đã thạo lúc học" chưa chắc vững khi chấm. Ở checkpoint cuối, 4-1 chấm cao hơn lúc học một chút (0,945 so với 0,92). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_4-1.json`, `100-seed11_006501888_4-1.json` (6.501.888), `100-seed7_009999360_4-1.json` và `100-seed11_009999360_4-1.json` (checkpoint cuối).

### Mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`)

Nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, rồi học chung 8 màn tới bước 9.998.336 (Mục 2). Chỉ checkpoint cuối `step_009998336.pt` được chấm, mỗi seed 100 lượt (seed 7 và seed 11). Điểm xuất phát được chấm cùng cách trước khi chạy. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 11.

| | Điểm xuất phát (lượt 8 màn cũ, bước 4.001.792) | Nhánh, bước 9.998.336 (cuối) | Lượt 8 màn cũ, bước 9.998.336 (cuối) |
|---|---|---|---|
| Bước riêng trên 4-1 | 450.582 | 899.180 (thêm 448.598) | 945.995 |
| Chạm cờ /100 (seed 7) | 51 | 98 | 100 |
| Chạm cờ /100 (seed 11) | 54 | 98 | 99 |
| Gộp 200 lượt | 105/200 = 52,5% | **196/200 = 98%** | 199/200 = 99,5% |
| x trung bình (200 lượt) | 2922 | 3579 | 3588 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,70 | 0,98 | 0,94 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm | 20 |

- **Cả mạng: 8/8 màn ≥ 0,8 khi chấm**, mạng đầu tiên của nhóm qua cả 8 màn của nó: 1-1 0,985; 3-1 0,87; 3-2 0,955; 4-1 0,98; 5-1 0,91; 5-2 0,835; 6-1 0,99; 1-4 0,965. Lượt 8 màn cũ được 6/8 (trượt 5-2 0,75 và 2-1 0,04), lượt 9 màn 6/9.
- **4-1: 196/200 = 98%** (khoảng tin cậy 95% 95,0–99,2%, Wilson), gần bằng mạng 8 màn cũ (199/200) với ít hơn khoảng 47k bước riêng.
- **Điểm chấm so với chạm cờ lúc học:** 0,98 so với 0,98. Trung bình trên 8 màn của nhánh, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,021).
- **Chỗ hỏng khi chấm** (4 lượt trên 200, đều ở x 2843–2903): 3 lượt ở đúng x 2903 và 1 lượt ở x 2843. Đó là chỗ mạng 8 màn cũ rơi hố 5 lượt ở bước 6,30M (x 2899–2907, Mục 5), thuộc vùng x 2784–2912 trên bản đồ. Ba lượt ở x 2903 có cùng số bước (246), có lẽ là cùng một đường chạy.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`, seed chấm 2026 và 1–9) chưa chạy: theo quy trình nó chạy sau một kết quả tốt; đang chờ Dũng duyệt.
- Tệp ở `runs/more-levels/eight-from-old-4m/eval/100-seed7_009998336_4-1.json` và `100-seed11_009998336_4-1.json`; điểm xuất phát ở `runs/8-levels/from-scratch-10m/eval/ckpt-4m/`.

## 5. Mario hỏng ở đâu

### Bản đồ và xác suất chết theo vị trí (2.500 lượt chấm của lượt học từ đầu và lượt chuyển giao)

![Bản đồ 4-1 và xác suất chết theo vị trí](figures/4-1-map.png)

- Hình vẽ bằng `python experiments/level_map.py --level 4-1 --runs runs/4-1/from-scratch runs/4-1/transfer`. Bản đồ có được bằng cách cho Mario bay ngang màn qua RAM; cách này chỉ dùng để vẽ.
- Ở các checkpoint đã ≥ 80%, chỗ giết nhiều nhất là x 2048–2240 (4,4% số lượt tới được): ống có cây ăn thịt ở x ≈ 2050 cùng gai của Lakitu.
- Tiếp theo là x 1824–1888 (3,3%, ống ở x ≈ 1840), rồi 1280–1344, 2592–2688, 384–544, 2784–2912, mỗi chỗ 1–1,6%.

### Lượt chuyển giao (bước 2.502.656, 100 lượt seed 7, 19 lượt hỏng)

| Chuyện xảy ra | Số lượt |
|---|---|
| đáp trúng cây ăn thịt trên ống | 7 |
| chết vì gai của Lakitu; hai lượt ở x≈1842 do kẹt trước một ống cao vì hành động lấy mẫu nhả nút nhảy sớm | 7 |
| rơi hố | 5 |

- x cuối của 19 lượt hỏng: 337, 402, 480, 487, 1306, 1842, 1842, 1854, 2112, 2130, 2130, 2402, 2403, 2407, 2606, 2616, 2639, 2666, 2842.
- Chọn hành động xác suất cao nhất từ cùng các điểm xuất phát thì đạt 95/100, so với 81/100 khi lấy mẫu.
- Ảnh từng trường hợp ở `runs/4-1/transfer/eval/failure-analysis-002502656/`.

### Bản nộp (bước 1.200.128, 100 lượt seed 7, 4 lượt hỏng)

Bốn lượt hỏng dừng ở x = 483, 2409, 2838, 2850. Chưa xem khung hình các lượt này.

### Mạng 2 màn (bước 2.904.064, 100 lượt seed 7, 1 lượt hỏng)

Lượt hỏng dừng ở x = 2406. Chưa xem khung hình.

### Mạng 8 màn (100 lượt seed 7 mỗi checkpoint)

| Bước | Chạm cờ | Chết vì địch | Rơi hố |
|---|---|---|---|
| 2,00M | 30 | 31 | 39 |
| 3,40M | 58 | 22 | 20 |
| 3,50M | 68 | 19 | 13 |
| 6,20M | 91 | 5 | 4 |
| 6,30M | 77 | 16 | 7 |
| 8,00M | 94 | 4 | 2 |
| 9,00M | 95 | 3 | 2 |
| 9,90M | 100 | 0 | 0 |
| 9,998M | 100 | 0 | 0 |

Checkpoint cuối (bước 9.998.336) không có lượt hỏng nào trong 100 lượt.

- Ở bước 6,30M, 23 lượt hỏng dồn ở ba chỗ: x 2111–2115 (6 lượt chạm địch), x 2606–2622 (10 lượt chạm địch), x 2899–2907 (5 lượt rơi hố).
- Hai chỗ đầu cũng là chỗ hỏng của lượt chuyển giao (x = 2112, 2130, 2130 và x 2606–2666). Chỗ x≈2402–2413 có lượt hỏng ở bản nộp (2409), mạng 2 màn (2406), lượt chuyển giao (2402, 2403, 2407) và mạng 8 màn ở bước 6,20M (2413).
- Chưa xem khung hình các lượt hỏng của mạng 8 màn ở 4-1.

## 6. Mạng không học 4-1 thì chơi 4-1 thế nào

| Mạng | Chạm cờ ở 4-1 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 1157 | 2111 |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 628 | 1307 |

- Mạng chỉ học 1-1 cũng là điểm xuất phát của lượt chuyển giao: 0/20 ở bước 0, rồi 2/20 sau 100 nghìn bước và 17/20 sau 1,3 triệu bước chỉ học 4-1.
- Không mạng nào chạm cờ khi chưa học 4-1. Mạng chỉ học 1-1 đi xa nhất trong các màn nó chưa học (x trung bình 1157), và đó là lý do 4-1 được chọn làm màn thưởng (Mục 8 của `docs/nhat-ky-trong-tu.md`).
- Chiều ngược lại ở `report-1-1.md`, Mục 6: mạng chỉ học 4-1 chơi 1-1 được 0/20.

## 7. Điều chưa biết

- Trong bốn điểm khác nhau giữa lượt chuyển giao và lượt học từ đầu, điểm nào làm lượt học từ đầu kết thúc cao hơn. Chưa có thí nghiệm tách riêng.
- Vì sao tính theo bước riêng thì mạng nhiều màn học 4-1 nhanh hơn mạng một màn (cũng thấy ở 1-1).
- Khung hình của các lượt hỏng ở bản nộp, ở mạng 2 màn và ở mạng 8 màn chưa được xem.
- Mọi kết quả mới có một seed huấn luyện.
- Vì sao lượt 9 màn học 4-1 chậm hơn lượt 8 màn tính theo bước riêng (k = 1,51), và vì sao điểm chấm ở 6.501.888 (73,5%) thấp hơn chạm cờ lúc học (0,84). Hai lượt khác nhau nhiều thứ cùng lúc (tập màn, 18 × 256 so với 8 × 512, luật chia bước từ bước 0, đổi màn sau mỗi lượt chơi), nên chưa tách được nguyên nhân. Chạy tiếp tới 9.999.360 thì 4-1 ở yên trên 0,8 lúc học ở các mốc đo (0,82–0,92), và checkpoint cuối chấm 189/200 = 94,5%, cao hơn lúc học.
- Mạng 8 màn nhánh từ 4M (196/200 ở 4-1) chưa được chấm theo lệnh của đề; phép thử 20 lượt với 10 seed chấm đang chờ Dũng duyệt.

Các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 8. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 24/11/2026 | Tạo báo cáo từ năm lượt chạy có huấn luyện 4-1. Số của lượt 8 màn sau khi lượt kết thúc: 100 lượt seed 7 ở các bước 8,00M, 9,00M, 9,90M, 9,998M; lệnh chấm ở các bước 9,90M, 9,998M; vẽ lại hình. |
| 24/11/2026 | Thêm lần chấm kiểm tra 100 lượt seed 11 ở checkpoint cuối của lượt 8 màn (99/100, gộp hai seed 199/200) và đường dẫn video quay bằng lệnh chấm. |
| 28/11/2026 | Thêm lượt dùng cấu hình tối ưu từ 1-1 (614.400 bước, GPU, Y 0,83) vào Mục 1, 2 và 4. Thêm bản đồ 4-1 với xác suất chết theo vị trí (`figures/4-1-map.png`, `experiments/level_map.py`) vào Mục 5. |
| 28/11/2026 | Thêm lượt "ít bước" `runs/4-1/tuning/fast-819k` (819.200 bước, trần 6e-4, Y 0,98) vào Mục 1, 2 và 4. |
| 29/11/2026 | Đổi bản nộp sang `runs/4-1/tuning/fast-819k` (819.200 bước, lệnh của đề 19/20, cấu hình `configs/group-4-1-fast.yaml`): Mục 1. |
| 29/11/2026 | Thêm phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; 4-1 được 181/200 so với 199/200 ở điểm xuất phát): đầu báo cáo, Mục 2, Mục 4. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 4-1 được 147/200 = 73,5% (seed 7: 75, seed 11: 72), dưới ngưỡng dù chạm cờ lúc học 0,84; k = 1,51. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 4-1 được 189/200 = 94,5% (seed 7: 95, seed 11: 94), vượt ngưỡng; chạm cờ lúc học 0,92; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 1/12/2026 | Thêm mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`: nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới 9.998.336; chỉ chấm checkpoint cuối): 4-1 được 196/200 = 98% (seed 7: 98, seed 11: 98), chạm cờ lúc học 0,98, 899.180 bước riêng; cả mạng 8/8 màn ≥ 0,8. Chỗ hỏng khi chấm: 4 lượt, đều ở x 2843–2903. Phép thử 20 lượt với 10 seed chấm chờ Dũng duyệt. Mục 1: thêm dòng của mạng này ("cả sáu mạng" thành "cả bảy mạng"); bản nộp không đổi. Đầu báo cáo, Mục 1, 2, 3, 4 và 7. |
