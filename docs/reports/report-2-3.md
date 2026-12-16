# Báo cáo màn 2-3

**Bản nộp 2-3 đổi ngày 06/12/2026** sang lượt `right_only` seed 1 (`runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1`, 2.457.600 bước, cấu hình `configs/group-2-3-ro-fast.yaml` rồi `configs/group-2-3-ro-fast-sharp-cont.yaml`: giống lượt B, chỉ đổi tập hành động sang `right_only`); lệnh chấm của đề cho 18/20, 10 seed chấm 195/200 (lượt B: 183/200). Đây là seed tốt nhất trong 3 seed của cấu hình đó; lý do và số đo ở `docs/optimize-1-1.md`, Mục 32. Từ 05/12 tới 06/12/2026, bản nộp là lượt B (`runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`, 2.457.600 bước, cấu hình `configs/group-2-3-fast.yaml` rồi `configs/group-2-3-fast-sharp-cont.yaml`); lệnh chấm của đề cho 18/20 (`submission/ket-qua-2-3.json`), trùng lần chấm 10 seed. Trong các mục viết trước ngày đó, "bản nộp mới" là mạng γ 0,95 nộp 29/11–05/12/2026 (D8, `runs/2-3/tuning/cont-gamma95-2.46m-seed1`).

Cập nhật lần cuối: 06/12/2026: chạy lại 2-3 trên máy mới, so sánh `right_only`, IMPALA-CNN và một chặng; thay bản nộp bằng `right_only` seed 1: đầu báo cáo, Mục 1. Lần trước: 05/12/2026, 20:10: thay bản nộp bằng lượt B: đầu báo cáo, Mục 1. Lần trước: 05/12/2026, 19:50: thêm lượt S-B, làm sắc tiếp từ lượt B tới 2.764.800 bước (`runs/2-3/tuning/cont-sharp4-lr-fromB-2.76m-seed1`, Y 0,91; mất kỹ năng, dừng): Mục 1, 2, 4. Lần trước: 05/12/2026: đo theo nhiệt độ cho lượt B và H1 (B: 195/200 ở T 0,75, 199/200 ở T 0,5; H1: 188 và 190): Mục 4. Lần trước: 04/12/2026, 16:55: chấm lượt H1 20 lượt × 10 seed (180/200; gộp 400 lượt bằng đúng lượt B, 366/400; bản nộp giữ nguyên): Mục 1, 4. Lần trước: 04/12/2026, 13:05: thêm lượt H1, như lượt B nhưng bắt đầu lại xa chỗ chết hơn (`runs/2-3/tuning/cont-gamma95sharp-r12-2.46m-seed1`, Y 0,93; chết ở hố không giảm): Mục 1, 2, 4. Lần trước: 04/12/2026, 11:10: chấm lượt B 20 lượt × 10 seed (183/200, bản nộp mới 179/200; bản nộp giữ nguyên): Mục 1, 4. Lần trước: 04/12/2026: thêm lượt B, γ 0,95 cùng hệ số entropy −0,004 nối từ lượt C dài (`runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`, Y 0,915), và phép chấm theo nhiệt độ của bản nộp: Mục 1, 2, 4, 7. Lần trước: 29/11/2026: thêm phép thử 1 (một mạng 14 màn có học 2-3, `runs/more-levels/probe1-gamma97`), Mục 1, 2, 4 và 7. Lần trước: 29/11/2026, 16:40. **Bản nộp 2-3 đổi ngày 29/11/2026** sang mạng γ 0,95 nối tiếp, 2.457.600 bước (`runs/2-3/tuning/cont-gamma95-2.46m-seed1`); lệnh chấm của đề cho 19/20 (`submission/ket-qua-2-3.json`). Trong báo cáo, "bản nộp" không kèm chữ "mới" là mạng 3M nộp trước ngày đó (`runs/2-3/from-scratch-3m`, bước 2.801.664).

Màn 2-3 có mười bốn lượt một màn:
- hai lượt cũ;
- lượt mang cấu hình tối ưu ở 1-1 sang (`runs/2-3/tuning/best-seed1`);
- lượt B: cùng cấu hình nhưng 2.048 mẫu mỗi lần cập nhật (`runs/2-3/tuning/batch2048-seed1`);
- lượt C: cấu hình B, thêm bắt đầu lại từ chỗ hỏng (`runs/2-3/tuning/batch2048-restart-seed1`);
- lượt C dài 1,84M bước (`runs/2-3/tuning/batch2048-restart-1.84m-seed1`);
- lượt C dài 1,84M bước với chính sách sắc hơn, hệ số entropy 0,01 → −0,004 (`runs/2-3/tuning/batch2048-restart-1.84m-sharp-seed1`);
- hai lượt nối tiếp từ checkpoint 1,84M của lượt C dài, thêm 614.400 bước: γ 0,95 (`runs/2-3/tuning/cont-gamma95-2.46m-seed1`, **bản nộp mới**) và đối chứng γ 0,9 (`runs/2-3/tuning/cont-control-2.46m-seed1`);
- ba lượt nối tiếp khác: γ 0,95 từ checkpoint 1,23M của lượt C, tổng 1,84M; γ 0,95 tổng 2,15M; γ 0,97 tổng 2,46M;
- lượt B (04/12): nối từ checkpoint 1,84M của lượt C dài, γ 0,95 như bản nộp mới, thêm hệ số entropy −0,004 cố định (`runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`);
- lượt H1 (04/12): như lượt B, chỉ đổi ba khóa bắt đầu lại để điểm bắt đầu lại cách chỗ chết từ 12 bước trở lên (`runs/2-3/tuning/cont-gamma95sharp-r12-2.46m-seed1`);
- lượt S-B (04/12): nối từ checkpoint cuối của lượt B thêm 307.200 bước, hệ số entropy −0,004 và trần tốc độ học đầu chặng 2e-4 (`runs/2-3/tuning/cont-sharp4-lr-fromB-2.76m-seed1`).

Lượt 8 màn không huấn luyện màn này. Phép thử 1 (`runs/more-levels/probe1-gamma97`) là mạng nhiều màn đầu tiên học 2-3: một mạng 14 màn nối tiếp lượt 8 màn, 154.006 bước riêng trên 2-3; chỉ checkpoint cuối được chấm.

Quy ước: **bước** là bước tác tử. **Số chấm** là kết quả của `evaluate.py` (100 lượt seed 7 để ra quyết định, 20 lượt seed 2026 là đúng lệnh chấm của đề). **Số lúc huấn luyện** là tỉ lệ chạm cờ của 100 lượt huấn luyện gần nhất trong `progress.csv`; hai loại số có thể lệch nhau hơn 10 điểm. Cờ của 2-3 ở x = 3593; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 100 lượt, seed 11 | 20 lượt, seed 2026 | 20 lượt × 10 seed chấm |
|---|---|---|---|---|---|
| Như lượt B, tập hành động `right_only` (**bản nộp**, `submission/2-3.pt`, từ 06/12/2026; seed 1 trong 3 seed) | `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1`, bước 2.457.600 | **99/100** | **92/100** | 18/20 | **195/200, 10/10 seed ≥ 18** |
| Như lượt B, tập hành động `right_only`, seed 2 / seed 3 (06/12/2026) | `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed2`, `-seed3`, bước 2.457.600 | 95 / 92 | 94 / 87 | 19/20 / 18/20 | – |
| Như lượt B, seed 2 (05/12/2026, máy mới) | `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed2`, bước 2.457.600 | 97/100 | 93/100 | 20/20 | 191/200, 10/10 seed ≥ 16 |
| Như lượt B, IMPALA-CNN, seed 1 / seed 2 (06/12/2026) | `runs/2-3/tuning/impala-cont-gamma95sharp-2.46m-seed1`, `-seed2`, bước 2.457.600 | 98 / 94 | 94 / 88 | 18/20 / 19/20 | 184/200 (seed 1, thấp nhất 15) |
| Như lượt B, seed 1 chạy lại trên máy mới (05/12/2026) | `runs/2-3/tuning/rerun-cont-gamma95sharp-2.46m-seed1`, bước 2.457.600 | 79/100 | 83/100 | 16/20 | – |
| Một chặng: cấu hình chặng 1 kéo tới 2,46M, seed 1 / seed 2 (06/12/2026) | `runs/2-3/tuning/batch2048-restart-2.46m-seed1`, `-seed2`, bước 2.457.600 | 94 / 87 | 92 / 83 | 18/20 / 18/20 | – |
| Chỉ học 2-3, lượt C dài rồi nối 614.400 bước với γ 0,95 (thưởng × 0,5) (bản nộp 29/11–05/12/2026, D8) | `runs/2-3/tuning/cont-gamma95-2.46m-seed1`, bước 2.457.600 | **88/100** | **87/100** | **19/20** | **179/200, 10/10 seed ≥ 16** |
| Chỉ học 2-3, lượt C dài rồi nối 614.400 bước với γ 0,95 và hệ số entropy −0,004 (lượt B; bản nộp 05–06/12/2026) | `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`, bước 2.457.600 | **93/100** | **90/100** | 18/20 | **183/200, 10/10 seed ≥ 16** (thấp nhất 17) |
| Như lượt B, bắt đầu lại từ 12 bước trở lên trước chỗ chết (lượt H1, 04/12/2026) | `runs/2-3/tuning/cont-gamma95sharp-r12-2.46m-seed1`, bước 2.457.600 | **94/100** | **92/100** | 19/20 | **180/200, 10/10 seed ≥ 16** (thấp nhất 17) |
| Nối tiếp lượt B thêm 307.200 bước để làm sắc (lượt S-B, 04/12/2026) | `runs/2-3/tuning/cont-sharp4-lr-fromB-2.76m-seed1`, bước 2.764.800 | 94/100 | 88/100 | chưa chấm | không chấm (chạm ngưỡng dừng) |
| Chỉ học 2-3, 3 triệu bước (bản nộp tới 29/11/2026) | `runs/2-3/from-scratch-3m`, bước 2.801.664 | 86/100 | 87/100 | 18/20 | 172/200, 8/10 seed ≥ 16 |
| Chỉ học 2-3, lượt C dài rồi nối 614.400 bước với γ 0,9 (đối chứng) | `runs/2-3/tuning/cont-control-2.46m-seed1`, bước 2.457.600 | 85/100 | 84/100 | chưa chấm | – |
| Chỉ học 2-3, lượt C (1,23M) rồi nối 614.400 bước với γ 0,95, tổng 1,84M | `runs/2-3/tuning/cont-gamma95-from1.23m-1.84m-seed1`, bước 1.843.200 | 86/100 | 82/100 | chưa chấm | – |
| Chỉ học 2-3, lượt C dài rồi nối 307.200 bước với γ 0,95, tổng 2,15M | `runs/2-3/tuning/cont-gamma95-2.15m-seed1`, bước 2.150.400 | 88/100 | 83/100 | chưa chấm | – |
| Chỉ học 2-3, lượt C dài rồi nối 614.400 bước với γ 0,97 (thưởng × 0,3) | `runs/2-3/tuning/cont-gamma97-2.46m-seed1`, bước 2.457.600 | 85/100 | 84/100 | chưa chấm | – |
| Chỉ học 2-3, 1,84 triệu bước, lượt C dài | `runs/2-3/tuning/batch2048-restart-1.84m-seed1`, bước 1.843.200 | 84/100 | 83/100 | 16/20 | 170/200, 9/10 seed ≥ 16 |
| Chỉ học 2-3, 1,84 triệu bước, lượt C dài, entropy 0,01 → −0,004 | `runs/2-3/tuning/batch2048-restart-1.84m-sharp-seed1`, bước 1.843.200 | 85/100 | 81/100 | chưa chấm | không chấm (Y không hơn) |
| Chỉ học 2-3, 1,2 triệu bước, lượt B cộng bắt đầu lại từ chỗ hỏng (lượt C) | `runs/2-3/tuning/batch2048-restart-seed1`, bước 1.228.800 | 79/100 | 77/100 | chưa chấm | – |
| Chỉ học 2-3, 1,2 triệu bước, cấu hình tối ưu ở 1-1 với 2.048 mẫu mỗi lần cập nhật (lượt B) | `runs/2-3/tuning/batch2048-seed1`, bước 1.228.800 | 75/100 | 66/100 | chưa chấm | – |
| Chỉ học 2-3, 1,2 triệu bước, cấu hình tối ưu ở 1-1 | `runs/2-3/tuning/best-seed1`, bước 1.228.800 | 67/100 | 66/100 | chưa chấm | – |
| Chỉ học 2-3, 1,2 triệu bước | `runs/2-3/from-scratch`, bước 1.200.128 | 55/100 | chưa chấm | 9/20 | – |

Bản nộp cũ vượt ngưỡng, nhưng sát ngưỡng hơn 1-1 và 4-1: gộp hai seed là 173/200. **Lượt C dài 1,84M bước là lượt đầu tiên dưới 3M bước vượt ngưỡng.** Chấm 20 lượt với 10 seed, nó ngang bản nộp (85,0% so với 86,0%) với 61% số bước (`docs/optimize-1-1.md`, Mục 24.7). Làm chính sách sắc hơn (hệ số entropy xuống −0,004) không tăng Y (0,83 so với 0,835): chỗ chết dồn từ đầu màn và đoạn cá sang vùng 2304–2592 (Mục 25.5). **Nối thêm 614.400 bước với γ 0,95 cho Y 0,875; nối thêm cùng số bước với γ 0,9 chỉ được 0,845** (`docs/optimize-1-1.md`, Mục 28). **Chấm 20 lượt × 10 seed, mạng γ 0,95 được 179/200 (89,5%), 10/10 seed ≥ 16, seed 2026 được 19/20: cao nhất của 2-3, với 82% số bước của bản nộp cũ** (Mục 28.6). Mạng này thay bản nộp ngày 29/11/2026; chạy lại lệnh chấm của đề trên `submission/2-3.pt` cho đúng 19/20 như lần chấm trước, cùng từng vị trí x. Cấu hình: `configs/group-2-3-fast.yaml` (chặng 1) và `configs/group-2-3-fast-cont.yaml` (chặng 2). **Lượt B (04/12/2026) cùng số bước, thêm hệ số entropy −0,004, được 183/200 trên 10 seed và 366/400 (0,915) gộp cả hai lần chấm**, hơn bản nộp mới 0,03. Hiệu này chưa chắc về thống kê và thiếu một lượt so với mức đã chốt, nên bản nộp giữ nguyên (Mục 4). Lượt H1 (như lượt B, bắt đầu lại xa chỗ chết hơn) được 180/200 trên 10 seed và cũng 366/400 gộp, bằng đúng lượt B. Chưa có mạng nhiều màn nào học 2-3 tới ngưỡng: mạng 14 màn của phép thử 1 mới có 154.006 bước riêng trên 2-3 và được 0/200 (Mục 4).

## 2. Các lượt chạy có huấn luyện 2-3

Mọi lượt đều dùng seed 1, γ = 0,9, bộ hành động `simple`. Hai lượt cũ dùng 8 môi trường × 512 bước trên CPU; lượt mới dùng 16 × 256 trên GPU (vẫn 4.096 mẫu mỗi lần cập nhật).

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 2-3 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/2-3/from-scratch` | 1 | 1.200.128 | 1.200.128 | 2e-4 giảm về 0 | 52% |
| `runs/2-3/from-scratch-3m` | 1 | 3.002.368 | 3.002.368 | 2e-4 giảm về 0 | 88% |
| `runs/2-3/tuning/best-seed1` (28/11) | 1 | 1.228.800 | 1.228.800 | luật KL (mục tiêu 0,02), trần 4e-4 giảm về 0; λ 0,95; entropy 0,01 → 0,001 | 66% |
| `runs/2-3/tuning/batch2048-seed1` (lượt B, 28/11) | 1 | 1.228.800 | 1.228.800 | như trên nhưng trần 8e-4; 16 × 128 mẫu mỗi lần cập nhật, 8 minibatch 256 mẫu | 67% |
| `runs/2-3/tuning/batch2048-restart-seed1` (lượt C, 28/11) | 1 | 1.228.800 | 1.228.800 | như lượt B, thêm `env.failure_restart` (chỉ lúc huấn luyện) | 81% (chỉ tính lượt từ đầu màn) |
| `runs/2-3/tuning/batch2048-restart-1.84m-seed1` (lượt C dài, 29/11) | 1 | 1.843.200 | 1.843.200 | như lượt C; hai lịch kéo dài theo số bước | 74% ở 400k bước cuối (chỉ tính lượt từ đầu màn) |
| `runs/2-3/tuning/batch2048-restart-1.84m-sharp-seed1` (lượt C dài, chính sách sắc, 29/11) | 1 | 1.843.200 | 1.843.200 | như lượt C dài, nhưng hệ số entropy 0,01 → −0,004 (qua 0 ở 71% số bước) | 81% ở 10% bước cuối; entropy cuối 0,19 (lượt C dài: 0,30) |
| `runs/2-3/tuning/cont-gamma95-2.46m-seed1` (nối từ lượt C dài, 29/11) | 1 | 2.457.600 (1.843.200 + 614.400) | 2.457.600 | như lượt C dài, nhưng γ 0,95 và thưởng × 0,5 ở phần nối; lịch trần tốc độ học và entropy tính theo tổng 2.457.600 | 89% ở 10% bước cuối |
| `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1` (lượt B, nối từ lượt C dài, 04/12) | 1 | 2.457.600 (1.843.200 + 614.400) | 2.457.600 | như bản nộp mới, nhưng hệ số entropy −0,004 cố định cả phần nối | 88% ở 10% bước cuối; entropy cuối 0,179 (bản nộp mới: 0,249) |
| `runs/2-3/tuning/cont-gamma95sharp-r12-2.46m-seed1` (lượt H1, nối từ lượt C dài, 04/12) | 1 | 2.457.600 (1.843.200 + 614.400) | 2.457.600 | như lượt B, bắt đầu lại: lưu mỗi 24 bước, tuổi bản lưu 12–48, mỗi điểm dùng 8 lần | 93% ở 10% bước cuối; entropy cuối 0,162 |
| `runs/2-3/tuning/cont-sharp4-lr-fromB-2.76m-seed1` (lượt S-B, nối từ lượt B, 04/12) | 1 | 2.764.800 (2.457.600 + 307.200) | 2.764.800 | như lượt B, thêm `lr_max` 1,8e-3 (trần đầu chặng 2e-4) | 89% ở 10% bước cuối; entropy cuối 0,161 |
| `runs/2-3/tuning/cont-control-2.46m-seed1` (nối từ lượt C dài, đối chứng, 29/11) | 1 | 2.457.600 (1.843.200 + 614.400) | 2.457.600 | như lượt C dài, chỉ học thêm | 85% ở 10% bước cuối |
| `runs/more-levels/probe1-gamma97` (phép thử 1, 29/11; GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 154.006 | luật KL (mục tiêu 0,02), trần 4e-4 giảm về 0 | 0% |

- Lượt mới dùng `configs/group-2-3-tuning.yaml` cộng các khóa ghi đè của cấu hình `c1-e0-f1-g0` (ghi trong `runs/transfer/batch.log` và `config.yaml` của lượt). Lý do chọn cấu hình và dự đoán ghi trước ở `docs/optimize-1-1.md`, Mục 9.5; kết quả ở Mục 14.

- Hai tệp `config.yaml` chỉ khác `total_steps` (1.200.000 và 3.000.000) và `run_dir`. Lịch tốc độ học và lịch hệ số entropy (0,01 giảm về 0,002) đều tính theo `total_steps`, nên ở lượt 3 triệu bước cả hai lịch giảm chậm hơn.
- Cấu hình giống lượt 4-1 học từ đầu (`configs/group-4-1.yaml`), chỉ khác màn.
- Phép thử 1 học chung 8 màn của lượt 8 màn và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`); 2-3 nhận 10,2% số bước của lượt. Lượt này không bật `env.failure_restart`. Cấu hình `configs/group-more-levels-cont.yaml`; thiết kế ở `docs/more-levels.md`, Mục 4.

## 3. Đường cong học

![Tỉ lệ chạm cờ lúc huấn luyện của màn 2-3 qua các lượt chạy](figures/2-3-training.png)

Hình vẽ bằng `python experiments/level_curves.py 2-3`. Cả hai lượt đều là lượt một màn nên hai khung của hình giống nhau.

- **Lượt 3 triệu bước chạm 80% lần đầu ở 1,94 triệu bước.** Nó chạm 50% ở 0,80 triệu bước, cao nhất 91% ở 2,99 triệu bước và kết thúc ở 88%. Trong 50 dòng cuối của `progress.csv` (khoảng 200 nghìn bước) số này nằm trong khoảng 78–91%.
- **Lượt 1,2 triệu bước không tới ngưỡng.** Nó kết thúc ở 52%, cũng là mức cao nhất của lượt, và vẫn đang tăng khi tốc độ học về 0.
- **Ở cùng số bước, lượt 3 triệu bước cao hơn.** Tại 0,5 triệu bước: 30% so với 13%. Tại 1,0 triệu bước: 66% so với 26%.

Giới hạn: mỗi lượt chỉ một seed. Hai lượt chỉ khác một dòng cấu hình, nhưng dòng đó kéo dài cả lịch tốc độ học lẫn lịch entropy, nên chưa tách được phần của số bước và phần của hai lịch. Các nhận xét trên là quan sát, chưa phải kết luận về nguyên nhân.

### Mạng nộp từ 06/12/2026: đường cong học

Mỗi hình dưới đây là một đại lượng của mạng nộp (`right_only` seed 1: `runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1` rồi `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1`), theo số bước tác tử; vạch chấm dọc là mốc chuyển chặng 1.843.200. Các hình 2-3 của đợt này vẽ bằng `python experiments/report_2_3_figures.py`.

![Lợi tức của lượt, mạng nộp 2-3](figures/2-3-curve-return.png)

Lợi tức tăng nhanh từ 27 lên 83 ở 0,5M bước, rồi chậm dần: 104 ở 1M, 115 ở cuối chặng 1. Lợi tức của chặng 2 đã nhân 2 vì chặng 2 nhân thưởng với 0,5. Ngay sau khi chuyển chặng, lợi tức tụt xuống 71 ở 1,96M rồi hồi lại và kết thúc ở 116.

![Vị trí x cuối lượt, mạng nộp 2-3](figures/2-3-curve-x.png)

x cuối lượt đi từ khoảng 900 lên 2.600 ở 0,5M, 3.190 ở 1M và 3.490 ở cuối chặng 1, sát cờ (x = 3593). Cú tụt sau khi chuyển chặng đưa x trung bình về 2.220 ở 1,96M, tức nhiều lượt lại chết giữa màn; cuối lượt là 3.560.

![Tỉ lệ chạm cờ lúc học, mạng nộp 2-3](figures/2-3-curve-flag.png)

Tỉ lệ chạm cờ lúc học vượt 80% lần đầu ở 1,23M bước, đạt 0,92 ở cuối chặng 1 và 0,95 ở cuối lượt (cao nhất 0,97). Sau khi chuyển chặng, số này tụt từ 0,94 xuống 0,39 ở 1,96M và hồi lại từ khoảng 2,07M. Số chấm bằng `evaluate.py` khớp với số lúc học: 182/200 sau chặng 1, 191/200 ở cuối.

![Entropy của chính sách, mạng nộp 2-3](figures/2-3-curve-entropy.png)

Entropy giảm từ 1,61 (ln 5, chính sách đều trên 5 hành động của `right_only`) xuống 0,54 ở 0,5M, 0,34 ở 1M và 0,20 ở cuối chặng 1. Chặng 2 dùng hệ số entropy −0,004 nên chính sách sắc thêm, xuống 0,16. Mức này không so thẳng được với các lượt `simple` (7 hành động, tối đa ln 7 = 1,95).

![approxKL mỗi lần cập nhật, mạng nộp 2-3](figures/2-3-curve-kl.png)

Luật tốc độ học giữ approxKL quanh 0,02 suốt phần lớn mỗi chặng. KL tụt dần về 0 ở cuối chặng 1 (từ khoảng 1,6M) và cuối chặng 2 vì trần tốc độ học giảm tuyến tính về 0 theo `total_steps` của chặng đó; khi sang chặng 2, trần mở lại 2e-4 nên KL nhảy lên 0,02 ngay.

![Tỉ lệ cắt, mạng nộp 2-3](figures/2-3-curve-clipfrac.png)

Tỉ lệ cắt cao nhất 0,35 ở khoảng 0,08M bước, khi chính sách đổi nhanh, rồi giảm dần còn 0,21 ở 0,5M và 0,13–0,15 ở 1–1,5M. Nó về gần 0 ở cuối mỗi chặng cùng với tốc độ học, lên lại khoảng 0,12 đầu chặng 2 và kết thúc ở 0,03.

### Thí nghiệm so sánh 05–06/12: tỉ lệ chạm cờ lúc học

Mỗi hình là một hướng thí nghiệm. Số sau tên lượt là tỉ lệ chạm cờ khi chấm 200 lượt (seed 7 + 11) ở 2,46M bước. Ở ba hình sau hình đầu, nền xám nhạt là 3 lượt của cấu hình nộp 05/12 để so.

![Cấu hình nộp 05/12: tỉ lệ chạm cờ lúc học của 3 lượt](figures/2-3-training-base.png)

Ba lượt cùng cấu hình nhưng đường đi khác nhau rõ. Seed 1 chạy lại trên máy mới sụt từ 0,72 xuống 0,19 ngay sau khi chuyển chặng (1,89M) và chỉ hồi lại từ 2,18M; lượt này cũng có số chấm cuối thấp nhất (0,81). Lượt gốc gần như không sụt (0,73 → 0,72), seed 2 sụt ít (0,88 → 0,77).

![Đổi hành động right_only: tỉ lệ chạm cờ lúc học của 3 seed](figures/2-3-training-ro.png)

Ba seed `right_only` lên nhanh hơn nền xám suốt chặng 1. Seed 1 sụt mạnh sau khi chuyển chặng (0,94 → 0,39), seed 2 và 3 sụt ít (0,89 → 0,75; 0,84 → 0,73). Cả ba kết thúc ở 0,93–0,95 lúc học.

![Đổi kiến trúc IMPALA-CNN: tỉ lệ chạm cờ lúc học của 2 seed](figures/2-3-training-impala.png)

Hai seed IMPALA đi sát nhau (lệch dưới 0,05 ở mọi đoạn 307.200 bước) và gần như không sụt khi chuyển chặng (0,88 → 0,84). Chặng 1 lên chậm hơn `right_only` trong nửa đầu, tới 1,84M thì gần ngang (0,88 so với 0,84–0,94).

![Một chặng: tỉ lệ chạm cờ lúc học của 2 seed](figures/2-3-training-onestage.png)

Không có mốc chuyển chặng, nhưng seed 2 vẫn sụt từ khoảng 0,8 xuống 0,45 quanh 2,07M, nên cú sụt ở các hình trên không chỉ do chuyển chặng. Cả hai seed kết thúc quanh 0,85 lúc học.

## 4. Số chấm theo checkpoint

### Lượt 1,2 triệu bước (`runs/2-3/from-scratch`)

| Bước | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1,0M | 1,1M | 1,2M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 0 | 0 | 0 | 1 | 16 | 20 | 35 | 40 | 41 | 46 | 51 | **55** |
| Chạm cờ /20 (seed 2026) | 0 | 0 | 0 | 1 | 4 | 3 | 8 | 10 | 10 | 6 | 8 | **9** |
| x trung bình (seed 7) | 1192 | 1473 | 1774 | 2132 | 2509 | 2498 | 2772 | 2825 | 2799 | 2961 | 2947 | 3062 |

### Lượt 3 triệu bước (`runs/2-3/from-scratch-3m`)

| Bước | 0,5M | 1,0M | 1,5M | 2,0M | 2,3M | 2,4M | 2,5M | 2,6M | 2,7M | 2,8M | 2,9M | 3,0M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 30 | 58 | 72 | 73 | 80 | 79 | 82 | 81 | 79 | **86** | 80 | 80 |
| Chạm cờ /100 (seed 11) | – | – | – | – | 80 | 82 | 86 | 81 | 84 | **87** | 84 | 88 |
| Chạm cờ /20 (seed 2026) | 2 | 13 | 14 | 14 | 16 | 17 | 18 | 16 | 14 | **18** | 17 | 18 |
| x trung bình (seed 7) | 2573 | 2897 | 3199 | 3228 | 3325 | 3270 | 3326 | 3296 | 3237 | 3358 | 3269 | 3331 |

Bảng đủ 30 checkpoint ở Mục 13 của `docs/nhat-ky-trong-tu.md`.

- Checkpoint 2.801.664 được chọn nộp vì cao nhất khi gộp hai seed (173/200) và đạt 18/20 theo lệnh chấm. Tới 29/11/2026, tệp `submission/ket-qua-2-3.json` ghi 18/20; hai lượt hỏng dừng ở x = 1989 và x = 3179.
- Hai checkpoint cạnh nhau có thể chênh nhiều: 53 rồi 36 ở 0,8–0,9 triệu bước, 72 rồi 57 ở 1,5–1,7 triệu bước. Với 20 lượt, checkpoint 2.703.360 được 14/20 trong khi hai checkpoint cạnh nó được 16 và 18.
- Ở cùng bước, lượt 3 triệu bước cao hơn lượt 1,2 triệu bước: 58 so với 46 ở bước 1.003.520, 61 so với 55 ở bước 1.200.128.

### Lượt mang cấu hình tối ưu ở 1-1 sang (`runs/2-3/tuning/best-seed1`, 28/11)

Mỗi checkpoint 100 lượt seed 7; checkpoint cuối thêm 100 lượt seed 11. M là quãng đường của chính sách, bằng tổng √KL qua các lần cập nhật (`docs/optimize-1-1.md`, Mục 9.1). Cột "3M cũ" là lượt `from-scratch-3m` ở checkpoint gần nhất cùng số bước.

| Bước | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 922k | 1,02M | 1,13M | 1,23M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 0 | 0 | 1 | 22 | 35 | 40 | 45 | 53 | 60 | 57 | 64 | **67** |
| Chạm cờ /100 (seed 11) | | | | | | | | | | | | **66** |
| x trung bình (seed 7) | 1263 | 1923 | 2095 | 2491 | 2802 | 2798 | 2847 | 2978 | 3078 | 3040 | 3163 | 3233 |
| M | 2,4 | 5,9 | 9,7 | 13,3 | 16,7 | 20,5 | 24,1 | 27,5 | 31,0 | 34,4 | 37,4 | 38,9 |
| 3M cũ: chạm cờ /100 | 0 | 0 | 7 | 12 | 30 | 33 | 49 | 53 | 36 | 58 | 61 | 61 |
| 3M cũ: M | 2,0 | 4,2 | 7,2 | 10,5 | 14,1 | 17,7 | 21,4 | 25,3 | 29,0 | 32,8 | 36,5 | 40,3 |

![Cấu hình chọn ở 1-1 mang sang 4-1 và 2-3](figures/transfer-eval.png)

Hình vẽ bằng `python experiments/transfer_report.py --plot docs/reports/figures/transfer-eval.png`.

- **Dự đoán ghi trước đúng: Y 0,66 (0,52–0,80), thật 0,665.** Giả thuyết "giảm nửa số bước" (khoảng 0,80) sai ở màn này.
- **Ở cùng số bước, lượt mới gần như bằng lượt 3M cũ:** 67 so với 61 ở 1,2M, chênh ít hơn độ nhiễu (sai số chuẩn của 100 lượt ở mức 60% là khoảng 5 điểm). Lý do là M của hai lượt gần như bằng nhau (38,9 so với 40,3). Ở 4-1, cùng cấu hình mới cho 83 so với 53 ở 614k.
- **Lượt vẫn đang lên khi tốc độ học về 0.** Ở 200k bước cuối, KL rơi từ 0,015 xuống 0,004, nên M chỉ thêm 1,5.

### Lượt B: 2.048 mẫu mỗi lần cập nhật (`runs/2-3/tuning/batch2048-seed1`, 28/11)

Lượt B giữ nguyên cấu hình của `best-seed1`, chỉ đổi ba khóa: `algo.num_steps=128`, `algo.num_minibatches=8`, `algo.lr_control.lr_max=8e-4`. Mỗi mẫu vẫn được dùng 10 epoch và tổng số bước Adam vẫn như cũ, nhưng chính sách được cập nhật 600 lần thay vì 300. Lý do và dự đoán ghi trước ở `docs/optimize-1-1.md`, Mục 22; kết quả ở Mục 22.5.

| Bước | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 922k | 1,02M | 1,13M | 1,23M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 0 | 1 | 24 | 31 | 44 | 50 | 56 | 53 | 57 | 57 | 73 | **75** |
| Chạm cờ /100 (seed 11) | | | | | | | | | | | | **66** |
| x trung bình (seed 7) | 1327 | 1970 | 2439 | 2601 | 2783 | 2945 | 3003 | 2961 | 3000 | 2963 | 3237 | 3260 |
| M | 6,1 | 13,4 | 20,9 | 28,3 | 35,6 | 42,8 | 49,9 | 56,9 | 64,0 | 71,0 | 77,3 | 80,7 |
| `best-seed1`: chạm cờ /100 (seed 7) | 0 | 0 | 1 | 22 | 35 | 40 | 45 | 53 | 60 | 57 | 64 | 67 |

- **Y = 141/200 = 0,705**, so với 0,665 của `best-seed1`. Dự đoán ghi trước là 0,76 (khoảng 0,65–0,85). Hiệu 0,04 nhỏ hơn độ nhiễu: riêng phần lấy mẫu khi chấm 200 lượt đã có sai số chuẩn khoảng 0,046.
- **B tới sớm hơn.** B hơn `best-seed1` 9–23 điểm ở mọi checkpoint từ 307k tới 717k, đứng yên ở 53–57 trong đoạn 819k–1,02M, rồi lại hơn 8–9 điểm ở hai checkpoint cuối.
- **Quãng đường của chính sách gấp 2,07 lần** (M 80,7 so với 38,9), với KL mỗi lần cập nhật bằng nhau (0,021). Hệ số k chỉ giảm từ 0,89 xuống 0,78, tức phần lớn quãng đường đi thêm là nhiễu (Mục 22.5 của `docs/optimize-1-1.md`).
- **Critic vẫn ổn định:** explained variance 0,74 so với 0,79; mất mát giá trị có trung vị 0,08 ở cả hai lượt.

### Lượt C: bắt đầu lại từ chỗ hỏng, trên nền B (`runs/2-3/tuning/batch2048-restart-seed1`, 28/11)

Lượt C giữ cấu hình B và thêm `env.failure_restart`: khi một lượt từ đầu màn chết, trạng thái trò chơi lưu 6–48 bước trước chỗ chết được giữ lại. Nửa số lượt sau bắt đầu từ một trong các trạng thái đó; mỗi trạng thái được dùng tối đa 4 lần. Mẹo này chỉ chạy lúc huấn luyện, trong khối `if not eval_mode:` của `env.py`, và lúc chấm không có. Cách làm và dự đoán ở `docs/optimize-1-1.md`, Mục 23; kết quả ở Mục 23.5.

| Bước | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 922k | 1,02M | 1,13M | 1,23M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 0 | 8 | 19 | 22 | 40 | 42 | 57 | 61 | 61 | 67 | 54 | **79** |
| Chạm cờ /100 (seed 11) | | | | | | | | | | | | **77** |
| x trung bình (seed 7) | 1557 | 2183 | 2513 | 2429 | 2794 | 2949 | 3001 | 2967 | 3091 | 3219 | 2884 | 3301 |
| Lượt B: chạm cờ /100 (seed 7) | 0 | 1 | 24 | 31 | 44 | 50 | 56 | 53 | 57 | 57 | 73 | 75 |

- **Y = 156/200 = 0,780**, cao nhất trong ba lượt 1,23M bước. Theo luật đọc chốt trước, Y_C − Y_B = +0,075 ≥ +0,05 nên C tính là có lợi. Dự đoán ghi trước là 0,735 (khoảng 0,645–0,805).
- **Bằng chứng yếu hơn con số cuối.**
  - Ba checkpoint cuối của C đi 67 → 54 → 79. Trung bình ba checkpoint đó: C 66,7, B 68,3.
  - Trung bình 10 checkpoint từ 307k: C 50,2, B 52,0.
  - Tính cả đường cong, C chưa hơn B.
- **Lượt bắt đầu lại chiếm 20% số bước.** Ba vùng cuối nhận thêm khoảng 35% số lần tới, nhưng mỗi lần tới như vậy dạy được ít hơn một lần tới từ đầu màn (Mục 23.5 của `docs/optimize-1-1.md`).
- Chưa tới 0,8 nên chưa chấm 20 lượt với nhiều seed.

### Lượt C dài 1,84M bước (`runs/2-3/tuning/batch2048-restart-1.84m-seed1`, 29/11)

Cấu hình giống hệt lượt C, chỉ đổi `algo.total_steps=1843200` (900 lần cập nhật, 18 checkpoint). Lịch tốc độ học và lịch entropy tính theo `total_steps`, nên cả hai kéo dài 1,5 lần và không so được từng checkpoint với lượt 1,23M. Dự đoán ghi trước ở `docs/optimize-1-1.md`, Mục 24; kết quả ở Mục 24.6.

| Bước | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 922k |
|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 0 | 10 | 27 | 33 | 35 | 36 | 53 | 55 | 49 |
| x trung bình (seed 7) | 1910 | 2117 | 2475 | 2613 | 2732 | 2774 | 3014 | 2959 | 2838 |

| Bước | 1,02M | 1,13M | 1,23M | 1,33M | 1,43M | 1,54M | 1,64M | 1,74M | 1,84M |
|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100 (seed 7) | 59 | 48 | 57 | 72 | 75 | 71 | 80 | 83 | **84** |
| Chạm cờ /100 (seed 11) | | | | | | | | | **83** |
| x trung bình (seed 7) | 3143 | 2979 | 3068 | 3272 | 3268 | 3256 | 3336 | 3354 | 3372 |

- **Y = 167/200 = 0,835, lần đầu một lượt dưới 3M bước vượt ngưỡng 0,8.** Dự đoán ghi trước là 0,79 (0,75–0,83), hoặc khoảng 0,84 nếu phần C hơn luật ở 1,23M là thật.
- **Checkpoint cuối không phải may:** ba checkpoint cuối 80, 83, 84 (trung bình 82,3). Số lượt chết ở x ≥ 2304 (seed 7) giảm đều ở sáu checkpoint cuối: 18, 12, 19, 10, 8, 8.
- **Đúng lệnh chấm của đề (20 lượt, seed 2026): 16/20**, vừa đúng ngưỡng. Bản nộp được 18/20.
- 1,84M bước là 61% số bước của bản nộp (3.002.368).

### Lượt C dài, chính sách sắc (`runs/2-3/tuning/batch2048-restart-1.84m-sharp-seed1`, 29/11)

Giống lượt C dài, chỉ đổi `algo.ent_coef_final=-0.004`: hệ số entropy đi 0,01 → −0,004, qua 0 ở 71% số bước. Dự đoán ghi trước ở `docs/optimize-1-1.md`, Mục 25; kết quả ở Mục 25.5. Vòng chấm các checkpoint giữa bị dừng sau 11 checkpoint (không đổi quyết định), nên các ô 1,23M–1,74M để trống.

| Bước | 102k | 205k | 307k | 410k | 512k | 614k | 717k | 819k | 922k | 1,02M | 1,13M | 1,84M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ /100, seed 7 (lượt sắc) | 0 | 6 | 21 | 29 | 40 | 44 | 57 | 58 | 50 | 68 | 73 | **85** |
| Chạm cờ /100, seed 7 (lượt C dài) | 0 | 10 | 27 | 33 | 35 | 36 | 53 | 55 | 49 | 59 | 48 | 84 |
| Chạm cờ /100, seed 11 (lượt sắc) | | | | | | | | | | | | **81** |

- **Y = 166/200 = 0,83**, ngang lượt C dài (0,835). Dự đoán ghi trước là 0,865 (0,80–0,90).
- Entropy cuối 0,19 (dự đoán 0,20–0,25), tức chính sách đã sắc như tính, nhưng Y không tăng.
- Ở 1,02M–1,13M bước lượt sắc đi trước (68 và 73 so với 59 và 48), rồi tới cuối thì hai lượt bằng nhau.

### Hai lượt nối tiếp từ lượt C dài (`runs/2-3/tuning/cont-*-2.46m-seed1`, 29/11)

Cả hai nạp mạng, optimizer và bộ đếm bước từ checkpoint 1.843.200 của lượt C dài, rồi học thêm 614.400 bước với cấu hình C (học chuyển giao từ checkpoint của chính nhóm, đề bài Mục 3.4). Nhánh γ 0,95 đổi `algo.gamma=0.95` và nhân thưởng (kể cả thưởng cờ) với 0,5 để giữ thang giá trị. Lý do và dự đoán ghi trước ở `docs/optimize-1-1.md`, Mục 27–28; chỉ chấm checkpoint cuối.

| Vùng x (chết / số lượt tới được, 200 lượt seed 7 + 11) | Lượt C 1,84M | Đối chứng 2,46M | **γ 0,95, 2,46M** |
|---|---|---|---|
| 1056–1248 | 3/199 (1,5%) | 2/200 (1,0%) | 1/200 (0,5%) |
| 1312–1408 | 2/196 (1,0%) | 1/198 (0,5%) | 1/199 (0,5%) |
| 1536–1600 | 0/194 (0%) | 0/197 (0%) | 2/198 (1,0%) |
| 1664–2080 (đoạn cá) | 9/194 (4,6%) | 3/197 (1,5%) | 6/196 (3,1%) |
| 2304–2592 (hố lên bục cao) | 13/185 (7,0%) | 12/194 (6,2%) | **8/190 (4,2%)** |
| 2624–3040 | 1/172 (0,6%) | 6/182 (3,3%) | 3/182 (1,6%) |
| 3136–3360 | 4/171 (2,3%) | 7/176 (4,0%) | 4/179 (2,2%) |
| **Chạm cờ** | 167/200 | 169/200 | **175/200** |

- γ 0,95 hơn đối chứng 0,03 (đúng ngưỡng đã chốt), phần lớn ở vùng hố. Riêng hiệu này chưa có ý nghĩa thống kê (z ≈ 0,9).
- Chẩn đoán `experiments/sampling_errors.py` (100 lượt seed 7): mạng γ 0,95 qua 88/100 khi lấy mẫu và 30/31 khi chọn xác suất cao nhất. Lượt hỏng cứu được bằng chọn xác suất cao nhất giảm từ 11/16 (lượt C 1,84M) xuống 6/12.
- Học thêm 614.400 bước với γ 0,9 chỉ thêm 0,01, nên phần lợi của nhánh γ 0,95 chủ yếu đến từ γ.
- Chấm 20 lượt × 10 seed, mạng γ 0,95 được 19 18 16 18 17 19 19 18 17 18 (seed 2026 trước): 179/200, so với 172/200 của bản nộp trên cùng các seed.
- **Nối ngắn hơn hoặc γ cao hơn đều kém hơn:** nối 307.200 bước với γ 0,95 (tổng 2,15M) được Y 0,855; nối 614.400 bước với γ 0,97 (thưởng × 0,3) được 0,845, ngang đối chứng.
- **Chuyển γ sớm hơn không giúp:** nối 614.400 bước với γ 0,95 từ checkpoint 1,23M của lượt C (`runs/2-3/tuning/cont-gamma95-from1.23m-1.84m-seed1`, tổng 1,84M) chỉ đạt Y 0,84, ngang lượt C 1,84M. Chết ở vùng 2592–3136 tăng lên 12/200, phần lớn ở x 2907–2922.

### Lượt B: γ 0,95 cùng hệ số entropy âm (`runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`, 04/12)

**Phép đo dẫn tới lượt này** (`experiments/temperature_sweep.py`, chạy như `evaluate.py` nhưng lấy mẫu từ p^(1/T); chỉ để chẩn đoán, mạng nộp vẫn được chấm ở T = 1). Bản nộp mới ở bước 2.457.600:

| T | 100 lượt seed 7 | 100 lượt seed 11 | Entropy |
|---|---|---|---|
| 1 (như đề chấm) | 88 | 87 | 0,245 |
| 0,75 | 98 | 93 | 0,180 |
| 0,5 | 96 | 98 | 0,118 |

Kỹ năng đã có trong mạng; phần hỏng chủ yếu do bốc trúng hành động xác suất thấp. Vì vậy lượt B học lại phần nối của bản nộp mới từ cùng checkpoint 1,84M, cùng số bước, chỉ đổi hệ số entropy thành −0,004 cố định để mạng tự sắc lên. Tính toán và dự đoán ghi trước ở `docs/optimize-1-1.md`, Mục 29; kết quả ở Mục 29.7.

| Vùng x (chết, 200 lượt seed 7 + 11) | < 1664 | 1664–2080 (đoạn cá) | 2080–2304 | 2304–2592 (hố lên bục cao) | 2592–3136 | ≥ 3136 | Chạm cờ |
|---|---|---|---|---|---|---|---|
| Bản nộp mới (γ 0,95) | 4 | 6 | 0 | 8 | 3 | 4 | 175/200 |
| **Lượt B** | 2 | 3 | 1 | **9** | 1 | 1 | **183/200** |

- **Y = 0,915**, cao nhất của 2-3, ở cùng 2,46M bước với bản nộp mới (0,875). Dự đoán ghi trước 0,90 (0,85–0,94). Hiệu +0,04 chưa có ý nghĩa thống kê (z ≈ 1,3).
- Chọn cao nhất 31/31 (bản nộp mới 30/31): làm sắc ở chặng cuối không làm mất kỹ năng, khác lượt C 1,84M sắc.
- Mọi vùng đều bớt chết, trừ hố lên bục cao (x 2487–2563): 9 trên 17 lượt hỏng. Đo lại (`experiments/pit_trace.py`, `docs/optimize-1-1.md` Mục 30.1): tốc độ lúc tới cầu thấp luôn tối đa. Lượt rơi là do nhảy muộn từ cầu thấp (x 2481–2492, so với trung vị 2421 của lượt qua) hoặc buông A sớm. Quyết định gây hỏng vì vậy nằm trong khoảng 20 bước cuối, không phải ở x khoảng 1800 như ghi lúc đầu.
- Chấm 20 lượt × 10 seed (Dũng chọn chấm dù Y dưới 0,92 một chút): B được 18 19 19 17 18 17 19 18 19 19 (seed 2026 trước), tức 183/200. Bản nộp mới được 179/200 trên cùng các seed. B kém bản nộp mới một lượt ở seed 2026 (18 so với 19).
- Gộp 400 lượt (seed 7 + 11 và 10 seed), B được 366/400 (0,915), bản nộp mới 354/400 (0,885). Hiệu 0,03 chưa có ý nghĩa thống kê (z ≈ 1,4). Theo mức đã chốt (≥ 184/200 mới đề xuất thay), **bản nộp giữ nguyên**.
- Trên 400 lượt, làm sắc bớt chết ở nửa sau màn (từ x 2592 trở đi: 19 → 5 lượt) nhưng không bớt ở hố lên bục cao (12 → 16). Hố giờ là 16 trên 34 lượt hỏng của B. Bảng đầy đủ ở `docs/optimize-1-1.md`, Mục 29.8.

### Lượt H1: bắt đầu lại xa chỗ chết hơn (`runs/2-3/tuning/cont-gamma95sharp-r12-2.46m-seed1`, 04/12)

Như lượt B (nền C 1,84M, γ 0,95, hệ số entropy −0,004, 614.400 bước), chỉ đổi `failure_restart`: `backup_every` 16 → 24, `min_age` 6 → 12, `max_uses` 4 → 8. Lý do: ở lượt B, hơn nửa số lần bắt đầu lại ở hố xuất phát khi đã quá muộn để nhảy (`docs/optimize-1-1.md`, Mục 30.2–30.3). Kết quả ở Mục 30.5.

| Chết theo vùng x (200 lượt seed 7 + 11) | < 1664 | đoạn cá | 2080–2304 | hố lên bục cao | 2592–3136 | ≥ 3136 | Chạm cờ |
|---|---|---|---|---|---|---|---|
| Lượt B | 2 | 3 | 1 | 9 | 1 | 1 | 183/200 |
| **Lượt H1** | 1 | 2 | 0 | **9** | 1 | 1 | **186/200** |

- **Y = 0,93**, cao nhất của 2-3 ở 2,46M bước, nhưng chỉ hơn lượt B 0,015 (trong độ nhiễu).
- Lúc học, cơ chế chạy đúng: điểm bắt đầu lại ở hố cách chỗ chết trung vị 22 bước (lượt B: 12), chạm cờ 0,46 (0,37), lượt từ đầu màn chết ở hố 4,3% (6,3%).
- **Lúc chấm, hố không bớt:** vẫn 9 lượt rơi, cùng kiểu nhảy muộn hoặc giữ A chưa đủ (`experiments/pit_trace.py`).
- Chọn cao nhất 29/31 (lượt B 31/31); hai lượt hỏng ở x 3241 và 3426, không ở hố.
- Chấm 20 lượt × 10 seed: 19 18 18 18 17 18 18 18 19 17 (seed 2026 trước), tức 180/200. Lượt B được 183/200, bản nộp mới 179/200.
- **Gộp 400 lượt, lượt H1 và lượt B bằng nhau (366/400, 0,915)**, chết ở hố 15 và 16. Cửa sổ bắt đầu lại mới không đổi được kết quả chấm; bản nộp giữ nguyên (`docs/optimize-1-1.md`, Mục 30.6).
- **Đo theo nhiệt độ (chỉ chẩn đoán), 200 lượt seed 7 + 11:** lượt B được 195/200 ở T 0,75 và 199/200 ở T 0,5; lượt H1 chỉ được 188 và 190, rơi ở hố 6 lần kể cả ở T 0,5. Vậy lượt B là mạng duy nhất đã có kỹ năng cho 95% trở lên; lượt H1 gần trần của chính nó (`docs/optimize-1-1.md`, Mục 30.7).

### Lượt S-B: làm sắc tiếp từ lượt B (`runs/2-3/tuning/cont-sharp4-lr-fromB-2.76m-seed1`, 04/12)

Nối từ checkpoint cuối của lượt B thêm 307.200 bước (tổng 2.764.800), hệ số entropy −0,004, `lr_max` 1,8e-3 để trần đầu chặng là 2e-4 như chặng của lượt B. Mục tiêu: hạ entropy từ 0,18 xuống khoảng 0,13, mức lượt B đạt 195/200 khi chia logit với T 0,75 (`docs/optimize-1-1.md`, Mục 31).

| | Lượt B | **Lượt S-B** |
|---|---|---|
| Seed 7 / seed 11 | 93 / 90 | 94 / 88 |
| Chọn cao nhất | 31/31 | 28/31 |
| T 0,75 (200 lượt) | 195 | 180 |
| Entropy cuối | 0,179 | 0,161 |
| Chết ở hố (200 lượt) | 9 | 13 |

- **Mất kỹ năng: chạm cả ba ngưỡng dừng đã chốt.** Không chấm 10 seed.
- 8 trong 13 lượt rơi ở hố nhảy từ đúng x 2455–2457 rồi buông A sau 1 bước, có lượt bấm sang trái giữa không trung: một thói quen sai mới, lặp lại gần như y hệt.
- Entropy gần như không giảm (dự đoán 0,13): ở nền đã học xong, tốc độ học cao với β âm làm chính sách trôi sang hành vi khác thay vì sắc thêm.
- Lượt B vẫn là mạng tốt nhất của 2-3.

### Phép thử 1: 2-3 trong một mạng 14 màn, γ 0,97 (`runs/more-levels/probe1-gamma97`, 29/11)

2-3 được đưa vào phép thử chủ yếu để đo độ lệch của luật đoán chi phí $q_{150}$ ở màn có vùng α < 1 (`docs/more-levels.md`, Mục 2 và 4). Chỉ checkpoint cuối được chấm; kết quả đủ ở Mục 5–6 của tài liệu đó.

| | Mạng 8 màn, bước 9.998.336 (chưa học 2-3; 20 lượt seed 2026) | Phép thử 1, bước 11.503.616 (cuối; 100 lượt seed 7 + 100 lượt seed 11) |
|---|---|---|
| Bước riêng trên 2-3 | 0 | 154.006 |
| Chạm cờ | 0/20 | 0/200 |
| x trung bình | 259 | 1958 (seed 7: 1944, seed 11: 1971) |
| x xa nhất | 1081 | 2884 |
| Chạm cờ lúc huấn luyện, cuối lượt | – | 0% |

Đường học theo bước riêng ($q$ = x trung bình lúc học chia 3593; tính từ `episodes.csv`):

| Bước riêng | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–150k |
|---|---|---|---|---|---|---|
| $q$ / chạm cờ lúc học | 0,25 / 0 | 0,36 / 0 | 0,42 / 0 | 0,46 / 0 | 0,50 / 0 | 0,54 / 0 |

- **Luật $q_{150}$ thấp hơn chi phí thật 3,6 lần.** $q_{150}$ = 0,52 (dự đoán ghi trước 0,35–0,50), nên luật $\ln c = 15{,}30 - 3{,}96\,q_{150}$ đoán 0,56M bước riêng. Chi phí thật của 2-3 khi học một màn là khoảng 2M, nên hệ số sửa $c_{\text{thật}}/c_{\text{luật}}$ = 2,0/0,56 = 3,57, lớn hơn mức khoảng 2 đã đoán. Đây là chỗ mù (b) của luật: ở vùng α < 1, mỗi lần tới vùng dạy được ít.
- Hệ số 3,57 được dùng để đoán chi phí các màn mới khác. Nhân một hệ số đo ở 2-3 cho mọi màn là bi quan, nên `docs/more-levels.md` (Mục 5) dùng thêm cách kéo dài luật chết theo vùng.
- **Vùng chết lúc học** (1/3 đầu → 1/3 cuối của phép thử; trong ngoặc là số lượt tới vùng ở 1/3 cuối): 2304–2559: 0,80 → 0,59 (96); 2560–2815: 1,00 → 0,67 (39). Tích xác suất sống qua mọi vùng là 0 ở cả hai đoạn. Vùng 2304–2559 trùng phần lớn vùng hố lên bục cao (2304–2592) ở Mục 5.
- **So với các lượt một màn ở cùng số bước riêng (chỉ là quan sát).** x trung bình khi chấm là 1958 sau 154 nghìn bước riêng, nằm giữa các lượt một màn ở 102k (1263–1910) và ở 205k (1923–2183). Các lượt khác nhau ở nhiều thứ cùng lúc (γ, số màn, khởi tạo từ mạng 8 màn), nên chưa nói được học chung nhanh hơn hay chậm hơn.
- **Quyết định.** 2-3 thuộc nhóm chi phí trung bình (khoảng 2M, đã có cấu hình một màn tốt) Với trần 10M bước của nhóm (`docs/more-levels.md`, Mục 6, sửa 30/11/2026), lượt tiếp tách nhánh từ bước 2.002.944 của lượt 8 màn và chỉ còn khoảng 8M bước, vừa đủ cho 7 màn cũ và 1-4. 2-3 không nằm trong phương án khuyên chạy.
- Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_2-3.json` và `100-seed11_011503616_2-3.json`.

### Thí nghiệm so sánh 05–06/12: số chấm và 10 seed chấm

![Số chấm sau chặng 1 của các lượt trong thí nghiệm so sánh](figures/2-3-eval-stage1.png)

Mỗi chấm là 200 lượt (seed 7 + 11), vạch ngang là khoảng tin cậy 95% (Wilson), rộng khoảng ±3–6 điểm phần trăm. Sau chặng 1, cấu hình nộp dao động 0,75–0,88, `right_only` 0,805–0,91, IMPALA 0,88–0,91. Lượt một chặng không có điểm này. Chênh lệch giữa các lượt đã lớn ngay sau chặng 1.

![Số chấm của mạng cuối trong thí nghiệm so sánh](figures/2-3-eval-final.png)

Ở cuối: cấu hình nộp 0,81–0,95; `right_only` 0,895–0,955; IMPALA 0,91–0,96; một chặng 0,85–0,93. Mọi lượt đều trên ngưỡng 0,8. Mạng nộp (`right_only` seed 1, 191/200) không tách được khỏi seed 2 của cấu hình nộp (190/200) hay IMPALA seed 1 (192/200) chỉ bằng lần chấm 200 lượt này.

![Lệnh chấm của đề với 10 seed chấm cho các mạng ứng viên](figures/2-3-ten-seeds.png)

Mỗi ô là đúng lệnh chấm của đề (`evaluate.py`, 20 lượt) với một seed chấm; cột 2026 là seed giảng viên dùng. Mạng nộp `right_only` seed 1 được 195/200 và không seed nào dưới 18/20, cao nhất trong năm mạng; IMPALA seed 1 có một lần 15/20 (seed 3), dưới ngưỡng 16/20. Gộp 380 lượt khác nhau (seed 7 + 11 và 10 seed): `right_only` seed 1 366/380 (0,963), seed 2 cấu hình nộp 361/380 (0,950), IMPALA seed 1 357/380 (0,939), lượt B 348/380 (0,916). Chi tiết ở `docs/optimize-1-1.md`, Mục 32.4.

## 5. Mario hỏng ở đâu

### Các lượt ở checkpoint cuối, theo vùng (chết / số lượt tới được)

Vùng lấy từ bản đồ `figures/2-3-map.png` (`experiments/level_map.py`, `docs/optimize-1-1.md` Mục 9.3).

| Vùng x | Cũ 1,2M (100 lượt seed 7) | **Mới 1,23M** | **Lượt B 1,23M** | **Lượt C 1,23M** | **Lượt C 1,84M** | **Lượt C 1,84M sắc** | Bản nộp 3M |
|---|---|---|---|---|---|---|---|
| 1056–1248 | 1/98 (1,0%) | 4/200 (2,0%) | 1/198 (0,5%) | 2/199 (1,0%) | 3/199 (1,5%) | 0/200 (0%) | 3/199 (1,5%) |
| 1312–1408 | 1/97 (1,0%) | 0/196 (0%) | 5/197 (2,5%) | 4/197 (2,0%) | 2/196 (1,0%) | 0/200 (0%) | 1/196 (0,5%) |
| 1536–1600 | 2/96 (2,1%) | 2/196 (1,0%) | 0/192 (0%) | 0/192 (0%) | 0/194 (0%) | 0/200 (0%) | 1/195 (0,5%) |
| 1664–2080 (đoạn cá) | 13/94 (13,8%) | **12/194 (6,2%)** | 17/192 (8,9%) | 16/192 (8,3%) | 9/194 (4,6%) | **2/200 (1,0%)** | 10/194 (5,2%) |
| 2080–2304 | 0/81 | 0/182 | 1/175 | 1/176 | 0/185 | 0/198 | 0/184 |
| 2304–2592 | 9/81 (11,1%) | **22/182 (12,1%)** | 14/174 (8,0%) | 2/175 (1,1%) | **13/185 (7,0%)** | **19/198 (9,6%)** | 4/184 (2,2%) |
| 2624–3040 | 8/72 (11,1%) | 10/160 (6,2%) | 16/160 (10,0%) | 5/173 (2,9%) | 1/172 (0,6%) | 4/179 (2,2%) | 7/180 (3,9%) |
| 3136–3360 | 9/64 (14,1%) | **17/150 (11,3%)** | 3/144 (2,1%) | 12/168 (7,1%) | 4/171 (2,3%) | 8/175 (4,6%) | 5/173 (2,9%) |

Các cột trừ cột đầu đều gộp 200 lượt seed 7 + 11.

- **Lượt B so với lượt mới:** ba vùng cuối gộp chết 33/174 (19,0%) so với 49/182 (26,9%), z ≈ 1,8. Vùng cuối 3136–3360 đã ngang bản nộp (2,1%). Đoạn cá thì nhích lên, 8,9% so với 6,2% (z ≈ −1,0, trong độ nhiễu).
- **Lượt C:** ba vùng cuối gộp chết 19/175 (10,9%), so với 19,0% của B (z ≈ 2,1). Ở checkpoint trước đó (1,13M) thì không như vậy: seed 7 của C có 16 lượt chết ở x ≥ 2304, B có 11. Đoạn cá vẫn như B (8,3%), và đây giờ là chỗ chết nhiều nhất của cả ba lượt mới.
- **Lượt C 1,84M:** đoạn cá còn 4,6%, ngang bản nộp. Vùng 2304–2592 thành chỗ chết nhiều nhất (7,0%, so với 2,2% ở bản nộp); hai vùng cuối đã thấp hơn bản nộp. Một lượt khác chết ở x 711, trước mọi vùng.
- **Lượt C 1,84M sắc:** không chết lần nào trước x 1979, và đoạn cá chỉ còn 1,0% (thấp nhất mọi lượt). Bù lại, vùng 2304–2592 chết 9,6% và các lượt chết dồn vào vài điểm (x 2461 bốn lần, x 2534 ba lần), tức mạng lặp lại cùng một cú nhảy sai. Hai vùng cuối cũng chết nhiều hơn lượt C 1,84M (12 so với 5). Ngoài các vùng có một lượt chết ở x 3426.

- **Đoạn cá đã gần bằng bản nộp** (6,2% so với 5,2%). Dự đoán ghi trước (10–16%) sai theo hướng tốt.
- **Phần hỏng còn lại dồn về hai vùng sau:** 2304–2592 (12,1%) và 3136–3360 (11,3%). Ở bản nộp hai vùng này chỉ còn 2–3%, tức lượt 3M học được chúng nhờ thêm bước.
- Mario tới vùng sau ít hơn vùng trước (150 so với 194 lượt), nên vùng sau cũng được luyện ít hơn. Đây là lý do thêm bước giúp, và cũng là lý do bắt đầu từ ảnh chụp trạng thái có thể giúp.

### Bản nộp (bước 2.801.664, 100 lượt seed 7, 14 lượt hỏng: 13 rơi hố, 1 chạm địch)

| Vị trí x | Số lượt | Chuyện xảy ra |
|---|---|---|
| 1331–1333 | 4 | rơi hố; ở seed 11 không có lượt nào chết ở đây và khi chọn hành động xác suất cao nhất cũng không, nên là do lấy mẫu |
| 1577 | 1 | rơi hố |
| 1797 | 1 | rơi hố |
| 1956–2027 | 6 | chỗ nhảy từ bệ xanh thấp lên cầu; 5 lượt rơi hố, 1 lượt chạm địch (x = 1979) |
| 2873 | 1 | rơi hố |
| 3315 | 1 | rơi hố |

Ở seed 11 có 13 lượt hỏng (10 rơi hố, 3 chạm địch), trong đó 7 lượt dừng ở x 1859–1989. Gộp hai seed: 27 lượt hỏng trên 200, 13 lượt dừng ở x 1800–2060.

| Cách chọn hành động (100 lượt, seed 7) | Chạm cờ |
|---|---|
| Lấy mẫu, như đề chấm (T = 1) | 86 |
| T = 0,75 | 86 |
| T = 0,5 | 88 |
| T = 0,25 | 94 |
| Luôn chọn xác suất cao nhất | 96 |

- **Lấy mẫu làm mất khoảng 10 điểm.** 14,2% số hành động lấy mẫu khác hành động xác suất cao nhất (4005 trên 28.255 bước).
- **Một điểm chết cố định ở x = 1989.** Khi luôn chọn xác suất cao nhất, cả 4 lượt hỏng đều rơi hố ở x = 1989 đúng bước thứ 166.
- **Điểm chết đó đi cùng việc đạp trúng cá.** Trong 200 lượt lấy mẫu: có đạp trúng cá ở x 1800–2000 thì 11 trên 25 lượt chết ở x 1800–2060; không thì 2 trên 167. Đây là tương quan; quan hệ nhân quả chưa được kiểm chứng riêng.
- **Kết quả phụ thuộc thời điểm tới đoạn đó.** Cho Mario bắt đầu từ chín ảnh chụp trạng thái trò chơi ở x≈1500–1600 (40 lượt mỗi ảnh, lấy mẫu): số lượt chạm cờ đi từ 4/40 tới 39/40 tùy ảnh chụp (`start-from-snapshot.txt`).
- **Mạng dùng nút "trái" ở vài chỗ cố định.** 220 lần bấm trong 89 trên 100 lượt, dồn ở x 3300–3399, 2400–2499 và 3100–3199. Cấm nút này thì còn 60/100 (seed 7) và 68/100 (seed 11), phần mất chủ yếu là chạm địch ở x 2400–2499 và 3200–3299 (`left-action.txt`).
- Mọi tệp và ảnh ở `runs/2-3/from-scratch-3m/eval/failure-analysis-002801664/`.

### Checkpoint 1,2 triệu bước (`runs/2-3/from-scratch`, 100 lượt seed 7, 45 lượt hỏng)

| Đoạn x | Chết / số lượt tới được, bước 1.200.128 | Chết / số lượt tới được, bản nộp |
|---|---|---|
| 1950–2030 | 13/94 | 6/94 |
| 2442–2562 | 9/81 | 0/88 |
| 2797–2918 | 7/72 | 1/88 |
| 3193–3320 | 9/64 | 1/87 |

- Chọn hành động xác suất cao nhất ở checkpoint này đạt 76/100, so với 55/100 khi lấy mẫu. Khi đó các lượt hỏng dồn ở x = 1081, 1483, 1979–1985, 2536–2557, 3304–3305.
- Trong 20 lượt seed 2026: 10 lượt rơi hố, 1 lượt chạm địch, 9 lượt chạm cờ (`eval/death-causes-001200128/look.txt`).
- Từ 1,2 lên 2,8 triệu bước, ba đoạn sau gần hết chết; đoạn x 1950–2030 giảm ít nhất.

### Thí nghiệm so sánh 05–06/12: chỗ hỏng của các mạng cuối

![Bản đồ 2-3 và số lượt hỏng theo vùng x của các mạng cuối](figures/2-3-deaths-compare.png)

- Mỗi hàng là một mạng ở 2.457.600 bước, 200 lượt chấm (seed 7 + 11); số trong ô là số lượt chết hoặc hết giờ trong khoảng 128 điểm ảnh, chỉ ghi khi từ 2 trở lên.
- **Hai chỗ hỏng chung là đoạn cá (x 1664–2080) và hố lên bục cao (x 2304–2592).** Lượt yếu nhất (seed 1 chạy lại, 162/200) chết 18 lần ở đoạn cá; `right_only` seed 3 và một chặng seed 2 chết 12 lần ở hố.
- **Mạng nộp chỉ hỏng 9/200 và không lượt nào ở hố:** 1 lượt ở x 1336, 1 ở x 1979 (đoạn cá), 4 ở x 2741–2744, 2 ở x 3192–3239 và 1 ở x 3586, sát cờ.
- Hố lên bục cao là chỗ dao động nhiều nhất giữa các lượt: từ 0 (`right_only` seed 1, IMPALA seed 1) tới 12 lượt cùng cấu hình.

## 6. Mạng không học 2-3 thì chơi 2-3 thế nào

| Mạng | Chạm cờ ở 2-3 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 843 | 1762 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | 0/20 | 1024 | 1792 |
| Một mạng 2 màn 1-1 và 4-1, bước 1.503.232 | 0/20 | 172 | 608 |
| Một mạng 2 màn 1-1 và 4-1, bước 1.900.544 | 0/20 | 244 | 873 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 192 | 650 |
| Một mạng 8 màn (`runs/8-levels/from-scratch-10m`, bước 9.998.336) | 0/20 | 259 | 1081 |

- Mạng chỉ học 1-1: 10 lượt chạm địch trước x = 832, 10 lượt rơi hố ở x 1071–1762. Mạng chỉ học 4-1: 15 lượt rơi hố, 5 lượt chạm địch.
- Không mạng nào chạm cờ. Hai mạng nhiều màn đi được ngắn hơn hẳn hai mạng một màn (x trung bình 172–259 so với 843–1024). Ở mạng 2 màn, x trung vị của cả ba checkpoint là 146, tức hơn nửa số lượt dừng ở x = 146 (`runs/1-1+4-1/from-scratch/eval/all-levels/unseen-by-checkpoint.txt`). Ở mạng 8 màn, 16 trên 20 lượt dừng ở x = 146, mỗi lượt khoảng 1500 bước (`runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/2-3.json`). Chưa xem khung hình để biết vì sao.

## 7. Điều chưa biết

- Đạp trúng cá có phải là nguyên nhân làm rơi hố ở x = 1989 hay chỉ đi cùng nhau.
- Cho một phần môi trường huấn luyện bắt đầu ngay trước x≈1800 đã làm (lượt C, bắt đầu lại từ chỗ hỏng). Hạ `ent_coef_final` xuống −0,004 cũng đã thử (lượt C 1,84M sắc): không tăng Y.
- Học 2-3 cùng các màn khác trong một mạng thì nhanh hơn hay chậm hơn tính theo bước riêng (ở 1-1 và 4-1 đã có số; ở 2-3 mới có phép thử 1, Mục 4: 154 nghìn bước riêng, chưa đủ để so).
- Vì sao hai mạng nhiều màn dừng ở x = 146 trên 2-3 trong khi hai mạng một màn đi qua được chỗ đó.
- Mọi kết quả mới có một seed huấn luyện.
- Bắt đầu lại xa hơn (12–30 bước trước chỗ chết, thay vì trung vị 12 bước) có dạy được cú nhảy từ cầu thấp lên bục cao không. Hiện hơn nửa số lần bắt đầu lại ở hố xuất phát khi đã quá muộn để nhảy (`docs/optimize-1-1.md`, Mục 30).
- Vì sao cấu hình mới không làm 2-3 nhanh hơn dù làm 1-1 và 4-1 nhanh hơn rõ (`docs/optimize-1-1.md`, Mục 14 và 22). Ở bốn vùng khó, mỗi lần Mario tới vùng dạy được ít hơn ở 1-1 (α ≈ 0,7 so với 1,2–1,6).
- Ba hướng đã ghi:
  - 2.048 mẫu mỗi lần cập nhật đã chạy (lượt B): sớm hơn nhưng Y chỉ tăng 0,04.
  - Bắt đầu lại từ chỗ hỏng (lượt C, trên nền B): Y 0,78 ở checkpoint cuối, nhưng tính cả đường cong thì chưa hơn B.
  - Chạy dài hơn: theo luật, cấu hình B cần khoảng 2,1M bước để tới 0,8. Phần này là ước lượng thô, và số bước do Dũng quyết.

Các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 8. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 24/11/2026 | Tạo báo cáo từ hai lượt một màn đã có. |
| 24/11/2026 | Thêm số của mạng 8 màn (checkpoint cuối, chưa học 2-3) vào Mục 6, lấy từ `runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/2-3.json`. |
| 28/11/2026 | Thêm lượt `runs/2-3/tuning/best-seed1` (cấu hình tối ưu ở 1-1, 1.228.800 bước, Y 0,665): Mục 1, 2, 4, bảng vùng ở Mục 5, Mục 7. |
| 29/11/2026 | Thêm lượt B `runs/2-3/tuning/batch2048-seed1` (2.048 mẫu mỗi lần cập nhật, 1.228.800 bước, Y 0,705): Mục 1, 2, 4, bảng vùng ở Mục 5, Mục 7. |
| 29/11/2026 | Thêm lượt C `runs/2-3/tuning/batch2048-restart-seed1` (nền B, bắt đầu lại từ chỗ hỏng, 1.228.800 bước, Y 0,780): Mục 1, 2, 4, bảng vùng ở Mục 5, Mục 7. |
| 29/11/2026 | Thêm lượt C dài `runs/2-3/tuning/batch2048-restart-1.84m-seed1` (1.843.200 bước, Y 0,835, 16/20 ở seed 2026) và lần chấm 20 lượt × 10 seed của nó và của bản nộp (170/200 so với 172/200): Mục 1, 2, 4, bảng vùng ở Mục 5. |
| 29/11/2026 | Thêm lượt C dài với chính sách sắc `runs/2-3/tuning/batch2048-restart-1.84m-sharp-seed1` (entropy 0,01 → −0,004, 1.843.200 bước, Y 0,83): Mục 1, 2, 4, bảng vùng ở Mục 5, Mục 7. Từ lượt này chỉ chấm checkpoint cuối (`experiments/run_single_arm.sh`). |
| 29/11/2026 | Thêm hai lượt nối tiếp từ lượt C dài: γ 0,95 `runs/2-3/tuning/cont-gamma95-2.46m-seed1` (Y 0,875) và đối chứng γ 0,9 `runs/2-3/tuning/cont-control-2.46m-seed1` (Y 0,845): Mục 1, 2, 4. |
| 29/11/2026 | Chấm 10 seed mạng γ 0,95 (179/200, seed 2026: 19/20). Thêm ba lượt nối: γ 0,95 từ 1,23M tổng 1,84M (Y 0,84), γ 0,95 tổng 2,15M (Y 0,855), γ 0,97 tổng 2,46M (Y 0,845): Mục 1, 4. |
| 29/11/2026 | Thay bản nộp 2-3 bằng mạng γ 0,95, bước 2.457.600 (lệnh chấm của đề: 19/20); thêm `configs/group-2-3-fast.yaml` và `configs/group-2-3-fast-cont.yaml`: đầu báo cáo, Mục 1. |
| 29/11/2026 | Thêm phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; 2-3 được 0/200 sau 154.006 bước riêng; luật $q_{150}$ đoán 0,56M so với khoảng 2M thật, hệ số sửa 3,57): đầu báo cáo, Mục 1, 2, 4, 7. |
| 30/11/2026 | Sửa quyết định ở Mục 4 theo trần 10M bước của nhóm (phép thử 1 quá trần, chỉ là phép đo). |
| 04/12/2026 | Thêm phép chấm theo nhiệt độ của bản nộp mới và lượt B `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1` (γ 0,95 + hệ số entropy −0,004, 2.457.600 bước, Y 0,915): đầu báo cáo, Mục 1, 2, 4, 7. |
| 04/12/2026 | Chấm lượt B 20 lượt × 10 seed (`runs/eval-seeds/2-3-g95sharp-2.46m`): 183/200, seed 2026 được 18/20; bản nộp mới 179/200. Thiếu một lượt so với mức 184 đã chốt nên bản nộp giữ nguyên: Mục 1, 4. |
| 04/12/2026 | Đo lại cú nhảy lên bục cao của lượt B (`experiments/pit_trace.py`): hỏng do nhảy muộn hoặc buông A sớm trong khoảng 20 bước cuối, không do tốc độ. Sửa kết luận "x khoảng 1800" ở Mục 4 và 7; phân tích chặng nhắm hố ở `docs/optimize-1-1.md`, Mục 30 (chưa chạy). |
| 04/12/2026 | Thêm lượt H1 `runs/2-3/tuning/cont-gamma95sharp-r12-2.46m-seed1` (bắt đầu lại từ 12 bước trở lên trước chỗ chết, 2.457.600 bước, Y 0,93; chết ở hố vẫn 9/200): đầu báo cáo, Mục 1, 2, 4. |
| 04/12/2026 | Chấm lượt H1 20 lượt × 10 seed (`runs/eval-seeds/2-3-g95sharp-r12-2.46m`): 180/200, seed 2026 được 19/20; gộp 400 lượt bằng lượt B. Bản nộp giữ nguyên: Mục 1, 4. |
| 05/12/2026 | Đo theo nhiệt độ cho lượt B và H1 (`experiments/temperature_sweep.py`, kết quả ở `eval/temperature/` của mỗi lượt): Mục 4. |
| 05/12/2026 | Phân tích chặng làm sắc tiếp từ lượt B ở `docs/optimize-1-1.md`, Mục 31 (chưa chạy; đề xuất S-B: thêm 307.200 bước, tổng 2.764.800, β −0,004, `lr_max` 1,8e-3). |
| 05/12/2026 | Thêm lượt S-B `runs/2-3/tuning/cont-sharp4-lr-fromB-2.76m-seed1` (làm sắc tiếp từ lượt B, 2.764.800 bước, Y 0,91; chọn cao nhất 28/31, T 0,75 được 180/200; mất kỹ năng, dừng): đầu báo cáo, Mục 1, 2, 4. |
| 05/12/2026 | **Thay bản nộp 2-3 bằng lượt B** (Dũng duyệt): `submission/2-3.pt` = `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1/checkpoints/step_002457600.pt`; lệnh chấm của đề 18/20; cấu hình `configs/group-2-3-fast-sharp-cont.yaml`: đầu báo cáo, Mục 1. |
| 06/12/2026 | Chạy lại 2-3 trên máy mới (WSL, RTX 5060 Ti): cấu hình nộp cho 0,81–0,95 tùy lượt; so sánh `right_only` (3 seed), IMPALA-CNN (2 seed), một chặng (2 seed) và chặng 2 dài hơn (`docs/optimize-1-1.md`, Mục 32). **Thay bản nộp 2-3 bằng `right_only` seed 1** (Dũng duyệt): `submission/2-3.pt` = `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1/checkpoints/step_002457600.pt`; lệnh chấm của đề 18/20, 10 seed chấm 195/200: đầu báo cáo, Mục 1. |
| 06/12/2026 | Thêm các hình của đợt chạy lại và thí nghiệm so sánh, mỗi hình một đại lượng hoặc một hướng (`experiments/report_2_3_figures.py`): sáu hình đường cong học của mạng nộp và bốn hình tỉ lệ chạm cờ lúc học theo hướng (Mục 3), số chấm sau chặng 1, số chấm cuối và 10 seed chấm (Mục 4), chỗ hỏng theo vùng (Mục 5). |
