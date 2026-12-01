# Báo cáo màn 1-4

Cập nhật lần cuối: 1/12/2026. Màn 1-4 có ba lượt huấn luyện. Lượt đầu là **phép thử 1** (`runs/more-levels/probe1-gamma97`), một mạng học chung 14 màn trong 1.505.280 bước, nối tiếp checkpoint cuối 9.998.336 của mạng 8 màn. Chỉ checkpoint cuối (bước 11.503.616) được chấm: 100 lượt seed 7 và 100 lượt seed 11. Thiết kế, dự đoán ghi trước và kết quả đủ của phép thử ở `docs/more-levels.md`, Mục 3–6. Lượt thứ hai là **lượt 9 màn** (`runs/more-levels/nine-from-scratch`), một mạng học chung 9 màn từ đầu, học theo chặng tới bước 9.999.360 (trần 10M). Hai checkpoint được chấm, mỗi checkpoint cũng 100 lượt seed 7 và 100 lượt seed 11: checkpoint 6.501.888 (lúc lượt tạm dừng chờ quyết) và checkpoint cuối 9.999.360 (`docs/more-levels.md`, Mục 7 và Mục 8). Lượt thứ ba là **mạng 8 màn nhánh từ 4M** (`runs/more-levels/eight-from-old-4m`): nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (mạng chưa từng học 1-4), thay 2-1 bằng 1-4, rồi học chung 8 màn tới bước 9.998.336 (≤ 10M). Chỉ checkpoint cuối được chấm, cũng 100 lượt seed 7 và 100 lượt seed 11 (`docs/more-levels.md`, Mục 11). Mạng này qua cả 8 màn của nó (8/8 ≥ 0,8) và là kết quả tốt nhất hiện có ở 1-4.

Quy ước: **bước** là bước tác tử; **bước riêng** của một màn là số bước tác tử chơi màn đó. **Số chấm** là kết quả của `evaluate.py` (ở đây 100 lượt seed 7 và 100 lượt seed 11; 20 lượt seed 2026 là đúng lệnh chấm của đề). **Chạm cờ lúc học** là tỉ lệ chạm cờ của các lượt huấn luyện (100 lượt gần nhất trong `progress.csv`, hoặc mọi lượt trong `episodes.csv`); nó có thể lệch số chấm hơn 10 điểm. $q$ là x trung bình lúc học chia x của cờ. 1-4 là màn lâu đài, không có cột cờ: "chạm cờ" là lúc môi trường báo qua màn (`flag_get`), như ở mọi màn khác; theo `runs/level-lengths/level-lengths.csv`, chỗ đó ở x = 2244. Ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 100 lượt, seed 11 | 20 lượt, seed 2026 |
|---|---|---|---|---|
| Một mạng 14 màn (phép thử 1) | `runs/more-levels/probe1-gamma97`, bước 11.503.616 | 42/100 | 49/100 | chưa chấm |
| Một mạng 9 màn học từ đầu (lượt 9 màn, lúc tạm dừng) | `runs/more-levels/nine-from-scratch`, bước 6.501.888 | 75/100 | 77/100 | chưa chấm |
| Một mạng 9 màn học từ đầu (lượt 9 màn, checkpoint cuối) | `runs/more-levels/nine-from-scratch`, bước 9.999.360 | 93/100 | 95/100 | chưa chấm |
| **Một mạng 8 màn nhánh từ 4M (checkpoint cuối; 8/8 màn ≥ 0,8)** | `runs/more-levels/eight-from-old-4m`, bước 9.998.336 | **95/100** | **98/100** | chưa chấm |

Gộp hai seed: mạng 8 màn nhánh từ 4M được 193/200 = 96,5%, x trung bình 2250; checkpoint cuối của lượt 9 màn được 188/200 = 94%, x trung bình 2223; checkpoint 6.501.888 được 152/200 = 76%, x trung bình 2188; phép thử 1 được 91/200 = 45,5%, x trung bình 1976. Kết quả tốt nhất hiện có là checkpoint cuối của mạng 8 màn nhánh từ 4M: **màn 1-4 vượt ngưỡng 0,8 khi chấm** (200 lượt; chưa chấm theo lệnh của đề), với 701.836 bước riêng, học từ 0 ở bước 4.001.792. Chạm cờ lúc học ở cuối lượt là 0,97. Checkpoint cuối của lượt 9 màn cũng vượt ngưỡng khi chấm (chạm cờ lúc học ở cuối lượt 0,92). Ở 6.501.888 của lượt 9 màn thì chưa: chạm cờ lúc học đã qua 0,8 (0,87) mà chấm chỉ được 76%. Trước phép thử, mạng 8 màn (chưa học 1-4) được 0/20 và dừng trung bình ở x 232 (Mục 6). Màn 1-4 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

## 2. Các lượt chạy có huấn luyện 1-4

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 1-4 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/more-levels/probe1-gamma97` (phép thử 1; seed 1, GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 139.352 | luật KL (mục tiêu 0,02), trần 4e-4 giảm về 0 | 33% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; seed 1, GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 746k (7,5%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 92% (làm mượt 9 dòng) |
| `runs/more-levels/eight-from-old-4m` (mạng 8 màn nhánh từ 4M; seed 1, GPU, 16 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002 như lượt 8 màn cũ) | 8 | 5.996.544 (nối tiếp lượt 8 màn cũ ở bước 4.001.792, tới 9.998.336; theo chặng) | 701.836 (11,7%) | đi tiếp lịch 2e-4 giảm về 0 của lượt cũ (1,2e-4 ở 4M); KL mục tiêu 0,03 | 97% (làm mượt 9 dòng) |

- 14 màn là 8 màn của lượt 8 màn (1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1) và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`); 1-4 nhận 9,3% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; lý do từng thông số ở `docs/more-levels.md`, Mục 4.
- Mạng xuất phát chưa từng chơi 1-4. Trong phép thử có 997 lượt học trên 1-4, 148 lượt trong số đó chạm cờ (`episodes.csv`).
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 1-4 nhận 7,5% số bước (8,1% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác, kể cả 1-4, 5–6%.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.
- Mạng 8 màn nhánh từ 4M nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (trọng số và optimizer), bỏ 2-1 và thêm 1-4: tập màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, tức tập của lượt 9 màn bỏ 7-1. Tổng bước trên đường là 4.001.792 của lượt cũ cộng 5.996.544 của nhánh, tức 9.998.336 ≤ 10M. γ, λ, clip, tốc độ học, entropy và các mẹo như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng, nên 1-4 bắt đầu học khi tốc độ học đã còn 1,2e-4.
  - Ở checkpoint xuất phát, 1-4 được 0/200 khi chấm (x trung bình 268; 183/200 lượt dừng ở x 192–255, hố dung nham đầu tiên); $q$ lúc học 0,12.
  - Bước chia theo luật `target` 0,9, sàn 4%, trần 30% (`configs/group-8-levels-old4m.yaml`); chặng cuối 8.003.584 → 9.998.336 dùng sàn 6% (`configs/group-8-levels-old4m-final.yaml`). Nhánh chạy theo chặng, dừng ở 4.501.504 → 5.500.928 → 6.500.352 → 8.003.584 → 9.998.336 để kiểm theo luật ghi trước; không luật nào báo, kể cả luật ở 4,5M dành riêng cho việc 1-4 chen vào.
  - 1-4 nhận 11,7% số bước của nhánh: 19% ở chặng đầu (4,0–4,5M), rồi 10–13%. Trong nhánh có 3.832 lượt học trên 1-4, 2.488 lượt trong số đó chạm cờ (`episodes.csv`). Chi tiết ở `docs/more-levels.md`, Mục 11.

## 3. Đường cong học

Chưa có hình. Bảng dưới ghi $q$ / chạm cờ lúc học theo bước riêng, mỗi ô 25 nghìn bước riêng, tính từ `episodes.csv`. Bốn ô 0–25k, 50–75k, 100–125k và 125–139k trùng bảng ở `docs/more-levels.md`, Mục 5.

| Bước riêng | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–139k |
|---|---|---|---|---|---|---|
| $q$ / chạm cờ lúc học | 0,32 / 0 | 0,64 / 0,07 | 0,78 / 0,24 | 0,61 / 0,14 | 0,86 / 0,41 | 0,83 / 0,35 |

- **1-4 lên nhanh nhất trong sáu màn mới.** $q$ đi từ 0,32 lên 0,78 trong 75 nghìn bước riêng đầu, và lượt học đầu tiên chạm cờ ở ô 25–50k. Dốc $q$ ở nửa sau là +0,57 mỗi 100 nghìn bước riêng, cao nhất trong sáu màn mới (`docs/more-levels.md`, Mục 5).
- Ở ô 75–100k, $q$ tụt về 0,61 rồi lên lại 0,86. Chưa xem vì sao.
- **Dự đoán ghi trước sai theo hướng tốt.** Dự đoán là $q_{150}$ 0,25–0,50 (chi phí đoán 0,6–1,65M; màn "không chắc nhất" vì có Bowser). Thật: $q$ = 0,83 ở 139 nghìn bước riêng (1-4 chưa tới 150 nghìn bước riêng trong phép thử).
- **Lượt 9 màn (học từ đầu, tới 9.999.360).** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,33; 2,5M 0,61; 3,0M 0,58; 3,5M 0,28; 4,0M 0,65; 4,5M 0,68; 5,0M 0,86; 5,5M 0,89; 6,0M 0,81; 6,5M 0,87; 7,25M 0,79; 8,0M 0,89; 9,0M 0,89; 9.999.360 0,92. $q_{150}$ = 0,87.
- **Ở lượt 9 màn, 1-4 tới 0,8 lúc học ở 436k bước riêng (4,87M bước tổng), nhưng dao động mạnh:** 0,61 ở 2,5M, tụt về 0,28 ở 3,5M rồi lên lại. Sau 5,0M nó chỉ một lần xuống dưới 0,8 ở các mốc trên (0,79 ở 7,25M). Phép thử 1 cũng có một lần tụt, ở ô 75–100k.
- **Mạng 8 màn nhánh từ 4M (học từ 0 ở bước 4.001.792).** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) / $q$ ở các mốc:

  | Bước tổng | 4,5M | 5,5M | 6,5M | 8,0M | 9.998.336 |
  |---|---|---|---|---|---|
  | Bước riêng trên 1-4 | 96k | 216k | 350k | 507k | 702k |
  | Chạm cờ lúc học / $q$ | 0,19 / 0,84 | 0,70 / 0,95 | 0,74 / 0,96 | 0,85 / 0,98 | 0,97 / 1,01 |

  - **Lên nhanh dù tốc độ học đã thấp.** Trong 96k bước riêng đầu, $q$ đi 0,12 → 0,84 (luật ghi trước chỉ đòi ≥ 0,5). $q$ lớn hơn 1 ở cuối vì các lượt qua màn dừng sau x 2244 một chút.
  - Tính trên 100 lượt học gần nhất trong `episodes.csv`, 1-4 tới 0,8 lần đầu ở 6,82M bước tổng, sau 387k bước riêng (lượt 9 màn: 436k). Sau đó nó không xuống dưới 0,73, và ở chặng cuối không dưới 0,77: không có lần tụt sâu như ở lượt 9 màn.
  - Chạm cờ của mọi lượt học trong 8,0–9,0M là 0,85, trong 9,0–10M là 0,92.

## 4. Số chấm theo checkpoint

### Phép thử 1 (`runs/more-levels/probe1-gamma97`)

| Bước | 11.503.616 (cuối) |
|---|---|
| Bước riêng trên 1-4 | 139.352 |
| Chạm cờ /100 (seed 7) | 42 |
| Chạm cờ /100 (seed 11) | 49 |
| x trung bình (seed 7) | 1944 |
| x trung bình (seed 11) | 2008 |
| x xa nhất (200 lượt) | 2270 |
| Chạm cờ /20 (seed 2026) | chưa chấm |

- Gộp hai seed: 91/200 = 45,5%, cao hơn chạm cờ lúc học ở cuối lượt (33%).
- Theo quy ước của phép thử, chỉ checkpoint cuối được chấm. Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_1-4.json` và `100-seed11_011503616_1-4.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 1-4 | khoảng 526k (8,1% số bước tới đó) | khoảng 746k (7,5% của lượt) |
| Chạm cờ /100 (seed 7) | 75 | 93 |
| Chạm cờ /100 (seed 11) | 77 | 95 |
| Gộp 200 lượt | 152/200 = 76% | 188/200 = 94% |
| x trung bình (200 lượt) | 2188 | 2223 |
| x xa nhất (200 lượt) | 2265 | 2259 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,87 | 0,92 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 188/200 = 94%, vượt ngưỡng 0,8.** Hơn 6.501.888 36 lượt, với thêm khoảng 220k bước riêng. Lượt 8 màn không có 1-4, nên không có số để so.
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** Ở 6.501.888, 1-4 chấm thấp hơn lúc học 0,11 (0,76 so với 0,87); 4-1 và 6-1 cũng thấp hơn 0,10–0,13, nên lúc đó "đã thạo lúc học" chưa chắc vững khi chấm. Ở checkpoint cuối, 1-4 chấm cao hơn lúc học một chút (0,94 so với 0,92). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Theo luật của lượt, chỉ hai checkpoint này được chấm. Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_1-4.json`, `100-seed11_006501888_1-4.json` (6.501.888), `100-seed7_009999360_1-4.json` và `100-seed11_009999360_1-4.json` (checkpoint cuối).

### Mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`)

| Bước | 4.001.792 (điểm xuất phát, lượt 8 màn cũ) | 9.998.336 (cuối) |
|---|---|---|
| Bước riêng trên 1-4 | 0 | 701.836 (11,7% số bước của nhánh) |
| Chạm cờ /100 (seed 7) | 0 | 95 |
| Chạm cờ /100 (seed 11) | 0 | 98 |
| Gộp 200 lượt | 0/200 | **193/200 = 96,5%** |
| x trung bình (200 lượt) | 268 | 2250 |
| x xa nhất (200 lượt) | 1354 | 2268 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0 ($q$ 0,12) | 0,97 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 193/200 = 96,5%, vượt ngưỡng 0,8**, khoảng tin cậy 95% 93,0–98,3% (Wilson). Cao hơn checkpoint cuối của lượt 9 màn (188/200, khoảng 746k bước riêng) với ít bước riêng hơn. Dự đoán ghi trước là P(≥ 0,8) khoảng 0,85.
- **Cả mạng: 8/8 màn ≥ 0,8 khi chấm**, mạng đầu tiên của nhóm qua cả 8 màn của nó: 1-1 0,985; 3-1 0,87; 3-2 0,955; 4-1 0,98; 5-1 0,91; 5-2 0,835; 6-1 0,99; 1-4 0,965. Mạng 8 màn cũ được 6/8 (có 2-1 thay cho 1-4), lượt 9 màn 6/9.
- **Điểm chấm so với chạm cờ lúc học:** 0,965 so với 0,97. Trung bình trên 8 màn của nhánh, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,021).
- **Chỗ hỏng khi chấm** (7 lượt trên 200): 5 lượt ở vùng Bowser trên cầu (4 lượt ở đúng x 2163, 1 lượt ở x 2219), 1 lượt ở vùng thanh lửa quay (x 1992), 1 lượt ở x 551. Vùng chết lúc học ở Mục 5.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`, seed chấm 2026 và 1–9) chưa chạy: theo quy trình nó chạy sau một kết quả tốt; đang chờ Dũng duyệt.
- Tệp ở `runs/more-levels/eight-from-old-4m/eval/100-seed7_009998336_1-4.json` và `100-seed11_009998336_1-4.json`; điểm xuất phát ở `runs/8-levels/from-scratch-10m/eval/ckpt-4m/`.

## 5. Mario hỏng ở đâu

### Bản đồ

Theo bản đồ vẽ bằng `fly_map` của `experiments/level_map.py` (`docs/more-levels.md`, Mục 3), 1-4 là màn ngắn, có hố dung nham, thanh lửa quay, và Bowser ở cuối. Đánh giá trước khi chạy: chưa biết chi phí; 1-4 được chọn làm đại diện cho nhóm năm màn lâu đài.

### Vùng chết lúc học (phép thử 1)

Tỉ lệ chết $d_z$ của một vùng 256 điểm ảnh bằng số lượt học chết trong vùng chia số lượt tới vùng. Bảng so 1/3 đầu với 1/3 cuối của phép thử (`docs/more-levels.md`, Mục 5).

| Vùng x | $d_z$, 1/3 đầu → 1/3 cuối | Lượt tới vùng ở 1/3 cuối | Trên bản đồ |
|---|---|---|---|
| 1792–2047 | 0,39 → 0,30 | 164 | thanh lửa quay |
| 2048–2303 | 0,59 → 0,25 | 115 | Bowser trên cầu |

- Tích xác suất sống qua mọi vùng, $\prod(1-d_z)$, tăng từ 0,03 lên 0,38. Cả hai vùng nguy nhất đang giảm nhanh.
- Chưa có lý do kết thúc và chỗ kết thúc theo lượt khi chấm (chưa chạy `experiments/death_look.py` trên phép thử này); chưa xem khung hình.

### Vùng chết lúc học (mạng 8 màn nhánh từ 4M)

Cùng cách tính $d_z$ như trên, theo từng chặng của nhánh (`episodes.csv`):

| Vùng x | 4,0–4,5M | 4,5–5,5M | 5,5–6,5M | 6,5–8,0M | 8,0–10M | Trên bản đồ |
|---|---|---|---|---|---|---|
| 1792–2047 | 0,24 | 0,06 | 0,01 | 0,02 | 0,01 | thanh lửa quay |
| 2048–2303 | 0,80 | 0,25 | 0,27 | 0,12 | **0,07** | Bowser trên cầu |
| Chạm cờ mọi lượt học | 0,07 | 0,63 | 0,69 | 0,80 | 0,88 | |

- **Bowser trên cầu là chỗ chết chính suốt nhánh.** Từ 4,5M nó chiếm phần lớn số lượt học chết. Nó đứng ở 0,25–0,27 qua hai chặng (4,5–6,5M), rồi mới giảm còn 0,07 ở chặng cuối.
- Ở chặng đầu, các vùng trước đó cũng giết nhiều: hố dung nham đầu (x 0–255) 0,17, x 1280–1791 0,14–0,18. Từ 4,5M mọi vùng ngoài Bowser đều ≤ 0,06.
- Khi chấm checkpoint cuối, 5/7 lượt hỏng cũng ở vùng Bowser (Mục 4). Chưa xem khung hình nên chưa biết Mario chết vì lửa, vì chạm Bowser hay rơi khỏi cầu.

## 6. Mạng không học 1-4 thì chơi 1-4 thế nào

Số lấy từ `runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/unseen-levels.md`.

| Mạng | Chạm cờ ở 1-4 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 233 | 234 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | chưa chấm | – | – |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 232 | 232 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 494 | 561 |
| Một mạng 8 màn (`runs/8-levels/from-scratch-10m`, bước 9.998.336; điểm xuất phát của phép thử 1) | 0/20 | 232 | 236 |

Không mạng nào chạm cờ ở 1-4 khi chưa học màn này. Mạng 8 màn dừng ở x 192–255 trong cả 20 lượt, tức ở hố dung nham đầu tiên (`docs/more-levels.md`, Mục 3).

## 7. Chi phí ước tính và quyết định

Chi phí của một màn là số bước riêng tới khi chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) vượt 0,8. Hai cách ước tính, theo `docs/more-levels.md`, Mục 5:

| Cách ước tính | Tổng bước riêng tới 0,8 |
|---|---|
| Luật $\ln c = 15{,}30 - 3{,}96\,q_{150}$, nhân hệ số sửa 3,57 đo ở 2-3 | 0,59M |
| Kéo dài luật chết theo số lần tới vùng (α ≈ 1–1,4; $-\ln\prod(1-d_z)$ phải giảm về 0,22) | 0,4–0,6M |

- **1-4 là màn mới rẻ nhất: còn khoảng 0,3–0,45M bước riêng.**
- **Quyết định.** Muốn nhiều màn nhất thì lấy màn rẻ trước (bài cái túi đếm số màn, `docs/more-levels.md`, Mục 2), nên 1-4 là màn thêm đầu tiên. Phương án khuyên chạy trong trần 10M (Mục 6 của tài liệu đó, sửa 30/11/2026) tách nhánh từ bước 2.002.944 của lượt 8 màn và học 7 màn cũ cùng 1-4, bỏ 2-1; dự đoán 1-4 tới 0,8 lúc học trước bước 6M. Lượt này không chạy: Dũng chọn lượt 9 màn học từ đầu thay cho nó (ý tiếp theo).
- **Lượt 9 màn đo được chi phí thật (30/11/2026).** Dũng đề xuất chạy 9 màn từ đầu thay cho cách tách nhánh ở 2M (`docs/more-levels.md`, Mục 7). Ở lượt đó $q_{150}$ = 0,87, luật $\ln c = 15{,}30 - 3{,}96\,q_{150}$ (không nhân hệ số sửa) đoán 0,14M bước riêng. Thật: 1-4 tới 0,8 lúc học ở 436k bước riêng (4,87M bước tổng), trong khoảng 0,4–0,6M của bảng trên. Khi chấm checkpoint 6.501.888, 1-4 chỉ được 152/200 = 76%; ở checkpoint cuối 9.999.360, với khoảng 746k bước riêng, nó được 188/200 = 94% (Mục 4).
- **Mạng 8 màn nhánh từ 4M đo lần thứ hai (1/12/2026).** Lần này 1-4 được thêm vào một mạng đã học 4M bước trên 7 màn khác, khi tốc độ học đã còn 1,2e-4. Nó tới 0,8 lúc học sau 387k bước riêng (100 lượt học gần nhất, `episodes.csv`), ngay dưới khoảng 0,4–0,6M của bảng trên và gần lượt 9 màn (436k). Chấm checkpoint cuối, sau 702k bước riêng: 193/200 = 96,5%. Luật ghi trước ở 4,5M để bắt việc 1-4 chen vào làm các màn chung tụt không báo: chỉ 5-1 thấp hơn lượt cũ quá 0,15, trong khi luật cần ít nhất hai màn (`docs/more-levels.md`, Mục 11.6 và 11.8).

## 8. Điều chưa biết

- Vì sao 1-4 lên nhanh hơn hẳn dự đoán ($q$ 0,83 so với 0,25–0,50), và vì sao $q$ tụt ở ô 75–100k.
- Các màn lâu đài khác (2-4, 5-4, 6-4) có rẻ như 1-4 không. Màn lâu đài thứ hai của phép thử, 3-4, gặp một bức tường không qua được (`report-3-4.md`), nên một màn chưa nói được cho cả nhóm.
- Hai ước tính chi phí đều ngoại suy từ 139 nghìn bước riêng; chưa có lượt nào học 1-4 tới 0,8. (Đúng tới 29/11/2026; lượt 9 màn đã tới 0,8 lúc học ở 436k bước riêng, Mục 3 và Mục 7.)
- Vì sao ở lượt 9 màn 1-4 đã qua 0,8 lúc học (0,87 ở 6.501.888) mà khi chấm chỉ được 76%, và vì sao chạm cờ lúc học dao động mạnh (tụt về 0,28 ở 3,5M bước tổng). Chạy tiếp tới 9.999.360 thì điểm chấm qua 0,8: 188/200 = 94%, chạm cờ lúc học 0,92. Ở mạng 8 màn nhánh từ 4M, sau khi tới 0,8 lúc học, 1-4 không xuống dưới 0,73, và điểm chấm cuối (0,965) gần bằng chạm cờ lúc học (0,97).
- Chưa có mạng chỉ học 1-4, nên chưa so được học chung với học riêng.
- Chưa chấm theo lệnh của đề (20 lượt, seed 2026); chưa có lý do kết thúc khi chấm. Phép thử 20 lượt với 10 seed chấm cho mạng 8 màn nhánh từ 4M đang chờ Dũng duyệt.
- Vì sao Bowser trên cầu đứng ở tỉ lệ chết 0,25–0,27 lúc học suốt 4,5–6,5M ở mạng 8 màn nhánh từ 4M rồi mới giảm (Mục 5); chưa xem khung hình.
- Mọi kết quả mới có một seed huấn luyện.

Kế hoạch các lượt nhiều màn ở `docs/more-levels.md`; các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 9. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 29/11/2026 | Tạo báo cáo từ phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; chỉ chấm checkpoint cuối 11.503.616): 91/200 lượt chạm cờ sau 139.352 bước riêng, chi phí còn lại ước tính 0,3–0,45M bước riêng. |
| 30/11/2026 | Sửa quyết định ở Mục 7 theo trần 10M bước của nhóm (phép thử 1 quá trần, chỉ là phép đo): lượt tiếp tách từ bước 2.002.944 của lượt 8 màn. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 1-4 được 152/200 = 76% (seed 7: 75, seed 11: 77), tốt hơn phép thử 1 (91/200) nhưng chưa vượt ngưỡng; chạm cờ lúc học 0,87, tới 0,8 lúc học ở 436k bước riêng. Đầu báo cáo, Mục 1, 2, 3, 4, 7 và 8. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 1-4 được 188/200 = 94% (seed 7: 93, seed 11: 95), vượt ngưỡng khi chấm, kết quả tốt nhất hiện có; chạm cờ lúc học 0,92; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Sửa câu "chờ Dũng duyệt" về lượt tách nhánh ở Mục 7. Đầu báo cáo, Mục 1, 2, 3, 4, 7 và 8. |
| 1/12/2026 | Thêm mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`: nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, chưa từng học 1-4, thay 2-1 bằng 1-4, học tới 9.998.336; chỉ chấm checkpoint cuối): 1-4 học từ 0 lên 193/200 = 96,5% (seed 7: 95, seed 11: 98) với 701.836 bước riêng, **kết quả tốt nhất hiện có**; tới 0,8 lúc học ở 387k bước riêng; chạm cờ lúc học cuối lượt 0,97; cả mạng 8/8 màn ≥ 0,8. Thêm vùng chết lúc học theo chặng (Bowser trên cầu 0,80 → 0,07) và chỗ hỏng khi chấm (5/7 lượt ở vùng Bowser). Phép thử 20 lượt với 10 seed chấm chờ Dũng duyệt. Đầu báo cáo, Mục 1, 2, 3, 4, 5, 7 và 8. |
