# Báo cáo màn 7-1

Cập nhật lần cuối: 30/11/2026. Màn 7-1 có hai lượt huấn luyện. Lượt đầu là **phép thử 1** (`runs/more-levels/probe1-gamma97`), một mạng học chung 14 màn trong 1.505.280 bước, nối tiếp checkpoint cuối 9.998.336 của mạng 8 màn. Chỉ checkpoint cuối (bước 11.503.616) được chấm: 100 lượt seed 7 và 100 lượt seed 11. Thiết kế, dự đoán ghi trước và kết quả đủ của phép thử ở `docs/more-levels.md`, Mục 3–6. Lượt thứ hai là **lượt 9 màn** (`runs/more-levels/nine-from-scratch`), một mạng học chung 9 màn từ đầu, học theo chặng tới bước 9.999.360 (trần 10M). Hai checkpoint được chấm, mỗi checkpoint cũng 100 lượt seed 7 và 100 lượt seed 11: checkpoint 6.501.888 (lúc lượt tạm dừng chờ quyết) và checkpoint cuối 9.999.360 (`docs/more-levels.md`, Mục 7 và Mục 8).

Quy ước: **bước** là bước tác tử; **bước riêng** của một màn là số bước tác tử chơi màn đó. **Số chấm** là kết quả của `evaluate.py` (ở đây 100 lượt seed 7 và 100 lượt seed 11; 20 lượt seed 2026 là đúng lệnh chấm của đề). **Chạm cờ lúc học** là tỉ lệ chạm cờ của các lượt huấn luyện (100 lượt gần nhất trong `progress.csv`, hoặc mọi lượt trong `episodes.csv`); nó có thể lệch số chấm hơn 10 điểm. $q$ là x trung bình lúc học chia x của cờ. Cờ của 7-1 ở x = 2857; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 100 lượt, seed 11 | 20 lượt, seed 2026 |
|---|---|---|---|---|
| Một mạng 14 màn (phép thử 1) | `runs/more-levels/probe1-gamma97`, bước 11.503.616 | 3/100 | 2/100 | chưa chấm |
| Một mạng 9 màn học từ đầu (lượt 9 màn, lúc tạm dừng) | `runs/more-levels/nine-from-scratch`, bước 6.501.888 | 30/100 | 27/100 | chưa chấm |
| Một mạng 9 màn học từ đầu (lượt 9 màn, checkpoint cuối) | `runs/more-levels/nine-from-scratch`, bước 9.999.360 | 43/100 | 46/100 | chưa chấm |

Gộp hai seed: checkpoint cuối của lượt 9 màn được 89/200 = 44,5%, x trung bình 2357; checkpoint 6.501.888 được 57/200 = 28,5%, x trung bình 2276; phép thử 1 được 5/200 = 2,5%, x trung bình 1482. Kết quả tốt nhất hiện có là checkpoint cuối của lượt 9 màn, nhưng màn 7-1 vẫn chưa vượt ngưỡng 0,8, còn xa (chạm cờ lúc học ở cuối lượt 0,43). Trước phép thử, mạng 8 màn (chưa học 7-1) được 0/20 và dừng trung bình ở x 409 (Mục 6). Màn 7-1 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

## 2. Các lượt chạy có huấn luyện 7-1

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 7-1 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/more-levels/probe1-gamma97` (phép thử 1; seed 1, GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 153.463 | luật KL (mục tiêu 0,02), trần 4e-4 giảm về 0 | 2% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; seed 1, GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 1.482k (14,8%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 43% (làm mượt 9 dòng) |

- 14 màn là 8 màn của lượt 8 màn (1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1) và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`); 7-1 nhận 10,2% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; lý do từng thông số ở `docs/more-levels.md`, Mục 4.
- Mạng xuất phát chưa từng chơi 7-1. Trong phép thử có 1.127 lượt học trên 7-1, 15 lượt trong số đó chạm cờ (`episodes.csv`).
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 7-1 nhận 14,8% số bước (13,6% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%. 7-1 nhận 19–25% số bước của mỗi chặng.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác, kể cả 7-1, 5–6%.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.

## 3. Đường cong học

Chưa có hình. Bảng dưới ghi $q$ / chạm cờ lúc học theo bước riêng, mỗi ô 25 nghìn bước riêng, tính từ `episodes.csv`. Bốn ô 0–25k, 50–75k, 100–125k và 125–150k trùng bảng ở `docs/more-levels.md`, Mục 5.

| Bước riêng | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–150k |
|---|---|---|---|---|---|---|
| $q$ / chạm cờ lúc học | 0,33 / 0 | 0,42 / 0,01 | 0,43 / 0,01 | 0,45 / 0,03 | 0,49 / 0,02 | 0,49 / 0,01 |

- **$q$ lên chậm và đều, nhưng gần như chưa chạm cờ.** $q$ đi từ 0,33 lên 0,49; chạm cờ lúc học chỉ 0,01–0,03. Dốc $q$ ở nửa sau là +0,07 mỗi 100 nghìn bước riêng (`docs/more-levels.md`, Mục 5).
- **Dự đoán ghi trước đúng về $q$, sai về chi phí.** Dự đoán là $q_{150}$ 0,40–0,55 (chi phí đoán 0,5–0,9M, màn mới rẻ nhất); thật $q_{150}$ = 0,51. Sau khi nhân hệ số sửa đo ở 2-3, 7-1 không còn là màn rẻ nhất (Mục 7).
- **Lượt 9 màn (học từ đầu, tới 9.999.360).** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,00; 2,5M 0,01; 3,0M 0,06; 3,5M 0,08; 4,0M 0,07; 4,5M 0,10; 5,0M 0,18; 5,5M 0,17; 6,0M 0,17; 6,5M 0,23; 7,25M 0,34; 8,0M 0,48; 9,0M 0,39; 9.999.360 0,43. Lên chậm, chưa tới 0,8 sau khoảng 1.482k bước riêng.
- Ở lượt 9 màn, $q_{150}$ = 0,35, thấp hơn phép thử 1 (0,51), nơi mạng xuất phát đã học 8 màn.

## 4. Số chấm theo checkpoint

### Phép thử 1 (`runs/more-levels/probe1-gamma97`)

| Bước | 11.503.616 (cuối) |
|---|---|
| Bước riêng trên 7-1 | 153.463 |
| Chạm cờ /100 (seed 7) | 3 |
| Chạm cờ /100 (seed 11) | 2 |
| x trung bình (seed 7) | 1465 |
| x trung bình (seed 11) | 1499 |
| x xa nhất (200 lượt) | 2857 |
| Chạm cờ /20 (seed 2026) | chưa chấm |

- Gộp hai seed: 5/200 = 2,5%; chạm cờ lúc học ở cuối lượt là 2%.
- Theo quy ước của phép thử, chỉ checkpoint cuối được chấm. Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_7-1.json` và `100-seed11_011503616_7-1.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 7-1 | khoảng 886k (13,6% số bước tới đó) | khoảng 1.482k (14,8% của lượt) |
| Chạm cờ /100 (seed 7) | 30 | 43 |
| Chạm cờ /100 (seed 11) | 27 | 46 |
| Gộp 200 lượt | 57/200 = 28,5% | 89/200 = 44,5% |
| x trung bình (200 lượt) | 2276 | 2357 |
| x xa nhất (200 lượt) | 2857 | 2857 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,23 | 0,43 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 89/200 = 44,5%, chưa vượt ngưỡng 0,8.** Hơn 6.501.888 32 lượt. Lượt 8 màn không có 7-1, nên không có số để so.
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** 7-1 chấm cao hơn lúc học ở cả hai checkpoint (0,285 so với 0,23; 0,445 so với 0,43). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- **Chỗ hỏng ở checkpoint cuối** (111 lượt hỏng trên 200, vùng 256 điểm ảnh): x 2048–2303 36 lượt, x 1280–1535 27 lượt, x 2560–2815 23 lượt. Đây cũng là ba vùng nguy nhất lúc học ở phép thử 1 (Mục 5).
- **Lúc học, vùng 2048–2303 và 2560–2815 giảm ở 7,25–8,0M rồi đứng yên.** Tỉ lệ chết lúc học $d_z$ ở 6,5–7,25M / 7,25–8,0M / 8,0–9,0M / 9,0–10,0M bước tổng: vùng 2048–2303 0,36 / 0,27 / 0,30 / 0,29; vùng 2560–2815 0,29 / 0,17 / 0,20 / 0,21.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Theo luật của lượt, chỉ hai checkpoint này được chấm. Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_7-1.json`, `100-seed11_006501888_7-1.json` (6.501.888), `100-seed7_009999360_7-1.json` và `100-seed11_009999360_7-1.json` (checkpoint cuối).

## 5. Mario hỏng ở đâu

### Bản đồ

Theo bản đồ vẽ bằng `fly_map` của `experiments/level_map.py` (`docs/more-levels.md`, Mục 3), 7-1 là màn mặt đất có súng đạn Bill, rùa bay, một hố, và một Búa Bro gần bậc thang cuối. Đánh giá trước khi chạy: rẻ nhất trong nhóm mặt đất, giống 5-1.

### Vùng chết lúc học (phép thử 1)

Tỉ lệ chết $d_z$ của một vùng 256 điểm ảnh bằng số lượt học chết trong vùng chia số lượt tới vùng. Bảng so 1/3 đầu với 1/3 cuối của phép thử (`docs/more-levels.md`, Mục 5).

| Vùng x | $d_z$, 1/3 đầu → 1/3 cuối | Lượt tới vùng ở 1/3 cuối |
|---|---|---|
| 1280–1535 | 0,40 → 0,34 | 178 |
| 2048–2303 | 0,76 → 0,64 | 59 |
| 2560–2815 | 0,80 → 0,59 | 17 |

- Tích xác suất sống qua mọi vùng, $\prod(1-d_z)$, đi từ 0 lên 0,02.
- Trên bản đồ, các chỗ chết là súng đạn Bill, hố, cây ăn thịt và rùa bay. Nhiều vùng cùng vừa khó, và vùng nào cũng đang giảm. Chưa gán từng vùng với một vật cản cụ thể.
- Chưa có lý do kết thúc và chỗ kết thúc theo lượt khi chấm (chưa chạy `experiments/death_look.py` trên phép thử này); chưa xem khung hình.

## 6. Mạng không học 7-1 thì chơi 7-1 thế nào

Số lấy từ `runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/unseen-levels.md`.

| Mạng | Chạm cờ ở 7-1 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 559 | 882 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | 0/20 | 524 | 985 |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 514 | 817 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 443 | 1216 |
| Một mạng 8 màn (`runs/8-levels/from-scratch-10m`, bước 9.998.336; điểm xuất phát của phép thử 1) | 0/20 | 409 | 722 |

Không mạng nào chạm cờ ở 7-1 khi chưa học màn này. Mạng 8 màn dừng ở x 320–447 trong 19/20 lượt (`docs/more-levels.md`, Mục 3).

## 7. Chi phí ước tính và quyết định

Chi phí của một màn là số bước riêng tới khi chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) vượt 0,8. Hai cách ước tính, theo `docs/more-levels.md`, Mục 5:

| Cách ước tính | Tổng bước riêng tới 0,8 |
|---|---|
| Luật $\ln c = 15{,}30 - 3{,}96\,q_{150}$, nhân hệ số sửa 3,57 đo ở 2-3 | 2,1M |
| Kéo dài luật chết theo số lần tới vùng (α ≈ 1–1,4) | 1,2–2,7M |

- **7-1 thuộc nhóm chi phí trung bình**, đắt hơn 1-4 (0,59M) và phần còn lại của 2-1 (0,45–0,95M).
- **Quyết định.** 7-1 xếp sau 1-4, cùng nhóm chi phí với 2-1 và 2-3. Với trần 10M bước của nhóm (`docs/more-levels.md`, Mục 6, sửa 30/11/2026), lượt tiếp tách nhánh từ bước 2.002.944 và chỉ còn khoảng 8M bước. Phát lại luật chia bước cho thấy: thêm 7-1 vào 7 màn cũ và 1-4 thì được 9 màn nếu 7-1 tốn khoảng 1,2M bước riêng, còn với 2,0–2,7M thì chỉ được 7 màn. Vì thế 7-1 không nằm trong phương án khuyên chạy.
- **Lượt 9 màn vẫn học 7-1 (30/11/2026).** Dũng đề xuất chạy 9 màn từ đầu và thay 2-1 bằng 7-1 (`docs/more-levels.md`, Mục 7). Lý do ghi ở đó: với γ 0,9, 2-1 có bức tường không qua được, còn 7-1 thì không.
- **Chi phí đo ở lượt 9 màn cao hơn luật.** $q_{150}$ = 0,35; luật $\ln c = 15{,}30 - 3{,}96\,q_{150}$ (không nhân hệ số sửa) đoán 1,08M bước riêng. Để đường logistic đi qua 0,23 ở 886k bước riêng thì chi phí phải khoảng 1,53M, cao hơn luật 42%. Số này vẫn nằm trong khoảng 1,2–2,7M ở bảng trên.
- **Dự đoán trước chặng 3 sai.** Trước chặng 3 (4.004.352 → 6.501.888), dự đoán chạm cờ lúc học của 7-1 ở 6,5M là 0,47–0,58; thật 0,23.
- **Chạy tới 9.999.360 (30/11/2026): chi phí thật lớn hơn 1,48M bước riêng.** 7-1 nhận 1.482k bước riêng mà chạm cờ lúc học mới 0,43 ở cuối lượt. Dự đoán ghi trước của phương án A cho 9.999.360 là 0,83–0,84 (`docs/more-levels.md`, Mục 8.6): sai. Ước tính 1,53M ở trên có lẽ quá thấp.

## 8. Điều chưa biết

- Chi phí thật của 7-1: khoảng ước tính rộng (1,2–2,7M). Hệ số sửa 3,57 đo ở 2-3, màn có vùng α < 1; nhân cho 7-1 có lẽ là bi quan.
- Lượt 9 màn cho ước tính khoảng 1,53M bước riêng, nhưng số này ngoại suy từ một đường học mới chạm cờ 0,23 lúc học. Chạy tiếp tới 9.999.360 thì 7-1 chỉ lên 0,43 lúc học và 89/200 khi chấm (Mục 4 và Mục 7), nên chi phí thật vẫn chưa biết, chỉ biết lớn hơn 1,48M.
- Vì sao tỉ lệ chết lúc học ở vùng x 2048–2303 và 2560–2815 đứng yên từ 7,25M bước tổng (0,27–0,30 và 0,17–0,21). Chưa gán hai vùng này với vật cản cụ thể.
- Vùng nào giữ lại phần lớn số lượt: tích xác suất sống mới 0,02, và chưa gán vùng với vật cản.
- Chưa có mạng chỉ học 7-1, nên chưa so được học chung với học riêng.
- Chưa chấm theo lệnh của đề (20 lượt, seed 2026); chưa có lý do kết thúc khi chấm.
- Mọi kết quả mới có một seed huấn luyện.

Kế hoạch các lượt nhiều màn ở `docs/more-levels.md`; các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 9. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 29/11/2026 | Tạo báo cáo từ phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; chỉ chấm checkpoint cuối 11.503.616): 5/200 lượt chạm cờ sau 153.463 bước riêng, chi phí ước tính 1,2–2,7M bước riêng. |
| 30/11/2026 | Sửa quyết định ở Mục 7 theo trần 10M bước của nhóm. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 7-1 được 57/200 = 28,5% (seed 7: 30, seed 11: 27), tốt hơn phép thử 1 (5/200) nhưng chưa vượt ngưỡng; chạm cờ lúc học 0,23, chi phí ước tính khoảng 1,53M bước riêng. Đầu báo cáo, Mục 1, 2, 3, 4, 7 và 8. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 7-1 được 89/200 = 44,5% (seed 7: 43, seed 11: 46), kết quả tốt nhất hiện có nhưng chưa vượt ngưỡng; chạm cờ lúc học 0,43 sau 1.482k bước riêng; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Thêm chỗ hỏng khi chấm và tỉ lệ chết lúc học của hai vùng chính. Đầu báo cáo, Mục 1, 2, 3, 4, 7 và 8. |
