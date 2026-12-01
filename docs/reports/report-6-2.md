# Báo cáo màn 6-2

Cập nhật lần cuối: 29/11/2026. Màn 6-2 mới có một lượt huấn luyện: **phép thử 1** (`runs/more-levels/probe1-gamma97`), một mạng học chung 14 màn trong 1.505.280 bước, nối tiếp checkpoint cuối 9.998.336 của mạng 8 màn. Chỉ checkpoint cuối (bước 11.503.616) được chấm: 100 lượt seed 7 và 100 lượt seed 11. Thiết kế, dự đoán ghi trước và kết quả đủ của phép thử ở `docs/more-levels.md`, Mục 3–6.

Quy ước: **bước** là bước tác tử; **bước riêng** của một màn là số bước tác tử chơi màn đó. **Số chấm** là kết quả của `evaluate.py` (ở đây 100 lượt seed 7 và 100 lượt seed 11; 20 lượt seed 2026 là đúng lệnh chấm của đề). **Chạm cờ lúc học** là tỉ lệ chạm cờ của các lượt huấn luyện (100 lượt gần nhất trong `progress.csv`, hoặc mọi lượt trong `episodes.csv`); nó có thể lệch số chấm hơn 10 điểm. $q$ là x trung bình lúc học chia x của cờ. Cờ của 6-2 ở x = 3449; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 100 lượt, seed 11 | 20 lượt, seed 2026 |
|---|---|---|---|---|
| Một mạng 14 màn (phép thử 1) | `runs/more-levels/probe1-gamma97`, bước 11.503.616 | 0/100 | 0/100 | chưa chấm |

Gộp hai seed: 0/200, x trung bình 1462. Màn 6-2 chưa vượt ngưỡng 0,8. Trước phép thử, mạng 8 màn (chưa học 6-2) được 0/20 và dừng trung bình ở x 356 (Mục 6). Màn 6-2 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

## 2. Các lượt chạy có huấn luyện 6-2

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 6-2 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/more-levels/probe1-gamma97` (phép thử 1; seed 1, GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 159.493 | luật KL (mục tiêu 0,02), trần 4e-4 giảm về 0 | 0% |

- 14 màn là 8 màn của lượt 8 màn (1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1) và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`); 6-2 nhận 10,6% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; lý do từng thông số ở `docs/more-levels.md`, Mục 4.
- Mạng xuất phát chưa từng chơi 6-2. Trong phép thử có 776 lượt học trên 6-2, không lượt nào chạm cờ (`episodes.csv`).

## 3. Đường cong học

Chưa có hình. Bảng dưới ghi $q$ / chạm cờ lúc học theo bước riêng, mỗi ô 25 nghìn bước riêng, tính từ `episodes.csv`. Bốn ô 0–25k, 50–75k, 100–125k và 125–150k trùng bảng ở `docs/more-levels.md`, Mục 5.

| Bước riêng | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–150k |
|---|---|---|---|---|---|---|
| $q$ / chạm cờ lúc học | 0,22 / 0 | 0,31 / 0 | 0,33 / 0 | 0,37 / 0 | 0,37 / 0 | 0,40 / 0 |

- **$q$ lên chậm nhất trong các màn mới còn đi lên.** Dốc $q$ ở nửa sau là +0,04 mỗi 100 nghìn bước riêng, thấp nhất trong sáu màn mới trừ 3-4 (dốc âm) (`docs/more-levels.md`, Mục 5).
- **Dự đoán ghi trước đúng về $q$.** Dự đoán là $q_{150}$ 0,30–0,45 (chi phí đoán 0,7–1,35M); thật $q_{150}$ = 0,40.

## 4. Số chấm theo checkpoint

### Phép thử 1 (`runs/more-levels/probe1-gamma97`)

| Bước | 11.503.616 (cuối) |
|---|---|
| Bước riêng trên 6-2 | 159.493 |
| Chạm cờ /100 (seed 7) | 0 |
| Chạm cờ /100 (seed 11) | 0 |
| x trung bình (seed 7) | 1487 |
| x trung bình (seed 11) | 1436 |
| x xa nhất (200 lượt) | 3256 |
| Chạm cờ /20 (seed 2026) | chưa chấm |

- Theo quy ước của phép thử, chỉ checkpoint cuối được chấm. Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_6-2.json` và `100-seed11_011503616_6-2.json`.

## 5. Mario hỏng ở đâu

### Bản đồ

Theo bản đồ vẽ bằng `fly_map` của `experiments/level_map.py` (`docs/more-levels.md`, Mục 3), 6-2 là màn mặt đất có khoảng 20 ống có cây ăn thịt, ba hố, và bậc thang cuối. Đánh giá trước khi chạy: chi phí trung bình, vì ống có cây ăn thịt là loại vùng có α 0,88 ở 4-1.

### Vùng chết lúc học (phép thử 1)

Tỉ lệ chết $d_z$ của một vùng 256 điểm ảnh bằng số lượt học chết trong vùng chia số lượt tới vùng. Bảng so 1/3 đầu với 1/3 cuối của phép thử (`docs/more-levels.md`, Mục 5).

| Vùng x | $d_z$, 1/3 đầu → 1/3 cuối | Lượt tới vùng ở 1/3 cuối |
|---|---|---|
| 1280–1535 | 0,88 → 0,71 | 162 |
| 1792–2047 | 0,75 → 0,67 | 18 |

- Tích xác suất sống qua mọi vùng, $\prod(1-d_z)$, là 0 ở cả hai đoạn.
- Trên bản đồ, hai vùng này là dãy ống có cây ăn thịt; vùng 1280–1535 có cột ống cao ở x ≈ 1400.
- Chưa có lý do kết thúc và chỗ kết thúc theo lượt khi chấm (chưa chạy `experiments/death_look.py` trên phép thử này); chưa xem khung hình.

## 6. Mạng không học 6-2 thì chơi 6-2 thế nào

Số lấy từ `runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/unseen-levels.md`.

| Mạng | Chạm cờ ở 6-2 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 318 | 448 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | 0/20 | 686 | 1278 |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 296 | 302 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 295 | 305 |
| Một mạng 8 màn (`runs/8-levels/from-scratch-10m`, bước 9.998.336; điểm xuất phát của phép thử 1) | 0/20 | 356 | 448 |

Không mạng nào chạm cờ ở 6-2 khi chưa học màn này. Mạng 8 màn dừng ở x 256–319 trong 12/20 lượt (`docs/more-levels.md`, Mục 3).

## 7. Chi phí ước tính và quyết định

Chi phí của một màn là số bước riêng tới khi chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) vượt 0,8. Theo `docs/more-levels.md`, Mục 5:

| Cách ước tính | Tổng bước riêng tới 0,8 |
|---|---|
| Luật $\ln c = 15{,}30 - 3{,}96\,q_{150}$, nhân hệ số sửa 3,57 đo ở 2-3 | 3,2M |
| Kéo dài luật chết theo số lần tới vùng | chưa có ước tính |

- **6-2 là một trong hai màn mới đắt nhất** (cùng 8-1), và có dốc $q$ thấp nhất.
- **Quyết định.** 6-2 xếp cuối cùng với 8-1. Với trần 10M bước của nhóm (`docs/more-levels.md`, Mục 6, sửa 30/11/2026), không còn chỗ cho hai màn này: tách nhánh từ bước 2.002.944 chỉ còn khoảng 8M bước, vừa đủ cho 7 màn cũ và 1-4.

## 8. Điều chưa biết

- Chi phí thật của 6-2: mới có một ước tính (3,2M), dựa trên hệ số sửa đo ở 2-3, có lẽ bi quan.
- Vì sao $q$ gần như đứng yên dù dãy ống có cây ăn thịt là loại vùng 4-1 đã học được.
- Chưa có mạng chỉ học 6-2, nên chưa so được học chung với học riêng.
- Chưa chấm theo lệnh của đề (20 lượt, seed 2026); chưa có lý do kết thúc khi chấm.
- Mọi kết quả mới có một seed huấn luyện.

Kế hoạch các lượt nhiều màn ở `docs/more-levels.md`; các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 9. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 29/11/2026 | Tạo báo cáo từ phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; chỉ chấm checkpoint cuối 11.503.616): 0/200 lượt chạm cờ sau 159.493 bước riêng, chi phí ước tính 3,2M bước riêng, xếp cuối. |
| 30/11/2026 | Sửa quyết định ở Mục 7 theo trần 10M bước của nhóm. |
