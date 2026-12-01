# Báo cáo màn 8-1

Cập nhật lần cuối: 29/11/2026. Màn 8-1 mới có một lượt huấn luyện: **phép thử 1** (`runs/more-levels/probe1-gamma97`), một mạng học chung 14 màn trong 1.505.280 bước, nối tiếp checkpoint cuối 9.998.336 của mạng 8 màn. Chỉ checkpoint cuối (bước 11.503.616) được chấm: 100 lượt seed 7 và 100 lượt seed 11. Thiết kế, dự đoán ghi trước và kết quả đủ của phép thử ở `docs/more-levels.md`, Mục 3–6.

Quy ước: **bước** là bước tác tử; **bước riêng** của một màn là số bước tác tử chơi màn đó. **Số chấm** là kết quả của `evaluate.py` (ở đây 100 lượt seed 7 và 100 lượt seed 11; 20 lượt seed 2026 là đúng lệnh chấm của đề). **Chạm cờ lúc học** là tỉ lệ chạm cờ của các lượt huấn luyện (100 lượt gần nhất trong `progress.csv`, hoặc mọi lượt trong `episodes.csv`); nó có thể lệch số chấm hơn 10 điểm. $q$ là x trung bình lúc học chia x của cờ. Cờ của 8-1 ở x = 6009; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 100 lượt, seed 11 | 20 lượt, seed 2026 |
|---|---|---|---|---|
| Một mạng 14 màn (phép thử 1) | `runs/more-levels/probe1-gamma97`, bước 11.503.616 | 0/100 | 0/100 | chưa chấm |

Gộp hai seed: 0/200, x trung bình 2395. Màn 8-1 chưa vượt ngưỡng 0,8. Trước phép thử, mạng 8 màn (chưa học 8-1) được 0/20 và dừng trung bình ở x 450 (Mục 6). Màn 8-1 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

## 2. Các lượt chạy có huấn luyện 8-1

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 8-1 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/more-levels/probe1-gamma97` (phép thử 1; seed 1, GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 152.741 | luật KL (mục tiêu 0,02), trần 4e-4 giảm về 0 | 0% |

- 14 màn là 8 màn của lượt 8 màn (1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1) và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`); 8-1 nhận 10,1% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; lý do từng thông số ở `docs/more-levels.md`, Mục 4.
- Mạng xuất phát chưa học 8-1. Lượt thử nối tiếp `runs/multi-level/restart-test` có màn 8-1 nhưng bị dừng sau 372.736 bước và checkpoint đã xóa. Trong phép thử 1 có 954 lượt học trên 8-1, không lượt nào chạm cờ (`episodes.csv`).

## 3. Đường cong học

Chưa có hình. Bảng dưới ghi $q$ / chạm cờ lúc học theo bước riêng, mỗi ô 25 nghìn bước riêng, tính từ `episodes.csv`. Bốn ô 0–25k, 50–75k, 100–125k và 125–150k trùng bảng ở `docs/more-levels.md`, Mục 5.

| Bước riêng | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–150k |
|---|---|---|---|---|---|---|
| $q$ / chạm cờ lúc học | 0,14 / 0 | 0,21 / 0 | 0,23 / 0 | 0,28 / 0 | 0,27 / 0 | 0,36 / 0 |

- **$q$ đi lên đều.** Dốc $q$ ở nửa sau là +0,13 mỗi 100 nghìn bước riêng (`docs/more-levels.md`, Mục 5). Vì màn dài gấp đôi, $q$ thấp không có nghĩa là Mario dừng sớm: x trung bình lúc học ở cuối lượt khoảng 2117.
- **Dự đoán ghi trước:** $q_{150}$ 0,20–0,30 (chi phí đoán 1,35–2,0M); thật $q_{150}$ = 0,36, cao hơn dự đoán.

## 4. Số chấm theo checkpoint

### Phép thử 1 (`runs/more-levels/probe1-gamma97`)

| Bước | 11.503.616 (cuối) |
|---|---|
| Bước riêng trên 8-1 | 152.741 |
| Chạm cờ /100 (seed 7) | 0 |
| Chạm cờ /100 (seed 11) | 0 |
| x trung bình (seed 7) | 2345 |
| x trung bình (seed 11) | 2445 |
| x xa nhất (200 lượt) | 3858 |
| Chạm cờ /20 (seed 2026) | chưa chấm |

- x xa nhất khi chấm (3858) là khoảng 64% chiều dài màn.
- Theo quy ước của phép thử, chỉ checkpoint cuối được chấm. Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_8-1.json` và `100-seed11_011503616_8-1.json`.

## 5. Mario hỏng ở đâu

### Bản đồ

Theo bản đồ vẽ bằng `fly_map` của `experiments/level_map.py` (`docs/more-levels.md`, Mục 3), 8-1 là màn mặt đất dài gần gấp đôi các màn khác, có hố, Goomba, rùa bay, cây ăn thịt. Đánh giá trước khi chạy: đắt vì dài.

### Vùng chết lúc học (phép thử 1)

Tỉ lệ chết $d_z$ của một vùng 256 điểm ảnh bằng số lượt học chết trong vùng chia số lượt tới vùng. Bảng so 1/3 đầu với 1/3 cuối của phép thử (`docs/more-levels.md`, Mục 5).

| Vùng x | $d_z$, 1/3 đầu → 1/3 cuối | Lượt tới vùng ở 1/3 cuối |
|---|---|---|
| 2048–2303 | 0,49 → 0,33 | 102 |
| 2560–2815 | 0,69 → 0,41 | 49 |
| 3584–3839 | 1,00 (1/3 cuối) | 23 |

- Tích xác suất sống qua mọi vùng, $\prod(1-d_z)$, là 0 ở cả hai đoạn. Lúc học, Mario mới thấy nửa đầu màn.
- Chưa có lý do kết thúc và chỗ kết thúc theo lượt khi chấm (chưa chạy `experiments/death_look.py` trên phép thử này); chưa xem khung hình.

## 6. Mạng không học 8-1 thì chơi 8-1 thế nào

Số lấy từ `runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/unseen-levels.md`.

| Mạng | Chạm cờ ở 8-1 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 401 | 1074 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | 0/20 | 461 | 1072 |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 256 | 546 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 507 | 938 |
| Một mạng 8 màn (`runs/8-levels/from-scratch-10m`, bước 9.998.336; điểm xuất phát của phép thử 1) | 0/20 | 450 | 1216 |

Không mạng nào chạm cờ ở 8-1 khi chưa học màn này. Mạng 8 màn dừng ở x 320–383 trong 10/20 lượt, xa nhất 1216 (`docs/more-levels.md`, Mục 3).

## 7. Chi phí ước tính và quyết định

Chi phí của một màn là số bước riêng tới khi chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) vượt 0,8. Theo `docs/more-levels.md`, Mục 5:

| Cách ước tính | Tổng bước riêng tới 0,8 |
|---|---|
| Luật $\ln c = 15{,}30 - 3{,}96\,q_{150}$, nhân hệ số sửa 3,57 đo ở 2-3 | 3,8M |
| Kéo dài luật chết theo số lần tới vùng | chưa có ước tính |

- **8-1 là màn đắt nhất trong các màn còn giữ**, vì dài.
- **Quyết định.** 8-1 xếp cuối cùng với 6-2. Với trần 10M bước của nhóm (`docs/more-levels.md`, Mục 6, sửa 30/11/2026), không còn chỗ cho hai màn này: tách nhánh từ bước 2.002.944 chỉ còn khoảng 8M bước, vừa đủ cho 7 màn cũ và 1-4.

## 8. Điều chưa biết

- Chi phí thật của 8-1: mới có một ước tính (3,8M), dựa trên hệ số sửa đo ở 2-3. Luật $q_{150}$ suy từ các màn có cờ ở x khoảng 3.000–3.600; chưa biết nó còn đúng cho màn có cờ ở x 6009.
- Nửa sau của màn (x > 3858) chưa lượt nào tới, nên chưa biết ở đó có chỗ chặn nào.
- Chưa có mạng chỉ học 8-1, nên chưa so được học chung với học riêng.
- Chưa chấm theo lệnh của đề (20 lượt, seed 2026); chưa có lý do kết thúc khi chấm.
- Mọi kết quả mới có một seed huấn luyện.

Kế hoạch các lượt nhiều màn ở `docs/more-levels.md`; các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 9. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 29/11/2026 | Tạo báo cáo từ phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; chỉ chấm checkpoint cuối 11.503.616): 0/200 lượt chạm cờ sau 152.741 bước riêng, chi phí ước tính 3,8M bước riêng, xếp cuối. |
| 30/11/2026 | Sửa quyết định ở Mục 7 theo trần 10M bước của nhóm. |
