# Báo cáo màn 3-4

Cập nhật lần cuối: 29/11/2026. Màn 3-4 mới có một lượt huấn luyện: **phép thử 1** (`runs/more-levels/probe1-gamma97`), một mạng học chung 14 màn trong 1.505.280 bước, nối tiếp checkpoint cuối 9.998.336 của mạng 8 màn. Chỉ checkpoint cuối (bước 11.503.616) được chấm: 100 lượt seed 7 và 100 lượt seed 11. Thiết kế, dự đoán ghi trước và kết quả đủ của phép thử ở `docs/more-levels.md`, Mục 3–6.

Quy ước: **bước** là bước tác tử; **bước riêng** của một màn là số bước tác tử chơi màn đó. **Số chấm** là kết quả của `evaluate.py` (ở đây 100 lượt seed 7 và 100 lượt seed 11; 20 lượt seed 2026 là đúng lệnh chấm của đề). **Chạm cờ lúc học** là tỉ lệ chạm cờ của các lượt huấn luyện (100 lượt gần nhất trong `progress.csv`, hoặc mọi lượt trong `episodes.csv`); nó có thể lệch số chấm hơn 10 điểm. $q$ là x trung bình lúc học chia x của cờ. 3-4 là màn lâu đài, không có cột cờ: "chạm cờ" là lúc môi trường báo qua màn (`flag_get`), như ở mọi màn khác; theo `runs/level-lengths/level-lengths.csv`, chỗ đó ở x = 2244. Ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 100 lượt, seed 11 | 20 lượt, seed 2026 |
|---|---|---|---|---|
| Một mạng 14 màn (phép thử 1) | `runs/more-levels/probe1-gamma97`, bước 11.503.616 | 0/100 | 0/100 | chưa chấm |

Gộp hai seed: 0/200, x trung bình 965. Màn 3-4 chưa vượt ngưỡng 0,8 và đã bị **bỏ** khỏi các lượt sau (Mục 7). Trước phép thử, mạng 8 màn (chưa học 3-4) được 0/20 và dừng trung bình ở x 358 (Mục 6). Màn 3-4 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo.

## 2. Các lượt chạy có huấn luyện 3-4

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 3-4 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/more-levels/probe1-gamma97` (phép thử 1; seed 1, GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 147.795 | luật KL (mục tiêu 0,02), trần 4e-4 giảm về 0 | 0% |

- 14 màn là 8 màn của lượt 8 màn (1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1) và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`); 3-4 nhận 9,8% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; lý do từng thông số ở `docs/more-levels.md`, Mục 4.
- Mạng xuất phát chưa từng chơi 3-4. Trong phép thử có 1.927 lượt học trên 3-4, nhiều nhất trong 14 màn vì lượt ngắn, và không lượt nào chạm cờ (`episodes.csv`).

## 3. Đường cong học

Chưa có hình. Bảng dưới ghi $q$ / chạm cờ lúc học theo bước riêng, mỗi ô 25 nghìn bước riêng, tính từ `episodes.csv`. Bốn ô 0–25k, 50–75k, 100–125k và 125–148k trùng bảng ở `docs/more-levels.md`, Mục 5.

| Bước riêng | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–148k |
|---|---|---|---|---|---|---|
| $q$ / chạm cờ lúc học | 0,27 / 0 | 0,39 / 0 | 0,39 / 0 | 0,44 / 0 | 0,51 / 0 | 0,38 / 0 |

- **$q$ không tăng ở nửa sau.** Nó lên tới 0,51 ở ô 100–125k rồi tụt về 0,38; dốc $q$ ở nửa sau là −0,10 mỗi 100 nghìn bước riêng, màn duy nhất có dốc âm (`docs/more-levels.md`, Mục 5).
- **Dự đoán ghi trước đúng về $q$, nhưng luật không thấy bức tường.** Dự đoán là $q_{150}$ 0,25–0,45 (chi phí đoán 0,7–1,65M); thật $q$ = 0,39. Đây là chỗ mù (a) của luật $q_{150}$, như ở 2-1: một vật cản đặt giữa màn mà luật đoán theo độ dài đi được không thấy.

## 4. Số chấm theo checkpoint

### Phép thử 1 (`runs/more-levels/probe1-gamma97`)

| Bước | 11.503.616 (cuối) |
|---|---|
| Bước riêng trên 3-4 | 147.795 |
| Chạm cờ /100 (seed 7) | 0 |
| Chạm cờ /100 (seed 11) | 0 |
| x trung bình (seed 7) | 860 |
| x trung bình (seed 11) | 1069 |
| x xa nhất (200 lượt) | 1682 |
| Chạm cờ /20 (seed 2026) | chưa chấm |

- Khi chấm, không lượt nào qua x 1792: x xa nhất 1682 nằm trong vùng bức tường (Mục 5).
- Theo quy ước của phép thử, chỉ checkpoint cuối được chấm. Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_3-4.json` và `100-seed11_011503616_3-4.json`.

## 5. Mario hỏng ở đâu

### Bản đồ

Theo bản đồ vẽ bằng `fly_map` của `experiments/level_map.py` (`docs/more-levels.md`, Mục 3), 3-4 là màn lâu đài ngắn, có dung nham với lửa nhảy, nhiều thanh lửa, và Bowser. Đánh giá trước khi chạy: chưa biết chi phí; 3-4 là màn lâu đài thứ hai, để thấy cả nhóm.

### Vùng chết lúc học (phép thử 1)

Tỉ lệ chết $d_z$ của một vùng 256 điểm ảnh bằng số lượt học chết trong vùng chia số lượt tới vùng. Bảng so 1/3 đầu với 1/3 cuối của phép thử (`docs/more-levels.md`, Mục 5).

| Vùng x | $d_z$, 1/3 đầu → 1/3 cuối | Lượt tới vùng ở 1/3 cuối | Trên bản đồ |
|---|---|---|---|
| 256–511 | 0,61 → 0,50 | 534 | hố giữa các cột, mỗi cột có thanh lửa quay |
| **1536–1791** | **1,00 → 1,00** | **229, không lượt nào qua** | ba hố dung nham có lửa nhảy lên, cầu hẹp giữa các hố |

- Tích xác suất sống qua mọi vùng, $\prod(1-d_z)$, là 0 ở cả hai đoạn.
- **Vùng 1536–1791 là một bức tường như ở 2-1**: tới vùng thì chết, và tỉ lệ đó không giảm trong cả phép thử.
- Chưa xem khung hình ở vùng này, nên chưa biết chính xác Mario chết vì gì ở đó. Chưa có lý do kết thúc theo lượt khi chấm (chưa chạy `experiments/death_look.py` trên phép thử này).

## 6. Mạng không học 3-4 thì chơi 3-4 thế nào

Số lấy từ `runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/unseen-levels.md`.

| Mạng | Chạm cờ ở 3-4 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 324 | 521 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | 0/20 | 270 | 274 |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 505 | 1435 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 358 | 434 |
| Một mạng 8 màn (`runs/8-levels/from-scratch-10m`, bước 9.998.336; điểm xuất phát của phép thử 1) | 0/20 | 358 | 524 |

Không mạng nào chạm cờ ở 3-4 khi chưa học màn này. Mạng 8 màn dừng ở x 256–447 (`docs/more-levels.md`, Mục 3).

## 7. Chi phí ước tính và quyết định

- **Không ước tính chi phí.** Luật $q_{150}$ không thấy tường; luật chết theo vùng cũng không kéo dài được khi một vùng có $d_z$ = 1 và không giảm (`docs/more-levels.md`, Mục 5).
- **Quyết định: bỏ 3-4.** Lý do là bức tường ở x 1536–1791: ở 1/3 cuối của phép thử, 229 lượt tới vùng và không lượt nào qua. Luật đọc 4 chốt trước khi chạy: màn nào có $q$ gần như không tăng trong cả phép thử thì bỏ khỏi lượt sau, để nó không lặp lại chuyện của 2-1. 3-4 không có trong phương án nào của lượt tiếp (`docs/more-levels.md`, Mục 6).

## 8. Điều chưa biết

- 3-4 có học được không nếu cho thêm bước hoặc đổi cách học. Phép thử chỉ cho thấy 148 nghìn bước riêng không đủ để qua vùng 1536–1791 lần nào.
- Mario chết vì gì ở vùng 1536–1791: chưa xem khung hình.
- Hai màn lâu đài của phép thử cho hai kết quả trái ngược (1-4 rẻ, 3-4 là bức tường), nên chưa biết 2-4, 5-4, 6-4 thuộc loại nào.
- Chưa có mạng chỉ học 3-4.
- Chưa chấm theo lệnh của đề (20 lượt, seed 2026).
- Mọi kết quả mới có một seed huấn luyện.

Kế hoạch các lượt nhiều màn ở `docs/more-levels.md`; các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 9. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 29/11/2026 | Tạo báo cáo từ phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; chỉ chấm checkpoint cuối 11.503.616): 0/200 lượt chạm cờ sau 147.795 bước riêng, bức tường ở x 1536–1791, quyết định bỏ 3-4. |
| 30/11/2026 | Mục 7: bỏ tên các phương án cũ (A, B, C) đã thay bằng phương án trong trần 10M. |
