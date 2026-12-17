# Màn 2-3: so sánh cách train (chạy 05–06/12/2026, WSL, RTX 5060 Ti)

Riêng lượt "gốc của nhóm" là lượt nhóm chạy trước đó trên máy khác (Ryzen 5 4600H, GTX 1650 Ti); mọi lượt còn lại chạy
trên máy trên. Mọi lượt đều chạy từ đầu và dùng cấu hình nộp `configs/group-2-3-fast.yaml` (chặng 1, 1.843.200 bước) rồi
`configs/group-2-3-fast-sharp-cont.yaml` (chặng 2, tới 2.457.600 bước). Mỗi lượt chỉ đổi đúng một thứ, ghi ở cột "Thay đổi".
Chấm bằng `evaluate.py` nguyên bản: Y = số lượt chạm cờ trên 200 lượt (seed 7 + seed 11); "Đề" = lệnh chấm của đề
(20 lượt, seed 2026).

| Thay đổi | Lượt | Sau chặng 1 (Y) | Cuối, 2,46M bước (Y) | Đề | Trung bình Y cuối | Thấp nhất |
|---|---|---|---|---|---|---|
| Không (cấu hình nộp) | gốc của nhóm, C1 (seed 1, chạy lại), C2 (seed 2) | 0,835 / 0,75 / 0,88 | 0,915 / 0,81 / 0,95 | 18 / 16 / 20 | 0,89 | 0,81 |
| `env.actions=right_only` | seed 1, 2, 3 | 0,91 / 0,90 / 0,805 | 0,955 / 0,945 / 0,895 | 18 / 19 / 18 | 0,93 | 0,895 |
| `model.arch=impala` (IMPALA-CNN 16-32-32) | seed 1, 2 | 0,88 / 0,91 | 0,96 / 0,91 | 18 / 19 | 0,935 | 0,91 |
| Một chặng (cấu hình chặng 1, `algo.total_steps=2457600`) | seed 1, 2 | – | 0,93 / 0,85 | 18 / 18 | 0,89 | 0,85 |
| Chặng 2 dài hơn (`algo.total_steps=3072000`) | nền C1, nền C2 | 0,75 / 0,88 | 0,915 / 0,84 (ở 3,07M) | 19 / 18 | 0,88 | 0,84 |

Lượt hỏng theo vùng x (200 lượt): < 1664 / 1664–2080 (đoạn cá) / 2080–2304 / 2304–2592 (hố lên bục cao) / 2592–3136 / ≥ 3136

| Lượt | Chạm cờ | Hỏng theo vùng |
|---|---|---|
| gốc của nhóm | 183 | 2 / 3 / 1 / 9 / 1 / 1 |
| C1 | 162 | 5 / 18 / 0 / 5 / 8 / 2 |
| C2 | 190 | 1 / 4 / 0 / 1 / 2 / 2 |
| right_only s1 | 191 | 1 / 1 / 0 / 0 / 4 / 3 |
| right_only s2 | 189 | 0 / 2 / 0 / 7 / 2 / 0 |
| right_only s3 | 179 | 0 / 6 / 0 / 12 / 2 / 1 |
| IMPALA s1 | 192 | 0 / 3 / 0 / 0 / 3 / 2 |
| IMPALA s2 | 182 | 3 / 5 / 0 / 5 / 2 / 3 |
| một chặng s1 | 186 | 0 / 7 / 0 / 4 / 1 / 2 |
| một chặng s2 | 170 | 5 / 7 / 0 / 12 / 1 / 5 |

## Đọc kết quả

- `right_only` và IMPALA đều nâng trung bình khoảng 0,04 và nâng mức thấp nhất từ 0,81 lên 0,895–0,91. Nhưng với 2–3 lượt
  mỗi cách, hiệu này chưa có ý nghĩa thống kê (t ≈ 0,9). Luật lọc đặt trước (cả hai seed sau chặng 1 phải trên 0,88)
  không cách nào qua hẳn: `right_only` seed 3 chỉ được 0,805, IMPALA seed 1 được đúng 0,88 (vẫn chạy chặng 2 cho IMPALA
  để có số cuối). Mức thấp nhất của IMPALA tính trên 2 lượt, của hai dòng kia trên 3 lượt.
- Muốn chắc một hiệu 0,04 khi độ lệch giữa các lượt khoảng 0,055–0,06 (mức 5%, độ mạnh 80%) cần khoảng 30–35 lượt mỗi cách.
- Một chặng cho kết quả như hai chặng (trung bình 0,89) mà không cần checkpoint trung gian, nên dễ tái tạo hơn.
- Kéo dài chặng 2 không phải cách sửa: giúp nền yếu C1 nhưng làm hại nền mạnh C2.
- Phần lớn dao động giữa các lượt nằm ở chặng 1 và ở hố lên bục cao (x 2304–2592).

## Tệp

- `rerun/explore/<lượt>/`: `config.yaml`, `progress.csv`, `eval/` (JSON chấm, video lệnh của đề).
- `rerun/fix/`: C1 dài, C2 (chặng 1, chặng 2 thường, chặng 2 dài).
- `rerun/explore/model-impala.diff`: thay đổi `mario_ppo/model.py` (khóa `model.arch`, mặc định "nature" như cũ;
  `tests/` qua 35/35; ba tệp `.pt` đã nộp chấm lại ra đúng từng lượt).
- Checkpoint của các lượt nằm trong WSL: `~/PPO-Mario-wsl/runs/explore/` và `~/PPO-Mario-wsl/runs/fix/`.
