# mario-ppo: kho mã khởi đầu của đồ án

Đề bài đầy đủ: `de-bai.md`.

## Kết quả của nhóm

Tác tử PPO sau 614.400 bước ở 1-1, 819.200 bước ở 4-1 và 2.457.600 bước ở 2-3, chấm bằng lệnh ở Mục 4 của đề (20 lượt, seed 2026, lấy mẫu hành động).

| Màn 1-1: chạm cờ 20/20 | Màn 4-1 (màn thưởng): chạm cờ 19/20 | Màn 2-3 (ngoài danh sách): chạm cờ 18/20 |
|:---:|:---:|:---:|
| ![Mario vượt màn 1-1](docs/1-1.gif) | ![Mario vượt màn 4-1](docs/4-1.gif) | ![Mario vượt màn 2-3](docs/2-3.gif) |
| [video gốc](submission/1-1.mp4) · [kết quả](submission/ket-qua-1-1.json) · [cấu hình](configs/group-1-1-fast.yaml) | [video gốc](submission/4-1.mp4) · [kết quả](submission/ket-qua-4-1.json) · [cấu hình](configs/group-4-1-fast.yaml) | [video gốc](submission/2-3.mp4) · [kết quả](submission/ket-qua-2-3.json) · [cấu hình](configs/group-2-3-ro-fast.yaml) + [nối tiếp](configs/group-2-3-ro-fast-sharp-cont.yaml) |

Ba ảnh động được tạo từ video do `evaluate.py` ghi lại (`submission/1-1.mp4`, `submission/4-1.mp4`, `submission/2-3.mp4`) bằng `experiments/video_to_gif.py`.

**Cả ba bản nộp đổi ngày 29/11/2026** sang các mạng học ít bước hơn, với cấu hình chọn ở đợt tối ưu (`docs/optimize-1-1.md`). **Bản nộp 2-3 đổi thêm ngày 05/12/2026 và ngày 06/12/2026**, cùng số bước; lần 06/12 chỉ đổi tập hành động sang `right_only` (xem mục "Thí nghiệm so sánh ở 2-3" bên dưới):

| Màn | Mạng nộp mới | Số bước | 20 lượt, seed 2026 | 20 lượt × 10 seed chấm (2026, 1–9) | 100 lượt seed 7 / seed 11 | Mạng nộp cũ |
|---|---|---|---|---|---|---|
| 1-1 | `runs/1-1/confirm/c1-e0-f1-g0-seed4` | 614.400 | 20/20 | 198/200, cả 10 lần ≥ 19/20 | 98 / 99 | 19/20; `runs/1-1/run-1`, 1.200.128 bước |
| 4-1 | `runs/4-1/tuning/fast-819k` | 819.200 | 19/20 | 197/200, cả 10 lần ≥ 19/20 | 96 / 100 | 20/20; `runs/4-1/from-scratch`, 1.200.128 bước |
| 2-3 | `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1` (từ 06/12/2026) | 2.457.600 | 18/20 | **195/200, cả 10 lần ≥ 18/20** | 99 / 92 | 18/20 (183/200 với 10 seed, 93 / 90); `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`, nộp 05–06/12/2026. Trước đó 19/20 (179/200); `runs/2-3/tuning/cont-gamma95-2.46m-seed1`, nộp 29/11–05/12/2026. Trước nữa 18/20 (172/200); `runs/2-3/from-scratch-3m`, 2.801.664 bước |

- Mạng 1-1 là seed huấn luyện tốt nhất trong 4 seed của cùng cấu hình: gộp seed chấm 7 và 11 được 197/200. Ba seed còn lại (2, 3, 5) được 192, 188 và 176/200, cũng đều vượt ngưỡng.
- Mạng 2-3 học hai chặng như bản nộp 05/12, chỉ khác tập hành động: 1.843.200 bước từ đầu với γ 0,9, một nửa số lượt bắt đầu lại ngay trước chỗ vừa chết; rồi nối tiếp 614.400 bước từ checkpoint của chính chặng 1 với γ 0,95, thưởng × 0,5 và hệ số entropy −0,004 cố định (học chuyển giao từ checkpoint của nhóm, đề bài Mục 3.4). Tập hành động `right_only` (5 tổ hợp nút) thay cho `simple` (7 tổ hợp, thêm A đứng yên và trái).
- **Mạng 2-3 là seed tốt nhất trong 3 seed huấn luyện của cấu hình `right_only`** (seed 1; seed 2 và 3 được 189/200 và 179/200 ở seed 7 + 11). Gộp 380 lượt chấm khác nhau (seed 7 + 11 và 10 seed, bỏ 20 lượt seed 7 trùng), mạng mới chạm cờ 366/380 (0,963), mạng nộp 05/12 348/380 (0,916); z ≈ 2,7. Riêng lệnh chấm của đề (seed 2026), cả hai được 18/20. Lý do và số đo ở `docs/optimize-1-1.md`, Mục 32 và `docs/reports/report-2-3.md`.
- Các mạng cũ vẫn còn trong thư mục lượt chạy của chúng.
- Ba mạng mới được huấn luyện bằng `mario_ppo/train_joint.py` (một màn, tốc độ học tự chỉnh theo KL). Các thay đổi sau đó của `train_joint.py`, `env.py`, `wrappers.py`, `model.py` chỉ chạy khi cấu hình có khóa tương ứng, nên các cấu hình trên chạy lại ra đúng các lượt này.

### Thí nghiệm so sánh ở 2-3 (05–07/12/2026)

Chạy lại cấu hình nộp 05/12 từ đầu trên máy khác (WSL Ubuntu, RTX 5060 Ti) cho kết quả dao động mạnh giữa các lượt (0,81–0,95), dù cùng cấu hình. Vì vậy nhóm so ba hướng, mỗi hướng đổi đúng một thứ và chạy 2–3 seed huấn luyện; mọi lượt 2.457.600 bước, hai chặng như cấu hình nộp. Y = số lượt chạm cờ trên 200 lượt chấm (seed 7 + 11); "Đề" = lệnh chấm của đề (seed 2026); "10 seed" = 20 lượt với mỗi seed 2026, 1–9.

| Thay đổi | Lượt | Y (200 lượt) | Đề | 10 seed |
|---|---|---|---|---|
| **`env.actions=right_only`** | **seed 1 (bản nộp từ 06/12/2026)** | **191 (0,955)** | **18/20** | **195/200, thấp nhất 18** |
| `env.actions=right_only` | seed 2 / seed 3 | 189 / 179 | 19 / 18 | – |
| Không đổi (cấu hình nộp 05/12) | seed 2 / seed 1 chạy lại / lượt gốc của nhóm | 190 / 162 / 183 | 20 / 16 / 18 | 191 / – / 183 |
| `model.arch=impala` (IMPALA-CNN) | seed 1 / seed 2 | 192 / 182 | 18 / 19 | 184 (seed 1, thấp nhất 15) / – |
| Một chặng (chặng 1 kéo tới 2,46M, không đổi γ) | seed 1 / seed 2 | 186 / 170 | 18 / 18 | – |
| Chặng 2 dài hơn (tới 3,07M) | nền seed 1 chạy lại / nền seed 2 | 183 / 168 | 19 / 18 | – |
| Một lần chạy, lịch β nhiều đoạn (P1, `configs/group-2-3-ro-one-stage.yaml`, `right_only`) | seed 1 / seed 2 | 195 / 182 | 20 / 17 | 189 (thấp nhất 17) / 184 (thấp nhất 17) |

- Trung bình Y: `right_only` 0,93, IMPALA 0,935, cấu hình nộp 05/12 0,89, một chặng 0,89. Với 2–3 lượt mỗi hướng, các hiệu trung bình này chưa có ý nghĩa thống kê; muốn chắc một hiệu 0,04 cần khoảng 30 lượt mỗi hướng.
- Mạng được chọn nộp là `right_only` seed 1 vì cao nhất trên cả 10 seed chấm và 380 lượt gộp; đây là lựa chọn tốt nhất trong 3 seed, không phải kết quả trung bình của cấu hình.
- Lượt chạy một lần (07/12/2026): `right_only`, một cấu hình 2.457.600 bước, không nối checkpoint; hệ số entropy theo lịch nhiều đoạn `algo.ent_schedule` (0,01 → 0,001 tới 1,84M, → −0,004 tới 1,95M rồi giữ). Hai seed được 0,975 và 0,91, cùng tầm `right_only` hai chặng; bốn lịch β khác (seed 1) được 0,845–0,90. Bản nộp giữ nguyên vì cao nhất trên 10 seed chấm (195/200 so với 189/200); gộp 380 lượt thì ngang nhau (366 và 365). Chi tiết: `docs/optimize-1-1.md`, Mục 33.
- Lượt gốc của nhóm chạy trên máy khác (Ryzen 5 4600H, GTX 1650 Ti); mọi lượt còn lại chạy trên WSL + RTX 5060 Ti, khoảng 450–700 bước/giây mỗi lượt khi chạy 1–2 lượt cùng lúc. Chi tiết: `docs/optimize-1-1.md`, Mục 32.

### Thí nghiệm bổ sung: một mạng vượt cả tám màn, 8/8 (không nộp)

Một mạng duy nhất chơi tám màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1 và 1-4, tổng **9.998.336 bước** tác tử (trần nhóm tự đặt là 10 triệu). Mạng chỉ nhận khung hình, không được báo đang ở màn nào. Đường học:
- 0 → 4.001.792 bước: lượt tám màn học từ đầu (`runs/8-levels/from-scratch-10m`, có 2-1 thay cho 1-4);
- 4.001.792 → 9.998.336 bước: nhánh đi tiếp từ checkpoint 4M của lượt đó (`runs/more-levels/eight-from-old-4m`, xong ngày 01/12/2026). Nhánh này đổi 2-1 (kẹt ở bức tường x 3026) lấy 1-4, và chia bước cho từng màn theo khoảng cách tới tỉ lệ chạm cờ 0,9, có sàn và trần.
- Cấu hình: `configs/group-8-levels-old4m.yaml` tới 8M rồi `configs/group-8-levels-old4m-final.yaml`; phân tích và dự đoán ghi trước khi chạy ở `docs/more-levels.md`, Mục 11.

Checkpoint cuối, chấm bằng `evaluate.py` nguyên bản; ngưỡng vượt màn của đề là 0,8:

| Màn | 20 lượt, seed 2026 (lệnh của đề) | 20 lượt × 10 seed (2026, 1–9) | 200 lượt (seed 7 + 11) | Gộp 400 lượt, Wilson 95% | Lần thử đầu, 200 lượt |
|---|---|---|---|---|---|
| 1-1 | 20/20 | 198/200 | 98,5% | 98,8% (97,1–99,5) | 97,5% |
| 3-1 | 16/20 | 170/200 | 87,0% | **86,0%** (82,3–89,1) | 98,5% |
| 3-2 | 20/20 | 193/200 | 95,5% | 96,0% (93,6–97,5) | 97,0% |
| 4-1 | 20/20 | 196/200 | 98,0% | 98,0% (96,1–99,0) | 99,5% |
| 5-1 | 17/20 | 179/200 | 91,0% | 90,3% (86,9–92,8) | 89,5% |
| 5-2 | 20/20 | 177/200 | 83,5% | **86,0%** (82,3–89,1) | 75,0% |
| 6-1 | 20/20 | 198/200 | 99,0% | 99,0% (97,5–99,6) | 99,0% |
| 1-4 | 19/20 | 194/200 | 96,5% | 96,8% (94,5–98,1) | (2-1: 3,5%) |

- **8/8 màn vượt ngưỡng theo cả ba cách chấm** (lệnh của đề, 10 seed, 200 lượt).
- **3-1 và 5-2 sát ngưỡng nhất (86%).** Mỗi màn rớt dưới 16/20 ở 2/10 seed, khớp phân phối nhị thức: với tỉ lệ thật 0,86, khả năng một lần 20 lượt dưới 16 là khoảng 0,14.
- **Lần thử đầu** (lượt học từ đầu chạy hết 10M, `runs/8-levels/from-scratch-10m`) chỉ được 6/8 trên 200 lượt: 5-2 kẹt ở 75%, 2-1 kẹt ở bức tường x 3026. Theo lệnh của đề nó được 7/8, nhưng 18/20 của 5-2 là may: gộp 510 lượt chỉ còn 74%. Nhánh 8/8 giữ checkpoint 4M, lúc 5-2 đã qua được hố khó, rồi bỏ 2-1 và dồn bước cho các màn còn thiếu.
- **Mạng không chơi được màn lạ:** 0/480 lượt chạm cờ trên 24 màn chưa học (`docs/more-levels.md`, Mục 11.10).
- **Giới hạn:** một seed huấn luyện; mạng 8/8 là lượt duy nhất đạt 8/8 trong bốn lượt nhiều màn của nhóm.

Đọc thêm: [nhánh 8/8, Mục 11](docs/more-levels.md) · [nhật ký, Mục 17](docs/nhat-ky-trong-tu.md) (lần thử đầu, số chấm theo từng mốc) · báo cáo từng màn ở [docs/reports/](docs/reports/) · [soi vào bên trong mạng](docs/inside-the-network.md) · [các thí nghiệm nối tiếp ở 2-1](docs/extension-directions.md). Checkpoint và video của các lượt nhiều màn không nằm trên GitHub (bị `.gitignore` loại vì nặng).

## Cài đặt

Cần Python 3.10–3.12 và trình biên dịch C++ (để cài `nes-py`).

```bash
python -m venv .venv && source .venv/bin/activate      # hoặc: uv venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # bỏ --index-url nếu dùng GPU
pip install -e .
pytest -q          # ban đầu hầu hết bài kiểm tra báo lỗi NotImplementedError
```

Trên Colab: `!pip install -q -e .` trong thư mục dự án.

## Cấu trúc

| Tệp | Vai trò | Cần viết? |
|---|---|---|
| `mario_ppo/wrappers.py` | FrameSkip, GrayResize, ScalarizeReward (+ wrapper riêng của nhóm) | **TODO** |
| `mario_ppo/model.py` | Mạng actor-critic | **TODO** |
| `mario_ppo/ppo.py` | GAE, mất mát PPO, vòng cập nhật | **TODO** |
| `mario_ppo/env.py` | Chuỗi wrapper, chỗ thêm mẹo huấn luyện | có sẵn |
| `mario_ppo/train.py` | Vòng huấn luyện, nhật ký, checkpoint, video | có sẵn |
| `mario_ppo/evaluate.py` | Script đánh giá dùng để chấm | có sẵn, không sửa |
| `configs/default.yaml` | Cấu hình mặc định | sửa tùy ý |
| `tests/` | Bài kiểm tra công khai | |

Gợi ý thứ tự: `test_wrappers` → `test_model` → `test_gae` → `test_ppo` → `test_pipeline`.

```bash
pytest -q tests/test_gae.py          # một nhóm bài kiểm tra
pytest -q -k frameskip               # theo tên
```

## Huấn luyện

```bash
python -m mario_ppo.train                                        # 1-1, cấu hình mặc định
python -m mario_ppo.train level=1-4 algo.total_steps=8000000 seed=2
python -m mario_ppo.train algo.num_envs=8 run_dir=runs/thu-nghiem # máy ít lõi
python -m mario_ppo.train resume=runs/1-1/<run>/checkpoints/step_002000000.pt
```

Mỗi lần chạy ghi vào `runs/<màn>/<thời điểm>/`:

| Tệp | Nội dung |
|---|---|
| `config.yaml` | cấu hình đã dùng |
| `progress.csv` | mỗi lần cập nhật: sps, lr, policy_loss, value_loss, entropy, approx_kl, clipfrac, ep_return, x_pos, flag_rate (100 lượt gần nhất) |
| `evals.csv` | mỗi checkpoint: flag_rate của 5 lượt đánh giá |
| `checkpoints/step_*.pt` | trọng số, optimizer, số bước, cấu hình |
| `videos/step_*.mp4` | lượt tốt nhất ở mỗi checkpoint |

## Đánh giá (giống hệt cách chấm)

```bash
python -m mario_ppo.evaluate --ckpt runs/1-1/<run>/checkpoints/step_003000000.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
```

## Thêm mẹo huấn luyện

1. Viết wrapper mới ở cuối `mario_ppo/wrappers.py`.
2. Bật nó trong khối `if not eval_mode:` của `make_env` (`mario_ppo/env.py`), đọc tham số từ `tricks`.
3. Thêm khóa tương ứng vào mục `env:` của cấu hình, ví dụ `env.max_no_progress_steps=200`.

Mẹo đặt trong khối này không chạy khi đánh giá, nên không ảnh hưởng đến kết quả chấm.

## Phần nhóm thêm

Các tệp có sẵn của thầy (`train.py`, `evaluate.py`, phần `eval_mode` của `env.py`, `tests/`) giữ nguyên. Lịch giảm
hệ số entropy của nhóm nằm trong `ppo.py` (dòng dưới); cấu hình không có khóa đó thì hệ số cố định như bản của thầy.

| Tệp | Nội dung |
|---|---|
| `configs/group-1-1.yaml` | cấu hình của nhóm cho màn 1-1; `configs/default.yaml` là mặc định của thầy, không sửa |
| `configs/group-4-1.yaml` | cấu hình của nhóm cho màn thưởng 4-1, học từ đầu 1,2 triệu bước (lượt chạy `runs/4-1/from-scratch`) |
| `configs/group-4-1-transfer.yaml` | thí nghiệm so sánh: 4-1 khởi tạo từ checkpoint 1-1 (lượt chạy `runs/4-1/transfer`) |
| `mario_ppo/ppo.py` (`scheduled_ent_coef`) | khóa tùy chọn `algo.ent_coef_final`: hệ số entropy giảm tuyến tính từ `ent_coef` về giá trị này khi hết `total_steps`; cần `anneal_lr: true` vì số bước được suy từ tốc độ học hiện tại |
| `configs/group-2-3.yaml` | màn 2-3 (ngoài danh sách), học từ đầu 1,2 triệu bước: giống `group-4-1.yaml`, chỉ khác `level` (lượt chạy `runs/2-3/from-scratch`, 55/100) |
| `configs/group-2-3-3m.yaml` | cấu hình nộp cũ của 2-3 (tới 29/11/2026): giống `group-2-3.yaml`, chỉ khác `total_steps: 3_000_000` (lượt chạy `runs/2-3/from-scratch-3m`, 86/100) |
| `configs/group-2-3-ro-fast.yaml`, `configs/group-2-3-ro-fast-sharp-cont.yaml` | cấu hình nộp của 2-3 từ 06/12/2026: giống hai tệp ngay dưới, chỉ khác `env.actions: right_only` (lượt chạy `runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1` rồi `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1`, 99/100) |
| `mario_ppo/model.py` (khóa `model.arch`) | `arch: impala` dựng IMPALA-CNN 16-32-32 (lớp ẩn 256) thay cho Nature-CNN; không có khóa này thì mạng như cũ, ba tệp `.pt` nộp nạp được như trước. Kiểm tra: `tests_group/test_model_arch.py` |
| `configs/group-2-3-fast.yaml`, `configs/group-2-3-fast-sharp-cont.yaml` | cấu hình nộp của 2-3 từ 05/12 tới 06/12/2026, hai chặng: học từ đầu 1.843.200 bước (lượt chạy `runs/2-3/tuning/batch2048-restart-1.84m-seed1`), rồi nối tiếp từ checkpoint cuối của chặng đó tới 2.457.600 bước với γ 0,95 và hệ số entropy −0,004 (lượt chạy `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`, 93/100) |
| `configs/group-2-3-fast-cont.yaml` | chặng 2 của cấu hình nộp 2-3 từ 29/11 tới 05/12/2026: như trên nhưng hệ số entropy theo lịch 0,01 → 0,001 (lượt chạy `runs/2-3/tuning/cont-gamma95-2.46m-seed1`, 88/100) |
| `submission/` | checkpoint nộp: `1-1.pt` (từ `runs/1-1/confirm/c1-e0-f1-g0-seed4`, bước 614.400, cấu hình `configs/group-1-1-fast.yaml`), `4-1.pt` (từ `runs/4-1/tuning/fast-819k`, bước 819.200, cấu hình `configs/group-4-1-fast.yaml`) và `2-3.pt` (từ `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1`, bước 2.457.600, cấu hình `configs/group-2-3-ro-fast.yaml` rồi `configs/group-2-3-ro-fast-sharp-cont.yaml`; từ 05/12 tới 06/12/2026 là `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`, từ 29/11 tới 05/12/2026 là `runs/2-3/tuning/cont-gamma95-2.46m-seed1`). Trước 29/11/2026, `1-1.pt` và `4-1.pt` là bước 1.200.128 của `runs/1-1/run-1` và `runs/4-1/from-scratch`, `2-3.pt` là bước 2.801.664 của `runs/2-3/from-scratch-3m` |
| `mario_ppo/wrappers.py` (cuối tệp) | hai mẹo huấn luyện: `NoProgressTruncation` (`env.max_no_progress_steps`), `FlagBonus` (`env.flag_bonus`) |
| `mario_ppo/plot.py` | vẽ đồ thị từ `progress.csv` và `evals.csv`; cần thêm `pip install matplotlib` |
| `mario_ppo/train_joint.py` | thí nghiệm bổ sung: một mạng học nhiều màn cùng lúc. Môi trường thứ i chơi màn `levels[i % số màn]`, nên mỗi lần cập nhật có dữ liệu của mọi màn; nhật ký và đánh giá tách theo màn. `train.py` của thầy không đổi |
| `configs/group-1-1-and-4-1.yaml` | cấu hình cho một mạng học cả 1-1 và 4-1, 3 triệu bước (giống `group-4-1.yaml`, chỉ khác `levels` và `total_steps`): `python -m mario_ppo.train_joint --config configs/group-1-1-and-4-1.yaml run_dir=runs/1-1+4-1/from-scratch` |
| `mario_ppo/train_joint.py` (hai khóa tùy chọn) | `stop_at_step`: dừng và lưu checkpoint ở một mốc bước định trước, chạy tiếp bằng `resume=` vẫn đúng lịch tốc độ học. `allocation`: chia bước theo tỉ lệ không chạm cờ của từng màn (có sàn và trần), ghi vào `allocation.csv`. Không có hai khóa này thì tệp chạy như cũ |
| `configs/group-8-levels.yaml` | cấu hình cho một mạng học tám màn 1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1 trong 9.998.336 bước (lượt chạy `runs/8-levels/from-scratch-10m`, lần thử đầu, 6/8); hai lệnh chạy ghi ở đầu tệp |
| `configs/group-8-levels-old4m.yaml`, `configs/group-8-levels-old4m-final.yaml` | mạng 8/8: nối từ checkpoint 4.001.792 của lượt trên, 2-1 đổi thành 1-4, chia bước theo khoảng cách tới 0,9; tệp thứ hai dùng từ 8.003.584 tới 9.998.336 (lượt chạy `runs/more-levels/eight-from-old-4m`); lệnh chạy ghi ở đầu tệp |
| `configs/group-2-1-experiment.yaml` | thí nghiệm có đối chứng ở bức tường của 2-1: hai nhánh nối từ checkpoint 6.303.744 của lượt tám màn, chỉ khác `env.max_no_progress_steps` (lượt chạy `runs/2-1/wall-cut-200` và `runs/2-1/wall-cut-2000`) |
| `experiments/` | script đo và chẩn đoán, không huấn luyện: chỗ chết (`death_look.py`), chấm đủ 31 giá trị NOOP (`noop_sweep.py`), màn chưa học (`unseen_levels.py`), giá trị critic theo từng bước (`value_trace.py`), bức tường ở 2-1 (`clock_swap.py`, `wall_scroll.py`), cây ăn thịt (`piranha_check.py`), hình của báo cáo từng màn (`level_curves.py`) |
| `docs/` | `nhat-ky-trong-tu.md` (nhật ký thí nghiệm), `reports/report-<màn>.md` (báo cáo từng màn), `inside-the-network.md`, `extension-directions.md` |
| `tests_group/` | kiểm tra hai mẹo và `train_joint.py` trên trình giả lập thật: `python -m pytest -q tests_group` |
| `legacy/` | bản mã nhóm tự viết trước khi có kho mã của thầy, cùng các lần chạy cũ; **không nộp** |

```bash
python -m mario_ppo.train_joint --config configs/group-1-1-fast.yaml run_dir=runs/1-1/confirm/c1-e0-f1-g0-seed4   # bản nộp 1-1
python -m mario_ppo.train_joint --config configs/group-4-1-fast.yaml run_dir=runs/4-1/tuning/fast-819k   # bản nộp 4-1
python -m mario_ppo.train_joint --config configs/group-2-3-ro-fast.yaml run_dir=runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1   # bản nộp 2-3, chặng 1
python -m mario_ppo.train_joint --config configs/group-2-3-ro-fast-sharp-cont.yaml run_dir=runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1   # bản nộp 2-3, chặng 2
python -m mario_ppo.train_joint --config configs/group-2-3-fast.yaml run_dir=runs/2-3/tuning/batch2048-restart-1.84m-seed1   # bản nộp 2-3 từ 05/12 tới 06/12/2026, chặng 1
python -m mario_ppo.train_joint --config configs/group-2-3-fast-sharp-cont.yaml run_dir=runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1   # bản nộp 2-3 từ 05/12 tới 06/12/2026, chặng 2
python -m mario_ppo.train_joint --config configs/group-2-3-fast-cont.yaml run_dir=runs/2-3/tuning/cont-gamma95-2.46m-seed1   # bản nộp 2-3 từ 29/11 tới 05/12/2026, chặng 2
python -m mario_ppo.train --config configs/group-1-1.yaml          # bản nộp cũ của 1-1 (1,2 triệu bước)
python -m mario_ppo.train --config configs/group-4-1.yaml run_dir=runs/4-1/from-scratch   # bản nộp cũ của 4-1
python -m mario_ppo.train --config configs/group-2-3-3m.yaml run_dir=runs/2-3/from-scratch-3m   # bản nộp cũ của 2-3 (3 triệu bước)
python -m mario_ppo.plot runs/1-1/<run>                            # ghi runs/1-1/<run>/curves.png
python -m mario_ppo.evaluate --ckpt <ckpt> --level 1-1 --episodes 100 --seed 7   # đánh giá kỹ để chọn checkpoint
```

**Chạy lại trên máy mới (clone từ GitHub).** Đã thử ngày 05/12/2026 trên một bản clone sạch của `main`, cài đúng
các lệnh ở mục Cài đặt (Python 3.12, torch CPU): `tests/` qua 35/35, `tests_group/` qua 26–27/27, và chấm lại ba tệp
`.pt` nộp bằng lệnh của đề ra đúng từng lượt như `submission/ket-qua-*.json` (20/20, 19/20, 18/20). Cần biết:
- Kiểm tra chập chờn trong `tests_group/`: khi chạy cả bộ, `test_single_level_gives_the_same_numbers_as_train`
  (so `train_joint.py` với `train.py` của thầy đến từng số) đôi khi lệch ở chữ số thứ tư của `policy_loss` hoặc
  `value_loss`, và `test_allocation_run_logs_the_split_and_keeps_progress_columns` từng hỏng một lần khi máy bận.
  Chạy riêng từng bài thì qua. Chưa tìm ra nguyên nhân; việc này không đụng tới mạng nộp, vì chấm lại vẫn ra đúng
  từng lượt.
- Trên GitHub chỉ có ba tệp `.pt` nộp (`submission/1-1.pt`, `4-1.pt`, `2-3.pt`, mỗi tệp khoảng 20 MB), nên clone
  về là chấm lại được ngay. Mọi checkpoint khác (`checkpoints/` của từng lượt, kể cả checkpoint 1.843.200 mà chặng
  2 của 2-3 nạp) không có trên GitHub; muốn có thì huấn luyện lại bằng các lệnh trên.
- Các cấu hình nộp ghi `device: cuda`. Máy không có GPU (hoặc cài torch bản CPU) phải thêm `device=cpu` vào lệnh,
  nếu không sẽ báo `Torch not compiled with CUDA enabled`. Chạy trên CPU khoảng 110–120 bước/giây thay vì 245–265,
  và con số có thể lệch chút ít so với GPU (đề cho phép sai khác do ngẫu nhiên).
- Chặng 2 của 2-3 nạp `runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1/checkpoints/step_001843200.pt` (bản nộp
  từ 06/12/2026; bản 05/12 nạp `runs/2-3/tuning/batch2048-restart-1.84m-seed1/...`), nên phải chạy chặng 1 trước,
  đúng `run_dir` như lệnh trên.
- Trên Windows: `train.py` của thầy và `train_joint.py` mở môi trường bằng `context="forkserver"`, Windows không có,
  nên huấn luyện (và 2 bài của `tests/test_pipeline.py`) phải chạy trên Linux hoặc WSL. `evaluate.py` chạy được trên
  Windows nhưng phải thêm `-X utf8` (`python -X utf8 -m mario_ppo.evaluate ...`), nếu không dòng in kết quả tiếng Việt
  cuối cùng báo `UnicodeEncodeError` (JSON và video vẫn được ghi trước đó).
- Ngày 05–06/12/2026 đã huấn luyện lại từ đầu trên WSL Ubuntu, Python 3.12, torch 2.11 bản CUDA 12.8, RTX 5060 Ti
  (khoảng 650–700 bước/giây khi chạy một lượt): `configs/group-1-1-fast.yaml` được 19/20 và `configs/group-4-1-fast.yaml`
  được 19/20 theo lệnh chấm của đề (hai lượt này không commit); kết quả của 2-3 ở mục "Thí nghiệm so sánh ở 2-3".
  Trên máy đó, `test_single_level_gives_the_same_numbers_as_train` hỏng cả khi chạy riêng (`policy_loss` lệch 1e-5).
- Chạy lại vào đúng `run_dir` cũ sẽ ghi đè `config.yaml` và nối thêm dòng vào `progress.csv`, `episodes.csv` đã
  commit của lượt đó (hai lần chạy lẫn vào nhau). Nên xóa thư mục đó trước, hoặc đổi `run_dir` (chặng 2 của 2-3 thì
  đổi thêm `resume=` cho khớp).

Checkpoint trong `legacy/runs/` được huấn luyện với khung hình xử lý khác (không lấy max hai khung cuối), nên
chấm bằng `evaluate.py` của thầy chỉ đạt 0/20 ở màn 1-1. Mọi checkpoint nộp phải huấn luyện lại bằng kho mã này.
