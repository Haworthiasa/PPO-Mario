# PPO-Mario: Huấn luyện tác tử vượt màn Super Mario Bros bằng PPO

Cài đặt thuật toán **Proximal Policy Optimization (PPO)** kiểu *actor–critic* và huấn luyện tác tử chơi Super Mario Bros trực tiếp từ điểm ảnh trên môi trường `mo-supermario-v0` (4 khung ảnh xám $84 \times 84$ xếp chồng, không sử dụng RAM hay tọa độ làm đầu vào mạng).

---

## Kết quả và minh họa

Các ảnh động dưới đây được trích từ video đánh giá theo giao thức chuẩn (`evaluate.py`: 20 lượt, `seed=2026`, xuất phát sau $0\text{–}30$ bước NOOP ngẫu nhiên, hành động lấy mẫu từ chính sách, không chuẩn hóa phần thưởng, ngưỡng vượt màn `flag_rate >= 0.8`):

| Màn `1-1` — Chạm cờ **20/20** | Màn `4-1` — Chạm cờ **19/20** | Màn `2-3` — Chạm cờ **18/20** |
|:---:|:---:|:---:|
| ![Mario vượt màn 1-1](docs/1-1.gif) | ![Mario vượt màn 4-1](docs/4-1.gif) | ![Mario vượt màn 2-3](docs/2-3.gif) |
| [Video](submission/1-1.mp4) · [JSON](submission/ket-qua-1-1.json) · [Config](configs/group-1-1-fast.yaml) | [Video](submission/4-1.mp4) · [JSON](submission/ket-qua-4-1.json) · [Config](configs/group-4-1-fast.yaml) | [Video](submission/2-3.mp4) · [JSON](submission/ket-qua-2-3.json) · [Chặng 1](configs/group-2-3-ro-fast.yaml) + [Chặng 2](configs/group-2-3-ro-fast-sharp-cont.yaml) |

### Kết quả đánh giá các mô hình đơn màn

| Màn | Checkpoint | Phương pháp | Số bước | Chuẩn (`seed=2026`) | `mean_x_pos` | 10 seed × 20 lượt | 200 lượt (`seed` 7 + 11) |
|---|---|---|---:|:---:|---:|:---:|:---:|
| **1-1** | [submission/1-1.pt](submission/1-1.pt) | Từ đầu (`simple`) | 614.400 | **20/20 (100%)** | 3.161,0 | **198/200** (min 19/20) | **197/200 (98,5%)** |
| **4-1** | [submission/4-1.pt](submission/4-1.pt) | Từ đầu (`simple`) | 819.200 | **19/20 (95%)** | 3.543,7 | **197/200** (min 19/20) | **196/200 (98,0%)** |
| **2-3** | [submission/2-3.pt](submission/2-3.pt) | 2 chặng (`right_only`)* | 2.457.600 | **18/20 (90%)** | 3.438,8 | **195/200** (min 18/20) | **191/200 (95,5%)** |

\* *Màn `2-3`:* Chặng 1 huấn luyện từ đầu 1.843.200 bước ($\gamma = 0{,}9$, `FailureRestart` $p=0{,}5$); chặng 2 huấn luyện tiếp 614.400 bước từ checkpoint chặng 1 ($\gamma = 0{,}95$, trọng số thưởng $\times 0{,}5$, hệ số entropy $-0{,}004$).

- **Kiểm thử tự động:** Vượt qua **35/35** bài kiểm tra chuẩn trong `tests/` (`wrappers`: 7, `model`: 5, `gae`: 8, `ppo`: 10, `pipeline`: 5) và bộ kiểm thử bổ sung trong `tests_group/`.
- **Tuân thủ giao thức:** `mario_ppo/evaluate.py`, `mario_ppo/train.py`, nhánh `eval_mode=True` của `mario_ppo/env.py`, `tests/` và `configs/default.yaml` giữ nguyên hoàn toàn; toàn bộ kỹ thuật hỗ trợ huấn luyện chỉ kích hoạt trong `if not eval_mode:`. Có thể kiểm chứng tự động bằng `bash experiments/check_rules.sh`.

---

## Cài đặt và sử dụng

### Yêu cầu môi trường

- Python `3.10–3.12` (cố định `numpy<2` cho `nes-py==8.2.1`) và trình biên dịch C++.
- Khuyến nghị chạy trên **Linux hoặc WSL2 (Ubuntu)** vì `train.py` và `train_joint.py` sử dụng `context="forkserver"`. Trên Windows, `evaluate.py` chạy trực tiếp với cờ `-X utf8` (`python -X utf8 -m mario_ppo.evaluate ...`).

### Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # bỏ --index-url nếu dùng GPU CUDA
pip install -e .
pip install matplotlib   # tùy chọn, dùng cho mario_ppo/plot.py
```

### Kiểm thử

```bash
pytest -q                        # 35 bài kiểm tra chuẩn
python -m pytest -q tests_group  # kiểm thử các thành phần mở rộng trên trình giả lập thật
```

### Đánh giá checkpoint có sẵn

Ba checkpoint trong `submission/` được lưu trực tiếp trong kho mã và có thể chạy đánh giá ngay:

```bash
python -m mario_ppo.evaluate --ckpt submission/1-1.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
python -m mario_ppo.evaluate --ckpt submission/4-1.pt --level 4-1 --episodes 20 --seed 2026 --out ket-qua-4-1.json --video 4-1.mp4
python -m mario_ppo.evaluate --ckpt submission/2-3.pt --level 2-3 --episodes 20 --seed 2026 --out ket-qua-2-3.json --video 2-3.mp4
```

### Tái tạo huấn luyện và vẽ đồ thị

Thêm `device=cpu` nếu máy không có GPU, và đặt `run_dir` mới để tránh ghi đè nhật ký đã lưu trong `runs/`:

```bash
# Màn 1-1 (614.400 bước)
python -m mario_ppo.train_joint --config configs/group-1-1-fast.yaml run_dir=runs/repro/1-1

# Màn 4-1 (819.200 bước)
python -m mario_ppo.train_joint --config configs/group-4-1-fast.yaml run_dir=runs/repro/4-1

# Màn 2-3 (Chặng 1 -> Chặng 2)
python -m mario_ppo.train_joint --config configs/group-2-3-ro-fast.yaml run_dir=runs/repro/2-3-stage1
python -m mario_ppo.train_joint --config configs/group-2-3-ro-fast-sharp-cont.yaml \
  run_dir=runs/repro/2-3-stage2 \
  resume=runs/repro/2-3-stage1/checkpoints/step_001843200.pt

# Vẽ bảng 8 biểu đồ chẩn đoán từ progress.csv và evals.csv
python -m mario_ppo.plot runs/1-1/confirm/c1-e0-f1-g0-seed4
```

Huấn luyện đơn màn tiêu chuẩn với `train.py`:

```bash
python -m mario_ppo.train --config configs/default.yaml
```

---

## Cấu trúc kho mã

```text
PPO-Mario/
├── mario_ppo/          # Gói mã nguồn chính (wrappers, model, ppo, env, train, train_joint, evaluate, plot)
├── configs/            # Cấu hình mặc định (default.yaml) và cấu hình huấn luyện từng màn / đa màn
├── submission/         # Checkpoint (1-1.pt, 4-1.pt, 2-3.pt), video và JSON đánh giá
├── tests/              # 35 bài kiểm tra chuẩn (wrappers, model, gae, ppo, pipeline)
├── tests_group/        # Bộ kiểm thử bổ sung cho wrapper huấn luyện, train_joint và model.arch
├── experiments/        # Script chẩn đoán (điểm chết, NOOP sweep, critic trace, occlusion, tạo GIF, check_rules)
├── runs/               # Nhật ký huấn luyện (config.yaml, progress.csv, evals.csv, kết quả đánh giá)
├── docs/               # Ảnh GIF minh họa, báo cáo kỹ thuật, phân tích toán học và báo cáo từng màn
├── reports/            # Tổng hợp tài liệu tham khảo
├── research_notes/     # Ghi chú nghiên cứu chuyên đề
└── pyproject.toml      # Khai báo gói, phụ thuộc và cấu hình pytest
```

| Tệp trong `mario_ppo/` | Vai trò | Phân loại |
|---|---|---|
| `evaluate.py`, `train.py` | Giao thức đánh giá cố định và vòng huấn luyện gốc | Giữ nguyên |
| `env.py` | Chuỗi tiền xử lý `make_env` (`eval_mode` giữ nguyên; bật wrapper huấn luyện trong `if not eval_mode:`) | Hoàn thiện |
| `wrappers.py` | `FrameSkip`, `GrayResize`, `ScalarizeReward` và 4 wrapper định hình huấn luyện | Cài đặt + Mở rộng |
| `model.py` | `ActorCritic` với thân Nature-CNN (mặc định) và tùy chọn IMPALA-CNN | Cài đặt + Mở rộng |
| `ppo.py` | `compute_gae`, `clipped_policy_loss`, `value_loss`, `approx_kl_and_clipfrac`, `ppo_loss`, `ppo_update` | Cài đặt + Mở rộng |
| `train_joint.py` | Trình huấn luyện mở rộng (đơn màn / đa màn, KL-LR, lịch entropy, phân bổ bước động) | Viết mới |
| `plot.py` | Vẽ 8 đồ thị theo dõi quá trình huấn luyện (`ep_return`, `x_pos`, `flag_rate`, `entropy`, `approx_kl`, ...) | Viết mới |

---

## Thành phần cài đặt và mở rộng

### Cài đặt cốt lõi

- **Tiền xử lý (`wrappers.py`):** `FrameSkip` lặp hành động 4 khung, cộng thưởng véc-tơ và lấy max điểm ảnh 2 khung cuối chống nhấp nháy sprite NES; `GrayResize` chuyển ảnh xám theo độ sáng (`cv2.COLOR_RGB2GRAY`), thu về $84 \times 84$ bằng `INTER_AREA` và tắt đa luồng OpenCV; `ScalarizeReward` chuyển véc-tơ 5 thành phần `[x_pos, time, death, coin, enemy]` thành số thực $w \cdot r$.
- **Mạng Actor–Critic (`model.py`):** Kiến trúc Nature-CNN (`32@8×8/4 → 64@4×4/2 → 64@3×3/1 → FC 512`, 1.688.232 tham số), khởi tạo trực giao (`gain=0.01` cho policy head, `gain=1.0` cho value head), chuẩn hóa ảnh về `[0, 1]` và tối ưu bố cục bộ nhớ `torch.channels_last`.
- **Thuật toán PPO (`ppo.py`):** GAE phân biệt `terminated` (không bootstrap) và `truncated` (bootstrap từ `final_values`/`last_value`); mục tiêu cắt PPO, mất mát critic (tùy chọn `clip_vloss`), chuẩn hóa lợi thế trên mini-batch, cắt chuẩn gradient và dừng sớm epoch theo `target_kl`.

### Các tính năng mở rộng (tương thích ngược qua khóa cấu hình)

- **Wrapper định hình chỉ bật khi huấn luyện (`wrappers.py`, `env.py`):**
  - `NoProgressTruncation` (`env.max_no_progress_steps`): cắt lượt (`truncated=True`) khi Mario không tiến thêm `x_pos`.
  - `FlagBonus` (`env.flag_bonus`): cộng thưởng vào thành phần `x_pos` khi chạm cờ.
  - `PitFallClaw` (`env.pit_fall_claw`): khấu trừ quãng `x` trôi ngang trong lúc rơi xuống hố rồi chết.
  - `FailureRestart` (`env.failure_restart`): lưu trạng thái trình giả lập định kỳ trên nền an toàn và bắt đầu lại một phần lượt ngay trước điểm vừa chết (học theo chương trình kiểu Go-Explore).
- **Mở rộng thuật toán & kiến trúc (`ppo.py`, `model.py`):** Lịch giảm tuyến tính hệ số entropy (`algo.ent_coef_final`), ghi thêm chỉ số chẩn đoán `explained_var` và `grad_norm`, cùng tùy chọn thân mạng **IMPALA-CNN** 16-32-32 (`model.arch: impala`, giữ nguyên giao diện `forward`/`act`).
- **Huấn luyện nâng cao & đa màn (`train_joint.py`):** Hỗ trợ huấn luyện một mạng trên nhiều màn (`levels`), điều khiển tốc độ học thích nghi theo `approx_kl` (`algo.lr_control`), lịch entropy nhiều đoạn (`algo.ent_schedule`), chiết khấu riêng theo màn có chuẩn hóa thang thưởng (`algo.per_level`), phân bổ bước động theo khoảng cách tới ngưỡng chạm cờ (`allocation`) và dừng chính xác tại mốc bước (`stop_at_step`).
- **Công cụ phân tích & kiểm thử (`plot.py`, `experiments/`, `tests_group/`):** Tự động vẽ đường cong học, kiểm tra vị trí chết (`death_look.py`), quét 31 giá trị NOOP (`noop_sweep.py`), theo dõi giá trị critic (`value_trace.py`), đánh giá đa seed (`eval_seeds.sh`) và chuyển video thành GIF (`video_to_gif.py`).

---

## Cấu hình huấn luyện và thí nghiệm chính

### So sánh cấu hình cuối cùng với cấu hình mặc định

| Tham số | `default.yaml` | `1-1` (`group-1-1-fast`) | `4-1` (`group-4-1-fast`) | `2-3` Chặng 1 (`group-2-3-ro-fast`) | `2-3` Chặng 2 (`group-2-3-ro-fast-sharp-cont`) |
|---|---|---|---|---|---|
| Tập hành động | `simple` (7) | `simple` (7) | `simple` (7) | `right_only` (5) | `right_only` (5) |
| Trọng số `[x, time, death, coin, enemy]` | `[1, 1, 2, 0.05, 0.05]` | `[1, 1, 2, 0, 0]` | `[1, 1, 2, 0, 0]` | `[1, 1, 2, 0, 0]` | `[0.5, 0.5, 1, 0, 0]` |
| `normalize_reward` | `true` | `false` | `false` | `false` | `false` |
| `max_no_progress_steps` / `flag_bonus` | – / – | `200` / `2.0` | `200` / `2.0` | `200` / `2.0` | `200` / `1.0` |
| `failure_restart` | – | – | – | `prob=0.5, pool=4` | `prob=0.5, pool=4` |
| `num_envs × num_steps` | `16 × 256` | `16 × 256` | `16 × 256` | `16 × 128` | `16 × 128` |
| `num_minibatches × update_epochs` | `8 × 4` | `16 × 10` | `16 × 10` | `8 × 10` | `8 × 10` |
| Tốc độ học (`lr` / `lr_control`) | `2.5e-4 → 0` | KL-LR, trần `4e-4` | KL-LR, trần `6e-4` | KL-LR, trần `8e-4` | KL-LR, trần `8e-4` |
| $\gamma$ / $\lambda$ / $\epsilon$ | `0.9` / `0.95` / `0.2` | `0.9` / `0.95` / `0.15` | `0.9` / `0.95` / `0.15` | `0.9` / `0.95` / `0.15` | `0.95` / `0.95` / `0.15` |
| `vf_coef` / `ent_coef` | `0.25` / `0.01` | `0.5` / `0.01 → 0.001` | `0.5` / `0.01 → 0.001` | `0.5` / `0.01 → 0.001` | `0.5` / `-0.004` |
| `target_kl` | `null` | `0.03` | `0.03` | `0.03` | `0.03` |
| Tổng số bước | `5.000.000` | `614.400` | `819.200` | `1.843.200` | `+614.400` (tổng `2.457.600`) |

### Thí nghiệm so sánh trên màn `2-3` (2.457.600 bước)

| Biến thể (đổi đúng 1 yếu tố) | Seed | 200 lượt (`seed` 7 + 11) | Chuẩn (`seed=2026`) | 10 seed × 20 lượt |
|---|---:|---:|:---:|:---:|
| **`env.actions=right_only` (Checkpoint chính)** | **1** | **191 (95,5%)** | **18/20** | **195/200 (min 18)** |
| `env.actions=right_only` | 2 / 3 | 189 / 179 | 19 / 18 | – |
| Đối chứng (`simple`, 2 chặng) | 2 / 1 / gốc | 190 / 162 / 183 | 20 / 16 / 18 | 191 / – / 183 |
| Kiến trúc `model.arch=impala` | 1 / 2 | 192 / 182 | 18 / 19 | 184 (min 15) / – |
| 1 chặng (giữ $\gamma = 0{,}9$) | 1 / 2 | 186 / 170 | 18 / 18 | – |
| 1 chặng + lịch entropy nhiều đoạn (`ent_schedule`) | 1 / 2 | 195 / 182 | 20 / 17 | 189 (min 17) / 184 (min 17) |

### Thí nghiệm mở rộng: Một mạng duy nhất vượt 8/8 màn

Một mạng Nature-CNN duy nhất (không nhận nhãn màn chơi) được huấn luyện trong tổng **9.998.336 bước** trên 8 màn (`1-1`, `3-1`, `3-2`, `4-1`, `5-1`, `5-2`, `6-1`, `1-4`) với cơ chế phân bổ bước động theo khoảng cách tới ngưỡng `0.9` ([group-8-levels-old4m.yaml](configs/group-8-levels-old4m.yaml), [group-8-levels-old4m-final.yaml](configs/group-8-levels-old4m-final.yaml)):

| Màn | Chuẩn (`seed=2026`) | 10 seed × 20 lượt | 200 lượt (`seed` 7 + 11) | Gộp 400 lượt (Wilson 95%) |
|---|:---:|:---:|:---:|:---:|
| **1-1** | 20/20 | 198/200 | 98,5% | 98,8% (97,1–99,5%) |
| **3-1** | 16/20 | 170/200 | 87,0% | 86,0% (82,3–89,1%) |
| **3-2** | 20/20 | 193/200 | 95,5% | 96,0% (93,6–97,5%) |
| **4-1** | 20/20 | 196/200 | 98,0% | 98,0% (96,1–99,0%) |
| **5-1** | 17/20 | 179/200 | 91,0% | 90,3% (86,9–92,8%) |
| **5-2** | 20/20 | 177/200 | 83,5% | 86,0% (82,3–89,1%) |
| **6-1** | 20/20 | 198/200 | 99,0% | 99,0% (97,5–99,6%) |
| **1-4** | 19/20 | 194/200 | 96,5% | 96,8% (94,5–98,1%) |

Cả 8/8 màn đều đạt ngưỡng $\ge 0{,}8$ trên mọi giao thức đánh giá (trên 24 màn chưa từng huấn luyện, tỉ lệ chạm cờ là `0/480`). Phân tích chi tiết và các tài liệu kỹ thuật nằm trong [docs/](docs/) (`config-math.md`, `optimize-1-1.md`, `more-levels.md`, `inside-the-network.md`, `reports/`).

#### Video chấm từng màn của mạng 8/8

Các video do `evaluate.py` nguyên bản ghi khi chạy lệnh chấm của đề (20 lượt, `seed=2026`) trên checkpoint cuối `step_009998336.pt`; mỗi video là lượt chạm cờ đầu tiên của màn đó. Chạy lại ngày 16/12/2026 cho kết quả trùng từng lượt (`x_pos`, `steps`) với cột "Chuẩn" ở bảng trên.

| `1-1` — **20/20** | `3-1` — **16/20** | `3-2` — **20/20** | `4-1` — **20/20** |
|:---:|:---:|:---:|:---:|
| ![Mạng 8 màn vượt 1-1](docs/8-levels/1-1.gif) | ![Mạng 8 màn vượt 3-1](docs/8-levels/3-1.gif) | ![Mạng 8 màn vượt 3-2](docs/8-levels/3-2.gif) | ![Mạng 8 màn vượt 4-1](docs/8-levels/4-1.gif) |
| [Video](docs/8-levels/1-1.mp4) · [JSON](docs/8-levels/ket-qua-1-1.json) | [Video](docs/8-levels/3-1.mp4) · [JSON](docs/8-levels/ket-qua-3-1.json) | [Video](docs/8-levels/3-2.mp4) · [JSON](docs/8-levels/ket-qua-3-2.json) | [Video](docs/8-levels/4-1.mp4) · [JSON](docs/8-levels/ket-qua-4-1.json) |

| `5-1` — **17/20** | `5-2` — **20/20** | `6-1` — **20/20** | `1-4` — **19/20** |
|:---:|:---:|:---:|:---:|
| ![Mạng 8 màn vượt 5-1](docs/8-levels/5-1.gif) | ![Mạng 8 màn vượt 5-2](docs/8-levels/5-2.gif) | ![Mạng 8 màn vượt 6-1](docs/8-levels/6-1.gif) | ![Mạng 8 màn vượt 1-4](docs/8-levels/1-4.gif) |
| [Video](docs/8-levels/5-1.mp4) · [JSON](docs/8-levels/ket-qua-5-1.json) | [Video](docs/8-levels/5-2.mp4) · [JSON](docs/8-levels/ket-qua-5-2.json) | [Video](docs/8-levels/6-1.mp4) · [JSON](docs/8-levels/ket-qua-6-1.json) | [Video](docs/8-levels/1-4.mp4) · [JSON](docs/8-levels/ket-qua-1-4.json) |

Checkpoint của mạng 8/8 có trong kho tại [docs/8-levels/8-levels.pt](docs/8-levels/8-levels.pt) (bản sao nguyên vẹn của `runs/more-levels/eight-from-old-4m/checkpoints/step_009998336.pt`, 9.998.336 bước). Lệnh tạo lại cho một màn:

```bash
python -m mario_ppo.evaluate --ckpt docs/8-levels/8-levels.pt \
    --level 3-1 --episodes 20 --seed 2026 --out docs/8-levels/ket-qua-3-1.json --video docs/8-levels/3-1.mp4
python experiments/video_to_gif.py docs/8-levels/3-1.mp4 docs/8-levels/3-1.gif
```
