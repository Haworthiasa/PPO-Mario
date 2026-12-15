# Guideline nhóm: đồ án Mario PPO

Tài liệu này dành cho 4 thành viên. Đọc hết một lần trước khi chạy lần huấn luyện đầu tiên.
Đề bài: `de-bai.md`. Lệnh cơ bản: `README.md`.

Quy ước trong tài liệu:
- "Theo mã:" là sự thật, kèm vị trí trong mã.
- "Đánh giá:" là ý kiến hoặc kinh nghiệm, cần kiểm chứng bằng số liệu của nhóm.

---

## 0. Năm quy tắc không được vi phạm

1. Không sửa `mario_ppo/evaluate.py`. Không sửa nhánh `eval_mode` trong `mario_ppo/env.py`.
2. Đặt mọi mẹo huấn luyện trong khối `if not eval_mode:` của `make_env`.
3. Mạng chỉ nhận khung hình đã tiền xử lý. Không đưa RAM, tọa độ hay `info` vào mạng.
4. Không dùng trọng số từ ngoài nhóm.
5. Mỗi checkpoint nộp phải có `config.yaml` và commit mã tái tạo được nó.

Vi phạm quy tắc 1–4 có thể làm mất điểm cả hạng mục.

---

## 1. Quản lý mã (code maintenance)

### 1.1 Nhánh và commit

- Giữ `main` luôn xanh: `pytest -q` qua 100 %.
- Tạo một nhánh cho mỗi thay đổi: `feat/<tên>` cho mã, `exp/<màn>-<tên>` cho thí nghiệm.
- Chạy `pytest -q` trước mỗi lần push.
- Mở pull request (PR) vào `main`. Một thành viên khác đọc PR trước khi merge.
- Viết commit message ngắn, nói "làm gì" và "vì sao".

### 1.2 Thêm mẹo huấn luyện hoặc kiến trúc mới

- Viết wrapper mới ở cuối `mario_ppo/wrappers.py`.
- Bật wrapper bằng một khóa cấu hình mới. Đặt giá trị mặc định = tắt.
- Lý do: cấu hình cũ phải chạy ra đúng hành vi cũ. Nếu không, checkpoint cũ không tái tạo được.
- Thêm kiến trúc mạng mới bằng một khóa, ví dụ `model.arch: nature | impala`.
- Giữ lớp mạng cũ. Checkpoint cũ chỉ nạp được với đúng kiến trúc cũ.
- Viết ít nhất một bài kiểm tra cho mỗi wrapper mới trong `tests/`.

### 1.3 Push gì, không push gì

| Loại tệp | Push lên git? | Ghi chú |
|---|---|---|
| Mã nguồn `mario_ppo/`, `tests/` | Có | qua PR |
| Cấu hình thí nghiệm `configs/<màn>-<tên>.yaml` | Có | một tệp cho mỗi cấu hình |
| `runs/` (checkpoint, video) | Không | `.gitignore` đã chặn; checkpoint nặng |
| `config.yaml`, `progress.csv`, `evals.csv` của lần chạy quan trọng | Có, vào `results/<màn>/<run>/` | tệp nhỏ; cần cho báo cáo và bài nộp |
| JSON và video từ `evaluate.py` | JSON: có. Video: lên Drive | |
| Checkpoint tốt nhất | Lên Drive chung | ghi đường dẫn vào nhật ký thí nghiệm |

### 1.4 Đặt tên lần chạy

- Luôn đặt `run_dir` rõ ràng: `run_dir=runs/<màn>/<người>-<thí nghiệm>-s<seed>`.
- Ví dụ: `runs/1-1/an-gamma099-s1`.
- Không để tên mặc định theo thời điểm. Tên thời điểm không nói lần chạy thử gì.

### 1.5 Nhật ký thí nghiệm (bắt buộc)

Mỗi thành viên ghi một dòng vào `docs/experiments.md` khi bắt đầu một lần chạy:

| run_dir | người | commit | máy (CPU/GPU) | thay đổi so với gốc | giả thuyết | số bước | sps | flag_rate 20 lượt | ghi chú |
|---|---|---|---|---|---|---|---|---|---|

- Lấy commit bằng `git rev-parse --short HEAD`.
- Commit mọi thay đổi trước khi chạy. Theo mã: `config.yaml` không lưu commit hash.
- Ghi giả thuyết TRƯỚC khi xem kết quả. Báo cáo Mục 6 cần giả thuyết, kết quả, kết luận.

### 1.6 Chạy tiếp và học chuyển giao: hai bẫy

Theo mã (`train.py:89-93`): `resume=` nạp trọng số, optimizer VÀ `global_step`.

**Bẫy 1: chuyển giao 1-1 → màn khác bằng `resume=`.**
- `global_step` bắt đầu từ số bước của 1-1, ví dụ 3 triệu.
- Theo mã (`ppo.py:155`): `lr = lr0 · (1 − step/total)`. Tốc độ học bắt đầu thấp hơn dự kiến.
- Tên checkpoint và trục x của đồ thị cũng lệch theo.
- Cách xử lý đề xuất: thêm khóa `init_from=<ckpt>` chỉ nạp `model`, đặt `global_step = 0`, tạo optimizer mới.
- Ghi rõ cách khởi tạo trong báo cáo (đề bài Mục 3.3 yêu cầu).

**Bẫy 2: chạy tiếp sau khi bị ngắt.**
- Đặt lại đúng `run_dir` cũ. Khi đó `progress.csv` ghi nối tiếp.
- Giữ nguyên `algo.total_steps`. Đổi giá trị này làm đổi lịch tốc độ học.
- Sau khi chạy tiếp, 100 lượt gần nhất và thống kê `NormalizeReward` bắt đầu lại từ rỗng. Đường cong có thể nhảy một đoạn ngắn.

---

## 2. Siêu tham số

Giá trị mặc định ở `configs/default.yaml`. Ghi đè trên dòng lệnh, ví dụ `algo.gamma=0.99`.

**Quy tắc thí nghiệm:** đổi MỘT tham số mỗi lần. Đổi hai tham số thì không biết tham số nào gây ra kết quả.

### 2.1 Thuật toán (`algo.*`)

| Khóa | Mặc định | Ý nghĩa | Khoảng hợp lý | Khi nào đổi |
|---|---|---|---|---|
| `gamma` | 0.9 | hệ số chiết khấu. Tầm nhìn ≈ 1/(1−γ) bước | 0.9–0.99 | 0.9 → nhìn ≈ 10 bước = 40 khung ≈ 0,7 giây. Tăng lên 0.95–0.99 khi màn cần chờ (cây ăn thịt, thanh lửa, hố lớn) |
| `gae_lambda` | 0.95 | cân bằng bias và phương sai của lợi thế | 0.9–0.98 | ít khi đổi |
| `clip_coef` (ε) | 0.2 | giới hạn mức đổi chính sách mỗi lần cập nhật | 0.1–0.3 | giảm khi `clipfrac` > 0.3 liên tục |
| `lr` | 2.5e-4 | tốc độ học | 1e-4–3e-4 | giảm khi `approx_kl` > 0.03 liên tục. Dùng 1e-4 khi học chuyển giao |
| `anneal_lr` | true | giảm `lr` tuyến tính về 0 tại `total_steps` | | giữ true. Chọn `total_steps` cẩn thận vì nó quyết định lịch giảm |
| `num_envs` | 16 | số môi trường song song | ≤ số lõi CPU | đặt bằng số lõi vật lý. Mỗi môi trường tốn RAM |
| `num_steps` | 256 | số bước thu trên mỗi môi trường mỗi lần cập nhật | 128–512 | batch = `num_envs × num_steps` = 4096 |
| `num_minibatches` | 8 | số mini-batch mỗi epoch | 4–16 | mini-batch = 4096/8 = 512 mẫu |
| `update_epochs` | 4 | số lần đi qua batch | 3–10 | tăng → học nhanh hơn trên mỗi mẫu, nhưng `approx_kl` và `clipfrac` tăng |
| `ent_coef` | 0.01 | thưởng entropy, giữ thăm dò | 0.005–0.05 | tăng khi entropy rơi nhanh mà `flag_rate` vẫn ≈ 0 (tác tử kẹt) |
| `vf_coef` | 0.25 | trọng số mất mát critic | 0.25–1.0 | tăng khi explained variance thấp lâu |
| `max_grad_norm` | 0.5 | cắt chuẩn gradient | 0.5 | ít khi đổi |
| `norm_adv` | true | chuẩn hóa lợi thế trong mini-batch | | ứng viên cho thí nghiệm so sánh |
| `clip_vloss` | false | cắt mất mát critic kiểu PPO2 | | ít khi đổi |
| `target_kl` | null | dừng epoch sớm khi KL vượt ngưỡng | null hoặc 0.02–0.03 | bật khi KL có đỉnh lớn, nhất là lúc học chuyển giao |
| `total_steps` | 5e6 | ngân sách bước | 1-1: 2–5 triệu. Màn thưởng: ≤ 10 triệu | |

### 2.2 Môi trường (`env.*`)

| Khóa | Mặc định | Ý nghĩa | Khi nào đổi |
|---|---|---|---|
| `actions` | simple (7) | tập hành động | `right_only` (5) học nhanh hơn trên màn thẳng. `complex` (12) khi cần lùi hoặc cúi |
| `frame_skip` | 4 | mỗi hành động lặp 4 khung | giữ 4 |
| `frame_stack` | 4 | số ảnh xếp chồng, cho mạng thấy chuyển động | giữ 4 |
| `weights` | [1, 1, 2, 0.05, 0.05] | trọng số [x_pos, time, death, coin, enemy] | tăng `death` → tác tử thận trọng hơn. Tăng `time` → tác tử vội hơn. Giữ coin/enemy nhỏ để tác tử không lạc mục tiêu |
| `noop_max` | 30 | 0–30 bước NOOP ngẫu nhiên đầu lượt khi huấn luyện | giữ 30: giao thức chấm cũng dùng 0–30 NOOP. Ứng viên cho thí nghiệm so sánh |
| `normalize_reward` | true | chuẩn hóa phần thưởng khi huấn luyện | ứng viên cho thí nghiệm so sánh |

Theo mã (`evaluate.py`): script đánh giá đọc `env` từ cấu hình trong checkpoint. Đổi `actions` hoặc `frame_skip` không làm hỏng đánh giá.

### 2.3 Mẹo định hình phần thưởng (chỉ khi huấn luyện)

| Mẹo | Tác dụng | Rủi ro |
|---|---|---|
| Thưởng khi chạm cờ | tăng tín hiệu cho mục tiêu thật | tín hiệu xa, γ = 0.9 gần như không thấy |
| Cắt lượt khi không tiến N bước | bỏ thời gian kẹt ở ống | N quá nhỏ cắt cả lúc chờ có chủ ý |
| Phạt đứng yên | đẩy tác tử tiến | tác tử nhảy liều vào hố |

Cảnh báo: mẹo cắt lượt làm `flag_rate` và `x_pos` khi huấn luyện không còn so được với đánh giá. Chỉ tin số đánh giá.

### 2.4 Ứng viên cho thí nghiệm so sánh (báo cáo Mục 6)

Chọn một. Chạy 2 seed cho mỗi cấu hình nếu đủ máy.

- `gamma` 0.9 so với 0.99.
- `norm_adv` true so với false.
- `noop_max` 30 so với 0.
- Có và không có một mẹo định hình phần thưởng.
- `actions` simple so với right_only.

---

## 3. Đọc chỉ số sau mỗi lần chạy

### 3.1 Chỉ số có trong `progress.csv`

Theo mã (`train.py:103, 166-171`): lợi tức, độ dài, x và `flag_rate` là trung bình của **100 lượt huấn luyện gần nhất**. Lợi tức là lợi tức thô, chưa chuẩn hóa.

| Chỉ số | Đo gì | Khỏe | Báo động |
|---|---|---|---|
| `ep_return` | tổng phần thưởng mỗi lượt | tăng rồi đi ngang | giảm kéo dài |
| `x_pos` | vị trí x cuối lượt | tăng tới gần vị trí cờ | đi ngang ở một giá trị → có chướng ngại kẹt |
| `flag_rate` | tỉ lệ lượt chạm cờ | tăng tới ≥ 0.9 | |
| `ep_length` | số bước tác tử mỗi lượt | xem cùng `x_pos` | dài mà `x_pos` không tăng → đứng kẹt |
| `entropy` | độ ngẫu nhiên của chính sách. Tối đa ln 7 ≈ 1.95 với `simple` | giảm dần | < 0.3 khi `flag_rate` ≈ 0 → hội tụ sớm vào chính sách tồi |
| `approx_kl` | mức đổi chính sách mỗi lần cập nhật | 0.005–0.02 | > 0.03 liên tục → `lr` quá lớn hoặc quá nhiều epoch. ≈ 0 → không học |
| `clipfrac` | tỉ lệ mẫu bị cắt | 0.05–0.3 | > 0.3 → bước cập nhật quá lớn |
| `value_loss` | mất mát critic | ổn định hoặc giảm | tăng vọt → critic mất ổn định |
| `policy_loss` | mất mát actor | dao động quanh 0 | ít thông tin; không cần vẽ |
| `sps` | bước mỗi giây | 100–500 | giảm dần → máy quá tải hoặc thiếu RAM |
| `lr` | tốc độ học hiện tại | giảm tuyến tính | |

Theo mã (`ppo.py:108`): explained variance KHÔNG có trong `progress.csv`. Muốn vẽ chỉ số này, thêm nó vào `stats` của `ppo_loss`.

### 3.2 Chỉ số trong `evals.csv`

- Mỗi checkpoint chạy 5 lượt đánh giá, không mẹo, không NOOP từ cấu hình huấn luyện.
- Với 5 lượt, mỗi điểm chỉ nhận 0, 0.2, …, 1.0. Nhiễu rất lớn.
- Ví dụ: tác tử có tỉ lệ thật 0.85 vẫn cho ≤ 3/5 với xác suất 17 %.
- Dùng `evals.csv` để phát hiện lần chạy hỏng. Không dùng nó để kết luận "đã vượt màn".

### 3.3 Chính sách lấy mẫu ngẫu nhiên khi chấm

Theo đề bài Mục 4: script chấm lấy mẫu hành động như khi huấn luyện, không chọn argmax.

- Hệ quả: entropy cao lúc cuối làm giảm `flag_rate` khi chấm.
- Đánh giá: đây là lý do tốt để huấn luyện đủ lâu cho entropy xuống thấp, và để `anneal_lr` hoàn tất.

---

## 4. Đọc dashboard mẫu (1-1, lan-1, 1,2 triệu bước)

### 4.1 Kết luận được

- PPO cài đúng. Lợi tức tăng đều từ 13 lên 96. Không có đoạn sụp.
- Cập nhật ổn định. `approx_kl` ≈ 0.01, `clipfrac` ≈ 0.19, cả hai trong vùng khỏe.
- Critic học tốt. Explained variance ≈ 0.73.
- Tác tử đã đi gần hết màn. `x_pos` trung bình ≈ 2.940.
- `ep_length` tăng rồi đi ngang ở ≈ 267 bước. Đánh giá: nhiều lượt kết thúc bằng chạm cờ.
- Entropy 0.656 vẫn đang giảm. Chính sách chưa hội tụ hết.
- Tiêu đề ghi 0,75, đường ghi 0,826. Tiêu đề là giá trị thô mới nhất. Đường là giá trị đã làm trơn.

### 4.2 Chưa kết luận được

- **Chưa kết luận "đã vượt 1-1".**
  - `flag_rate` huấn luyện ≈ 0.83 có NOOP ngẫu nhiên và chuẩn hóa phần thưởng. Giao thức chấm khác.
  - Các chấm đánh giá dùng 5 lượt. Chúng nhảy giữa 0.4 và 1.0 sau 800 nghìn bước.
- **Chưa kết luận "ổn định".** Chỉ có 1 seed.
- **Chưa phân tích thất bại được.** Đồ thị cho trung bình, không cho biết Mario chết ở x nào.

### 4.3 Việc cần làm tiếp cho lần chạy này

1. Chạy giao thức chấm 20 lượt trên MỌI checkpoint từ 800 nghìn bước trở đi.
2. Chọn checkpoint có `flag_rate` cao nhất.
3. Vẽ histogram `x_pos` cuối lượt từ tệp JSON. Các cột cao chỉ ra chỗ Mario hay chết.
4. Xem video tại các chỗ chết đó.
5. Nếu `flag_rate` 20 lượt < 0.9, cho chạy tiếp tới 3–5 triệu bước.

Lệnh chấm cho một checkpoint:

```bash
python -m mario_ppo.evaluate --ckpt runs/1-1/<run>/checkpoints/step_001000000.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4
```

### 4.4 Vì sao cần tỉ lệ thật ≥ 0.9

Xác suất đạt ≥ 16/20 theo tỉ lệ chạm cờ thật p (phân phối nhị thức):

| p thật | P(≥ 16/20) |
|---|---|
| 0.80 | 0.63 |
| 0.85 | 0.83 |
| 0.90 | 0.96 |
| 0.95 | 0.997 |

Đánh giá: script chấm cố định `torch.manual_seed(2026)` và dãy NOOP. Trên cùng phiên bản thư viện, kết quả của nhóm sẽ trùng kết quả giảng viên. Kiểm tra điều này: chạy cùng lệnh trên 2 máy và so JSON.

---

## 5. Danh sách kiểm tra sau mỗi lần chạy

1. Ghi `sps`, số bước, thời gian chạy vào `docs/experiments.md`.
2. Vẽ 6 đường cong: lợi tức, `x_pos`, `flag_rate`, entropy, `approx_kl`, `clipfrac`.
3. Đối chiếu từng chỉ số với cột "Báo động" ở Mục 3.1.
4. Xem video của checkpoint cuối.
5. Chạy giao thức chấm 20 lượt trên các checkpoint ứng viên.
6. Vẽ histogram `x_pos` cuối lượt.
7. Viết 3–5 câu nhận xét vào nhật ký. Dùng lại các câu này cho báo cáo.
8. Copy `config.yaml`, `progress.csv`, `evals.csv`, JSON vào `results/`. Tải checkpoint tốt nhất lên Drive.

---

## 6. Các việc quan trọng khác

### 6.1 Chọn màn thưởng sớm

- Trong tuần 2, chạy thử 1 triệu bước trên 2–3 màn ứng viên, mỗi máy một màn.
- So `x_pos` sau 1 triệu bước. Chọn màn có tiến bộ nhanh nhất.
- Thử cả hai cách: khởi tạo từ checkpoint 1-1 và huấn luyện từ đầu. Đây cũng là một thí nghiệm so sánh.

### 6.2 Ngân sách

- Màn thưởng: tối đa 10 triệu bước tác tử.
- Đánh giá: tính cả bước của mọi lần chạy tiếp vào ngân sách. Ghi tổng số bước trong báo cáo.

### 6.3 Phân máy

- Mỗi máy chạy một cấu hình cùng lúc.
- Đặt `num_envs` ≤ số lõi CPU vật lý của máy.
- Ghi cấu hình phần cứng vào nhật ký. Báo cáo cần bảng phần cứng và tốc độ.

### 6.4 Thu dữ liệu cho báo cáo từ đầu

- Báo cáo cần đường cong, thí nghiệm so sánh, phân tích thất bại, phân công.
- Lưu hình và nhận xét sau mỗi lần chạy. Không để đến tuần 4.
- Ghi phần việc của từng người vào nhật ký. Báo cáo cần mục phân công.

### 6.5 Kiểm tra trước khi nộp

- [ ] `git diff 4093e7d -- mario_ppo/evaluate.py` không có thay đổi.
- [ ] Nhánh `eval_mode` trong `env.py` không có thay đổi.
- [ ] `pytest -q` qua 100 %.
- [ ] Mỗi checkpoint nộp có `config.yaml`, `progress.csv`, `evals.csv`.
- [ ] Mỗi checkpoint nộp có JSON và video từ đúng lệnh chấm ở Mục 4 của đề.
- [ ] Mã ở commit nộp tái tạo được mỗi checkpoint từ cấu hình của nó.
- [ ] Báo cáo ghi rõ màn thưởng, cách khởi tạo và tổng số bước.
