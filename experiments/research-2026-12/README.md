# Script của đợt thí nghiệm 16–17/12/2026

Bản chép của thư mục `research/` trong bản sao riêng `~/PPO-Mario-research` (WSL, clone của `main` tại `eed0435`). Kết quả và cách đọc ở `research_notes/phan-tich-sau-2026-12/08-thi-nghiem-moi.md`. Dữ liệu (nhật ký học, cấu hình, kết quả chấm, không có checkpoint) ở `research_notes/phan-tich-sau-2026-12/du-lieu/`.

Các script giả định chạy từ gốc của bản sao: đường dẫn `research/...` và `runs/research/...`, và Python ở `~/PPO-Mario-wsl/.venv`. Muốn chạy lại thì chép thư mục này thành `research/` trong một bản sao của kho.

| Tệp | Việc |
|---|---|
| `obs_size.patch` | Bản vá `mario_ppo/model.py`: thêm `obs_size` (mặc định 84) để Nature/IMPALA nhận ảnh khác 84. Checkpoint cũ vẫn nạp chặt được. Chỉ cần cho các nhánh `size64`, `size96` |
| `bench_env.py`, `bench_train.sh`, `summarize_bench.py`, `plot_bench.py` | Thí nghiệm 1: tốc độ trình giả lập và cả vòng học |
| `noop_batch.sh`, `plot_noop.py` | Thí nghiệm 2: quét 31 NOOP × 10 lượt trên hai mạng 8 màn |
| `abl_jobs.txt`, `abl_batch.sh`, `eval_helper.sh`, `abl_stop.sh` | Thí nghiệm 3–4: 30 lượt học (1-1 và 4-1) rồi chấm; Thí nghiệm 5: 12 dòng cuối của `abl_jobs.txt` (4-1, chạy 17/12). Lượt đã có thư mục thì được bỏ qua. `eval_helper.sh` chấm song song phần còn thiếu |
| `cfg-4-1-614k.yaml` | Cấu hình gốc của Thí nghiệm 4 và 5 |
| `abl_summary.py`, `plot_abl.py` | Tổng hợp theo luật đã chốt và vẽ hình. Với 4-1, khối "Thí nghiệm 5" ở cuối là luật của Thí nghiệm 5 (σ đo trong đợt, ngưỡng t); khối "từng nhánh" ở trên là luật của Thí nghiệm 4. `plot_abl.py` cần matplotlib, venv WSL không có; tôi chạy nó bằng Python của Windows qua đường dẫn `\\wsl.localhost\...` |

Chạy đợt so sánh (trong bản sao, ở WSL):

```bash
mkdir -p runs/research
setsid nohup bash research/abl_batch.sh >> runs/research/batch.log 2>&1 < /dev/null &
setsid nohup bash research/eval_helper.sh >> runs/research/eval_helper.log 2>&1 < /dev/null &   # tùy chọn
bash research/abl_stop.sh   # dừng cả đợt
```
