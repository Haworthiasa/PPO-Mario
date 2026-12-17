# Thí nghiệm mới cho báo cáo (16/12/2026)

Phần này ghi các thí nghiệm chạy thật sau đợt đọc tài liệu (báo cáo 01–07). Kế hoạch và luật quyết định ở dưới được chốt **trước khi** có kết quả; phần kết quả điền sau.

## Hạ tầng

- **Chạy ở bản sao riêng** `~/PPO-Mario-research` trong WSL (clone của `main` tại `eed0435`), dùng chung `.venv` của `~/PPO-Mario-wsl`. Không đụng `~/PPO-Mario-wsl` (chứa checkpoint g92 và 8 màn duy nhất), không đụng `submission/`.
- **Một thay đổi mã, chỉ cho thí nghiệm:** `ActorCritic(..., obs_size=84)` trong `mario_ppo/model.py`. Lớp kết nối đầy đủ tính theo `obs_size` thay vì cố định 7×7. Mặc định 84 nên mọi checkpoint cũ nạp chặt (`strict`) được: đã kiểm với `submission/1-1.pt`, `2-3.pt`, `4-1.pt`, `docs/8-levels/8-levels.pt` và checkpoint IMPALA 10M. `evaluate.py` không đổi: nó đã truyền `**cfg["model"]` và lấy `env.size` từ checkpoint.
- Mỗi lượt có `code-version.txt` (HEAD, trạng thái, diff của `mario_ppo/`).
- Script: `research/` trong bản sao (`bench_env.py`, `bench_train.sh`, `abl_batch.sh`, `abl_jobs.txt`, `abl_summary.py`, `noop_batch.sh`).
- **Bản chép để giữ lại:**
  - script và bản vá `obs_size.patch` ở `experiments/research-2026-12/` của kho chính;
  - nhật ký học, cấu hình, `code-version.txt` và mọi kết quả chấm ở `du-lieu/`, cạnh tệp này. Không chép checkpoint: tổng khoảng 3,4 GB, chỉ còn trong WSL.
  - Các nhánh đổi cỡ ảnh cần bản vá `obs_size` thì mới chạy lại được.

## Thí nghiệm 1: tốc độ (chạy một mình trên máy)

- Trình giả lập riêng: bước tác tử mỗi giây theo số môi trường (1–32) và theo kích thước ảnh (42–128), hành động ngẫu nhiên, đúng vector env của `train_joint`.
- Cả vòng học ở 1-1, 102.400 bước mỗi biến thể: Nature 16×256 (gốc), IMPALA 16×256, Nature 8×512, Nature 32×128, Nature ảnh 64 và 96, Nature 4 epoch.
- Mục đích: giải mâu thuẫn 580 so với 733 bước/giây giữa các báo cáo, và kiểm câu "đổi độ phân giải gần như không đổi thời gian chạy" (báo cáo 02, Mục 8).

## Thí nghiệm 2: quét NOOP trên hai mạng 8 màn (chỉ chấm)

- `experiments/noop_sweep.py` có sẵn: 31 giá trị NOOP × 10 lượt lấy mẫu như `evaluate.py`, cộng 1 lượt argmax mỗi giá trị (chỉ để chẩn đoán; bản nộp vẫn lấy mẫu).
- Mạng cũ `docs/8-levels/8-levels.pt` và mạng IMPALA 10M; màn 1-4, 5-2, 3-1.
- Giả thuyết cần kiểm (báo cáo 04 Mục 4, báo cáo 07): lỗi 1-4 của mạng IMPALA khóa theo NOOP (7 giá trị hỏng 100%). Đây là lần kiểm có thiết kế, trên các lượt mới không trùng Y.

## Thí nghiệm 3: so sánh có kiểm soát ở 1-1

**Gốc:** `configs/group-1-1-fast.yaml` (cấu hình nộp 1-1, Nature, 614.400 bước), chỉ đổi một khóa mỗi nhánh. Seed huấn luyện 1, 2, 3 cho mọi nhánh; đối chứng chạy lại trong cùng đợt, cùng mã.

| Nhánh | Khóa đổi | Câu hỏi |
|---|---|---|
| control | – | Mốc |
| stack1 | `env.frame_stack=1` | Bỏ hẳn thông tin vận tốc thì sao |
| stack2 | `env.frame_stack=2` | 2 khung có đủ không |
| size64 | `env.size=64 model.obs_size=64` | Ảnh nhỏ hơn 84 có thua không |
| size96 | `env.size=96 model.obs_size=96` | Ảnh lớn hơn 84 có lợi không |
| ep4 | `algo.update_epochs=4` | 10 epoch có cần không (khóa chưa từng đổi, báo cáo 01) |

**Yếu tố gây nhiễu đã biết (ghi trước):**
- Đổi `size` giữ nguyên ba lớp tích chập, nên trường nhìn của mỗi nơ-ron so với khung hình và độ rộng lớp kết nối đầy đủ cũng đổi: Nature có 0,61M tham số ở 64, 1,69M ở 84, 2,18M ở 96.
- Tốc độ học, γ, entropy đều được chỉnh ở 84 × 84 × 4 khung. Một nhánh thua có thể chỉ vì cần chỉnh lại siêu tham số.
- `size` và `frame_stack` đi theo checkpoint vào lúc chấm. Các nhánh này **chỉ dùng cho báo cáo**, không để nộp (báo cáo 01 và 02 xếp chúng vào "phải hỏi giảng viên").
- 1-1 gần trần (Y khoảng 188/200), nên Y khó phân biệt các nhánh tốt. Vì vậy đo thêm tốc độ học t0.8.

## Thí nghiệm 4: quét `target_kl` ở 4-1

Báo cáo 03 thấy `target_kl` 0,03 dừng sớm 54–100% số lần cập nhật giữa lượt, tức nó mới là khóa thật sự đặt độ dài bước, mà nhóm chưa từng đổi nó. 1-1 ở 614k gần trần nên báo cáo 03 đề nghị sàng ở 4-1.

**Gốc:** `research/cfg-4-1-614k.yaml` là đúng cấu hình của `runs/4-1/tuning/best-seed1`: Y 166/200 ở 614.400 bước. Nó chỉ khác `configs/group-4-1-fast.yaml` ở số bước (614.400 so với 819.200) và trần tốc độ học (4e-4 so với 6e-4). Seed 1, 2, 3.

| Nhánh | Khóa đổi |
|---|---|
| control | `target_kl` 0,03 (như mọi cấu hình nộp) |
| kl02 | `algo.target_kl=0.02` |
| kl045 | `algo.target_kl=0.045` |
| kloff | `algo.target_kl=null` (luôn chạy đủ 10 epoch) |

Ghi thêm cơ chế cho mỗi lượt: số epoch thực chạy trung bình, phần lần cập nhật bị dừng sớm, KL trung bình ở đoạn 25–75% lượt. Bộ điều khiển `lr_control` (KL mục tiêu 0,02) vẫn bật ở mọi nhánh. Vì vậy "tắt `target_kl`" nghĩa là để riêng `lr_control` hãm KL, đúng như một nhóm khác sẽ làm nếu bỏ khóa này.

## Luật quyết định (chốt trước khi chạy)

Độ lệch giữa các seed lấy từ 4 lượt cũ của đúng cấu hình nộp (`c1-e0-f1-g0`, seed 2–5, máy WSL):
- Y = 192, 188, 197, 176: trung bình 188,2, độ lệch chuẩn 9,0 trên 200.
- t0.8 (bước đầu tiên mà trung bình trượt 5 dòng của tỉ lệ chạm cờ lúc học đạt 0,8) = 475k, 418k, 434k, 438k: trung bình 441k, độ lệch chuẩn 24k bước.

σ dùng để so là σ gộp từ 4 lượt cũ và 3 lượt đối chứng mới. Với 3 lượt mỗi bên, sai số chuẩn của hiệu là σ·√(2/3): khoảng 7,3/200 cho Y và 20k bước cho t0.8.

- **Y:** gọi là "khác thật" nếu |hiệu trung bình| > 1,96 sai số chuẩn (khoảng 14/200). Từ 1 tới 1,96 sai số chuẩn là "dấu hiệu". Dưới 1 sai số chuẩn là "không phân biệt được với nhiễu".
- **t0.8:** "khác thật" nếu |hiệu| > 1,96 sai số chuẩn (khoảng 39k bước) **và** cả 3 lượt của nhánh cùng phía so với trung bình đối chứng. Một lượt không bao giờ đạt 0,8 được tính là chậm hơn mọi lượt đạt.
- Không đổi luật sau khi thấy số. Mọi nhánh đều báo cáo, kể cả nhánh "không phân biệt được".
- **4-1:** cùng luật. σ của Y lấy từ σ gộp của nhóm (báo cáo 03: 9,6/200, 14 bậc tự do) gộp với 3 lượt đối chứng mới. 4-1 chưa có số đo t0.5 hay t0.8 cũ, nên σ của hai thước đo này chỉ lấy từ 3 lượt đối chứng (2 bậc tự do, rất thô). Vì vậy ở 4-1, kết luận chỉ dựa trên Y. t0.5 và t0.8 chỉ để mô tả.

**Kiểm luật dừng sớm của agent G** (báo cáo 07, Mục 5), chốt từ dữ liệu cũ, chưa từng kiểm trên lượt mới: ở 1-1, dừng nếu seed 7 tại 409.600 bước < 50/100, hoặc tại 307.200 bước < 20/100. Đợt này chấm 100 lượt seed 7 ở cả hai checkpoint đó cho mọi lượt, rồi đếm số lần luật dừng nhầm một lượt về sau có Y ≥ 180.

## Kết quả

### Thí nghiệm 1: tốc độ (16/12, 21:53–22:24, máy chỉ chạy phép đo)

![tốc độ](hinh/08-toc-do.png)

**Trình giả lập riêng**, 1-1, hành động ngẫu nhiên, ảnh 84 (`runs/research/bench/env.json`):

| Số môi trường | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|
| Bước tác tử/giây | 179 | 301 | 496 | 670 | 821 | 799 | 824 | 977 |

- **Bão hòa từ khoảng 12 môi trường** (máy có 8 lõi thật). 32 môi trường chỉ thêm khoảng 20%, nhờ siêu phân luồng.
- **Kích thước ảnh không đổi tốc độ:** 16 môi trường cho 826, 849, 799, 787, 809 bước/giây ở 42, 64, 84, 96, 128. Các số chênh nhau trong khoảng ±4%, tức chi phí co ảnh không đáng kể.

**Cả vòng học**, 1-1, chạy một mình, 102.400 bước đầu của mỗi biến thể (`runs/research/bench/train.json`, tốc độ ổn định sau 4 lần cập nhật đầu):

| Biến thể | Bước/giây | So với gốc |
|---|---|---|
| Nature 16×256 (gốc, như bản nộp) | 529 | – |
| Nature 8×512 (cấu hình cũ) | 425 | −20% |
| Nature 32×128 | 601 | +14% |
| Nature ảnh 64 | 536 | +1% |
| Nature ảnh 96 | 511 | −3% |
| Nature 4 epoch | 560 | +6% |
| IMPALA 16×256 | 321 | −39% |

**Đọc kết quả:**
- **Ở Nature, cập nhật PPO chỉ chiếm khoảng 10% thời gian.** Bớt từ 10 xuống 4 epoch chỉ nhanh thêm 6%.
- **Phần chậm còn lại nằm ở vòng thu dữ liệu chạy tuần tự.** Một vòng học thu được 529 bước/giây, tức khoảng 66% tốc độ của trình giả lập riêng với 16 môi trường (799). Suy luận, chưa đo tách: mỗi bước phải chờ môi trường chậm nhất trả về, rồi chờ một lượt suy luận trên GPU.
- **Thêm môi trường là cách tăng tốc rẻ nhất** (32×128: +14%), nhưng nó đổi cả batch, nên phải coi như đổi siêu tham số.
- **Cỡ ảnh 64 hay 96 gần như không đổi thời gian học** (+1% và −3%). Câu ở báo cáo 02 Mục 8 ("đổi độ phân giải gần như không đổi thời gian chạy") vậy là đúng.
- **IMPALA chậm hơn Nature khoảng 1,65 lần** khi một lượt chạy một mình. Con số này lớn hơn 1,35 lần mà báo cáo 05 suy ra từ cặp lượt 2-3 chạy song song. Hai số không mâu thuẫn: khi hai lượt chia nhau CPU, trình giả lập chậm đi và che bớt phần GPU của IMPALA.
- **Giới hạn:** 100k bước đầu có nhiều lượt chơi ngắn và nhiều lần reset (mỗi lần tới 30 NOOP), nên số tuyệt đối thấp hơn giữa lượt. Ở lượt nộp 1-1, cột `sps` cộng dồn tăng từ 491 lên 676. Vì vậy chỉ nên so tương đối giữa các biến thể. Các con số "580" và "733" bước/giây trong các báo cáo cũ đo ở màn khác và pha khác, nên không mâu thuẫn với nhau.

### Kiểm lại phát hiện "ROM có hằng số PAL" của báo cáo 02

Chạy `make_env("1-1", frame_skip=1)` ở chế độ chấm, giữ hành động phải+B, đọc `info` mỗi khung:
- Mario chạy đều **3 px mỗi khung**, so với 2,5 px/khung của bản NTSC.
- Đồng hồ giảm **mỗi 20 khung**, so với 24 khung ở NTSC.

Cả hai khớp với báo cáo 02. Hệ quả cho báo cáo: mọi phép quy đổi từ tài liệu SMB NTSC (tốc độ, độ dài màn theo giây, khoảng cách giữa hai điểm cất nhảy) phải nhân lại theo 1,2 lần.

### Thí nghiệm 2: quét NOOP trên hai mạng 8 màn (16/12, 22:25–23:05)

![quét NOOP](hinh/08-quet-noop.png)

Mỗi ô là số lượt hỏng trong 10 lượt lấy mẫu ở một giá trị NOOP. Dấu × đánh dấu chỗ lượt argmax cũng hỏng; argmax chỉ dùng để chẩn đoán, bản nộp vẫn lấy mẫu. Dữ liệu ở `runs/research/noop/<mạng>-<màn>/sweep.txt`.

| Màn | Mạng | Chạm cờ khi lấy mẫu (31 × 10) | Y trước đây (200 lượt) | argmax | Giá trị NOOP hỏng ≥ 8/10 |
|---|---|---|---|---|---|
| 1-4 | Nature 8/8 | 303/310 = 97,7% | 193 (96,5%) | 31/31 | không có |
| 1-4 | IMPALA 10M | 238/310 = 76,8% | 152 (76,0%) | 24/31 | 3, 4, 6, 13, 18, 20, 22 (cả 7 giá trị: 0/10) |
| 5-2 | Nature 8/8 | 257/310 = 82,9% | 167 (83,5%) | 27/31 | không có (thấp nhất: NOOP 24, 3/10) |
| 5-2 | IMPALA 10M | 226/310 = 72,9% | 146 (73,0%) | 24/31 | 3, 8, 30 (0/10), 4 (1/10), 9 (2/10) |
| 3-1 | Nature 8/8 | 268/310 = 86,5% | 174 (87,0%) | 31/31 | không có |
| 3-1 | IMPALA 10M | 286/310 = 92,3% | 187 (93,5%) | 31/31 | không có |

**Đọc kết quả:**
- **Phép quét lệch Y không quá 1,2 điểm phần trăm ở cả 6 cặp,** dù các lượt ở đây không trùng lượt nào của Y (dòng số ngẫu nhiên riêng). Vậy Y đo đúng tỉ lệ thật của mạng; kỳ vọng của `evaluate.py` chính là trung bình trên 31 giá trị NOOP.
- **Giả thuyết của báo cáo 04 đứng vững trên lượt mới.** Ở 1-4, mạng IMPALA hỏng ở đúng 7 giá trị NOOP như trong Y: 3, 4, 6, 13, 18, 20, 22, mỗi giá trị 0/10. 24 giá trị còn lại được 238/240.
  - Ở đúng 7 giá trị đó, lượt argmax cũng chết, cùng một chỗ: kẻ địch ở x 2.228 sau 187 bước.
  - Mạng Nature 8/8 không có giá trị nào như vậy.
- **Ở 5-2, mạng IMPALA hỏng theo pha một phần.**
  - Năm giá trị NOOP gần như luôn hỏng: chỉ 3/50 lượt chạm cờ. Trong 47 lượt hỏng, 23 rơi hố ở x khoảng 2.050, 21 chết vì kẻ địch ở x 850–1.050 (cụm thứ hai mà báo cáo 04 đã thấy).
  - 26 giá trị còn lại được 223/260 (86%).
- **Ở 3-1, cả hai mạng chỉ hỏng do lấy mẫu:** argmax chạm cờ 31/31, còn lượt hỏng rải đều trên các giá trị NOOP.

**Hai kiểu hỏng, hai cách chữa.** Phép quét NOOP kèm lượt argmax phân loại được lỗi của một màn trước khi chọn cách chữa:

| Kiểu | Dấu hiệu | Ví dụ | Hướng chữa hợp lý | Hướng vô ích |
|---|---|---|---|---|
| Hỏng tất định theo pha | Có giá trị NOOP hỏng 10/10, argmax cũng hỏng ở đó | 1-4 IMPALA; một phần 5-2 IMPALA | Cho mạng gặp nhiều hơn các pha xấu lúc học: lấy mẫu NOOP theo tỉ lệ hỏng (báo cáo 04, đề xuất 3), hoặc bắt đầu lại ở pha đó | Làm sắc chính sách (β âm, giảm entropy): argmax đã hỏng thì sắc hơn cũng hỏng |
| Hỏng do lấy mẫu | argmax qua mọi pha, lượt hỏng rải đều | 3-1 cả hai mạng; phần lớn 5-2 Nature | Làm sắc ở trạng thái then chốt: một pha β âm muộn (báo cáo 06) | Thêm đa dạng điểm xuất phát |

### Thí nghiệm 3: so sánh có kiểm soát ở 1-1 (16/12 22:25 – 17/12 06:25, hai lượt học song song)

![so sánh 1-1](hinh/08-so-sanh-1-1.png)

- Hình trái: tỉ lệ chạm cờ lúc học. Mỗi seed là một đường mảnh, trung bình nhánh là đường đậm.
- Hình phải: Y từng seed. Dải xám là đối chứng ± 11,5, tức dải 95% cho **trung bình nhánh** theo luật đã chốt; dải này không áp cho từng chấm.
- Dữ liệu (nhật ký học, cấu hình, phiên bản mã, kết quả chấm) ở `du-lieu/abl-1-1/`.

**Đối chứng tái lập được.** Ba lượt mới được 187, 186, 182 (trung bình 185), so với 188,2 của 4 lượt cũ. Từ đó:
- σ gộp của Y là 7,2 (5 bậc tự do). Sai số chuẩn (SE) của hiệu là 5,9, dải 95% là ±11,5.
- σ gộp của t0.8 là 32k bước. Dải 95% là ±52k.

| Nhánh | Y từng seed | Y TB | ΔY | Kết luận Y | t0.8 từng seed (nghìn bước) | Δt0.8 | Kết luận t0.8 |
|---|---|---|---|---|---|---|---|
| control | 187, 186, 182 | 185 | – | – | 483, 401, 455 | – | – |
| stack1 | 197, 194, 194 | 195 | +10 | dấu hiệu (1,7 SE) | 418, 406, 442 | −25k | không phân biệt được |
| stack2 | 184, 180, 182 | 182 | −3 | không phân biệt được | 352, 532, 430 | −8k | không phân biệt được |
| size64 | 174, 192, 176 | 181 | −4 | không phân biệt được | 508, 459, 541 | +56k | khác thật, chậm hơn (2,1 SE) |
| size96 | 193, 193, 187 | 191 | +6 | dấu hiệu (1,0 SE) | 438, 471, 377 | −18k | không phân biệt được |
| ep4 | 141, 162, 172 | 158 | −27 | **khác thật (4,6 SE)** | không đạt, 586, 508 | ≥ +123k | **khác thật, chậm hơn** |

Lượt ep4 không đạt 0,8 được tính là 614k theo luật "chậm hơn mọi lượt đạt", nên +123k là cận dưới.

**Cơ chế.** KL là `approx_kl` trong `progress.csv`, tức trung bình trên mọi mini-batch của mọi epoch đã chạy. Trung vị KL tính trên mọi dòng; hai cột còn lại tính trên 50% giữa lượt.

| Nhánh | KL trung vị (mọi dòng) | Lần cập nhật bị dừng sớm (giữa lượt) | Tốc độ học ở trần (giữa lượt) |
|---|---|---|---|
| control | 0,017–0,019 | 64–69% | 99–100% |
| stack1 | 0,013–0,014 | 1–7% | 100% |
| stack2 | 0,015–0,018 | 23–63% | 100% |
| size64 | 0,010–0,011 | 0–3% | 99–100% |
| size96 | 0,018–0,020 | 64–79% | 73–100% |
| ep4 | 0,005 | 0% | 100% |

**Đọc kết quả:**
- **Chỉ có một kết quả chắc: 4 epoch thua 10 epoch ở cùng trần tốc độ học.** Y kém 27 cờ (4,6 SE; vẫn qua cả ngưỡng t với 5 bậc tự do là 2,57), và t0.8 chậm hơn ít nhất 123k bước.
  - Cơ chế gợi ý lý do là bước quá ngắn, chứ không phải cần đúng 10 epoch; điều này chưa được thử trực tiếp. KL mỗi lần cập nhật chỉ 0,005, dưới ngưỡng 0,0133 mà `lr_control` sẽ tăng tốc độ học, nhưng tốc độ học đã kẹt ở trần.
  - Một nhánh 4 epoch với trần cao hơn có thể đuổi kịp. Không đáng thử, vì Thí nghiệm 1 cho thấy 4 epoch chỉ nhanh hơn 6% thời gian.
  - **Quy tắc rút ra:** khi trình giả lập là nút cổ chai, dùng lại mỗi mẫu nhiều lần gần như miễn phí. Nên giữ nhiều epoch và để `target_kl` làm phanh.
- **Chỉ dùng 1 khung không thua, còn có dấu hiệu hơn** (+10, 1,7 SE). Có ba điều không cho phép nói "không cần thông tin vận tốc":
  - khung đơn vẫn là max của 2 khung thô cuối (`wrappers.py:154`), nên vẫn có vệt chuyển động 1 khung, cộng thêm tư thế của sprite;
  - nhánh này đổi cả độ dài bước: KL 0,013, gần như không bao giờ dừng sớm, chạy đủ 10 epoch;
  - 1-1 là màn dễ nhất.
  
  Câu đúng là "ở 1-1, với cách tiền xử lý này, không cần xếp 4 khung". Kết quả chưa nói gì về các màn cần đoán vận tốc (Lakitu và Spiny ở 4-1, thanh lửa ở 1-4).
- **Xếp 2 khung không khác 4 khung.**
- **Ảnh 64 học chậm hơn, nhưng Y cuối không phân biệt được.**
  - Hiệu t0.8 +56k vượt dải ở 2,1 SE. Nhưng đây là 1 trong 15 phép so (5 nhánh × 3 thước đo), và nó không qua ngưỡng t với 5 bậc tự do (2,57). Nên coi kết quả này là mỏng.
  - Còn hai yếu tố gây nhiễu: ảnh 64 có 0,61M tham số so với 1,69M, và bước của nó ngắn hơn (KL 0,010).
- **Ảnh 96 chỉ có dấu hiệu yếu** (+6, 1,0 SE), và chậm hơn 3% (Thí nghiệm 1).
- **Với câu hỏi "vì sao 84×84":** ở 1-1, Y cuối của ảnh 64, 84 và 96 không phân biệt được. 84 không phải điểm tới hạn. Cũng không có lý do để rời 84: không nhanh hơn, không chắc hơn, và đổi cỡ ảnh thì phải hỏi giảng viên vì cỡ ảnh đi theo checkpoint.

**Kiểm luật dừng sớm của agent G** (đã chốt trước, ở 1-1):

| Luật | Số lượt bị dừng | Dừng nhầm (Y cuối ≥ 180) | Bỏ sót |
|---|---|---|---|
| seed 7 ở 307k < 20/100 | 5/18: ep4-s2, ep4-s3, size64-s2, size64-s3, stack2-s2 | 2: size64-s2 (192), stack2-s2 (180) | – |
| seed 7 ở 410k < 50/100 | 2/18: ep4-s2 (162), ep4-s3 (172) | 0 | lượt tệ nhất, ep4-s1 (Y 141), có 53/100 ở 410k nên không bị dừng |

- Luật này được chỉnh trên cấu hình đối chứng, mà 15/18 lượt ở đây thuộc các nhánh khác.
- Ở 307k, luật quá nhạy: 2 trong 5 lần dừng là nhầm. Ở 410k, luật không dừng nhầm lần nào, nhưng chỉ bắt được 2/3 lượt ep4.
- **Áp thử cho 4-1** (ngoài kế hoạch; luật không được chỉnh cho 4-1):
  - ở 410k, luật dừng 4/12 lượt: cả 3 lượt dưới 150 và kl045-s1 (176). Không dừng nhầm lượt nào có Y ≥ 180;
  - ở 307k, luật dừng 6/12 lượt và nhầm 1 lượt (kl02-s2, Y 186).
- **Kết luận:** mốc 2/3 ngân sách (410k) dùng được làm bộ lọc thảm họa, còn mốc 1/2 (307k) thì không. Điều này khớp với báo cáo 03: chỉ lọc thảm họa, và tương quan hạng ở 67% ngân sách mới đạt +0,57.

### Thí nghiệm 4: `target_kl` ở 4-1 (cùng đợt)

![quét target_kl ở 4-1](hinh/08-quet-kl-4-1.png)

- Dải xám (±21,2) tính bằng σ đã chốt trước. Nếu dùng σ đo trong chính đợt này, dải là khoảng ±40 (xem điểm 1 bên dưới).
- Dữ liệu ở `du-lieu/abl-4-1/`.

**Đính chính phần chốt trước.** Mục luật ghi σ của báo cáo 03 có "14 bậc tự do", nhưng báo cáo 03 ghi 20 bậc tự do (lấy từ 14 nhóm).
- Script đã chạy với 14: σ gộp 14,4, dải ±23,0.
- Tính lại với 20: σ gộp 13,3, SE 10,8, dải ±21,2.
- Cả hai cách cho cùng kết luận. Hình dùng ±21,2.

| Nhánh | Y từng seed | Y TB | ΔY | Kết luận (luật đã chốt) | Dừng sớm (giữa lượt) | Epoch thực (mọi dòng) | KL trung vị (mọi dòng) | Tốc độ học ở trần (giữa lượt) |
|---|---|---|---|---|---|---|---|---|
| control (0,03) | 192, 188, 135 | 171,7 | – | – | 64–72% | 9,2–9,4 | 0,019 | 100% |
| kl02 | 183, 186, 170 | 179,7 | +8 | không phân biệt được (0,7 SE) | 80–92% | 8,1–8,7 | 0,014 | 100% |
| kl045 | 176, 189, 174 | 179,7 | +8 | không phân biệt được (0,7 SE) | 0–3% (1–2 lần mỗi lượt) | 9,97–9,99 | 0,017–0,020 | 44–65% |
| kloff | 104, 179, 144 | 142,3 | −29 | khác thật (2,7 SE) | 0% | 10 | 0,018–0,021 | 33–100% |

**Đọc thêm sau khi thấy số** (phân tích sau, không đổi kết luận theo luật ở trên):
1. **σ 9,6 không đúng cho 4-1 ở 614k.**
   - Con số 9,6 gộp từ 14 nhóm ở 1-1 và 2-3; không có nhóm nào ở 4-1.
   - Trong đợt này, độ lệch chuẩn giữa các seed là 32 ở đối chứng, 38 ở kloff, và 8–9 ở kl02 và kl045.
   - Tỉ số phương sai giữa đối chứng và 9,6² là khoảng 11 (ngưỡng F(2, 20) ở mức 1% là khoảng 5,8).
   - Nếu dùng σ gộp của chính đợt này (4 nhánh, 8 bậc tự do: 25,3), SE của hiệu là 20,7. Khi đó −29 chỉ còn 1,4 SE, tức "dấu hiệu".
2. **kl045 và kloff gần như là cùng một phép xử lý.**
   - kl045 chỉ dừng sớm 1, 2 và 1 lần trong 150 lần cập nhật.
   - KL trung vị, KL lớn nhất (0,030–0,032 so với 0,029–0,033) và tỉ lệ ở trần của kl045 đều chồng lên kloff.
   - Vậy mà Y là 180 so với 142. Hiệu 38 giữa hai nhánh gần như giống nhau này cho biết cỡ của may rủi seed ở đây, và nó cùng cỡ với hiệu giữa kloff và đối chứng.
3. **4-1 ở 614k có đuôi hỏng nặng.** 3/12 lượt dưới 150 (control-s3 135, kloff-s1 104, kloff-s3 144), các lượt còn lại được 170–192. Một nhánh 3 seed trúng 0, 1 hay 2 lượt rơi vào đuôi là chuyện thường.
4. **Lượt `best-seed1` cũ (Y 166) không phải phép lặp của control-s1 (Y 192).** Hai lượt giống nhau từng khóa cấu hình, nhưng khác mã: 468dcc4 kèm sửa chưa commit, so với eed0435; khác 4 tệp, khoảng 490 dòng.

**Kết luận cho 4-1:**
- `target_kl` 0,02, 0,03 và 0,045 không phân biệt được với nhau (dải ±21).
- Tắt hẳn `target_kl` là "khác thật" theo luật. Nhưng hai điểm 1–2 ở trên cho thấy với 3 seed, hiệu này chưa tách được khỏi may rủi seed.
- Thêm một lý do để nghi: tắt `target_kl` chỉ thêm khoảng 1 epoch ở 2/3 số lần cập nhật, và KL trung vị gần như không đổi (xem mục cơ chế bên dưới). Khó mà một thay đổi nhỏ như vậy gây ra −29.
- Cần thêm seed cho đối chứng và kloff rồi mới đưa vào báo cáo như một hiệu ứng.

**Phát hiện cơ chế, không phụ thuộc nhiễu: ở cấu hình nộp, `lr_control` hầu như không hạ tốc độ học; mức KL do trần tốc độ học và 10 epoch đặt ra; `target_kl` chỉ cắt đuôi.**
- `lr_control` chia tốc độ học cho 1,5 khi KL > `kl_target` × `factor` = 0,02 × 1,5 = 0,03. Ngưỡng này đúng bằng `target_kl`.
  - KL trong nhật ký là trung bình mọi epoch đã chạy.
  - `target_kl` dừng ngay khi KL của một epoch vượt 0,03, nên KL trung bình đó hiếm khi vượt 0,03. Ở đối chứng 4-1, KL lớn nhất là 0,024. Ở đối chứng 1-1 có 0–2 lần vượt mỗi lượt, lớn nhất 0,060.
- Vì vậy, ở các nhánh giữ `target_kl` ≤ 0,03, ở cả 1-1 và 4-1, tốc độ học nằm ở trần tuyến tính trong 99–100% số lần cập nhật giữa lượt. Ngoại lệ duy nhất là size96-s3 (73%): lượt này có 1–2 lần KL trung bình vượt 0,03 (lớn nhất 0,035). Sau mỗi lần như vậy, tốc độ học nằm dưới trần một quãng dài.
  - Tốc độ học bắt đầu ở 1,5e-4 và được nhân 1,5 lên trần ngay ở lần cập nhật thứ 4.
  - Từ đó nó đi theo trần `4e-4 × (1 − bước/tổng)`.
- Chỉ khi nới hay tắt `target_kl` (kl045, kloff), bộ điều khiển mới thật sự hạ tốc độ học; tốc độ học khi đó ở trần 33–65% số lần (riêng kloff-s1: 100%).
- **Nhưng `target_kl` cũng không đặt mức KL.**
  - Tắt nó thì KL trung vị gần như không đổi: 0,018–0,021, so với 0,019 ở đối chứng. Chỉ phần đuôi dịch lên: KL lớn nhất từ 0,024 lên 0,029–0,033.
  - Lượt kloff-s1 không có phanh nào (không dừng sớm, tốc độ học ở trần 100%), vậy mà KL lớn nhất vẫn chỉ 0,029.
  - Ở đối chứng, `target_kl` dừng sớm 2/3 số lần cập nhật giữa lượt, nhưng mỗi lần chỉ bớt khoảng 1 epoch (9,2–9,4 epoch thực).
  - Nhánh ep4 (KL 0,005) cho thấy chính số epoch nhân với trần tốc độ học đặt mức KL.
- **Hệ quả:**
  - Lịch tốc độ học thật của bản nộp là "4e-4 giảm tuyến tính về 0".
  - Mức KL khoảng 0,02 là kết quả của trần đó, 10 epoch và phép cắt (`clip_coef` 0,15).
  - `target_kl` 0,03 chặn đuôi, còn `lr_control` gần như không làm gì.
  - Điều này khớp với báo cáo 03 về tốc độ học ở trần (96–100%), giờ có thêm lý do số học. Nhưng nó sửa câu "`target_kl` mới là phanh" của báo cáo 03 và của bản tổng hợp trước: `target_kl` chỉ là cái chốt chặn đuôi.

**Ghi chú về định nghĩa "dừng sớm".**
- Các bảng ở đây tính trên 50% giữa lượt, cùng cách với phần tự kiểm ở `00-tong-hop.md`. Còn `summary.txt` tính trên mọi dòng (đối chứng 1-1: 0,32–0,37), nên số nhỏ hơn.
- Các lượt đối chứng mới dừng sớm nhiều hơn các lượt cũ cùng cấu hình (64–72% so với 45–59%).
  - Mã giữa hai đợt khác nhau.
  - Hai lượt cùng seed (1-1 seed 3 và 4-1 seed 1, cũ và mới) đã khác nhau ngay ở lần cập nhật đầu. Ví dụ value_loss là 0,279 so với 0,273.
  - Vì vậy không tách được phần do đổi mã với phần do tính không tất định của môi trường song song và GPU. Tôi chưa tìm ra nguyên nhân.

### Tóm tắt Thí nghiệm 3–4 cho báo cáo

| Câu hỏi | Trả lời | Độ chắc |
|---|---|---|
| 10 epoch có cần không? | Ở cùng trần tốc độ học, 4 epoch kém 27 cờ, có lẽ vì bước quá ngắn (chưa thử trực tiếp). Bớt epoch chỉ tiết kiệm 6% thời gian | Chắc về hiệu (4,6 SE) |
| Xếp 4 khung có cần không? | Ở 1-1, 1 hay 2 khung không thua (1 khung +10, dấu hiệu). Chưa kiểm ở màn cần đoán vận tốc | Dấu hiệu |
| 84×84 có tốt nhất không? | Ở 1-1, ảnh 64, 84, 96 cho Y cuối như nhau; ảnh 64 có thể học chậm hơn | Không phân biệt được (64 chậm hơn: mỏng) |
| `target_kl` đặt bao nhiêu? | 0,02, 0,03 và 0,045 như nhau ở 4-1. Tắt hẳn có thể hại, cần thêm seed | Không phân biệt được / chưa rõ |
| `lr_control` và `target_kl` làm gì? | Ở cấu hình nộp, `lr_control` hầu như không hạ tốc độ học. Mức KL do trần tốc độ học × 10 epoch đặt ra; `target_kl` chỉ chặn đuôi | Chắc (đọc mã và nhật ký) |
| Dừng sớm ở 2/3 ngân sách được không? | Được, để lọc thảm họa: trên 30 lượt, không dừng nhầm lượt nào có Y ≥ 180, nhưng bỏ sót 1 lượt tệ. Ở 1/2 ngân sách thì không | Dấu hiệu tốt |

Ba dòng `target_kl`, xếp khung và dừng sớm ở bảng trên đã được Thí nghiệm 5 cập nhật: xem "Tóm tắt Thí nghiệm 5 cho báo cáo" ở cuối tệp. Bảng này giữ nguyên để làm hồ sơ.

## Thí nghiệm 5: đợt theo sau ở 4-1 (kế hoạch và luật chốt 17/12, trước khi chạy)

**Lý do.** Thí nghiệm 4 để lại hai câu chưa trả lời:
- tắt `target_kl` có thật sự hại không;
- kết quả "ở 1-1 không cần xếp 4 khung" có còn đúng ở một màn có kẻ địch bay và ném (Lakitu, Spiny) không.

**Các lượt.** 12 lượt mới, cùng gốc `research/cfg-4-1-614k.yaml`, cùng mã với Thí nghiệm 3–4 (eed0435 kèm bản vá `obs_size`), cùng máy:
- control: seed 4, 5, 6;
- kloff (`algo.target_kl=null`): seed 4, 5, 6;
- stack1 (`env.frame_stack=1`): seed 1–6.

Đối chứng dùng chung là control seed 1–6. Seed 1–3 lấy từ Thí nghiệm 4 (chạy 16/12). Thứ tự chạy: stack1 seed 1–3 trước, để nếu phải dừng giữa chừng vẫn có ngay phép so 3 với 3; sau đó đi theo seed.

**Luật quyết định:**
- Thước đo chính là Y. Các thước đo khác chỉ để mô tả.
- **σ lấy từ chính đợt này:** gộp độ lệch trong từng nhánh của mọi nhánh 4-1 cùng mã (control, kl02, kl045, kloff, stack1), không dùng số đo trước. Lý do: Thí nghiệm 4 cho thấy σ 9,6 không đúng cho 4-1. Dự kiến có 19 bậc tự do.
- **Ngưỡng:**
  - "khác thật" nếu |Δ| > t(0,975; bậc tự do) × SE, với SE = σ·√(1/6 + 1/6);
  - "dấu hiệu" nếu |Δ| > 1 SE;
  - ngược lại là "không phân biệt được".
- **Kiểm phụ** (chỉ báo cáo, không đổi kết luận chính):
  - phép Mann–Whitney chính xác hai phía, dựa trên hạng nên ít nhạy với đuôi hỏng;
  - trung vị;
  - số lượt Y < 150 mỗi nhánh.
- Kết luận 3 với 3 của Thí nghiệm 4 về kloff vẫn giữ trong hồ sơ. Thí nghiệm 5 là phép đo 6 với 6 có luật riêng, không dùng để sửa luật cũ.
- Mọi nhánh đều được báo cáo, kể cả nhánh "không phân biệt được". Báo cáo kèm cột cơ chế (KL, dừng sớm, tốc độ học ở trần), vì ở 1-1 nhánh 1 khung đã đổi cả độ dài bước.
- **Luật dừng "seed 7 ở 410k < 50/100"** sẽ được kiểm trên mọi lượt 4-1: đếm số lần dừng, số lần dừng nhầm (Y ≥ 180), và số lần bỏ sót (Y < 150 mà không bị dừng).

**Độ nhạy.** Với σ khoảng 25, dải 95% của phép so 6 với 6 là khoảng ±30. Hiệu nhỏ hơn mức đó sẽ ra "không phân biệt được".

**Dự đoán ghi trước:**
- kloff: "không phân biệt được". Về cơ chế, tắt `target_kl` chỉ thêm khoảng 1 epoch ở 2/3 số lần cập nhật, và KL trung vị không đổi.
- stack1: không đoán. Nếu ở 4-1 cần biết vận tốc (Spiny bị ném ra rồi lăn), stack1 sẽ thua rõ.

**Ước thời gian:** 12 lượt × khoảng 32 phút, 2 lượt song song, cộng phần chấm: khoảng 4 giờ.

### Kết quả Thí nghiệm 5 (17/12, 07:22–10:26; 12/12 lượt học và chấm xong, không lượt nào lỗi)

![Thí nghiệm 5 ở 4-1](hinh/08-thi-nghiem-5-4-1.png)

- Dải xám là đối chứng ± 25,4, tính đúng theo luật đã chốt. Dải này chỉ áp cho nhánh 6 seed. kl02 và kl045 chỉ có 3 seed, cần ± 31,1.
- Dữ liệu ở `du-lieu/abl-4-1/`. Mọi số dưới đây lấy từ khối "Thí nghiệm 5" của `summary.txt`.
  - Khối "từng nhánh" phía trên trong cùng tệp vẫn tính theo luật của Thí nghiệm 4: σ trước 9,6 cộng đối chứng, ngưỡng 1,96, ra σ 14,7. Tôi đã ghi nhãn khối đó trong script; đừng trích số từ đấy.
  - Bản tổng hợp cũ của Thí nghiệm 4 (3 đối chứng) giữ ở `summary-thi-nghiem-4.txt`.

**σ đo trong đợt.**
- Gộp độ lệch trong từng nhánh của 5 nhánh 4-1 (24 lượt): σ = 21,0, đúng 19 bậc tự do như dự kiến, ngưỡng t = 2,093.
- SE của hiệu 6 với 6 là 12,1, dải 95% là ±25,4 (dự kiến khoảng ±30).
- **Kiểm đợt:** đối chứng seed 1–3 (chạy 16/12) trung bình 171,7, seed 4–6 (chạy 17/12) trung bình 173,7. Hai nửa khớp nhau, nên gộp đối chứng của hai ngày là hợp lý. Điều này quan trọng vì cả 6 lượt stack1 đều chạy ngày 17/12.

| Nhánh | Y từng seed (1–6) | Y TB | Trung vị | ΔY | ΔY / SE | Kết luận (luật đã chốt) | Mann–Whitney p | Lượt Y < 150 | Dự đoán ghi trước |
|---|---|---|---|---|---|---|---|---|---|
| control | 192, 188, 135, 155, 172, 194 | 172,7 | 180 | – | – | – | – | 1 | – |
| kloff | 104, 179, 144, 187, 171, 163 | 158,0 | 167 | −14,7 | −1,21 | **dấu hiệu** | 0,31 | 2 | không phân biệt được (trượt nhãn) |
| stack1 | 184, 188, 169, 169, 155, 177 | 173,7 | 173 | +1,0 | +0,08 | không phân biệt được | 0,66 | 0 | không đoán |

Ngoài kế hoạch (3 với 6, cùng σ, SE 14,8, dải ±31,1): kl02 và kl045 cùng được 179,7 (+7, 0,47 SE), đều không phân biệt được. Bảng Thí nghiệm 4 ở trên giữ nguyên.

**Cột cơ chế** (đối chứng là cả 6 seed):

| Nhánh | Dừng sớm (giữa lượt) | Epoch thực (mọi dòng) | KL trung vị (mọi dòng) | KL lớn nhất | Tốc độ học ở trần (giữa lượt) |
|---|---|---|---|---|---|
| control | 61–79% | 9,09–9,37 | 0,018–0,020 | 0,024–0,025 | 100% |
| kloff | 0% | 10 | 0,018–0,021 | 0,029–0,033 | 28–100% (seed 4–6: 28–55%) |
| stack1 | 0–16% | 9,87–10,0 | 0,013–0,016 | 0,022–0,023 | 100% |

**Đọc kết quả**
1. **kloff: dự đoán trượt nhãn. Nhãn "khác thật" của Thí nghiệm 4 bị rút lại, nhưng chưa loại được một hiệu hại cỡ vừa.**
   - Theo luật, −14,7 là 1,21 SE, tức "dấu hiệu", không phải "không phân biệt được" như tôi đã ghi trước. Mann–Whitney cho p 0,31; trung vị là 167 so với 180.
   - Khoảng 95% của hiệu là −40 tới +11 (−14,7 ± 25,4).
   - Tách theo seed (phân tích thêm, ngoài luật):
     - ở seed 4–6, kloff được 187, 171, 163, đối chứng được 155, 172, 194. Cả hai trung bình 173,7, hiệu bằng 0. Nhưng đây là phép so 3 với 3, dải ±36, nên nó không loại được cả −29 của Thí nghiệm 4: ước cũ và ước mới chỉ cách nhau khoảng 1,2 SE;
     - toàn bộ hiệu −14,7 đến từ seed 1–3, chính là ba cặp đã khiến ta chạy đợt này. Vì vậy phép gộp 6 với 6 vẫn còn nghiêng về kết quả cũ.
   - Kết luận:
     - nhãn "khác thật" (2,7 SE) của Thí nghiệm 4 **bị rút lại**, vì nó dựa trên σ 9,6, không đúng cho 4-1;
     - với 6 seed mỗi bên, hiệu chỉ là "dấu hiệu" hại. Chưa có bằng chứng chắc rằng tắt `target_kl` hại, nhưng cũng chưa loại được một hiệu hại dưới khoảng 25 cờ.
   - Cơ chế khớp với lần trước: không dừng sớm lần nào; KL trung vị không đổi, chỉ đuôi dịch lên; tốc độ học ở trần chỉ 28–63% số lần ở 5/6 lượt (kloff-s1: 100%).
2. **stack1 ở 4-1 không phân biệt được với 4 khung (+1,0, dải ±25,4).** Như vậy không có nghĩa là "bằng nhau": một hiệu tới khoảng ±25 vẫn có thể bị che.
   - Ở 1-1, stack1 được +10 (dấu hiệu). Gộp hai màn: ở ngân sách 614k chưa thấy 1 khung thua 4 khung.
   - Dự đoán "nếu 4-1 cần biết vận tốc thì stack1 thua rõ" không xảy ra.
   - Cơ chế giống ở 1-1: KL thấp hơn, gần như không bị `target_kl` dừng sớm nên chạy gần đủ 10 epoch, tốc độ học ở trần như đối chứng.
   - Nhận xét chưa kiểm định:
     - độ lệch chuẩn giữa các seed của stack1 là 12,0, so với 23,6 ở đối chứng. Tỉ số phương sai 3,9 vẫn dưới ngưỡng F(5, 5) là 7,15 (5% hai phía);
     - không lượt stack1 nào dưới 150;
     - cả 6 lượt stack1 đạt 0,8 lúc học, so với 4/6 ở đối chứng và 3/6 ở kloff.
     - Chưa đủ để nói 1 khung ổn định hơn.
   - Lời giải thích có thể (chưa thử):
     - mỗi quan sát đã là max của 2 khung thô cuối (`FrameSkip`), nên vật đang bay hay lăn để lại vệt;
     - dáng của Mario (chạy, nhảy, rơi) cũng cho biết pha chuyển động.
   - Tốc độ không so sạch được, vì các lượt stack1 chạy song song với những lượt khác nhau và với vòng chấm ở những lúc khác nhau.
3. **σ của 4-1 không đều giữa các nhánh.**
   - Độ lệch chuẩn từng nhánh: đối chứng 23,6, kloff 30,3, stack1 12,0, kl02 8,5, kl045 8,1.
   - Các nhánh có lượt rơi vào đuôi hỏng (dưới 150) kéo σ gộp lên.
   - σ gộp 21,0 lớn gấp khoảng 2,2 lần con số 9,6 của 1-1 và 2-3.
4. **Luật dừng "seed 7 ở 410k < 50" kém đi trên dữ liệu mới** (bảng ngay dưới).
   - Ở 4-1, luật dừng 1/3 số lượt.
   - Trên 12 lượt mới, nó không bắt được thảm họa nào (vì không có) nhưng dừng nhầm một lượt tốt (188).
   - Mốc 307k (< 20) trên 12 lượt mới: dừng 5 lượt, trong đó 2 lượt tốt (control-s6 194, stack1-s1 184).
   - Ngưỡng 50 (báo cáo 07 đề cho 1-1) có vẻ quá gắt cho 4-1, nơi nhiều lượt tốt vẫn dưới 50 lúc 410k. Ngưỡng phải chỉnh theo màn. Với dữ liệu hiện có, chỉ nên dùng luật này để báo động lượt rất tệ, không để chọn lượt.

Luật dừng ở 4-1, theo tập lượt:

| Tập lượt 4-1 | Số lượt | Dừng | Bắt đúng (Y < 150) | Vùng xám (150–179) | Dừng nhầm (Y ≥ 180) | Bỏ sót (Y < 150, không dừng) |
|---|---|---|---|---|---|---|
| Thí nghiệm 4 (12 lượt đã dùng để kiểm luật lần đầu) | 12 | 4 | 3 | 1 (kl045-s1 176) | 0 | 0 |
| Thí nghiệm 5 (12 lượt mới) | 12 | 4 | 0 (không lượt mới nào dưới 150) | 3 (control-s4 155, kloff-s6 163, stack1-s5 155) | 1 (stack1-s2 188) | 0 |
| Cả hai | 24 | 8 | 3 | 4 | 1 | 0 |

### Tóm tắt Thí nghiệm 5 cho báo cáo

| Câu hỏi | Trả lời | Độ chắc |
|---|---|---|
| Tắt `target_kl` ở 4-1 có hại không? | Theo luật: dấu hiệu (−15, 1,2 SE; khoảng 95% −40 tới +11). Trên seed mới (4–6) hiệu bằng 0, nhưng dải của phép so 3 với 3 đó là ±36. Nhãn "khác thật" của Thí nghiệm 4 bị rút lại | Chưa rõ: không chắc là hại, chưa loại được hại dưới khoảng 25 |
| Xếp 4 khung có cần không? | Ở 4-1: +1, không phân biệt được (dải ±25). Ở 1-1: +10, dấu hiệu (dải ±11,5). Chưa thấy 1 khung thua ở màn nào | Không phân biệt được |
| Luật dừng ở 2/3 ngân sách có dùng được không? | Ở 4-1 dừng 1/3 số lượt. Trên 12 lượt mới, dừng nhầm 1 lượt tốt và không bắt được lượt hỏng nào | Yếu; phải chỉnh ngưỡng theo màn |
| Nhiễu giữa các seed ở 4-1, 614k | σ 21,0 (19 bậc tự do), khoảng 2,2 lần ở 1-1 và 2-3. So 3 với 3 cần hiệu khoảng ±36 mới thấy; 6 với 6 cần ±25 | Chắc |

## Phân tích thêm không tốn máy (17/12, sau Thí nghiệm 5)

Phần này phân tích sau khi đã thấy số, không có luật chốt trước, và chỉ dùng dữ liệu có sẵn trong `du-lieu/`: không học, không chấm thêm. Coi các điểm dưới đây là gợi ý; muốn đưa vào báo cáo như kết luận thì cần một đợt có luật chốt trước. Script: `experiments/research-2026-12/probes.py` và `probe2b.py`.

1. **Đuôi hỏng của 4-1 chủ yếu là "cất cánh muộn".**
   - Trên 24 lượt 4-1, thời điểm t0.5 tương quan mạnh với Y: Spearman −0,73, Pearson −0,79. Riêng t0.5 giải thích khoảng 60% phương sai của Y (độ lệch còn lại 13,1 so với 20,7).
   - Hai lượt tệ nhất (kloff-s1 104, control-s3 135) có t0.5 muộn nhất (544k, 540k).
   - Ba lượt dưới 150 vẫn đang lên dốc lúc hết ngân sách: ở 100k bước cuối, tỉ lệ chạm cờ lúc học tăng 0,15–0,29 mỗi 100k bước, so với trung vị 0,09 ở các lượt Y ≥ 180.
   - Ở 1-1 thì không như vậy. Bỏ nhánh 4 epoch ra, Spearman chỉ còn −0,18, vì 1-1 đã sát trần.
   - Hệ quả (giả thuyết):
     - ở 4-1 với 614k bước, Y đo tốc độ học nhiều hơn chất lượng cuối, và σ 21 phần lớn do ngân sách (chưa kiểm: đợt lặp lại ở 819k đã bỏ ngày 17/12);
     - luật dừng ở 410k thực chất là ngưỡng thời điểm cất cánh. Ví dụ stack1-s2: seed 7 ở 410k chỉ 37, t0.5 là 471k, nhưng Y cuối 188.
   - Sau khi trừ phần do t0.5, phần dư trung bình của các nhánh chỉ từ −6 tới +5. Y thấp hơn của kloff đi cùng việc cất cánh muộn hơn (t0.5 trung bình 451k so với 418k). t0.5 cũng là kết quả của phép xử lý, nên đây không phải ước lượng nhân quả.
2. **Nhiễu chấm chỉ chiếm khoảng 5% phương sai Y ở 4-1.**
   - Phương sai nhị thức của 200 lượt chấm ứng với độ lệch 4,8. σ gộp là 21,0, vậy độ lệch do huấn luyện khoảng 20,4.
   - Hiệu "seed 7 − seed 11" trong từng lượt có độ lệch 5,3, khớp dự đoán nhị thức 4,8.
   - Ở 1-1, nhiễu chấm chiếm khoảng 25% (3,9 so với 7,9).
   - Hệ quả: ở 4-1, chấm thêm lượt không giúp gì; chỉ thêm seed mới giúp.
3. **Không thấy "may rủi chung" theo số seed giữa các nhánh.**
   - Bố trí 3 nhánh × 6 seed ở 4-1 (control, kloff, stack1): hiệu ứng seed có F = 0,86 (p 0,54), tương quan nội lớp (ICC) ước khoảng 0. Ví dụ seed 1 cho control 192 nhưng kloff 104. Với 6 seed, phép thử này yếu.
   - Mã chỉ đặt `torch.manual_seed` và `np.random.seed`, không bật chế độ tất định của cuDNN. Điều này khớp với việc hai lượt cùng seed tách nhau ngay từ lần cập nhật đầu.
   - Hệ quả: coi mỗi lượt là một lần bốc độc lập. Thiết kế ghép cặp theo seed gần như không giảm nhiễu ở đây.
4. **Chỗ chết ở 4-1** (x của lượt hỏng; cờ ở x 3593; gộp 24 lượt học × 200 lượt chấm).
   - Khoảng nửa số lượt hỏng dừng ở x 2000–2700 (các cụm 2048–2175 và 2368), ở cả ba mốc 307k, 410k, 614k. Đây là chướng ngại khó nhất của màn với cấu hình này.
   - Phần lượt hỏng ở x 1700–2000 giảm dần khi học: 21% ở 307k, 16% ở 410k. Ở 614k, các lượt dưới 150 vẫn chết ở đó 29% (63/217), so với 16% ở các lượt Y ≥ 180. Điều này khớp với điểm 1: lượt đuôi là lượt chậm tiến độ, còn chết ở chướng ngại mà các lượt khác đã qua. Con số này là phần trong số lượt hỏng, nên một vùng có thể nổi lên chỉ vì vùng khác đổi. Đo lại bằng tỉ lệ chết có điều kiện ở mục 7 bên dưới: lượt đuôi kém ở cả bốn vùng giữa màn, không riêng vùng này.
   - 1 khung không đổi chỗ chết một cách rõ ràng.
     - Gộp theo lượt chấm thì phân bố khác đối chứng (χ² p < 0,001), nhưng các lượt chấm trong cùng một lượt học không độc lập.
     - Tính theo từng lượt học (Mann–Whitney trên số lượt hỏng ở mỗi cụm), p là 0,25, 0,42 và 0,74. Khác biệt khi gộp do vài lượt đối chứng gây ra (control-s3, control-s4).
   - Chướng ngại ở các cụm x đã có trong `runs/level-maps/4-1.json` và báo cáo 4-1 (Mục 5); xem mục 7 bên dưới, không cần dựng ảnh.
5. **Các mạng một màn 614k không hỏng khóa theo NOOP.**
   - Kiểm hoán vị trên tỉ lệ hỏng theo giá trị NOOP (200 lượt chấm mỗi lượt học): 3/24 lượt 4-1 và 1/18 lượt 1-1 có p < 0,01. Do may thì kỳ vọng khoảng 0,4 lượt trên 42, nên có một chút phụ thuộc pha ở vài lượt.
   - Nhưng thống kê chỉ gấp 1,6–2,2 lần mức nền, và chỉ đúng một giá trị NOOP hỏng mọi lần (kloff-s1, NOOP 7).
   - Khác hẳn mạng 8 màn IMPALA ở 1-4, nơi lượt hỏng khóa 100% vào 7 giá trị NOOP. Ở các mạng một màn này, hỏng chủ yếu do lấy mẫu, không do pha xuất phát.
6. **Một tín hiệu dừng miễn phí.**
   - Tỉ lệ chạm cờ lúc học ở 410k (trung bình trượt 5 dòng, không cần chấm thêm) có Spearman với Y là +0,59 ở 4-1 và +0,69 ở 1-1. Seed 7 ở 410k cho +0,76 và +0,54.
   - Ở 4-1, ngưỡng "< 0,3" dừng 3/24 lượt, bắt 2/3 lượt dưới 150 và không dừng nhầm lượt nào có Y ≥ 180. Ngưỡng này chọn trên chính dữ liệu đó, nên chưa có giá trị ngoài mẫu.

## Phân tích mở rộng lần 2 (17/12): chướng ngại ở 4-1, cất cánh ở 2-3, cú sụp 1-4 của mạng IMPALA

Như phần trên: phân tích sau khi đã thấy số, không có luật chốt trước, không học, không chấm thêm. Script: `experiments/research-2026-12/zones41.py`, `takeoff23.py`, `bowser14.py`.

### 7. 4-1: chết ở chướng ngại nào (tỉ lệ chết có điều kiện)

Vùng lấy từ `runs/level-maps/4-1.json`. Tên chướng ngại lấy từ báo cáo 4-1 (Mục 5) và `docs/optimize-1-1.md` (Lakitu ném gai suốt màn; ống có cây ăn thịt ở x ≈ 1840, 2050, 2640; hố ở x ≈ 2900). x cuối chỉ cho biết chỗ chết, không cho biết vì sao chết. Tỉ lệ = số lượt chết trong vùng / số lượt tới đầu vùng, gộp 24 lượt học 4-1 (seed 7 ở 307k và 410k; seed 7 + 11 ở 614k).

| Vùng (x) | Chướng ngại | 307k | 410k | 614k |
|---|---|---|---|---|
| 384–576 | – | 2,4% | 1,0% | 0,3% |
| 1248–1344 | – | 2,5% | 1,4% | 0,5% |
| 1760–1984 | ống x ≈ 1840 | 17,1% | 7,3% | 2,3% |
| 1984–2272 | ống x ≈ 2050 và gai Lakitu | 36,4% | 18,5% | 5,6% |
| 2368–2496 | chưa rõ | 16,2% | 7,5% | 2,3% |
| 2592–2720 | ống x ≈ 2640 | 17,7% | 5,7% | 1,5% |
| 2784–2944 | hố x ≈ 2900 | 26,6% | 8,9% | 1,6% |
| 3008–3136 | – | 8,3% | 2,4% | 0,7% |

- Vùng ống x ≈ 2050 cộng gai Lakitu khó nhất ở cả ba mốc, khớp với báo cáo 4-1.
- Chia phương sai giữa các lượt ở 614k theo vùng (dùng −log(1 − tỉ lệ), cộng được qua các vùng): vùng 1984–2272 chiếm 32%, 1760–1984 27%, 2368–2496 20%; mỗi vùng còn lại ≤ 7,3%.
- **Sửa lại điểm 4:** ba lượt Y < 150 (control-s3, kloff-s1, kloff-s3) kém hơn 9 lượt Y ≥ 180 ở cả bốn vùng giữa màn, x 1760–2720 (Mann–Whitney theo lượt, p 0,016–0,026 mỗi vùng; chỉ để mô tả, vì hai nhóm chia theo Y mà Y do chính các tỉ lệ này tạo ra). Mỗi lượt đuôi tệ hơn lượt tốt tệ nhất ở ít nhất 3 trong 4 vùng đó. Nghĩa là lượt đuôi chậm ở mọi chỗ, không kẹt ở một chướng ngại, khớp với điểm 1 (cất cánh muộn).
- Ở 410k, tỉ lệ chết ở vùng ống x ≈ 1840 có Spearman −0,80 với Y cuối, cao nhất trong 8 vùng. Con số này được chọn sau khi xem cả 8 vùng nên bị thổi lên, và nó vẫn cần lần chấm ở 410k.
- Hệ quả: ở 4-1 không có một chướng ngại riêng nào để nhắm (thưởng riêng, bắt đầu lại ở một chỗ).

### 8. 2-3: thời điểm cất cánh không dự đoán Y cuối

- Dữ liệu: các lượt 2-3 có chấm seed 7 và 11 ở 2.457.600 bước trong `runs/2-3/tuning`. Mỗi lượt được lần ngược theo `resume` về lượt gốc học từ đầu; t0.5 tính trên lượt gốc.
- Kiểm bằng dữ liệu rằng tỉ lệ chạm cờ lúc học chỉ tính lượt từ đầu màn, như lúc chấm: ở cả 22 lượt gốc, số cuối trong `progress.csv` bằng đúng tỉ lệ của 100 lượt `restart = 0` cuối trong `episodes.csv` (tính cả lượt bắt đầu lại thì thấp hơn 0,04–0,25). Kiểm này cần vì 6 lượt gốc không có `code-version.txt` và một lượt chạy trên 468dcc4 có sửa chưa commit.
- 26 lượt từ 22 lượt gốc, cấu hình khác nhau (một hoặc hai chặng, Nature hoặc IMPALA, `simple` hoặc `right_only`).
- Spearman(t0.5, Y) = −0,13 (p 0,53); mỗi lượt gốc một điểm (Y trung bình các nhánh): +0,01. Tỉ lệ chạm cờ lúc học ở 1,84M thì có +0,67.
- t0.5 ở 2-3 nằm trong 0,38–0,96M, tức 15–39% ngân sách. Ở 4-1 614k, t0.5 trung bình 418k (đối chứng) đến 451k (kloff), tức khoảng 70% ngân sách.
- Cách đọc (giả thuyết): thời điểm cất cánh chỉ quyết định Y khi nó sát cuối ngân sách. Ở 2-3, mọi lượt cất cánh sớm, nên Y đo chất lượng cuối. Độ lệch Y giữa các lượt 2-3 là 8,8 (gộp cả các cấu hình), so với 21 ở 4-1.
- Hạn chế: gộp nhiều cấu hình, nên cấu hình và thời điểm cất cánh lẫn vào nhau.
- Cặp cùng cấu hình, cùng seed: lượt gốc của nhóm (`batch2048-restart-1.84m-seed1` rồi `cont-gamma95sharp-2.46m-seed1`) và lượt chạy lại C1 (`rerun-…`) cho Y 183 và 162. Hai lượt khác máy và khác phiên bản mã, nên không tách được phần do không tất định.

### 9. Mạng IMPALA 8 màn: 1-4 sụp đột ngột ở 5,4M, cùng lúc với kiểu chết "187 bước"

Nguồn: `runs/8-levels/impala-opt-10m-seed1/` (`progress.csv`, `episodes.csv`, `allocation.csv`). Chỉ có một lượt.

| Đoạn | Lượt từ đầu màn | Chạm cờ | Chết ở x 2224–2236 / mọi lượt chết | Số bước hay gặp nhất của các lượt chết đó | Lượt bắt đầu lại (chạm cờ) |
|---|---|---|---|---|---|
| 1–2M | 453 | 0,60 | 36/180 (20%) | 192 | 192 (0,45) |
| 2–3M | 416 | 0,81 | 33/79 (42%) | 192 | 108 (0,54) |
| 3–4M | 462 | 0,83 | 24/80 (30%) | 191–192 | 82 (0,59) |
| 4–5M | 469 | 0,87 | 35/62 (56%) | 191 | 80 (0,64) |
| 5–6M | 822 | 0,49 | 356/419 (85%) | 187 (337 lượt) | 296 (0,05) |
| 6–7M | 1.065 | 0,42 | 556/620 (90%) | 187 (538 lượt) | 524 (0,02) |
| 7–8M | 1.250 | 0,40 | 637/751 (85%) | 187 (612 lượt) | 657 (0,01) |
| 8–9M | 817 | 0,72 | 146/229 (64%) | 187 (140 lượt) | 342 (0,13) |
| 9–10M | 1.052 | 0,74 | 235/271 (87%) | 187 (223 lượt) | 380 (0,10) |

- **Cú sụp rất nhanh.** Theo từng lượt từ đầu màn (`episodes.csv`, khối 20 lượt): 20/20 chạm cờ ở khối kết thúc tại bước 5.347.328, 16/20 tại 5.398.096, 8/20 tại 5.437.840, 4/20 tại 5.466.880. Tức là mất khoảng 50–70k bước tổng. (Cột `flag_rate` của `progress.csv` là trung bình 100 lượt gần nhất, trễ khoảng 200k bước ở 1-4, nên không dùng nó để định mốc.)
- **Những gì xảy ra quanh cú sụp (chưa tách được):**
  - `lr_control` nâng tốc độ học ×1,5 (3,3e-5 → 4,9e-5) ở bước 5.332.992, khoảng 60k bước trước cú sụp. Mức 4,9e-5 không mới: lượt đã giữ mức đó suốt 3,5–4,8M mà 1-4 không sụp.
  - 5-2 tăng bền từ khoảng 5,45M (12/67 lượt từ đầu màn chạm cờ, rồi 16/67, 20/53 theo từng 50k bước), tức cùng lúc hoặc ngay sau cú sụp. Trước đó nó dao động 0–15% (5/50, 4/45, 0/57, 2/61, 9/59 từ 5,15M). Giả thuyết "xung đột với 5-2" của báo cáo 04 khớp về thời gian, nhưng 5-2 không lên trước.
  - 3-1 không đổi trước cú sụp (47–65% theo từng 50k bước ở 5,15–5,45M).
  - Một lượt không chứng minh được nhân quả.
- **Không thấy 1-4 bị bỏ đói bất thường.** Phần bước của 1-4 trong 100k bước ngay trước cú sụp (5,30–5,40M) là 0,079, thấp hơn trung bình 3–5M (0,097) nhưng vẫn trong dải của các cửa sổ 100k trước đó (0,063–0,139). Sau cú sụp, phần bước tăng gấp đôi (0,19–0,22), mà 1-4 chỉ hồi lên 0,72–0,74 ở 8–10M.
- **Kiểu chết "187 bước" hiện ra cùng cú sụp.** Lượt chết đúng 187 bước ở x 2224–2236 đầu tiên (trừ một lượt lẻ ở 5.203.504) rơi vào bước 5.388.784. Từ đó nó chiếm 85–90% số lượt chết (64% ở 8–9M). Đây đúng là kiểu hỏng khi chấm checkpoint cuối: cả 48 lượt chết ở x 2228–2232 sau đúng 187 bước (báo cáo 04).
  - Trước 5M, các lượt chết ở chỗ này đã dồn vào một độ dài (28/35 lượt ở 4–5M đi 191 bước). Có thể lúc đó đã có một kiểu khóa khác.
  - `episodes.csv` không ghi NOOP và không có lần chấm nào trước cú sụp, nên chưa biết các lượt 191 bước có khóa theo NOOP không.
- **Lượt bắt đầu lại của 1-4 trong 5,0–8,0M:** 1.477 lượt (mọi lượt `restart = 1` của 1-4; báo cáo 04 đếm 1.393 với bộ lọc riêng). Chạm cờ 2,4%, trung bình 10 bước, tổng 14.739 bước, tức 0,5% số bước của đoạn đó. Chúng là hậu quả của cú sụp.
- Checkpoint 5.001.216 (trước cú sụp) và 5.500.928 (giữa cú sụp) vẫn còn trong WSL (`~/PPO-Mario-wsl/runs/8-levels/impala-opt-10m-seed1/checkpoints/`).

### 10. Hệ quả cho các việc mở rộng (00, Mục 12)

- **Dòng 7, lấy mẫu NOOP theo tỉ lệ hỏng ở 1-4:**
  - Làm như thiết kế (1-4 một màn, Nature) thì có lẽ không có gì để sửa. Các mạng một màn không khóa theo NOOP (điểm 5), và old4m ở 1-4 cũng không (p 0,73, báo cáo 04).
  - Khóa pha ở mạng IMPALA hiện ra cùng cú sụp. Vì vậy nếu làm thì phải rẽ nhánh từ một checkpoint của mạng IMPALA.
- **Việc mới, tùy chọn (00, Mục 12, dòng 11): tìm nguyên nhân cú sụp.** Mạng IMPALA không phải mạng nộp (mạng 8/8 nộp là `eight-from-old-4m`, Nature), nên việc này chỉ phục vụ báo cáo.
  - Rẽ nhánh từ checkpoint 5.001.216: một nhánh giữ nguyên, một nhánh bỏ 5-2, và nếu muốn tách giải thích "tốc độ học" thì thêm một nhánh giữ 5-2 mà khóa tốc độ học ở 3,3e-5.
  - Nối tiếp khôi phục mạng, bộ tối ưu (gồm tốc độ học) và số bước. Nó không khôi phục cửa sổ phân bổ, kho bắt đầu lại hay trạng thái ngẫu nhiên (`train_joint.py`, dòng 347–352). Hai nhánh cùng lệch khỏi lượt gốc như nhau.
  - Bỏ một màn khi nối tiếp đã có tiền lệ (`configs/group-9-levels-drop-5-2.yaml`). Nhưng với 7 màn, 16 môi trường không chia đều, nên phải đổi số môi trường (đổi luôn cỡ lô), hoặc giữ 5-2 mà chặn phần bước của nó.
  - Bỏ 5-2 cũng đổi đường KL, nên đổi cả tốc độ học; vì vậy nhánh bỏ 5-2 một mình không tách được hai giải thích.
  - Cú sụp có thể không lặp lại chỉ do may rủi, nên cần ít nhất 2 seed mỗi nhánh: 2 nhánh là 4 × 1M bước, khoảng 3 giờ; 3 nhánh là 6 × 1M bước, khoảng 4,5 giờ (IMPALA khoảng 390 bước/giây). Luật đọc chốt trước: nếu cả hai seed của nhánh giữ nguyên đều không sụp, phép thử không cho thông tin.
  - Có thể chấm 1-4 ở checkpoint 5.001.216 trước (200 lượt, vài phút) để chắc điểm rẽ nhánh còn tốt. Mọi việc ở đây đều cần bạn duyệt.
- **Dòng 8, 8 màn `impala-opt` với Nature, 1 seed:** cú sụp cho thấy một lượt 8 màn có thể mất cả một màn đột ngột. Một seed mỗi kiến trúc không tách được kiến trúc khỏi may rủi. Giá trị thấp nếu chỉ chạy 1 seed.
- **Dòng 9, bỏ điểm bắt đầu lại chắc chết:** chỉ thu hồi được khoảng 0,5% số bước, và các điểm đó là hậu quả của cú sụp. Hạ ưu tiên xuống thấp.
- **4-1:** không có chướng ngại riêng để nhắm (mục 7). Không đề xuất chạy thêm.
