# Outline báo cáo đồ án Mario PPO

Ngày lập: 16/12/2026. Commit: `50564de`.

Ký hiệu trạng thái:
- ✅ dùng lại từ bản nháp `docs/report-rl/report-rl.tex`.
- ♻️ có trong bản nháp nhưng phải sửa (chủ yếu 2-3 đã đổi sang `right_only`).
- ❌ chưa có, phải viết hoặc vẽ mới.

Quy ước: "Theo docs:" là số đọc từ tệp. "Đánh giá:" là ý kiến.
Y = tỉ lệ chạm cờ trên 200 lượt (100 lượt seed 7 + 100 lượt seed 11).

---

## 0. Yêu cầu của đề (de-bai.md)

### 0.1 Quy định hình thức (Mục 6, 7)

- PDF, tối đa **8 trang**.
- Nộp kèm: mã, `config.yaml` + `progress.csv` + `evals.csv` của mỗi lần chạy nộp, checkpoint, JSON và video của `evaluate.py`, tệp trình chiếu.
- Báo cáo phải ghi rõ: màn thưởng, cách khởi tạo (từ đầu hay chuyển giao), tổng số bước (Mục 3.3, guideline 6.5).

### 0.2 Sáu mục bắt buộc (Mục 6) → 25 điểm hạng mục D

| # | Mục của đề | Mục trong outline |
|---|---|---|
| 1 | Cài đặt: từng thành phần, lựa chọn, lỗi đã gặp, bảng `pytest` | §2 |
| 2 | Thiết lập: bảng cấu hình cuối mỗi màn, phần cứng, số bước, thời gian, bước/giây | §3 |
| 3 | Đường cong học: lợi tức, x, tỉ lệ chạm cờ, entropy, approxKL, tỉ lệ cắt; mỗi hình có nhận xét | §4 |
| 4 | Thí nghiệm so sánh: đổi một lựa chọn, giả thuyết, kết quả, kết luận, 2 seed nếu kịp | §5 |
| 5 | Phân tích thất bại: **histogram x cuối lượt**, vì sao, đã thử gì | §6 |
| 6 | Phân công | §8 |

### 0.3 Kết quả hiện có so với điểm (Mục 5)

| Hạng mục | Màn | Kết quả lệnh chấm | Điểm dự kiến |
|---|---|---|---|
| B | 1-1 | 20/20 | 25/25 |
| C | 4-1 (trong danh sách) | 19/20 | 15/15 |
| Thưởng | 2-3 (ngoài danh sách) | 18/20 | +10 |

Theo docs: `submission/ket-qua-*.json`. `pytest -q`: 35/35 qua (chạy lại 16/12, 80 giây).

---

## 1. Quyết định về bản nháp

Theo docs: nhóm đã có bản nháp 8 trang `docs/report-rl/report-rl.tex` và bản đầy đủ 17 trang `report-rl-full.tex`.

Ba vấn đề của bản nháp:
1. **Bố cục theo kiểu bài báo**, không theo 6 mục của đề. Người chấm đọc theo 6 mục.
2. **Toàn bộ phần 2-3 đã cũ.** Bản nháp mô tả mạng D13 (`simple`, Y 0,915, 10 seed 183/200). Mạng nộp hiện là `right_only` (Y 0,955, 10 seed 195/200). Kiểm chứng: `submission/2-3.pt` có `env.actions = right_only`; commit `0983080`.
3. **Mục phân công còn trống** (`[nhóm điền]`).

Đề xuất (Đánh giá): giữ phần lớn nội dung, sắp lại theo §2–§8 dưới đây, cắt phần nhiều màn còn 0,5 trang.

---

## 2. Cài đặt (≈ 0,75 trang) — mục đề #1

- ✅ Mô tả ngắn từng thành phần:
  - `FrameSkip`: lặp 4 khung, lấy max 2 khung cuối để khử nhấp nháy sprite (`mario_ppo/wrappers.py:142-157`).
  - `GrayResize`: độ sáng, `INTER_AREA` về 84×84 (`wrappers.py:160-179`).
  - `ScalarizeReward`: w·r (`wrappers.py:182-203`).
  - Nature-CNN, 1.688.232 tham số, khởi tạo trực giao, gain 0,01 ở đầu chính sách (`model.py:55-77`).
  - GAE tách `terminated` (không bootstrap) và `truncated` (bootstrap) (`ppo.py:33-45`).
  - Mất mát cắt, critic, entropy, chuẩn hóa lợi thế theo mini-batch, dừng epoch theo `target_kl` (`ppo.py:48-68, 94-96, 184-185`).
- ✅ Lựa chọn chính và lý do 1 dòng:
  - Tốc độ học theo approxKL. Lý do: KL ≈ Sη², S tăng 8 lần (1-1) và 56 lần (4-1) khi entropy giảm.
  - Entropy giảm 0,01 → 0,001. Lý do: chấm bằng lấy mẫu, Pr(cờ) ≈ p^K.
  - Wrapper chỉ khi học: cắt lượt sau 200 bước không tiến, thưởng cờ +2, `FailureRestart` (chỉ 2-3).
- ♻️ Lỗi đã gặp (rút gọn từ bảng `tab:fail` và báo cáo agent):
  - M1: tiền xử lý khác script chấm. 96/100 với bộ chấm riêng, **4/100** với `evaluate.py`. Bài học: chỉ tin `evaluate.py`.
  - Nhánh LTD: frame skip 2 chia đôi tầm nhìn; lô 1.000 mẫu; đổi 8 khóa cùng lúc → 0/20 ở 1M bước.
  - Tiến trình nền bỏ qua tín hiệu ngắt, chạy gấp 5,6 lần → thêm `stop_at_step`.
  - `PitFallClaw` dựa vào `info` sai ở 19/60 lượt chết (`wrappers.py:272-275`).
- ❌ **Bảng `pytest` theo tệp** (số đếm 16/12):

  | Tệp | Số bài | Kết quả |
  |---|---|---|
  | `test_wrappers.py` | 7 | qua |
  | `test_model.py` | 5 | qua |
  | `test_gae.py` | 8 | qua |
  | `test_ppo.py` | 10 | qua |
  | `test_pipeline.py` | 5 | qua |
  | Tổng | 35 | 35/35 |

  Không dùng các số "6/6", "48 bài", "17,7 giây" trong docs cũ.

## 3. Thiết lập huấn luyện (≈ 0,75 trang) — mục đề #2

- ♻️ Bảng cấu hình cuối mỗi màn. Lấy bảng trong `README.md` (cột 1-1, 4-1, 2-3 chặng 1, 2-3 chặng 2). Bảng `tab:config` của bản nháp ghi 2-3 là 7 hành động: sửa thành 5 (`right_only`).
- ❌ Dòng bắt buộc cho từng màn:

  | Màn | Khởi tạo | Tổng bước | Thời gian | sps |
  |---|---|---|---|---|
  | 1-1 | từ đầu | 614.400 | ≈ 42 phút | 245,7 |
  | 4-1 | từ đầu | 819.200 | ≈ 62 phút | 219,3 |
  | 2-3 | chặng 1 từ đầu (1.843.200) + chặng 2 nối từ checkpoint chặng 1 của nhóm (614.400) | 2.457.600 | ≈ 63 + 75 phút | 490,9 / 136,4 |

  Theo mã: sps = (bước mới từ lúc tiến trình bắt đầu) / (thời gian tiến trình) (`train_joint.py:416, 509`). Lần nối tiếp chỉ tính bước mới, nên thời gian = bước chặng / sps. Số sps lấy ở dòng cuối `progress.csv`. Thư mục: `runs/1-1/confirm/c1-e0-f1-g0-seed4`, `runs/4-1/tuning/fast-819k`, `runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1`, `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1`.
  Đánh giá: sps 490,9 của 2-3 chặng 1 cao gấp 2 lần các lượt khác. Công thức đúng; nguyên nhân chưa rõ (lô 16×128, máy rảnh hơn?). Ghi số đo, không giải thích.
- ❌ Bảng phần cứng: AMD Ryzen 5 4600H (6 lõi/12 luồng), GTX 1650 Ti 4 GB, WSL2. Theo docs: cả 4 lượt nộp có `device: cuda`. Docs cũ ghi "không dùng GPU": bỏ câu này. Đo 8.192 bước: CPU 139,4 bước/s, GPU 244,9 bước/s; 82 % thời gian là trình giả lập (`docs/config-review.md:180-183`).
- ✅ Giao thức riêng của nhóm: Y (200 lượt, seed 7 + 11) để chọn cấu hình; 10 seed × 20 lượt; khoảng Wilson 95 %; chọn bằng seed khác 2026.

## 4. Đường cong học (≈ 1,25 trang) — mục đề #3

- ♻️ Hình `figures/curves.pdf` (6 chỉ số × 3 mạng nộp). Phải vẽ lại đường 2-3 từ hai thư mục `ro-*` ở §3. `make_figures.py:128-137` hiện đọc các lượt `simple`.
- ✅ Nhận xét dùng lại (đã có số trong bản nháp):
  - approxKL lên dải 0,02–0,023 sau 50–150 nghìn bước rồi đứng yên. Bộ KL nằm ở trần 147/150 lần cập nhật (`docs/optimize-1-1.md:170`).
  - Tỉ lệ cắt đỉnh 0,36–0,39 rồi giảm theo tốc độ học.
  - Entropy từ ln 7 = 1,95 xuống 0,44 (1-1), 0,42 (4-1). 2-3 `right_only`: 0,19 cuối chặng 1, 0,156 cuối chặng 2 (cột 6 `progress.csv`); tối đa ln 5 = 1,61.
  - Tỉ lệ chạm cờ lúc học vượt 0,8 ở 385 nghìn bước (1-1), 504 nghìn bước (4-1).
- ✅ Insight hay nhất của mục này (Đánh giá): **1-1 và 4-1 có một "cú nhảy"**, 2-3 thì không.
  - 1-1: chạm cờ tăng từ 5 lên 55/100 giữa 0,20M và 0,31M, đúng lúc vùng x 1792–2047 hết giết Mario (45 → 10 → 1–2 lượt chết).
  - 2-3: tăng nhiều nhất giữa hai checkpoint chỉ +0,17; chỗ chết rải trên 6–8 vùng.
  - Giải thích: Pr(cờ) = ∏(1 − d_z). Bỏ vùng chặn lớn nhất thì tích nhảy vọt.
- Cảnh báo cần ghi: số lúc học có cắt lượt và NOOP, không so được trực tiếp với số chấm.

## 5. Thí nghiệm so sánh (≈ 1,5 trang) — mục đề #4

### 5.1 Thí nghiệm chính: γ 0,9 so với 0,97 trên 2-1 (❌ chưa có trong bản nháp 8 trang)

- Thiết kế: cùng checkpoint 6.303.744, cùng cắt 200. Diff config chỉ khác dòng `gamma` (đã kiểm `runs/2-1/wall-cut-200/config.yaml` và `gamma-0.97-cut-200/config.yaml`).
- Nguồn mạng: mỗi nhánh nối từ checkpoint 6.303.744 của **mạng 8 màn cũ** (có 2-1), rồi học riêng 2-1 thêm ≈ 1,5M bước.
- Giả thuyết ghi trước (trích `docs/extension-directions.md:55-56`): "γ = 0,9 nhìn quá ngắn: phần thưởng cách 30 bước chỉ còn 4 % (0,9³⁰)"; dự đoán γ 0,97 giúp lấy đà ở tường lò xo (x 3026), không giúp đoạn rùa có cánh (x 2666, phản xạ).
- Câu hỏi ghi trước ban đầu là ngưỡng cắt lượt (200 so với 2000, dòng 66-92). Giả thuyết đó sai ở seed 2 (p = 0,06). Kể cả phần sai: đề cho phép.
- Kết quả, 2 seed huấn luyện (`docs/reports/report-2-1.md:110-126`):

  | γ | Seed 1 | Seed 2 | Qua tường ngay |
  |---|---|---|---|
  | 0,9 | 83/200 | 83/200 | 1/120; 7/136 |
  | 0,97 | 149/200 | 147/200 | 148/149; 141/147 |

  Fisher p = 3·10⁻¹¹ (seed 1).
- Kết luận: γ dài giải được chướng ngại cần chờ.
- Hạn chế phải ghi: 2-1 không phải màn nộp; Y vẫn < 0,8; các nhánh này quên 7 màn khác (71,9 → 3,0–14,9 cờ/100).

### 5.2 Đối chiếu: γ 0,97 trên 1-1 làm hỏng (✅ bảng giai thừa `tab:factorial`)

- Hiệu ứng B: **−0,510** (SE 0,035). Lưu ý: yếu tố này đổi cả γ lẫn thang thưởng ×0,3, không cùng phép đổi với 5.1.
- Cơ chế: tỉ phần tín hiệu trong gradient tụt từ 15 % xuống 4 % ở 0,4M bước.
- **Insight ghép 5.1 + 5.2** (Đánh giá): tác dụng của γ phụ thuộc màn. Màn cần chờ (tường 2-1) cần γ lớn. Màn không cần chờ (1-1) thì γ lớn chỉ thêm nhiễu.
- Kèm 2 hiệu ứng mạnh nhất của bảng giai thừa: tốc độ học theo KL +0,140; entropy giảm +0,119.

### 5.3 Phụ: `right_only` so với `simple` trên 2-3 (♻️)

- `right_only` seed 1/2/3: Y 191/189/179. `simple`: 183 (gốc), 190 (seed 2).
- 162 là **chạy lại cùng seed 1 trên GPU khác**, không phải seed mới. Ghi rõ.
- Hiệu 0,04, t ≈ 0,9: **chưa có ý nghĩa thống kê**.
- Không dùng dòng "1 chặng" và `ent_schedule` của README làm thí nghiệm một biến: hai dòng này đổi nhiều thứ cùng lúc.

### 5.4 Phụ: chuyển giao 1-1 → 4-1 so với học từ đầu (✅, ghi là quan sát)

- Chuyển giao: x sau 100 nghìn bước 2065 so với 876, nhưng kẹt 74–84/100 và quên 1-1 (19/20 → 0–2/20).
- Hai lượt khác 4 thứ, 1 seed. Ghi "quan sát", không ghi "kết luận".

## 6. Phân tích thất bại (≈ 2 trang) — mục đề #5

- ❌ **Histogram x cuối lượt** (đề yêu cầu đúng loại hình này). Lệnh chấm 20 lượt chỉ có 0–2 lượt hỏng, nên gộp thêm:
  - JSON 10 seed × 20 lượt của 3 mạng nộp (`runs/eval-seeds/1-1-new-seed4`, `4-1-fast-819k`, `2-3-ro-g95sharp-2.46m-seed1`).
  - Một checkpoint còn nhiều lượt chết: 1-1 M2 ở 1,2M bước (11 lượt chết); bản đồ xác suất chết 6.100 lượt.
  - Giữ hình đếm chết theo vùng `level-*.pdf` làm hình bổ sung.
- ✅ 1-1: bốn vùng chết x 1760–1824 (4,0 %), 2688–2784 (3,3 %), 2432–2496 (3,1 %), 1920–2048 (2,9 %). Mạng nộp chết ở x 2470, 1956, 2018.
- ✅ **Insight: hỏng do lấy mẫu khác hỏng do kỹ năng.** Cùng điểm xuất phát: argmax 97/100, lấy mẫu 89/100 (1-1 M2). 4-1 chuyển giao: 95 so với 81. 2-3: 96 so với 86. Cách sửa: giảm entropy.
- ✅ 4-1: vùng ống cây ăn thịt + gai Lakitu x 1984–2272. Chết 9,8 % ở 614 nghìn bước, 0/198 ở 819 nghìn bước. Vùng này có α = 0,88 < 1: mối nguy đổi chỗ mỗi lượt.
- ♻️ 2-3, mạng nộp `right_only` (đã kiểm 16/12):
  - 10 seed × 20 lượt: hỏng 5/200 ở x 1336, 1979, 2122, 2744, 3303 (`runs/eval-seeds/2-3-ro-g95sharp-2.46m-seed1`; JSON seed 2026 khớp `submission/ket-qua-2-3.json`).
  - Y set (seed 7 + 11): hỏng 9/200 ở x 1336, 1979, 2741, 2744, 2744, 2744, 3192, 3239, 3586 (`runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1/eval/`).
  - **Insight:** không lượt nào ở hố 2304–2592, chỗ giết chính của các lượt `simple`. Chỗ chết mới dồn ở x 2741–2744 (5/14 lượt hỏng gộp). Cần xem video để biết vật cản ở đó.
  - Bỏ đoạn "bệ cao x 2409–2546 là chỗ chết còn lại" của bản nháp.
  - Không dùng `runs/eval-seeds/2-3-submission`: thư mục này không khớp mạng nộp hiện tại.
- ✅ 2-3, đã thử gì: lô 2.048 mẫu (0,665 → 0,705), `FailureRestart` (→ 0,780), nối chặng 2 với γ 0,95 (0,875 so với đối chứng 0,845), entropy −0,004 (0,915). Entropy âm quá sớm (D7) khóa vào cú nhảy sai.
- ✅ Màn bỏ: 1-3 0/100 ở mọi checkpoint. Với γ 0,9, nhảy rồi rơi có lợi tức 2,83, cao hơn nhảy đáp đúng 2,72 (`docs/reports/report-1-3.md:90-91`).

## 7. Mở rộng: một mạng cho 8 màn (≤ 0,5 trang) — không có điểm riêng

- ✅ Một Nature-CNN, không nhận nhãn màn, 9.998.336 bước, 8/8 màn ≥ 0,8 (Y thấp nhất 5-2 0,835, 3-1 0,87).
- ♻️ Ghi đúng cách tạo: nối từ checkpoint 4.001.792 của lượt cũ có 2-1, bỏ 2-1, học thêm 5.996.544 bước (`docs/more-levels.md:1305-1307`).
- ✅ Chia bước theo khoảng cách tới ngưỡng 0,9 thay cho theo tỉ lệ trượt. Lượt đầu chia theo 1 − f dồn 29 % bước vào 2-1, màn đang có độ dốc ≈ 0.
- ♻️ Tổng quát hóa: 0/480 trên 24 màn khác. Sửa câu "chưa từng huấn luyện": 2-1 có trong 24 màn này và mạng đã học 2-1 trong 4M bước đầu.
- Insight phụ (chọn 1, nếu còn chỗ): trộn 2 màn trong cùng lần cập nhật không gây quên, trái với chuyển giao tuần tự.

## 8. Phân công (≈ 0,25 trang) — mục đề #6

- ❌ Không tệp nào ghi phân công. Cần nhóm cung cấp 4 tên và phần việc.
- Không suy ra từ số commit.

## 9. Giới hạn và tái lập (≈ 0,5 trang, gộp với kết luận)

- Chọn seed: 1-1 seed 4 là tốt nhất trong 3 seed (0,940 / 0,985 / 0,880, trung bình 0,935). 2-3 `right_only` seed 1 là tốt nhất trong 3 seed (trung bình 0,93). Báo trung bình làm ước lượng ít thiên lệch.
- Tái lập: cùng seed, khác GPU cho kết quả khác (2-3 chặng 1: Y 0,835 so với 0,75; chặng 2: 0,915 so với 0,81).
- 4-1, 2-3 và lượt nhiều màn: chủ yếu 1 seed huấn luyện.

---

## 10. Ngân sách trang

| Phần | Trang |
|---|---|
| Mở đầu + bảng kết quả chính | 0,5 |
| §2 Cài đặt | 0,75 |
| §3 Thiết lập | 0,75 |
| §4 Đường cong | 1,25 |
| §5 So sánh | 1,5 |
| §6 Thất bại | 2 |
| §7 Nhiều màn | 0,5 |
| §8–9 Phân công, giới hạn, kết luận, tài liệu | 0,75 |
| Tổng | 8 |

## 11. Việc cần làm trước khi viết

1. Vẽ lại `curves.pdf` và `level-2-3.pdf` từ hai thư mục `ro-*`.
2. Vẽ histogram x cuối lượt (§6).
3. Tính thời gian chạy 2-3; kiểm sps 490,9.
4. Sửa bảng kết quả chính: 2-3 = 18/20; 195/200; Y 0,955.
5. Hỏi nhóm: phân công, cách ghi nhận việc dùng AI.
6. Kiểm tái lập 1-1 (quy định 3.5.4): khi chạy, `train_joint.py` có thay đổi chưa commit (`runs/1-1/confirm/c1-e0-f1-g0-seed4/code-version.txt`). Xác định thay đổi đó có ảnh hưởng huấn luyện không. Chưa đưa vào báo cáo.
