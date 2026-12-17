# Thống kê chấm điểm, thiết kế thí nghiệm và ngân sách tính toán: nhóm nên quyết định "cái gì có tác dụng" thế nào

Ngày 16/12/2026. Tôi đọc `de-bai.md` (Mục 3.4, 3.5, 4, 5, 6), `docs/config-math.md` Mục 6, `docs/config-review.md` Mục 6, `docs/optimize-1-1.md` (Mục 1, 4, 11, 13.4, 32, 33), `docs/reports/report-1-1.md`, `report-2-3.md`, `report-4-1.md`, `research_notes/Mario PPO paper review/architecture_and_eval.md`, `experiments/estimator_noise.py`, `experiments/eval_seeds_summary.py`, `mario_ppo/evaluate.py`, phần ghi nhật ký của `mario_ppo/train_joint.py`, cùng 1.256 tệp JSON chấm, các `progress.csv`, `episodes.csv` trong `runs/` và thư mục `rerun/` (chưa commit). **Không huấn luyện, không chấm thêm lượt nào, không chạy trình giả lập.** Mọi con số mới do các script phân tích offline trong thư mục nháp của tôi tính ra (`C:\Users\dungbt06\AppData\Local\Temp\claude\s\975750620292\scratchpad\agent-G\*.py`, kết quả ở `*_out.txt` cùng chỗ).

Quy ước như brief chung: **Y** = số lượt chạm cờ trên 200 lượt (seed 7 × 100 + seed 11 × 100); **Đề** = 20 lượt seed 2026; **10 seed** = 20 lượt mỗi seed 2026, 1–9; **gộp 380** = Y + 10 seed − seed 7 của 10 seed. "Điểm" là điểm phần trăm của tỉ lệ chạm cờ.

Nhãn nguồn: **[ngoài]** = tài liệu ngoài, ghi chỗ đã đọc; **[kho]** = số đọc từ tệp trong repo; **[suy luận]** = suy luận của tôi.

Ghi chú về dữ liệu: JSON của `evaluate.py` chỉ lưu `flag_rate`, `x_pos`, `steps`, `noop_steps`, không lưu cờ của từng lượt. Tôi lấy cờ từng lượt bằng cách coi k = flag_rate·n lượt có x lớn nhất là lượt chạm cờ. Ở mọi màn, x nhỏ nhất của lượt chạm cờ lớn hơn x lớn nhất của lượt hỏng (ví dụ 2-3: 3593 so với 3586). Riêng 1-4 có một tệp trùng x = 2244 (`runs/more-levels/probe1-gamma97/eval/100-seed11_011503616_1-4.json`); mạng đó (p = 0,49) bị loại khỏi phân tích NOOP (script `inventory.py`).

## Tóm tắt

1. **Seed huấn luyện là nguồn nhiễu lớn nhất, không phải lần chấm.** Ở 2-3 (2,46M bước, 8 nhóm cùng cấu hình, mỗi dòng dõi lấy một checkpoint), độ lệch giữa các lượt do huấn luyện là σ_train ≈ 0,027 (mô hình logit, khoảng 0,016–0,040) tới 0,042 (phương pháp mômen, khoảng 0,026–0,079). Phần nhị thức của Y chỉ là 0,019. Khoảng 80% phương sai của Y giữa hai lượt cùng cấu hình đến từ huấn luyện [kho, `e_out.txt`, `b_out.txt`].
2. **Ngưỡng nhiễu trong brief ("hai seed lệch tới khoảng 12/200") quá hẹp.** Hai lượt cùng cấu hình đã lệch nhau 28 (2-3: 190 với 162), 21 (1-1: 197 với 176), 16 và 13 điểm/200. Dải 95% cho hiệu Y là khoảng ±20–26/200 khi so 1 lượt với 1 lượt, và ±14–18/200 khi so trung bình 2 lượt với 2 lượt. Mọi chênh lệch trong bảng g92 (178 / 188 / 190 / 188,5 / 186,3) đều nằm trong nhiễu.
3. **Tổng điểm của từng seed chấm đúng là nhị thức, nhưng các lượt không hoán đổi được theo NOOP.** Không seed chấm nào khó hơn có hệ thống (χ² gộp 205/216 bậc tự do; seed 2026 không khó hơn). Nhưng ở 2-3, lượt bắt đầu sau 4 hoặc 21 NOOP hỏng nhiều gấp khoảng 2,5–4 lần (logit −1,5 đến −1,8). Một mạng còn có thể có điểm yếu riêng ở vài giá trị NOOP. Ví dụ rõ nhất là mạng 8 màn IMPALA ở 1-4: ngoài seed 2026 nó hỏng 0/16 lượt NOOP 22, 20 và 3 (tỉ lệ chung 0,76; P ≈ 1e−10), và ba lượt hỏng của nó ở seed 2026 đúng là ba NOOP đó. Ở 5-2, mạng này được 15/20 chỉ vì p ≈ 0,73 (kỳ vọng 14,6/20), không phải vì seed 2026 khó.
4. **Lệnh chấm cho cùng từng lượt trên cả hai máy nhóm đã thử, nên nhiều khả năng lần chấm của thầy ra lại đúng số nhóm đã thấy** (1-1 20/20, 4-1 19/20, 2-3 18/20). Chưa biết phiên bản torch của thầy, nên đây không phải điều chắc chắn. Nếu đúng như vậy, hiệu ứng "chọn cái tốt nhất" không chạm vào điểm chính thức. Nó chỉ chạm vào (a) điều báo cáo nói về cấu hình và (b) Quy định 3.5.4. Ví dụ: lượt huấn luyện lại từ cấu hình 2-3 nộp lúc đó (lượt B, 05–06/12) ra 16/20 và Y 162, trong khi mạng nộp lúc đó có 18/20 và Y 183. Cấu hình 2-3 nộp hiện tại (`right_only`) có Đề 18 / 19 / 18 trên 3 seed.
5. **Đã đo được hiệu ứng "chọn cái tốt nhất".** Khi chạy lại bằng seed huấn luyện mới, cấu hình hoặc seed tốt nhất tụt 0,025–0,065 (1-1: 0,96 → 0,935; P1: 0,975 → 0,91; lượt B: 0,915 → 0,81 và 0,95). Khi chỉ chấm lại cùng mạng bằng lượt mới thì gần như không tụt: trung bình +0,002 trên 24 mạng, so 180 lượt không trùng với Y. Theo mô hình, seed tốt nhất trong 3 seed cao hơn trung bình thật của cấu hình 6–8/200, nhưng cao hơn tỉ lệ thật của chính mạng đó chỉ 1–2/200.
6. **Độ mạnh 80%** (2-3, p ≈ 0,9, 200 lượt mỗi seed): thấy được hiệu 8 điểm cần 4–7 seed mỗi nhánh (khoảng 8–15 giờ); hiệu 4 điểm cần 14–24 seed (khoảng 30–50 giờ); hiệu 2 điểm cần 53–92 seed (110–190 giờ), không làm được. Chấm thêm lượt chỉ giúp ít: đi từ 200 lên vô hạn lượt mỗi seed chỉ bớt khoảng 1/3 số seed cần.
7. **Phán sớm được, nhưng chỉ ở khoảng 2/3 số bước trở đi.** Ở 1-1 (16 lượt 614.400 bước), luật "dừng nếu seed 7 ở 410k < 50/100" dừng 6 lượt mà không dừng nhầm lượt tốt nào (0/7). Ở 307k, mọi ngưỡng từ 30 trở lên đều dừng nhầm; chỉ ngưỡng "< 20" là an toàn (dừng 4 lượt hỏng nặng, Y 29–122, không dừng nhầm). Ở 2-3, Y ở 1,95M đoán Y cuối kém (Spearman +0,31, n = 12); nhịp sụt của bản 2 chặng (70 → 191) còn đoán ngược. Ở 5-2 của mạng 8 màn, tỉ lệ chạm cờ lúc học bằng 0 ở 3–4M trong mọi lượt, kể cả lượt về sau thành công. Tín hiệu phân biệt được là Mario đi xa tới đâu: phần lượt từ đầu màn đi quá x 2500 ở 4M là 0,00 ở lượt chết, 0,14–0,32 ở các lượt về sau đạt 0,67–0,73.
8. **Lượt 8 màn IMPALA "đang chạy" trong brief thật ra đã xong** (`runs/8-levels/impala-opt-10m-seed1`: 9.998.336 bước, chấm lúc 19:02–19:15 ngày 16/12/2026). Y được 1.472/1.600, mạng 4M nhánh cũ được 1.498. IMPALA hơn ở 3-1 (+13) và 5-1 (+9), kém hẳn ở 1-4 (152, −41) và 5-2 (146, −21; Đề 15/20, không qua). Lượt này chỉ có một seed và đổi năm thứ cùng lúc, nên không quy được hiệu nào cho thay đổi nào.
9. **Về thước đo:** với 1–4 seed và tối đa 8 màn, IQM, bootstrap phân tầng và xác suất cải thiện của Agarwal và cộng sự đều suy biến. Nên vẽ điểm từng seed, kèm khoảng t dùng σ_train gộp từ các lượt cũ. Với tỉ lệ của một mạng, nên dùng Wilson hoặc Jeffreys: ở n = 20 độ phủ trung bình 0,957, Clopper–Pearson 0,984 (rộng hơn cần thiết), Wald 0,76 (sai).
10. **Quy trình đề xuất (Mục 6):** chốt luật trước khi chạy, so sánh ở 1-1 (lượt rẻ, khoảng 0,3–0,5 giờ) với 3 seed mỗi nhánh, chọn mạng bằng Y rồi xác nhận bằng 180 lượt không trùng, ghi rõ đã chọn trong bao nhiêu ứng viên, và không gọi một hiệu nhỏ hơn dải nhiễu là "tốt hơn".

## Hiện trạng trong dự án

- **Cách chấm để ra quyết định.** Y (seed 7 + 11) là chỉ số chính từ đợt tối ưu 1-1 (`docs/optimize-1-1.md`, Mục 1). Lần chấm 10 seed thêm 200 lượt (`experiments/eval_seeds_summary.py`, `runs/eval-seeds/`). Nhóm đã biết 20 lượt seed 7 của lần chấm 10 seed trùng đúng 20 lượt đầu của lần chấm 100 lượt seed 7 (`optimize-1-1.md`, Mục 32.4). Tôi kiểm lại trên cả 24 bộ 10 seed: trùng từng x và từng NOOP (`a_out.txt`, A2).
- **Độ tin của số chấm** (`docs/config-math.md`, Mục 6):
  - Kiểm định χ² giữa các checkpoint liền nhau.
  - Khoảng Wilson cho 20 lượt.
  - Cỡ mẫu 140–200 lượt mỗi nhánh để thấy hiệu 10 điểm. Phép tính này chỉ có phần nhị thức.
  - Mục đó viết rằng chênh lệch giữa các seed huấn luyện "chưa đo bao giờ". Nay đã đo được (Mục 1 bên dưới).
- **Luật ghi trước khi chạy** (`optimize-1-1.md`, Mục 4):
  - Đợt sàng lọc chỉ dùng để chọn, không để kết luận.
  - Cấu hình được chọn phải thắng ở đợt xác nhận với seed mới.
  - Nhóm làm đúng như vậy cho 1-1 (Mục 11, 13.4). Độ lệch chuẩn của Y qua 4 seed đo được là 0,045.
- **Rủi ro điểm** (`docs/config-review.md`, Mục 6) coi lần chấm của thầy trên máy khác là "một lần bốc mới" và ước mất khoảng 0,23 điểm. Mục 32.1 của `optimize-1-1.md` (06/12) sau đó cho thấy chấm lại trên máy mới ra đúng từng lượt. Xem Mục 2.
- **Chọn bản nộp:**
  - 1-1: seed 4, tốt nhất trong 4 seed huấn luyện (2–5) theo Y (192 / 188 / 197 / 176; `report-1-1.md`, Mục 1).
  - 2-3: `right_only` seed 1, tốt nhất trong 3 seed, chọn theo 10 seed và gộp 380 (`optimize-1-1.md`, Mục 32.4).
  - 4-1: một seed duy nhất của cấu hình `fast-819k` (`report-4-1.md`, Mục 1).
- **Luật lọc ở 2-3** (`optimize-1-1.md`, Mục 32.3): cả hai seed sau chặng 1 phải trên 0,88. Nhóm ước cần 30–35 lượt mỗi hướng để chắc một hiệu 0,04, lấy độ lệch giữa các lượt là 0,055–0,06.
- **`research_notes/Mario PPO paper review/architecture_and_eval.md`** Q4 chỉ bàn chính sách lấy mẫu lúc chấm, không bàn thống kê so sánh. **`experiments/estimator_noise.py`** đo nhiễu gradient (B_simple), không đo nhiễu chấm. Nó chỉ liên quan ở chỗ giải thích vì sao hai lượt cùng cấu hình khác nhau nhiều [suy luận].

## 1. Tách phương sai của một điểm cuối

**Kết luận.**
- **Nhiễu chấm.** Với một mạng cố định và NOOP rút ngẫu nhiên, tổng của một seed chấm đúng là nhị thức (hơi hẹp hơn một chút: var(z) = 0,80). Các seed chấm không khác nhau có hệ thống.
- **Lượt không hoán đổi được theo NOOP.** Ở 2-3, 5-2 và 1-4, xác suất chạm cờ phụ thuộc mạnh vào số NOOP. Một mạng có thể yếu riêng ở một giá trị NOOP.
- Vì NOOP được rút độc lập cho từng lượt, hỗn hợp này vẫn cho tổng nhị thức. Nhưng với **một danh sách NOOP cố định** như seed 2026, điểm kỳ vọng là trung bình p(n_i) trên đúng 20 giá trị đó.
- **Phương sai do seed huấn luyện** lớn gấp khoảng 2–5 lần phần nhị thức của Y.

**Bằng chứng ngoài.**
- Henderson và cộng sự (2018), mục "Random Seeds and Trials" và Hình 5 [ngoài, đã đọc PDF]. Họ chạy TRPO trên HalfCheetah 10 lượt cùng siêu tham số, chỉ đổi seed, rồi chia làm hai nhóm 5. Hai đường trung bình khác nhau có ý nghĩa thống kê (t = −9,09; p = 0,0016). Họ kết luận phương sai giữa các lượt đủ lớn để tạo hai phân phối "khác nhau" chỉ vì seed.
- Patterson và cộng sự (2023), Mục 2.7 [ngoài, đã đọc bản HTML v2]: 5 lượt không đủ để kết luận mạnh.

**Bằng chứng trong kho.**

*(a) Nhiễu chấm giữa các seed* (`a_grading_noise.py`, `a_out.txt`):
- **Trong một mạng, 10 seed × 20 lượt** (24 bộ trong `runs/eval-seeds/`):
  - Kiểm định đồng nhất có điều kiện, Monte Carlo: không bộ nào có p < 0,05 (nhỏ nhất 0,058).
  - χ² gộp 205,4 trên 216 bậc tự do (tỉ số 0,95; p = 0,69).
  - Phương sai của số chạm cờ giữa các seed bằng hoặc nhỏ hơn mức nhị thức. Ví dụ bản nộp 2-3: 0,50 so với 0,49.
- **Seed 7 so với seed 11, cùng checkpoint, mỗi bên 100 lượt** (137 cặp):
  - var(z) = 0,80; Σz² = 112,3 trên 137 bậc tự do.
  - 6 cặp có |z| > 1,96, kỳ vọng 6,9.
  - Seed 7 dễ hơn một chút: trung bình k7 − k11 = +0,68/100 (p = 0,045). Mô hình NOOP bên dưới đoán đúng chiều này: seed 11 có 8 lượt NOOP 4, seed 7 có 4 (`f_out.txt`, phần F2).
- **Hiệu ứng chung của seed chấm** (14 mạng 2-3, 8 màn của mạng 4M, cộng lại 24 bộ):
  - Phần dư của seed 2026 là +3,3 (2-3) và +4,3 (cả 24 bộ) lượt chạm cờ. Seed 2026 hơi dễ hơn chứ không khó hơn.
  - Kiểm định hoán vị không thấy hiệu ứng seed (p = 0,32 và 0,28).
- **Chấm lại cùng mạng bằng 180 lượt không trùng với Y** (10 seed trừ seed 7; 24 mạng):
  - Hiệu tỉ lệ trung bình +0,002, độ lệch chuẩn 0,024, var(z) = 0,74.
  - Bản nộp 1-1: 0,985 → 0,994. Bản nộp 4-1: 0,980 → 0,989. Bản nộp 2-3: 0,955 → 0,972. Số của bản nộp 2-3 không phải lần chấm lại sạch: mạng đó được chọn bằng chính bộ 10 seed này (`optimize-1-1.md`, Mục 32.4).

*(b) Cấu trúc NOOP:*
- **Quét NOOP có sẵn** (31 giá trị × 10 lượt lấy mẫu):
  - 5-2 của `runs/8-levels/from-scratch-10m`, bước 9.998.336 (`eval/step-009998336-noop-sweep/5-2/sweep.json`):
    - χ² = 82,8 trên 30 bậc tự do, p < 0,0001.
    - NOOP 29 cho 0/10; NOOP 4, 5, 6, 9, 13, 15 cho 10/10.
    - Độ lệch chuẩn của p(n) thật giữa các giá trị NOOP khoảng 0,195.
  - 5-2 của lượt 9 màn: χ² = 161/30, độ lệch chuẩn của p(n) khoảng 0,33; NOOP 7, 8, 10 cho 0/10.
  - 5-1 của lượt 9 màn: χ² = 36/30, p = 0,22, gần như đều.
  - Seed 7 có lượt NOOP 29 ngay ở lượt đầu tiên.
- **Từ các lượt đã chấm** (mô hình logit p = a_mạng + b_NOOP, `a2_noop_2_3.py`, `a3_noop_strong.py`):
  - **2-3, 125 lần chấm, 21.120 lượt:** NOOP 21 có b = −1,84 ± 0,17 và NOOP 4 có b = −1,51 ± 0,13.
  - Chỉ tính mạng mạnh (p ≥ 0,85):
    - `simple` (4.400 lượt): NOOP 4 −1,85, NOOP 21 −1,52.
    - `right_only` (5.840 lượt): NOOP 4 −1,63, NOOP 10 −1,58, NOOP 21 −1,41.
  - **Đây là hiệu ứng của NOOP, không phải của vị trí lượt.** Các lượt NOOP 21 ở bốn vị trí khác nhau của seed 7 (lượt thứ 3, 37, 70 và 89, đếm từ 1) đều cho khoảng 42–49/111, so với kỳ vọng 86.
  - 1-1 và 4-1 gần như đều theo NOOP (|b| ≤ 0,64, p hoán vị khoảng 0,02).
- **Điểm yếu riêng của từng mạng.** Bảng chỉ tính các lượt ngoài seed 2026 (`f_extra.py`, `f_out.txt`, phần F3). Các NOOP được xét là NOOP của các lượt hỏng ở seed 2026. Mạng 8 màn IMPALA lấy 200 lượt Y. Ba mạng còn lại lấy 160 lượt của bộ 10 seed, trừ seed 7 và seed 2026.

  | Mạng, màn | Tỉ lệ ngoài seed 2026 | Ở các NOOP của lượt hỏng seed 2026 | P(thấp thế này nếu mọi NOOP như nhau) |
  |---|---|---|---|
  | IMPALA 8 màn, 1-4 | 0,76 | NOOP 22: 0/7; NOOP 20: 0/4; NOOP 3: 0/5 | 1,2e−10 |
  | IMPALA 8 màn, 5-2 | 0,73 | NOOP 11: 2/3; NOOP 3: 1/5; NOOP 9: 2/5 | 0,009 |
  | Mạng 4M nhánh cũ, 3-1 | 0,84 | NOOP 11: 4/5; NOOP 21: 0/2; NOOP 26: 4/5 | 0,10 |
  | IMPALA 2-3 seed 1 | 0,92 | NOOP 11: 3/5 | 0,06 |
  | Bản nộp 2-3 | 0,98 | NOOP 19: 8/8; NOOP 21: 2/2; NOOP 11: 5/5 | 1,0 |

  - Chỉ IMPALA 1-4 có điểm yếu rõ. 5-2 có dấu hiệu yếu, nhưng chỉ dựa trên 13 lượt. Ba dòng còn lại nằm trong nhiễu.
  - Một chuyện lạ chưa giải thích được: IMPALA 8 màn ở 6-1 được 199/200 ngoài seed 2026 nhưng chỉ 18/20 ở seed 2026 (P ≈ 0,005 theo nhị thức). Hai lượt hỏng là NOOP 22 và NOOP 3, đúng hai NOOP mà nó cũng hỏng ở 1-4, dù ngoài seed 2026 hai NOOP này ở 6-1 cho 6/7 và 5/5.

- **Hệ quả với seed 2026.** Danh sách NOOP của seed 2026 là 26, 5, 0, 19, 11, 14, 2, 11, 19, 11, 25, 24, 21, 28, 22, 5, 26, 20, 3, 9. NOOP 11 có mặt 3 lần; 15 giá trị khác nhau là mức bình thường của 20 lần rút từ 31 giá trị.
  - Với mô hình gộp của 2-3, seed 2026 có độ khó trung bình: kỳ vọng 18,4/20 khi p̄ = 0,92, ở phân vị 0,48–0,61 trong các seed ngẫu nhiên.
  - Với mạng có điểm yếu riêng, điểm yếu đó quyết định lượt nào hỏng, nhưng chưa chắc làm điểm thấp hơn mức chờ đợi:
    - IMPALA 8 màn, 1-4: ba lượt hỏng ở seed 2026 đúng là NOOP 22, 20 và 3. Điểm 17/20 vẫn cao hơn kỳ vọng 15,2/20 ở tỉ lệ 0,76, vì seed 2026 chỉ có mỗi NOOP đó một lần.
    - IMPALA 8 màn, 5-2: 15/20 là đúng mức của một mạng ở p ≈ 0,73 (kỳ vọng 14,6/20; P(≤ 15) = 0,66). Cả năm lượt hỏng (ba lượt NOOP 11, một lượt NOOP 3, một lượt NOOP 9) đều dừng ở x 2053–2059, tức một chỗ duy nhất trên màn (`a3_out.txt`). Màn này không qua vì mạng còn yếu ở chỗ đó, không phải vì seed 2026 khó.
  - Theo hai quét 5-2, chỉ riêng việc seed rút trúng những NOOP nào đã làm điểm kỳ vọng lệch ±1,0–1,5 lượt trên 20 (độ lệch chuẩn 0,051–0,076).

*(c) Phương sai do seed huấn luyện* (`b_train_seed.py`, `e_power.py`). Các nhóm có cấu hình giống hệt nhau, chỉ khác `seed:`; tôi đã kiểm bằng `diff` các `config.yaml`. "Chạy lại seed 1 trên máy mới" được tính như một seed mới, vì GPU khác cho lượt học khác (`optimize-1-1.md`, Mục 32.1).

| Nhóm (Y trên 200) | Các lượt | Độ lệch chuẩn Y (tỉ lệ) | Phần nhị thức |
|---|---|---|---|
| 1-1 `c1-e0-f1-g0`, seed 2–5 | 192 / 188 / 197 / 176 | 0,045 | 0,017 |
| 1-1 đối chứng, seed 1–2 | 122 / 108 | 0,049 | 0,035 |
| 1-1 W, seed 1–2 | 159 / 163 | 0,014 | 0,028 |
| 2-3 Nature 2 chặng (gốc / chạy lại / seed 2) | 183 / 162 / 190 | 0,073 | 0,022 |
| 2-3 `right_only` 2 chặng, seed 1–3 | 191 / 189 / 179 | 0,032 | 0,018 |
| 2-3 IMPALA 2 chặng, seed 1–2 | 192 / 182 | 0,035 | 0,017 |
| 2-3 Nature 1 chặng tới 2,46M | 186 / 170 | 0,057 | 0,022 |
| 2-3 ro g92 Target-H | 172 / 184 | 0,042 | 0,022 |
| 2-3 ro g92 taper | 185 / 191 | 0,021 | 0,017 |
| 2-3 IMPALA ro g92 Target-H | 192 / 188 | 0,014 | 0,015 |
| 2-3 ro P1 một chặng | 195 / 182 | 0,046 | 0,016 |
| 2-1 tinh chỉnh `wall-cut-2000`, seed 1–2 (bước 7.798.784) | 18 / 64 | 0,163 | 0,029 |
| 2-1 tinh chỉnh `wall-cut-200` / `gamma-0.97-cut-200` | 83 / 83; 149 / 147 | 0,000; 0,007 | 0,035; 0,031 |

- **Gộp 2-3**, mỗi dòng dõi một checkpoint (8 nhóm, 10 bậc tự do):
  - Độ lệch chuẩn tổng của Y là 0,047; phần nhị thức 0,019.
  - Phương pháp mômen: σ_train = 0,042 (khoảng 95% xấp xỉ 0,026–0,079).
  - Mô hình logit-chuẩn: σ = 0,37 (0,22–0,55) trên thang logit, tức 0,027 (0,016–0,040) ở p̄ = 0,92.
  - Hai cách khác nhau vì nhóm Nature 2 chặng (162 so với 190) nằm ở p thấp hơn [suy luận]. Tôi dùng dải 0,03–0,043 cho mọi phép tính sau.
- **1-1 ở 614k:** σ_train khoảng 0,034 (phương pháp mômen, 5 bậc tự do, khoảng rất rộng 0,010–0,099).
- **2-1** (tinh chỉnh từ cùng một checkpoint 8 màn, Y đọc ở `runs/2-1/*/eval/value-2-1-step_007798784*/summary.txt`) có một cặp lệch 46 điểm/200. Tôi để riêng, không gộp.
- **Không có nhóm nào cho mạng 8 màn**: mỗi cấu hình 8 màn chỉ có một seed.
- Thư mục `rerun/` chủ yếu là bản chép của các lượt 2-3 đã có trong `runs/2-3/tuning/`. Commit LTD (`42b11d3`) chỉ có một vài lần chấm 1-1 do mã của nhánh LTD sinh ra. Hai nguồn này không thêm nhóm mới.

**Suy luận.**
- **Vì sao các lượt khác nhau nhiều.** `docs/config-math.md`, Mục 2 đo được rằng gradient của một đoạn thu chỉ có 0–19% là tín hiệu. Mỗi lượt vì vậy đi một đường riêng, và kỹ năng ở chỗ khó nhất (hố lên bục cao của 2-3, cầu thang cuối 1-1) học được hay không phụ thuộc vào may. Đây là giải thích hợp lý, chưa được kiểm trực tiếp.
- **Cơ chế của hiệu ứng NOOP.** Số NOOP đổi pha giữa Mario và kẻ địch hay cá. Ở 2-3, cá bay ra theo nhịp khung hình. Giả thuyết này chưa kiểm bằng RAM hay video.
- **Hệ quả cho so sánh.** Khi chấm hai nhánh trên cùng danh sách NOOP (seed 7, 11), phần NOOP chung bị triệt tiêu trong hiệu số. Theo mô hình gộp của 2-3, phần này chỉ là 4–6% phương sai nhị thức (`f_out.txt`, phần F1), nên ghép cặp theo NOOP giúp rất ít.

**Chỗ còn trống.**
- σ_train của mạng 8 màn chưa đo được (mỗi cấu hình một seed).
- σ_train có lẽ phụ thuộc p (nhỏ lại khi gần trần). 8 nhóm chưa đủ để ước theo p.
- Mọi cờ từng lượt là suy từ x. Nếu sau này `evaluate.py` ghi thêm `flag_get`... thì không được, vì không được sửa `evaluate.py`. Script ngoài có thể chấm lại và ghi cờ, nhưng đó là chấm thêm.

## 2. Hiệu ứng "chọn cái tốt nhất" (winner's curse) và lần chấm lại seed 2026 của thầy

**Kết luận.** Phải tách ba câu hỏi:
- **(i) Seed tốt nhất có đại diện cho cấu hình không?** Không. Nó lạc quan bằng cả độ chọn lọc: e_K·σ_tổng, khoảng 4–5/200 khi K = 2, 6–8/200 khi K = 3, 8–11/200 khi K = 5.
- **(ii) Chấm lại chính mạng đó bằng lượt mới thì tụt bao nhiêu?** Chỉ phần nhiễu chấm tụt: khoảng 1–2/200 với K = 3, đo thực tế khoảng 0.
- **(iii) Lần chấm seed 2026 của thầy thì sao?** Lệnh chấm cho cùng từng lượt trên cả hai máy nhóm đã thử, nên nhiều khả năng điểm chính thức đúng bằng số nhóm đã thấy, không tụt.
- **Rủi ro thật nằm ở Quy định 3.5.4.** Nếu thầy huấn luyện lại từ cấu hình, kết quả là một lần rút từ phân phối của cấu hình, không phải seed đã chọn.

**Bằng chứng ngoài.**
- **Patterson và cộng sự (2023), Mục 3.2** [ngoài, HTML v2]:
  - Báo cáo điểm của cấu hình tốt nhất trong nhiều cấu hình có nhiễu là lệch lên; càng thử nhiều cấu hình, độ lệch càng lớn.
  - Cách làm "hai giai đoạn" (chọn rồi chạy lại cấu hình đã chọn bằng seed mới) là điểm khởi đầu hợp lý, nhưng vẫn bỏ qua độ bất định của chính bước chọn.
  - Họ đề xuất lặp lại cả bước chọn trên mẫu bootstrap ("bootstrapped two-stage").
- **Jordan và cộng sự (2020), Mục 3.1 và 5.2** [ngoài, HTML v2]: chỉ báo kết quả đã tinh chỉnh cho thấy thuật toán có thể đạt tới đâu, chứ không cho thấy nó thường đạt bao nhiêu. Họ báo cả phân phối trên các lần rút siêu tham số.
- **Henderson và cộng sự (2018), mục "Random Seeds and Trials"** [ngoài]: phê phán việc chọn top-N lượt trong nhiều lượt để báo cáo.

**Bằng chứng trong kho.**
- **Chọn rồi chạy lại bằng seed huấn luyện mới** (độ tụt đo được):

  | Được chọn (vì cao nhất) | Y khi chọn | Chạy lại bằng seed mới | Tụt |
  |---|---|---|---|
  | 1-1 `c1-e0-f1-g0`, cao nhất trong 8 lượt của đợt 2 (`optimize-1-1.md`, Mục 11, 13.4) | 0,960 | seed 3, 4, 5: trung bình 0,935 (nhóm đoán trước 0,93) | −0,025 |
  | 2-3 lượt B, máy cũ | 0,915 | chạy lại 0,81; seed 2 0,95 (trung bình 0,88) | −0,035 |
  | 2-3 P1 seed 1, cao nhất trong 5 lịch β (`optimize-1-1.md`, Mục 33.2) | 0,975 | seed 2: 0,91 | −0,065 |
  | 2-3 lượt C dài 1,84M | 0,835 | chạy lại 0,75; seed 2 0,88 | −0,02 |
  | 1-1 W, cao nhất trong 4 lượt của nửa đầu | 0,795 | seed 2: 0,815 | +0,02 |

- **Chấm lại cùng mạng** (Mục 1(a)): trung bình +0,002 trên 24 mạng.
  - Mạng Y cao nhất 2-3 có tụt: P1 seed 1 0,975 → 0,944 (z = −1,5); IMPALA `g95sharp` seed 1 0,960 → 0,917 (z = −1,8).
  - Ba bản nộp thì không tụt: +0,009, +0,009, +0,017. Số của bản nộp 2-3 lệch lên, vì mạng đó được chọn bằng chính 10 seed này.
- **Chọn checkpoint trong một lượt:** chọn checkpoint tốt nhất trong 10 bằng 100 lượt seed 7 làm số đó lạc quan khoảng 4–5/100, và khoảng 3–4/100 sẽ mất khi chấm lại (`e_out.txt`, với độ lệch thật giữa checkpoint 0,01–0,02). Kết quả này khớp với 2–6 điểm trong `config-math.md`, Mục 6.
- **Lệnh chấm có lặp lại được không:**
  - `submission/ket-qua-2-3.json` và `runs/eval-seeds/2-3-ro-g95sharp-2.46m-seed1/20-seed2026.json` trùng từng x và từng `steps`. Ba tệp nộp, chấm lại trên máy mới (WSL, torch 2.11), cũng ra đúng từng lượt như trên máy cũ (`optimize-1-1.md`, Mục 32.1).
  - Điều này mâu thuẫn với giả định "lần bốc mới" của `config-review.md`, Mục 6.
  - Lý do là `evaluate.py` cố định `np.random.default_rng(seed)` cho NOOP và `torch.manual_seed(seed)` cho việc lấy mẫu, và mạng chạy trên CPU.
- **Huấn luyện lại từ cấu hình nộp** (`rerun/retrained/`, chưa commit):
  - 1-1 (cấu hình seed 4) được 19/20 (`ket-qua-1-1-retrained.json`; bản nộp 20/20).
  - 4-1 được 19/20 (bản nộp 19/20).
  - 2-3 (cấu hình lượt B, bản nộp 05–06/12) được **16/20, Y = 83 + 79 = 162** (`ket-qua-2-3-retrained.json`, `2-3-retrained-100-seed{7,11}.json`), so với 18/20 và 183 của mạng nộp lúc đó. Tức là lượt tái tạo vừa đúng ngưỡng.
  - Bản nộp 2-3 hiện tại (`right_only`, 3 seed) có Đề 18 / 19 / 18 và Y 191 / 189 / 179, nên một lần tái tạo khó rơi dưới 16/20 [suy luận].

**Suy luận.**
- **Kịch bản A: thầy chạy đúng máy và thư viện, hoặc thư viện khác nhưng thuật toán lấy mẫu như cũ.** Điểm chính thức bằng số đã thấy: 1-1 20/20, 4-1 19/20, 2-3 18/20, tức qua cả ba với xác suất khoảng 1. Một sai khác số học rất nhỏ chỉ đổi hành động khi số ngẫu nhiên rơi sát ranh giới giữa hai hành động, nên phần lớn lượt vẫn như cũ.
- **Kịch bản B: thuật toán lấy mẫu hay cách tiêu thụ số ngẫu nhiên của torch khác hẳn.** Khi đó điểm là một lần bốc mới trên **đúng danh sách NOOP của seed 2026**.
  - Ước p của mạng bằng cách co số gộp 380 về trung bình cấu hình. Với 2-3: B = σ_chấm²/(σ_chấm² + σ_train²) = 0,000125/(0,000125 + 0,0009) ≈ 0,12, nên p ≈ 0,932 + 0,88 · 0,031 ≈ 0,959.
  - P(≥ 16/20) khoảng 0,999. 1-1 và 4-1 (p ≈ 0,99) khoảng 1.
  - Mất điểm kỳ vọng gần 0, thấp hơn ước 0,23 điểm của `config-review.md`, Mục 6.
- **Nhóm đã thấy seed 2026 của mọi ứng viên.** Nếu chọn mạng theo chính seed 2026 thì điểm chính thức được "tối ưu trên tập thử". Điều này không trái chữ của Mục 3.5, nhưng phải nói rõ trong báo cáo. Con số đáng tin để báo là số trên các seed không dùng để chọn. Bản nộp 2-3 được chọn theo bộ 10 seed (có seed 2026), nên với nó không còn tập xác nhận sạch.
- **Mạng 8 màn IMPALA và mạng 4M**, xác suất qua khi bốc mới (hậu nghiệm Jeffreys; `f_extra.py`, `f_out.txt`, phần F4):

  | Mạng | 3-1 | 5-1 | 5-2 | 1-4 |
  |---|---|---|---|---|
  | 4M nhánh cũ (`docs/8-levels/8-levels.pt`), gộp 380 | 0,84 | 0,96 | 0,87 | ≈ 1 |
  | IMPALA, 220 lượt | 0,99 | ≈ 1 | 0,35 | 0,49 |

**Chỗ còn trống.**
- Chưa biết máy và phiên bản torch của thầy.
- Chưa có lần chấm nào trên máy thứ ba hay phiên bản torch khác hẳn để đo xác suất lệch của từng lượt.

## 3. Phân tích độ mạnh: cần bao nhiêu seed, bao nhiêu lượt chấm

**Kết luận.**
- **Công thức.** Var(hiệu trung bình) = 2·(σ_train² + p(1−p)/n)/m, với m seed mỗi nhánh và n lượt chấm mỗi seed.
- **Số seed cần** (2-3, p ≈ 0,9, α = 0,05 hai phía, độ mạnh 80%):

  | Hiệu cần thấy | 4 điểm | 8 điểm | 2 điểm |
  |---|---|---|---|
  | σ_train = 0,03, n = 200 | 14–15 seed mỗi nhánh | 4–5 | 53–54 |
  | σ_train = 0,043, n = 200 | 23–24 | 6–7 | 91–92 |
  | σ_train = 0,03, n vô hạn | 9–10 | 3–4 | 36–37 |

- **Lượt chấm mau bão hòa.** Đi từ 200 lên vô hạn lượt mỗi seed chỉ bớt khoảng 1/3 số seed. Tăng số seed mới là cách hiệu quả.
- **Hai seed mỗi nhánh** (như đề gợi ý) chỉ thấy được hiệu 10–13 điểm nếu dùng σ_train gộp từ các lượt cũ (kiểm định z). Nếu phải ước độ lệch ngay trong thí nghiệm (t với 2 bậc tự do) thì cần 20–26 điểm.

**Bằng chứng ngoài.**
- **Colas và cộng sự (2018)** [ngoài, đã đọc PDF]:
  - Mục 3.1 và Mục 6: dùng kiểm định t của Welch thay cho bootstrap.
  - Mục 5.1: kiểm định bootstrap có tỉ lệ dương tính giả khoảng 10% với mẫu nhỏ, và không nên dùng khi dưới khoảng 20 lượt.
  - Mục 5.2: độ lệch chuẩn ước từ mẫu nhỏ thường thấp hơn thật, nên phép tính độ mạnh đánh giá thấp số seed cần.
  - Mục 6: nên ước độ lệch chuẩn từ một nghiên cứu thử có ít nhất 20 mẫu, và chọn số seed lớn hơn mức phép tính cho ra.
  - Ví dụ ở Mục 4.2: N = 5 cho β = 0,51; phải lên N = 10 mới có β = 0,19.
- **Patterson và cộng sự (2023), Mục 2.6**: ví dụ PuddleWorld cần khoảng 20 lượt để thấy phương sai và khoảng 30 lượt để ước trung bình.
- **Agarwal và cộng sự (2021), Mục 3**: ở Atari 100k cần khoảng 50–100 lượt mới ổn, không phải 20–30 như "kinh nghiệm dân gian".

**Bằng chứng trong kho.**
- Thời gian lấy từ brief: một lượt 2-3 dài 2,46M bước mất 1,2–1,9 giờ, chạy 2 lượt song song, tức khoảng 0,95 giờ máy mỗi lượt.
- Chấm 200 lượt một màn mất 3–6 phút (`docs/more-levels.md`, dòng 1679). Chấm 8 màn × 220 lượt mất khoảng 14 phút (giờ của các tệp trong `runs/8-levels/impala-opt-10m-seed1/eval/`).
- Bảng đầy đủ ở `e_out.txt`, phần "Power". Ví dụ (σ_train 0,03, n = 200, kiểm định t): hiệu 8 điểm cần 5 seed mỗi nhánh, khoảng 10 giờ; hiệu 4 điểm cần 15 seed, khoảng 31 giờ; hiệu 2 điểm cần 54 seed, khoảng 111 giờ.
- **Số lượt chấm tối ưu mỗi seed**: n* = √(c_seed · p(1−p) / (c_lượt · σ_train²)), với c_seed = 57 phút và c_lượt = 0,025 phút. Kết quả n* = 330–720 lượt. Vì chấm rẻ hơn huấn luyện rất nhiều, chấm 380–400 lượt mỗi seed (Y cộng 10 seed) là hợp lý, nhưng chỉ giảm phương sai một chút.
- **Dải 95% cho hiệu Y (trên 200) ở p = 0,92:**

  | σ_train | 1 lượt với 1 lượt | 2 với 2 | 3 với 3 | 2 với 3 |
  |---|---|---|---|---|
  | 0,03 | ±20 | ±14 | ±11 | ±13 |
  | 0,043 | ±26 | ±18 | ±15 | ±17 |

  - Áp vào bảng g92 của brief: Target-H Nature 178 và IMPALA 190 (2 với 2) lệch 12, nằm trong dải ±14–18.
  - `right_only` 2 chặng (3 seed, 186,3) so với Nature 2 chặng (3 seed, 178,3) lệch 8, nằm trong dải ±11–15.
  - Đánh giá "t ≈ 0,9, chỉ là dấu hiệu" của nhóm (`optimize-1-1.md`, Mục 32.3) là đúng.
- **Ước "30–35 lượt mỗi hướng" của nhóm** (Mục 32.3, độ lệch 0,055–0,06) cao hơn ước của tôi (14–24), vì độ lệch tổng gộp là 0,047 chứ không phải 0,055–0,06. Hai ước cùng bậc độ lớn và cùng kết luận: hiệu 0,04 ở 2-3 không đo được với ngân sách hiện có.
- **Mâu thuẫn với `config-math.md`, Mục 6.** Mục đó viết cần "140–200 lượt mỗi nhánh" cho hiệu 10 điểm. Có tính σ_train thì cần thêm ít nhất 3 seed mỗi nhánh: σ_train = 0,03, n = 200 cho m_z = 3 theo công thức ở trên.

**Suy luận.**
- **Nên so sánh ở 1-1.** Một lượt 614.400 bước chỉ tốn khoảng 0,3–0,5 giờ. Tôi suy con số này từ thời gian 2-3 trong brief: 2.457.600 bước trong 1,2 giờ là khoảng 570 bước mỗi giây, nên 614.400 bước mất khoảng 18 phút khi chạy một mình và khoảng 28 phút khi chạy song song (1,9 giờ cho 2,46M). Chưa đo trên máy mới; máy cũ chỉ chạy 1-1 ở 190–290 bước mỗi giây (`optimize-1-1.md`, Mục 3 và 7, cột tốc độ), tức khoảng 0,6–0,9 giờ.
- Thí nghiệm so sánh cho báo cáo (đề, Mục 6.4) nên làm ở 1-1 với 3 seed mỗi nhánh, khoảng 2–3 giờ, và nên chọn thay đổi có hiệu lớn:
  - γ 0,97 so với 0,9 ở 1-1: 0,145–0,24 so với 0,61–0,795, mới có 1 seed mỗi bên.
  - Lịch entropy: +11,9 điểm trong thiết kế 2^(4−1).
  - NOOP ngẫu nhiên lúc học bật hay tắt.
- Với 2-3, câu hỏi cỡ 4 điểm không trả lời được trong thời gian còn lại; chỉ nên đặt câu hỏi cỡ 8 điểm trở lên.

**Chỗ còn trống.**
- Khoảng tin cậy của σ_train rộng (0,016–0,079 tùy phương pháp), nên số giờ ở trên có thể sai gấp 2 lần.
- Tốc độ 1-1 trên máy mới chưa đo.

## 4. Thước đo và cách báo cáo tốt hơn

**Kết luận.**
- **Hợp với dự án:** khoảng Wilson hoặc Jeffreys cho tỉ lệ của từng mạng ở từng màn; vẽ điểm Y của từng seed; khoảng tin cậy của hiệu trung bình bằng t, dùng σ_train gộp (ghi rõ); khai báo số ứng viên đã chọn qua; với mạng 8 màn, báo số màn ≥ 0,8 và màn thấp nhất.
- **Không hợp** (vì chỉ có 1–4 seed và tối đa 8 màn): IQM, bootstrap phân tầng, xác suất cải thiện giữa hai cấu hình, hồ sơ hiệu năng trên seed.
- **Chỗ dùng được của xác suất cải thiện:** so hai mạng cố định trên một màn (chỉ có nhiễu chấm). Ví dụ P(mạng IMPALA 8 màn > mạng 4M) = 0,999 ở 3-1 và 0,000 ở 1-4 và 5-2 (`f_out.txt`, phần F4). Đó là so hai **mạng**, không phải hai **cấu hình**.

**Bằng chứng ngoài.**
- **Agarwal và cộng sự (2021)** [ngoài, HTML v4, tôi đọc khoảng 100 nghìn ký tự đầu]:
  - Mục 4.3: IQM là trung bình cắt 25% hai đầu, dùng 50% số lượt ở giữa.
  - Mục 4.1: bootstrap phân tầng lấy mẫu lại các lượt riêng theo từng tác vụ; khoảng phân vị tốt từ khoảng N = 10 lượt.
  - Chú thích Hình 6: với 3 lượt, khoảng bootstrap hẹp hơn khoảng 95% thật.
  - Mục 4.3: xác suất cải thiện là trung bình theo tác vụ của P(X_m > Y_m), không tính độ lớn của hiệu.
  - Mục 4 và Bảng 1: nên báo khoảng ước lượng, hồ sơ hiệu năng và IQM, và công bố mọi lượt.
- **Colas và cộng sự (2018), Mục 6**: không dùng bootstrap với dưới 20 mẫu; dùng Welch.
- **Patterson và cộng sự (2023):**
  - Mục 2.4: khoảng dung sai phủ một tỉ lệ các tác tử, không co lại khi có thêm lượt.
  - Mục 4.4: ưu tiên so ghép cặp hoặc khoảng tin cậy của hiệu từng seed.
  - Mục 7: chỉ chấp nhận 3 lượt khi tác tử và môi trường tất định; nên kiểm soát seed; không "đặt giả thuyết sau khi biết kết quả"; dải lỗi phải đúng giả định.
- **Jordan và cộng sự (2020)**, Mục 4 và 5.1: chuẩn hóa bằng phân vị hiệu năng, gộp theo trọng số trò chơi, khoảng PBP; họ chạy 10.000 lượt mỗi cặp thuật toán–môi trường (Mục 6.1). Thiết kế này quá nặng cho đồ án.
- **Brown, Cai và DasGupta (2001)** [ngoài, **chỉ đọc tóm tắt qua kết quả tìm kiếm, không mở được toàn văn**]: với n ≤ 40 nên dùng Wilson hoặc Jeffreys; với n lớn hơn có thể dùng Agresti–Coull; Wald không đáng tin. Vì không mở được bài, tôi tự tính độ phủ chính xác (bên dưới).

**Bằng chứng trong kho** (`d_intervals.py`, `d_out.txt`). Độ phủ chính xác, trung bình trên p ∈ [0,80; 0,99]:

| n | Wilson | Jeffreys | Clopper–Pearson | Wald |
|---|---|---|---|---|
| 20 | 0,957 (thấp nhất 0,899; rộng 0,261) | 0,957 (0,894; 0,245) | 0,984 (0,961; 0,290) | 0,764 (0,182) |
| 200 | 0,952 (0,933) | 0,949 (0,911) | 0,964 (0,950) | 0,933 (0,800) |
| 380 | 0,951 (0,937) | 0,950 (0,926) | 0,960 (0,950) | 0,941 (0,867) |

- **Khoảng 95% Wilson cho các số thường gặp:**

  | Kết quả | Khoảng |
  |---|---|
  | 16/20 | 0,58–0,92 |
  | 18/20 | 0,70–0,97 |
  | 19/20 | 0,76–0,99 |
  | 20/20 | 0,84–1,00 |
  | 180/200 | 0,85–0,93 |
  | 190/200 | 0,91–0,97 |
  | 366/380 | 0,939–0,978 |
  | IMPALA 8 màn, 5-2: 146/200 | 0,665–0,787 |

- Điểm của một màn là 25·min(1, f/0,8) (đề, Mục 5), nên điều cần báo là P(f ≥ 0,8) và E[min(1, f/0,8)]. Với p = 0,85 / 0,90 / 0,95: P(≥ 16/20) = 0,83 / 0,957 / 0,997.
- Mã nhóm (`eval_seeds_summary.py`) đã tính P(qua) bằng nhị thức từ tỉ lệ gộp. Cách này đúng cho một mạng cố định nhưng bỏ qua độ bất định của chính p. Hậu nghiệm Jeffreys giải quyết được việc đó.

**Suy luận.**
- **Cho báo cáo cuối:**
  - Mỗi màn nộp: Đề (số chính thức, ghi là tất định), Y, gộp 380 kèm khoảng Wilson.
  - Thí nghiệm so sánh: một hình điểm Y của từng seed theo từng nhánh, hiệu trung bình ± khoảng t, câu chữ theo dải ở Mục 3.
  - Mục thất bại: phân phối x cuối lượt; có thể thêm "tỉ lệ chạm cờ theo NOOP" như một hồ sơ hiệu năng của chính mạng.
- **Chọn giữa Wilson và Jeffreys:** Jeffreys hẹp hơn một chút và có cách hiểu Bayes (hậu nghiệm Beta(k+½, n−k+½)), tiện để tính P(qua). Wilson có công thức kín. Clopper–Pearson rộng hơn cần thiết khoảng 10% ở n = 20.

**Chỗ còn trống.**
- Tôi không mở được toàn văn Brown và cộng sự (2001).
- Bài Patterson có bản JMLR 2024; tôi chỉ đọc bản arXiv v2, khoảng 200 nghìn ký tự đầu, không đọc phần cuối.

## 5. Quyết định tuần tự: có phán sớm một lượt được không

**Kết luận.**
- **1-1:** điểm chấm ở 2/3 số bước có tương quan hạng +0,79 với Y cuối (16 lượt), +0,50 nếu chỉ tính 12 lượt cạnh tranh. Tỉ lệ chạm cờ lúc học ở cùng mốc đoán tốt bằng hoặc hơn (+0,88 / +0,73) mà không tốn gì.
- **2-3:** điểm ở 75–80% số bước đoán yếu. Nhịp sụt ngay sau khi đổi chặng còn đoán ngược.
- **Trong cùng một cấu hình**, không chỉ số sớm nào xếp đúng các seed (n = 4).
- **5-2 của mạng 8 màn:** luật dừng phải dựa trên Mario đi xa tới đâu, không dựa trên tỉ lệ chạm cờ.

**Bằng chứng ngoài.**
- Patterson và cộng sự (2023), Mục 7, có mục "Cutting off episodes early" nói về cắt lượt chơi; tôi không đọc được phần giải thích. Không có bài nào trong các bài đã đọc đưa ra luật dừng sớm cho lượt huấn luyện PPO; đây là chỗ trống tài liệu.

**Bằng chứng trong kho** (`c_early.py`, `c3_52.py`, `c_out.txt`, `c3_out.txt`).
- **Tỉ lệ chạm cờ lúc học** chỉ tính lượt bắt đầu từ đầu màn; lượt bắt đầu lại bị bỏ qua (`train_joint.py`, nhánh `if is_restart: continue`). Nó vẫn mang các mẹo huấn luyện và nhiễu đếm: một mạng không đổi đã có thể tụt 0,15–0,20 trên cửa sổ 100 lượt (`optimize-1-1.md`, Mục 33.2).
- **1-1, 16 lượt 614.400 bước** (tuning, tuning-2, confirm), tương quan Spearman với Y cuối:

  | Mốc | Chấm (16 lượt) | Lúc học (16 lượt) | Chấm (12 lượt cạnh tranh) | Lúc học (12 lượt cạnh tranh) |
  |---|---|---|---|---|
  | 205k | +0,33 | +0,57 | −0,14 | +0,12 |
  | 307k | +0,63 | +0,58 | +0,11 | 0,00 |
  | 410k | +0,79 | +0,88 | +0,50 | +0,73 |
  | 512k | +0,90 | +0,87 | +0,76 | +0,69 |

  - Trong 4 seed của `c1-e0-f1-g0`, tương quan dao động từ −0,21 tới +0,40: không xếp được.
- **Dừng nhầm ở 1-1** (lượt "tốt" là Y ≥ 180; có 7 lượt tốt):

  | Luật | Số lượt dừng | Trong đó lượt tốt | Lượt giữ lại mà không tốt |
  |---|---|---|---|
  | seed 7 ở 410k < 50 | 6 | 0 | 3 |
  | seed 7 ở 410k < 70 | 10 | 3 | – |
  | seed 7 ở 307k < 30 | 7 | 2 | – |
  | seed 7 ở 307k < 50 | 14 | 5 | – |

- **2-3, 8 lượt 2 chặng** (Nature 3, `right_only` 3, IMPALA 2): Y ở 1,84M so với Y cuối có Spearman +0,55 (p = 0,15) và Pearson +0,86; tỉ lệ lúc học +0,64.
  - Luật lọc của nhóm ghi: "cả hai seed sau chặng 1 phải trên 0,88", tức Y > 176 (`optimize-1-1.md`, Mục 32.3). Theo đúng chữ, luật này dừng cả ba hướng, và chính nhóm ghi "không hướng nào qua hẳn luật lọc".
  - Trong số lượt bị luật này dừng có bản nộp hiện tại (`right_only` seed 1: 182 ở chặng 1 → 191) và hai lượt tốt nhất (Nature seed 2: 176 → 190; IMPALA seed 1: 176 → 192), vì hai lượt này đứng đúng 176.
  - Áp từng lượt một, với ngưỡng "≥ 176", luật cho qua 5 lượt; 4 trong 5 lượt đó về sau có Y ≥ 186, và không lượt nào bị lọc đạt 186. Với ngưỡng "> 176" thì luật dừng nhầm 2 lượt tốt (190 và 192). Một ngưỡng đặt sát chỗ dày lượt như vậy không bền.
- **2-3, 12 lượt một chặng:** Y ở 1,95M so với Y cuối có Spearman +0,31 (p = 0,33); tỉ lệ lúc học +0,21.
  - Bản nộp 2 chặng: 70 ở 1,95M → 171 → 174 → 185 → 186 → 191.
  - P1 seed 1: 148 → 195. Cách 1 (`e5`): 177 → 180.
- **5-2 trong các lượt 8 và 9 màn**, lượt từ đầu màn trong 200 nghìn bước gần nhất:

  | Lượt | 3,0M | 3,5M | 4,0M | 5,0M | 6,5M: tỉ lệ chạm cờ lúc học (10 dòng `progress.csv`) | 5-2 khi chấm, cuối |
  |---|---|---|---|---|---|---|
  | `eight-from-scratch` (dừng ở 6,5M) | quá x 2500: 0,00; x p90 2409 | 0,00; 2411 | 0,00; 2411 | 0,00; 2412 | 0,00 | 5-2 bằng 0 (brief) |
  | `nine-from-scratch` | 0,00; 2139 | 0,03; 2378 | 0,14; 2740 | 0,48 | 0,38 | 134/200 |
  | `impala-opt-10m-seed1` | 0,01; 2356 | 0,23; 2823 | 0,32; 2972 | 0,38 | 0,47 | 146/200 (Đề 15/20) |
  | `8-levels/from-scratch-10m` (không có `episodes.csv`; x trung bình) | 1950 | 2079 | 2347 | 2547 | 0,52 | 68/100 seed 7 |
  | `eight-from-old-4m` (nhánh từ 4M của lượt trên) | – | – | – | 0,60 | 0,49 | 167/200 |

  - Tỉ lệ chạm cờ lúc học của 5-2 là 0,00 ở 3M trong mọi lượt và 0,00–0,09 ở 4M.
  - Ở cuối lượt, tỉ lệ lúc học và tỉ lệ khi chấm lệch nhau không quá khoảng 0,1: 0,71 với 0,73 (IMPALA); 0,66 với 0,67 (9 màn); 0,86 với 0,835 (4M); 0,79 với 0,68 (`from-scratch-10m`, 100 lượt seed 7).

**Suy luận.**
- **Luật dừng cho lượt 8 màn (5-2):** ở 4M, nếu dưới 5–10% số lượt 5-2 từ đầu màn đi quá x 2500 (hoặc x p90 < 2500), tức Mario còn kẹt ở bức tường quanh x 2410, thì dừng hoặc đổi cách chia bước.
  - Luật này dừng đúng `eight-from-scratch` và tiết kiệm được 2,5M bước: khoảng 1,5 giờ ở tốc độ của lượt IMPALA (trung vị 453 bước mỗi giây), khoảng 2,7 giờ ở tốc độ máy cũ (khoảng 260). Nếu lượt chết lẽ ra chạy tới 10M thì tiết kiệm 6M bước, khoảng 3,7 giờ.
  - Nó giữ lại `nine-from-scratch` (0,14) và IMPALA (0,32). `from-scratch-10m` không có `episodes.csv`, nhưng x trung bình ở 4M (2347) cao hơn hẳn lượt chết (2029), nên nhiều khả năng cũng được giữ. Chỉ có 4 lượt, nên đây là luật thô.
- **Ở 6,5M không có luật tốt.** Bốn lượt còn sống có tỉ lệ chạm cờ lúc học 0,38–0,52. Lượt duy nhất tới 0,8 khi chấm (4M nhánh cũ, 0,49 → 0,835) nằm giữa các lượt dừng ở 0,67–0,73 (0,38; 0,47; 0,52). Chỉ số này ở 6,5M không tách được lượt sẽ qua với lượt không qua.
- **Lượt một màn:**
  - 1-1: dừng ở 2/3 số bước nếu chấm seed 7 < 50/100; dùng tỉ lệ lúc học làm chỉ số phụ (miễn phí).
  - 2-3 hai chặng: không dùng Y ở 1,84M làm luật dừng cứng. Nếu cần lọc, đặt ngưỡng thấp hẳn (ví dụ dừng khi Y < 160, tức 0,80) để chỉ bỏ lượt hỏng nặng. Trong 8 lượt đã có, ngưỡng này chỉ dừng một lượt (150 → 162, đúng là lượt kém nhất) và không dừng nhầm lượt nào.
  - 2-3 một chặng: không có mốc giữa nào đáng tin; để chạy hết.
  - Không bao giờ dừng một lượt 2 chặng ngay sau khi đổi chặng.

**Chỗ còn trống.**
- Số lượt để kiểm các luật này nhỏ: 16 lượt 1-1, 8 + 12 lượt 2-3, 4 lượt 8 màn.
- Chưa kiểm luật 5-2 trên một lượt mới, chạy sau khi đã chốt luật.

## 6. Quy trình nhóm nên theo từ nay

**Kết luận.** Ba quy trình dưới đây và bảng ngân sách. Mọi bước chỉ là cách chạy và cách đọc số; không đổi `evaluate.py` hay phần `eval_mode`.

**A. Thí nghiệm so sánh (đề, Mục 6.4: đổi một thứ, 2 seed nếu kịp).**
1. **Ghi trước khi chạy:** giả thuyết, chỉ số chính (Y ở checkpoint cuối), hiệu mong thấy, luật quyết định. Nhóm đã làm vậy (`optimize-1-1.md`, Mục 4) và nên giữ.
2. **Chọn chỗ thí nghiệm theo hiệu chờ đợi.**
   - Hiệu ≥ 15 điểm: 2 seed mỗi nhánh đủ; ví dụ γ 0,97 so với 0,9 ở 1-1.
   - Hiệu 8–10 điểm: 3–5 seed mỗi nhánh.
   - Hiệu ≤ 4 điểm: không chạy để kết luận, chỉ báo là "dấu hiệu".
3. **Giữ cố định** mọi khóa khác, mã (ghi `code-version.txt`), số bước, máy và số lượt chạy song song, vì tốc độ ảnh hưởng tới việc chạy lại.
   - Không ghép cặp theo seed huấn luyện: cùng seed không cho cùng lượt học (`optimize-1-1.md`, Mục 32.1).
   - Chấm mọi nhánh trên cùng seed 7, 11, cho cùng danh sách NOOP (lợi ít nhưng không tốn gì).
4. **Đọc kết quả:** hiệu trung bình ± khoảng t dùng σ_train gộp (0,03–0,043 cho 2-3; ghi rõ nguồn). Nếu hiệu nằm trong dải ở Mục 3 thì viết "không phân biệt được với nhiễu", kể cả khi trung bình nghiêng một bên.

**B. Chọn checkpoint nộp.**
1. Mặc định lấy checkpoint cuối của cấu hình đã chốt. Với lượt 2 chặng hay lượt có làm sắc cuối lượt, các checkpoint giữa không phẳng (Mục 5).
2. Nếu có K ứng viên (seed hay checkpoint), chọn bằng Y. Sau đó xác nhận bằng 180 lượt không trùng (10 seed trừ seed 7), không dùng lại để chọn. Báo số xác nhận và K.
3. Không chọn theo seed 2026; vẫn ghi số Đề, vì đó là số chính thức và tất định.
4. Trước khi nộp, quét NOOP mạng ứng viên ở màn nộp: 31 giá trị × 10 lượt, khoảng 6–10 phút. Bước này tìm điểm yếu riêng theo NOOP trên cả 31 giá trị, như NOOP 22, 20, 3 của IMPALA 1-4. Không ưu tiên các NOOP của seed 2026: như vậy là nhắm vào tập thử (B.3), và vì lệnh chấm tất định nên kết quả seed 2026 nhóm đã biết. Mục đích là biết mạng bền tới đâu và ghi điểm yếu vào báo cáo.
5. Ghi trong báo cáo: "mạng nộp là seed tốt nhất trong K seed của cấu hình; trung bình cấu hình là …". Câu này trả lời trước câu hỏi về Quy định 3.5.4.

**C. Báo số trong báo cáo cuối.**
- **Bảng kết quả từng màn:** Đề (tất định), Y, gộp 380 kèm khoảng Wilson hoặc Jeffreys, P(qua) từ hậu nghiệm Jeffreys.
- **Thí nghiệm so sánh:** điểm từng seed, trung bình, hiệu ± khoảng t, câu kết luận theo dải nhiễu.
- **Không viết** "tốt hơn" khi hiệu nhỏ hơn dải. Viết theo mẫu: "trung bình nhánh B cao hơn 8 điểm, trong dải nhiễu ±11–15 của 3 với 3 seed; chưa đủ để kết luận".
- **Mạng 8 màn:** số màn ≥ 0,8 trên Đề, trên Y và trên gộp 380, kèm màn thấp nhất; ghi rõ mỗi cấu hình chỉ có 1 seed.

**Ngân sách** (máy hiện tại; tốc độ lấy từ brief, giờ là suy luận khi ghi "khoảng"):

| Loại lượt | Bước | Giờ một lượt | Lượt mỗi ngày (24 giờ, 2 song song) | Chấm |
|---|---|---|---|---|
| 1-1 | 614.400 | khoảng 0,3 giờ chạy riêng; khoảng 0,47 giờ khi chạy song song (suy từ tốc độ 2-3 trong brief, chưa đo) | khoảng 80–100 | 200 lượt: 3–6 phút |
| 2-3 | 2.457.600 | 1,2 giờ chạy riêng; 1,9 giờ khi chạy song song | khoảng 20–25 | 200 lượt: 3–6 phút; 380 lượt: khoảng 10 phút |
| 8 màn | 9.998.336 | 6,0–6,6 giờ (IMPALA: 419–465 bước/giây, trung vị 453, cột `sps` của `progress.csv`, `f_out.txt` phần F6); khoảng 10,5 giờ ở tốc độ máy cũ | khoảng 3–4 (mỗi lúc một lượt) | 8 màn × 220 lượt: khoảng 14 phút |

| Quyết định (2-3, σ_train 0,03, 200 lượt, kiểm định t) | Số lượt | Giờ máy |
|---|---|---|
| Phát hiện hiệu 8 điểm | 2 × 5 | khoảng 10 giờ |
| Phát hiện hiệu 4 điểm | 2 × 15 | khoảng 31 giờ |
| Phát hiện hiệu 2 điểm | 2 × 54 | khoảng 111 giờ |
| Cùng các mức ở 1-1 (lượt rẻ khoảng 4 lần) | như trên | chia khoảng 3–4 |
| Xác nhận một mạng nộp (180 lượt + quét NOOP 310 lượt) | 0 lượt huấn luyện | khoảng 15–20 phút |
| Tái tạo một bản nộp từ cấu hình (Quy định 3.5.4) | 1 | 0,3 giờ (1-1) / 1,9 giờ (2-3) / 7 giờ (8 màn) |

## Đề xuất, xếp theo lợi ích trên chi phí

| # | Đề xuất | Tác dụng chờ đợi | Chi phí (bước, giờ) | Luật đề (3.4/3.5) | Cách kiểm | Độ chắc |
|---|---|---|---|---|---|---|
| 1 | Dùng dải nhiễu mới (Mục 3) và σ_train gộp trong mọi câu kết luận; sửa câu "hai seed lệch tới ~12/200" | Tránh kết luận sai về các hiệu 8–12 điểm (bảng g92, `right_only`, IMPALA) | 0 | Được phép (chỉ là cách đọc) | Mọi so sánh mới: so hiệu với dải trước khi viết | Cao |
| 2 | Báo cáo: khoảng Wilson hoặc Jeffreys cho từng màn, điểm từng seed, ghi K ứng viên; nói rõ lệnh chấm tất định | Báo cáo đúng thống kê, trả lời trước câu hỏi về chọn lọc | Khoảng 1–2 giờ viết | Được phép | – | Cao |
| 3 | Xác nhận mạng nộp bằng 180 lượt không trùng, và quét NOOP 31 × 10 trước khi nộp | Tìm điểm yếu riêng theo NOOP, như NOOP 22, 20, 3 của IMPALA 1-4 (0/16), để biết mạng có bền không và có gì cần nói trong báo cáo. Bước này không dự đoán được điểm Đề: lệnh chấm tất định nên điểm đó nhóm đã biết | 0 bước; khoảng 15–20 phút chấm mỗi mạng | Được phép (chỉ chấm, `evaluate.py` không đổi; script quét dùng `eval_mode=True`) | Bảng tỉ lệ theo NOOP; kiểm định χ² như Mục 1 | Cao |
| 4 | Thí nghiệm so sánh của báo cáo làm ở 1-1, 3 seed mỗi nhánh, một thay đổi có hiệu lớn (γ, lịch entropy, NOOP lúc học) | Kết luận chắc trong 2–3 giờ máy, đáp đúng Mục 6.4 của đề | 6 lượt × 614.400 = 3,7M bước, khoảng 2–3 giờ | Được phép (Mục 3.4: đổi siêu tham số) | Y từng seed; khoảng t; luật: hiệu > dải 3 với 3 seed (±11–15) | Cao |
| 5 | Luật dừng 5-2 ở 4M cho lượt 8 màn sau: dừng nếu dưới 5–10% lượt từ đầu màn đi quá x 2500 | Tiết kiệm khoảng 2,5–6M bước (1,5–3,7 giờ ở tốc độ IMPALA) mỗi lượt chết | 0 | Được phép | Ghi luật trước khi chạy; đọc `episodes.csv` | Trung bình (n = 4) |
| 6 | Luật dừng 1-1 ở 2/3 số bước (seed 7 < 50/100) hoặc ở 1/2 số bước (seed 7 < 20/100); với 2-3 hai chặng chỉ lọc lượt hỏng nặng (Y < 160 ở 1,84M) | Bớt khoảng 1/3 số bước của các lượt kém | 0 (thêm một lần chấm 100 lượt, khoảng 3 phút) | Được phép | Đếm số lần dừng nhầm trên các lượt mới | Trung bình |
| 7 | Hỏi thầy: nộp seed tốt nhất trong K seed có hợp Quy định 3.5.4 không; có được chọn mạng theo seed 2026 không | Gỡ rủi ro luật | 0 | Được phép nhưng mơ hồ (xem dưới) | – | – |
| 8 | Nếu muốn so `right_only` với `simple` hay IMPALA với Nature ở 2-3 cho chắc: thêm seed tới 5 mỗi nhánh | Thấy được hiệu ≥ 8 điểm; hiệu 4 điểm thì vẫn không | 4 nhánh × 2–3 lượt thêm × 2,46M bước, khoảng 8–12 giờ | Được phép | Trung bình Y, khoảng t | Thấp (hiệu thật có lẽ chỉ khoảng 4 điểm) |
| 9 | Không làm: luyện nhắm vào các NOOP của seed 2026 | Làm đẹp số Đề, không làm mạng tốt hơn | – | Mơ hồ (điều chỉnh trên tập thử); nên tránh | – | – |

**Điểm luật cần hỏi giảng viên.**
- **Quy định 3.5.4** ("Mọi checkpoint nộp phải tái tạo được từ cấu hình đã nộp (cho phép sai khác do ngẫu nhiên)", `de-bai.md`, dòng 69). Nếu nhóm nộp seed tốt nhất trong K seed, một lần tái tạo sẽ cho mức trung bình của cấu hình. Ví dụ: cấu hình 2-3 lượt B (bản nộp 05–06/12) tái tạo được 16/20, so với 18/20 của mạng nộp lúc đó (`rerun/retrained/`). Cần hỏi: nộp seed tốt nhất có được không, có cần ghi K không, và "sai khác do ngẫu nhiên" rộng tới đâu.
- **Chọn mạng theo seed 2026.** Đề cố ý cho mọi nhóm "cùng các điểm xuất phát", và giảng viên "chạy lại đúng lệnh này" (`de-bai.md`, Mục 4, dòng 79). Lệnh chấm lại tất định, nên chọn mạng theo seed 2026 là chọn trên đúng tập thử. Mục 3.5 không cấm, nhưng nên hỏi, hoặc ít nhất ghi rõ trong báo cáo.
- **Quét NOOP ưu tiên các NOOP của seed 2026:** cũng là nhắm vào tập thử. Được phép nhưng mơ hồ; Mục 6.B.4 khuyên quét đều cả 31 giá trị.
- **Luyện có chủ đích ở các NOOP của seed 2026:** không trái chữ (mẹo chỉ dùng khi học), nhưng trái tinh thần của việc chấm. Tôi khuyên không làm.

## Điều chưa biết

- Máy và phiên bản torch của giảng viên. Nếu thuật toán lấy mẫu của torch khác, lần chấm là một lần bốc mới trên danh sách NOOP của seed 2026; theo Mục 2, rủi ro vẫn nhỏ cho ba bản nộp.
- σ_train của mạng 8 màn, và σ_train theo p.
- Cơ chế của hiệu ứng NOOP ở 2-3 (nhịp cá bay, bộ sinh số ngẫu nhiên của trò chơi): chưa kiểm.
- Luật dừng 5-2 và luật 1-1 mới có 4 và 16 lượt kiểm, và chưa lượt nào chạy sau khi luật đã chốt.
- Tốc độ thật của lượt 1-1 trên máy mới khi chạy song song.
- Lượt IMPALA 8 màn: trong brief nó "đang chạy", nhưng `progress.csv` đã tới 9.998.336 và `eval/` có đủ 24 tệp lúc 19:02–19:15 ngày 16/12. Tôi chỉ đọc bản chép trên Windows, không đụng tới `~/PPO-Mario-wsl`.

## Nguồn

**Ngoài:**
- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., Bellemare, M. G. (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021. https://arxiv.org/abs/2108.13264. Đã đọc bản HTML v4 (https://arxiv.org/html/2108.13264v4), khoảng 100 nghìn ký tự đầu: Mục 3, 4.1–4.3, Bảng 1, chú thích Hình 6.
- Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., Meger, D. (2018). *Deep Reinforcement Learning that Matters.* AAAI 2018. https://arxiv.org/abs/1709.06560. Đã đọc PDF: mục "Random Seeds and Trials", Hình 5, mục "What recommendations can we draw".
- Colas, C., Sigaud, O., Oudeyer, P.-Y. (2018). *How Many Random Seeds? Statistical Power Analysis in Deep Reinforcement Learning Experiments.* arXiv:1806.08295. https://arxiv.org/abs/1806.08295. Đã đọc PDF: Mục 3.1, 4.2, 5.1, 5.2, 6.
- Jordan, S. M., Chandak, Y., Cohen, D., Zhang, M., Thomas, P. S. (2020). *Evaluating the Performance of Reinforcement Learning Algorithms.* ICML 2020. https://arxiv.org/abs/2006.16958. Đã đọc bản HTML v2, khoảng 100 nghìn ký tự đầu: Mục 3.1–3.2, 4, 5.1–5.2, 6.1, 6.3.
- Patterson, A., Neumann, S., White, M., White, A. (2023). *Empirical Design in Reinforcement Learning.* arXiv:2304.01315 (có bản JMLR 2024, tôi không mở). https://arxiv.org/abs/2304.01315. Đã đọc bản HTML v2, khoảng 200 nghìn ký tự đầu: Mục 2.4–2.7, 3.2, 4.4, 7.
- Brown, L. D., Cai, T. T., DasGupta, A. (2001). *Interval Estimation for a Binomial Proportion.* Statistical Science 16(2), 101–133. https://doi.org/10.1214/ss/1009213286. **Không mở được toàn văn**; chỉ đọc tóm tắt qua kết quả tìm kiếm. Thay bằng phép tính độ phủ của tôi (`d_intervals.py`).

**Trong kho:**
- `de-bai.md`
- `mario_ppo/evaluate.py`, `mario_ppo/train_joint.py`
- `docs/config-math.md`, `docs/config-review.md`, `docs/optimize-1-1.md`, `docs/more-levels.md`
- `docs/reports/report-1-1.md`, `report-2-3.md`, `report-4-1.md`
- `research_notes/Mario PPO paper review/architecture_and_eval.md`
- `experiments/estimator_noise.py`, `experiments/eval_seeds_summary.py`
- `runs/**/eval/*.json`, `runs/eval-seeds/*/`, `runs/**/progress.csv`, `runs/**/episodes.csv`
- `runs/2-1/*/eval/value-2-1-step_007798784*/summary.txt`
- `runs/8-levels/from-scratch-10m/eval/step-009998336-noop-sweep/5-2/sweep.json`, `runs/more-levels/nine-from-scratch/eval/noop-sweep-5-{1,2}/sweep.json`
- `runs/8-levels/impala-opt-10m-seed1/`
- `submission/ket-qua-*.json`
- `rerun/retrained/`, `rerun/explore/KET-QUA-2-3.md` (chưa commit)
- Commit `42b11d3`

**Script và kết quả phân tích** (thư mục nháp `C:\Users\dungbt06\AppData\Local\Temp\claude\s\975750620292\scratchpad\agent-G\`):
- `inventory.py`, `list_runs.py`
- `a_grading_noise.py`, `a2_noop_2_3.py`, `a3_noop_strong.py`
- `b_train_seed.py`
- `c_early.py`, `c3_52.py`
- `d_intervals.py`
- `e_power.py`
- `f_extra.py` (các số phụ: phần NOOP chung, số NOOP từng seed, điểm yếu theo NOOP ngoài seed 2026, P(qua) và P(cải thiện) của hai mạng 8 màn, tốc độ)
- `pdf2txt.py` (đọc PDF bài báo)
- Kết quả: `a_out.txt`, `a2_out.txt`, `a3_out.txt`, `b_out.txt`, `c_out.txt`, `c3_out.txt`, `d_out.txt`, `e_out.txt`, `f_out.txt`
