# Chọn siêu tham số cho PPO ở Mario: quy tắc, lý do, cách tìm, và chỗ còn làm tốt hơn được

16/12/2026. Đã đọc `de-bai.md`, `docs/config-review.md`, `docs/config-math.md`, `docs/optimize-1-1.md`, `mario_ppo/{ppo,model,train_joint}.py`, các báo cáo `01`, `05`, `06`, `07`, cùng log và kết quả chấm của 16 lượt 1-1, 44 lượt 2-3, 2 lượt 4-1 và 2 lượt 8 màn; không huấn luyện, không chấm, không chạy trình giả lập.

**Cách làm:**
- Số mới do các script offline tính: `analyze.py`, `lrcap.py`, `lrfreeze.py`, `lrseeds.py`, `lrseeds2.py`, `anova23.py`. Kết quả ở `out1.txt`, `out2.txt`. Tất cả nằm trong thư mục nháp `C:\Users\dungbt06\AppData\Local\Temp\claude\s\975750620292\scratchpad\agent-C\`.
- Nguồn ngoài do một tác tử phụ tôi giao việc tải về và đọc (PDF và mã nguồn). Nó ghi lại chỗ đã đọc, và tôi dùng các ghi chép đó. Bản sao nằm ở `...\agent-C\lit\`.

**Nhãn:** **[ngoài]** là tài liệu ngoài, kèm chỗ đã đọc. **[kho]** là số đọc từ tệp trong repo. **[suy luận]** là suy luận của tôi.

**Quy ước như brief chung:**
- Y = số cờ trên 200 lượt (seed 7 × 100 + seed 11 × 100).
- "Đề" = 20 lượt, seed 2026.
- "cờ" = số lượt chạm cờ.

## Tóm tắt

1. **Ở phần lớn các lần cập nhật giữa lượt, `target_kl` 0,03 là thứ cắt độ dài bước.** [kho, `out2.txt`]
   - Ở 60% giữa lượt, 54–100% số lần cập nhật bị dừng sớm, tùy lượt. Mỗi lần chỉ chạy trung bình 3,8–8,3 epoch thay vì 10.
   - Ở các lần còn lại (tới 46% ở 1-1), đủ 10 epoch dưới phép cắt 0,15 vẫn chỉ cho KL 0,018–0,021. Ở đó tốc độ học, số epoch và phép cắt cùng giới hạn bước.
   - Nhánh "KL > 0,03 thì chia tốc độ học" chỉ chạy ở 0–1% số lần cập nhật.
   - Vì vậy `optimize-1-1.md` Mục 9.4 cần sửa. Mục đó quy KL bão hòa quanh 0,023 cho "phép cắt cùng 10 epoch". Điều đó sai về nguyên nhân ở các lần bị dừng sớm, và chưa đủ ở các lần còn lại.
   - `target_kl` chưa từng được đổi: 84/85 cấu hình lượt chạy dùng 0,03; lượt còn lại là `baseline-s1`, không có `target_kl`.
2. **Vì vậy `lr_control` phản ứng rất yếu ở giữa lượt.** [kho, `lrcap.py`, `lrseeds2.py`]
   - Ở 1-1 và 4-1, tốc độ học nằm đúng trần ở 96–100% số lần cập nhật, tức thực chất là lịch tuyến tính 4e-4 hoặc 6e-4 về 0.
   - Ở 2-3 (14/18 seed của 8 nhóm có lặp seed) và lượt 8 màn IMPALA, tốc độ học thường nằm dưới trần.
   - Khi đã dưới trần, nó gần như **đứng yên**: chỉ đổi ở 0,3–1,7% số lần cập nhật (đo ở seed 1 của ba lượt). Mức nó dừng lại do vài cú KL lớn ngẫu nhiên đặt ra.
   - Tỉ lệ tốc độ học trên trần ở giữa lượt khác nhau theo seed: 0,40–1,00 ở 2-3. Ví dụ ba seed `ro` chặng 1 có tỉ lệ 0,52 / 0,75 / 1,00. Riêng IMPALA g92 thì cả hai seed ở trần.
3. **Pha KL giảm về gần 0 ở 15–25% cuối lượt có lẽ không phí bước.** [kho]
   - Lượt 8 màn nộp (`eight-from-old-4m`), từ 7,5M tới 10M bước: KL đi 0,021 → 0,0016, còn tỉ lệ chạm cờ lúc học của 3-1, 5-1, 5-2 đi 0,65–0,68 → 0,86–0,92.
   - Nhưng lịch entropy cũng kết thúc trong cùng đoạn, nên chưa tách được phần của tốc độ học.
   - Ở 1-1, giữ trần cuối 1e-4 làm giảm 8 cờ. Hiệu này chỉ khoảng 1,2 sai số chuẩn, tức nằm trong nhiễu.
   - Lượt 8 màn IMPALA mới có tốc độ học gần như cùng mức ở 15% cuối lượt, nhưng giữ KL 0,018 tới 95% lượt. Nó kém lượt cũ ở 1-4 và 5-2. Mối liên hệ giữa hai điều đó chỉ là giả thuyết: lượt đổi nhiều thứ cùng lúc.
4. **Điểm ở checkpoint sớm không xếp hạng được các lượt tốt.** [kho, `out1.txt`]
   - 1-1, 12 lượt "cạnh tranh" (đã bỏ γ 0,97 và hai lượt đối chứng): tương quan hạng Spearman giữa seed 7 ở 17–50% ngân sách và seed 11 cuối lượt là −0,16 tới +0,17. Ở 67% là +0,57, ở 83% là +0,77. Mức trần do nhiễu chấm là +0,80.
   - 2-3, 22 lượt 2,46M: tỉ lệ chạm cờ lúc học ở ≤ 50% ngân sách có Spearman ≤ +0,28 với Y cuối.
   - Hệ quả: Hyperband/ASHA chỉ dùng được như một bộ lọc thảm họa từ khoảng 50% ngân sách.
   - Thêm nữa, một lượt bị cắt ngắn không giống một lượt có ngân sách ngắn. Cùng cấu hình C, cùng seed, ở bước 1,23M: lượt có ngân sách 1,23M được 79/100, lượt có ngân sách 1,84M chỉ được 57/100.
5. **Nhiễu seed gộp từ 14 nhóm cùng cấu hình là 9,6 cờ/200** (khoảng 95%: 7,4–13,9; 20 bậc tự do). [kho]
   - Phần do seed huấn luyện là 8,6, phần nhị thức của lần chấm là 4,4.
   - Để thấy hiệu 16 cờ (8 điểm phần trăm) với độ mạnh 80% cần khoảng 6 seed mỗi nhánh. Hiệu 8 cờ cần khoảng 23 seed.
   - Chọn cấu hình tốt nhất trong N cấu hình thật ra như nhau sẽ cho số cao hơn thật khoảng +10 cờ khi N = 4 và +15 cờ khi N = 10.
6. **Ở 2-3 với 2,46M bước, 12 cấu hình (22 lượt) không khác nhau hơn mức khác nhau giữa các seed.** [kho, `anova23.py`]
   - Phân tích phương sai một yếu tố cho F = 0,69, p = 0,72.
   - Ước lượng phương sai giữa các cấu hình bằng 0.
   - Tinh chỉnh thêm ở đây không đo được với số seed nhóm chạy nổi.
7. **Xếp theo bằng chứng trong kho, các siêu tham số có hiệu lớn hơn nhiễu là:**
   - độ lớn tốc độ học (trần 4e-4 so với 1,5e-4, cả hai đều giảm về 0, gộp với 16 × 256): +37 và +55 cờ ở hai seed (1-1);
   - lịch entropy về 0,001: +24 cờ (1-1);
   - γ khi học từ đầu: 0,97 làm mất 102 cờ ở 1-1;
   - γ 0,97 nối từ checkpoint ở 2-1: có lợi lớn.
   - Còn λ, `num_steps` và mọi thay đổi ở 2-3 đều nằm trong nhiễu.
   - Clip, epoch, `target_kl`, `vf_coef`, `max_grad_norm` và các tham số của Adam chưa từng đổi.
8. **Phương pháp hợp với một máy chạy khoảng 2 lượt song song:**
   - Dùng thiết kế nhân tố từng phần hoặc đổi một thứ mỗi lần, có dự đoán ghi trước, như nhóm đã làm.
   - Chạy trên màn rẻ, ở ngân sách mà mức đối chứng còn xa trần (ví dụ 4-1 ở 614k, Y 0,83), với ≥ 3 seed mỗi nhánh. 1-1 ở 614k đã sát trần (176–197/200), nên chỉ phát hiện được thay đổi có hại.
   - Chỉ dừng sớm lượt hỏng nặng, từ khoảng 50% ngân sách.
   - Không dùng PBT: cần 20–40 cá thể, và Quy định 3.5.4 với cách này còn mơ hồ.
   - Random search hoặc TPE chỉ đáng dùng khi có ≥ 30–40 lượt, và phải xác nhận lại bằng seed mới.
9. **`approx_kl` của nhóm không cùng đại lượng với "0,02" trong tài liệu.** [ngoài + kho]
   - Nhóm lấy trung bình trên mọi mini-batch của mọi epoch, đo trước mỗi bước Adam.
   - CleanRL ghi giá trị của mini-batch cuối ở epoch cuối. SB3 ghi trung bình của epoch cuối.
   - Câu "approx_kl thường dưới 0,02" của bài "37 chi tiết" là một quan sát, không phải ngưỡng.
   - [suy luận] KL thật giữa chính sách trước và sau một lần cập nhật của nhóm có lẽ khoảng 0,03–0,05.
10. **Đối chiếu `docs/config-review.md`:**
    - Đúng: `target_kl` là thứ cắt độ dài bước ở phần lớn các lần cập nhật khi học nhiều màn; cài torch có CUDA; không dùng IMPALA khi còn chạy CPU.
    - Sai: "giữ lr 2e-4 giảm tuyến tính" (`config-math.md` Mục 1 sau đó thấy đầu lượt thiếu bước; A cho +37 / +55 cờ) và "giữ 8 × 512" (16 × 256 nhanh hơn 14–29%, không hại).
    - Ở `config-math.md` Mục 5, câu chung "hệ số entropy không quyết định độ ngẫu nhiên" bị F (+24 cờ) và độ nhạy β đo được lật.
    - Chưa từng làm đúng như đề xuất: thí nghiệm γ với `normalize_reward` ở cả hai nhánh, chia bước theo |GAE|, và đặt 4–6 epoch. Riêng 4–6 epoch thì thực tế đã xảy ra, vì `target_kl` cắt bớt epoch.

## Hiện trạng trong dự án

**Các công thức đang nộp.** Xem brief chung và `README.md`. Chúng có chung một khung:
- Nature-CNN hoặc IMPALA, 16 môi trường.
- 256 bước mỗi đoạn thu ở 1-1 và 4-1; 128 bước ở 2-3 và lượt 8 màn mới.
- Mini-batch luôn 256 mẫu, 10 epoch, `target_kl` 0,03, clip 0,15, `vf_coef` 0,5, `max_grad_norm` 0,5, Adam eps 1e-5.
- γ 0,9 và λ 0,95. Lượt 8 màn cũ dùng λ 1,0.
- `lr_control` với `kl_target` 0,02, hệ số 1,5, trần 4e-4 tới 8e-4 giảm tuyến tính về 0.
- Entropy 0,01 → 0,001, cộng một pha β âm hoặc Target-H ở 2-3.

**Nhóm đã chọn siêu tham số bằng bốn cách:**
- **Thiết kế nhân tố từng phần.** Ở 1-1, ngân sách 614.400 bước, chạy hai đợt 2^(4−1) (`optimize-1-1.md` Mục 3, 8). Luật quyết định và dự đoán được ghi trước khi chạy (Mục 4, 8.1). Cấu hình thắng được xác nhận bằng seed mới (Mục 11, 13.4).
- **Mô hình toán để chọn mức.** Gồm KL ≈ S·lr² (`config-math.md` Mục 1), mô hình quãng đường M (`optimize-1-1.md` Mục 9.1), luật chết theo số lần tới vùng (Mục 22.1) và độ nhạy entropy theo β (Mục 29.3).
- **Đổi một thứ mỗi lần.** Mỗi lượt nối ở 2-3 chỉ đổi một chỗ so với lượt trước (Mục 22–33).
- **Lặp seed.** Lặp seed cho các hướng chính ở 2-3 trên máy mới (Mục 32, 33).

**Các khóa chưa từng đổi.** Đếm trên 85 `config.yaml` của các lượt [kho]:

| Khóa | Giá trị | Số lượt |
|---|---|---|
| `clip_coef` | 0,15 | 84 |
| `update_epochs` | 10 | 84 |
| `target_kl` | 0,03 | 84 |
| `vf_coef` | 0,5 | 84 |
| `max_grad_norm` | 0,5 | 85 |
| `adam_eps` | 1e-5 | 85 |
| `norm_adv` | true | 85 |
| `clip_vloss` | false | 85 |

- Lượt còn lại là `runs/1-1/baseline-s1`, theo cấu hình mặc định của thầy: 4 epoch, clip 0,2, `vf_coef` 0,25, không có `target_kl`, `normalize_reward` bật, lịch 2,5e-4 trên 5M bước.
- Lượt này đạt Đề 0,45 / 0,55 / 0,85 / 0,95 ở 0,5 / 1,0 / 1,5 / 2,0M bước, và lúc dừng tốc độ học vẫn còn 1,5e-4. Nó đổi cả cụm khóa cùng lúc, nên không quy được cho khóa nào (`01-so-cai-cau-hinh.md`).
- `normalize_reward` chỉ bật ở lượt này. Các lượt khác co thưởng bằng tay.

**Lượt 8 màn IMPALA trong brief đã xong, không còn "đang chạy".**
- Bản chép `runs/8-levels/impala-opt-10m-seed1` có `progress.csv` tới 9.998.336 bước (ghi lúc 19:01). Lượt đã được chấm: Y tổng 1.472/1.600, so với 1.498 của mạng nộp. 1-4 được 152 và 5-2 được 146 (Đề 15/20) [kho].
- Các báo cáo `01`, `05`, `06`, `07` cũng ghi điều này. Ở đây tôi chỉ dùng lượt này để đọc chẩn đoán (`lr`, KL, epoch), không dùng để quy hiệu cho khóa nào.

## 1. Quy tắc cho từng siêu tham số

### 1.0 Bảng tổng hợp

| Siêu tham số | Quy tắc thường dùng | Cơ chế | Tài liệu lớn nói gì | Dự án đo được gì | Trạng thái |
|---|---|---|---|---|---|
| Tốc độ học, lịch | Adam 2,5e-4 (Atari) / 3e-4 (MuJoCo), giảm tuyến tính về 0 | KL ≈ S·lr², với S tăng 8–56 lần trong một lượt | Andrychowicz: quan trọng, 3e-4 an toàn, lịch giảm lợi nhỏ. Engstrom: lịch giảm là một "tối ưu mức mã" có ảnh hưởng | Trần 4e-4 thắng 1,5e-4: +37 / +55 cờ (2 seed). Giữ trần cuối 1e-4 thay vì về 0: −8 cờ (trong nhiễu) | Gần tốt nhất về độ lớn. Bộ điều khiển KL phản ứng yếu khi có `target_kl` (Mục 1.1) |
| `target_kl` | 0,01–0,03, hoặc không dùng | Dừng các epoch còn lại khi KL vượt ngưỡng | 37 chi tiết: kỹ thuật phụ, tắt mặc định | Cắt độ dài bước ở 54–100% số lần cập nhật giữa lượt (Tóm tắt, ý 1) | Chưa từng đổi; đáng thử nhất |
| Adam eps, β | eps 1e-5 (baselines) hoặc 1e-7/1e-8; β1 0,9 | Chặn bước khi phương sai gradient gần 0 | Andrychowicz: eps không đổi kết quả; nên dùng β1 0,9 | Chưa đổi | Cố định |
| num_envs × num_steps | 8 × 128 (Atari), 2.048 mẫu một môi trường (MuJoCo) | Số mẫu mỗi lần cập nhật; độ dài đoạn và độ chệch bootstrap | Andrychowicz: có ảnh hưởng đáng kể, nên chỉnh. McCandlish: B ≪ B_noise thì tiết kiệm mẫu | 2.048 so với 4.096: +8 cờ (1 seed). 16 × 256 so với 8 × 512: không hại | Đáng thử 1.024 |
| Epoch, mini-batch | 3–4 epoch (Atari), 10 (MuJoCo); 4–32 mini-batch | Dùng lại mẫu so với đi lệch khỏi chính sách thu dữ liệu | Andrychowicz: nhiều lượt qua dữ liệu là cần. PPG: với PPO, 3 epoch tốt nhất (Procgen) | Danh nghĩa 10, thực tế 3,8–8,3 do `target_kl` | Bị `target_kl` chi phối |
| `clip_coef` | 0,1–0,3 | Vùng tin cậy theo tỉ số xác suất | Schulman, Bảng 1: 0,2 tốt nhất trên MuJoCo. Andrychowicz: bắt đầu 0,25 | Chưa đổi; tỉ lệ cắt 0,10–0,34 | Ưu tiên thấp |
| γ | 0,99 rồi chỉnh theo môi trường | Tầm nhìn 1/(1−γ) bước | Andrychowicz: một trong các tham số quan trọng nhất | Học từ đầu: 0,97 mất 102 cờ ở 1-1. Nối muộn: 0,95 +6 cờ (1 seed); 0,97 ở 2-1 lợi lớn | γ 0,9 làm nền là đúng; tăng γ ở cuối lượt là ứng viên |
| λ | 0,9–0,95 | Đánh đổi độ chệch và phương sai của lợi thế | Andrychowicz: 0,9 tốt | 0,95 so với 1,0: +2 cờ, nằm trong nhiễu | Cố định 0,95 |
| `vf_coef`, thân chung | 0,5 trên ½·MSE (tức 0,25·MSE) | Critic và actor tranh nhau gradient đã cắt | Andrychowicz: tách mạng tốt hơn (MuJoCo). PPG: chia chung thân là quan trọng với ảnh | 0,5 trên MSE không có ½, tức gấp đôi CleanRL; chưa đổi | Ưu tiên thấp |
| `max_grad_norm` | 0,5 | Cắt chuẩn gradient | Andrychowicz: lợi nhỏ, ngưỡng ít quan trọng | Luôn bị chạm: chuẩn gradient trước khi cắt là 0,7–3,3 | Cố định, nhưng cần biết là nó luôn hoạt động |
| Chuẩn hóa lợi thế | Theo mini-batch | Thang lợi thế không đổi | Andrychowicz: ảnh hưởng ít | Là điều kiện để mẹo "nhân thưởng khi đổi γ" không đụng tới actor | Cố định |
| Chuẩn hóa phần thưởng / giá trị | VecNormalize, PopArt | Giữ thang của V | Engstrom: co thưởng có ảnh hưởng đáng kể. Andrychowicz: chuẩn hóa giá trị có ảnh hưởng lớn, theo cả hai chiều | Nhóm nhân thưởng với (1 − γ_mới)/(1 − γ_cũ) | `normalize_reward` chưa từng so |
| Khởi tạo | Trực giao, gain √2; đầu chính sách 0,01; đầu giá trị 1 | Chính sách ban đầu gần đều | Andrychowicz: thu nhỏ lớp cuối của chính sách là "phát hiện bất ngờ nhất" | Khớp (`model.py`, dòng 14–17 và 74–75) | Cố định |

### 1.1 Tốc độ học, lịch, `lr_control` và `target_kl`

**Kết luận.**
- Độ lớn tốc độ học là đòn bẩy đã chứng minh trong kho.
- Pha KL về gần 0 ở cuối lượt có lẽ có lợi. Phần của riêng tốc độ học chưa tách được khỏi lịch entropy, vì hai lịch kết thúc cùng lúc.
- Cách cài `lr_control` cùng với `target_kl` 0,03 làm luật KL phản ứng rất yếu ở giữa lượt.
- Ở 54–100% số lần cập nhật giữa lượt, thứ cắt độ dài bước là `target_kl`. Núm này chưa từng được thử.

**Bằng chứng ngoài.**
- **Luật KL kiểu PPO gốc.** Schulman và cộng sự (2017), arXiv 1707.06347, Mục 4: hệ số phạt KL β nhân hoặc chia 2 khi KL lệch quá 1,5 lần mục tiêu. Các hằng số này mang tính kinh nghiệm, và thuật toán "không nhạy" với chúng. Bảng 1 (MuJoCo) cho thấy biến thể phạt KL kém phép cắt: 0,68–0,74 so với 0,76–0,82.
- **Tốc độ học tự chỉnh theo KL được dùng thật.**
  - `rsl_rl` (mã `rsl_rl/algorithms/ppo.py`) và Rudin và cộng sự (CoRL 2021, PMLR 164, 2022), Phụ lục A.4, Bảng 3. Luật: KL > 2·KL* thì chia tốc độ học cho 1,5; KL < KL*/2 thì nhân 1,5; tốc độ học trong [1e-5, 1e-2]; KL* = 0,01. Luật chạy trên từng mini-batch.
  - Không có `target_kl` dừng sớm. Vì vậy KL mà luật nhìn thấy luôn phản ứng theo tốc độ học.
  - `rl_games`, lớp `AdaptiveScheduler`, dùng cùng luật 2×/0,5×.
- **Lịch giảm.**
  - Andrychowicz và cộng sự (2021), Mục 3.7: Adam 3e-4 an toàn. Giảm tuyến tính về 0 giúp 4/5 bài, nhưng lợi rất nhỏ, trừ Ant (+15%). Chỉ có MuJoCo.
  - Engstrom và cộng sự (2020), Mục 3, Hình 1: lịch giảm tốc độ học của Adam là một trong các tối ưu mức mã có ảnh hưởng đáng kể (Humanoid, Walker2d).
- **Cách tính approx_kl khác nhau giữa các thư viện.**
  - CleanRL `ppo_atari.py` (dòng 272–274, 309–310, 322): KL tính cho từng mini-batch, trước bước Adam của mini-batch đó. Giá trị ghi là của mini-batch cuối ở epoch cuối. Phép kiểm `target_kl` chạy mỗi epoch trên giá trị đó.
  - SB3 `ppo.py` (dòng 205, 262–290): dừng ngay trong mini-batch khi KL > 1,5·`target_kl`. Giá trị ghi là trung bình của epoch cuối.
  - 37 chi tiết, mục "Recommendations" số 3: "We have generally found the `approx_kl` stays below 0.02". Đây là quan sát, không phải ngưỡng rút ra từ thí nghiệm.

**Bằng chứng trong kho.**
- **Mô hình KL ≈ S·lr².** S tăng 8–56 lần trong một lượt (`config-math.md` Mục 1). Ở 1-1, lịch 1,5e-4 cho KL chỉ 0,005 ở đầu lượt.
  - Vì sao bậc hai: với bước nhỏ, D_KL ≈ ½ Δθᵀ F Δθ, với F là ma trận Fisher của chính sách. Δθ tỉ lệ với tốc độ học, nên KL tỉ lệ với lr² (`config-math.md` Mục 1).
  - Vì sao S tăng: `config-math.md` Mục 1 ghi là chưa tách được nguyên nhân, và nêu hai khả năng. [suy luận] Adam chia gradient cho căn bậc hai mômen bậc hai của nó, nên mỗi tham số đi khoảng lr mỗi bước dù gradient lớn hay nhỏ. Bước Δθ vì thế không co lại khi gradient nhỏ dần. Trong khi đó, khi chính sách sắc lại, các đặc trưng và logit lớn dần, nên cùng một Δθ làm đổi xác suất nhiều hơn. Hai điều này khớp với việc S tăng cùng lúc entropy giảm.
- **Hiệu của tốc độ học (yếu tố A, gộp với 16 × 256)** (`optimize-1-1.md` Mục 7.1 và 10.1):

  | Seed | Đối chứng | A | Hiệu |
  |---|---|---|---|
  | 1 | 0,610 | 0,795 | +37 cờ |
  | 2 | 0,540 | 0,815 | +55 cờ |

- **Các yếu tố khác ở 1-1.** G (trần 6e-4) +0,041. E (trần cuối 1e-4 thay vì về 0) −0,039. Cả hai có sai số khoảng 0,05, nên nằm trong nhiễu.
- **`target_kl` cắt bước ở phần lớn các lần cập nhật.** [kho, `lrcap.py`] Số của 60% giữa lượt. Các dòng 2-3 và 8 màn chỉ là seed 1 (xem bảng theo seed ở dưới):

  | Lượt | lr nằm ở trần | Dừng sớm vì `target_kl` | Epoch trung bình | KL trung vị | lr / trần |
  |---|---|---|---|---|---|
  | 1-1 `c1-e0-f1-g0` (trần 4e-4, 16 × 256) | 100% | 54% | 8,3 | 0,021 | 1,00 |
  | 1-1 `c0-e0-f1-g1` (trần 6e-4) | 100% | 88% | 6,5 | 0,022 | 1,00 |
  | 4-1 `fast-819k` (trần 6e-4) | 100% | 83% | 6,4 | 0,023 | 1,00 |
  | 2-3 `ro` chặng 1, seed 1 (trần 8e-4, 16 × 128) | 0% | 78% | 6,6 | 0,020 | 0,44–0,60 |
  | 2-3 P1 một chặng, seed 1 | 0% | 82% | 6,3 | 0,020 | 0,48–0,53 |
  | 2-3 IMPALA g92, seed 1 (trần 4e-4) | 100% | 100% | 3,8 | 0,021 | 1,00 |
  | 8 màn `impala-opt` | 0% | 95% | 5,3 | 0,019 | 0,22–0,41 |

  - Tính trên cả lượt, KL > 0,03 (nhánh chia tốc độ học) chỉ xảy ra ở 0–1% số lần cập nhật.
  - Ở 1-1, các lần cập nhật chạy đủ 10 epoch có KL 0,018–0,021. Các lần bị dừng sớm có KL 0,022–0,023.
  - Vậy ở các lần bị dừng sớm, mức 0,022–0,023 mà `optimize-1-1.md` Mục 9.4 quy cho "phép cắt cùng 10 epoch" thật ra do `target_kl` cắt.
  - Ở các lần chạy đủ 10 epoch (46% ở `c1-e0-f1-g0`, ít hơn ở các lượt khác), tốc độ học, số epoch và phép cắt cùng giới hạn KL ở 0,018–0,021. Ở đó Mục 9.4 chưa sai, chỉ chưa đủ.
- **Khi đã rơi xuống dưới trần, tốc độ học gần như đứng yên** [kho, `lrfreeze.py`, đo ở seed 1 của `ro` chặng 1, P1 và 8 màn `impala-opt`]:
  - Ở 60% giữa lượt, tốc độ học chỉ đổi ở 0,3–1,7% số lần cập nhật nằm dưới trần.
  - Mức nó dừng lại do khoảng 6 cú KL > 0,03 quyết định. Mỗi cú làm tốc độ học giảm 1,5 lần, và các cú này xảy ra rải rác (KL lúc đó 0,03–0,085).
  - Ở lượt 8 màn, tốc độ học nằm ở 3,3e-5 tới 1,1e-4 suốt khoảng 6M bước giữa lượt, trong khi trần là 1,2–3,2e-4.
- **Vị trí so với trần khác nhau theo seed** [kho, `lrseeds2.py`]. Trung vị của lr/trần ở 60% giữa lượt, cho cả 8 nhóm 2-3 có lặp seed:

  | Nhóm 2-3 | Seed 1 | Seed 2 | Seed 3 |
  |---|---|---|---|
  | `ro` chặng 1 | 0,52 | 0,75 | 1,00 |
  | Nature chặng 1 (seed1, rerun, seed2) | 0,91 | 0,75 | 0,71 |
  | IMPALA chặng 1 | 0,69 | 0,55 | – |
  | P1 | 0,52 | 0,54 | – |
  | g92 Target-H | 0,44 | 0,96 | – |
  | g92 taper | 0,81 | 0,67 | – |
  | IMPALA g92 | 1,00 | 1,00 | – |
  | Nature một chặng 2,46M | 0,60 | 0,40 | – |

  - 14/18 seed nằm dưới trần rõ rệt (≤ 0,91). Chênh giữa hai seed cùng nhóm lớn nhất ở `ro` chặng 1 (0,52 so với 1,00) và g92 Target-H (0,44 so với 0,96). Ở IMPALA chặng 1, P1 và IMPALA g92, hai seed gần nhau.
  - Ví dụ, ở đoạn 0,4–0,8M bước, `ro` chặng 1 seed 1 có tốc độ học 2,26e-4, còn seed 2 và 3 vẫn ở trần 5,40e-4 [kho, `lrseeds.py`]. Đây là một seed rời trần sớm, không phải hai mức đứng yên khác nhau.
- **Pha cuối lượt, khi KL về gần 0, là pha tăng mạnh** [kho]:
  - **2-3.** Ba lượt có ngân sách 1,23M đi từ 57 / 57 / 67 lên 67 / 75 / 79 (seed 7) trong 0,2M bước cuối. Lượt 1,84M đi từ 57 ở 1,23M lên 84 ở cuối (`optimize-1-1.md` Mục 22.5, 24.6).
  - **8 màn cũ.** Từ 7,5M tới 10M bước, tỉ lệ chạm cờ lúc học:

    | Màn | Ở 7,5M | Ở 10M |
    |---|---|---|
    | 3-1 | 0,67 | 0,92 |
    | 5-1 | 0,68 | 0,92 |
    | 5-2 | 0,65 | 0,86 |
    | 1-4 | 0,80 | 0,96 |

    Trong đoạn đó tốc độ học đi 5,3e-5 → 5e-6 và KL đi 0,021 → 0,0016.
  - **8 màn IMPALA mới.** KL ở các đoạn 75–95% lượt là 0,018–0,019, đến 5% cuối mới xuống 0,006. Tốc độ học ở 15% cuối gần như cùng mức với lượt cũ (3,3e-5 → 1,0e-5, so với 3,5e-5 → 5e-6). Chỗ khác là KL, tức `lr_control` đã giữ tốc độ học thấp từ trước.
  - **Gây nhiễu.** Trong cả ba ví dụ trên, lịch entropy cũng tính theo `total_steps` và kết thúc trong cùng đoạn cuối. Vậy đây là bằng chứng cho "đoạn cuối của cả hai lịch", chưa phải cho riêng tốc độ học. Phép so có kiểm soát duy nhất là E ở 1-1 (−8 cờ, trong nhiễu).

**Suy luận.**
- **Vì sao luật KL phản ứng yếu.** Dải không can thiệp là [0,0133; 0,03]. Khi `target_kl` dừng các epoch ngay khi KL trung bình của một epoch vượt 0,03, KL trung bình của cả lần cập nhật gần như luôn nằm trong dải đó, dù tốc độ học là bao nhiêu. Tốc độ học cao hơn chỉ làm dừng sớm hơn. Tín hiệu điều khiển vì thế gần như phẳng theo tốc độ học. Luật chỉ còn hai tác dụng:
  - kéo tốc độ học lên trần ở đầu lượt;
  - giảm tốc độ học khi có cú KL lớn hiếm.

  `rsl_rl` tránh được vấn đề này vì không dùng `target_kl`.
- **Hệ quả với seed.** Đường đi của tốc độ học thành một nguồn ngẫu nhiên riêng của từng seed, gồm cả số epoch và lượng tính toán. Tôi không thấy nó tương quan với Y: `ro` chặng 1 có lr/trần 0,52 / 0,75 / 1,00 mà Y sau chặng 1 là 182 / 180 / 161. Nhưng nó làm "một cấu hình" thật ra là nhiều lịch tốc độ học khác nhau.
- **Vì sao pha cuối có thể có lợi.**
  - Gradient chính sách chủ yếu là nhiễu: một đoạn thu 4.096 mẫu chỉ có 2–19% năng lượng là tín hiệu (`config-math.md` Mục 2).
  - Khi đó chính sách đi như một bước ngẫu nhiên có biên độ tỉ lệ với tốc độ học. Đưa tốc độ học về 0 thu nhỏ biên độ đó, như SGD với tốc độ học giảm dần.
  - Vì chấm bằng lấy mẫu, một chính sách "đứng yên" ở điểm tốt có lợi trực tiếp.
- **So sánh KL với tài liệu.**
  - Mini-batch đầu của mỗi lần cập nhật luôn có KL ≈ 0, và KL tăng dần qua các epoch. Vì vậy trung bình trên mọi mini-batch thấp hơn KL ở cuối lần cập nhật.
  - Nếu KL tăng tuyến tính theo số bước (đi kiểu ngẫu nhiên) thì trung bình bằng khoảng 1/2 KL cuối; nếu tăng bậc hai thì khoảng 1/3.
  - Lần dừng sớm chỉ xảy ra khi KL trung bình của epoch cuối đã > 0,03.
  - Vậy KL thật giữa chính sách cũ và mới có lẽ khoảng 0,03–0,05. Tức con số 0,02 của nhóm ứng với khoảng gấp 1,5–2,5 lần con số 0,02 mà CleanRL ghi. Chưa đo.

**Chỗ còn trống.**
- Chưa có lượt nào đổi `target_kl` (0,02 / 0,045 / tắt).
- Chưa có lượt nào thay `lr_control` bằng lịch tuyến tính ở cùng trần cho 2-3, nơi tốc độ học thật khác trần.
- Chưa đo KL cuối lần cập nhật bằng một lượt chuyển tiếp không học.

### 1.2 Adam eps và β, `max_grad_norm`, khởi tạo

**Kết luận.** Cố định cả ba. Không có lý do tinh chỉnh với ngân sách của nhóm.

**Bằng chứng ngoài.**
- **Adam.** Andrychowicz và cộng sự (2021), Mục 3.7 và Hình 68: eps quét 1e-9 … 1e-4 không khác nhau; khuyên β1 = 0,9.
- **Cắt chuẩn gradient.** Cùng bài, Mục 3.3: lợi nhỏ, và ngưỡng ít quan trọng.
- **Khởi tạo.**
  - 37 chi tiết, mục cốt lõi 2: khởi tạo trực giao, gain √2 cho lớp ẩn, 0,01 cho đầu chính sách, 1 cho đầu giá trị.
  - Andrychowicz và cộng sự, Mục 3.2: thu nhỏ lớp cuối của chính sách 100 lần, riêng điều này cho Humanoid thêm 66%.

**Bằng chứng trong kho.**
- `model.py` (dòng 14–17, 74–75) khớp 37 chi tiết.
- Adam dùng eps 1e-5 và β mặc định (0,9; 0,999) của torch, vì `train_joint.py` chỉ truyền `eps`.
- Chuẩn gradient trước khi cắt, trung vị theo đoạn:

  | Mạng | Chuẩn gradient |
  |---|---|
  | Nature | 0,7–1,5 |
  | IMPALA | 1,9–3,3 |
  | Lượt cũ (`config-review.md` Mục 2) | 1,1–1,5 |

  Như vậy phép cắt 0,5 hoạt động ở gần như mọi bước [kho, `out1.txt`].

**Suy luận.**
- Vì mọi bước đều bị cắt, `max_grad_norm` thực chất đưa gradient của mọi mini-batch về cùng chuẩn 0,5 trước Adam.
- Adam gần như không đổi khi cả gradient bị nhân một hằng số, vì nó chia cho căn bậc hai mômen bậc hai. Vậy mức 0,5 tự nó ít quan trọng, khớp với Andrychowicz. Gradient của IMPALA bị co nhiều hơn Nature 2–4 lần, nhưng điều đó không làm bước Adam của IMPALA nhỏ hơn.
- Thứ phép cắt thật sự đổi là: mini-batch có gradient lớn bất thường không được đi xa hơn các mini-batch khác, và phần của critic trong gradient chung lấn phần của actor khi mất mát critic lớn (Mục 1.5).
- Eps 1e-5 cũng không đáng kể. Với chuẩn 0,5 chia cho khoảng 1,7 triệu tham số (phần lớn ở lớp ẩn 3136 × 512 của Nature), gradient trung bình mỗi tham số cỡ 4e-4, lớn hơn eps khoảng 40 lần. Đây là ước tính thô, chưa đo theo từng lớp.

**Chỗ còn trống.** Không có. Đây là các khóa nên cố định.

### 1.3 Kích thước batch: `num_envs` × `num_steps`

**Kết luận.**
- **Số môi trường bị CPU giới hạn**, nên giữ 16. Phần còn đổi được là `num_steps`.
- **Độ chệch không giới hạn `num_steps`.** Với γλ của nhóm, đoạn 64 bước đã đủ dài để độ chệch bootstrap không đáng kể. Thứ giới hạn là nhiễu gradient.
- **Lợi của batch nhỏ.** Batch nhỏ hơn cho nhiều lần cập nhật hơn trên cùng số bước. Vì mỗi lần cập nhật bị `target_kl` giới hạn, lợi là "đi được nhiều quãng hơn trên mỗi mẫu".

**Bằng chứng ngoài.**
- **Mô hình batch lớn của McCandlish và cộng sự (2018):**
  - Mục 2.2: B_simple = tr Σ / |G|².
  - Mục 2.3: (S/S_min − 1)(E/E_min − 1) = 1.
  - Khi B ≪ B_crit, tổng số mẫu cần gần như không đổi, chỉ số bước tối ưu thay đổi.
  - Bảng 1: Atari (A2C) có B_simple trung bình 1.000–20.000, tăng dần trong lúc học.
- **Andrychowicz và cộng sự**, Mục 3.5 và C2 (Hình 52, 55):
  - Số mẫu mỗi vòng ảnh hưởng đáng kể.
  - Tăng số môi trường làm giảm mạnh điểm ở vài bài, có lẽ vì đoạn ngắn hơn và bootstrap sớm hơn. Ở đó γ = 0,99.
  - Tăng mini-batch không hại.
- **Ilyas và cộng sự (2020)**, Mục 2.1: với khoảng 2 nghìn mẫu, ước lượng gradient tương quan yếu với gradient thật, và kém dần theo quá trình học (MuJoCo).

**Bằng chứng trong kho.**
- **Batch của nhóm nằm sâu trong vùng tiết kiệm mẫu.** Gradient actor có B_simple từ 17 nghìn tới hơn 100 nghìn, nên 4.096 mẫu ≪ B_simple (`config-math.md` Mục 2).
- **Đổi cách chia cùng 4.096 mẫu không hại.** 16 × 256 so với 8 × 512 cho +0,045, gộp với tương tác A×B (`optimize-1-1.md` Mục 7.1), và nhanh hơn 14–29%.
- **2.048 so với 4.096 ở 2-3 (một seed):** Y 0,705 so với 0,665, tức +8 cờ. Lượt 2.048 học sớm hơn ở mọi checkpoint 307k–717k (Mục 22.5). Luật k ∝ m^−0,95 không còn đúng khi KL đã bão hòa: hệ số co giãn đo được chỉ −0,18.
- **Độ dài đoạn so với tầm của lợi thế:**
  - γλ = 0,9 × 0,95 = 0,855, nên lợi thế cộng dồn khoảng 1/(1 − 0,855) ≈ 6,9 bước.
  - Phần lợi thế bị bootstrap cắt ở cuối đoạn có trọng số 0,855^64 ≈ 4·10⁻⁵ với đoạn 64 bước, và 0,855^128 ≈ 2·10⁻⁹ với đoạn 128 bước [suy luận, tính từ cấu hình].

**Suy luận.**
- **Vì sao Andrychowicz thấy hại mà ở đây không.** Họ dùng γ = 0,99, nên đoạn ngắn có độ chệch thật. Ở Mario với γλ ≈ 0,86, rủi ro của `num_steps` 64 chỉ là nhiễu: B nhỏ hơn thì phần tín hiệu mỗi lần cập nhật nhỏ hơn.
- **Ước lượng phần tín hiệu.** Với B_simple ≈ 23 nghìn (`optimize-1-1.md` Mục 2.2), phần tín hiệu s = 1/(1 + B_simple/B) tụt 0,15 → 0,08 → 0,04 khi đi 4.096 → 2.048 → 1.024.
- **Có thể còn lợi ở 1.024, nhưng chưa chắc.** `target_kl` vẫn cho mỗi lần cập nhật đi khoảng cùng một quãng, nên "gấp đôi số lần cập nhật" có thể còn lợi ở 1.024. Phần lợi đó cũng có thể chỉ là đi theo nhiễu: Mục 22.5 cho thấy phần lớn quãng đi thêm ở 2.048 là nhiễu.

**Chỗ còn trống.**
- 2.048 chưa được thử ở 1-1.
- 1.024 chưa thử ở màn nào.
- So sánh ở 2-3 chỉ có một seed.

### 1.4 Số epoch, số mini-batch, clip

**Kết luận.**
- `update_epochs` 10 thực chất là một trần. `target_kl` quyết định số epoch thật: 3,8–8,3 ở giữa lượt.
- Mini-batch 256 mẫu chưa từng đổi.
- Clip 0,15 vẫn hoạt động: 13–34% số mẫu bị cắt ở giữa lượt. Ở các lần cập nhật chạy đủ 10 epoch, nó cùng tốc độ học giới hạn KL. Ở các lần bị dừng sớm, `target_kl` cắt trước khi phép cắt kịp giữ KL.

**Bằng chứng ngoài.**
- **Andrychowicz và cộng sự**, Mục 3.5 (Hình 54): nhiều lượt qua dữ liệu là then chốt cho hiệu quả mẫu. Họ quét {1, 3, 10}.
- **Cobbe và cộng sự (2021), PPG:**
  - Mục 3.2: với chính sách, 1 epoch gần như luôn tối ưu. Lợi của nhiều epoch trong PPO đến từ việc critic được học thêm.
  - Phụ lục D (Hình 10): với PPO, 3 epoch là tốt nhất (Procgen).
- **Clip.**
  - Schulman và cộng sự (2017), Bảng 1: clip 0,1 / 0,2 / 0,3 cho 0,76 / 0,82 / 0,70.
  - Andrychowicz, Mục 3.1: bắt đầu từ 0,25.
  - Engstrom và cộng sự (2020), Mục 4: phép cắt không giữ được vùng tin cậy theo tỉ số xác suất (tỉ số lớn nhất vượt 1 + ε). KL được giữ nhờ cách tối ưu mục tiêu.

**Bằng chứng trong kho.**
- Bảng ở Mục 1.1: epoch thật và tỉ lệ dừng sớm.
- `config-review.md` Mục 2 đã thấy 72% số lần cập nhật bị dừng sớm ở lượt 8 màn cũ. Nay thấy điều đó đúng cả với các lượt một màn dùng `lr_control`.
- Tỉ lệ cắt ở giữa lượt là 0,13–0,34 (`out1.txt`).

**Suy luận.**
- **Hai núm thật ở đây** là `target_kl` (quãng đi mỗi lần cập nhật) và tốc độ học (lần cập nhật đó tốn bao nhiêu epoch).
- **Theo PPG, ít epoch không hại chính sách,** nhưng `target_kl` cũng dừng luôn critic: trong `ppo.py` mất mát là một tổng. Khi IMPALA chỉ chạy 3,8 epoch, critic cũng chỉ học 3,8 epoch.
- **Hướng tách critic.** Một lượt "critic học thêm epoch riêng" là ứng viên. Nó đổi cách cập nhật, nên phải hỏi thầy (Mục 4.1).

**Chỗ còn trống.** Clip, số epoch và kích thước mini-batch chưa được thử. Riêng số epoch thì bị `target_kl` chi phối, nên đổi `update_epochs` mà không đổi `target_kl` có lẽ gần như không thay đổi gì.

### 1.5 γ và hệ số thưởng

**Kết luận.**
- γ 0,9 là nền đúng khi học từ đầu ở ngân sách nhỏ.
- γ cao hơn chỉ có lợi khi chính sách đã vững, ở cuối lượt hoặc khi nối từ checkpoint.
- Khi đổi γ, nhân thưởng với (1 − γ_mới)/(1 − γ_cũ) là cách rẻ và đúng cơ chế. Chưa so nó với `normalize_reward`.

**Tầm nhìn theo thời gian.** Một bước tác tử là 4 khung hình, tức 1/15 giây [suy luận, từ `frame_skip` 4 và 60 khung/giây]:

| γ | 1/(1 − γ) bước | Giây | Hệ số thưởng của nhóm | γλ với λ 0,95 | 1/(1 − γλ) bước |
|---|---|---|---|---|---|
| 0,90 | 10 | 0,67 | ×1 | 0,855 | 6,9 |
| 0,92 | 12,5 | 0,83 | ×0,8 | 0,874 | 7,9 |
| 0,95 | 20 | 1,33 | ×0,5 | 0,903 | 10,3 |
| 0,97 | 33 | 2,22 | ×0,3 | 0,922 | 12,7 |
| 0,99 | 100 | 6,67 | ×0,1 (chỉ theo công thức; chưa lượt nào dùng) | 0,941 | 16,8 |

- Hệ số thưởng giữ V ≈ r̄/(1 − γ) cùng cỡ. Ví dụ (1 − 0,95)/(1 − 0,9) = 0,5.
- Lợi thế được chuẩn hóa theo mini-batch, nên actor không đổi theo hệ số này.
- Thứ được giữ là thang của mất mát critic. Nó quyết định phần của critic trong chuẩn gradient đã cắt 0,5 (Mục 1.2). Ở 2-1, đổi γ mà không co thưởng làm gradient critic gấp 22 lần actor (`optimize-1-1.md` Mục 2, 28.1).
- Bước λ 1,0 → 0,95 đã rút tầm cộng dồn của lợi thế từ 10 xuống 6,9 bước. γ 0,95 với λ 0,95 đưa nó về khoảng 10 bước [suy luận].

**Bằng chứng ngoài.**
- Andrychowicz và cộng sự, Mục 3.6: γ là một trong các tham số quan trọng nhất; bắt đầu ở 0,99 và chỉnh theo môi trường. Chỉ có MuJoCo.
- Engstrom và cộng sự, Mục 3: co thưởng theo độ lệch chuẩn của lợi tức có ảnh hưởng đáng kể.

**Bằng chứng trong kho.**
- **1-1, học từ đầu:** γ 0,97 với thưởng ×0,3 mất 0,51, tức 102 cờ, ở 2 so với 2 lượt (`optimize-1-1.md` Mục 7.1). Phép đo trước đó đã báo rằng phần tín hiệu của gradient tụt từ 15% xuống 4% (Mục 2.2).
- **2-1, nối từ 6,3M bước:** γ 0,97 qua tường ở 148/149 lượt tới tường và chạm cờ 149/200, so với 83/200 (`config-math.md` Mục 3). `01-so-cai-cau-hinh.md` ghi +65 cờ ở hai seed.
- **2-3, nối từ C 1,84M:**

  | γ | Y |
  |---|---|
  | 0,90 | 0,845 |
  | 0,95 | 0,875 |
  | 0,97 | 0,845 |

  Mỗi nhánh một seed. γ 0,95 nối sớm (từ 1,23M) không hơn (Mục 28.4–28.10).
- **2-3 một chặng:** γ 0,92 (taper) 185 / 191, so với P1 (γ 0,9) 195 / 182. Không khác.

**Suy luận.**
- Trong Mario, thưởng Δx dày đặc nên tầm ngắn đã đủ để học chạy. γ lớn làm nhiễu lợi thế tăng nhanh hơn tín hiệu.
- Thứ cần tầm dài là vài quyết định hiếm (bức tường 2-1, các hố 2-3). Lợi của γ cao chỉ hiện ra khi đã hết phần nhiễu ở đầu lượt.
- Điều này khớp với kinh nghiệm "tăng γ dần" mà `optimize-1-1.md` Mục 27.2 dẫn (François-Lavet 2015, OpenAI Five). Tôi không mở lại các nguồn đó.

**Chỗ còn trống.**
- Thí nghiệm `config-review.md` Mục 4 (γ 0,9 so với 0,97, bật `normalize_reward` ở cả hai nhánh) chưa từng chạy.
- Chưa có lịch γ tăng dần trong một lượt từ đầu.

### 1.6 λ của GAE

**Kết luận.** Giữ 0,95. Ở dự án này λ gần như không có hiệu.

**Bằng chứng ngoài.** Andrychowicz và cộng sự, Mục 3.4: λ = 0,9 tốt; chỉnh theo môi trường chỉ lợi vừa phải.

**Bằng chứng trong kho.**
- Hiệu chính của C (λ 0,95 so với 1,0) là +0,009, tức +2 cờ (`optimize-1-1.md` Mục 10.1).
- Nhiễu gradient giảm 10–33%, hướng gần như giữ nguyên (cos 0,98–0,99, Mục 2.2).

**Suy luận.** Với γλ ≈ 0,86–0,9, lợi thế đã ngắn. Phần bớt phương sai nhỏ so với nhiễu do chính lần thu dữ liệu.

**Chỗ còn trống.** λ 0,9 chưa thử; ưu tiên thấp.

### 1.7 `vf_coef`, thân chung, chuẩn hóa

**Kết luận.** Chưa có bằng chứng cần đổi. Ưu tiên thấp.

**Bằng chứng ngoài.**
- Andrychowicz và cộng sự:
  - Mục 3.2: tách mạng tốt hơn ở 4/5 bài (MuJoCo).
  - Mục 3.4: cắt mất mát critic thì hại.
  - Mục 3.3: chuẩn hóa lợi thế ít ảnh hưởng; chuẩn hóa giá trị ảnh hưởng lớn theo cả hai chiều.
- PPG, Phụ lục B (Hình 8): với ảnh (Procgen), chia chung thân là quan trọng; PPO với hai mạng riêng làm kém hơn.

**Bằng chứng trong kho.**
- Mất mát critic là MSE không có ½, nhân 0,5 (`ppo.py`). So với CleanRL (0,5 × ½·MSE) là gấp đôi (`config-review.md` Mục 1).
- Explained variance 0,5–0,92 ở mọi lượt (`out1.txt`).
- `clip_vloss` false khớp khuyến nghị của Andrychowicz.

**Chỗ còn trống.** `vf_coef` 0,25 hoặc 1,0, và `normalize_reward`, chưa thử.

### 1.8 Hệ số entropy

Phần này do `06-entropy-va-cham-lay-mau.md` phân tích sâu. Ở đây chỉ ghi vị trí của nó trong bảng xếp hạng:
- **Hiệu ở 1-1.** F (0,01 → 0,001 so với 0,01 cố định) là yếu tố mạnh thứ hai của đợt 2: +0,119, tức +24 cờ, 4 so với 4 lượt (`optimize-1-1.md` Mục 10.1).
- **Đổi được entropy cuối lượt.** ln H nhạy với β khoảng 55–100 trên mỗi đơn vị β (Mục 29.3, 29.7).
- **Vì vậy câu ở `config-math.md` Mục 5 cần sửa.** Câu đó nói "hệ số entropy không quyết định độ ngẫu nhiên lúc chấm". Nó đúng cho bước 0,002 → 0 mà nó tính, nhưng sai như một kết luận chung.

## 2. Cách tìm siêu tham số với ngân sách một máy

### 2.1 Checkpoint sớm có đoán được kết quả cuối không

**Kết luận.**
- **Không, với các lượt tốt.**
  - Ở 1-1, từ 17% tới 50% ngân sách, thứ hạng sớm không liên quan tới thứ hạng cuối trong nhóm cấu hình cạnh tranh.
  - Ở 67% có liên quan vừa. Ở 83% thì gần bằng mức trần do nhiễu chấm.
- **Có, với cấu hình hỏng nặng.** Chúng tách ra được từ khoảng 50% ngân sách.
- **Ở 2-3 kém hơn nữa,** vì các cấu hình gần như bằng nhau (Mục 2.2).

**Bằng chứng trong kho** (`analyze.py`, `out1.txt`).

**Bảng 1: 1-1, 16 lượt, ngân sách 614.400.** Tương quan tính giữa các lượt, không giữa các cấu hình: 4 trong 12 lượt "cạnh tranh" là cùng cấu hình `c1-e0-f1-g0` (seed 2–5). Mỗi ô là Spearman giữa seed 7 ở checkpoint và seed 11 ở checkpoint cuối. Hai lần chấm này độc lập, nên không chung chuỗi NOOP. Trong ngoặc là p của phép hoán vị.

| Checkpoint (phần ngân sách) | Cả 16 lượt | Bỏ 2 lượt γ 0,97 (14) | Chỉ 12 lượt cạnh tranh (bỏ thêm 2 đối chứng) |
|---|---|---|---|
| 102k (17%) | +0,26 | +0,15 | −0,05 |
| 205k (33%) | +0,32 | −0,03 | −0,16 |
| 307k (50%) | +0,65 (0,007) | +0,48 (0,09) | +0,17 (0,57) |
| 410k (67%) | +0,82 | +0,73 (0,006) | +0,57 (0,06) |
| 512k (83%) | +0,90 | +0,85 | +0,77 (0,007) |
| Trần: seed 7 cuối với seed 11 cuối | +0,92 | +0,87 | +0,80 |
| Tỉ lệ chạm cờ lúc học ở 33% / 67% | +0,58 / +0,88 | +0,38 / +0,82 | +0,08 / +0,71 |

- **Trong cùng một cấu hình** (`c1-e0-f1-g0`, seed 2–5), thứ hạng sớm không giữ được:

  | Seed | Seed 7 ở 307k | Seed 7 ở 410k | Y cuối |
  |---|---|---|---|
  | 2 | 27 (thấp nhất) | 64 (thấp nhất) | 192 (thứ hai) |
  | 5 | 49 | 73 | 176 (thấp nhất) |

- **Thử "giữ nửa trên" như successive halving** (14 lượt, bỏ γ 0,97):
  - Cắt ở 102k làm mất lượt tốt nhất.
  - Cắt ở 307k hoặc 410k chỉ giữ được 2 trong 4 lượt đứng đầu cuối cùng.
  - Một ngưỡng tuyệt đối ở 307k (seed 7 < 15/100) dừng 3 trong 4 lượt có Y ≤ 122, và không dừng lượt nào có Y ≥ 151. Ngưỡng này được chọn và thử trên cùng 16 lượt, nên đây là kết quả trong mẫu, chưa kiểm trên lượt mới.
  - Đây là luật "lọc thảm họa", không phải luật xếp hạng. `07` dùng một tiêu chí khác và kết luận phải chờ tới 410k.

**Bảng 2: 2-3, 22 lượt 2,46M bước** (12 cấu hình, gồm hai chặng và một chặng). Spearman giữa tỉ lệ chạm cờ lúc học (100 lượt gần nhất, chỉ lượt từ đầu màn) và Y cuối; trong ngoặc là khoảng bootstrap 95%.

| Mốc | 0,41M (17%) | 0,82M (33%) | 1,23M (50%) | 1,64M (67%) | 1,84M (75%) |
|---|---|---|---|---|---|
| Spearman | +0,00 (−0,44; +0,49) | +0,22 | +0,28 | +0,62 (+0,25; +0,85) | +0,67 (+0,36; +0,84) |

- **Chấm thật ở 1,95M (79%) cũng đoán kém.** Seed 7 ở 1,95M so với seed 11 cuối: +0,34 (n = 13, p = 0,26). Bản nộp hai chặng được 34/100 ở 1,95M rồi lên 191/200.
- **Bản hai chặng:** Y sau chặng 1 so với Y cuối có Spearman +0,55 (p = 0,16, n = 8) và Pearson +0,86.
- **Trần do nhiễu chấm ở 2-3 thấp.** Seed 7 cuối so với seed 11 cuối chỉ +0,54 (n = 22). Độ chênh thật giữa các lượt (162–195) không lớn hơn nhiều so với nhiễu của 100 lượt chấm.

**Lượt cắt ngắn không phải lượt ngân sách ngắn.**
- Trần tốc độ học và lịch entropy đều tính theo `total_steps`. Vì vậy checkpoint ở 50% của một lượt dài vẫn còn tốc độ học cao và entropy cao.
- Cùng cấu hình C, cùng seed 1 [kho]:

  | Lượt | Seed 7 ở 1,23M |
  |---|---|
  | Lượt có ngân sách 1,23M (`batch2048-restart-seed1`) | 79 |
  | Lượt có ngân sách 1,84M, ở cùng bước | 57 |

- Đoạn cuối lượt, khi cả tốc độ học lẫn hệ số entropy về đáy (Mục 1.1), đóng góp 10–27 điểm. Vì vậy lượt cắt ngắn bị đánh giá thấp một cách có hệ thống, và mức thấp đó khác nhau theo cấu hình.

**Bằng chứng ngoài.**
- **Hyperband**, Li và cộng sự (2018, JMLR 18):
  - Hình 2: giả định là các đường mất mát trung gian hội tụ trong một "bao" quanh mất mát cuối.
  - Mục 4.4.3: khi siêu tham số phụ thuộc vào ngân sách, điểm ở ngân sách nhỏ không đoán được điểm ở ngân sách lớn.
  - Mục 6: lịch giảm tốc độ học đổi tốc độ hội tụ, và cấu hình hội tụ chậm hẳn có thể là cấu hình tốt nhất cuối cùng.
- **ASHA**, Li và cộng sự (2020, MLSys): chỉ thử với học có giám sát.
- **Eimer, Lindauer và Raileanu (2023, ICML)**, Mục 4 (Hình 3–4):
  - Trên các bài nhỏ, cấu hình giữ thứ hạng tương đối theo thời gian, nên phương pháp dùng lượt dở dang "không gặp vấn đề lớn".
  - Nhưng độ lệch giữa các seed, gồm lượt sụp và lượt ngoại lai muộn, là vấn đề, nhất là với các cấu hình hạng giữa.
- **Khảo sát AutoRL**, Parker-Holder và cộng sự (2022, JAIR), Mục 4.1: dẫn Zhang và cộng sự (2021), tìm thấy tương quan thấp giữa các mức ngân sách trong RL có mô hình.

**Suy luận.**
- Kết quả ở đây nằm ở phía bi quan của tài liệu, vì ba lý do:
  - lịch phụ thuộc `total_steps`;
  - cấu hình tốt chênh nhau nhỏ hơn nhiễu seed;
  - đổi chặng và đoạn cuối lượt làm đường cong không đơn điệu (bản nộp 2-3 hai chặng: Y 182 sau chặng 1, seed 7 chỉ 34/100 ở 1,95M, rồi Y 191 cuối lượt).
- Hyperband với vòng đầu ở 1/9 hay 1/3 ngân sách sẽ loại theo nhiễu. Nếu đặt vòng đầu ở 1/2 thì chỉ tiết kiệm được phần nửa sau của các lượt bị loại, tức khoảng 25% tổng chi phí khi loại một nửa.

**Chỗ còn trống.**
- 4-1 chỉ có 2 lượt có nhiều checkpoint, nên chưa đo được.
- Chưa có cặp "cùng cấu hình, ngân sách ngắn và dài" đủ seed ở 1-1 để đo trực tiếp ngân sách ngắn có giữ thứ hạng không.

### 2.2 Nhiễu seed và số seed cần

**Kết luận.** Mọi quyết định cần ít nhất 3 seed mỗi nhánh. Với 3–6 seed, nhóm chỉ thấy được hiệu từ khoảng 15–20 cờ/200 trở lên.

**Bằng chứng trong kho** (`analyze.py`, mục 3). Có 14 nhóm cùng cấu hình:
- 1-1: đối chứng, W, `c1-e0-f1-g0`;
- 2-3, cuối lượt: Nature hai chặng, `ro`, IMPALA, Nature một chặng, P1, g92 Target-H, g92 taper, IMPALA g92;
- 2-3, sau chặng 1: ba nhóm.

Kết quả:

| Đại lượng | Giá trị |
|---|---|
| Độ lệch chuẩn gộp của Y | 9,6 cờ/200 (20 bậc tự do; khoảng 95%: 7,4–13,9) |
| Phần nhị thức của lần chấm 200 lượt | 4,4 |
| Phần do seed huấn luyện | 8,6 |
| Riêng 2-3 cuối lượt | 9,3, trong đó 8,5 do seed |
| Lệch lớn nhất giữa hai seed | 28 cờ (Nature hai chặng: 190 và 162) |

**Số seed mỗi nhánh** để thấy hiệu Δ (α = 0,05 hai phía, độ mạnh 0,8, σ = 9,6):

| Δ (cờ/200) | 8 | 12 | 16 | 20 |
|---|---|---|---|---|
| Seed mỗi nhánh | 23 | 10 | 6 | 4 |

- Con số "30–35 lượt cho hiệu 0,04" ở `optimize-1-1.md` Mục 32.3 dùng σ 0,055–0,06 của riêng nhóm Nature hai chặng. Với σ gộp 0,048, con số là khoảng 23.
- `07` ước σ_train 0,027–0,042, cùng cỡ với số ở đây.

**Phân tích phương sai ở 2-3** (22 lượt, 12 cấu hình): F = 0,69, p = 0,72. Phương sai trung bình giữa các cấu hình (60) nhỏ hơn phương sai trong cùng cấu hình (87).

**Lời nguyền người thắng.** Nếu N cấu hình thật ra như nhau và mỗi cấu hình một seed, cấu hình được chọn sẽ cao hơn thật trung bình là σ·E[max của N]:

| N | 2 | 4 | 8 | 10 | 16 |
|---|---|---|---|---|---|
| Phần cao hơn thật (cờ/200) | +5 | +10 | +14 | +15 | +17 |

- Số đo thật khớp với cỡ này. Đợt 2 ở 1-1 chọn lượt tốt nhất trong 8 với Y 0,960; xác nhận bằng 3 seed mới được trung bình 0,935.
- `07` Mục 5 cũng đo được mức tụt 0,025–0,065.

**Bằng chứng ngoài.**
- Henderson và cộng sự (2018, AAAI), Hình 5: hai nhóm 5 seed của cùng một cấu hình TRPO khác nhau có ý nghĩa thống kê (p = 0,0016).
- Colas, Sigaud và Oudeyer (2018), Mục 6: chạy ≥ 20 lượt thử để ước độ lệch chuẩn, rồi dùng N lớn hơn mức phân tích độ mạnh cho ra.
- Eimer và cộng sự (2023), Bảng 2 và Mục 6:
  - Cấu hình tốt nhất của DEHB trên Acrobot kém hơn 4 lần khi chạy với seed mới.
  - Tách seed dùng để chỉnh với seed dùng để thử.
- Agarwal và cộng sự (2021, NeurIPS): khoảng tin cậy bootstrap phân tầng, IQM và biểu đồ hồ sơ điểm. `07` cho thấy chúng suy biến khi chỉ có 1–4 seed.

### 2.3 So sánh các phương pháp tìm

Ngân sách tham chiếu [suy luận, từ tốc độ trong brief và `05` Mục 6]:
- Máy thu tối đa khoảng 1.000–1.100 bước/giây khi chạy hai lượt.
- Một lượt 1-1 614.400 bước khi chạy song song mất khoảng 20 phút học, cộng 5–10 phút chấm 200 lượt, tức khoảng 4 lượt mỗi giờ.
- Một lượt 2-3 2,46M bước mất khoảng 1,2 giờ (Nature, chạy một mình) tới 1,9 giờ (IMPALA, chạy theo cặp).
- Một lượt 8 màn 10M bước mất khoảng 6,25 giờ.

| Phương pháp | Ý chính | Điều kiện để hiệu quả | Hợp với dự án này không | Luật đề |
|---|---|---|---|---|
| Lưới | Mọi tổ hợp của vài mức | Ít chiều | Kém: Bergstra và Bengio (2012, JMLR), Mục 1, Hình 1, cho thấy với 9 lượt, lưới chỉ thử 3 giá trị của tham số quan trọng | Được |
| Nhân tố từng phần, đổi một thứ mỗi lần | Thiết kế 2^(k−p); mỗi lượt đổi một thứ | Hiệu chính lớn hơn nhiễu; cần quy hiệu cho từng khóa | **Tốt nhất ở đây.** Cho được bảng thí nghiệm Mục 4 của báo cáo (đề, Mục 6). Nhóm đã dùng ở 1-1 và thấy được A, B, F | Được |
| Random search | Bốc ngẫu nhiên trong không gian | Ít chiều thật sự quan trọng | Được, nhưng với 10–20 lượt một seed thì lời nguyền người thắng là +15–17 cờ. Eimer (Mục 5): RS ổn ở ngân sách nhỏ | Được |
| BO / TPE (Optuna) | Mô hình hóa mặt điểm | Điểm ít nhiễu hơn hiệu cần tìm | Kém: nhiễu 9,6 cờ, hiệu thường 5–10 cờ, nên mô hình học nhiễu. Akiba và cộng sự (2019), Mục 3.2, Hình 11: phần cắt tỉa (một biến thể ASHA) mới là chỗ tăng tốc chính | Được |
| Nhiều mức ngân sách (SH, Hyperband, ASHA) | Dừng sớm cấu hình kém | Thứ hạng sớm giữ được | Chỉ dùng như bộ lọc thảm họa ở 50% ngân sách (Mục 2.1) | Được |
| PBT | Quần thể học song song, chép trọng số của cá thể tốt, nhiễu siêu tham số | Quần thể 20–40, tài nguyên song song | Không: Jaderberg và cộng sự (2017), Mục 4.4, Hình 5: ≤ 10 cá thể thì kém và dao động. Wan và cộng sự (2022): RS ngang hoặc hơn PBT với quần thể nhỏ. Máy chỉ chạy được khoảng 2 lượt | **Mơ hồ:** kết quả là một lịch, không phải một cấu hình (Jaderberg, Kết luận). Quy định 3.5.4 đòi tái tạo từ cấu hình. Cần hỏi thầy |
| Mô hình hóa trước, dự đoán ghi trước | Chọn mức bằng mô hình (KL ≈ S·lr², M, luật vùng), rồi kiểm | Mô hình đúng | Rất hợp. Nhóm đã làm; mô hình sai vài lần (B, Mục 9.4) nhưng bị phát hiện nhờ ghi trước | Được |

## 3. Quy trình tinh chỉnh cho dự án

### 3.1 Siêu tham số nào quan trọng nhất ở đây (xếp theo bằng chứng)

| Hạng | Siêu tham số | Hiệu đo được (cờ/200) | Số lượt | So với nhiễu |
|---|---|---|---|---|
| 1 | γ khi học từ đầu (0,97 so với 0,9) | −102 | 2 so với 2 (1-1) | Rất rõ |
| 1 | Độ lớn tốc độ học (trần 4e-4 so với 1,5e-4), gộp với 16 × 256 | +37 và +55 | 2 cặp (1-1) | Rõ |
| 2 | Lịch entropy (0,01 → 0,001 so với 0,01 cố định) | +24 | 4 so với 4, một seed (1-1) | Khoảng 3,5 sai số chuẩn |
| 2 | γ 0,97 nối từ checkpoint (2-1) | +65 | 2 seed | Rõ |
| 3 | Trần 6e-4 so với 4e-4; trần cuối 1e-4 | +8; −8 | 4 so với 4 | Khoảng 1,2 sai số chuẩn |
| 3 | Batch 2.048 so với 4.096 (2-3) | +8 | 1 so với 1 | Trong nhiễu |
| 3 | `failure_restart` (2-3) | +15 | 1 so với 1 | Trong nhiễu |
| 3 | `right_only`; IMPALA (2-3) | +8; +9 | 3 so với 3; 2 so với 3 | Trong nhiễu |
| 3 | γ 0,95 ở cuối lượt; β −0,004 ở cuối lượt (2-3) | +6; +8 | 1 so với 1 | Trong nhiễu |
| 4 | λ 0,95 so với 1,0 | +2 | 4 so với 4 | Không có hiệu |
| ? | `target_kl`, clip, epoch, mini-batch, `vf_coef`, `max_grad_norm`, Adam, `normalize_reward` | – | 0 | Chưa thử |

Hạng 1–2 đều ở 1-1 (hoặc 2-1) và ở xa trần. Ở 2-3 gần trần, không yếu tố nào vượt nhiễu.

[ngoài] Eimer và cộng sự (2023, Mục 4, fANOVA): mỗi môi trường thường có 1–2 tham số chi phối, nhưng tham số đó khác nhau giữa các môi trường. Vì vậy thứ hạng trên là của Mario với chuỗi wrapper này, không phải quy luật chung.

### 3.2 Cố định gì, dải hợp lý, thứ tự chỉnh

**Cố định:**
- Adam eps 1e-5 và β mặc định.
- `max_grad_norm` 0,5, khởi tạo, `norm_adv`, `clip_vloss` false.
- λ 0,95, mini-batch 256 mẫu, 16 môi trường.
- Chuỗi tiền xử lý ảnh (xem `02`).

**Chỉnh theo thứ tự**, mỗi bước dùng cấu hình thắng của bước trước:
1. **Khối độ dài bước.**
   - `target_kl` ∈ {0,02; 0,03; 0,045; tắt}.
   - Cách đặt tốc độ học: lịch tuyến tính ở trần, hoặc `lr_control` đã sửa (Mục 4.1).
   - `lr_max` ∈ {3e-4; 6e-4} khi batch 4.096, ×√2 khi batch giảm một nửa.
   - Lý do đứng đầu: đây là khối đã cho hiệu lớn nhất (A), và núm thật của nó chưa từng được đổi.
2. **Batch.** `num_steps` ∈ {256; 128; 64}, giữ mini-batch 256 mẫu.
3. **Lịch entropy cuối lượt**: mức cuối và pha β âm. Dải: β cuối từ 0 tới −0,005; entropy đích 0,15–0,2 (xem `06`).
4. **γ cuối lượt** ∈ {0,9; 0,92; 0,95}, kèm hệ số thưởng, hoặc so với `normalize_reward`.
5. **Ưu tiên thấp:** clip {0,15; 0,2}, `vf_coef` {0,25; 0,5}.

### 3.3 Ngân sách mỗi lượt, dừng sớm, tín hiệu cần xem

**Màn và ngân sách để sàng lọc.**
- **Nên dùng 4-1 ở 614.400 bước.** Công thức `c1-e0-f1-g0` ở đó đạt Y 0,83 (166/200, một seed; `runs/4-1/tuning/best-seed1/eval`, `optimize-1-1.md` Mục 13). Còn khoảng 34 cờ tới trần, nên hiệu cả hai chiều đều hiện ra được.
- **2-3 ở 1.228.800 bước** cũng còn xa trần (Y 0,665–0,705, `optimize-1-1.md` Mục 22.5), nhưng tốn gấp đôi.
- **1-1 ở 614.400 bước đã sát trần** (176–197/200 với công thức hiện tại). Ở đó chỉ phép thử một phía là có nghĩa: phát hiện thay đổi có hại. Một nhánh hơn đối chứng 16 cờ là không thể. Muốn dùng 1-1 thì phải hạ ngân sách, ví dụ 307–410k có lịch của chính ngân sách đó, và chạy lại đối chứng ở ngân sách đó vì chưa có số.
- **Không sàng lọc ở 2-3 2,46M:** các cấu hình nằm trên một mặt phẳng (Mục 2.2).

**Số seed.** Mỗi nhánh 3 seed ở vòng sàng lọc. Nhánh qua vòng đó thì thêm 3 seed.

**Luật dừng sớm** (chỉ để lọc thảm họa):
- Ở 50% ngân sách: dừng nếu chấm 100 lượt seed 7 dưới khoảng 1/4 mức của đối chứng cùng thời điểm. Ở 1-1, 614k, ngưỡng đó là 15/100 ở 307k. Ngưỡng này là kết quả trong mẫu (Mục 2.1); cần kiểm lại khi có lượt mới.
- Không dừng vì thứ hạng.

**Tín hiệu trong `progress.csv`.** Ngưỡng lấy từ các lượt đã chạy (`out1.txt`, `out2.txt`):

| Cột | Bình thường | Báo động |
|---|---|---|
| `approx_kl` | 0,018–0,023 ở giữa lượt; về 0,001–0,006 ở 5–10% cuối | < 0,0133 kéo dài ở 20–80% lượt: tốc độ học quá thấp (đối chứng 1-1: 0,005). KL không giảm ở 15–20% cuối: không có pha KL thấp cuối lượt |
| `minibatch_updates` | Dừng sớm 50–95% ở giữa lượt, 3–8 epoch | Luôn 2 epoch: tốc độ học quá cao so với `target_kl`. Luôn 10 epoch với KL thấp: tốc độ học quá thấp |
| `lr` | Theo trần (1-1, 4-1) | Đứng yên dưới trần hàng triệu bước: luật KL đang mù (Mục 1.1) |
| `clipfrac` | 0,10–0,34 | > 0,35 kéo dài |
| `entropy` | Theo lịch; cuối lượt 1-1 0,44–0,5; 2-3 0,16–0,25 | Sụp dưới khoảng 0,3 trước 50% lượt ở 2-3 (bài học D7, `optimize-1-1.md` Mục 25) |
| `explained_var` | 0,5–0,92 | < 0,5 sau 20% lượt, hoặc tụt mạnh sau khi đổi γ |
| `grad_norm` | Nature 0,7–1,5; IMPALA 1,9–3,3 | Tăng vọt kèm `value_loss` tăng: critic lấn actor |
| `flag_rate_<màn>` (lúc học) | – | Đoán được kết quả cuối chỉ từ khoảng 2/3 ngân sách (Spearman 0,62–0,88). Đường 100 lượt có thể tụt 0,15–0,25 chỉ vì nhiễu đếm (`optimize-1-1.md` Mục 33.2) |

### 3.4 Luật quyết định và cách báo cáo trung thực

**Ghi trước khi chạy:** câu hỏi, chỉ số chính Y, các nhánh, số seed, luật giữ hoặc bỏ, và dự đoán. Nhóm đã làm vậy; cần giữ.

**Luật giữ một thay đổi:**
- Trung bình các seed hơn đối chứng ít nhất 2 sai số chuẩn.
- Sai số chuẩn tính bằng σ gộp 9,6 cờ, hoặc σ của chính thí nghiệm nếu có ≥ 4 seed mỗi nhánh: SE = σ·√(2/n).
- Nếu không đạt: ghi "không phân biệt được", rồi chọn nhánh đơn giản hơn hoặc rẻ hơn.

**Khi chọn checkpoint nộp:**
- Chọn bằng Y, rồi xác nhận bằng 180 lượt không trùng của lần chấm 10 seed (xem `07`).
- Ghi rõ đã chọn trong bao nhiêu ứng viên.

**Trong báo cáo:**
- Vẽ điểm của từng seed, không chỉ trung bình.
- Ghi tổng số lượt đã chạy cho cả quá trình chỉnh.
- Ghi phần "cao hơn thật" kỳ vọng của bảng lời nguyền người thắng.

## 4. Có gì tốt hơn không

### 4.1 Chỗ có lẽ chưa tối ưu, hoặc chưa thử mà có cơ sở

1. **`lr_control` cùng `target_kl` 0,03.** Bộ điều khiển phản ứng rất yếu ở giữa lượt, và vị trí của tốc độ học so với trần thành ngẫu nhiên theo seed. Ba cách sửa, đều chỉ đổi cấu hình hoặc `train_joint.py`, không đụng `evaluate.py`:
   - (a) Bỏ `lr_control`, dùng lịch tuyến tính ở trần đã chọn. Ở 1-1 và 4-1 cách này gần như trùng hành vi hiện tại, vì tốc độ học vốn nằm ở trần 96–100%.
   - (b) Tắt `target_kl` để luật KL thật sự điều khiển, như `rsl_rl`.
   - (c) Giữ `target_kl`, nhưng cho luật KL đọc một đại lượng không bị cắt, ví dụ KL sau epoch đầu.
   - (a) và (b) chỉ đổi cấu hình. (c) đổi `train_joint.py`, nên phải để sau một khóa cấu hình mới, mặc định tắt, để các checkpoint đã nộp vẫn tái tạo được từ cấu hình của chúng (Quy định 3.5.4).
2. **`target_kl` chưa từng được thử.** Ở 54–100% số lần cập nhật giữa lượt, nó quyết định quãng đi của lần cập nhật đó, tức đúng khối đã cho hiệu lớn nhất.
3. **Pha KL thấp ở cuối lượt nhiều màn.** Lượt 8 màn IMPALA giữ KL 0,018 tới 95% lượt. Ở lượt 8 màn cũ, 25% cuối lượt (KL đi về 0,0016) là đoạn tăng mạnh nhất, nhưng lịch entropy cũng kết thúc trong đoạn đó. Ở 1-1, giữ trần cuối 1e-4 (E) làm giảm 8 cờ, trong nhiễu. Đây là giả thuyết đáng kiểm, chưa phải kết luận.
4. **Batch 1.024 hoặc 2.048 ở 1-1.** Chưa thử. Có cơ sở là bằng chứng một seed ở 2-3 (Mục 1.3).
5. **Critic học thêm.** Trong `ppo.py`, `target_kl` dừng luôn cả critic. Ví dụ có thêm 2–4 epoch chỉ cho critic sau mỗi lần cập nhật, kiểu PPG.
   - Đây là đổi thuật toán, không nằm trong danh sách Mục 3.4 của đề: **cần hỏi thầy**.
   - Bài kiểm tra công khai của `ppo_update` phải vẫn qua, nên phải viết thành hàm riêng trong `train_joint.py`.
6. **`normalize_reward` thay cho hệ số thưởng bằng tay khi đổi γ.** Chưa so. Lợi dự kiến nhỏ; chủ yếu để làm thí nghiệm γ đúng như `config-review.md` đề xuất.

### 4.2 Chỗ đã gần tốt nhất mà bằng chứng phân biệt được

- **Độ lớn tốc độ học.** A ở 1-1. Lịch giảm về 0 có lẽ cũng đúng (E, cùng các đoạn cuối lượt), nhưng bằng chứng nằm trong nhiễu hoặc bị lịch entropy gây nhiễu.
- **Entropy về 0,001 và một pha β âm nhẹ ở cuối lượt.** F ở 1-1; ở 2-3 thì xem `06`.
- **γ 0,9 làm nền khi học từ đầu.** Đối với γ 0,97, điều này rõ.
- **λ 0,95, khởi tạo, Adam, chuẩn hóa lợi thế.** Khớp tài liệu, và λ không có hiệu đo được.
- **Mọi cấu hình đã thử ở 2-3 2,46M.** Chúng nằm trên một mặt phẳng (F = 0,69). Không còn gì để phân biệt với số seed nhóm chạy nổi. Chỗ còn lợi ở 2-3 là kỹ năng ở hố (xem `optimize-1-1.md` Mục 30 và `04`), không phải siêu tham số.

### 4.3 Đối chiếu `docs/config-review.md` (26/11, thiết lập cũ 8 × 512 trên CPU)

| Khuyến nghị | Đã áp dụng? | Số đo sau này nói gì |
|---|---|---|
| Giữ lr 2e-4 giảm tuyến tính | Không; đổi sang `lr_control` với trần 4e-4–8e-4 | `config-math.md` Mục 1 dự đoán đúng là đầu lượt thiếu bước. A cho +37 / +55 cờ. "Giữ" là sai |
| γ là ứng viên số 1; thí nghiệm 0,9 so với 0,97 với `normalize_reward` ở hai nhánh | Không đúng như đề xuất: chạy γ 0,97 với thưởng ×0,3 | Đúng ở 2-1 (nối từ checkpoint). Sai khi học từ đầu ở 1-1 (−102 cờ). Ở 2-3, γ cao ở cuối lượt thì trong nhiễu |
| Giữ λ 1,0 nếu giữ γ | Không; đổi sang 0,95 | Hiệu +2 cờ. Giữ hay đổi đều được |
| Giữ 8 × 512 (16 × 256 không ít nhiễu hơn) | Không; đổi sang 16 × 256 rồi 16 × 128 | Đổi vì tốc độ (nhanh hơn 14–29%), không hại. 2.048 có dấu hiệu tốt hơn (1 seed) |
| `update_epochs` 4–6 khi học nhiều màn | Không đổi khóa | Thực tế đã xảy ra: `target_kl` cắt còn 5,3 epoch (8 màn IMPALA) và 4,0–7,3 epoch (8 màn cũ, 60% đầu) |
| `target_kl` là thứ quyết định độ dài bước khi học nhiều màn | Giữ 0,03 | Đúng (95% số lần cập nhật giữa lượt ở lượt 8 màn IMPALA), và đúng ở 54–100% số lần cập nhật khi học một màn với `lr_control` (Mục 1.1) |
| Chia bước theo \|GAE\| (PLR) hoặc theo độ dốc; hạ `cap` xuống 0,2 | Không; thêm `target` (0,9 rồi 0,95) | Chưa kiểm (xem `01`) |
| Đặt `ent_coef_final` 0 sẽ không đổi gì | – | F (+24 cờ) và độ nhạy β đo được lật câu chung "hệ số entropy không quyết định độ ngẫu nhiên" |
| Cài torch có CUDA | Có | Đúng: nhanh 1,76 lần ngay lúc đó. Máy mới còn hơn |
| Không dùng IMPALA khi còn chạy CPU | Đúng; IMPALA chỉ chạy trên GPU | Trên GPU, IMPALA gần như không tốn thêm thời gian (`05`). Lợi về điểm chưa vượt nhiễu |
| Giữ clip 0,15, `vf_coef` 0,5, `max_grad_norm` 0,5, eps 1e-5 | Có | Chưa từng thử, nên không có số để nói đúng hay sai |
| Không chỉnh logits sau khi học | Có | Vẫn đúng theo Quy định 3.5 (xem `06`) |

### 4.4 Đối chiếu phân tích 8 màn gần đây

Các nhận định dưới đây lấy từ phân tích mà nhóm dùng để lập cấu hình `group-8-levels-impala-opt.yaml`.

- **"Tốc độ học về 0 ở 7,5–10M lãng phí khoảng 1,5–2M bước cuối": không được số đo ủng hộ.**
  - Ở `eight-from-old-4m`, đó là đoạn tăng mạnh nhất: 3-1, 5-1, 5-2 đi từ 0,65–0,68 lên 0,86–0,92 lúc học (Mục 1.1).
  - Không có lượt đối chứng, và lịch entropy cũng kết thúc trong đoạn đó, nên đây không phải bằng chứng là đoạn đó tối ưu. Chỉ là không có dấu hiệu lãng phí.
  - Số KL của nhận định gần đúng: tôi đo được 0,0136 ở 8,5M và 0,0044 ở 9,5M.
- **"`lr_control` giữ KL đúng 0,02 suốt 90% lượt": đúng về KL, sai về cơ chế.**
  - KL được `target_kl` giữ (95% số lần cập nhật dừng sớm).
  - Tốc độ học nằm ở 0,22–0,41 lần trần và gần như không đổi trong khoảng 6M bước giữa lượt.
- **"λ 1,0 cộng dồn nhiễu lớn": hướng đúng, hiệu nhỏ.** Ở 1-1, đổi λ không làm Y thay đổi.
- **"Batch 4.096 làm số lần cập nhật ít đi một nửa": đúng về số học.** Bằng chứng là có lợi chỉ có một seed (2-3).
- **Kết quả lượt mới:**
  - Tổng Y 1.472 so với 1.498. Lượt mới hơn ở 3-1 và 5-1, kém ở 1-4 và 5-2.
  - Tám thứ đổi cùng lúc trên một seed, nên không quy được cho thứ nào.
  - KL cao kéo dài tới 95% lượt là một ứng viên giải thích nên kiểm trước. Đó là giả thuyết.

## Đề xuất, xếp theo lợi ích trên chi phí

Chi phí là ước tính cho máy hiện tại, khoảng 4 lượt 1-1 614k mỗi giờ khi chạy 2 lượt song song (Mục 2.3). Mọi lượt cần Dũng duyệt trước khi chạy.

| # | Đề xuất | Hiệu kỳ vọng | Chi phí | Luật đề | Cách kiểm | Độ tin |
|---|---|---|---|---|---|---|
| 1 | Dùng quy trình ở Mục 3 cho mọi thí nghiệm còn lại: ≥ 3 seed mỗi nhánh, luật 2 sai số chuẩn, lọc thảm họa ở 50%, ghi trước | Bớt kết luận sai; báo cáo có bảng thí nghiệm đúng Mục 6.4 của đề | 0 bước | Được | – | Cao |
| 2 | Quét `target_kl` ở 4-1 614k (đối chứng Y 0,83): {0,02; 0,03; 0,045; tắt}, giữ công thức `c1-e0-f1-g0` | ±10–20 cờ là có thể. Chưa có số để đoán chiều | 4 nhánh × 3 seed × 614k = 7,4M bước, khoảng 3 giờ | Được (3.4: siêu tham số) | Y; đường học seed 7 ở các checkpoint; xem `minibatch_updates` và KL để kiểm cơ chế; giữ nếu hơn ≥ 2 sai số chuẩn (khoảng 16 cờ với 3 seed) | Vừa |
| 3 | Thay `lr_control` bằng lịch tuyến tính ở cùng trần | 1-1 và 4-1: gần 0 (đã nằm ở trần), nên không cần thử ở đó. 2-3: chưa biết. Lợi chắc chắn: bớt một nguồn ngẫu nhiên theo seed | 2-3 ở 1,23M (đối chứng Y 0,665–0,705): 2 × 3 × 1,23M = 7,4M, khoảng 3–4 giờ | Được | Y và độ lệch giữa các seed; luật 2 sai số chuẩn | Vừa |
| 4 | Giữ pha KL về gần 0 ở 15–25% cuối lượt nhiều màn. Thử trước ở 4-1 614k: trần cuối 1e-4 so với 0, giữ lịch entropy | Chưa rõ; ở 1-1, E chỉ −8 cờ (trong nhiễu) | 4-1: 2 × 3 × 614k = 3,7M, khoảng 1,5 giờ. Lượt 8 màn: khoảng 6,25 giờ mỗi seed, chỉ làm sau khi 4-1 rõ | Được | Hai nhánh chỉ khác lịch tốc độ học cuối lượt; Y | Thấp–vừa |
| 5 | Batch 1.024 / 2.048 / 4.096 ở 4-1 614k, `lr_max` ×√2 khi batch giảm một nửa | Học sớm hơn; Y có thể ±10 | 3 × 3 × 614k = 5,5M, khoảng 2,5 giờ | Được | Y, đường học seed 7, `explained_var` | Thấp–vừa |
| 6 | Thí nghiệm γ đúng như `config-review.md`: γ 0,95 có `normalize_reward` so với γ 0,95 thưởng ×0,5, ở 2-3 chặng cuối | Nhỏ; chủ yếu để biết hai cách giữ thang có tương đương không | 2 × 3 × 0,61M nối tiếp, khoảng 2–3 giờ | Được | Y, `value_loss`, `grad_norm` | Thấp |
| 7 | Critic học thêm epoch riêng (kiểu PPG), sau một khóa cấu hình mặc định tắt | Chưa biết | Mã cộng 2 × 3 lượt 4-1 614k, khoảng 1,5 giờ | **Mơ hồ**: đổi cách cập nhật, không có trong 3.4. Hỏi thầy "đổi bước cập nhật PPO có được không" | `explained_var`, Y | Thấp |
| 8 | Random search hoặc TPE (Optuna) trên 4–5 khóa | Thấp với ngân sách này: lời nguyền người thắng +15 cờ | ≥ 30–40 lượt 4-1 614k, khoảng 8–10 giờ, cộng xác nhận | Được. Hỏi thầy bước của lượt chỉnh có tính vào trần 10M không | Phải xác nhận bằng seed mới | Thấp |
| – | PBT | Không làm | Cần 20–40 cá thể | **Mơ hồ** (3.5.4, trần 10M) | – | – |
| – | Chia logit cho nhiệt độ sau khi học | Không làm | – | **Không được** (3.5) | – | – |

## Điều chưa biết

- **KL thật của một lần cập nhật.** Chưa đo KL giữa chính sách trước và sau một lần cập nhật. Khoảng 0,03–0,05 ở Mục 1.1 là suy luận.
- **Chiều hiệu của `target_kl`.** Không có dữ liệu cho biết đổi `target_kl` sẽ làm tốt lên hay xấu đi.
- **Tốc độ học đóng băng và điểm.** Mức tốc độ học khác nhau giữa các seed (×2,4) có góp vào độ lệch seed không? Với n = 2–3 mỗi nhóm, không thấy tương quan, nhưng cũng không loại được.
- **Ngân sách ngắn có giữ thứ hạng không.** Chưa có đủ cặp "cùng cấu hình, ngân sách ngắn và dài" ở 1-1. Đây là điều kiện để dùng Hyperband với "ngân sách ngắn có lịch riêng".
- **Phần kém của lượt 8 màn IMPALA ở 1-4 và 5-2** do đâu: KL cao tới 95% lượt, IMPALA, `failure_restart`, hay `target` 0,95? Một seed, tám thay đổi.
- **Trần 10M của Mục 3.3** áp cho mạng nộp hay cho cả các lượt chỉnh siêu tham số? Đề không nói. Cần hỏi thầy.
- **Nguồn ngoài chưa mở được:**
  - bản camera-ready của Andrychowicz trên OpenReview (tác tử phụ gặp kiểm tra bot, nên dùng arXiv v1);
  - trang ACM của Optuna;
  - François-Lavet 2015 và OpenAI Five, chỉ dẫn lại qua `optimize-1-1.md`.

## Nguồn

**Ngoài.** Tác tử phụ tải bản PDF hoặc mã nguồn và đọc đúng các mục ghi ở thân bài.
- Andrychowicz, Raichuk, Stańczyk và cộng sự (2021). *What Matters for On-Policy Deep Actor-Critic Methods? A Large-Scale Study*. ICLR 2021; arXiv v1 có tên *What Matters in On-Policy RL*. https://arxiv.org/abs/2006.05990. Đã đọc Mục 2, 3.1–3.8, Hình 15, 24, 33–35, 43, 52–57, 65, 68.
- Engstrom, Ilyas, Santurkar, Tsipras, Janoos, Rudolph, Madry (2020). *Implementation Matters in Deep Policy Gradients*. ICLR 2020. https://arxiv.org/abs/2005.12729. Đã đọc Mục 3–5, Hình 1–2, Bảng 1–3.
- Huang, Dossa, Raffin, Kanervisto, Wang (2022). *The 37 Implementation Details of PPO*. ICLR Blog Track. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/. Đã đọc các mục cốt lõi 2, 3, 4, 7, 9, 11; mục phụ 3; mục Recommendations số 3.
- CleanRL, `cleanrl/ppo_atari.py` (commit 004f8a0). https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py. Đã đọc dòng 49–77, 185, 260–323.
- Stable-Baselines3, `stable_baselines3/ppo/ppo.py` (commit 06f6135). https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ppo/ppo.py. Đã đọc dòng 84–100, 198–290.
- rsl_rl, `rsl_rl/algorithms/ppo.py` (commit 026172b). https://github.com/leggedrobotics/rsl_rl. Đã đọc dòng 50–60, 430–434, 504–539.
- Rudin, Hoeller, Reist, Hutter (2022). *Learning to Walk in Minutes Using Massively Parallel Deep RL*. CoRL 2021, PMLR 164:91–100. https://proceedings.mlr.press/v164/rudin22a.html. Đã đọc Phụ lục A.4, Bảng 3.
- rl_games, `common/schedulers.py` (commit 81924de). https://github.com/Denys88/rl_games
- Schulman, Wolski, Dhariwal, Radford, Klimov (2017). *Proximal Policy Optimization Algorithms*. https://arxiv.org/abs/1707.06347. Đã đọc Mục 4, Bảng 1, 3, 5.
- Henderson, Islam, Bachman, Pineau, Precup, Meger (2018). *Deep Reinforcement Learning that Matters*. AAAI 2018. https://arxiv.org/abs/1709.06560. Đã đọc mục "Random Seeds and Trials", Hình 5.
- Ilyas, Engstrom, Santurkar, Tsipras, Janoos, Rudolph, Madry (2020). *A Closer Look at Deep Policy Gradients*. ICLR 2020. https://arxiv.org/abs/1811.02553. Đã đọc Mục 2.1–2.3.
- McCandlish, Kaplan, Amodei và OpenAI Dota Team (2018). *An Empirical Model of Large-Batch Training*. https://arxiv.org/abs/1812.06162. Đã đọc Mục 2.2–2.3, 3, Bảng 1.
- Eimer, Lindauer, Raileanu (2023). *Hyperparameters in Reinforcement Learning and How To Tune Them*. ICML 2023. https://arxiv.org/abs/2306.01324. Đã đọc Mục 4–6, Bảng 2, Hình 1, 3–4.
- Parker-Holder và cộng sự (2022). *Automated Reinforcement Learning (AutoRL): A Survey and Open Problems*. JAIR 74. https://arxiv.org/abs/2201.03916. Đã đọc Mục 2.1, 2.3, 4.1–4.3.
- Bergstra, Bengio (2012). *Random Search for Hyper-Parameter Optimization*. JMLR 13. https://jmlr.org/papers/v13/bergstra12a.html. Đã đọc Mục 1, 3, Hình 1.
- Li, Jamieson, DeSalvo, Rostamizadeh, Talwalkar (2018). *Hyperband*. JMLR 18. https://arxiv.org/abs/1603.06560. Đã đọc Mục 3.1–3.2, 4.4.2–4.4.3, 6, Hình 2.
- Li, Jamieson, Rostamizadeh và cộng sự (2020). *A System for Massively Parallel Hyperparameter Tuning* (ASHA). MLSys 2020. https://arxiv.org/abs/1810.05934. Đã đọc Mục 3.
- Jaderberg, Dalibard, Osindero và cộng sự (2017). *Population Based Training of Neural Networks*. https://arxiv.org/abs/1711.09846. Đã đọc Mục 3, 4.1, 4.4, Hình 3, 5, 6, Kết luận.
- Wan, Lu, Parker-Holder, Ball, Nguyen, Ru, Osborne (2022). *Bayesian Generational Population-Based Training*. AutoML Conf 2022. https://arxiv.org/abs/2207.09405
- Akiba, Sano, Yanase, Ohta, Koyama (2019). *Optuna*. KDD 2019. https://arxiv.org/abs/1907.10902. Đã đọc Mục 3.1–3.2, 5.2, Hình 11.
- Colas, Sigaud, Oudeyer (2018). *How Many Random Seeds?* https://arxiv.org/abs/1806.08295. Đã đọc Mục 4–6.
- Agarwal, Schwarzer, Castro, Courville, Bellemare (2021). *Deep RL at the Edge of the Statistical Precipice*. NeurIPS 2021. https://arxiv.org/abs/2108.13264. Đã đọc Bảng 1, Mục 4.
- Cobbe, Hilton, Klimov, Schulman (2021). *Phasic Policy Gradient*. ICML 2021, PMLR 139. https://arxiv.org/abs/2009.04416. Đã đọc Mục 1, 3.2–3.4, Phụ lục B, D.

**Trong kho.**
- Tài liệu: `de-bai.md`; `docs/config-review.md`; `docs/config-math.md`; `docs/optimize-1-1.md` (Mục 1–16, 22–33).
- Mã: `mario_ppo/ppo.py`, `model.py`, `train_joint.py`.
- Cấu hình: `configs/group-*.yaml`.
- Lượt chạy: `runs/1-1/{tuning,tuning-2,confirm,baseline-s1}`, `runs/2-3/tuning/*`, `runs/4-1/tuning/*`, `runs/more-levels/eight-from-old-4m`, `runs/8-levels/impala-opt-10m-seed1`.
- Báo cáo khác trong thư mục này: `01-so-cai-cau-hinh.md`, `05-kien-truc-va-bien-the-ppo.md`, `06-entropy-va-cham-lay-mau.md`, `07-thong-ke-va-thiet-ke-thi-nghiem.md`.
