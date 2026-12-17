# Tổng hợp: phân tích sâu các lựa chọn của dự án PPO-Mario (16/12/2026)

Tệp này gom 7 báo cáo nghiên cứu (01–07) và các thí nghiệm chạy thật (08) thành câu trả lời cho các câu hỏi: vì sao chọn như vậy, chọn siêu tham số theo quy tắc nào, có cách nào tốt hơn không. Chi tiết, nguồn và script nằm trong từng báo cáo:

| Tệp | Chủ đề |
|---|---|
| `01-so-cai-cau-hinh.md` | Sổ cái 66 khóa cấu hình trên 102 lượt chạy: giá trị nào đã thử, bằng chứng nào |
| `02-tien-xu-ly-quan-sat.md` | 84×84, ảnh xám, frame skip, xếp khung, max 2 khung, HUD |
| `03-chon-sieu-tham-so.md` | Quy tắc cho từng siêu tham số và cách tìm với ngân sách một máy |
| `04-phan-thuong-hanh-dong-meo.md` | Phần thưởng, cắt lượt, `failure_restart`, NOOP, tập hành động |
| `05-kien-truc-va-bien-the-ppo.md` | Nature-CNN và IMPALA-CNN, sức chứa, tốc độ, biến thể PPO |
| `06-entropy-va-cham-lay-mau.md` | Entropy và việc chấm bằng lấy mẫu |
| `07-thong-ke-va-thiet-ke-thi-nghiem.md` | Nhiễu, độ mạnh, luật dừng, cách báo cáo |
| `08-thi-nghiem-moi.md` | Thí nghiệm chạy thật ngày 16/12: tốc độ, quét NOOP, so sánh có đối chứng ở 1-1 và 4-1 |

Quy ước: **Y** = số cờ trên 200 lượt chấm (seed 7 × 100 + seed 11 × 100). **Đề** = 20 lượt seed 2026, đúng lệnh của đề. Mọi phép chấm dùng `evaluate.py` nguyên bản, lấy mẫu hành động.

## 1. Kết luận trong một trang

**Bản nộp.** Giữ nguyên ba bản nộp (1-1, 2-3, 4-1) và mạng 8 màn Nature (8/8). Lượt 8 màn IMPALA 10M mới xong được Y 1.472/1.600, so với 1.498 của mạng 8/8. Theo lệnh của đề nó chỉ qua 7/8 màn, vì 5-2 được 15/20. Lượt này đổi ít nhất sáu khóa cùng lúc và chỉ có một seed, nên không nói được gì về IMPALA (Mục 8).

**Năm hiệu ứng đã vượt nhiễu** (báo cáo 01, 03 và thí nghiệm 08):
- tăng độ lớn tốc độ học: trần 4e-4 so với 1,5e-4, đổi cùng lúc với 16 × 256, nên không tách được hai khóa: +37 và +55 cờ/200 ở hai seed (1-1);
- hạ entropy về 0,001 cuối lượt: +24 cờ/200 (1-1);
- γ 0,97 cùng thưởng ×0,3, học 1-1 từ đầu: −102 cờ/200;
- γ 0,97 khi học tiếp ở 2-1: +64 và +66;
- **mới (08):** 4 epoch thay vì 10, cùng trần tốc độ học: −27 cờ/200 (1-1, 3 seed mỗi nhánh, 4,6 SE). Có lẽ vì bước quá ngắn (KL chỉ 0,005), chứ không phải cần đúng 10 epoch; điều này chưa được thử trực tiếp.

Mọi khác biệt khác, đặc biệt toàn bộ đợt tinh chỉnh 2-3, đều nằm trong nhiễu. 12 cấu hình 2-3 (22 lượt) có ANOVA F = 0,69, p = 0,72.

**Nhiễu lớn nhất là seed huấn luyện, không phải lần chấm** (báo cáo 07, 03):
- Độ lệch giữa các seed gộp được khoảng 9–10 cờ/200. Khoảng 80% phương sai giữa hai lượt cùng cấu hình đến từ huấn luyện.
- Hai lượt đơn lẻ phải lệch hơn khoảng 20–26/200 mới đáng tin. Hai lượt so với hai lượt cần hơn 14–18; ba so với ba cần hơn 11–15.
- Mức "khoảng 12/200" dùng trước đây là quá hẹp.
- Ở 4-1 với 614k bước, nhiễu còn lớn hơn nhiều. σ gộp đo trên 24 lượt là 21,0 (19 bậc tự do), khoảng 2,2 lần con số 9,6, và 3/24 lượt rơi xuống dưới 150. So 6 seed với 6 seed cần hiệu hơn khoảng ±25 mới thấy (08).

**Phát hiện mới đáng đưa vào báo cáo:**
1. ROM của môi trường chạy với hằng số kiểu PAL: Mario chạy 3 px/khung và đồng hồ giảm mỗi 20 khung (báo cáo 02, tôi đã đo lại trực tiếp ở 08).
2. **Ở cấu hình nộp, `lr_control` hầu như không hạ tốc độ học.** Ngưỡng hạ của nó (0,02 × 1,5) đúng bằng `target_kl`, nên tốc độ học nằm ở trần tuyến tính 99–100% số lần (báo cáo 03; 08 đo lại trên 42 lượt mới và chỉ ra lý do).
   - Mức KL khoảng 0,02 do trần tốc độ học × 10 epoch × phép cắt đặt ra.
   - `target_kl` 0,03 chỉ chặn đuôi: dừng sớm 2/3 số lần cập nhật, nhưng mỗi lần chỉ bớt khoảng 1 epoch. Tắt nó thì KL trung vị gần như không đổi. Ở 4-1, tắt nó cho hiệu −15 trên Y (6 với 6 seed, 1,2 SE, chỉ là dấu hiệu; khoảng 95% −40 tới +11).
3. Lỗi 1-4 của mạng IMPALA khóa theo NOOP: cả 48/200 lượt hỏng rơi vào đúng 7 giá trị NOOP, và ở mỗi giá trị đó hỏng 100% (báo cáo 04). Phép quét 310 lượt mới ở 08 cho đúng 7 giá trị đó, và ở đó argmax cũng hỏng.
4. Entropy trung bình là tín hiệu điều khiển sai: chỉ khoảng 0,2% phần xác suất lệch khỏi hành động mạnh nhất là chết người (báo cáo 06).
5. Không thể xếp hạng các lượt tốt trước khoảng 2/3 ngân sách (báo cáo 03, 07). Luật lọc lượt hỏng "seed 7 ở 410k < 50/100" bắt được cả 3 lượt 4-1 dưới 150, nhưng ở 4-1 nó dừng 1/3 số lượt. Trên 12 lượt mới nó dừng nhầm một lượt tốt (188) và không bắt được lượt hỏng nào. Ngưỡng phải chỉnh theo màn (08).
6. Xếp 1 khung không thua 4 khung ở cả 1-1 (+10, dấu hiệu) và 4-1 (+1, không phân biệt được, dải ±25). 2 khung ở 1-1 cũng không thua. Y cuối với ảnh 64 và 96 không khác rõ so với ảnh 84 (ảnh 96 được +6, chỉ là dấu hiệu yếu). Vậy 84×84 × 4 khung là lựa chọn an toàn, không phải tối ưu đã được chứng minh (08).

## 2. Vì sao 84×84, ảnh xám, frame skip 4, xếp 4 khung

**Nguồn gốc.** 84×84 là quy ước lịch sử của DQN (Mnih 2013/2015). Bản 2013 cắt ảnh vuông chỉ vì thư viện tích chập GPU thời đó đòi vậy. Không có nghiên cứu có kiểm soát nào cho thấy 84 tốt hơn 64 hay 96. Các công trình sau dùng 64×64 (Procgen, DreamerV2), 96×96 (EfficientZero), 96×72 (IMPALA trên DMLab) (báo cáo 02, Mục 1).

**84×84 làm mất gì ở Mario.**
- Vật nhỏ nhất có ảnh hưởng tới lối chơi là cầu lửa, mắt xích thanh lửa và búa, đều 8×8 px. Ở 84×84 chúng thành khoảng 2,6×2,8 điểm ảnh, và luôn còn ít nhất một điểm ảnh giữ trọn độ tương phản.
- Chỉ chi tiết dưới 4 px bị mất, tức hình dáng chứ không phải chuyện có vật hay không (báo cáo 02, Mục 2).

**Chỗ mất thật là ảnh xám, và chỉ ở màn ngày.**
- Nâu (đất, gạch, Goomba), ô liu (Mario) và xám ra cùng mức 124, chỉ cách màu trời ngày (140) khoảng 16 mức. Ở 1-1, 4-1, 5-1, 5-2, 71–79% điểm ảnh khác trời về màu lại nằm trong ±20 mức xám của trời. Ở 3-1, 3-2, 6-1 (nền đen) con số là 0%.
- Dù vậy, chưa có bằng chứng ảnh xám làm Mario chết:
  - phép xóa hố cho thấy mạng thấy hố ở màn ngày gần như ngang màn đêm;
  - ở 5-1, luôn chọn hành động mạnh nhất thì chạm cờ 31/31 (báo cáo 02, Mục 3).

**Frame skip 4.**
- Cho 15 quyết định mỗi giây. Đổi skip làm đổi nghĩa của giao thức chấm, vì NOOP 0–30, trần 3.000 bước và ngân sách 10M đều tính theo bước tác tử, và buộc phải chỉnh lại γ theo γ^(k'/4).
- Max 2 khung cuối chủ yếu tạo vệt chuyển động. Nhấp nháy sprite của SMB có chu kỳ 3 khung, nên max 2 khung chỉ chữa được một phần (báo cáo 02, Mục 5).

**Xếp 4 khung** chứa khoảng 0,23 s lịch sử: đủ để thấy vận tốc và pha nhảy, không đủ cho các "đồng hồ ẩn" (cây ăn thịt, Búa Bro). LSTM không dùng được, vì `act(obs)` của `evaluate.py` không giữ trạng thái (báo cáo 02, Mục 6; báo cáo 05, Mục 3).

**Chi phí tính toán không còn là lý do giữ 84.**
- Đo trực tiếp ở 08: đổi ảnh từ 42 tới 128 không đổi tốc độ trình giả lập (±4%).
- Cả vòng học ở ảnh 64 hay 96 chỉ nhanh hơn 1% hay chậm hơn 3%.
- Lý do đúng để giữ 84 là: đủ thông tin, so sánh được với tài liệu, khớp mô tả của đề ("4 ảnh xám 84×84").

**Thí nghiệm có kiểm soát (08, Thí nghiệm 3):** ở 1-1, so với gốc, mỗi nhánh 3 seed, dải 95% của hiệu là ±11,5 cờ/200.

| Nhánh | Y TB (gốc 185) | Kết luận |
|---|---|---|
| 1 khung | 195 (+10) | dấu hiệu tốt hơn |
| 2 khung | 182 (−3) | không phân biệt được |
| ảnh 64 | 181 (−4) | không phân biệt được ở Y; học tới 0,8 chậm hơn 56k bước (mỏng) |
| ảnh 96 | 191 (+6) | dấu hiệu yếu |

**Ở 4-1 (08, Thí nghiệm 5):** 6 seed mỗi nhánh, dải 95% ±25,4. 1 khung được 173,7, so với 172,7 của 4 khung: +1, không phân biệt được. Dự đoán "nếu 4-1 cần biết vận tốc thì 1 khung thua rõ" không xảy ra.

- **1 khung không có nghĩa là bỏ hết thông tin vận tốc.** Khung đơn vẫn là max của 2 khung thô, nên còn vệt chuyển động; dáng của Mario cũng cho biết pha chạy, nhảy, rơi. Câu đúng bây giờ là "ở 1-1 và 4-1, với 614k bước, chưa thấy lợi của xếp 4 khung". Chưa kiểm ở màn có đồng hồ ẩn (Búa Bro, Bowser) hay ở ngân sách dài.
- Ở cả hai màn, 1 khung có KL thấp hơn (0,013–0,016 so với 0,018–0,020 ở 4-1) nên gần như không bị `target_kl` dừng sớm.
- **Cỡ ảnh:** trong khoảng 64–96, Y cuối không đổi. Lý do giữ 84 vẫn như trên: không nhanh hơn, không chắc hơn khi đổi, và cỡ ảnh đi theo checkpoint nên phải hỏi giảng viên.

## 3. Chọn siêu tham số thế nào: quy tắc và phương pháp

### 3.1. Quy tắc cho từng siêu tham số (báo cáo 03 Mục 1, báo cáo 01, báo cáo 04 Mục 1)

| Siêu tham số | Quy tắc | Ở dự án này |
|---|---|---|
| γ | Tầm nhìn hiệu dụng khoảng 1/(1−γ) bước. Chọn sao cho tầm nhìn phủ được hậu quả của một quyết định. | γ 0,9 cho khoảng 10 bước (40 khung, khoảng 0,7 s): đủ cho nhảy và né, nhờ thưởng Δx dày. Cái giá: mục tiêu "ghét chờ hơn ghét rủi ro". Chờ 5 bước tốn ngang rủi ro chết 29%, nên mạng hỏng ở chỗ cần canh nhịp (Bowser 1-4, Búa Bro 5-2) (báo cáo 04). γ 0,97 học từ đầu ở 1-1 thì hỏng (−102); dùng khi học tiếp thì có lợi (2-1, +64/+66). |
| λ (GAE) | Cân bằng thiên lệch và phương sai; 0,9–0,95 là mặc định an toàn. | 0,95 với 1,0: trong nhiễu. |
| Tốc độ học | Đặt trần cao nhất mà KL còn ổn, giảm dần về cuối. | Độ lớn là khóa mạnh nhất (+37/+55). Ở 1-1 và 4-1, `lr_control` thực chất là "trần cao, giảm tuyến tính": ngưỡng hạ của nó (0,02 × 1,5 = 0,03) trùng `target_kl`, nên hầu như không chạy (08). Ở 2-3 nó đứng yên dưới trần, ở mức do vài cú KL ngẫu nhiên đặt ra, tức thêm một nguồn nhiễu theo seed. |
| Epoch, clip, `target_kl` | Ba khóa cùng giới hạn độ dài bước. Nên chọn một khóa chính và giữ hai khóa kia lỏng. Khi trình giả lập là nút cổ chai, dùng lại mẫu nhiều lần gần như miễn phí. | `target_kl` 0,03 dừng sớm 45–79% số lần cập nhật giữa lượt ở các lượt 614k (89% ở lượt 4-1 nộp 819k), nhưng mỗi lần chỉ bớt khoảng 1 epoch. Nó chặn đuôi KL, còn mức KL do trần tốc độ học × số epoch đặt ra. Kết quả 08: ở cùng trần, 4 epoch kém 10 epoch 27 cờ (KL chỉ 0,005, tức bước ngắn hơn nhiều), trong khi chỉ nhanh hơn 6%. Ở 4-1, `target_kl` 0,02, 0,03, 0,045 không phân biệt được. Tắt hẳn: 6 với 6 seed được −15 (dấu hiệu, 1,2 SE; khoảng 95% −40 tới +11). Chưa chắc là hại, nhưng cũng chưa loại được hại dưới khoảng 25 cờ (08, Thí nghiệm 5). |
| Entropy | Đủ cao để khám phá đầu lượt, hạ về rất thấp cuối lượt, vì chấm bằng lấy mẫu. | Lịch 0,01 → 0,001: +24 (đã chứng minh). β âm cuối lượt ở 2-3 chỉ là dấu hiệu. Target-H không thắng taper (báo cáo 06). |
| Batch, số môi trường | Nhiều môi trường hơn thì thu nhanh hơn và dữ liệu ít tương quan hơn. Mini-batch khoảng 256. | 16 × 256 nhanh hơn 8 × 512 khoảng 24% (08) và không hại. 32 × 128 nhanh thêm 14% (08), nhưng chưa thử về điểm. |

### 3.2. Phương pháp tìm khi chỉ có một máy, khoảng 2 lượt song song (báo cáo 03 Mục 2–3, báo cáo 07 Mục 3–6)

1. **Đổi một khóa mỗi lần, hoặc dùng thiết kế nhân tố từng phần**, như nhóm đã làm ở 1-1 (2^(4−1)). Ghi dự đoán và luật quyết định **trước** khi chạy.
2. **Ít nhất 3 seed mỗi nhánh.** Chỉ giữ một thay đổi khi nó thắng hơn khoảng 2 sai số chuẩn tính bằng σ gộp (khoảng 9,6/200 ở 1-1 và 2-3; ở 4-1 614k là 21,0, xem mục 3).
3. **Sàng ở màn rẻ mà đối chứng còn xa trần, nhưng kiểm phân bố trước.**
   - 1-1 ở 614k đã sát trần (176–197/200), nên chỉ phát hiện được thay đổi có hại. Dù vậy, đợt 08 vẫn bắt được một hiệu ứng ở đây (4 epoch, −27).
   - Báo cáo 03 đề nghị 4-1 ở 614k. Đợt 08 cho thấy màn này không hợp với 3 seed: phần lớn lượt được 155–194, nhưng 3/24 lượt rơi xuống 104–144. σ gộp đo trên 24 lượt là 21,0, nên dải 95% của hiệu 3 với 3 là khoảng ±36, của 6 với 6 là ±25.
   - Muốn dải 95% hẹp tới ±15 ở 4-1 thì cần khoảng 17 seed mỗi nhánh. Nên sàng ở màn khác, hoặc thêm ngân sách để đuôi hỏng biến mất.
4. **Không xếp hạng sớm.** Ở 1-1, tương quan hạng giữa điểm ở ≤ 50% ngân sách và điểm cuối là −0,16 tới +0,17. Ở 67% là +0,57, ở 83% là +0,77. Vì vậy Hyperband/ASHA chỉ dùng để loại lượt hỏng nặng, từ khoảng 50% ngân sách.
   - Thêm một lý do: lượt bị cắt giữa chừng không giống lượt có ngân sách ngắn, vì lịch tốc độ học và lịch entropy đều theo `total_steps`.
   - Đã kiểm trên 42 lượt mới (08) với luật "seed 7 ở 410k (2/3 ngân sách) < 50/100":
     - ở 1-1, luật dừng 2/18 lượt, không dừng nhầm, bỏ sót 1 lượt tệ (ep4-s1, 141);
     - ở 4-1, luật dừng 8/24 lượt và bắt cả 3 lượt dưới 150, nhưng dừng nhầm 1 lượt 188. Trên 12 lượt mới của Thí nghiệm 5, nó không bắt được lượt hỏng nào (vì không có) mà vẫn dừng 4 lượt;
     - mốc 307k (1/2 ngân sách) dừng nhầm 3 lượt trên 30 lượt đầu, và thêm 2 trên 12 lượt mới.
   - Vì vậy ngưỡng phải chỉnh theo màn: ngưỡng 50 mà báo cáo 07 đề cho 1-1 quá gắt cho 4-1.
5. **Không dùng PBT** (cần 20–40 cá thể, và mơ hồ với quy định 3.5.4). Random search hay TPE chỉ đáng khi có ít nhất 30–40 lượt, và phải xác nhận lại bằng seed mới.
6. **Báo cáo đúng:** ghi số ứng viên đã thử. Chọn tốt nhất trong 4 cấu hình thật ra như nhau đã làm số cao hơn thật khoảng +10 cờ/200. Vẽ điểm từng seed, kèm khoảng Wilson hoặc Jeffreys.

## 4. Kiến trúc: Nature-CNN và IMPALA-CNN (báo cáo 05)

- **Cặp so sánh sạch duy nhất** là 2-3 hai chặng, chỉ khác `model.arch`:
  - IMPALA tới tỉ lệ chạm cờ 0,7 lúc học ở 1,08–1,13M bước, Nature cần 1,25–1,61M. Đây là 2 lượt so với 3, p ≈ 0,1.
  - Y cuối: 187 so với 178, nằm trong nhiễu.
  - Kết luận: có dấu hiệu yếu rằng IMPALA hiệu quả mẫu hơn, chưa có bằng chứng nó nâng trần.
- **"Nature quá hẹp cho 8 màn" không có số liệu đỡ.** Explained variance của mạng 8/8 tăng tới khoảng 0,86. Mạng IMPALA cũng quên: 1-4 tụt từ 0,87 xuống 0,40 giữa lượt. Chỗ nghẽn là nhiễu chéo giữa các màn, không phải sức chứa.
- **Tốc độ.** Trình giả lập trên CPU là nút cổ chai. Một lượt chạy một mình thì IMPALA chậm hơn Nature khoảng 1,65 lần (đo ở 08). Khi hai lượt chạy song song và chia CPU, khoảng cách còn khoảng 1,35 lần (báo cáo 05).
- **Biến thể PPO hợp luật:** LayerNorm (rẻ). Không dùng được: LSTM (cần sửa `evaluate.py`); BatchNorm và dropout là bẫy, vì thu dữ liệu ở `eval()` mà cập nhật ở `train()`.

## 5. Phần thưởng, cắt lượt, `failure_restart`, NOOP, tập hành động (báo cáo 04)

- **Thưởng Δx không phải định hình theo thế năng, và không nên đổi sang dạng đó.** Với γ 0,9 và màn dài khoảng 270 bước, dạng thế năng chỉ còn γ^270 ≈ 4·10⁻¹³ lần thưởng cờ. Thưởng dày cùng γ thấp chính là lý do các màn học được trong 1–2M bước.
- **Critic chỉ cần biết tốc độ và cái chết trong khoảng 10–20 bước tới.** Một cái chết mất khoảng 5,6 đơn vị giá trị, trong đó khoảng 70% là phần x tương lai bị mất.
- **Cắt lượt 200 bước gần như không bao giờ chạy** (≤ 0,7% số lượt). Bootstrap ở lượt bị cắt là đúng (Pardo và cộng sự 2018). Giữ nguyên.
- **`failure_restart` có ba cách hỏng đo được:**
  - ở Bowser, điểm lưu đã chắc chết: khoảng 1.400–1.700 lần bắt đầu lại, chạm cờ 0–2%;
  - kho chỉ 2 điểm và bị các vùng hay chết lấp đầy;
  - `allocation` cho màn khó ít hơn mục tiêu 7–13%.
- **Tập hành động.** `right_only` hơn `simple` ở 2-3 chỉ là dấu hiệu (t ≈ 0,9). Mạng 8 màn phải giữ `simple`, vì "chỉ A" chiếm 14–18% số bước ở 5-1, 5-2.
- **ICM/RND:** không đáng làm. Thưởng x đã dày, và chỗ cụt 5-2 đã được vượt mà không cần thưởng thêm.

## 6. Entropy và việc chấm bằng lấy mẫu (báo cáo 06)

- `evaluate.py` lấy mẫu, nên mạng chỉ chạm cờ chắc khi chính sách gần tất định **ở đúng các trạng thái then chốt**. Entropy trung bình chủ yếu đo phần vô hại: ở mạng nộp 2-3, chỉ khoảng 0,2% phần xác suất lệch là chết người.
- Cùng mức entropy, phần hỏng do lấy mẫu khác hẳn nhau: lượt B có khoảng 8 điểm phần trăm, lượt S-B gần 0. Theo vị trí x, entropy ở vùng chết không cao hơn chỗ khác.
- **Quy tắc rút ra (dấu hiệu, chưa chứng minh):** chỉ một pha β âm, muộn (khoảng 25% cuối), bắt đầu từ nền chưa làm sắc. Không làm sắc lại một mạng đã sắc. Không kéo dài pha đó.
- **Quy định:** lịch β lúc học được phép. Không được: thêm nhiệt độ T vào `forward` sau khi học, hay dùng argmax trong `act`.

## 7. Thống kê: khi nào được nói "tốt hơn" (báo cáo 07)

- **Công thức:** Var(hiệu trung bình) = 2·(σ_train² + p(1−p)/n)/m, với m seed mỗi nhánh và n lượt chấm mỗi seed.
- **Ở 2-3** (p ≈ 0,9): thấy hiệu 8 điểm phần trăm cần 4–7 seed mỗi nhánh (8–15 giờ). Hiệu 4 điểm cần 14–24 seed. Hiệu 2 điểm thì không làm được.
- **Thêm lượt chấm mau bão hòa:** đi từ 200 lên vô hạn lượt mỗi seed chỉ bớt khoảng 1/3 số seed cần. Tăng seed mới là cách hiệu quả.
- **Lệnh chấm cho cùng từng lượt trên hai máy,** nên lần chấm của thầy gần như chắc ra đúng số nhóm đã thấy. Hiệu ứng "chọn cái tốt nhất" chỉ chạm vào điều báo cáo nói về cấu hình, và vào quy định 3.5.4: chạy lại cấu hình lượt B ra 16/20, so với 18/20 của mạng nộp.
- Với 1–4 seed, IQM và bootstrap suy biến. Nên vẽ điểm từng seed, kèm khoảng t với σ gộp. Với tỉ lệ của một mạng thì dùng Wilson hoặc Jeffreys.
- **σ gộp không dùng chung giữa các màn được.**
  - Con số 9,6 lấy từ 1-1 và 2-3. Ở 4-1 614k, σ gộp đo trên 24 lượt là 21,0, tức phương sai gấp khoảng 4,8 lần (08).
  - σ cũng không đều giữa các nhánh của cùng một màn. Ở 4-1: đối chứng 23,6, kloff 30,3, 1 khung 12,0, `target_kl` 0,02 là 8,5, 0,045 là 8,1. Nhánh có lượt rơi vào đuôi hỏng kéo σ gộp lên.
  - Ở 08, kết luận "tắt `target_kl` hại" vượt ngưỡng khi dùng σ 9,6 (Thí nghiệm 4). Đợt theo sau thêm 3 seed mỗi bên: 6 với 6 chỉ còn là dấu hiệu (−15, khoảng 95% −40 tới +11), và trên các seed mới hiệu bằng 0 với dải ±36 (Thí nghiệm 5). Nhãn "khác thật" đó đến từ σ sai và đã bị rút lại; còn hiệu thật là bao nhiêu thì vẫn chưa rõ.
  - Khi chạy đợt theo sau, nên chốt luật riêng trước và xem riêng phần seed mới, vì các seed cũ chính là lý do để chạy tiếp, nên gộp chúng vào sẽ nghiêng về kết quả cũ.
  - Một kiểm tra rẻ cho chuyện này: chạy một nhánh "giả", gần như cùng phép xử lý với nhánh kia, để thấy cỡ may rủi seed. Ở 08, nhánh `target_kl` 0,045, chỉ dừng sớm 1–2 lần mỗi lượt, đã đóng vai đó.

## 8. Mạng 8 màn IMPALA 10M: chẩn đoán

| Màn | Y IMPALA | Y mạng 8/8 | Đề IMPALA |
|---|---|---|---|
| 1-1 | 200 | 197 | 19/20 |
| 1-4 | 152 | 193 | 17/20 |
| 3-1 | 187 | 174 | 19/20 |
| 3-2 | 197 | 191 | 20/20 |
| 4-1 | 200 | 196 | 20/20 |
| 5-1 | 191 | 182 | 19/20 |
| 5-2 | 146 | 167 | **15/20** |
| 6-1 | 199 | 198 | 18/20 |
| **Tổng** | **1.472** | **1.498** | 7/8 màn qua |

- **1-4 tụt thật** (−41, vượt dải ±20–26 của hai lượt đơn).
  - Lúc học, 1-4 tụt đột ngột ở 5,44–5,51M bước: lượt từ đầu màn chạm cờ 56/60 ở 5,2–5,3M, nhưng chỉ 23/70 ở 5,4–5,5M (báo cáo 01).
  - Khi chấm, mọi lượt hỏng dừng ở x 2.228–2.232, sau đúng 187 bước, và đều rơi vào 7 giá trị NOOP (báo cáo 04, đã đếm lại).
- **5-2 tụt 21 điểm, nằm ngay mép dải nhiễu.** 15/20 ở lệnh của đề đúng bằng mức p ≈ 0,73 dự đoán (kỳ vọng 14,6), nên không phải điểm yếu riêng ở NOOP 11 như từng nghĩ (báo cáo 07 tự đính chính).
- **Không quy được cho khóa nào:** lượt này khác mạng 8/8 ở nhiều khóa cùng lúc, chỉ với một seed. Báo cáo 04 đếm ít nhất 9 khóa, trong đó có kiến trúc, `failure_restart`, `allocation`, λ, lịch entropy và Target-H. Mạng 8/8 còn học tiếp từ checkpoint 4M, chứ không học từ đầu.
- **Quét đủ 31 NOOP × 10 lượt trên lượt mới (08, Thí nghiệm 2):**
  - Ở 1-4, mạng IMPALA hỏng 10/10 ở đúng 7 giá trị NOOP như trong Y, và argmax cũng chết ở đó. Mạng 8/8 không có pha nào như vậy (303/310).
  - Ở 5-2, mạng IMPALA có 5 pha gần như luôn hỏng; mạng 8/8 không có.
  - Ở 3-1, cả hai mạng chỉ hỏng do lấy mẫu (argmax 31/31).
  - Như vậy chỗ thua của mạng IMPALA ở 1-4 và 5-2 là **hỏng tất định theo pha xuất phát**, không phải do chính sách chưa đủ sắc.

## 9. Thí nghiệm mới (chi tiết ở `08-thi-nghiem-moi.md`)

- **Tốc độ:** xem bảng và hình ở 08.
  - Trình giả lập bão hòa ở khoảng 800 bước/giây với 12–16 môi trường, và 977 với 32.
  - Cỡ ảnh không đổi tốc độ.
  - Ở Nature, cập nhật PPO chỉ chiếm khoảng 10% thời gian.
  - IMPALA chậm khoảng 1,65 lần khi chạy một mình.
- **ROM PAL:** đã đo lại, khớp với báo cáo 02 (3 px/khung, đồng hồ 20 khung).
- **Quét NOOP:**
  - Tỉ lệ đo bằng 31 × 10 lượt mới lệch Y không quá 1,2 điểm phần trăm ở cả 6 cặp (mạng, màn). Vậy Y đo đúng.
  - Phép quét kèm lượt argmax tách được hai kiểu hỏng, mỗi kiểu một cách chữa:
    - **hỏng tất định theo pha** (1-4 IMPALA): cần cho mạng gặp nhiều hơn các pha xấu lúc học; làm sắc chính sách thì vô ích;
    - **hỏng do lấy mẫu** (3-1): cần làm sắc ở trạng thái then chốt.
  - Đây là công cụ chẩn đoán rẻ (khoảng 30 phút CPU cho 6 cặp) nên đưa vào quy trình trước khi chọn mẹo cho một màn yếu.
- **So sánh có đối chứng** (30 lượt, 3 seed mỗi nhánh, luật quyết định chốt trước; hình `hinh/08-so-sanh-1-1.png` và `hinh/08-quet-kl-4-1.png`; kết quả 4-1 đã được đợt theo sau ở dưới cập nhật):
  - Ở 1-1, đối chứng tái lập được: 185 so với 188 của các lượt cũ.
  - **4 epoch kém 10 epoch 27 cờ** (khác thật). Có lẽ vì bước quá ngắn ở cùng trần tốc độ học; điều này chưa được thử trực tiếp.
  - **1 khung +10** (dấu hiệu). 2 khung, ảnh 64, ảnh 96 không khác gốc về Y cuối. Ảnh 64 học chậm hơn (mỏng).
  - **Ở 4-1, `target_kl` 0,02, 0,03, 0,045 không phân biệt được.** Tắt hẳn được −29: "khác thật" theo luật, nhưng σ của 4-1 lớn gấp khoảng 3 lần σ đã giả định, và nhánh 0,045 (gần như cùng phép xử lý) không thua. Nên coi là chưa rõ. Đợt theo sau đã hạ nhãn này xuống "dấu hiệu".
  - **Cơ chế:** ở cấu hình nộp, `lr_control` hầu như không hạ tốc độ học. Mức KL do trần tốc độ học × 10 epoch đặt ra, còn `target_kl` chỉ chặn đuôi.
  - **Luật dừng sớm** ở 2/3 ngân sách dùng được để lọc thảm họa; ở 1/2 ngân sách thì không. Đợt theo sau hạ mức này xuống: ở 4-1 luật quá gắt.
- **Đợt theo sau ở 4-1** (Thí nghiệm 5: 12 lượt mới, 6 seed mỗi nhánh, luật chốt trước, σ đo trong đợt 21,0, dải ±25,4; hình `hinh/08-thi-nghiem-5-4-1.png`):
  - **Tắt `target_kl`:** −14,7, tức 1,2 SE, "dấu hiệu" (dự đoán ghi trước là "không phân biệt được", trượt nhãn). Trên 3 seed mới hiệu bằng 0 (dải ±36). Nhãn "khác thật" của Thí nghiệm 4 bị rút lại, nhưng chưa loại được hại dưới khoảng 25 cờ.
  - **1 khung:** +1,0, không phân biệt được. Cơ chế giống ở 1-1: KL thấp hơn, gần như không bị dừng sớm.
  - **Luật dừng ở 410k:** trên 12 lượt mới, dừng 4 lượt, trong đó 1 lượt tốt (188), và không có lượt hỏng nào để bắt.
- **Phân tích thêm không tốn máy** (sau Thí nghiệm 5, khám phá, chưa chốt trước; chi tiết ở cuối 08):
  - ở 4-1 với 614k bước, thời điểm cất cánh t0.5 giải thích khoảng 60% phương sai của Y (Spearman −0,73); ba lượt dưới 150 cất cánh muộn nhất và vẫn đang lên dốc lúc hết ngân sách. Đuôi hỏng có lẽ phần lớn do ngân sách;
  - nhiễu chấm chỉ chiếm khoảng 5% phương sai Y ở 4-1 (25% ở 1-1): muốn bớt nhiễu thì thêm seed, không thêm lượt chấm;
  - không thấy may rủi chung theo số seed giữa các nhánh (ICC khoảng 0), nên ghép cặp theo seed không giúp;
  - các mạng một màn 614k hỏng chủ yếu do lấy mẫu, không khóa theo NOOP như mạng 8 màn IMPALA ở 1-4.
- **Phân tích mở rộng lần 2** (khám phá, chưa chốt trước; chi tiết ở cuối 08, mục 7–10):
  - 4-1: vùng ống x ≈ 2050 cộng gai Lakitu khó nhất ở mọi mốc (tỉ lệ chết có điều kiện 36% → 18% → 6%). Lượt đuôi kém ở cả bốn vùng giữa màn, không kẹt ở một chướng ngại;
  - 2-3: thời điểm cất cánh không dự đoán Y cuối (Spearman +0,01 theo 22 lượt gốc). Mọi lượt cất cánh ở 15–39% ngân sách, so với khoảng 70% ở 4-1 614k;
  - mạng IMPALA 8 màn (không phải mạng nộp): 1-4 sụp từ 20/20 xuống 4/20 lượt chạm cờ trong khoảng 50–70k bước quanh 5,4M. `lr_control` nâng tốc độ học ×1,5 khoảng 60k bước trước đó; 5-2 tăng bền cùng lúc hoặc ngay sau, không lên trước. Chưa tách được nguyên nhân. Kiểu chết "187 bước" ở x ≈ 2230 hiện ra cùng cú sụp và cũng là kiểu hỏng khi chấm checkpoint cuối.

## 10. Đính chính tài liệu cũ

| Tài liệu | Nói | Thực tế |
|---|---|---|
| Bản phân tích 8 màn dẫn tới cấu hình `impala-opt` | "Đuôi tốc độ học phí 1,5–2M bước"; "EV 0,52 ở 7M" | Từ 7,5M tới 10M chính là đoạn các màn yếu lên nhiều nhất (nhưng trùng với lúc lịch entropy kết thúc). EV trung bình đoạn đó là 0,74; con số 0,52 lấy từ một lượt khác (báo cáo 01, 03, 05) |
| Như trên | "`lr_control` giữ KL 0,02" | Đúng về KL, sai về cơ chế. `lr_control` hầu như không hạ tốc độ học; mức KL do trần tốc độ học × 10 epoch đặt ra, `target_kl` chặn đuôi (báo cáo 03, 08) |
| `docs/optimize-1-1.md` §9.4 | KL bão hòa khoảng 0,023 do phép cắt cùng 10 epoch | Phần lớn đúng. Báo cáo 03 cho rằng `target_kl` mới là thứ cắt, nhưng 08 thấy tắt `target_kl` thì KL trung vị gần như không đổi (0,018–0,021 so với 0,019); nó chỉ chặn đuôi |
| `docs/config-math.md` §5 | Hệ số entropy không quyết định độ ngẫu nhiên lúc chấm | Bị lật một phần: lịch entropy cho +24 (báo cáo 01, 03, 06) |
| `docs/config-math.md` §6 | Cần 140–200 lượt chấm mỗi nhánh cho hiệu 10 điểm | Bỏ qua σ_train; cần thêm ít nhất 3 seed mỗi nhánh (báo cáo 07) |
| `docs/config-review.md` §5 | IMPALA chậm 4–5 lần; cập nhật chiếm 41–58% vòng học | Trên GPU: 1,35–1,65 lần; cập nhật Nature chỉ khoảng 10% (báo cáo 05, 08) |
| `docs/config-review.md` | Giữ lr 2e-4 tuyến tính; giữ 8 × 512 | Trần cao hơn cho +37/+55; 16 × 256 nhanh hơn khoảng 24% (báo cáo 03, 08) |
| `docs/config-review.md` §6 | Lần chấm của thầy là một lần bốc mới, kỳ vọng mất khoảng 0,23 điểm | Lệnh chấm tất định, kỳ vọng mất khoảng 0 (báo cáo 07) |
| Mức nhiễu "hai seed lệch tới khoảng 12/200" | – | Đã thấy lệch 28, 21, 16 điểm; dải đúng là ±20–26 cho hai lượt đơn (báo cáo 07) |
| `docs/guideline-nhom.md` §2.2 | Đổi `frame_skip` "không làm hỏng đánh giá" | Đúng về kỹ thuật, nhưng giao thức chấm (NOOP, trần bước) đổi nghĩa theo thời gian chơi (báo cáo 02) |
| Docstring của `FrameSkip` | Max 2 khung để chữa nhấp nháy | Chỉ đúng một phần: nhấp nháy của SMB có chu kỳ 3 khung (báo cáo 02) |
| `configs/nature_1_7m.yaml` (từ nhánh LTD) | – | Có lẽ báo `TypeError` trên `main`; mới suy ra từ đọc mã (báo cáo 01) |
| Nhận xét trước đây của chính tôi | "5-2 tụt thật (−21)" | −21 nằm ngay mép dải nhiễu của hai lượt đơn. Chỉ 1-4 (−41) chắc chắn tụt |
| Báo cáo 03, đề xuất sàng | "4-1 ở 614k (Y khoảng 166) hợp để sàng" | Màn này có đuôi hỏng nặng: 3/24 lượt dưới 150, σ gộp 21,0. Với 3 seed, dải 95% là khoảng ±36, nên không sàng được (08) |
| Phần chốt trước của chính tôi ở 08 | σ của báo cáo 03 có "14 bậc tự do" | Báo cáo 03 ghi 20 bậc tự do (14 nhóm). Tính lại thì kết luận không đổi (08) |
| Thí nghiệm 4 của chính tôi ở 08 | "Tắt `target_kl` ở 4-1: khác thật (−29, 2,7 SE)" | Rút lại: với 6 với 6 seed và σ đo trong đợt, hiệu là −15 (1,2 SE, dấu hiệu; khoảng 95% −40 tới +11). Nhãn cũ dựa trên σ giả định quá nhỏ (08, Thí nghiệm 5) |
| Kết luận cũ của chính tôi ở 08 | "Luật dừng ở 410k không dừng nhầm lượt nào có Y ≥ 180" | Trên 12 lượt mới ở 4-1, nó dừng nhầm stack1-s2 (188). Ở 4-1 luật dừng 1/3 số lượt (08, Thí nghiệm 5) |

## 11. Câu hỏi nên gửi giảng viên

1. `failure_restart` (nạp trạng thái giả lập đã lưu, chỉ lúc học) có được không? Bản nộp 2-3 dùng nó.
2. `frame_stack`, `size`, `frame_skip` khác mặc định có được không? Các giá trị này đi theo checkpoint vào lúc chấm.
3. Nộp seed tốt nhất trong K seed có hợp quy định 3.5.4 không, có cần ghi K không? Có được chọn mạng theo seed 2026 không?
4. Trần 10M bước có tính cả các lượt tinh chỉnh không, hay chỉ mạng nộp?
5. Sticky actions, hoặc nhiễu hành động chỉ trong khối `if not eval_mode:`, có được không?
6. Dùng `info` hay RAM để tính thưởng, cắt lượt và chọn điểm lưu (không đưa vào mạng) có được không?
7. Chưng cất (distillation) về một chính sách sắc hơn của chính nhóm có được không, và các bước của pha đó có tính vào trần không?

## 12. Việc nên làm tiếp, xếp theo lợi ích trên chi phí

Mọi lượt huấn luyện mới đều cần bạn duyệt. Chi phí tính theo số đo ở đợt 08: hai lượt Nature chạy song song, mỗi lượt khoảng 330 bước/giây, tức khoảng 32 phút cho một lượt 614k.

| # | Việc | Chi phí | Vì sao |
|---|---|---|---|
| 1 | Viết báo cáo với dải nhiễu mới, điểm từng seed, khoảng Wilson, và ghi số ứng viên K | 0 bước | Tránh các câu "tốt hơn" mà thật ra nằm trong nhiễu |
| 2 | Ghi `code-version.txt` và đủ chuỗi cấu hình cho g92, `impala-opt` và mọi lượt sau | 0 bước | Quy định 3.5.4 |
| 3 | Gửi thầy các câu hỏi ở Mục 11 | 0 | Gỡ rủi ro luật cho bản nộp 2-3 |
| 4 | Sửa `episode_probs` (tính cả lượt bắt đầu lại) và thêm cột `noop` vào `episodes.csv` | Khoảng 10 dòng mã, 0 bước | Màn khó nhận đủ phần bước; bắt sớm được kiểu hỏng theo pha |
| 5 | ~~Thêm seed 4–6 cho đối chứng và `kloff` ở 4-1~~ | Đã làm 17/12 (08, Thí nghiệm 5) | Chưa dứt điểm như mong: −15, dấu hiệu (khoảng 95% −40 tới +11). Muốn dải hẹp tới ±15 cần khoảng 17 seed mỗi nhánh; không đáng làm chỉ cho câu này |
| 6 | ~~Xếp 1 khung so với 4 khung ở 4-1~~ | Đã làm 17/12 (08, Thí nghiệm 5), 6 seed mỗi nhánh | +1, không phân biệt được (dải ±25). Đổi `frame_stack` cho bản nộp vẫn phải hỏi giảng viên |
| 7 | Lấy mẫu NOOP theo tỉ lệ hỏng (học theo chương trình trên điểm xuất phát) ở 1-4 | Khoảng 40 dòng và 4 × 1M bước (khoảng 1–2 giờ) | Nhắm thẳng kiểu hỏng của 1-4. **Cập nhật 17/12 (08, mục 9–10):** mạng một màn không khóa pha, nên phải rẽ nhánh từ checkpoint IMPALA; khóa pha hiện ra cùng cú sụp ở 5,4M |
| 8 | Lượt 8 màn có kiểm soát: cấu hình `impala-opt` nhưng `model.arch: nature` | 10M bước, khoảng 5 giờ | Tách phần IMPALA khỏi phần còn lại của gói. **Cập nhật 17/12:** một lượt 8 màn có thể mất cả một màn đột ngột (08, mục 9), nên 1 seed không tách được kiến trúc khỏi may rủi |
| 9 | Bỏ điểm bắt đầu lại "chắc chết" (giữ khi tỉ lệ thành công nằm trong [0,1; 0,9]) | Khoảng 20 dòng; kiểm bằng nhánh từ checkpoint 5M | Thu hồi khoảng 1.400–1.700 lần bắt đầu lại phí ở Bowser. **Cập nhật 17/12:** 1.477 lượt đó chỉ tốn 14.739 bước (0,5%) và là hậu quả của cú sụp; hạ ưu tiên |
| 10 | **Đã bỏ (17/12, Dũng quyết định; bản nộp đã đủ, không cần lặp lại).** Lặp lại công thức nộp 4-1 (`configs/group-4-1-fast.yaml`: 819k, trần 6e-4) với seed 2–7, luật chốt trước. Không thay bản nộp: `submission/4-1.pt` đã chấm đủ (10 seed chấm × 20: 197/200) | 6 × 819k, khoảng 3 giờ kể cả chấm | Bản nộp đến từ một lượt học duy nhất (seed 1). Ở 614k, 6 seed cùng cấu hình cho Y 135–194. Lượt này cho biết công thức nộp có cho mạng tốt với seed khác không. Nó cũng kiểm giả thuyết "đuôi hỏng của 4-1 do ngân sách" (cuối 08), nhưng không tách được ngân sách khỏi trần 6e-4 |
| 11 | Tùy chọn, chỉ cho báo cáo (mạng IMPALA không phải mạng nộp). Phép thử cú sụp 1-4: rẽ nhánh từ checkpoint 5.001.216: giữ nguyên, bỏ 5-2 (hoặc chặn phần bước của 5-2), và nếu cần thì khóa tốc độ học ở 3,3e-5; 2 seed mỗi nhánh; nếu cả hai seed giữ nguyên đều không sụp thì phép thử không cho thông tin | 4 × 1M bước, khoảng 3 giờ (2 nhánh) hoặc 6 × 1M, khoảng 4,5 giờ (3 nhánh); chấm 1-4 ở 5.001.216 trước, vài phút | Kiểm hai giải thích của cú sụp (08, mục 9–10): xung đột với 5-2 (khớp thời gian, nhưng 5-2 không lên trước) và tốc độ học tăng ×1,5 khoảng 60k bước trước cú sụp |

## Phụ lục: tôi đã tự kiểm những gì

- **Báo cáo 04, 1-4 khóa theo NOOP:** đếm lại từ `runs/8-levels/impala-opt-10m-seed1/eval`: 48/200 lượt hỏng, ở NOOP 3, 4, 6, 13, 18, 20, 22, mỗi giá trị hỏng 100%. Đúng.
- **Báo cáo 03, `target_kl` dừng sớm:** đọc `progress.csv`. Ở 50% giữa lượt, lượt nộp 1-1 dừng sớm 47%, lượt 1-1 seed 3 là 59%, 4-1 614k là 45%, 4-1 nộp 819k là 89%; số epoch thực chạy trung bình là 9,2–9,6 ở các lượt 614k và 7,6 ở lượt 819k. Kết luận đúng; con số "54–100%" của báo cáo 03 đúng hơn với các lượt dài và lượt nhiều màn.
- **Báo cáo 02, ROM PAL:** đo trực tiếp 3 px/khung và đồng hồ 20 khung. Đúng.
- **Báo cáo 05, tốc độ trình giả lập khoảng 800 bước/giây với 16 môi trường:** đo được 799. Đúng.
- **Báo cáo 01 và 07, 1-1:** bốn seed của cấu hình nộp có Y 192, 188, 197, 176 (trung bình 188, độ lệch chuẩn 9,0). Đúng.
- **Báo cáo 03, tốc độ học nằm ở trần 96–100%:** đo lại trên 42 lượt mới, được 99–100% ở mọi nhánh giữ `target_kl` ≤ 0,03, trừ một lượt (73%). Đúng. Lý do (đọc `train_joint.py`, `kl_controlled_lr`): ngưỡng hạ `kl_target × factor` = 0,03 trùng `target_kl`.
- **`docs/8-levels/8-levels.pt`:** nạp được, Nature, `global_step` 9.998.336. Checkpoint gốc của lượt `eight-from-old-4m` không có trong máy WSL, nên tôi chưa so được từng trọng số.
