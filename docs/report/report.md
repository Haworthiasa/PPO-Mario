---
title: "Dạy Mario vượt màn bằng PPO"
subtitle: "Báo cáo đồ án cuối kỳ, học phần Học tăng cường, học kỳ 1 năm học 2026–2027"
author: "Nhóm [số nhóm]: [Họ tên 1], [Họ tên 2], [Họ tên 3], [Họ tên 4]"
date: "Bản nháp, 1/12/2026"
---

::: abstract
**Tóm tắt.** Nhóm tự cài đặt PPO kiểu actor–critic và huấn luyện tác tử chơi Super Mario Bros chỉ từ điểm ảnh, với ngân sách tối đa 10 triệu bước tác tử.

**Kết quả chấm theo đúng lệnh của đề** (20 lượt, seed 2026, lấy mẫu hành động):

| Màn | Kết quả | Số bước |
|---|---|---|
| 1-1 | 20/20 | 614.400 |
| màn thưởng 4-1 | 19/20 | 819.200 |
| màn ngoài danh sách 2-3 | 19/20 | 2.457.600 |

Trên 10 seed × 20 lượt, ba mạng được lần lượt 198/200, 197/200 và 179/200 (khoảng tin cậy Wilson 95%: 96–100%, 96–100% và 85–93%).

**Bốn thay đổi so với PPO mặc định.** Mỗi thay đổi xuất phát từ một chỗ nghẽn đo được, có lý do toán học, và được kiểm bằng thí nghiệm có dự đoán ghi trước:

- giữ mỗi lần cập nhật trong dải approxKL an toàn rồi giảm tốc độ học về 0: +0,14 tỉ lệ chạm cờ ở 1-1;
- giảm entropy cuối lượt, vì khi chấm hành động được lấy mẫu: +0,12;
- bắt đầu lại ngay trước chỗ vừa chết;
- nâng $\gamma$ ở giai đoạn cuối.

**Phần mở rộng: một mạng duy nhất cho tám màn.** Mạng học 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4 trong cùng trần 10M bước và đạt **8/8 màn ≥ 0,8 theo cả ba cách chấm**: lệnh của đề (thấp nhất 16/20), 10 seed × 20 lượt, và 200 lượt seed 7 + 11. Gộp 400 lượt mỗi màn, hai màn thấp nhất là 3-1 và 5-2 với 0,86 [0,82; 0,89]. Lần thử đầu chỉ được 6/8.

Phân tích các lần thất bại cho hai kết luận:

- chia bước theo khoảng cách tới ngưỡng tốt hơn chia theo tỉ lệ trượt;
- PPO không tự thoát được một chỗ khó mà tỉ lệ qua ngay lần đầu gặp bằng 0, nên phải giữ lại mạng đã qua được chỗ đó.
:::

## 1. Giới thiệu

**Bài toán.** Tác tử chỉ nhìn bốn khung hình xám 84×84 và chọn một trong 7 tổ hợp nút. Một màn được tính là vượt khi tỉ lệ chạm cờ $f\ge\text{0,8}$, chấm bằng `evaluate.py`, trong đó hành động được **lấy mẫu** từ chính sách. Đề cho tối đa 10M bước tác tử cho mỗi màn và yêu cầu mọi mẹo huấn luyện chỉ chạy khi học.

**Đóng góp của báo cáo.**

1. Một bản cài đặt PPO qua đủ 35/35 bài kiểm tra của đề, và ba mạng vượt 1-1, 4-1, 2-3 với 6–25% ngân sách (Bảng 2).
2. Bốn thay đổi so với PPO mặc định. Mỗi thay đổi được suy ra từ một đại lượng đo được (độ nhạy KL, tỉ lệ hỏng do lấy mẫu, số mũ học $\alpha$ của từng vùng, độ dài tầm nhìn) và kiểm bằng thí nghiệm giai thừa hoặc nhánh có đối chứng (Mục 7).
3. Một mạng duy nhất vượt **8 màn** trong 10M bước. Kèm theo là phân tích vì sao hai cách làm đơn giản hơn thất bại: chia bước theo tỉ lệ trượt, và học lại từ đầu (Mục 7.4).
4. Giao thức đánh giá có khoảng tin cậy, dự đoán ghi trước và chỉ chấm checkpoint cuối, để tránh chọn checkpoint may mắn (Mục 3).

**Bố cục.**

- Mục 2: công trình liên quan.
- Mục 3: giao thức đánh giá.
- Mục 4: cài đặt.
- Mục 5: phương pháp.
- Mục 6: thiết lập huấn luyện và đường cong học.
- Mục 7: các thí nghiệm.
- Mục 8: phân tích thất bại.
- Mục 9: thảo luận.
- Mục 10: kết luận.
- Mục 11: tính tái lập.
- Mục 12: phân công.

Các mục bắt buộc ở Mục 6 của đề nằm ở:

- cài đặt: Mục 4;
- thiết lập huấn luyện và đường cong học: Mục 6;
- thí nghiệm so sánh: Mục 7.1, 7.3 và 7.4;
- phân tích thất bại: Mục 8;
- phân công: Mục 12.

## 2. Công trình liên quan

- **PPO và chi tiết cài đặt.**
  - PPO [1] giữ chính sách mới gần chính sách cũ bằng phép cắt tỉ số xác suất; GAE [2] cân bằng thiên lệch và phương sai của lợi thế.
  - Huang và cộng sự [9] liệt kê 37 chi tiết cài đặt ảnh hưởng tới kết quả: chuẩn hóa lợi thế, giảm tốc độ học, cắt chuẩn gradient, khởi tạo trực giao, dừng sớm theo KL…
  - Nhóm giữ các chi tiết đó và chỉ thay những thứ có số đo chứng minh (Mục 5).
- **Học tăng cường cho Super Mario Bros.**
  - Mario là môi trường thử quen thuộc cho khám phá bằng tò mò [10, 11].
  - Các dự án PPO mã nguồn mở cho kết quả rất tốt trên từng màn. Một dự án báo cáo 29/32 màn [12], nhưng dùng một mạng riêng cho mỗi màn, và một số màn phải chỉnh tốc độ học riêng.
  - Một báo cáo môn học tương tự ở Stanford [13] đạt 96% ở 1-1 và ghi nhận tác tử không tổng quát sang màn mới.
  - Khác với các dự án này, báo cáo của nhóm đặt trần 10M bước cho cả đường huấn luyện và học nhiều màn bằng **một** mạng.
- **Học nhiều nhiệm vụ và chia dữ liệu.**
  - Khi một mạng học nhiều nhiệm vụ, nhiệm vụ có lợi tức hoặc gradient lớn dễ lấn át các nhiệm vụ khác. PopArt [14] chuẩn hóa thang giá trị theo từng nhiệm vụ; PCGrad [15] chiếu bỏ phần gradient xung đột.
  - Prioritized Level Replay [8] chọn màn theo độ "học được" thay vì theo độ khó. Ý này gần với luật chia bước theo đạo hàm biên ở Mục 7.4.
  - Go-Explore [6] quay lại các trạng thái hứa hẹn rồi khám phá tiếp, cùng ý với "bắt đầu lại trước chỗ chết" của nhóm.
- **Tổng quát hóa.**
  - Cobbe và cộng sự [16] cho thấy tác tử học thuộc cả những tập hàng nghìn màn, và CNN kiểu IMPALA tổng quát tốt hơn hẳn CNN kiểu Nature mà đề cho.
  - Nichol và cộng sự [17] dùng các màn Sonic để đo khả năng thích nghi sang màn mới.
  - Kết quả 0/480 của nhóm trên màn chưa học (Mục 9) khớp với các nghiên cứu này.
- **Đánh giá.** Henderson và cộng sự [18] chỉ ra kết quả học tăng cường sâu dao động mạnh theo seed và cách cài đặt. Agarwal và cộng sự [19] khuyên báo cáo kết quả kèm khoảng tin cậy thay vì một con số. Nhóm theo tinh thần đó ở Mục 3.

## 3. Bài toán và giao thức đánh giá

**Môi trường.** `mo-supermario-v0` trả phần thưởng véc-tơ $\mathbf v_t=\tfrac{5}{150}\,[\Delta x,\ \Delta\text{giờ},\ \text{chết},\ \text{xu},\ \text{địch}]$.

- Quan sát là 4 khung xám 84×84 xếp chồng, có bỏ khung 4.
- Tập hành động `simple` có 7 hành động.
- Mỗi lượt chấm bắt đầu sau $n\in[0,30]$ bước đứng yên (NOOP); $n$ sinh từ seed chấm.

**Ba cách chấm, cùng một bộ chấm `evaluate.py`:**

| Ký hiệu | Lượt | Seed chấm | Dùng để |
|---|---|---|---|
| Lệnh của đề | 20 | 2026 | điểm chính thức |
| $Y$ | 200 | 100 lượt seed 7 + 100 lượt seed 11 | so sánh cấu hình trong nhóm |
| 10 seed | 200 | 2026 và 1–9, mỗi seed 20 lượt | xem điểm 20 lượt dao động thế nào |

: Bảng 1. Ba cách chấm. Mọi cách đều chỉ chấm **checkpoint cuối** của lượt chạy, không chọn checkpoint giữa chừng.

**Thống kê.**

- Tỉ lệ chạm cờ là biến nhị thức. Nhóm báo **khoảng tin cậy Wilson 95%**, vì khoảng Wald sai khi $f$ gần 1.
- Với 20 lượt, 19/20 có khoảng 76–99%, quá rộng để so sánh. Vì vậy mọi so sánh cấu hình dùng $Y$ trên 200 lượt, có sai số chuẩn nhị thức 0,02–0,03.
- Chênh lệch giữa hai cấu hình được báo bằng $z=\Delta/\sqrt{\text{SE}_1^2+\text{SE}_2^2}$.
- Khi có nhiều seed huấn luyện, nhóm báo thêm độ lệch giữa các seed. Độ lệch này thường lớn hơn sai số nhị thức (khoảng 0,05 ở 1-1).

**Chống thiên lệch.**

1. Mỗi thí nghiệm có giả thuyết, dự đoán con số và luật quyết định ghi trước khi chạy (lưu trong `docs/`).
2. Chỉ chấm checkpoint cuối.
3. Chọn cấu hình bằng seed chấm 7 và 11, khác seed 2026 của đề.
4. Khi nộp seed huấn luyện tốt nhất, nhóm báo kèm trung bình các seed kiểm lại (Mục 7.1).

**Ngân sách.** Mỗi mạng dùng tối đa 10M bước tác tử, **cộng dồn trên cả đường huấn luyện**, kể cả số bước của checkpoint mà nó nối tiếp. Bước của các nhánh bỏ dở và của phép thử thì ghi riêng.

### 3.1 Kết quả chính

| Mạng | Cách học | Số bước | Lệnh của đề (seed 2026) | 10 seed × 20 lượt [Wilson 95%] | $Y$, 200 lượt [Wilson 95%] | Bản trước của nhóm |
|---|---|---|---|---|---|---|
| 1-1 | từ đầu | 614.400 | **20/20** | 198/200 [96,4; 99,7] | 197/200 [95,7; 99,5] | 19/20, 1.200.128 bước |
| 4-1 (màn thưởng) | từ đầu | 819.200 | **19/20** | 197/200 [95,7; 99,5] | 196/200 [95,0; 99,2] | 20/20, 1.200.128 bước |
| 2-3 (ngoài danh sách) | từ đầu 1,84M bước, rồi nối tiếp | 2.457.600 | **19/20** | 179/200 [84,5; 93,0] | 175/200 [82,2; 91,4] | 18/20, 2.801.664 bước |
| Một mạng 8 màn (mở rộng) | nối tiếp checkpoint 4M của mạng 8 màn đầu | 9.998.336 | **8/8 màn ≥ 16/20** (thấp nhất 3-1: 16/20) | 8/8 màn ≥ 160/200 (thấp nhất 3-1: 170/200 [79,4; 89,3]) | **8/8 màn ≥ 0,8** (Bảng 15) | 6/8 màn |

: Bảng 2. Kết quả chấm. Khoảng tin cậy ghi theo phần trăm.

| Chỗ nghẽn đo được | Thay đổi | Lý do toán học | Hiệu ứng đo được | Mục |
|---|---|---|---|---|
| KL chỉ 0,005–0,008 ở đầu lượt: cập nhật quá rụt rè | tốc độ học theo approxKL, trần ×2,67, giảm về 0 | $\mathrm{KL}\approx S\eta^2$; $S$ tăng 8–56 lần trong một lượt | $Y$ +0,140 ± 0,035 ở 1-1 | 5.3, 7.1 |
| Chọn hành động tốt nhất được 97/100, lấy mẫu chỉ 89/100 | hệ số entropy 0,01 → 0,001 | $P(\text{cờ})\approx p^K$ | $Y$ +0,119 ± 0,016 ở 1-1 | 5.4, 7.1 |
| 2-3: chỗ khó ít được tới, mỗi lần tới dạy ít ($\alpha<1$) | bắt đầu lại ngay trước chỗ vừa chết | đổi phân phối trạng thái đầu $\rho'_0$ | $Y$ +0,075 ở 2-3 ($z\approx$ 1,7) | 5.5, 7.3 |
| 2-3: cú bấm sai 12 bước trước khi chết bị chiết khấu mất | $\gamma$ 0,9 → 0,95 ở chặng cuối, thưởng × 0,5 | $\gamma^{12}$: 0,28 → 0,54; giữ thang $V$ | $Y$ +0,03 ở 2-3 ($z\approx$ 0,9) | 5.6, 7.3 |
| Nhiều màn: bước dồn vào màn đang kẹt | chia bước theo khoảng cách tới ngưỡng, đổi 2-1 → 1-4, tách nhánh ở 4M | điều kiện tối ưu: đạo hàm biên bằng nhau | 6/8 → **8/8** màn | 5.7, 7.4 |

: Bảng 3. Năm ý chính: chỗ nghẽn, thay đổi, lý do và hiệu ứng (± là sai số chuẩn nhị thức).

## 4. Cài đặt

| Thành phần | Nhóm đã viết |
|---|---|
| `FrameSkip` | Lặp hành động 4 khung, cộng thưởng, dừng sớm nếu lượt kết thúc. Quan sát là `max` từng điểm ảnh của 2 khung cuối, để khử nhấp nháy sprite. Khung phải được chép ra vì trình giả lập ghi đè bộ đệm. |
| `GrayResize` | Độ sáng $\text{0,299}R+\text{0,587}G+\text{0,114}B$, thu về 84×84 bằng `INTER_AREA` (trung bình vùng, không mất sprite nhỏ), kiểu `uint8`. |
| `ScalarizeReward` | $r_t=\mathbf w\cdot\mathbf v_t$; báo lỗi nếu số trọng số sai; giữ véc-tơ trong `info`. |
| `ActorCritic` | CNN kiểu Nature [3]: conv 32@8×8/4 → 64@4×4/2 → 64@3×3/1 → FC 512, hai đầu $\pi$ (7) và $V$. Khởi tạo trực giao ($\sqrt2$; 0,01 cho đầu $\pi$ để chính sách ban đầu gần đều). 1.688.232 tham số, 95% ở lớp FC. |
| `compute_gae` | Chạy lùi theo $t$ theo (2). Lượt bị cắt lấy $V$ của quan sát cuối `final_obs`, không coi như chết. |
| `clipped_policy_loss`, `value_loss`, `approx_kl_and_clipfrac` | (1); critic $\mathbb E[(V_\theta-R)^2]$ không cắt; KL ước lượng k3 $\mathbb E[(\rho-1)-\log\rho]\ge0$; tỉ lệ cắt $\mathbb E[\mathbb 1(\lvert\rho-1\rvert>\epsilon)]$. |
| `ppo_loss`, `ppo_update` | $L=L^{\pi}+c_vL^V-c_e\,\mathbb E[H]$, lợi thế chuẩn hóa trong từng minibatch. Mỗi epoch xáo mẫu, chia minibatch, cắt chuẩn gradient 0,5; hết epoch mà KL vượt `target_kl` thì dừng. |
| `train_joint.py` (nhóm thêm) | Học nhiều màn: chia màn cho môi trường, chọn màn theo phần bước mục tiêu (8), dừng cứng `stop_at_step`, ghi nhật ký từng lượt. Mạng không nhận chỉ số màn. |

: Bảng 4. Các thành phần nhóm đã cài đặt (`mario_ppo/`).

| Bộ kiểm tra | `test_gae` | `test_model` | `test_ppo` | `test_wrappers` | `test_pipeline` | Tổng |
|---|---|---|---|---|---|---|
| `tests/` (của đề) | 8/8 | 5/5 | 10/10 | 7/7 | 5/5 | **35/35**, 17,7 s |

: Bảng 5. Kết quả `pytest` ngày 29/11/2026 (WSL, CPU).

**Bộ kiểm tra riêng của nhóm** (`tests_group/`) qua 21/22. Bài còn lại đòi `train_joint.py` chạy một màn phải cho đúng từng số của `train.py` (sai lệch tương đối $10^{-6}$) qua 4 lần cập nhật.

- Trước đây bài này chỉ lệch khi máy đang bận huấn luyện. Lần chạy ngày 29/11 thì lệch cả khi máy rảnh, ở cột khác nhau mỗi lần (lần cập nhật 3 hoặc 4).
- Điều đó gợi ý sai số không tất định của phép tính hơn là lỗi lô-gic, nhưng nguyên nhân chưa được xác định.

**Lỗi đã gặp.**

1. Bản mã nhóm tự viết trước khi có kho mã của đề không lấy `max` hai khung và thu nhỏ ảnh khác cách. Checkpoint 1,35M bước của bản đó chấm bằng `evaluate.py` chỉ được 0/20, vì mạng nhận đầu vào khác lúc học. Mọi mạng nộp vì vậy được học lại bằng kho mã này.
2. Trên Windows, nes-py 9 không chạy cùng mo-gymnasium 1.3.2. Nhóm chuyển sang WSL2 và cố định phiên bản.
3. Trình giả lập chỉ có một ô lưu, cũng là điểm reset. Vì vậy mẹo "bắt đầu lại trước chỗ chết" (Mục 5.5) phải giữ cả một trình giả lập cho mỗi điểm; một bài kiểm tra xác nhận RAM khôi phục đúng từng byte.

## 5. Phương pháp

### 5.1 PPO

Với tỉ số $\rho_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\text{cũ}}(a_t\mid s_t)$, mục tiêu cắt của PPO [1] và lợi thế GAE [2] là

$$L^{\pi}=-\,\mathbb E_t\!\left[\min\!\big(\rho_t\hat A_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\,\hat A_t\big)\right],\qquad\text{(1)}$$

$$\delta_t=r_t+\gamma(1-d_t)\,V(s_{t+1})-V(s_t),\qquad \hat A_t=\delta_t+\gamma\lambda(1-d_t)(1-c_t)\,\hat A_{t+1},\qquad\text{(2)}$$

với $d_t$ = chết hoặc chạm cờ, $c_t$ = lượt bị cắt (lúc đó $V(s_{t+1})$ lấy từ quan sát cuối). Phép cắt giữ chính sách mới gần chính sách cũ. approxKL đo đúng khoảng cách đó, và là đại lượng nhóm điều khiển ở Mục 5.3.

### 5.2 Phần thưởng và kết thúc lượt (chỉ khi huấn luyện)

- **Trọng số** $\mathbf w=(1,1,2,0,0)$ bỏ thưởng xu và hạ địch, để tác tử chỉ học "tiến sang phải, nhanh, đừng chết".
- **Thang giá trị.** Chạy đều mỗi bước được khoảng 0,33, nên $V\approx\text{0,33}/(1-\gamma)\approx\text{3,3}$, còn chết bị trừ $2\times\text{0,833}=\text{1,67}$. Thang này đã nhỏ nên nhóm tắt `normalize_reward`.
- **Hai mẹo trong `if not eval_mode:`**, dùng cho mọi màn:
  - thưởng 2 ở bước chạm cờ, tương đương khoảng 60 điểm ảnh;
  - cắt lượt sau 200 bước không đạt $x$ mới. Lượt bị cắt là *truncated*, nên (2) vẫn lấy $V$ của trạng thái cuối và tác tử không học sai rằng "đứng yên = chết".

### 5.3 Tốc độ học tự chỉnh theo approxKL

Khai triển bậc hai của KL quanh $\theta$ cho

$$\mathrm{KL}(\pi_{\text{cũ}}\Vert\pi_{\text{mới}})\approx\tfrac12\,\Delta\theta^{\top}F\,\Delta\theta,\qquad \Delta\theta\approx\eta\,u\ \ \Rightarrow\ \ \mathrm{KL}\approx S\,\eta^2,\quad S=\tfrac12u^{\top}Fu,\qquad\text{(3)}$$

với $F$ là ma trận thông tin Fisher, $\eta$ là tốc độ học, $u$ là hướng cập nhật của Adam.

**Chỗ nghẽn.** Đo trên hai lượt cũ, $S$ tăng **8 lần** ở 1-1 và **56 lần** ở 4-1 khi entropy giảm từ 1,49 xuống 0,67 và 0,52: chính sách càng sắc thì cùng một bước $\eta$ càng làm nó đổi nhiều. Lịch $\eta$ giảm tuyến tính của `train.py` vì vậy cho KL chỉ 0,005–0,008 ở 1/5 đầu lượt, thay vì 0,02.

**Luật mới.** Nhóm thay lịch đó bằng một luật theo tinh thần luật phạt KL thích nghi của bài PPO gốc [1, mục 4], áp cho tốc độ học. Bài gốc dùng ngưỡng 1,5 và nhân/chia 2; nhóm dùng $\kappa=\text{1,5}$ cho cả hai, với $\mathrm{KL}^{\star}=\text{0,02}$ và sàn $\eta_{\min}=10^{-5}$:

$$\eta_{k+1}=\min\!\Big(\eta_{\max}\big(1-\tfrac{t}{T}\big),\ \max\!\big(\eta_{\min},\ \eta_k\cdot m_k\big)\Big),\quad m_k=\begin{cases}1/\kappa & \mathrm{KL}_k>\kappa\,\mathrm{KL}^{\star}\\ \kappa & \mathrm{KL}_k<\mathrm{KL}^{\star}/\kappa\\ 1&\text{còn lại}\end{cases}\qquad\text{(4)}$$

- Về bản chất, (3)–(4) giữ mỗi lần cập nhật đi một "quãng" cố định $\sqrt{\mathrm{KL}}$ theo thước đo Fisher, giống bước gradient tự nhiên [4] với vùng tin cậy cố định.
- Trên thực tế, phép cắt $\epsilon=\text{0,15}$ cùng 10 epoch làm KL tự bão hòa quanh 0,023, nên $\eta$ nằm ở trần trong 147/150 lần cập nhật. Luật (4) vì vậy tương đương "trần gấp 2,67 lần tốc độ học cũ, giảm tuyến tính về 0", với KL luôn trong dải an toàn.
- Giảm trần **về 0** có lợi. Để trần cuối ở $10^{-4}$ thì $Y$ giảm 0,039, và tới checkpoint cuối KL vẫn 0,017–0,019, tức chính sách còn đang đổi mạnh.

### 5.4 Hệ số entropy giảm dần

Với điều chuẩn entropy hệ số $c$, chính sách tối ưu cục bộ có dạng $\pi(a)\propto\exp(\hat A(a)/c)$: một hành động kém hơn $\Delta$ về lợi thế vẫn được chọn với xác suất tương đối $e^{-\Delta/c}$. Khi chấm, hành động được lấy mẫu. Nếu một lượt có $K$ quyết định then chốt và mỗi quyết định đúng với xác suất $p$, thì

$$P(\text{chạm cờ})\approx p^{K}.\qquad\text{(5)}$$

- Mạng 1-1 cũ chọn hành động lớn nhất được 97/100, nhưng lấy mẫu chỉ 89/100. Ở 5-2 tỉ số $\text{0,845}=\text{0,95}^{K}$ cho $K\approx\text{3,3}$.
- Nhóm giảm $c$ tuyến tính từ 0,01 xuống 0,001. Hiệu ứng đo được ở Mục 7.1.

### 5.5 Bắt đầu lại ngay trước chỗ chết (chỉ khi huấn luyện)

Nhóm khớp xác suất chết ở mỗi vùng $z$ theo số lần Mario tới vùng đó $V_z$:

$$d_z(V)=k\,a_z\,(V_z/1000)^{-\alpha_z}.\qquad\text{(6)}$$

Muốn giảm một nửa $d_z$ cần thêm $2^{1/\alpha_z}$ lần số lần tới. Ở vùng có $\alpha<1$, số lần tới là nút thắt. Mẹo dưới đây tăng số lần tới đúng các vùng đó (cùng ý với Go-Explore [6]):

- Mỗi khi Mario đứng trên nền, cứ 16 bước lưu trạng thái trình giả lập một lần.
- Khi chết, nếu bản lưu cũ 6–48 bước thì giữ trình giả lập đó làm "điểm bắt đầu lại" (tối đa 4 điểm, mỗi điểm dùng 4 lần).
- Khi reset, với xác suất $p=\text{0,5}$ bắt đầu từ một điểm như vậy. Phân phối trạng thái đầu thành

$$\rho'_0=(1-p)\,\rho_0+p\,\rho_{\text{hỏng}}.\qquad\text{(7)}$$

PPO vẫn tối ưu đúng gradient chính sách, nhưng cho một mục tiêu có trọng số nghiêng về các trạng thái khó. Các trạng thái đó nằm trên đường đi từ $\rho_0$, nên cũng chính là các trạng thái mà lúc chấm Mario sẽ gặp. Lượt bắt đầu lại không tính vào tỉ lệ chạm cờ lúc học.

### 5.6 Nâng $\gamma$ mà giữ thang giá trị

Hậu quả của một hành động $D$ bước sau bị nhân với $\gamma^{D}$. Với $D=12$, hệ số này là 0,28 khi $\gamma=\text{0,9}$ và 0,54 khi $\gamma=\text{0,95}$.

Nâng $\gamma$ làm $V\approx\bar r/(1-\gamma)$ đổi thang. Vì vậy nhóm nhân mọi thưởng (cả thưởng cờ) với $(1-\gamma')/(1-\gamma)$, để $V$ và mất mát critic giữ nguyên thang (cùng mục đích với PopArt [7]). Phía actor không đổi, vì lợi thế đã chuẩn hóa bất biến với phép nhân một hằng $c>0$:

$$\frac{c\hat A-\mu(c\hat A)}{\sigma(c\hat A)}=\frac{\hat A-\mu(\hat A)}{\sigma(\hat A)}.$$

Bước này cần thiết vì actor và critic dùng chung một ngưỡng cắt chuẩn gradient. Ở 2-1, đổi $\gamma$ mà không đổi thang làm gradient của critic lớn gấp 22 lần của actor.

### 5.7 Chia bước khi học nhiều màn

Trong `train_joint.py`, 2M bước đầu môi trường thứ $i$ chơi cố định màn $i \bmod n$. Sau đó mỗi môi trường chọn màn ở mỗi lần reset, sao cho phần bước của màn $i$ là

$$s_i=\phi+(1-n\phi)\,\frac{w_i}{\sum_j w_j},\qquad w_i=\max(0,\ \tau-f_i),\qquad s_i\le c,\qquad\text{(8)}$$

- $f_i$ là tỉ lệ chạm cờ lúc học của 100 lượt gần nhất, $\phi$ là sàn, $c$ là trần (phần vượt trần chia lại cho các màn khác).
- $\tau=1$ là chia theo **tỉ lệ trượt**. $\tau=\text{0,9}$ là chia theo **khoảng cách tới ngưỡng**: màn đã đạt 0,9 chỉ còn nhận sàn.
- GAE tính riêng từng môi trường; lợi thế chuẩn hóa chung cả lô. Mạng không được báo đang ở màn nào.

**Bài toán tối ưu phía sau.** Chia $S$ bước để tối đa $\sum_i f_i(s_i)$ có điều kiện tối ưu là đạo hàm biên bằng nhau: $f_i'(s_i)=$ hằng. Với đường học dạng logistic, $f'=\tfrac1w\,f\,(1-f/A)$ bằng 0 ở **cả hai đầu**. Vì vậy trọng số $1-f$ của $\tau=1$ dồn bước vào đúng màn đang kẹt, nơi $f'\approx0$. Mục 7.4 kiểm hệ quả này.

## 6. Thiết lập huấn luyện và đường cong học

| Khóa | Mặc định của đề | 1-1 | 4-1 | 2-3, chặng 1 | 2-3, chặng 2 | Một mạng 8 màn |
|---|---|---|---|---|---|---|
| môi trường × bước mỗi đoạn thu | 16 × 256 | 16 × 256 | 16 × 256 | 16 × 128 | 16 × 128 | 8 × 512, rồi 16 × 256 |
| minibatch × epoch | 8 × 4 | 16 × 10 | 16 × 10 | 8 × 10 | 8 × 10 | 16 × 10 |
| tốc độ học | 2,5e-4 → 0 | (4), trần 4e-4 → 0 | (4), trần 6e-4 → 0 | (4), trần 8e-4 → 0 | (4), trần tính lại: 2e-4 → 0 | 2e-4 → 0 tuyến tính |
| $\gamma$ / $\lambda$ / $\epsilon$ | 0,9 / 0,95 / 0,2 | 0,9 / 0,95 / 0,15 | 0,9 / 0,95 / 0,15 | 0,9 / 0,95 / 0,15 | **0,95** / 0,95 / 0,15 | 0,9 / 1,0 / 0,15 |
| $c_v$ / `target_kl` | 0,25 / không | 0,5 / 0,03 | 0,5 / 0,03 | 0,5 / 0,03 | 0,5 / 0,03 | 0,5 / 0,03 |
| $c_e$ | 0,01 | 0,01 → 0,001 | 0,01 → 0,001 | 0,01 → 0,001 | tính lại: 0,0033 → 0,001 | 0,01 → 0,002 |
| $\mathbf w$ / thưởng cờ | (1; 1; 2; 0,05; 0,05) / – | (1; 1; 2; 0; 0) / 2 | (1; 1; 2; 0; 0) / 2 | (1; 1; 2; 0; 0) / 2 | **(0,5; 0,5; 1; 0; 0) / 1** | (1; 1; 2; 0; 0) / 2 |
| chuẩn hóa thưởng / cắt lượt | có / – | không / 200 | không / 200 | không / 200 | không / 200 | không / 200 |
| bắt đầu lại trước chỗ chết | – | – | – | xác suất 0,5 | xác suất 0,5 | – |
| chia bước (8) | – | – | – | – | – | 0–4M: $\tau$ 1, $\phi$ 0,06, $c$ 0,30; từ 4M: $\tau$ 0,9, $\phi$ 0,04 (cuối 0,06), $c$ 0,30 |
| bước / seed | 5M / 1 | 614.400 / 4 | 819.200 / 1 | 1.843.200 / 1 | +614.400 / 1 | 4.001.792 + 5.996.544 / 1 |
| bước/giây, thời gian | – | 246, 42 phút | 219, 62 phút | 324, khoảng 1,5 giờ | 264, 38 phút | khoảng 150 (CPU) rồi 250–285 (GPU); khoảng 7,5 + 6,5 giờ |

: Bảng 6. Cấu hình cuối (`configs/group-1-1-fast.yaml`, `group-4-1-fast.yaml`, `group-2-3-fast.yaml`, `group-2-3-fast-cont.yaml`; mạng 8 màn: cấu hình của `runs/8-levels/from-scratch-10m` tới 4M, rồi `group-8-levels-old4m.yaml` và `group-8-levels-old4m-final.yaml`). Các khóa còn lại giống mặc định: `simple`, bỏ khung 4, 4 khung xếp chồng, NOOP 0–30, Adam $\varepsilon=10^{-5}$, cắt gradient 0,5, chuẩn hóa lợi thế.

**Máy dùng:** AMD Ryzen 5 4600H (6 lõi, 12 luồng), GTX 1650 Ti 4 GB, WSL2. Các lượt chạy 16 tiến trình trình giả lập trên CPU, còn mạng chạy trên GPU. Đo trên `train.py` với GPU, khoảng 82% thời gian là trình giả lập. Lượt 8 màn đầu chạy hoàn toàn trên CPU.

![Hình 1. Đường cong học của ba mạng nộp theo số bước. Lợi tức, $x$ và tỉ lệ chạm cờ là trung bình 100 lượt huấn luyện gần nhất (2-3 chỉ tính lượt bắt đầu từ đầu màn). Lợi tức chặng 2 của 2-3 được nhân lại 2 để cùng thang. Entropy, approxKL và tỉ lệ cắt được làm trơn trên khoảng 41 nghìn bước. Vạch chấm ở 1,84M là chỗ 2-3 chuyển sang chặng 2.](figures/curves.svg)

**Nhận xét Hình 1.**

- **approxKL** leo lên dải 0,02–0,023 sau 50–150 nghìn bước rồi đứng yên, vì luật (4) và phép cắt cùng giữ "bước đi" của mỗi lần cập nhật. Cuối lượt KL rơi về 0 theo trần tốc độ học.
- **Hố KL của 2-3 tại 1,84M** là do khi nối tiếp, tốc độ học đã lưu là $\text{8,9}\cdot10^{-7}$. Sàn $10^{-5}$ của (4) nâng nó lên, rồi (4) nhân 1,5 mỗi lần cập nhật cho tới khi KL về dải.
- **Tỉ lệ cắt** đạt đỉnh 0,36–0,39 rồi giảm theo tốc độ học.
- **Entropy** giảm từ $\ln 7=\text{1,95}$ xuống 0,44 (1-1), 0,42 (4-1) và 0,25 (2-3).
- **Tỉ lệ chạm cờ lúc học** vượt 0,8 ở 385 nghìn bước (1-1) và 504 nghìn bước (4-1), so với 0,78M và 0,86M ở hai lượt cũ.
- **Explained variance** của critic tăng từ 0,64 lên 0,86 (1-1) và từ 0,63 lên 0,91 (4-1).

Đường cong học của mạng 8 màn ở Hình 4c.

## 7. Thí nghiệm và kết quả

### 7.1 Màn 1-1: thí nghiệm giai thừa chọn cấu hình

::: key
**Câu hỏi.** Vượt 1-1 với ít bước nhất bằng cách nào? **Trả lời.** Tốc độ học đầu lượt cao hơn nhưng giữ KL trong dải an toàn, cộng entropy giảm dần: 20/20 với nửa số bước của bản trước.
:::

**Thiết kế.** Hai đợt giai thừa rút gọn, mỗi yếu tố hai mức, dự đoán ghi trước, đo $Y$ ở 614.400 bước.

- **Đợt 1** (seed huấn luyện 1, $2^{3-1}$ với D = −A·B): A = luật (4) thay lịch tuyến tính, B = $\gamma$ 0,97 (thưởng × 0,3) thay 0,9, D = 16×256 thay 8×512. Mỗi hiệu ứng chính bị gộp với một tương tác hai yếu tố.
- **Đợt 2** (seed 2, $2^{4-1}$ quanh cấu hình W = A + D): C = $\lambda$ 0,95 thay 1, E = trần cuối $10^{-4}$ thay 0, F = $c_e$ 0,01 → 0,001, G = trần đầu 6e-4 thay 4e-4.

| Yếu tố | A: luật KL | B: $\gamma$ 0,97 | D: 16×256 | C: $\lambda$ 0,95 | E: trần cuối 1e-4 | F: entropy giảm | G: trần 6e-4 |
|---|---|---|---|---|---|---|---|
| Hiệu ứng lên $Y$ | **+0,140** | **−0,510** | +0,045 | +0,009 | −0,039 | **+0,119** | +0,041 |
| Sai số chuẩn | ±0,035 | ±0,035 | ±0,035 | ±0,016 | ±0,016 | ±0,016 | ±0,016 |
| Dự đoán ghi trước | dấu đúng | ≈ 0 | $\lvert D\rvert<\text{0,04}$ | +0,03 | +0,04 | +0,025 | +0,015 |

: Bảng 7. Hiệu ứng chính lên $Y$ ở 614.400 bước. Sai số chuẩn chỉ tính nhiễu nhị thức; tính cả độ lệch giữa các seed thì khoảng 0,05.

**Kết quả.**

- **W hơn đối chứng +0,23 ± 0,07** (gộp hai seed).
- **$\gamma=\text{0,97}$ làm hỏng hẳn** ($Y$ 0,145). Tỉ phần tín hiệu trong gradient tụt từ 15% xuống 4% ở 0,4M bước: chân trời dài làm lợi thế nhiễu hơn, trong khi 1-1 không có chướng ngại cần nhìn xa.
- **F mạnh gấp gần 5 lần dự đoán.** Entropy cuối lượt còn 0,44–0,50 nat (F0: 0,61–0,67). Phần hỏng do lấy mẫu ở các cú nhảy cần chính xác lớn hơn giả định.
- **Cấu hình chọn C1-E0-F1-G0** có $Y$ 0,960 ở seed 2, lượt tốt nhất trong 8 cấu hình của đợt 2. Ba seed kiểm lại (3, 4, 5) được 0,940, **0,985** và 0,880, trung bình 0,935 (độ lệch giữa seed 0,053), cả ba đều vượt ngưỡng.
- **Nhóm nộp seed 4**, seed có $Y$ cao nhất. Đây là chọn lọc theo seed nên 198/200 hơi lạc quan; trung bình 0,935 của ba seed kiểm lại là ước lượng ít thiên lệch hơn.

**Vì sao 614 nghìn bước là đủ.** Các vùng của 1-1 có $\alpha_z=\text{1,24}$–$\text{1,62}$ trong (6), tức xác suất chết giảm nhanh hơn $1/V$: muốn giảm một nửa chỉ cần thêm 1,5–1,75 lần số lần tới. Luật (4) và entropy giảm dần làm cả bốn vùng khó về gần 0 trong nửa số bước của lượt cũ.

### 7.2 Màn thưởng 4-1

::: key
**Câu hỏi.** Cấu hình của 1-1 có đủ cho 4-1 không, và nên học từ đầu hay chuyển giao? **Trả lời.** Đủ, với trần tốc độ học đầu cao hơn và 819.200 bước. Học từ đầu tốt hơn chuyển giao.
:::

- **Cấu hình.** Như 1-1, với trần tốc độ học đầu 6e-4 (yếu tố G) và 819.200 bước. Số bước được chọn theo đường ngoại suy tỉ lệ hỏng $f(T)=\text{0,17}\cdot2^{-(T-614\mathrm k)/135\mathrm k}\times\text{0,67}$; đường này dự đoán $Y=\text{0,96}$, thực tế 0,98. Lượt này đổi cùng lúc số bước và G nên không tách được từng yếu tố.
- **Tốc độ học** nằm ở trần suốt lượt, giảm từ $\text{5,2}\cdot10^{-4}$ xuống $\text{3,9}\cdot10^{-5}$. KL phẳng ở 0,022–0,023 vì phép cắt làm KL bão hòa, như ở 1-1.
- **Chuyển giao 1-1 → 4-1.** Khởi tạo từ checkpoint 1-1 cho khởi đầu nhanh hơn: sau 100 nghìn bước, $x$ trung bình 2065 so với 876. Nhưng mạng về đích kém hơn: 81/100 so với 96/100 khi học từ đầu ($z\approx$ 3,4). Mạng cũng quên 1-1 (19/20 còn 0–2/20 sau 200 nghìn bước). Hai lượt khác nhau ở bốn chỗ nên đây không phải so sánh một biến.

### 7.3 Màn 2-3: đổi chỗ dữ liệu được dùng

::: key
**Câu hỏi.** Khi thêm bước không còn hiệu quả ($\alpha<1$), làm sao học nhanh hơn? **Trả lời.** Đổi *chỗ* dữ liệu được dùng: bắt đầu lại ngay trước chỗ chết, rồi kéo dài tầm nhìn ($\gamma$ 0,95) ở giai đoạn cuối.
:::

**Chẩn đoán.** 2-3 là chuỗi cầu nối qua các hố, có cá Cheep Cheep bay vọt lên. Cờ ở $x=3593$, cần khoảng 302 bước. Khớp (6) cho thấy:

- chỗ khó là đoạn cá ($x$ 1664–2080) và ba vùng cuối, với $a_z$ = 10–33% và $\alpha_z$ = 0,66–0,76;
- giảm một nửa xác suất chết ở đó cần 2,7 lần số lần tới (1-1: 1,5–1,75 lần);
- chỉ tăng số bước thì cần khoảng 6M bước mới tới $Y=\text{0,9}$;
- cấu hình 1-1 mang sang chỉ được $Y=\text{0,665}$ ở 1,23M bước.

Nhóm thêm từng ý một và đo sau mỗi ý (Hình 2).

![Hình 2. Điểm chấm $Y$ và tổng số bước của các lượt 2-3, theo thứ tự chạy. Xanh lam là đường cấu hình chính, xám là các nhánh thử không được chọn, xanh lục là mạng nộp.](figures/runs-2-3.svg)

**B: 2.048 mẫu mỗi lần cập nhật** (16×128, 8 minibatch, trần 8e-4).

- Điểm tham chiếu của phép cắt được làm mới gấp đôi; tổng quãng $M=\sum_k\sqrt{\mathrm{KL}_k}$ tăng 2,07 lần.
- Theo lý thuyết độ ồn gradient [5], tỉ phần tín hiệu của một lô $B$ mẫu là $s=1/(1+B_{\text{simple}}/B)$. Với $B_{\text{simple}}\approx23$ nghìn, $s$ giảm từ 0,15 xuống 0,08, nên phần lớn quãng đi thêm là nhiễu.
- $Y$ 0,665 → 0,705, chưa vượt sai số chuẩn 0,046.

**C: B + bắt đầu lại trước chỗ chết** (Mục 5.5).

- Số lần tới ba vùng cuối tăng 1,35 lần. $Y$ ở checkpoint cuối 0,705 → 0,780 ($z\approx\text{1,7}$).
- Trung bình trên 3 hay 10 checkpoint cuối thì C không hơn B (66,7 so với 68,3; 50,2 so với 52,0). Một lần tới từ điểm bắt đầu lại dạy ít hơn một lần tới từ đầu màn.
- Chạy 1,84M bước được 0,835, 170/200 trên 10 seed.

**Thí nghiệm so sánh: $\gamma$ 0,95 so với 0,9.**

- **Chẩn đoán dẫn tới giả thuyết.** Phát lại mỗi lượt hỏng của mạng 1,84M tới $K$ bước trước khi chết, rồi để mạng chọn hành động lớn nhất: 11/16 lượt được cứu với $K\le64$. Hành động sai thường xảy ra khoảng 12 bước trước khi chết, phần lớn là đổi giữa phải+A+B và phải+A.
- **Giả thuyết.** Nâng $\gamma$ giảm được các lượt hỏng do lấy mẫu, vì cú bấm sai bị phạt rõ hơn trong gradient.
- **Đo trước khi chạy.** Lợi tức chiết khấu ở hố sau cầu thấp, 8 trạng thái × 40 lượt lấy mẫu:

  | $\gamma$ | Chênh lợi tức (qua − rơi) | Độ lệch chuẩn trong cùng kết cục |
  |---|---|---|
  | 0,9 | 2,71 | 0,07 |
  | 0,95 | 6,39 | 0,38 |
  | 0,97 | 9,92 | 0,78 |

  Lên 0,95, chênh lệch tăng 2,36 lần nhưng nhiễu cũng tăng: tỉ số tín hiệu trên nhiễu của gradient ước tăng 1,2–1,6 lần. Lên 0,97, chênh lệch chỉ tăng thêm 1,55 lần trong khi độ lệch chuẩn tăng gấp đôi.
- **Cách làm.** Hai nhánh cùng nối từ checkpoint 1.843.200, cùng thêm 614.400 bước, cùng seed. Lịch tốc độ học và entropy được tính lại theo tổng bước mới ở cả hai nhánh. Hai nhánh chỉ khác $\gamma$ (kèm hệ số thang thưởng, Mục 5.6).
- **Dự đoán ghi trước.** $Y=\text{0,88}$ (0,83–0,92) cho $\gamma$ 0,95, và 0,86 cho đối chứng.

| Nhánh nối tiếp | $Y$ [Wilson 95%] | Hỏng do lấy mẫu / tổng hỏng | 10 seed × 20 |
|---|---|---|---|
| $\gamma$ 0,9 (đối chứng) | 0,845 [79,1; 88,7] | – | – |
| **$\gamma$ 0,95** | **0,875 [82,2; 91,4]** | **6/12** (mạng mẹ 1,84M: 11/16) | **179/200** |
| $\gamma$ 0,97 (thưởng × 0,3) | 0,845 | – | – |
| $\gamma$ 0,95 nhưng nối từ 1,23M, tổng 1,84M | 0,84 | – | – |

: Bảng 8. Các nhánh nối tiếp của 2-3 (seed huấn luyện 1).

**Kết luận.**

- Chênh 0,03 so với đối chứng ($z\approx\text{0,9}$) chưa có ý nghĩa thống kê. Phần hỏng do lấy mẫu giảm từ 11/16 xuống 6/12, khớp chiều với giả thuyết, nhưng nhánh đối chứng không được đo phần này.
- Trên 10 seed chấm, mạng $\gamma$ 0,95 được 179/200, so với 170/200 của mạng 1,84M và 172/200 của mạng cũ 2,8M.
- Nâng $\gamma$ từ 1,23M chỉ được 0,84. Cách hiểu của nhóm (một seed, chưa kiểm chứng): chân trời dài giúp mài một chính sách đã có kỹ năng hơn là giúp học kỹ năng mới.

### 7.4 Một mạng học nhiều màn (phần mở rộng)

::: key
**Câu hỏi.** Một mạng duy nhất vượt được bao nhiêu màn trong trần 10M bước? **Trả lời.** Tám màn. Lần thử đầu được 6/8. Hai lần thử sau thất bại theo hai cách khác nhau, và chính hai thất bại đó chỉ ra cách đạt 8/8.
:::

**Lượt hai màn 1-1 + 4-1** (3M bước). Checkpoint 2.904.064 được 99 và 99/100 (seed 7), 20/20 ở cả hai màn với seed 2026. Tính theo bước riêng của mỗi màn, tỉ lệ chạm cờ lúc học tới 0,8 sớm hơn lượt một màn (0,58M và 0,63M so với 0,78M và 0,86M). Tuy vậy, ở cùng số bước riêng, lượt chung còn ở đầu lịch tốc độ học, nên hai hiệu ứng không tách được.

#### 7.4.1 Lượt tám màn đầu tiên: 6/8

Lượt 10M bước (khoảng 18,6 giờ trên CPU, 8 × 512) học 1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, chia bước theo (8) với $\tau=1$, $\phi=\text{0,06}$, $c=\text{0,30}$.

| Màn | 1-1 | 2-1 | 3-1 | 3-2 | 4-1 | 5-1 | 5-2 | 6-1 |
|---|---|---|---|---|---|---|---|---|
| Bước riêng (nghìn) | 955 | 2.040 | 1.244 | 1.000 | 946 | 1.312 | 1.525 | 976 |
| Chạm cờ, 200 lượt | 97,5% | **3,5%** | 98,5% | 97,0% | 99,5% | 89,5% | **75,0%** | 99,0% |
| Seed 2026 | 19/20 | 3/20 | 20/20 | 20/20 | 20/20 | 16/20 | 18/20 | 20/20 |

: Bảng 9. Mạng tám màn đầu tiên ở checkpoint cuối 9.998.336.

- **2-1 thất bại đúng như (8) dự báo.** Trong 2,5M bước cuối, 2-1 nhận 29% số bước với độ dốc −0,3 điểm mỗi 100 nghìn bước, trong khi 6-1 nhận 9% với độ dốc +15,8 điểm.
- **2-1 còn là màn ồn.** Nhiễu gradient chính sách mỗi mẫu của nó bằng 1,25–3,04 lần trung bình, chiếm 21–60% nhiễu của lô dù chỉ có 17–29% số bước.
- **5-2** có tỉ lệ thật khoảng 75% [68,6; 80,5], nên 18/20 ở seed 2026 là may.

**Thí nghiệm có đối chứng ở bức tường của 2-1** ($x=3026$).

- **Giả thuyết.** Mẹo cắt lượt sau 200 bước không tiến đã cắt mất đúng những lần thoát: ở checkpoint 6,3M, 6/8 lần thoát cần đứng hơn 200 bước.
- **Cách làm.** Hai nhánh nối từ checkpoint 6.303.744, cùng học riêng 2-1 thêm 1.495.040 bước, chỉ khác ngưỡng cắt (200 hoặc 2000), mỗi nhánh 2 seed.
- **Kết quả.** Ngưỡng 200 được 83/200 và 83/200; ngưỡng 2000 được 18/200 và 64/200. Giả thuyết bị **bác bỏ**.
- **Biến làm khác biệt là $\gamma$.** Giá trị của việc đã qua tường, nhìn từ 5/10/15/20 bước trước, là 1,97/1,16/0,69/0,41 khi $\gamma=\text{0,9}$, so với 9,5/8,2/7,0/6,0 khi $\gamma=\text{0,97}$. Với $\gamma=\text{0,97}$, nhánh cắt 200 được 149/200 và 147/200.
- **Giá phải trả.** Các mạng chuyên 2-1 quên gần hết bảy màn kia: trung bình từ 71,9% còn 3–15%. Một phép thử 14 màn với $\gamma$ 0,97 cũng làm 5-2 tụt 20 điểm và 5-1 tụt 15 điểm. Đổi $\gamma$ cho cả mạng vì vậy không đáng. Muốn có tám màn thì thay 2-1 bằng màn rẻ nhất trong phép thử đó: **1-4**, khoảng 0,3–0,6M bước riêng.

#### 7.4.2 Ba lượt tiếp theo

| Lượt | Tập màn | Đường đi, bước | Chia bước (8) | Kết quả khi chấm |
|---|---|---|---|---|
| 8 màn đầu | 1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1 | từ đầu, 10M (CPU, 8 × 512) | $\tau$ 1; $\phi$ 0,06; $c$ 0,30 | **6/8** (2-1 0,035; 5-2 0,75) |
| 9 màn | 7 màn cũ + 7-1 + 1-4 | từ đầu, 10M (GPU, 18 × 256) | $\tau$ 0,9; $\phi$ 0,03 → 0,05; $c$ 0,35–0,45 | **6/9** (5-1 0,685; 5-2 0,67; 7-1 0,445) |
| 8 màn từ đầu | 7 màn cũ + 1-4 | từ đầu, dừng ở 6,5M (GPU, 16 × 256) | $\tau$ 0,9; $\phi$ 0,03; $c$ 0,45 | bỏ dở: 5-2 qua hố **0%** |
| **Nhánh từ 4M** | 7 màn cũ + 1-4 | 4,0M của lượt đầu + 6,0M | $\tau$ 0,9; $\phi$ 0,04 (cuối 0,06); $c$ 0,30 | **8/8** |

: Bảng 10. Các lượt một mạng nhiều màn. "7 màn cũ" là 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1.

- **Lượt 9 màn** được 6/9: 1-4 lên 0,94, nhưng 7-1 quá đắt (0,445), và 5-1, 5-2 học chậm hơn trên mỗi bước so với lượt đầu.
- **Lượt 8 màn từ đầu.** Tới 6,5M, 1-4 đã lên 0,83 lúc học và 5-1 ngang lượt đầu khi chấm (0,54 so với 0,56), nhưng **5-2 không qua nổi một cái hố**.

#### 7.4.3 Lần đầu gặp chỗ khó quyết định tất cả

![Hình 3. Ở hố rộng ngay sau đám bọ đen của 5-2, hai mạng ở cùng 6.500.352 bước. Hàng trên: mạng tám màn đầu nhảy sớm, nảy cao trên khối gạch lơ lửng rồi đáp xuống nền có Goomba. Hàng dưới: mạng tám màn từ đầu nhảy muộn, nảy thấp, đâm vào cạnh khối gạch rồi rơi xuống hố. Khung hình ghi lại bằng cách chơi lại đúng các hành động của lượt chấm seed 7.](figures/pit-5-2.svg)

**Hai mạng làm gì khác nhau.** Tốc độ tới hố như nhau (khoảng 12 điểm ảnh mỗi bước). Khác biệt nằm ở thời điểm bấm nút nhảy A:

| Vị trí $x$ trước mép hố ($\approx$ 2.397) | 2.364–2.375 | 2.376–2.387 | 2.388–2.399 |
|---|---|---|---|
| Mạng 8 màn đầu: bước có bấm A / bước trong đoạn | **12/35** | 2/35 | 0/35 |
| Mạng 8 màn từ đầu | 2/39 | 21/39 | **38/39** |

: Bảng 11. Thời điểm bấm A ngay trước mép hố, các lượt chấm seed 7 ở 6,5M. Mario đi khoảng 12 điểm ảnh mỗi bước, nên mỗi lượt thường chỉ có một bước trong mỗi đoạn. Mạng mới bấm A muộn hơn 1–2 bước tác tử.

**Không phải lấy mẫu xui.** Chơi lại từng lượt hỏng tới 6, 16 hoặc 40 bước trước khi chết, rồi để mạng mới chọn lại (hành động lớn nhất, hoặc lấy mẫu 4 lần): chỉ **1/972** lần qua được hố.

**Vì sao PPO kẹt mãi.** Gradient chính sách là $\mathbb E[\hat A\,\nabla\log\pi(a\mid s)]$. Nó chỉ đẩy xác suất của chuỗi nhảy đúng lên khi chuỗi đó **thỉnh thoảng được lấy mẫu và thành công**, để có lợi thế dương. Bảng 12 so tỉ lệ qua hố khi mỗi mạng *mới bắt đầu* tới hố:

| Lượt | Tỉ lệ qua hố khi mới bắt đầu tới hố | Diễn biến sau đó |
|---|---|---|
| 8 màn đầu | khoảng 68% (23/34 ở 3M) | học ngay, 94% ở 4M |
| 9 màn | khoảng 15% (2–3M) | thoát chậm, chết ở hố còn 0,03 từ 6M |
| 8 màn từ đầu | **0%** (khoảng 0,5% lúc học) | không bao giờ thoát: 0/10, 0/27, 0/25, 0/42 ở 2 / 3 / 4 / 6,5M |

: Bảng 12. Lần đầu gặp hố của ba lượt.

- **Thói quen sai hình thành sớm.** Lượt từ đầu học 5-2 *nhanh hơn* ở 2M đầu, nên tới hố sớm hơn, khi chính sách còn non. Cú nhảy hỏng thành thói quen ngay từ chặng chia đều, trước khi luật (8) bật. Học thêm chỉ làm thói quen đó chắc hơn: entropy ở đoạn tiếp cận giảm từ 0,99 xuống 0,35.
- **Luật chia bước không cứu được, chỉ làm phí.** Với $\tau=\text{0,9}$, 5-2 luôn có trọng số lớn nhất, nên nhận 32% số bước ở 4–6,5M và đang leo tới trần 0,45: khoảng 1,19M bước riêng cho 0 lần chạm cờ.
- **Màn kẹt không làm loãng tín hiệu.** Lợi thế thô của 5-2 có độ lệch chuẩn thấp nhất (0,29; các màn khác 0,31–0,69), vì critic đoán đúng cái chết. Khác với 2-1, 5-2 kẹt chỉ phí bước.

#### 7.4.4 Mạng 8/8: tách nhánh ở checkpoint 4M của lượt đầu

**Thiết kế.** Ở checkpoint 4.001.792, lượt đầu đã qua hố 32/34 lượt tới hố; nó chỉ phí bước cho 2-1. Vì vậy nhóm tách nhánh ở đó:

- **Thay 2-1 bằng 1-4.** Theo bài cái túi đếm số màn, lấy màn rẻ trước. Các ứng viên khác (7-1, 2-3, 6-2, 8-1) cần từ 1,2M bước riêng trở lên; 3-4 có một bức tường dung nham không lượt nào qua.
- **Ngân sách:** 4.001.792 + 5.996.544 = 9.998.336 ≤ 10M.
- **Giữ nguyên** $\gamma$, $\lambda$, $\epsilon$ và lịch tốc độ học, entropy theo bước tổng như lượt đầu, để mọi mốc so được với lượt đầu ở cùng bước.

**Sàn và trần ảnh hưởng tới chất lượng học tới đâu?** Trước khi chọn, nhóm phân tích bằng số liệu của ba lượt trước. Sau đó kiểm lại bằng chính nhánh này.

| Cơ chế | Số đo | Kết luận |
|---|---|---|
| Luật $\tau$ | $\tau$ 1 cho 5-2 1,02–1,08 lần phần học có hiệu lực của lượt đầu sau 4M; $\tau$ 0,9 cho 1,06–1,31 lần | **đòn bẩy chính** |
| Sàn | Với $\tau$ 0,9, sàn 0,03 → 0,06 làm phần của 5-2 giảm 7%; sàn 0,04 giảm 2,5% | đòn bẩy nhỏ |
| Trần | Phát lại dự báo trần ít khi chạm. Ở nhánh thật, 5-2 chạm trần 0,30 ở 11% số lần cập nhật, đều sau 7,25M; 3-1 ở 4%, 5-1 ở 1% | trần chỉ chạm ở cuối lượt, khi bước đã ít tác dụng; nó chặn được phí nếu một màn kẹt |
| Quên khi phần bước nhỏ | Màn đã thạo ở phần bước 3–4% (lượt 9 màn, 22 cặp khoảng 250k bước): đổi trung bình −0,011, đúng bằng nhiễu nhị thức | **bác bỏ** "sàn thấp gây quên" |
| Bước muộn | Số bước gradient mỗi lần cập nhật tăng từ 68 lên 160 vì `target_kl` cắt sớm ít dần; tích tốc độ học × số bước gradient giữ nguyên tới 8M rồi rơi | sau 8M gần như không học thêm |

: Bảng 13. Sàn, trần và luật chia bước. "Phần học có hiệu lực" là bước riêng nhân tốc độ học tương đối.

**Cấu hình và luật ghi trước.** $\tau$ 0,9, sàn 0,04, trần 0,30, 16 × 256 trên GPU (phép thử ở 1-1 cho thấy 16 × 256 không làm hại, Bảng 7). Nhánh dừng cứng ở 4,5M, 5,5M, 6,5M, 8,0M, và ở mỗi mốc có luật ghi trước:

- màn mới 1-4 phải có $q=x/x_{\text{cờ}}\ge$ 0,5 ở 4,5M;
- 5-2 phải giữ tỉ lệ chết ở hố ≤ 0,30;
- luật "kẹt": vùng 256 điểm ảnh chết ≥ 0,6 với ≥ 100 lượt tới thì đưa màn đó về sàn;
- luật "quên" cho màn đã từng ≥ 0,9;
- chặng cuối nâng sàn lên 0,06.

| Mốc | 3-1 nhánh / lượt đầu | 5-1 | 5-2 | 1-4 (nhánh) | 5-2 chết ở hố | Can thiệp |
|---|---|---|---|---|---|---|
| 4,5M | 0,22 / 0,12 | 0,13 / 0,29 | 0,28 / 0,11 | 0,19 ($q$ 0,84) | 0,10 | không |
| 5,5M | 0,60 / 0,71 | 0,38 / 0,36 | 0,41 / 0,26 | 0,70 | 0,05 | không |
| 6,5M | 0,60 / 0,62 | 0,66 / 0,54 | 0,48 / 0,52 | 0,74 | 0,06 | không |
| 8,0M | 0,82 / 0,78 | 0,68 / 0,72 | 0,70 / 0,64 | 0,85 | 0,03 | sàn 0,06 như kế hoạch |
| 10M | 0,89 / 0,93 | 0,90 / 0,89 | **0,86 / 0,79** | 0,97 | 0,02 | – |

: Bảng 14. Chạm cờ lúc học (trung bình 9 lần cập nhật cuối mỗi chặng) ở các mốc kiểm, so với lượt đầu ở cùng bước tổng. Không luật nào báo, nên không phải can thiệp.

![Hình 4. (a) Chạm cờ khi chấm (200 lượt) ở checkpoint cuối của ba mạng nhiều màn; vạch đứt là ngưỡng 0,8. (b) 5-2: tỉ lệ qua hố sau đám bọ đen trong các lượt chấm tới hố (50 lượt seed 7 ở 2–6,5M; 200 lượt ở checkpoint cuối). Lượt từ đầu chưa lần nào qua; nhánh từ 4M kế thừa cách nhảy đúng của lượt đầu. (c) Chạm cờ lúc học của các màn khó trong nhánh từ 4M (nét liền) và lượt đầu ở cùng bước (nét đứt), trung bình trượt khoảng 100 nghìn bước; vạch chấm là các mốc dừng.](figures/multi-level.svg)

| Màn | 1-1 | 3-1 | 3-2 | 4-1 | 5-1 | 5-2 | 6-1 | 1-4 |
|---|---|---|---|---|---|---|---|---|
| **$Y$, 200 lượt** | **98,5%** | **87,0%** | **95,5%** | **98,0%** | **91,0%** | **83,5%** | **99,0%** | **96,5%** |
| Wilson 95% | 95,7–99,5 | 81,6–91,0 | 91,7–97,6 | 95,0–99,2 | 86,2–94,2 | 77,7–88,0 | 96,4–99,7 | 93,0–98,3 |
| Lệnh của đề (seed 2026) | 20/20 | 16/20 | 20/20 | 20/20 | 17/20 | 20/20 | 20/20 | 19/20 |
| 10 seed × 20 lượt | 198/200 | 170/200 | 193/200 | 196/200 | 179/200 | 177/200 | 198/200 | 194/200 |
| Số seed ≥ 16/20 | 10/10 | 8/10 | 10/10 | 10/10 | 10/10 | 8/10 | 10/10 | 10/10 |
| **Gộp 400 lượt** | **98,8%** | **86,0%** | **96,0%** | **98,0%** | **90,3%** | **86,0%** | **99,0%** | **96,8%** |
| Wilson 95% (400 lượt) | 97,1–99,5 | 82,3–89,1 | 93,6–97,5 | 96,1–99,0 | 86,9–92,8 | 82,3–89,1 | 97,5–99,6 | 94,5–98,1 |
| Lượt tám màn đầu, $Y$ | 97,5% | 98,5% | 97,0% | 99,5% | 89,5% | 75,0% | 99,0% | (2-1: 3,5%) |
| Bước riêng từ 4M (nghìn) | 421 | 998 | 538 | 449 | 1.170 | 1.257 | 463 | 702 |

: Bảng 15. Mạng tám màn nhánh từ 4M, checkpoint 9.998.336: **8/8 màn ≥ 0,8 theo cả ba cách chấm**; tổng tỉ lệ chạm cờ ($Y$) 7,49, lượt đầu 6,58. "Gộp 400 lượt" là $Y$ cộng 10 seed.

**So với dự đoán ghi trước.**

- Nhóm ước P(8/8) chỉ khoảng 22–28%; khả năng nhất là 7/8 với 5-2 trượt. Kết quả là kịch bản tốt.
- **Theo lệnh của đề**, mọi màn đạt ít nhất 16/20; thấp nhất là 3-1 với đúng 16/20.
- **Trên 10 seed**, mọi màn đạt ít nhất 170/200. 5-2 được 177/200, cao hơn 167/200 ở seed 7 + 11. Hai lần chấm 200 lượt lệch nhau 0,05, cỡ 1,4 lần sai số của hiệu, tức trong mức dao động thường gặp.
- 5-2 hơn lượt đầu 0,085 ($z\approx$ 2,1), với khoảng 25% số bước riêng nhiều hơn từ 4M và không còn phải chia bước với 2-1. Hai mạng chung đường tới 4M nên đây gần với một so sánh có đối chứng, nhưng vẫn khác cả tập màn lẫn cách chia bước.
- 3-1 thấp hơn lượt đầu (0,87 so với 0,985, $z\approx$ 4,5). Đây là cái giá thấy rõ nhất của nhánh mới (Mục 8.4).

## 8. Phân tích thất bại

### 8.1 Màn 1-1

Mạng cũ hỏng 11/100 lượt (Hình 5):

- hai Goomba ngay sau con Koopa ($x\approx1791$, 3 lượt);
- nhóm Goomba dưới dãy gạch ($x$ 1978–2025, 3);
- hố giữa hai cầu thang ($x\approx2470$, 3);
- cú nhảy bị dãy gạch thấp chặn ($x\approx2750$, 2).

Từ cùng điểm xuất phát, chọn hành động lớn nhất được 97/100. Vậy phần lớn là lỗi lấy mẫu chứ không thiếu kỹ năng, đúng chỗ entropy giảm dần sửa được. Mạng mới chỉ còn 2/100 lượt hỏng, ở $x=1956$ và $x=2470$.

![Hình 5. Bản đồ từng màn (ghép từ khung hình khi cho Mario bay ngang bằng RAM, chỉ để vẽ) và chỗ chết khi chấm 100 lượt seed 7 của mạng nộp cũ (xám) và mới (màu). Mỗi chấm là một lượt hỏng, xếp chồng theo khoảng 48 điểm ảnh.](figures/deaths.svg)

### 8.2 Màn 4-1

- Vùng quanh ống cây ăn thịt ở $x\approx2050$ và gai do Lakitu ném ($x$ 1984–2272) là chỗ khó nhất. Trên 2.500 lượt chấm, đoạn lõi $x$ 2048–2240 giết 4,4% số lượt tới đó.
- Vùng này có $\alpha_z=\text{0,88}<1$: mối nguy đổi chỗ theo từng lượt (Lakitu bay theo Mario), nên mỗi lần tới dạy được ít hơn một cái hố cố định.
- Ở lượt cũ, vùng này giết 25/94 lượt ở 602 nghìn bước, 11/98 ở 803 nghìn và 3/97 ở 1,0M. Mạng nộp không chết lần nào trong 198 lượt đi qua vùng này; cả 200 lượt chỉ hỏng 4 (hai ở $x=535$, hai ở $x$ 2406–2417).

### 8.3 Màn 2-3

| Vùng $x$ | Chướng ngại | Mạng cũ 2,80M | Mạng nộp 2,46M |
|---|---|---|---|
| 1312–1408 | hố | 4/199 | 1/199 |
| 1664–2080 | đoạn cá: nhảy từ bệ xanh thấp lên cầu, cá bay vọt | **14/193** | 6/196 |
| 2304–2592 | hố, phải nhảy từ cầu thấp ($x$ 2409–2469) lên bệ cao hơn 2 ô ($x$ 2498–2546) | 1/179 | **8/190** |
| 2624–3360 | ba hố cuối | 5/178 | 7/182 |

: Bảng 16. Số lượt chết / số lượt đi tới vùng, 200 lượt (seed 7 và 11).

- Mạng mới chết ở đoạn cá ít hơn một nửa so với mạng cũ, nhưng lộ ra chỗ yếu ở cú nhảy lên bệ cao.
- Ở chỗ này kết cục gần như do trạng thái quyết định: trên mạng mẹ 1,84M, bảy trạng thái qua được 38–40/40 lượt, còn trạng thái ở $x=2447$ rơi cả 40/40 lượt. Tức là lỗi kỹ năng lấy đà chứ không phải lỗi lấy mẫu.
- Hai cách đã cân nhắc rồi loại: làm chính sách sắc hơn (hệ số entropy cuối −0,004, đã chạy) chỉ dồn chỗ chết sang đúng cái hố này; trừ lại thưởng $x$ khi rơi chỉ đo ngoại tuyến rồi bỏ, vì thứ tự thưởng giữa nhảy qua và rơi vốn đã đúng ở $\gamma$ 0,9.

### 8.4 Mạng tám màn

| Màn | Lượt hỏng / 200 | Chỗ chết chính |
|---|---|---|
| 5-2 | 33 | Búa Bro ($x$ 1.895–1.920): 15/190 lượt tới, cả 15 rơi vào 7 trong 31 giá trị NOOP đầu lượt; hố sau bọ đen 1/175 lượt tới; bậc thang cuối 4/171 |
| 3-1 | 26 | 19 lượt ở $x$ 2.944–3.071 (18 ở 2.973–3.003), tức 10% lượt tới đó; mạng 8 màn đầu chỉ 1/198 |
| 5-1 | 18 | đám Goomba và rùa sau hố, $x$ 1.945–1.948 (7); $x$ 702–713 (6) |
| 3-2 | 9 | hố ở $x\approx$ 1.990 (3), rải rác |
| 1-4 | 7 | cầu của Bowser ($x$ 2.163–2.219, 5) |
| 4-1 | 4 | $x$ 2.903 (3 lượt, cùng chỗ hỏng của mạng 8 màn đầu) và 2.843 (1) |
| 1-1, 6-1 | 3, 2 | rải rác |

: Bảng 17. Chỗ chết của mạng tám màn khi chấm (100 lượt seed 7 + 100 lượt seed 11).

- **5-2: chết theo thời điểm.** Ở Búa Bro, cả 15 lượt chết đều rơi vào 7 giá trị NOOP đầu lượt (57 lượt). 24 giá trị NOOP còn lại (143 lượt) không chết lượt nào ở đó. Cách Búa Bro nhảy và ném búa phụ thuộc thời điểm Mario tới, nên đây là chỗ một chính sách cố định khó qua đều.
- **3-1 là cái giá của nhánh mới.** Lúc học, tỉ lệ chết ở $x$ 2.944–3.071 giảm từ 0,63 (4,0–4,5M) xuống 0,03 (8–9M), rồi tăng lại 0,10 ở 1M bước cuối. 3-1 được nhiều bước riêng hơn lượt đầu khoảng 300 nghìn, nên nguyên nhân không phải thiếu bước. Nhóm chưa xem khung hình để biết thứ gì giết Mario ở đó.

## 9. Thảo luận

**So với các công trình khác.**

- Các dự án PPO mã nguồn mở vượt tới 29/32 màn [12], nhưng mỗi màn một mạng, có màn phải chỉnh tốc độ học riêng, và không có trần bước chung. Một mạng chung tám màn trong 10M bước là bài toán khác: các màn tranh nhau bước và tranh nhau tham số.
- Ở 1-1, mạng nộp đạt 197/200 [95,7; 99,5] với 614 nghìn bước, so với 96% của một báo cáo môn học tương tự [13]. Hai bên dùng thiết lập khác nhau, nên đây chỉ là đối chiếu thô.

**Tổng quát hóa.** Trên 24 màn chưa học, mạng tám màn đầu được 0/480. Trung bình mạng đi được 13,5% chiều dài màn, ngang mạng hai màn (13,0%) và các mạng một màn (14,3–16,2%). Điều này khớp với Cobbe và cộng sự [16]: với vài màn và CNN kiểu Nature, tác tử học thuộc đường thay vì học kỹ năng chung.

**Bài học cho học nhiều màn.**

1. Chia bước nên theo *khả năng tiến* chứ không theo *độ khó* (8). Cả $1-f$ lẫn $\max(0,\tau-f)$ đều không phân biệt được màn đang học với màn đang kẹt. Một luật theo độ dốc tiến bộ, như PLR [8], là hướng tiếp theo.
2. Với chỗ khó mà tỉ lệ qua lần đầu bằng 0, PPO không có tín hiệu để sửa. Các cách đáng thử là bắt đầu lại trước chỗ chết (đã có lợi ở 2-3) hoặc giữ entropy cao hơn khi lần đầu gặp, chứ không phải dồn thêm bước.
3. Các kỹ thuật chống xung đột giữa nhiệm vụ (PopArt [14], PCGrad [15]) chưa được thử. Số đo của nhóm cho thấy màn kẹt kiểu 5-2 không gây nhiễu, nhưng màn ồn kiểu 2-1 thì có.

**Mối đe dọa tới tính hợp lệ.**

- **Một seed huấn luyện.** 4-1, mọi lượt 2-3 và mọi lượt nhiều màn chỉ có một seed huấn luyện. Ở 1-1, độ lệch giữa ba seed là 0,053, lớn hơn sai số nhị thức. Vì vậy các chênh lệch cỡ 0,05 giữa hai lượt một seed chưa đủ để kết luận.
- **Chọn lọc theo seed.** Mạng 1-1 nộp là seed tốt nhất trong 4 seed. Mạng 8/8 là lượt duy nhất đạt 8/8 trong bốn lượt nhiều màn, và các lượt đó khác nhau nhiều chỗ.
- **Gộp hiệu ứng.** Thiết kế giai thừa rút gọn gộp mỗi hiệu ứng chính với một tương tác. Các lượt nhiều màn đổi nhiều thứ cùng lúc (tập màn, cách thu mẫu, cách chia bước). Riêng việc tách nhánh ở 4M giữ chung đường tới 4M, nên gần với đối chứng nhất.
- **Sai số không tất định.** Một bài kiểm tra so khớp từng số còn lệch ở mức $10^{-6}$ (Mục 4). Chạy lại cùng cấu hình trên GPU có thể không ra đúng từng số.
- **Ngưỡng sát.** Với mạng 8 màn, 3-1 và 5-2 là hai màn sát ngưỡng nhất. Gộp 400 lượt, mỗi màn được 0,86 [0,82; 0,89], tức chắc chắn trên 0,8. Nhưng một lần chấm chỉ 20 lượt thì dao động mạnh: mỗi màn trượt dưới 16/20 ở 2/10 seed chấm. Điều này khớp phân phối nhị thức: với $p=	ext{0,86}$, xác suất một lần 20 lượt dưới 16/20 là khoảng 0,14.

## 10. Kết luận

**Bốn ý toán học giải thích phần lớn kết quả:**

1. **Giữ bước cập nhật trong dải KL an toàn** (3)–(4), rồi giảm về 0. Độ nhạy $S$ tăng 8–56 lần trong một lượt, nên lịch tốc độ học tuyến tính cũ đi quá chậm ở đầu (+0,140 ở 1-1).
2. **Khớp chính sách với cách chấm.** Khi chấm, hành động được lấy mẫu và điểm xấp xỉ $p^K$ (5), nên giảm entropy cuối lượt là yếu tố mạnh nhất của đợt tinh chỉnh thứ hai (+0,119).
3. **Đưa dữ liệu tới chỗ khó và đúng tầm nhìn.** Ở các vùng có $\alpha<1$, bắt đầu lại trước chỗ chết tăng số lần tới chỗ khó (7). $\gamma$ 0,95 với thưởng nhân 0,5 làm cú bấm sai 12 bước trước khi chết có trọng số gần gấp đôi, mà không làm lệch thang của critic.
4. **Chia bước theo đạo hàm biên, và tôn trọng lần gặp đầu.** Khi học nhiều màn, bước nên chảy về màn đang *tiến*. Nếu một chỗ khó có tỉ lệ qua bằng 0 ngay lần đầu gặp, mọi cách chia bước chỉ làm phí. Mạng 8/8 có được nhờ giữ lại một mạng đã qua chỗ khó đó và bỏ màn không học được.

**Hướng tiếp.**

- Chia bước theo độ dốc tiến bộ.
- Bắt đầu lại trước chỗ chết khi học nhiều màn.
- CNN kiểu IMPALA [16] và nhiều màn hơn để thử tổng quát.
- Thêm seed huấn luyện cho các kết luận một seed.

## 11. Tính tái lập

- **Mã:** `mario_ppo/` (cài đặt, `train.py`, `train_joint.py`, `evaluate.py` không đổi). Mọi mẹo huấn luyện nằm trong `if not eval_mode:`. `bash experiments/check_rules.sh` kiểm các quy định của đề.
- **Cấu hình:** `configs/`; mỗi lượt lưu `config.yaml`, `progress.csv`, `evals.csv`, các tệp chấm JSON và tệp phiên bản mã `code-version*.txt` trong thư mục lượt.
- **Lệnh:**
  - một màn: `python -m mario_ppo.train --config configs/group-1-1-fast.yaml`;
  - mạng 8 màn: `bash experiments/start_more_levels.sh old4m <mốc | end>`, đi tiếp từ checkpoint 4.001.792 của `runs/8-levels/from-scratch-10m`;
  - chấm: `python -m mario_ppo.evaluate --ckpt <checkpoint> --level <màn> --episodes 20 --seed 2026`.
- **Phân tích, dự đoán ghi trước và nhật ký từng lượt:** `docs/optimize-1-1.md` (1-1, 4-1, 2-3), `docs/more-levels.md` (nhiều màn), `docs/reports/report-<màn>.md`.
- **Hình:** `python experiments/report_figures.py`, chỉ đọc tệp của các lượt đã chạy.
- **Máy và thời gian:** Mục 6. Tổng thời gian huấn luyện của các mạng nộp khoảng 3 giờ; của mạng 8 màn khoảng 14 giờ (7,5 giờ CPU tới 4M, 6,5 giờ GPU cho nhánh).

## 12. Phân công

| Thành viên | Đóng góp |
|---|---|
| [Họ tên 1] | [nhóm điền] |
| [Họ tên 2] | [nhóm điền] |
| [Họ tên 3] | [nhóm điền] |
| [Họ tên 4] | [nhóm điền] |

: Bảng 18. Phân công trong nhóm.

## Tài liệu tham khảo

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017.
2. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016.
3. V. Mnih và cộng sự. *Human-level control through deep reinforcement learning*. Nature 518, 2015.
4. S. Kakade. *A Natural Policy Gradient*. NIPS 2001.
5. S. McCandlish, J. Kaplan, D. Amodei, OpenAI Dota Team. *An Empirical Model of Large-Batch Training*. arXiv:1812.06162, 2018.
6. A. Ecoffet, J. Huizinga, J. Lehman, K. Stanley, J. Clune. *First return, then explore*. Nature 590, 2021.
7. H. van Hasselt, A. Guez, M. Hessel, V. Mnih, D. Silver. *Learning values across many orders of magnitude*. NIPS 2016.
8. M. Jiang, E. Grefenstette, T. Rocktäschel. *Prioritized Level Replay*. ICML 2021.
9. S. Huang, R. F. J. Dossa, A. Raffin, A. Kanervisto, W. Wang. *The 37 Implementation Details of Proximal Policy Optimization*. ICLR Blog Track, 2022. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details
10. D. Pathak, P. Agrawal, A. A. Efros, T. Darrell. *Curiosity-driven Exploration by Self-supervised Prediction*. ICML 2017.
11. Y. Burda, H. Edwards, D. Pathak, A. Storkey, T. Darrell, A. A. Efros. *Large-Scale Study of Curiosity-Driven Learning*. ICLR 2019. arXiv:1808.04355.
12. *Super-mario-bros-PPO-pytorch* (dự án mã nguồn mở, PPO, mỗi màn một mạng; README báo 29/32 màn). https://github.com/numz/Super-mario-bros-PPO-pytorch
13. Báo cáo dự án môn CS224R, Stanford University. https://cs224r.stanford.edu/projects/pdfs/CS224R_Project-1.pdf
14. M. Hessel, H. Soyer, L. Espeholt, W. Czarnecki, S. Schmitt, H. van Hasselt. *Multi-task Deep Reinforcement Learning with PopArt*. AAAI 2019.
15. T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, C. Finn. *Gradient Surgery for Multi-Task Learning*. NeurIPS 2020.
16. K. Cobbe, O. Klimov, C. Hesse, T. Kim, J. Schulman. *Quantifying Generalization in Reinforcement Learning*. ICML 2019.
17. A. Nichol, V. Pfau, C. Hesse, O. Klimov, J. Schulman. *Gotta Learn Fast: A New Benchmark for Generalization in RL*. arXiv:1804.03720, 2018.
18. P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup, D. Meger. *Deep Reinforcement Learning that Matters*. AAAI 2018.
19. R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, M. G. Bellemare. *Deep Reinforcement Learning at the Edge of the Statistical Precipice*. NeurIPS 2021.
