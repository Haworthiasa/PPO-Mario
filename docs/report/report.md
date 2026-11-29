---
title: "Dạy Mario vượt màn bằng PPO"
subtitle: "Báo cáo đồ án cuối kỳ, học phần Học tăng cường, học kỳ 1 năm học 2026–2027"
author: "Nhóm [số nhóm]: [Họ tên 1], [Họ tên 2], [Họ tên 3], [Họ tên 4]"
date: "Bản nháp, 29/11/2026"
---

::: abstract
**Tóm tắt.** Nhóm tự cài đặt PPO kiểu actor–critic và huấn luyện tác tử chơi Super Mario Bros chỉ từ điểm ảnh. Chấm bằng đúng lệnh ở Mục 4 của đề (20 lượt, seed 2026, lấy mẫu hành động), màn 1-1 đạt 20/20 sau 614.400 bước, màn thưởng 4-1 (học từ đầu) đạt 19/20 sau 819.200 bước, màn ngoài danh sách 2-3 đạt 19/20 sau 2.457.600 bước; trên 10 seed × 20 lượt, ba mạng được 198, 197 và 179/200. Ở 1-1, hai thay đổi đem lại nhiều nhất là tốc độ học đầu lượt cao hơn (trần gấp 2,67 lần, giảm về 0, approxKL được giữ trong dải an toàn) và hệ số entropy giảm dần, vì khi chấm hành động được lấy mẫu. Ở 2-3, bắt đầu lại ngay trước chỗ vừa chết và nâng $\gamma$ từ 0,9 lên 0,95 ở giai đoạn cuối mỗi bước thêm 0,03–0,075 vào tỉ lệ chạm cờ, nhưng chưa bước nào đủ ý nghĩa thống kê khi đứng riêng. Báo cáo phân tích riêng từng màn, rồi tới các lượt một mạng học nhiều màn; mạng học chung tám màn vượt ngưỡng ở 6/8 màn.
:::

## 1. Bài toán và kết quả

Môi trường `mo-supermario-v0` trả phần thưởng véc-tơ $\mathbf v_t=\tfrac{5}{150}\,[\Delta x,\ \Delta\text{giờ},\ \text{chết},\ \text{xu},\ \text{địch}]$. Quan sát là 4 khung xám 84×84 xếp chồng, có bỏ khung 4. Tập hành động `simple` có 7 hành động. Một màn được tính là vượt khi tỉ lệ chạm cờ $f\ge \text{0,8}$. Vì khi chấm hành động được **lấy mẫu** từ $\pi_\theta$, độ "sắc" của chính sách ảnh hưởng trực tiếp tới điểm (Mục 3.4).

| Màn | Cách học | Số bước | Seed 2026 | 10 seed × 20 lượt | 100 lượt seed 7 / 11 | Bản trước của nhóm |
|---|---|---|---|---|---|---|
| 1-1 | từ đầu | 614.400 | **20/20** | 198/200 | 98 / 99 | 19/20, 1.200.128 bước |
| 4-1 (màn thưởng) | từ đầu | 819.200 | **19/20** | 197/200 | 96 / 100 | 20/20, 1.200.128 bước |
| 2-3 (ngoài danh sách) | từ đầu 1,84M bước, rồi nối tiếp từ checkpoint của nhóm | 2.457.600 | **19/20** | 179/200 | 88 / 87 | 18/20, 2.801.664 bước |

: Bảng 1. Kết quả chấm của ba mạng nộp. "10 seed" là các seed 2026 và 1–9; seed 7 và 11 là hai seed nhóm dùng để chọn cấu hình.

Số lượt nhỏ nên khoảng tin cậy rộng. Ví dụ 19/20 có khoảng Wilson 95% là 76–99%. Vì vậy mọi so sánh trong báo cáo dùng $Y$ = tỉ lệ chạm cờ trên 200 lượt (100 lượt seed 7 và 100 lượt seed 11), luôn ở checkpoint cuối. Các mục bắt buộc ở Mục 6 của đề nằm ở: cài đặt, Mục 2; thiết lập và đường cong học, Mục 3.5; thí nghiệm so sánh, Mục 4.1, 6.4 và 7.3; phân tích thất bại, Mục 4.3, 5, 6.5 và 7.2; phân công, Mục 9.

## 2. Cài đặt

| Thành phần | Nhóm đã viết |
|---|---|
| `FrameSkip` | Lặp hành động 4 khung, cộng thưởng, dừng sớm nếu lượt kết thúc; quan sát là `max` từng điểm ảnh của 2 khung cuối (khử nhấp nháy sprite). Khung phải được chép ra vì trình giả lập ghi đè bộ đệm. |
| `GrayResize` | Độ sáng $\text{0,299}R+\text{0,587}G+\text{0,114}B$, thu về 84×84 bằng `INTER_AREA` (trung bình vùng, không mất sprite nhỏ), `uint8`. |
| `ScalarizeReward` | $r_t=\mathbf w\cdot\mathbf v_t$; báo lỗi nếu số trọng số sai; giữ véc-tơ trong `info`. |
| `ActorCritic` | CNN kiểu Nature [3]: conv 32@8×8/4 → 64@4×4/2 → 64@3×3/1 → FC 512, hai đầu $\pi$ (7) và $V$; khởi tạo trực giao ($\sqrt2$; 0,01 cho đầu $\pi$ để chính sách ban đầu gần đều). 1.688.232 tham số, 95% ở lớp FC. |
| `compute_gae` | Chạy lùi theo $t$ theo (2); lượt bị cắt lấy $V$ của quan sát cuối `final_obs`, không coi như chết. |
| `clipped_policy_loss`, `value_loss`, `approx_kl_and_clipfrac` | (1); critic $\mathbb E[(V_\theta-R)^2]$ không cắt; KL ước lượng k3 $\mathbb E[(\rho-1)-\log\rho]\ge0$; tỉ lệ cắt $\mathbb E[\mathbb 1(\lvert\rho-1\rvert>\epsilon)]$. |
| `ppo_loss`, `ppo_update` | $L=L^{\pi}+c_vL^V-c_e\,\mathbb E[H]$, lợi thế chuẩn hóa trong từng minibatch; mỗi epoch xáo mẫu, chia minibatch, cắt chuẩn gradient 0,5; hết epoch mà KL vượt `target_kl` thì dừng. |

: Bảng 2. Các thành phần nhóm đã cài đặt (`mario_ppo/`).

| Bộ kiểm tra | `test_gae` | `test_model` | `test_ppo` | `test_wrappers` | `test_pipeline` | Tổng |
|---|---|---|---|---|---|---|
| `tests/` (của đề) | 8/8 | 5/5 | 10/10 | 7/7 | 5/5 | **35/35**, 17,7 s |

: Bảng 3. Kết quả `pytest` ngày 29/11/2026 (WSL, CPU).

Bộ kiểm tra riêng của nhóm (`tests_group/`) qua 21/22. Bài còn lại đòi `train_joint.py` chạy một màn phải cho đúng từng số của `train.py` (sai lệch tương đối $10^{-6}$) qua 4 lần cập nhật. Trước đây bài này chỉ lệch khi máy đang bận huấn luyện; lần chạy ngày 29/11 thì lệch cả khi máy rảnh, ở cột khác nhau mỗi lần (lần cập nhật 3 hoặc 4). Điều đó gợi ý sai số không tất định của phép tính hơn là lỗi lô-gic, nhưng nguyên nhân chưa được xác định.

**Lỗi đã gặp.** (1) Bản mã nhóm tự viết trước khi có kho mã của đề không lấy `max` hai khung và thu nhỏ ảnh khác cách; checkpoint 1,35M bước của bản đó chấm bằng `evaluate.py` chỉ được 0/20 vì mạng nhận đầu vào khác lúc học, nên mọi mạng nộp được học lại bằng kho mã này. (2) Trên Windows, nes-py 9 không chạy cùng mo-gymnasium 1.3.2; nhóm chuyển sang WSL2 và cố định phiên bản. (3) Trình giả lập chỉ có một ô lưu, cũng là điểm reset, nên mẹo "bắt đầu lại trước chỗ chết" (Mục 6.2) phải giữ cả một trình giả lập cho mỗi điểm; một bài kiểm tra xác nhận RAM khôi phục đúng từng byte.

## 3. Phương pháp chung: PPO và những gì nhóm đổi

### 3.1 PPO

Với tỉ số $\rho_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\text{cũ}}(a_t\mid s_t)$, mục tiêu cắt của PPO [1] và lợi thế GAE [2] là

$$L^{\pi}=-\,\mathbb E_t\!\left[\min\!\big(\rho_t\hat A_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\,\hat A_t\big)\right],\qquad\text{(1)}$$

$$\delta_t=r_t+\gamma(1-d_t)\,V(s_{t+1})-V(s_t),\qquad \hat A_t=\delta_t+\gamma\lambda(1-d_t)(1-c_t)\,\hat A_{t+1},\qquad\text{(2)}$$

với $d_t$ = chết hoặc chạm cờ, $c_t$ = lượt bị cắt (lúc đó $V(s_{t+1})$ lấy từ quan sát cuối). Phép cắt giữ chính sách mới gần chính sách cũ. approxKL đo đúng khoảng cách đó, và là đại lượng nhóm điều khiển ở Mục 3.3.

### 3.2 Phần thưởng và kết thúc lượt (chỉ khi huấn luyện)

Trọng số $\mathbf w=(1,1,2,0,0)$ bỏ thưởng xu và hạ địch, để tác tử chỉ học "tiến sang phải, nhanh, đừng chết". Chạy đều mỗi bước được khoảng 0,33, nên $V\approx\text{0,33}/(1-\gamma)\approx\text{3,3}$, còn chết bị trừ $2\times\text{0,833}=\text{1,67}$; thang này đã nhỏ nên nhóm tắt `normalize_reward`. Cả ba màn dùng hai mẹo trong `if not eval_mode:` là thưởng 2 ở bước chạm cờ (tương đương khoảng 60 điểm ảnh) và cắt lượt sau 200 bước không đạt $x$ mới. Lượt bị cắt là *truncated*, nên (2) vẫn lấy $V$ của trạng thái cuối và tác tử không học sai rằng "đứng yên = chết". Mẹo thứ ba, bắt đầu lại trước chỗ chết, chỉ dùng cho 2-3 (Mục 6.2). $\gamma=\text{0,9}$ của đề được giữ cho 1-1 và 4-1 (Mục 4.1).

### 3.3 Tốc độ học tự chỉnh theo approxKL

Khai triển bậc hai của KL quanh $\theta$ cho

$$\mathrm{KL}(\pi_{\text{cũ}}\Vert\pi_{\text{mới}})\approx\tfrac12\,\Delta\theta^{\top}F\,\Delta\theta,\qquad \Delta\theta\approx\eta\,u\ \ \Rightarrow\ \ \mathrm{KL}\approx S\,\eta^2,\quad S=\tfrac12u^{\top}Fu,\qquad\text{(3)}$$

với $F$ là ma trận thông tin Fisher, $\eta$ là tốc độ học, $u$ là hướng cập nhật của Adam. Đo trên hai lượt cũ, $S$ tăng **8 lần** ở 1-1 và **56 lần** ở 4-1 khi entropy giảm từ 1,49 xuống 0,67 và 0,52: chính sách càng sắc thì cùng một bước $\eta$ càng làm nó đổi nhiều. Lịch $\eta$ giảm tuyến tính nhóm dùng lúc đầu (như `train.py`) vì vậy cho KL chỉ 0,005–0,008 ở 1/5 đầu lượt, thay vì 0,02. Nhóm thay lịch đó bằng một luật theo tinh thần luật phạt KL thích nghi của bài PPO gốc [1, mục 4], áp cho tốc độ học. Bài gốc dùng ngưỡng 1,5 và nhân/chia 2; nhóm dùng $\kappa=\text{1,5}$ cho cả hai, với $\mathrm{KL}^{\star}=\text{0,02}$ và sàn $\eta_{\min}=10^{-5}$:

$$\eta_{k+1}=\min\!\Big(\eta_{\max}\big(1-\tfrac{t}{T}\big),\ \max\!\big(\eta_{\min},\ \eta_k\cdot m_k\big)\Big),\quad m_k=\begin{cases}1/\kappa & \mathrm{KL}_k>\kappa\,\mathrm{KL}^{\star}\\ \kappa & \mathrm{KL}_k<\mathrm{KL}^{\star}/\kappa\\ 1&\text{còn lại}\end{cases}\qquad\text{(4)}$$

Về bản chất, (3)–(4) giữ mỗi lần cập nhật đi một "quãng" cố định $\sqrt{\mathrm{KL}}$ theo thước đo Fisher, giống bước gradient tự nhiên [4] với vùng tin cậy cố định. Trên thực tế, phép cắt $\epsilon=\text{0,15}$ cùng 10 epoch làm KL tự bão hòa quanh 0,023, nên $\eta$ nằm ở trần trong 147/150 lần cập nhật: luật (4) tương đương "trần gấp 2,67 lần tốc độ học cũ, giảm tuyến tính về 0", với KL luôn trong dải an toàn. Giảm trần **về 0** có lợi: để trần cuối ở $10^{-4}$ làm $Y$ giảm 0,039 (sai số chuẩn khoảng 0,05 nếu tính cả độ lệch giữa seed), và tới checkpoint cuối KL vẫn 0,017–0,019, tức chính sách còn đang đổi mạnh.

### 3.4 Hệ số entropy giảm dần

Với điều chuẩn entropy hệ số $c$, chính sách tối ưu cục bộ có dạng $\pi(a)\propto\exp(\hat A(a)/c)$. Một hành động kém hơn $\Delta$ về lợi thế vẫn được chọn với xác suất tương đối $e^{-\Delta/c}$. Khi chấm, hành động được lấy mẫu, nên nếu một lượt có $K$ quyết định then chốt, mỗi quyết định đúng với xác suất $p$, thì

$$P(\text{chạm cờ})\approx p^{K}.\qquad\text{(5)}$$

Mạng 1-1 cũ chọn hành động lớn nhất được 97/100, nhưng lấy mẫu chỉ 89/100. Ở 5-2 tỉ số $\text{0,845}=\text{0,95}^{K}$ cho $K\approx\text{3,3}$. Giảm $c$ tuyến tính từ 0,01 xuống 0,001 làm entropy cuối lượt còn 0,44–0,50 nat (giữ nguyên 0,01 thì là 0,61–0,67) và tăng $Y$ thêm **0,119**, yếu tố mạnh nhất của đợt 2 (Bảng 5).

### 3.5 Thiết lập huấn luyện

| Khóa | Mặc định của đề | 1-1 | 4-1 | 2-3, chặng 1 | 2-3, chặng 2 |
|---|---|---|---|---|---|
| môi trường × bước mỗi đoạn thu | 16 × 256 | 16 × 256 | 16 × 256 | 16 × 128 | 16 × 128 |
| minibatch × epoch | 8 × 4 | 16 × 10 | 16 × 10 | 8 × 10 | 8 × 10 |
| tốc độ học | 2,5e-4 → 0 | (4), trần 4e-4 → 0 | (4), trần 6e-4 → 0 | (4), trần 8e-4 → 0 | (4), trần tính lại: 2e-4 → 0 |
| $\gamma$ / $\lambda$ / $\epsilon$ | 0,9 / 0,95 / 0,2 | 0,9 / 0,95 / 0,15 | 0,9 / 0,95 / 0,15 | 0,9 / 0,95 / 0,15 | **0,95** / 0,95 / 0,15 |
| $c_v$ / `target_kl` | 0,25 / không | 0,5 / 0,03 | 0,5 / 0,03 | 0,5 / 0,03 | 0,5 / 0,03 |
| $c_e$ | 0,01 | 0,01 → 0,001 | 0,01 → 0,001 | 0,01 → 0,001 | tính lại: 0,0033 → 0,001 |
| $\mathbf w$ / thưởng cờ | (1; 1; 2; 0,05; 0,05) / – | (1; 1; 2; 0; 0) / 2 | (1; 1; 2; 0; 0) / 2 | (1; 1; 2; 0; 0) / 2 | **(0,5; 0,5; 1; 0; 0) / 1** |
| chuẩn hóa thưởng / cắt lượt | có / – | không / 200 | không / 200 | không / 200 | không / 200 |
| bắt đầu lại trước chỗ chết | – | – | – | xác suất 0,5 | xác suất 0,5 |
| bước / seed | 5M / 1 | 614.400 / 4 | 819.200 / 1 | 1.843.200 / 1 | +614.400 / 1 |
| bước/giây, thời gian | – | 246, 42 phút | 219, 62 phút | 324, khoảng 1,5 giờ | 264, 38 phút |

: Bảng 4. Cấu hình cuối của từng màn (`configs/group-1-1-fast.yaml`, `group-4-1-fast.yaml`, `group-2-3-fast.yaml`, `group-2-3-fast-cont.yaml`). Các khóa còn lại giống mặc định: `simple`, bỏ khung 4, 4 khung xếp chồng, NOOP 0–30, Adam $\varepsilon=10^{-5}$, cắt gradient 0,5, chuẩn hóa lợi thế.

Máy dùng: AMD Ryzen 5 4600H (6 lõi, 12 luồng), GTX 1650 Ti 4 GB, WSL2. Các lượt nộp chạy 16 tiến trình trình giả lập trên CPU, còn mạng chạy trên GPU; đo trên `train.py` với GPU, khoảng 82% thời gian là trình giả lập. Các lượt cũ và các lượt nhiều màn chạy hoàn toàn trên CPU, ở 112–158 bước/giây.

![Hình 1. Đường cong học của ba mạng nộp theo số bước. Lợi tức, $x$ và tỉ lệ chạm cờ là trung bình 100 lượt huấn luyện gần nhất (2-3 chỉ tính lượt bắt đầu từ đầu màn). Lợi tức chặng 2 của 2-3 được nhân lại 2 để cùng thang. Entropy, approxKL và tỉ lệ cắt được làm trơn trên khoảng 41 nghìn bước. Vạch chấm ở 1,84M là chỗ 2-3 chuyển sang chặng 2.](figures/curves.svg)

**Nhận xét Hình 1.** approxKL leo lên dải 0,02–0,023 sau 50–150 nghìn bước rồi đứng yên: luật (4) và phép cắt cùng giữ "bước đi" của mỗi lần cập nhật; cuối lượt KL rơi về 0 theo trần tốc độ học. Hố KL của 2-3 tại 1,84M là do khi nối tiếp, tốc độ học đã lưu là $\text{8,9}\cdot10^{-7}$; sàn $10^{-5}$ của (4) nâng nó lên, rồi (4) nhân 1,5 mỗi lần cập nhật cho tới khi KL về dải. Tỉ lệ cắt đạt đỉnh 0,36–0,39 rồi giảm theo tốc độ học; entropy giảm từ $\ln 7=\text{1,95}$ xuống 0,44 (1-1), 0,42 (4-1) và 0,25 (2-3). Tỉ lệ chạm cờ lúc học vượt 0,8 ở 385 nghìn bước (1-1) và 504 nghìn bước (4-1), so với 0,78M và 0,86M ở hai lượt cũ. Explained variance của critic tăng từ 0,64 lên 0,86 (1-1) và từ 0,63 lên 0,91 (4-1).

## 4. Màn 1-1

### 4.1 Thí nghiệm chọn cấu hình

Nhóm đổi nhiều yếu tố theo thiết kế giai thừa rút gọn; các yếu tố được chọn từ số đo của chính nhóm (mỗi yếu tố hai mức, dự đoán ghi trước, đo ở 614.400 bước). Đợt 1 (seed 1, $2^{3-1}$ với D = −A·B, nên mỗi hiệu ứng chính bị gộp với một tương tác hai yếu tố): A = luật (4) thay lịch tuyến tính, B = $\gamma$ 0,97 (thưởng × 0,3) thay 0,9, D = 16×256 thay 8×512. Đợt 2 (seed 2, $2^{4-1}$ quanh cấu hình W = A + D): C = $\lambda$ 0,95 thay 1, E = trần cuối $10^{-4}$ thay 0, F = $c_e$ 0,01 → 0,001, G = trần đầu 6e-4 thay 4e-4.

| Yếu tố | A: luật KL | B: $\gamma$ 0,97 | D: 16×256 | C: $\lambda$ 0,95 | E: trần cuối 1e-4 | F: entropy giảm | G: trần 6e-4 |
|---|---|---|---|---|---|---|---|
| Hiệu ứng lên $Y$ | **+0,140** | **−0,510** | +0,045 | +0,009 | −0,039 | **+0,119** | +0,041 |
| Dự đoán trước | dấu đúng | ≈ 0 | $\lvert D\rvert<\text{0,04}$ | +0,03 | +0,04 | +0,025 | +0,015 |

: Bảng 5. Hiệu ứng chính lên $Y$ ở 614.400 bước. Sai số chuẩn: ±0,035 cho A, B, D (đợt 1, 2 lượt so với 2); ±0,016 cho C, E, F, G nếu chỉ tính nhiễu nhị thức (đợt 2, 4 so với 4), khoảng 0,05 nếu tính cả độ lệch giữa các seed.

**Kết luận.** W hơn đối chứng +0,23 ± 0,07 (gộp hai seed). $\gamma=\text{0,97}$ làm hỏng hẳn ($Y$ 0,145): tỉ phần tín hiệu trong gradient tụt từ 15% xuống 4% ở 0,4M bước, vì chân trời dài làm lợi thế nhiễu hơn trong khi 1-1 không có chướng ngại cần nhìn xa (so với 2-3 ở Mục 6.3). Cấu hình chọn C1-E0-F1-G0 có $Y$ 0,960 ở seed 2, lượt tốt nhất trong 8 cấu hình của đợt 2. Ba seed kiểm lại (3, 4, 5) được 0,940, **0,985** và 0,880, trung bình 0,935, cả ba đều vượt ngưỡng. Nhóm nộp seed 4 có $Y$ cao nhất; đây là chọn lọc theo seed nên 198/200 hơi lạc quan, trung bình 0,935 của ba seed kiểm lại là ước lượng ít thiên lệch hơn.

### 4.2 Vì sao đủ ở 614 nghìn bước

Nhóm khớp xác suất chết ở mỗi vùng $z$ theo số lần Mario tới vùng đó $V_z$:

$$d_z(V)=k\,a_z\,(V_z/1000)^{-\alpha_z}.\qquad\text{(6)}$$

Các vùng của 1-1 có $\alpha_z=\text{1,24}$–$\text{1,62}$, tức xác suất chết giảm nhanh hơn $1/V$: muốn giảm một nửa chỉ cần thêm $2^{1/\alpha}\approx$ 1,5–1,75 lần số lần tới. Gộp mọi checkpoint đã vượt 80%, bốn vùng khó mỗi vùng giết 2,9–4,0% số lượt đi tới nó, tích sống sót 0,87. Luật (4) và entropy giảm dần làm cả bốn vùng về gần 0 trong nửa số bước của lượt cũ.

### 4.3 Thất bại

Mạng cũ hỏng 11/100 lượt (Hình 2): hai Goomba ngay sau con Koopa ($x\approx1791$, 3 lượt), nhóm Goomba dưới dãy gạch ($x$ 1978–2025, 3), hố giữa hai cầu thang ($x\approx2470$, 3) và cú nhảy bị dãy gạch thấp chặn ($x\approx2750$, 2). Từ cùng điểm xuất phát, chọn hành động lớn nhất được 97/100, nên phần lớn là lỗi lấy mẫu chứ không thiếu kỹ năng, đúng chỗ entropy giảm dần (Mục 3.4) sửa được. Mạng mới chỉ còn 2/100 lượt hỏng, ở $x=1956$ và $x=2470$.

![Hình 2. Bản đồ từng màn (ghép từ khung hình khi cho Mario bay ngang bằng RAM, chỉ để vẽ) và chỗ chết khi chấm 100 lượt seed 7 của mạng nộp cũ (xám) và mới (màu). Mỗi chấm là một lượt hỏng, xếp chồng theo khoảng 48 điểm ảnh.](figures/deaths.svg)

## 5. Màn thưởng 4-1

Màn 4-1 được **học từ đầu**; học chuyển giao từ 1-1 đã được thử và kém hơn (Mục 7.4). Cấu hình là của 1-1 với trần tốc độ học đầu 6e-4 (yếu tố G) và 819.200 bước, chọn theo đường ngoại suy tỉ lệ hỏng $f(T)=\text{0,17}\cdot2^{-(T-614\mathrm k)/135\mathrm k}\times\text{0,67}$; đường này dự đoán $Y=\text{0,96}$, thực tế 0,98. Lượt này đổi cùng lúc số bước và G nên không tách được từng yếu tố. Tốc độ học nằm ở trần suốt lượt, giảm từ $\text{5,2}\cdot10^{-4}$ xuống $\text{3,9}\cdot10^{-5}$ qua tám đoạn 102 nghìn bước; KL phẳng ở 0,022–0,023 trong năm đoạn giữa là do phép cắt làm KL bão hòa, đúng như ở 1-1 (Mục 3.3).

**Chỗ khó và vì sao cần nhiều bước hơn 1-1.** Vùng quanh ống cây ăn thịt ở $x\approx2050$ và gai do Lakitu ném ($x$ 1984–2272) là chỗ khó nhất; trên 2.500 lượt chấm, đoạn lõi $x$ 2048–2240 giết 4,4% số lượt tới đó. Vùng này có $\alpha_z=\text{0,88}<1$ trong (6): mối nguy đổi chỗ theo từng lượt (Lakitu bay theo Mario), nên mỗi lần tới dạy được ít hơn một cái hố cố định. Ở lượt cũ, vùng này giết 25/94 lượt ở 602 nghìn bước, 11/98 ở 803 nghìn và 3/97 ở 1,0M. Mạng nộp không chết lần nào trong 198 lượt đi qua vùng này; cả 200 lượt chỉ hỏng 4 (hai ở $x=535$, hai ở $x$ 2406–2417).

## 6. Màn 2-3 (ngoài danh sách)

### 6.1 Bản đồ và nút thắt

2-3 là chuỗi cầu nối qua các hố, có cá Cheep Cheep bay vọt lên. Cờ ở $x=3593$, cần khoảng 302 bước. Khớp (6) cho thấy chỗ khó nằm ở:

- đoạn cá ($x$ 1664–2080);
- ba vùng cuối.

Các vùng này có $a_z$ = 10–33% và $\alpha_z$ = 0,66–0,76. Giảm một nửa xác suất chết ở đó cần $2^{1/\text{0,7}}\approx\text{2,7}$ lần số lần tới, so với 1,5–1,75 lần ở 1-1. Ngoại suy (6) cho thấy chỉ tăng số bước thì cần khoảng 6M bước mới tới $Y=\text{0,9}$. Cấu hình 1-1 mang sang chỉ được $Y=\text{0,665}$ ở 1,23M bước. Vì vậy nhóm đổi **chỗ dữ liệu được dùng**, mỗi lần thêm một ý (một ý có thể gồm vài khóa cấu hình đi cùng nhau), như Hình 3.

![Hình 3. Điểm chấm $Y$ và tổng số bước của các lượt 2-3, theo thứ tự chạy. Xanh lam là đường cấu hình chính, xám là các nhánh thử không được chọn, xanh lục là mạng nộp.](figures/runs-2-3.svg)

### 6.2 Ba thay đổi

**B: 2.048 mẫu mỗi lần cập nhật** (16×128, 8 minibatch, trần 8e-4).

- Mỗi mẫu vẫn qua 10 epoch, nhưng điểm tham chiếu của phép cắt được làm mới gấp đôi. Tổng quãng $M=\sum_k\sqrt{\mathrm{KL}_k}$ tăng 2,07 lần.
- Theo lý thuyết độ ồn gradient [5], tỉ phần tín hiệu của một lô $B$ mẫu là $s=1/(1+B_{\text{simple}}/B)$. Với $B_{\text{simple}}\approx23$ nghìn (đo ở 1-1), $s$ giảm từ 0,15 xuống 0,08, nên phần lớn quãng đi thêm là nhiễu.
- $Y$ chỉ tăng 0,665 → 0,705, nhỏ hơn sai số chuẩn 0,046. B không thua và đưa Mario tới các vùng sau sớm hơn, nhưng chưa chắc tốt hơn.

**C: bắt đầu lại ngay trước chỗ vừa chết** (học theo chương trình, chỉ khi huấn luyện; cùng ý với "quay lại rồi khám phá" của Go-Explore [6]).

- Mỗi khi Mario đứng trên nền, cứ 16 bước lưu trạng thái trình giả lập một lần.
- Khi chết, nếu bản lưu cũ 6–48 bước thì giữ trình giả lập đó làm "điểm bắt đầu lại" (tối đa 4 điểm, mỗi điểm dùng 4 lần).
- Khi reset, với xác suất $p=\text{0,5}$ bắt đầu từ một điểm như vậy. Phân phối trạng thái đầu thành

$$\rho'_0=(1-p)\,\rho_0+p\,\rho_{\text{hỏng}}.\qquad\text{(7)}$$

PPO vẫn tối ưu đúng gradient chính sách, nhưng cho một mục tiêu có trọng số nghiêng về các trạng thái khó. Các trạng thái đó nằm trên đường đi từ $\rho_0$, nên cũng chính là các trạng thái mà lúc chấm Mario sẽ gặp. Kết quả:

- số lần tới ba vùng cuối tăng 1,35 lần;
- $Y$ ở checkpoint cuối tăng 0,705 → 0,780 ($z\approx\text{1,7}$). Tuy vậy, trung bình trên 3 hay 10 checkpoint cuối thì C không hơn B (66,7 so với 68,3; 50,2 so với 52,0), và tính theo số lần tới thật, một lần tới từ điểm bắt đầu lại dạy ít hơn một lần tới từ đầu màn;
- chạy 1,84M bước (đổi `total_steps`, kéo dài cả hai lịch) được 0,835, 170/200 trên 10 seed.

Lượt bắt đầu lại không tính vào tỉ lệ chạm cờ lúc học. Đo được: tỉ số lượt bắt đầu lại trên lượt từ đầu ≈ 1 khi kho điểm gần đầy, nên giới hạn thật là xác suất $p$ chứ không phải kích thước kho.

### 6.3 Vì sao nâng $\gamma$ lên 0,95 ở giai đoạn cuối

**Chẩn đoán.** Nhóm chẩn đoán mạng 1,84M như sau: với mỗi lượt hỏng, phát lại đúng các hành động tới $K$ bước trước khi chết, rồi để mạng tự chọn hành động lớn nhất.

- 11/16 lượt hỏng được cứu với $K\le64$; trung vị $K$ nhỏ nhất cứu được là 16.
- Hành động sai thường xảy ra khoảng 12 bước trước khi chết. Trên cả màn, các lần lệch khỏi hành động lớn nhất phần lớn là đổi giữa các tổ hợp nút chạy/nhảy; riêng cặp phải+A+B ↔ phải+A chiếm khoảng một nửa.

Hậu quả 12 bước sau được nhân với $\gamma^{12}$: 0,28 khi $\gamma=\text{0,9}$, nhưng 0,54 khi $\gamma=\text{0,95}$. Chân trời $1/(1-\gamma)$ dài gấp đôi, từ 10 lên 20 bước, nên lợi thế âm của cú bấm sai mà gradient nhìn thấy lớn gần gấp đôi.

**Đo trực tiếp ở hố sau cầu thấp.** Trên mạng 1,84M, nhóm lấy 8 trạng thái trên cầu thấp ($x$ 2409–2469, trước hố ở $x$ 2498–2546), mỗi trạng thái chạy 40 lượt lấy mẫu, rồi so lợi tức giữa nhảy qua và rơi:

| $\gamma$ | Chênh lợi tức (qua − rơi) | Độ lệch chuẩn trong cùng kết cục |
|---|---|---|
| 0,9 | 2,71 | 0,07 |
| 0,95 | 6,39 | 0,38 |
| 0,97 | 9,92 | 0,78 |

: Bảng 6. Lợi tức chiết khấu (tầm 60 bước) ở hố sau cầu thấp, mạng 1,84M, 8 trạng thái × 40 lượt lấy mẫu.

Chênh lệch giữa hai kết cục tăng 2,36 lần khi lên 0,95, nhưng nhiễu của lợi tức cũng tăng. Tính cả các nguồn nhiễu khác trong lô, nhóm ước lượng tỉ số tín hiệu trên nhiễu của gradient chỉ tăng khoảng 1,2–1,6 lần. Lên 0,97, chênh lệch chỉ tăng thêm 1,55 lần trong khi độ lệch chuẩn tăng gấp đôi.

**Giữ thang giá trị.** Vì $V\approx\bar r/(1-\gamma)$, nhóm nhân mọi thưởng (cả thưởng cờ) với $(1-\gamma')/(1-\gamma)=\text{0,5}$, để $V$ và mất mát critic giữ nguyên thang (cùng mục đích với PopArt [7]). Phía actor không đổi, vì lợi thế đã chuẩn hóa bất biến với phép nhân một hằng $c>0$:

$$\frac{c\hat A-\mu(c\hat A)}{\sigma(c\hat A)}=\frac{\hat A-\mu(\hat A)}{\sigma(\hat A)}.$$

Bước này cần thiết vì actor và critic dùng chung một ngưỡng cắt chuẩn gradient. Ở 2-1, đổi $\gamma$ mà không đổi thang làm gradient của critic lớn gấp 22 lần của actor. Sau khi chuyển, explained variance hồi từ 0,09 lên 0,72 rồi 0,94 trong khoảng 90 nghìn bước.

### 6.4 Thí nghiệm so sánh: $\gamma$ 0,95 so với 0,9

- **Giả thuyết.** Nâng $\gamma$ giảm được các lượt hỏng do lấy mẫu, vì cú bấm sai bị phạt rõ hơn trong gradient.
- **Cách làm.** Hai nhánh cùng nối từ checkpoint 1.843.200, cùng thêm 614.400 bước, cùng seed. Lịch tốc độ học và hệ số entropy được tính lại theo tổng bước mới, nên cả hai nhánh cùng "hâm nóng" lại một chút ($c_e$ lên 0,0033, trần tốc độ học 2e-4). Hai nhánh chỉ khác $\gamma$ (kèm hệ số thang thưởng).
- **Dự đoán ghi trước.** $Y=\text{0,88}$ (0,83–0,92) cho $\gamma$ 0,95, và 0,86 cho đối chứng.

| Nhánh nối tiếp | $Y$ | Hỏng do lấy mẫu / tổng hỏng | 10 seed × 20 |
|---|---|---|---|
| $\gamma$ 0,9 (đối chứng) | 0,845 | – | – |
| **$\gamma$ 0,95** | **0,875** | **6/12** (mạng mẹ 1,84M: 11/16) | **179/200** |
| $\gamma$ 0,97 (thưởng × 0,3) | 0,845 | – | – |
| $\gamma$ 0,95 nhưng nối từ 1,23M, tổng 1,84M | 0,84 | – | – |

: Bảng 7. Các nhánh nối tiếp (seed huấn luyện 1).

**Kết luận.**

- Chênh 0,03 so với đối chứng ($z\approx\text{0,9}$) tự nó chưa đủ ý nghĩa thống kê. Phần hỏng do lấy mẫu giảm từ 11/16 ở mạng mẹ 1,84M xuống 6/12, khớp chiều với giả thuyết. Nhưng nhánh đối chứng không được đo phần này, nên mức giảm còn lẫn với tác dụng của 614.400 bước học thêm.
- Trên 10 seed chấm, mạng $\gamma$ 0,95 được 179/200, so với 170/200 của mạng 1,84M và 172/200 của mạng cũ 2,8M.
- Nâng $\gamma$ từ 1,23M cho 0,84, ngang mạng 1,84M giữ 0,9, và xuất hiện chỗ hỏng mới ở $x$ 2907–2922. Cách hiểu của nhóm (một seed, chưa kiểm chứng): chân trời dài giúp mài một chính sách đã có kỹ năng hơn là giúp học kỹ năng mới.
- $\gamma$ 0,97 không hơn đối chứng (cùng 0,845).

### 6.5 Thất bại

| Vùng $x$ | Chướng ngại | Mạng cũ 2,80M | Mạng nộp 2,46M |
|---|---|---|---|
| 1312–1408 | hố | 4/199 | 1/199 |
| 1664–2080 | đoạn cá: nhảy từ bệ xanh thấp lên cầu, cá bay vọt | **14/193** | 6/196 |
| 2304–2592 | hố, phải nhảy từ cầu thấp ($x$ 2409–2469) lên bệ cao hơn 2 ô ($x$ 2498–2546) | 1/179 | **8/190** |
| 2624–3360 | ba hố cuối | 5/178 | 7/182 |

: Bảng 8. Số lượt chết / số lượt đi tới vùng, 200 lượt (seed 7 và 11).

Mạng mới chết ở đoạn cá ít hơn một nửa so với mạng cũ, nhưng lộ ra chỗ yếu ở cú nhảy lên bệ cao (Hình 2). Phép đo ở Mục 6.3, làm trên mạng mẹ 1,84M, cho thấy ở chỗ này kết cục gần như do trạng thái quyết định: bảy trạng thái qua được 38–40/40 lượt, còn trạng thái ở $x=2447$ rơi cả 40/40 lượt. Tức là lỗi kỹ năng lấy đà chứ không phải lỗi lấy mẫu; mạng nộp chưa được đo lại theo cách này.

Hai cách đã cân nhắc rồi loại: làm chính sách sắc hơn (hệ số entropy cuối −0,004, đã chạy) chỉ dồn chỗ chết sang đúng cái hố này; trừ lại thưởng $x$ khi rơi (`PitFallClaw`) chỉ đo ngoại tuyến rồi bỏ, vì thứ tự thưởng giữa nhảy qua và rơi vốn đã đúng ở $\gamma$ 0,9.

## 7. Một mạng học nhiều màn cùng lúc

### 7.1 Cách trộn

Trong `train_joint.py`, môi trường thứ $i$ chơi màn $i \bmod n$. Vì vậy mỗi lần cập nhật đều có dữ liệu của mọi màn. GAE vẫn tính riêng từng môi trường, còn lợi thế được chuẩn hóa chung. Mạng không được báo đang ở màn nào; đầu vào vẫn chỉ là khung hình.

**Hai màn 1-1 + 4-1** (3M bước, CPU, 6 giờ 6 phút).

- Checkpoint 2.904.064 được 99 và 99/100 (seed 7), 20/20 ở cả hai màn với seed 2026.
- Tính theo bước riêng của mỗi màn, tỉ lệ chạm cờ lúc học tới 0,8 ở 0,58M (1-1) và 0,63M (4-1), sớm hơn lượt một màn (0,78M và 0,86M).
- Tuy vậy, ở cùng số bước riêng, lượt chung còn ở đầu lịch tốc độ học, tức tốc độ học cao hơn. Hai hiệu ứng này không tách được, nên nhóm không kết luận rằng học chung giúp học nhanh hơn.

### 7.2 Tám màn với phân bước theo tỉ lệ trượt

Lượt 10M bước (khoảng 18,6 giờ trên CPU) học tám màn 1-1, 2-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, chia làm hai giai đoạn:

- 2M bước đầu chia đều, mỗi màn 250.368 bước;
- sau đó mỗi môi trường bốc màn ở mỗi lần reset, sao cho phần bước của màn $i$ là

$$s_i=\phi+(1-n\phi)\,\frac{1-f_i}{\sum_j(1-f_j)},\qquad \phi=\text{0,06},\ \ s_i\le\text{0,30},\qquad\text{(8)}$$

với $f_i$ là tỉ lệ chạm cờ lúc học của 100 lượt gần nhất.

| Màn | 1-1 | 2-1 | 3-1 | 3-2 | 4-1 | 5-1 | 5-2 | 6-1 |
|---|---|---|---|---|---|---|---|---|
| Bước riêng (nghìn) | 955 | 2.040 | 1.244 | 1.000 | 946 | 1.312 | 1.525 | 976 |
| Chạm cờ, 200 lượt | 97,5% | **3,5%** | 98,5% | 97,0% | 99,5% | 89,5% | 75,0% | 99,0% |
| Seed 2026 | 19/20 | 3/20 | 20/20 | 20/20 | 20/20 | 16/20 | 18/20 | 20/20 |

: Bảng 9. Mạng tám màn ở checkpoint cuối 9.998.336.

Mạng vượt ngưỡng ở 6/8 màn. Riêng 4-1 đạt 99,5% với 946 nghìn bước riêng, cao hơn mạng một màn cũ (96/100 với 1,2M bước); hai lượt khác nhau ở nhiều chỗ nên đây chỉ là quan sát. Hai màn trượt:

- **5-2** có thật ra khoảng 74% (378/510 lượt), nên 18/20 ở seed 2026 là may.
- **2-1** chỉ 3,5%, dù được nhiều bước nhất.

**Vì sao (8) thất bại ở 2-1.** Bài toán chia $S$ bước để tối đa $\sum_i f_i(s_i)$ có điều kiện tối ưu là đạo hàm biên bằng nhau: $f_i'(s_i)=$ hằng. Với đường học dạng logistic,

$$f'=\tfrac1w\,f\,(1-f/A),$$

bằng 0 ở **cả hai đầu**. Trọng số $1-f$ của (8) vì vậy dồn bước vào đúng màn đang kẹt, nơi $f'\approx0$. Trong 2,5M bước cuối, 2-1 nhận 29% số bước với độ dốc −0,3 điểm mỗi 100 nghìn bước. Trong khi đó 6-1 nhận 9% với độ dốc +15,8 điểm. Trọng số đúng hơn phải tỉ lệ với $f(1-f)$ hoặc với độ dốc tiến bộ, như Prioritized Level Replay [8].

**Nhiễu gradient.** Quy mô nhiễu của gradient actor $B_{\text{simple}}$ đo ở 1-1 đã là 17–23 nghìn mẫu; ở 6,3M và 10M bước của lượt tám màn nó lớn hơn 33 nghìn (không đo được chính xác), trong khi mỗi lần cập nhật chỉ có 4.096 mẫu. Ở hai mốc đó, tỉ phần tín hiệu gần 0 và cosin giữa các đoạn thu liên tiếp khoảng −0,01. Điều này giải thích các dao động lớn giữa các checkpoint (2-1 tụt từ 42/100 ở 9,0M xuống 5/100 ở 9,9M), và vì sao giảm tốc độ học về 0 là cách ổn định kết quả.

### 7.3 Thí nghiệm có đối chứng ở bức tường của 2-1

Ở 2-1, Mario kẹt trước bức tường có lò xo tại $x=3026$.

- **Giả thuyết.** Mẹo cắt lượt sau 200 bước không tiến đã cắt mất đúng những lần thoát: ở checkpoint 6,3M, 6/8 lần thoát cần đứng hơn 200 bước.
- **Cách làm.** Hai nhánh nối từ checkpoint 6.303.744, cùng học riêng 2-1 thêm 1.495.040 bước, chỉ khác ngưỡng cắt (200 hoặc 2000). Mỗi nhánh chạy 2 seed.
- **Kết quả.**
  - Seed 1: ngưỡng 200 được 83/200, ngưỡng 2000 được 18/200.
  - Seed 2: 83/200 so với 64/200.
  - Giả thuyết bị **bác bỏ**: cắt lượt không làm hại, còn mức chênh thì không ổn định giữa các seed.

Biến làm khác biệt lại là $\gamma$. Giá trị của việc đã qua tường, nhìn từ $D$ = 5/10/15/20 bước trước, là 1,97/1,16/0,69/0,41 khi $\gamma=\text{0,9}$, so với 9,5/8,2/7,0/6,0 khi $\gamma=\text{0,97}$. Với $\gamma=\text{0,97}$, nhánh cắt 200 được 149/200 (seed 2: 147/200). Đổi lại, các mạng chuyên 2-1 này quên gần hết bảy màn kia: trung bình 71,9% còn 3–15%.

### 7.4 Học chuyển giao 1-1 → 4-1 và khả năng tổng quát

- **Chuyển giao.** Khởi tạo 4-1 từ checkpoint 1-1 cho khởi đầu nhanh hơn: sau 100 nghìn bước, $x$ trung bình là 2065 so với 876. Nhưng mạng không về đích tốt hơn: 81/100 so với 96/100 khi học từ đầu. Mạng cũng quên 1-1 (19/20 còn 0–2/20 sau 200 nghìn bước). Hai lượt khác nhau ở bốn chỗ nên đây không phải so sánh một biến. Nhóm chọn học 4-1 từ đầu.
- **Tổng quát.** Trên 24 màn chưa học, mạng tám màn được 0/480. Trung bình mạng đi được 13,5% chiều dài màn, ngang mạng hai màn (13,0%) và các mạng một màn (14,3–16,2%). Mạng **thuộc đường** từng màn chứ chưa học được kỹ năng chung.

## 8. Kết luận và hạn chế

Ba ý toán học giải thích phần lớn kết quả:

- **Giữ bước cập nhật trong dải KL an toàn** (3)–(4), rồi giảm về 0. Độ nhạy $S$ tăng 8–56 lần trong một lượt, nên lịch tốc độ học tuyến tính cũ đi quá chậm ở đầu; nâng trần lên 2,67 lần mà KL vẫn bị phép cắt giữ quanh 0,02 là thay đổi lớn nhất ở 1-1 (+0,140).
- **Khớp chính sách với cách chấm.** Khi chấm, hành động được lấy mẫu và điểm xấp xỉ $p^K$ (5), nên giảm entropy ở cuối lượt là yếu tố mạnh nhất của đợt tinh chỉnh thứ hai (+0,119).
- **Đưa dữ liệu tới chỗ khó và đúng tầm nhìn.** Với các vùng có $\alpha<1$ ở 2-3, bắt đầu lại trước chỗ chết tăng số lần tới chỗ khó (7). $\gamma$ 0,95 với thưởng nhân 0,5 làm cú bấm sai 12 bước trước khi chết có trọng số lớn gần gấp đôi trong lợi thế (ước lượng tỉ số tín hiệu trên nhiễu chỉ tăng 1,2–1,6 lần), mà không làm lệch thang của critic.

**Hạn chế.**

- 4-1 và mọi lượt 2-3 chỉ có một seed huấn luyện.
- Mạng 1-1 là seed tốt nhất trong 4 seed.
- Ở 2-3, cả bắt đầu lại trước chỗ chết ($z\approx\text{1,7}$) lẫn $\gamma$ 0,95 ($z\approx\text{0,9}$) đều chưa có ý nghĩa thống kê khi đứng riêng.
- Luật phân bước (8) không có lượt đối chứng.
- Một bài kiểm tra so khớp từng số của nhóm còn lệch, chưa rõ nguyên nhân (Mục 2).
- Mạng chưa tổng quát sang màn mới.

## 9. Phân công

| Thành viên | Đóng góp |
|---|---|
| [Họ tên 1] | [nhóm điền] |
| [Họ tên 2] | [nhóm điền] |
| [Họ tên 3] | [nhóm điền] |
| [Họ tên 4] | [nhóm điền] |

: Bảng 10. Phân công trong nhóm.

## Tài liệu tham khảo

1. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017.
2. J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016.
3. V. Mnih và cộng sự. *Human-level control through deep reinforcement learning*. Nature 518, 2015.
4. S. Kakade. *A Natural Policy Gradient*. NIPS 2001.
5. S. McCandlish, J. Kaplan, D. Amodei, OpenAI Dota Team. *An Empirical Model of Large-Batch Training*. arXiv:1812.06162, 2018.
6. A. Ecoffet, J. Huizinga, J. Lehman, K. Stanley, J. Clune. *First return, then explore*. Nature 590, 2021.
7. H. van Hasselt, A. Guez, M. Hessel, V. Mnih, D. Silver. *Learning values across many orders of magnitude*. NIPS 2016.
8. M. Jiang, E. Grefenstette, T. Rocktäschel. *Prioritized Level Replay*. ICML 2021.
