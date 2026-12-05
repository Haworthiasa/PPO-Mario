# Một mạng, nhiều màn nhất có thể

Ghi 29/11/2026. Dũng giao: nghiên cứu xem nên thay 2-1 bằng màn khác hay làm gì khác, dựa trên phân tích, toán và kinh nghiệm đã có, kèm vài phép chạy thử nhỏ; mục tiêu là **một mạng chạy được nhiều màn nhất có thể**. Phần này không thuộc phần chấm điểm của đề, chỉ để mở rộng mục 7 của báo cáo.

Quy ước như các báo cáo màn: **bước riêng** của một màn là số bước tác tử chơi màn đó; **chi phí** $c_i$ của màn $i$ là số bước riêng tới khi tỉ lệ chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) vượt 0,8.

## 1. Mạng 8 màn tốn bước vào đâu

Số liệu của `runs/8-levels/from-scratch-10m` (10M bước, γ 0,9, luật chia bước (8) của báo cáo):

| Màn | 1-1 | 6-1 | 4-1 | 3-2 | 3-1 | 5-1 | 5-2 | 2-1 |
|---|---|---|---|---|---|---|---|---|
| Chi phí $c_i$ (bước riêng) | 353k | 436k | 517k | 523k | 1.047k | 1.173k | 1.511k | chưa tới |
| Bước riêng cả lượt | 955k | 976k | 946k | 1.000k | 1.244k | 1.312k | 1.525k | 2.040k |

- **2-1 ăn 2,04M bước (20%)**; phần của nó tăng từ 12% lên 30% ở triệu bước cuối, đúng lúc ba màn chậm 3-1, 5-1, 5-2 đang lên (chúng chỉ nhận 15–17%).
- **Bốn màn đã thạo nhận thêm 2,05M bước** sau khi vượt 0,8, vì luật (8) giữ sàn 6% cho cả tám màn (48% ngân sách cố định).
- **2-1 làm loãng tín hiệu của các màn khác** (`experiments/level_gradients.py`, 6 đoạn thu mỗi checkpoint, kết quả ở `runs/8-levels/from-scratch-10m/eval/level-gradients/`). Lợi thế được chuẩn hóa chung cả lô, nên màn có lợi thế dao động mạnh nhất đặt thang:

| Checkpoint | Phần bước của 2-1 | Phần nhiễu gradient chính sách | Phần phương sai lợi thế | Lợi thế các màn khác lớn lên nếu bỏ 2-1 |
|---|---|---|---|---|
| 3,0M | 18% | 22% | 20% | ×1,12 |
| 6,3M | 25% | 43% | 35% | ×1,24 |
| 9,0M | 30% | 62% | 61% | ×1,60 |
| 10,0M | 34% | 22% | 31% | ×1,20 |

  Hướng gradient (2-1 có kéo ngược các màn khác không) chưa đo được: tín hiệu chính sách của cả đoạn thu nhỏ hơn nhiễu ở cả bốn checkpoint.
- **Phát lại luật chia bước** trên đường học thật (giả định mỗi màn tiến theo số bước riêng của nó; luật cũ phát lại ra đúng 9,92M như lượt thật): bỏ 2-1 còn 7,42M; bỏ 2-1 và chia theo khoảng cách tới đích $\max(0, 0{,}9 - f_i)$ với sàn 3% còn 6,41M; giới hạn dưới $\sum c_i$ = 5,56M.
- **2-1 không phải không học được.** x trung bình tăng 1414 → 2790; ở checkpoint cuối 75/100 lượt tới bức tường x = 3026 rồi đứng tới hết giờ. Với γ 0,9, giá trị của việc qua tường nhìn từ 20 bước trước chỉ còn 0,41 (γ 0,97: 6,0). Nhánh chỉ học 2-1 với γ 0,97 (nối từ 6,3M) cần thêm khoảng 0,5M bước riêng để được 17/100, 1,0M để được 62/100, 1,5M để được 78/100 (`docs/reports/report-2-1.md`, Mục 4).

## 2. Toán của việc chọn màn

**Bài toán.** Với ngân sách $S$ bước và chi phí $c_i$, chọn tập màn $A$ lớn nhất sao cho

$$\sum_{i\in A} c_i \;+\; \phi\,|A|\,S_{\text{sau}} \;\le\; S,$$

trong đó $\phi$ là phần bước giữ cho mỗi màn đã thạo (chống quên) và $S_{\text{sau}}$ là phần ngân sách sau khi màn đó thạo. Muốn **nhiều màn nhất** (không phải tổng điểm) thì đây là bài cái túi đếm số phần tử: cách tham lam "lấy màn rẻ trước" là tối ưu. Vậy câu hỏi "thay 2-1 hay không" chỉ là: chi phí còn lại của 2-1 có nằm trong nhóm rẻ nhất không.

**Chi phí của 2-1.** Từ nhánh γ 0,97: khoảng 1,0–1,5M bước riêng nữa để tới 62–78%, và chưa lượt nào tới 0,8. Bốn màn rẻ nhất của lượt 8 màn chỉ tốn 0,35–0,52M. Nếu có màn mới tốn dưới khoảng 1M thì 2-1 xếp sau nó.

**Đoán chi phí từ tiến độ sớm.** Ở lượt 8 màn, độ dài đi được $q$ (x trung bình chia x của cờ) khi màn vừa có 150 nghìn bước riêng dự đoán chi phí rất sát (7 màn đã thạo, tương quan −0,95):

$$\ln c \;=\; 15{,}30 \;-\; 3{,}96\,q_{150}\qquad (q_{150}=0{,}3 \to 1{,}35\text{M};\ 0{,}4 \to 0{,}91\text{M};\ 0{,}5 \to 0{,}61\text{M};\ 0{,}6 \to 0{,}41\text{M}).$$

Luật này có hai chỗ mù: (a) màn có **một vật cản cần tầm nhìn dài** đặt muộn (2-1 có $q_{150} = 0{,}34$, luật đoán 1,2M, thật thì không bao giờ tới với γ 0,9); (b) màn có vùng **α < 1** (tình huống đổi theo lượt, như đoạn cá của 2-3), nơi mỗi lần tới vùng dạy được ít (luật chết theo số lần tới vùng, `docs/optimize-1-1.md`, Mục 22). Phép thử đưa 2-3 vào chính để đo độ lệch (b): chi phí một màn của 2-3 đã biết là khoảng 2M (Mục 22.5 của tài liệu đó).

**Một γ cho nhiều màn.** Mạng chỉ có một critic, nên γ phải chung. Các chỗ kẹt đã phân tích đều cần tầm nhìn dài hơn 10 bước: bức tường 2-1 (γ 0,97), hố của 2-3 (γ 0,95 tốt hơn 0,9), cú nhảy đầu của 1-3 (cần γ > 0,94). Đổi γ mà giữ thang giá trị: nhân thưởng với $(1-\gamma')/(1-\gamma) = 0{,}3$, nên với thưởng không đổi $V = r/(1-\gamma)$ giữ nguyên; lợi thế được chuẩn hóa nên bất biến theo thang (ý của PopArt). Giữ độ nhiễu của lợi thế: chọn λ 0,95, khi đó $\gamma\lambda = 0{,}9215$, gần $0{,}9\cdot1{,}0$ của mạng 8 màn; chỉ critic nhìn xa hơn (33 bước thay vì 10).

## 3. Bản đồ các màn ứng viên

Bản đồ vẽ bằng `fly_map` của `experiments/level_map.py`. "Mạng 8 màn dừng ở" là x cuối của 20 lượt chấm (seed 2026) khi chưa học màn đó (`runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/`).

| Nhóm | Màn | x cờ | Đặc điểm (từ bản đồ) | Mạng 8 màn dừng ở | Đánh giá |
|---|---|---|---|---|---|
| Mặt đất | **7-1** | 2857 | súng đạn Bill, rùa bay, một hố, một Búa Bro gần bậc thang cuối | 320–447 (19/20) | rẻ nhất trong nhóm; giống 5-1 |
| Mặt đất | **6-2** | 3449 | khoảng 20 ống có cây ăn thịt, ba hố, bậc thang cuối | 256–319 (12/20) | ống cây ăn thịt là vùng α 0,88 của 4-1: trung bình |
| Mặt đất | **8-1** | 6009 | dài gần gấp đôi; hố, Goomba, rùa bay, cây ăn thịt | 320–383 (10/20), xa nhất 1216 | đắt vì dài |
| Mặt đất | 8-2 | 3449 | Lakitu ném gai, nhiều hố, súng đạn, cột cao trước cờ | 320–383 (14/20) | khó; để sau |
| Mặt đất | 8-3 | 3417 | nhiều Búa Bro (ném búa ngẫu nhiên), súng đạn, hố | 512–575 (11/20) | khó; để sau |
| Cầu và cá | **2-3** | 3593 | cá bay, cầu, hố; đã học một màn với chi phí khoảng 2M | 128–191 (17/20) | đắt nhưng biết là học được; dùng để kiểm luật |
| Cầu và cá | 7-3 | 3593 | như 2-3, thêm rùa trên cầu | 128–191 (13/20) | đắt hơn 2-3; để sau |
| Lâu đài | **1-4** | 2244 | ngắn; hố dung nham, thanh lửa quay, Bowser ở cuối | 192–255 (20/20): hố dung nham đầu tiên | chưa biết; đại diện cho nhóm 5 lâu đài |
| Lâu đài | **3-4** | 2244 | ngắn; dung nham có lửa nhảy, nhiều thanh lửa, Bowser | 256–447 | chưa biết; lâu đài thứ hai để thấy cả nhóm |
| Lâu đài | 2-4, 5-4, 6-4 | 2244 | 2-4 có bệ nâng trên dung nham | 192–347 | chờ kết quả 1-4, 3-4 |
| Bục nấm | 1-3, 3-3, 4-3, 5-3, 6-3 | 2409–2665 | bệ nấm cao, bệ di động, hố rộng | 384–475 | **bỏ**: 1-3 cho 0/1.800 lượt sau hai lượt, là bài toán khám phá (chuỗi đúng ≤ 1,5% mỗi lượt, PPO không kịp khuếch đại; Mục 20 của `docs/optimize-1-1.md`) |
| Dưới nước, ống | 1-2, 2-2, 4-2, 7-2 | – | kết thúc bằng ống, không đo được x của cờ | – | bỏ |
| Mê cung | 4-4, 7-4, 8-4 | – | phải đi đúng đường, không thì quay lại | – | bỏ |

## 4. Phép thử 1: γ 0,97, 8 màn cũ và 6 màn mới (ghi trước khi chạy)

**Câu hỏi.**
1. Đổi γ sang 0,97 có làm mạng quên 6 màn đã thạo không?
2. Chi phí của từng màn mới là bao nhiêu (đoán bằng luật $q_{150}$)?
3. 2-1 với γ 0,97 trong lúc học chung có đi lên không?

**Cách làm.** Nối từ checkpoint cuối 9.998.336 của mạng 8 màn (học chuyển giao từ checkpoint của nhóm, đề bài Mục 3.4), học 14 màn trong 1.505.280 bước (420 lần cập nhật), GPU, seed 1. Cấu hình `configs/group-more-levels-cont.yaml`; chạy bằng `bash experiments/start_more_levels.sh probe1`, kèm script canh máy (`experiments/watchdog.sh`: tạm dừng khi GPU ≥ 87 °C hoặc máy chạy pin). Thư mục `runs/more-levels/probe1-gamma97`. Chỉ chấm checkpoint cuối: mỗi màn 100 lượt seed 7 và 100 lượt seed 11.

**Thông số và lý do.**

| Thông số | Giá trị | Vì sao |
|---|---|---|
| Màn | 8 cũ + 1-4, 2-3, 3-4, 6-2, 7-1, 8-1 | ba nhóm chưa biết (mặt đất, lâu đài, dài) và 2-3 để kiểm luật; bỏ nhóm bục nấm theo bài học 1-3 |
| γ, λ | 0,97, 0,95 | Mục 2: critic nhìn 33 bước, lợi thế vẫn nhìn khoảng như cũ ($\gamma\lambda$ 0,92) |
| Thưởng | × 0,3 (trọng số [0,3; 0,3; 0,6], thưởng cờ 0,6) | giữ thang giá trị của mạng đã học với γ 0,9 |
| Môi trường × bước | 14 × 256 = 3.584 mẫu mỗi lần cập nhật, 14 minibatch 256 mẫu, 10 epoch | số môi trường phải chia hết cho số màn; mỗi minibatch 256 mẫu như mọi lượt trước |
| Tốc độ học | luật KL (mục tiêu 0,02), trần thật 4,0e-4 giảm tuyến tính về 0 | như công thức 1-1/4-1; luật KL tự khởi động từ tốc độ học gần 0 đã lưu (khoảng 10 lần cập nhật) |
| Entropy | 0,010 → 0,001 trong phép thử | cần khám phá ở màn mới, rồi giảm để chấm (lấy mẫu) tốt; điểm $\approx p^K$ |
| Chia bước | luật (8) với sàn 3%, trần 15% | màn đã thạo nhận khoảng 3,3% (khoảng 50 nghìn bước riêng); 6 màn mới và 2-1 khoảng 10% (khoảng 150 nghìn bước riêng mỗi màn, đúng mốc của luật $q_{150}$); màn nào bị quên thì tỉ lệ trượt tăng và tự nhận thêm bước |
| Ghi lượt | `episodes.csv` (mới: mọi lượt, có cột màn) | để đếm số lần tới từng vùng của từng màn |

**Dự đoán ghi trước** ($c$ đoán bằng luật $q_{150}$, khi mỗi màn mới vừa có 150 nghìn bước riêng):

| Màn | $q_{150}$ dự đoán | $c$ đoán | Ghi chú |
|---|---|---|---|
| 7-1 | 0,40–0,55 | 0,5–0,9M | rẻ nhất |
| 6-2 | 0,30–0,45 | 0,7–1,35M | |
| 1-4 | 0,25–0,50 | 0,6–1,65M | không chắc nhất (Bowser) |
| 3-4 | 0,25–0,45 | 0,7–1,65M | |
| 8-1 | 0,20–0,30 | 1,35–2,0M | |
| 2-3 | 0,35–0,50 | luật đoán 0,6–1,1M | chi phí thật đã biết khoảng 2M, nên dự đoán luật sẽ **thấp hơn thật khoảng 2 lần** ở 2-3 |
| 2-1 | – | – | chạm cờ lúc học ≤ 10% ở cuối phép thử (nhánh γ 0,97 cần 500 nghìn bước riêng mới được 17/100) |
| 6 màn đã thạo | – | – | chấm 200 lượt mỗi màn: trung bình ≥ 0,85, không màn nào dưới 0,70 |
| 5-2 | – | – | 0,75–0,85 (từ khoảng 0,74) |

Tốc độ khoảng 240 bước/giây: huấn luyện khoảng 1 giờ 45 phút, chấm 28 lần khoảng 30–40 phút.

**Cách đọc (chốt trước).**
1. **γ 0,97 dùng được cho mạng nhiều màn** nếu 6 màn đã thạo đạt trung bình ≥ 0,85 và không màn nào dưới 0,70 (seed 7 + 11). Nếu không, phép thử 2 là cùng cấu hình với γ 0,9 (thưởng gốc) để tách phần quên do γ khỏi phần quên do học màn mới.
2. **Chi phí từng màn mới** = luật $q_{150}$, nhân với hệ số sửa $c_{\text{thật}}/c_{\text{luật}}$ đo ở 2-3. Xếp các màn theo chi phí; tập màn cuối lấy tham lam theo ngân sách Dũng chọn.
3. **2-1** chỉ giữ nếu phép thử cho thấy nó lên nhanh hơn nhánh γ 0,97 trước đây (ví dụ ≥ 20% chạm cờ lúc học ở cuối). Không thì nó xếp sau mọi màn có chi phí dưới khoảng 1M.
4. Màn nào có $q$ gần như không tăng trong cả phép thử thì bỏ khỏi lượt sau, để nó không lặp lại chuyện của 2-1.

## 5. Kết quả phép thử 1 (29/11/2026)

Phép thử này nối tiếp checkpoint 9.998.336 nên tổng bước lên 11.503.616, quá trần 10M của nhóm (Mục 6). Vì vậy nó chỉ là phép đo; số bước của nó ghi riêng, mạng của nó không phải mạng kết quả.

Chạy 14:35–16:07 (giờ WSL, UTC), 1.505.280 bước, 262 bước/giây ở cuối. GPU 54–69 °C, cắm sạc suốt lượt, script canh máy không phải dừng lần nào. `bash experiments/check_rules.sh` không báo sai. Lần chấm đầu bị nghẽn luồng CPU (torch mặc định 12 luồng mỗi tiến trình, 6 tiến trình làm tải CPU lên 34), nên đã dừng và chấm lại với mỗi lần chấm một luồng, 8 lần song song; mỗi đợt mất khoảng 7 phút. Bảng do `python experiments/probe_report.py runs/more-levels/probe1-gamma97` in ra; đường học theo bước riêng và tỉ lệ chết theo vùng lấy từ `episodes.csv`.

**Bảng so sánh.** "Chấm" là checkpoint cuối 11.503.616: 100 lượt seed 7 + 100 lượt seed 11. "Trước" là mạng xuất phát 9.998.336 (màn cũ: 200 lượt cùng seed; màn mới: 20 lượt seed 2026 ở `unseen-levels/`).

| Màn | Bước riêng | Chấm (7 + 11) | Trước | Chạm cờ lúc học, cuối | Dự đoán ghi trước | Đúng? |
|---|---|---|---|---|---|---|
| 1-1 | 57k | 190/200 (96 + 94) | 195/200 | 0,93 | 6 màn đã thạo: trung bình ≥ 0,85, không màn nào dưới 0,70 | **đúng**: trung bình 1.089/1.200 = 0,91 (trước 0,97), thấp nhất 5-1 0,745 |
| 3-1 | 65k | 189/200 | 197/200 | 0,84 | | |
| 3-2 | 57k | 186/200 | 194/200 | 0,94 | | |
| 4-1 | 59k | 181/200 | 199/200 | 0,89 | | |
| 5-1 | 82k | 149/200 (74 + 75) | 179/200 | 0,64 | | |
| 6-1 | 53k | 194/200 | 198/200 | 0,89 | | |
| 5-2 | 89k | 110/200 (57 + 53) | 150/200 | 0,58 | 0,75–0,85 | **sai**: tụt 20 điểm |
| **2-1** | 137k | **79/200** (34 + 45) | 7/200 | 0,20 (150k bước cuối: 0,24) | lúc học ≤ 10% | **sai, tốt hơn nhiều** |
| **1-4** | 139k | **91/200** (42 + 49) | 0/20 (x 232) | 0,33 | $q_{150}$ 0,25–0,50 | **sai, tốt hơn**: $q$ 0,83 ở 139k |
| 7-1 | 153k | 5/200 (x 1.482) | 0/20 (x 409) | 0,02 | $q_{150}$ 0,40–0,55 | đúng: 0,51 |
| 2-3 | 154k | 0/200 (x 1.958) | 0/20 (x 259) | 0 | $q_{150}$ 0,35–0,50; luật thấp hơn thật khoảng 2 lần | $q_{150}$ 0,52; luật 0,56M so với 2M thật: **thấp hơn 3,6 lần** |
| 6-2 | 159k | 0/200 (x 1.462) | 0/20 (x 356) | 0 | $q_{150}$ 0,30–0,45 | đúng: 0,40 |
| 8-1 | 153k | 0/200 (x 2.395) | 0/20 (x 450) | 0 | $q_{150}$ 0,20–0,30 | cao hơn: 0,36 |
| 3-4 | 148k | 0/200 (x 965) | 0/20 (x 358) | 0 | $q_{150}$ 0,25–0,45 | đúng ($q$ 0,39), nhưng có tường (dưới đây) |

**Đường học theo bước riêng** ($q$ / tỉ lệ chạm cờ lúc học, mỗi ô 25 nghìn bước riêng):

| Màn | 0–25k | 50–75k | 100–125k | 125–150k | Dốc $q$ ở nửa sau |
|---|---|---|---|---|---|
| 1-4 | 0,32 / 0 | 0,78 / 0,24 | 0,86 / 0,41 | 0,83 / 0,35 | +0,57 mỗi 100k |
| 2-1 | 0,76 / 0,04 | 0,74 / 0,13 | 0,73 / 0,15 | 0,70 / 0,23 | (q không đổi; tỉ lệ qua tường tăng) |
| 7-1 | 0,33 / 0 | 0,43 / 0,01 | 0,49 / 0,02 | 0,49 / 0,01 | +0,07 |
| 2-3 | 0,25 / 0 | 0,42 / 0 | 0,50 / 0 | 0,54 / 0 | +0,12 |
| 8-1 | 0,14 / 0 | 0,23 / 0 | 0,27 / 0 | 0,36 / 0 | +0,13 |
| 6-2 | 0,22 / 0 | 0,33 / 0 | 0,37 / 0 | 0,40 / 0 | +0,04 |
| 3-4 | 0,27 / 0 | 0,39 / 0 | 0,51 / 0 | 0,38 / 0 | −0,10 |

**Vùng chết lúc học** (tỉ lệ chết $d_z$ = số lượt chết trong vùng 256 px / số lượt tới vùng; 1/3 đầu → 1/3 cuối của phép thử; số lượt tới vùng ở 1/3 cuối trong ngoặc):

| Màn | Tích $\prod(1-d_z)$ | Vùng nguy nhất | Trên bản đồ |
|---|---|---|---|
| 1-4 | 0,03 → 0,38 | 1792: 0,39 → 0,30 (164); 2048: 0,59 → 0,25 (115) | thanh lửa quay, rồi Bowser trên cầu; cả hai đang giảm nhanh |
| 2-1 | 0,03 → 0,17 | 2816: 0,94 → **0,61** (61); 1024: 0,02 → 0,15 | bức tường x ≈ 3026 bắt đầu qua được; vùng 1024 tăng chết (bị quên một phần) |
| 7-1 | 0 → 0,02 | 1280: 0,40 → 0,34 (178); 2048: 0,76 → 0,64 (59); 2560: 0,80 → 0,59 (17) | súng đạn Bill, hố, cây ăn thịt, rùa bay; nhiều vùng vừa khó, vùng nào cũng đang giảm |
| 6-2 | 0 → 0 | 1280: 0,88 → 0,71 (162); 1792: 0,75 → 0,67 | dãy ống có cây ăn thịt (cột ống cao ở x ≈ 1400) |
| 8-1 | 0 → 0 | 2048: 0,49 → 0,33 (102); 2560: 0,69 → 0,41 (49); 3584: 1,00 (23) | màn dài, mới thấy nửa đầu |
| 2-3 | 0 → 0 | 2304: 0,80 → 0,59 (96); 2560: 1,00 → 0,67 (39) | đoạn hố và bục cao sau đoạn cá bay (theo tên vùng của `docs/reports/report-2-3.md`) |
| **3-4** | 0 → 0 | **1536: 1,00 → 1,00 (229 lượt tới, không lượt nào qua)**; 256: 0,61 → 0,50 | ba hố dung nham có lửa nhảy lên, cầu hẹp giữa các hố; là một bức tường như 2-1 |

**Màn cũ bị quên lúc nào.** Tỉ lệ chạm cờ lúc học theo từng 150 nghìn bước của phép thử:

| Màn | 0–150k | 300–450k | 450–600k | 900–1.050k | 1.350–1.500k |
|---|---|---|---|---|---|
| 5-1 | 0,93 | 0,50 | 0,53 | 0,70 | 0,68 |
| 3-2 | 0,96 | 0,81 | 0,70 | 0,93 | 0,96 |
| 4-1 | 1,00 | 0,94 | 0,73 | 0,86 | 0,82 |
| 5-2 | 0,58 | 0,54 | 0,53 | 0,44 | 0,66 |

Explained variance của critic là 0,52 ở lần cập nhật đầu (critic chưa quen γ 0,97) và lên 0,88 sau 5 lần cập nhật. Các màn cũ thì tụt dần trong 300–600 nghìn bước đầu rồi lên lại, trừ 5-1 (chỉ hồi về khoảng 0,68) và 5-2. Critic quen γ mới nhanh hơn nhiều so với khoảng thời gian tụt, nên nguyên nhân chính có lẽ là sáu màn mới cùng chen vào (mỗi màn khoảng 10% số bước, tín hiệu học lớn và nhiễu), chứ không phải bản thân γ. Phép thử không tách được hai nguyên nhân: luật đọc 1 đạt nên không chạy đối chứng γ 0,9.

**Đọc theo luật đã chốt.**
1. **γ 0,97 dùng được** (0,91 trung bình, thấp nhất 0,745). Phải trả giá: sáu màn cũ mất 6 điểm, 5-2 mất 20 điểm, 5-1 mất 15 điểm.
2. **Chi phí từng màn mới.** Hệ số sửa đo ở 2-3 là 2,0M / 0,56M = 3,57, lớn hơn mức khoảng 2 đã đoán. Đem một hệ số đo ở 2-3 (màn có vùng α < 1) nhân cho mọi màn là bi quan; vì thế thêm cách thứ hai: kéo dài luật chết theo số lần tới vùng với α ≈ 1–1,4 ($-\ln\prod(1-d_z)$ phải giảm về 0,22, tức tới 0,8):

   | Màn | Luật × 3,57 (tổng bước riêng tới 0,8) | Kéo dài theo vùng chết | Đánh giá |
   |---|---|---|---|
   | 1-4 | 0,59M | 0,4–0,6M | **rẻ: còn khoảng 0,3–0,45M** |
   | 2-1 | – (luật mù với tường) | 0,6–1,1M kể từ khi đổi γ | **còn khoảng 0,45–0,95M** |
   | 5-2 (học lại) | – | – | lượt 8 màn đi từ 0,55 tới 0,8 mất 520k bước riêng khi học lần đầu; học lại có lẽ 0,3–0,5M |
   | 7-1 | 2,1M | 1,2–2,7M | trung bình; nhiều vùng vừa khó, vùng nào cũng giảm |
   | 2-3 | 2,0M (đã biết) | – (có vùng $d$ = 1) | trung bình; đã có cấu hình một màn tốt |
   | 6-2 | 3,2M | – | đắt, dốc $q$ thấp nhất |
   | 8-1 | 3,8M | – | đắt vì dài |
   | 3-4 | – | – | **bỏ**: tường ở x 1536–1791, 229/229 lượt chết, không giảm |
3. **Giữ 2-1.** Từ 7/200 lên 79/200 sau 137 nghìn bước riêng, nhanh hơn nhánh γ 0,97 trước đây (17/100 sau 500 nghìn). Khác biệt có thể do điểm xuất phát (ở 10M, 75% số lượt đã tới tường; ở 6,3M thì ít hơn), λ 0,95, và học chung. Chi phí còn lại của 2-1 nằm trong nhóm rẻ nhất, chỉ sau 1-4.
4. **Bỏ 3-4** (tường). 6-2 và 8-1 không đứng yên nhưng đắt nhất; xếp cuối.

**Trả lời câu hỏi ban đầu** (khi chưa tính trần 10M; Mục 6 trả lời lại khi có trần). Không nên thay 2-1. 2-1 chậm vì γ 0,9 (giá trị của việc qua tường gần như không truyền về), không phải vì bản thân màn. Với γ 0,97, 2-1 trở thành màn rẻ thứ hai để thêm. Màn mới duy nhất rẻ hơn là 1-4. Theo bài cái túi ở Mục 2, thứ tự thêm màn là: 1-4, 2-1 (cùng việc học lại 5-2, 5-1), rồi 7-1 và 2-3, rồi 6-2 và 8-1. 3-4 và nhóm bục nấm thì bỏ.

## 6. Đề xuất lượt tiếp theo, trong trần 10M (sửa 30/11/2026; chưa chạy)

**Trần ngân sách.** Một mạng chỉ được dùng tối đa 10M bước tác tử, tính cộng dồn trên đường huấn luyện ra checkpoint đó, kể cả số bước của checkpoint mà nó nối tiếp. Đây là trần nhóm tự đặt cho mạng nhiều màn, giống trần của màn thưởng ở Mục 3.3 của đề (README; `codexbigidea.md`). Bước của nhánh bỏ dở và của các phép thử thì ghi riêng, không trừ vào ngân sách. Bản đầu của mục này (ghi 29/11) quên trần này và đề xuất nối tiếp từ phép thử 1, tức là lên 13–20M bước, nên đã bị bỏ.

Hệ quả:
1. Checkpoint 9.998.336 của mạng 8 màn đã dùng gần hết trần. Phép thử 1 (lên 11.503.616) và mọi lượt nối tiếp nó chỉ là phép đo, không phải mạng kết quả.
2. Mạng kết quả phải tách nhánh sớm hơn trên đường của lượt 8 màn. Chọn **bước 2.002.944**: hết chặng chia đều, mỗi màn có 250.368 bước riêng, chưa màn nào vượt 0,8. Từ đó tới 9.997.824 (mốc cuối đoạn thu lớn nhất dưới 10M với 2.304 hoặc 4.096 mẫu mỗi lần cập nhật) còn **7.994.880 bước**. Tách ở đây thì bỏ được hai chỗ phí của lượt cũ: sàn 6% và 2,04M bước của 2-1 với γ 0,9.

**Ngân sách đủ cho bao nhiêu màn** (`experiments/more_levels_analysis/replay_branch.py`, cùng cách phát lại như Mục 1). Giả định:
- Màn cũ đi theo đúng đường học thật của chúng ở lượt 8 màn (γ 0,9).
- 2-1 với γ 0,97 và các màn mới đi theo đường logistic, có chi phí $c$ kể từ điểm tách.
- 2-1: $c$ = 1,5–2,5M. Ở lượt 8 màn, 2-1 cần khoảng 0,8M bước riêng để đi từ x 1340 (ở 2M) tới gần tường, rồi theo nhánh γ 0,97 cần thêm 0,3–1,5M để qua tường.
- 1-4: $c$ = 0,6–0,9M, vì mạng ở 2M còn non hơn mạng ở 10M của phép thử.
- 7-1: $c$ = 1,2–2,7M.
- Luật (8), sàn 3%, trần 0,35.

| Tập màn | Chi phí giả định | Số màn ≥ 0,8 ở 9.997.824 | Ghi chú |
|---|---|---|---|
| 7 màn cũ + 1-4 (bỏ 2-1) | 1-4 0,9M | **8/8**, màn cuối (5-2) tới 0,8 ở 8,47M | còn dư khoảng 1,5M bước |
| 8 màn cũ (giữ 2-1) | 2-1 2,0M | 8/8, 2-1 tới 0,8 đúng ở 10,0M | không dư chút nào |
| 8 màn cũ + 1-4 | 2-1 1,5M, 1-4 0,6M | 9/9 | chỉ khi cả hai đều rẻ |
| 8 màn cũ + 1-4 | 2-1 2,0–2,5M | **7/9** (5-2 0,79; 2-1 0,43–0,68) | 2-1 ăn phần của 5-2 |
| 7 màn cũ + 1-4 + 7-1 | 7-1 1,2M / 2,0M / 2,7M | 9/9 / 7/9 / 7/9 | như 2-1 |
| 8 màn cũ + 1-4 + 7-1 | 2,0M mỗi màn đắt | 5/10 | quá nhiều màn |

**Trả lời lại câu hỏi ban đầu, khi có trần 10M.** 2-1 học được với γ 0,97, nhưng tính từ điểm tách 2M, chi phí của nó (khoảng 2M bước riêng) ngang 7-1 và 2-3, đắt gấp hơn hai lần 1-4. Theo bài cái túi, trong 10M nên **thay 2-1 bằng 1-4**. Khi đó kỳ vọng có 8 màn vượt 0,8, còn dư khoảng 1,5M bước để đỡ phần sai của giả định. Giữ 2-1 cùng 1-4 thì được 9 màn nếu may, còn kịch bản giữa là 7 màn. Linh cảm ban đầu của Dũng đúng trong ngân sách này, nhưng vì một lý do khác: 2-1 không phải không học được, mà là quá đắt so với màn thay nó.

**Phương án khuyên chạy (chưa chạy; chờ Dũng duyệt).**

| Thông số | Giá trị | Vì sao |
|---|---|---|
| Điểm tách | `runs/8-levels/from-scratch-10m/checkpoints/step_002002944.pt` | hết chặng chia đều, đường học sau đó là thứ đem phát lại |
| Màn | 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4 | 7 màn cũ đã thạo ở lượt 8 màn và màn mới rẻ nhất |
| Tổng bước | tới 9.997.824 (thêm 7.994.880) | trần 10M |
| Môi trường × bước | 16 × 256 = 4.096 mẫu mỗi lần cập nhật | đúng cỡ của lượt 8 màn, chia hết cho 8 màn; GPU |
| γ, thưởng | 0,9, trọng số như lượt 8 màn | không màn nào trong tập cần tầm nhìn dài; giữ γ cũ thì đường học đem phát lại vẫn đúng |
| Chia bước | luật (8), sàn 3%, trần 0,35 | Mục 1: trần 0,30 giữ chậm màn khó nhất; sàn 6% phí 2M bước |
| Tốc độ học, entropy | như lượt 8 màn từ bước 2M (2e-4 giảm tuyến tính, entropy 0,01 → 0,002) | để so được từng đoạn với lượt cũ |
| Chấm | chỉ checkpoint cuối, 100 lượt seed 7 + 100 lượt seed 11 mỗi màn | như mọi lượt |
| Thời gian | khoảng 8–9 giờ (cần đo tốc độ với 16 môi trường) + 25 phút chấm | |

**Dự đoán ghi trước.** 8/8 màn ≥ 0,8 khi chấm. 5-2 về cuối, ở khoảng 8,5M. 1-4 tới 0,8 lúc học trước bước 6M.

**Điểm kiểm tra.** Ở bước 3,0M và 5,0M, so tỉ lệ chạm cờ lúc học của 7 màn cũ với lượt 8 màn ở cùng số bước riêng. Nếu một màn chậm hơn rõ (ví dụ tụt quá 0,15) thì dừng và phân tích lại trước khi chạy tiếp.

Phương án khác: giữ cả 2-1, học 9 màn với γ 0,97 (cần thêm một phép thử ngắn từ 2M để đo chi phí thật của 2-1 và của 7 màn cũ khi đổi γ). Kỳ vọng 7–9 màn.

## 7. Lượt chính: 9 màn từ đầu (Dũng đề xuất 30/11/2026; ghi trước khi chạy)

**Đề xuất của Dũng.** Chạy từ đầu; thay 2-1 bằng 7-1; thêm 1-4. Tập màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1.

**Đánh giá.**
- **Từ đầu hay tách ở 2M.** Hai cách tốn cùng ngân sách, nhưng chạy từ đầu tốt hơn vì ba lẽ:
  - 1-4 và 7-1 nhận bước ngay từ bước 0;
  - không có chặng chia đều 2M;
  - cả lượt do một cấu hình tạo ra (Quy định 3.5.4).

  Cái giá là thêm khoảng 2 giờ máy.
- **7-1 thay 2-1.** Với γ 0,9, 2-1 có bức tường không qua được (Mục 1). 7-1 không có tường: ở phép thử 1, mọi vùng chết của 7-1 đều đang giảm (Mục 5). Vì thế 7-1 học được với γ 0,9 mà không phải đổi γ, và đường học của 7 màn cũ đem phát lại vẫn dùng được. Chi phí của 7-1 khoảng 1,2–2,7M bước riêng, ngang 2-1 khi dùng γ 0,97.
- **1-4** rẻ: khoảng 0,6–0,9M.

**Phát lại** (luật (8), sàn 3%, trần 0,35, 4.608 mẫu mỗi lần cập nhật, từ bước 0 tới 9.999.360). Màn cũ đi theo đường học thật của lượt 8 màn; 1-4 và 7-1 đi theo đường logistic như Mục 6.

| Chi phí 7-1 | 1-4 tốn 0,6M | 1-4 tốn 0,9M |
|---|---|---|
| 1,2M | 9/9 (5-2 về cuối, 9,39M) | 9/9 (9,66M) |
| 1,6M | 9/9 (9,70M) | 9/9 (9,97M) |
| 1,8M | – | 7/9 |
| 2,0M | 8/9 (7-1 0,75) | 7/9 (5-2 0,79; 7-1 0,72) |
| 2,7M | 7/9 (5-2 0,79; 7-1 0,52) | 7/9 (5-2 0,79; 7-1 0,47) |

Đối chiếu: 7 màn cũ + 1-4 thì 8/8 (tới 0,8 ở 8,23M); 7 màn cũ + 7-1 thì 8/8 khi 7-1 tốn ≤ 2,0M.

Có một vách rõ quanh 1,6–1,8M. Dưới vách thì được 9 màn. Trên vách thì 7-1 không kịp, lại lấy bớt bước của 5-2 nên 5-2 dừng ở 0,79: chỉ còn 7 màn, ít hơn tập 8 màn an toàn. Vì thế cần một điểm bỏ 7-1 chốt trước.

**Điểm bỏ 7-1 (chốt trước).** Phát lại cho thấy bỏ 7-1 ở bất kỳ mốc nào từ 5M tới 7M, 8 màn còn lại vẫn tới 0,8 (màn cuối ở 8,9–9,4M). Mốc 6,5M tách hai trường hợp rõ nhất. Tỉ lệ chạm cờ lúc học của 7-1 khi đó, theo đường giả định:

| Chi phí 7-1 | 1,2M | 1,6M | 1,8M | 2,0M | 2,7M |
|---|---|---|---|---|---|
| Chạm cờ lúc học ở 6,5M | 0,49 | 0,26 | 0,19 | 0,14 | 0,07 |

Luật bỏ: ở checkpoint 6,5M, nếu chạm cờ lúc học của 7-1 (100 lượt gần nhất, làm mượt 9 dòng) **dưới 0,22** thì:
1. dừng lượt;
2. nối tiếp checkpoint đó với 8 màn (bỏ 7-1; 16 môi trường × 288 bước, vẫn 4.608 mẫu mỗi lần cập nhật) tới cùng 9.999.360.

Nếu từ 0,22 trở lên thì giữ 7-1. Phần bước chạy sau checkpoint 6,5M mà bị bỏ thì ghi riêng.

**Các mốc kiểm tra khác (chỉ ghi lại, chưa quyết):**
- Khi 7-1 có 150 nghìn bước riêng (khoảng bước 1,5M): $q_{150}$ của 7-1 và chi phí theo luật Mục 2. Không nhân hệ số 3,57, vì luật đo trên lượt từ đầu và 7-1 không có vùng α < 1 rõ. 9 màn khả thi ứng với $q_{150} \ge 0{,}26$.
- Ở bước 3M và 5M: tỉ lệ chạm cờ lúc học của 7 màn cũ so với lượt 8 màn ở cùng số bước riêng. Nếu màn nào tụt quá 0,15 thì phân tích lại.

**Dự đoán ghi trước.**
- Thứ tự tới 0,8 lúc học: 1-1, 6-1, 4-1, 3-2 trước (khoảng 3–4M); rồi 1-4, 3-1, 5-1; 5-2 và 7-1 về cuối.
- Kết quả chấm checkpoint cuối: 9/9 nếu 7-1 qua được điểm bỏ; nếu bỏ thì 8/8. Các màn cũ trừ 5-2 mỗi màn ≥ 0,85 khi chấm; 5-2 ≥ 0,75.
- Tốc độ khoảng 270–300 bước/giây với 18 môi trường trên GPU, tức khoảng 9,5–10,5 giờ, cộng 20 phút chấm (18 lần chấm).

**Chặng 1: đo thật trước khi chi cả 10M (Dũng duyệt 30/11/2026).** Các bảng trên là phép phát lại, chưa có huấn luyện thật nào cho bộ 9 màn. Vì vậy chạy chính lượt này nhưng dừng cứng ở 1,5M (dừng thật ở 1.502.208 = 326 × 4.608), bằng `bash experiments/start_more_levels.sh nine-stage1`. Khi đó 7-1 và 1-4 có khoảng 150 nghìn bước riêng. Luật $q_{150}$ ở Mục 2 được rút từ chính một lượt học từ đầu, nên áp thẳng được, không nhân hệ số 3,57.

Đọc kết quả (chốt trước):

| $q_{150}$ của 7-1 | Chi phí theo luật | Làm gì |
|---|---|---|
| ≥ 0,30 | ≤ 1,35M | giữ 9 màn, chạy tiếp từ checkpoint 1.502.208 tới 9.999.360 (vẫn giữ điểm bỏ 7-1 ở 6,5M) |
| 0,22–0,30 | 1,35–1,9M | giữ 9 màn và chạy tiếp, nhưng điểm bỏ ở 6,5M sẽ quyết |
| < 0,22 | > 1,9M | bỏ 7-1 ngay: chạy tiếp từ checkpoint 1.502.208 với 8 màn (7 cũ + 1-4; 16 môi trường × 288 bước) |

Nếu tới mốc dừng mà 7-1 chưa có đủ 150 nghìn bước riêng thì dùng $q$ ở số bước riêng cuối cùng. Cách này thiên về bi quan, vì $q$ còn đang tăng.

Kèm theo:
- $q_{150}$ của 1-4.
- $x$ và tỉ lệ chạm cờ lúc học của 7 màn cũ, so với lượt 8 màn ở cùng số bước riêng. Màn nào thấp hơn rõ (x kém hơn 15%) thì ghi lại và phân tích trước khi chạy tiếp.

Dự đoán:
- $q_{150}$ của 7-1 khoảng 0,25–0,40, thấp hơn 0,51 của phép thử 1, vì mạng mới chưa biết màn nào.
- $q_{150}$ của 1-4 khoảng 0,25–0,50.
- Tốc độ khoảng 270–300 bước/giây, tức khoảng 1,5 giờ.

**Kết quả chặng 1** (chạy 18:42–20:20 UTC ngày 29/11, tức 01:42–03:20 giờ Việt Nam ngày 30/11; dừng ở 1.502.208; 250 bước/giây ở cuối; GPU 54–62 °C, cắm sạc, script canh máy không phải dừng lần nào). $q$ và tỉ lệ chạm cờ lúc học lấy trung bình 100 lượt gần nhất, làm mượt 9 dòng. Cột "lượt 8 màn" là cùng số đo ở cùng số bước riêng trong `runs/8-levels/from-scratch-10m`.

| Màn | Bước riêng | $q$ / chạm cờ, cuối chặng | $q_{150}$ | Chi phí theo luật | Chi phí thật ở lượt 8 màn | Lượt 8 màn, cùng bước riêng: $q$ / chạm cờ |
|---|---|---|---|---|---|---|
| 1-1 | 168k | 0,61 / 0,06 | 0,55 | 0,50M | 0,35M | 0,55 / 0,08 |
| 3-1 | 167k | 0,32 / 0 | 0,30 | 1,36M | 1,05M | 0,37 / 0 |
| 3-2 | 168k | 0,58 / 0,02 | 0,58 | 0,45M | 0,52M | 0,53 / 0,03 |
| 4-1 | 173k | 0,54 / 0 | 0,58 | 0,45M | 0,52M | 0,59 / 0,05 |
| 5-1 | 172k | 0,40 / 0 | 0,34 | 1,16M | 1,17M | 0,31 / 0 |
| 5-2 | 157k | 0,28 / 0 | 0,26 | 1,55M | 1,51M | 0,31 / 0 |
| 6-1 | 172k | 0,67 / 0,10 | 0,69 | 0,29M | 0,44M | 0,69 / 0,10 |
| **1-4** | 162k | 0,91 / **0,46** | **0,87** | **0,14M** | – | – |
| **7-1** | 163k | 0,39 / 0 | **0,35** | **1,08M** | – | – |

- **Luật $q_{150}$ đứng vững trên lượt mới.** Với 7 màn cũ, chi phí theo luật lệch chi phí thật của lượt 8 màn trong khoảng −34% tới +43%.
- **7 màn cũ đi gần như cũ.** Không màn nào kém hơn 15% về $q$. Màn kém nhất là 3-1: 0,32 so với 0,37, tức kém 13%.
- **1-4 rất rẻ.** Chạm cờ lúc học đã 0,46 chỉ sau 162 nghìn bước riêng.
- **7-1: $q_{150}$ = 0,35 ≥ 0,30**, chi phí theo luật 1,08M. Ngay cả khi lệch +43% (1,5M), nó vẫn dưới vách 1,6–1,8M.
- **Quyết định theo luật đã chốt: giữ 9 màn.** Cấu hình của chặng 1 lưu ở `config-stage1.yaml`.

**Các chặng còn lại (Dũng duyệt chạy từng chặng, 30/11/2026).** Mỗi chặng nối tiếp checkpoint cuối của chặng trước. Cấu hình không đổi, trừ khi luật dưới đây cho phép. Mỗi lần chạy lưu khóa thêm vào `code-version-*.txt`. Quyết định chỉ dựa trên số lúc học, không dựa trên điểm chấm. Quy định 3.4 (học theo chương trình, học chuyển giao từ checkpoint của nhóm) cho phép chạy theo chặng; Quy định 3.5.4 được giữ vì báo cáo sẽ ghi đủ cấu hình của từng chặng.

| Chặng | Tới bước | Kiểm ở cuối chặng (chốt trước) | Được phép đổi |
|---|---|---|---|
| 2 (`nine-stage2`) | 4.004.352 (869 × 4.608) | (a) 1-4 đã ≥ 0,8 lúc học; (b) 1-1, 6-1, 3-2, 4-1: $q$ và tỉ lệ chạm cờ lúc học không kém lượt 8 màn ở cùng bước riêng quá 15%; (c) $q$ của 7-1 còn tăng | không gì; nếu (b) sai thì dừng, phân tích trước khi chạy chặng 3 |
| 3 | 6.501.888 (1.411 × 4.608) | luật bỏ 7-1: chạm cờ lúc học dưới 0,22 thì bỏ | bỏ 7-1 (16 môi trường × 288 bước); nâng trần lên 0,45 nếu chỉ còn một màn chưa tới 0,8 |
| 4 | 9.999.360 | chấm checkpoint cuối, 100 lượt seed 7 + 100 lượt seed 11 mỗi màn | – |

Dự đoán cho cuối chặng 2, dựa theo lượt 8 màn ở cùng số bước riêng (khoảng 0,45M bước riêng mỗi màn nếu chia gần đều):
- 1-1, 6-1, 3-2, 4-1 tới khoảng 0,8 lúc học, vì chi phí thật của chúng là 0,35–0,52M;
- 1-4 ≥ 0,8;
- 3-1, 5-1, 5-2, 7-1 khoảng 0,1–0,4;
- tốc độ khoảng 250 bước/giây, tức khoảng 2,8 giờ.

**Kết quả chặng 2** (20:27–23:01 UTC ngày 29/11, tức 03:27–06:01 giờ Việt Nam ngày 30/11; dừng ở 4.004.352; 262 bước/giây; GPU 62–69 °C, cắm sạc, script canh máy không phải dừng lần nào). Đo lúc học, 100 lượt gần nhất, làm mượt 9 dòng.

| Màn | Bước riêng | $q$ / chạm cờ | Lượt 8 màn, cùng bước riêng | Hệ số chậm $k$ (khoảng) |
|---|---|---|---|---|
| 1-1 | 438k | 0,83 / 0,46 | 0,91 / 0,77 | 1,28 (1,22–1,32) |
| 3-2 | 373k | 0,81 / 0,63 | 0,74 / 0,39 | 0,82 (0,72–0,86): nhanh hơn |
| 4-1 | 466k | 0,74 / 0,29 | 0,86 / 0,64 | 1,61 (1,50–1,86) |
| 6-1 | 404k | 0,91 / 0,65 | 0,90 / 0,63 | 1,11 (1,07–1,21) |
| 3-1 | 496k | 0,61 / 0,06 | 0,60 / 0,06 | 1,14 (1,12–1,16) |
| 5-1 | 502k | 0,59 / 0,10 | 0,62 / 0,09 | 1,35 (1,27–1,42) |
| 5-2 | 482k | 0,56 / 0 | 0,68 / 0,01 | 1,28 (1,21–1,31) |
| 1-4 | 370k | 0,89 / 0,67 | – | – |
| 7-1 | 473k | 0,68 / 0,13 | – | – |

$k$ là số sao cho $q_{\text{mới}}(o) \approx q_{\text{cũ}}(o/k)$ trên cả đoạn từ 100k bước riêng tới cuối, tính bằng bình phương nhỏ nhất. Khoảng trong ngoặc là các $k$ có sai số không quá 1,2 lần sai số nhỏ nhất. Trung vị $k$ = 1,28.

**Đọc theo luật đã chốt.**
- (a) 1-4 ≥ 0,8: **sai**. 1-4 lên 0,61 ở 2,5M, tụt còn 0,25 ở 3,2M, rồi lên lại 0,67. Đây là kiểu dao động của luật chia bước: phần bước của 1-4 giảm xuống 7% khi nó chạm cờ nhiều, rồi tăng lại khi nó tụt.
- (b) **Sai** ở 4-1 ($q$ kém 14%, chạm cờ 0,29 so với 0,64) và ở chạm cờ của 1-1 (0,46 so với 0,77). Theo luật thì dừng và phân tích; lượt đã dừng ở 4.004.352.
- (c) $q$ của 7-1 còn tăng (0,59 ở 350k, 0,68 ở 473k): **đúng**.

**Phần bước của từng màn** (`allocation.csv`): gần đều, 7–15% mỗi màn. Lý do là màn nào cũng còn trượt nhiều, nên trần 0,35 không bao giờ chạm tới. Vì thế việc học chậm không phải do thiếu bước: so ở cùng số bước riêng thì mỗi bước riêng của lượt này dạy được ít hơn lượt cũ.

**Phát lại phần còn lại từ trạng thái thật ở 4,0M.** Màn cũ đi theo đường của lượt 8 màn kéo giãn theo $k$. 7-1 và 1-4 đi theo đường logistic. Chi phí 7-1 lấy 1,1–1,8M, tức luật × $k$. Luật (8), sàn 3%, trần 0,35 (trần 0,45 cho đúng kết quả như vậy).

| $k$ | Chi phí 7-1 | Giữ 9 màn | Bỏ 7-1 | **Bỏ 5-2** | Bỏ 5-2 và 7-1 |
|---|---|---|---|---|---|
| 1,0 | 1,1–1,8M | 9/9 | 8/8 | 8/8 | 7/7 |
| 1,2 | 1,1M / 1,4M / 1,8M | 8/9 / 8/9 / 6/9 | 8/8 | **8/8** | 7/7 |
| 1,3 | 1,1–1,8M | 5–6/9 | 7/8 | **8/8** | 7/7 |
| 1,4 | 1,1M / 1,4M / 1,8M | 6/9 / 5/9 / 5/9 | 6/8 | **8/8 / 8/8 / 6/8** | 7/7 |

(Ở $k$ ≥ 1,3, 3-1 dừng ở 0,80, sát ngưỡng.)

**Đọc.**
- Với $k$ đo được (1,2–1,4), giữ cả 9 màn chỉ cho 5–8 màn. Bỏ 7-1 không cứu được, vì chỗ nghẽn là 5-1 và 5-2.
- **Bỏ 5-2** cho 8/8 ở gần như mọi trường hợp. 5-2 là món đắt nhất: chi phí cũ 1,51M × $k$ ≈ 1,9M bước riêng, và tới giờ vẫn chưa chạm cờ lần nào. Nó đắt hơn 7-1 (khoảng 1,1–1,5M).
- Theo bài cái túi, bỏ món đắt nhất là đúng.
- Nếu $k$ thật ra là 1,0 (phần chậm chỉ là nhiễu) thì bỏ 5-2 mất một màn (8 thay vì 9). Nhưng khoảng $k$ của 5-1 và 5-2 đều không chứa 1,0.

**Vì sao chậm: tách gradient theo màn ở checkpoint 4.004.352** (`experiments/level_gradients.py`, 6 đoạn thu, `runs/more-levels/nine-from-scratch/eval/level-gradients/step_004004352.json`):

| Màn | 5-2 | 7-1 | 5-1 | 3-1 | 1-1 | 1-4 | 3-2 | 4-1 | 6-1 |
|---|---|---|---|---|---|---|---|---|---|
| Phần phương sai lợi thế (sau chuẩn hóa chung) | 19% | 17% | 15% | 14% | 9% | 9% | 7% | 6% | 5% |
| Phần nhiễu gradient chính sách | 23% | 15% | 21% | 8% | 8% | 7% | 9% | 6% | 4% |

Ba màn chưa chạm cờ (5-2, 5-1, 7-1) chiếm 51% phương sai lợi thế và 59% nhiễu.

**Sửa (30/11/2026, sau câu hỏi của Dũng):** điều này **không giải thích** được việc lượt mới chậm hơn. Ở checkpoint 3.002.368 của lượt 8 màn, các màn chưa thạo cũng chiếm phần lớn như vậy:

| Lượt | Màn chưa thạo | Phần phương sai lợi thế |
|---|---|---|
| 8 màn, ở 3,0M | 3-1, 2-1, 5-2, 5-1 | 20% + 15% + 14% + 12% = 61% |
| 9 màn, ở 4,0M | 5-2, 7-1, 5-1, 3-1 | 19% + 17% + 15% + 14% = 65% |

Hai lượt gần như nhau. 2-1 khác các màn kia ở chỗ nó **không bao giờ** thạo, nên tới 9M nó vẫn chiếm 61% (Mục 1), còn các màn khác thạo dần. Nhận định "giờ có ba màn như vậy thay vì một" ở bản trước là sai.

Ứng viên còn lại cho $k$ ≈ 1,28 (chưa kiểm):
1. **Thêm màn thì mỗi màn nhận ít "ngân sách đổi chính sách" hơn ở mỗi lần cập nhật.** Mức đổi bị chặn bởi KL mục tiêu 0,03, clip 0,15 và tốc độ học. Với 9 màn, mỗi màn chiếm 1/9 lô thay vì 1/8. Số lần cập nhật trên mỗi bước riêng thì như nhau (512 mẫu của màn đó mỗi lần, ở cả hai lượt). Vì vậy riêng cơ chế này đã cho $k$ ≈ 9/8 ≈ 1,13. Đây là cái giá cố hữu: thêm một màn thì các màn khác chậm đi một chút.
2. **Các thay đổi khác làm cùng lúc:**
   - chia bước theo tỉ lệ trượt từ bước 0 với sàn 3%;
   - mỗi ván đổi màn sau mỗi lượt chơi, trong khi lượt cũ mỗi ván giữ một màn suốt 2M bước đầu;
   - 18 × 256 trên GPU.
3. **Nhiễu do mỗi lượt chỉ có một seed.**

Phép thử hiện có không tách được ba nguồn này. Bỏ 5-2 bớt được 19% phương sai lợi thế và 23% nhiễu, và theo ý 1 thì làm các màn khác nhanh lên khoảng 9/8. Phép phát lại chưa tính phần lợi này.

**Đề xuất (chờ Dũng duyệt):** chặng 3 nối tiếp checkpoint 4.004.352 với 8 màn (bỏ 5-2): 1-1, 3-1, 3-2, 4-1, 5-1, 6-1, 1-4, 7-1. Dùng 16 môi trường × 288 bước, vẫn 4.608 mẫu mỗi lần cập nhật. Chạy tới 6.501.888, rồi áp luật bỏ 7-1 như đã chốt. Bước đã dùng cho 5-2 (khoảng 0,48M) vẫn tính vào trần 10M. Cấu hình `configs/group-9-levels-drop-5-2.yaml`, thư mục mới `runs/more-levels/eight-after-4m` (các cột theo màn của `progress.csv` và `allocation.csv` đổi theo tập màn), lệnh `bash experiments/start_more_levels.sh eight-stage3`.

Dự đoán nếu bỏ 5-2:
- Ở 6,5M, 7-1 chạm cờ lúc học khoảng 0,2–0,4.
- 1-1, 3-2, 6-1, 1-4 ≥ 0,8 lúc học.
- 4-1 khoảng 0,6–0,8.
- 3-1 và 5-1 khoảng 0,3–0,5.
- Cuối lượt: 8/8 màn ≥ 0,8 khi chấm, trong đó 3-1 và 5-1 là hai màn sát ngưỡng.

**Quyết định của Dũng (30/11/2026): giữ cả 9 màn, chạy tiếp.** Lý do Dũng nêu: bỏ 5-2 thì phí khoảng 500 nghìn bước đã dành cho nó. Ghi chú của Claude: số bước đó đã tiêu ở cả hai cách, vì cách nào cũng tính nó vào trần 10M; điều phải so là 6M bước còn lại cho ra bao nhiêu màn. Phương án dung hòa, phát lại từ trạng thái thật ở 4,0M:

| $k$ | Bỏ 5-2 ngay | Giữ 9 màn tới 6,5M rồi xét bỏ 5-2 | Giữ 9 màn tới hết |
|---|---|---|---|
| 1,0 | 8/8 | 8/8 (hoặc giữ thì 9/9) | 9/9 |
| 1,1–1,2 | 8/8 | 8/8 | 8/9 (5-2 0,68–0,79) |
| 1,3 | 8/8 | 8/8 | 6/9 |
| 1,4 | 8/8 | 6–7/8 | 5–6/9 |

Giữ tới 6,5M tốn thêm khoảng 0,43M bước cho 5-2, nhưng gần như an toàn như bỏ ngay (trừ khi $k$ = 1,4), và vẫn giữ được cơ hội 9/9 nếu $k$ thật ra là 1,0.

**Chặng 3 (9 màn, tới 6.501.888): `bash experiments/start_more_levels.sh nine-stage3`.** Luật ở cuối chặng, chốt trước. Phát lại đoán, ở 6,5M:
- với $k$ = 1,0: 3-1 khoảng 0,80, 5-1 khoảng 0,61, 5-2 khoảng 0,45;
- với $k$ = 1,2: lần lượt 0,50, 0,44, 0,35;
- với $k$ = 1,3: lần lượt 0,32, 0,35, 0,34.

Vì thế:
1. **Giữ 5-2** nếu, tính theo chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng), cả ba điều sau cùng đúng: 3-1 ≥ 0,70, 5-1 ≥ 0,55, 5-2 ≥ 0,40. Khi đó $k$ khoảng 1,0–1,1 và 9/9 còn khả thi. Nếu không đủ cả ba thì **bỏ 5-2** và chạy chặng 4 với 8 màn (`configs/group-9-levels-drop-5-2.yaml`, nối từ checkpoint 6.501.888).
2. Luật bỏ 7-1 giữ như cũ: chạm cờ lúc học dưới 0,22 thì bỏ. Phát lại đoán 7-1 khoảng 0,47–0,58, nên luật này có lẽ không phải dùng tới.

**Sửa luật ở 6,5M theo chỉ đạo của Dũng (30/11/2026): không bỏ màn nào.** Hai luật bỏ 5-2 và bỏ 7-1 ở trên không dùng nữa. Ở 6.501.888 chỉ quyết một việc: chạy tiếp hay dừng.
- **Tính:**
  - Ước lại hệ số chậm $k$ của từng màn cũ bằng toàn bộ số liệu tới 6,5M (`fit_k.py`).
  - Với 7-1, lấy chi phí $c$ sao cho đường logistic đi qua tỉ lệ chạm cờ lúc học đo được ở 6,5M.
  - Phát lại 3,5M bước còn lại với cả 9 màn (`replay_from4m.py`, chạy trên trạng thái thật ở 6,5M).
- **Ước xác suất bằng Monte Carlo** (`decide_6m5.py`, 300 lần), trên ba nguồn không chắc:
  - $k$ của mỗi màn ~ chuẩn quanh giá trị ước được, độ lệch 0,10;
  - chi phí 7-1 nhân một hệ số logchuẩn, độ lệch 20%;
  - điểm chấm = chạm cờ lúc học cuối lượt + $d$, với $d$ ~ chuẩn(0,05; 0,05). Ở phép thử 1, điểm chấm trung bình cao hơn chạm cờ lúc học 0,05.
- **Chạy tiếp tới 9.999.360** (`bash experiments/start_more_levels.sh nine-stage4`) nếu **P(≥ 8/9 màn ≥ 0,8 khi chấm) ≥ 60%**. Đây là cách hiểu "khả năng đạt cao" của Dũng. Kèm theo, tính thêm phép phát lại với $k$ ± 0,1 để xem độ nhạy.
- Chạy thử trên số liệu ở 5,36M (chỉ để kiểm script, không dùng để quyết): P(≥ 8/9) = 50%, P(9/9) = 9%; với $k$ ước được thì 7/9.
- **Ngược lại thì dừng ở 6,5M**, viết báo cáo cùng các hướng khắc phục, rồi chờ Dũng quyết.

**Chạy cả lượt một mạch:** `bash experiments/start_more_levels.sh nine` (kèm script canh máy), thư mục `runs/more-levels/nine-from-scratch`, cấu hình `configs/group-9-levels.yaml`. Chỉ chấm checkpoint cuối, 100 lượt seed 7 + 100 lượt seed 11 mỗi màn.

**Kết quả chặng 3** (23:09 UTC ngày 29/11 tới 01:41 UTC ngày 30/11, tức 06:09–08:41 giờ Việt Nam ngày 30/11; dừng ở 6.501.888; 267 bước/giây; GPU 62–69 °C, cắm sạc, script canh máy không phải dừng lần nào). Bảng dưới là tỉ lệ chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng (`traj9.py` trong scratchpad):

| Màn | 4,0M | 4,5M | 5,0M | 5,5M | 6,0M | 6,5M | Phần bước ở chặng 3 | Bước riêng thêm ở chặng 3 |
|---|---|---|---|---|---|---|---|---|
| 1-1 | 0,55 | 0,58 | 0,72 | 0,71 | 0,74 | 0,78 | 8% | 206k |
| 3-1 | 0,03 | 0,05 | 0,16 | 0,10 | 0,09 | 0,42 | 17% | 434k |
| 3-2 | 0,77 | 0,83 | 0,76 | 0,89 | 0,89 | 0,90 | 6% | 147k |
| 4-1 | 0,20 | 0,45 | 0,67 | 0,71 | 0,70 | 0,84 | 8% | 210k |
| 5-1 | 0,05 | 0,16 | 0,23 | 0,28 | 0,22 | 0,44 | 16% | 401k |
| 5-2 | 0,04 | 0,06 | 0,29 | 0,39 | 0,51 | 0,39 | 15% | 367k |
| 6-1 | 0,81 | 0,77 | 0,72 | 0,85 | 0,90 | 0,79 | 7% | 163k |
| 1-4 | 0,65 | 0,68 | 0,86 | 0,89 | 0,81 | 0,87 | 6% | 156k |
| 7-1 | 0,07 | 0,10 | 0,18 | 0,17 | 0,17 | 0,23 | 17% | 413k |

So với dự đoán trước chặng 3 và với lượt 8 màn ở cùng số bước riêng (`stage1_compare.py`):

| Màn | Bước riêng ở 6,5M | Chạm cờ lúc học | Dự đoán trước chặng 3 ($k$ 1,2 / 1,3) | Lượt 8 màn, cùng bước riêng |
|---|---|---|---|---|
| 1-1 | 644k | 0,78 | – | 0,85 |
| 3-1 | 930k | 0,42 | 0,50 / 0,32 | 0,74 |
| 3-2 | 520k | 0,90 | – | 0,78 |
| 4-1 | 677k | 0,84 | – | 0,92 |
| 5-1 | 903k | 0,44 | 0,44 / 0,35 | 0,49 |
| 5-2 | 848k | 0,39 | 0,35 / 0,34 | 0,31 |
| 6-1 | 567k | 0,79 | – | 0,88 |
| 1-4 | 526k | 0,87 | – | – |
| 7-1 | 886k | 0,23 | 0,47–0,58 | – |

- **Ba màn cũ chưa thạo đi đúng phép phát lại với $k$ 1,2–1,3.** 3-1 và 5-1 mới bật lên ở nửa triệu bước cuối (3-1 từ 0,09 lên 0,42; 5-1 từ 0,22 lên 0,44).
- **5-2 không chậm hơn lượt cũ** khi so ở cùng số bước riêng (0,39 so với 0,31), dù $k$ ước theo $q$ là 1,37. Đường của 5-2 dao động mạnh: 0,51 ở 6,0M, rồi 0,39 ở 6,5M.
- **7-1 kém hẳn dự đoán**: 0,23 so với 0,47–0,58. Muốn đường logistic đi qua điểm đo thì chi phí phải là 1,53M bước riêng. Con số này cao hơn luật $q_{150}$ (1,08M) 42%, sát biên +43% đã ghi ở chặng 1.
- **1-4 và 3-2 đã thạo.** 4-1 vừa qua 0,8 ở 6,47M. 1-1 và 6-1 ở quanh 0,8 và còn dao động.

**Quyết định ở 6,5M theo luật đã chốt** (`decide_6m5.py`, chạy trên trạng thái thật ở 6.501.888):
- $k$ ước lại: 1-1 1,28; 3-1 1,20; 3-2 0,80; 4-1 1,51; 5-1 1,39; 5-2 1,37; 6-1 1,03.
- 7-1: $c$ = 1,53M (đi qua 0,23 ở 886k bước riêng). 1-4: $c$ = 0,47M.
- Phát lại tới 9.999.360 với $k$ − 0,1 / $k$ / $k$ + 0,1: lần lượt 7/9, 6/9, 5/9 màn tới 0,8 lúc học. Với $k$ ước được, ba màn không tới là 5-1 (0,79), 5-2 (0,62), 7-1 (0,78).
- Monte Carlo, phân phối số màn ≥ 0,8 khi chấm: 5 màn 3%, 6 màn 26%, 7 màn 40%, 8 màn 31%, 9 màn 1%.
- **P(≥ 8/9) = 32%, dưới ngưỡng 60%. Dừng ở 6,5M; không chạy chặng 4.** Ở bước này chưa nhìn điểm chấm nào.

**Kiểm độ vững** (làm sau khi đã có quyết định; không đổi quyết định). Cách tính đã chốt có hai chỗ yếu:
1. $k$ ước theo $q$, nên đường mô hình không đi qua tỉ lệ chạm cờ đo được ở 6,5M (`check_state.py`):

   | Màn | Mô hình | Đo |
   |---|---|---|
   | 3-1 | 0,73 | 0,42 |
   | 5-2 | 0,13 | 0,38 |
   | 5-1 | 0,35 | 0,44 |
   | 6-1 | 0,89 | 0,80 |

   Có hai cách ước khác. Cách thứ nhất chọn $k$ để đường đi qua điểm đo, giống cách lấy $c$ của 7-1. Cách thứ hai ước $k$ bằng bình phương nhỏ nhất theo tỉ lệ chạm cờ trên cả đường, thay vì theo $q$.
2. Độ chênh giữa điểm chấm và tỉ lệ chạm cờ lúc học (+0,05) lấy từ phép thử 1. Cuối lượt 8 màn, khi entropy đã giảm hết như ở cuối lượt này, độ chênh chỉ là +0,015, độ lệch 0,027, đo trên 8 màn (`gap_old.py`).

P(≥ 8/9) theo từng cách (`decide_alt.py`, 300 lần mỗi ô; sai số Monte Carlo khoảng ±3 điểm):

| Cách ước $k$ | $d$ ~ chuẩn(0,05; 0,05), đã chốt | $d$ ~ chuẩn(0,015; 0,027), cuối lượt 8 màn |
|---|---|---|
| theo $q$ (đã chốt) | **32%** | 19% |
| đường đi qua điểm đo ở 6,5M | 65% | 43% |
| theo chạm cờ, cả đường | 33% | 15% |

Chỉ 1/6 ô vượt 60%, nên quyết định dừng là vững. Nếu chạy tiếp không đổi gì, số màn kỳ vọng khoảng 7 (6,8–7,9 tùy ô).

**Chấm checkpoint dừng 6.501.888** (làm sau quyết định; 100 lượt seed 7 + 100 lượt seed 11 mỗi màn, trên CPU, 8 lần chấm song song, mỗi lần một luồng, 16 phút; tệp ở `runs/more-levels/nine-from-scratch/eval/100-seed*_006501888_*.json`):

| Màn | Chạm cờ lúc học | Chấm (7 + 11) | Chấm − lúc học | x trung bình | Lượt 8 màn, checkpoint cuối 9.998.336 |
|---|---|---|---|---|---|
| 1-1 | 0,78 | **186/200** (93%) | +0,15 | 3038 | 195/200 |
| 3-1 | 0,42 | 74/200 (37%) | −0,05 | 2530 | 197/200 |
| 3-2 | 0,90 | **190/200** (95%) | +0,05 | 3272 | 194/200 |
| 4-1 | 0,84 | 147/200 (73,5%) | −0,10 | 3233 | 199/200 |
| 5-1 | 0,44 | 101/200 (50,5%) | +0,06 | 2618 | 179/200 |
| 5-2 | 0,39 | 100/200 (50%) | +0,11 | 2460 | 150/200 |
| 6-1 | 0,79 | 132/200 (66%) | −0,13 | 2796 | 198/200 |
| 1-4 | 0,87 | 152/200 (76%) | −0,11 | 2188 | – |
| 7-1 | 0,23 | 57/200 (28,5%) | +0,05 | 2276 | – |

- **2/9 màn ≥ 0,8 khi chấm.** Không chạy phép thử 20 lượt nhiều seed, vì chưa đạt 8/9 (theo chỉ đạo của Dũng).
- **Chênh trung bình +0,003, nhưng độ lệch 0,098**, gấp 3,6 lần cuối lượt 8 màn. 4-1, 6-1 và 1-4 chấm thấp hơn lúc học 0,10–0,13, nên "đã thạo lúc học" chưa chắc vững khi chấm.
- Đưa độ chênh này vào Monte Carlo (chạy tiếp không đổi) thì P(≥ 8/9) chỉ còn 6–18%. Độ chênh ở 6,5M lớn có lẽ vì chính sách còn đổi nhanh: tốc độ học 7e-5, hệ số entropy 0,0048, so với khoảng 0 và 0,002 ở cuối lượt. Vì vậy, để đoán cho 10M, độ chênh cuối lượt 8 màn hợp hơn. Đây là đoán, chưa kiểm.
- So ở cùng bước tổng 6,5M: lượt 8 màn có 3/8 màn ≥ 0,8 lúc học (1-1, 4-1, 6-1), ba màn chậm của nó ở 0,54–0,62. Lượt này có 3/9 màn ≥ 0,8 (3-2, 4-1, 1-4), 1-1 và 6-1 ở 0,78–0,79, còn bốn màn chậm ở 0,23–0,44.

## 8. Tổng kết lượt 9 màn và hướng tiếp (30/11/2026; chờ Dũng quyết)

Mục 8.1–8.5 ghi trạng thái ở 6,5M, lúc chờ Dũng quyết lần đầu. Dũng chọn phương án A. Kết quả các chặng 4a–4d ở Mục 8.6; kết quả cuối (6/9 màn) và hướng tiếp ở Mục 8.7.

### 8.1 Kết quả

- **Đường huấn luyện đã dùng 6.501.888 bước trong trần 10M**, còn 3.497.472 bước (tới 9.999.360). Ba chặng chạy tổng cộng 6 giờ 44 phút trên GPU, 250–267 bước/giây, GPU không quá 69 °C. Máy cắm sạc suốt; script canh máy không phải dừng lần nào.
- **Ở checkpoint 6.501.888**: 2/9 màn ≥ 0,8 khi chấm (bảng ở cuối Mục 7). Lúc học: 3-2, 4-1, 1-4 ≥ 0,8; 1-1 và 6-1 ở 0,78–0,79; 3-1, 5-1, 5-2, 7-1 ở 0,23–0,44.
- **Mạng tốt nhất cho nhiều màn vẫn là lượt 8 màn**: 6/8 màn ≥ 0,8 khi chấm ở 9.998.336. 5-2 được 0,75, còn 2-1 không qua.
- **Dừng ở 6,5M đúng theo luật đã chốt**: P(≥ 8/9) = 32% < 60%. Kiểm độ vững bằng 3 cách ước $k$ × 3 giả định về độ chênh chấm và lúc học: chỉ 1/9 ô vượt 60%.

### 8.2 Có tốt hơn được nữa không

**Có, nhưng không chắc tới 8/9, và gần như chắc không tới 9/9.** Tính thô:
- Bốn màn chưa thạo cần thêm khoảng bấy nhiêu bước riêng (chi phí của lượt 8 màn × $k$, trừ số đã có):
  - 3-1: 0,33–0,45M;
  - 5-1: khoảng 0,7M;
  - 7-1: khoảng 0,65M;
  - 5-2: 0,7–1,2M.
  
  Cộng lại là 2,4–3,0M.
- Với cách chia hiện tại, bốn màn này nhận khoảng 65% của 3,5M bước còn lại, tức khoảng 2,3M.

Như vậy ngân sách hụt một chút, và màn hụt nhiều nhất là 5-2. Năm màn đã thạo đang nhận 6–8% mỗi màn, cao hơn sàn 3%. Lý do là luật (8) chia theo tỉ lệ trượt $1 - f$, mà một màn ở 0,85 vẫn còn trượt 15%.

### 8.3 Nên đổi gì

Bảng dưới là phép phát lại 3,5M bước còn lại từ trạng thái thật ở 6,5M (`remedy_replay.py`, Monte Carlo 300 lần mỗi ô). Mỗi ô là khoảng P(≥ 8/9) giữa hai cách ước $k$: theo $q$ và đường đi qua điểm đo.

| Cách chia 3,5M còn lại | $d$ đã chốt (+0,05) | $d$ cuối lượt 8 màn (+0,015) | $d$ đo ở 6,5M (±0,098) | Số màn kỳ vọng |
|---|---|---|---|---|
| Như cũ: trọng số $1 - f$, sàn 3% | 32–69% | 19–47% | 9–20% | 6,0–7,9 |
| **A. Theo khoảng cách tới đích $\max(0;\,0{,}9 - f)$, sàn 3%** | 71–88% | 55–76% | 18–30% | 6,3–8,4 |
| A với sàn 5% | 48–75% | 31–57% | 12–23% | 6,1–8,1 |

**A. Dồn bước theo khoảng cách tới đích cho 3,5M bước cuối (khuyên chạy, chờ Dũng duyệt).**
- **Làm gì.** Màn đã tới 0,9 lúc học chỉ còn giữ sàn 3%. Phần đó, khoảng 20% ngân sách tức khoảng 0,7M bước, dồn sang bốn màn chưa thạo.
- **Đổi mã.** Thêm một khóa tùy chọn `allocation.target` vào `mario_ppo/train_joint.py`, với `fail = max(0, target − f)`. Mặc định `target` = 1,0, cho đúng luật cũ, nên các cấu hình cũ không đổi kết quả. `level_shares` đã chia đều khi mọi trọng số bằng 0.
- **Đúng luật đề.** Đây là mẹo chỉ dùng khi học, không đụng `evaluate.py`; đổi cấu hình giữa các chặng được phép theo Quy định 3.4 và 3.5.4.
- **Rủi ro: quên.** Phép phát lại không mô hình hóa việc quên. Ở lượt này, các màn thạo nhận 6–8% mà vẫn dao động: 6-1 tụt từ 0,90 xuống 0,79, và khi chấm 4-1, 6-1, 1-4 kém lúc học 0,10–0,13. Với sàn 3%, mỗi màn chỉ còn khoảng 138 mẫu mỗi lần cập nhật. Sàn 5% an toàn hơn nhưng mất gần hết phần lợi (bảng trên).
- **Vì vậy chạy theo chặng:**
  1. Chặng 4a: 6.501.888 → 8.004.096 (`stop_at_step=8000000`, 1,5M bước), sàn 3%.
  2. Luật chốt trước ở 8,0M: nếu một màn đã thạo có chạm cờ lúc học (làm mượt 9 dòng) dưới 0,70, thì chặng 4b nâng sàn lên 5%; nếu không thì giữ 3%. Chặng 4b chạy tới 9.999.360.
  3. Chấm checkpoint cuối.
  4. Nếu ≥ 8/9 thì chạy phép thử 20 lượt với 10 seed.
- **Chi phí.** Khoảng 3,8 giờ máy, cộng khoảng 20 phút chấm.

**B. Chạy tiếp không đổi.** Không phải sửa mã. Số màn kỳ vọng khoảng 7; P(≥ 8/9) khoảng 19–47% với độ chênh cuối lượt 8 màn.

**C. Phép thử tách nguyên nhân chậm** (cho các lượt sau, không cho mạng này). Hai nhánh 1M bước từ đầu với 9 màn, cùng seed:
- nhánh 1: mỗi môi trường cố định một màn, như 2M bước đầu của lượt 8 màn;
- nhánh 2: đổi màn sau mỗi lượt chơi, như lượt này.

So $k$ của hai nhánh. Tốn khoảng 2,2 giờ. Bước của phép thử ghi riêng, không trừ vào trần. Phép thử trả lời được việc đổi màn mỗi lượt có phải là nguồn của $k$ ≈ 1,3 hay không (Mục 7, ứng viên 2). Nếu phải, lượt 10M sau nên giữ mỗi môi trường một màn ở đầu lượt.

**Không khuyên lúc này:**
- **Chuẩn hóa lợi thế theo từng màn.** Lượt 8 màn cũng có phần phương sai lợi thế của các màn chưa thạo giống vậy (61% so với 65%, Mục 7), nên đây không phải nguồn chậm, và cách này chưa thử lần nào.
- **Bỏ màn.** Dũng đã loại ("không bỏ màn nào"). Theo bài cái túi (Mục 2), bỏ màn là cách chắc nhất để có 8/8, nhưng tổng số màn thì ít hơn.

### 8.4 Rút ra được gì sau các lượt

1. **Thêm một màn không chỉ tốn bước của chính nó.** Từ 8 lên 9 màn, mỗi bước riêng của các màn cũ dạy được ít hơn: $k$ từ 0,8 tới 1,5, trung vị khoảng 1,3. Phần cố hữu do chia ngân sách đổi chính sách chỉ khoảng 9/8 = 1,13; phần còn lại chưa rõ nguồn. Vì thế chi phí biên của màn thứ 9 xấp xỉ:
   - chi phí riêng: khoảng 1,5M;
   - cộng phần làm chậm các màn khác: khoảng 0,3 × 5,6M ≈ 1,7M.

   Tổng khoảng 3M bước, gấp đôi ước tính ban đầu.
2. **Luật $q_{150}$ đúng thứ tự, nhưng chi phí phải nhân với $k$ của lượt đông màn.**
   - Với 7 màn cũ ở chặng 1, chi phí theo luật lệch chi phí thật trong khoảng ±40%.
   - 7-1: luật cho 1,08M, thật ra khoảng 1,5M.
   - 1-4: luật đoán đúng đây là màn rẻ nhất, nhưng chi phí thật (436k) gấp 3 lần luật (0,14M). Một phần là do dao động của luật chia bước (Mục 7, chặng 2).
3. **Chạy theo chặng với luật chốt trước có ích.**
   - Ở 4M, luật phát hiện chậm (kiểm (b) sai).
   - Ở 6,5M, luật giữ lại 3,5M bước chưa tiêu để chọn cách dùng tốt hơn, thay vì chạy mù tới 10M.
   - Luật cũng ngăn việc đọc điểm chấm rồi mới quyết.
4. **Đổi nhiều thứ cùng lúc thì không quy được nguyên nhân.** So với lượt 8 màn, lượt này đổi cùng lúc tập màn, cách đổi màn, chia bước từ bước 0, sàn và trần, và thiết bị. $k$ ≈ 1,3 không gán được cho thứ nào. Lần sau, mỗi lượt chỉ đổi một thứ, hoặc chạy hai nhánh ngắn để so (như C).
5. **Tỉ lệ chạm cờ lúc học dao động mạnh, và điểm chấm ở giữa lượt lệch nó tới ±0,15.**
   - Ví dụ dao động: 1-4 đi 0,61 → 0,28 → 0,87; 5-2 đi 0,51 → 0,39.
   - Luật quyết định cần làm mượt.
   - Mô hình dự báo phải neo vào điểm đo: $k$ ước theo $q$ lệch điểm đo tới 0,3 ở 3-1 và 5-2.
   - Nên báo một khoảng qua nhiều giả định, không báo một con số.
6. **Đừng trông vào việc điểm chấm cao hơn lúc học.** Cuối lượt 8 màn, độ chênh chỉ +0,015. Con số +0,05 của phép thử 1 là lạc quan.
7. **Bước đã tiêu không phải lý do để giữ một màn.** Cái phải so là bước còn lại cho ra bao nhiêu màn. Tuy vậy, 5-2 ở lượt này không chậm hơn lượt cũ khi so ở cùng bước riêng, nên giữ 5-2 không phải là nguyên nhân chính làm lượt chậm.
8. **Về máy.**
   - GPU nhanh khoảng 1,8 lần CPU (245–267 so với 139 bước/giây).
   - GPU chỉ chạy 6–57% vì trình giả lập NES chạy trên CPU.
   - Chia 18 × 256 hay 36 × 128 chỉ đổi thời gian chạy, không đổi việc học (cùng 4.608 mẫu mỗi lần cập nhật).
   - Canh nhiệt và nguồn điện bằng script riêng, dừng cứng bằng `stop_at_step` (không dùng SIGINT), và mỗi lúc chỉ một lượt huấn luyện. Cách này chạy được nhiều giờ khi không có người trông.

### 8.5 Chờ Dũng quyết

| Phương án | Tốn | Kỳ vọng |
|---|---|---|
| **A. Chia theo khoảng cách tới đích, 2 chặng (khuyên)** | sửa 1 dòng mã + cấu hình mới; khoảng 4 giờ | nếu không quên nhiều: 7,5–8,1 màn, P(≥ 8/9) khoảng 55–76% với độ chênh cuối lượt 8 màn (18–30% nếu độ chênh như ở 6,5M) |
| B. Chạy tiếp không đổi | khoảng 4 giờ | 6,8–7,3 màn, P(≥ 8/9) khoảng 19–47% với độ chênh cuối lượt 8 màn (9–20% nếu độ chênh như ở 6,5M) |
| C. Phép thử tách nguyên nhân (làm thêm, không thay A/B) | khoảng 2,2 giờ | biết có nên giữ mỗi môi trường một màn ở lượt sau không |
| Dừng ở đây | 0 | mạng 6,5M được 2/9; mạng tốt nhất vẫn là lượt 8 màn |

Mọi số kỳ vọng ở đây đến từ phép phát lại (Mục 7), không phải số đo, và mới có một seed huấn luyện.

### 8.6 Chặng 4: phương án A (Dũng duyệt 30/11/2026; ghi trước khi chạy)

Dũng chọn A và giao: "chủ động làm và kiểm soát, để đạt kết quả tốt nhất".

Các script phân tích nhắc tới ở Mục 6–8 (`stage1_compare.py`, `fit_k.py`, `replay_branch.py`, `replay_from4m.py`, `decide_6m5.py`, `decide_alt.py`, `check_state.py`, `gap_old.py`, `traj9.py`, `remedy_replay.py`, `predict_gap.py`) nằm ở `experiments/more_levels_analysis/`. Chạy chúng từ gốc repo, trong WSL, bằng `~/.venvs/mario-ppo/bin/python`. Chúng đọc trạng thái **hiện tại** của `runs/more-levels/nine-from-scratch`, nên chạy lại sau chặng 4 sẽ cho số khác số ghi ở Mục 7–8.

**Đổi gì.**
- **Mã.** `mario_ppo/train_joint.py` có hàm mới `allocation_weights` và khóa tùy chọn `allocation.target`. Trọng số là max(0, target − tỉ lệ chạm cờ); màn có ít hơn `min_episodes` lượt nhận trọng số `target`. Mặc định `target` = 1,0, cho đúng luật cũ.
- **Bài kiểm.** Thêm vào `tests_group/test_train_joint.py`, gồm cả việc ghi rõ `target: 1.0` cho đúng từng dòng `allocation.csv` như khi không có khóa. Có 11/12 bài đúng. Bài sai là `test_single_level_gives_the_same_numbers_as_train`, đã sai từ trước: nó cũng sai trên mã của commit c61f4e5 và trên mã ngay trước thay đổi này. Bài đó chỉ chạy một màn không có `allocation`, nên không dính tới thay đổi; nguyên nhân chưa tìm.
- **Cấu hình.** `configs/group-9-levels-gap.yaml` chỉ khác cấu hình chặng 1–3 ở `target: 0.9`. `configs/group-9-levels-gap-floor5.yaml` thêm sàn 5% cho luật quên dưới đây. Cấu hình đã lưu của chặng 1–3 ở `config-stage1.yaml` và `config-stage2-3.yaml` trong thư mục lượt.
- **Đúng luật đề.** Đây là mẹo chỉ dùng khi học. Mạng vẫn chỉ nhận khung hình; `evaluate.py` không đổi. Đổi cấu hình giữa các chặng được phép theo Quy định 3.4 và 3.5.4.

**Chặng** (dừng cứng; mỗi chặng nối tiếp checkpoint cuối của chặng trước, `bash experiments/start_more_levels.sh nine-next <cấu hình> <mốc dừng | end>`):

| Chặng | Bước | Cấu hình |
|---|---|---|
| 4a | 6.501.888 → 7.252.992 | `group-9-levels-gap.yaml` (sàn 3%) |
| 4b | 7.252.992 → 8.004.096 | theo luật quên |
| 4c | 8.004.096 → 9.999.360, rồi chấm checkpoint cuối | theo luật quên |

**Luật quên** (chốt trước, xét ở cuối 4a và 4b):
- Năm màn đã thạo hoặc gần thạo ở 6,5M là 1-1, 3-2, 4-1, 6-1 và 1-4.
- Nếu một màn trong số đó có chạm cờ lúc học dưới 0,70 (100 lượt gần nhất, làm mượt 9 dòng, ở dòng cuối chặng), thì từ chặng sau dùng sàn 5% và giữ tới hết.
- Nếu không thì giữ sàn 3%.

Không có luật bỏ màn: Dũng đã chốt "không bỏ màn nào".

**Dự đoán ghi trước** (`predict_gap.py`, phát lại với cách chia mới, sàn 3%; hai cách ước $k$ là theo $q$ / đường đi qua điểm đo):

| Màn | Phần bước đầu chặng | 7,25M | 8,0M | 9.999.360 |
|---|---|---|---|---|
| 1-1 | 6–7% | 0,81–0,83 | 0,81–0,85 | 0,84–0,88 |
| 3-1 | 8–17% | 0,77 | 0,80 | 0,87 |
| 3-2 | 3–4% | 0,88–0,91 | 0,88–0,94 | 0,91–0,98 |
| 4-1 | 5–7% | 0,76–0,84 | 0,84–0,88 | 0,89–0,91 |
| 5-1 | 17–19% | 0,44–0,60 | 0,61 | 0,79–0,88 |
| 5-2 | 19–26% | 0,35–0,47 | 0,45–0,59 | 0,68–0,80 |
| 6-1 | 3–6% | 0,81–0,90 | 0,81–0,90 | 0,90 |
| 1-4 | 4% | 0,90 | 0,91 | 0,93 |
| 7-1 | 23% | 0,39–0,40 | 0,56–0,58 | 0,83–0,84 |

- Phép phát lại bắt đầu từ đường mô hình, không từ số đo. Vì thế với $k$ theo $q$, nó cho 3-1 ở 0,77 ngay từ 7,25M, trong khi đo ở 6,5M mới 0,42 (Mục 7, "Kiểm độ vững").
- Phần bước thật sẽ khác bảng, vì bộ chia dùng tỉ lệ chạm cờ đo được của 100 lượt gần nhất, có nhiễu. Ngay sau mỗi lần nối tiếp, các màn chia gần đều cho tới khi mỗi màn có đủ 20 lượt.
- Kết quả chấm checkpoint cuối: khả năng lớn nhất là 8/9, với P(≥ 8/9) 55–76% theo độ chênh cuối lượt 8 màn (Mục 8.3). Màn dễ trượt nhất là 5-2, rồi 5-1.
- Tốc độ khoảng 265 bước/giây: 4a và 4b mỗi chặng khoảng 47 phút, 4c khoảng 2 giờ 5 phút; chấm thêm khoảng 16 phút.
- Nếu ≥ 8/9 màn ≥ 0,8 khi chấm (200 lượt) thì chạy phép thử 20 lượt với 10 seed (2026, 1–9) cho mỗi màn, bằng `experiments/eval_seeds.sh`.

**Kết quả chặng 4a** (02:29–03:11 UTC ngày 30/11, tức 09:29–10:11 giờ Việt Nam; dừng ở 7.252.992; 264–298 bước/giây; GPU 62–63 °C ở cuối chặng; cắm sạc; script canh máy không phải dừng lần nào). Số từ `stage_check.py 6501888`; chạm cờ lúc học tính trên 100 lượt gần nhất, làm mượt 9 dòng.

| Màn | Chạm cờ lúc học, 6,5M → 7,25M | Dự đoán ở 7,25M | Bước riêng thêm | Phần bước trong chặng |
|---|---|---|---|---|
| 1-1 | 0,78 → 0,88 | 0,81–0,83 | 43k | 6% |
| 3-1 | 0,42 → 0,65 | 0,77 | 133k | 18% |
| 3-2 | 0,90 → 0,96 | 0,88–0,91 | 26k | 3% |
| 4-1 | 0,84 → 0,82 | 0,76–0,84 | 48k | 6% |
| 5-1 | 0,44 → 0,50 | 0,44–0,60 | 129k | 17% |
| 5-2 | 0,39 → 0,51 | 0,35–0,47 | 122k | 16% |
| 6-1 | 0,79 → 0,86 | 0,81–0,90 | 45k | 6% |
| 1-4 | 0,87 → 0,79 | 0,90 | 62k | 8% |
| 7-1 | 0,23 → 0,34 | 0,39–0,40 | 142k | 19% |

- **Luật quên không báo.** Năm màn canh đều ≥ 0,79, thấp nhất là 1-4. Theo luật, giữ sàn 3%.
- **Bốn màn chưa thạo nhận 70% số bước**, tăng từ 65% ở chặng 3, và cả bốn đều lên. 5-2 nhanh hơn dự đoán. 3-1 và 7-1 chậm hơn.
- **Chặng 4b** bắt đầu lúc 03:12 UTC, `nine-next configs/group-9-levels-gap.yaml 8000000`.

**Kết quả chặng 4b** (03:12–03:52 UTC ngày 30/11, tức 10:12–10:52 giờ Việt Nam; dừng ở 8.004.096; tới 312 bước/giây; GPU 62–68 °C; cắm sạc; script canh máy không phải dừng lần nào):

| Màn | Chạm cờ lúc học, 7,25M → 8,0M (làm mượt 9 dòng) | Chạm cờ trung bình mọi lượt: 5,0–6,5M / 6,5–7,25M / 7,25–8,0M | Dự đoán ở 8,0M | Phần bước trong chặng |
|---|---|---|---|---|
| 1-1 | 0,88 → 0,80 | – | 0,81–0,85 | 6% |
| 3-2 | 0,96 → 0,90 | – | 0,88–0,94 | 4% |
| 4-1 | 0,82 → 0,91 | – | 0,84–0,88 | 4% |
| 6-1 | 0,86 → 0,91 | – | 0,81–0,90 | 4% |
| 1-4 | 0,79 → 0,89 | – | 0,91 | 5% |
| 3-1 | 0,65 → 0,51 | 0,17 / 0,36 / 0,46 | 0,80 | 18% |
| 5-1 | 0,50 → 0,49 | 0,27 / 0,43 / 0,42 | 0,61 | 21% |
| 5-2 | 0,51 → 0,46 | 0,37 / 0,44 / 0,47 | 0,45–0,59 | 19% |
| 7-1 | 0,34 → 0,48 | 0,18 / 0,32 / 0,44 | 0,56–0,58 | 20% |

- **Luật quên không báo.** Năm màn canh ở 0,80–0,91. Giữ sàn 3%.
- **Bốn màn chưa thạo nhận 78% số bước, nhưng lên chậm hơn dự đoán.** Số ở cột làm mượt 9 dòng dao động mạnh, vì mỗi màn chỉ có 30–60 lượt trong một khoảng 250 nghìn bước. Trung bình trên mọi lượt của cả chặng (`zone_hazards.py`) ổn định hơn:
  - 3-1 và 7-1 vẫn lên khoảng +0,10 mỗi 0,75M bước;
  - 5-2 lên +0,03;
  - 5-1 đứng yên.
- **Vùng chết** (`zone_hazards.py`, $d_z$ ở 7,25–8,0M):
  - 3-1: các vùng 2560–3071 giảm mạnh (0,48–0,54 → 0,16–0,20).
  - 7-1: vùng 2560–2815 giảm mạnh (0,48 → 0,17), vùng 2048–2303 giảm ít (0,34 → 0,27).
  - 5-1: vùng 1792–2047 đứng ở 0,21.
  - 5-2: vùng 1792–2047 tăng từ 0,14 lên 0,19.
- **Ước lượng mới, theo đà của trung bình từng chặng** (đoán thô, chưa phải phát lại): ở 9.999.360, 3-1 và 7-1 khoảng 0,7–0,75, 5-2 khoảng 0,55, 5-1 khoảng 0,45. Như vậy khả năng lớn nhất là 5–7/9 màn khi chấm, còn 8/9 khó. Lý do là tốc độ học tiếp tục giảm về 0 (4e-5 ở 8,0M), dù KL mỗi lần cập nhật vẫn khoảng 0,019–0,021.
- **Quyết định (theo luật đã chốt; không đổi tốc độ học hay entropy giữa chừng, vì chưa có phân tích cho các thay đổi đó):** chạy tiếp với sàn 3%. Thêm một mốc kiểm ở 9.004.032 với cùng luật quên, để giữ quyền nâng sàn nếu màn đã thạo tụt. Chặng 4c là 8.004.096 → 9.004.032; chặng 4d là 9.004.032 → 9.999.360, rồi chấm.

**Kết quả chặng 4c** (03:54–04:48 UTC ngày 30/11, tức 10:54–11:48 giờ Việt Nam; dừng ở 9.004.032; GPU 62–69 °C; cắm sạc; script canh máy không phải dừng lần nào). Hai cột chạm cờ: làm mượt 9 dòng ở cuối chặng, và trung bình mọi lượt của từng chặng (`zone_hazards.py`).

| Màn | Lúc học ở 9,0M (làm mượt) | Trung bình mọi lượt: 6,5–7,25M / 7,25–8,0M / 8,0–9,0M | Phần bước trong 4c | Phần mục tiêu ở cuối 4c |
|---|---|---|---|---|
| 1-1 | 0,90 | 0,83 / 0,83 / 0,82 | 6% | 3% |
| 3-2 | 0,90 | 0,96 / 0,90 / 0,91 | 4% | 3% |
| 4-1 | 0,86 | 0,79 / 0,89 / 0,84 | 6% | 5% |
| 6-1 | 0,84 | 0,83 / 0,92 / 0,86 | 5% | 6% |
| 1-4 | 0,89 | 0,71 / 0,86 / 0,82 | 7% | 4% |
| **3-1** | **0,84** | 0,36 / 0,46 / 0,66 | 12% | 7% |
| 5-2 | 0,66 | 0,44 / 0,47 / 0,57 | 16% | 17% |
| 5-1 | 0,45 | 0,43 / 0,41 / 0,49 | 20% | 27% |
| 7-1 | 0,39 | 0,32 / 0,44 / 0,38 | 25% | 29% |

- **Luật quên không báo** (năm màn canh ở 0,84–0,90).
- **3-1 qua ngưỡng lúc học.** 5-2 lên khá: +0,10 trung bình, 0,66 ở cuối chặng.
- **7-1 và 5-1 không lên**, dù nhận 45% số bước của chặng. Vì cách chia theo khoảng cách tới 0,9, ở cuối 4c hai màn này được hẹn 56% số bước của chặng sau.

**Chặng 4d: dồn bước cuối cho màn gần ngưỡng (Claude quyết, 30/11/2026, theo giao của Dũng "chủ động làm và kiểm soát, để đạt kết quả tốt nhất"; ghi trước khi chạy).** Thay cho chặng 4d với sàn 3% đã ghi ở trên.
- **Vì sao đổi.** Mục tiêu là *số màn* ≥ 0,8 (bài cái túi, Mục 2). Với 995 nghìn bước còn lại và tốc độ học từ 2e-5 giảm về 0, 7-1 (0,39) và 5-1 (0,45) gần như không thể tới 0,8. Ở chặng 4c, với 20–25% số bước mỗi màn, hai màn này đứng yên. Bước nên dồn cho:
  - 5-2: 0,57–0,66, màn duy nhất còn khả năng qua ngưỡng;
  - 3-1: vừa qua ngưỡng, cần giữ.

  Theo cách chia cũ, 3-1 chỉ còn được hẹn 7%.
- **Đổi gì.**
  - Thêm khóa tùy chọn `allocation.focus` vào `train_joint.py`. Chỉ các màn trong danh sách có trọng số; màn khác giữ sàn, vẫn được học, không bỏ màn nào. Bài kiểm ở `tests_group/test_train_joint.py`: 11/12 đúng, bài sai là bài cũ đã nói ở trên.
  - Cấu hình `configs/group-9-levels-endgame.yaml`: sàn 5%, trần 0,45, `target` 0,9, `focus` 3-1 và 5-2.
  - Với số ở cuối 4c, phần bước là: 5-2 45%, 3-1 20%, mỗi màn trong bảy màn kia 5%.
- **Vì sao sàn 5%.** Ở chặng 4c, 4-1, 6-1, 1-4 nhận 5–7% mà trung bình vẫn tụt 0,04–0,06. Ở 6,5M, ba màn này lại chấm thấp hơn lúc học 0,10–0,13. Sàn 5% giữ cho chúng gần đúng phần bước cũ.
- **Rủi ro.**
  - 7-1 và 5-1 có thể tụt. Chúng không qua ngưỡng ở cả hai cách, nên số màn không đổi.
  - 5-2 nhận 45% có thể kéo lệch chính sách chung. Ở các chặng trước, màn nhận tới 25% cũng chưa làm màn khác tụt rõ.
- **Dự đoán ghi trước.**
  - 5-2 nhận khoảng 450 nghìn bước riêng, gần gấp ba chặng 4c (161k cho +0,10). Nếu tiến bộ tỉ lệ với số bước riêng thì 5-2 tới khoảng 0,85 lúc học; nếu tỉ lệ với bước riêng × tốc độ học thì khoảng 0,70. Khả năng 5-2 ≥ 0,8 khi chấm khoảng 30–40%.
  - 3-1 giữ 0,8–0,9. Năm màn canh giữ ≥ 0,8 lúc học.
  - 7-1 và 5-1 ở 0,3–0,45.
  - Khi chấm: khả năng lớn nhất là 6/9 (1-1, 3-2, 4-1, 6-1, 1-4, 3-1), 7/9 nếu 5-2 qua. 8/9 gần như không còn. Cũng có thể mất một trong 4-1, 6-1, 1-4 nếu điểm chấm vẫn thấp hơn lúc học như ở 6,5M.
- **Chạy:** `bash experiments/start_more_levels.sh nine-next configs/group-9-levels-endgame.yaml end`, tới 9.999.360, rồi tự chấm checkpoint cuối (100 lượt seed 7 + 100 lượt seed 11 mỗi màn).

**Kết quả chặng 4d** (04:53–05:46 UTC ngày 30/11, tức 11:53–12:46 giờ Việt Nam; chấm xong lúc 06:03 UTC; dừng ở 9.999.360; 256–302 bước/giây; GPU tối đa 69 °C; cắm sạc suốt; script canh máy không phải dừng lần nào). Số từ `stage_check.py 9004032` và `zone_hazards.py` (đoạn 9,0–10,0M).

| Màn | Chạm cờ lúc học, 9,0M → 9.999.360 (làm mượt 9 dòng) | Trung bình mọi lượt, 9,0–10,0M | Bước riêng thêm | Phần bước trong chặng | Dự đoán ghi trước |
|---|---|---|---|---|---|
| 1-1 | 0,90 → 0,93 | – | 56k | 6% | ≥ 0,8 |
| 3-1 | 0,84 → 0,94 | 0,88 | 149k | 15% | 0,8–0,9 |
| 3-2 | 0,90 → 0,93 | – | 57k | 6% | ≥ 0,8 |
| 4-1 | 0,86 → 0,92 | – | 52k | 5% | ≥ 0,8 |
| 5-1 | 0,45 → 0,63 | 0,57 | 62k | 6% | 0,3–0,45 |
| **5-2** | **0,66 → 0,67** | 0,61 | 443k | 44% | 0,70–0,85 |
| 6-1 | 0,84 → 0,95 | – | 61k | 6% | ≥ 0,8 |
| 1-4 | 0,89 → 0,92 | – | 56k | 6% | ≥ 0,8 |
| 7-1 | 0,39 → 0,43 | 0,43 | 59k | 6% | 0,3–0,45 |

- **3-1 chỉ nhận 15%, không phải 20%.** Khi 3-1 vượt 0,9 lúc học thì trọng số của nó bằng 0. Phần dư trên trần của 5-2 khi đó chia đều cho tám màn kia, nên mỗi màn nhận 5–6% thay vì 5%.
- **Tám màn lên, kể cả những màn chỉ có sàn 5%.** 5-1 lên +0,18 với 62k bước riêng. Ở chặng 4c, nó nhận 20% số bước mà chỉ lên ít: trung bình mọi lượt 0,41 → 0,49, còn số làm mượt cuối chặng đi 0,49 → 0,45.
- **5-2 không lên dù nhận 44% số bước.** Vùng x 1792–2047 vẫn chết 18% số lượt tới vùng, như hai chặng trước (0,19 và 0,19). Ở đoạn này có 1.923 lượt, nên đây không phải nhiễu.
- **KL mỗi lần cập nhật giảm dần về 0:** 0,008 ở 9,05M, 0,006 ở 9,25M, 0,006 ở 9,5M, 0,002 ở 9,75M, 0,000 ở 9.999.360. Tốc độ học giảm tuyến tính về 0, nên ở chặng này chính sách gần như không đổi được nữa.

**Chấm checkpoint cuối 9.999.360** (100 lượt seed 7 + 100 lượt seed 11 mỗi màn; `final_more_levels.py`):

| Màn | Lượt 8 màn, checkpoint cuối 9.998.336 | Lượt 9 màn ở 6.501.888 | **Lượt 9 màn ở 9.999.360** (seed 7 / seed 11) | Chạm cờ lúc học, cuối | Đạt ≥ 0,8 |
|---|---|---|---|---|---|
| 1-1 | 195/200 | 186/200 | **188/200** (94 / 94) | 0,93 | ✓ |
| 3-1 | 197/200 | 74/200 | **183/200** (92 / 91) | 0,94 | ✓ |
| 3-2 | 194/200 | 190/200 | **198/200** (98 / 100) | 0,93 | ✓ |
| 4-1 | 199/200 | 147/200 | **189/200** (95 / 94) | 0,92 | ✓ |
| 5-1 | 179/200 | 101/200 | 137/200 (71 / 66) | 0,63 | ✗ |
| 5-2 | 150/200 | 100/200 | 134/200 (62 / 72) | 0,67 | ✗ |
| 6-1 | 198/200 | 132/200 | **190/200** (94 / 96) | 0,95 | ✓ |
| 1-4 | không học | 152/200 | **188/200** (93 / 95) | 0,92 | ✓ |
| 7-1 | không học | 57/200 | 89/200 (43 / 46) | 0,43 | ✗ |
| 2-1 | 2/100 (seed 7) | không học | không học | – | – |
| **Số màn ≥ 0,8** | **6/8** | **2/9** | **6/9** | | |
| Tổng tỉ lệ chạm cờ (số màn qua kỳ vọng nếu chơi mỗi màn một lượt) | 6,58 | 5,70 | **7,48** | | |

- **Không chạy phép thử 20 lượt với 10 seed**, vì chỉ có 6/9 màn đạt, dưới mốc 8/9 đã chốt.
- **Hai seed chấm khớp nhau**, lệch nhiều nhất 10 lượt (5-2: 62 và 72).
- **Điểm chấm cao hơn lúc học +0,018 trung bình (độ lệch chuẩn 0,027)**, giống hệt cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027). Ở 6,5M, độ chênh là +0,003 với độ lệch chuẩn 0,098. Nỗi lo 4-1, 6-1, 1-4 chấm thấp hơn lúc học không xảy ra.
- **Màn trượt chết ở đâu khi chấm** (vùng 256 px, các vùng chính):
  - 5-2: x 1792–2047 (24 trong 66 lượt trượt), 2304–2559 (14), 2816–3071 (10).
  - 5-1: x 2560–2815 (18 trong 63), 1792–2047 (16), 2304–2559 (9).
  - 7-1: x 2048–2303 (36 trong 111), 1280–1535 (27), 2560–2815 (23).
  
  Trừ 7-1 ở x 1280–1535, đây cũng là các vùng có $d_z$ cao nhất lúc học (Mục 8.6, chặng 4b), và $d_z$ của chúng đổi ít suốt 3,5M bước cuối.

**So với dự đoán ghi trước.**

| Dự đoán | Thật | Đúng? |
|---|---|---|
| Chặng 4d: khả năng lớn nhất 6/9, đúng sáu màn 1-1, 3-2, 4-1, 6-1, 1-4, 3-1 | 6/9, đúng sáu màn đó | ✓ |
| Chặng 4d: P(5-2 ≥ 0,8 khi chấm) 30–40%; lúc học 0,70–0,85 | 0,67 khi chấm, 0,67 lúc học | ✗ (5-2 đứng yên) |
| Chặng 4d: 3-1 giữ 0,8–0,9; năm màn canh ≥ 0,8 | 3-1 0,94; năm màn canh 0,92–0,95 | ✓ (tốt hơn dự đoán) |
| Chặng 4d: 5-1 và 7-1 ở 0,3–0,45 | 5-1 0,63; 7-1 0,43 | nửa đúng (5-1 lên bất ngờ) |
| Phương án A lúc duyệt (Mục 8.3): P(≥ 8/9) 55–76%, số màn kỳ vọng 6,3–8,4 | 6/9 | ✗ (rơi vào đầu thấp của khoảng) |
| Phép phát lại ở 9.999.360 (bảng đầu Mục 8.6): 5-1 0,79–0,88, 7-1 0,83–0,84, 5-2 0,68–0,80 | 0,63, 0,43, 0,67 | ✗ cho ba màn khó; đúng hoặc dưới thực tế cho sáu màn kia |

### 8.7 Kết luận lượt 9 màn và hướng tiếp (30/11/2026; chờ Dũng quyết)

#### 8.7.1 Kết quả

- **Mạng 9 màn ở 9.999.360 đạt 6/9 màn ≥ 0,8 khi chấm**: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Ba màn trượt là 5-1 (0,685), 5-2 (0,67) và 7-1 (0,445).
- **So với mạng 8 màn (6/8): cùng 6 màn qua, nhưng mạng 9 màn rộng hơn.** Nó qua thêm 1-4, mất 5-1 (0,895 → 0,685). Tổng tỉ lệ chạm cờ là 7,48 so với 6,58: 8/9 màn của mạng 9 màn ≥ 0,67, còn mạng 8 màn chỉ có 7/8 màn ≥ 0,75 và 2-1 gần như không qua (2%). Trên bảy màn chung, mạng 8 màn vẫn tốt hơn (93,7% so với 87,1% chạm cờ trung bình).
- **Phương án A đưa mạng từ 2/9 lên 6/9** trong 3,5M bước cuối. Thế nhưng nó không tới mức 8/9 đã dự đoán (P 55–76%).
- **Đã dùng hết trần 10M** (9.999.360 bước tổng trên đường huấn luyện). Không thể chạy tiếp đường này mà vẫn đúng trần.
- **Máy.** Cả lượt chạy theo 7 chặng, tổng cộng khoảng 9 giờ 55 phút trên GPU. GPU không quá 69 °C, máy cắm sạc suốt, script canh máy không phải dừng lần nào. Mỗi lúc chỉ có một lượt huấn luyện.
- **Đúng luật đề.** `experiments/check_rules.sh` báo không có điều sai. Mọi mẹo chỉ chạy khi học (`if not eval_mode`), mạng chỉ nhận khung hình, `evaluate.py`, `train.py` và `submission/` không đổi.
- **Chưa commit gì.** `check_rules.sh` nhắc rằng `mario_ppo/train_joint.py` có thay đổi chưa commit, trong đó có `allocation.target` và `allocation.focus`. Phải commit trước khi nộp bất kỳ mạng nào từ các lượt này, để checkpoint tái tạo được từ cấu hình (Quy định 3.5.4).

#### 8.7.2 Rút ra được gì (thêm vào Mục 8.4)

1. **Bước cuối lượt gần như không đổi được chính sách.** Tốc độ học giảm tuyến tính về 0, nên trong 1M bước cuối KL mỗi lần cập nhật chỉ còn 0,008 → 0. Dồn 44% số bước cho 5-2 ở đây không giúp gì. Muốn bước dồn cho màn khó có tác dụng, phải dồn khi tốc độ học còn cao, tức là trước khoảng 8M trong lịch hiện tại.
2. **Cuối lượt, mọi màn đã khá đều lên một chút, bất kể phần bước.** Tám màn lên +0,03 tới +0,18 ở chặng 4d, kể cả những màn chỉ có sàn 5%. Lý do có thể là tốc độ học và hệ số entropy cùng giảm, nên chính sách bớt ngẫu nhiên. Vì thế tỉ lệ chạm cờ lúc học ở giữa lượt đánh giá thấp mức cuối lượt của các màn đã khá. Đây là phỏng đoán, chưa kiểm.
3. **Màn khó kẹt ở một hai vùng cố định.** $d_z$ của 5-2 ở x 1792–2047 nằm ở 0,18–0,19 suốt 2,75M bước cuối, dù số lượt mỗi đoạn tăng từ khoảng 700 lên 1.900. Với 7-1, vùng x 2048–2303 nằm ở 0,27–0,30. Thêm bước khi tốc độ học thấp không phá được các vùng này. Cần xem tận mắt vì sao Mario chết ở đó (video lúc chấm), trước khi đoán cách chữa.
4. **Phép phát lại theo đường học của lượt 8 màn quá lạc quan với màn khó.** Nó giả định đường học của lượt 9 màn chỉ là đường của lượt 8 màn kéo giãn theo $k$, nên tiếp tục lên. Thực tế 5-1, 5-2, 7-1 đi ngang khi tốc độ học thấp. Với sáu màn đã khá, phép phát lại đúng hoặc còn thấp hơn thực tế. Lần sau cần thêm một giả định "đi ngang" vào dải dự báo cho màn chưa tới 0,6.
5. **Độ chênh giữa điểm chấm và lúc học chỉ ổn định ở cuối lượt.** Ở cuối cả hai lượt, độ chênh là +0,015 tới +0,018 với độ lệch chuẩn 0,027. Ở giữa lượt (6,5M), độ lệch chuẩn là 0,098. Vì thế điểm chấm giữa lượt chỉ nên dùng để xem hướng, không nên dùng để dự báo từng màn.
6. **Luật dừng ở 6,5M đánh giá đúng khả năng 8/9** (P 32%; thật: không tới). Phương án A thì đánh giá quá cao, vì dựa trên cùng phép phát lại (điều 4).
7. **Thêm màn thứ 9 không làm tăng số màn qua trong 10M** (6 so với 6), nhưng làm tăng tổng tỉ lệ chạm cờ (7,48 so với 6,58). Giá phải trả là màn khó nhất của tập cũ (5-1, 5-2) xuống dưới ngưỡng.

#### 8.7.3 Chờ Dũng quyết

Đường huấn luyện này đã hết trần, nên mọi cải thiện tiếp theo cần một lượt mới từ đầu (≤ 10M). Cả hai mạng 6 màn đều đã có:
- mạng 9 màn: `runs/more-levels/nine-from-scratch/checkpoints/step_009999360.pt`;
- mạng 8 màn: `runs/8-levels/from-scratch-10m/checkpoints/step_009998336.pt`.

| Phương án | Tốn | Kỳ vọng (chưa phát lại; đoán thô) |
|---|---|---|
| **Dừng, chọn mạng 9 màn làm mạng nhiều màn của nhóm** | 0; phải commit `train_joint.py` và cấu hình nếu nộp | 6/9 màn, tổng chạm cờ 7,48 |
| Dừng, giữ mạng 8 màn | 0 | 6/8 màn, tổng chạm cờ 6,58; tốt hơn trên bảy màn chung |
| Phép thử C (Mục 8.3): hai nhánh 1M bước, môi trường cố định một màn so với đổi màn mỗi lượt | khoảng 2,2 giờ; bước không trừ vào trần | biết $k$ ≈ 1,3 có phải do đổi màn mỗi lượt không, trước khi chạy lượt mới |
| Lượt mới 9 màn từ đầu, áp các bài học trên: chia theo khoảng cách tới 0,9 từ sớm, dồn bước cho màn khó trước 8M, giữ mỗi môi trường một màn ở đầu lượt nếu phép thử C cho thấy có ích | khoảng 10 giờ máy, cộng 20 phút chấm | chưa ước được; cần phân tích và ghi dự đoán trước theo luật của nhóm |

Mọi số kỳ vọng ở bảng trên là đoán thô, chưa có phân tích. Mới có một seed huấn luyện cho mỗi lượt.

## 9. Phân tích kĩ 5-1 và 5-2 (30/11/2026; Dũng hỏi; không chạy huấn luyện nào)

Hai màn này quyết định câu hỏi "bỏ 7-1 thì có 8/8 không": sáu màn kia qua dễ ở cả hai mạng, còn 5-1 và 5-2 thì chưa
chắc. Mục này so **mạng 8 màn** (`runs/8-levels/from-scratch-10m`, checkpoint cuối 9.998.336) với **mạng 9 màn**
(`runs/more-levels/nine-from-scratch`, checkpoint cuối 9.999.360) trên hai màn đó.

### 9.1 Cách làm

Mọi công cụ dưới đây chỉ để chẩn đoán. Không gì ở đây dùng để huấn luyện, `evaluate.py` không đổi.

| Công cụ | Làm gì | Tệp ra |
|---|---|---|
| `experiments/death_look.py` | Chơi lại đúng 200 lượt chấm (seed 7 và 11). Ghi lý do chết (địch, hố) đọc từ RAM, và ảnh 61/41/21/1 khung hình trước lúc chết. | `runs/more-levels/nine-from-scratch/eval/deaths-<màn>-seed<7,11>/` |
| `experiments/level_map.py` | Vẽ bản đồ cả màn, chồng tỉ lệ chết có điều kiện khi chấm theo từng khoảng 32 px. Sửa 30/11: lọc theo màn, vì thư mục chấm của lượt nhiều màn chứa tệp của mọi màn. | `docs/reports/figures/5-1-map.png`, `5-2-map.png` |
| `experiments/more_levels_analysis/spot_hazards.py` | Tỉ lệ chết lúc học ở từng điểm, theo từng khoảng 0,5M bước tổng, từ `episodes.csv` của lượt 9 màn. | in ra màn hình |
| `experiments/more_levels_analysis/policy_profile.py` (mới) | Chơi lại 100 lượt chấm, ghi độ chắc của chính sách ở từng bước. Với mỗi lượt chết ở bước T: phát lại đúng các hành động tới T − k (k = 6, 16, 40), rồi chơi tiếp bằng (a) hành động mạnh nhất, (b) lấy mẫu lại 4 lần. Nếu từ đó qua được chỗ chết thì cái chết là do lấy mẫu xui; nếu không thì mạng chưa biết cách qua từ trạng thái đó. Phát lại đã kiểm: x cuối trùng tệp chấm ở 6/6 lượt. | `runs/*/eval/profile/<màn>-seed<7,11>.json`; tóm tắt bằng `profile_report.py` |
| `experiments/noop_sweep.py` | Chơi đủ 31 giá trị NOOP, mỗi giá trị 10 lượt lấy mẫu và 1 lượt luôn chọn hành động mạnh nhất. | `runs/more-levels/nine-from-scratch/eval/noop-sweep-<màn>/` |

### 9.2 Mario chết ở đâu, vì sao

Số khi chấm: lượt chết ở điểm / lượt tới điểm, gộp seed 7 và 11 (200 lượt mỗi mạng). "Lúc học" là tỉ lệ chết ở điểm đó
trong `episodes.csv` của lượt 9 màn.

**5-2** (cờ ở x 3193):

| Điểm | Thứ giết Mario (xem ảnh) | Mạng 8 màn | Mạng 9 màn | Lúc học, lượt 9 màn |
|---|---|---|---|---|
| x 1856–2015 | Hai anh em Búa (Hammer Bro) đứng trên hai dãy gạch, ngay sau ống có cây ăn thịt. Mario nhảy qua ống rồi đáp trúng Búa Bro trên nền, hoặc nhảy lên dãy gạch và đụng Búa Bro ở đó. | 10/194 (5%) | **24/186 (13%)** | 0,12–0,21 **đứng yên** từ 5M tới 10M |
| x 2336–2495 | Đám bọ đen (Buzzy Beetle) rồi một hố rộng. Mario giẫm bọ, đi chậm lại và rơi xuống hố, không nhảy. | 1/181 (0,6%) | **14/160 (9%)** | 0,88 → 0,05–0,08 |
| x 2912–3071 | Bậc thang cuối, rùa có cánh bay lên xuống; Mario chạm rùa giữa không trung hoặc rơi vào khe giữa bậc thang (report-5-2, Mục 5). | **20/170 (12%)** | 10/144 (7%) | 0,84 → 0,02–0,07 |
| Phần còn lại | Rải rác, không chỗ nào quá vài lượt | sống 0,90 | sống 0,91 | |
| **Chạm cờ** | | 150/200 | 134/200 | |

- **Mỗi mạng kẹt ở một điểm khác nhau.** Mạng 8 màn qua Búa Bro tốt nhưng kẹt ở bậc thang cuối: khi chấm bằng seed 7, tỉ lệ chết ở đó là 13–21% ở mọi checkpoint từ 6,3M tới cuối lượt (seed 11 ở checkpoint cuối chỉ 2%; report-5-2, Mục 5). Mạng 9 màn qua bậc thang khá hơn nhưng kẹt ở Búa Bro.
- **Chết ở Búa Bro phụ thuộc thời điểm.** Ở mạng 9 màn, 19/24 lượt chết ở đó rơi vào 8 giá trị NOOP (0, 7, 10, 22, 24, 25, 29, 30); 20 giá trị NOOP khác không chết lần nào. Vị trí và lúc nhảy của Búa Bro lúc Mario tới đổi theo số khung hình đã trôi, còn mạng đi một đường gần như cố định. Ở mạng 8 màn, NOOP 29 cũng luôn chết ở đúng chỗ này (report-5-2, Mục 5).
- **Có một sàn khoảng 10% chết rải rác ở cả hai mạng.** Ngay cả khi ba điểm trên đều sạch, 5-2 cũng chỉ khoảng 0,90.

**5-1** (cờ ở x 3177):

| Điểm | Thứ giết Mario | Mạng 8 màn | Mạng 9 màn | Lúc học, lượt 9 màn |
|---|---|---|---|---|
| x 1920–2015 | Sau một hố: ba Goomba rồi một rùa xanh; Mario giẫm Goomba rồi bật vào rùa | 1/192 (0,5%) | 11/183 (6%) | 0,75 → 0,06, giảm đều |
| x 2592–2687 | Hai ống có cây ăn thịt; Mario đáp lên ống đúng lúc cây trồi lên | 6/187 (3%) | 13/159 (8%) | 0,13 → 0,03, giảm chậm, nhiễu |
| x 2800–2911 | Rùa có cánh trước bậc thang | 2/181 (1%) | 6/143 (4%) | 0,27 → 0,07 |
| x 1696–1807 | Đoạn trước hố thứ hai (súng đạn Bill, Goomba) | 0/193 | 3/191 (2%) | 0,10 → 0,02 |
| Phần còn lại | Rải rác khắp màn (Goomba, rùa, đạn) | sống 0,94 | sống **0,84** | |
| **Chạm cờ** | | 179/200 | 137/200 | |

- **5-1 không có điểm nghẽn.** Mạng 9 màn kém mạng 8 màn ở *mọi* điểm, và ở mọi điểm tỉ lệ chết lúc học vẫn đang giảm khi lượt hết.
- Không giá trị NOOP nào làm 5-1 chết nhiều ở một điểm.

### 9.3 Chết vì không biết cách qua, hay vì lấy mẫu xui

`policy_profile.py`, mạng 9 màn, gộp seed 7 và 11. Mỗi ô là phần lượt chết qua được chỗ chết cũ khi chơi tiếp từ k bước
trước lúc chết.

| Màn, điểm | Lượt chết | Hành động mạnh nhất, từ 16 / 40 bước trước | Lấy mẫu lại, từ 16 / 40 bước trước |
|---|---|---|---|
| 5-2, Búa Bro | 24 | 67% / 71% | 56% / 56% |
| 5-2, hố sau đám bọ đen | 14 | 21% / **21%** | 13% / **18%** |
| 5-2, bậc thang cuối | 10 | 60% / 70% | 58% / 65% |
| 5-1, Goomba + rùa | 11 | 45% / **100%** | 52% / **91%** |
| 5-1, hai ống cây ăn thịt | 13 | 62% / 62% | 65% / **86%** |
| 5-1, chỗ khác (ngoài bốn điểm ở 9.2) | 30 | 60% / 83% | 70% / 78% |

Độ chắc của chính sách trên cả màn (entropy / xác suất hành động mạnh nhất / phần bước lấy mẫu trúng hành động khác):

| | Mạng 8 màn | Mạng 9 màn |
|---|---|---|
| 5-1 | 0,18 / 0,93 / 7% | **0,28 / 0,89 / 11%** |
| 5-2 | 0,17 / 0,93 / 7% | **0,25 / 0,90 / 10%** |

- **5-1: phần lớn cái chết là do lấy mẫu xui.** Lấy mẫu lại từ 40 bước trước cứu được 78–91% số lượt chết. Mạng biết đường, nhưng chưa đủ chắc: entropy 0,28, so với 0,18 ở mạng 8 màn. Đây là dấu hiệu của học chưa đủ, khớp với 9.2: mọi điểm còn đang giảm.
- **5-2, hố sau đám bọ đen: mạng không biết cách qua.** Từ 40 bước trước, cả hành động mạnh nhất lẫn lấy mẫu lại đều chỉ cứu khoảng 20%. Trạng thái lúc đó đã gần như chắc chết với chính sách này.
- **5-2, Búa Bro: nửa này nửa kia.** Khoảng 56–71% cứu được. Phần còn lại thua từ trước đó hơn 40 bước (khoảng 2,7 giây), tức là thua ngay từ lúc tới gần, theo thời điểm Búa Bro nhảy (9.2).
- Mạng 8 màn ở bậc thang cuối 5-2 (18 lượt, seed 7): từ 40 bước trước, hành động mạnh nhất cứu 39%, lấy mẫu lại cứu 57%. Đây cũng là một điểm nó chưa biết cách qua.

**Chấm đủ 31 giá trị NOOP** (`noop_sweep.py`, seed 7; mỗi giá trị NOOP 10 lượt lấy mẫu như `evaluate.py`, cộng 1 lượt luôn chọn hành động mạnh nhất). Số của mạng 8 màn lấy từ report-5-2, Mục 5.

| | Lấy mẫu, 310 lượt | Luôn chọn mạnh nhất, 31 lượt | Giá trị NOOP chạm cờ 0–2/10 khi lấy mẫu | Lấy mẫu, bỏ các giá trị đó |
|---|---|---|---|---|
| 5-1, mạng 9 màn | 223 = 71,9% | **31/31** | không có (thấp nhất 3/10) | – |
| 5-2, mạng 9 màn | 208 = 67,1% | **24/31** | **7, 8, 10, 22, 25 (0/10), 28 (2/10)** | 206/250 = 82% |
| 5-2, mạng 8 màn | 228 = 73,5% | 27/31 | 29 (0/10), 1 (2/10) | 226/290 = 78% |

- **5-1 của mạng 9 màn chết hoàn toàn do lấy mẫu.** Luôn chọn hành động mạnh nhất thì chạm cờ ở cả 31 thời điểm bắt đầu. Khi lấy mẫu, mọi thời điểm đều mất vài lượt (3–10/10), không thời điểm nào hỏng hẳn. Mạng chỉ cần chắc hơn.
- **5-2 của mạng 9 màn có sáu thời điểm bắt đầu "hỏng hẳn".** Ở sáu giá trị NOOP đó, gần như mọi lượt đều chết, kể cả khi luôn chọn hành động mạnh nhất. Chỗ chết rải ở Búa Bro, hố sau đám bọ đen và hố ở x 1082. Lệch NOOP làm đổi pha của mọi con địch so với Mario, nên đường đi quen của mạng đụng địch ở nhiều chỗ. Ở 25 thời điểm còn lại, mạng 9 màn được 82%.
- **Vì thế mạng 9 màn không thể qua 5-2 chỉ bằng cách chắc hơn:** chọn hành động mạnh nhất cũng chỉ được 24/31 = 77%. Mạng 8 màn thì ngược lại: chỉ một thời điểm hỏng hẳn, còn lại thua rải do lấy mẫu; chọn hành động mạnh nhất được 27/31 = 87%. Nếu chắc hơn, nó có thể qua 0,8.

### 9.4 Kết luận

1. **5-1 là màn "học chưa tới", không phải màn khó.** Mạng 8 màn đã qua (0,895). Mạng 9 màn biết đường qua cả 31 thời
   điểm bắt đầu (chọn hành động mạnh nhất: 31/31), nhưng chưa đủ chắc nên lấy mẫu làm chết khoảng 28%. Mọi tỉ lệ chết lúc
   học còn đang giảm. Với cùng số bước tính theo tốc độ học (khoảng 0,66–0,70M), mạng 9 màn học 5-1 kém hơn
   ($k$ ≈ 1,4; Mục 7). Thêm bước học khi tốc độ học còn cao là đủ, như ở lượt 8 màn.
2. **5-2 là màn khó thật.**
   - Mỗi mạng kẹt ở một điểm có địch đổi theo thời điểm: Búa Bro, hoặc rùa bay ở bậc thang cuối. Tỉ lệ chết ở điểm kẹt
     đứng yên hàng triệu bước.
   - Mạng 9 màn còn có sáu thời điểm bắt đầu hỏng hẳn (khoảng 19% số lượt chấm), nên kể cả chọn hành động mạnh nhất cũng
     chỉ được 77%. Mạng 8 màn gần hơn: chọn hành động mạnh nhất được 87%, phần hụt chủ yếu do lấy mẫu.
   - Có thêm sàn khoảng 10% chết rải rác.
   - Muốn ≥ 0,8 khi chấm, cần cùng lúc: Búa Bro ≤ 5%, hố ≤ 2%, bậc thang ≤ 5%, phần còn lại ≤ 7%
     (0,95 × 0,98 × 0,95 × 0,93 ≈ 0,82). Chưa mạng nào làm được điều đó ở mọi điểm. Lấy chỗ tốt nhất của cả hai mạng ở
     từng điểm (5%, 0,6%, 7%) và sàn 0,90 thì được khoảng 0,79, vẫn dưới ngưỡng.
3. **Hệ quả cho câu hỏi "bỏ 7-1 thì có 8/8 không".** Ước tính trước của mình cho 5-2 (50–60%) là lạc quan. Cả hai lượt đều
   cho thấy 5-2 kẹt ở một điểm hàng triệu bước, không phải chỉ thiếu bước. Mình hạ còn khoảng **35–45%** cho 5-2 và
   **khoảng 25%** (20–35%) cho 8/8. Kết quả dễ xảy ra nhất vẫn là 7/8, vì 5-1 nhiều khả năng qua lại (khoảng 85%).

### 9.5 Cách có thể giúp 5-2 (chưa chạy; cần phân tích và ghi dự đoán trước khi chạy)

| Cách | Nhắm vào | Bằng chứng hiện có | Rủi ro, chi phí |
|---|---|---|---|
| Bắt đầu lại từ ngay trước chỗ chết (`FailureRestart`, đã có ở `mario_ppo/wrappers.py`) | Búa Bro, hố sau bọ đen: cho mạng gặp lại đúng tình huống vừa thua, nhiều lần hơn | Ở 2-3: +0,075 khi chấm (z ≈ 1,7), nhưng mỗi lần tới từ lượt bắt đầu lại dạy được ít hơn (docs/optimize-1-1.md, Mục 23.5). Bằng chứng yếu. | `train_joint.py` chưa cho dùng cùng `allocation`; phải sửa mã và thêm bài kiểm |
| Dồn bước cho 5-2 khi tốc độ học còn cao (trước khoảng 8M) | Mọi điểm | Ở lượt 9 màn, bậc thang và hố giảm mạnh khi được học sớm; Búa Bro thì không | Không chắc phá được điểm kẹt |
| Hạ entropy cuối (`ent_coef_final` dưới 0,002) | Chết do lấy mẫu: 5-1, và 5-2 kiểu mạng 8 màn | 5-1 của mạng 9 màn: chọn hành động mạnh nhất 31/31, lấy mẫu 72%. 5-2 của mạng 8 màn: 87% so với 74%. Nhưng mạng 8 màn đã chắc hơn (entropy 0,18) với cùng lịch entropy, nên độ chắc có lẽ đến từ học đủ hơn là từ hệ số. | Có thể làm học chậm lại ở cuối; chưa thử lần nào |

- **Không làm:** nhân logits của mạng sau khi học để mạng chắc hơn. Cách đó cho điểm chấm cao hơn mà không qua huấn luyện, nên checkpoint không còn tái tạo được từ cấu hình (Quy định 3.5.4), và nó lách việc lấy mẫu của `evaluate.py`.
- Không có cách nào ở trên chắc chắn đưa 5-2 qua 0,8. Mọi số ở mục này mới từ một seed huấn luyện cho mỗi lượt.

## 10. Lượt 8 màn chạy từ đầu: kế hoạch (30/11/2026; ghi trước khi chạy; chờ Dũng duyệt)

Dũng hỏi bỏ 7-1 thì có 8/8 không, rồi giao viết kế hoạch, và chốt **chạy từ đầu** (bản đầu của mục này tách nhánh ở 2M
của lượt 8 màn cũ; Dũng không chọn cách đó). Tập màn: **1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4**, tức tập của lượt 9 màn
bỏ 7-1, cũng là tập của lượt 8 màn cũ với 2-1 thay bằng 1-4. Kế hoạch sửa theo các bài học ở Mục 8.7 và Mục 9.

### 10.1 Chạy từ đầu theo khuôn nào, vì sao

- **Theo khuôn của lượt 8 màn cũ, không theo khuôn của lượt 9 màn.**
  - 2M bước đầu: không chia bước theo tỉ lệ; môi trường thứ i chơi cố định màn thứ i mod 8, tức mỗi màn 2 môi trường và đúng 1/8 số bước.
  - Từ 2.002.944: chia bước theo tỉ lệ chạm cờ, mỗi môi trường đổi màn sau mỗi lượt chơi.
- **Vì sao chọn khuôn này.**
  - Lượt 8 màn cũ đã đưa 5-1 qua 0,8 (0,895) và 5-2 tới 0,75. Khi chọn hành động mạnh nhất, mạng đó qua 5-2 ở 87% thời điểm bắt đầu (Mục 9.3).
  - Lượt 9 màn chia bước từ bước 0 và đổi màn mỗi lượt ngay từ đầu. Nó học 5-1 và 5-2 chậm hơn ($k$ ≈ 1,4) mà chưa rõ vì sao. Mạng của nó kém chắc hơn, và có sáu thời điểm bắt đầu hỏng hẳn ở 5-2.
  - Cùng 4.096 mẫu mỗi lần cập nhật từ bước 0, nên mọi mốc kiểm trùng bước tổng của lượt cũ và so được trực tiếp. Chỉ khác là trong 2M đầu, 1-4 thay chỗ 2-1.
- **So với tách nhánh ở 2M:**
  - không phí 250k bước riêng cho 2-1, và 1-4 được học từ đầu;
  - đổi lại phải chạy đủ 10M bước (thêm khoảng 2 giờ máy), và 2M đầu không còn là đoạn đã biết chắc.
- **Ngân sách.** 2.441 lần cập nhật × 4.096 = **9.998.336 ≤ 10M**, đúng mốc cuối của lượt cũ. Lịch tốc độ học và entropy giống hệt lượt cũ.
- **Đúng luật đề.**
  - Học từ đầu, không nối tiếp checkpoint nào ngoài checkpoint của chính lượt này. Tái tạo được bằng hai tệp cấu hình theo thứ tự chặng (Quy định 3.5.3–3.5.4).
  - Mọi mẹo chỉ chạy khi học. `evaluate.py` không đổi.
  - Trước khi nộp mạng này phải commit `train_joint.py` và cấu hình.

### 10.2 Cấu hình: `configs/group-8-levels-scratch-0-2m.yaml` (chặng 1), `configs/group-8-levels-scratch.yaml` (từ 2M)

| Khóa | Lượt 8 màn cũ | Lượt mới | Vì sao |
|---|---|---|---|
| Màn | 8 màn có 2-1 | 2-1 → 1-4 | 2-1 tốn 2,04M bước riêng mà không qua (2%); 1-4 qua 0,94 ở lượt 9 màn với khoảng 0,75M bước riêng |
| 2M đầu | mỗi màn cố định 1 môi trường | mỗi màn cố định 2 môi trường | cùng 1/8 số bước mỗi màn |
| Chia bước từ 2M | luật (8), sàn 6%, trần 0,30 | `target` 0,9, sàn 3%, trần 0,45 | Mục 8.3–8.7: sàn 6% phí bước cho màn đã thạo; trần 0,30 giữ chậm màn khó nhất; bước dồn cho màn khó phải đến trước khi tốc độ học về 0 |
| Môi trường × bước | 8 × 512, CPU | 16 × 256, GPU | cùng 4.096 mẫu mỗi lần cập nhật, cùng 16 minibatch 256 mẫu; chỉ nhanh hơn |
| Tốc độ học, entropy, γ, λ, clip, mẹo (`max_no_progress_steps`, `flag_bonus`) | 2e-4 giảm về 0; 0,01 → 0,002; 0,9; 1,0; 0,15 | **giữ nguyên** | để đường học của lượt cũ còn là mốc so sánh; Mục 9.5 chưa đủ bằng chứng để đổi entropy |
| `checkpoint_every` | 100k | 500k | đỡ tốn chỗ; các mốc dừng vẫn có checkpoint |

**Không dùng ở lượt này:**
- `FailureRestart`: `train_joint.py` chưa cho dùng cùng `allocation`, và bằng chứng ở 2-3 còn yếu (Mục 9.5).
- Hạ entropy cuối: đổi thêm một thứ thì mất mốc so sánh. Mạng 8 màn cũ đã chắc (entropy 0,17–0,18) với lịch này.
- Dồn bước cuối lượt kiểu chặng 4d: Mục 8.7.2 cho thấy bước sau khoảng 9M gần như không đổi được chính sách.

### 10.3 Phép phát lại cách chia bước (`experiments/more_levels_analysis/replay_eight.py`)

Mô hình mới khác Mục 6 ở hai chỗ:
- Tiến bộ tính theo **bước riêng nhân tốc độ học** ($W$), vì bước lúc tốc độ học gần 0 gần như không dạy được.
- Sau chỗ cuối của đường học thật, có hai giả định: "đi ngang" và "theo đà".

**Kiểm mô hình.** Phát lại chính lượt 8 màn cũ cho $W$ của 5-2 là 737k (thật 735k), 5-1 673k (thật 663k), 2-1 872k (thật 842k).

`replay_eight.py --scratch`: 2M đầu chia đều 8 màn có 1-4, sau đó chia theo từng cách dưới đây.

| Cách chia từ 2M (sàn 3%) | $W$ của 5-2 tới 8M | $W$ cuối của 5-1 / 5-2 / 1-4 | 5-2 tới 0,8 lúc học (mô hình) |
|---|---|---|---|
| Lượt 8 màn cũ (thật) | 704k | 663k / 735k / – | 8,94M (lần đầu) |
| O1: luật (8), trần 0,35 (kế hoạch Mục 6) | 798–868k | 725–761k / 822–937k / 433–596k | 6,2–6,6M |
| O2: `target` 0,9, trần 0,35 | 809–979k | 706–747k / 833–1.049k / 419–579k | 5,7–6,0M |
| **O3: `target` 0,9, trần 0,45 (chọn)** | **808–1.039k** | 698–746k / 833–1.129k / 409–578k | 5,7–6,0M |
| Để so: O3 nếu tách nhánh ở 2M (bản đầu) | 780–943k | 683–721k / 805–1.033k / 376–551k | 6,2–6,5M |

- Khoảng là giữa hai giả định ("đi ngang" / "theo đà") và hai hệ số chi phí của 1-4 (1,0 và 1,5 lần lượt 9 màn).
- **O3 cho 5-2 nhiều bước học có hiệu lực nhất trước 8M: tới 1,48 lần lượt cũ.** 5-1 được ít nhất bằng lượt cũ (698k so với 663k). 1-4 được 409–578k, so với 417k ở lượt 9 màn, nơi nó đạt 0,94.
- Chạy từ đầu cho 5-2 nhiều hơn tách nhánh khoảng 30–100k, vì trong 2M đầu 1-4 học thay 2-1 nên cần ít bước hơn về sau.
- **Mô hình không trả lời được 5-2 có qua 0,8 không.** Theo giả định, 5-2 đứng ở 0,80 hoặc lên tới 0,95; đó là giả định chứ không phải dự báo. Mục 9 cho thấy 5-2 kẹt ở một điểm có địch đổi theo thời điểm, và mô hình không thấy điều đó. Đường học dùng ở đây lại lấy giá trị lớn nhất tích lũy, nên lạc quan: ở lượt cũ, 5-2 lúc học 0,77–0,80 mà khi chấm chỉ 0,735–0,75.

### 10.4 Dự đoán ghi trước

| Màn | Lượt 8 màn cũ khi chấm (200 lượt) | Dự đoán khi chấm checkpoint 9.998.336 | Khả năng ≥ 0,8 |
|---|---|---|---|
| 1-1, 3-1, 3-2, 4-1, 6-1 | 0,97–0,995 | ≥ 0,90 | khoảng 97% mỗi màn |
| 1-4 | – (lượt 9 màn: 0,94) | 0,85–0,95 | khoảng 90% |
| 5-1 | 0,895 | 0,85–0,93 | khoảng 85% |
| **5-2** | 0,75 (31 NOOP: 0,735) | **0,70–0,85** | **khoảng 40%** |

- **Số màn ≥ 0,8 khi chấm:** khả năng lớn nhất là **7/8**. P(8/8) khoảng **25%** (20–35%), P(≥ 7/8) khoảng 75%, kỳ vọng khoảng 7,0 màn. Mạng tốt nhất hiện có được 6 màn (6/8 và 6/9).
- **Lúc học, so với lượt cũ ở cùng bước tổng:**
  - Ở 2.002.944 (hết chặng 1), bảy màn cũ gần bằng lượt cũ. Lượt cũ ở đó có chạm cờ / q: 1-1 0,19 / 0,65; 3-1 0,00 / 0,39; 3-2 0,27 / 0,72; 4-1 0,23 / 0,75; 5-1 0,00 / 0,46; 5-2 0,00 / 0,37; 6-1 0,56 / 0,86.
  - 1-4 ở 2.002.944 có 250k bước riêng. **Kỳ vọng:** chạm cờ 0,4–0,8, q ≥ 0,6 (ở lượt 9 màn, 1-4 với 250k bước riêng được 0,70 / 0,95). **Ngưỡng báo động:** q < 0,3, khi đó dừng và phân tích lại. q ở giữa 0,3 và 0,6 nghĩa là lượt thấp hơn dự đoán nhưng vẫn đủ điều kiện đi tiếp.
  - 5-1 và 5-2 phải cao hơn lượt cũ từ 6,5M (lượt cũ ở 6,5M: 5-1 0,54, 5-2 0,54; ở 8,0M: 0,73 và 0,62).
  - 1-4 tới 0,8 lúc học trước 6,5M.
  - Các màn cũ đã thạo giữ ≥ 0,85 từ 8,0M.
- **Điểm kẹt của 5-2:** nếu tỉ lệ chết lúc học ở cả ba điểm (Búa Bro, hố sau bọ đen, bậc thang cuối) đều dưới 0,06 ở 8,0–10M, thì 5-2 có thể qua. Nếu một điểm đứng yên trên 0,10 như hai lượt trước, thì 5-2 sẽ ở 0,70–0,78.

### 10.5 Chặng và luật ghi trước

Dừng cứng bằng `stop_at_step`; từ chặng 2, mỗi chặng nối tiếp checkpoint cuối của chặng trước:
`bash experiments/start_more_levels.sh eight-scratch <mốc | end>` (chặng 1 phải là `2000000`)

| Chặng | Bước tổng | Cấu hình | Thời gian (khoảng 260–300 bước/giây) | Kiểm ở cuối chặng (`eight_check.py <đầu chặng>`) |
|---|---|---|---|---|
| 1 | 0 → 2.002.944 | `scratch-0-2m` (mỗi màn cố định 2 môi trường) | khoảng 2 giờ | luật chậm; 1-4: báo động nếu q < 0,3 (kỳ vọng q ≥ 0,6) |
| 2 | 2.002.944 → 4.001.792 | `scratch` (chia bước) | khoảng 2 giờ | luật chậm |
| 3 | 4.001.792 → 6.500.352 | `scratch` | khoảng 2,5 giờ | luật chậm, luật quên; so 5-1, 5-2 với dự đoán |
| 4 | 6.500.352 → 8.003.584 | `scratch` | khoảng 1,5 giờ | luật quên; tỉ lệ chết ở ba điểm của 5-2 |
| 5 | 8.003.584 → 9.998.336, rồi tự chấm | `scratch` | khoảng 2 giờ, cộng khoảng 20 phút chấm | – |

Tổng khoảng 10 giờ máy, cộng 20 phút chấm.

**Các luật:**
- **Luật chậm** (dừng để phân tích lại, không chạy tiếp): có ít nhất hai màn cũ mà tỉ lệ chạm cờ lúc học thấp hơn lượt cũ ở cùng bước quá 0,15, hoặc q thấp hơn quá 0,10.
  - Cả hai lượt dùng cùng một cửa sổ: trung bình 9 dòng kết thúc tại mốc kiểm. Lượt mới lấy 9 dòng cuối của chặng; lượt cũ lấy dòng ở mốc và 8 dòng trước nó.
  - Không dùng cửa sổ có tâm. Ở cuối chặng, cửa sổ đó chỉ còn 5 dòng thật, còn ở lượt cũ nó lấy cả 4 dòng sau mốc.
  - Sửa 30/11 theo nhận xét khi duyệt. Đã tự kiểm bằng cách so lượt cũ với chính nó ở 2.002.944 và 4.001.792: trùng từng số, luật không báo.
- **Luật quên:** một màn đã từng ≥ 0,9 lúc học mà ở cuối chặng dưới 0,70, thì từ chặng sau dùng sàn 5% (một tệp cấu hình chỉ đổi `floor`).
- **Không có luật bỏ màn.** Không đổi tốc độ học hay entropy giữa chừng.
- **Chấm:** chỉ checkpoint cuối, mỗi màn 100 lượt seed 7 + 100 lượt seed 11.
- **Nếu 8/8:** chạy phép thử 20 lượt với 10 seed (2026, 1–9) bằng `experiments/eval_seeds.sh`. Nếu dưới 8/8 thì không chạy phép thử; báo cáo bảng so sánh và chờ Dũng.
- **Máy:** mỗi lúc một lượt huấn luyện; script canh máy bật (nhiệt GPU, nguồn điện); máy cắm sạc.

### 10.6 Đã chuẩn bị (chưa chạy gì)

- `configs/group-8-levels-scratch-0-2m.yaml` và `configs/group-8-levels-scratch.yaml`. Đã kiểm không huấn luyện:
  - đúng 8 màn, mỗi màn 2 trong 16 môi trường ở chặng 1;
  - 4.096 mẫu mỗi lần cập nhật;
  - mốc cuối 9.998.336 nằm trên lưới (2.441 lần cập nhật); mốc dừng 2000000 rơi đúng 2.002.944.
- `experiments/start_more_levels.sh eight-scratch <mốc | end>`. Lệnh này chọn cấu hình theo **bước** của checkpoint mới nhất (sửa 30/11 theo nhận xét khi duyệt):
  - chưa có checkpoint, hoặc checkpoint dưới 2.002.944 (chặng 1 bị ngắt): chạy hoặc nối tiếp chặng 1 với cấu hình 0–2M, bắt buộc mốc 2000000;
  - từ 2.002.944 trở đi: nối tiếp với cấu hình có chia bước.
- `experiments/more_levels_analysis/eight_check.py`: kiểm cuối chặng, so với lượt cũ ở cùng bước tổng, in kết quả luật chậm và luật quên.
- `experiments/more_levels_analysis/replay_eight.py --scratch`: phép phát lại ở 10.3.
- Kiểm luật đề báo không có điều sai. Chưa commit gì.

### 10.7 Kết quả chặng 1 (30/11/2026, 0 → 2.002.944)

Chạy từ 13:14 tới 15:44 UTC (2 giờ 30 phút), trung bình 223 bước/giây (164 lúc đầu, khoảng 220 ở cuối). GPU 62–69 °C, máy
cắm sạc, script canh máy không phải dừng lần nào. Checkpoint `step_002002944.pt`.

`eight_check.py 0`: trung bình 9 dòng kết thúc tại 2.002.944, so với lượt 8 màn cũ ở cùng bước tổng.

| Màn | Chạm cờ mới / cũ | q mới / cũ | Nhận xét |
|---|---|---|---|
| 1-1 | 0,23 / 0,19 | 0,73 / 0,65 | ngang hoặc hơn |
| 3-1 | 0,00 / 0,00 | 0,30 / 0,39 | q thấp hơn 0,09, sát ngưỡng 0,10 |
| 3-2 | 0,70 / 0,27 | 0,90 / 0,72 | nhanh hơn nhiều |
| **4-1** | **0,04 / 0,23** | **0,61 / 0,75** | **chậm: chạm cờ thấp hơn 0,19, q thấp hơn 0,14** |
| 5-1 | 0,00 / 0,00 | 0,39 / 0,46 | q thấp hơn 0,07 |
| 5-2 | 0,00 / 0,00 | 0,51 / 0,37 | q cao hơn 0,14 |
| 6-1 | 0,67 / 0,56 | 0,90 / 0,86 | ngang hoặc hơn (ở 1,62M từng thấp hơn 0,33, rồi đuổi kịp) |
| 1-4 | 0,89 / – | 0,99 / – | vượt kỳ vọng (0,4–0,8; q ≥ 0,6) |

- **Luật chậm không báo:** chỉ một màn (4-1) lệch quá ngưỡng, luật cần ít nhất hai. **Luật quên không báo** (chưa màn nào từng ≥ 0,9).
- **1-4 học nhanh hơn dự đoán nhiều:** 0,89 với 250k bước riêng, so với 0,70 / 0,95 ở lượt 9 màn.
- **Nếu chạy chặng 2 với cấu hình đã định**, trọng số chia bước (target 0,9, sàn 3%) sau khi mỗi màn đủ 20 lượt trong cửa sổ, tính từ các số trên:
  - 3-1, 5-1, 5-2 khoảng 17,6% mỗi màn; 4-1 khoảng 17%; 1-1 khoảng 14%;
  - 6-1 khoảng 6,7%; 3-2 khoảng 6,3%; 1-4 khoảng 3% (sàn);
  - không màn nào chạm trần 0,45.
- **Đề xuất: giữ nguyên cấu hình cho chặng 2, không đổi trọng số hay thông số.**
  - Không luật nào báo.
  - Cách chia bước tự dồn bước cho đúng các màn đang chậm (4-1, 3-1, 5-1) và bớt cho các màn đã nhanh (1-4, 3-2, 6-1).
  - Đổi thêm một thứ thì mất mốc so sánh với lượt cũ, mà mốc này là cơ sở của các luật ở chặng sau.
- Dũng duyệt chạy chặng 2 với cấu hình giữ nguyên (30/11/2026): `bash experiments/start_more_levels.sh eight-scratch 4000000`, dừng ở 4.001.792.

### 10.8 Kết quả chặng 2 (30/11/2026, 2.002.944 → 4.001.792)

Chạy từ 15:50 tới 17:52 UTC (2 giờ 2 phút), trung bình 273 bước/giây. GPU 63–69 °C, máy cắm sạc, script canh máy không
phải dừng. Checkpoint `step_004001792.pt`.

`eight_check.py 2002944` (trung bình 9 dòng kết thúc tại 4.001.792) và bước riêng trong chặng (`allocation.csv`):

| Màn | Chạm cờ mới / cũ | q mới / cũ | Bước riêng trong chặng mới / cũ | Nhận xét |
|---|---|---|---|---|
| **1-1** | **0,56 / 0,72** | 0,85 / 0,88 | 221k / 184k | chậm hơn 0,16 (vừa quá ngưỡng), vẫn đang lên |
| 3-1 | 0,25 / 0,13 | 0,72 / 0,71 | 343k / 299k | hơn |
| 3-2 | 0,83 / 0,70 | 0,94 / 0,88 | 115k / 235k | hơn, với nửa số bước |
| 4-1 | 0,59 / 0,70 | 0,83 / 0,88 | 309k / 200k | đuổi gần kịp (ở 2M kém 0,19) |
| 5-1 | 0,17 / 0,21 | 0,71 / 0,69 | 349k / 275k | ngang, nhưng tốn hơn 27% bước |
| **5-2** | **0,00 / 0,08** | **0,64 / 0,72** | **380k / 306k** | **kém hơn dù được thêm 24% bước** |
| 6-1 | 0,80 / 0,80 | 0,94 / 0,92 | 156k / 191k | ngang |
| 1-4 | 0,71 / – | 0,97 / – | 127k / – | đứng ở 0,66–0,74 suốt chặng; q 0,97, tức thường chết gần cuối |

- **Luật chậm không báo** (chỉ 1-1 lệch quá ngưỡng). **Luật quên không báo**: 1-4 lên 0,89 ở cuối chặng 1 rồi về 0,71, nhưng trung bình 9 dòng của nó chưa lúc nào ≥ 0,9.
- **Tổng chạm cờ của bảy màn chung:** 3,20, lượt cũ 3,34. Thêm 1-4 ở 0,71, trong khi 2-1 của lượt cũ gần 0.
- **Điều đáng lo là 5-2.** Lượt này cho 5-2 nhiều bước nhất (19% chặng, 24% ở cuối chặng), nhiều hơn lượt cũ 24%, mà vẫn chưa chạm cờ lần nào trong cửa sổ, và q thua lượt cũ 0,08.
  - 5-1 cũng tốn hơn 27% bước mới bằng lượt cũ.
  - Hiện tượng này giống lượt 9 màn: 5-1 và 5-2 học chậm hơn trên mỗi bước riêng ($k$ ≈ 1,2–1,4).
  - Chỉ có một lượt mỗi kiểu nên chưa tách được may rủi của seed khỏi nguyên nhân thật.
  - Nếu đà này giữ, khả năng 5-2 qua 0,8 thấp hơn mức 40% đã dự đoán (Mục 10.4).
- **Đề xuất cho chặng 3: giữ nguyên cấu hình.**
  - Không luật nào báo.
  - Cách chia bước đã dồn cho 5-2 nhiều nhất, và chưa màn nào chạm trần 0,45, nên đổi trọng số không cho 5-2 thêm được bao nhiêu.
  - Mục 9 cho thấy cái khó của 5-2 nằm ở các điểm kẹt có địch đổi theo thời điểm, chứ không phải ở số bước.
  - Mốc kiểm thật sự là 6,5M: theo dự đoán, 5-1 và 5-2 phải cao hơn mức 0,54 của lượt cũ.
- Dũng duyệt chạy chặng 3 với cấu hình giữ nguyên (1/12/2026): `bash experiments/start_more_levels.sh eight-scratch 6500000`, dừng ở 6.500.352.

### 10.9 Kết quả chặng 3 (1/12/2026, 4.001.792 → 6.500.352) và chỗ kẹt của 5-2

Chạy từ 18:27 tới 21:20 UTC (2 giờ 52 phút), trung bình 241 bước/giây. GPU 63–69 °C, máy cắm sạc, script canh máy
không phải dừng. Checkpoint `step_006500352.pt`.

`eight_check.py 4001792`: trung bình 9 dòng kết thúc tại 6.500.352. Cột "chấm" là 50 lượt seed 7 + 50 lượt seed 11 của
`policy_profile.py` ở checkpoint 6.500.352 (cách lấy mẫu giống `evaluate.py`; lượt cũ 50 lượt seed 7).

| Màn | Chạm cờ lúc học mới / cũ | q mới / cũ | Chấm ở 6,5M mới / cũ | Phần bước chặng 3 |
|---|---|---|---|---|
| 1-1 | 0,77 / 0,87 | 0,93 / 0,93 | – | 9% |
| 3-1 | 0,61 / 0,62 | 0,87 / 0,88 | – | 15% |
| 3-2 | 0,86 / 0,72 | 0,93 / 0,88 | – | 4% |
| 4-1 | 0,75 / 0,90 | 0,89 / 0,96 | – | 11% |
| 5-1 | 0,47 / 0,54 | 0,72 / 0,83 | **0,54 / 0,56** | 18% |
| **5-2** | **0,00 / 0,52** | **0,69 / 0,84** | **0,00 / 0,60** | **32% (36% ở cuối chặng)** |
| 6-1 | 0,89 / 0,89 | 0,96 / 0,96 | – | 6% |
| 1-4 | 0,83 / – | 0,96 / – | – | 5% |

- **Luật chậm báo (5-1, 5-2)**, nên dừng để phân tích lại; luật quên không báo.
- **5-1 chỉ lệch ở số liệu lúc học.** Khi chấm, 5-1 bằng lượt cũ (54% so với 56%). Ở các chỗ chết của 5-1, chơi lại tới vài bước trước rồi lấy mẫu lại thì 50–100% số lần qua được, tức 5-1 chết vì lấy mẫu xui như Mục 9.

**Chỗ kẹt của 5-2: hố rộng ngay sau đám bọ đen, mép hố ở x ≈ 2.397.**
- Thói quen sai hình thành từ chặng 1, khi chưa chia bước. Trong các lượt tới x 2.368, tỉ lệ chết ở chỗ này:

  | Lượt | 1,5–2M | 2–4M | 4–6,5M |
  |---|---|---|---|
  | Lượt này | 0,95 | 0,98–1,00 | 0,99–1,00 |
  | Lượt 9 màn | – | 0,85 → 0,56 | 0,14 → 0,03 (thoát được) |

- Lúc chấm ở 6,5M, 81/100 lượt chết ở đây. Chơi lại tới T − 6, T − 16, T − 40 bước rồi chọn hành động mạnh nhất, hoặc lấy mẫu lại 4 lần: **0% qua được** (1 lần trên khoảng 320 lần thử). Mạng cũ ở cùng bước chỉ chết ở đây 1/50 lượt.
- **Mạng không chắc mà vẫn chết.** Ở đoạn này entropy là 0,41 (cả màn 0,32), tức mạng không chắc chắn. Vậy mà mọi hành động nó hay chọn đều dẫn xuống hố: lỗi nằm ở cách tiếp cận hố, không phải ở một hành động.
- **Khác ở cú nảy sau khi đạp bọ đen** (video ghi lại bằng `replay_video.py`, trong `runs/more-levels/eight-from-scratch/eval/videos/`).
  - Tốc độ tới hố như nhau (khoảng 12 điểm ảnh mỗi bước). Cả hai mạng đều nhảy lên đám bọ đen ở mép hố rồi nảy lên.
  - Mạng cũ nhảy sớm hơn (phải + A + B ở x ≈ 2.369), nảy cao, bay trên khối gạch lơ lửng rồi đáp xuống nền có Goomba bên kia hố.
  - Mạng mới nhảy muộn hơn (x 2.384–2.396), nảy thấp, đâm vào cạnh khối gạch lơ lửng rồi rơi xuống hố. Vì vậy x cuối dồn vào 2.405–2.413.
- **Hệ quả:** phần 5-2 sau hố (khoảng 25% màn, gồm hai điểm khó Mục 9 đã thấy) mạng gần như chưa từng được chơi, chỉ khoảng 17 lượt qua hố từ đầu lượt. 5-2 cần từ 0 lên ≥ 0,8 khi chấm trong 3,5M bước cuối, khi tốc độ học đã còn 35% và giảm về 0. **Khả năng 5-2 qua ở lượt này dưới 5%**, dù chọn cách nào.

**Bước học có hiệu lực ($W$) tới 6,5M, mới / cũ:**

| Màn | $W$ tới 6,5M, mới / cũ |
|---|---|
| 1-1 | 492k / 460k |
| 3-1 | 639k / 592k |
| 4-1 | 573k / 472k |
| 5-1 | 683k / 581k |
| 5-2 | 865k / 643k |

- Lượt này được nhiều bước học hơn ở mọi màn, mà vẫn bằng hoặc kém lượt cũ. Học chậm hơn trên mỗi bước là hiện tượng chung, không riêng 5-2. Lượt 9 màn cũng vậy.
- Lượt cũ sau 6,5M chỉ thêm 47–92k $W$ mỗi màn mà vẫn từ 0,54–0,90 lên 0,895–0,99 khi chấm, vì chính sách sắc lại khi entropy và tốc độ học giảm.
- Tổng $W$ còn lại tới 9.998.336 là khoảng 613k.

**Hai giả thuyết của Dũng (1/12):**
- **Giả thuyết 1:** dồn bước cho màn yếu làm khó học và gây quên.
  - Không giải thích được chỗ kẹt, vì chỗ kẹt có từ chặng 1, khi chưa chia bước.
  - Chưa thấy quên: không màn nào đã tốt tụt lâu. 1-1 và 6-1 có lúc tụt khoảng 0,1 rồi lên lại, cỡ hai lần độ nhiễu.
  - Nhưng đúng là phí: hơn một phần ba số bước đổ vào 5-2 mà không học được gì.
- **Giả thuyết 2:** bỏ 2-1 và 7-1 làm mất các màn giống 5-2. Khớp với bảng ba lượt:
  - lượt có 2-1 qua hố;
  - lượt có 7-1 kẹt rồi thoát;
  - lượt không có cả hai thì kẹt mãi.

  Nó cũng khớp với việc học chậm trên mỗi bước ở mọi màn. Nhưng mỗi kiểu mới có một lượt, nên chưa tách được với may rủi, và với khác biệt 16 × 256 so với 8 × 512.

**Phương án cho chặng 4–5 (6.500.352 → 9.998.336), chờ Dũng quyết:**

| Phương án | Làm gì | Phần bước của 5-2 / 5-1 / 3-1 / 4-1 / 1-1 | Dự đoán khi chấm |
|---|---|---|---|
| A. Giữ nguyên | như chặng 3 | 37% (tăng dần tới trần 45%) / 19% / 14% / 9% / 8% | thường gặp nhất 6/8; P(7/8) khoảng 35–40% |
| **B. 5-2 chỉ còn sàn (đề xuất)** | thêm `focus` gồm 7 màn trừ 5-2: 5-2 vẫn được học 3% số bước, không bị bỏ | 3% / 32% / 23% / 13% / 12% | P(7/8) khoảng 50–60%; 5-1 là màn quyết định |
| C. Bắt đầu lại trước hố cho 5-2 | bật `failure_restart` riêng cho 5-2; phải sửa `train_joint.py` (hiện chưa cho dùng cùng `allocation`) | như A | 5-2 có thể qua hố nhưng phần sau hố chưa học, nên vẫn dưới 0,8; các màn khác như A |
| D. Thêm lại 7-1 | thử giả thuyết 2 | 9 màn, thư mục mới | 7-1 không kịp qua; tốn bước của các màn khác |

- **Vì sao đề xuất B.** 5-2 gần như chắc chắn không qua ở lượt này. Mỗi bước dồn cho nó là bước lấy của 5-1, 3-1, 4-1, 1-1, những màn còn cơ hội.
  - Với B, 5-1 được khoảng 1,7 lần số bước so với A, trong lúc tốc độ học còn đủ lớn.
  - B không bỏ màn: 5-2 vẫn ở trong tập và vẫn được học.
- **C và D** hợp với một lượt thử riêng sau này, để kiểm giả thuyết 2 và cách bắt đầu lại trước chỗ chết, hơn là với 3,5M bước cuối của lượt này.

### 10.10 Vì sao lượt 8 màn cũ qua được hố 5-2 (Dũng hỏi, 1/12/2026)

Chấm 50 lượt seed 7 (`policy_profile.py`, không cứu) ở checkpoint 2M, 3M, 4M của cả hai lượt, cộng số 6,5M ở Mục 10.9.
"Tới hố" là lượt đi tới x ≥ 2.336:

| Lượt | Bước | Chạm cờ /50 | Tới hố | Chết ở hố | Qua hố | Entropy ở x 2.250–2.399 |
|---|---|---|---|---|---|---|
| cũ | 2,0M | 0 | 1 | 0 | 1 | 1,25 |
| cũ | 3,0M | 1 | 34 | 11 | **23** | 0,53 |
| cũ | 4,0M | 6 | 34 | 2 | **32** | 0,55 |
| cũ | 6,5M | 30 | 35 | 1 | 34 | 0,37 |
| mới | 2,0M | 0 | 10 | 10 | 0 | 0,99 |
| mới | 3,0M | 0 | 27 | 27 | 0 | 0,70 |
| mới | 4,0M | 0 | 25 | 25 | 0 | 0,35 |
| mới | 6,5M | 0 | 42 | 42 | 0 | 0,42 |

Lượt cũ lúc học, trung bình 9 dòng (chạm cờ / q):

| Màn | 2,0M | 3,0M | 4,0M |
|---|---|---|---|
| 1-1 | 0,19 / 0,65 | 0,80 / 0,92 | 0,72 / 0,88 |
| 2-1 | 0,00 / 0,42 | 0,00 / 0,50 | 0,00 / 0,58 |
| 3-1 | 0,00 / 0,39 | 0,04 / 0,61 | 0,13 / 0,71 |
| 3-2 | 0,27 / 0,72 | 0,41 / 0,76 | 0,70 / 0,88 |
| 4-1 | 0,23 / 0,75 | 0,49 / 0,80 | 0,70 / 0,88 |
| 5-1 | 0,00 / 0,46 | 0,09 / 0,66 | 0,21 / 0,69 |
| 5-2 | 0,00 / 0,37 | 0,00 / 0,61 | 0,08 / 0,72 |
| 6-1 | 0,56 / 0,86 | 0,64 / 0,89 | 0,80 / 0,92 |

Entropy của chính sách: lượt cũ 0,62 / 0,48 / 0,45, lượt mới 0,61 / 0,55 / 0,44.

**Kết luận:**
- **Cách chia bước mới không gây ra chỗ kẹt.**
  - Ở 2,0M, trước khi bật chia bước, mạng mới đã chết 10/10 ở hố.
  - Ở 2–4M, cách chia mới cho 5-2 nhiều bước hơn lượt cũ (380k so với 306k) mà vẫn 0 lượt qua.
  - Cách chia mới chỉ làm phí bước, vì càng về sau nó càng dồn cho màn đang kẹt.
- **Khác nhau ở lần đầu gặp hố.**
  - Lượt cũ tới hố muộn hơn, ở 2–3M; trong 2M đầu, khi chấm nó chưa lần nào tới x 2.336. Ngay khi bắt đầu tới, nó đã qua được 23/34 lượt, rồi sắc lên 32/34 ở 4M.
  - Lượt mới học 5-2 nhanh hơn ở chặng 1 (q 0,51 so với 0,37 ở 2M), nên tới hố sớm hơn, từ 1,5M, với cách tiếp cận nảy thấp và đâm vào khối gạch, qua 0%.
- **Vì sao tỉ lệ qua 0% thì kẹt mãi.** PPO chỉ học được cách nhảy đúng khi thỉnh thoảng thấy nó thành công.
  - Tỉ lệ qua khi mới gặp hố quyết định tất cả. Lượt cũ khoảng 68% thì học ngay. Lượt 9 màn khoảng 15% thì học chậm, thoát ở 4–5M. Lượt này 0% (khoảng 0,5% lúc học) thì không bao giờ có tín hiệu.
  - Học thêm chỉ làm thói quen sai chắc hơn: entropy ở đoạn này giảm từ 0,99 xuống 0,35.
- **Vì sao lần đầu của lượt cũ lại tốt thì chưa biết.** Có thể do may rủi, có thể do kỹ năng học từ 2-1 (giả thuyết 2 của Dũng). Muốn tách hai khả năng này cần một lượt thử riêng.
- **Hệ quả cho cách làm.**
  - Với màn có chỗ hẹp kiểu này, cần một cách tạo ra vài lần thành công ở chỗ đó: bắt đầu lại ngay trước chỗ chết (`failure_restart`), hoặc giữ entropy cao hơn khi lần đầu gặp. Cách này khác với dồn thêm bước theo tỉ lệ trượt.
  - Cũng nên đo tỉ lệ qua từng chỗ hẹp ngay từ chặng 1, để bắt được chỗ kẹt sớm thay vì đợi tới 6,5M.

## 11. Nhánh 8 màn từ checkpoint 4M của lượt cũ (1/12/2026; ghi trước khi chạy)

Dũng giao (trước khi đi ngủ):
- phân tích kỹ sàn/trần (3% + 35% so với 6% + 30%) có ảnh hưởng tới chất lượng học không, nhờ subagent Fable 5.2 khảo sát rồi Claude kiểm lại;
- chốt cấu hình tốt nhất để đạt 8/8 trên mạng cũ, được đổi màn ở checkpoint 4M nếu cần;
- chủ động chạy, đặt vài điểm kiểm để can thiệp nếu cần.

Lượt mới từ đầu (Mục 10) dừng ở 6.500.352 và không chạy tiếp.

### 11.1 Điểm xuất phát

Checkpoint `runs/8-levels/from-scratch-10m/checkpoints/step_004001792.pt`, chấm 100 lượt seed 7 + 100 lượt seed 11 (`runs/8-levels/from-scratch-10m/eval/ckpt-4m/`):

| Màn | 1-1 | 2-1 | 3-1 | 3-2 | 4-1 | 5-1 | 5-2 | 6-1 | 1-4 |
|---|---|---|---|---|---|---|---|---|---|
| Chạm cờ khi chấm | 0,745 | 0,00 | 0,155 | 0,875 | 0,525 | 0,27 | 0,15 | 0,56 | 0,00 (q 0,12, chưa học) |

- Ở checkpoint này 5-2 đã qua hố sau đám bọ đen: 32/34 lượt tới hố qua được (Mục 10.10).
- Ngân sách: 4.001.792 + 5.996.544 = 9.998.336 ≤ 10M, tức 1.464 lần cập nhật 4.096 mẫu. Bước của lượt mới từ đầu và của các phép thử không tính vào.

### 11.2 Tập màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4 (2-1 → 1-4)

- **2-1** với γ 0,9 không bao giờ qua: tường ở x 3.026, 2% khi chấm, ăn khoảng 20% số bước sau 4M (Mục 1). γ 0,97 làm 5-2 tụt 20 điểm và 5-1 tụt 15 điểm (Mục 5).
- **1-4** là màn mới rẻ nhất: lên 0,89 lúc học sau khoảng 250k bước riêng ở lượt mới; 0,94 khi chấm ở lượt 9 màn.
- **Các màn ứng viên khác đắt hơn nhiều** (Mục 5): 7-1 và 2-3 cần 1,2–2,7M bước riêng, 6-2 và 8-1 hơn 3M, 3-4 có tường.
- **5-2 ở checkpoint này rẻ hơn mọi màn mới**, vì đã qua hố và từ đúng điểm này lượt cũ đưa nó lên 0,75 khi chấm. Vì vậy không đổi thêm màn nào.

### 11.3 Sàn/trần có ảnh hưởng tới chất lượng học không

Fable 5.2 phân tích bằng số liệu của ba lượt; script ở thư mục nháp của phiên, không thuộc repo. Claude kiểm lại các số chính.

**Kết luận: chủ yếu chỉ đổi cách chia bước.** Ảnh hưởng tới chất lượng học đo được chỉ cỡ 5–15%, nhỏ hơn độ lệch giữa các lượt ($k$ 1,0–1,4). Thứ quan trọng hơn nhiều là luật `target`, cùng việc 1-4 chen vào lúc đầu.

| Cơ chế | Số liệu | Kết luận |
|---|---|---|
| Trần có bị chạm không | Phát lại từ 4M: trần 0,35 và 0,45 cho 5-2 gần như cùng $W$ (388k so với 392k); phần lớn nhất của một màn là 0,21–0,31 tới 8M | Trần chỉ có tác dụng khi một màn tụt xa mọi màn khác (như 5-2 kẹt ở Mục 10). Trần 0,30 không tốn gì trên đường kỳ vọng, và chặn được phí nếu có màn kẹt. |
| Sàn | Với `target` 0,9, sàn 0,03 → 0,06 làm $W$ của 5-2 giảm 7% (385k → 358k); sàn 0,04 chỉ giảm 2,5% | Đòn bẩy nhỏ |
| Luật `target` | Luật cũ (sàn 0,06, trần 0,30, target 1,0) cho 5-2 1,02–1,08 lần $W$ của lượt cũ sau 4M; `target` 0,9 cho 1,06–1,31 lần | **Đòn bẩy lớn nhất** |
| Quên khi phần bước nhỏ | Lượt 9 màn, màn đã thạo ở phần trung bình 3,5% (22 cặp khoảng 250k): đổi trung bình −0,011, độ lệch bằng đúng nhiễu nhị thức (RMS z 0,95). Lượt mới: 3-2 ở 4%, 6-1 ở 3–6%, 1-4 ở 5% đều không tụt (Mục 10.9) | **Bác bỏ** "sàn 3% làm quên" |
| Dao động của màn đã tốt | Độ lệch thật 0,077 ở 2–4M, 0,044 ở 4–6,5M, 0,025 ở 6,5–8M. Như nhau ở lượt mới (5-2 ăn 32%) và lượt 9 màn (phần lớn nhất 17%): 0,044 so với 0,041 | Theo tốc độ học, không theo phần bước |
| Màn kẹt làm loãng tín hiệu | Lượt mới, 6,5M: lợi thế thô của 5-2 có độ lệch chuẩn thấp nhất (0,29; các màn khác 0,31–0,69), vì critic đoán đúng cái chết | **Bác bỏ**: 5-2 kẹt chỉ là phí bước (1.186k bước riêng, 0 cờ), không gây nhiễu |
| Màn hỏng ồn (2-1) | Nhiễu gradient chính sách mỗi mẫu của 2-1 bằng 1,25 / 2,15 / 3,04 lần trung bình ở 3,0M / 6,3M / 9,0M, chiếm 21% / 41% / 60% nhiễu của lô dù chỉ có 17–29% số bước | Có thật; bỏ 2-1 tăng tiến bộ mỗi lần cập nhật của các màn khác khoảng 1,24–1,88 lần (theo mô hình nhiễu, chưa thử nhân quả) |
| Bước muộn | Số bước gradient mỗi lần cập nhật tăng từ 68 (4–5M) lên 157–160 (8–10M), vì `target_kl` cắt sớm ít dần. Tích tốc độ học × số bước gradient giữ khoảng 37 tới 8M, rồi còn 24 (8–9M) và 8 (9–10M). Claude kiểm lại từ `progress.csv` của lượt cũ | $W$ đánh giá thấp đoạn 6,5–8M khoảng 2 lần; sau 8M dạy được rất ít, theo cả hai cách tính |
| 1-4 chen vào | Ở checkpoint 4M, 1-4 có lợi thế thô trung bình −2,29, độ lệch chuẩn 2,12, so với 0,35–0,58 ở bảy màn chung; lượt chơi dài khoảng 33 bước, không cờ. Claude kiểm lại tệp số liệu | Vài chục lần cập nhật đầu, 1-4 chiếm phần lớn tín hiệu; critic sẽ quen trong khoảng 10 lần cập nhật. Đây là rủi ro cần kiểm ở 4,5M. |

**Không trả lời được từ số liệu hiện có:** vì sao cả hai lượt N × 256 đều học 5-1, 5-2 chậm hơn trên mỗi $W$. Phép thử trên 1-1 (docs/optimize-1-1.md, Mục 7) cho thấy 16 × 256 không làm hại khi học một màn.

**Đã cân nhắc rồi không dùng:**
- **Hạ entropy cuối để chính sách sắc hơn.** Ở 2-3, hệ số 0,01 → −0,004 không tăng Y (report-2-3.md). Mạng 8 màn cũ cuối lượt đã có entropy 0,17–0,18.
- **`failure_restart` cho 5-2:** chưa dùng được cùng `allocation`.
- **Đổi γ:** làm 5-1 và 5-2 tụt (Mục 5).

### 11.4 Phép phát lại từ 4M tới 9.998.336

Mô hình: đường học thật của lượt cũ theo $W$ cho bảy màn chung, đường học của 1-4 ở lượt mới. Kiểm mô hình bằng cách phát lại chính lượt cũ: 5-2 292k (thật 296k), 5-1 250k (thật 245k), 2-1 400k (thật 402k).

| Chia bước (sàn / trần / target) | $\Delta W$ 5-2 | $\Delta W$ 5-1 | $\Delta W$ 3-1 | $\Delta W$ 1-1 / 4-1 | $\Delta W$ 1-4 | 5-2 / 5-1 so với lượt cũ |
|---|---|---|---|---|---|---|
| Lượt cũ thật (có 2-1 402k) | 296k | 245k | 225k | 158k / 153k | – | 1 / 1 |
| 0,06 / 0,30 / 1,0 | 302–321k | 259–272k | 235–245k | 161–166k / 159–162k | 311–346k | 1,02–1,08 / 1,06–1,11 |
| 0,03 / 0,35 / 0,9 | 315–388k | 256–311k | 230–260k | 116–145k / 112–136k | 366–426k | 1,06–1,31 / 1,05–1,27 |
| 0,03 / 0,45 / 0,9 | 315–392k | 256–311k | 230–260k | 116–145k / 112–137k | 366–426k | 1,06–1,32 / 1,05–1,27 |
| **0,04 / 0,30 / 0,9 (chọn)** | **316–376k** | **259–306k** | 231–256k | 124–146k / 118–139k | 355–409k | **1,07–1,27 / 1,06–1,25** |

- Phần 2-1 nhả ra chủ yếu chuyển sang 1-4. Vì vậy 5-2 chỉ được thêm khoảng 20–30%, không phải 50%.
- **Mô hình bi quan ở 1-4:** đường học của 1-4 dừng ở 0,7–0,89 nên mô hình cứ dồn bước cho nó. Ở hai lượt thật, 1-4 chỉ chiếm 4–9%. Nếu lặp lại như vậy, 5-2 và 5-1 được thêm khoảng 30–50k.
- **Mô hình lạc quan ở 5-2:** mô hình giả định tiến bộ chỉ phụ thuộc $W$, trong khi 5-2 chết ở những điểm phụ thuộc thời điểm địch xuất hiện (Mục 9). Kết quả cuối của 5-2 trong mô hình trải từ 0,52 tới 0,97, nên đó không phải dự báo.

### 11.5 Cấu hình (`configs/group-8-levels-old4m.yaml`)

| Khóa | Giá trị | Vì sao |
|---|---|---|
| Nối tiếp | checkpoint 4.001.792 của lượt cũ (trọng số và optimizer) | 11.1 |
| Màn | 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4 | 11.2 |
| γ, λ, clip, epoch, minibatch, `target_kl`, tốc độ học, entropy, mẹo | như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng (tốc độ học ở 4M là 1,2e-4) | giữ đường học đã biết; chỉ đổi màn và cách chia |
| Môi trường × bước | 16 × 256, GPU | cùng 4.096 mẫu mỗi lần cập nhật; không làm hại ở phép thử trên 1-1; nhanh hơn |
| `allocation` | `target` 0,9; **sàn 0,04; trần 0,30**; `min_episodes` 20 | 11.3–11.4. Sàn 0,04 chỉ tốn 2,5% của 5-2 so với 0,03, đổi lại các màn ở sàn có thêm một phần ba số lượt cho bộ chia và cho phép kiểm. Trần 0,30 không tốn gì khi mọi việc theo kỳ vọng, và chặn phí nếu có màn kẹt. |
| Chặng cuối (8.003.584 → 9.998.336) | `configs/group-8-levels-old4m-final.yaml`: sàn 0,06, phần còn lại như trên | sau 8M dồn bước không còn tác dụng (lượt 9 màn đổ 44% cho 5-2 mà không lên); sàn cao giữ chắc các màn đã thạo |

### 11.6 Chặng, mốc kiểm và luật can thiệp (ghi trước)

Lệnh: `bash experiments/start_more_levels.sh old4m <mốc | end> [cấu hình]`. Thư mục `runs/more-levels/eight-from-old-4m`. Kiểm bằng `experiments/more_levels_analysis/branch_check.py <đầu chặng>`, so với lượt cũ ở cùng bước tổng.

Mỗi lần nối tiếp, cửa sổ 100 lượt bị đặt lại, nên khoảng 40k bước đầu chia gần đều. Vì vậy chỉ dừng 4 lần.

| Chặng | Mốc | Lượt cũ ở mốc, lúc học (1-1 / 3-1 / 3-2 / 4-1 / 5-1 / 5-2 / 6-1) |
|---|---|---|
| 1 | 4.001.792 → 4.501.504 | 0,77 / 0,12 / 0,84 / 0,74 / 0,29 / 0,11 / 0,80 |
| 2 | → 5.500.928 | 0,85 / 0,71 / 0,81 / 0,87 / 0,36 / 0,26 / 0,89 |
| 3 | → 6.500.352 | 0,87 / 0,62 / 0,72 / 0,90 / 0,54 / 0,52 / 0,89 |
| 4 | → 8.003.584 | 0,98 / 0,78 / 0,91 / 0,93 / 0,72 / 0,64 / 0,89 |
| 5 | → 9.998.336, rồi tự chấm | chấm cuối của lượt cũ: 1-1, 3-1, 3-2, 4-1, 6-1 0,97–0,995; 5-1 0,895; 5-2 0,75 |

**Luật** (chạm cờ lúc học là trung bình 9 dòng tại mốc):

- **Ở 4,5M (1-4 chen vào).**
  - 1-4: kỳ vọng q = x / 2.244 ≥ 0,5 và chạm cờ 0,1–0,5. q < 0,3 thì báo động: dừng và phân tích lại.
  - Luật chậm: có ít nhất hai màn chung thấp hơn lượt cũ quá 0,15 thì dừng và phân tích lại.
  - Hố 5-2: trong các lượt học tới x ≥ 2.336, tỉ lệ chết ở x 2.336–2.495 phải ≤ 0,30. Nếu ≥ 0,50 thì thói quen sai đã hình thành: dừng.
- **Từ 5,5M (luật kẹt).** Một màn bị coi là kẹt khi có đủ cả ba điều:
  - một vùng 256 px có tỉ lệ chết ≥ 0,6 với ≥ 100 lượt tới vùng trong chặng, và không giảm so với chặng trước;
  - chạm cờ của màn tăng < 0,05;
  - phần bước của màn ≥ 20%.

  Khi đó thêm `focus` gồm bảy màn kia: màn kẹt chỉ còn sàn 4%, và kiểm lại ở mốc sau. Ở 5,5M kỳ vọng 1-4 ≥ 0,6.
- **Ở 6,5M.**
  - Kỳ vọng 5-2 ≥ 0,55, 5-1 ≥ 0,55, 1-4 ≥ 0,75, các màn còn lại ≥ 0,80.
  - Luật quên: một màn đã từng ≥ 0,9 mà giờ < 0,70, có ít nhất 40 lượt trong 250k bước cuối xác nhận, thì từ chặng sau dùng sàn 0,06.
  - Không đẩy tay màn chậm (luật đã dồn cho nó tới trần) và không nâng trần.
- **Ở 8,0M (quyết định có ích cuối cùng).**
  - Màn < 0,50 sẽ không tới 0,8: mức lên muộn lớn nhất từng thấy là khoảng +0,2. Đưa nó về sàn bằng `focus` để giữ 7/8.
  - Màn ở 0,50–0,75 thì để luật tự chia.
  - 5-2 cần ≥ 0,70 ở đây mới có khoảng nửa khả năng qua (lượt cũ: 0,64 lúc học ở 8M, 0,75 khi chấm).
  - Chặng cuối dùng sàn 0,06.
- **Chấm:** chỉ checkpoint cuối, 100 lượt seed 7 + 100 lượt seed 11. Không đổi tốc độ học hay entropy giữa chừng.
- **Máy:** mỗi lúc một lượt huấn luyện, script canh máy bật, máy cắm sạc.

### 11.7 Dự đoán ghi trước

| Màn | P(≥ 0,8 khi chấm) | Cơ sở |
|---|---|---|
| 1-1, 3-2, 4-1, 6-1 | khoảng 0,96 mỗi màn | 0,94–0,995 ở cả hai lượt đã xong; ít hơn lượt cũ 15–25% $W$ |
| 3-1 | khoảng 0,92 | 0,985 và 0,915 ở hai lượt; ở 4M mới 0,155; $W$ ngang lượt cũ |
| 1-4 | khoảng 0,85 | 0,94 ở lượt 9 màn; bắt đầu từ 0 khi tốc độ học còn 1,2e-4 |
| 5-1 | khoảng 0,80 | từ chính checkpoint này lượt cũ lên 0,895; giờ có thêm 6–25% $W$ |
| **5-2** | **khoảng 0,40–0,45** | từ checkpoint này lượt cũ lên 0,75; đã qua hố; thêm 7–30% $W$; chưa lượt nào tới 0,8 |

- **P(8/8) khoảng 22–28%.** Fable ước 22% (15–30%), Claude ước 30–35% ở Mục 10; lấy khoảng giữa.
- **Khả năng nhất là 7/8, thiếu 5-2.** P(≥ 7/8) khoảng 55–65%. Mạng tốt nhất hiện có đạt 6 màn.
- **Rủi ro lớn nhất:** 5-2 dừng ở 0,75–0,79 vì các điểm chết phụ thuộc thời điểm địch xuất hiện. Ở mạng cũ, rùa bay ở bậc thang cuối gây 12% số lượt chết, Búa Bro 5%, còn khoảng 10% rải rác. Không cách chia bước nào sửa được loại chết này.
- **Rủi ro thứ hai:** 1-4 chen vào làm xáo trộn các màn chung, hoặc tốn bước như 2-1. Mốc 4,5M đặt ra để bắt chuyện này.

### 11.8 Kết quả từng chặng

**Chặng 1 (4.001.792 → 4.501.504).** Chạy từ 22:52 tới 23:22 UTC (30 phút, khoảng 280 bước/giây). GPU 63 °C, máy cắm sạc. Nối tiếp đúng: dòng đầu là `resumed from … step_004001792.pt at step 4001792`.

| Màn | Chạm cờ nhánh / cũ | q nhánh / cũ | Phần bước | Bước riêng từ 4M |
|---|---|---|---|---|
| 1-1 | 0,71 / 0,77 | 0,87 / 0,91 | 7% | 36k |
| 3-1 | 0,22 / 0,12 | 0,75 / 0,76 | 16% | 79k |
| 3-2 | 0,71 / 0,84 | 0,89 / 0,93 | 7% | 36k |
| 4-1 | 0,68 / 0,74 | 0,89 / 0,92 | 10% | 52k |
| 5-1 | **0,13 / 0,29** | 0,74 / 0,75 | 17% | 83k |
| 5-2 | **0,28 / 0,11** | 0,79 / 0,71 | 15% | 76k |
| 6-1 | 0,70 / 0,80 | 0,88 / 0,92 | 9% | 42k |
| 1-4 | 0,19 / – | 0,84 / – | 19% | 96k |

- **1-4 vượt kỳ vọng:** q 0,84 (cần ≥ 0,5), chạm cờ 0,19 (kỳ vọng 0,1–0,5).
- **Luật chậm không báo:** chỉ 5-1 thấp hơn lượt cũ quá 0,15, và q của nó vẫn ngang (0,74 so với 0,75).
  - 3-2 (−0,13), 6-1 (−0,10), 1-1, 4-1 (−0,06) hơi thấp. Các màn này chỉ có 7–10% số bước, và 1-4 vừa chen vào.
- **Hố 5-2:** chết 23/235 lượt tới hố (0,10; ngưỡng 0,30), tức thói quen đúng vẫn giữ.
  - 5-2 chạm cờ 0,28, gấp hơn hai lần lượt cũ.
  - Chỗ chết lớn nhất của 5-2 giờ là bậc thang cuối: 61/139 (0,44). Búa Bro 0,08.
- Đi tiếp chặng 2 với cấu hình giữ nguyên.

**Chặng 2 (4.501.504 → 5.500.928).** Chạy từ 23:23 tới 00:22 UTC (59 phút, 284 bước/giây). GPU 63–70 °C, máy cắm sạc.

| Màn | Chạm cờ nhánh / cũ | q nhánh / cũ | Phần bước | Bước riêng từ 4M |
|---|---|---|---|---|
| 1-1 | 0,78 / 0,85 | 0,89 / 0,94 | 8% | 121k |
| 3-1 | 0,60 / 0,71 | 0,84 / 0,95 | 19% | 270k |
| 3-2 | 0,79 / 0,81 | 0,91 / 0,90 | 6% | 99k |
| 4-1 | 0,89 / 0,87 | 0,95 / 0,95 | 6% | 111k |
| 5-1 | 0,38 / 0,36 | 0,76 / 0,72 | 21% | 292k |
| **5-2** | **0,41 / 0,26** | 0,78 / 0,70 | 19% | 269k |
| 6-1 | 0,86 / 0,89 | 0,94 / 0,98 | 8% | 122k |
| 1-4 | 0,70 / – | 0,95 / – | 12% | 216k |

- **Không luật nào báo.**
  - Không màn nào thấp hơn lượt cũ quá 0,15; thấp nhất là 3-1 (−0,11).
  - Không vùng nào kẹt (≥ 0,6 với ≥ 100 lượt tới). Không màn nào bị quên.
  - 1-4 0,70, đạt kỳ vọng ≥ 0,6.
- **5-2 hơn lượt cũ 0,15.**
  - Ở hố sau đám bọ đen chỉ còn chết 0,05.
  - Bậc thang cuối giảm từ 0,44 xuống 0,29.
  - Búa Bro tăng từ 0,08 lên 0,16, vì giờ nhiều lượt tới đó hơn.
- Đi tiếp chặng 3 với cấu hình giữ nguyên.

**Chặng 3 (5.500.928 → 6.500.352).** Chạy từ 00:23 tới 01:24 UTC (61 phút, 273 bước/giây). GPU 64–66 °C, máy cắm sạc.

| Màn | Chạm cờ nhánh / cũ | q nhánh / cũ | Phần bước | Bước riêng từ 4M | Kỳ vọng ở 6,5M (11.6) |
|---|---|---|---|---|---|
| 1-1 | 0,85 / 0,87 | 0,93 / 0,93 | 8% | 204k | ≥ 0,80: đạt |
| 3-1 | 0,60 / 0,62 | 0,86 / 0,88 | 14% | 413k | ≥ 0,80: **chưa** (ngang lượt cũ) |
| 3-2 | 0,81 / 0,72 | 0,92 / 0,88 | 9% | 185k | đạt |
| 4-1 | 0,84 / 0,90 | 0,93 / 0,96 | 8% | 189k | đạt |
| 5-1 | **0,66 / 0,54** | 0,88 / 0,83 | 20% | 490k | ≥ 0,55: đạt |
| 5-2 | **0,48 / 0,52** | 0,78 / 0,84 | 20% | 467k | ≥ 0,55: **chưa** |
| 6-1 | 0,79 / 0,89 | 0,94 / 0,96 | 8% | 199k | ≥ 0,80: gần đạt |
| 1-4 | 0,74 / – | 0,96 / – | 13% | 350k | ≥ 0,75: gần đạt |

- **Luật quên và luật kẹt không báo.** Theo 11.6, ở mốc này không đẩy tay màn chậm và không nâng trần, nên chặng 4 giữ nguyên cấu hình.
- **5-2 đang học đều, không kẹt.**
  - Chạm cờ trung bình cả chặng 0,36 (chặng 2) lên 0,51 (chặng 3).
  - Mọi vùng chết đều giảm: Búa Bro (x 1.792) 0,14 → 0,11; x 2.944 (bậc thang cuối) 0,25 → 0,08; hố 0,06.
  - Không còn vùng nào trên 0,11. Phần chết còn lại rải ở nhiều chỗ.
- **3-1 cũng đang lên** (trung bình chặng 0,42 → 0,63; vùng x 2.944 giảm từ 0,37 xuống 0,16). Ở 6,5M lượt cũ có 0,62 rồi lên 0,97 khi chấm.
- **1-4** chết chủ yếu ở x 2.048–2.303 (Bowser trên cầu), mỗi vùng 0,14–0,15, chưa giảm.

**Chặng 4 (6.500.352 → 8.003.584).** Chạy từ 01:25 tới 03:01 UTC (96 phút, 261 bước/giây). GPU 64 °C, máy cắm sạc.

| Màn | Chạm cờ nhánh / cũ | q nhánh / cũ | Phần bước | Bước riêng từ 4M | Chạm cờ trong chặng (6,5–7,25M → 7,25–8,0M) |
|---|---|---|---|---|---|
| 1-1 | 0,89 / 0,98 | 0,96 / 0,99 | 5% | 281k | |
| 3-1 | **0,82 / 0,78** | 0,94 / 0,94 | 17% | 666k | 0,66 → 0,73 |
| 3-2 | 0,89 / 0,91 | 0,96 / 0,96 | 12% | 363k | |
| 4-1 | 0,85 / 0,93 | 0,93 / 0,98 | 7% | 297k | |
| 5-1 | 0,68 / 0,72 | 0,86 / 0,88 | 21% | 800k | 0,61 → 0,70 |
| **5-2** | **0,70 / 0,64** | 0,86 / 0,88 | 21% | 776k | 0,61 → 0,69 |
| 6-1 | 0,87 / 0,89 | 0,95 / 0,97 | 7% | 311k | 0,83 → 0,88 |
| 1-4 | 0,85 / – | 0,98 / – | 10% | 507k | 0,80 → 0,80 |

- **Áp luật ở 8,0M (11.6):**
  - Không màn nào < 0,50, nên không đưa màn nào về sàn.
  - 5-1 (0,68) và 5-2 (0,70) nằm trong 0,50–0,75: để luật tự chia.
  - 5-2 đạt đúng ngưỡng 0,70, tức có khoảng nửa khả năng qua.
  - Luật quên và luật kẹt không báo.
  - Chặng cuối dùng `configs/group-8-levels-old4m-final.yaml` (sàn 0,06) như đã ghi.
- **5-2 ở chặng 4:**
  - Hố 0,03, bậc thang cuối 0,05.
  - Chỗ chết lớn nhất còn lại là Búa Bro (x 1.792–1.919) 0,09–0,10, gần như đứng yên qua ba chặng.
- **1-1 và 4-1 thấp hơn lượt cũ 0,08–0,09**, do chỉ có 5–7% số bước. Sàn 0,06 ở chặng cuối nâng phần của chúng.

**Chặng 5 (8.003.584 → 9.998.336, sàn 0,06).** Chạy từ 03:02 tới 05:16 UTC (2 giờ 14 phút, 248 bước/giây). GPU 64–68 °C, máy cắm sạc.
- Dũng dặn chưa chấm vội, nên phần tự chấm của `run_more_levels.sh` đã bị dừng 3 giây sau khi huấn luyện xong. Thư mục `eval/` còn trống; checkpoint cuối `step_009998336.pt` giữ nguyên.

Lúc học, ở mốc cuối (trung bình 9 dòng), và tỉ lệ chạm cờ theo từng lượt trong hai nửa chặng:

| Màn | Chạm cờ nhánh / cũ | q nhánh / cũ | Phần bước | Bước riêng từ 4M | 8,0–9,0M | 9,0–10M |
|---|---|---|---|---|---|---|
| 1-1 | 0,96 / 0,96 | 0,99 / 0,97 | 7% | 421k | 0,89 | 0,97 |
| 3-1 | 0,89 / 0,93 | 0,98 / 0,98 | 17% | 998k | 0,76 | 0,87 |
| 3-2 | 0,92 / 0,99 | 0,96 / 0,99 | 9% | 538k | 0,89 | 0,91 |
| 4-1 | 0,98 / 0,94 | 0,99 / 0,97 | 8% | 449k | 0,90 | 0,95 |
| 5-1 | 0,90 / 0,89 | 0,95 / 0,94 | 19% | 1.170k | 0,76 | 0,84 |
| **5-2** | **0,86 / 0,79** | 0,95 / 0,95 | 24% | 1.257k | 0,75 | **0,83** |
| 6-1 | 0,99 / 0,97 | 1,00 / 0,99 | 8% | 463k | 0,89 | 0,96 |
| 1-4 | 0,97 / – | 1,01 / – | 10% | 702k | 0,85 | 0,92 |

- **Cả 8 màn ≥ 0,86 lúc học ở mốc cuối.** Lượt cũ có 5-2 ở 0,79, khi chấm còn 0,75.
- 5-2 chết ở Búa Bro 0,06, ở hố 0,02, ở bậc thang cuối 0,02.
- Không luật nào báo.
- Chênh lệch giữa chấm và lúc học ở cuối các lượt trước là +0,015 (độ lệch chuẩn 0,027), nhưng 5-2 và 5-1 vẫn là hai màn sát ngưỡng nhất. Dũng duyệt chấm ngay sau khi xem báo cáo.

### 11.9 Kết quả chấm: 8/8

Chấm checkpoint `runs/more-levels/eight-from-old-4m/checkpoints/step_009998336.pt` lúc 05:50–06:15 UTC (1/12/2026).
- Cách chấm: `evaluate.py`, mỗi màn 100 lượt seed 7 và 100 lượt seed 11; kết quả ở `runs/more-levels/eight-from-old-4m/eval/`.
- Bảng in bằng `python experiments/more_levels_analysis/final_branch_table.py`.

| Màn | Seed 7 | Seed 11 | **Nhánh từ 4M (200 lượt)** | Lượt 8 màn cũ (200 lượt) | Dự đoán (11.7) | ≥ 0,8 |
|---|---|---|---|---|---|---|
| 1-1 | 99 | 98 | **0,985** | 0,97 | P ≈ 0,96 | có |
| 3-1 | 87 | 87 | **0,87** | 0,98 | P ≈ 0,92 | có |
| 3-2 | 95 | 96 | **0,955** | 0,97 | P ≈ 0,96 | có |
| 4-1 | 98 | 98 | **0,98** | 0,99 | P ≈ 0,96 | có |
| 5-1 | 90 | 92 | **0,91** | 0,90 | P ≈ 0,80 | có |
| 5-2 | 85 | 82 | **0,835** | 0,75 | P ≈ 0,40–0,45 | có |
| 6-1 | 99 | 99 | **0,99** | 0,99 | P ≈ 0,96 | có |
| 1-4 | 95 | 98 | **0,965** | – (lượt cũ có 2-1: 0,04) | P ≈ 0,85 | có |

- **8/8 màn ≥ 0,8.** Đây là mạng đầu tiên của nhóm qua 8 màn. Lượt 8 màn cũ được 6/8, lượt 9 màn 6/9, lượt 8 màn từ đầu dừng ở 6,5M.
- **Tổng tỉ lệ chạm cờ 7,49**, lượt 8 màn cũ 6,58.
- **Ngân sách:** 4.001.792 bước của lượt cũ cộng 5.996.544 bước của nhánh, tổng 9.998.336 ≤ 10M.
- **Thời gian:** khoảng 6,5 giờ GPU cho nhánh. Script canh máy không phải dừng lần nào.

**So với dự đoán ghi trước.**
- Dự đoán P(8/8) khoảng 22–28%, và khả năng nhất là 7/8 (thiếu 5-2). Kết quả là kịch bản tốt.
- 5-2 (0,835) và 5-1 (0,91) cao hơn mức kỳ vọng. Trong nhánh, 5-2 được 1.257k bước riêng từ 4M, khoảng 24% số bước ở chặng cuối.
- 3-1 thấp hơn lượt cũ (0,87 so với 0,98), nhưng vẫn qua ngưỡng với khoảng 3 lần sai số chuẩn.

**Độ chắc chắn.**
- **5-2 chỉ hơn ngưỡng 0,035**, tức khoảng 1,3 lần sai số chuẩn nhị thức (0,026 với 200 lượt). Nếu tỉ lệ thật là 0,835, chấm lại 200 lượt khác thì khả năng còn ≥ 0,8 khoảng 90%.
- Các màn khác cách ngưỡng ít nhất 2,9 lần sai số chuẩn.
- Theo quy trình đã đặt, kết quả tốt thì kiểm thêm bằng phép thử 20 lượt với 10 seed (2026, 1–9). Chờ Dũng duyệt.

**Đúng luật đề.**
- Mọi mẹo chỉ chạy khi học, mạng chỉ nhận khung hình, không dùng checkpoint ngoài; `evaluate.py` không đổi.
- `check_rules.sh` đã chạy và không báo sai trước mỗi lần bắt đầu chặng.
- Tái tạo được theo đường: cấu hình 0–2M và 2M trở đi của lượt cũ, dừng ở 4M; rồi `configs/group-8-levels-old4m.yaml` theo các mốc 4,5M / 5,5M / 6,5M / 8,0M; rồi `configs/group-8-levels-old4m-final.yaml` tới cuối.
- Trước khi nộp mạng này phải commit `train_joint.py` và các cấu hình (Quy định 3.5.4).

**Phép thử 20 lượt × 10 seed** (Dũng duyệt 1/12/2026; `experiments/eval_seeds.sh`, tệp ở `runs/eval-seeds/multi8-<màn>/`, seed 2026 có video):

| Màn | 1-1 | 3-1 | 3-2 | 4-1 | 5-1 | 5-2 | 6-1 | 1-4 |
|---|---|---|---|---|---|---|---|---|
| Seed 2026 (lệnh của đề) | 20/20 | 16/20 | 20/20 | 20/20 | 17/20 | 20/20 | 20/20 | 19/20 |
| 10 seed × 20 lượt | 198/200 | 170/200 | 193/200 | 196/200 | 179/200 | 177/200 | 198/200 | 194/200 |
| Số seed ≥ 16/20 | 10/10 | 8/10 | 10/10 | 10/10 | 10/10 | 8/10 | 10/10 | 10/10 |
| Gộp 400 lượt (cùng seed 7 + 11) | 0,988 | 0,860 | 0,960 | 0,980 | 0,903 | 0,860 | 0,990 | 0,968 |

- **8/8 theo cả ba cách chấm.**
- 3-1 và 5-2 sát ngưỡng nhất: Wilson 95% của 400 lượt là 0,82–0,89.
- Mỗi màn trượt dưới 16/20 ở 2/10 seed. Điều này khớp phân phối nhị thức: với p = 0,86, xác suất một lần 20 lượt dưới 16 là khoảng 0,14.

**Sửa một nhận định ở 11.3–11.5.** Phép phát lại dự báo trần 0,30 gần như không bị chạm. Ở nhánh thật (`allocation.csv`), có chạm, nhưng chỉ từ 7.245.824 trở đi:
- 5-2 ở trần 164/1.464 lần cập nhật (11%);
- 3-1 ở trần 54 lần, 5-1 18 lần.

Khi đó các màn khác đã gần 0,9, và tốc độ học còn dưới 28%. Trần vì vậy có tác dụng ở cuối lượt chứ không phải "không chạm"; nó giới hạn phần của 5-2 đúng lúc bước đã ít tác dụng.

### 11.10 Mạng 8/8 chơi 24 màn chưa học (2/12/2026)

Dũng hỏi mạng 8/8 chơi các màn còn lại ra sao. Đây là phép chẩn đoán, không học thêm bước nào.
- Lệnh: `python experiments/unseen_levels.py --ckpt runs/more-levels/eight-from-old-4m/checkpoints/step_009998336.pt --out-dir runs/more-levels/eight-from-old-4m/eval/unseen-levels-20ep-seed2026 --jobs 6 --label "8 màn mới"`.
- Cách chấm giống lần chấm mạng 8 màn cũ (`runs/8-levels/from-scratch-10m/eval/inside-network-009998336/unseen-levels/`): `evaluate.py`, 20 lượt mỗi màn, seed 2026. Như vậy hai mạng so được trực tiếp. Script được thêm mạng 8 màn cũ vào bảng so sánh và tùy chọn `--label`.
- Bảng đầy đủ (mỗi màn một bảng, so với mạng 2 màn và ba mạng chuyên) ở `unseen-levels.md` trong thư mục trên.

**Dự đoán ghi trước khi chạy:**
- Thời gian khoảng 8 phút (6–12 phút) với 6 tiến trình. Lần trước 2 tiến trình mất 13,5 phút, và màn lâu nhất (2-3) mất 7 phút.
- Gần như 0 cờ; x trung bình khoảng 13–20% chiều dài màn.
- 6-4 (bố cục đầu giống 1-4, cờ cùng ở x 2.244) là màn duy nhất có thể có cờ.
- 2-1 (học trong 4M bước đầu rồi bỏ) đi xa nhưng ≤ 1 cờ.

**Kết quả** (12:40–12:45 giờ máy, **309 giây**):

| | Mạng 8/8 mới | Mạng 8 màn cũ |
|---|---|---|
| Lượt chạm cờ trên các màn chưa học | **0/480** (24 màn) | 0/480 (24 màn) |
| x trung bình, 23 màn cả hai đều chưa học | **446** | 384 |
| x xa nhất trung bình, cùng 23 màn | **872** | 648 |
| % màn đi được (trung bình / xa nhất), 15 màn có x cờ, chung | 15,0% / 28,6% | 13,7% / 21,8% |
| Mạng mới xa hơn ≥ 50 / hòa / kém hơn ≥ 50 (cùng 23 màn) | 11 / 9 / 3 | |

- **Không màn mới nào qua được.** Mạng không tự tổng quát hóa sang màn chưa thấy; muốn qua màn nào thì phải học màn đó.
- **Mạng mới đi xa hơn mạng cũ một chút.** x trung bình cao hơn 16%, x xa nhất cao hơn 35%. Hơn nhiều nhất: 4-2 (+317), 7-2 (+218), 2-2 (+212), 7-3 (+208). Kém nhất: 8-1 (−93), 5-3 (−75), 1-3 (−61). Phép dấu 11 so với 3 cho p khoảng 0,06 (hai phía). 20 lượt mỗi màn cho sai số chuẩn của x trung bình khoảng 50–70, nên từng màn riêng lẻ chưa đủ để kết luận.
- **6-4: dự đoán sai.** Cả 20 lượt chết ở x 326 chỉ sau khoảng 29 bước, đều do chạm thanh lửa (`experiments/death_look.py`, ảnh `death-6-4/deaths-x300.png`).
  - Mạng mới qua được hố lava đầu (x 208–240). Ba mạng chuyên và mạng 8 màn cũ chết ngay ở hố này (x 232–237). Riêng mạng 2 màn (1-1 và 4-1) đi xa hơn mạng mới (trung bình 521, xa nhất 561).
  - Sau hố đầu, ở bậc x ≈ 370, 6-4 có một thanh lửa treo từ trần; ở chỗ này 1-4 chỉ có một khối trống (bản đồ ở `docs/reports/figures/castle-1-4-vs-6-4-map.png`, Mục 12). Mạng nhảy lên bậc theo nhịp đã học ở 1-4 và lao vào thanh lửa. (Bản ghi đầu của mục này viết "qua ba hố, chết ở hố thứ tư" là đọc nhầm ảnh: bốn cột của `deaths-x300.png` là bốn khung hình khác nhau, không phải một màn hình rộng.)
  - Nhiều khả năng mạng mới qua hố đầu là nhờ đã học 1-4 (cùng hình, cùng vị trí hố): nó khác mạng 8 màn cũ chủ yếu ở chỗ học 1-4 thay cho 2-1, và mạng cũ chết ngay ở hố này. Nhưng kỹ năng đó chỉ đưa mạng tới vật cản đầu tiên mà 1-4 không có.
- **2-1: quên một phần.** x trung bình 994 (xa nhất 2.280), 0 cờ. Ở checkpoint 4M, chỗ tách nhánh, 2-1 đạt x trung bình khoảng 1.740 (200 lượt, seed 7 và 11, 0 cờ). Sau 6M bước không học 2-1, mạng đi được khoảng 57% quãng đường cũ. Mạng 8 màn cũ, học 2-1 suốt 10M, được 2.900 với 3/20 cờ.
- **Thời gian thật 5,2 phút**, nhanh hơn khoảng dự đoán. Màn lâu nhất vẫn là 2-3 nhưng chỉ mất khoảng 4 phút: mạng mới ít khi đứng kẹt trước tường tới hết 3.000 bước như mạng cũ.

## 12. Phép đo kỹ năng theo nhóm màn: 6-4 (3/12/2026; ghi trước khi chạy)

**Câu hỏi.** Dũng đề xuất: lấy một mạng cơ bản rồi học tiếp theo từng nhóm kỹ năng (lâu đài, mặt đất khó, cầu và cá...). Cả kế hoạch dựa vào một giả định: đã học một màn của nhóm thì các màn cùng nhóm học rẻ hơn hẳn. Phép đo này kiểm giả định đó trên nhóm lâu đài. Dũng duyệt 3/12/2026, mỗi nhánh 300 nghìn bước.

**Cách làm.** Hai nhánh giống hệt nhau, chỉ khác checkpoint xuất phát. Cả hai học riêng 6-4:
- **Nhánh mới:** mạng 8/8 (`runs/more-levels/eight-from-old-4m`, bước 9.998.336), **đã học 1-4**.
- **Nhánh cũ:** mạng 8 màn cũ (`runs/8-levels/from-scratch-10m`, bước 9.998.336), chưa học 1-4 (học 2-1 thay vào chỗ đó).
- Hai mạng cùng bước, cùng γ 0,9, λ 1,0, thưởng, mẹo, kiến trúc. Khác biệt lớn nhất là có học 1-4 hay không. Còn một khác biệt không tách được: 6M bước cuối của hai mạng khác nhau (chia bước khác, 2-1 thay 1-4).
- Cấu hình `configs/group-6-4-skill-probe.yaml`; chạy bằng `bash experiments/chain_skill_6_4.sh` (nhánh mới rồi nhánh cũ, mỗi lúc một lượt, kèm `watchdog.sh`). Thư mục `runs/more-levels/skill-6-4-from-new8` và `runs/more-levels/skill-6-4-from-old8`.
- Đây chỉ là phép đo. 2 × 299.008 bước ghi riêng, không tính vào đường 10M của mạng kết quả nào.

**Thông số và lý do.**

| Thông số | Giá trị | Vì sao |
|---|---|---|
| Số bước | 299.008 = 73 × 4.096 | Bội lớn nhất của 4.096 mẫu mỗi lần cập nhật không quá 300 nghìn (Dũng chốt 300 nghìn) |
| Môi trường | 16 × 256, đều chơi 6-4 | Như lượt 8 màn; GPU, seed 1 |
| Tốc độ học | 2e-4, **không giảm** | Giảm tuyến tính về 0 trong 299k bước thì nửa sau gần như không học (bài học Mục 11: khi tốc độ học gần 0, chính sách gần như đứng yên), phép đo tốc độ học sẽ nhiễu. 2e-4 là tốc độ học đầu lượt của cả hai mạng |
| Hệ số entropy | 0,01, không đổi | Giá trị đầu lượt của cả hai mạng; màn mới cần khám phá. Hai mạng kết thúc ở 0,002 |
| γ, λ, thưởng, mẹo | 0,9; 1,0; [1, 1, 2, 0, 0]; cắt lượt sau 200 bước không tiến; thưởng cờ 2,0 | Giữ đúng như lúc hai mạng học, để chỉ đo kỹ năng chứ không đo việc đổi cấu hình |
| `target_kl` | 0,03 | Chặn những lần cập nhật đầu quá mạnh khi tốc độ học nhảy từ gần 0 lên 2e-4 |

**Bản đồ.** `docs/reports/figures/castle-1-4-vs-6-4-map.png`: 1-4 ở trên, 6-4 ở dưới; chấm đỏ là chỗ mạng 8/8 chết, chấm xanh là chỗ mạng 8 màn cũ chết (20 lượt mỗi mạng, seed 2026). Cách vẽ là cho Mario bay qua màn như `experiments/level_map.py`. Mario chỉ bay tới x 1.538 (màn dài khoảng 2.250), nên bản đồ chỉ có đoạn x 0–1.556.

- **Hình và vị trí hố của hai màn giống hệt nhau:** cầu thang đầu, ba hố lava ở x 208–240, 420–465, 515–560, cùng dáng trần và sàn.
- **6-4 thêm vật cản:**
  - thanh lửa treo trần ở x ≈ 370 và x ≈ 600 (1-4 chỉ có khối trống);
  - lửa nhảy lên từ hố 2 và hố 3;
  - một thanh lửa dài treo trần ở x ≈ 1.280;
  - hai thanh lửa ở x ≈ 790 và 970 đổi chỗ trên/dưới so với 1-4.
- Đoạn x > 1.556 không có trên bản đồ. Ở 1-4, phép thử 1 thấy hai vùng khó là x 1.792 (thanh lửa) và x 2.048 (Bowser trên cầu).

| Vùng | x | So với 1-4 | Hiện tại |
|---|---|---|---|
| Z1 | 208–240, hố 1 | giống | mạng cũ chết 20/20 (x 230–349); mạng 8/8 qua |
| Z2 | 330–390, thanh lửa treo trần trên bậc | **mới** | mạng 8/8 chết 20/20 ở x 326–329 |
| Z3 | 420–490, hố 2 có lửa nhảy, thanh lửa x 480 | hố và thanh lửa giống, lửa nhảy mới | chưa tới |
| Z4 | 515–620, hố 3 có lửa nhảy, thanh lửa treo trần x 600 | phần lớn mới | chưa tới |
| Z5 | 768–1.150, hành lang ba thanh lửa | cùng vị trí, khác độ cao | chưa tới |
| Z6 | 1.150–1.556, đoạn thấp, bốn thanh lửa | thêm một thanh lửa | chưa tới |
| Z7 | > 1.556, thanh lửa rồi Bowser | chưa vẽ được | chưa tới |

**Số đo (chốt trước).**
1. **Chính:** số bước tới khi tỉ lệ chạm cờ lúc học (100 lượt gần nhất, đọc từ `episodes.csv`) lần đầu ≥ 0,3, gọi là $T_\text{mới}$ và $T_\text{cũ}$. **Tỉ số tăng tốc** $= T_\text{cũ} / T_\text{mới}$. Nhánh nào không tới 0,3 trong 299k thì tính $T$ = 299.008, và tỉ số ghi là "≥".
2. Chấm checkpoint cuối 10.297.344 của mỗi nhánh: 100 lượt seed 7 và 100 lượt seed 11 (tự chạy trong `run_more_levels.sh`).
3. Đường $q$ (x trung bình / 2.244) theo từng 25 nghìn bước và tỉ lệ chết theo vùng Z1–Z7 từ `episodes.csv`.

**Dự đoán ghi trước.**
- Lấy mốc từ 1-4 ở phép thử 1, khi mạng 8 màn cũ học 1-4 lần đầu: $q$ từ 0,32 lên 0,78 sau 50–75 nghìn bước riêng; chạm cờ lúc học 0,24 ở 50–75k, 0,41 ở 100–125k.
- 6-4 khó hơn 1-4, vì nhiều thanh lửa hơn và có lửa nhảy. Mình đoán 6-4 tốn gấp 1,5–2,5 lần 1-4.
- **Nhánh mới:** Z2 qua được sau khoảng 25–50 nghìn bước. $T_\text{mới}$ khoảng 80–180 nghìn. Chấm cuối 0,45–0,85.
- **Nhánh cũ:** phải học thêm Z1 và cả phần Bowser. $T_\text{cũ}$ khoảng 150 nghìn tới không tới. Chấm cuối 0,15–0,65.
- **Tỉ số tăng tốc:** trung vị khoảng 1,6; P(≥ 2) khoảng 40%, P(< 1,3) khoảng 30%.

**Luật đọc kết quả (chốt trước).**
- Tỉ số ≥ 2, và chấm cuối của nhánh mới hơn nhánh cũ ≥ 0,15: kỹ năng theo nhóm màn là có thật. Khi đó viết kế hoạch học theo nhóm (lâu đài: 6-4, 5-4, 2-4; rồi mặt đất khó; rồi cầu và cá), mỗi chặng ôn lại mọi màn đã học.
- Tỉ số < 1,3: không thấy lợi riêng của nhóm màn; lợi chỉ đến từ việc học chung. Khi đó quay về phương án A/B ở cuối Mục 11.
- Ở giữa: chưa kết luận được với một seed. Hỏi Dũng có chạy seed 2 cho cả hai nhánh không.

**Thời gian dự kiến.** GPU khoảng 255 bước/giây, nên mỗi nhánh học khoảng 20 phút, chấm 200 lượt thêm khoảng 3–6 phút. Hai nhánh chạy lần lượt, tổng khoảng 50 phút.

**Đúng luật đề.** Nối từ checkpoint của chính nhóm (Mục 3.4). Mẹo chỉ ở trong `if not eval_mode:`, `evaluate.py` không đổi, đầu vào vẫn chỉ là khung hình. `bash experiments/check_rules.sh` chạy trước và sau.

### 12.1 Kết quả (3/12/2026)

Chạy 01:14–01:59 giờ WSL (UTC), tức 08:14–08:59 giờ máy. Nhánh mới học trong 19 phút, nhánh cũ 21 phút; mỗi nhánh chấm thêm khoảng 2 phút. Tốc độ 180–260 bước/giây; đầu lượt chậm vì lượt ở lâu đài rất ngắn. `check_rules.sh` không báo sai, cả trước và sau. Bảng in bằng `python experiments/skill_probe_report.py`. Ảnh chỗ chết ở `runs/more-levels/skill-6-4-from-<new8|old8>/eval/death-look-seed7/` (`experiments/death_look.py`, 100 lượt seed 7).

**So với dự đoán ghi trước.**

| | Dự đoán | Nhánh mới (từ 8/8) | Nhánh cũ (từ 8 màn cũ) |
|---|---|---|---|
| Bước tới chạm cờ lúc học 0,3 | mới 80–180k; cũ 150k tới không tới | **không tới** (tới 0,1 ở 248k) | **không tới** (không tới cả 0,1) |
| Tỉ số tăng tốc | trung vị 1,6 | không tính được: cả hai không tới 0,3 | |
| Chấm cuối (100 seed 7 + 100 seed 11) | mới 0,45–0,85; cũ 0,15–0,65 | **0,08** (10 + 6 = 16/200), x trung bình 1.201 | **0,01** (1 + 1 = 2/200), x trung bình 1.278 |
| Qua Z2 (thanh lửa treo trần) | sau 25–50k | đúng: chết ở Z2 0,18 ở 1/3 đầu, 0,03 ở 1/3 cuối | không phải vật cản (0,01) |

**Dự đoán sai ở mức chính.** 6-4 khó hơn nhiều so với "1,5–2,5 lần 1-4". Sau 299k bước, không nhánh nào gần ngưỡng.

**Đường $q$ / chạm cờ lúc học** (mỗi ô 25 nghìn bước):

| Nhánh | 0–25k | 25–50k | 50–75k | 75–100k | 100–125k | 125–150k | 150–175k | 175–200k | 200–225k | 225–250k | 250–275k | 275–299k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mới | 0,19 / 0 | **0,40** / 0 | 0,43 / 0 | 0,44 / 0,01 | 0,44 / 0 | 0,45 / 0 | 0,46 / 0 | 0,42 / 0 | 0,44 / 0,01 | 0,50 / 0,06 | 0,45 / 0,03 | 0,43 / 0,05 |
| cũ | 0,14 / 0 | 0,19 / 0 | 0,18 / 0 | 0,26 / 0 | 0,45 / 0 | 0,59 / 0,01 | 0,70 / 0,01 | 0,69 / 0,01 | 0,66 / 0,01 | 0,85 / 0,02 | 0,50 / 0 | 0,49 / 0 |

**Tỉ lệ chết theo vùng lúc học** (1/3 đầu → 1/3 cuối; số lượt tới vùng ở 1/3 cuối trong ngoặc):

| Vùng | Nhánh mới | Nhánh cũ |
|---|---|---|
| Z1 hố 1 (giống 1-4) | 0,01 → 0,00 | **0,35** → 0,01 |
| Z2 thanh lửa treo trần (mới) | 0,18 → 0,03 | 0,01 → 0,01 |
| Z3 hố 2 có lửa nhảy | 0,12 → 0,00 | 0,33 → 0,06 |
| Z4 hố 3, thanh lửa x 600 | 0,32 → 0,14 | **0,98** → 0,06 |
| Z5 hành lang thấp có thanh lửa | 0,77 → **0,78** (937) | 0,25 → **0,39** (660) |
| Z6 đoạn thấp | 0,96 → 0,50 (206) | 1,00 → 0,39 (400) |
| Z7 cuối màn, Bowser | 0,88 → **0,59** (103) | – → **0,98** (245) |

**Chấm cuối, theo đoạn** (gộp 200 lượt):
- **Đoạn cuối (x ≥ 1.556), có Bowser.** Nhánh mới: 36 lượt tới đây, 16 lượt qua màn (0,44). Nhánh cũ: 47 lượt tới, 2 lượt qua (0,04). Phép kiểm chính xác Fisher một phía cho p ≈ 1e-5.
- **Hành lang thấp (Z5).** Cả hai chết ở cùng một chỗ, x 931–938: một thanh lửa trên khối trần quay xuống trong hành lang chỉ cao khoảng 3 ô, Mario chạy thẳng vào. Muốn qua phải đứng chờ thanh lửa quay đi. Tỉ lệ chết ở Z5: mới 89/177 (0,50), cũ 113/197 (0,57).
- Nhánh cũ đi xa hơn một chút theo x trung bình (1.278 so với 1.201), nhưng gần như không qua được Bowser.

**Đọc kết quả.**
1. **Có chuyển kỹ năng, nhưng chỉ ở những đoạn giống hệt 1-4.**
   - Đầu màn (hố 1, hố 2, hố 3): nhánh mới qua ngay. Nhánh cũ mất khoảng 100 nghìn bước mới qua (Z1 0,35, Z4 0,98 ở 1/3 đầu); $q$ ở 25–50k là 0,40 so với 0,19.
   - Cuối màn (Bowser): 0,44 so với 0,04 khi chấm. Đây là tín hiệu chuyển giao rõ nhất.
2. **Vật cản mới thì kỹ năng cũ không giúp gì.**
   - Hành lang thấp có thanh lửa (Z5) chặn cả hai mạng như nhau khi chấm.
   - Lúc học, nhánh mới đứng yên ở Z5 khoảng 200 nghìn bước (0,77 → 0,78), trong khi nhánh cũ giảm được xuống 0,39.
   - Một khả năng là entropy: nhánh mới giảm entropy chính sách sớm (0,08–0,09 từ 45k tới 170k), còn nhánh cũ lên tới 0,43 ở 168k khi đang tiến. Tức là mạng đã "tự tin" thì khám phá ít hơn ở vật cản mới. Đây mới là giả thuyết, chưa kiểm.
3. **Theo luật chốt trước:** không nhánh nào tới 0,3, nên không tính được tỉ số; chấm cuối chênh 0,07, dưới mức 0,15. Không lọt vào nhánh "kỹ năng nhóm có thật" hay "< 1,3", tức là **ở giữa**. Luật nói: hỏi Dũng có chạy seed 2 không.
4. **Hệ quả cho kế hoạch học theo nhóm.**
   - Phần tiết kiệm được bằng chi phí của các đoạn giống hệt màn đã học. Ở đây là khoảng 100 nghìn bước ở đầu màn, cộng đoạn Bowser.
   - Chi phí của một màn mới trong nhóm nằm chủ yếu ở các vật cản mới. Ở 6-4, phần đó trên 300 nghìn bước với cả hai mạng.
   - Vì vậy "học một màn của nhóm thì các màn cùng nhóm rẻ hẳn" không đúng với 6-4. Lợi có thật nhưng nhỏ so với chi phí của màn.

## 13. Phương án A: mạng mở rộng, 8/8 + 2-1 với γ riêng (3/12/2026; ghi trước khi chạy; chờ Dũng duyệt số bước)

**Vì sao.** Dũng chọn quay lại phương án A/B (cuối Mục 11, sau phép đo 6-4 ở Mục 12).
- A là học tiếp mạng 8/8, nên vượt trần 10M: mạng của A tính riêng là "mạng mở rộng", không thay mạng 8/8.
- Chặng đầu của A cũng là phép thử cơ chế cho B, tức chạy lại trong trần với 9 màn: **γ riêng từng màn** có cho 2-1 học được bức tường mà không kéo 5-2, 5-1 xuống không.
- Ở phép thử 1 (γ 0,97 cho mọi màn), 5-2 mất 20 điểm và 5-1 mất 15 điểm. Phép thử đó không tách được nguyên nhân là γ hay là 6 màn mới cùng chen vào.

**Mã mới: `algo.per_level` (mục 7 ở đầu `mario_ppo/train_joint.py`).**
- Mỗi bước dùng γ, λ của màn đang chơi ở bước đó (`gae_per_step`).
- Thưởng của màn i nhân $(1-\gamma_i)/(1-\gamma)$, để giá trị mọi màn cùng một thang: critic và phép chuẩn hóa lợi thế dùng chung.
- Khi một môi trường đổi màn ở lượt mới, lợi thế không truyền qua ranh giới lượt.
- Không có khóa này thì đi đúng nhánh `compute_gae` cũ.
- Bài kiểm mới ở `tests_group/test_train_joint.py`:
  - γ không đổi cho đúng `compute_gae`;
  - mỗi cột cho đúng `compute_gae` với γ của nó;
  - đổi màn giữa đoạn thu không làm lẫn hai lượt;
  - hệ số thưởng 0,3 cho γ 0,97;
  - báo lỗi cấu hình sai;
  - một lượt học tí hon chạy hết và lưu γ trong checkpoint.
- Đầu vào của mạng không đổi: γ chỉ dùng khi tính lợi thế lúc học. Đây là đổi siêu tham số, được phép theo đề bài Mục 3.4.
- Ghi chú: `test_single_level_gives_the_same_numbers_as_train` và `test_allocation_run_logs_the_split_and_keeps_progress_columns` lúc qua lúc trượt, **cả với mã đã commit** (2/4 và 2/6 lần trượt ở bản HEAD; mã mới 6/6 lần qua bài thứ hai). Hai lượt học tí hon cùng cấu hình không luôn cho cùng con số, nên đây không phải lỗi do `per_level`.

**Điểm xuất phát của 2-1 (đo lại 3/12/2026).** Mạng 8/8 chấm trên 2-1, mỗi seed 100 lượt (tệp `runs/more-levels/eight-from-old-4m/eval/100-seed{7,11}_009998336_2-1.json`, ảnh ở `eval/look-2-1/`):

| | Mạng 8/8 (seed 7 / 11) | Lượt 8 màn cũ ở 1,90M (seed 7) | ở 4,0M, chỗ tách nhánh (seed 7 / 11) | ở 6,30M | ở 9,998M |
|---|---|---|---|---|---|
| Chạm cờ /100 | 0 / 0 | 0 | 0 / 0 | 8 | 2 |
| x trung bình | 994 / 939 | 1.414 | 1.701 / 1.780 | 2.045 | 2.790 |
| Tới x ≥ 1.400 | 21 / 21 | 54 | – | 78 | 97 |
| Tới x ≥ 3.000 (bức tường) | 0 / 1 | 0 | – | 11 | 75 |

- **Mạng 8/8 đã quên phần lớn 2-1:** 6M bước không học 2-1 đưa x từ khoảng 1.740 về 970. Nó đứng sau cả lượt cũ ở 1,9M.
- Lượt chết dồn ở đầu màn: x 600–799 chiếm 44/100 lượt, do nhóm Goomba ở x ≈ 640 và đáp trúng cây ăn thịt trên ống ở x ≈ 730.
- Vì vậy con số "+1,5M thì 2-1 ≥ 0,6" mình nói trước đây là quá lạc quan. Phép thử 1 bắt đầu từ mạng mà 75% số lượt đã tới tường; mạng 8/8 thì không lượt nào tới.

**Chi phí của 2-1 (bước riêng, γ 0,97).**
- Giai đoạn 1, học lại đầu màn tới khoảng x 2.000 và bắt đầu tới tường. Ở lượt cũ (γ 0,9, học chung) đoạn từ x 1.414 lên 2.045 tốn khoảng 800k bước riêng. Học lại thường nhanh hơn học lần đầu, và γ 0,97 giúp cả khe ống ở x 2.000–2.099 (chỗ Mario đứng tới hết giờ). Ước **0,3–0,6M**.
- Giai đoạn 2, qua tường và phần còn lại tới 0,8. Từ trạng thái 6,30M, nhánh chỉ học 2-1 với γ 0,97 được 17/100 sau 0,5M, 62/100 sau 1,0M, 78/100 sau 1,5M (hai seed tương tự). Từ trạng thái 10M (75% tới tường), phép thử 1 được 79/200 sau 137k. Ước **0,5–1,2M**.
- **Tổng khoảng 0,8–1,8M bước riêng, trung tâm khoảng 1,3M.**

**Cấu hình** `configs/group-8-plus-2-1-per-level-gamma.yaml`; thư mục `runs/more-levels/plus-2-1-per-level-gamma`.

| Thông số | Giá trị | Vì sao |
|---|---|---|
| Màn | 8 màn của mạng 8/8 + 2-1 | |
| Môi trường | 18 × 256 = 4.608 mẫu mỗi lần cập nhật | 9 màn: `num_envs` phải chia hết cho 9 (như lượt 9 màn) |
| γ, λ | 0,9 / 1,0 cho 8 màn cũ; **2-1: 0,97 / 0,95**, thưởng × 0,3 | 8 màn cũ giữ đúng cấu hình đã học; 2-1 như nhánh γ 0,97 và phép thử 1 |
| Tốc độ học | luật KL (mục tiêu 0,02), trần thật 4,0e-4 ở đầu, giảm tuyến tính về 0 ở 13.998.080 | Như phép thử 1, đã dùng khi nối tiếp một mạng 10M; giảm về 0 để chính sách cuối ổn định khi chấm |
| Entropy | 0,010 ở đầu, giảm về 0,001 | Như phép thử 1 |
| Chia bước | target 0,9, sàn 0,05, trần 0,45 | Lúc đầu: 2-1 0,45; 5-2 0,15; 3-1 0,10; năm màn còn lại 0,05 mỗi màn. Sàn 0,05 gần mức 0,06 ở chặng cuối của lượt 8/8 |
| Mẹo, thưởng | như lượt 8/8 | |
| Tổng bước | **+3.999.744** (868 lần cập nhật), tới 13.998.080 | Đủ cho khoảng 1,8M bước riêng của 2-1, tức mức trên của khoảng ước |
| Chặng 1 | **+1.502.208**, dừng cứng ở 11.500.544 | Kiểm theo luật dưới đây trước khi chi phần còn lại |

**Dự đoán ghi trước.**
- **Ở 11.500.544** (2-1 có khoảng 0,68M bước riêng; số lúc học):
  - 2-1: x trung bình 1.800–2.600; 20–60% số lượt tới x ≥ 3.000; chạm cờ lúc học 0,05–0,30.
  - 8 màn cũ: 1-1, 3-2, 4-1, 6-1, 1-4 ≥ 0,85; 5-1 0,80–0,92; 3-1 0,75–0,90; 5-2 0,70–0,88 (dễ tụt nhất, như ở phép thử 1).
- **Ở 13.998.080** (chấm 100 lượt seed 7 + 100 lượt seed 11 mỗi màn):
  - 2-1 khoảng 0,75 (0,5–0,9); P(2-1 ≥ 0,8) khoảng 45%.
  - P(8 màn cũ đều ≥ 0,8) khoảng 60–70%.
  - **P(9/9) khoảng 30%.** Khả năng nhất là 8/9: hoặc 2-1 dưới 0,8, hoặc 5-2/3-1 tụt.
- **Thời gian:** khoảng 250 bước/giây trên GPU. Chặng 1 khoảng 1 giờ 40 phút. Cả lượt khoảng 4 giờ 25 phút, cộng khoảng 15 phút chấm 9 màn × 200 lượt.

**Luật ở 11.500.544 (chốt trước; dùng số lúc học, không chấm checkpoint giữa lượt).**
- **Đi tiếp tới 13.998.080** nếu cả hai điều sau đúng:
  - (a) 2-1 đang tiến: trong 300 lượt 2-1 cuối, ≥ 25% số lượt tới x ≥ 3.000, hoặc chạm cờ lúc học ≥ 0,10;
  - (b) không màn cũ nào có chạm cờ lúc học (100 lượt gần nhất) dưới 0,70.
- **(a) sai:** dừng. 2-1 đắt hơn mô hình trên; báo lại và đề xuất hướng khác.
- **(b) sai:** dừng và báo. Hướng sửa có thể là nâng sàn.
- **Cho B:** nếu ở 11.500.544 chạm cờ lúc học của 2-1 đã ≥ 0,30, tức 2-1 rẻ hơn mức trung tâm 1,3M, thì B (9 màn trong trần, nhánh từ 4M cũ, nơi 2-1 còn ở x khoảng 1.740) đáng chạy. Theo phép phát lại ở Mục 6, B chỉ có khoảng 1,5M bước dư cho 2-1.

**Đúng luật đề.**
- Nối tiếp checkpoint của nhóm (đề bài Mục 3.4).
- Mẹo chỉ ở trong `if not eval_mode:`; `evaluate.py` không đổi; mạng chỉ nhận khung hình.
- `check_rules.sh` chạy trước mỗi chặng (`start_more_levels.sh` tự chạy) và sau lượt.
- Trước khi nộp hay báo cáo mạng này phải commit `train_joint.py`, cấu hình và bài kiểm (Quy định 3.5.4).
