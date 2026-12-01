# Báo cáo màn 5-2

Cập nhật lần cuối: 1/12/2026: thêm mạng 8 màn nhánh từ 4M (nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới bước 9.998.336, `runs/more-levels/eight-from-old-4m`; chỉ chấm checkpoint cuối; mạng được **8/8 màn ≥ 0,8**; **5-2 được 167/200 = 83,5%, lần đầu một mạng qua ngưỡng ở màn này**, sát ngưỡng nhất trong 8 màn), Mục 1, 2, 3, 4 và 7. Lần trước: 30/11/2026: thêm lượt 9 màn (một mạng học chung 9 màn từ đầu, `runs/more-levels/nine-from-scratch`, học tới bước 9.999.360; chấm checkpoint 6.501.888 và checkpoint cuối; mạng cuối được 6/9 màn ≥ 0,8, 5-2 trượt), Mục 2, 3, 4 và 7. Trước đó: 29/11/2026: thêm phép thử 1 (một mạng 14 màn nối tiếp lượt 8 màn, `runs/more-levels/probe1-gamma97`; chỉ checkpoint cuối được chấm), Mục 2 và 4. Trước đó: 24/11/2026, 10:30. Lượt 8 màn đã kết thúc ở bước 9.998.336; 10 checkpoint của nó đã được chấm 100 lượt seed 7 trên 5-2, 2 checkpoint đã được chấm theo lệnh của đề. Checkpoint cuối đã được chấm thêm 100 lượt seed 11.

Quy ước: **bước** là bước tác tử. **Số chấm** là kết quả của `evaluate.py` (100 lượt seed 7 để ra quyết định, 20 lượt seed 2026 là đúng lệnh chấm của đề). **Số lúc huấn luyện** là tỉ lệ chạm cờ của 100 lượt huấn luyện gần nhất trong `progress.csv`; hai loại số có thể lệch nhau hơn 10 điểm. Cờ của 5-2 ở x = 3193; ngưỡng vượt màn là 0,8.

## 1. Kết quả tốt nhất hiện có

| Mạng | Checkpoint | 100 lượt, seed 7 | 20 lượt, seed 2026 |
|---|---|---|---|
| Một mạng 8 màn (cao nhất theo 100 lượt) | `runs/8-levels/from-scratch-10m`, bước 9.900.032 | 71/100 | 12/20 |
| Một mạng 8 màn (checkpoint cuối) | `runs/8-levels/from-scratch-10m`, bước 9.998.336 | 68/100 | 18/20 |
| **Một mạng 8 màn nhánh từ 4M (checkpoint cuối; 8/8 màn ≥ 0,8)** | `runs/more-levels/eight-from-old-4m`, bước 9.998.336 | **85/100 (seed 11: 82/100)** | chưa chấm |

Ở checkpoint cuối (bước 9.998.336), mạng 8 màn đạt 68/100 theo 100 lượt seed 7 và 18/20 theo lệnh chấm. Hai loại số chấm cho kết luận khác nhau về ngưỡng 0,8, nên chưa nói được màn 5-2 đã vượt. Checkpoint cao nhất theo 100 lượt là bước 9.900.032 (71/100). Màn 5-2 không có checkpoint nộp; số ở đây chỉ dùng cho báo cáo. Theo quy ước của các báo cáo này, quyết định dựa vào 100 lượt seed 7 (68/100), nên 5-2 được tính là chưa vượt ngưỡng. 20 lượt dao động mạnh hơn: ở bước 9,90M cùng mạng chỉ được 12/20.

Lần chấm kiểm tra bằng seed 11 ở checkpoint cuối cho 82/100, lệch 14 điểm so với seed 7. Để có con số không phụ thuộc seed, checkpoint cuối được chấm đủ 31 giá trị NOOP, mỗi giá trị 10 lượt: 228/310 = 73,5% (khoảng tin cậy 95% là 68,4–78,1%). **Kết luận: mạng 8 màn cũ chưa vượt ngưỡng 0,8 ở 5-2**; tỉ lệ thật khoảng 74%. Chi tiết ở Mục 5.

**Mạng 8 màn nhánh từ 4M (1/12/2026) là mạng đầu tiên qua ngưỡng 0,8 ở 5-2 khi chấm:** 167/200 = 83,5% (seed 7: 85, seed 11: 82), khoảng tin cậy 95% 77,7–88,0% (Wilson). Đây là kết quả tốt nhất hiện có ở 5-2, và nhờ nó mạng qua cả 8 màn của mình.
- **Sát ngưỡng nhất trong 8 màn của mạng.** Nó chỉ hơn ngưỡng 0,035, khoảng 1,3 lần sai số chuẩn nhị thức (0,026 với 200 lượt). Nếu tỉ lệ thật là 0,835, chấm lại 200 lượt khác thì khả năng còn ≥ 0,8 khoảng 90%.
- Hai seed chấm gần nhau (85 và 82), khác mạng 8 màn cũ (68 và 82).
- Chưa chấm đủ 31 giá trị NOOP ở mạng này. Phép thử 20 lượt với 10 seed chấm đang chờ Dũng duyệt. Chi tiết ở Mục 4.

## 2. Các lượt chạy có huấn luyện 5-2

Mọi lượt đều dùng seed 1, 8 môi trường × 512 bước, γ = 0,9, bộ hành động `simple`.

| Lượt chạy | Số màn | Tổng bước | Bước riêng trên 5-2 | Tốc độ học | Chạm cờ lúc huấn luyện, cuối lượt |
|---|---|---|---|---|---|
| `runs/8-levels/from-scratch-10m` | 8 | 9.998.336 | 1.525.487 | 2e-4 giảm về 0 | 77% |
| `runs/more-levels/probe1-gamma97` (phép thử 1; GPU, 14 × 256, γ 0,97, λ 0,95, thưởng × 0,3, entropy 0,01 → 0,001) | 14 | 1.505.280 (nối tiếp lượt 8 màn ở bước 9.998.336) | 88.751 thêm | luật KL, trần 4e-4 giảm về 0 | 58% |
| `runs/more-levels/nine-from-scratch` (lượt 9 màn; GPU, 18 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002) | 9 | 9.999.360 (học từ đầu, theo chặng; phương án A từ 6,5M) | khoảng 1.717k (17,2%) | 2e-4 giảm dần; KL mục tiêu 0,03 | 67% (làm mượt 9 dòng) |
| `runs/more-levels/eight-from-old-4m` (mạng 8 màn nhánh từ 4M; GPU, 16 × 256, γ 0,9, λ 1,0, clip 0,15, entropy 0,01 → 0,002 như lượt 8 màn cũ) | 8 | 5.996.544 (nối tiếp lượt 8 màn cũ ở bước 4.001.792, tới 9.998.336; theo chặng) | 1.256.671 thêm (1.813.387 tính cả 556.716 bước của lượt cũ tới 4M) | đi tiếp lịch 2e-4 giảm về 0 của lượt cũ (1,2e-4 ở 4M); KL mục tiêu 0,03 | 86% (làm mượt 9 dòng) |

- Ở lượt 8 màn, mỗi màn chạy trên một môi trường tới bước 2.002.944, nên 5-2 nhận 1/8 số bước đó. Sau đó phần bước chia theo tỉ lệ hỏng lúc huấn luyện (sàn 6%, trần 30%, ghi trong `allocation.csv`): 5-2 nhận 16% số bước của chặng này (15% ở triệu bước thứ 3, 17% ở triệu bước thứ 7, 16% ở triệu bước thứ 10).
- Bước riêng trên 5-2 = 1/8 của 2.002.944 bước đầu cộng dồn cột `steps_5-2` của `allocation.csv`.
- Lượt thử nối tiếp `runs/multi-level/restart-test` không có màn 5-2.
- Phép thử 1 học chung 8 màn cũ và 6 màn mới (1-4, 2-3, 3-4, 6-2, 7-1, 8-1). Bước chia theo luật (8) với sàn 3%, trần 15% (`allocation.csv`), nên 5-2 nhận 5,9% số bước của lượt. Cấu hình `configs/group-more-levels-cont.yaml`; thiết kế ở `docs/more-levels.md`, Mục 4.
- Lượt 9 màn học chung từ đầu 9 màn: 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4, 7-1 (thay 2-1 của lượt 8 màn bằng 7-1, thêm 1-4). Mỗi môi trường đổi màn sau mỗi lượt chơi. Ở chặng 1–3 (tới 6.501.888) bước chia theo luật (8) ngay từ bước 0, sàn 3%, trần 35%, cấu hình `configs/group-9-levels.yaml`. Cả lượt, 5-2 nhận 17,2% số bước (13,0% tới 6.501.888).
- Lượt 9 màn chạy theo chặng, dừng cứng: 0 → 1.502.208 → 4.004.352 → 6.501.888 → 7.252.992 → 8.004.096 → 9.004.032 → 9.999.360. Ở 6.501.888 luật đã chốt trước cho dừng (nếu chạy tới 10M, xác suất ước tính để ≥ 8/9 màn ≥ 0,8 khi chấm chỉ 32%, dưới ngưỡng 60%). Dũng duyệt phương án A, và lượt chạy tiếp tới 9.999.360 (trần 10M).
- Phương án A chỉ đổi cách chia bước, là mẹo chỉ dùng khi học (`evaluate.py` không đổi):
  - Chặng 4a–4c (6.501.888 → 9.004.032), `configs/group-9-levels-gap.yaml`: trọng số = max(0; 0,9 − tỉ lệ chạm cờ), sàn 3%, trần 35%.
  - Chặng 4d (9.004.032 → 9.999.360), `configs/group-9-levels-endgame.yaml`: chỉ 3-1 và 5-2 có trọng số (`allocation.focus`), sàn 5%, trần 45%. Phần bước thật trong 4d: 5-2 44%, 3-1 15%, mỗi màn khác 5–6%.
  - Chi tiết ở `docs/more-levels.md`, Mục 7, Mục 8.6 và 8.7.
- Mạng 8 màn nhánh từ 4M nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ (trọng số và optimizer), bỏ 2-1 và thêm 1-4: tập màn 1-1, 3-1, 3-2, 4-1, 5-1, 5-2, 6-1, 1-4. Tổng bước trên đường là 4.001.792 của lượt cũ cộng 5.996.544 của nhánh, tức 9.998.336 ≤ 10M. γ, λ, clip, tốc độ học, entropy và các mẹo như lượt cũ; tốc độ học và entropy đi tiếp đúng lịch theo bước tổng.
  - Điểm 4M được chọn vì ở checkpoint đó 5-2 đã qua hố sau đám bọ đen: 32/34 lượt tới hố qua được (`docs/more-levels.md`, Mục 10.10 và 11.1).
  - Bước chia theo luật `target` 0,9, sàn 4%, trần 30% (`configs/group-8-levels-old4m.yaml`); chặng cuối 8.003.584 → 9.998.336 dùng sàn 6% (`configs/group-8-levels-old4m-final.yaml`). Nhánh chạy theo chặng, dừng ở 4.501.504 → 5.500.928 → 6.500.352 → 8.003.584 → 9.998.336 để kiểm theo luật ghi trước; không luật nào báo, kể cả luật hố 5-2 ở 4,5M và luật kẹt.
  - 5-2 nhận 21,0% số bước của nhánh, nhiều nhất trong 8 màn (15% ở chặng đầu, 19–21% ở ba chặng giữa, 24% ở chặng cuối); ở lượt 8 màn cũ, sau 4M nó nhận 16%. Chi tiết ở `docs/more-levels.md`, Mục 11.

## 3. Đường cong học

![Tỉ lệ chạm cờ lúc huấn luyện của màn 5-2 qua các lượt chạy](figures/5-2-training.png)

Hình vẽ bằng `python experiments/level_curves.py 5-2`.

- **Màn 5-2 lên chậm nhất sau 2-1.** Số lúc huấn luyện lần đầu khác 0 ở 2,86 triệu bước (0,38 triệu bước riêng), chạm 50% ở 6,38 triệu (0,97 triệu riêng), chạm 80% lần đầu ở 8,94 triệu (1,36 triệu riêng).
- **Không ở yên trên 80%.** Cao nhất 81% ở 9,90 triệu bước, cuối lượt 77%; 50 dòng cuối nằm trong khoảng 71–81%. Đường cong vẫn đang lên khi tốc độ học về 0.
- Màn nhận nhiều bước thứ hai (1.525.487 bước riêng, 16% số bước của chặng chia theo tỉ lệ hỏng), sau 2-1.
- Lượt thử nối tiếp không có màn 5-2.
- **Lượt 9 màn (tới 9.999.360).** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) theo bước tổng: 1,5M 0,00; 2,5M 0,00; 3,0M 0,00; 3,5M 0,00; 4,0M 0,04; 4,5M 0,06; 5,0M 0,29; 5,5M 0,39; 6,0M 0,51; 6,5M 0,39; 7,25M 0,51; 8,0M 0,46; 9,0M 0,66; 9.999.360 0,67. Chưa tới 0,8 lúc học. Lượt 8 màn tới 0,8 lần đầu sau 1,36 triệu bước riêng; lượt 9 màn ở 1.717k bước riêng mới 0,67.
- Hệ số chậm k = 1,37 theo q (x trung bình lúc học chia x của cờ): q của lượt 9 màn ở o bước riêng xấp xỉ q của lượt 8 màn ở o/k, ước trên toàn bộ số liệu tới 6,5M. Theo q thì mỗi bước riêng dạy được ít hơn lượt 8 màn. Nhưng chạm cờ lúc học ở cùng khoảng 848k bước riêng không kém lượt 8 màn: 0,39 so với 0,31.
- **Mạng 8 màn nhánh từ 4M.** Chạm cờ lúc học (100 lượt gần nhất, làm mượt 9 dòng) ở 4,5M / 5,5M / 6,5M / 8,0M / 9.998.336 bước tổng: 0,28 / 0,41 / 0,48 / 0,70 / 0,86; lượt 8 màn cũ ở cùng mốc: 0,11 / 0,26 / 0,52 / 0,64 / 0,79. Tính trên 100 lượt học gần nhất trong `episodes.csv`, nó tới 0,8 lần đầu ở 8,53M bước tổng (khoảng 1.447k bước riêng; lượt 8 màn cũ 1,36 triệu), rồi không xuống dưới 0,75. Chạm cờ của mọi lượt học trong 8,0–9,0M là 0,75, trong 9,0–10M là 0,83: vẫn đang lên khi tốc độ học về 0.
- Tỉ lệ chết lúc học ở ba chỗ đã biết (số lượt chết ở chỗ đó chia số lượt tới chỗ đó, mọi lượt học trong chặng, `episodes.csv`):

  | Chỗ | 4,0–4,5M | 4,5–5,5M | 5,5–6,5M | 6,5–8,0M | 8,0–10M |
  |---|---|---|---|---|---|
  | Búa Bro (x 1856–2015) | 0,08 | 0,16 | 0,15 | 0,11 | **0,06** |
  | Hố sau đám bọ đen (x 2336–2495) | 0,10 | 0,05 | 0,06 | 0,03 | **0,02** |
  | Bậc thang cuối (x 2912–3071) | 0,44 | 0,29 | 0,10 | 0,05 | **0,02** |
  | Chạm cờ mọi lượt học | 0,22 | 0,36 | 0,51 | 0,66 | 0,80 |

  - Nhánh giữ được cú nhảy đúng ở hố mà lượt cũ đã học trước 4M: tỉ lệ chết ở hố chưa lúc nào quá 0,10.
  - Bậc thang cuối, chỗ mạng 8 màn cũ kẹt (Mục 5), giảm đều từ 0,44 xuống 0,02.
  - Búa Bro tăng ở 4,5–6,5M (khi nhiều lượt tới đó hơn) rồi mới giảm, và còn là chỗ chết lớn nhất ở chặng cuối.

Giới hạn: mỗi lượt chỉ một seed, và trong lượt 8 màn phần bước của từng màn đổi theo thời gian cùng lúc với tốc độ học và hệ số entropy. Các nhận xét trên là quan sát, chưa phải kết luận về nguyên nhân.

## 4. Số chấm theo checkpoint

### Một mạng 8 màn (`runs/8-levels/from-scratch-10m`)

| Bước | 1,90M | 2,00M | 3,40M | 3,50M | 6,20M | 6,30M | 8,00M | 9,00M | 9,90M | 9,998M (cuối) |
|---|---|---|---|---|---|---|---|---|---|---|
| Bước riêng trên 5-2 | 237.568 | 250.368 | 461.159 | 474.680 | 926.994 | 949.447 | 1.209.520 | 1.364.545 | 1.508.628 | 1.525.487 |
| Chạm cờ /100 (seed 7) | 0 | 0 | 0 | 0 | 38 | 47 | 55 | 61 | 71 | 68 |
| Chạm cờ /100 (seed 11) | – | – | – | – | – | – | – | – | – | 82 |
| x trung bình (seed 7) | 1323 | 1319 | 2001 | 2143 | 2617 | 2641 | 2558 | 2931 | 2977 | 2985 |
| Chạm cờ /20 (seed 2026) | – | – | – | – | – | – | – | – | 12 | 18 |

- Checkpoint cuối được chấm kiểm tra thêm 100 lượt seed 11: 82/100 (82 chạm cờ, 12 chạm địch, 6 rơi hố). Gộp với seed 7: 150/200 = 75,0%, khoảng tin cậy 95% 68,6–80,5% (công thức Wilson). Tệp ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed11/deaths-5-2/`. Video lượt chạm cờ đầu tiên theo lệnh chấm: `runs/8-levels/from-scratch-10m/eval/step-009998336-20ep-seed2026/videos/5-2.mp4`.
- Từ bước 6,30M tới cuối lượt, số chạm cờ /100 tăng từ 47 lên 68.
- Hai checkpoint cách nhau khoảng 100 nghìn bước có thể chênh 9 điểm (bước 6,20M và 6,30M: 38 và 47), nên không đọc xu hướng từ một checkpoint đơn lẻ.

### Phép thử 1: một mạng 14 màn, γ 0,97 (`runs/more-levels/probe1-gamma97`, 29/11/2026)

Nối tiếp checkpoint cuối của lượt 8 màn rồi học chung 14 màn trong 1.505.280 bước. Chỉ checkpoint cuối được chấm. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 4–6.

| | Điểm xuất phát (lượt 8 màn, bước 9.998.336) | Phép thử 1, bước 11.503.616 (cuối) |
|---|---|---|
| Bước riêng trên 5-2 | 1.525.487 | 1.614.238 (thêm 88.751) |
| Chạm cờ /100 (seed 7) | 68 | 57 |
| Chạm cờ /100 (seed 11) | 82 | 53 |
| Gộp 200 lượt | 150/200 | 110/200 |
| x trung bình (seed 7) | 2985 | 2758 |
| Chạm cờ lúc huấn luyện, cuối lượt | 77% | 58% |

- **5-2 tụt 40 lượt trên 200 (150 → 110, tức 55%).** Dự đoán ghi trước là 0,75–0,85 (từ khoảng 0,74): sai, tụt 20 điểm.
- Chạm cờ lúc học của 5-2 theo từng 150 nghìn bước của phép thử: 0,58 (0–150k), 0,54 (300–450k), 0,53 (450–600k), 0,44 (900–1.050k), 0,66 (1.350–1.500k). Phần lớn màn cũ tụt trong 300–600 nghìn bước đầu rồi lên lại; 5-2 thì thấp nhất ở 900–1.050k và chỉ lên lại ở 150 nghìn bước cuối.
- Critic quen γ mới sau khoảng 5 lần cập nhật (explained variance 0,52 → 0,88), nhanh hơn nhiều so với lúc các màn cũ tụt. Nguyên nhân chính vì vậy có lẽ là sáu màn mới cùng chen vào, không phải γ. Phép thử không tách được hai nguyên nhân vì không chạy đối chứng γ 0,9.
- **Chi phí học lại.** Khi học lần đầu, lượt 8 màn đi từ 0,55 tới 0,8 mất 520 nghìn bước riêng; học lại có lẽ cần 0,3–0,5M bước riêng. Phép thử 1 quá trần 10M bước của nhóm nên chỉ là phép đo. Lượt tiếp đề xuất (`docs/more-levels.md`, Mục 6, sửa 30/11/2026) tách nhánh từ bước 2.002.944 của lượt 8 màn và học 7 màn cũ cùng 1-4; phát lại luật chia bước đoán 5-2 là màn về cuối, tới 0,8 ở khoảng 8,5M. Lượt này không chạy: Dũng chọn lượt 9 màn học từ đầu thay cho nó (`docs/more-levels.md`, Mục 7).
- Tệp ở `runs/more-levels/probe1-gamma97/eval/100-seed7_011503616_5-2.json` và `100-seed11_011503616_5-2.json`.

### Lượt 9 màn (`runs/more-levels/nine-from-scratch`)

Một mạng học chung 9 màn từ đầu, học tới bước 9.999.360 theo chặng (Mục 2). Chỉ hai checkpoint được chấm, mỗi checkpoint 100 lượt seed 7 và 100 lượt seed 11: `step_006501888.pt` (lúc lượt tạm dừng chờ quyết) và checkpoint cuối `step_009999360.pt`. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 7 và Mục 8.

| Bước | 6.501.888 (lúc tạm dừng) | 9.999.360 (cuối) |
|---|---|---|
| Bước riêng trên 5-2 | khoảng 848k (13,0% số bước tới đó) | khoảng 1.717k (17,2% của lượt) |
| Chạm cờ /100 (seed 7) | 50 | 62 |
| Chạm cờ /100 (seed 11) | 50 | 72 |
| Gộp 200 lượt | 100/200 = 50% | 134/200 = 67% |
| x trung bình (200 lượt) | 2460 | 2802 |
| x xa nhất (200 lượt) | 3193 | 3193 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,39 | 0,67 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm |

- **Checkpoint cuối: 134/200 = 67%, chưa vượt ngưỡng 0,8.** Hơn 6.501.888 34 lượt, nhưng kém checkpoint cuối của lượt 8 màn (150/200, bước 9.998.336, 1.525.487 bước riêng) dù có nhiều bước riêng hơn.
- **Cả mạng ở checkpoint cuối: 6/9 màn ≥ 0,8 khi chấm.** Qua: 1-1, 3-1, 3-2, 4-1, 6-1, 1-4. Trượt: 5-1, 5-2, 7-1. Ở 6.501.888 là 2/9; mạng 8 màn cũ (bước 9.998.336) được 6/8.
- **Điểm chấm so với chạm cờ lúc học.** Ở 6.501.888, 5-2 chấm cao hơn lúc học (0,50 so với 0,39); ở checkpoint cuối hai số bằng nhau (0,67). Trung bình trên 9 màn, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,098) ở 6,5M và +0,018 (độ lệch chuẩn 0,027) ở cuối, như cuối lượt 8 màn (+0,015, độ lệch chuẩn 0,027).
- **Chỗ hỏng ở checkpoint cuối** (66 lượt hỏng trên 200, vùng 256 điểm ảnh): x 1792–2047 24 lượt, x 2304–2559 14 lượt, x 2816–3071 10 lượt. Vùng 1792–2047 chứa chỗ x 1838–1922 ở Mục 5; vùng 2816–3071 chứa bậc thang cuối x 2952–3020, chỗ hỏng nhiều nhất của mạng 8 màn.
- **Vùng x 1792–2047 không giảm lúc học.** Tỉ lệ chết lúc học $d_z$ (số lượt chết trong vùng chia số lượt tới vùng) của nó là 0,14 / 0,19 / 0,19 / 0,18 ở 6,5–7,25M / 7,25–8,0M / 8,0–9,0M / 9,0–10,0M bước tổng. Chặng 4d cho 5-2 443k bước riêng (44% số bước), nhưng chạm cờ lúc học chỉ đi 0,66 → 0,67 (trung bình mọi lượt trong 9,0–10,0M: 0,61, trên 1.923 lượt).
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`) không chạy: luật chốt trước chỉ chạy nó khi ≥ 8/9 màn qua ngưỡng khi chấm.
- Tệp ở `runs/more-levels/nine-from-scratch/eval/`: `100-seed7_006501888_5-2.json`, `100-seed11_006501888_5-2.json` (6.501.888), `100-seed7_009999360_5-2.json` và `100-seed11_009999360_5-2.json` (checkpoint cuối).

### Mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`)

Nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, rồi học chung 8 màn tới bước 9.998.336 (Mục 2). Chỉ checkpoint cuối `step_009998336.pt` được chấm, mỗi seed 100 lượt (seed 7 và seed 11). Điểm xuất phát được chấm cùng cách trước khi chạy. Thiết kế, dự đoán ghi trước và kết quả đủ ở `docs/more-levels.md`, Mục 11.

| | Điểm xuất phát (lượt 8 màn cũ, bước 4.001.792) | Nhánh, bước 9.998.336 (cuối) | Lượt 8 màn cũ, bước 9.998.336 (cuối) |
|---|---|---|---|
| Bước riêng trên 5-2 | 556.716 | 1.813.387 (thêm 1.256.671) | 1.525.487 |
| Chạm cờ /100 (seed 7) | 15 | 85 | 68 |
| Chạm cờ /100 (seed 11) | 15 | 82 | 82 |
| Gộp 200 lượt | 30/200 = 15% | **167/200 = 83,5%** | 150/200 = 75% |
| x trung bình (200 lượt) | 2336 | 2980 | 2996 |
| Chạm cờ lúc học (làm mượt 9 dòng) | 0,08 | 0,86 | 0,79 |
| Chạm cờ /20 (seed 2026) | chưa chấm | chưa chấm | 18 |

- **Cả mạng: 8/8 màn ≥ 0,8 khi chấm**, mạng đầu tiên của nhóm qua cả 8 màn của nó: 1-1 0,985; 3-1 0,87; 3-2 0,955; 4-1 0,98; 5-1 0,91; 5-2 0,835; 6-1 0,99; 1-4 0,965. Lượt 8 màn cũ được 6/8 (trượt 5-2 0,75 và 2-1 0,04), lượt 9 màn 6/9.
- **5-2: 167/200 = 83,5%, lần đầu một mạng qua ngưỡng ở màn này.** Dự đoán ghi trước chỉ cho P(≥ 0,8) khoảng 0,40–0,45, và P(8/8) khoảng 22–28%. Đây là màn sát ngưỡng nhất của mạng: hơn 0,8 khoảng 1,3 lần sai số chuẩn nhị thức, khoảng tin cậy 95% 77,7–88,0% (Mục 1).
- **Điểm chấm so với chạm cờ lúc học:** 0,835 so với 0,86. Trung bình trên 8 màn của nhánh, điểm chấm trừ chạm cờ lúc học là +0,003 (độ lệch chuẩn 0,021).
- **Chỗ hỏng khi chấm** (33 lượt trên 200), theo ba chỗ ở Mục 5 (lượt chết ở chỗ đó / lượt tới chỗ đó, gộp seed 7 và 11):

  | Chỗ | Mạng 8 màn cũ | Mạng 9 màn | Nhánh từ 4M |
  |---|---|---|---|
  | Búa Bro (x 1856–2015) | 10/194 (5%) | 24/186 (13%) | 15/190 (8%) |
  | Hố sau đám bọ đen (x 2336–2495) | 1/181 (0,6%) | 14/160 (9%) | 1/175 (0,6%) |
  | Bậc thang cuối (x 2912–3071) | 20/170 (12%) | 10/144 (7%) | **4/171 (2%)** |
  | Phần còn lại | sống 0,90 | sống 0,91 | sống 0,93 |
  | **Chạm cờ** | 150/200 | 134/200 | **167/200** |

  - **Búa Bro là chỗ chết lớn nhất còn lại** (15/33 lượt hỏng, ở x 1895–1920), và vẫn phụ thuộc thời điểm bắt đầu: cả 15 lượt rơi vào 7 giá trị NOOP (0, 4, 8, 24, 28, 29, 30), có 57 lượt chấm. 24 giá trị NOOP còn lại (143 lượt) không chết ở đây lần nào.
  - **Hố sau đám bọ đen:** 1/175, như mạng 8 màn cũ. Nhánh giữ cú nhảy đúng mà lượt cũ đã học trước 4M (Mục 3).
  - **Bậc thang cuối:** 4/171, thấp nhất trong ba mạng. Đây là chỗ mạng 8 màn cũ kẹt (12%).
  - 13 lượt chết còn lại rải ở x 878–966 (5 lượt), x 1273–1276 (3), x 2752–2765 (3; chỗ mạng 8 màn cũ rơi hố 3 lượt ở x 2762–2777), x 1698 và x 1855 (mỗi chỗ 1). Hai giá trị NOOP tệ nhất của mạng này là 8 (5/6 lượt hỏng) và 10 (5/7).
- **So với điều kiện ở `docs/more-levels.md`, Mục 9.4.** Muốn ≥ 0,8 cần cùng lúc Búa Bro ≤ 5%, hố ≤ 2%, bậc thang ≤ 5%, phần còn lại ≤ 7%. Nhánh đạt ba điều kiện sau (0,6%, 2%, 7%); Búa Bro 8% còn cao hơn mức cần, nhưng bậc thang thấp hơn nhiều nên tích vẫn qua: 0,921 × 0,994 × 0,977 × 0,934 ≈ 0,835.
- **Lượt 8 màn học từ đầu chưa bao giờ qua hố này.** Lượt đó (`runs/more-levels/eight-from-scratch`, cùng tập 8 màn, dừng ở 6.500.352; `docs/more-levels.md`, Mục 10.9–10.10) gặp hố từ 1,5M với cách nhảy nảy thấp, chết 95–100% số lượt tới hố lúc học, và khi chấm ở 6,5M có 81/100 lượt chết ở hố, 0 lượt chạm cờ. Vì vậy nhánh này tách từ checkpoint 4M của lượt cũ, nơi cú nhảy đúng đã có sẵn.
- Phép thử 20 lượt với 10 seed chấm (`experiments/eval_seeds.sh`, seed chấm 2026 và 1–9) chưa chạy: theo quy trình nó chạy sau một kết quả tốt; đang chờ Dũng duyệt. Chưa chấm đủ 31 giá trị NOOP và chưa xem khung hình các lượt hỏng của mạng này.
- Tệp ở `runs/more-levels/eight-from-old-4m/eval/100-seed7_009998336_5-2.json` và `100-seed11_009998336_5-2.json`; điểm xuất phát ở `runs/8-levels/from-scratch-10m/eval/ckpt-4m/`.

## 5. Mario hỏng ở đâu

### Lý do kết thúc lượt theo checkpoint (100 lượt seed 7)

| Bước | Chạm cờ | Chết vì địch | Rơi hố |
|---|---|---|---|
| 2,00M | 0 | 56 | 44 |
| 3,40M | 0 | 56 | 44 |
| 3,50M | 0 | 53 | 47 |
| 6,20M | 38 | 38 | 24 |
| 6,30M | 47 | 25 | 28 |
| 8,00M | 55 | 29 | 16 |
| 9,00M | 61 | 22 | 17 |
| 9,90M | 71 | 17 | 12 |
| 9,998M | 68 | 19 | 13 |

Lý do đọc từ trạng thái trình giả lập bằng `experiments/death_look.py`, cùng các lượt với `evaluate.py`. "Chết vì địch" là chết khi còn trong màn hình (địch, cây ăn thịt, đạn); "hết giờ" là đồng hồ của trò chơi về 0, thường do Mario kẹt trước một vật cản. Checkpoint 1,90M chỉ có tệp của `evaluate.py`, không có lý do.

### Chỗ kết thúc ở checkpoint cuối (bước 9.998.336, 32 lượt hỏng trên 100)

| Khoảng x | Số lượt | Lý do kết thúc | x cuối cụ thể |
|---|---|---|---|
| 1800–1899 | 3 | 3 chạm địch | 1858–1899 |
| 2700–2799 | 3 | 3 rơi hố | 2762–2777 |
| 2900–2999 | 13 | 9 chạm địch, 4 rơi hố | 2952–2973 |
| 3000–3099 | 5 | 5 rơi hố | 3015–3020 |

Bảng chỉ liệt kê các khoảng 100 điểm ảnh có từ 3 lượt trở lên; 8 lượt hỏng còn lại rải ở các khoảng khác. Bảng đủ ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed7/deaths-5-2/look.txt`.

- Ở checkpoint cuối, 2 chỗ chiếm 18 trên 32 lượt hỏng: x 2952–2973 (13 lượt: 9 chạm địch, 4 rơi hố) và x 3015–3020 (5 lượt rơi hố). Cả hai cách cờ (x = 3193) chưa tới 250 điểm ảnh.
- So với bước 6,30M: x 1301–1307 từ 11 lượt chạm địch xuống 0, x 2752–2777 từ 14 lượt xuống 3, x 3011–3022 từ 9 xuống 5. Chỗ x 2900–2999 tăng từ 3 lên 13 lượt, nhưng số lượt tới được x 2900 cũng tăng từ 59 lên 86; tỉ lệ hỏng trong số lượt tới được x 2900 gần như giữ nguyên (12/59 ở 6,30M, 18/86 ở cuối lượt).
- Khung hình của tám lượt hỏng ở đoạn x 2952–3019 (bốn lượt mỗi chỗ) nằm ở `runs/8-levels/from-scratch-10m/eval/step-009998336-100ep-seed7/look-5-2/`. Cả hai chỗ đều là dãy bậc thang cuối màn, ngay trước cột cờ, nơi có một con rùa xanh có cánh bay lên xuống phía trên bậc thang:
  - **x 2952 (`deaths-x2900.png`):** Mario nhảy từ nền lên bậc thang và chạm con rùa giữa không trung. Bốn lượt trong ảnh có khung hình giống hệt nhau.
  - **x 3015–3019 (`deaths-x3000.png`):** Mario rơi vào khe hẹp giữa bậc thang thấp và cột cao bên phải. Ở cả bốn lượt con rùa đang bay ngay cạnh đường nhảy.
- Khung hình ở x 1858–1900 đã xem ở mạng 9 màn (mục dưới): đó là hai anh em Búa (Hammer Bro) trên hai dãy gạch, ngay sau ống có cây ăn thịt.

### Mạng 9 màn, checkpoint cuối 9.999.360 (phân tích 30/11/2026)

Chi tiết và cách làm ở `docs/more-levels.md`, Mục 9. Ảnh khung hình chết ở `runs/more-levels/nine-from-scratch/eval/deaths-5-2-seed{7,11}/`; bản đồ có tỉ lệ chết ở `figures/5-2-map.png`.

| Điểm | Thứ giết Mario | Mạng 8 màn (chết / tới, 200 lượt) | Mạng 9 màn |
|---|---|---|---|
| x 1856–2015 | Búa Bro: Mario nhảy qua ống cây ăn thịt rồi đáp trúng Búa Bro, hoặc nhảy lên dãy gạch và đụng nó | 10/194 (5%) | 24/186 (13%) |
| x 2336–2495 | Mario giẫm đám bọ đen, đi chậm lại rồi rơi xuống hố rộng ngay sau, không nhảy | 1/181 (0,6%) | 14/160 (9%) |
| x 2912–3071 | Bậc thang cuối, rùa có cánh | 20/170 (12%) | 10/144 (7%) |

- **Lúc học, Búa Bro không giảm:** tỉ lệ chết ở đó 0,12–0,21 suốt 5M–10M bước tổng, trong khi hố và bậc thang giảm từ 0,84–0,88 xuống 0,02–0,08 (`experiments/more_levels_analysis/spot_hazards.py`).
- **Chấm đủ 31 giá trị NOOP** (`noop-sweep-5-2/`): lấy mẫu 208/310 = 67,1%; luôn chọn hành động mạnh nhất 24/31. Sáu giá trị NOOP hỏng hẳn: 7, 8, 10, 22, 25 (0/10) và 28 (2/10), kể cả khi chọn hành động mạnh nhất. Bỏ sáu giá trị đó thì được 206/250 = 82%.
- **Phép cứu** (`policy_profile.py`): từ 40 bước trước lúc chết, chơi tiếp bằng hành động mạnh nhất cứu được 71% lượt chết ở Búa Bro, 70% ở bậc thang, nhưng chỉ 21% ở hố sau đám bọ đen. Ở hố đó, mạng không biết cách qua từ trạng thái lúc ấy.
- Mạng 9 màn kém chắc hơn mạng 8 màn trên cả màn: entropy 0,25 so với 0,17, phần bước lấy mẫu lệch hành động mạnh nhất 10% so với 7%.

### Seed 7 và seed 11 lệch nhau ở x 2952–3020 (checkpoint cuối)

| | Seed 7 | Seed 11 |
|---|---|---|
| Chạm cờ /100 | 68 | 82 |
| Lượt tới được x 2900 | 86 | 84 |
| Lượt hỏng ở x 2952–3020 | 18 (9 chạm địch, 9 rơi hố) | 2 (1 chạm địch, 1 rơi hố) |
| Lượt hỏng ở chỗ khác | 14 | 16 |

- Chênh lệch 14 điểm giữa hai seed nằm gần hết ở một chỗ. Ngoài đoạn x 2952–3020 hai seed giống nhau (14 và 16 lượt hỏng). Trong đoạn đó là 18/86 so với 2/84; kiểm định Fisher cho p = 0,0002, tức khó là ngẫu nhiên nếu các lượt độc lập.
- Chín lượt của seed 7 chết vì địch ở x 2952–2953 đúng bước thứ 247 (không tính bước NOOP), tức cùng một đường chạy. Seed 11 có một lượt như vậy.
- Kết quả phụ thuộc vào số bước NOOP đầu lượt. Gộp hai seed: cả 7 lượt bắt đầu sau 10 bước NOOP và cả 6 lượt sau 29 bước NOOP đều hỏng; 13 lượt sau 15 bước NOOP đều chạm cờ. Các lượt vì thế không độc lập, và điểm 100 lượt còn tùy seed bốc trúng những số NOOP nào.
- Số liệu lấy từ `deaths.json` của hai thư mục `step-009998336-100ep-seed7/deaths-5-2/` và `step-009998336-100ep-seed11/deaths-5-2/`.

### Chấm đủ 31 giá trị NOOP (checkpoint cuối)

`python experiments/noop_sweep.py --ckpt <checkpoint cuối> --level 5-2 --per-noop 10 --seed 7`: mỗi giá trị NOOP từ 0 tới 30 chơi 10 lượt lấy mẫu hành động như `evaluate.py`, thêm 1 lượt luôn chọn hành động xác suất cao nhất. Kết quả ở `runs/8-levels/from-scratch-10m/eval/step-009998336-noop-sweep/5-2/sweep.txt`.

| | Kết quả |
|---|---|
| Lấy mẫu, 310 lượt | 228 chạm cờ = 73,5% (khoảng tin cậy 95% là 68,4–78,1%) |
| Chọn xác suất cao nhất, 31 lượt | 27 chạm cờ = 87% |
| Giá trị NOOP đạt 10/10 | 6 giá trị: 4, 5, 6, 9, 13, 15 |
| Giá trị NOOP đạt từ 8/10 trở lên | 16 trên 31 |
| Giá trị NOOP tệ nhất | 29 (0/10), 1 (2/10), 10 (5/10) |

- **Tỉ lệ chạm cờ khi chấm đều NOOP là 73,5%.** `evaluate.py` bốc NOOP đều trong 0..30, nên đây là giá trị mà điểm 100 lượt của mọi seed dao động quanh. Seed 7 (68) và seed 11 (82) nằm hai bên nó. Gộp cả ba lần chấm: 378/510 = 74%.
- **Số bước NOOP quyết định phần lớn kết quả.** Với 29 bước NOOP, cả 10 lượt lấy mẫu và lượt chọn xác suất cao nhất đều chết vì địch ở x 1858–1900. Với 1 bước NOOP, 8 trên 10 lượt hỏng, 5 lượt trong đó ở x 2952–2953.
- **Lấy mẫu làm hỏng thêm.** Khi luôn chọn xác suất cao nhất, 27 trên 31 giá trị NOOP chạm cờ; 4 giá trị hỏng là 1, 7, 10 và 29. Khi lấy mẫu, cũng 27 giá trị đó chỉ đạt 215/270 = 80%.
- **Chỗ hỏng nhiều nhất vẫn là x 2951–3020:** 36 trên 82 lượt hỏng (20 chạm địch ở x 2951–2953, 16 rơi hố ở x 2966–3020). Tiếp theo là x 1838–1922 (21 lượt, 10 lượt trong đó là của NOOP 29).
- Khoảng tin cậy coi 310 lượt là độc lập. Trong cùng một giá trị NOOP các lượt không độc lập, nên khoảng thật rộng hơn một chút.

## 6. Mạng không học 5-2 thì chơi 5-2 thế nào

| Mạng | Chạm cờ ở 5-2 (20 lượt, seed 2026) | x trung bình | x xa nhất |
|---|---|---|---|
| Chỉ học 1-1 (`runs/1-1/run-1`, bước 1.200.128) | 0/20 | 546 | 973 |
| Chỉ học 4-1 (`runs/4-1/from-scratch`, bước 1.200.128) | chưa chấm | – | – |
| Chỉ học 2-3 (`runs/2-3/from-scratch-3m`, bước 2.801.664) | 0/20 | 420 | 995 |
| Một mạng 2 màn 1-1 và 4-1, bước 2.904.064 | 0/20 | 483 | 971 |

Không mạng nào chạm cờ ở 5-2 khi chưa học màn này; x xa nhất là 995.

## 7. Điều chưa biết

- Vì sao mạng không học được cách tránh con rùa có cánh ở bậc thang cuối (x 2952–3020): tỉ lệ hỏng ở đó không giảm từ 6,30M tới cuối lượt (tính theo seed 7). Một giả thuyết chưa kiểm tra: vị trí con rùa lúc Mario tới phụ thuộc vào thời điểm, mạng học một đường nhảy cố định và chỉ đúng với một số thời điểm. Mạng 8 màn nhánh từ 4M, đi tiếp từ chính checkpoint 4M của mạng này, lại học được chỗ này: tỉ lệ chết lúc học 0,44 → 0,02, khi chấm 4/171 (Mục 3 và 4). Chưa biết hai đường khác nhau vì sao (tập màn, cách chia bước, 16 × 256 trên GPU, hay may rủi).
- Vì sao seed 7 chạm con rùa ở 9 lượt còn seed 11 chỉ 1 lượt. Số bước NOOP không giải thích hết: cùng 14 bước NOOP, seed 7 hỏng 2 trên 5 lượt ở chỗ này, seed 11 không hỏng lượt nào trên 4.
- Vì sao 29 bước NOOP luôn dẫn tới cái chết ở x 1900 (cả 11 lượt). Đã xem khung hình ở mạng 9 màn: đó là chỗ Búa Bro. Lệch NOOP làm đổi pha của Búa Bro so với lúc Mario tới; ở mạng 9 màn có sáu giá trị NOOP hỏng hẳn như vậy (Mục 5).
- Đường cong lúc huấn luyện vẫn đi lên khi tốc độ học về 0; chưa thử chạy thêm. Mạng 8 màn nhánh từ 4M cũng vậy (chạm cờ mọi lượt học 0,75 ở 8,0–9,0M, 0,83 ở 9,0–10M).
- Một mạng chỉ học 5-2 cần bao nhiêu bước để vượt ngưỡng: chưa có lượt một màn nào cho 5-2, nên chưa so được học chung với học riêng như ở 1-1 và 4-1.
- Mọi kết quả mới có một seed huấn luyện.
- Vì sao ở lượt 9 màn, q của 5-2 lên chậm hơn lượt 8 màn (k = 1,37) mà chạm cờ lúc học ở cùng bước riêng lại không kém (0,39 so với 0,31). Hai lượt khác nhau nhiều thứ cùng lúc (tập màn, 18 × 256 so với 8 × 512, luật chia bước từ bước 0, đổi màn sau mỗi lượt chơi), nên chưa tách được nguyên nhân. Chạy tiếp tới 9.999.360 thì 5-2 vẫn chưa tới 0,8: 0,67 lúc học, 134/200 khi chấm, dù chặng 4d dồn 44% số bước cho nó.
- Vì sao tỉ lệ chết lúc học ở vùng x 1792–2047 không giảm (0,14–0,19) suốt 6,5–10M bước tổng, kể cả khi 5-2 nhận 44% số bước (Mục 4). Đã biết đó là Búa Bro, và chết ở đó phụ thuộc thời điểm bắt đầu (Mục 5). Chưa biết vì sao mạng không học được cách đi khác cho các thời điểm đó. Ở mạng 8 màn nhánh từ 4M, tỉ lệ chết lúc học ở Búa Bro giảm từ 0,15–0,16 (4,5–6,5M) xuống 0,06 (8,0–10M), nhưng khi chấm đây vẫn là chỗ chết lớn nhất (15/190), dồn vào 7 giá trị NOOP (Mục 4).
- Kết quả 83,5% của mạng 8 màn nhánh từ 4M có vững không. Nó chỉ hơn ngưỡng khoảng 1,3 lần sai số chuẩn. Chưa chấm đủ 31 giá trị NOOP; phép thử 20 lượt với 10 seed chấm đang chờ Dũng duyệt.
- Vì sao lượt 8 màn cũ qua được hố sau đám bọ đen ngay khi mới gặp (23/34 lượt ở 3M), còn lượt 8 màn học từ đầu thì không bao giờ qua: may rủi, hay kỹ năng học từ 2-1 (`docs/more-levels.md`, Mục 10.10). Mạng 8 màn nhánh từ 4M chỉ giữ lại được cú nhảy đã có sẵn ở checkpoint 4M, nên không trả lời câu hỏi này.

Các hướng mở rộng chung cho mọi màn ở `docs/extension-directions.md`.

## 8. Nhật ký cập nhật

| Ngày | Thay đổi |
|---|---|
| 24/11/2026 | Tạo báo cáo từ lượt 8 màn (đã kết thúc). |
| 24/11/2026 | Thêm lần chấm kiểm tra 100 lượt seed 11 ở checkpoint cuối của lượt 8 màn (82/100, gộp hai seed 150/200) và đường dẫn video quay bằng lệnh chấm. |
| 24/11/2026 | Thêm phép chấm đủ 31 giá trị NOOP ở checkpoint cuối (`experiments/noop_sweep.py`): 228/310 = 73,5% khi lấy mẫu, 27/31 khi chọn xác suất cao nhất. Kết luận ở Mục 1 đổi thành: chưa vượt ngưỡng, tỉ lệ thật khoảng 74%. |
| 24/11/2026 | Thêm ảnh các lượt hỏng ở x 2952–3019 của checkpoint cuối (`look-5-2/`) và mô tả hai kiểu hỏng ở bậc thang cuối màn. |
| 29/11/2026 | Thêm phép thử 1 (`runs/more-levels/probe1-gamma97`: một mạng 14 màn, γ 0,97, nối tiếp lượt 8 màn; 5-2 tụt từ 150/200 xuống 110/200): đầu báo cáo, Mục 2, Mục 4. |
| 30/11/2026 | Sửa câu về lượt tiếp ở Mục 4 theo trần 10M bước của nhóm. |
| 30/11/2026 | Thêm lượt 9 màn (`runs/more-levels/nine-from-scratch`: một mạng học chung 9 màn từ đầu, dừng ở bước 6.501.888; chỉ chấm checkpoint dừng 6.501.888): 5-2 được 100/200 = 50% (seed 7: 50, seed 11: 50), chạm cờ lúc học 0,39, k = 1,37 theo q. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Lượt 9 màn chạy tiếp tới 9.999.360 theo phương án A (Dũng duyệt; chặng 4a–4d chỉ đổi cách chia bước); chỉ chấm checkpoint cuối 9.999.360: 5-2 được 134/200 = 67% (seed 7: 62, seed 11: 72), chạm cờ lúc học 0,67; cả mạng 6/9 màn ≥ 0,8, phép thử 20 lượt không chạy. Thêm chỗ hỏng khi chấm và tỉ lệ chết lúc học của vùng x 1792–2047. Sửa câu "chờ Dũng duyệt" về lượt tách nhánh. Mục 1 không đổi. Đầu báo cáo, Mục 2, 3, 4 và 7. |
| 30/11/2026 | Phân tích kĩ mạng 9 màn ở checkpoint cuối (`docs/more-levels.md`, Mục 9): khung hình chết, bản đồ `figures/5-2-map.png`, tỉ lệ chết lúc học ở từng điểm, phép cứu, chấm đủ 31 giá trị NOOP (67,1%; chọn hành động mạnh nhất 24/31; sáu giá trị NOOP hỏng hẳn). Mục 5 và 7. |
| 1/12/2026 | Thêm mạng 8 màn nhánh từ 4M (`runs/more-levels/eight-from-old-4m`: nối tiếp checkpoint 4.001.792 của lượt 8 màn cũ, thay 2-1 bằng 1-4, học tới 9.998.336; chỉ chấm checkpoint cuối): 5-2 được 167/200 = 83,5% (seed 7: 85, seed 11: 82), **lần đầu một mạng qua ngưỡng ở 5-2**, sát ngưỡng nhất trong 8 màn (khoảng 1,3 lần sai số chuẩn); chạm cờ lúc học 0,86, 1.813.387 bước riêng; cả mạng 8/8 màn ≥ 0,8. Thêm tỉ lệ chết lúc học ở Búa Bro, hố sau đám bọ đen và bậc thang cuối theo chặng (hố 0,10 → 0,02), bảng chỗ hỏng khi chấm cho ba mạng, và so sánh với lượt 8 màn học từ đầu (chưa bao giờ qua hố). Phép thử 20 lượt với 10 seed chấm chờ Dũng duyệt. Mục 1: thêm dòng của mạng này; kết luận "chưa vượt ngưỡng" giờ chỉ nói về mạng 8 màn cũ. Đầu báo cáo, Mục 1, 2, 3, 4 và 7. |
