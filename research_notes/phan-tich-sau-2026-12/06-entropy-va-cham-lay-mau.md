# Entropy, khám phá và việc chấm bằng lấy mẫu

16/12/2026. Đã đọc: `de-bai.md` (Mục 3.4, 3.5, 4, 5), `mario_ppo/ppo.py`, `mario_ppo/model.py`, `mario_ppo/evaluate.py`, phần entropy của `mario_ppo/train_joint.py`, `docs/config-math.md` Mục 5, `docs/optimize-1-1.md` Mục 17, 20, 25, 29–33, `docs/reports/report-2-3.md`, `docs/reports/report-1-3.md`, `research_notes/Mario PPO paper review/architecture_and_eval.md` Q4, `reports/Mario PPO paper review.md`, ba script `experiments/temperature_sweep.py`, `decision_view.py`, `sampling_errors.py`. Đã đọc thêm mọi `progress.csv`, `eval/*.json`, `sampling-errors/` và `eval/temperature/` của 2-3, các `progress.csv`/`allocation.csv`/`eval/` của lượt 8 màn, và video chấm. **Không huấn luyện, không chấm, không chạy trình giả lập.** Các con số mới ở đây chỉ đến từ log, JSON, video mp4 có sẵn và checkpoint nạp trên CPU. Script nằm ở thư mục nháp `C:\Users\dungbt06\AppData\Local\Temp\claude\s\975750620292\scratchpad\agent-F\` (`collect_23.py`, `phase2.py`, `bins_analysis.py`, `fitK.py`, `video_entropy.py`, `paired.py`, `multi_entropy.py`).

## Tóm tắt

1. **Entropy trung bình là tín hiệu điều khiển sai.** Trên lượt chạm cờ của mạng nộp 2-3 (dựng lại từ video), tổng xác suất lệch khỏi hành động cao nhất là 21,7 trên 299 bước. Trong khi đó −ln P(chạm cờ) chỉ là 0,046. Vậy chỉ khoảng 0,2% phần xác suất lệch là chết người. Ở mạng 8 màn, tỉ lệ này là 0,07–0,8% tùy màn. Entropy trung bình chủ yếu đo phần vô hại.
2. **Cùng mức entropy, phần hỏng do lấy mẫu khác hẳn nhau.** Lượt B (H 0,176) hỏng 8,5% khi lấy mẫu và 0,5% ở T 0,5: 8 điểm phần trăm là do lấy mẫu. Lượt H1 (H 0,162) chỉ có 2 điểm như vậy, lượt S-B (H 0,158) gần 0. Hai mạng sau hỏng ngay ở hành động xác suất cao nhất, nên làm sắc không cứu được.
3. **Theo vị trí x, entropy ở vùng chết không cao hơn chỗ khác.**
   - Trên 6 mạng 2-3 có `sampling-errors/`, entropy ở các ô x có lượt chết là 0,16–0,30, ở các ô khác là 0,16–0,38. Tương quan hạng giữa entropy của ô và số lượt chết nằm trong −0,19 tới +0,18.
   - Có 43–57% số lần bốc lệch chỉ đổi trong cùng một họ hành động (nhảy với nhảy, chạy với chạy).
   - Ngoại lệ: ở ba mạng sắc nhất, 32 bước ngay trước khi chết có entropy cao hơn trung bình của mạng (0,21–0,24 so với 0,16–0,18). Mẫu nhỏ (6–7 lượt hỏng mỗi mạng) và có thiên lệch chọn mẫu, nhưng vẫn ủng hộ việc đo entropy riêng ở trạng thái then chốt.
4. **Liều của β ở pha cuối không thấy tác dụng. Dấu của β chỉ có dấu hiệu, chưa chắc.**
   - 9 lượt một chặng (Nature, `right_only`) có β trung bình ở pha cuối từ −0,0022 tới −0,0036. Y của chúng là 172–195, trung bình 183, và không đổi theo liều (r = −0,09).
   - Lượt duy nhất cùng nhóm giữ β dương (P0) được 169.
   - Nhưng ở `simple`, lượt một chặng β dương (186 / 170) bằng đúng lượt hai chặng β âm (183 / 190 / 162).
   - Cặp D8 → B, cùng nền và chỉ khác β (+0,0021 → −0,004), thêm 8/200.
5. **Target-H với Nature (178) so với taper (188) nằm trong độ nhiễu.**
   - Gộp 6 nhóm lặp, độ lệch chuẩn giữa các seed là khoảng 9 lượt trên 200. Phép thử cho t ≈ 1,1, p ≈ 0,3.
   - Target-H Nature còn nhận liều β âm lớn hơn taper (trung bình −0,0030 so với −0,0024). Lý do: entropy ở 1,84M (0,23–0,30) cao xa H* 0,153, nên β nhảy thẳng xuống −0,005 mà không có đoạn dốc.
6. **Lượt 8 màn IMPALA mới đã xong, theo bản chép `runs/8-levels/impala-opt-10m-seed1`, và kém mạng 8 màn cũ: Y 1472 so với 1498.**
   - 5-2 được 146/200 và 15/20 ở lệnh của đề, dưới ngưỡng. 1-4 được 152/200.
   - Ở pha Target-H (từ 7,5M), β trung bình là −0,00005, nên bộ điều khiển gần như đặt β = 0.
   - Không quy được phần kém này cho entropy: sáu thứ đã đổi cùng lúc.
7. **Quy tắc "H* là một phần của ln|A|" chỉ đúng một cách tình cờ.**
   - Ở 2-3 với Nature, phần của ln|A| gần như giữ nguyên giữa `simple` và `right_only` (0,151 / 0,141 ở 1,84M). Số nat thì không (0,294 / 0,227).
   - Nhưng với chính sách gần tất định, entropy phụ thuộc số hành động thay thế hợp lý ở từng trạng thái, không phụ thuộc |A|.
   - Ở cấu hình khớp, IMPALA có entropy cao hơn Nature khoảng 1,2 lần, không phải "khoảng 1,6 lần" như chú thích cấu hình. Con số 1,6 lần đo ở cặp mà IMPALA dùng nửa `lr_max` (và khác cả γ lẫn tập hành động so với cặp khớp), nên nhiều khả năng một phần lớn đến từ tốc độ học.
8. **β âm thực chất là tự học theo hành động xác suất cao nhất của chính mạng.**
   - Các lượt tốt nhất đều có đúng *một pha muộn*, bắt đầu từ một nền chưa làm sắc (B, P1, taper, hai chặng `right_only`). Đây mới là dấu hiệu (Mục 2).
   - Nó hại khi bắt đầu sớm (D7), khi làm sắc lại một mạng đã sắc (S-B), hoặc khi kéo dài trên một nền mạnh (3,07M).
   - Agarwal và cộng sự (2025) nêu đúng điều kiện "tự tin thì đúng" cho phép tối thiểu hóa entropy.
   - Một "cổng kỹ năng" đo trước khi làm sắc thì chưa được kiểm: hai trường hợp có số đo trước khi làm sắc đều bị một cổng chọn-cao-nhất ≥ 30/31 xếp sai (Mục 6). Đó là giả thuyết, chưa phải quy tắc.
9. **Về quy định:**
   - Lịch β dương hoặc âm trong lúc huấn luyện là siêu tham số, được phép rõ ràng.
   - Chưng cất về một chính sách sắc hơn của chính nhóm là trường hợp mơ hồ, cần hỏi giảng viên.
   - Nhiệt độ T cố định thêm vào `forward` sau khi học, và argmax trong `act`, đều không được phép.
10. **Khám phá ở chỗ hiếm không phụ thuộc vào entropy trung bình.** Ở lượt 8 màn chạy từ đầu, 5-2 kẹt ở 0 dù entropy 0,31–0,45. Lượt IMPALA có `failure_restart` vượt được đoạn đó với entropy thấp hơn (0,31 ở 4M). Đòn bẩy ở đây là độ phủ trạng thái, không phải β.

## Hiện trạng trong dự án

**Mất mát và cách lấy mẫu.**
- `ppo_loss` cực tiểu policy + vf_coef·value − ent_coef·mean(H) trên mỗi mini-batch (`mario_ppo/ppo.py`).
- `act()` có chú thích "CÓ SẴN" và lấy mẫu từ Categorical (`mario_ppo/model.py`). `evaluate.py` gọi đúng `act()` này.
- Entropy ghi trong `progress.csv` là trung bình trên mọi mẫu của đoạn thu, kể cả lượt bắt đầu lại. Ở 2-3 (P1 seed 1), lượt bắt đầu lại chiếm 17% số bước (9% ở 10% cuối). Ở lượt 8 màn IMPALA, chúng chiếm 10% (6,7% ở cuối).

**Ba cách đặt β** (`mario_ppo/train_joint.py`):
- `ent_coef_final`: β giảm tuyến tính.
- `ent_schedule`: β nội suy giữa các mốc.
- `ent_control` (Target-H): β = clip(kp·(H* − H_trước), β_min, β_max), với H_trước là entropy trung bình của lần cập nhật trước (`ent_controlled_beta`). Đây là bộ điều khiển tỉ lệ thuần: không có phần tích phân, không có đoạn dốc khi bật.

**Các cấu hình đang dùng.**

| Cấu hình | Lịch β | Ghi chú |
|---|---|---|
| 1-1, 4-1 nộp | 0,01 → 0,001 | `optimize-1-1.md` Mục 10.2: yếu tố mạnh nhất của đợt chỉnh 1-1 |
| 2-3 nộp, chặng 2 (`group-2-3-ro-fast-sharp-cont.yaml`) | −0,004 cố định, 614.400 bước | cùng lúc đổi γ 0,95, thưởng × 0,5 |
| P1 một chặng (`group-2-3-ro-one-stage.yaml`) | 0,01 → 0,001 tới 1.843.200, → −0,004 tới 1.945.600, giữ | `optimize-1-1.md` Mục 33 |
| Taper (`group-2-3-ro-g92-taper.yaml`) | → −0,005 ở 1.945.600, rồi về 0 ở cuối | γ 0,92 |
| Target-H Nature (`group-2-3-ro-g92-targeth.yaml`) | từ 1.843.200: H* 0,153 = 0,095·ln 5, kp 0,08, [−0,005; 0,002] | |
| Target-H IMPALA | H* 0,185 = 0,115·ln 5, [−0,006; 0,002], `lr_max` 4e-4 | chú thích: "entropy cao hơn ~1,6x" |
| 8 màn IMPALA (`group-8-levels-impala-opt.yaml`) | 0,01 → 0,001 tới 7,5M, rồi Target-H H* 0,185 (= 0,095·ln 7), kp 0,06 | 7 hành động |
| 8 màn cũ (`group-8-levels-old4m*.yaml`) | 0,01 → 0,002 tuyến tính | |

**Lập luận đã có trong kho.**
- `docs/config-math.md` Mục 5:
  - ở cân bằng, π ∝ exp(Â/c), nên hạ c về 0 "gần như không đổi gì";
  - khoảng cách giữa tham lam và lấy mẫu ở 5-2 ứng với K ≈ 3,3 quyết định then chốt;
  - cách sửa là thêm tín hiệu học ở chỗ khó, không phải hạ entropy chung.
- `docs/optimize-1-1.md`:
  - Mục 29.1: đo theo nhiệt độ cho thấy kỹ năng đã có trong mạng;
  - Mục 29.3 và 29.7: độ nhạy k của ln H theo β đo được khoảng 100, rồi khoảng 55;
  - Mục 31.1: lượt B dừng vì thiếu tốc độ học, không phải thiếu β;
  - Mục 31.5: S-B mất kỹ năng;
  - Mục 33: P1.
- `reports/Mario PPO paper review.md`:
  - xếp "hạ `ent_coef_final` về 0 hoặc âm" vào nhóm "trái với số đo";
  - xếp "nhiệt độ trong `forward`" vào nhóm "không hợp lệ".

## 1. Mô hình xác suất chạm cờ khi chấm bằng lấy mẫu

**Kết luận.**
- Xác suất chạm cờ bị quyết định bởi phần xác suất đặt lên hành động *chết người* trên quỹ đạo, không bởi entropy trung bình.
- Hai đại lượng này chỉ liên quan khi phần chết người tỉ lệ với phần lệch chung. Nhiệt độ T đúng là kéo mọi trạng thái theo cùng một kiểu, còn huấn luyện với β thì không đảm bảo điều đó.
- Số đo của nhóm cho thấy hai chế độ hỏng khác nhau, và entropy trung bình không phân biệt được chúng.

**Mô hình** (suy luận, ký hiệu của báo cáo này).
- Gọi F(s) là tập hành động ở trạng thái s mà sau đó không cứu được lượt chơi, và h(s) = Σ_{a∈F(s)} π(a|s).
- Khi đó P(cờ) = E_τ[Π_t (1 − h(s_t))]. Khi h nhỏ, −ln P(cờ) ≈ E[Σ_t h(s_t)] = N_f, số lần kỳ vọng bốc trúng hành động chết người.
- Gọi ε(s) = 1 − p_max(s). Nếu hành động cao nhất an toàn thì h(s) ≤ ε(s). Entropy thỏa h_b(ε) ≤ H(s) ≤ h_b(ε) + ε·ln(|A| − 1), với h_b là entropy nhị phân.
- Vậy entropy trung bình chặn trên được Σε, nhưng không nói gì về tỉ số h/ε. Tỉ số này đi từ 0 (mọi phương án thay thế đều vô hại) tới 1.
- Có hai chế độ:
  - **(a) Nguy hiểm lan tỏa:** cú nhảy hỏng do nhiều bước tiếp cận, mỗi bước có h nhỏ (nhảy sớm hay muộn vài khung). Hạ T có tác dụng mạnh, vì mỗi tỉ số h/p_tốt co theo lũy thừa 1/T.
  - **(b) Nguy hiểm kỹ năng:** hành động cao nhất sai ở vài trạng thái. Làm sắc khi đó khóa chặt cái sai.

**Bằng chứng trong kho.**

*Phân tách phần hỏng theo nhiệt độ.* Nguồn: `runs/2-3/**/eval/temperature/*.json`, `temperature.txt`, `sampling-errors/summary.txt`. Mỗi ô 200 lượt (seed 7 + 11), trừ hai hàng cuối (100 lượt, seed 7). Phép đo theo nhiệt độ chỉ là chẩn đoán.

| Mạng | H ở T 1 | Hỏng ở T 1 | Hỏng ở T 0,75 | Hỏng ở T 0,5 | Chọn cao nhất | Phần hỏng do lấy mẫu, T 1 − T 0,5 |
|---|---|---|---|---|---|---|
| D8 (`cont-gamma95-2.46m-seed1`) | 0,245 | 12,5% | 4,5% | 3,0% | 30/31 | **9,5 điểm** |
| B (`cont-gamma95sharp-2.46m-seed1`) | 0,176 | 8,5% | 2,5% | 0,5% | 31/31 | **8,0 điểm** |
| H1 (`cont-gamma95sharp-r12-2.46m-seed1`) | 0,162 | 7,0% | 6,0% | 5,0% | 29/31 | **2,0 điểm** |
| S-B (`cont-sharp4-lr-fromB-2.76m-seed1`) | 0,158 | 9,0% | 10,0% | – | 28/31 | **≈ 0** (T 1 − T 0,75 = −1) |
| `from-scratch`, 1,2M | 0,54 | 45% | 41% | 37% | 76/100 | 8 điểm, sàn kỹ năng 24% |
| `from-scratch-3m` | 0,36 | 14% | 14% | 12% | – | 2 điểm (T 0,25: 6%) |

- H1 và S-B có entropy thấp hơn B nhưng hầu như không còn phần hỏng do lấy mẫu. Làm sắc thêm hai mạng này vô ích, đúng như `optimize-1-1.md` Mục 30.7 và 31.5 đã thấy.
- D8 → B (β −0,004 ở pha 2): entropy giảm 28% nhưng phần hỏng do lấy mẫu chỉ giảm 1,5 điểm. Y tăng 8/200. Phần hỏng ở T 0,5 cũng giảm (6 → 1 lượt trên 200), nhưng hiệu đó nằm trong độ nhiễu, nên chưa nói được bao nhiêu phần đến từ kỹ năng.
- Khớp mô hình K quyết định giống nhau (`fitK.py`, mô hình hai hành động, sàn kỹ năng lấy từ chọn cao nhất):
  - Với D8 và B, K chạm biên lưới 40 và ε ≈ 0,002–0,003. Như vậy **K không xác định được** từ ba hoặc năm điểm nhiệt độ. Dữ liệu chỉ hợp với "nhiều bước, mỗi bước rất ít", tức chế độ (a), chứ không chứng minh nó.
  - Một chứng cứ cùng hướng: chọn cao nhất từ 16–64 bước trước khi chết cứu được 5/7 (B) và 6/12 (D8) lượt hỏng, trong khi từ 4–8 bước trước thì cứu được 0/7 và 2/12 (`sampling-errors/summary.txt`).
  - Con số K ≈ 3,3 ở `config-math.md` Mục 5 là một giả định (p 0,95 cho mỗi quyết định), không phải số đo.

*Entropy theo vị trí x* (`bins_analysis.py` trên `bins.json` + `errors.json`, 100 lượt seed 7 mỗi mạng; "vùng chết" là ô 64 px có lượt chết và ô ngay trước nó):

| Mạng | H trung bình | H ở vùng chết | H ở chỗ khác | Tương quan hạng (H ô, số chết) | H trong 32 bước trước khi chết | Bốc lệch trong cùng họ |
|---|---|---|---|---|---|---|
| `from-scratch-3m` | 0,359 | 0,303 | 0,375 | −0,17 | 0,355 | 43% |
| C 1,84M | 0,305 | 0,280 | 0,314 | −0,19 | 0,288 | 56% |
| D8 | 0,245 | 0,230 | 0,249 | −0,11 | 0,240 | 57% |
| B | 0,180 | 0,161 | 0,184 | 0,00 | 0,213 | 54% |
| H1 | 0,160 | 0,175 | 0,157 | +0,18 | 0,218 | 54% |
| S-B | 0,159 | 0,162 | 0,158 | +0,02 | 0,240 | 44% |

- Ô có entropy cao nhất là x 256, 320, 3264, 3584, không phải hố lên bục cao (x 2304–2592) hay đoạn cá.
- Các lần bốc lệch trong 32 bước cuối trước khi chết có xác suất trung vị 0,16–0,29 (`errors.json`, `last32`). Con số này gồm mọi lần bốc lệch trong cửa sổ đó, không chỉ lần gây chết, nên không cho biết hành động gây chết có xác suất bao nhiêu.
- Theo ô x thì vùng chết không nổi bật. Nhưng ở ba mạng sắc nhất (B, H1, S-B), entropy trong 32 bước trước khi chết (0,213 / 0,218 / 0,240) cao hơn trung bình của mạng (0,180 / 0,160 / 0,159). Ở ba mạng kém sắc hơn thì gần bằng (0,355 / 0,288 / 0,240 so với 0,359 / 0,305 / 0,245).
- Mẫu nhỏ (6–7 lượt hỏng mỗi mạng sắc), và chỉ xét lượt hỏng, nên có thiên lệch chọn mẫu: một lượt dễ hỏng hơn khi nó đi qua trạng thái có entropy cao. Dù vậy, đây là dấu hiệu rằng ở mạng đã sắc, entropy *đo đúng chỗ* (ngay trước chỗ chết) mang thông tin mà entropy trung bình không có. Điều này ủng hộ đề xuất #1.

*Phần chết người trong phần lệch, dựng lại từ video chấm* (`video_entropy.py`).
- Cách dựng: lấy khung RGB của video mp4 do `evaluate.py` ghi, dựng lại đúng đầu vào của mạng (max hai khung cuối, ảnh xám, INTER_AREA 84, xếp 4), rồi nạp checkpoint trên CPU.
- Kiểm tra: số khung khớp số bước (1303 = 1 + 4·325 + 2; lượt 0 có 26 NOOP và 300 bước, bước cuối dừng sớm khi chạm cờ). Thêm nhiễu Gauss σ 2–4 mức xám thì entropy trung bình chỉ đổi dưới 0,002.
- Mỗi màn chỉ có một quỹ đạo, và đó là quỹ đạo chạm cờ.

| Mạng, màn | Bước | H trung bình | H trung vị | Tỉ lệ bước p_max < 0,8 | Σ(1 − p_max) | −ln(Y/200) | Phần chết người |
|---|---|---|---|---|---|---|---|
| 2-3 nộp | 299 | 0,168 | 0,010 | 15% | 21,7 | 0,046 | 0,21% |
| 8 màn, 1-1 | 263 | 0,203 | 0,037 | 18% | 21,6 | 0,015 | 0,07% |
| 8 màn, 1-4 | 194 | 0,214 | 0,047 | 17% | 17,2 | 0,036 | 0,21% |
| 8 màn, 3-1 | 295 | 0,160 | 0,026 | 11% | 18,5 | 0,139 | 0,75% |
| 8 màn, 3-2 | 304 | 0,228 | 0,049 | 18% | 28,1 | 0,046 | 0,16% |
| 8 màn, 4-1 | 299 | 0,202 | 0,049 | 14% | 23,2 | 0,020 | 0,09% |
| 8 màn, 5-1 | 265 | 0,205 | 0,061 | 15% | 21,1 | 0,094 | 0,45% |
| 8 màn, 5-2 | 272 | 0,212 | 0,063 | 17% | 22,9 | 0,180 | 0,79% |
| 8 màn, 6-1 | 247 | 0,134 | 0,008 | 11% | 12,7 | 0,010 | 0,08% |

- Mạng 8 màn là `docs/8-levels/8-levels.pt`; Y lấy từ `runs/more-levels/eight-from-old-4m/eval/`.
- Entropy phân bố rất lệch: trung vị chỉ 0,008–0,063, so với trung bình 0,13–0,23. Ở 2-3 (mạng mẹ và mạng con ở bảng dưới), 10% trạng thái entropy cao nhất giữ 39–45% tổng entropy.
- **Entropy theo màn không dự đoán điểm theo màn:** Pearson −0,08, Spearman −0,38 (p 0,35, 8 màn). 3-1 là màn yếu nhất (174/200) nhưng có entropy thấp thứ hai (0,160).
- Cột cuối còn gồm cả lượt hỏng do kỹ năng, nên nó là mức trần của phần chết người do lấy mẫu.

*Cùng trạng thái, mạng mẹ so với mạng con* (`paired.py`).
- Mạng mẹ: checkpoint 1.843.200 của `ro-batch2048-restart-1.84m-seed1`. Mạng con: mạng nộp 2-3 nối từ chính checkpoint đó, với β −0,004, γ 0,95, thưởng × 0,5.
- Phép so: chạy cả hai mạng trên đúng 299 trạng thái của video, thêm "mạng mẹ chia logit cho T", với T chọn để entropy trung bình bằng mạng con (T = 0,773).

| Trên cùng 299 trạng thái | Mạng mẹ | Mạng con | Mạng mẹ / T 0,773 |
|---|---|---|---|
| H trung bình | 0,217 | 0,168 | 0,168 |
| H trung vị | 0,053 | 0,010 | 0,015 |
| H phân vị 90 | 0,675 | 0,646 | 0,631 |
| Tỉ lệ bước p_max < 0,8 | 18,1% | 15,4% | 14,7% |
| Σ(1 − p_max) | 26,7 | 21,7 | 20,9 |

- Xét phân bố gộp, làm sắc bằng huấn luyện gần giống chia logit cho T.
- Nhưng hành động cao nhất đổi ở 31% số trạng thái (chỉ 69% trùng). Các trạng thái mạng mẹ phân vân nhất (H 0,84) trở nên chắc (0,17), còn các trạng thái mạng mẹ chắc nhất thì phân vân hơn một chút (0,009 → 0,083). Một phần của hiện tượng này là hồi quy về trung bình, vì các nhóm được chọn theo entropy của mạng mẹ.
- Điều này điều chỉnh lại nhận xét "làm sắc bằng học không bớt đuôi phân phối đều như chia logit" (`optimize-1-1.md` Mục 29.7, 30.7). Khác biệt không nằm ở *hình dạng* phân phối mà ở *trạng thái nào* còn phân vân. Chỉ có một quỹ đạo, và pha 2 đổi cả γ, nên đây là quan sát, chưa phải kết luận.

**Suy luận.**
- Một H* trên entropy trung bình điều khiển chủ yếu phần vô hại (khoảng 99%).
- Đại lượng cần điều khiển là **phần hỏng do lấy mẫu**: Y(T 0,75) − Y(T 1), hoặc tỉ lệ chạm cờ khi chọn cao nhất trừ tỉ lệ khi lấy mẫu. Đại lượng này chỉ đo được bằng các lượt chơi chẩn đoán.
- Trong lúc học có một đại diện rẻ: entropy hoặc p_max trên các mẫu của lượt bắt đầu lại. Các lượt này bắt đầu ngay trước chỗ chết gần đây (`FailureRestart`), nên theo cách xây dựng chúng là trạng thái then chốt.
- Gradient của β·H theo logit ở một trạng thái có độ lớn khoảng ε·ln(1/ε), và mọi mẫu có trọng số như nhau. Trạng thái then chốt chỉ chiếm vài phần trăm số mẫu, nên phần lớn lực của β tác động lên trạng thái vô hại.

**Chỗ còn trống.**
- Dữ liệu theo từng trạng thái từ trình giả lập chỉ có cho 6 mạng Nature `simple` của 2-3.
- Không có cho `right_only`, IMPALA hay mạng 8 màn nào, ngoài phép dựng từ video ở trên (một quỹ đạo chạm cờ mỗi màn, nên không thấy trạng thái dẫn tới chết).

## 2. Số liệu: lịch entropy so với điểm chấm

**Kết luận.**
- Trong khoảng β từ −0,002 tới −0,004 (hoặc entropy cuối 0,15–0,19) không thấy quan hệ liều–đáp ứng.
- Về dấu của β ở pha cuối, mới có **dấu hiệu**, chưa phải bằng chứng.
  - Ở `right_only` một chặng: lượt β dương duy nhất (169) thấp hơn 9 lượt β âm (172–195).
  - Ở `simple`: lượt một chặng β dương (186 / 170) bằng lượt hai chặng β âm (183 / 190 / 162).
  - Cặp sạch nhất là D8 → B (cùng nền, cùng γ): +8/200.
- β âm hại khi bắt đầu sớm (D7), khi làm sắc lại (S-B), hoặc khi kéo dài trên nền mạnh (3,07M seed 2).
- Target-H không hơn và không kém lịch cố định ở mức đo được.

**Bằng chứng trong kho** (`phase2.py`; β là trung bình của cột `ent_coef` sau bước 1.843.200; với lượt nối tiếp thì tính cả lượt; Y = seed 7 + 11 ở checkpoint cuối).

| Lượt (2,46M trừ khi ghi khác) | Nhóm | β trung bình pha 2 | H ở 1,84M | H cuối | Y |
|---|---|---|---|---|---|
| `ro-one-stage-p0` | Nature, `right_only`, 1 chặng | +0,0021 | 0,310 | 0,238 | **169** |
| `ro-one-stage-e4` | | −0,0022 | 0,248 | 0,164 | 180 |
| `ro-g92-taper` seed 1 / 2 | | −0,0024 | 0,278 / 0,241 | 0,193 / 0,190 | 185 / 191 |
| `ro-g92-targeth` seed 1 / 2 | | −0,0030 / −0,0031 | 0,231 / 0,304 | 0,165 / 0,182 | 172 / 184 |
| `ro-one-stage-e5`, `-g92-e5` | | −0,0031 | 0,262 / 0,203 | 0,146 / 0,162 | 180 / 180 |
| `ro-one-stage-p1` seed 1 / 2 | | −0,0036 | 0,247 / 0,287 | 0,159 / 0,152 | 195 / 182 |
| `batch2048-restart-2.46m` seed 1 / 2 | Nature, `simple`, 1 chặng | +0,0021 | 0,348 / 0,344 | 0,254 / 0,304 | **186** / 170 |
| `batch2048-restart-1.84m-sharp` (D7, 1,84M) / `batch2048-restart-1.84m` (C) | Nature, `simple`, 1 chặng | β qua 0 ở 71% số bước / +0,001 cuối | – | 0,184 / 0,309 | 166 / 167 |
| `ro-cont-gamma95sharp` seed 1 / 2 / 3 | Nature, `right_only`, 2 chặng | −0,004 | 0,203 / 0,239 / 0,246 | 0,158 / 0,153 / 0,176 | 191 / 189 / 179 |
| `cont-gamma95` (D8) / `cont-gamma95sharp` (B) | Nature, `simple`, cùng nền | +0,0021 / −0,004 | 0,309 / 0,306 | 0,245 / 0,181 | **175 / 183** |
| `cont-control` (γ 0,9) / `cont-gamma97` | cùng nền | +0,0021 | 0,306 / 0,311 | 0,225 / 0,236 | 169 / 169 |
| `cont-gamma95sharp` seed 2 / `rerun` seed 1 | Nature, `simple` | −0,004 | 0,275 / 0,299 | 0,171 / 0,193 | 190 / 162 |
| như trên, chặng 2 tới 3,07M | | −0,004 | | 0,141 / 0,148 | 168 / 183 |
| `impala-cont-gamma95sharp` seed 1 / 2 | IMPALA, `simple` | −0,004 | 0,363 / 0,336 | 0,238 / 0,221 | 192 / 182 |
| `impala-ro-g92-targeth` seed 1 / 2 | IMPALA, `right_only` | −0,0045 / −0,0046 | 0,401 / 0,424 | 0,221 / 0,223 | 192 / 188 |

- **Liều–đáp ứng.**
  - Trong 9 lượt một chặng có β âm: Y theo β có hệ số dốc gần 0 (r = −0,09, p 0,82). Y theo entropy cuối thì có dấu *dương* (r = +0,31, p 0,41): entropy cao hơn một chút không làm điểm thấp hơn trong dải 0,15–0,19.
  - Lượt β dương (P0, 169) so với trung bình nhóm β âm (183 ± 6,7): t ≈ 1,45, p ≈ 0,18. Chỉ một lượt nên chưa đủ.
  - Ở `simple`, hai lượt một chặng β dương có trung bình 178, bằng ba lượt hai chặng β âm (178,3). Hai nhóm này còn khác nhau ở γ (0,9 so với 0,95 ở pha 2) và ở cách chạy (một chặng so với nối hai chặng).
  - Cùng nền C seed 1 (checkpoint 1.843.200): các nhánh β âm được 183 (B) và 186 (H1), các nhánh β dương được 175 (D8, γ 0,95), 169 (γ 0,9) và 169 (γ 0,97). Hướng nhất quán, nhưng chỉ D8 và B là khác đúng một khóa: +8/200 trên Y và +4/200 trên 10 seed.
- **Kéo dài β âm trên mạng đã hội tụ thì hại.** Chặng 2 tới 3,07M: seed 2 từ 190 xuống 168. Lượt nền yếu (rerun) thì tăng từ 162 lên 183. S-B: mất kỹ năng.
- **Bắt đầu làm sắc sớm thì hại.** D7 (β qua 0 ở 1,3M) được 166, không hơn C 1,84M (167), và khóa một cú nhảy sai (`optimize-1-1.md` Mục 29.2). Cách 1 (β qua 0 ở khoảng 1,64M) đứng ở 177–180.
- **Độ nhiễu.**
  - Gộp 6 nhóm lặp cùng cấu hình (Target-H Nature, taper, Target-H IMPALA, P1, `right_only` hai chặng, cấu hình nộp hai chặng với seed 1, seed 2 và rerun), độ lệch chuẩn của Y giữa các seed là s ≈ 9,3 lượt trên 200 (bậc tự do 8). Nếu bỏ nhóm có lượt rerun (190 / 183 / 162), s ≈ 6,7.
  - Mức này lớn hơn "tới khoảng 12 lượt giữa hai seed" ghi trong tài liệu chung: cặp seed 2 và rerun lệch 28 lượt.
- **Target-H Nature 178 so với taper 188.**
  - Hiệu 10 lượt, sai số chuẩn của hiệu bằng s·√(1/2 + 1/2) ≈ 9,3, nên t ≈ 1,1, p ≈ 0,3. Với s 6,7 thì t ≈ 1,5, p ≈ 0,2. Vậy **hiệu này nằm trong độ nhiễu.**
  - Hai cấu hình không ghép cặp được: cùng seed nhưng log đã khác nhau ngay từ dòng đầu (entropy 1,6046 / 1,60471 ở bước 2048), do GPU không tất định.
  - Muốn phát hiện hiệu 10 lượt (mức ý nghĩa 5%, độ mạnh 80%) cần khoảng 7–14 seed mỗi cấu hình; hiệu 5 lượt cần khoảng 30–55 seed.
- **Target-H không thiếu lực.** Ở Nature, entropy lúc bật (0,23–0,30) cao hơn H* 0,153 khoảng 0,08–0,15, nên β nhảy ngay xuống −0,005. Lượt này nhận liều âm trung bình lớn hơn taper và kết thúc vẫn âm (−0,0007 / −0,0017). Điểm khác thật sự là **cú nhảy bậc không có đoạn dốc**, và **β không về 0 ở cuối**. Ở IMPALA, Target-H cho liều âm lớn nhất trong mọi lượt (−0,0045).
- **Độ nhạy ln H theo β:** D8 so với B cho Δln H = −0,29 với Δβ = −0,0061, tức k ≈ 47. Con số này gần mức 55 ở `optimize-1-1.md` Mục 29.7, không gần mức 100 ở Mục 29.3.
- **Lượt 8 màn** (`multi_entropy.py`, `allocation.csv`, `eval/`):

| | Mạng 8 màn cũ (`eight-from-old-4m`) | 8 màn IMPALA mới (`impala-opt-10m-seed1`) |
|---|---|---|
| β sau 7,5M | +0,0030 (lịch tuyến tính) | **−0,00005** (Target-H; 47% số lần cập nhật β < 0, chưa lần nào chạm β_min) |
| H ở 7,5M → cuối | 0,256 → 0,200 | 0,230 → 0,178 |
| Y theo màn: 1-1 / 1-4 / 3-1 / 3-2 / 4-1 / 5-1 / 5-2 / 6-1 | 197 / 193 / 174 / 191 / 196 / 182 / 167 / 198 | 200 / **152** / 187 / 197 / 200 / 191 / **146** / 199 |
| Tổng Y; đề | 1498; – | 1472; 5-2 **15/20**, 1-4 17/20 |
| Phần bước của 5-2 + 1-4 + 3-1, từ 9,5M tới cuối | 54% | 63% |

- Ở mạng IMPALA, cả 200 lượt chấm của 1-4 đều kết thúc ở x 2200–2299, nên 48 lượt hỏng đều nằm ở đoạn Bowser cuối màn: một chỗ then chốt duy nhất với tỉ lệ hỏng khoảng 0,24. JSON không ghi `flag_get` của từng lượt, nên không tách được vị trí lượt hỏng với lượt chạm cờ trong đoạn đó. Ở 5-2, 23 trong 54 lượt hỏng dồn ở x 2000–2099, 21 lượt ở x 800–1099.
- Ở mạng 8 màn IMPALA, tỉ lệ chạm cờ lúc học của 1-4 tụt từ 0,90 (5M) xuống 0,36 (6M) khi β vẫn dương (0,003–0,004), trước khi Target-H bật. Đó là quên hoặc giao thoa giữa các màn, không liên quan tới entropy.
- Entropy đi từ 0,23 xuống 0,18 với β trung bình bằng 0. Điều này khớp nhận xét của `config-math.md` Mục 5 rằng entropy giảm do học chứ không do β.

**Suy luận.**
- Dữ liệu hợp với, nhưng chưa chứng minh, một tác dụng *bậc thang*: một pha β ≤ 0 ở khoảng 25% cuối, bắt đầu từ một nền chưa làm sắc.
- Dữ liệu không ủng hộ việc tinh chỉnh liều hay nhắm một H* cụ thể trong dải 0,15–0,19.
- Kết luận cũ "hạ β về 0 hoặc âm: trái với số đo" (`reports/Mario PPO paper review.md`, bảng "Những hướng số đo đã bác") nên đổi thành "chưa phân định". Kết luận đó dựa trên D7, tức làm sắc *sớm*. Với làm sắc *muộn*, các cặp cùng nền đều nghiêng về β âm (B so với D8), nhưng hiệu nằm trong hoặc sát độ nhiễu, và so sánh ở `simple` không thấy khác biệt.
- Lập luận cân bằng π ∝ exp(Â/c) của `config-math.md` Mục 5 đúng ở trạng thái cân bằng. Nhưng PPO với KL bị giới hạn không chạm tới cân bằng: β cỡ ±0,004 vẫn đổi H 25–50% trong 600.000 bước (k ≈ 47–100).

**Chỗ còn trống.**
- Chưa có lượt nào chỉ khác lượt 8 màn IMPALA ở lịch β.
- Chưa có cặp nào cùng nền ở `right_only` hay IMPALA mà chỉ khác dấu β.

## 3. Lý thuyết và tài liệu

**Kết luận.**
- Thưởng entropy được đưa vào để chống hội tụ sớm về chính sách tất định kém. Các tài liệu đều coi chính sách với τ = 0 là mục tiêu thật (Ahmed 2019).
- Điều khiển entropy theo mục tiêu (SAC v2) là ràng buộc *tối thiểu* entropy, đặt ra để khám phá, không để làm sắc.
- Mức mục tiêu theo phần của ln|A| (0,98·ln|A|) xuất phát từ khám phá gần đều, và đã bị phê bình là quá cao.
- Tối thiểu hóa entropy có tiền lệ rõ ở LLM (Agarwal 2025), với đúng điều kiện "mô hình tự tin thì đúng". Không tìm thấy bài PPO điều khiển trò chơi nào dùng β âm.

**Bằng chứng ngoài.**
- **Williams và Peng 1991** (Connection Science 3(3):241–268). *Chưa mở được bản đầy đủ*; chỉ biết qua trích dẫn ở Mnih 2016 Mục 4 và trang thư mục. Mnih và cộng sự ghi rằng nó "particularly helpful on tasks requiring hierarchical behavior" ([Montclair](https://digitalcommons.montclair.edu/compusci-facpubs/297)).
- **Mnih và cộng sự 2016, A3C (ICML)**. Mục 4: thêm entropy của π vào mục tiêu "improved exploration by discouraging premature convergence to suboptimal deterministic policies". Gradient có số hạng β∇H. Mục 8: β = 0,01 cho Atari và TORCS. Mục 9: 10⁻⁴ cho MuJoCo ([ar5iv 1602.01783](https://ar5iv.labs.arxiv.org/html/1602.01783)).
- **Schulman và cộng sự 2017, PPO**. Phương trình 9: L^{CLIP+VF+S} với c₂·S[π] "to ensure sufficient exploration". Bảng 5: c₂ = 0,01 cho Atari. Mục 4: luật thích nghi hệ số KL (chia hoặc nhân 2 khi d lệch khỏi d_targ quá 1,5 lần), chính là luật mà `lr_control` mượn. Với MuJoCo, bài không dùng thưởng entropy (Mục 6.1) ([arXiv 1707.06347](https://arxiv.org/abs/1707.06347), đọc từ PDF).
- **Ahmed, Le Roux, Norouzi, Schuurmans 2019 (ICML)**:
  - entropy cao có thể làm bề mặt tối ưu trơn hơn (Tóm tắt; Mục 3.2.3);
  - giảm entropy dần làm giảm tỉ lệ nghiệm kém ở gridworld (Mục 3.1.3);
  - τ = 0 là "true objective" (Mục 3.1.1);
  - chấm bằng chính sách tất định σ = 0 (Mục 3.2.1, Phụ lục S.3.2).
  
  ([ar5iv 1811.11214](https://ar5iv.labs.arxiv.org/html/1811.11214))
- **Haarnoja và cộng sự 2018, SAC v2 ("Algorithms and Applications")**:
  - Mục 5, phương trình 11: cực đại lợi tức với ràng buộc entropy kỳ vọng ≥ H̄ ở mỗi bước. Phương trình 17–18: α học bằng bài toán đối ngẫu.
  - Phụ lục D, Bảng 1: mục tiêu −dim(𝒜).
  - Mục 7.1: chấm bằng hành động trung bình.
  
  ([arXiv 1812.05905v2](https://arxiv.org/html/1812.05905v2))
- **Christodoulou 2019, SAC rời rạc** (arXiv). Phương trình 9: J(α) = E[−α(log π + H̄)]. Bảng siêu tham số (trang 7): "Entropy target 0.98 * (-log (1 / |A|))", tức 98% entropy cực đại ([arXiv 1910.07207](https://arxiv.org/abs/1910.07207), đọc từ PDF).
- **Xu và cộng sự 2021, TES-SAC** (arXiv):
  - Mục 1: với mục tiêu 0,98·ln|A|, ở hầu hết môi trường "there simply is no good policy that satisfies this target entropy constraint".
  - Mục 3.2 và Thuật toán 1: bắt đầu từ ln|A|, rồi nhân mục tiêu với 0,9 mỗi khi entropy ổn định quanh mục tiêu; không có sàn.
  
  ([ar5iv 2112.02852](https://ar5iv.labs.arxiv.org/html/2112.02852))
- **Sụp entropy:**
  - Cui và cộng sự 2025 (chỉ đọc tóm tắt): thay đổi entropy do hiệp phương sai giữa log-xác suất và thay đổi logit, tức tỉ lệ với lợi thế. Hiệp phương sai này thường dương, nên entropy giảm đều. Cách chữa: Clip-Cov và KL-Cov ([arXiv 2505.22617](https://arxiv.org/abs/2505.22617)).
  - Moalla và cộng sự 2024 và Keshari 2026 đã có trong `architecture_and_eval.md` Q4 (chưa mở lại).
- **Trạng thái entropy cao là thiểu số:** Wang và cộng sự 2025 (NeurIPS 2025; chỉ đọc tóm tắt). Chỉ một phần nhỏ token có entropy cao ("forking tokens"). Chỉ cập nhật trên khoảng 20% đó thì ngang hoặc hơn cập nhật toàn bộ; chỉ cập nhật trên 80% entropy thấp thì kém hẳn ([arXiv 2506.01939](https://arxiv.org/abs/2506.01939)).
- **Tiền lệ cho tối thiểu hóa entropy:**
  - Agarwal và cộng sự 2025. EM-RL dùng entropy âm làm thưởng duy nhất (Mục 3.2), EM-INF chỉnh logit lúc suy luận (Mục 4). Điều kiện: "EM is most effective when model confidence correlates with correctness" (Mục 1). Nó có thể hại khi mô hình nền yếu (Mục 5) ([ar5iv 2505.15134](https://ar5iv.labs.arxiv.org/html/2505.15134)).
  - Rusu và cộng sự 2016, Policy Distillation (ICLR): mục tiêu chưng cất là softmax(q/τ), cần làm "sharper" (Mục 3.2); τ = 0,01 tốt nhất (Mục 4.2, Phụ lục A) ([ar5iv 1511.06295](https://ar5iv.labs.arxiv.org/html/1511.06295)).
  - Một lần tìm "negative entropy bonus" cho PPO hay actor-critic điều khiển không cho kết quả nào. Kết quả gần nhất là các bài chống sụp entropy, và "Entropy-Modulated Policy Gradients" ([arXiv 2509.09265](https://arxiv.org/pdf/2509.09265), chỉ thấy trong kết quả tìm, chưa mở).

**Bằng chứng trong kho.**
- `right_only` so với `simple` (Nature, cùng lịch 0,01 → 0,001, `lr_max` 8e-4, 1,84M; mỗi bên 3 seed):
  - H = 0,227 so với 0,294 nat, tức 0,141 so với 0,151 phần của ln|A|;
  - sau pha −0,004: 0,162 so với 0,182 nat, tức 0,101 so với 0,094.
- IMPALA so với Nature ở cấu hình khớp (`simple`, `lr_max` 8e-4): 0,351 so với 0,294 ở 1,84M (1,19 lần), 0,230 so với 0,182 sau pha −0,004 (1,26 lần).
- Ở `ro-g92`, IMPALA (`lr_max` 4e-4, γ 0,92) có 0,41 so với 0,26 của các lượt một chặng Nature `right_only` (`lr_max` 8e-4, γ 0,9–0,92), tức khoảng 1,58 lần. Con số "khoảng 1,6 lần" của chú thích cấu hình gộp hiệu của kiến trúc với hiệu của tốc độ học (và có thể cả γ). Theo `optimize-1-1.md` Mục 31.2, tốc độ giảm ln H tỉ lệ với tổng tốc độ học, nên nửa `lr_max` là giải thích dễ tin nhất. Đây là suy luận, chưa tách riêng được.

**Suy luận.**
- **Phần của ln|A| có hợp lý không?**
  - Ở gần chính sách đều, entropy tỉ lệ ln|A|, nên tỉ số đó có nghĩa (Christodoulou).
  - Ở 10% của ln|A|, entropy ≈ h_b(ε) + ε·ln m, với m là số hành động thay thế *hợp lý* ở trạng thái đó. Ở 2-3, thêm A và L vào tập `simple` làm m tăng ở trạng thái trên không (A thay được phải+A: cặp 2↔5 là cặp bốc lệch nhiều thứ ba). L hầu như không được bốc.
  - Vì vậy phần của ln|A| khớp được giữa `simple` và `right_only` ở 2-3, nhưng không có cơ sở để chuyển sang màn khác, kiến trúc khác hay mạng nhiều màn.
  - H* 0,185 của lượt 8 màn bằng 0,095·ln 7, tức phần của Nature, áp cho IMPALA. Nếu theo phần của IMPALA (0,115) thì phải là 0,224. Vì bộ điều khiển kết thúc với β trung bình bằng 0, chọn lệch này thực tế không đổi gì.
- **Cách đặt H* có cơ sở hơn:** lấy entropy mà ở đó đường "chạm cờ theo T" của chính mạng đó bắt đầu phẳng. Ví dụ D8 có 0,18 ở T 0,75, B có 0,128 ở T 0,75. Như vậy H* được hiệu chỉnh riêng cho từng lượt bằng một phép chẩn đoán, không chuyển từ cấu hình khác sang.
- **Bộ điều khiển P thuần** có sai số tĩnh: β = 0 chỉ khi H = H*, nhưng entropy tự giảm do học kể cả khi β = 0. Ở cấu hình này, bộ điều khiển chủ yếu khuếch đại nhiễu của entropy theo từng lần cập nhật: độ lệch chuẩn 0,019 nhân kp 0,06 thành ±0,0011 trên β. Đây là suy luận theo lý thuyết điều khiển cơ bản, không có nguồn đã mở.

**Chỗ còn trống.**
- Không có nghiên cứu nào có số liệu liên hệ entropy cuối của PPO với tỉ lệ thành công khi chấm bằng lấy mẫu trên Atari hoặc NES (cùng chỗ trống với `architecture_and_eval.md` Q4).
- Không mở được Williams và Peng 1991.

## 4. Quy định: đòn bẩy nào hợp lệ

**Kết luận.** Mọi cách làm sắc *được học trong lúc huấn luyện* và tái tạo được từ cấu hình đều hợp lệ. Mọi cách làm sắc *sau* huấn luyện hoặc nằm ở đường chọn hành động thì không.

**Bằng chứng trong kho.**
- Đề, Mục 3.4: được đổi "hệ số entropy" và kiến trúc "miễn giữ giao diện `forward`/`act`".
- Đề, Mục 3.5.1: không sửa `evaluate.py`.
- Đề, Mục 3.5.4: checkpoint tái tạo được từ cấu hình đã nộp.
- Đề, Mục 4: "Chính sách lấy mẫu ngẫu nhiên như khi huấn luyện".
- `act()` có chú thích "CÓ SẴN".

**Bốn phép thử** (suy luận): (i) `forward` được chấm là đúng `forward` đã huấn luyện; (ii) tái tạo được từ cấu hình (3.5.4); (iii) không động vào `act()` và `evaluate.py`; (iv) thuộc danh sách ở Mục 3.4.

| Đòn bẩy | (i) | (ii) | (iii) | (iv) | Xếp loại |
|---|---|---|---|---|---|
| Lịch β dương giảm dần trong huấn luyện | có | có | có | có ("hệ số entropy") | **Được phép** |
| β âm, cố định hoặc theo lịch (B, P1, taper) | có | có | có | có, là một giá trị của hệ số entropy | **Được phép**. Nên ghi trong báo cáo rằng β âm làm chính sách sắc lên trong lúc học |
| Target-H, hoặc β theo từng màn hay từng trạng thái | có | có | có | có; nhãn màn chỉ dùng trong hàm mất mát, như `per_level` γ đã làm | **Được phép** |
| Tự chưng cất về chính sách sắc hơn của chính nhóm (KL tới p^(1/T) hoặc tới argmax của checkpoint nhóm, trên trạng thái tự thu) | có | có, nếu thầy chạy lại đúng cấu hình | có | không có trong danh sách; gần với "học chuyển giao từ checkpoint của chính nhóm" | **Mơ hồ, cần hỏi.** Câu hỏi: "Có được thêm một pha chưng cất từ checkpoint của chính nhóm, với mục tiêu là phân phối đã làm sắc, nếu số bước thu dữ liệu tính vào ngân sách và mạng nộp là kết quả của pha đó không?" |
| T cố định trong `forward`, có mặt ngay từ lúc học | có | có | có | có (kiến trúc) | Được phép nhưng vô ích: chỉ là đổi biến, PPO học bù (`reports/Mario PPO paper review.md`) |
| T cố định trong `forward`, thêm sau khi học | **không** | **không** | có | – | **Không được phép.** Tương đương đổi cách lấy mẫu của `evaluate.py` (`optimize-1-1.md` Mục 29.1) |
| Argmax trong `act()` | – | – | **không** | – | **Không được phép.** Sửa phần CÓ SẴN, đổi giao thức "lấy mẫu như khi huấn luyện" |
| Đo theo T hoặc chọn cao nhất bằng script riêng để chẩn đoán | không phải mạng nộp | – | có | – | Được phép, nếu chỉ dùng để quyết định cách huấn luyện |

**Chỗ còn trống.** Đề không nói pha chưng cất có tính vào trần 10 triệu bước hay không, và có được dùng mục tiêu "đã làm sắc" hay không.

## 5. Phía khám phá: khi nào cần entropy cao

**Kết luận.**
- Entropy cao cần ở đầu lượt và khi gặp màn mới.
- Ở chỗ hiếm (bức tường 5-2, cú nhảy 1-3), entropy trung bình không phải chỗ nghẽn. Chỗ nghẽn là số lần tới được trạng thái đó và dấu của lợi thế.
- Với mạng nhiều màn, mục tiêu theo entropy trung bình của cả lô bị các màn chiếm nhiều bước chi phối, nên mục tiêu phải đặt theo từng màn.

**Bằng chứng trong kho.**
- **Đầu lượt:** ở 2-3 chạy từ đầu, entropy đi 1,61 → 0,54 (0,5M) → 0,34 (1M) (`report-2-3.md` Mục 3). Làm sắc sớm thì hại (D7, Cách 1; Mục 2 ở trên).
- **Cú nhảy hiếm ở 1-3:** chỉ tăng entropy thì cần hệ số khoảng 0,3 (`optimize-1-1.md` Mục 17.2, 20.3). Cú nhảy đúng có lợi thế âm với γ 0,9 (`report-1-3.md` Mục 5). Entropy không sửa được dấu của lợi thế.
- **Bức tường 5-2:**
  - Lượt 8 màn từ đầu (`runs/more-levels/eight-from-scratch`): 5-2 đứng ở 0 tới 6,5M, với H 0,31–0,45 và β 0,005–0,007.
  - Lượt IMPALA có `failure_restart`: 5-2 lên 0,04 ở 4M và 0,72 ở cuối, dù H ở 4M chỉ 0,31 so với 0,45 của lượt kia.
  - Lượt có entropy *thấp hơn* lại vượt được. Hai lượt khác nhau ở nhiều thứ, nên đây chỉ là hướng.
- **Quên:** 1-4 ở mạng 8 màn IMPALA tụt từ 0,90 xuống 0,36 trong khi β vẫn dương.
- **Trọng số của các màn trong entropy của lô:** ở mạng IMPALA, 5-2, 1-4 và 3-1 chiếm 56–63% số bước trong từng đoạn từ 7,5M trở đi (`allocation.csv`). Ở mạng cũ, entropy theo màn trên quỹ đạo chạm cờ là 0,13–0,23, không theo độ khó (Mục 1).

**Suy luận.**
- Một H* chung trên lô hỗn hợp có hai lỗi:
  - nó đo chủ yếu các màn khó (chiếm nhiều bước);
  - khi β < 0, nó làm sắc *mọi* màn, kể cả màn mà chọn cao nhất còn sai. Theo Mục 1 và 2, đó là chỗ β âm gây hại.
- Các cách thay thế theo trạng thái hoặc theo màn (đều hợp lệ, Mục 4):
  - **(1) β riêng từng màn.** β_l ≤ 0 chỉ cho màn còn phần hỏng do lấy mẫu rõ và chưa từng làm sắc. Màn mà chọn cao nhất còn hỏng giữ β_l ≥ 0,001–0,002. Cách chọn màn là giả thuyết (Mục 6). Cài bằng cách nhân entropy của từng mẫu với β theo `b_lvl` (khoảng 20 dòng trong `train_joint.py`, giống `per_level` γ).
  - **(2) Tách mẫu bắt đầu lại.** Mẫu từ lượt bắt đầu lại là trạng thái then chốt. Giữ β ≥ 0 trên các mẫu này khi chọn cao nhất của màn còn hỏng, để tiếp tục thử các cách nhảy; chỉ làm sắc chúng khi chẩn đoán cho thấy phần hỏng còn lại là do lấy mẫu.
  - **(3) Theo kiểu Cui hoặc Wang.** Chỉ giới hạn cập nhật ở các trạng thái có hiệp phương sai lớn, hoặc chỉ cập nhật trạng thái entropy cao. Bằng chứng mới chỉ từ LLM, và dữ liệu ở Mục 1 cho thấy entropy cao *không* đánh dấu được trạng thái then chốt ở Mario. Ưu tiên thấp.
- Với vật cản hiếm, đòn bẩy là bắt đầu lại, γ và cách tính thưởng (`hard_obstacles.md`, `optimize-1-1.md` Mục 20), không phải β.

**Chỗ còn trống.**
- Không có entropy theo màn trong `progress.csv` của lượt nhiều màn nào.
- Không biết ở mạng IMPALA, các màn yếu có entropy cao hơn các màn khác hay không.

## 6. Đề xuất một công thức entropy có cơ sở

**Kết luận.**
- Tín hiệu đúng là **phần hỏng do lấy mẫu ở từng màn**, không phải entropy trung bình. Nhưng hiện chưa có quy tắc đo trước nào dự đoán đúng khi nào làm sắc sẽ có lợi.
- Quy tắc có số đo ủng hộ là một quy tắc về **thời điểm**: chỉ một pha muộn, bắt đầu từ một nền chưa làm sắc; không làm sắc lại, không kéo dài.

**Nhìn lại một cổng kỹ năng** (chọn cao nhất ≥ 30/31 lượt) trên các trường hợp có số đo *trước* khi làm sắc:

| Nền → nhánh | Chọn cao nhất của nền | Phần hỏng do lấy mẫu của nền | Việc đã làm | Kết quả | Cổng ≥ 30/31 nói | Đúng không |
|---|---|---|---|---|---|---|
| C 1,84M → B | 29/31 | chưa đo theo T; 11/16 lượt hỏng cứu được bằng chọn cao nhất | một pha muộn, β −0,004 | 183, chọn cao nhất 31/31 | không làm sắc | **sai** |
| B → S-B | 31/31 | 12/200 (183 → 195 ở T 0,75) | làm sắc lại, tốc độ học cao hơn | 182, 28/31, T 0,75 chỉ 180 | làm sắc | **sai** |
| C (1,3M) → D7 | không đo | không đo | làm sắc sớm | 166, 27/31 | – | – |
| `cont-gamma95sharp` seed 2 → 3,07M | không đo | không đo | kéo dài β âm | 190 → 168 | – | – |
| `rerun` seed 1 → 3,07M | không đo | không đo | kéo dài β âm | 162 → 183 | – | – |

- Các con số 31/31, 28/31 và 27/31 ở cột "Kết quả" là *hậu quả* của việc làm sắc, không phải chỉ báo trước.
- Với 100 lượt mỗi bên, ngưỡng "6/100" chỉ khoảng 1,4 lần sai số chuẩn của hiệu. Một cổng có ích phải dùng ít nhất 200 lượt mỗi bên và một ngưỡng khoảng 12/200.
- Vì vậy cổng kỹ năng là **giả thuyết cần kiểm**, không phải quy tắc để áp ngay.

**(a) Một màn** (2-3 và các màn tương tự):
1. **Pha 1:** β 0,01 → 0,001 tuyến tính tới khoảng 75% số bước, như P1 và chặng 1 (Ahmed 2019; Mnih 2016; số đo D7 và Cách 1).
2. **Pha 2, một lần duy nhất, từ nền chưa làm sắc:** β tăng dần lên −0,004 trong khoảng 100.000 bước, rồi giữ tới hết (P1), hoặc về 0 (taper). Liều trong khoảng −0,002…−0,004 không quan trọng.
   - Tốc độ học thật phải còn khoảng 1e-4 ở đầu pha (`optimize-1-1.md` Mục 31.1).
   - Không làm sắc lại mạng đã sắc, và không kéo dài pha này quá khoảng 600.000 bước (S-B; 3,07M seed 2).
3. **Chẩn đoán ở mốc 75% và ở cuối** (tùy chọn, cần Dũng duyệt):
   - chọn cao nhất 31 lượt;
   - lấy mẫu 200 lượt ở T 1 và T 0,75.
   
   Mục đích là thu dữ liệu để kiểm cổng kỹ năng, chưa dùng để quyết định.
4. **Theo dõi:** entropy chỉ là phép kiểm "có giảm" (ví dụ 0,24 → 0,16). Kết thúc pha thì đo lại phần hỏng do lấy mẫu.
   - Nếu vẫn muốn dùng Target-H: đặt H* từ đường "chạm cờ theo T" của chính mạng ở mốc 75%, thêm đoạn dốc, và dùng phần tích phân (β_{k+1} = β_k + k_i·(H* − H)) để bỏ sai số tĩnh.
   - Hiện không có số đo nào cho thấy Target-H hơn lịch cố định, nên cách đơn giản hơn (P1) là mặc định.

**(b) Mạng 8 màn:**
1. **Ghi entropy theo màn**, phân vị p_max, và entropy trên mẫu bắt đầu lại so với mẫu thường vào `progress.csv`. Chỉ cần đổi mã, không tốn bước.
2. **Pha 1 như cũ, nhưng không có mốc làm sắc chung.**
3. **Chẩn đoán theo từng màn** ở khoảng 7,5M: chọn cao nhất 31 lượt và lấy mẫu 200 lượt ở T 1 và T 0,75 cho mỗi màn. Chạy 8 tiến trình song song, khoảng 40–60 phút CPU, cần duyệt.
4. **β theo màn** (giả thuyết, dùng chẩn đoán ở bước 3):
   - −0,003 cho màn có phần hỏng do lấy mẫu rõ (≥ 12/200) mà chưa từng làm sắc;
   - 0 cho màn không còn phần hỏng do lấy mẫu;
   - +0,002 cho màn mà chọn cao nhất còn hỏng nhiều. Với các màn này, cần thêm bước hoặc bắt đầu lại, không phải làm sắc.
   - Giữ `failure_restart` và `allocation` như hiện tại.

**Cách thử để tách khỏi nhiễu.**
- **Thiết kế tách nhánh từ cùng một nền.**
  - Tài liệu cho thấy phần lớn độ lệch giữa các lượt đã có từ chặng 1 (`optimize-1-1.md` Mục 32.1 và 33.2). Vì vậy so các nhánh *cùng một checkpoint nền* thì bỏ được phần nhiễu đó.
  - Có sẵn 7 checkpoint 1.843.200 trong repo: `ro-batch2048-restart-1.84m-seed{1,2,3}`, `batch2048-restart-1.84m-seed2`, `rerun-batch2048-restart-1.84m-seed1`, `impala-batch2048-restart-1.84m-seed{1,2}`.
  - Mỗi nền chạy hai hoặc ba nhánh 614.400 bước theo cấu hình chặng 2 (`group-2-3-ro-fast-sharp-cont.yaml` hoặc bản `simple`), chỉ đổi β: +0,001 / −0,004 / tùy chọn −0,002.
  - Chỉ số: Y, cộng thêm 10 seed. Phân tích bằng t ghép cặp theo nền.
  - Quy tắc quyết định: hiệu ghép cặp trung bình > t_{0,975; n−1}·s_d/√n. Với 4 nền và s_d khoảng 6, cần hiệu khoảng 10 lượt trên 200.
- **8 màn:** tách nhánh từ checkpoint 7,5M của `impala-opt-10m-seed1` (đang ở WSL; chép ra cần Dũng duyệt).
  - Hai nhánh: "như đã chạy" và "β theo màn theo chẩn đoán", mỗi nhánh 2,5M bước.
  - Chỉ số: Y của 5-2, 1-4, 3-1, cộng tổng Y.
  - Độ nhiễu của một màn khoảng ±13/200, nên một cặp nhánh chỉ phát hiện được hiệu lớn. Muốn chắc thì cần hai seed cho mỗi nhánh.

## Đề xuất, xếp theo lợi ích trên chi phí

| # | Đề xuất | Hiệu quả mong đợi | Chi phí trên máy này | Quy định | Cách thử | Độ tin |
|---|---|---|---|---|---|---|
| 1 | Ghi entropy theo màn, phân vị p_max, entropy trên mẫu bắt đầu lại và mẫu thường vào `progress.csv` | Chỉ là chẩn đoán; thay được tín hiệu điều khiển sai | Khoảng 30 dòng mã, 0 bước | Được phép | So với phép dựng từ video (Mục 1) ở checkpoint cuối | Cao |
| 2 | Quy tắc thời điểm: chỉ một pha β âm muộn (khoảng 25% cuối), bắt đầu từ nền chưa làm sắc; không làm sắc lại, không kéo dài | Tránh kiểu hỏng D7, S-B, 3,07M | 0 | Được phép | Đã có số đo ủng hộ (Mục 2 và 6); kiểm thêm bằng #4 | Trung bình |
| 3 | 2-3: giữ P1 hoặc hai chặng; bỏ Target-H (không có lợi đo được, thêm hai siêu tham số) | Không đổi điểm; cấu hình gọn hơn | 0 | Được phép | – | Trung bình |
| 3b | Chẩn đoán ở mốc làm sắc và ở cuối: chọn cao nhất 31 lượt + lấy mẫu 200 lượt ở T 1 và T 0,75, theo màn | Thu dữ liệu để kiểm "cổng kỹ năng", hiện xếp sai cả hai trường hợp có số đo | Chỉ chấm: 2-3 khoảng 20–30 phút; 8 màn khoảng 40–60 phút song song; **cần duyệt** | Được phép (chẩn đoán) | Ghi trước ngưỡng (chọn cao nhất ≥ 30/31, hiệu T ≥ 12/200), rồi so với kết quả nhánh ở #4 | Thấp |
| 4 | Thí nghiệm ghép cặp về dấu và liều β từ 4 nền 1,84M có sẵn (2–3 nhánh mỗi nền) | Đo chắc hiệu β âm so với dương ở pha cuối (dự đoán +5 tới +12/200) | 4 × 3 × 614.400 = 7,4M bước, khoảng 3,5–4,5 giờ (Nature khoảng 580 bước/giây, 2 lượt song song), cộng chấm 12 × khoảng 10 phút; bản rút gọn 2 nhánh: khoảng 2,5 giờ | Được phép | t ghép cặp theo nền; ghi dự đoán trước | Trung bình |
| 5 | 8 màn: β theo màn theo chẩn đoán #3b (−0,003 / 0 / +0,002), tách nhánh từ 7,5M | Có thể kéo 5-2 và 3-1 lên mà không làm hỏng màn khác; chưa có số đo | Mã khoảng 20 dòng; 2 × 2,5M = 5M bước, khoảng 3,6 giờ ở 390 bước/giây, cộng chấm khoảng 2–3 giờ; hai seed mỗi nhánh: gấp đôi | Được phép (nhãn màn chỉ trong hàm mất mát) | Y của từng màn yếu; hiệu > 13/200 mới tính | Thấp–trung bình |
| 6 | Nếu giữ Target-H: H* lấy từ đường "chạm cờ theo T" của chính mạng, thêm đoạn dốc và phần tích phân | Bỏ cú nhảy bậc và sai số tĩnh; hiệu lên điểm không rõ | Mã khoảng 10 dòng; thử như #4 | Được phép | Như #4, thêm một nhánh | Thấp |
| 7 | Tự chưng cất về p^(1/T) của checkpoint nhóm trên trạng thái tự thu (khoảng 200–300 nghìn bước) | Gần nhất với phần lợi của chia logit (D8: 175 → 191 ở T 0,75), nhưng S-B cho thấy học trên mạng đã hội tụ có thể trôi | Mã mới (mất mát KL), khoảng 10–20 phút học + chấm | **Mơ hồ: hỏi giảng viên** (Mục 4) | Chỉ làm nếu được trả lời "được"; ghép cặp với #4 | Thấp |
| 8 | Không làm: T trong `forward` sau khi học, argmax trong `act` | – | – | **Không được phép** | – | Cao |

## Điều chưa biết

- Hiệu thật của β âm so với β dương ở pha cuối. Hiện chỉ có một lượt P0 và một cặp cùng nền (D8–B).
- Entropy theo màn và phần hỏng do lấy mẫu của mạng 8 màn IMPALA. Checkpoint chỉ có ở WSL; không đụng vào.
- Phần chết người dọc *các lượt hỏng* ở mạng 8 màn: video chỉ ghi lượt chạm cờ.
- Liệu entropy trên mẫu bắt đầu lại có dự đoán được phần hỏng do lấy mẫu tốt hơn entropy trung bình hay không. Cần đề xuất #1 rồi so với #2.
- Nguyên nhân làm lượt 8 màn IMPALA kém mạng cũ ở 1-4 và 5-2. Đây không phải chủ đề của báo cáo này. Theo log, đó không phải do entropy.
- Phép dựng từ video dùng khung đã nén H.264. Phép kiểm bằng nhiễu cho thấy ổn định, nhưng chưa so được với quan sát gốc từ trình giả lập.

## Nguồn

**Ngoài:**
- Mnih, V. và cộng sự (2016). Asynchronous Methods for Deep Reinforcement Learning. ICML. Mục 4, 8, 9. https://ar5iv.labs.arxiv.org/html/1602.01783
- Williams, R. J., Peng, J. (1991). Function optimization using connectionist reinforcement learning algorithms. Connection Science 3(3):241–268. DOI 10.1080/09540099108946587. Chưa mở bản đầy đủ; trang thư mục: https://digitalcommons.montclair.edu/compusci-facpubs/297
- Schulman, J. và cộng sự (2017). Proximal Policy Optimization Algorithms. arXiv 1707.06347. Phương trình 9, Mục 4, Mục 6.1, Bảng 5 (đọc từ PDF). https://arxiv.org/abs/1707.06347
- Ahmed, Z., Le Roux, N., Norouzi, M., Schuurmans, D. (2019). Understanding the impact of entropy on policy optimization. ICML. Tóm tắt, Mục 3.1.1, 3.1.3, 3.2.1, 3.2.3, Phụ lục S.3.2. https://ar5iv.labs.arxiv.org/html/1811.11214
- Haarnoja, T. và cộng sự (2018). Soft Actor-Critic Algorithms and Applications. arXiv 1812.05905. Mục 5 (phương trình 11, 17), Mục 6 (phương trình 18), Mục 7.1, Phụ lục D Bảng 1. https://arxiv.org/html/1812.05905v2
- Christodoulou, P. (2019). Soft Actor-Critic for Discrete Action Settings. arXiv 1910.07207. Phương trình 9, bảng siêu tham số trang 7 (đọc từ PDF). https://arxiv.org/abs/1910.07207
- Xu, Y., Hu, D., Liang, L., McAleer, S., Abbeel, P., Fox, R. (2021). Target Entropy Annealing for Discrete Soft Actor-Critic. arXiv 2112.02852. Mục 1, 3.2, Thuật toán 1. https://ar5iv.labs.arxiv.org/html/2112.02852
- Rusu, A. A. và cộng sự (2016). Policy Distillation. ICLR. Mục 3.2, 4.2, Phụ lục A. https://ar5iv.labs.arxiv.org/html/1511.06295
- Agarwal, S., Zhang, Z., Yuan, L., Han, J., Peng, H. (2025). The Unreasonable Effectiveness of Entropy Minimization in LLM Reasoning. arXiv 2505.15134. Mục 1, 3.2, 4, 5. https://ar5iv.labs.arxiv.org/html/2505.15134
- Cui, G. và cộng sự (2025). The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models. arXiv 2505.22617. Chỉ đọc tóm tắt. https://arxiv.org/abs/2505.22617
- Wang, S. và cộng sự (2025). Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning. NeurIPS 2025. Chỉ đọc tóm tắt. https://arxiv.org/abs/2506.01939
- Entropy-Modulated Policy Gradients. arXiv 2509.09265. Chỉ thấy trong kết quả tìm, chưa mở. https://arxiv.org/pdf/2509.09265
- Keshari (2026) và Moalla và cộng sự (2024): trích qua `research_notes/Mario PPO paper review/architecture_and_eval.md` Q4, chưa mở lại.

**Trong kho:**
- Mã: `mario_ppo/ppo.py`, `mario_ppo/model.py`, `mario_ppo/train_joint.py`, `mario_ppo/evaluate.py`, `mario_ppo/env.py`, `mario_ppo/wrappers.py`.
- Cấu hình: `configs/group-2-3-ro-g92-targeth.yaml`, `group-2-3-ro-g92-taper.yaml`, `group-2-3-impala-ro-g92-targeth.yaml`, `group-2-3-ro-one-stage.yaml`, `group-2-3-ro-fast-sharp-cont.yaml`, `group-8-levels-impala-opt.yaml`.
- Lượt 2-3: `runs/2-3/tuning/*/progress.csv`, `config.yaml`, `eval/100-seed{7,11}_*.json`. Chẩn đoán: `runs/2-3/**/sampling-errors/{summary.txt,bins.json,errors.json}`, `runs/2-3/tuning/*/eval/temperature/*.json`, `runs/2-3/from-scratch*/eval/*/temperature.txt`.
- Lượt 8 màn: `runs/more-levels/eight-from-old-4m/`, `runs/more-levels/eight-from-scratch/`, `runs/8-levels/from-scratch-10m/`, `runs/8-levels/impala-opt-10m-seed1/` (progress, allocation, eval), `runs/eval-seeds/multi8-*`.
- Video và checkpoint: `submission/2-3.mp4`, `submission/2-3.pt`, `docs/8-levels/*.mp4`, `docs/8-levels/8-levels.pt`, `runs/2-3/tuning/ro-batch2048-restart-1.84m-seed1/checkpoints/step_001843200.pt`.
- Tài liệu: `docs/config-math.md` Mục 5; `docs/optimize-1-1.md` Mục 17, 20, 25, 29–33; `docs/reports/report-2-3.md`; `docs/reports/report-1-3.md`; `reports/Mario PPO paper review.md`; `research_notes/Mario PPO paper review/architecture_and_eval.md` Q4.
