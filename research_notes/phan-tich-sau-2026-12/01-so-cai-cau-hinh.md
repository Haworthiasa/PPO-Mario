# Sổ cái cấu hình: mọi khóa, giá trị đã thử và bằng chứng cho từng giá trị

Ghi 16/12/2026. Đọc 102 tệp `config.yaml` trong `runs/` và `rerun/`, các tệp chấm trong `eval/` và `runs/eval-seeds/`, `progress.csv`, `allocation.csv`, các tài liệu trong `docs/`, và mở 3 nguồn ngoài. Không huấn luyện, không chấm lại, không chạy test.

## Tóm tắt

1. **102 lượt, 66 khóa cấu hình. Chỉ hai khóa có kết luận "đã chứng minh":**
   - Entropy giảm về 0,001 cuối lượt (F) ở 1-1: +24 cờ/200. Đây là 4 lượt so với 4 lượt, cùng seed huấn luyện 2.
   - γ 0,97 ở 2-1 khi học tiếp từ checkpoint 6,3M: +64 và +66 cờ/200 ở hai seed.

   Ngoài ra có một bằng chứng ngược rõ: γ 0,97 cùng thưởng ×0,3 ở 1-1 học từ đầu cho −102 cờ/200. Cặp "luật KL + 16 × 256" ở 1-1 cũng chắc (+37 và +55 ở hai seed), nhưng không tách được hai khóa.
2. **Ở 2-3, gần như không hướng nào vượt nhiễu.**
   - Độ lệch seed gộp từ 10 nhóm cấu hình chạy lặp (14 bậc tự do) là 10,3 cờ/200.
   - Khi so trung bình nhánh, khác biệt giữa right_only, IMPALA, một chặng, γ 0,92/0,95 và Target-H chỉ từ 0 tới 12 cờ, tức dưới 1,2 sai số chuẩn.
   - Lớn nhất là entropy âm cuối lượt: P1 so với P0 được +19,5 cờ, khoảng 1,5 sai số chuẩn ("gợi ý").
3. **`lr_control` làm hai việc khác nhau tùy màn.**
   - Ở 1-1 và 4-1, tốc độ học nằm đúng trần ở 80–100% số lần cập nhật. Vì vậy thực chất nó là "tốc độ học cao hơn, giảm tuyến tính".
   - Với 1-1, điều này đã ghi ở `docs/optimize-1-1.md` Mục 7. Mới ở đây: đúng cả với bản nộp 4-1.
   - Ở 2-3 (trần 8e-4) và ở lượt 8 màn `impala-opt` (trần 4e-4), luật KL thật sự điều khiển 60–80% lượt và giữ KL ở khoảng 0,018–0,022.
4. **Nhiều khóa chưa từng đổi trong 100 lượt của nhóm:**
   - clip 0,15, 10 epoch, `target_kl` 0,03, `vf_coef` 0,5;
   - mini-batch 256 mẫu (kích thước batch thì có đổi);
   - `max_grad_norm` 0,5, `adam_eps` 1e-5, `norm_adv`, `clip_vloss`;
   - frame_skip 4, frame_stack 4, ảnh 84 × 84, NOOP 30, `kl_target` 0,02.

   Các giá trị khác mặc định của thầy (clip, epoch, vf, `target_kl`, `normalize_reward`, trọng số xu/địch) chỉ có một lượt đối chiếu (`runs/1-1/baseline-s1`), và lượt này đổi cả cụm cùng lúc. Vì vậy không có bằng chứng cho riêng khóa nào.
5. **Lượt 8 màn `impala-opt` mới xong: 1472/1600 cờ, so với 1498/1600 của mạng 8/8 (`eight-from-old-4m`).**
   - Tổng chỉ kém 26, nhưng chỉ còn **6/8 màn ≥ 0,8**: 1-4 được 0,76, 5-2 được 0,73. Theo đúng lệnh chấm của đề, 5-2 được 15/20, tức trượt.
   - Lúc học, 1-4 tụt đột ngột ở bước 5,44–5,51M (0,83 → 0,46). Khi chấm, mọi lượt hỏng của 1-4 dừng ở x ≈ 2228–2232.
   - Trong `episodes.csv`, lượt 1-4 từ đầu màn chạm cờ 56/60 ở 5,2–5,3M nhưng chỉ 23/70 ở 5,4–5,5M. 37/47 lượt hỏng dừng ở x 2200–2299.
   - Lượt này đổi mọi khóa cùng lúc nên không quy kết được cho khóa nào.
6. **Một số nhận định cũ đã bị số đo mới lật hoặc chưa từng được kiểm.**
   - `docs/config-math.md` Mục 5 ("hệ số entropy không quyết định độ ngẫu nhiên lúc chấm") bị F lật một phần.
   - `docs/config-review.md` Mục 7 (4–6 epoch, `cap` 0,2) chưa từng thử.
   - Lời nhận định "lr_control giữ KL 0,02 trong 90% lượt" đúng với `impala-opt`.
   - Lời nhận định "explained variance 0,520 ở 7M" của lượt old4m không khớp số: trung bình đoạn là 0,74, còn 0,42 chỉ là một dòng.
7. **Có nhiều yếu tố gây nhiễu.**
   - Hai máy và 7 phiên bản mã có ghi lại, một số có phần sửa chưa commit.
   - Lượt g92 và `impala-opt` không có `code-version.txt`.
   - `config.yaml` của lượt nhiều chặng chỉ ghi chặng cuối.
   - Bản nộp 1-1 và 2-3 là seed tốt nhất trong 4 và 3 seed. Ví dụ 1-1 seed 4 được 197, trung bình bốn seed là 188. Vì vậy số của bản nộp cao hơn số kỳ vọng khoảng 5–9 cờ/200.
8. **Đề xuất chính:**
   - Không đổi bản nộp.
   - Sửa quy trình ghi phiên bản mã và chuỗi chặng.
   - Hỏi giảng viên một câu về `failure_restart`.
   - Muốn tối ưu thêm thì chỉ thử những khóa có lý do và đủ seed để vượt nhiễu, vì ở 2-3 một hiệu ứng 10 cờ cần khoảng 8–9 seed mỗi nhánh.

## Hiện trạng trong dự án

**Bốn mạng đang dùng** (README dòng 14–22; `docs/more-levels.md` Mục 11.9):

| Màn | Cấu hình | Lượt, seed | Y (seed 7 + 11, /200) | 10 seed × 20 (/200) | Đề (/20) |
|---|---|---|---|---|---|
| 1-1 | `configs/group-1-1-fast.yaml` | `runs/1-1/confirm/c1-e0-f1-g0-seed4` | 197 | 198 (thấp nhất 19) | 20 |
| 4-1 | `configs/group-4-1-fast.yaml` | `runs/4-1/tuning/fast-819k`, seed 1 | 196 | 197 (thấp nhất 19) | 19 |
| 2-3 | `configs/group-2-3-ro-fast.yaml` + `group-2-3-ro-fast-sharp-cont.yaml` | `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1` (chặng 2, nối từ `ro-batch2048-restart-1.84m-seed1`) | 191 | 195 (thấp nhất 18) | 18 |
| 8 màn | `group-8-levels.yaml` 0–4M, rồi `group-8-levels-old4m.yaml`, rồi `-final` | `runs/more-levels/eight-from-old-4m` | 1498/1600 | 1505/1600 | 152/160 |

**Giá trị chung của cả bốn mạng** (đọc trực tiếp từ các tệp cấu hình trên):
- Nature-CNN, frame_skip 4, frame_stack 4, ảnh 84 × 84, NOOP 30.
- Trọng số [1, 1, 2, 0, 0] cộng thưởng cờ 2,0. Cắt lượt sau 200 bước không tiến. Không chuẩn hóa phần thưởng.
- 10 epoch, clip 0,15, `target_kl` 0,03, `vf_coef` 0,5, `max_grad_norm` 0,5, `adam_eps` 1e-5, mini-batch 256 mẫu.
- **Khác nhau:**
  - 1-1, 4-1 và 2-3 dùng λ 0,95, luật KL và entropy giảm về 0,001.
  - Mạng 8 màn dùng λ 1,0, tốc độ học 2e-4 giảm tuyến tính và entropy 0,01 → 0,002.
  - 2-3 dùng `right_only`, 16 × 128, `failure_restart`. Chặng 2 dùng γ 0,95 với thưởng ×0,5 và β −0,004.

**Quy ước số** (theo bản giao việc chung).
- **Y** là số cờ /200 (seed 7 và seed 11, mỗi seed 100 lượt) ở checkpoint cuối. **Đề** là 20 lượt seed 2026. **10 seed** là seed 2026, 1–9, mỗi seed 20 lượt. **Gộp 380** là Y cộng tổng 10 seed trừ phần seed 7 của nó.
- **Nhiễu của một lượt chấm** (suy luận; công thức nhị thức với p ≈ 0,87): hiệu của hai lượt, mỗi bên 200 lượt chấm, có khoảng 95% là ±1,96·√(2·0,87·0,13/200)·200 ≈ ±13 cờ.
- **Nhiễu seed huấn luyện** (mới, tính trong kho bằng `seedsd.py`, xem phụ lục):
  - Gộp 10 nhóm cấu hình 2-3 có từ 2 lượt cùng cấu hình trở lên (24 lượt, 14 bậc tự do), độ lệch chuẩn trong nhóm là **10,3 cờ/200**. Con số này đã gồm phần nhị thức, và gồm cả phần lệch do máy ở hai nhóm có lượt laptop.
  - Ở 1-1, bốn seed của cấu hình nộp (192, 188, 197, 176) cho độ lệch chuẩn 9,0.
  - Sai số chuẩn ở 2-3: một lượt so với một lượt ≈ 14,6 cờ; 2 lượt so với 1 ≈ 12,6; 2 so với 2 ≈ 10,3; 3 so với 2 ≈ 9,4; 3 so với 3 ≈ 8,4.

**Luật gán kết luận** (dùng cho mọi bảng dưới):
- **Đã chứng minh:** hiệu > 2 sai số chuẩn (theo nhiễu seed ở trên), và cùng chiều ở mọi seed nếu có nhiều seed. Một số so sánh (F, B ở 1-1) có nhiều lượt nhưng chỉ một seed huấn luyện; kết luận của chúng chỉ áp dụng cho seed đó cùng màn đó.
- **Gợi ý:** cùng chiều và lớn hơn khoảng 1 sai số chuẩn, hoặc vượt nhiễu nhị thức nhưng chưa vượt nhiễu seed.
- **Không có tác dụng đo được:** hiệu < 1 sai số chuẩn.
- **Bằng chứng ngược:** ngược chiều với lý do chọn giá trị, lớn hơn 1 sai số chuẩn.
- **Chưa từng thử:** không có cặp lượt nào chỉ khác ở khóa đó.

**Điều mới so với tài liệu sẵn có:**
- Gom mọi khóa của mọi màn vào một bảng với cùng một luật kết luận.
- Ước lượng nhiễu seed gộp cho 2-3.
- Đo tỉ lệ cập nhật nằm ở trần tốc độ học cho 4-1, 2-3 và 8 màn.
- Kết quả chấm và chỗ hỏng của `impala-opt`.
- Kiểm tra lại các nhận định về lượt old4m.
- Chỉ ra rằng mini-batch luôn là 256 mẫu.
- Chỉ ra rằng `configs/nature_1_7m.yaml` có lẽ không chạy được với mã trên `main` (suy từ đọc mã, chưa chạy; Mục 7).
- Đối chiếu với `docs/reports/report-1-1.md` và `report-2-3.md` (cuối phần Nguồn). Các báo cáo màn khác (1-3, 1-4, 3-x, 5-x, 6-x, 7-1, 8-1) chưa đọc.

Phần lớn số của 1-1 đã có ở `docs/optimize-1-1.md` Mục 7 và 10. Báo cáo này dẫn lại chứ không phân tích lại.

## 1. Sổ cái: thuật toán PPO

**Kết luận.**
- Trong nhóm khóa PPO chỉ có hai khóa có bằng chứng chắc: entropy cuối lượt (F) và γ (tùy màn và bối cảnh).
- Các khóa đã đổi còn lại (λ, kích thước batch, trần tốc độ học, `cap_final`) đều chưa có tác dụng đo được.
- Nhóm khóa "lõi" (clip, epoch, `vf_coef`, `target_kl`, mini-batch) chưa từng đổi.

**Bằng chứng ngoài.**
- Schulman và cộng sự (2017), "Proximal Policy Optimization Algorithms", arXiv:1707.06347 (https://arxiv.org/abs/1707.06347), Bảng 5, đọc phụ lục A trong bản PDF. Atari dùng: horizon 128, tốc độ học 2,5e-4·α, 3 epoch, mini-batch 32 × 8, γ 0,99, λ 0,95, 8 actor, clip 0,1·α, hệ số VF 1, entropy 0,01, với α giảm tuyến tính từ 1 về 0.
- Cùng bài, Bảng 1 (MuJoCo, 7 môi trường × 3 seed). Điểm chuẩn hóa: clip 0,1 được 0,76, clip 0,2 được 0,82, clip 0,3 được 0,70. KL thích nghi được 0,68–0,74.
- Andrychowicz và cộng sự (2020), "What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study", arXiv:2006.05990v1 (https://arxiv.org/abs/2006.05990), các ô "Recommendation" ở Mục 3.1–3.8. Bài chỉ dùng 5 môi trường MuJoCo (Hopper, Walker2d, HalfCheetah, Ant, Humanoid), không có Atari. Các khuyến nghị:
  - clip bắt đầu từ 0,25 (Mục 3.1);
  - cắt gradient có thể giúp chút ít nhưng chỉ là thứ yếu (Mục 3.3);
  - GAE λ 0,9, không cắt mất mát giá trị (Mục 3.4);
  - đi qua dữ liệu nhiều lần (Mục 3.5);
  - γ là một trong các siêu tham số quan trọng nhất, cần chỉnh theo từng môi trường; nên thử frame skip (Mục 3.6);
  - Adam, tốc độ học 3e-4; giảm tốc độ học tuyến tính chỉ là thứ yếu (Mục 3.7);
  - không bộ điều chuẩn nào (kể cả entropy) giúp rõ, trừ HalfCheetah (Mục 3.8).
- Huang và cộng sự (2022), "The 37 Implementation Details of Proximal Policy Optimization", ICLR Blog Track, https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/, phần chi tiết lõi. Các điểm: `adam_eps` 1e-5 (mục 3), giảm tốc độ học tuyến tính (mục 4), chuẩn hóa lợi thế theo mini-batch (mục 7), cắt mất mát giá trị (mục 9), cắt gradient 0,5 (mục 11). Bài dẫn Andrychowicz rằng chuẩn hóa lợi thế "không ảnh hưởng nhiều" và cắt mất mát giá trị có thể làm hại.

**Bằng chứng trong kho.** Bảng dưới. "Nộp" ghi giá trị của 1-1 / 4-1 / 2-3 (chặng 1 → chặng 2) / 8 màn.

| Khóa | Nộp | Đã thử | Lượt, seed | Hiệu ứng ± nhiễu | Kết luận | Nguồn |
|---|---|---|---|---|---|---|
| `num_envs` × `num_steps` | 16×256 / 16×256 / 16×128 / 16×256 (0–4M: 8×512) | 8×512, 16×256, 16×128, 18×256, 14×256 | 1-1 D: 2 so 2 lượt, 1 seed (nửa đầu của thiết kế 2^(4−1), 4 lượt); 2-3: `best-seed1` so với `batch2048-seed1` | 1-1: +9 cờ (+0,045), lẫn với −AB; 2-3 1,23M: 133 → 141 (+8, một lượt mỗi bên, sai số chuẩn 14,6) | Không có tác dụng đo được; giữ vì nhanh | `docs/optimize-1-1.md` Mục 7; `runs/2-3/tuning/*/eval/` |
| `num_minibatches` | 16 / 16 / 8 / 16 | luôn đổi theo batch | – | mini-batch = 256 mẫu ở cả 100 lượt của nhóm (chỉ `baseline-s1` là 512) | Chưa từng thử | `distinct.md` (phụ lục) |
| `update_epochs` | 10 | 10 (thầy: 4, chỉ ở `baseline-s1`) | – | – | Chưa từng thử | `runs/1-1/baseline-s1/config.yaml` |
| `lr` (điểm bắt đầu) | 1,5e-4 (luật KL) / 2e-4 tuyến tính (8 màn) | 1,5e-4 tuyến tính, 2e-4 tuyến tính, 2,5e-4 | xem `lr_control` | – | – | – |
| `lr_control` bật/tắt (A) | bật / bật / bật / tắt | tắt (1,5e-4 tuyến tính) | 1-1: 2 so 2 lượt, 1 seed, lẫn với BD | +28 cờ (+0,14); A cùng D: +37 (seed 1), +55 (seed 2) | A riêng: gợi ý. A + D: đã chứng minh | `docs/optimize-1-1.md` Mục 7, 10 |
| `lr_control.lr_max` | 4e-4 / 6e-4 / 8e-4 / – | 4e-4, 6e-4, 8e-4, 1,8e-3, 3,06e-3 | 1-1 G: 4 so 4 lượt, seed 2; 4-1: 1 so 1 | 1-1: +8 cờ (+0,041), sai số chuẩn ≈ 10; 4-1: 166 → 196 (+30), nhưng tổng bước cũng đổi 614k → 819k | 1-1: không đo được. 4-1: gợi ý (gộp hai thay đổi). 8e-4 ở 2-3: chưa từng so | `docs/optimize-1-1.md` Mục 10, 16 |
| `lr_control.cap_final` | 0 | 0, 1e-4 | 1-1 E: 4 so 4 | −8 cờ (−0,039); dự đoán ghi trước là +0,04 | Không đo được (hơi ngược dự đoán) | `docs/optimize-1-1.md` Mục 10 |
| `kl_target`, `factor`, `lr_min` | 0,02, 1,5, 1e-5 | không đổi | – | – | Chưa từng thử | `distinct.md` |
| `anneal_lr` | true | false (chỉ hai lượt dò 6-4) | – | – | Chưa từng thử trên màn được chấm | `distinct.md` |
| `gamma` | 0,9 / 0,9 / 0,9 → 0,95 / 0,9 | 0,92, 0,95, 0,97 | xem bảng ở Mục 4 | 1-1 từ đầu (kèm thưởng ×0,3): −102; 2-1 học tiếp: +66 và +64; 2-3 học tiếp: +6 (0,95), 0 (0,97); 2-3 một chặng (0,92, kèm ×0,8 và cờ 1,6): 0 | Tùy bối cảnh: ngược ở 1-1; đã chứng minh ở 2-1; không đo được ở 2-3 | `docs/reports/report-2-1.md` Mục 4; `docs/optimize-1-1.md` Mục 7 |
| `gae_lambda` | 0,95 / 0,95 / 0,95 / 1,0 | 0,95, 1,0 | 1-1 C: 4 so 4 | +2 cờ (+0,009) | Không có tác dụng đo được | `docs/optimize-1-1.md` Mục 10 |
| `clip_coef` | 0,15 | 0,15 (thầy: 0,2, chỉ ở `baseline-s1`) | – | – | Chưa từng thử | `distinct.md` |
| `ent_coef` → `ent_coef_final` (F) | 0,01 → 0,001 / 0,01 → 0,001 / 0,01 → 0,001, rồi −0,004 / 0,01 → 0,002 | 0,01 cố định, → 0,001, → 0,002, → −0,004, → −0,005 | 1-1 F: 4 so 4, cùng seed 2 | +24 cờ (+0,119; sai số chuẩn ≈ 6,4 theo độ lệch 9,0); cả bốn lượt F1 (189–192) cao hơn cả bốn lượt F0 (151–183); entropy cuối 0,45 so với 0,62–0,68 | Đã chứng minh (1-1, 614k, seed 2) | `docs/optimize-1-1.md` Mục 10; `progress.csv` |
| Entropy âm cuối lượt (2-3) | chặng 2: −0,004 | −0,004, −0,005, lịch nhiều đoạn, Target-H | 2-3 một chặng: P1 (2 seed), e4, e5, P0 (1 seed mỗi lượt) | P1 188,5 so với P0 169 (+19,5, sai số chuẩn 12,6); e4/e5 180 so với 169 (+11, sai số chuẩn 14,6) | P1: gợi ý. e4/e5: không đo được | `runs/2-3/tuning/ro-one-stage-*` |
| `ent_schedule` taper so với `ent_control` (Target-H) | – | cả hai | 2-3 g92, Nature, mỗi bên 2 seed | taper 185/191 so với Target-H 172/184: +10 (sai số chuẩn 10,3) | Gợi ý yếu (khoảng 1 sai số chuẩn): taper ≥ Target-H | `runs/2-3/tuning/ro-g92-*` |
| `vf_coef` | 0,5 | 0,5 (thầy: 0,25, chỉ ở `baseline-s1`) | – | – | Chưa từng thử | `distinct.md` |
| `target_kl` | 0,03 | 0,03 (thầy: null) | – | – | Chưa từng thử | `distinct.md` |
| `max_grad_norm`, `adam_eps`, `norm_adv`, `clip_vloss` | 0,5, 1e-5, true, false | không đổi | – | – | Chưa từng thử | `distinct.md` |
| `per_level` (γ riêng từng màn) | – | chỉ có cấu hình `group-8-plus-2-1-per-level-gamma.yaml`, chưa chạy | – | – | Chưa từng thử | `configs/` |

**Kiểm tốc độ học có nằm ở trần không** (mới; tỉ lệ số lần cập nhật có `lr` ≥ 0,97 × trần, theo từng phần mười của lượt; trần = `lr_max`·(1 − bước/tổng bước)):

| Lượt | Ở trần, theo 10 đoạn | KL trung bình, theo 10 đoạn |
|---|---|---|
| 1-1 bản nộp (`confirm/c1-e0-f1-g0-seed4`, trần 4e-4) | 1,00 ở 8/10 đoạn, 0,80 ở 2 đoạn (đoạn 1 và 7) | 0,007 → 0,022 → 0,004 |
| 4-1 bản nộp (`fast-819k`, trần 6e-4) | 0,80 rồi 1,00 ở cả 9 đoạn sau | 0,010 → 0,023 → 0,005 |
| 2-3 `ro-one-stage-p1-2.46m-seed1` (trần 8e-4) | 0,96, 0,90, rồi 0,00 ở 6 đoạn, rồi 0,66, 0,99 | 0,019–0,022 tới 90% lượt, đoạn cuối 0,008 |
| 8 màn `impala-opt` (trần 4e-4; tính theo đoạn 0,5M) | 0,99 ở 0,5M đầu, 0,24 ở 0,5–1,0M, 0 từ 1,0M tới 9,0M; lần đầu chạm lại trần ở 9.150.464 | 0,018–0,022 tới 9,5M; 0,0067 ở 0,5M cuối |

**Suy luận.**
- Ở hai màn ngắn, luật KL chỉ có tác dụng như "đặt tốc độ học cao hơn". Lý do: KL nằm trong dải [0,0133; 0,03] nên luật không bao giờ chia tốc độ học, và trần thắng.
- Vì vậy kết quả A ở 1-1 không nói gì về giá trị `kl_target`. Muốn biết `kl_target` có quan trọng không thì phải thử ở chỗ luật thật sự điều khiển: 2-3 và nhiều màn.
- Trong `impala-opt`, tốc độ học do luật giữ chỉ khoảng 4–5e-5, tức khoảng 0,2 lần trần. Như vậy ở 8 màn, `lr_max` hầu như không có tác dụng giữa lượt. Thứ còn tác dụng là phần trần giảm về 0 ở 0,85M bước cuối.

**Chỗ còn trống.**
- Chưa có lượt nào đổi epoch, clip, `vf_coef`, `target_kl` hay `kl_target` một mình.
- Kết luận F mới có ở 1-1, chưa có ở 4-1 hay 2-3, nơi mọi lượt đều dùng F1.

## 2. Sổ cái: môi trường, phần thưởng, mẹo khi học

**Kết luận.**
- Cắt lượt 200 bước (so với 2000) có bằng chứng tốt nhất trong nhóm này (2-1, hai seed cùng chiều).
- `failure_restart` và `right_only` chỉ ở mức gợi ý.
- Trọng số và thưởng cờ luôn đổi cùng γ, nên không có bằng chứng riêng.
- Các khóa tiền xử lý ảnh chưa từng đổi.

**Bằng chứng ngoài.** Huang và cộng sự (2022), bài đã dẫn ở Mục 1, phần Atari mục 1–9:
- frame skip 4 với max của 2 khung cuối (mục 2);
- ảnh xám 84 × 84 (mục 5);
- chồng 4 khung (mục 7);
- 1–30 NOOP khi đặt lại (mục 1).

Bài ghi các chi tiết này theo Mnih và cộng sự (2015). Tôi chưa mở bài Mnih 2015. Andrychowicz (2020) Mục 3.6 khuyên "Try frame skip if possible", nhưng trên MuJoCo.

**Bằng chứng trong kho.**

| Khóa | Nộp | Đã thử | Lượt, seed | Hiệu ứng ± nhiễu | Kết luận | Nguồn |
|---|---|---|---|---|---|---|
| `actions` | simple / simple / right_only / simple | simple, right_only | 2-3 hai chặng, máy mới: right_only 3 seed so với simple 2 seed (thêm 1 lượt laptop) | 186,3 so với 176 (+10, sai số chuẩn 9,4); tính cả lượt laptop: so với 178,3 (+8, sai số chuẩn 8,4). Chặng 1 (1,84M, máy mới): 174,3 so với 163 (+11, sai số chuẩn 9,4) | Gợi ý yếu (khoảng 1 sai số chuẩn) | `rerun/explore/KET-QUA-2-3.md`; `runs/2-3/tuning/ro-batch2048-restart-1.84m-seed*` |
| `weights` | [1,1,2,0,0] (2-3 chặng 2: ×0,5) | ×0,3, ×0,5, ×0,8, [1,1,2,0,05,0,05] | luôn đổi cùng γ (giữ (1−γ)·lợi tức) | – | Chưa từng thử riêng | `distinct.md` |
| `flag_bonus` | 2,0 (2-3 chặng 2: 1,0) | 0,6, 1,0, 1,6, 2,0 | luôn đổi cùng trọng số | – | Chưa từng thử riêng | `distinct.md` |
| `max_no_progress_steps` | 200 | 200, 2000 | 2-1 học tiếp, 2 seed mỗi bên | 83 so với 18 (seed 1), 83 so với 64 (seed 2), gộp seed 7 và 11 | Gợi ý mạnh (một seed vượt xa nhiễu, seed kia khoảng 1,3 sai số chuẩn) | `docs/reports/report-2-1.md` Mục 4 |
| `normalize_reward` | false | false (thầy: true, chỉ ở `baseline-s1`) | – | – | Chưa từng thử | `distinct.md` |
| `failure_restart` bật/tắt | – / – / bật / – | bật, tắt | 2-3 1,23M, 1 lượt mỗi bên | 141 → 156 (+15, sai số chuẩn 14,6) | Gợi ý yếu (khoảng 1 sai số chuẩn) | `runs/2-3/tuning/batch2048-*seed1` |
| `failure_restart.*` (backup_every, min_age, max_uses, pool, prob, spares) | 16, 6, 4, 4, 0,5, 3 | biến thể r12 (24, 12, 8); biến thể của `impala-opt` (prob 0,35, pool 2, max_uses 3, spares 1) | r12: 1 lượt; `impala-opt`: nằm trong cả gói | r12: 186 so với B 183 (+3) | Không đo được; `max_age` 48 và `min_time` 100 chưa từng đổi | `runs/2-3/tuning/cont-gamma95sharp-r12-2.46m-seed1` |
| `pit_fall_claw` | – | bật (1-3, cùng γ 0,97) | 1 lượt | 0 so với 0 cờ | Không đo được | `runs/1-3/tuning/` |
| `frame_skip`, `frame_stack`, `size`, `noop_max` | 4, 4, 84, 30 | không đổi trên `main` | – | – | Chưa từng thử | `distinct.md` |

**Suy luận.**
- `evaluate.py` dựng môi trường chấm từ `cfg["env"]` lưu trong checkpoint (`mario_ppo/evaluate.py`, `load_model` và `run_episodes`). Vì vậy đổi frame_skip, frame_stack hay ảnh sẽ đổi cả lúc chấm.
- `max_steps` 3000 tính theo bước tác tử. frame_skip 2 vì vậy chỉ còn một nửa số khung hình trong mỗi lượt chấm.
- Thân mạng cố định ảnh 84 × 84 (`mario_ppo/model.py`: Nature 84 → 20 → 9 → 7; IMPALA `size = 84`). Đổi kích thước ảnh phải sửa mạng.

**Chỗ còn trống.**
- Chưa tách riêng trọng số và thưởng cờ khỏi γ.
- Lượt `failure_restart` duy nhất có đối chứng mới có một seed.

## 3. Sổ cái: mạng, chia bước giữa các màn, khóa cấp cao

**Kết luận.**
- IMPALA chỉ ở mức gợi ý ở 2-3.
- Việc chia bước theo tỉ lệ hỏng (`allocation`) chưa bao giờ có lượt đối chứng chia đều.
- Seed của bản nộp là seed được chọn tốt nhất, nên số nộp hơi cao hơn số kỳ vọng.

**Bằng chứng ngoài.** Không dùng. Phần IMPALA trên Procgen đã có ở `docs/config-review.md` Mục 3.

**Bằng chứng trong kho.**

| Khóa | Nộp | Đã thử | Lượt, seed | Hiệu ứng ± nhiễu | Kết luận | Nguồn |
|---|---|---|---|---|---|---|
| `model.arch` | nature (cả 4 mạng) | nature, impala | 2-3 hai chặng, máy mới, mỗi bên 2 seed; g92 Target-H, mỗi bên 2 seed | hai chặng: 187 so với 176 (+11, sai số chuẩn 10,3); g92: 190 so với 178 (+12), nhưng `lr_max` 4e-4 so với 8e-4, H* 0,185 so với 0,153 và `beta_min` cũng khác | Gợi ý yếu | `rerun/explore/KET-QUA-2-3.md`; `runs/2-3/tuning/*g92-targeth*` |
| `allocation.floor` | 0,04 (4–8M), rồi 0,06 | 0,03, 0,04, 0,05, 0,06 | không có cặp | – | Chưa từng thử có kiểm soát | `docs/more-levels.md` Mục 11.5, 11.9 |
| `allocation.cap` | 0,30 | 0,15, 0,30, 0,45 (0,35 chỉ có trong `configs/group-9-levels*.yaml`, chưa chạy) | không có cặp | ở lượt 8/8, trần chạm từ 7,25M: 5-2 ở trần 11% số cập nhật | Chưa từng thử có kiểm soát | `docs/more-levels.md` Mục 11.9 |
| `allocation.target` | 0,9 | 0,9, 0,95 | chỉ trong gói `impala-opt` | – | Chưa từng thử | `distinct.md` |
| `allocation` so với chia đều | bật | chưa có lượt chia đều | – | – | Chưa từng thử ("Không có lượt đối chứng cho cách chia bước", `docs/nhat-ky-trong-tu.md`, phần nhận xét lượt 8 màn) | – |
| `allocation.focus` | – | [3-1, 5-2] (lượt 9 màn) | 1 lượt | – | Chưa đo riêng | `docs/more-levels.md` Mục 8 |
| `seed` | 4 / 1 / 1 / 1 | 1-1: 2–5; 2-3: 1–3 | – | 1-1: 192, 188, 197, 176 (nộp 197; trung bình 188,3); 2-3 right_only: 191, 189, 179 (nộp 191; trung bình 186,3) | Thiên lệch chọn khoảng +5 tới +9 cờ ở số nộp | `runs/1-1/confirm`, `runs/2-3/tuning` |
| `total_steps` | 614.400 / 819.200 / 2.457.600 / 9.998.336 | 49k → 11,5M | 2-3 chặng 2 dài 3,07M so với 2,46M, 2 seed | +21 (seed 1), −22 (seed 2) | Không đo được | `runs/2-3/tuning/*3.07m*` |
| `device`, `torch_threads` | cuda, 6 | auto (laptop), 2 | – | chỉ ảnh hưởng tốc độ | – | – |

**Suy luận.**
- Cặp lượt chỉ khác `total_steps` không phải phép thử sạch về số bước, vì trần tốc độ học và lịch entropy giãn theo tổng bước.
- Ở 4-1, lượt 819k vừa dài hơn vừa có trần 6e-4. Khoảng +30 cờ vì vậy không tách được hai phần.

**Chỗ còn trống.** Chưa có lượt chia đều cho nhiều màn. Chưa có seed thứ hai cho bản nộp 4-1 hay cho lượt 8 màn nào.

## 4. So sánh có kiểm soát: bảng gộp

**Kết luận.** Trong 26 so sánh, 3 đạt "đã chứng minh" (dòng 1, 2, 7), 1 là "bằng chứng ngược" rõ (dòng 3). Các dòng còn lại là "gợi ý" hoặc nằm trong nhiễu.

**Bằng chứng ngoài.** Không dùng.

**Bằng chứng trong kho.** Mỗi dòng là một cặp, hoặc một nhóm, lượt chỉ khác ở các khóa ghi trong cột "Khác". Sai số chuẩn tính theo Mục "Hiện trạng".

| # | Màn, bước | Khác | Seed mỗi bên | Số (Y /200) | Hiệu | Kết luận |
|---|---|---|---|---|---|---|
| 1 | 1-1, 614k | F: entropy 0,01 cố định → 0,001 | 4 so 4 lượt, cùng seed 2 (thiết kế 2^(4−1)) | F1: 189, 189, 192, 189; F0: 163, 183, 167, 151 | +23,75 | Đã chứng minh |
| 2 | 1-1, 614k | A + D: luật KL (trần 4e-4) cùng 16 × 256 | 1 so 1, ở 2 seed | 122 → 159; 108 → 163 | +37, +55 | Đã chứng minh (gộp) |
| 3 | 1-1, 614k | B: γ 0,97 + thưởng ×0,3 | 2 so 2, cùng seed 1 | 29, 48 so với 122, 159 | −102 | Bằng chứng ngược |
| 4 | 1-1, 614k | C (λ), E (`cap_final`), G (`lr_max`), D (batch) | 4 so 4 | xem `docs/optimize-1-1.md` Mục 10 | +2, −8, +8, +9 | Không đo được |
| 5 | 4-1 | `lr_max` 4e-4 → 6e-4 và 614k → 819k | 1 so 1 | 166 → 196 | +30 | Gợi ý (gộp hai thay đổi) |
| 6 | 4-1 | chuyển giao từ 1-1 so với từ đầu (công thức cũ; lr và số bước cũng khác) | 1 so 1 | seed 7: 81 so với 96; đề: 17 so với 20 | −15 /100 | Gợi ý ngược cho chuyển giao |
| 7 | 2-1, học tiếp từ 6,30M | γ 0,9 → 0,97 | 2 so 2 | 83, 83 → 149, 147 | +66, +64 | Đã chứng minh (chỉ cho 2-1; các màn khác bị quên, `report-2-1.md` Mục 4) |
| 8 | 2-1, học tiếp | cắt 2000 → 200 | 2 so 2 | 18, 64 → 83, 83 | +65, +19 | Gợi ý mạnh |
| 9 | 2-3, 1,23M | 16×256 → 16×128 | 1 so 1 | 133 → 141 | +8 | Không đo được |
| 10 | 2-3, 1,23M | thêm `failure_restart` | 1 so 1 | 141 → 156 | +15 | Gợi ý yếu |
| 11 | 2-3 hai chặng, 2,46M | simple → right_only | 3 so 2 (máy mới) | 162, 190 → 191, 189, 179 | +10 | Gợi ý yếu |
| 12 | 2-3 hai chặng, 2,46M | Nature → IMPALA (mã có `model.py` chưa commit) | 2 so 2 | 162, 190 → 192, 182 | +11 | Gợi ý yếu |
| 13 | 2-3, 2,46M | hai chặng → một chặng (right_only, P1) | 3 so 2 | 191, 189, 179 → 195, 182 | +2 | Không đo được |
| 14 | 2-3, 2,46M | hai chặng → một chặng (simple) | 2 so 2 | 162, 190 → 186, 170 | +2 | Không đo được |
| 15 | 2-3 một chặng | entropy cuối 0,001 → lịch −0,004 (P1) | 2 so 1 | 169 → 195, 182 | +19,5 | Gợi ý |
| 16 | 2-3 một chặng | `ent_coef_final` 0,001 → −0,004 / −0,005 | 1 so 1 | 169 → 180 / 180 | +11 | Không đo được |
| 17 | 2-3 một chặng | γ 0,9 → 0,92 (kèm ×0,8, cờ 1,6) | 1 so 1 | 180 → 180 | 0 | Không đo được |
| 18 | 2-3 g92 | Target-H → taper | 2 so 2 | 172, 184 → 185, 191 | +10 | Gợi ý yếu (khoảng 1 sai số chuẩn) |
| 19 | 2-3 chặng 2 (laptop) | γ 0,9 → 0,95 + ×0,5 | 1 so 1 | 169 → 175 | +6 | Không đo được |
| 20 | 2-3 chặng 2 (laptop) | γ 0,9 → 0,97 + ×0,3 | 1 so 1 | 169 → 169 | 0 | Không đo được |
| 21 | 2-3 chặng 2 (laptop) | thêm β −0,004 vào γ 0,95 (B so với D8) | 1 so 1 | 175 → 183 | +8 | Không đo được |
| 22 | 2-3 chặng 2 | biến thể `failure_restart` r12 | 1 so 1 | 183 → 186 | +3 | Không đo được |
| 23 | 2-3 chặng 2 | 2,46M → 3,07M | 1 so 1, ở 2 seed | 162 → 183; 190 → 168 | +21, −22 | Không đo được |
| 24 | 2-3, cùng cấu hình | chạy lại (laptop, máy mới seed 1 và 2) | – | 183, 162, 190 | khoảng 28 | Mức nhiễu tham chiếu |
| 25 | 1-3, 819k | γ 0,97 + `pit_fall_claw` | 1 so 1 | 0 → 0 | 0 | Không đo được |
| 26 | 8 màn, 10M | gói `impala-opt` so với old4m (mọi khóa khác, xem Mục 6) | 1 so 1 | 1498 → 1472 /1600; số màn ≥ 0,8: 8 → 6 | −26; 1-4 −41 | Bằng chứng ngược (yếu) cho cả gói; không quy kết được |

**Suy luận.**
- Để phát hiện một hiệu ứng 10 cờ/200 ở 2-3 với khoảng 2 sai số chuẩn, cần khoảng n = 2·(2·10,3/10)² ≈ 8–9 seed mỗi nhánh. Với 2,46M bước mỗi seed và 350–480 bước/giây trên máy mới, hai nhánh tốn khoảng 42M bước, tức 24–33 giờ.
- Vì vậy ở 2-3, tối ưu thêm bằng siêu tham số không đáng chi phí: bản nộp đã ở 191/200 (Y) và 195/200 (10 seed).
- Dòng 23 và 24 cho thấy cùng một cấu hình có thể lệch 21–28 cờ. Một lượt đơn lẻ "hơn 15 cờ" vì vậy chưa nói lên điều gì.

**Chỗ còn trống.** Các dòng 9–23 phần lớn mới có 1–3 lượt mỗi bên. Dòng 26 không có seed thứ hai.

## 5. Khóa chưa từng đổi

**Kết luận.** Các khóa ở bảng dưới chưa bao giờ đổi trong một so sánh có kiểm soát. Theo tài liệu, chỉ epoch, `target_kl` và frame_skip là đáng thử. Các khóa còn lại hoặc ít nhạy, hoặc vướng luật.

**Bằng chứng ngoài và trong kho.** Ghi trong từng dòng của bảng.

**Suy luận.** Cột "Đáng thử?" là đánh giá của tôi, dựa trên độ nhạy theo tài liệu và chi phí ở Mục "Đề xuất".

| Khóa | Giá trị | Độ nhạy theo tài liệu | Đáng thử? |
|---|---|---|---|
| `clip_coef` | 0,15 | Trung bình: MuJoCo 0,1 / 0,2 / 0,3 cho 0,76 / 0,82 / 0,70 (Schulman 2017, Bảng 1); Atari dùng 0,1·α (Bảng 5); Andrychowicz khuyên bắt đầu từ 0,25 (Mục 3.1) | Thấp: tương tác với 10 epoch và `target_kl`; nên thử cùng epoch |
| `update_epochs` | 10 | Atari 3 (Schulman 2017, Bảng 5), 4 (Huang 2022); Andrychowicz chỉ khuyên "nhiều lần" (Mục 3.5). Trong kho: ở lượt 8 màn cũ `target_kl` dừng sớm 72% số lần cập nhật, trung bình còn 6,3 epoch (`docs/config-review.md`, Tóm tắt) | Có, chủ yếu để tăng tốc khi học nhiều màn |
| `target_kl` | 0,03 | Schulman 2017, Bảng 1: KL thích nghi 0,003–0,03 kém clip 0,2 trên MuJoCo | Có, cùng epoch |
| mini-batch (256 mẫu) | 256 | Andrychowicz Mục 3.5: cần chỉnh số mẫu mỗi vòng | Thấp |
| `vf_coef` | 0,5 | Atari dùng 1 (Schulman 2017, Bảng 5); thầy dùng 0,25; thân mạng dùng chung | Thấp |
| `max_grad_norm` | 0,5 | Có thể giúp chút ít, chỉ là thứ yếu (Andrychowicz, Mục 3.3) | Không |
| `adam_eps` | 1e-5 | Quan trọng để chép đúng mã gốc (Huang 2022, mục 3); không có số đo độ nhạy | Không |
| `norm_adv` | true | "Không ảnh hưởng nhiều" (Huang 2022, dẫn Andrychowicz) | Không |
| `clip_vloss` | false | Andrychowicz Mục 3.4 khuyên không cắt; khớp giá trị đang dùng | Không |
| `normalize_reward` | false | – (chưa mở nguồn) | Thấp; chỉ cần nếu tăng γ mạnh (`docs/config-review.md` Mục 3) |
| `kl_target`, `factor`, `lr_min` | 0,02, 1,5, 1e-5 | – (luật của nhóm, không có trong tài liệu đã mở) | Có, nhưng chỉ ở 2-3 hoặc nhiều màn (Mục 1) |
| `failure_restart.max_age`, `min_time` | 48, 100 | – | Thấp |
| `frame_skip` | 4 | Andrychowicz Mục 3.6 khuyên thử frame skip (MuJoCo); chuẩn Atari 4 (Huang 2022, mục 2) | Có lý do, nhưng vướng luật (Mục 7) và giới hạn 3000 bước |
| `frame_stack`, `size`, ảnh xám | 4, 84, xám | Chuẩn Atari (Huang 2022, mục 5 và 7) | Thấp; đổi `size` phải sửa mạng |

**Chỗ còn trống.** Chưa có nguồn nào đo độ nhạy của các khóa này trên Mario. Mọi nguồn đã mở đều là Atari hoặc MuJoCo.

## 6. Mạng 8 màn

**Kết luận.**
- `impala-opt` không hơn mạng 8/8 hiện có. Nó kém rõ ở 1-4 (−41 cờ/200) và kém ở 5-2 (−21).
- Nó hơn ở 3-1 (+13) và 5-1 (+9).
- Cơ chế luật KL chạy đúng như ghi trong tệp cấu hình, nhưng kết quả không tốt hơn.
- Mọi khóa đổi cùng lúc và mỗi bên chỉ có một seed, nên không quy kết được cho khóa nào.

**Khóa khác nhau giữa các lượt 8 màn** (đọc từ `config.yaml` của từng lượt; lượt nhiều chặng chỉ ghi chặng cuối):

| Khóa | `8-levels/from-scratch-10m` | `eight-from-scratch` | `eight-from-old-4m` (8/8) | `impala-opt-10m-seed1` |
|---|---|---|---|---|
| Điểm xuất phát | từ đầu | từ đầu, dừng ở 6,5M | checkpoint 4,0M của lượt bên trái | từ đầu |
| Tập màn | có 2-1 | có 1-4 | có 1-4 | có 1-4 |
| Mạng | Nature | Nature | Nature | IMPALA |
| Batch, mini-batch | 8×512, 16 | 16×256, 16 | 16×256, 16 (0–4M: 8×512) | 16×128, 8 |
| λ | 1,0 | 1,0 | 1,0 | 0,95 |
| Tốc độ học | 2e-4 tuyến tính | 2e-4 tuyến tính | 2e-4 tuyến tính | luật KL, trần 4e-4 |
| Entropy | 0,01 → 0,002 | 0,01 → 0,002 | 0,01 → 0,002 | lịch 0,01 → 0,001 tới 7,5M, rồi Target-H (H* 0,185) |
| `failure_restart` | không | không | không | prob 0,35, pool 2, max_uses 3, spares 1 |
| `allocation` floor / cap / target | 0,06 / 0,30 / 1,0 (từ 2M) | 0,03 / 0,45 / 0,9 | 0,04 rồi 0,06 / 0,30 / 0,9 | 0,06 / 0,30 / 0,95 |
| Máy | laptop CPU | laptop GPU | laptop GPU (khoảng 250 bước/giây) | máy mới (khoảng 447 bước/giây) |

**Kết quả chấm ở checkpoint cuối 9.998.336** (`runs/8-levels/impala-opt-10m-seed1/eval/`; `docs/more-levels.md` Mục 11.9):

| Màn | old4m Y | old4m đề | `impala-opt` Y | `impala-opt` đề | Hiệu Y |
|---|---|---|---|---|---|
| 1-1 | 197 | 20 | 200 | 19 | +3 |
| 1-4 | 193 | 19 | **152** | 17 | **−41** |
| 3-1 | 174 | 16 | 187 | 19 | +13 |
| 3-2 | 191 | 20 | 197 | 20 | +6 |
| 4-1 | 196 | 20 | 200 | 20 | +4 |
| 5-1 | 182 | 17 | 191 | 19 | +9 |
| 5-2 | 167 | 20 | **146** | **15** | −21 |
| 6-1 | 198 | 20 | 199 | 18 | +1 |
| Tổng | 1498 | 152 | 1472 | 147 | −26 |

**Bằng chứng ngoài.** Không dùng.

**Bằng chứng trong kho.**
- **1-4 hỏng ở đúng một chỗ khi chấm.** Mọi lượt hỏng dừng ở x = 2228–2232: seed 7 có 20/20 lượt hỏng ở đó, seed 11 có 28/28. Không lượt nào hết giờ.
- **Lúc học, 1-4 tụt thật chứ không phải do cách đếm.**
  - `flag_rate_<màn>` chỉ tính 100 lượt gần nhất bắt đầu từ đầu màn; lượt bắt đầu lại từ trạng thái lưu bị bỏ (`mario_ppo/train_joint.py`, đoạn ghi `recent[level]`).
  - Đếm thẳng trong `episodes.csv` (chỉ lượt từ đầu màn): 56/60 chạm cờ ở 5,2–5,3M, 36/40 ở 5,3–5,4M, rồi 23/70 ở 5,4–5,5M và 51/126 ở 5,5–5,6M.
  - Ở 5,4–5,5M, 37/47 lượt hỏng dừng ở x 2200–2299, đúng vùng hỏng khi chấm. Độ dài lượt vẫn 183–196 bước, nên không phải hết giờ.
  - Tới 8,0–8,1M còn 74/94, tới 9,9M còn 85/110.
- **Cách chia bước phản ứng đúng nhưng không kéo lại được hết.** Phần bước của 1-4 tăng từ 0,09 lên 0,24–0,28 ngay sau đó (`allocation.csv`).
- **Lượt chạy liền một mạch:** không có chỗ nối, bước tăng đều 2.048 mỗi dòng. Không có mốc cấu hình nào ở 5,4M (lịch entropy tuyến tính tới 7,5M).
- **5-2 hỏng ở chỗ mới.** 23/200 lượt hỏng ở x 2000–2099 và 21/200 ở x 800–1099. Mạng 8/8 hỏng chủ yếu ở x 1800–1999 (16/33 lượt hỏng), và không có lượt hỏng nào ở x 2000–2099.
- **3-1 khá hơn ở vùng cuối.** Số lượt hỏng ở x 2900–3099 giảm từ 19/200 (mạng 8/8) xuống 6/200.
- **KL và tốc độ học.**
  - Ở `impala-opt`, KL trung bình mỗi đoạn 0,5M nằm ở 0,018–0,022 cho tới 9,5M, rồi còn 0,0067 ở đoạn cuối. Trần tốc độ học chạm lần đầu ở 9.150.464.
  - Ở old4m, KL là 0,0188 (đoạn tới 8,0M), 0,0148 (tới 8,5M), 0,0102 (tới 9,0M), 0,0058 (tới 9,5M), 0,0017 (tới 10M).
  - Ở `8-levels/from-scratch-10m`, KL bắt đầu giảm từ khoảng 8M.

**Kiểm lại các nhận định về lượt old4m** (từ đề xuất cấu hình 8 màn mà điều phối viên chuyển lại; tính từ `runs/more-levels/eight-from-old-4m/progress.csv` và `eval/`):

| Nhận định | Số đo | Đánh giá |
|---|---|---|
| explained variance 0,520 ở 7M | trung bình 6,8–7,2M là 0,740; 0,42 là giá trị nhỏ nhất của một dòng (bước 6.860.800); 20/1464 dòng dưới 0,55 | Không khớp nếu hiểu là mức điển hình. Suy luận: con số 0,52 có ở `docs/reports/report-1-1.md` dòng 188, nhưng là của phép thử 14 màn `probe1-gamma97` ngay sau khi đổi γ, không phải của old4m |
| approx_kl 0,022 → 0,0119 (8,5M) | 0,0127 trung bình ±0,1M quanh 8,5M | Khớp |
| approx_kl 0,0000 ở 9,5–10M | 0,0038 quanh 9,5M; 0,0006 quanh 9,9M; một số dòng ghi 0 | Phóng đại |
| 73% lượt chết ở 3-1 nằm ở x 2900–3000 | 19/26 lượt hỏng (seed 7 và 11) ở x 2900–3099 = 73% | Khớp (khi tính tới 3099) |
| `lr_control` giữ KL 0,02 trong 90% lượt | `impala-opt`: KL 0,018–0,019 tới 9,5M; trần chặn từ 9,15M | Khớp |

**Suy luận.**
- Sau 7,5M, Target-H giữ entropy ở 0,17–0,21. β trung bình mỗi đoạn 0,5M đi từ −0,0014 tới +0,0009. Hiệu ứng đo được không lớn: tỉ lệ chạm cờ lúc học của 1-4 lên từ 0,39 tới 0,75 trong đoạn này, của 5-2 từ 0,54 tới 0,69. Không biết phần nào do Target-H, phần nào do bước thêm.
- Hai giả thuyết trong đầu tệp cấu hình chưa được ủng hộ: "IMPALA giảm xung đột" (1-4 tụt) và "failure_restart phá thế kẹt 5-2" (5-2 kém hơn).

**Chỗ còn trống.**
- Vì sao 1-4 tụt ở 5,44M, và Mario chết vì gì ở x ≈ 2228 (`episodes.csv` không ghi lý do chết).
- Checkpoint của `impala-opt` chưa có trên Windows (chỉ có `eval/`, `progress.csv`, `allocation.csv`, `episodes.csv`).
- Chưa có seed thứ hai cho lượt 8 màn nào.

## 7. Yếu tố gây nhiễu và kiểm luật

**Kết luận.** Nhiều so sánh trong kho đi qua máy, phiên bản mã hoặc chuỗi chặng khác nhau. Một số lượt không đủ hồ sơ để tái tạo theo đúng Quy định 3.5.4.

**Bằng chứng ngoài.** Không dùng.

**Bằng chứng trong kho.**
- **Máy.** Laptop (Ryzen 5 4600H, GTX 1650 Ti; nhiều lượt cũ chạy torch trên CPU, `device: auto`) và máy mới (RTX 5060 Ti, WSL, từ 05/12/2026). Cùng cấu hình, cùng seed nhưng khác máy thì không phải cùng một lượt: 2-3 laptop 183, máy mới seed 1 được 162.
- **Phiên bản mã** (`code-version*.txt`):
  - `468dcc4` có sửa chưa commit: 1-1, 4-1 và đầu 2-3.
  - `6af3b8d`, `7fb29d9` (có sửa chưa commit).
  - `c744806`: các lượt chạy lại trên máy mới; IMPALA ở đây nhờ phần sửa `model.py` chưa commit.
  - `0f2b4d1`: 2-3 một chặng.
  - `c61f4e5` (có sửa chưa commit): nhiều màn.
  - `1b0df0d`: 2-1.
  - Lượt g92 và `impala-opt` **không có** `code-version.txt`.
- **Hồ sơ chặng.** `config.yaml` của lượt nhiều chặng chỉ ghi chặng cuối. Ví dụ `eight-from-old-4m/config.yaml` ghi floor 0,06, trong khi 4,0–8,0M dùng 0,04. `group-8-levels-old4m-final.yaml` ghi `resume: null` dù lượt thật nối tiếp; đường tái tạo nằm ở `docs/more-levels.md` Mục 11.9.
- **Số bước.** Mỗi màn có ngân sách khác nhau (614k tới 10M). Số "ở cùng bước" chỉ so được trong cùng màn.
- **Chọn checkpoint.** Bản nộp 1-1 là seed tốt nhất trong 4, bản nộp 2-3 là seed tốt nhất trong 3.
- **Thư mục `rerun/`** (chưa theo dõi trong git) trùng với một phần `runs/2-3/tuning`. Bảng ánh xạ ở phụ lục.
- **Kết quả từ nhánh LTD** (`docs/results/*.json`, `configs/nature_1_7m.yaml`, commit 42b11d3) do mã khác sinh ra. Chính commit ghi: "The results were produced by LTD's code, not by the code on main".
  - `nature_1_7m.yaml` có `model.channels` và `model.hidden_size`. `ActorCritic.__init__` trên `main` chỉ nhận `n_actions, in_channels, arch` (`mario_ppo/model.py` dòng 55), mà `train.py` dòng 86 truyền `**cfg_dict["model"]`. Suy luận từ đọc mã (chưa chạy): cấu hình này sẽ báo `TypeError` trên `main`.
  - frame_skip 2 trong tệp đó vì vậy không phải một lần thử trên mã của nhóm.

**Kiểm luật** (theo `de-bai.md` 3.4 và 3.5):

| Thay đổi | Phân loại | Ghi chú |
|---|---|---|
| Mọi siêu tham số PPO ở Mục 1, kể cả luật KL, lịch entropy, Target-H | Được phép | 3.4 gạch 1 |
| Trọng số, thưởng cờ, cắt lượt, `pit_fall_claw` | Được phép | 3.4 gạch 2; chỉ chạy trong `if not eval_mode` |
| `failure_restart` (bắt đầu lượt học từ trạng thái giả lập đã lưu trước chỗ chết) | Được phép nhưng mơ hồ | Không có trong danh sách 3.4. Gần nhất là "curriculum" hoặc "mẹo huấn luyện". Bản nộp 2-3 dùng nó. Nên hỏi giảng viên: "Nạp lại trạng thái trò chơi đã lưu khi huấn luyện (không khi chấm) có được không?" |
| `allocation` (chia bước giữa các màn) | Được phép | 3.4 gạch 5 (curriculum) |
| IMPALA-CNN | Được phép | 3.4 gạch 3 |
| `right_only` | Được phép | 3.4 gạch 4 |
| frame_skip, frame_stack, kích thước ảnh | Được phép nhưng mơ hồ | Giá trị đi theo checkpoint vào lúc chấm, nên đổi chúng là đổi điều kiện chấm, dù không sửa mã `eval_mode`. Nên hỏi giảng viên trước khi thử |
| Chọn hành động xác suất cao nhất khi chấm | Không được phép | `evaluate.py` lấy mẫu và không được sửa (3.5.1) |
| Nộp mạng từ lượt thiếu `code-version.txt` | Rủi ro với 3.5.4 | Áp dụng cho g92 và `impala-opt` nếu định nộp |

**Suy luận.** So sánh nào gộp lượt của hai máy (nhóm simple hai chặng khi tính cả lượt laptop, dòng 24 ở Mục 4, và hai nhóm trong ước lượng nhiễu seed) có thêm một nguồn lệch chưa đo riêng. Vì vậy các kết luận "gợi ý" ở 2-3 có thể còn yếu hơn.

**Chỗ còn trống.** Chưa hỏi giảng viên về `failure_restart` và tiền xử lý. Mới có một cặp cùng seed, cùng cấu hình trên hai máy (2-3 seed 1: 183 ở laptop, 162 ở máy mới; khác cả phiên bản mã). Một cặp không đủ để tách phần lệch do máy khỏi phần ngẫu nhiên.

## Đề xuất, xếp theo lợi ích trên chi phí

Mọi lượt chạy dưới đây cần Dũng duyệt trước. Máy WSL đang chạy một lượt 10M, nên chưa có lượt mới nào chạy được ngay. Thời gian ước theo tốc độ đo trên máy mới: 2-3 một màn 350–480 bước/giây; 8 màn `impala-opt` 447 bước/giây (10M ≈ 6,2 giờ); chấm 8 màn × 220 lượt mất khoảng 15–25 phút.

| # | Đề xuất | Lợi ích kỳ vọng | Chi phí (bước, giờ) | Luật | Cách thử | Độ tin |
|---|---|---|---|---|---|---|
| 1 | Giữ nguyên ba bản nộp và mạng 8/8 | Không mất gì; mọi hướng mới đều nằm trong nhiễu (Mục 4) hoặc kém hơn (Mục 6) | 0 | – | – | Cao |
| 2 | Ghi `code-version.txt` và đủ chuỗi cấu hình mọi chặng cho g92, `impala-opt` và mọi lượt sau | Đáp ứng 3.5.4; so sánh sau này đáng tin hơn | 0 bước, khoảng 15 phút người | 3.5.4 | Thêm tệp ghi commit cho các lượt trên; đối chiếu với `experiments/check_rules.sh` | Cao |
| 3 | Hỏi giảng viên về `failure_restart` | Gỡ rủi ro luật cho bản nộp 2-3 | 0 | Mơ hồ (Mục 7) | Một câu hỏi bằng thư | Cao |
| 4 | Chấm 1-4 ở checkpoint 5,0M và 6,0M của `impala-opt` (100 lượt seed 7, quay video lượt hỏng), khi máy WSL rảnh | Biết Mario chết vì gì ở x ≈ 2228 (đếm trong `episodes.csv` ở Mục 6 đã cho chỗ và lúc, chưa cho lý do); quyết định có đáng lặp lại gói này không | 0 bước học; khoảng 5 phút chấm | Được phép (chẩn đoán, không đổi bản nộp) | So chỗ chết và lý do trước và sau 5,44M | Trung bình |
| 5 | 4 epoch so với 10 epoch (giữ `target_kl` 0,03) ở 1-1, 614k | Học nhiều màn nhanh hơn nếu không mất số chấm | 6 × 614k = 3,7M bước, khoảng 2,5–5 giờ (1-1 chưa đo tốc độ trên máy mới) | Được phép | Giữ cấu hình nộp, 3 seed mỗi bên, đo Y. Giữ 4 epoch nếu trung bình không thấp hơn 10 cờ và thời gian giảm ≥ 30%. Phát hiện được khoảng ≥ 15 cờ | Thấp tới trung bình |
| 6 | `kl_target` 0,01 / 0,02 / 0,03 ở 2-3 một chặng (chỗ luật thật sự điều khiển) | Biết khóa đang thật sự đặt tốc độ học có quan trọng không | 3 × 2 × 2,46M = 14,7M bước, khoảng 9–12 giờ | Được phép | Giữ cấu hình P1, 2 seed mỗi mức; chỉ phát hiện được hiệu ≥ 21 cờ | Thấp |
| 7 | Lượt 8 màn kiểm soát trên máy mới: công thức old4m từ đầu, rồi đổi đúng một khóa (ví dụ IMPALA) | Tách xem phần nào của gói `impala-opt` làm hại 1-4 và 5-2 | 2 × 10M ≈ 12 giờ mỗi seed; cần ≥ 2 seed mỗi bên (≈ 25 giờ) mới đọc được | Được phép | Giữ nguyên mọi khóa khác; đo số màn ≥ 0,8 và Y từng màn | Thấp |
| 8 | Thêm seed cho các hướng 2-3 (right_only, IMPALA, một chặng) | Kết luận chắc hơn về hiệu 10 cờ | khoảng 8–9 seed mỗi nhánh, khoảng 42M bước, 24–33 giờ | Được phép | – | Không nên: bản nộp đã 191/195 |
| 9 | Đổi frame_skip hoặc kích thước ảnh | Chưa biết; tài liệu MuJoCo khuyên thử frame skip | ≥ 2 × 2 × 614k bước, cộng sửa mạng nếu đổi ảnh | Mơ hồ (Mục 7) | Chỉ sau khi hỏi giảng viên; xem các báo cáo khác trong thư mục này về tiền xử lý | Thấp |

## Điều chưa biết

- Độ lệch seed của lượt 8 màn: chưa lượt 8 màn nào có seed thứ hai.
- Hiệu ứng riêng của epoch, clip, `vf_coef`, `target_kl`, `kl_target`, mini-batch: chưa có lượt nào.
- F (entropy cuối 0,001) có giúp ở 4-1 và 2-3 không: mọi lượt ở hai màn này đều dùng F1.
- Vì sao 1-4 của `impala-opt` tụt ở 5,44M, và vì sao 5-2 hỏng ở x ≈ 2055, chỗ mạng 8/8 không hỏng.
- Phần lợi của `allocation` so với chia đều: chưa có lượt đối chứng.
- Phần lợi của γ 0,97 ở 2-1 có còn khi học chung 8 màn không: phép thử 14 màn (`probe1-gamma97`) lẫn bốn yếu tố (`report-2-1.md` Mục 4).
- Giảng viên có chấp nhận `failure_restart` và việc đổi tiền xử lý qua cấu hình không.

## Nguồn

**Ngoài kho** (mở ngày 16/12/2026):
- Schulman, Wolski, Dhariwal, Radford, Klimov (2017). "Proximal Policy Optimization Algorithms". arXiv:1707.06347, https://arxiv.org/abs/1707.06347 (đọc bản PDF https://arxiv.org/pdf/1707.06347). Đọc Bảng 1 (so sánh các hàm mục tiêu trên MuJoCo) và Bảng 3–5 (Phụ lục A) qua lớp chữ của bản PDF.
- Andrychowicz và cộng sự (2020). "What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study". arXiv:2006.05990v1, https://arxiv.org/abs/2006.05990 (đọc bản PDF https://arxiv.org/pdf/2006.05990; Google Research, Brain Team). Đọc Tóm tắt, Mục 2 (môi trường) và các ô "Recommendation" của Mục 3.1–3.8 qua lớp chữ của bản PDF.
- Huang và cộng sự (2022). "The 37 Implementation Details of Proximal Policy Optimization". ICLR Blog Track. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/. Đọc phần chi tiết lõi (mục 3, 4, 7, 9, 11) và phần Atari (mục 1–9).
- Chưa mở: Mnih và cộng sự (2015) và Engstrom và cộng sự (2020). Hai bài chỉ được dẫn qua Huang (2022).

**Trong kho:**
- `de-bai.md` 3.4, 3.5, 4.
- `README.md` dòng 14–22.
- `configs/*.yaml`; `runs/**/config.yaml`, `progress.csv`, `allocation.csv`, `eval/*.json`; `runs/eval-seeds/*`; `rerun/explore/KET-QUA-2-3.md`.
- `docs/optimize-1-1.md` Mục 7, 10, 12, 16, 32, 33.
- `docs/config-review.md` Tóm tắt, Mục 3, 4, 7.
- `docs/config-math.md` Mục 2, 5, 7.
- `docs/more-levels.md` Mục 8.1, 10.9, 11.5, 11.9.
- `docs/nhat-ky-trong-tu.md` (bảng số chấm lượt 8 màn).
- `docs/reports/report-2-1.md` Mục 1, 4; `docs/reports/report-4-1.md` Mục 1, 2.
- `mario_ppo/model.py` dòng 55–62; `mario_ppo/train.py` dòng 86; `mario_ppo/train_joint.py` dòng 39–43, 344, 367; `mario_ppo/evaluate.py` (`load_model`, `run_episodes`).

**Chỗ báo cáo này trái hoặc bổ sung tài liệu cũ:**
- `docs/config-math.md` Mục 5 ("đặt `ent_coef_final: 0` sẽ gần như không đổi gì"; "entropy còn lại không do hệ số entropy"). F trên 1-1 cho +0,119 và hạ entropy cuối từ 0,62–0,68 xuống 0,45, nên phần nhận định chung bị lật một phần. Riêng khoảng 0,002 → 0 thì chưa thử.
- `docs/config-math.md` Mục 2 và 7 ("giữ 8 × 512"). Nhóm đã đổi sang 16 × 256 rồi 16 × 128. D đo được +0,045 (không đo được), nên nhận định "không ít nhiễu hơn" vẫn đứng, nhưng việc đổi cũng không gây hại.
- `docs/config-review.md` Mục 7: "Đặt `update_epochs` 4–6" và "hạ `cap` xuống khoảng 0,2". Chưa từng thử.
- `docs/config-review.md` Tóm tắt ("Không đổi sang IMPALA-CNN khi còn chạy trên CPU"). Nhận định có điều kiện. Trên GPU, IMPALA cho +11 ở 2-3 (gợi ý yếu) và nằm trong gói 8 màn kém hơn.
- `docs/optimize-1-1.md` Mục 5: dự đoán E +0,04 (đo −0,039) và F +0,025 (đo +0,119). Mục 10 đã ghi lại; ở đây chỉ dẫn.
- Đầu `configs/group-8-levels-impala-opt.yaml` ghi "khắc phục 5 nút thắt". Kết quả chấm không ủng hộ điều này ở 1-4 và 5-2 (Mục 6).
- `docs/config-review.md` Mục 3, dòng về `gae_lambda`: "Giữ nếu giữ γ" (λ 1,0). Nhóm sau đó dùng λ 0,95 với γ 0,9 ở cả ba màn. C đo được +0,009, nên cả lời khuyên lẫn việc đổi đều không có số đo ủng hộ.
- `docs/config-review.md` Mục 4 và 7 đề xuất thí nghiệm γ. Thí nghiệm đã chạy: ở 2-1 (học tiếp), γ 0,97 cho +66 và +64 (đã chứng minh); ở 1-1 (từ đầu, kèm thưởng ×0,3) cho −102 (ngược). Kết luận về γ vì vậy phụ thuộc màn và điểm xuất phát.
- `docs/reports/report-2-3.md` dòng 271: "phần lợi của nhánh γ 0,95 chủ yếu đến từ γ". Bản thân báo cáo ghi hiệu này chưa có ý nghĩa thống kê (z ≈ 0,9, dòng 269); ở đây nó là "không đo được" (+6, một lượt mỗi bên). Câu quy kết nên kèm điều kiện. Các so sánh còn lại trong `report-2-3.md` (lượt B z ≈ 1,3–1,4, r12 "trong độ nhiễu", năm mạng "không tách được") khớp với báo cáo này.
- `docs/reports/report-1-1.md` dòng 113: "γ 0,97 làm 1-1 học chậm hẳn". Hai lượt này đổi cả γ lẫn thưởng ×0,3 (dòng 49–50 của cùng báo cáo), nên không quy được riêng cho γ.
- Bản giao việc ghi 1-1 là "198/200 trên seed 7 + 11". README ghi Y = 197/200 và 10 seed = 198/200.

## Phụ lục: script và tệp trung gian

Mọi script nằm ngoài kho, trong thư mục nháp của phiên:
- `C:\Users\dungbt06\AppData\Local\Temp\claude\s\975750620292\scratchpad\agent-A\ledger.py`: đọc mọi `config.yaml` trong `runs/` và `rerun/` (102 lượt, 66 khóa), `progress.csv`, `code-version*.txt`, các tệp chấm chuẩn và bộ 10 seed (ghép theo trường `checkpoint`); tính Y, đề, 10 seed, gộp 380 ở bước cuối. Chạy: `.venv/Scripts/python.exe -I ledger.py <kho> <thư mục ra>`.
- Ra: `ledger.json`, `distinct.md` (giá trị khác nhau của từng khóa và lượt dùng nó), `runs.md` (mỗi lượt một dòng), `pairs.md` (các cặp lượt khác nhau ≤ 3 khóa, bỏ qua `run_dir`, `seed`, `resume`, `eval_*`, `video`, `stop_at_step`, `checkpoint_every`).
- `seg.py`: trung bình theo đoạn 0,5M hoặc 1M của `progress.csv` (dùng cho Mục 1 và 6).
- `seedsd.py`: độ lệch seed gộp của 2-3 (10,3 cờ/200, 14 bậc tự do). Mười nhóm cùng cấu hình:
  - simple hai chặng: `cont-gamma95sharp-2.46m-seed1` (laptop) 183, `rerun-cont-gamma95sharp-2.46m-seed1` 162, `cont-gamma95sharp-2.46m-seed2` 190;
  - right_only hai chặng: `rerun/explore/ro-s1..s3-stage2` 191, 189, 179;
  - IMPALA hai chặng: `rerun/explore/impala-s1..s2-stage2` 192, 182;
  - simple một chặng: `batch2048-restart-2.46m-seed1..2` 186, 170;
  - right_only một chặng P1: 195, 182;
  - g92 taper: 185, 191; g92 Target-H Nature: 172, 184; g92 Target-H IMPALA: 192, 188;
  - chặng 1 simple 1,84M: `batch2048-restart-1.84m-seed1` (laptop) 167, `rerun-batch2048-restart-1.84m-seed1` 150, `batch2048-restart-1.84m-seed2` 176;
  - chặng 1 right_only 1,84M: 182, 180, 161.
  - Ghi chú: `batch2048-restart-1.84m-seed2` trùng với `rerun/fix/C2-stage1` (cùng `progress.csv`), chạy trên máy mới.
- Các phép tính một lần (tỉ lệ ở trần tốc độ học, chỗ hỏng theo x, kiểm nhận định old4m) chạy bằng Python ngắn trên cùng các tệp. Số in trong báo cáo đã đối chiếu trực tiếp với tệp JSON gốc ở vài ô: 2-3 P1 seed 1 (96 + 99 = 195); 1-1 seed 4 (seed 7: 98); `impala-opt` 1-4 (80 + 72).
- **Ánh xạ thư mục `rerun/` (WSL) sang `runs/`:**
  - `rerun/explore/ro-s1-stage2` → `runs/2-3/tuning/ro-cont-gamma95sharp-2.46m-seed1`
  - `rerun/explore/ro-s1` → `ro-batch2048-restart-1.84m-seed1`
  - `rerun/explore/impala-s1-stage2` → `impala-cont-gamma95sharp-2.46m-seed1`
  - `rerun/fix/C2-std` → `cont-gamma95sharp-2.46m-seed2`
  - `runs/1-1/lan-1` → `runs/1-1/run-1`
