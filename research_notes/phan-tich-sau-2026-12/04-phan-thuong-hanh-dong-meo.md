# Bài toán mà tác tử thật sự tối ưu: phần thưởng, cắt lượt, điểm xuất phát, NOOP và tập hành động

16/12/2026. Đã đọc `mario_ppo/env.py`, `mario_ppo/wrappers.py`, `mario_ppo/train_joint.py`, `mario_ppo/evaluate.py`, mã nguồn `mo_gymnasium/envs/mario/mario.py` (bản 1.3.2 trong `.venv`), `gym_super_mario_bros/actions.py` (7.4.0), các cấu hình trong `configs/`, `episodes.csv`, `progress.csv`, `allocation.csv` và tệp chấm của các lượt 2-3 và 8 màn, cùng các tài liệu nêu dưới đây. Không huấn luyện, không chấm, không chạy trình giả lập. Mọi số mới do các script phân tích nhỏ đọc log có sẵn (để ở thư mục nháp, không đưa vào kho).

**Lưu ý về bản tóm tắt chung.** Bản tóm tắt nói lượt `impala-opt-10m-seed1` đang chạy. Bản chép trong kho Windows (`runs/8-levels/impala-opt-10m-seed1/`, chưa commit) đã xong: dòng cuối `progress.csv` ở bước 9.998.336, có 24 tệp chấm trong `eval/`. Mình chỉ đọc bản chép này, không đụng `~/PPO-Mario-wsl`.

## Tóm tắt

1. **Phần thưởng của nhóm không phải định hình theo thế năng (potential-based), và không nên đổi sang dạng đó.** Với Φ = x/30 và Φ ở trạng thái cuối bằng 0, mục tiêu chỉ còn là γ^T·thưởng cờ. Với γ 0,9 và T khoảng 270 bước, γ^T ≈ 4·10⁻¹³, tức không thấy được gì. Thưởng Δx dày cùng γ 0,9 chính là lý do các màn học được trong 1–2M bước. Nên sửa có chọn lọc ở những chỗ mục tiêu "đi nhanh sang phải" lệch với "chạm cờ" (suy luận, Mục 1).
2. **Critic thật ra chỉ cần biết hai điều: tốc độ và cái chết trong khoảng 10–20 bước tới.** Lợi tức chưa chiết khấu của lượt chạm cờ là 74–118, của lượt chết là 51–68 (tức 48–69% lượt thắng; riêng 1-4 là 88%). Nhưng đích của critic với γ 0,9 chỉ khoảng 3,5–3,9 khi chạy. Một cái chết làm mất khoảng 5,6, trong đó khoảng 70% là phần x tương lai bị mất, chỉ 30% là phạt chết (số đo, Mục 1).
3. **Với γ 0,9, mục tiêu huấn luyện ghét chờ đợi hơn ghét rủi ro.** Ngưỡng hòa vốn: đứng chờ 5 bước tốn ngang một rủi ro chết 29%. Với γ 0,95 và thưởng ×0,5, ngưỡng này còn 19%; với γ 0,97 và thưởng ×0,3 còn 12%.
   - Điều này **không** giải thích được 1-4. Ở đó mạng đi một đường cố định, và pha của Bowser quyết định. Ở pha xấu, rủi ro gần bằng 1, nên mô hình nói chờ luôn có lợi hơn. Lỗi nằm ở chỗ chính sách không phân biệt được pha.
   - Ở 5-2 (Búa Bro), lượt hỏng chỉ khóa theo pha một phần. Ở đó, mô hình là giả thuyết dùng được nhưng chưa kiểm (suy luận, Mục 1 và 4).
4. **Lượt chấm hỏng ở 1-4 và 5-2 của mạng IMPALA mới bị khóa theo số NOOP.** Ở 1-4, cả 48/200 lượt hỏng rơi vào đúng 7 giá trị NOOP (3, 4, 6, 13, 18, 20, 22), mỗi giá trị hỏng 100%. Tất cả chết ở x 2.228–2.232, ngay trước rìu, sau đúng 187 bước; lượt thắng dài 188 bước (trung vị). 24 giá trị còn lại không hỏng lượt nào (hoán vị, p ≈ 0,0002). Tỉ lệ chết ở Bowser lúc học, 0,24, khớp với tỉ lệ pha xấu 7/31 = 0,23. Seed 2026 của đề có đúng 3 giá trị xấu, nên được 17/20. Ở 5-2, 36/54 lượt hỏng rơi vào 5 giá trị. Như vậy NOOP ngẫu nhiên lúc học **phủ đủ** 31 điểm xuất phát mà vẫn **không đủ** để chính sách hết đi theo một lộ trình cố định (số đo, Mục 4).
5. **`failure_restart` có ba cách hỏng đo được.**
   - Ở Bowser (1-4), điểm bắt đầu lại nằm sau lúc đã chắc chết: 1.393 lần dùng ở 5–8M (1.966 lần tới 10M), chạm cờ 0–2%, mỗi lượt dài khoảng 6,6 bước.
   - Lượt bắt đầu lại không cho tỉ lệ qua cao hơn ở hố 5-2 (x 2.400). Ở 2,0–3,0M, hai loại lượt qua hố số lần như nhau (6 và 6). Ở 3,0–3,5M, lượt từ đầu màn qua 0,59, lượt bắt đầu lại chỉ 0,30. Không tách được vai trò của bắt đầu lại.
   - Phép chia bước của `allocation` cho màn khó ít hơn mục tiêu 7–13%. Dự đoán theo độ dài lượt khớp với số thật tới 0,03 ở 1-4 và 5-2, tới 0,07 ở mọi màn.

   Lần chuyển cửa sổ bắt đầu lại lùi xa hơn ở 2-3 (H1) không đổi số lượt chết ở hố khi chấm. Vì vậy chưa có bằng chứng rằng "lùi xa hơn" sửa được lỗi ở lúc chấm (số đo, Mục 3).
6. **Không thể quy việc mạng IMPALA tụt ở 1-4 (193 → 152 trên 200) và 5-2 (167 → 146) cho `failure_restart`.** Mỗi bên một seed, và hai lượt khác nhau ở nhiều chỗ:
   - old4m đi tiếp từ checkpoint 4.001.792 của `runs/8-levels/from-scratch-10m`, với 2-1 thay bằng 1-4;
   - mạng IMPALA học từ đầu, với `failure_restart`, kiến trúc IMPALA, đoạn thu 128 (old4m 256), 8 minibatch (16), lr 1,5e-4 (2e-4), λ 0,95 (1,0), `lr_control`, lịch β cùng `ent_control` từ 7,5M, sàn chia bước 0,06 (0,04) và mục tiêu 0,95 (0,9).

   Các khác biệt này đọc từ `configs/group-8-levels-old4m.yaml` và `configs/group-8-levels-impala-opt.yaml`. Tổng Y của mạng mới là 1.472, của mạng cũ 1.498, nằm trong độ nhiễu ±27. Đây là phân bổ lại giữa các màn: 3-1 +13, 5-1 +9. Riêng 5-2 trượt lệnh chấm của đề, 15/20 (mạng cũ 20/20). Nguyên nhân làm 1-4 sụp ở 5,0–5,5M chưa rõ (số đo, Mục 3).
7. **Mẹo cắt lượt 200 bước gần như không bao giờ chạy.** Nó cắt 0–0,7% số lượt (≤ 1,9% số bước) trong 6M bước đầu, và 0 lượt ở 8–10M của mạng IMPALA. Bootstrap ở lượt bị cắt là đúng theo Pardo và cộng sự (2018, Mục 4). Giữ nguyên. Lượt 5-2 "chết sau khoảng 202 bước" là chết thật (phần dư −1,65), không phải bị cắt (số đo, Mục 2).
8. **`right_only` hơn `simple` ở 2-3 mới là dấu hiệu, chưa phải kết quả.** Y trung bình 186,3 so với 178,3, ba seed mỗi bên, t ≈ 0,9 (`docs/optimize-1-1.md`, Mục 32.3).
   - Có một cơ chế đo được: 32% số lần lấy mẫu lệch khỏi hành động mạnh nhất ở 2-3 dính tới hành động 5 (chỉ A), mà `right_only` không có. Điều này trái với kết luận ở Mục 27.1.
   - Không nên dùng `right_only` cho mạng 8 màn: mạng `simple` dùng "chỉ A" ở 14–18% số bước trên 5-1 và 5-2 (số đo, Mục 5).
9. **Thưởng khám phá (ICM, RND) không đáng làm bây giờ.** Thưởng x đã dày. Mạng IMPALA qua được hố 5-2, chỗ đã làm `eight-from-scratch` cụt, mà không cần thưởng thêm (Mục 6).

## Hiện trạng trong dự án

**Phần thưởng gốc** (`mo_gymnasium/envs/mario/mario.py`, hàm `step`; đọc trực tiếp trong `.venv`):
- x = Δ`x_pos` mỗi khung, đặt 0 nếu < −5 (lúc x bị đặt lại sau khi chết). Không có trần trên; `XPosWrapFix` bỏ các bước nhảy |Δx| > 16 px mỗi khung (`wrappers.py`, `MAX_DX = 16`). Bộ lọc này cũng bỏ cú nhảy 0 → 40 ở bước đầu, vì môi trường đặt `self.x_pos = 0` khi reset.
- time = Δ đồng hồ trò chơi, chặn ≤ 0.
- death = −25 khi số mạng giảm. Môi trường kết thúc lượt lúc Mario bắt đầu chết, trước khi số mạng giảm, nên thành phần này luôn bằng 0; `DeathPenaltyFix` cộng lại −25.
- coin = +100 mỗi xu. enemy = phần tăng của điểm số, đặt 0 ở bước có xu hoặc bước cuối.
- Cả véc-tơ nhân 5/150 = 1/30.

**Trọng số và mẹo:**
- `weights` [1, 1, 2, 0, 0] ở mọi cấu hình hiện dùng; mặc định `DEFAULT_WEIGHTS` của `env.py` là [1, 1, 2; 0,05; 0,05]. Vậy phạt chết = 2 × 25/30 = 1,667.
- `FlagBonus` cộng `flag_bonus` vào thành phần x **sau** khi đã co giãn. Thưởng cờ 2,0 vì thế bằng 60 px tiến.
- Chặng 2 của 2-3 dùng γ 0,95 với trọng số ×0,5 và thưởng cờ 1,0. Các cấu hình g92 dùng γ 0,92 với ×0,8 và thưởng cờ 1,6. Hệ số là (1 − γ)/(1 − 0,9), để giữ thang V (`docs/optimize-1-1.md`, Mục 28.1). Mục `algo.per_level` của `train_joint.py` làm tự động việc này cho từng màn.
- `normalize_reward: false` ở mọi cấu hình hiện dùng.
- `pit_fall_claw` chỉ bật ở một lượt thử 1-3 (`runs/1-3/tuning/gamma97-claw-819k`). Không cấu hình nộp nào bật.

**Cắt lượt.** `NoProgressTruncation(200)` trả `truncated=True`. `train_joint.py` (dòng 493–497) tính V của `final_obs` để bootstrap. Lúc chấm không cắt, tối đa 3.000 bước.

**Bắt đầu lại** (`FailureRestart`, `wrappers.py`, dòng 305–437):
- Lưu trạng thái mỗi ≥ 16 bước, khi Mario đứng trên nền ở trạng thái bình thường.
- Giữ lượt chết có bản lưu cũ 6–48 bước làm điểm bắt đầu lại.
- Reset từ điểm trong kho với xác suất `prob`, không thêm NOOP.
- 2-3: `prob` 0,5, `pool` 4, `max_uses` 4. Cửa sổ của H1 là `backup_every` 24, `min_age` 12, `max_uses` 8 (`docs/optimize-1-1.md`, Mục 30.3).
- 8 màn IMPALA: `prob` 0,35, `pool` 2, `max_uses` 3, `spares` 1. Đầu tệp `configs/group-8-levels-impala-opt.yaml` ghi: "failure_restart gọn RAM (prob=0.35, pool=2, spares=1) phá thế kẹt 5-2 và tập trung sửa vùng chết cuối 3-1".
- **Luật.** Đề cho phép mẹo chỉ dùng khi học (Mục 3.4) và cấm đưa RAM, tọa độ hay `info` vào mạng (Mục 3.5.2). Nhóm dùng `info` và RAM để tính thưởng, cắt lượt và chọn điểm lưu, nhưng không đưa vào mạng. `docs/nhat-ky-trong-tu.md` ghi đây là cách nhóm hiểu quy định và là câu còn để ngỏ cho thầy. Các đề xuất 1, 3 và 4 ở cuối cũng dựa trên cách hiểu này.
- Với `allocation`, mỗi (môi trường, màn) có kho riêng. `episode_probs` đổi phần bước thành xác suất chọn màn bằng độ dài trung bình của 100 lượt **từ đầu màn** gần nhất (`train_joint.py`: hàm `episode_probs`; ở vòng thu, lượt bắt đầu lại bị `continue` trước khi vào `recent`).

**NOOP.**
- Lúc học: 0–30 bước NOOP ngẫu nhiên đều. `RandomNoopStart`, hoặc phần reset của `FailureRestart`, nằm trong `FrameStackObservation`. Gymnasium 1.4.0 mặc định `padding_type="reset"`, nên khung đầu tiên được nhân 4. Lượt bắt đầu lại cũng vậy.
- Lúc chấm: `evaluate.py` gọi `env.step(NOOP)` từ ngoài, nên chồng khung có 4 khung thật.
- Khác biệt này chỉ kéo dài 3 bước đầu (suy luận: không đáng kể ở đầu màn; đáng kể hơn ở lượt bắt đầu lại, xem Mục 3).

**Tập hành động** (`gym_super_mario_bros/actions.py`):

| Tập | Tổ hợp | ln\|A\| |
|---|---|---|
| `right_only` (5) | NOOP, R, R+A, R+B, R+A+B | 1,61 |
| `simple` (7) | `right_only` + A, L | 1,95 |
| `simple_down` (8) | `simple` + down | 2,08 |
| `complex` (12) | `simple` + L+A, L+B, L+A+B, down, up | 2,48 |

2-3 nộp `right_only`; 1-1, 4-1 và 8 màn dùng `simple`.

**Tài liệu đã có, không nhắc lại:** `research_notes/Mario PPO paper review/hard_obstacles.md` (Mục 1, 3, 4, 5), `mario_prior_work.md` (Mục 3), `docs/optimize-1-1.md` (Mục 18, 21–23, 26–27, 28.1, 30, 32–33), `docs/more-levels.md` (Mục 5, 9, 10.9–10.10), `docs/extension-directions.md` (thí nghiệm cắt lượt 2-1).

## 1. Trọng số phần thưởng, thưởng cờ, phép co thưởng và tính chất thế năng

**Kết luận.**
- Thưởng Δx là **mục tiêu** của bài toán, không phải định hình bảo toàn chính sách.
- Ba chỗ nó lệch với "chạm cờ":
  - chết xa vẫn được nhiều thưởng;
  - quãng trôi khi rơi hố được cộng (claw sửa chỗ này);
  - với γ 0,9, chờ đợi bị phạt nặng so với rủi ro.
- Chỗ thứ ba quan trọng nhất cho các màn yếu hiện nay và chưa được nêu ở tài liệu nào của nhóm.
- Dạng thế năng thuần không dùng được với γ ngắn.

**Bằng chứng ngoài.**
- Ng, Harada & Russell (ICML 1999), Định lý 1: F = γΦ(s') − Φ(s) là điều kiện cần và đủ để giữ chính sách tối ưu. Nhận xét 2: phần thưởng chỉ gồm thế năng thì mọi chính sách đều tối ưu như nhau. Grzes (AAMAS 2017): bài toán có lượt thì cần Φ = 0 ở trạng thái cuối. Cả hai theo `hard_obstacles.md` Mục 3; mình không mở lại bài gốc.
- `hard_obstacles.md` Mục 3 đã có phép tách γx' − x = Δx − (1 − γ)x' và điều kiện "chết tốt hơn kẹt khi D < c/(1 − γ)". Mục này không lặp lại các ý đó. Phần mới là: chi phí thời gian đo được, độ lớn γ^T, tóm tắt của Wiewiora (ghi chú cũ ghi là chưa mở được) và ngưỡng chờ/liều.
- Wiewiora (JAIR 19, 2003), tóm tắt: định hình theo thế năng tương đương khởi tạo Q bằng Φ, tức hai cách cho cùng các lần cập nhật. Hệ quả (suy luận): khi critic đã học đúng, phần định hình triệt tiêu và tín hiệu học chỉ còn là thưởng thật.

**Bằng chứng trong kho** (số mới, từ `episodes.csv` các lượt chạy 8 màn; chỉ lượt từ đầu màn):

| Đại lượng | Giá trị | Nguồn |
|---|---|---|
| Chi phí thời gian mỗi bước, khớp trên 6.901 lượt chạm cờ (8–10M) | 0,0067 (old4m: 0,00665) | `runs/8-levels/impala-opt-10m-seed1/episodes.csv`. Đây là con số khớp từ dữ liệu, không phải chu kỳ đồng hồ của trò chơi |
| Tốc độ của lượt chạm cờ | 10,4–11,8 px mỗi bước, tức thưởng x 0,35–0,39 mỗi bước | như trên |
| Phạt chết / thưởng cờ | 1,667 ≈ 4,3 bước chạy / 2,0 ≈ 5 bước chạy | tính từ trọng số |
| Lợi tức của lượt chạm cờ / lượt chết | 1-1: 104 / 52; 1-4: 74 / 66 (0,88); 3-1: 105 / 52; 5-2: 105 / 51; 6-1: 98 / 68 | như trên |
| Chỗ cụt 5-2 của `eight-from-scratch` (4–6,6M) | 2.924/4.501 lượt kết thúc ở x 2.380–2.440 (dồn ở 2.404–2.415), dài đúng 202 bước (10–90%: 202–203), lợi tức 76; phần dư −1,65 nên đây là chết, không phải bị cắt | `runs/more-levels/eight-from-scratch/episodes.csv` |
| Lợi tức chiết khấu từ cầu thấp 2-3, γ 0,9: lượt qua / lượt rơi | 3,90 / 1,38 | `docs/optimize-1-1.md`, Mục 28.1 |

- **Critic phải biểu diễn gì.** V khi chạy an toàn là khoảng v/(1 − γ) = 3,5–3,9, khớp với 3,90 đo ở 2-3. Gần một cái chết chắc chắn sau k bước, V tụt về khoảng 0 (ba bước trước khi chết: 0,4·2,71 − 0,73·1,667 ≈ −0,13). Cờ cộng tối đa 2 trong khoảng 20 bước cuối (0,9^20·2 ≈ 0,24 ở 20 bước). Vậy thang của đích là khoảng [−1,7; 6], và critic chủ yếu là bộ đoán "còn sống và chạy nhanh trong 10–20 bước tới".
- **Mức của phạt chết.** Với critic, chết tốn V + D ≈ 5,6. Phạt chết D chỉ chiếm khoảng 30%, phần còn lại là x tương lai bị mất. Nâng trọng số chết từ 2 lên 4 chỉ làm giá của cái chết tăng khoảng 30%.
- **Quãng trôi khi rơi hố.**
  - 1-3: 150 px được +5,0, gấp 3 lần phạt chết (`docs/optimize-1-1.md`, Mục 18.4).
  - 2-3: 53 px được +1,75, nhỏ hơn hiệu qua/rơi 2,71; claw chỉ làm hiệu này tăng 24% (Mục 28.1).
  - Chỗ cụt 5-2: mép hố ở x khoảng 2.397 (`docs/more-levels.md`, Mục 10.9), Mario chết ở x 2.404–2.415, nên quãng trôi chỉ ≤ 20 px, tức ≤ +0,6. Claw gần như không đổi gì ở đây.
- **Thành phần thời gian.** Đứng yên mãi chỉ tốn 0,0067/(1 − 0,9) = 0,067, bằng 4% phạt chết. Với γ 0,97 và thưởng ×0,3 là 0,067 so với phạt chết 0,5. Điều kiện D < c/(1 − γ) của `hard_obstacles.md` Mục 3 chưa xảy ra ở mức γ nào nhóm đang dùng. Về lý thuyết, chi phí không đổi mỗi bước thưởng cho việc kết thúc sớm, nhưng ở độ lớn này nó không đổi được lựa chọn nào. Giữ nguyên.
- Phép co ×0,5 / ×0,8 giữ V ở cùng thang và không đổi gradient của actor, vì lợi thế được chuẩn hóa theo lô (`docs/optimize-1-1.md`, Mục 28.1). Mình không tìm thấy gì trái với điều này.

**Suy luận.**
- **Phân tích theo thế năng.** Với Φ = x/30: Δx/30 = [γΦ(s') − Φ(s)] + (1 − γ)Φ(s'). Ở bước cuối còn thiếu phần −Φ(s_T) mà Grzes đòi.
  - Phần trong ngoặc giữ nguyên chính sách tối ưu.
  - Phần còn lại là một khoản thưởng "đứng ở x lớn" mỗi bước, cộng một khoản thưởng cuối lượt bằng x đã tới.
  - Vì vậy mục tiêu huấn luyện xếp "chết ở x 2.400" trên "sống nhưng chậm ở x 2.300", trong khi chỉ số chấm (tỉ lệ chạm cờ) thì xếp ngược lại.
- **Ngưỡng hòa vốn giữa chờ và liều.** Ở một chỗ nguy hiểm, so hai lựa chọn: "đi ngay, chết với xác suất p" và "chờ w bước rồi đi an toàn". Bỏ qua phần x thu được trong lúc đi, hai bên bằng nhau khi:

  p*(w) = V(1 − γ^w)/(V + D)

  | Thiết lập | V | D | w = 2 | w = 3 | w = 5 | w = 10 |
  |---|---|---|---|---|---|---|
  | γ 0,9, trọng số [1, 1, 2] (8 màn) | 3,9 | 1,667 | 0,13 | 0,19 | 0,29 | 0,46 |
  | γ 0,95, ×0,5 (chặng 2 của 2-3) | 3,9 | 0,833 | 0,08 | 0,12 | 0,19 | 0,33 |
  | γ 0,97, ×0,3 (phép thử 1, 2-1) | 3,9 | 0,5 | 0,05 | 0,08 | 0,12 | 0,23 |
  | γ 0,9, trọng số chết 6 | 3,9 | 5,0 | 0,08 | 0,12 | 0,18 | 0,29 |

  - Chỉ số chấm thì luôn chọn chờ khi p > 0: đồng hồ có hàng nghìn bước dư, lượt thắng chỉ dài khoảng 270 bước.
  - Tỉ lệ chết đứng yên lúc học ở 8–10M: Bowser trên cầu 1-4 là 0,24, Búa Bro 5-2 (x 1.800–2.099) là 0,13–0,14. Thoạt nhìn cả hai nằm trong vùng mà mục tiêu γ 0,9 coi "liều" ngang "chờ 2–5 bước".
  - **Nhưng ở 1-4, 0,24 không phải rủi ro của mỗi lần thử.** Mục 4 cho thấy lượt chấm hỏng chắc ở 7/31 pha và không hỏng ở 24 pha. 7/31 = 0,23, khớp với 0,24 lúc học.
    - Với một chính sách phân biệt được pha, ở pha xấu p ≈ 1 > p*(∞) = 0,70, nên chờ luôn có lợi hơn ở mọi γ trong bảng.
    - Vậy mô hình này không giải thích được 1-4. Lỗi ở đó là chính sách không phân biệt được pha, hoặc không thấy được pha kịp lúc, chứ không phải γ chọn liều.
    - Chỉ khi chính sách mù pha thì lựa chọn của nó mới là "luôn đi" (rủi ro 0,23) hay "luôn chờ một nhịp cố định" (đổi pha nào xấu). Lúc đó ngưỡng ở bảng trên mới có nghĩa.
  - Ở 5-2, lượt hỏng chỉ khóa theo pha một phần: 4/5, 3/5, 10/12, 13/14, cộng lượt hỏng rải rác. Ở đó mô hình rủi ro/chờ là giả thuyết đáng kiểm.
  - Với ×0,5 và γ 0,95, D/V giảm còn một nửa nhưng V giữ nguyên, nên ngưỡng giảm khoảng 1,5–1,7 lần ở w nhỏ. Nâng γ giảm ngưỡng mạnh hơn nâng phạt chết ở w lớn, và không làm Mario ngại thử chướng ngại vật lúc đầu (p*(∞) = V/(V + D): 0,70 → 0,82 → 0,89). Nâng phạt chết thì làm p*(∞) tụt còn 0,44.
  - Đây là mô hình hai nhánh đơn giản hóa. Trong thực tế "chờ" không chắc an toàn, và phần x thu được lúc đi làm "liều" còn hấp dẫn hơn.
- **Khớp với bằng chứng trong kho.**
  - Ủng hộ: γ 0,97 gỡ được bức tường 2-1, nơi cần lùi và đợi lò xo (149 so với 83/200 lượt chạm cờ, `docs/extension-directions.md`). Chặng 2 ở 2-3 thêm 0,06–0,08 Y (`docs/optimize-1-1.md`, Mục 32.1), nhưng chặng này đổi cùng lúc γ 0,95, độ sắc (β âm) và thêm 0,6M bước, nên không tách được phần của γ.
  - Ngược lại: phép thử 1 với γ 0,97 làm 5-2 mất 20 điểm và 5-1 mất 15 điểm, nhưng cùng lúc có thêm 6 màn mới chen vào (`docs/more-levels.md`, Mục 5).
- **Dạng thế năng cho cờ trông thế nào:** r = B·1[cờ] + γΦ(s') − Φ(s), với Φ = κx và Φ(cuối) = 0.
  - Cài đặt: thưởng x mỗi bước thành γx'/30 − x/30; ở bước cuối (chết hay cờ) thành −x/30.
  - Khi đó chỉ còn γ^T·B được tối ưu: γ 0,9 → 4·10⁻¹³; γ 0,99 → 0,066; γ 0,995 → 0,26 (T = 270).
  - Critic còn phải học thêm đường dốc −κx (−80 ở x 2.400), và theo Wiewiora phần định hình mất tác dụng khi critic đã đúng.
  - Kết luận: không làm.

**Chỗ còn trống.**
- Chưa đo trực tiếp cách mạng xử lý các chỗ phải chờ, ví dụ xác suất NOOP/trái trước Bowser theo pha, và chưa biết mạng có thấy được pha của Bowser từ 4 khung hình ở thời điểm phải quyết định hay không.
- Chưa có lượt nào chỉ đổi trọng số chết.
- Chưa kiểm γ riêng từng màn cho 1-4 và 5-2 trong mạng 8 màn.

## 2. Cắt lượt khi không tiến và bootstrap

**Kết luận.** Giữ 200 bước và bootstrap. Mẹo này hầu như không bao giờ chạy ở các màn hiện có, nên không phải đòn bẩy. Nó chỉ có nghĩa ở màn có tường, như 2-1.

**Bằng chứng ngoài.** Pardo, Tavakoli, Levdik & Kormushev (ICML 2018):
- Mục 3: với giới hạn thời gian không thuộc bài toán, phải tiếp tục bootstrap, đích là r + γV(s'). Mục 3.1: họ sửa GAE của PPO để bootstrap khi môi trường reset mà không thật sự kết thúc.
- Mục 2: coi hết giờ là kết thúc khi đồng hồ không có trong quan sát gây nhập nhằng trạng thái (state aliasing).
- Mục 4: cách này "valid for any early termination causes", kể cả khi học theo chương trình bắt đầu gần đích.
- Đọc qua bản ar5iv bằng công cụ tóm tắt.

**Bằng chứng trong kho.**
- Tần suất cắt (số mới), tính từ `episodes.csv`: lượt không chạm cờ mà phần dư (lợi tức − x/30 + 0,0067·độ dài) lớn hơn −0,83 là lượt bị cắt.

  | Lượt | 0–1M | 1–2M | 2–4M | 4–6M | 8–10M |
  |---|---|---|---|---|---|
  | IMPALA 8 màn | 0,4% lượt (1,5% bước) | 0,3% | 0,3–0,4% | 0,0% | 0 lượt |
  | `eight-from-scratch` | 0,7% (1,9%) | 0,5% | 0,2% | 0,1% | – |
  | 2-3 `ro-batch2048-restart-1.84m-seed1` | 0,0% | 0,1% | – | – | – |
  | old4m, 8–10M | – | – | – | – | 9 lượt / khoảng 7.800 |
- Ở 2-1, cắt 200 so với cắt 2000: seed 1 được 83 so với 18/200, seed 2 được 83 so với 64/200 (p 0,06). Kết luận của tài liệu: "cắt 200 không làm hại". Ở nhánh rẽ từ checkpoint 6,3M, cả 39 lần qua tường của nhánh cắt 200 đều xảy ra sau ít nhất 852 bước đứng ở tường, tức ngoài những trạng thái nó gặp lúc học (`docs/extension-directions.md`).
- Chỗ cụt 5-2 (202 bước) là chết, không phải cắt (Mục 1).

**Suy luận.**
- Bộ đếm "số bước từ lần x lớn nhất" không có trong quan sát, nhưng bootstrap tránh được việc critic coi lúc kẹt là trạng thái cuối. Cách làm hiện tại khớp với lúc chấm, nơi không có cắt.
- Coi lượt bị cắt là kết thúc sẽ thành một khoản phạt ngầm −V ≈ −3,9 cho việc đứng yên. Như vậy phạt đứng yên còn nặng hơn phạt chết (1,667), làm hỏng chính các chỗ cần chờ ở Mục 1.
- Lỗi nhỏ: các bước NOOP lúc học đi qua `NoProgressTruncation` (wrapper đó nằm trong `RandomNoopStart`) và được tính vào bộ đếm, tối đa 30 trên 200. Không đáng sửa.

**Chỗ còn trống.** `episodes.csv` không có cột "bị cắt". Cách phân loại bằng phần dư dựa trên chi phí thời gian khớp được, nên có thể nhầm vài lượt.

## 3. Bắt đầu lại từ chỗ hỏng (`failure_restart`)

**Kết luận.**
- Cơ chế giúp được ở chỗ cần luyện lại cùng một tình huống: 3-1 cuối màn, các vùng cuối 2-3.
- Nó không sửa được chỗ mà quyết định sai nằm trước cửa sổ 6–48 bước: Bowser, và hố cầu thấp 2-3 lúc chấm.
- Ở biên mới (hố 5-2), lượt bắt đầu lại tới chỗ khó nhiều nhưng qua với tỉ lệ thấp hơn lượt từ đầu màn. Không tách được nó có giúp qua lần đầu hay không.
- Với `allocation`, nó làm màn khó thiếu 7–13% số bước.
- Thiết lập 2-3 (0,5 / 4 / 4) có tính toán ở `docs/optimize-1-1.md` Mục 23.2 và 26. Thiết lập 8 màn (0,35 / 2 / 3) chưa có phép đo nào đứng sau.

**Bằng chứng ngoài.**
- Salimans & Chen (2018, ar5iv):
  - Mục 4.2: điểm bắt đầu lùi khi ít nhất ρ = 20% số worker đạt điểm của bản demo. Bài không cho giá trị của bước lùi Δ và cửa sổ D.
  - Mọi lượt bắt đầu từ trạng thái demo cho tới khi τ = 0; không có tỉ lệ trộn.
  - Tác tử "generally unable to reach the exact state" khi đi từ trạng thái sớm hơn.
  - 0–30 NOOP không làm hại; với sticky actions 0,25 điểm còn khoảng 10.000.
- Florensa và cộng sự (CoRL 2017): giữ điểm xuất phát có tỉ lệ thành công trong [0,1; 0,9] và phát lại khoảng 1/3 điểm cũ. Backplay (Resnick và cộng sự 2018): lùi cửa sổ quá nhanh thì hại. Go-Explore (Ecoffet và cộng sự, Nature 2021): hai lỗi tách rời (detachment) và trật đường (derailment), và pha làm bền có sticky actions. JSRL (Uchendu và cộng sự): đổi điểm ngẫu nhiên cho cùng kết quả cuối, nhưng học chậm hơn lúc đầu. Tất cả theo `hard_obstacles.md` Mục 1; mình không mở lại các bài này.
- Jiang, Grefenstette & Rocktäschel, "Prioritized Level Replay" (arXiv 2010.03934, tóm tắt): ưu tiên màn có sai số TD lớn tạo ra chương trình học tự nhiên và tăng rõ hiệu quả mẫu trên Procgen. Trang arXiv không ghi hội nghị. `docs/optimize-1-1.md` Mục 27.2 đã đề xuất dùng nó để chọn điểm bắt đầu lại ở 2-3, nhưng chưa chạy.
- Pardo và cộng sự (2018, Mục 4): bootstrap đúng cả khi lượt bắt đầu gần đích.

**Bằng chứng trong kho.**

*2-3, có so với không có bắt đầu lại.* Phép so sánh sạch duy nhất là B (`batch2048-seed1`) và C (`batch2048-restart-seed1`): cùng cấu hình, 1,23M bước, mỗi bên một seed.
- Y 141 (75 + 66) so với 156 (79 + 77), kiểm lại từ `eval/`.
- Đếm đúng lần tới vùng thì k của C là 1,01, so với 0,78 của B: mỗi lần tới từ lượt bắt đầu lại dạy ít hơn (`docs/optimize-1-1.md`, Mục 23.5).
- Mọi lượt 2-3 về sau đều bật bắt đầu lại, nên không còn đối chứng.

*Phần lượt và phần bước* (số mới, 41 lượt 2-3 trong `runs/2-3/tuning/`):
- 24 lượt học từ đầu: lượt bắt đầu lại chiếm 43–49% số lượt nhưng chỉ 15–21% số bước, dài 47–77 bước so với 214–253 bước của lượt từ đầu màn. Chạm cờ 0,20–0,36.
- 17 lượt nối tiếp: 24–44% số lượt, 8–19% số bước, dài 51–91 bước so với 256–295, chạm cờ 0,32–0,58.

*H1, lùi cửa sổ ở 2-3* (`docs/optimize-1-1.md`, Mục 30.5):
- Lúc học có tiến bộ: điểm bắt đầu lại ở hố lùi từ 12 về 22 bước trước chỗ chết, chạm cờ của chúng 0,37 → 0,46, lượt từ đầu màn chết ở hố 6,3% → 4,3%.
- Nhưng 200 lượt chấm vẫn có đúng 9 lượt chết ở hố.
- Đây là bằng chứng chống lại chính đề xuất "lùi xa hơn" nếu thước đo là lúc chấm.

*Mạng 8 màn IMPALA* (`runs/8-levels/impala-opt-10m-seed1`; số mới):
- `restart_step_share` 0,22 ở 0–0,5M, xuống 0,06–0,08 ở 7–10M.
- Ở 8–10M, lượt bắt đầu lại chiếm 7–33% số lượt của mỗi màn: 5-2 33%, 3-1 30%, 1-4 28%, 4-1 8%.

*Bowser ở 1-4* (x 2.048–2.303). "Vùng" là tỉ lệ chết trên số lượt từ đầu màn tới được vùng; lượt bắt đầu lại tính những lượt có x0 ≥ 2.000.

| Đoạn | Chạm cờ lúc học (từ đầu màn) | Tỉ lệ chết ở vùng | Lượt bắt đầu lại trong vùng: số lượt / chạm cờ / độ dài |
|---|---|---|---|
| 2–3M | 0,81 | 0,149 | 42 / 0,29 / 9,3 |
| 4–5M | 0,87 | 0,104 | 22 / 0,36 / 10,7 |
| **5–6M** | **0,49** | **0,487** | 267 / **0,02** / 7,2 |
| 6–7M | 0,42 | 0,568 | 494 / **0,00** / 6,6 |
| 7–8M | 0,40 | 0,592 | 632 / **0,00** / 6,6 |
| 8–10M | 0,72–0,74 | 0,24–0,25 | 573 / 0,01 / 6,4–6,9 |
| old4m (không bắt đầu lại), 9–10M | 0,92 | 0,049 | – |

- Sụp ở 5,0–5,5M chỉ xảy ra ở 1-4 (`progress.csv`: `flag_rate_1-4` 0,85 → 0,37; các màn khác không tụt). Ở mốc đó lịch β, trần tốc độ học và Target-H (bật từ 7,5M) đều không đổi gì. Nguyên nhân chưa rõ.
- Trong đoạn sụp 5–8M, 1.393 lượt bắt đầu lại ở Bowser cho 0–2% chạm cờ (thêm 573 lượt ở 8–10M): kho đầy những điểm đã chắc chết. Chúng không tạo được lượt thắng nào để PPO học theo.

*Hố 5-2 ở x 2.400* (chỗ cụt của `eight-from-scratch`).

Đếm theo kết cục: lượt "tới hố" là lượt có x cuối ≥ 2.336 hoặc chạm cờ; "qua" là x cuối > 2.450 hoặc chạm cờ. Lượt bắt đầu lại tính mọi lượt có x0 < 2.397.

| Đoạn | Lượt từ đầu màn: tới / qua | Lượt bắt đầu lại: tới / qua |
|---|---|---|
| 2,0–2,5M | 28 / 1 | 32 / 2 |
| 2,5–3,0M | 88 / 5 | 67 / 4 |
| 3,0–3,5M | 201 / **118** (0,59) | 74 / 22 (0,30) |
| 3,5–4,0M | 231 / 199 (0,86) | 35 / 14 (0,40) |
| 4,0–4,5M | 248 / 205 (0,83) | 53 / 22 (0,42) |

- **Không tách được vai trò của bắt đầu lại.**
  - Ở 2,0–3,0M, lúc mạng mới gặp hố, lượt bắt đầu lại mang tới gần nửa số lần tới hố (99 so với 116), và số lần qua bằng lượt từ đầu màn (6 so với 6).
  - Khi tỉ lệ qua của lượt từ đầu màn nhảy lên 0,59 ở 3,0M, lượt bắt đầu lại chỉ 0,30–0,42. Một phần lý do có thể là khung nhân bản ở đầu lượt.
  - x0 của các lượt này chủ yếu ở 2.100–2.299 và 1.900–1.999.
- Mạng mới tới hố muộn hơn và qua được, khớp với giải thích "tỉ lệ qua khi mới gặp hố quyết định" ở `docs/more-levels.md`, Mục 10.10. Lượt bắt đầu lại có thể đã góp những lần qua đầu tiên, nhưng một lượt chạy không có đối chứng thì không chứng minh được điều đó.
- Ở 2–5M, kho của 5-2 chủ yếu chứa điểm ở x0 1.900–1.999 (429 lần dùng), 1.700–1.799 (330), 2.200–2.299 (167) và 800–899 (146).

*3-1 cuối màn* (x 2.800–2.899, 8–10M): lượt bắt đầu lại chạm cờ 0,83 (29 lượt). Tỉ lệ chết của lượt từ đầu màn ở bin 2.900 là 0,029, so với 0,055 ở old4m. Ở đây điểm bắt đầu lại không chắc chết, đúng kiểu tình huống cơ chế này giúp được.

*Sai lệch của phép chia bước* (số mới). Dự đoán phần bước thật / phần mục tiêu của màn L bằng f_L/Σ(share·f), với f_L = độ dài trung bình mọi lượt / độ dài trung bình lượt từ đầu màn của L:

| Đoạn | 1-4: f / dự đoán / thật | 5-2 | 3-1 | 4-1 | 3-2 |
|---|---|---|---|---|---|
| 6–8M | 0,68 / 0,87 / 0,87 | 0,71 / 0,92 / 0,94 | 0,80 / 1,03 / 1,02 | 0,90 / 1,16 / 1,10 | 0,95 / 1,22 / 1,29 |
| 8–10M | 0,75 / 0,91 / 0,88 | 0,74 / 0,91 / 0,93 | 0,82 / 1,00 / 0,99 | 0,96 / 1,17 / 1,19 | 0,91 / 1,10 / 1,09 |
| old4m (không bắt đầu lại), thật, 6–10M | 0,99–1,01 | 0,98–1,00 | 0,99–1,00 | 1,03–1,09 | 1,02 |

- Cơ chế được xác nhận: sai số dự đoán ≤ 0,07.
- Phần bước của lượt **từ đầu màn** của 1-4 và 5-2 còn thấp hơn nữa: 0,88 × 0,965 ≈ 0,85 và 0,93 × 0,90 ≈ 0,84 mục tiêu.

*Chấm cuối* (Y = seed 7 + 11; "Đề" = 20 lượt seed 2026). old4m lấy từ `runs/more-levels/eight-from-old-4m/eval/` và `runs/eval-seeds/multi8-*`:

| | 1-1 | 1-4 | 3-1 | 3-2 | 4-1 | 5-1 | 5-2 | 6-1 | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| IMPALA, Y | 200 | **152** | 187 | 197 | 200 | 191 | **146** | 199 | 1.472 |
| IMPALA, Đề | 19 | 17 | 19 | 20 | 20 | 19 | **15** | 18 | |
| old4m, Y | 197 | 193 | 174 | 191 | 196 | 182 | 167 | 198 | 1.498 |
| old4m, Đề | 20 | 19 | 16 | 20 | 20 | 17 | 20 | 20 | |

**Suy luận.**
- **Điểm bắt đầu lại chắc chết.**
  - Lượt ở Bowser dài 6,6 bước, sát `min_age` 6, và chết cùng kiểu như lượt gốc. Trình giả lập tất định, nên khi đã tới đó với pha xấu thì kết cục đã định (khớp với Mục 4: các lượt hỏng ở 1-4 khóa theo NOOP).
  - Dải [0,1; 0,9] của Florensa sẽ bỏ các điểm này sau vài lần dùng.
  - Với `padding_type="reset"`, khoảng 3 trong 6,6 bước của mỗi lượt bắt đầu lại có chồng khung còn khung nhân bản, tức không thấy vận tốc. Gần nửa số mẫu học từ các lượt này là quan sát nhập nhằng.
- **V không bị lệch vì lượt bắt đầu giữa màn.** Môi trường có tính Markov, nên V(s) không phụ thuộc lượt tới s bằng đường nào. Cái đổi là mục tiêu: PPO tối ưu J theo phân bố xuất phát trộn, không theo đầu màn. Tavakoli và cộng sự (RLDM 2019) cảnh báo điều này có thể dời chính sách tối ưu khi lớp chính sách bị giới hạn (`hard_obstacles.md` Mục 1). Ngoại lệ là phần nhập nhằng của 3 bước đầu.
- **Kho đi theo tần suất chết, không theo biên học.** Điểm mới thay điểm cũ nhất, nên vùng có nhiều lượt chết nhất chiếm nhiều chỗ trong kho. Ở 1-4 lúc sụp, đó lại là vùng mà điểm lưu đã chắc chết. Ở hố 5-2 điều này không gây hại thấy được: lượt bắt đầu lại vẫn tới hố nhiều (bảng trên).
- **0,35 / 2 / 3 so với 0,5 / 4 / 4.**
  - Không nguồn nào cho tỉ lệ đúng. Florensa phát lại 1/3, Salimans dùng 100% cho tới τ = 0, JSRL cho thấy đổi ngẫu nhiên cũng đạt cùng mức cuối.
  - Ở 2-3, giới hạn là `prob` chứ không phải kho (R/F ≈ 1, `docs/optimize-1-1.md` Mục 26), và nâng `prob` lên 0,67 chỉ được ước +0,02.
  - Lý do "gọn RAM": mỗi điểm trong kho và mỗi chuỗi dự phòng là một trình giả lập riêng (`wrappers.py`, `_pool` và `_spares`). Mỗi trình giả lập khoảng 2 MB (`docs/optimize-1-1.md`, Mục 21.2). Với 16 môi trường × 8 màn, thiết lập của 2-3 là tối đa 128 × (1 + 4 + 3) = 1.024 trình giả lập, khoảng 2 GB. Thiết lập 8 màn là 128 × (1 + 2 + 1) = 512, khoảng 1 GB. Mình chưa đo RAM thật, nên không biết 1 GB chênh lệch đó có phải giới hạn không.

**Chỗ còn trống.**
- Vì sao 1-4 sụp ở 5,0M.
- `nes_py` có khôi phục cả bộ đệm màn hình khi `_restore` không? Bài kiểm của nhóm chỉ so RAM; mã C++ không có trong `.venv`.
- Chưa có lượt 8 màn nào chỉ khác ở `failure_restart`.

## 4. NOOP ngẫu nhiên lúc học và độ bền với độ lệch 0–30 của lệnh chấm

**Kết luận.**
- Phân bố xuất phát lúc học trùng với lúc chấm (31 giá trị, đều), nên về độ phủ là đủ.
- Nhưng mạng mới vẫn hỏng theo pha: ở vài giá trị NOOP nó đi cùng một đường như ở các pha tốt và chết ở đúng một chỗ.
- Cái thiếu là một chính sách phân biệt được pha, và trọng số học cho các pha hỏng. Dải NOOP rộng hơn không giải quyết được.
- Sticky actions chỉ lúc học có thể giúp chống lộ trình cố định, nhưng dấu của hiệu ứng chưa biết và luật còn mơ hồ.

**Bằng chứng ngoài.**
- Machado và cộng sự (JAIR 2018), bản arXiv 1709.06009, đọc trực tiếp:
  - Mục 5.2 (tr. 12–13): sticky actions lặp lại hành động trước với xác suất ς ở mỗi khung, khuyên dùng ς = 0,25. Ở Bảng 2, chỉ Brute (thuật toán khai thác tính tất định) tụt mạnh; DQN gần như không đổi.
  - Mục 5.3 (tr. 14): NOOP ban đầu "prevents the simplest form of open-loop control", nhưng môi trường "remains deterministic beyond the choice of starting state" và các cách kiểu Brute vẫn chơi tốt.
- Salimans & Chen (2018, Mục 4.2): 0–30 NOOP không làm hại; với sticky actions 0,25 điểm trung bình còn khoảng 10.000; với hành động ngẫu nhiên xác suất 0,01 còn 8.400.
- Go-Explore làm bền chính sách bằng sticky actions lúc học (`hard_obstacles.md` Mục 1, 5; không mở lại).

**Bằng chứng trong kho** (số mới). `evaluate.py` lưu `noop_steps`, nên có thể ghép từng lượt chấm với số NOOP của nó (200 lượt, seed 7 + 11, checkpoint cuối). Lượt hỏng là lượt có x cuối dưới x của cờ. Kiểm định hoán vị với 5.000 lần trộn, thống kê Σ_n (số hỏng_n)²/số lượt_n.

| Mạng, màn | Số lượt hỏng | Các giá trị NOOP hỏng ≥ 60% (hỏng / số lượt) | p |
|---|---|---|---|
| IMPALA, 1-4 | 48 | 3 (5/5), 4 (12/12), 6 (7/7), 13 (6/6), 18 (7/7), 20 (4/4), 22 (7/7); 24 giá trị còn lại: 0/152 | 0,0002 |
| IMPALA, 5-2 | 54 | 3 (4/5), 4 (10/12), 8 (6/6), 9 (3/5), 30 (13/14) | 0,0002 |
| IMPALA, 5-1 | 9 | 13 (4/6); 14 có 5/9 | 0,0002 |
| IMPALA, 3-1 | 13 | không có | 0,33 |
| old4m, 1-4 | 7 | không có | 0,73 |
| old4m, 5-2 | 33 | 8 (5/6), 10 (5/7) | 0,0004 |
| old4m, 3-1 | 26 | 11 (2/3), 29 (4/6) | 0,011 |

- **Chỗ dừng của lượt hỏng** (mạng IMPALA, từ `x_pos` trong cùng tệp):
  - 1-4: cả 48 lượt dừng ở x 2.228 (46 lượt) hoặc 2.232 (2 lượt), ngay trước rìu ở x 2.244. Kết cục tất định theo pha.
  - 5-2: 23 lượt ở x 2.052–2.059 và khoảng 20 lượt ở x 885–1.079. Chỗ thứ nhất nằm ngay sau vùng Búa Bro (x 1.856–2.015, `docs/more-levels.md` Mục 9.2). Mình chưa xem khung hình nên chưa biết kẻ giết. NOOP 4 hỏng 5 lần ở đúng x 999; NOOP 30 hỏng 10 lần ở x 2.052–2.059.
  - 5-1: NOOP 13 và 14 hỏng 6 lần ở đúng x 1.749 (đoạn trước hố thứ hai, theo `docs/more-levels.md` Mục 9.2).
- Seed 2026 cho NOOP {0, 2, 3, 5, 5, 9, 11, 11, 11, 14, 19, 19, 20, 21, 22, 24, 25, 26, 26, 28}. Ba giá trị xấu của 1-4 (3, 20, 22) có mặt, nên mạng IMPALA được đúng 17/20. Với 5-2 có 3 và 9, cộng các lượt hỏng rải rác, nên được 15/20.
- Mạng 9 màn cũng vậy: 19/24 lượt chết ở Búa Bro rơi vào 8 giá trị NOOP (`docs/more-levels.md`, Mục 9.2). Ở 2-3, NOOP 4 hỏng 3/3 khi lấy mẫu và cả khi chọn hành động mạnh nhất (`runs/2-3/tuning/batch2048-restart-1.84m-seed1/noop-sweep/sweep.txt`).
- Chạm cờ lúc học của 1-4 ở 8–10M là 0,73. Nếu 7/31 giá trị hỏng chắc, trần sẽ là 1 − 7/31 = 0,77. Vậy các pha xấu đã nằm trong dữ liệu học suốt 2M bước mà không được sửa (suy luận từ hai số đo).

**Suy luận.**
- Nhận xét của Machado đúng với tình huống này: NOOP chỉ đổi điểm xuất phát; sau đó chính sách có thể gần như vòng hở. Lệnh chấm không có nhiễu nào khác ngoài việc lấy mẫu của chính chính sách, nên chính sách vòng hở với entropy thấp sẽ hỏng chắc ở đúng các pha xấu.
- Mỗi pha chỉ chiếm khoảng 3% số lượt từ đầu màn, và lượt bắt đầu lại ở đó lại chắc chết (Mục 3). Hai điều này làm pha xấu ít được sửa.
- Ở 1-4, lượt hỏng và lượt thắng tới Bowser cùng lúc: 187 so với 188 bước. Nghĩa là đường đi trước đó gần như không đổi theo pha. Nếu lối thắng ở pha xấu là chờ vài bước, thì γ 0,9 làm việc học điều đó chậm thêm (Mục 1). Mình chưa kiểm điều này.
- **Sticky actions chỉ lúc học.** Chúng làm lệch thời điểm Mario tới chỗ nguy hiểm một cách liên tục, nên ép chính sách nhìn địch mà phản ứng; đây là pha làm bền của Go-Explore. Nhưng chúng đổi động lực so với lúc chấm (tất định) và làm nhiễu các cú nhảy cần đúng từng bước, ví dụ giữ A 6 bước ở cầu thấp 2-3 (`docs/optimize-1-1.md`, Mục 30.1). Vì lúc chấm có lấy mẫu, cũng có thể lập luận rằng chúng giúp chính sách quen sửa sai. Dấu của hiệu ứng chưa biết.
- **Lấy mẫu NOOP theo tỉ lệ hỏng.** Coi 31 giá trị NOOP như 31 "màn" của Prioritized Level Replay và lấy mẫu theo tỉ lệ hỏng. Đây là cách nhắm thẳng nhất. Nó khác sticky actions ở chỗ không đổi động lực.

**Chỗ còn trống.**
- `episodes.csv` không có cột NOOP, nên không đo được lúc học hỏng theo pha nào.
- Chưa xem khung hình để biết mạng chết vì lửa Bowser hay vì chạm Bowser ở các pha xấu, và lối thắng có cần chờ hay lùi không.

## 5. Tập hành động

**Kết luận.**
- `right_only` hợp với 2-3. Lợi thế đo được nhỏ hơn độ nhiễu, nhưng có cơ chế rõ.
- Mạng 8 màn nên giữ `simple`. `complex` và `simple_down` không có lý do cho các màn hiện tại.

**Bằng chứng ngoài.** Kanervisto, Scheller & Hautamäki, "Action Space Shaping in Deep Reinforcement Learning" (IEEE CoG 2020; đọc bản ar5iv qua công cụ tóm tắt):
- Phần thí nghiệm Atari: bỏ hành động "can limit the performance, but overall does not change results".
- ViZDoom: nhiều hành động hơn tốt hơn ở kịch bản khó. Obstacle Tower: cho đi lùi làm học chậm hơn. SC2: bỏ hành động giúp một số bản đồ.
- Phần lời khuyên: "Start by removing all but the necessary actions", rồi thêm lại hành động đã bỏ nếu cần.
- Mình không ghi số mục cho các ý trên, vì chỉ đọc qua bản tóm tắt.
- Mục II-C cảnh báo việc bỏ hành động "may restrict agent's capabilities".

**Bằng chứng trong kho.**
- 2-3, Y sau chặng 1 / Y cuối, theo seed (kiểm lại từ `eval/`):
  - `right_only` seed 1, 2, 3: 182 / 191, 180 / 189, 161 / 179; trung bình cuối 186,3.
  - Ba lượt `simple` của Mục 32.3: 167 / 183, 150 / 162, 176 / 190; trung bình cuối 178,3.
  - Hiệu 8 điểm, dưới mức nhiễu khoảng 12 điểm giữa các seed; `docs/optimize-1-1.md` Mục 32.3 tính t ≈ 0,9.
  - Câu "`right_only` thắng `simple` qua mọi seed" trong đề bài của mình là quá mạnh: seed 2 của `simple` (190) hơn seed 3 của `right_only` (179).
- **Kiểu lệch khi lấy mẫu ở 2-3 với `simple`** (số mới, `runs/2-3/tuning/batch2048-restart-1.84m-seed1/sampling-errors/bins.json`, khóa `swaps`): 1.113/3.530 lần (32%) có hành động 5 (chỉ A) ở một trong hai phía.
  - 590 lần A là hành động mạnh nhất, 523 lần A được bốc khi hành động mạnh nhất là khác.
  - "Trái" chỉ 16 lần.
  - Mục 27.1 kết luận "bỏ bớt hành động (tập `right_only`) không chặn được kiểu lệch này". Số của chính mục đó cho thấy `right_only` bỏ được khoảng một phần ba số lần lệch, dù phần xác suất ấy có thể dồn sang cặp R+A / R+A+B.
- **Mạng 8 màn dùng gì** (số mới, `actions` trong `eval/profile/*.json`, 100 lượt lấy mẫu seed 7 mỗi tệp):

  | Mạng, màn | NOOP | A | Trái | Ở x 1.856–2.015 (NOOP / A / trái) |
  |---|---|---|---|---|
  | `8-levels/from-scratch-10m`, 5-2 | 11,7% | 14,4% | 0,3% | 3,0% / 21,2% / 0,4% (Búa Bro) |
  | `8-levels/from-scratch-10m`, 5-1 | 13,4% | 17,6% | 0,5% | 21,0% / 31,7% / 7,4% (Goomba và rùa sau hố) |
  | `more-levels/nine-from-scratch`, 5-2 | 12,2% | 14,5% | 1,3% | 11,7% / 16,3% / 1,4% (Búa Bro) |
  | `more-levels/nine-from-scratch`, 5-1 | 10,5% | 18,3% | 0,5% | 12,3% / 40,6% / 0% |

  Đây là mức dùng, chưa chứng minh là cần. Không có tệp profile cho mạng IMPALA hay old4m.
- Trái là cần ở 2-1: Mario phải lùi lên lò xo. Ở mạng 8 màn bước 9.003.008, xác suất "trái" ở tường tăng từ 0,016 lên 0,176 khi đứng lâu (`docs/extension-directions.md`, thí nghiệm cắt lượt 2-1). Các màn mê cung 4-4, 7-4, 8-4 phải quay đầu (`mario_prior_work.md` Mục 2).

**Suy luận.**
- **Vì sao `right_only` giúp 2-3:**
  - bỏ "chỉ A", một nửa của cặp lệch hay gặp nhất;
  - trần entropy thấp hơn (1,61 so với 1,95), nên cùng β thì xác suất rải sang hành động vô ích ít hơn;
  - khám phá đầu lượt ít phí: chính sách đều có 4/5 hành động tiến phải, so với 4/7.
- **Cái mất khi bỏ "chỉ A" và "trái":**
  - Không còn nhảy tại chỗ, cũng không còn giữ A giữa không trung mà không tăng tốc sang phải; trong `right_only`, mọi cú nhảy đều có R.
  - Có NOOP để đứng chờ, nhưng không lùi được trước lửa Bowser hay búa.
  - Theo bảng trên, mạng 8 màn dùng "chỉ A" nhiều. Bỏ nó có rủi ro thật ở 1-4, 5-1, 5-2, và chắc chắn hỏng 2-1 nếu sau này thêm lại 2-1.
- **Mạng 8 màn cần gì:** `simple`. Muốn một tập riêng (ví dụ `simple` bỏ trái) thì đề chỉ cho "đổi tập hành động trong số các tập có sẵn" (Mục 3.4), nên phải hỏi thầy.

**Chỗ còn trống.**
- Chưa có lượt `right_only` nào trên 1-4 hay 5-2.
- Chưa biết "chỉ A" ở 5-2 là cần (nhảy tránh búa) hay chỉ là thói quen.

## 6. Thưởng khám phá (ICM, curiosity, RND)

**Kết luận.** Không đáng làm lúc này. Thưởng x dày; các nút thắt còn lại là canh nhịp và chắc tay, không phải tìm trạng thái mới.

**Bằng chứng ngoài.**
- Theo `hard_obstacles.md` Mục 4 (không mở lại):
  - Pathak và cộng sự (ICML 2017): ICM trên Mario, chỉ dùng thưởng tò mò, qua hơn 30% Level-1; một hố cần chuỗi 15–20 phím chính xác thì tò mò không giải được.
  - Burda và cộng sự (ICLR 2019): khi thưởng ngoài dày thì "intrinsic rewards generally should not help".
  - Taïga và cộng sự (ICLR 2020): trên các trò dày, RND/ICM chỉ ngang ε-greedy.
- Burda, Edwards, Storkey & Klimov, RND (arXiv 1810.12894, tóm tắt): thưởng là sai số dự đoán đặc trưng của một mạng ngẫu nhiên cố định, kèm cách trộn thưởng trong và thưởng ngoài; vượt người trung bình ở Montezuma.

**Bằng chứng trong kho.**
- Chỗ cụt 5-2 của `eight-from-scratch` (tỉ lệ qua khoảng 0,5% khi mới gặp, entropy 0,41 ở đoạn đó) là bài toán khám phá cục bộ thật (`docs/more-levels.md`, Mục 10.9–10.10).
- Nhưng mạng IMPALA qua được hố này từ 3,0M mà không cần thưởng thêm. Lượt đó có bật bắt đầu lại, và không tách được phần đóng góp của nó (Mục 3).
- Các lượt hỏng còn lại phần lớn khóa theo pha hoặc do lấy mẫu, tức kỹ năng đã có (Mục 4; `docs/optimize-1-1.md` Mục 27.1; `docs/more-levels.md` Mục 9.3).

**Suy luận.**
- RND có thể giúp phát hiện và phá chỗ cụt sớm hơn. Nhưng nó thêm một mạng, một hệ số trộn và thường cần một đầu giá trị riêng (`hard_obstacles.md` Mục 4, NGU/Agent57).
- Chi phí cài đặt và chỉnh khoảng 1–2 ngày, rủi ro làm nhiễu chính sách được chấm.
- Luật: thưởng tính từ khung hình chỉ lúc học có thể coi là "wrapper định hình phần thưởng" (đề, Mục 3.4), nhưng nó dùng một mạng học thêm. Cần hỏi thầy.

**Chỗ còn trống.** Không có số đo nào của thưởng khám phá trên Mario khi có thưởng ngoài, ở mức tỉ lệ chạm cờ.

## Đề xuất, xếp theo lợi ích trên chi phí

Tốc độ dùng để tính: IMPALA 8 màn khoảng 390 bước/giây, tức 10M bước khoảng 7 giờ; một lượt Nature một màn khoảng 580 bước/giây. "Ngưỡng nhiễu" là ±13 lượt trên 200 cho một màn, và khoảng 12 lượt giữa hai seed (bản tóm tắt chung).

| # | Đề xuất | Hiệu quả mong đợi | Chi phí | Luật | Cách kiểm | Độ tin |
|---|---|---|---|---|---|---|
| 1 | `episode_probs` dùng độ dài trung bình **mọi** lượt của màn (cả lượt bắt đầu lại), hoặc chỉnh theo số bước thật của đoạn thu trước | Màn khó nhận đủ phần bước mục tiêu (+7–13%). Tác động lên Y có lẽ 0–5 lượt mỗi màn khó, dưới ngưỡng nhiễu | Khoảng 5 dòng trong `train_joint.py` và 1 bài kiểm; 0 bước học thêm | Được phép (vòng học của nhóm, không đụng `evaluate.py`) | Ở lượt kế tiếp: `steps_*/share_*` trong `allocation.csv` phải nằm trong 1,00 ± 0,03 | Cao về cơ chế, thấp về Y |
| 2 | Thêm cột `noop` (và `x0`) vào `episodes.csv` cho lượt từ đầu màn | Đo được việc hỏng theo pha ngay lúc học, bắt sớm kiểu 1-4 | 3–5 dòng | Được phép | Kiểm hoán vị như Mục 4 trên dữ liệu học | Cao (công cụ đo) |
| 3 | Lấy mẫu NOOP theo tỉ lệ hỏng cho lượt từ đầu màn: p(n) ∝ sàn + (1 − tỉ lệ chạm cờ của n), thống kê theo (màn, n), cập nhật bằng `set_attr` như `level_probs` | Nhắm thẳng vào các pha hỏng chắc: 1-4 có 48/200 lượt hỏng ở 7 giá trị NOOP; 5-2 có 36/54 lượt ở 5 giá trị | Khoảng 40 dòng và bài kiểm. Phép thử: 1-4 một màn, 2 nhánh × 2 seed × khoảng 1M bước, khoảng 2 giờ (Nature) | Được phép: học theo chương trình trên điểm xuất phát, chỉ lúc học. Nên ghi rõ trong báo cáo vì nó dựa trên giao thức NOOP công khai | Giữ mọi thứ khác. Thước đo: Y, số giá trị NOOP hỏng ≥ 60%, p hoán vị. Thắng nếu số giá trị xấu giảm ở cả hai seed và Y không giảm quá 12. **Điều kiện để phép thử có nghĩa:** nhánh đối chứng phải tự cho thấy hỏng theo pha (p hoán vị < 0,01). old4m ở 1-4 không có kiểu hỏng này (p 0,73). Nếu đối chứng không có, chuyển sang 5-2 hoặc rẽ nhánh từ mạng IMPALA | Trung bình |
| 4 | Bỏ điểm bắt đầu lại "chắc chết": sau u lần dùng (ví dụ 2–3) mà không lần nào chạm cờ hay qua được x chết cũ thì loại; hoặc giữ điểm khi tỉ lệ thành công nằm trong [0,1; 0,9] (Florensa). Đây là bản rẻ hơn của đề xuất ưu tiên kho theo sai số TD ở `docs/optimize-1-1.md` Mục 27.2 | Thu hồi các lần bắt đầu lại phí (1-4 có 1.393 lần ở 5–8M, 0–2% chạm cờ); cho kho chỗ cho điểm mới | Khoảng 20 dòng trong `FailureRestart` và bài kiểm. Kiểm trên 8 màn: rẽ nhánh từ checkpoint 5,0M của lượt IMPALA, nếu checkpoint đó còn trong WSL (bản chép Windows không có thư mục `checkpoints/`). 2 nhánh × 2 seed × 5M bước = 20M bước, khoảng 14 giờ. Từ đầu thì khoảng 28 giờ | Được phép (mẹo đã có, chỉ lúc học) | Thước đo: chạm cờ của lượt bắt đầu lại ở vùng Bowser, tỉ lệ chết của lượt từ đầu màn ở x 2.048–2.303, Y của 1-4 và 5-2. H1 ở 2-3 là bằng chứng ngược: kỳ vọng thấp | Thấp–trung bình |
| 5 | γ riêng 0,95 (λ 0,95, thưởng tự nhân 0,5) cho 5-2 và 5-1 bằng `algo.per_level`. Có thể thêm 1-4, nhưng lỗi ở 1-4 là mù pha nên γ khó sửa được (Mục 1) | Giảm ngưỡng "liều thay vì chờ" khoảng 1,5–1,7 lần ở các chỗ canh nhịp | Chỉ đổi cấu hình. Kiểm 8 màn từ đầu: 2 nhánh × 2 seed × 10M bước, khoảng 28 giờ; hoặc rẽ nhánh từ 5,0M (nếu còn checkpoint), khoảng 14 giờ | Được phép (siêu tham số) | Giữ mọi khóa khác. Thước đo: Y từng màn, chết ở Bowser và Búa Bro. Thắng nếu 1-4 hoặc 5-2 tăng ≥ 13 ở cả hai seed mà không màn nào tụt quá 13. Bằng chứng ngược: phép thử 1 | Thấp–trung bình |
| 6 | Tăng trọng số chết theo lịch (2 → 4–6 sau khoảng 5M) | Giảm rủi ro ở chỗ cần chờ, không làm Mario ngại thử lúc đầu | Khoảng 15 dòng (khóa lịch trọng số) và bài kiểm; kiểm như #5 | Được phép (trọng số thưởng, tái tạo từ cấu hình) | Như #5 | Thấp (mới là tính toán) |
| 7 | Sticky actions ς 0,1–0,25 chỉ lúc học | Chống lộ trình cố định, theo kiểu làm bền của Go-Explore | Khoảng 15 dòng; kiểm như #3 | **Được phép nhưng mơ hồ.** Hỏi thầy: "Có được thêm nhiễu hành động chỉ trong khối `if not eval_mode:` không?" | Như #3, thêm 2-3 để xem có hại cú nhảy chính xác không | Thấp, dấu chưa biết |
| 8 | Giữ nguyên: cắt 200 với bootstrap, `noop_max` 30, thưởng cờ 2,0, trọng số thời gian 1, `simple` cho 8 màn, `right_only` cho 2-3 | – | 0 | – | – | Cao |
| 9 | Không làm: đổi sang định hình theo thế năng; ICM/RND (mơ hồ về luật); `complex`; `right_only` cho mạng 8 màn | – | – | RND/ICM: mơ hồ; tập hành động tự đặt: không có trong danh sách | – | Trung bình–cao |

**Cho từng màn yếu của mạng 8 màn:**
- **3-1, x 2.900–3.099:** không hỏng theo pha (p 0,33). Lượt bắt đầu lại ở x0 2.800 chạm cờ 0,83, tức cơ chế đang giúp. Ở mạng IMPALA, Y 187 so với 174 của mạng cũ. Không cần mẹo mới; #1 cho thêm bước.
- **5-1, x khoảng 700 và 1.800–1.999:** đây là chỗ hỏng của old4m (18/200 lượt). Mạng IMPALA chỉ còn 9/200 lượt hỏng, 6 lượt trong đó ở NOOP 13–14 và đúng x 1.749. #3 nhắm vào đúng chỗ này.
- **5-2, x 1.800–2.099 (Búa Bro):** hỏng theo pha ở cả hai mạng. Mạng IMPALA còn một cụm thứ hai ở x 885–1.079. Thứ tự: #2 → #3 → #5.
- **1-4 (Bowser), nay là màn yếu nhất của mạng IMPALA:** hỏng hoàn toàn theo pha. Cả 48 lượt chết ở x 2.228–2.232 sau đúng 187 bước, kèm điểm bắt đầu lại chắc chết. Thứ tự: #2 → #3 → #4. Trước đó nên xem khung hình ở một NOOP xấu để biết lối thắng là chờ hay đổi nhịp nhảy.
- **Chỗ cụt 5-2 của lượt từ đầu (x khoảng 2.410, 202 bước):**
  - Đo tỉ lệ qua từng vùng ngay từ chặng 1, như `docs/more-levels.md` Mục 10.10 đã đề nghị. Khi một vùng biên có ≥ 100 lượt tới mà tỉ lệ qua < 2% suốt 0,5M bước, đó là dấu hiệu cụt.
  - Cách phá cụt theo Salimans & Chen là bắt đầu lại xa hơn rồi lùi dần khi đạt ≥ 20% thành công. Hiện chưa có bằng chứng trong kho rằng nó cần: mạng IMPALA qua được với `failure_restart` hiện có.

## Điều chưa biết

- Nguyên nhân 1-4 sụp ở 5,0–5,5M trong lượt IMPALA. Có thể là xung đột với 5-2 (5-2 bắt đầu lên đúng lúc đó: 0,09 → 0,31), có thể là ngẫu nhiên. Cần lượt thứ hai.
- Lối thắng ở các pha xấu của 1-4 và 5-2 có cần chờ hay lùi không. Cần xem khung hình bằng `experiments/death_look.py` trên các giá trị NOOP xấu.
- Hiệu ứng thật của mô hình "liều thay vì chờ" (Mục 1): mới là tính toán hai nhánh, chưa đo trên lợi thế của mạng.
- `nes_py` có khôi phục bộ đệm màn hình khi `_restore` không.
- Tỉ lệ cắt lượt chỉ là ước lượng từ phần dư.
- Hội nghị của JSRL: `hard_obstacles.md` ghi ICML 2022; mình chưa kiểm lại.

## Nguồn

**Nguồn ngoài mở trong phiên này:**
- Machado, Bellemare, Talvitie, Veness, Hausknecht & Bowling (2018), "Revisiting the Arcade Learning Environment", JAIR. https://arxiv.org/abs/1709.06009. Đọc Mục 5.2–5.3, tr. 12–15 (PDF trích chữ).
- Pardo, Tavakoli, Levdik & Kormushev (2018), "Time Limits in Reinforcement Learning", ICML. https://ar5iv.labs.arxiv.org/html/1712.00378. Mục 2, 3, 3.1, 4, đọc qua công cụ tóm tắt.
- Salimans & Chen (2018), "Learning Montezuma's Revenge from a Single Demonstration". https://ar5iv.labs.arxiv.org/html/1812.03381. Mục 2, 4.1, 4.2, đọc qua công cụ tóm tắt.
- Kanervisto, Scheller & Hautamäki (2020), "Action Space Shaping in Deep Reinforcement Learning", IEEE CoG. https://ar5iv.labs.arxiv.org/html/2004.00980. Mục II-C, các phần thí nghiệm và phần lời khuyên, đọc qua công cụ tóm tắt.
- Wiewiora (2003), "Potential-Based Shaping and Q-Value Initialization are Equivalent", JAIR 19. https://www.jair.org/index.php/jair/article/view/10338. Chỉ tóm tắt.
- Burda, Edwards, Storkey & Klimov (2018), "Exploration by Random Network Distillation". https://arxiv.org/abs/1810.12894. Chỉ tóm tắt.
- Jiang, Grefenstette & Rocktäschel (2020/2021), "Prioritized Level Replay". https://arxiv.org/abs/2010.03934. Chỉ tóm tắt.

**Nguồn ngoài dẫn qua `research_notes/Mario PPO paper review/hard_obstacles.md` và `mario_prior_work.md`** (không mở lại):
- Ng, Harada & Russell (1999), ICML. https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf
- Grzes (2017), AAMAS. https://www.cs.kent.ac.uk/people/staff/mg483/documents/grzes17goals-in-pbrs.pdf
- Florensa và cộng sự (2017), Reverse Curriculum Generation, CoRL. https://ar5iv.labs.arxiv.org/html/1707.05300
- Resnick và cộng sự (2018), Backplay. https://ar5iv.labs.arxiv.org/html/1807.06919
- Ecoffet và cộng sự (2021), Go-Explore, Nature. https://arxiv.org/abs/2004.12919
- Uchendu và cộng sự, Jump-Start RL. https://ar5iv.labs.arxiv.org/html/2204.02372
- Tavakoli và cộng sự (RLDM 2019), restart distributions. https://arxiv.org/abs/1811.11298
- Pathak và cộng sự (2017), ICM, ICML. https://arxiv.org/abs/1705.05363
- Burda và cộng sự (2019), Large-Scale Study of Curiosity-Driven Learning, ICLR. https://arxiv.org/abs/1808.04355
- Taïga và cộng sự (2020), On Bonus-Based Exploration Methods in the ALE, ICLR. https://arxiv.org/abs/1908.02388

**Mã nguồn đọc trực tiếp** (trong `.venv`):
- `mo_gymnasium/envs/mario/mario.py` (mo-gymnasium 1.3.2): định nghĩa phần thưởng véc-tơ và hệ số 5/150.
- `gym_super_mario_bros/actions.py` (7.4.0): các tập hành động.
- `gymnasium/wrappers/stateful_observation.py` (1.4.0): `FrameStackObservation`, `padding_type="reset"`.
- `nes_py/nes_env.py` (8.2.1): `reset` khôi phục bản lưu.

**Trong kho:**
- `mario_ppo/env.py`, `mario_ppo/wrappers.py`, `mario_ppo/train_joint.py`, `mario_ppo/evaluate.py`.
- Các cấu hình đã nêu trong `configs/`.
- Lượt chạy: `runs/8-levels/impala-opt-10m-seed1/` (bản chép, chưa commit), `runs/more-levels/eight-from-old-4m/`, `runs/more-levels/eight-from-scratch/`, `runs/8-levels/from-scratch-10m/` và `runs/more-levels/nine-from-scratch/` (tệp profile), `runs/2-3/tuning/*` (41 thư mục có `episodes.csv`), `runs/eval-seeds/multi8-*`, các tệp `eval/profile/*.json`, `sampling-errors/bins.json`, `noop-sweep/sweep.txt`.
- Tài liệu: `docs/optimize-1-1.md`, `docs/more-levels.md`, `docs/extension-directions.md`, `docs/inside-the-network.md`, `docs/reports/report-1-4.md`, `report-3-1.md`, `report-5-1.md`, `report-5-2.md`.
