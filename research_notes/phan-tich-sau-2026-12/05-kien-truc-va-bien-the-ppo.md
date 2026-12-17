# Kiến trúc mạng, biến thể trong họ PPO và tốc độ huấn luyện trên máy RTX 5060 Ti

Ghi ngày 16/12/2026; đọc mã (`model.py`, `ppo.py`, `train_joint.py`, `evaluate.py`, `env.py`, `wrappers.py`, `experiments/impala_cost.py`, `gpu_bench.py`), tài liệu nhóm (`de-bai.md`, `docs/config-review.md`, `docs/more-levels.md`, `docs/optimize-1-1.md` Mục 32, hai ghi chú ở `research_notes/Mario PPO paper review/`) và nhật ký của 17 lượt 2-3 cùng 3 lượt 8 màn; không huấn luyện, không chấm điểm, không chạy benchmark nào, mọi con số tính lại từ nhật ký có sẵn.

## Tóm tắt

1. **Lượt 8 màn IMPALA "opt" đã chạy xong (19:01) và đã được chấm (19:15).** Không còn "đang chạy" như bản giao việc ghi.
   - Y tổng 1.472/1.600. Mạng 8 màn Nature đang nộp được 1.498/1.600. Chênh −26 nằm trong độ nhiễu ±27.
   - Từng màn thì lệch rõ: 1-4 được 152/200 (Nature 193), 5-2 được 146/200 (Nature 167). Ngược lại 3-1 tăng +13, 5-1 tăng +9.
   - Lệnh chấm của đề: 5-2 chỉ được **15/20, trượt**, nên lượt này qua 7/8 màn. Mạng Nature qua 8/8.
   - Lượt này đổi bảy thứ cùng lúc và chỉ có một seed. Vì vậy nó không chứng minh được gì về kiến trúc, theo cả hai chiều.
2. **Cặp so sánh sạch duy nhất là 2-3 hai chặng (`impala-*` với lượt Nature cùng công thức), chỉ khác đúng khóa `model.arch`.**
   - IMPALA tới tỉ lệ chạm cờ 0,7 lúc học ở 1,08–1,13M bước. Nature cần 1,25–1,61M, tức IMPALA nhanh hơn khoảng 20%.
   - Đây là 2 lượt so với 3 lượt, tách hẳn nhau ở ngưỡng 0,7, nên kiểm định hạng một phía chỉ cho p = 0,1. Một lượt Nature còn chạy trên máy cũ.
   - Y cuối: 187 so với 178 (trung bình). Hiệu +9 nhỏ hơn độ lệch giữa các seed Nature (162–190).
   - Kết luận đúng mức: có dấu hiệu yếu rằng IMPALA hiệu quả mẫu hơn, đúng chiều với tài liệu. Chưa có bằng chứng nó nâng trần điểm.
3. **Đợt g92 không so được kiến trúc.**
   - Cấu hình Nature Target-H và IMPALA Target-H khác nhau ở ba khóa: `lr_max`, H* và `beta_min`.
   - Biến thể Nature taper được 185/191, đã bằng IMPALA (192/188). Gộp 380 lượt: IMPALA 367/351, Nature taper seed 2 là 364.
4. **"Nature-CNN quá hẹp cho 8 bối cảnh" không có số liệu đỡ.**
   - Mạng Nature đã giữ cả 8 màn ở mức ≥ 0,835 (Y), và explained variance của nó tăng từ khoảng 0,70 lên 0,86 trong lượt.
   - Dòng 0,52 chỉ là một dòng lẻ: 49/1.464 dòng dưới 0,6.
   - Explained variance cao hơn của IMPALA (0,83 so với 0,75) chủ yếu do λ 0,95 so với 1,0, nên không dùng để so kiến trúc được.
   - Lượt IMPALA cũng quên: 1-4 tụt từ 0,87 xuống 0,40 giữa lượt và kẹt ở đó 2,5M bước, dù được tới 20–30% số bước. Nghẽn chính là nhiễu chéo và độ ổn định khi học nhiều màn, không phải sức chứa.
5. **Trên GPU, IMPALA gần như "miễn phí" về thời gian.** Điều này trái với `docs/config-review.md` Mục 5 và dự báo ở `architecture_and_eval.md` Q1 (130 bước/giây, 21 giờ).
   - Theo hồi quy trên nhật ký (không phải đo trực tiếp), mỗi bước gradient (mini-batch 256) của IMPALA tốn khoảng 24 ms ở lượt 8 màn chạy một mình, và 48 ms ở đợt 2-3 hai lượt chia GPU. Nature tốn 4–5 ms.
   - Phần cập nhật chiếm 22% vòng ở lượt 8 màn IMPALA (35% cuối lượt), và 5–9% với Nature.
   - Lượt 10M bước 8 màn IMPALA chạy 6,25 giờ, 444 bước/giây.
6. **Phần lớn thời gian là trình giả lập CPU, không phải GPU.**
   - Máy có Ryzen 7 7700, 8 lõi / 16 luồng.
   - Ở 2-3, một lượt 16 môi trường chạy một mình thu khoảng 800 bước/giây. Hai lượt song song (32 môi trường) thu tổng khoảng 1.020, tức chỉ hơn khoảng 27%.
   - Vậy trần thu của máy với công việc 2-3 và chuỗi wrapper hiện tại khoảng 1.000–1.100 bước/giây. Lượt 8 màn chạy một mình chỉ thu khoảng 570 bước/giây.
   - Mọi cách tăng tốc phía GPU (AMP, compile, bớt epoch) chỉ được tối đa 1,05–1,35 lần.
7. **Mới, cần kiểm lại trực tiếp: theo trang tài liệu EnvPool, bản v1.2.9 (06/12, năm suy ra là 2026) có `mo-supermario-v0` với trình giả lập NES riêng.** Điều này trái với ghi chú cũ (không có backend NES) và với tiền đề của bản giao việc.
   - Ghi chú phát hành không nhắc tới Mario. Thông tin chỉ đến từ một trang tài liệu, đọc qua bộ tóm tắt.
   - Trang đó không ghi phép kiểm khớp với bản gốc cho Mario.
   - Dùng nó phải viết lại các mẹo dựa trên `nes_py` (save state, RAM), và có rủi ro lệch khung hình so với `evaluate.py`.
   - Cần hỏi thầy trước, và phải kiểm khớp từng khung hình trước khi học.
8. **Về các biến thể PPO, đúng luật và đáng thử nhất là LayerNorm (rẻ) và thí nghiệm kiến trúc sạch.**
   - LSTM không làm được mà không sửa `evaluate.py`: `act()` gọi từng bước, không có trạng thái, không có tín hiệu đầu lượt.
   - BatchNorm và dropout là bẫy, vì `train_joint` thu dữ liệu ở `model.eval()` mà cập nhật ở `model.train()`.
   - PopArt ít giá trị, vì lợi tức mỗi lượt của 8 màn cùng thang (73–118).

## Hiện trạng trong dự án

- **Mạng.** `ActorCritic(n_actions, in_channels, arch)` trong `mario_ppo/model.py`. Có hai thân:
  - "nature": 3 conv rồi FC 512, 1.688.232 tham số, 9,35 triệu phép nhân-cộng (MAC) mỗi ảnh;
  - "impala": 3 tầng × (conv 3×3, max-pool, 2 khối dư), FC 256, 1.091.288 tham số, 54,2 triệu MAC.

  Hai số trên tính lại bằng hook trên chính `model.py`.
  - IMPALA tốn gấp 5,8 lần phép tính nhưng chỉ có 0,65 lần tham số. 91% tham số của IMPALA và 95% của Nature nằm ở lớp FC.
  - Thân IMPALA cứng 84×84 (`size = 84` trong `_impala_body`). Đổi `env.size` thì lớp FC sai kích thước.
  - Checkpoint IMPALA nặng 13,1 MB, Nature 20,3 MB (tham số cùng hai mômen Adam).
- **Đầu dùng chung thân.** `policy` (gain 0,01) và `value` cùng nhận đặc trưng; `act()` lấy mẫu Categorical.
- **Chấm.**
  - `evaluate.load_model` dựng lại mạng bằng `ActorCritic(len(ACTION_SETS[...]), in_channels=frame_stack, **cfg.get("model", {}))`, nên mọi biến thể kiến trúc chỉ cần một khóa trong `model:`.
  - `run_episodes` gọi `model.eval()`, rồi gọi `model.act(obs[None])` mỗi bước với batch 1 trên CPU (`device="cpu"` mặc định), không truyền trạng thái nào.
- **Vòng học (`train_joint.py`).** Một vòng gồm hai phần: thu T × N bước, trong đó mỗi bước gọi `model.act` trên GPU rồi `envs.step` qua `AsyncVectorEnv(context="forkserver")`; sau đó cập nhật trên GPU. Khi bật `failure_restart`, `prepare_restart_chains` được gọi bất đồng bộ trong lúc GPU cập nhật.
- **Vì sao Nature là mặc định.** `docs/config-review.md` (26/11) đo trên CPU torch: một bước gradient IMPALA tốn 924–939 ms so với 76–97 ms của Nature, nên khuyên "không đổi sang IMPALA khi còn chạy trên CPU". `docs/optimize-1-1.md` Mục 1 xếp kiến trúc vào "ngoài phạm vi".
- **Đã thử IMPALA.**
  - 2-3 hai chặng, 2 seed (05–06/12; `docs/optimize-1-1.md` Mục 32.3).
  - 2-3 một chặng Target-H, 2 seed (16/12, `configs/group-2-3-impala-ro-g92-targeth.yaml`).
  - 8 màn một chặng 10M (16/12, `configs/group-8-levels-impala-opt.yaml`).

## 1. Nature-CNN với IMPALA-CNN: đo được gì trong kho

**Kết luận.**
- Số liệu hiện có chỉ ủng hộ một điều: **IMPALA học nhanh hơn trên mỗi bước khoảng 15–20%** trên 2-3, ở cặp sạch hai seed so với ba seed.
- Không có so sánh nào cho thấy IMPALA nâng điểm chấm cuối vượt nhiễu.
- Lượt 8 màn IMPALA không phải thí nghiệm kiến trúc.
- Trên GPU, giá thời gian của IMPALA chỉ khoảng +15–35% mỗi lượt, nên lý do cũ để không dùng IMPALA không còn.

**Bằng chứng ngoài** (các ý dưới lấy từ `research_notes/Mario PPO paper review/architecture_and_eval.md` Q1–Q2; tôi không mở lại các bài này trong phiên):
- IMPALA (Espeholt và cộng sự, 2018): thân sâu (15 conv) gấp khoảng 2 lần trung vị điểm Atari-57 so với thân nông.
- CoinRun (Cobbe và cộng sự, 2019, Bảng 1):
  - với 100 màn huấn luyện, Nature và IMPALA đều đạt khoảng 99,4% trên tập học;
  - khoảng cách chỉ mở ra khi số màn lên hàng nghìn (Nature còn khoảng 89–90%, IMPALA khoảng 98%).
- Procgen (Cobbe và cộng sự, 2020): IMPALA rộng ×2, ×4 (tốc độ học chia √k) cải thiện cả hiệu quả mẫu lẫn tổng quát hóa; Nature-CNN "gần như không học được" trên Procgen 64×64.
- Hilton, Tang, Schulman 2023, Mục 5.2 ("Cost-efficient reinforcement learning", tr. 14 bản PDF arXiv v2, tôi đã đọc trong phiên):
  - Khi tính cả chi phí chạy môi trường vào tổng chi phí, bài kết luận rằng khi học từ đầu, dùng một mô hình rẻ hơn nhiều so với môi trường thường là không hiệu quả. Đây là phần diễn đạt lại của tôi.
  - Bối cảnh: Procgen, PPG-EWMA, IMPALA-CNN với độ rộng thay đổi.

**Bằng chứng trong kho.**

*(a) Cặp sạch: 2-3 hai chặng, `simple`, chỉ khác `model.arch`.* Lệnh `diff` hai `config.yaml` chỉ ra khác `model.arch` và `run_dir`. Chặng 1 đi tới 1.843.200 bước, chặng 2 tới 2.457.600.

| Chỉ số (seed) | Nature: gốc nhóm / C1 / C2 | IMPALA: s1 / s2 |
|---|---|---|
| Lúc học tới 0,5 (9 dòng) | 0,83 / 0,91 / 0,83M | 0,70 / 0,74M |
| Lúc học tới 0,7 | 1,30 / 1,61 / 1,25M | 1,13 / 1,08M |
| Lúc học tới 0,8 | 1,65 / không tới / 1,35M | 1,31 / 1,29M |
| Y sau chặng 1 | 167 / 150 / 176 | 176 / 182 |
| Y cuối (2,46M) | 183 / 162 / 190 (trung bình 178) | 192 / 182 (trung bình 187) |
| Đề (20 lượt, 2026) | 18 / 16 / 20 | 18 / 19 |
| Entropy ở 1,2M / 1,84M | 0,47–0,41 / 0,31–0,27 | 0,67–0,55 / 0,36–0,35 |
| Số bước gradient trung bình mỗi lần cập nhật (tối đa 80) | 44,7 / 49,3 / 48,6 | 33,8 / 34,1 |
| Trung vị KL / lr² ở 0–0,6M | 8,8e4 / 4,9e4 / 4,9e4 | 9,5e4 / 1,0e5 |
| Explained variance, 50 dòng cuối chặng 1 | 0,88 / 0,86 / 0,81 | 0,85 / 0,81 |

Nguồn: `runs/2-3/tuning/{batch2048-restart-1.84m-seed1, rerun-batch2048-restart-1.84m-seed1, batch2048-restart-1.84m-seed2, impala-batch2048-restart-1.84m-seed{1,2}}`, chặng 2 ở `*-cont-gamma95sharp-2.46m-*`.
- Gộp 380 lượt (`docs/optimize-1-1.md` Mục 32.4): IMPALA s1 357, Nature C2 361, lượt B 348. Không tách được nhau.
- Lượt "gốc nhóm" chạy trên máy cũ, các lượt còn lại trên máy mới. Lượt IMPALA chạy cùng 3–5 lượt khác, nên bước/giây của nó (144 rồi 245) không dùng để so.
- Lưu ý cách tính giờ: chặng 2 của IMPALA chỉ tốn 0,70 giờ, không phải 2,79 giờ. `sps` trong `progress.csv` là trung bình từ lúc nối tiếp, không phải từ bước 0.

*(b) Hai đặc điểm của IMPALA thấy ở cả hai đợt.*
- **Entropy cao hơn ở cùng bước:**
  - cặp sạch: khoảng ×1,4 ở 1,2M và ×1,2 ở 1,84M. Chỉ con số này là hiệu ứng của kiến trúc;
  - đợt g92, ở 1,84M: 0,40–0,42 so với 0,23–0,30, tức ×1,5. Nhưng trước 1,84M hai bên đã khác `lr_max`, nên con số này không gán riêng cho kiến trúc được.

  Ghi chú "~1,6x" trong `configs/group-2-3-impala-ro-g92-targeth.yaml` gần với con số ×1,5 của đợt g92. Dù sao entropy của IMPALA vẫn cao hơn, nên H* của Target-H phải đặt riêng cho từng kiến trúc. Đó cũng là một lý do làm đợt g92 không so được.
- **KL nhạy hơn với tốc độ học (KL/lr² cao hơn khoảng 1–2 lần), nên `target_kl` cắt sớm nhiều hơn.** IMPALA chạy 34 bước gradient mỗi lần cập nhật, Nature 45–49. `lr_control` tự bù bằng cách hạ lr (trung bình 0,6–1,2M: IMPALA 2,1–2,7e-4, Nature 2,8–3,6e-4). Nhờ vậy IMPALA cũng tốn ít bước gradient hơn mỗi vòng.

*(c) Đợt g92 (một chặng, `right_only`, 2 lượt song song mỗi đợt theo `~/PPO-Mario-wsl/run_opt_23.sh`).*

| Cấu hình | Y seed 1 / 2 | Y ở 1,95M | 10 seed | Gộp 380 | Bước/giây mỗi lượt |
|---|---|---|---|---|---|
| Nature Target-H (`lr_max` 8e-4, H* 0,153, β_min −0,005) | 172 / 184 | 160 / 169 | – | – | 474 / 481 |
| Nature taper −0,005 → 0 | 185 / 191 | 160 / 185 | – / 191 | – / 364 | 468 / 469 |
| IMPALA Target-H (`lr_max` 4e-4, H* 0,185, β_min −0,006) | 192 / 188 | 169 / 167 | 193 / 182 | 367 / 351 | 348 / 350 |

Nguồn: `runs/2-3/tuning/*g92*`, `runs/eval-seeds/2-3-*g92*`.
- So IMPALA với Nature Target-H là so ba khóa cùng lúc. So với Nature taper thì hiệu chỉ +2 Y.
- Đây là bằng chứng rằng **công thức entropy cuối lượt quan trọng ngang hoặc hơn kiến trúc** ở 2-3, không phải bằng chứng cho IMPALA.

*(d) Lượt 8 màn IMPALA "opt", 9.998.336 bước.* So với lượt Nature đang nộp (`runs/more-levels/eight-from-old-4m`):

| Màn | 1-1 | 1-4 | 3-1 | 3-2 | 4-1 | 5-1 | 5-2 | 6-1 | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| Nature, Y | 197 | 193 | 174 | 191 | 196 | 182 | 167 | 198 | 1.498 |
| IMPALA opt, Y | 200 | **152** | 187 | 197 | 200 | 191 | **146** | 199 | 1.472 |
| Nature, đề 2026 | 20 | 19 | 16 | 20 | 20 | 17 | 20 | 20 | 8/8 |
| IMPALA opt, đề 2026 | 19 | 17 | 19 | 20 | 20 | 19 | **15** | 18 | 7/8 |

Nguồn: `runs/8-levels/impala-opt-10m-seed1/eval/*.json` (bản sao trong repo, chưa commit), `runs/more-levels/eight-from-old-4m/eval/`, `runs/eval-seeds/multi8-*`.
- Với tỉ lệ ước từ Y, xác suất qua 16/20 ở một lần chấm mới (phép tính nhị thức) là:
  - IMPALA opt: 5-2 0,34, 1-4 0,46;
  - Nature: 5-2 0,78, 3-1 0,89.
- So với `eight-from-old-4m`, lượt này đổi cùng lúc bảy thứ: kiến trúc, λ 1,0 → 0,95, lô 16 × 256 → 16 × 128, `lr_control`, `failure_restart`, `target` 0,90 → 0,95 cùng Target-H, và một chặng thay hai chặng (không có 2-1 lúc đầu). Thêm nữa, mỗi bên chỉ một seed. Không gán được chênh lệch nào cho kiến trúc.
- Chi phí riêng $c_i$ (bước riêng tới khi chạm cờ lúc học ≥ 0,8, làm mượt 9 dòng; cách tính của `docs/more-levels.md` Mục 1, tôi tính lại từ `allocation.csv`):

  | Lượt | 4-1 | 1-4 | 3-2 | 1-1 | 6-1 | 5-1 | 3-1 | 5-2 |
  |---|---|---|---|---|---|---|---|---|
  | IMPALA opt | 184k | 211k | 274k | 283k | 448k | 655k | 1.096k | 2.115k |
  | Nature `from-scratch-10m` (có 2-1) | 517k | – | 523k | 353k | 436k | 1.173k | 1.047k | 1.511k |
  | Nature `eight-from-scratch` (tới 6,5M) | 563k | 240k | 345k | 571k | 406k | không tới | không tới | không tới |

  - So với `from-scratch-10m`:
    - rẻ hơn: 4-1 (0,36 lần), 3-2 (0,52), 5-1 (0,56), 1-1 (0,80);
    - ngang: 3-1 (1,05), 6-1 (1,03; so với `eight-from-scratch` là 1,10);
    - đắt hơn: 5-2 (1,40), và 5-2 nuốt 2,17M bước riêng (22%).
  - Hai lưu ý khi so:
    - `steps_*` tính cả bước của các lượt bắt đầu lại;
    - mỗi dòng của lượt IMPALA chỉ là 2.048 bước (các lượt cũ 4.096), nên 9 dòng làm mượt chỉ bằng nửa cửa sổ, làm điểm vượt ngưỡng sớm hơn một chút.
  - Chiều chung khớp với ý "IMPALA hiệu quả mẫu hơn", nhưng bị trộn với λ, lô và `failure_restart`.

**Suy luận.**
- Hiệu +9 Y của cặp sạch là khoảng 0,7σ với σ giữa các seed khoảng 12. Muốn thấy hiệu này ở mức 5% cần khoảng 30 lượt mỗi bên, như `docs/optimize-1-1.md` Mục 32.3 đã tính. Vì vậy, với tài nguyên hiện có, chỉ đo được **hiệu quả mẫu** (bước tới ngưỡng lúc học), không đo được trần điểm.
- Điều này khớp với CoinRun: với ít màn, cả hai thân đều chạm trần; IMPALA chỉ tới đó nhanh hơn.
- Theo Hilton 2023 Mục 5.2, dùng mạng rẻ hơn nhiều so với môi trường thường không hiệu quả. Trên máy này:
  - Nature tốn khoảng 0,12 ms cập nhật cho mỗi bước tác tử, IMPALA khoảng 0,5 ms (lượt chạy một mình).
  - Môi trường tốn khoảng 1,25–1,75 ms mỗi bước (thời gian thực, 16 tiến trình).

  Vậy ngay cả IMPALA vẫn rẻ hơn môi trường 3–4 lần. Mạng lớn hơn (IMPALA ×2) "đáng tiền" về lý thuyết. Nhưng nhóm bị giới hạn theo **số bước** (trần 10M), không theo phép tính, nên câu hỏi đúng là mạng lớn có học nhiều hơn trên mỗi bước không. Chỉ thí nghiệm mới trả lời được.

**Chỗ còn trống.**
- Chưa có lượt nào so Nature với IMPALA trên cùng công thức một chặng (2-3 hay 8 màn).
- Chưa đo trực tiếp thời gian một bước gradient trên RTX 5060 Ti bằng `experiments/impala_cost.py --device cuda`. Script này không mở môi trường và chạy khoảng 1 phút, nhưng cần Dũng duyệt.

## 2. Sức chứa cho 8 màn: thiếu bề rộng, hay thứ khác

**Kết luận.**
- Không có bằng chứng Nature-CNN thiếu sức chứa cho 8 màn này.
- Bằng chứng nghiêng về **nhiễu chéo giữa các màn và độ ổn định của việc học**: quên cục bộ ở một chỗ khó, thói quen sai ở một cú nhảy, và bước học của màn này làm hỏng màn kia.
- Mạng sâu hơn không tự sửa được những thứ đó. Lượt IMPALA cũng quên 1-4.

**Bằng chứng ngoài** (ghi chú `architecture_and_eval.md` Q2 và `ppo_improvements.md` Mục 3, 5; tôi không mở lại):
- CoinRun: Nature chỉ mất sức chứa ở hàng nghìn màn.
- IMPALA đa nhiệm trên Atari-57: trung vị 59,7% so với 191,8% của các mạng chuyên từng trò. PopArt kéo lên 110,7%, vì thang lợi tức giữa các trò lệch nhau nhiều bậc (Hessel và cộng sự, 2019).
- Mất độ dẻo khi phân bố dữ liệu đổi: Juliani và Ash 2024; Dohare và cộng sự 2024. Hạng đặc trưng sụp: Moalla và cộng sự 2024.

**Bằng chứng trong kho.**
- **Mạng Nature đã giữ được cả 8 màn** ở Y ≥ 167/200, 10 seed tổng 1.505/1.600 (bản giao việc; `runs/eval-seeds/multi8-*`).
- **Explained variance của lượt Nature** (`runs/more-levels/eight-from-old-4m/progress.csv`, trung bình 25 dòng):
  - 0,72 ở 4,3M, 0,68–0,75 ở 5,8–7,6M, 0,80 ở 9,1M, 0,86 ở 10M;
  - dòng thấp nhất 0,105 ở 4.005.888, đúng lúc đổi 2-1 sang 1-4;
  - 49/1.464 dòng dưới 0,6.

  Câu "explained_var tụt xuống 0,520 ở mốc 7M" lấy một dòng lẻ: trung bình 25 dòng quanh 7M là 0,745.
- **Explained variance không so được giữa hai lượt.**
  - λ 1,0 cho mục tiêu critic gần lợi tức Monte Carlo, nhiều nhiễu. `docs/config-review.md` Mục 2 viết "với λ = 1 … 0,7 đã là mức khá".
  - Lượt IMPALA dùng λ 0,95, nên mục tiêu gần V cũ hơn, và explained variance cao hơn một cách cơ học (trung bình 0,826 so với 0,748).
- **Quên cục bộ trong lượt IMPALA** (`runs/8-levels/impala-opt-10m-seed1/{progress,allocation,episodes}.csv`):
  - 1-4 chạm cờ lúc học 0,87 ở 4,0–5,3M (626 lượt từ đầu màn), rồi 0,40 ở 5,5–7,8M (2.605 lượt), rồi hồi về 0,73 ở 8,5–10M.
  - 1.456 trong số 1.555 lượt hỏng ở đoạn giữa kết thúc ở x 2.200–2.299, tức một chỗ duy nhất gần cuối màn.
  - Phần bước của 1-4 tăng từ 8–10% lên 20–30% mà không sửa được trong 2,5M bước tổng.
  - Cùng lúc đó 5-2 đi từ 0,12 lên 0,31–0,64. Đây là trùng thời gian, không phải chứng minh nhân quả.
- **Quên khi thiếu dữ liệu:** học riêng 2-1 thêm 1,5M bước làm bảy màn kia rơi từ trung bình 71,9 xuống 3–15/100 (`docs/extension-directions.md`, bảng độ quên; `experiments/forgetting_table.py`).
- **Thói quen sai ở một chỗ:** `eight-from-scratch` kẹt 5-2 ở mép hố x ≈ 2.397 vì nhảy muộn ở cú nảy trên bọ đen (`docs/more-levels.md` Mục 10.9). Đây là lỗi chính sách ở một trạng thái, không phải thiếu sức biểu diễn.
- **Thêm màn làm chậm màn cũ:** từ 8 lên 9 màn, $k$ ≈ 1,3, trong đó phần do chia ngân sách chỉ 1,13 (`docs/more-levels.md` Mục 8.4, ý 1). Phần dư có thể là nhiễu chéo, hoặc là sức chứa; chưa tách được.
- **Thang giá trị gần như đồng đều giữa các màn.** Lợi tức thô mỗi lượt (100 lượt cuối) của lượt Nature: 74,6 (1-4) tới 117,4 (4-1); lượt IMPALA: 73,5 tới 118,4. Với γ 0,9 và thưởng tiến độ x, V của mọi màn cùng một bậc. Kiểu hỏng thang giá trị mà PopArt sửa ở Atari không có ở đây (suy luận từ số đo này).

**Suy luận.** Muốn biết có phải sức chứa thật hay không, cần một trong các phép đo sau (chưa ai làm):
1. **Chưng cất có giám sát.** Dạy một mạng Nature bắt chước 8 chính sách (mạng nộp ở từng màn hoặc chính mạng 8 màn) bằng KL trên khung hình đã thu, rồi chấm.
   - Nếu mạng học trò đạt gần thầy ở cả 8 màn, sức chứa đủ.
   - Phép đo này cần cả thu dữ liệu lẫn chấm, nên cần duyệt.
2. **Mất mát theo từng màn khi thêm màn.** Ghi value loss và explained variance riêng từng màn: cần thêm khoảng 10 dòng vào `train_joint.py`, nhóm theo `b_lvl`.
   - Nếu value loss của màn cũ tăng khi thêm màn mà không giảm lại khi có thêm bước, đó là dấu hiệu sức chứa.
   - Nếu nó giảm lại, đó là nhiễu chéo tạm thời.
3. **Hạng đặc trưng và tỉ lệ nơ-ron chết** của lớp FC theo checkpoint (Moalla 2024). Đọc được trên checkpoint có sẵn, chỉ cần chạy mạng trên khung hình đã ghi.
   - Hạng giảm dần nghĩa là mạng mất độ dẻo, và đổi kiến trúc không sửa được.
- **Ưu tiên của tôi:** nhiễu chéo và ổn định trước, rồi độ dẻo, cuối cùng mới tới bề rộng. Độ tin trung bình.

**Chỗ còn trống.** Chưa có checkpoint IMPALA giữa lượt nào được chấm lại trên 1-4 để xem vùng x 2.200 hỏng thế nào (video, entropy từng trạng thái). Không có số liệu nào tách được sức chứa khỏi nhiễu chéo.

## 3. Biến thể trong họ PPO giữ giao diện `forward`/`act`

**Kết luận.** Xét theo chi phí, độ an toàn với `evaluate.py` và bằng chứng:
- đáng làm: thí nghiệm IMPALA sạch, và LayerNorm;
- để sau: PPG, mạng actor và critic tách riêng;
- không nên: LSTM, BatchNorm, dropout, tăng cường ảnh trong lượt thu, reset lớp, PopArt.

**Bằng chứng ngoài.** Phần lớn lấy từ `ppo_improvements.md` Mục 1–5; tôi không mở lại. Riêng SimBa tôi đọc phần tóm tắt trong phiên.

**Bằng chứng trong kho (ràng buộc từ mã).**
- `de-bai.md` Mục 3.4 cho phép "đổi kiến trúc mạng (sâu hơn, IMPALA-CNN, chuẩn hóa, ...) miễn giữ giao diện `forward`/`act`".
- `evaluate.load_model` chỉ truyền `**cfg["model"]`.
- `run_episodes` gọi `model.eval()` và `act(obs[None])` từng bước, trên CPU, không có trạng thái ẩn.
- Trong `train_joint.py`, lúc thu dùng `model.eval()` (dòng 454), lúc cập nhật dùng `model.train()` (dòng 514).

| Biến thể | Cơ chế | Lợi kỳ vọng ở đây (≤ 10M bước/màn, chấm lấy mẫu) | Sửa mã | Thời gian chạy | Luật |
|---|---|---|---|---|---|
| **Actor và critic tách riêng** (2 thân) | Gradient giá trị không chạm thân chính sách | Dấu không rõ. Andrychowicz 2021 (MuJoCo, trạng thái): tách tốt hơn ở 4/5 môi trường. PPG 2021 (Procgen, ảnh): với PPO, dùng chung tham số là điều thiết yếu. Mario dùng ảnh, nên nghiêng về rủi ro | `model.py` khoảng 25 dòng (khóa `model.separate`) | Nature: cập nhật 6% → khoảng 12% vòng; IMPALA: 22% → khoảng 37%, chậm khoảng 1,22 lần | Được, giữ chữ ký `ActorCritic(n_actions, in_channels, **cfg.model)` |
| **PPG** (Cobbe 2021) | Pha chính sách 1 epoch; pha phụ 6 epoch học value cùng KL về chính sách cũ trên bộ đệm nhiều đoạn thu | Procgen: hiệu quả mẫu cao nhất trong các biến thể (144,5 so với 100 của PPO, đo trên tập học, theo bảng của bài DAAC). Ở Mario chưa rõ; pha phụ cũng chưng cất chính sách, có thể giúp làm sắc | `train_joint.py` khoảng 100–150 dòng, `model.py` thêm đầu value phụ; bộ đệm 32 đoạn × 2.048 ảnh uint8 khoảng 1,8 GB RAM | Xấp xỉ hiện tại (khoảng 7 epoch tương đương) | Được: chỉ đổi cách học, `act` giữ nguyên |
| **Bản PPG một mạng** (cắt gradient value ở thân trong pha chính sách) | Như trên, không nhân đôi tham số | "Gần bằng" PPG hai mạng (theo PPG) | Khoảng 60–100 dòng | Như trên | Được |
| **DAAC/IDAAC** | Tách mạng, chính sách học dự đoán lợi thế; IDAAC thêm phạt để biểu diễn không phân biệt màn | Là phương pháp tổng quát hóa: trên tập học kém PPG (131 so với 144,5). Mario chấm trên màn đã học | Khoảng 150 dòng | ×2 | Được, nhưng không đáng |
| **Chuẩn hóa lợi tức / PopArt** | Đưa mục tiêu critic về phương sai khoảng 1, riêng từng màn | Nhỏ: thang lợi tức 8 màn cùng bậc (73–118); `per_level` đã đổi thang khi γ khác nhau | Chuẩn hóa toàn cục khoảng 20 dòng; PopArt theo màn khoảng 60 dòng | Không đáng kể | Được. PopArt dùng chỉ số màn trong hàm mất mát (không làm đầu vào); nên hỏi thầy cho chắc vì Quy định 3.5.2 nói về "đầu vào" |
| **Đầu value symlog/two-hot** (DreamerV3) | Hồi quy giá trị thành phân loại trên các thùng | Chưa có số PPO trên ảnh (ghi chú Mục 3). Ở đây critic không phải chỗ nghẽn (explained variance 0,8–0,9) | `model.py` khoảng 40 dòng: `forward` giải mã kỳ vọng ra `value (B,)`, `ppo.py` đổi `value_loss` | Không đáng kể | Được |
| **LayerNorm trong thân** | Chuẩn hóa không phụ thuộc chế độ train/eval | Giữ độ dẻo khi phân bố đổi (Juliani và Ash 2024; Lyle 2024 "LN cùng weight decay"); có ích nhất khi đổi tập màn hoặc chia bước giữa lượt. Ở ≤ 10M có lẽ nhỏ. SimBa (Lee và cộng sự, ICLR 2025, tóm tắt) dùng LN cùng khối dư để mở rộng mạng, nhưng trên trạng thái MLP, không phải ảnh | `model.py` khoảng 10 dòng | Khoảng +5% | **Được, đề nêu đích danh "chuẩn hóa"** |
| BatchNorm, dropout | Chuẩn hóa theo lô; tắt ngẫu nhiên nơ-ron | **Bẫy**: lúc thu chạy ở `eval()` (thống kê chạy, dropout tắt), lúc cập nhật ở `train()` (thống kê lô, dropout bật). `old_logp` và `new_logp` vì vậy đến từ hai hàm khác nhau, tỉ số lệch 1 ngay từ epoch đầu | – | – | Được về luật, sai về kỹ thuật |
| **Tăng cường ảnh, kiểu RAD** (dịch ngẫu nhiên trong lượt thu, đặt trong `if not eval_mode`) | Chính sách học trên ảnh dịch | Lúc chấm ảnh không dịch, nên chính sách gặp phân bố khác. DrAC 2021: RAD có khi làm hại PPO. Dịch ±4 điểm ảnh cũng làm lệch vị trí tương đối ở các cú nhảy chính xác | `wrappers.py` khoảng 20 dòng | Không đáng kể | Được về luật; không khuyên |
| **Tăng cường kiểu DrAC** (chỉ trong số hạng điều chuẩn KL và value) | Ép bất biến mà không đổi tỉ số PPO | Procgen: khoảng +10–20% lợi tức trên tập học ở 25M; phụ thuộc trò chơi. Ở Mario lợi nhỏ (màn cố định) | `ppo.py` hoặc `train_joint.py` khoảng 40 dòng | Thêm 1–2 lượt forward mỗi mini-batch: IMPALA khoảng +20% vòng | Được |
| **Reset lớp** (Nikishin 2022) | Khởi tạo lại các lớp cuối theo chu kỳ | Juliani và Ash 2024: reset lớp cuối thất bại ở PPO (không có bộ đệm để học lại) | Khoảng 10 dòng | Mất điểm tạm thời | Được; không khuyên |
| **Shrink+perturb hoặc L2 về trọng số đầu** | Kéo trọng số về phân bố ban đầu | Cách ổn định nhất trong các nghiên cứu PPO về độ dẻo; ở ≤ 10M có lẽ nhỏ | Khoảng 10 dòng | Không đáng kể | Được |
| **LSTM thay xếp khung** | Trạng thái ẩn mang trí nhớ dài | Procgen: LSTM xấp xỉ xếp khung (ghi chú Q1). Xếp 4 khung đã cho vận tốc | `evaluate.py` gọi `act(obs[None])` không trạng thái và không báo đầu lượt, nên mạng phải tự giữ trạng thái và tự đoán lúc reset | – | **Mơ hồ, thực tế không làm được nếu không sửa `evaluate.py`** (Quy định 3.5.1). Không nên |
| **IMPALA rộng ×2** (32-64-64) | Thêm kênh | Procgen: ×2 tốt hơn ×1; chưa thử ở đây | Khóa `channels` trong `_impala_body` (đã có tham số), khoảng 3 dòng | 206,8 triệu MAC (3,8 lần IMPALA), 2,37M tham số; cập nhật khoảng 3,9 s, xấp xỉ phần thu 3,6 s, nên lượt chậm khoảng 1,6 lần (khoảng 270 bước/giây, 10M mất khoảng 10 giờ) | Được |

**Suy luận.**
- Với một PC, ≤ 10M bước mỗi màn và chấm lấy mẫu, chỗ quyết định điểm đã được chỉ ra trong kho:
  - độ sắc cuối lượt (Target-H, taper);
  - các chỗ khó cục bộ (hố 2-3, hố 5-2, x 2.200 của 1-4);
  - nhiễu chéo giữa các màn.
- Các biến thể kiến trúc chỉ chạm gián tiếp vào những thứ đó.
- Biến thể duy nhất có cơ chế nhắm vào nhiễu chéo và quên là nhóm giữ độ dẻo (LN, shrink+perturb), và bằng chứng của nó ở ≤ 10M còn yếu.

**Chỗ còn trống.** Không tìm được số liệu PPO trên ảnh cho LayerNorm hay đầu value two-hot. Phần về SimBa chỉ dựa trên tóm tắt.

## 4. Tốc độ: chỗ nghẽn trên máy này và cách tăng

**Kết luận.**
- Máy là Ryzen 7 7700 (8 lõi / 16 luồng, 3,8 GHz) với RTX 5060 Ti (đọc bằng `Get-CimInstance Win32_Processor`). WSL giới hạn 26 GB RAM và 16 GB swap (`~/.wslconfig`).
- Trình giả lập là chỗ nghẽn. Trần thu của máy khoảng 1.000–1.100 bước/giây với chuỗi wrapper hiện tại.
- Cách rẻ nhất là chạy hai lượt song song, như nhóm đang làm.
- Đòn bẩy phía GPU chỉ còn đáng kể với IMPALA.
- EnvPool là đòn bẩy lớn duy nhất, nhưng đắt và có rủi ro luật.

**Bằng chứng ngoài.**
- Sample Factory (Petrenko và cộng sự, 2020): tách môi trường làm hai nhóm (double buffering), tensor bộ nhớ chung, hàng đợi C++.
- EnvPool (Weng và cộng sự, 2022): chế độ async với `batch_size < num_envs` có lợi khi thời gian bước dao động mạnh. Trên laptop 12 luồng, EnvPool async nhanh khoảng 3 lần vector môi trường dạng tiến trình con của gym (Atari, mô phỏng thuần).

  Cả hai ý trên lấy từ ghi chú `architecture_and_eval.md` Q3; tôi không mở lại.
- **Mới, đọc trong phiên.**
  - Trang tài liệu EnvPool liệt kê họ "MO-Gymnasium".
  - Trang `env/mo_gymnasium.html` ghi hỗ trợ cả 40 mã của MO-Gymnasium 1.3.3, trong đó có `mo-supermario-v0`, và gói cài đặt có sẵn một trình giả lập NES riêng. Người dùng phải tự cung cấp ROM (lấy từ `gym-super-mario-bros==7.4.0`). Hành động là mặt nạ 8 nút.
  - Trang này không ghi phép kiểm khớp (oracle test) cho Mario, cũng không ghi định dạng ảnh hay frame skip.
  - Trang phát hành trên GitHub cho biết MO-Gymnasium được thêm ở v1.2.9, ngày 06/12. Trang chỉ ghi ngày và tháng; năm 2026 là tôi suy ra từ thứ tự các bản. Ghi chú phát hành không nhắc tới Mario.
  - Tôi đọc các trang này qua bộ tóm tắt của công cụ tải trang. Nó trái với ghi chú cũ (`architecture_and_eval.md` Q3, Gaps: không có backend NES), nên **cần kiểm lại trực tiếp** trước khi dùng.
- **Gymnasium 1.4.0** (đọc chữ ký đã cài, cùng phiên bản ở venv WSL): `AsyncVectorEnv(..., shared_memory=True, copy=True, ...)` mặc định đã dùng bộ nhớ chung cho quan sát. Đòn bẩy "shared memory" vì vậy đã dùng hết.

**Bằng chứng trong kho.** Thời gian mỗi vòng tính lại từ cột `sps` (trung bình cộng dồn từ lúc bắt đầu đoạn) rồi hồi quy theo `minibatch_updates`. Bỏ các phép hồi quy có hệ số âm.

| Lượt | Số lượt chạy cùng | Bước/giây mỗi lượt | Thu dữ liệu (s / 2.048 bước) | Mỗi bước gradient (lô 256) | Phần cập nhật trong vòng |
|---|---|---|---|---|---|
| 2-3 Nature C1 chạy lại (`rerun-batch2048-restart-1.84m-seed1`, cả hai chặng) | 1 (theo giờ log) | 733 | 2,55 | 4,9 ms | khoảng 9% |
| 2-3 Nature g92 (Target-H, taper) | 2 | 468–481 | 4,0–4,2 | 3,5–5,3 ms | 5–6% |
| 2-3 IMPALA g92 | 2 (chia GPU) | 348–350 | 4,0 | 48–49 ms | khoảng 32% |
| 8 màn IMPALA opt | 1 | 444 (362–527 theo từng đoạn 500k) | 3,58 | 24 ms | 22% trung bình, khoảng 35% cuối lượt (80 bước gradient) |

Nguồn: `progress.csv` của các lượt; số lượt chạy cùng lấy từ `~/PPO-Mario-wsl/run_opt_23.sh` và giờ ghi checkpoint (chỉ đọc). `thermal_guard.log` không có lần tạm dừng nào trong lượt 8 màn.
- **Lượt C1 chạy một mình.** Theo giờ ghi log trong WSL (chỉ đọc):
  - `rerun-4-1.log` kết thúc lúc 12:15;
  - chặng 1 của C1 cần 1.843.200 / 733 ≈ 42 phút và `rerun-2-3-s1.log` kết thúc lúc 13:00;
  - chặng 2 cần 14 phút và `rerun-2-3-s2.log` kết thúc lúc 13:14.

  Các lượt chạy nối nhau, không chồng lên nhau.
- **Mâu thuẫn với bản giao việc.** Bản giao việc ghi khoảng 580 bước/giây cho một lượt Nature 2-3. Tôi không tìm được nguồn của con số đó. Vì vậy lợi của việc chạy hai lượt song song là khoảng 1,3 lần (nếu một lượt chạy 733) tới 1,6 lần (nếu chạy 580): tổng hai lượt g92 là 950 bước/giây.
- **Chặn trên khi thêm môi trường** (công việc 2-3). Hai lượt chạy song song (32 môi trường) thu tổng 2 × 2.048 / 4,0 ≈ 1.020 bước/giây. Một lượt (16 môi trường) thu 2.048 / 2,55 ≈ 800. Thêm gấp đôi tiến trình chỉ được thêm khoảng 27% phần thu, vì 16 luồng CPU đã gần đầy. Lượt 8 màn chạy một mình thu chậm hơn, khoảng 2.048 / 3,58 ≈ 570 bước/giây, nên có thể còn chỗ cho thêm môi trường.
- **`act()` không phải chỗ nghẽn.** Hằng số thu bằng nhau (khoảng 4,0 s) giữa Nature và IMPALA ở đợt g92, dù forward của IMPALA nặng gấp 5,8 lần.
- **Trái với tài liệu cũ.**
  - `docs/config-review.md` Mục 5 đo phần cập nhật chiếm 41–58% vòng (CPU torch); nay còn 5–9% với Nature.
  - Mục 5 cũng khuyên không dùng IMPALA vì chậm 4–5 lần; nay chậm khoảng 1,35 lần (2-3, theo cặp).
  - `architecture_and_eval.md` Q1 dự báo IMPALA 130 bước/giây và 21 giờ cho 10M; thật ra 444 bước/giây và 6,25 giờ.
  - Lý do: GPU, lô 2.048, và `target_kl` cắt bớt bước gradient (34–43 so với 160 bước giả định).
- **"GPU bận 4%"** chỉ là số đọc lúc đang thu. Phần cập nhật là một đợt khoảng 1 s sau mỗi 3,6 s thu.

**Số lượt đầy đủ mỗi ngày** (đo, trừ chỗ ghi "ước"):

| Việc | Hiện tại | Ghi chú |
|---|---|---|
| 2-3, 2,46M, Nature, một lượt | 0,93 giờ → khoảng 25 lượt/ngày | 733 bước/giây |
| 2-3, Nature, hai lượt song song | 1,44 giờ mỗi cặp → khoảng 33 lượt/ngày | |
| 2-3, IMPALA, hai lượt song song | 1,96 giờ mỗi cặp → khoảng 24 lượt/ngày | |
| 8 màn, 10M, IMPALA, một lượt | 6,25 giờ → khoảng 3,8 lượt/ngày | đo |
| 8 màn, 10M, Nature, cùng công thức (ước) | khoảng 5,2 giờ → khoảng 4,6 lượt/ngày | ước từ hằng số thu 3,58 s cộng khoảng 0,25 s cập nhật |
| Chấm 8 màn (1.760 lượt, 8 tiến trình) | 14 phút | giờ ghi tệp `eval/` |

**Từng cách tăng tốc** (phần trăm là suy luận, tính theo Amdahl từ bảng trên):
- **Hai lượt song song (đã làm):**
  - tổng bước/giây của máy tăng khoảng 1,3 lần ở 2-3;
  - với 8 màn, RAM chưa biết. Mỗi tiến trình `LevelSwitchEnv` có tới 8 màn × (1 chuỗi đang chạy, 1 chuỗi dự phòng, 2 điểm kho) khoảng 32 trình giả lập, tức khoảng 500 trình giả lập mỗi lượt. Cần đo RAM trước khi chạy hai lượt 8 màn cùng lúc.
- **Tăng `num_envs` lên 24 hoặc 32, giữ lô 2.048** (`num_steps` 85 hoặc 64):
  - một lượt được tối đa khoảng +25% (chặn trên ở trên);
  - số màn phải chia hết `num_envs` (`assign_levels`);
  - đổi T làm GAE cắt đoạn sớm hơn. Với γλ ≈ 0,86 thì ảnh hưởng nhỏ, nhưng vẫn phải thử 2 seed.
- **Thu bất đồng bộ hai nhóm môi trường (kiểu Sample Factory) hoặc chồng cập nhật lên lượt thu kế:** giấu được phần cập nhật (Nature 5–9%, IMPALA 22–35%) và phần chờ môi trường chậm nhất. Phải viết lại vòng thu trong `train_joint.py` (khoảng 80–150 dòng). Chồng cập nhật lên lượt thu sẽ làm dữ liệu lệch một phiên bản chính sách, nên cần sửa tỉ số theo chính sách đã thu (Hilton 2022, PPO-EWMA, ghi chú `ppo_improvements.md` Mục 6).
- **Các lượt reset làm chậm cả lô (suy luận từ mã, chưa đo).**
  - Khi một lượt kết thúc, `RandomNoopStart` hoặc `FailureRestart` chạy 0–30 bước NOOP (trung bình 15, tức 60 khung) ngay trong lần `step` tự reset. 15 môi trường còn lại phải chờ.
  - Nếu hết chuỗi dự phòng, `make_chain()` còn tạo một trình giả lập mới ngay trong reset.
  - Hằng số thu của lượt 8 màn (3,58 s) cao hơn 2-3 chạy một mình (2,55 s). Có thể do việc này, hoặc do `prepare_restart_chains` chờ lâu hơn phần cập nhật; chưa tách được.
- **Bộ nhớ chung cho quan sát:** đã bật mặc định, không còn lợi.
- **Nhiều môi trường trong một tiến trình** (mỗi worker chạy một `SyncVectorEnv` nhỏ):
  - không thêm song song, vì 16 luồng đã có 16 tiến trình;
  - chỉ bớt số lần gửi qua pipe. Ở vài trăm bước mỗi giây thì lượng dữ liệu qua pipe nhỏ (`architecture_and_eval.md` Q3: khoảng 8,5 MB/s);
  - lại làm mỗi worker chậm theo môi trường chậm nhất của nó.

  Lợi kỳ vọng gần 0 (suy luận). Không khuyên.
- **Bỏ bớt khóa trong `info`, wrapper nhẹ hơn:** chưa đo. Mỗi bước, `info` của 16 môi trường được pickle qua pipe rồi gộp bằng Python, nên có lẽ tốn vài ms mỗi vòng (suy luận).
- **AMP (bf16) hoặc `torch.compile` cho phần cập nhật:**
  - Nature: lợi tối đa 1,05 lần;
  - IMPALA: nếu cập nhật nhanh gấp đôi, cả vòng nhanh 1,1–1,2 lần.
  - Conv 16–32 kênh dùng kém tensor core, nên lợi thật có lẽ nhỏ hơn. LeanRL cho thấy compile cùng CUDA graphs chủ yếu bớt chi phí Python (ghi chú Q3).
- **Bớt epoch:** IMPALA đã chỉ chạy 34–43 bước gradient (khoảng 4–5 epoch) nhờ `target_kl`. Đặt `update_epochs` 4 gần như không đổi thời gian, mà đổi việc học. Không phải đòn bẩy tốc độ.
- **EnvPool `mo-supermario-v0`:** có thể nhanh 2–3 lần nếu giống Atari (suy luận từ bảng của bài EnvPool). Nhưng:
  - `FailureRestart` dùng `_backup()` của nes_py, và `PitFallClaw` cùng `FailureRestart` đọc RAM. Phải viết lại.
  - `evaluate.py` vẫn chạy nes-py. Nếu khung hình (màu, cách gộp 2 khung, resize) hay động lực học lệch, chính sách học trên một trò chơi hơi khác.
  - Bản phát hành có lẽ mới khoảng 10 ngày (năm là suy ra), chưa có phép kiểm khớp cho Mario.

**Số lượt mỗi ngày theo từng cách** (ước theo Amdahl từ bảng trên; chưa cách nào được đo):

| Cách | 2-3, 2,46M, IMPALA, hai lượt song song (hiện 24 lượt/ngày) | 8 màn, 10M, IMPALA, một lượt (hiện 3,8 lượt/ngày) |
|---|---|---|
| Hai lượt song song | đã tính trong hiện trạng | khoảng 5–6 lượt/ngày nếu đủ RAM (giả định ×1,3–1,6 như 2-3) |
| 32 môi trường, `num_steps` 64 | khoảng 24–26 (hai lượt đã gần đầy CPU) | khoảng 4,5 (phần thu +25%) |
| Thu hai nhóm hoặc chồng cập nhật | khoảng 30–35 (giấu tới khoảng 32% phần cập nhật) | khoảng 4,9–5,1 (giấu khoảng 22%) |
| AMP hoặc `torch.compile` (cập nhật nhanh gấp đôi) | khoảng 27–29 | khoảng 4,3–4,6 |
| Bỏ khóa `info`, wrapper nhẹ | chưa ước được | chưa ước được |
| EnvPool (nếu khớp) | có thể 2–3 lần, tức 50–70 | có thể 8–11 |
| Nature thay IMPALA (để so) | 33 (đo) | khoảng 4,6 (ước) |

**Chỗ còn trống.**
- Chưa đo trực tiếp các phần của vòng thu (`act`, `envs.step`, ghi nhật ký, reset, tạo chuỗi).
- Chưa đo tốc độ thô của nes-py trên máy này.
- Chưa biết RAM của hai lượt 8 màn chạy cùng lúc.
- Tất cả cần chạy môi trường, nên cần Dũng duyệt.

## Đề xuất, xếp theo lợi ích trên chi phí

| # | Đề xuất | Hiệu ứng kỳ vọng so với nhiễu | Chi phí trên máy này | Luật (3.4/3.5) | Cách thử, luật quyết định | Độ tin |
|---|---|---|---|---|---|---|
| 1 | **Giữ mạng 8 màn Nature đang nộp.** Ghi lượt IMPALA opt vào báo cáo như một lượt đổi bảy thứ, không như phép so kiến trúc | Tránh rơi 5-2: xác suất qua 16/20 là 0,78 (Nature) so với 0,34 (IMPALA opt) | 0 | – | Đã có số (Y, đề, 10 seed của Nature) | Cao |
| 2 | **Đo phân rã thời gian thu** và chạy `impala_cost.py --device cuda` | Quyết định nên làm cách tăng tốc nào; không đổi điểm | Khoảng 10 phút (cần duyệt vì mở môi trường) | Được | Ghi giờ `act`, `envs.step`, phần còn lại; đếm reset và số lần `make_chain` trong 50 vòng | Cao về giá trị thông tin |
| 3 | **Thí nghiệm kiến trúc sạch trên 2-3 một chặng.** Lấy `group-2-3-ro-g92-taper.yaml` (không có H* nên không cần chỉnh theo kiến trúc), cùng `lr_max` hai bên, chỉ đổi `model.arch`, 4 seed mỗi bên, chạy theo cặp | Đo hiệu quả mẫu: dấu hiệu hiện có khoảng −20% số bước tới 0,7. Hiệu Y kỳ vọng khoảng +9, dưới mức phát hiện được của 4 seed (khoảng 15–20) | 8 × 2,46M = 19,7M bước, khoảng 2 × 1,44 + 2 × 1,96 ≈ 6,8 giờ | Được | Chỉ số chính: bước tới chạm cờ lúc học 0,7 và 0,8; phụ: gộp 380. Seed không ghép cặp giữa hai kiến trúc, nên dùng kiểm định tổng hạng 4 so với 4. Nhận IMPALA nếu trong 16 cặp so chéo có nhiều nhất 1 cặp đảo chiều (p một phía khoảng 0,03) và gộp 380 trung bình không kém quá 8 | Trung bình |
| 4 | **Đối chứng 8 màn cùng công thức opt với `model.arch: nature`** (một khóa), seed 1 | Biết sụt 1-4 và trượt 5-2 do công thức hay do kiến trúc. Một seed chỉ đọc được chênh > 27/1.600 và > 13 mỗi màn | 10M bước, khoảng 5–5,5 giờ (ước) | Được | Lưu ý trước: nếu Nature opt cũng tụt 1-4 ở 5–6M thì do công thức; so $c_i$ từng màn và Y | Trung bình |
| 5 | **Hai lượt song song cho các phép thử theo seed** (đã làm ở 2-3) | Tổng bước/giây máy ×1,3–1,6 (đo ở 2-3; khoảng này do mâu thuẫn 733 và 580 bước/giây cho một lượt) | 0 dòng mã; đo RAM cho 8 màn | Được | So tổng bước/giây một lượt với hai lượt trên 200k bước đầu; RAM phải dưới khoảng 20 GB | Cao ở 2-3, trung bình ở 8 màn |
| 6 | **`num_envs` 32, `num_steps` 64** (cùng 2.048 mẫu) | Một lượt nhanh tới khoảng +25%; rủi ro nhỏ cho việc học | 1 khóa; 2 seed × 2,46M ở 2-3 khoảng 2 giờ để kiểm | Được (3.4: "số môi trường, độ dài đoạn thu") | Cùng seed và cấu hình, so bước/giây và Y; chấp nhận nếu Y không kém quá 12 | Trung bình |
| 7 | **LayerNorm trong thân** (khóa `model.norm: layer`) | Ổn định hơn khi nhiều màn hoặc khi đổi chia bước; ở ≤ 10M có lẽ nhỏ, khó vượt nhiễu | Khoảng 10 dòng `model.py`; cần một cặp thí nghiệm như #3 hoặc #4 | Được (đề nêu "chuẩn hóa") | Chỉ thử sau #3 hoặc #4, trên cùng nền; chỉ số: số lần màn đã thạo tụt > 0,3, $c_i$, Y | Thấp |
| 8 | **AMP bf16 hoặc `torch.compile` cho phần cập nhật của IMPALA** | Cả vòng nhanh 1,1–1,2 lần với IMPALA | 10–20 dòng `ppo.py`; 2 lượt ngắn 0,5M để kiểm | Được | Cùng seed: đường KL và entropy phải trùng trong nhiễu; đo bước/giây | Thấp–trung bình |
| 9 | **Đo hạng đặc trưng và tỉ lệ nơ-ron chết** của lớp FC trên các checkpoint có sẵn (Nature old4m, IMPALA opt) | Tách mất độ dẻo khỏi nhiễu chéo (Mục 2) | Script nhỏ trên khung hình đã ghi (CPU) | – | Hạng giảm đều thì nghĩ tới LN hoặc shrink+perturb; không giảm thì ưu tiên chia bước hoặc chương trình học | Trung bình |
| 10 | **EnvPool `mo-supermario-v0`** | Có thể thu nhanh 2–3 lần; chưa kiểm khớp | Rất cao: viết lại wrappers, FailureRestart, PitFallClaw; kiểm từng khung hình trên 8 màn | **Mơ hồ**: hỏi thầy có được học trên một bản giả lập khác nes-py không, khi chấm vẫn dùng nes-py (3.5.1, 3.5.4) | Trước khi học: cùng dãy hành động, so ảnh 84×84 và x_pos từng bước giữa hai bản; chỉ dùng nếu trùng tuyệt đối | Thấp |
| 11 | PPG (bản một mạng) | Chưa rõ ở Mario; Procgen cho lợi lớn nhất về hiệu quả mẫu | 100–150 dòng `train_joint.py`, RAM khoảng 2 GB | Được | 2-3, 3 seed, như #3 | Thấp |
| 12 | Actor và critic tách riêng | Dấu không rõ; trên ảnh nghiêng về hại (PPG) | 25 dòng; IMPALA chậm khoảng 1,25 lần | Được | Như #3 | Thấp |
| – | Không nên: LSTM, BatchNorm, dropout, tăng cường ảnh trong lượt thu, reset lớp, PopArt, IMPALA ×2 trước khi có #3 | – | – | LSTM mơ hồ (cần sửa `evaluate.py`); các thứ còn lại được về luật | – | – |

## Điều chưa biết

- IMPALA có nâng điểm chấm cuối ở màn nào không. Mọi hiệu đo được đều dưới nhiễu, trừ hiệu quả mẫu.
- Vì sao 1-4 hỏng ở x 2.200–2.299 trong lượt IMPALA, và vì sao 2,5M bước với 20–30% phần bước không sửa được. Chưa xem video hay entropy từng trạng thái.
- Phần dư $k$ ≈ 1,3 − 1,13 khi thêm màn là sức chứa hay nhiễu chéo.
- Phân rã thời gian thu; tốc độ thô của nes-py; RAM của hai lượt 8 màn song song.
- EnvPool Mario có khớp từng khung hình với nes-py không.
- Thời gian một bước gradient đo trực tiếp trên RTX 5060 Ti. Bảng ở Mục 4 là hồi quy từ nhật ký, nhiễu do người dùng dùng máy cùng lúc (bước/giây theo đoạn 362–527).

## Nguồn

**Đọc trực tiếp trong phiên:**
- Hilton, Tang, Schulman (2023). *Scaling laws for single-agent reinforcement learning*. arXiv 2301.13442v2, Mục 3.1 và Mục 5.2 "Cost-efficient reinforcement learning" (tr. 14 bản PDF). https://arxiv.org/abs/2301.13442
- EnvPool documentation, trang chính (danh sách họ môi trường). https://envpool.readthedocs.io/en/latest/
- EnvPool documentation, MO-Gymnasium. https://envpool.readthedocs.io/en/latest/env/mo_gymnasium.html
- EnvPool releases (v1.2.9, 06/12: thêm MO-Gymnasium). https://github.com/sail-sg/envpool/releases
- Lee và cộng sự (2025). *SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL*. ICLR 2025, chỉ phần tóm tắt. https://arxiv.org/abs/2410.09754
- Gymnasium 1.4.0, chữ ký `AsyncVectorEnv.__init__` trong gói đã cài ở `.venv` (cùng phiên bản với venv WSL: torch 2.11.0+cu128, gymnasium 1.4.0, nes_py 8.2.1).

**Qua ghi chú của nhóm, không mở lại** (`research_notes/Mario PPO paper review/architecture_and_eval.md` Q1–Q3; `ppo_improvements.md` Mục 1–6):
- Espeholt và cộng sự (2018). IMPALA. ICML. https://arxiv.org/abs/1802.01561
- Cobbe và cộng sự (2019). Quantifying Generalization in RL (CoinRun). ICML. https://arxiv.org/abs/1812.02341
- Cobbe và cộng sự (2020). Procgen. ICML. https://arxiv.org/abs/1912.01588
- Cobbe và cộng sự (2021). Phasic Policy Gradient. ICML. https://arxiv.org/abs/2009.04416
- Andrychowicz và cộng sự (2021). What Matters in On-Policy RL. ICLR. https://arxiv.org/abs/2006.05990
- Raileanu và Fergus (2021). DAAC/IDAAC. ICML. https://arxiv.org/abs/2102.10330
- Raileanu và cộng sự (2021). DrAC. NeurIPS. https://arxiv.org/abs/2006.12862
- Hessel và cộng sự (2019). Multi-task Deep RL with PopArt. AAAI. https://arxiv.org/abs/1809.04474
- Hafner và cộng sự (2023). DreamerV3. https://arxiv.org/abs/2301.04104
- Juliani và Ash (2024). A Study of Plasticity Loss in On-Policy Deep RL. NeurIPS. https://arxiv.org/abs/2405.19153
- Moalla và cộng sự (2024). No Representation, No Trust. NeurIPS. https://arxiv.org/abs/2405.00662
- Dohare và cộng sự (2024). Loss of plasticity in deep continual learning. Nature. https://arxiv.org/abs/2306.13812
- Nikishin và cộng sự (2022). The Primacy Bias in Deep RL. ICML. https://arxiv.org/abs/2205.07802
- Lyle và cộng sự (2024). Disentangling the causes of plasticity loss. https://arxiv.org/abs/2402.18762
- Hilton và cộng sự (2022). Batch size-invariance for policy optimization (PPO-EWMA). https://arxiv.org/abs/2110.00641
- Petrenko và cộng sự (2020). Sample Factory. ICML. https://arxiv.org/abs/2006.11751
- Weng và cộng sự (2022). EnvPool. NeurIPS. https://arxiv.org/abs/2206.10558
- LeanRL (PyTorch Labs). https://github.com/pytorch-labs/LeanRL

**Trong kho:**
- `runs/2-3/tuning/*`, `runs/eval-seeds/*`, `runs/more-levels/eight-from-old-4m`, `runs/more-levels/eight-from-scratch`, `runs/8-levels/impala-opt-10m-seed1` (bản sao chưa commit của `~/PPO-Mario-wsl/runs/8-levels/impala-opt-10m-seed1`).
- `~/PPO-Mario-wsl/run_opt_23.sh`, `run_opt_8levels.sh`, `thermal_guard.log`: chỉ đọc.
- `docs/config-review.md` Mục 2 và 5, `docs/optimize-1-1.md` Mục 32, `docs/more-levels.md` Mục 1, 8.4, 10.9, 11.3, `docs/extension-directions.md` (bảng độ quên), `rerun/explore/KET-QUA-2-3.md`, `de-bai.md` Mục 3.4, 3.5, 4, 9.
