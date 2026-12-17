# Tiền xử lý quan sát: vì sao 84×84, ảnh xám, frame skip 4, xếp 4 khung, max 2 khung cuối, và có nên đổi không

Ngày 16/12/2026. Tôi đã đọc mã (`mario_ppo/env.py`, `wrappers.py`, `model.py`, `evaluate.py`), các bài kiểm tra, `de-bai.md`, các ghi chú cũ, 8 video ở `docs/8-levels/`, bản rã mã SMB (SMBDIS.ASM), mã nguồn nes-py 8.2.1 và các bài báo gốc. **Không huấn luyện, không chấm điểm, không chạy trình giả lập.** Lần duy nhất tôi chạy mạng là nạp `docs/8-levels/8-levels.pt` trên CPU rồi cho nó đọc các quan sát dựng lại từ video (phép thử "xóa hố", Mục 3). Mọi số đo ảnh lấy từ 8 video 60 khung/giây có sẵn. Tôi dựng lại đúng quan sát của tác tử bằng script ngoại tuyến (FrameSkip max 2 khung → `cv2.COLOR_RGB2GRAY` → `INTER_AREA` 84×84).

Quy ước gắn nhãn: **[N]** là nguồn ngoài (ghi tên, năm, chỗ đã đọc), **[K]** là bằng chứng trong kho (đường dẫn), **[SL]** là suy luận của tôi.

## Tóm tắt

1. **84×84 là quy ước lịch sử, không phải kết quả tối ưu.** Mnih 2013 co 210×160 về 110×84 rồi cắt một vùng 84×84, chỉ vì bản tích chập GPU khi đó đòi ảnh vuông. Bản Nature 2015 co thẳng về 84×84. Tôi không tìm thấy nghiên cứu nào cho thấy 84 tốt hơn kích thước khác. Các công trình sau dùng 64×64 (Procgen, DreamerV2), 96×96 (EfficientZero) và 96×72 (IMPALA trên DMLab). [N]
2. **Môi trường không dùng ROM SMB NTSC gốc.** Kho chưa ghi hai điều sau ở đâu.
   - `mo-supermario-v0` mặc định `rom_mode="pixel"`. Bản ROM "pixel" vẽ lại 243/256 ô đồ họa sprite và 231/256 ô đồ họa nền. Nền (đất, gạch, ống, mây, tường lâu đài) và địch (Goomba, rùa, cây ăn thịt, bọ đen) thành khối phẳng một màu; hình Mario vẫn còn chi tiết. Ảnh 84×84 vì vậy gần như không còn vân hay chi tiết nhỏ nào để mất. [K: `mo_gymnasium/envs/mario/mario.py`, so byte hai tệp ROM, video]
   - Phần mã của ROM mang hằng số vật lý kiểu PAL: tốc độ, lực nhảy, lực rơi và đồng hồ đều nhân khoảng 1,2 so với bản rã NTSC. ROM chạy ở 60 khung/giây, nên Mario chạy tối đa 3,0 px/khung (NTSC: 2,5) và đồng hồ giảm mỗi 20 khung (NTSC: 24). Video xác nhận cả hai. Ai dùng số khung hay số điểm ảnh từ tài liệu SMB NTSC cho dự án này phải nhân hoặc chia 1,2. [K + SL, Mục 5]
3. **Với Mario, 84×84 giữ được mọi vật có ảnh hưởng tới lối chơi.** Vật nhỏ nhất là cầu lửa, mắt xích thanh lửa và búa, đều 8×8 px. Ở 84×84 chúng thành 2,6×2,8 điểm ảnh, và ở mọi độ lệch pha luôn có ít nhất một điểm ảnh giữ trọn độ tương phản. Thứ bị mất là chi tiết dưới 4 px, mà với ROM pixel chủ yếu chỉ còn trong hình Mario và chữ điểm. [SL, đo bằng phép quét tổng hợp]
4. **Ảnh xám mới là chỗ mất thật, và nó mất ở màn ngày, không phải màn đêm.** Trời ngày (màu NES `$22`) ra mức xám 140. Nâu gạch/đất/Goomba (`$17`), nâu ô liu của Mario (`$18`) và xám ống tuyết (`$00`) cùng ra đúng mức 124, chỉ cách trời 16 mức. Trên quan sát dựng lại của 1-1, 4-1, 5-1, 5-2, 71–79% số điểm ảnh khác trời rõ về màu lại nằm trong ±20 mức xám của trời. Ở 3-1, 3-2, 6-1 (nền đen) con số này là 0%. Mario nhỏ trên trời ngày lệch trung bình 13,6 mức xám so với nền, trên nền đêm là 45,4 mức. Đất ở màn ngày là một mảng phẳng mức 123 so với trời 138, nên mép hố chỉ chênh 15 mức. [K + SL]
5. **Chưa có bằng chứng rằng thiếu thông tin thị giác làm Mario chết.**
   - Trình giả lập không nhiễu, nên khoảng cách 16 mức vẫn tách được.
   - Mạng 1-1 nộp đạt 198/200 Y và mạng 4-1 đạt 197/200, đều là màn ngày (brief).
   - Khi luôn chọn hành động mạnh nhất, 5-1 chạm cờ 31/31 (`docs/more-levels.md`, Mục 9.3).
   - Ba màn yếu nhất của mạng 8 màn theo Y là 5-2 (167/200, ngày), 3-1 (174, đêm) và 5-1 (182, ngày), tức có cả màn ngày lẫn màn đêm.
   - Phép thử ngoại tuyến của tôi cho thấy mạng 8 màn **có thấy** hố ở màn ngày, dù mép hố chỉ chênh 15 mức xám. Khi hố ở ngay trước Mario, xóa hố khỏi ảnh làm chính sách đổi rõ (khoảng cách biến thiên toàn phần > 0,2) ở 29–36% số quan sát ở 4-1, 5-1, 5-2. Ở màn đêm 3-1 và 3-2, con số là 38–41%. [K + SL]
6. **Max 2 khung cuối vừa chữa một phần nhấp nháy, vừa tạo vệt chuyển động.**
   - NES chỉ vẽ 8 sprite mỗi dòng quét, và nes-py 8.2.1 mô phỏng đúng giới hạn này. Mã SMB xoay thứ tự sprite theo bộ đếm 0 → 1 → 2. [N]
   - Video 3-2 (khung 243–264) cho thấy nhấp nháy thật: một con rùa chỉ hiện 1 trong mỗi 3 khung, tức chu kỳ 3 khung, không phải chẵn/lẻ như Atari. Với vật như vậy, max 2 khung nâng tỉ lệ quan sát thấy vật từ 1/3 lên 2/3, nhưng không lên được 3/3. [K + SL]
   - Vì phép max nghiêng về phía sáng, nó làm mòn 3–5% điểm ảnh của vật tối đang chạy trên trời ngày, và thêm vệt sáng ở màn đêm. [K]
7. **Frame skip 4 cho 15 quyết định mỗi giây.** Ở tốc độ chạy tối đa 3,0 px/khung, hai điểm cất nhảy liền nhau cách 12 px, chưa tới một ô 16 px. Khớp con số 12 px/bước nhóm đã đo ở 1-3.
   - Đổi skip làm đổi nghĩa của giao thức chấm, vì NOOP 0–30, trần 3000 bước và ngân sách 10M đều tính theo bước tác tử.
   - Đổi skip còn buộc phải đổi γ theo γ^(k'/4). [K + SL]
8. **4 khung xếp chồng chứa khoảng 0,23 s lịch sử.** Đủ để thấy vận tốc, pha nhảy và chiều quay của thanh lửa. Không đủ cho các đồng hồ ẩn: cây ăn thịt nấp trong ống, Búa Bro, súng đạn Bill. LSTM thì không hợp với `act(obs)` không trạng thái mà `evaluate.py` gọi. [N + SL]
9. **Phân loại theo luật:**
   - `frame_stack` hay `size` khác bảng ở §2 của đề ("4 ảnh xám 84×84"). Dùng cho thí nghiệm trong báo cáo thì an toàn. Dùng cho checkpoint nộp thì phải hỏi giảng viên.
   - `frame_stack` đổi được chỉ bằng cấu hình. `size` phải sửa thêm mạng, vì thân IMPALA và Nature đều cố định 84.
   - `frame_skip`: phải hỏi giảng viên.
   - Cắt HUD hoặc dùng RGB trong môi trường: phải sửa `GrayResize`, là hàm có bài kiểm tra công khai và nằm trên đường quan sát dùng chung lúc chấm. **Không làm khi chưa được phép.**
10. **Khuyến nghị: giữ nguyên cả năm lựa chọn.**
    - Chi phí tính toán không còn là lý do giữ 84. IMPALA cần 54,2 triệu phép nhân-cộng (MMAC) mỗi quan sát ở 84×84×4, 31,2 ở 64×64, 70,2 ở 96×96. GPU chỉ bận khoảng 4%, nên đổi độ phân giải gần như không đổi thời gian chạy.
    - Lý do đúng để giữ là: đủ thông tin, so sánh được với tài liệu, và không cần xin phép.
    - Ghi đoạn biện minh vào báo cáo (có sẵn ngay sau bảng đề xuất).
    - Nếu cần một thí nghiệm so sánh rẻ và an toàn về luật: chạy `frame_stack` 4 so với 1 (và 2) trên 1-1. [SL]

## Hiện trạng trong dự án

- **Chuỗi quan sát** [K: `mario_ppo/env.py`]: `FrameSkip(skip)` → (mẹo huấn luyện, NOOP hoặc FailureRestart) → `ScalarizeReward` → `GrayResize(size)` → `FrameStackObservation(frame_stack)`. Docstring của `env.py` ghi rằng phần quan sát (FrameSkip, GrayResize, FrameStack) "phải GIỐNG HỆT khi huấn luyện". Cả ba wrapper này nằm ngoài khối `if not eval_mode:`.
- **`FrameSkip`** [K: `mario_ppo/wrappers.py`]: lặp hành động `skip` khung, cộng phần thưởng véc-tơ, trả max theo từng điểm ảnh RGB của hai khung cuối. Docstring ghi lý do: "NES nhấp nháy sprite giữa các khung". Bài kiểm tra công khai `test_frameskip_max_pools_last_two_frames` khóa hành vi này.
- **`GrayResize`** [K: cùng tệp]: `cv2.cvtColor(RGB2GRAY)` rồi `cv2.resize(..., (size, size), INTER_AREA)`, chỉ cho ảnh vuông. Docstring ghi rằng ảnh xám "phải theo độ sáng (luminance)". Bài kiểm tra `test_grayresize_uses_luminance_not_channel_mean` khóa điều này: đỏ thuần phải ra khoảng 76.
- **Cấu hình** [K: `configs/default.yaml` và mọi `configs/group-*.yaml` đang dùng]: `frame_skip: 4`, `frame_stack: 4`, `size: 84`, `noop_max: 30`.
- **ROM** [K: `.venv/Lib/site-packages/mo_gymnasium/envs/mario/mario.py`, dòng 43; `gym_super_mario_bros/_roms/`]:
  - `MOSuperMarioBros.__init__` mặc định `rom_mode="pixel"`. `make_env` gọi `mo.make("mo-supermario-v0", target=...)` mà không đổi tham số này, nên mọi lượt học và lượt chấm đều chạy `super-mario-bros-pixel.nes`.
  - So từng byte với `super-mario-bros.nes`: phần mã (PRG) giống hệt, phần đồ họa (CHR) khác ở 243/256 ô sprite và 231/256 ô nền.
  - Trong 8 video, nền là khối phẳng một màu (đất, gạch, ống, mây, tường lâu đài). Địch cũng thành khối: Goomba là khối nâu cam trên hai chân đen, rùa là khối đầu cam trên khối thân xanh, cây ăn thịt là khối xanh trên thân cam, bọ đen và đạn Bill là khối đen. Hình Mario vẫn còn chi tiết (ảnh phóng to trong thư mục tạm, `sprite_zoom.png`).
  - Phần mã của ROM này còn mang hằng số vật lý kiểu PAL (Mục 5).
  - Kho chưa ghi điều này trong tài liệu nào.
- **Mạng** [K: `mario_ppo/model.py`]:
  - Docstring khai giao diện `forward(obs)` với obs `(B, C, 84, 84)`.
  - Nature-CNN có `nn.Linear(64 * 7 * 7, hidden)`, chỉ đúng với 84.
  - `_impala_body` gán cứng `size = 84`.
  - `tests_group/test_model_arch.py` khóa số tham số Nature 1.688.232 và `body.7.weight` (512, 64·7·7).
- **Chấm điểm** [K: `mario_ppo/evaluate.py`]:
  - `load_model` dựng mạng với `in_channels=cfg["env"]["frame_stack"]` và `**cfg.get("model", {})`.
  - `run_episodes` gọi `make_env(level, **cfg["env"], eval_mode=True)`, nên `size`, `frame_skip`, `frame_stack` đều lấy từ cấu hình trong checkpoint.
  - NOOP 0–30 và `max_steps` 3000 tính theo **bước tác tử**.
- **Tài liệu cũ đã nói gì:**
  - `docs/guideline-nhom.md` §2.2 ghi "giữ 4" cho cả `frame_skip` và `frame_stack`, và ghi rằng đổi `frame_skip` "không làm hỏng đánh giá".
  - `docs/optimize-1-1.md` (dòng 32) xếp tập hành động, frame skip và kiến trúc vào "đổi bài toán", ngoài phạm vi. Về kiến trúc, nhóm đã đổi ý: lượt 8 màn hiện tại dùng IMPALA.
  - `docs/inside-the-network.md` §2: che dải HUD chỉ tạo 2–5% tổng |dV|.
  - `runs/1-1+4-1/from-scratch/eval/hud-edit-002904064/summary.txt`: xóa hoặc đóng băng HUD chỉ mất 1–2 cờ trên 100.
  - `research_notes/Mario PPO paper review/architecture_and_eval.md` đã tính khoảng 54M MAC (IMPALA) so với 9,4M (Nature), và ghi rằng không có nghiên cứu frame skip riêng cho Mario.
- **Điểm mới của tài liệu này:**
  - Truy nguồn 84×84 tới nguyên văn hai bài DQN.
  - Xác định ROM mà môi trường thật sự chạy: bản "pixel" (đồ họa khối) với hằng số vật lý kiểu PAL.
  - Đo kích thước vật thể và độ tương phản trên ảnh của chính Mario.
  - Bảng mức xám của bảng màu NES mà SMB dùng.
  - Kiểm tra nhấp nháy bằng mã SMB, mã nes-py và video.
  - Bảng đánh đổi khi đổi skip, phân loại luật cho từng thay đổi, MAC theo kích thước ảnh.

## 1. Nguồn gốc của 84×84

**Kết luận.** 84×84 xuất phát từ hai ràng buộc của năm 2013: giảm số chiều để tiết kiệm tính toán và bộ nhớ, và bản tích chập GPU khi đó đòi ảnh vuông. Nó tồn tại tới nay vì quán tính và vì muốn so sánh được với các kết quả Atari, không phải vì có nghiên cứu chứng minh. Các công trình mới hơn tự chọn kích thước theo trò chơi và kiến trúc.

**Bằng chứng ngoài.**
- **Mnih và cộng sự 2013**, "Playing Atari with Deep RL" (arXiv 1312.5602), §4.1 "Preprocessing and Model Architecture":
  - Khung gốc 210×160, 128 màu, được chuyển sang ảnh xám và co về 110×84: "down-sampling it to a 110×84 image".
  - Sau đó cắt một vùng 84×84 "that roughly captures the playing area".
  - Lý do cắt: "only required because we use the GPU implementation of 2D convolutions", bản này "expects square inputs".
  - Mục 5: frame skip k = 4 cho mọi trò, trừ Space Invaders (k = 3), vì với k = 4 thì đạn laser nhấp nháy biến mất.
- **Mnih và cộng sự 2015**, Nature 518, mục Methods "Preprocessing" (đọc bằng `pdftotext` trên bản PDF của DeepMind):
  - Lấy max từng điểm ảnh giữa khung đang mã hóa và khung trước, "to remove flickering", do Atari 2600 chỉ vẽ được ít sprite một lúc.
  - Tách kênh Y (độ sáng) và "rescale it to 84 × 84". Bản này không còn bước cắt.
  - Xếp m = 4 khung, "although the algorithm is robust to different values of m (for example, 3 or 5)".
  - Về frame skip, bài viết lý do là để chơi "roughly k times more games without significantly increasing the runtime", và chốt k = 4 cho mọi trò.
- **Machado và cộng sự 2018**, JAIR, "Revisiting the ALE" (arXiv 1709.06009):
  - §2.1: k = 4 và k = 5 "have been commonly used". Lấy trung bình màu hay max hai khung là hai cách "flatten two successive frames".
  - §3.1 khuyên tính khung bị bỏ qua vào lượng dữ liệu huấn luyện.
  - Phụ lục B dùng frame skip 5; Bảng 6 (DQN) lấy max hai khung và chỉ dùng kênh độ sáng.
  - §5.2: sticky actions với ς = 0,25.
  - Bài **không** có thí nghiệm so sánh độ phân giải, frame skip hay cách gộp khung.
- **Công trình sau dùng gì:**
  - IMPALA (Espeholt và cộng sự 2018, arXiv 1802.01561):
    - Atari, Phụ lục G, Bảng G.1: 84×84, ảnh xám, lặp hành động 4, max hai khung cuối, xếp 4 khung.
    - DMLab, Bảng D.3: ảnh 96×72.
  - Procgen (Cobbe và cộng sự 2020; README trên GitHub): RGB (64, 64, 3).
  - DreamerV2 (Hafner và cộng sự 2021, arXiv 2010.02193, §2.1 và §3): co ảnh xám 84×84 xuống 64×64, lặp hành động 4, có sticky actions, "does not use frame stacking" vì mô hình thế giới tự tích hợp theo thời gian.
  - EfficientZero (Ye và cộng sự 2021, arXiv 2111.00210, Bảng 6, Phụ lục A.1): 96×96, xếp 4 khung, frame skip 4, tensor 96×96×12. Con số 12 kênh gợi ý ảnh RGB; bài không nói thẳng.
  - Agent57 (Badia và cộng sự 2020, arXiv 2003.13350, Phụ lục G.2, Bảng 2): ảnh xám, lặp hành động 4, max khung 3 và 4, **không xếp khung** (dùng LSTM), không sticky actions. Trong phần tôi đọc, bài không ghi độ phân giải.
  - Mario: Pathak và cộng sự 2017 dùng 42×42 xám và lặp hành động 6; Burda và cộng sự 2019 dùng 84×84 xám, xếp 4, lặp 4. Hai nguồn này lấy từ ghi chú cũ `research_notes/Mario PPO paper review/mario_prior_work.md`, tôi không đọc lại bài gốc.
- **Thí nghiệm có đổi độ phân giải.**
  - Hessel và cộng sự 2019, "On Inductive Biases in Deep RL" (arXiv 1907.02908), §3.2 và Hình 2d: một tác tử đọc thẳng ảnh RGB độ phân giải gốc qua CNN và LSTM "performed best", so với pipeline chuẩn 84×84 xám xếp 4. Nhưng phép so sánh đổi hai thứ cùng lúc (ảnh và LSTM), nên không tách được tác dụng riêng của độ phân giải.
  - Querido và cộng sự 2023 (arXiv 2301.03730, §4, Bảng 1): PPO trên Pong và SpaceInvaders, ảnh gốc 210×160 so với 84×84, 3 lượt mỗi cấu hình. Chính tác giả viết "we cannot conclude" bên nào tốt hơn.
  - **Lưu ý cho nhóm:** Bảng 3 của BTR (Clark và cộng sự, arXiv 2411.03820) hay bị trích như một phép so 84×84, 210×160 và 64×64, nhưng thực ra nó so các **thuật toán khác nhau** (BTR, MEME, DreamerV3). Đó không phải phép thử độ phân giải. Đừng trích nó như vậy.

**Bằng chứng trong kho.** `de-bai.md` §2 ghi quan sát được "tiền xử lý thành 4 ảnh xám 84×84 xếp chồng". Kho mã khởi đầu đặt `size: 84` mặc định, và bài kiểm tra mạng dùng ảnh 84×84 (`tests/test_model.py`).

**Suy luận.**
- **Vì sao 84 còn tồn tại.**
  - Thứ nhất, để so sánh được: mọi bảng điểm Atari từ 2015 dùng cùng tiền xử lý. Machado 2018 kêu gọi chuẩn hóa giao thức vì lý do này.
  - Thứ hai, bộ nhớ: bộ nhớ phát lại 1 triệu khung của DQN cần khoảng 7 GB với khung 84×84 uint8.
  - Thứ ba, 84 khớp sạch với Nature-CNN: (84 − 8)/4 + 1 = 20, (20 − 4)/2 + 1 = 9, 9 − 3 + 1 = 7, không bỏ hàng nào. Với 64 thì tầng thứ hai bỏ mất một hàng, vì (15 − 4)/2 không nguyên.
  - Yêu cầu ảnh vuông của năm 2013 đã hết hiệu lực: thư viện ngày nay nhận ảnh chữ nhật.
- **Với dự án này, lý do tính toán không còn.** GPU chỉ bận khoảng 4% (brief của đợt nghiên cứu này), nên lý do còn lại là đủ thông tin (Mục 2–3) và luật (Mục 7).

**Chỗ còn trống.**
- Tôi không tìm thấy nghiên cứu có kiểm soát nào chỉ đổi độ phân giải (42, 64, 84, 96, gốc) cho PPO hay DQN trên Atari, và không có nghiên cứu nào như vậy trên Mario.
- Tôi không đọc toàn văn Braylan và cộng sự 2015, chỉ đọc tóm tắt (xem Mục 5).

## 2. 84×84 làm gì với hình Mario

**Kết luận.**
- Khung NES là 256 rộng × 240 cao. GrayResize co không đều: ×0,328 theo ngang, ×0,350 theo dọc.
- Mọi vật có ý nghĩa với lối chơi đều rộng ít nhất 8 px, nên sống sót: luôn có ít nhất một điểm ảnh giữ trọn độ tương phản. Không vật nào co xuống dưới 2 điểm ảnh.
- Thứ mất là chi tiết dưới 4 px. Với ROM pixel, địch và nền vốn đã là khối phẳng, nên chi tiết nhỏ chỉ còn trong hình Mario và chữ điểm nổi. Mạng phân biệt Goomba, bọ đen (Buzzy Beetle) và Spiny bằng màu khối (sau khi đổi sang xám là độ sáng) và cách xếp khối, không bằng chi tiết vẽ.
- INTER_AREA lấy trung bình theo diện tích, nên vị trí lệch dưới một điểm ảnh vẫn hiện ra qua độ sáng ở mép vật. Vị trí không bị làm tròn tới 3 px.

**Bằng chứng ngoài (kích thước sprite).**
- Sprite NES là ô 8×8 (hoặc 8×16); OAM giữ tối đa 64 sprite [N: NESdev wiki, "PPU OAM"].
- Kích thước từng vật lấy từ bản rã mã SMB (doppelganger, SMBDIS.ASM, bản trên gist 1wErt3r) [N]:
  - `EnemyGraphicsTable` vẽ mỗi địch bằng lưới 2 cột × 3 hàng ô 8×8, ô `$fc` để trống.
  - Goomba, bọ đen, Spiny, cá Cheep-cheep và đạn Bill chỉ dùng 2×2 ô, tức 16×16.
  - Rùa thường và rùa bay, cây ăn thịt, Lakitu và Búa Bro dùng 2×3 ô, tức 16×24.
  - Bowser gồm hai nửa, mỗi nửa 2×3 ô.
  - `PlayerGraphicsTable` vẽ Mario 2 ô ngang × 4 ô dọc. Mario nhỏ dùng 4 ô dưới (16×16), Mario lớn dùng cả 8 ô (16×32).
  - Mỗi mắt xích thanh lửa là một ô 8×8 (`DrawFirebar`).
  - Mario chạm thanh lửa khi cách mắt xích dưới 8 px theo cả hai trục (`FirebarCollision`).

**Bằng chứng đo (phép quét tổng hợp).**
- Cách đo: đặt một khối đặc W×H, độ tương phản 1, ở 144 độ lệch pha (12 × 12 px), rồi cho qua đúng `cv2.resize(..., (84, 84), INTER_AREA)` từ 256×240. Script: `size_sweep.py` trong thư mục tạm.
- Cột "Đỉnh" là độ tương phản giữ lại ở điểm ảnh tốt nhất, cột "≥ 50%" là số điểm ảnh còn ít nhất nửa độ tương phản; cả hai cho dải từ pha xấu nhất tới pha tốt nhất.

| Vật | Gốc (px) | Ở 84×84 (điểm ảnh) | Đỉnh | Số điểm ảnh ≥ 50% |
|---|---|---|---|---|
| Cầu lửa, mắt xích thanh lửa, búa (một ô) | 8×8 | 2,6×2,8 | 1,00 / 1,00 | 6–9 |
| Lửa Bowser (thanh) | 24×8 | 7,9×2,8 | 1,00 / 1,00 | 22–24 |
| Mario nhỏ, Goomba, bọ đen, Spiny, đạn Bill | 16×16 | 5,2×5,6 | 1,00 / 1,00 | 25–34 |
| Rùa, cây ăn thịt, Lakitu, Búa Bro | 16×24 | 5,2×8,4 | 1,00 / 1,00 | 40–52 |
| Mario lớn | 16×32 | 5,2×11,2 | 1,00 / 1,00 | 55–69 |
| Bowser (hai nửa) | 32×24 | 10,5×8,4 | 1,00 / 1,00 | 80–98 |
| Chi tiết 4 px | 4×4 | 1,3×1,4 | 0,55 / 1,00 | 1–2 |
| Mắt, viền 2 px | 2×2 | 0,7×0,7 | 0,17 / 0,46 | 0 |
| Đường 1 px (khe, cột cờ) | 1×8 | 0,3×2,8 | 0,19 / 0,33 | 0 |

- **Ô nền 16 px** (gạch, mép hố, bậc thang) thành 5,2×5,6 điểm ảnh. Hố hẹp nhất rộng một ô, tức khoảng 5 điểm ảnh ngang: rõ về kích thước. Về độ tương phản ở màn ngày, xem Mục 3.
- **So các kích thước khác** (cùng phép quét):

| Kích thước | Ô 8×8 | Mario nhỏ 16×16 | Chi tiết 4×4: đỉnh | Chi tiết 2×2: đỉnh |
|---|---|---|---|---|
| 64×64 | 2,0×2,1 | 4,0×4,3 | 0,27–1,00 | 0,07–0,27 |
| 84×84 | 2,6×2,8 | 5,2×5,6 | 0,55–1,00 | 0,17–0,46 |
| 84×84 sau khi cắt HUD | 2,6×3,2 | 5,2×6,5 | 0,59–1,00 | 0,17–0,53 |
| 96×96 | 3,0×3,2 | 6,0×6,4 | 0,60–1,00 | 0,15–0,60 |
| 112×112 | 3,5×3,7 | 7,0×7,5 | 0,82–1,00 | 0,20–0,82 |

**Bằng chứng trong kho (ảnh thật).**
- Tôi dựng lại quan sát từ `docs/8-levels/*.mp4`. Video ghi mọi khung của trình giả lập, vì `RecordFrames` đứng trước `FrameSkip` trong chuỗi wrapper. Quan sát thứ k là max(khung 4k−1, khung 4k).
- Sai số nén h264 so với bảng màu NES gần nhất: trung vị 0–2,4 trên thang RGB, đủ nhỏ để đo.
- Hình so sánh lưu ở thư mục tạm (sẽ bị xóa khi dọn máy), xem Mục "Nguồn".
- Trong các khung đã xem, mọi địch, thanh lửa, hố và Mario đều nhìn thấy trên ảnh 84×84. Riêng Goomba và Mario ở màn ngày rất mờ (Mục 3).

**Suy luận.**
- **Tăng lên 96 hay 112 không cứu thêm vật nào.** Chỉ chi tiết 2–4 px rõ hơn, mà với ROM pixel thì địch gần như không có chi tiết cỡ đó. Spiny (không giẫm được) và Goomba (giẫm được) đã khác nhau về độ sáng: đỏ 107 so với nâu 124 cộng chân đen.
- **Giảm xuống 64** vẫn giữ mọi vật ≥ 8 px ở đỉnh 1,00, nhưng chi tiết 4 px có thể mất tới 73% độ tương phản.
- Với lối chơi của Mario, 84 nằm ở vùng an toàn. Không có lý do thị giác để đổi.

**Chỗ còn trống.**
- Chưa đo được mạng có thực sự phân biệt từng loại địch hay không. Muốn đo cần nhãn từ RAM; nhóm có sẵn cách đọc RAM để đếm trong `experiments/occlusion_map.py`.
- Phép đo trên video chỉ phủ 8 lượt chạm cờ. Các lượt chết có thể gặp cảnh khác, ví dụ nhiều búa trên màn hình.

## 3. Ảnh xám

**Kết luận.**
- Ảnh xám gộp ba màu khác hẳn nhau về sắc vào cùng một mức 124: nâu `$17`, nâu ô liu `$18`, xám `$00`.
- Nó đặt các màu này chỉ cách trời ngày (140) 16 mức. Ở màn ngày, đất, gạch, Goomba, phần nâu của Mario và ống tuyết vì thế gần như hòa vào trời. Ở màn đêm (nền đen, mức 0) và trong lâu đài, mọi thứ vẫn rõ.
- Đây là mất **biên độ**, không mất **thông tin**: trình giả lập không nhiễu, nên 124 và 140 luôn tách được. Các cặp trùng đúng mức xám thì cũng gần như trùng trong RGB, hoặc không quan trọng.
- RGB có thể giúp học nhanh hơn ở màn ngày lúc đầu, nhưng chưa có dấu hiệu nào rằng ảnh xám gây ra cái chết. Và RGB không được làm khi chưa xin phép (Mục 7).

**Bằng chứng ngoài.**
- Bảng màu là của nes-py 8.2.1 (`nes_py/nes/include/palette.hpp`). Các bảng màu của từng kiểu màn và của Mario lấy từ SMBDIS.ASM: `GroundPaletteData`, `CastlePaletteData`, `DaySnowPaletteData`, `NightSnowPaletteData`, `BackgroundColors`, `PlayerColors`.
- Mức xám tính bằng đúng `cv2.COLOR_RGB2GRAY` như `GrayResize`, script `palette_lum.py`.

| Màu NES | RGB | Mức xám | Dùng cho |
|---|---|---|---|
| `$22` | 6888FC | 140 | trời màn ngày |
| `$0F` | 000000 | 0 | trời màn đêm, nền lâu đài, viền, đạn Bill, bọ đen |
| `$16` | F83800 | 107 | đỏ của Mario, rùa đỏ, Spiny, thanh lửa, dung nham |
| `$27` | FCA044 | 177 | cam của Mario, lửa |
| `$18` | AC7C00 | **124** | nâu ô liu của Mario |
| `$17` | E45C10 | **124** | gạch, đất, thân Goomba |
| `$00` | 7C7C7C | **124** | ống ở màn tuyết, gạch tối lâu đài |
| `$1A` | 00A800 | 99 | rùa xanh, cây ăn thịt, ống |
| `$10` | BCBCBC | 188 | tường lâu đài, tuyết |
| `$21` | 3CBCFC | 157 | mây |

| Cặp vật trên nền | Chênh mức xám | Khoảng cách RGB |
|---|---|---|
| Goomba hoặc gạch nâu trên trời ngày | 16 | 270 |
| Phần nâu của Mario trên trời ngày | 16 | 261 |
| Ống xám màn tuyết trên trời ngày | 16 | 130 |
| Phần đỏ của Mario trên trời ngày | 33 | 301 |
| Rùa xanh trên trời ngày | 41 | 275 |
| Đạn Bill hoặc bọ đen trên trời ngày | 140 | 305 |
| Vật nâu trên nền đêm | 124 | 246 |
| Rùa xanh trên nền đêm | 99 | 168 |
| Thanh lửa (đỏ) trên gạch tối lâu đài (chỉ theo bảng màu, không gặp trong video 1-4) | 17 | 188 |
| Thanh lửa (cam) trên tường xám nhạt (chỉ theo bảng màu, không gặp trong video 1-4) | 11 | 139 |
| Phần nâu của Mario trên gạch nâu | 0 | 67 |

**Bằng chứng trong kho (đo trên quan sát dựng lại từ video).**
- **Màn nào ngày, màn nào đêm.** Màu nền đo từ video:
  - Trời ngày (mức xám 136–138 sau nén): 1-1, 4-1, 5-1, 5-2. 5-1 và 5-2 là màn ngày có cây tuyết trắng, ống xám (`DaySnowPaletteData`).
  - Nền đen: 3-1, 3-2, 6-1.
  - 1-4: nền đen, tường xám nhạt.
  - **Mâu thuẫn với bản tóm tắt nhóm gửi kèm đề bài nghiên cứu.** Bản đó xếp 5-1, 5-2 vào nhóm "đêm/tuyết" và 6-1 vào nhóm "ngày". Video cho thấy ngược lại. `docs/nhat-ky-trong-tu.md` (dòng 128–129) ghi 3-1 và 6-1 "ban đêm", khớp với video.
- **Điểm ảnh "chỉ khác về sắc".**
  - Cách đo: trong mọi quan sát (lấy cách một), xét các điểm ảnh của sân chơi có khoảng cách RGB tới màu nền > 100 sau khi co 84×84. Đếm phần trong số đó có |mức xám − mức nền| < 20. Script `hue_only.py`.
  - Kết quả: 1-1 74%, 4-1 71%, 5-1 76%, 5-2 79%; 3-1, 3-2 và 6-1 đều 0%.
  - Phần lớn là dải đất nâu và gạch, nhưng có cả Goomba, Mario và ống tuyết.
- **Đất và mép hố.** Trên ảnh 84×84, dải đất ở 10 hàng dưới cùng là một mảng phẳng mức 123 (p10 = p90 = 123) ở cả bốn màn ngày, trời là 138. Vậy mép hố ở màn ngày chỉ chênh khoảng 15 mức xám và không có vân. Ở 3-1 và 6-1, đất chênh 102–117 mức so với nền đen. (Đo trên mọi quan sát dựng lại.)
- **Độ tương phản của vật trong ảnh 84×84** (|mức xám − nền|, max / trung bình trên vùng vật; script `blobstats.py`):

| Vật | Mức nền | max / trung bình | Khoảng cách RGB lớn nhất (ảnh 84 màu) |
|---|---|---|---|
| Mario nhỏ, 5-1 (ngày) | 138 | 46 / 13,6 | 263 |
| Mario nhỏ, 3-1 (đêm) | 0 | 180 / 45,4 | 309 |
| Goomba, 5-1 (ngày) | 138 | 78–123 / 11–13 | 264–279 |
| Goomba, 5-2 (ngày) | 138 | 113 / 12,9 | 267 |
| Bọ đen, 5-2 (ngày) | 138 | 136 / 47,8 | 299 |
| Lakitu, 6-1 (đêm) | 0 | 251 / 81,1 | 435 |
| Thanh lửa, 1-4 (lâu đài) | 0 | 71 / 50 | không đo |
| Mario, 1-4 (lâu đài) | 0 | 113 / 93 | không đo |

  Ở Goomba, giá trị max đến từ hai chân đen; thân nâu gần như biến mất.
- **Thua có phải vì không nhìn thấy?**
  - 5-1 chết chủ yếu vì lấy mẫu xui: luôn chọn hành động mạnh nhất thì 31/31 lượt chạm cờ, và lấy mẫu lại từ 40 bước trước cứu được 78–91% số lượt chết [K: `docs/more-levels.md`, Mục 9.3].
  - Ở 5-2, mạng 9 màn "không biết cách qua" chỗ "hố sau đám bọ đen": từ 40 bước trước, cả hành động mạnh nhất lẫn lấy mẫu lại chỉ cứu khoảng 20%. Bọ đen là vật rõ nhất trên trời ngày (chênh 140 mức), nhưng mép hố thì chỉ chênh 15 mức (mục "Đất và mép hố" ở trên). Phép thử "xóa hố" ngay dưới đây cho thấy mạng có phản ứng với hố ở 5-2 không kém màn đêm, nên mép hố mờ khó là nguyên nhân chính. Phép thử chỉ dùng lượt chạm cờ, nên chưa loại hẳn được nguyên nhân thị giác ở đúng chỗ hỏng. [SL]
  - Ba màn yếu nhất của mạng 8 màn theo Y (seed 7 và 11) là 5-2 (167/200, ngày), 3-1 (174/200, đêm) và 5-1 (182/200, ngày) [K: brief]. Có cả màn ngày lẫn màn đêm.
  - Mạng 1-1 riêng đạt 198/200 Y, mạng 4-1 riêng đạt 197/200, đều là màn ngày [K: brief]. Mạng 8 màn chạm cờ 20/20 ở 1-1 trong `docs/8-levels/ket-qua-1-1.json`.
- **Phép thử "xóa hố" (ngoại tuyến: chỉ chạy mạng trên CPU, không chạy trình giả lập).** Script `pit_paint3.py` trong thư mục tạm.
  - **Cách làm.**
    - Nạp `docs/8-levels/8-levels.pt` bằng `load_model`.
    - Lấy mọi quan sát dựng lại có hố trong cột 41–70 của ảnh 84.
    - Ở cả 4 khung xếp chồng, xóa hố: chép một cột đất ngay bên trái hố đè lên hàng 70–83 của vùng hố. Vùng hố nới thêm 3 cột mỗi bên để xóa cả vạch sáng ở mép hố.
    - Đối chứng dương: trên các quan sát có đất phẳng ở cột 40–60, vẽ một hố giả (hàng 72–83 thành màu trời) ở cột 44–55.
    - Đo khoảng cách biến thiên toàn phần (TV) giữa hai phân bố 7 hành động, và độ đổi của V.
  - **Kết quả khi hố ở ngay trước Mario** (mép hố ở cột 41–46):

    | Màn | Nền | Số quan sát | TV trung bình | Phần có TV > 0,2 | TV lớn nhất |
    |---|---|---|---|---|---|
    | 1-1 | ngày | 11 | 0,07 | 9% | 0,32 |
    | 4-1 | ngày | 22 | 0,23 | 36% | 0,90 |
    | 5-1 | ngày | 17 | 0,14 | 29% | 0,66 |
    | 5-2 | ngày | 34 | 0,17 | 32% | 0,91 |
    | 3-1 | đêm | 17 | 0,24 | 41% | 0,94 |
    | 3-2 | đêm | 8 | 0,14 | 38% | 0,61 |
    | 6-1 | đêm | 36 | 0,10 | 19% | 0,85 |

  - Khi hố còn xa (mép ở cột 47–70), TV trung bình chỉ 0,05–0,09 ở mọi màn.
  - Đối chứng dương (hố giả trên đất phẳng): TV trung bình 0,06 ở bốn màn ngày, 0,08–0,16 ở ba màn đêm. Phần có TV > 0,2 là 9–11% ở màn ngày, 13–26% ở màn đêm.
  - **Đọc kết quả.**
    - Mạng có thấy hố thật ở màn ngày, và phản ứng gần ngang màn đêm. Mép hố chênh 15 mức xám không làm mạng mù. [SL]
    - Mạng phản ứng yếu với hố giả ở chỗ lạ. Có lẽ nó dựa nhiều vào ngữ cảnh của màn mà nó đã thuộc. Hố giả ở màn ngày còn gây phản ứng yếu hơn ở màn đêm. Đây là dấu hiệu yếu rằng vật lạ có độ tương phản thấp khó gây phản ứng hơn. Chưa đủ để kết luận. [SL]
  - **Giới hạn.**
    - Quan sát chỉ lấy từ lượt chạm cờ.
    - Không có nhãn "quyết định đúng", nên TV chỉ đo mạng có dùng hình hố hay không, không đo dùng đúng hay sai.
    - Bản đầu của phép thử (`pit_paint.py`, `pit_paint2.py`) xóa thiếu hàng 72–73 và vạch sáng ở mép hố, nên cho kết quả sai. Đừng dùng số của hai script đó.

**Suy luận.**
- **Vì sao mạng vẫn học được:**
  - Trong lúc học, khung hình là đúng màu bảng màu, không nhiễu nén. Bước 16/255 ≈ 0,063 sau khi chuẩn hóa vẫn là một tín hiệu sạch.
  - Lớp tích chập đầu và Adam tự co giãn trọng số để bắt được nó.
  - Goomba còn có hai chân đen (chênh 140). Mario có phần cam (177) và phần đỏ (107).
- **Chỗ ảnh xám có thể làm hại:**
  - Học chậm hơn lúc đầu ở màn ngày, vì biên độ nhỏ làm gradient của các đặc trưng đó nhỏ.
  - Kém bền với những chỗ hai màu cùng mức xám chồng lên nhau, ví dụ Mario trên gạch nâu: phần nâu của Mario trùng hẳn với gạch.
  - Cả hai đều chưa đo được trong kho.
- **Chi phí của RGB:**
  - Lớp tích chập đầu nhận 12 kênh thay vì 4: MAC của Nature tăng 70%, của IMPALA tăng 15% (Mục 8).
  - Bộ nhớ quan sát tăng 3 lần: 2048 quan sát mỗi vòng từ 58 MB lên 173 MB.
  - Không đáng kể với máy hiện tại. Rào cản là luật, không phải chi phí.

**Chỗ còn trống.**
- Chưa có thí nghiệm RGB so với ảnh xám nào cho Mario.
- Procgen dùng RGB vì trong các trò đó màu mang thông tin, nhưng không có phép so sánh trực tiếp với ảnh xám để dẫn ra đây.

## 4. HUD

**Kết luận.** Cắt HUD không đáng làm. Thêm điểm ảnh cho sân chơi chỉ được lợi nhỏ (tăng 15% độ phân giải dọc). HUD không ảnh hưởng tới quyết định của mạng. Muốn cắt ở môi trường thì phải sửa `GrayResize`, thứ không nên đụng (Mục 7).

**Bằng chứng trong kho.**
- HUD chiếm hàng 0–31 của khung gốc, tức hàng 0–10 của ảnh 84 (13% diện tích). Chữ HUD nằm ở hàng 5–10 [K: docstring `experiments/hud_mask_eval.py`, đã đo ở 1-1, 4-1, 3-2].
- Che dải HUD chỉ tạo 2–5% tổng |dV| và 0–1% tổng KL [K: `docs/inside-the-network.md` §2.3–2.4].
- Phép sửa HUD lúc chấm, 100 lượt, seed 7, checkpoint 2.904.064 của lượt 1-1+4-1 [K: `runs/1-1+4-1/from-scratch/eval/hud-edit-002904064/summary.txt`]:
  - Không sửa: 99 và 99 cờ.
  - Xóa, đóng băng hay thay HUD màn khác: 97–98 cờ.
  - Chênh lệch nằm trong nhiễu của 100 lượt.

**Suy luận.**
- **Lợi ích nếu cắt.** Cắt HUD rồi co 256×208 về 84×84 đổi tỉ lệ dọc từ 0,350 lên 0,404. Mario nhỏ đi từ 5,2×5,6 lên 5,2×6,5 điểm ảnh, ô 8×8 từ 2,6×2,8 lên 2,6×3,2. Theo Mục 2, kích thước hiện tại đã đủ, nên lợi này nhỏ.
- **Cắt trong mạng.** Có thể cắt hàng 0–10 ngay trong `forward` (thay đổi kiến trúc, được phép). Cách này bỏ được một đặc trưng có thể gây học thuộc (đồng hồ), nhưng không thêm điểm ảnh nào cho sân chơi. Phép thử HUD cho thấy mạng không dùng đồng hồ, nên lợi gần bằng 0.

## 5. Frame skip 4 và max 2 khung cuối

**Kết luận.**
- **Max 2 khung.** NES có nhấp nháy sprite thật. Trong SMB nó có chu kỳ 3 khung, và có xuất hiện trong video (3-2, khi nhiều rùa cùng hàng). Max hai khung chỉ khôi phục được một phần: vật hiện 1 trong 3 khung thì hiện trong 2/3 số quan sát thay vì 1/3. Ở mọi chỗ khác, max chỉ tạo một vệt chuyển động nghiêng về phía sáng. Không có hại, và bị khóa bởi bài kiểm tra công khai, nên giữ.
- **Frame skip 4** cho 15 quyết định mỗi giây và lượng tử hóa điều khiển theo đơn vị 4 khung. Đủ cho mọi cú nhảy đã gặp: chuỗi nhảy đúng ở 1-3 có tồn tại với skip 4, chỗ nghẽn ở đó là khám phá.
- **Đổi skip** đổi nghĩa của giao thức chấm và ngân sách. Không nên đổi.

**Bằng chứng ngoài.**
- **Giới hạn của NES.** Mỗi dòng quét chỉ vẽ được 8 sprite: OAM phụ có "32 bytes (enough for 8 sprites)" [N: NESdev wiki, "PPU OAM", mục Details]. nes-py 8.2.1 mô phỏng đúng: vòng đánh giá sprite trong `ppu.cpp` dừng sau 8 sprite mỗi dòng (`if (++j >= 8) break;`) [N: mã nes-py, tag 8.2.1].
- **Cách SMB xoay sprite.** SMB gọi `SpriteShuffler` mỗi khung. Hàm này cộng một lượng xoay vào vị trí OAM của các vật, và bộ đếm `SprShuffleAmtOffset` chạy 0 → 1 → 2 → 0 [N: SMBDIS.ASM]. Tôi không đọc ba giá trị trong `SprShuffleAmt`, nên chu kỳ 3 khung ở đây là suy luận [SL]; video 3-2 dưới đây xác nhận nó. Max hai khung liền nhau chỉ khôi phục được vật bị ẩn ở một trong hai khung, không khôi phục được vật bị ẩn cả hai.
- **Bằng chứng chung về frame skip:**
  - Braylan và cộng sự 2015 (AAAI Workshop) kết luận frame skip là "a powerful parameter"; với Space Invaders và Q*Bert, skip lớn là then chốt. Tôi chỉ đọc tóm tắt qua kết quả tìm kiếm.
  - Kalyanakrishnan và cộng sự 2021 (arXiv 2102.03718):
    - §5.3: mất mát do lặp hành động có thể bù bằng "a shorter task horizon".
    - §6.1: giảm γ **không** tương đương tăng frame skip.
    - Trên Acrobot, d = 3 là tốt nhất.
  - Hessel và cộng sự 2019 (§3.2, Phụ lục B): tác tử không lặp hành động thì "appeared to plateau earlier"; tác giả đoán lặp hành động giúp khám phá.
  - Mnih 2015: k = 4 cho mọi trò.
  - Machado 2018: dùng 5.

**Bằng chứng từ mã SMB và từ ROM môi trường dùng.**
- **ROM có hằng số vật lý của bản PAL, không phải NTSC.** SMBDIS.ASM là bản rã của SMB NTSC. Tôi tìm các bảng hằng của bản rã trong tệp `gym_super_mario_bros/_roms/super-mario-bros.nes` (chỉ đọc byte, không chạy) và thấy mọi bảng chuyển động đều nhân khoảng 1,2 [K + SL]:

  | Hằng | SMBDIS.ASM (NTSC) | ROM của gym-super-mario-bros |
  |---|---|---|
  | `MaxRightXSpdData` (chạy, đi, …) | `$28 $18 $10` | `$30 $1C $13` |
  | `JumpMForceData` | `$20 $20 $1E $28 $28 $0D $04` | `$30 $30 $2D $38 $38 $0D $04` |
  | `FallMForceData` | `$70 $70 $60 $90 $90 $0A $09` | `$A8 $A8 $90 $D0 $D0 $0A $09` |
  | `PlayerYSpdData` | `$FC $FC $FC $FB $FB $FE $FF` | `$FB $FB $FB $FA $FA $FE $FF` |
  | Nạp lại `GameTimerCtrlTimer` | `$18` (24 khung) | `$14` (20 khung) |
  | Nạp lại `IntervalTimerControl` | `$14` | `$11` |

  - Đây đúng là kiểu chỉnh của bản PAL: máy PAL chạy 50 khung/giây, nên mọi tốc độ được nhân 60/50 = 1,2 để giữ nhịp game theo thời gian thật. Nhưng nes-py chạy ROM này ở 60 khung/giây, nên Mario trong dự án chạy nhanh hơn Mario NTSC 1,2 lần. [SL]
  - Hai phép đo trên video xác nhận độc lập. Khi chạy hết tốc, cảnh cuộn 3 px mỗi khung ghi (969/1159 cặp khung ở 1-1). Đồng hồ trên HUD đổi số mỗi 20 khung. [K: `docs/8-levels/1-1.mp4`, `5-1.mp4`, `3-1.mp4`; `RecordFrames` ghi mọi khung]
  - Bản ROM "pixel" mà môi trường dùng có phần mã (PRG) giống hệt bản thường từng byte. Chỉ phần đồ họa (CHR) khác. Mọi luận điểm về logic game dưới đây vì vậy áp dụng cho ROM pixel.
  - Các hằng mà tôi không đối chiếu với ROM (`JumpspringTimer`, đồng hồ ẩn của địch) có thể cũng đã được chỉnh. Số khung lấy từ bản rã chỉ là xấp xỉ.

**Bằng chứng từ mã SMB (SMBDIS.ASM, số đã đổi theo ROM ở trên).**
- **Nhảy cần một lần bấm A mới.** `CheckForJumping` chỉ cho nhảy khi A đang bấm và không bấm ở khung trước (`and PreviousA_B_Buttons`). Với skip 4, muốn nhảy lại phải có một bước không bấm A, tức mất 4 khung.
- **Độ cao nhảy phụ thuộc thời gian giữ A.** Lực rơi khi còn giữ A là `JumpMForceData`, khi đã thả là `FallMForceData`. Với ROM của dự án, đó là `$30`/`$38` so với `$A8`/`$D0`, và vận tốc dọc ban đầu là −5 hoặc −6 (`PlayerYSpdData`). Thời điểm thả A chỉ chọn được theo bội số 4 khung.
- **Tốc độ ngang tối đa** trong ROM của dự án là `$30` khi chạy và `$1C` khi đi (`MaxRightXSpdData`). `MoveObjectHorizontally` lấy nửa byte cao làm số điểm ảnh nguyên và nửa byte thấp làm phần 1/16, nên đó là 3,0 và 1,75 px/khung. (Bản NTSC: 2,5 và 1,5.)
- **Lò xo.** Muốn nảy cao phải bấm A mới trong vài bước hoạt ảnh của lò xo. Theo bản rã NTSC, mỗi bước hoạt ảnh kéo dài khoảng 5 khung (`JumpspringTimer` = 4), nên cửa sổ dài khoảng 10 khung. Tôi chưa kiểm hằng này trong ROM. Với skip 4 vẫn có 2–3 lần chọn, nhưng phải thả A ở bước ngay trước đó.
- **Đồng hồ trò chơi** giảm 1 đơn vị mỗi 20 khung trong ROM của dự án (`GameTimerCtrlTimer` nạp lại `$14`, là bộ đếm giảm mỗi khung). Màn 400 đơn vị kéo dài 8.000 khung (133 s ở 60 khung/giây), màn 300 đơn vị kéo dài 6.000 khung (100 s). 1-4 và 5-1 là màn 300 đơn vị (thấy trên HUD trong video).

**Bằng chứng trong kho.**
- **Nhấp nháy.** Tôi tìm mẫu A-B-A (vật có ở khung t−1 và t+1 nhưng không có ở t) sau khi bù độ cuộn ngang, script `maxpool_flicker.py`. Bộ dò báo khoảng 330 khung, phần lớn là báo nhầm.
  - Đã xem bằng mắt: các ứng viên ở cột của Mario (Mario đang rơi, chữ điểm "200" bay lên), cảnh Bowser ở 1-4 (khung 836–844, không vật nào biến mất), và dãy ứng viên dày nhất ở 3-2 (khung 243–264).
  - **3-2, khung 248–256: nhấp nháy thật.** Hai rùa xanh đứng cùng hàng với Mario và các khối. Một con chỉ hiện ở khung 249, 252, 255, tức 1 trong mỗi 3 khung. Đúng chu kỳ 3 khung của `SpriteShuffler`. [K: `docs/8-levels/3-2.mp4`]
  - Ứng viên ở 3-1 (khung 1270–1282) là một vật 8×8 rơi đều 5 px mỗi khung, không phải nhấp nháy. Ứng viên ở 1-4 (khung 742–764, cách 2 khung) là thanh lửa quay. Các ứng viên còn lại tôi chưa xem hết.
  - Kết luận: có nhấp nháy, ít nhất ở cảnh nhiều rùa cùng hàng. Phép max hai khung giúp được một nửa ở những cảnh này.
- **Tác dụng phụ của max.** Max theo từng kênh RGB rồi lấy độ sáng cho ra ảnh luôn sáng ít nhất bằng từng khung. Nên vật tối trên nền sáng bị mòn theo quãng đường nó đi trong một khung, còn vật sáng trên nền tối được nối dài.
  - Đo ở độ phân giải gốc, sân chơi, ngưỡng 24 mức xám:
    - Màn ngày (1-1, 4-1, 5-1, 5-2): 3,2–4,9% điểm ảnh của vật trong khung cuối bị max xóa thành màu trời.
    - Màn đêm (3-1, 3-2, 6-1): 0% bị xóa, nhưng có thêm 3,9–4,5% điểm ảnh vệt.
    - 5-1 và 5-2: thêm 13% điểm ảnh vệt, do cây tuyết trắng trượt khi màn hình cuộn.
  - Trên ảnh 84×84, 88–94% số quan sát có ít nhất một điểm ảnh sân chơi đổi hơn 24 mức vì max.
- **Tốc độ và chuỗi nhảy đã đo.** Ở 1-3, Mario tới bệ thấp với tốc độ 10–12 px/bước [K: `docs/optimize-1-1.md`, bảng quanh dòng 1024]. 12 px/bước là tốc độ tối đa 3,0 px/khung × 4. Ở 1-1, mạng 8 màn đi 3121 px trong 264 bước, trung bình 11,8 px/bước [K: `docs/8-levels/ket-qua-1-1.json`]. Chuỗi nhảy đúng lên bệ cao có tồn tại với skip 4 (cú nhảy viết sẵn S+P, Mục 18). Chỗ nghẽn là chuỗi đúng quá hiếm (≤ 1,5% mỗi lượt, Mục 20), không phải skip.
- **Độ dài lượt.** Các lượt chạm cờ trong `docs/8-levels/ket-qua-*.json` dài 192–372 bước, tức 770–1490 khung, 13–25 s.

**Bảng đánh đổi khi đổi skip** [SL, tính từ các số trên]. γ giữ cùng tầm nhìn tính bằng giây là γ' = γ^(k/4); với γ = 0,9 ở skip 4, tầm nhìn 1/(1 − γ) × k/60 = 0,67 s.

| Skip k | Quyết định mỗi giây | Khoảng cách hai điểm cất nhảy khi chạy | γ để giữ tầm nhìn 0,67 s (từ 0,9) | Từ 0,92 | Số bước của một lượt 1-1 (264 bước ở skip 4) | NOOP 0–30 bước = | Trần 3000 bước = | 10M bước = giờ chơi |
|---|---|---|---|---|---|---|---|---|
| 2 | 30 | 6 px | 0,949 | 0,959 | 528 | 0–1,0 s | 100 s | 92,6 h |
| 3 | 20 | 9 px | 0,924 | 0,939 | 352 | 0–1,5 s | 150 s | 138,9 h |
| **4** | **15** | **12 px** | **0,90** | **0,92** | **264** | **0–2,0 s** | **200 s** | **185,2 h** |
| 6 | 10 | 18 px | 0,854 | 0,882 | 176 | 0–3,0 s | 300 s | 277,8 h |

**Suy luận.**
- **Skip 2 hay 3 làm khó nhiều thứ cùng lúc:**
  - Bài toán giao điểm thưởng dài gấp 2 hoặc 1,33 lần theo số bước.
  - Phải chỉnh lại γ, λ, `num_steps`, `max_no_progress_steps` (200 bước ở skip 4 là 13,3 s) và `failure_restart`.
  - Trong ngân sách 10M bước, tác tử thấy ít giờ chơi hơn.
  - Tốc độ bước mỗi giây tăng ít hơn 2 lần, vì một phần chi phí mỗi bước là cố định (wrapper, đổi kích thước ảnh, truyền dữ liệu giữa tiến trình, chọn hành động). Nên tính theo giờ máy, số khung thấy được không tăng.
  - Ở skip 2, trần 3000 bước (100 s) bằng đồng hồ của màn 300 đơn vị và đến trước đồng hồ của màn 400 đơn vị (133 s). Chỉ ảnh hưởng tới chính sách chậm hoặc bị kẹt.
  - Độ trải của điểm xuất phát lúc chấm (NOOP 0–30) còn một nửa thời gian chơi, nên pha của địch lúc chấm ít đa dạng hơn.
- **Skip 6** làm khoảng cách hai điểm cất nhảy thành 18 px, hơn một ô 16 px. Cú nhảy chính xác (5-2 sau đám bọ đen, rùa có cánh ở bậc thang) sẽ khó hơn.
- **Skip 3 hoặc 6 khóa pha với nhấp nháy.** Nhấp nháy của SMB có chu kỳ 3 khung. Với skip 3 hoặc 6, hai khung cuối của mỗi bước luôn rơi vào cùng hai pha trong chu kỳ, nên một vật chỉ hiện ở pha còn lại sẽ **không bao giờ** hiện trong quan sát. Với skip 4, cặp pha xoay vòng qua từng bước, nên vật đó hiện ở 2/3 số bước. Đây thêm một lý do để không dùng skip là bội của 3. [SL]
- **Không có lý do nào cho thấy skip khác 4 tốt hơn trên Mario.** Nhóm đã giải 1-1, 4-1, 2-3 và 8 màn với skip 4, và các chỗ hỏng đã phân tích đều không quy về độ thô của điều khiển.

**Chỗ còn trống.**
- Chưa đo bao nhiêu phần chi phí mỗi bước là trình giả lập và bao nhiêu là chi phí cố định. Muốn biết phải đo một môi trường riêng lẻ, việc này cần chạy trình giả lập nên tôi không làm.
- Chưa kiểm tra nhấp nháy trên các lượt chết, nơi có thể có nhiều sprite hơn (Búa Bro và búa ở 5-2).

## 6. Xếp 4 khung và các lựa chọn khác

**Kết luận.** 4 khung cách nhau 4 khung NES phủ khoảng 14 khung, tức 0,23 s. Đủ cho mọi thông tin chuyển động mà ảnh hiện ra. Thông tin còn thiếu là các đồng hồ ẩn, thứ thêm khung (8 khung, 0,5 s) cũng không lấy được trọn. LSTM về nguyên tắc là thay đổi kiến trúc, nhưng không hợp với cách `evaluate.py` gọi mạng.

**Bằng chứng ngoài.**
- Nature 2015: m = 4, nhưng "robust to different values of m (for example, 3 or 5)".
- DreamerV2 và Agent57 bỏ hẳn xếp khung, nhờ trạng thái hồi quy.
- Querido 2023, Bảng 1: PPO một khung kèm LSTM kém PPO xếp 4 khung ở SpaceInvaders (còn một nửa điểm). Tác giả cho rằng LSTM không giữ được vận tốc và hướng của vật. Chỉ có 3 lượt mỗi cấu hình.
- Mario: với quan sát dạng lưới từ RAM, 2 khung và 4 khung đều qua 1-1, còn 1 khung thì kẹt trước một viên gạch [K: `research_notes/Mario PPO paper review/mario_prior_work.md`, dẫn repo GitHub yumouwei; tôi không đọc lại].

**Bằng chứng từ mã SMB (theo bản rã NTSC; hằng trong ROM của dự án có thể khác, Mục 5).** Cây ăn thịt chỉ trồi lên khi bộ đếm `EnemyFrameTimer` hết và Mario cách nó từ `$21` (33 px) trở lên (`MovePiranhaPlant`, `ChkPlayerNearPipe`). Khi cây còn nằm trong ống, không khung nào cho biết bộ đếm còn bao lâu.

**Bằng chứng trong kho.**
- Chỗ chết của 5-1 có "hai ống có cây ăn thịt; Mario đáp lên ống đúng lúc cây trồi lên" [K: `docs/more-levels.md` §9.2]. Nhưng lấy mẫu lại từ 40 bước trước cứu được 65–86% (§9.3). Vậy chính sách tránh được nếu chắc tay hơn, không cần nhớ thêm.
- `tests/test_model.py` đã thử `in_channels=2`. `evaluate.py` dựng mạng với `in_channels = frame_stack`. Đổi số khung không cần sửa mã.

**Suy luận (thông tin nào cần lịch sử).**
- **Lấy được từ 4 khung:**
  - Vận tốc ngang của Mario: Mario đứng yên giữa màn hình khi màn hình cuộn, nên vận tốc hiện ra qua cảnh trôi sang trái, 12 px gốc = 3,9 điểm ảnh mỗi bước khi chạy hết tốc.
  - Vận tốc và gia tốc dọc, tức pha nhảy.
  - Hướng đi của địch, chiều và tốc độ quay của thanh lửa, pha bay của rùa có cánh, chiều đi của đạn Bill.
- **Không lấy được từ 4 khung:**
  - Bộ đếm của cây ăn thịt, của Búa Bro (nhảy, ném), của súng bắn đạn Bill, của Lakitu ném Spiny.
  - Trạng thái "A đang giữ": nó quyết định hành động A tiếp theo có thành cú nhảy hay không, và chỉ hiện gián tiếp qua quỹ đạo.
  - Đưa hành động trước vào mạng thì vi phạm luật 3.5.2, vì đầu vào chỉ được là khung hình.
- **2 hay 3 khung** có lẽ vẫn đủ: vận tốc cần 2 khung, gia tốc cần 3.
- **8 khung** chỉ thêm 0,27 s lịch sử, không đủ cho các bộ đếm kéo dài vài giây. Lớp tích chập đầu của Nature tăng 35% MAC, của IMPALA tăng 7%.
- **LSTM hoặc GRU:**
  - `evaluate.py` gọi `model.act(obs)` từng bước, không báo đầu lượt, không truyền trạng thái ẩn. Mạng sẽ phải tự giữ trạng thái và tự đoán lúc lượt mới bắt đầu.
  - `train.py` và `ppo_update` phải đổi sang minibatch theo chuỗi.
  - Rủi ro cao, lợi không rõ. Không nên làm.

**Chỗ còn trống.** Chưa có thí nghiệm nào trong kho đổi `frame_stack` trên ảnh thật.

## 7. Có được đổi không

**Kết luận.** Thay đổi ở phía mạng thuộc "đổi kiến trúc" (§3.4) và được phép. Thay đổi ở phía môi trường đụng tới đường quan sát dùng chung lúc chấm và hàm có bài kiểm tra công khai, nên không nên làm khi chưa có câu trả lời của giảng viên.

**Bằng chứng trong kho.**
- `de-bai.md`:
  - §2 mô tả quan sát là "4 ảnh xám 84×84 xếp chồng".
  - §3.4 liệt kê các kỹ thuật được dùng, không nhắc tới tiền xử lý.
  - §3.5.1 cấm sửa `evaluate.py` và "phần `eval_mode`" của `env.py`.
  - §3.5.2: đầu vào chỉ gồm "các khung hình đã tiền xử lý".
  - §3.1: `GrayResize`, `FrameSkip` là phần cài đặt được chấm bằng `tests/test_wrappers.py` (6 điểm).
- Docstring của `env.py` ghi phần quan sát phải giống hệt lúc học và lúc chấm.
- `GrayResize` chỉ nhận một `size` vuông và không có tham số cắt ảnh hay giữ màu.

| Thay đổi | Cần sửa gì | Phân loại | Câu hỏi cho giảng viên (nếu cần) |
|---|---|---|---|
| `frame_stack` 1, 2, 3, 8 | Chỉ cấu hình. Mạng nhận `in_channels = frame_stack`, `evaluate.py` đọc từ cấu hình | **Thí nghiệm cho báo cáo: được.** **Checkpoint nộp: mơ hồ**, vì lệch chữ "4 ảnh" ở §2 | "Checkpoint nộp có được dùng `frame_stack` hoặc `size` khác bảng ở §2 không, nếu `evaluate.py` không sửa và vẫn đọc từ cấu hình?" |
| `size` khác 84 (64, 96, 112) | Cấu hình, cộng một khóa `model.size` để Nature và IMPALA tính lại kích thước lớp FC. Bài kiểm tra mặc định vẫn qua | **Thí nghiệm cho báo cáo: được.** **Checkpoint nộp: mơ hồ**, vì lệch chữ "84×84" ở §2 | Cùng câu hỏi trên |
| `frame_skip` khác 4 | Chỉ cấu hình | **Mơ hồ.** Đổi nghĩa của NOOP 0–30, trần 3000 bước và ngân sách 10M tính theo thời gian chơi | "Ngân sách 10M và giao thức chấm có được hiểu theo bước tác tử với frame skip khác 4 không?" |
| Bỏ max 2 khung hoặc max 3 khung | Sửa `FrameSkip` | **Không được.** Làm hỏng bài kiểm tra công khai, đổi quan sát lúc chấm | – |
| Cắt HUD trong môi trường | Sửa `GrayResize` hoặc dòng gọi nó trong `make_env` (nằm ngoài khối `if not eval_mode:`) | **Không nên.** Đụng đường quan sát dùng chung; mơ hồ với §3.5.1 | "Có được thêm tham số cắt ảnh vào `GrayResize` không?" |
| Cắt HUD hoặc co ảnh trong `forward` | Sửa `model.py` | **Được phép** (§3.4) nhưng vô ích: không thêm điểm ảnh nào | – |
| RGB | Sửa `GrayResize` (trái với docstring và `test_grayresize_uses_luminance_not_channel_mean`), đổi hình dạng quan sát | **Không được** khi chưa xin phép; trái với chữ "ảnh xám" ở §2 | "Có được nộp checkpoint đọc ảnh màu không?" |
| LSTM hoặc GRU | `model.py`, `train.py`, `ppo.py` | Kiến trúc thì được, nhưng không hợp với `act(obs)` không trạng thái. **Không nên** | – |
| Sticky actions chỉ lúc học | Một wrapper trong `if not eval_mode:`. Wrapper này nằm sau `FrameSkip`, nên chỉ lặp được **cả bước tác tử** (4 khung), không thêm được 1 khung lẻ. Muốn skip ngẫu nhiên 4–5 phải sửa `FrameSkip`, tức đụng đường quan sát dùng chung | **Được phép** ở mức bước tác tử (mẹo huấn luyện) | – |

**Suy luận.** Mọi đổi `frame_stack`, `size` hay `frame_skip` cho checkpoint nộp nên hỏi trước bằng văn bản, vì §2 ghi rõ "4 ảnh xám 84×84". Thay đổi chỉ dùng trong thí nghiệm của báo cáo, không dùng cho bản nộp, thì không cần hỏi.

## 8. Chi phí tính toán

**Kết luận.** Trên máy hiện tại, mọi biến thể đều rẻ so với trình giả lập. Đổi độ phân giải không làm nhanh hay chậm đáng kể.

**Bằng chứng (tính giải tích, script `macs.py`).** MAC mỗi quan sát, bỏ qua hai đầu ra. Số tham số khớp với mã: Nature 1.688.232, IMPALA 1.091.288 tham số tính cả hai đầu.

| Đầu vào | Nature: MMAC (so với 84×84×4) | Nature: tham số | IMPALA: MMAC (so với 84×84×4) | IMPALA: tham số |
|---|---|---|---|---|
| 84×84×4 (hiện tại) | 9,3 (1,00) | 1,68M | 54,2 (1,00) | 1,09M |
| 64×64×4 | 4,1 (0,44) | 0,60M | 31,2 (0,58) | 0,62M |
| 96×96×4 | 12,1 (1,29) | 2,18M | 70,2 (1,29) | 1,28M |
| 112×112×4 | 17,7 (1,89) | 3,36M | 95,5 (1,76) | 1,70M |
| 84×84×2 (xếp 2) | 7,7 (0,82) | 1,68M | 52,2 (0,96) | 1,09M |
| 84×84×8 (xếp 8) | 12,6 (1,35) | 1,69M | 58,3 (1,07) | 1,09M |
| 84×84×12 (RGB × 4) | 15,9 (1,70) | 1,70M | 62,4 (1,15) | 1,09M |

**Bằng chứng trong kho.**
- Trên máy cũ (GTX 1650 Ti), sau khi chuyển sang GPU, khoảng 82% thời gian mỗi vòng là thu dữ liệu [K: `docs/config-review.md` §5].
- Lượt IMPALA 8 màn hiện tại chạy khoảng 390 bước/giây với GPU bận khoảng 4% (brief).
- Ghi chú cũ đề xuất IMPALA ở 64×64 để giảm chi phí [K: `research_notes/.../architecture_and_eval.md`]. Đề xuất đó viết cho máy cũ chạy torch trên CPU. Trên máy mới nó không còn cần thiết.

**Suy luận.** Ngay cả 112×112 với IMPALA (1,76 lần MAC) cũng chỉ thêm vài phần trăm thời gian mỗi vòng. Chi phí thật của mọi đổi độ phân giải hay màu nằm ở số bước cần để kiểm chứng (bảng đề xuất), không ở tính toán.

## Đề xuất, xếp theo lợi ích trên chi phí

Mức nhiễu để so: khoảng ±13 cờ trên 200 lượt chấm (Y) mỗi màn, và hai seed cùng cấu hình lệch tới khoảng 12 cờ trên 200 (brief). Tốc độ lấy từ brief: khoảng 580 bước/giây cho một lượt Nature một màn.

| # | Đề xuất | Tác dụng kỳ vọng | Chi phí | Luật | Cách thử và quy tắc quyết định | Độ tin cậy |
|---|---|---|---|---|---|---|
| 1 | Giữ 84×84 xám, skip 4, xếp 4, max 2 khung; ghi đoạn biện minh vào báo cáo | Không đổi điểm; báo cáo chặt hơn | 0 | Được phép | – | Cao |
| 2 | Kiểm tra "thấy mà vẫn chết" ở 3-1 (x 2900–3000) và 5-2 (x 1800–1900) bằng `experiments/more_levels_analysis/policy_profile.py` và `experiments/noop_sweep.py` có sẵn, trên checkpoint 8 màn hiện tại | Quyết định có nên nghĩ tới đổi quan sát hay không. Bậc rẻ nhất đã làm ngoại tuyến (phép thử "xóa hố", Mục 3): mạng có thấy hố ở màn ngày. Có thể làm thêm theo cùng cách cho Goomba và bọ đen mà không cần trình giả lập | Chỉ chấm: khoảng 400 lượt × 300 bước, chừng 15–30 phút CPU, **cần Dũng duyệt** (đây là chạy trình giả lập), và nên chạy sau khi lượt 10M xong | Được phép (chẩn đoán) | Nếu hành động mạnh nhất qua ≥ 90% ở đúng chỗ đó, hoặc lấy mẫu lại từ 16–40 bước trước cứu ≥ 70%, thì mạng có thấy, và đổi tiền xử lý không đáng làm. Nếu cả hai đều thấp và chỗ chết là vật mờ hoặc mép hố ở màn ngày, mới xét đề xuất 5 | Cao (công cụ đã dùng ở 5-1 và 5-2) |
| 3 | Thí nghiệm so sánh cho báo cáo: `frame_stack` 4 so với 1, và 2 nếu còn thời gian, trên 1-1 | Xếp 1 khung có lẽ học chậm hơn rõ (mất vận tốc); xếp 2 gần bằng 4 | 2–3 cấu hình × 2 seed × 614.400 bước = 2,5–3,7M bước, khoảng 1,2–1,8 giờ nếu chạy lần lượt | Được phép (khóa cấu hình, chỉ dùng cho báo cáo) | `configs/group-1-1-fast.yaml`, chỉ đổi `env.frame_stack`; seed 1 và 2. Đo Y (seed 7 + 11) và số bước tới tỉ lệ chạm cờ 0,8 lúc học (`progress.csv`). Chỉ kết luận khi chênh lệch trung bình hai seed > 12/200 và cùng chiều ở cả hai seed | Trung bình |
| 4 | Sticky actions ở mức bước tác tử chỉ lúc học: với xác suất nhỏ (ví dụ 0,1), lặp lại hành động của bước trước thay cho hành động mới (tức thêm 4 khung). Mục đích: chính sách bớt phụ thuộc pha xuất phát (5-2 hỏng theo NOOP). Skip ngẫu nhiên 4–5 khung thì không làm được mà không sửa `FrameSkip` | Không chắc; có thể làm hại cú nhảy chính xác (Salimans và Chen; xem `hard_obstacles.md` §5) | 1 lượt một màn (5-2) khoảng 2–3M bước × 2 seed, 2–3 giờ | Được phép (wrapper trong `if not eval_mode:`) | Giữ mọi thứ khác; so Y và kết quả `noop_sweep` (số giá trị NOOP hỏng hẳn). Chủ đề này giao với phần hành động và khám phá, nên phối hợp với agent phụ trách phần đó | Thấp |
| 5 | RGB hoặc `size` 96 | Có thể học nhanh hơn ở màn ngày; khó vượt qua nhiễu | Sửa `GrayResize` hoặc mạng; 2 seed × khoảng 2M bước trên 5-1, khoảng 3 giờ | RGB: không được khi chưa xin phép; `size`: mơ hồ | Chỉ làm khi đề xuất 2 cho thấy chết vì không thấy, và giảng viên đồng ý | Thấp |
| 6 | Frame skip 3 hoặc 2 | Không kỳ vọng lợi; phải chỉnh lại γ, λ, cắt lượt | Như đề xuất 5, cộng công chỉnh siêu tham số | Mơ hồ | Không đề xuất | Cao (rằng không đáng) |
| 7 | Cắt HUD | Khoảng 0 (phép thử HUD: chênh 1–2/100) | – | Ở môi trường: không nên; trong mạng: được nhưng vô ích | Không đề xuất | Cao |

**Đoạn có thể đưa thẳng vào báo cáo (Mục 2 hoặc Mục 1 của báo cáo):**

> Nhóm giữ tiền xử lý chuẩn của DQN (Mnih và cộng sự 2015): mỗi hành động lặp 4 khung, lấy max của 2 khung cuối, đổi sang độ sáng, co về 84×84 bằng `INTER_AREA`, xếp 4 khung. Lý do:
> - **Đủ thông tin.** Vật nhỏ nhất có ảnh hưởng tới lối chơi (cầu lửa, mắt xích thanh lửa, 8×8 px) thành 2,6×2,8 điểm ảnh và luôn giữ trọn độ tương phản ở ít nhất một điểm ảnh. Mario nhỏ và Goomba thành khoảng 5×6 điểm ảnh, ô gạch 16 px thành khoảng 5×6. Chỉ chi tiết dưới 4 px bị mờ, và với ROM pixel mà môi trường dùng thì địch và nền vốn không có chi tiết cỡ đó.
> - **Đủ lịch sử.** 4 khung cách nhau 4 khung phủ khoảng 0,23 s, đủ để thấy vận tốc và pha nhảy.
> - **Đủ chính xác.** Skip 4 cho 15 quyết định mỗi giây; khi chạy hết tốc, hai điểm cất nhảy liền nhau cách 12 px, chưa tới một ô.
> - **Giới hạn đã biết.** Ảnh xám làm màu nâu (đất, Goomba) chỉ cách màu trời ban ngày 16 mức xám. Nhưng phân tích chỗ chết cho thấy các lần chết còn lại chủ yếu do lấy mẫu, không do không nhìn thấy (ở 5-1, luôn chọn hành động mạnh nhất thì 31/31 lượt chạm cờ). Thử xóa hố khỏi ảnh cho thấy mạng vẫn thấy hố ở màn ngày, gần ngang màn đêm.
> - Giữ nguyên tiền xử lý cũng làm kết quả so sánh được với các công trình Mario và Atari, và khớp mô tả quan sát trong đề bài.

## Điều chưa biết

- Không có nghiên cứu có kiểm soát nào về độ phân giải đầu vào cho RL từ điểm ảnh, kể cả trên Atari. Bảng của BTR không phải nghiên cứu như vậy.
- Không có nghiên cứu frame skip hay xếp khung nào riêng cho Mario. Bằng chứng Mario duy nhất (yumouwei) dùng quan sát lưới từ RAM.
- Tần suất nhấp nháy chưa đo. Tôi xác nhận một cảnh nhấp nháy (3-2, khung 248–256) nhưng chưa xem hết khoảng 330 ứng viên, và chưa xem các lượt chết hay cảnh đông sprite (Búa Bro ở 5-2).
- Ảnh xám có làm học chậm lúc đầu ở màn ngày hay không: chưa đo. Muốn đo phải chạy thí nghiệm (đề xuất 5).
- Mọi số đo ảnh đi qua nén h264 4:2:0, tức màu ở mép vật bị nhòe. Bảng mức xám ở Mục 3 tính thẳng từ bảng màu nên không bị ảnh hưởng. Các số ở Mục 2 lấy từ phép quét tổng hợp.
- ROM của gym-super-mario-bros mang hằng số kiểu PAL. Tôi suy ra điều này từ các bảng hằng và từ video, chưa xác định đó là bản PAL chính thức hay bản sửa. Các hằng khác của bản rã (`JumpspringTimer`, đồng hồ ẩn của cây ăn thịt và Búa Bro) chưa đối chiếu với ROM.
- Tỉ lệ giữa chi phí trình giả lập và chi phí cố định mỗi bước: chưa đo, vì cần chạy trình giả lập.

## Nguồn

**Bài báo và tài liệu ngoài** (đã mở và đọc phần ghi trong ngoặc):
- Mnih, V. và cộng sự (2013). Playing Atari with Deep Reinforcement Learning. arXiv 1312.5602. https://arxiv.org/abs/1312.5602 (đọc bản ar5iv, §4.1 và Mục 5)
- Mnih, V. và cộng sự (2015). Human-level control through deep reinforcement learning. Nature 518. https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf (Methods: "Preprocessing", "Training details")
- Machado, M. C. và cộng sự (2018). Revisiting the Arcade Learning Environment. JAIR 61. https://arxiv.org/abs/1709.06009 (§2.1, §3.1, §5.2, Phụ lục B)
- Espeholt, L. và cộng sự (2018). IMPALA. ICML. https://arxiv.org/abs/1802.01561 (Phụ lục D.1 Bảng D.3, Phụ lục G Bảng G.1)
- Cobbe, K. và cộng sự (2020). Procgen Benchmark. README: https://github.com/openai/procgen (không gian quan sát)
- Hafner, D. và cộng sự (2021). Mastering Atari with Discrete World Models (DreamerV2). ICLR. https://arxiv.org/abs/2010.02193 (§2.1, §3)
- Ye, W. và cộng sự (2021). Mastering Atari Games with Limited Data (EfficientZero). NeurIPS. https://arxiv.org/abs/2111.00210 (Bảng 6, Phụ lục A.1)
- Badia, A. P. và cộng sự (2020). Agent57. ICML. https://arxiv.org/abs/2003.13350 (Phụ lục G.2, Bảng 2)
- Hessel, M., van Hasselt, H., Modayil, J., Silver, D. (2019). On Inductive Biases in Deep Reinforcement Learning. https://arxiv.org/abs/1907.02908 (§2.2, §3.2, Phụ lục B)
- Kalyanakrishnan, S. và cộng sự (2021). An Analysis of Frame-skipping in Reinforcement Learning. https://arxiv.org/abs/2102.03718 (§5.2, §5.3, §6.1; nơi đăng không rõ từ trang đã đọc)
- Braylan, A., Hollenbeck, M., Meyerson, E., Miikkulainen, R. (2015). Frame Skip Is a Powerful Parameter for Learning to Play Atari. AAAI Workshop. https://cdn.aaai.org/ocs/ws/ws0098/10156-45978-1-PB.pdf (**chỉ đọc tóm tắt qua kết quả tìm kiếm, chưa mở toàn văn**)
- Querido, G., Sardinha, A., Melo, F. S. (2023). Learning to Perceive in Deep Model-Free Reinforcement Learning. https://arxiv.org/abs/2301.03730 (§4, Bảng 1)
- Clark, T., Towers, M., Evers, C., Hare, J. (2024). Beyond The Rainbow. https://arxiv.org/abs/2411.03820 (Bảng 3, Bảng D4; dẫn ra chỉ để cảnh báo rằng đây không phải phép thử độ phân giải)
- NESdev wiki, "PPU OAM". https://www.nesdev.org/wiki/PPU_OAM (phần mở đầu và Details)
- doppelganger, SMBDIS.ASM: A Comprehensive Super Mario Bros. Disassembly. Bản trên gist: https://gist.github.com/1wErt3r/4048722 (`SpriteShuffler`, `EnemyGraphicsTable`, `PlayerGraphicsTable`, `BoundBoxCtrlData`, `FirebarCollision`, `DrawFirebar`, bảng màu, `CheckForJumping`, `JumpMForceData`, `FallMForceData`, `MaxRightXSpdData`, `JumpspringHandler`, `DecTimers`, `GameTimerCtrlTimer`, `MovePiranhaPlant`)
- Kauten, C., nes-py 8.2.1: `nes_py/nes/include/palette.hpp`, `nes_py/nes/src/ppu.cpp`. https://github.com/Kautenja/nes-py/tree/8.2.1
- Pathak và cộng sự 2017 (arXiv 1705.05363), Burda và cộng sự 2019 (arXiv 1808.04355), repo GitHub yumouwei: **lấy từ** `research_notes/Mario PPO paper review/mario_prior_work.md`, không đọc lại.

**Trong kho:**
- `de-bai.md` (§2, §3.1, §3.4, §3.5, §4, §6); `mario_ppo/env.py`, `wrappers.py`, `model.py`, `evaluate.py`; `configs/default.yaml`, `configs/group-1-1-fast.yaml`, `configs/group-8-levels-impala-opt.yaml`
- `tests/test_wrappers.py`, `tests/test_model.py`, `tests/test_pipeline.py`, `tests_group/test_model_arch.py`
- `docs/8-levels/*.mp4` (8 video 60 khung/giây, 240×256, h264 yuv420p) và `docs/8-levels/ket-qua-*.json`
- `docs/inside-the-network.md` §2; `runs/1-1+4-1/from-scratch/eval/hud-edit-002904064/summary.txt`; `experiments/hud_mask_eval.py`
- `docs/more-levels.md` §9.2–9.3; `docs/optimize-1-1.md` (dòng 32, Mục 18, Mục 20, dòng 1024); `docs/guideline-nhom.md` §2.2; `docs/config-review.md` §5; `docs/nhat-ky-trong-tu.md` (dòng 128–129)
- `research_notes/Mario PPO paper review/architecture_and_eval.md`, `mario_prior_work.md`, `hard_obstacles.md` §5
- Môi trường cài trong `.venv`: `mo_gymnasium/envs/mario/mario.py` (dòng 43, `rom_mode="pixel"`), `gym_super_mario_bros/_roms/super-mario-bros.nes` và `super-mario-bros-pixel.nes` (chỉ đọc byte), `gym_super_mario_bros-7.4.0.dist-info/METADATA` (bảng các bản ROM)

**Script và hình tạm** (thư mục nháp, **sẽ mất khi dọn máy**, không thuộc kho): `C:\Users\dungbt06\AppData\Local\Temp\claude\s\975750620292\scratchpad\agent-B\`
- Script: `palette_lum.py`, `video_obs.py`, `maxpool_flicker.py`, `size_sweep.py`, `blobstats.py`, `hue_only.py`, `macs.py`, `compare.py`, `fullframe.py`, `strip.py`, `pit_paint3.py` (bản đúng; `pit_paint.py` và `pit_paint2.py` là bản đầu, xóa thiếu)
- Hình: `out/strip_3-2_flicker.png` (nhấp nháy ở 3-2), `out/sprite_zoom.png` (đồ họa ROM pixel)
- Hình:
  - `out\full_5-1_3-1_1-4.png`: khung gốc cạnh quan sát 84×84 ở 5-1, 3-1, 1-4.
  - `out\cmp1.png`: cắt cận bọ đen, thanh lửa, Goomba, Lakitu.
  - `out\sheet_*.png`: lưới khung của từng màn.
