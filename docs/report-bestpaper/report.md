# Ghi chú cho tác giả: bài báo viết theo skill bestpaper-writing (phong cách công trình nghiên cứu)

Bài báo: `report-bestpaper.tex` → `report-bestpaper.pdf` (8 trang, hai cột, XeLaTeX). Hình vẽ lại bằng
`python docs/report-bestpaper/make_figures.py`; mọi số trong hình đọc thẳng từ `runs/`.

Skill dùng: `bestpaper-writing` v1.2, cài ở `C:\Users\dungbui\.claude\skills\bestpaper-writing`. Skill viết cho bài báo
tiếng Anh; ở đây dùng quy trình và quy tắc cấu trúc của nó cho văn bản tiếng Việt (xem mục 4).

## 0. Khác bản trước

Bản trước vẫn mang giọng báo cáo môn học. Bản này viết như một công trình nghiên cứu:

- bỏ "đề bài", "học phần", "nhóm", "mạng nộp", "lệnh chấm của đề", mục phân công; tác giả và đơn vị để `[...]`;
- câu hỏi nghiên cứu: PPO cần gì để vượt màn dưới ngân sách mẫu cố định, và một mạng vượt được bao nhiêu màn;
- thêm mục Công trình liên quan, mục Bài toán và chẩn đoán (đặt trước phương pháp), danh sách đóng góp;
- so sánh với cơ sở ở **cùng số bước** (Bảng 2), phân tích thành phần (Bảng 3), mục Thảo luận và giới hạn;
- giao thức 20 lượt seed 2026 được gọi là "giao thức đánh giá cố định"; ba cấu hình được đặt tên B0, O, N.

Bảng đối chiếu tên trong bài với thư mục trong `runs/`:

| Tên trong bài | Thư mục |
|---|---|
| B0 (cấu hình khởi đầu) | các lượt Nature CNN trên nhánh `LTD` (chỉ có JSON chấm, `docs/results/` của nhánh) |
| PPO cơ sở O | `runs/1-1/run-1`, `runs/4-1/from-scratch`, `runs/2-3/from-scratch*`, các lượt đối chứng `tuning/a0-b0-c0-d0`, `tuning-2/control` |
| Của chúng tôi (N) | `runs/1-1/confirm/*`, `runs/4-1/tuning/*`, `runs/2-3/tuning/*` |
| Lượt A | `runs/8-levels/from-scratch-10m` |
| Lượt B | `runs/more-levels/eight-from-scratch` |
| Nhánh từ A ở 4M | `runs/more-levels/eight-from-old-4m` |

Lượt chín màn và phép thử 14 màn chỉ còn được nhắc gián tiếp (1-4 là "màn rẻ nhất trong một phép thử 14 màn"); chi tiết ở
`docs/report-rl/report-rl-full.pdf`.

## 1. Luận điểm (bước 1)

| Mục | Nội dung |
|---|---|
| Luận điểm | Dưới ngân sách mẫu cố định, PPO vượt 1-1, 4-1, 2-3 với 6–25% ngân sách và một mạng vượt tám màn, vì ở các đoạn khó thứ quyết định là dữ liệu có rơi đúng chỗ (và có mẫu thành công) hay không, chứ không phải tổng số bước. |
| Kiểu căng thẳng | `obvious-fix-too-costly`: thêm bước, dồn bước cho màn trượt. |
| Quan sát | Gradient chính sách chỉ đẩy lên hành động đã được lấy mẫu và đã thành công. |
| Tên ngắn | "đúng chỗ hơn nhiều bước" (trong tiêu đề). |
| Công trình gần nhất | Go-Explore (khác: không kho lưu trữ, chỉ trạng thái trước các lần chết gần nhất, trộn đều với trạng thái đầu thật); Prioritized Level Replay (khác: lần gặp đầu bằng 0 thì không trọng số nào giúp, nên phải chọn điểm xuất phát); các dự án mỗi màn một mạng (khác: một mạng, trần chung). |
| Lập trường | "Với PPO dưới một ngân sách cố định, dữ liệu rơi vào đâu quan trọng hơn có bao nhiêu dữ liệu." |
| Số đầu bảng | 6–25% ngân sách; khoảng một nửa số bước của cơ sở ở 1-1; 8 màn so với 6. |

Lộ trình: L1, động lực `failure` (phụ `cost`); Hình 1 kiểu `diagnosis`; thẻ mẫu `mip-splatting.md`.

## 2. Bản đồ luận điểm (bước 3)

| # | Luận điểm | Bằng chứng | Mức diễn đạt |
|---|---|---|---|
| 1 | Cùng số bước, hơn cơ sở 0,23–0,37 | 1-1 @0,61M: 0,941 (4 seed) so với 0,575 (2 seed); 4-1 @0,61M: 0,830 so với 0,53 (chỉ seed 7); 2-3 @1,23M: 0,780 so với 0,55 (chỉ seed 7) | "hơn", có ghi chú số lượt chấm khác nhau |
| 2 | Vượt ba màn với 6–25% ngân sách | 20/20, 19/20, 18/20; 10 seed 198/197/183 | khẳng định |
| 3 | Luật KL +0,140; entropy +0,119 | giai thừa, SE 0,035 và 0,016 | có đối chứng |
| 4 | Bắt đầu lại 0,705 → 0,780 | 1 seed, z ≈ 1,7 | kèm z |
| 5 | γ 0,95 so với 0,9 | 0,875/0,845, z ≈ 0,9; lỗi lấy mẫu 11/16 → 6/12; 10 seed 179 so với 170 | "chưa đủ ý nghĩa thống kê, nhưng hai số đo cùng chiều" |
| 5b | Giữ entropy −0,004 suốt chặng γ 0,95 (mạng 2-3 cuối) | Y 0,915 [86,8; 94,6]; 10 seed 183; gộp 400 lượt 366 so với 354, z ≈ 1,4; giao thức cố định 18/20 so với 19/20 | "chọn dù 18/20, chênh một lượt nằm trong nhiễu" |
| 6 | Lần gặp đầu quyết định | lượt B 0/104; phát lại 1/972 | "chúng tôi thấy" |
| 7 | Giả thuyết ngưỡng cắt sai | nhánh có đối chứng, 2 seed | "bác bỏ" |
| 8 | Một mạng 8/8 | Bảng 4, ba cách chấm | khẳng định |
| 9 | Không tổng quát | lượt A 0/480 trên 24 màn chưa học | câu phạm vi duy nhất trong Giới thiệu |

## 3. Việc còn phải điền

- Tên tác giả và đơn vị (`[Tác giả 1]` ... `[Đơn vị]`).
- Nếu nộp làm báo cáo môn học, đề yêu cầu thêm mục Phân công; bản này đã bỏ mục đó vì là phong cách nghiên cứu.

## 4. Kết quả kiểm tra (bước 7)

`check_draft.py` (Tóm tắt + Giới thiệu): **0 ERROR**, 4 WARN, 7 NOTE. Giải trình:

- "Tóm tắt nhiều số" (6, p90 5,6) và "Giới thiệu nhiều số": bộ đếm tính tên màn (1-1, 2-3, 5-2, 2-1) và 84×84 là số;
  số định lượng thật trong Tóm tắt chỉ có 6–25%.
- "Câu dài 99 từ": là danh sách ba đóng góp (`itemize`), bộ đếm gộp thành một câu.
- "Tỉ lệ câu ngắn 0,22" (p90 0,222): sát ngưỡng; các câu ngắn là các câu xoay ("Thêm bước không sửa được đoạn khó.",
  "Nguyên nhân nằm ở chính gradient chính sách.", "Bài này có ba đóng góp."), giữ theo quy tắc của skill.
- NOTE về độ dài câu, số từ, từ nối, từ đánh giá: bộ đếm tính âm tiết tiếng Việt và danh sách từ tiếng Anh.
  Câu so sánh có bằng chứng vẫn có ("cần khoảng một nửa số bước của PPO cơ sở", "hơn PPO cơ sở 0,23–0,37").
- Không có gạch ngang dài trong tiêu đề, Tóm tắt, Giới thiệu.

`check_figures.py`: **0 ERROR, 0 WARN.**

## 5. Kế hoạch hình (bước 5c)

| Hình | Luận điểm | Kiểu | Trạng thái |
|---|---|---|---|
| 1 | Thêm bước không sửa đoạn khó; đưa dữ liệu đúng chỗ thì sửa | diagnosis, 3 ô | dữ liệu thật |
| 2 | Bốn chỗ thay đổi trong vòng học | sơ đồ TikZ | theo cơ chế trong mã |
| 3 | approxKL đứng ở 0,02 khi entropy giảm | 6 đồ thị | dữ liệu thật |
| 4 (2-3), 6 (1-1), 7 (4-1) | Hình dạng đường học do chỗ chết quyết định | điểm theo checkpoint + bản đồ chỗ chết | dữ liệu thật |
| 5 | Trộn nhiều màn được, nhưng đoạn khó phải được qua từ sớm | 3 đồ thị | dữ liệu thật |

Không có ô giữ chỗ.

## 6. Ghi chú cho phần Giới hạn

- Một seed huấn luyện cho 4-1, 2-3 và mọi lượt nhiều màn; ở 1-1 độ lệch giữa seed 0,053.
- Mạng 1-1 cuối là seed tốt nhất trong 4 seed.
- Trong Bảng 2, cơ sở ở 4-1 và 2-3 chỉ có 100 lượt seed 7 (không có seed 11).
- γ 0,95 so với 0,9 chưa có ý nghĩa thống kê; bắt đầu lại ở 2-3 z ≈ 1,7.
- Mạng 2-3 cuối (γ 0,95 + entropy −0,004, `runs/2-3/tuning/cont-gamma95sharp-2.46m-seed1`) hơn mạng γ 0,95 với z ≈ 1,4
  (gộp 400 lượt), nhưng giao thức cố định cho 18/20 so với 19/20.
- Nhánh tám màn: 3-1 tụt 0,985 → 0,87 chưa giải thích; 3-1 và 5-2 sát ngưỡng.
- Không tổng quát (lượt A 0/480); 2-1 bị bỏ thay vì giải.
