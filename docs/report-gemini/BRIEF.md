# Brief: viết lại báo cáo đồ án Mario PPO (tiếng Việt, LaTeX 2 cột)

## Nhiệm vụ

Viết lại phần lời văn của `report.tex` trong thư mục này để báo cáo đọc tự nhiên, rõ, gọn, đúng văn phong báo cáo khoa học tiếng Việt. Giữ nguyên mọi số liệu, mọi bảng, mọi hình và cấu trúc mục.

Bản hiện tại đúng về nội dung nhưng còn bị chê ở ba điểm:
1. Câu chữ: nhiều câu dịch sát tiếng Anh, ghép nhiều ý, đọc cứng.
2. Diễn đạt dài dòng.
3. Bảng và hình phải nằm gần phần lời nhắc tới chúng (bản hiện tại đã sắp xếp lại; đừng làm hỏng).

## Bối cảnh

- Đồ án học phần Học tăng cường: nhóm 4 sinh viên tự cài đặt PPO actor–critic và huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh.
- Đề bài đầy đủ: `context/de-bai.md`. Mục 6 của đề liệt kê 6 phần báo cáo bắt buộc (cài đặt + bảng pytest; thiết lập; đường cong học; thí nghiệm so sánh; phân tích thất bại + biểu đồ x cuối lượt; phân công). Báo cáo tối đa 8 trang PDF.
- Thông tin nền thêm (chỉ để hiểu, không lấy số mới từ đây): `context/README.md`, `context/report-outline.md`.
- Người đọc: giảng viên chấm điểm. Họ đọc theo 6 phần của đề và cần tìm nhanh mỗi phần.

## Ràng buộc cứng (vi phạm là hỏng việc)

1. **Không đổi, thêm hay bớt bất kỳ con số nào.** Mọi số trong `report.tex` đã được đối chiếu với dữ liệu gốc. Không thêm số mới từ `context/`. Nếu thấy hai số mâu thuẫn, giữ nguyên và ghi vào `NOTES.md`.
2. **Không đổi ý nghĩa khoa học**: không biến một quan sát thành kết luận, không bỏ các nhãn thận trọng như "chưa có ý nghĩa thống kê", "đánh giá của nhóm", "ngoại suy", "chỉ là dấu hiệu", "ở các mạng đã đo".
3. **Giữ nguyên phần mở đầu LaTeX** (từ đầu tệp tới `\begin{document}`), mọi `\label`, `\ref`, `\cite`, mọi môi trường bảng/hình và nội dung ô bảng. Được sửa chú thích (`\caption`) nhưng chỉ về câu chữ.
4. **Giữ nguyên thứ tự mục, tên mục chính và vị trí trong mã nguồn của mọi bảng/hình** (vị trí này đã được chỉnh để bảng/hình nằm cạnh lời văn).
5. **Giữ nguyên hai chỗ để trống**: mục "Phân công" và đoạn "Sử dụng công cụ AI" (nhóm tự điền).
6. Độ dài: lời văn không dài hơn bản hiện tại; mục tiêu ngắn hơn 5–15%. Báo cáo phải còn ≤ 6 trang (hiện 5 trang).
7. Chỉ sửa tệp trong thư mục này. Không chạy huấn luyện, không chạy mạng.

## Văn phong

- Tiếng Việt học thuật, tự nhiên; câu chủ động, nêu rõ chủ thể ("nhóm", "mạng", "Mario").
- Mỗi câu một ý; câu dài nhất khoảng 35 âm tiết.
- Mỗi đoạn mở bằng ý chính, sau đó mới tới bằng chứng.
- Không dùng khẩu ngữ (ví dụ: "may", "kẹt", "tụt", "đòn bẩy", "học thuộc", "giết").
- Giữ thuật ngữ kỹ thuật tiếng Anh khi đề bài dùng: PPO, GAE, actor–critic, checkpoint, wrapper, seed, minibatch, epoch, entropy, approxKL, NOOP, sprite.
- Hạn chế in đậm trong lời văn.

## Bảng thuật ngữ (dùng thống nhất)

| Khái niệm | Thuật ngữ |
|---|---|
| episode | lượt |
| training run | lần chạy |
| giao thức 20 lượt, seed 2026 của đề | giao thức đánh giá của đề |
| giao thức 200 lượt của nhóm | giao thức đánh giá của nhóm; chỉ số \Y{} |
| evaluate (động từ) | đánh giá |
| checkpoint đã nộp | checkpoint nộp |
| failed episode | lượt thất bại |
| sampling / skill failure | lỗi do lấy mẫu / lỗi do kỹ năng |
| greedy action | hành động tham lam |
| truncation | cắt ngắn lượt |
| clipping (PPO) | cắt (mất mát cắt, tỉ lệ cắt) |
| learning-curve jump | bước tăng vọt |
| death zone | vùng gây chết |
| fractional factorial | thiết kế giai thừa từng phần |

## Cách làm

1. Đọc `context/de-bai.md` (Mục 6), rồi đọc toàn bộ `report.tex`.
2. Sửa trực tiếp `report.tex`.
3. Biên dịch: `bash build.sh` (in ra số trang). Sửa mọi lỗi biên dịch. Nếu không chạy được lệnh, ghi vào `NOTES.md`.
4. Ghi `NOTES.md` (tiếng Việt, ngắn):
   - 5–10 thay đổi chính và lý do;
   - mọi chỗ bạn thấy số mâu thuẫn hoặc câu có thể sai về nội dung (không tự sửa số);
   - số trang sau khi biên dịch.

Xong khi: `report.tex` đã sửa, biên dịch không lỗi, và `NOTES.md` có đủ ba phần trên.
