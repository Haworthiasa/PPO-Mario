# Ghi chú chỉnh sửa `report.tex`

## 1. Các thay đổi chính và lý do

1. **Rút gọn lời văn 8,6% (từ 3.822 xuống 3.492 từ/token lời văn; ký tự giảm 8,1%)** để đạt mục tiêu ngắn hơn 5--15% mà vẫn giữ nguyên mọi số liệu, nhãn thận trọng, công thức, bảng, hình và cấu trúc mục.
2. **Tách câu dài và lược cách ghép nhiều ý bằng dấu chấm phẩy/hai chấm** (như ở Tóm tắt, Mục 2 `PPO và GAE`, Mục 4 `Bước tăng vọt`, Mục 5.1 `Kết quả`, Mục 6.2 `1-1`, Mục 6.4 `Màn 1-3` và Mục 8 `Kết luận`), giúp mỗi câu tập trung một ý và ngắn gọn hơn (~dưới 35 âm tiết).
3. **Đưa ý chính lên đầu đoạn** ở các đoạn quan trọng (`Tốc độ học theo approxKL`, `Phần cứng và tốc độ`, `Bước tăng vọt`, `Kết quả` Mục 5.1, `Quan sát` Mục 6.1, `Vì sao khó` và `Tập hành động` Mục 6.3) để giảng viên nắm nhanh luận điểm trước khi đọc bằng chứng.
4. **Chuyển sang câu chủ động, rõ chủ thể và tiếng Việt học thuật tự nhiên**: sửa các chỗ dịch sát tiếng Anh (ví dụ *"thiết kế này gộp yếu tố với một tương tác"* $\to$ *"hiệu ứng chính bị lẫn với tương tác"*; *"lần chạy trần 4e-4 chết..."* $\to$ *"vùng này gây chết..."*; câu cụt *"Ba phát hiện chính."* $\to$ *"Nhóm rút ra ba phát hiện chính."*).
5. **Loại bỏ khẩu ngữ và từ thiếu học thuật**: thay *"giết"* (Mục 6.2) bằng *"làm thất bại"*, thay *"làm phanh"* (Mục 3) bằng *"có giới hạn \code{target\_kl}"*, thay *"hỏng"* (Mục 4) bằng *"lỗi"*, thay *"mẹo"* (Mục 2, 5.1) bằng cách diễn đạt trung tính (*"mở rộng môi trường"*, *"cắt ngắn lượt"*).
6. **Chuẩn hóa thuật ngữ theo bảng quy ước**: thống nhất dùng *"giao thức đánh giá của đề"* (thay cho *"giao thức của đề"* ở Mục 1, Bảng 1, Mục 6), *"chỉ số \Y{}"*, *"cắt ngắn lượt"*, *"thiết kế giai thừa từng phần"* (Bảng 4), *"bước tăng vọt"* (Mục 8) và *"lỗi do kỹ năng"* (Mục 6.3).
7. **Bỏ in đậm không cần thiết trong lời văn**: gỡ `\textbf{4-1}` và `\textbf{2-3}` ở đoạn `Chọn màn` (Mục 1), đồng thời trau chuốt câu chữ một số chú thích bảng/hình (`tab:main`, `fig:frames`, `tab:config`, `fig:curves`, `fig:gamma`, `fig:xhist`, `tab:factorial`, `tab:try23`) mà không đổi bất kỳ con số hay nhãn nào.

## 2. Số liệu hoặc nội dung cần nhóm lưu ý (không tự sửa số)

- **Mâu thuẫn nhẹ giữa hai đoạn ở Mục 4 (`Lợi tức, x và tỉ lệ chạm cờ` vs `approxKL và tỉ lệ cắt`):** Đoạn trước nêu rõ cả ba đường của 2-3 (gồm lợi tức) giảm mạnh khi sang chặng 2, trong khi bản gốc đoạn sau viết *"Không lần chạy nào có đỉnh KL hay lợi tức sụt mạnh, nên nhóm không cần giảm $\epsilon$"* (và Bảng 2 thực tế cũng đã giảm $\epsilon$ từ 0,2 xuống 0,15). Bản sửa tạm diễn đạt thành *"không có đỉnh KL hay sụt lợi tức vì cập nhật mất ổn định, nhóm không cần giảm thêm $\epsilon$"*; nhóm nên kiểm tra lại ý gốc.
- **Câu mơ hồ về lượt thất bại trước tường ở Mục 5.1 (`Kết quả`):** Ở nhánh $\gamma=0{,}97$, toàn bộ lượt tới tường đều chạm cờ (149/149 và 147/147), nên mọi lượt thất bại đúng là kết thúc trước tường. Ngược lại, ở nhánh $\gamma=0{,}9$, có 120 và 136 lượt tới tường nhưng chỉ 83 lượt chạm cờ (tức 37 và 53 lượt thất bại xảy ra tại/sau tường). Bản sửa đã khu trú câu này vào *"nhánh $\gamma$ lớn hơn"*.
- **Số tham số ở Mục 2 (`Mạng`):** Con số `1.688.232 tham số` ứng với tập `simple` (7 hành động, màn 1-1 và 4-1); màn 2-3 dùng `right_only` (5 hành động) sẽ ít tham số hơn ở đầu chính sách. Nhóm có thể cân nhắc bổ sung ghi chú ngắn nếu cần độ chính xác tuyệt đối.
- **Giả định độc lập của phép so sánh `Tập hành động` (Mục 6.3):** Trong ba lần chạy `simple` (`0,915` máy A; `0,95` và `0,81` máy B), theo tài liệu nền trong `context/`, lần chạy `0,81` là chạy lại cùng seed 1 trên GPU khác chứ không phải seed độc lập thứ ba. Điều này càng củng cố kết luận *"chưa có ý nghĩa thống kê"*, nhưng nhóm nên lưu ý khi diễn giải giá trị $t\approx0{,}9$.
- **Cách cộng 380 lượt ở Hình 4 (`fig:xhist`):** 380 lượt = 200 lượt (seed 7 và 11) + 9 seed $\times$ 20 lượt (bỏ trùng 20 lượt đầu của seed 7 trong bộ 10 seed). Số liệu khớp hoàn toàn, nhưng có thể giải thích ngắn nếu giảng viên hỏi vì sao không phải 400.

## 3. Kết quả biên dịch

- Lệnh: `bash build.sh` (biên dịch thành công, không có lỗi LaTeX, không có cảnh báo `Overfull \hbox` hay tham chiếu lỗi).
- **Số trang sau khi biên dịch: 5 trang** (`report.pdf: 5 trang`, giữ nguyên vị trí bảng/hình gần phần lời tương ứng và nằm trong giới hạn $\le 6$ trang).
