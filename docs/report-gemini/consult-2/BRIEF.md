# Tham vấn: làm bảng, biểu đồ dễ đọc hơn và lời văn giải thích insight

Bạn là người góp ý (reviewer) cho một báo cáo đồ án tiếng Việt, 2 cột, 5 trang: PPO học chơi Super Mario Bros. **Chỉ đề xuất, không sửa tệp nào ngoài `CONSULT.md`.**

## Tệp

- `pages/p-1.png` … `p-5.png`: ảnh 5 trang PDF hiện tại. Xem kỹ từng trang.
- `figures/*.png`: 4 hình (`frames`, `curves`, `gamma`, `xhist`) ở độ phân giải cao.
- `report.tex`: mã nguồn (bảng nằm trong đó).
- `make_figures.py`: script vẽ `curves`, `gamma`, `xhist` (matplotlib). `capture_frames.py` vẽ `frames`.
- `de-bai.md`: đề bài; Mục 6 liệt kê 6 phần báo cáo bắt buộc.

## Chủ nhóm muốn gì

1. Bảng và biểu đồ **dễ đọc, dễ hiểu, dễ nhìn** hơn.
2. Lời văn đi kèm **giải thích insight khó thấy từ bảng/hình** (bổ sung thông tin cho bảng), **ít liệt kê lại** các số đã có trong bảng.

## Ràng buộc

- Không đề xuất số liệu mới. Mọi số phải đã có trong `report.tex`, hoặc tính trực tiếp từ các số đó (hiệu, tỉ số), hoặc vẽ lại từ cùng dữ liệu mà script đã đọc.
- Giữ 6 phần bắt buộc của đề; giữ các nhãn thận trọng ("chưa có ý nghĩa thống kê", "đánh giá của nhóm", "ngoại suy").
- Giới hạn 8 trang; bản hiện tại 5 trang, nên có chỗ cho 1–2 hình hoặc bảng nếu thật sự đáng.
- Người đọc là giảng viên chấm điểm.

## Việc cần làm

Viết `CONSULT.md` (tiếng Việt), gồm:

### A. Từng hình (Hình 1–4)
Với mỗi hình: (1) người đọc nhìn vào có hiểu ngay thông điệp không, thông điệp đó là gì; (2) vấn đề cụ thể về khả năng đọc (cỡ chữ, màu, chú giải, trục, mật độ, thứ tự ô, nhãn); (3) đề xuất sửa cụ thể, đủ để lập trình viên sửa `make_figures.py` (ví dụ: "panel (c): thêm chú thích trực tiếp cuối đường thay cho legend", "đổi trục y về /100", "đánh dấu vùng ống cây ăn thịt bằng dải nền"). Nếu một hình nên thay bằng hình khác hoặc gộp/tách, nói rõ.

### B. Từng bảng (Bảng 1–6)
Với mỗi bảng: vấn đề về khả năng đọc (thứ tự cột/dòng, đơn vị, căn lề, số chữ số, nhóm dòng, tô màu, tiêu đề cột), và đề xuất cụ thể (có thể kèm mã LaTeX ngắn). Nói rõ bảng nào nên chuyển thành hình (ví dụ Bảng 5 "đường tới checkpoint 2-3" có nên thành biểu đồ bậc thang/waterfall không).

### C. Lời văn: insight thay cho liệt kê
Liệt kê các đoạn đang **nhắc lại số đã có trong bảng/hình** (trích câu, ghi mục). Với mỗi đoạn, đề xuất **insight** nên viết thay vào: điều người đọc không tự thấy được từ bảng, ví dụ so sánh chéo giữa hai bảng, tỉ lệ, cơ chế, hệ quả cho việc chọn cấu hình. Chỉ dùng số có sẵn hoặc tính được từ số có sẵn; ghi phép tính.

### D. Ưu tiên
Cuối tệp: danh sách 10 thay đổi đáng làm nhất, xếp theo lợi ích cho người chấm / công sức.

Xong khi `CONSULT.md` có đủ A, B, C, D.
