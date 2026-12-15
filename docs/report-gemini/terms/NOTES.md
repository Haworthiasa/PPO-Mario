# Ghi chú chuẩn hóa thuật ngữ và câu chữ (`report.tex`)

## 1. Thuật ngữ đã đổi (cũ → mới, số chỗ)

- `lô` (đứng riêng) → `lô dữ liệu`: **8 chỗ** (gồm 1 nhãn ở Bảng 2 và 1 nhãn ở Bảng 4).
- `thưởng` / `định hình thưởng` (nghĩa reward) → `phần thưởng` / `định hình phần thưởng`: **7 chỗ** (gồm 1 nhãn ở Bảng 2, 1 nhãn ở Bảng 4; giữ nguyên `màn thưởng` / `danh sách màn thưởng`).
- `giảm entropy` / `lịch entropy` / `Entropy` (khi chỉ hệ số $c_e$) → `hệ số entropy`: **7 chỗ** (gồm 1 nhãn ở Bảng 4).
- `chuyển giao` → `học chuyển giao`: **3 chỗ**.
- `Mỗi cập nhật` / `bước cập nhật` / `vì cập nhật` → `Mỗi lần cập nhật` / `mức cập nhật` / `vì lần cập nhật`: **3 chỗ**.
- `tầm nhìn` → `chân trời` / `chân trời hiệu dụng`: **2 chỗ**.
- `phép cắt` → `biên cắt`: **2 chỗ**.
- `đầu giá trị` → `đầu hàm giá trị`: **1 chỗ**.
- `ngưỡng cắt ngắn` → `ngưỡng cắt ngắn lượt`: **1 chỗ**.
- `quên 1-1` → `quên khi học tuần tự (catastrophic forgetting) màn 1-1`: **1 chỗ**.
- `chưa học được kỹ năng chung` → `chưa tổng quát hóa (generalization) sang màn mới`: **1 chỗ**.
- Chú thích tiếng Anh trong ngoặc ở lần xuất hiện đầu tiên cho toàn bộ thuật ngữ RL dùng trong bài (35 thuật ngữ, như `tác tử (agent)`, `mục tiêu thay thế có cắt (clipped surrogate objective)`, `ước lượng tự tham chiếu (bootstrapping)`, `phân bổ tín dụng theo thời gian (temporal credit assignment)`, v.v.), đồng thời bổ sung thuật ngữ `on-policy` và giải thích ngắn các ký hiệu chưa được định nghĩa trước đó ($\gamma$, $V$, $\lambda$, $\rho_t$, $s_t$, $a_t$, $\hat A_t$, $\delta_t$, $\hat R_t$, $H(\pi)$, $u$, $V_z$, $\alpha_z$).
- Chuẩn hóa khẩu ngữ/từ chưa nhất quán: `chỗ` → `vùng` / `vị trí` / `điểm` (**10 chỗ**), `khóa` (ngoài tiêu đề/chú thích Bảng 2) → `tham số` / `tùy chọn` (**6 chỗ**), `hết gây chết` → `không còn gây chết` (**2 chỗ**), `bỏ khung` → `lặp hành động` (**1 chỗ**), `mẹo` → `kỹ thuật` (**1 chỗ**), `gom` → `tổng hợp` (**1 chỗ**), `thường hơn` → `thường xuyên hơn` (**1 chỗ**), `bớt` → `giảm` (**1 chỗ**), `làm kém đi` → `giảm hiệu năng` (**1 chỗ**).

## 2. Các điểm có thể mâu thuẫn hoặc dễ gây hiểu nhầm (giữ nguyên số liệu)

1. **Làm tròn $Y$ của màn 1-1 ở Bảng 5 so với lời văn (Mục 7):** Bảng 5 ghi $Y$ của 1-1 là `0,99` (2 chữ số thập phân), trong khi đoạn Kết quả Mục 7 viết `Y của 1-1 là 0,985` (3 chữ số thập phân). Nhiều khả năng `0,99` là làm tròn từ `0,985` (197/200), nhưng hai chỗ chưa khớp độ chính xác hiển thị.
2. **Tốc độ máy A ở Bảng 2 so với Mục 3:** Bảng 2 ghi tốc độ chạy 1-1 trên máy A là `246` bước/giây, còn Mục 3 (Phần cứng và tốc độ) ghi `245 so với 139 bước/giây` (chênh 1 bước/giây, có thể do đo ở bài benchmark riêng).
3. **Ký hiệu kỳ vọng ở mất mát critic (Mục 2):** Công thức $L^\pi$ và hạng tử entropy có $\mathbb E_t[\cdot]$ / $\mathbb E[\cdot]$, còn $L^V=(V(s_t)-\hat R_t)^2$ bỏ ký hiệu kỳ vọng (và hệ số $1/2$ nếu cài đặt theo chuẩn phổ biến). Nhóm nên xác nhận khớp với mã nguồn.
4. **Cách ghi kết quả hai seed của $\gamma=0{,}9$ (Mục 5.1):** Câu viết `83/200 so với 149 và 147/200` chỉ ghi một con số cho nhánh $\gamma=0{,}9$ trong khi ghi hai số cho $\gamma=0{,}97$; đối chiếu Hình 3a cho thấy cả hai seed của $\gamma=0{,}9$ đều đạt đúng `0,415` (`83/200`), dễ bị đọc nhầm là thiếu một seed nếu không nhìn hình.
5. **Đơn vị so sánh ở Mục 6.3 ("gấp 8 lần đối chứng"):** Câu trước báo tốc độ tăng theo triệu bước (`+0,090` so với `+0,016` mỗi triệu bước), câu sau báo tổng mức tăng trên `0,61M` bước chặng 2 (`+0,080`, gấp 8 lần đối chứng `+0,010` trên `0,61M` bước). Số liệu nhất quán với Hình 5 (`0,845 - 0,835 = 0,010` và `0,915 - 0,835 = 0,080`), nhưng nếu không nêu rõ `+0,010` thì người đọc dễ chia nhầm `0,080 / 0,016 = 5`.
6. **Con số `20 khung` ở Lần chạy thử đầu (Mục 2):** `chân trời hiệu dụng còn 20 khung` xuất phát từ $1/(1-\gamma)\times 2 = 10\times 2 = 20$ khung (với $\gamma=0{,}9$ và lặp 2 khung), không phải số khung xếp chồng ($4\times 2 = 8$); nên cân nhắc chú thích ngắn nếu muốn người đọc không nhầm.

## 3. Kiểm tra ràng buộc và biên dịch

- **Số trang sau khi biên dịch (`bash build.sh`):** **6 trang** (`report.pdf`, giữ nguyên so với bản gốc, không có lỗi biên dịch hay cảnh báo Overfull `\hbox`).
- **Độ dài lời văn:** phần thân tăng `+3,90%` số từ (`5.385 → 5.595`), `+4,37%` ký tự, phần lời văn thuần tăng `+4,34%` (đều dưới giới hạn `+5%`).
- **Ràng buộc cứng:** giữ nguyên phần mở đầu LaTeX, toàn bộ `1.032` giá trị số, toàn bộ `\label`/`\ref`/`\cite`/công thức/môi trường hình và bảng, toàn bộ nhãn thận trọng, và hai chỗ để trống (`Phân công`, `Sử dụng công cụ AI`).
