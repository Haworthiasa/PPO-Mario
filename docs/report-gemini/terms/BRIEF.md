# Brief: chuẩn hóa thuật ngữ học tăng cường và câu chữ cho báo cáo

## Nhiệm vụ

Sửa lời văn của `report.tex` trong thư mục này về hai mặt:
1. **Thuật ngữ học tăng cường (RL) chuẩn**, thống nhất trong cả bài. Lần đầu một thuật ngữ xuất hiện, ghi kèm tiếng Anh trong ngoặc, ví dụ "lợi thế (advantage)". Các lần sau chỉ dùng tiếng Việt, trừ tên riêng và ký hiệu.
2. **Câu chữ**: gọn nhưng đủ thông tin; dễ hiểu với sinh viên đã học môn RL. Khi giới thiệu một khái niệm hay kỹ thuật, câu đầu nói nó *là gì*, câu sau nói *vì sao dùng*.

Đây là lượt sửa câu chữ cuối cùng. Bản hiện tại đã đúng về số liệu, bố cục và nội dung.

## Ràng buộc cứng

1. Không đổi, thêm hay bớt bất kỳ con số nào; không thêm số mới.
2. Không đổi ý nghĩa khoa học. Giữ các nhãn thận trọng: "chưa có ý nghĩa thống kê", "đánh giá của nhóm", "ngoại suy", "chỉ là dấu hiệu", "khớp về hướng", "ở các mạng đã đo", "kết quả phụ".
3. Giữ nguyên phần mở đầu LaTeX (trước `\begin{document}`), mọi `\label`, `\ref`, `\cite`, công thức, môi trường bảng/hình và vị trí của chúng, nội dung ô bảng (chỉ được sửa chữ trong cột nhãn và tiêu đề cột nếu là thuật ngữ).
4. Giữ hai chỗ để trống: mục "Phân công" và đoạn "Sử dụng công cụ AI".
5. Độ dài lời văn không tăng quá 5%.
6. Chỉ sửa tệp trong thư mục này.

## Thuật ngữ chuẩn (dùng đúng các từ này)

| Tiếng Anh | Tiếng Việt dùng trong bài |
|---|---|
| agent | tác tử |
| environment | môi trường |
| policy | chính sách |
| value function | hàm giá trị |
| state / action / reward | trạng thái / hành động / phần thưởng |
| action space / action set | tập hành động |
| return | lợi tức |
| advantage | lợi thế |
| discount factor γ | hệ số chiết khấu $\gamma$ |
| horizon (effective) | chân trời (hiệu dụng) |
| episode | lượt |
| training run | lần chạy |
| rollout / batch of experience | lô dữ liệu |
| terminated / truncated | kết thúc / cắt ngắn (lượt) |
| bootstrapping | ước lượng tự tham chiếu (bootstrapping) |
| clipped surrogate objective | mục tiêu thay thế có cắt |
| clip range ε | biên cắt $\epsilon$ |
| clip fraction | tỉ lệ cắt |
| entropy regularization / entropy coefficient | điều chuẩn entropy / hệ số entropy |
| exploration / exploitation | khám phá / khai thác |
| greedy action | hành động tham lam |
| stochastic policy (sampling) | chính sách ngẫu nhiên (lấy mẫu hành động) |
| reward shaping | định hình phần thưởng |
| initial state distribution | phân phối trạng thái ban đầu |
| credit assignment (temporal) | phân bổ tín dụng theo thời gian |
| actor / critic | actor / critic (giữ nguyên) |
| on-policy | on-policy (giữ nguyên) |
| learning rate | tốc độ học |
| gradient step / update | bước gradient / lần cập nhật |
| explained variance | phương sai được giải thích |
| catastrophic forgetting | quên (khi học tuần tự) |
| transfer learning | học chuyển giao |
| generalization | tổng quát hóa |
| curriculum | học theo chương trình |
| checkpoint, seed, minibatch, epoch, wrapper, NOOP, approxKL, sprite | giữ nguyên |

Thuật ngữ riêng của báo cáo (giữ nguyên): \Y{}; "giao thức đánh giá của đề"; "checkpoint nộp"; "lượt thất bại"; "lỗi do lấy mẫu", "lỗi do kỹ năng"; "vùng gây chết"; "bước tăng vọt"; "chặng 1", "chặng 2"; "số hành động hiệu dụng".

## Văn phong

- Câu chủ động, có chủ ngữ rõ; mỗi câu một ý; câu dài nhất khoảng 35 âm tiết.
- Mỗi đoạn mở bằng ý chính.
- Không khẩu ngữ. Hạn chế in đậm.
- Giải thích ngắn gọn ký hiệu khi dùng lần đầu, nếu bản hiện tại chưa giải thích.

## Cách làm

1. Đọc toàn bộ `report.tex`.
2. Sửa trực tiếp `report.tex`.
3. Biên dịch: `bash build.sh`; sửa mọi lỗi biên dịch.
4. Ghi `NOTES.md` (tiếng Việt, ngắn): các thuật ngữ đã đổi (cũ → mới, số chỗ); các câu có thể sai về nội dung hoặc mâu thuẫn (không tự sửa số); số trang sau khi biên dịch.
