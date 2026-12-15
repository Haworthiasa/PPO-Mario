# Góp ý cải thiện bảng, biểu đồ và lời văn báo cáo (PPO học chơi Super Mario Bros)

Báo cáo hiện dài 5 trang (trần 8 trang), mạch rõ, số liệu trung thực và giữ tốt các nhãn thận trọng. Nhóm còn dư 3 trang nên không cần ép nén bảng/hình quá chật; ngược lại, mở rộng nhẹ các hình/bảng cốt lõi và thay các câu lặp số bằng *insight* sẽ giúp giảng viên chấm điểm nắm ngay chất lượng thực nghiệm chỉ sau một lượt lướt.

---

## A. Từng hình (Hình 1–4)

### Hình 1 (`figures/frames.png` — Trang 1, tạo bởi `capture_frames.py`)

1. **Khả năng truyền đạt thông điệp**
   - *Thông điệp dự định:* Minh họa trực quan chướng ngại vật tiêu biểu ở từng màn nộp (`1-1`, `4-1`, `2-3`) để người đọc không nhớ bản đồ NES vẫn hiểu các tên gọi ("hố giữa hai cầu thang", "ống cây ăn thịt", "hố lên bệ cao").
   - *Mức độ hiểu ngay:* **Chưa trọn vẹn.** Khung `1-1` dễ hiểu ngay, nhưng khung `4-1` chụp nhầm ống khác với vùng chết chính và Mario đứng lẫn vào bụi cây xanh; đặc biệt khung `2-3` chụp lúc Mario đang nhảy trên cầu phẳng với cá bay ở mép phải, **không hề thấy "hố lên bệ cao"** như chú thích ghi.

2. **Vấn đề đọc cụ thể**
   - **Lệch vị trí chụp so với bài viết và Hình 4:**
     - `4-1`: Mục 6.2 nêu vùng chết lớn nhất là ống cây ăn thịt + gai Lakitu quanh `x ≈ 2050` (`1984–2272`), nhưng `capture_frames.py` chụp tại `mark = 2560` (ống khác; Lakitu chỉ còn mảng trắng nhỏ ở góc trên trái).
     - `2-3`: `mark = 2380` chỉ cho thấy cây cầu và 3 viên gạch, không thấy rõ hố lên bệ cao (`x = 2304–2592`, nơi mạng `simple` rơi `40/40` lần tại `x = 2447`).
   - **Thanh HUD trên cùng bị xén dở:** `shots[mark][16:]` cắt ngang dòng chữ `MARIO / WORLD / TIME`, tạo vệt trắng răng cưa gây nhiễu và lãng phí ~12% chiều cao khung.
   - **Thiếu liên kết với Hình 2 và Hình 4:** Không có tọa độ `x` trên khung hình và không dùng màu theo màn (`1-1` xanh dương, `4-1` cam, `2-3` xanh ngọc) để thiết lập quy ước màu ngay từ Trang 1.
   - **Vị trí trên Trang 1:** Trên `p-1.png`, Bảng 1 và Hình 1 trôi lên *trên* tiêu đề `1 Bài toán và kết quả`, đẩy tiêu đề Mục 1 xuống giữa cột trái (trong khi `2 Cài đặt` lại ở đầu cột phải), hơi lệch nhịp đọc.

3. **Đề xuất sửa cụ thể (`capture_frames.py` & `report.tex`)**
   - **Cắt sạch HUD:** đổi `img = shots[mark][16:]` thành `img = shots[mark][34:]` (hoặc `[36:]`) để bỏ hoàn toàn dải điểm/giờ và làm cảnh chơi to rõ hơn ~15%.
   - **Đổi mốc chụp `SHOTS` cho khớp Mục 6.2–6.3 và Hình 4:**
     - `"1-1": [(2400, "hố hai cầu thang\n(x ≈ 2470)")]` (giữ nguyên mốc chụp).
     - `"4-1": [(1980, "ống ăn thịt + Lakitu\n(x ≈ 2050)")]` (kiểm tra mốc trong khoảng `1960–2020` để cả ống và Lakitu nằm gọn trong khung).
     - `"2-3": [(2440, "hố lên bệ cao\n(x = 2304–2592)")]` (chọn mốc sao cho thấy rõ khoảng hố và mép bệ cao bên phải Mario; nếu ở `2440` đã qua hố thì lùi về vùng `2300–2360` nơi bệ cao vừa xuất hiện bên phải).
   - **Tô màu tiêu đề + khoanh điểm nguy hiểm:** tô tiêu đề `Màn 1-1` / `Màn 4-1` / `Màn 2-3` bằng đúng `LEVEL_COLOR` (`#2a78d6`, `#eb6834`, `#1baf7a`) và viền khung màu đó (`lw=0.8`); vẽ thêm 1 mũi tên nhỏ viền trắng–đen (`annotate`) chỉ đúng vào hố / ống / Mario (nhất là ở `4-1` khi Mario đứng trước bụi cây).
   - **Cỡ chữ:** nâng `xlabel` từ `6` lên `6.8` pt, `title` từ `6.8` lên `7.5` pt, tăng `figsize=(3.4, 1.55)`.
   - **Nên giữ nguyên ở Mục 1**, không cần gộp hay bỏ, nhưng thêm `\usepackage{flafter}` (hoặc đặt float sau đoạn `Mô hình hóa`) để tiêu đề Mục 1 luôn nằm trên Bảng 1 và Hình 1.

---

### Hình 2 (`figures/curves.png` — Trang 3, `fig_curves()` trong `make_figures.py`)

1. **Khả năng truyền đạt thông điệp**
   - *Thông điệp dự định:* Trình bày đủ 6 đường cong chẩn đoán theo đề bài; cho thấy `1-1` và `4-1` tăng vọt sớm, `2-3` học dài hơi có cú tụt và hồi phục ở chặng 2, còn `approxKL` và `clipfrac` ổn định.
   - *Mức độ hiểu ngay:* **Trung bình.** Người đọc thấy được xu hướng tổng thể, nhưng `1-1` và `4-1` bị nén chặt vào 1/4 bên trái, còn vài đường chuẩn và chú giải gây rối/hiểu nhầm.

2. **Vấn đề đọc cụ thể**
   - **Chú giải ở panel `(c)` va chạm dữ liệu:** Legend `1-1 / 4-1 / 2-3` đặt ở `loc="lower right"` bị **vạch chấm đứng `1,84M` cắt ngang qua** các gạch màu và sát ngay mũi tụt xuống của đường `2-3` tại `1,95M`. Ngoài ra, phải đọc tới panel thứ 3 mới biết màu nào ứng với màn nào.
   - **Đường đứt nét không nhãn và gây mâu thuẫn ở `(e)`:**
     - Panel `(c)` có đường ngang `0,8` nhưng không ghi chữ `ngưỡng 0,8` và không có vạch chia `0,8` trên trục $y$.
     - Panel `(e)` (`approxKL`) có đường ngang ở `0,02` **không nhãn**, trong khi Bảng 2 và Mục 2 đều nói `target_kl = 0,03`. Giảng viên rất dễ tưởng nhầm `0,02` là `target_kl`! Đồng thời `ylim(0, 0.05)` bỏ trống gần 50% nửa trên biểu đồ.
   - **Hai màn `1-1` (0,61M) và `4-1` (0,82M) bị ép vào 25–33% chiều ngang:** Trên trục `0–2,46M`, các bước tăng vọt quan trọng (`0,20–0,31M` ở `1-1`; `0,41–0,51M` ở `4-1`) và đoạn `approxKL`/`clipfrac` đầu bị dồn sát, khó phân biệt đường xanh dương và cam.
   - **Đơn vị và gốc trục $y$ chưa giúp đọc nhanh:**
     - Panel `(b)` (`x cuối lượt`): đường `1-1` dừng thấp hơn (`~3100`) so với `4-1` và `2-3` (`~3500`) chỉ vì màn `1-1` ngắn hơn (`3161` vs `3593` px), nhưng không có vạch đánh dấu vị trí cờ nên dễ tạo cảm giác `1-1` đi chưa hết màn.
     - Panel `(d)` (`Entropy`): trục $y$ không hiện mốc `0`, cũng không đánh dấu $\ln 7 = 1{,}95$ và $\ln 5 = 1{,}61$ nên không trực quan lý do `2-3` xuất phát thấp hơn.
     - Panel `(a)` (`Lợi tức`): vạch `chặng 2` chỉ có chữ nhỏ xíu ở góc dưới phải của `(a)`, chưa thấy rõ dải chặng 2 chỉ áp dụng cho đường xanh ngọc (`2-3`).
   - **Cỡ chữ nhỏ và vị trí cách văn bản:** `xtick/ytick.labelsize = 6.3`, chữ `"chặng 2"` chỉ `5.8` pt. Trên PDF, Mục 4 nằm toàn bộ ở Trang 2 nhưng Hình 2 lại nhảy sang Trang 3, khiến người chấm phải lật qua lại.

3. **Đề xuất sửa cụ thể (`fig_curves()` trong `make_figures.py`)**
   - **Chuyển chú giải ra ngoài, ngang trên cùng toàn hình:** xóa `axes[0, 2].legend(...)`, dùng `fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=7.2, handlelength=1.8)`.
   - **Đánh dấu vùng chặng 2 bằng dải nền nhẹ:** thay vì chỉ vẽ `axvline`, thêm `ax.axvspan(STAGE2_AT, 2.5, color=AQUA, alpha=0.05, zorder=0)` ở cả 6 panel, và gắn nhãn gọn `chặng 2 (2-3)` ngay trên đỉnh dải ở `(a)` và `(c)`.
   - **Sửa từng panel cụ thể:**
     - `(a) Lợi tức`: đặt `ylim(0, 128)`; thêm chú thích nhỏ mũi tên ở mũi tụt `1,95M` trong `(c)` (hoặc `(a)`): `"đổi γ, thang,\nentropy"` để người đọc hiểu ngay nguyên nhân hố tụt.
     - `(b) x cuối lượt`: đổi trục $y$ thành **% chiều dài màn** (`y / FLAG_X[level] * 100`, dùng sẵn `3161` cho `1-1` và `3593` cho `4-1`, `2-3` — cả 3 đường cùng tiến tới `100%`, cực dễ so sánh!), hoặc giữ pixel nhưng vẽ 2 vạch ngang mảnh ở mép phải ghi `cờ 1-1` (`3161`) và `cờ 4-1/2-3` (`3593`).
     - `(c) Tỉ lệ chạm cờ lúc học`: đặt `yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])` (hoặc `[0, 0.5, 0.8, 1]`), gắn nhãn trực tiếp `"ngưỡng 0,8"` cạnh đường đứt ở góc phải trên (`x = 2.45, y = 0.82`), và chấm điểm + ghi gọn mốc vượt `0,8` (`0,39M`, `0,50M`) nếu không chật.
     - `(d) Entropy (nat)`: đặt `ylim(0, 2.08)`, thêm hai gạch ngang ngắn sát trục $y$ kèm nhãn `ln 7` (`1,95`) và `ln 5` (`1,61`).
     - `(e) approxKL`: đổi `ylim(0, 0.035)`; vẽ đường đứt tại **`0.03`** kèm nhãn `"target_kl = 0,03"` (khớp Bảng 2!), có thể giữ thêm đường chấm mảnh hơn ở `0.02` ghi `"~0,02"`.
     - `(f) Tỉ lệ cắt`: đặt `ylim(0, 0.42)`, `yticks([0, 0.1, 0.2, 0.3, 0.4])`.
   - **Tăng không gian và cỡ chữ:** tăng `figsize=(7.0, 3.15)` (báo cáo còn dư 3 trang), nâng `xtick/ytick.labelsize` lên `7.0`, `axes.labelsize` lên `7.4`, `axes.titlesize` lên `7.8`, đặt `xlim(0, 2.52)` và `xticks([0, 0.5, 1, 1.5, 2, 2.5])`.
   - *Lưu ý về nén trục $x$:* Nên **giữ trục $x$ tuyến tính** (không dùng log) để giảng viên cảm nhận trung thực rằng `2-3` tốn gấp 4 lần bước `1-1`; nếu muốn soi rõ bước nhảy vọt `0–0,85M` của `1-1` và `4-1`, có thể đặt một **khung phóng nhỏ (inset `0–0,85M`)** hoặc chia hai vùng trục $x$ (`0–0,9M` chiếm 55% bề rộng, `0,9–2,5M` chiếm 45%, có ký hiệu `//` đổi thang ở `0,9M`) — cách chia 2 vùng giữ nguyên tính tuyến tính trong từng nửa và mở rộng `1-1`/`4-1` thêm hơn 2 lần.
   - *Gợi ý bố cục LaTeX:* Chuyển khối `figure*` của Hình 2 lên sớm hơn một đoạn trong `report.tex` (trước Mục 3) để Hình 2 rơi ngay đầu Trang 2 hoặc cùng trang với Mục 4.

---

### Hình 3 (`figures/gamma.png` — Trang 3, `fig_gamma()` trong `make_figures.py`)

1. **Khả năng truyền đạt thông điệp**
   - *Thông điệp dự định:* Cùng tăng $\gamma$ từ `0,9` lên `0,97`, kết quả đảo chiều giữa màn cần nhìn xa/lùi lấy đà (`2-1`: tăng gần gấp đôi) và màn thiên về phản xạ (`1-1`: giảm mạnh).
   - *Mức độ hiểu ngay:* **Tốt.** Tương phản lên/xuống giữa `(a)` và `(b)` rõ ngay lập tức.

2. **Vấn đề đọc cụ thể**
   - **Lỗi làm tròn và lệch số chữ số thập phân:**
     - Panel `(a)` hiển thị **`0,41`** và `0,74` (2 chữ số), trong khi `83/200 = 0,415` — do cách làm tròn số thực Python (`0.415` thành `0,41` thay vì `0,415` hoặc `0,42`), vừa sai nhẹ vừa không thống nhất với `(b)` đang dùng 3 chữ số (`0,610`, `0,145`)!
   - **Thiếu phân biệt trực quan giữa thí nghiệm chính `(a)` và kết quả phụ bị lẫn khóa `(b)`:** `(a)` có 2 chấm (2 seed, kiểm soát chặt), `(b)` không có chấm nào (1 seed, đổi kèm thưởng $\times 0{,}3$ và lô), nhưng hai cột tím nhìn giống hệt nhau.
   - **Tiêu đề `(b)` thiếu vế đối lập:** `(a) 2-1: tường lò xo` nói rõ đặc tính màn, trong khi `(b) 1-1` để trống.
   - **Chưa ghi trực tiếp mức chênh / tỉ số:** Người đọc phải tự trừ/chia trong đầu để thấy `+0,325 (×1,8)` so với `−0,465 (÷4,2)`.
   - **Màu nhạt và chữ trục $x$ quá nhỏ:** `alpha=0.5` làm cột xám và tím hơi mờ trên bản in; nhãn trục $x$ ở `(b)` chỉ `5.8` pt.

3. **Đề xuất sửa cụ thể (`fig_gamma()` trong `make_figures.py`)**
   - **Thống nhất 3 chữ số thập phân (hoặc %):** dùng `vn(rate.mean(), 3)` ở `(a)` $\to$ `0,415` và `0,740`, khớp `0,610` và `0,145` ở `(b)` (và khớp chuẩn `Y` ở Bảng 1 & Bảng 5).
   - **Phân biệt rõ kết quả chính vs phụ:**
     - Đổi tiêu đề `(a)` thành `"(a) 2-1: tường lò xo (chính, 2 seed)"` và `(b)` thành `"(b) 1-1: phản xạ (phụ*, 1 seed)"`.
     - Tăng độ đậm cột (`alpha=0.78`), riêng cột tím ở `(b)` thêm `hatch="///", edgecolor="white"` (hoặc viền nét đứt) để đánh dấu trực quan "có đổi kèm thang thưởng & lô".
     - Ở `(b)`, vẽ 1 chấm tròn (cùng kiểu với 2 chấm ở `(a)`) và thêm chú thích nhỏ ở góc trên: `● = 1 seed (200 lượt)`.
   - **Thêm mũi tên chênh lệch:** vẽ mũi tên cong hoặc nhãn nổi nhỏ giữa hai cột: `+0,325 (×1,8)` ở `(a)` (màu xanh/tím đậm) và `−0,465 (÷4,2)` ở `(b)` (màu cam/đỏ).
   - **Dùng chung trục $y$ và tăng cỡ chữ:** `sharey=True`, `wspace=0.16`, `figsize=(3.4, 1.8)`, nâng nhãn trục $x$ lên `6.6–6.8` pt, nhãn số trên đầu cột lên `6.8` pt.

---

### Hình 4 (`figures/xhist.png` — Trang 4, `fig_xhist()` trong `make_figures.py`)

1. **Khả năng truyền đạt thông điệp**
   - *Thông điệp dự định:* Cho thấy phân bố vị trí chết theo $x$ giữa checkpoint giữa chừng (xám) và checkpoint nộp (màu + `▼`), qua đó thấy các nút thắt lớn biến mất ở `1-1`, `4-1`, còn `2-3` có nhiều điểm chết rải rác và một cụm nhỏ mới quanh `x ≈ 2742`.
   - *Mức độ hiểu ngay:* **Thấp — đang có lỗi thang đo gây hiểu nhầm nghiêm trọng.**

2. **Vấn đề đọc cụ thể**
   - **LỖI NGHIÊM TRỌNG — Vẽ số đếm thô trên hai mẫu số khác nhau (100/200 vs 380):**
     - Ở `1-1` và `4-1`, cột xám đếm trên **100 lượt**, còn cột màu đếm trên **380 lượt (gấp 3,8 lần)**. Ở `2-3`, cột xám đếm trên **200 lượt**, cột màu trên **380 lượt (gấp 1,9 lần)**.
     - Hậu quả dễ thấy ngay trên `xhist.png`: tại `4-1` quanh `x ≈ 535`, cột cam (**3/380 = 0,79%**) **cao gấp 3 lần** cột xám (**1/100 = 1,00%**) dù tỉ lệ chết thực tế đã *giảm*! Tại `2-3` quanh `x ≈ 2742`, cột xanh ngọc (**5/380 = 1,32%**) trông gần cao bằng đỉnh xám tại `x ≈ 2000` (**7/200 = 3,50%**), phóng đại lỗi của checkpoint nộp gần gấp đôi!
   - **Tam giác `▼` chồng khít nhau làm sai phát biểu trong chú thích:** Chú thích ghi *"mỗi tam giác biểu thị một lượt"*, nhưng ở `4-1` (`x = 533, 535, 535` — 3 lượt) chỉ thấy **1 tam giác**, và ở `2-3` (`x = 2741–2744` — 5 lượt) cũng chỉ thấy **1 tam giác**!
   - **Không có nhãn tên chướng ngại vật trên hình:** Văn bản Mục 6.2–6.3 nhắc hàng loạt vùng (`Goomba`, `hố hai cầu thang`, `ống cây ăn thịt + Lakitu`, `cá bay`, `hố lên bệ cao`, `cụm mới x≈2742`), nhưng trên hình hoàn toàn không ghi tên vùng nào, buộc người chấm tự dò tọa độ `x`.
   - **Dải bản đồ NES quá mảnh (`height_ratios=[1, 0.07]`):** Chỉ cao ~3–4 mm trên bản in, thành dải màu nhòe không nhìn ra hố, cầu thang hay ống.
   - **Cột và tam giác mép phải ở `2-3` bị cắt:** Lượt chết tại `x = 3586` (sát `flag = 3593`) bị xén một nửa ở biên phải.
   - **Chú giải thiếu ô màu (swatch):** Hai dòng chữ trên góc phải không có ký hiệu `■` đứng trước, và mỗi panel có một thang $y$ khác nhau (`0–16`, `0–12`, `0–9`) dễ gây so sánh nhầm độ cao giữa 3 màn.

3. **Đề xuất sửa cụ thể (`fig_xhist()` trong `make_figures.py`)**
   - **Chuẩn hóa trục $y$ sang tỉ lệ thất bại (%)** bằng đúng dữ liệu đang có:
     ```python
     he_pct = he / ne * 100.0
     hf_pct = hf / nf * 100.0
     ```
     Đổi nhãn trục $y$ thành `"tỉ lệ thất bại (%)"` (hoặc `"lượt hỏng / 100 lượt (%)"`). Khi đó cột xám và cột màu ở đúng cùng thang đo; riêng cột màu ở `1-1` (`0,26%`) sẽ rất thấp, và chính hàng `▼` bên dưới đảm nhận vai trò chỉ rõ vị trí 4–14 lượt chết cuối!
   - **Sửa cụm `▼` chồng nhau:** gom các điểm `xf` cách nhau `< 40` px thành cụm; vẽ `▼` (hoặc xếp chồng dọc thành chấm nhỏ) và **ghi bội số** `×3` (tại `4-1`, `x≈535`), `×2` (`2-3`, `x≈1336` và `1979`), `×5` (`2-3`, `x≈2742`). Sửa chú thích thành *"tam giác đánh dấu vị trí $x$ của các lượt thất bại ở checkpoint nộp (ghi kèm số lượt nếu trùng cụm)"*.
   - **Gắn nhãn trực tiếp các chướng ngại chính + dải nền cho vùng đã xóa sổ:**
     - `1-1`: ghi `"Goomba"` (`x≈1980`), `"hố cầu thang\n(18%)"` trên đỉnh xám (`x≈2470`), `"gạch thấp"` (`x≈2750`).
     - `4-1`: tô dải nền mờ `axvspan(1984, 2272, color=ORANGE, alpha=0.07)` kèm nhãn `"ống + Lakitu\n(0 lỗi nộp)"`; ghi `"x≈535 (×3)"` cạnh cụm đầu.
     - `2-3`: tô dải nền mờ `axvspan(2304, 2592, color=AQUA, alpha=0.07)` kèm nhãn `"hố bệ cao\n(0 lỗi nộp)"`; ghi `"cá bay"` (`x≈2000`) và `"cụm mới\n×5 (~2742)"`.
   - **Tăng chiều cao dải bản đồ và nới mép phải:** tăng `figsize=(7.0, 2.8)`, đổi `height_ratios=[1, 0.14]`, `hspace=0.06`, và đặt `xlim(0, flag + 80)` để không xén lỗi `x = 3586` ở `2-3`.
   - **Ghi rõ tỉ lệ % và ký hiệu `■` trong góc trên phải:** ví dụ `■ 0,31M: 45/100 (45,0%)` (xám) và `■ nộp (▼): 4/380 (1,1%)` (màu màn), đồng thời ghi chú `(thang y riêng từng màn)` hoặc để trục $y$ có dấu `%` ở cả 3 panel (`fmt_pct`) để người đọc không so độ cao thô giữa `1-1` (đỉnh `18%`) với `2-3` (đỉnh `3,5%`).

---

## B. Từng bảng (Bảng 1–6)

### Bảng 1 (`tab:main` — Trang 1: "Kết quả ba checkpoint nộp")
- **Vấn đề đọc:**
  1. **Trộn lẫn 3 kiểu biểu diễn trong 3 cột đánh giá:** `20/20` (phân số /20), `198/200` (phân số /200), `0,985` (thập phân trên 1). Người đọc phải chia nhẩm `198/200 = 0,990` để so `10 seed` với `Y`.
  2. **Thiếu `Tốc độ (sps)` và `Máy`** (đề bài Mục 6.2 yêu cầu rõ: *số bước, thời gian chạy, tốc độ*; hiện tốc độ đang nằm lẫn trong đoạn văn Mục 3).
  3. **Thiếu dòng `Tổng`** dù phần Tóm tắt nhắc `3,89M` bước (và tổng thời gian `242 phút`).
  4. **Thiếu ngưỡng đạt `≥ 16/20` (`0,80`)** ngay trên tiêu đề cột `Đề`.
  5. Bảng nổi lên trên tiêu đề Mục 1 (xem mục Hình 1).
- **Đề xuất sửa cụ thể:**
  - Chuyển `Bước` sang đơn vị `triệu` (`0,614`, `0,819`, `2,458`, Tổng `3,891`) hoặc giữ nguyên số nguyên nhưng thêm dòng `Tổng` (`3.891.200` | `242 phút`).
  - Thống nhất đơn vị ở tiêu đề cột và căn phải số: `Đề (/20, ≥16)`, `10 seed (/200)`, `Y` (ghi rõ trong tiêu đề là tỉ lệ /200 hoặc đổi `10 seed` thành `198 (0,990)` nếu đặt dạng rộng; trong 1 cột, giữ `20/20`, `198/200`, `0,985` nhưng thêm hàng đơn vị phụ hoặc thêm cột `Tốc độ` nếu mở sang `table*`? Tốt hơn: **giữ Bảng 1 gọn 1 cột ở Mục 1** để mở màn mạnh, chỉ thêm dòng `Tổng` + ngưỡng `≥16` ở tiêu đề + căn phải cột `Y`, còn `Máy` và `Tốc độ (sps)` đưa vào khối cuối của **Bảng 2** ở Mục 3 cho đúng yêu cầu Mục 6.2!).
  - Đoạn LaTeX gợi ý cho phần đầu/cuối Bảng 1:
    ```latex
    \begin{tabularx}{\columnwidth}{@{}L r r r r r@{}}
    \toprule
    Màn & Bước (M) & Thời gian & Đề (/20) & 10 seed (/200) & \Y{} \\
    \midrule
    1-1 (bắt buộc) & 0,614 & 42 ph & \hb{20} & 198 & 0,985 \\
    4-1 (thưởng)   & 0,819 & 62 ph & \hb{19} & 197 & 0,980 \\
    2-3 (ngoài DS) & 2,458 & 138 ph & \hb{18} & 195 & 0,955 \\
    \midrule
    \textbf{Tổng (TB)} & \textbf{3,891} & \textbf{242 ph} & \textbf{57/60} & \textbf{590/600} & \textbf{0,973} \\
    \bottomrule
    \end{tabularx}
    ```
    *(Lưu ý: tổng thời gian $42+62+138=242$ phút; trung bình 3 màn: $57/60$, $590/600$, $(0,985+0,980+0,955)/3 = 0,973$.)*

### Bảng 2 (`tab:config` — Trang 2: "Cấu hình cuối so với `configs/default.yaml`")
- **Vấn đề đọc:**
  1. **Nhồi 2–3 tham số vào một dòng bằng dấu `;` và `/`**, đồng thời **gộp cột `1-1 / 4-1` cũng bằng dấu `/`**. Kết quả: dấu `/` vừa có nghĩa "các tham số khác nhau" (`γ / ε / target_kl`), vừa có nghĩa "giá trị của 1-1 so với 4-1" (`4e-4 / 6e-4`, `614.400 / 819.200`) — rất dễ rối mắt!
  2. **Không nhóm tham số theo chức năng** (môi trường, thu dữ liệu, tối ưu PPO, thực thi).
  3. **Không làm nổi bật ô thay đổi** giữa các cột (nhất là từ `2-3 chặng 1` sang `chặng 2`).
  4. **Thiếu hàng Phần cứng và Tốc độ (sps)** để đáp ứng trọn vẹn Mục 6.2 ("Bảng cấu hình cuối cùng của mỗi màn, phần cứng, số bước, thời gian chạy, tốc độ").
  5. **Ký hiệu khoa học không đồng nhất:** dùng `2,5e-4`, `4e-4` trong bảng nhưng dùng `$10^{-5}$` ở chú thích và `$10^{-4}$` ở Bảng 4.
- **Đề xuất sửa cụ thể:**
  - **Tách `1-1` và `4-1` thành 2 cột riêng** (tổng 6 cột trên toàn khổ `\textwidth` 180 mm vẫn dư rộng), xóa hoàn toàn sự nhập nhằng của dấu `/`.
  - **Tách các dòng ghép** thành mỗi dòng 1 tham số (hoặc cặp thật sự đi liền nhau như `Lô thu (env × bước)`), chia làm **4 nhóm có tiêu đề in nghiêng**:
    1. *Môi trường & phần thưởng:* Tập hành động; Trọng số xu/địch; Hệ số thang $\mathbf w$; Chuẩn hóa thưởng; Cắt ngắn lượt; Thưởng cờ; `FailureRestart`.
    2. *Thu dữ liệu & cập nhật:* Cỡ lô (`env × bước`); `minibatch × epoch` (kèm số bước grad/lô).
    3. *Tối ưu PPO:* Tốc độ học (lịch / trần); $\gamma$; Biên cắt $\epsilon$; `target_kl`; Hệ số critic $c_v$; Hệ số entropy $c_e$.
    4. *Thực thi (Mục 6.2):* Máy; Số bước; Thời gian; Tốc độ (sps).
  - **Tô nền nhẹ `\hb{}` (hoặc in đậm) chỉ những ô *khác* với cột bên trái** (ví dụ ở `2-3 chặng 2` chỉ tô 5 ô thực sự đổi: `w × 0,5`, `thưởng cờ +1`, `γ = 0,95`, `c_e = −0,004`, `+0,614M`) và ghi `=` hoặc `—` cho ô giữ nguyên từ chặng 1.
  - Đoạn LaTeX khung gợi ý:
    ```latex
    \begin{tabularx}{\textwidth}{@{}P{4.2cm} L L L L L@{}}
    \toprule
    Tham số & Mặc định & 1-1 & 4-1 & 2-3 chặng 1 & 2-3 chặng 2 \\
    \midrule
    \multicolumn{6}{@{}l}{\emph{Môi trường \& phần thưởng}} \\
    Tập hành động & \code{simple} (7) & \code{simple} & \code{simple} & \hb{\code{right\_only} (5)} & như chặng 1 \\
    Thưởng xu, địch; chuẩn hóa & 0,05; có & \hb{0; không} & 0; không & 0; không & 0; không ($\hb{\mathbf w{\times}0{,}5}$) \\
    ...
    \midrule
    \multicolumn{6}{@{}l}{\emph{Thực thi (phần cứng \& tốc độ)}} \\
    Máy; tốc độ (sps) & -- & A; 246 & A; 219 & B; 491 & B; 136 \\
    Số bước (M); thời gian & 5,00; -- & 0,614; 42 ph & 0,819; 62 ph & 1,843; 63 ph & +0,614; 75 ph \\
    \bottomrule
    \end{tabularx}
    ```
    *(Lưu ý: $1{,}8432\text{M}/491 \approx 62{,}6$ ph và $0{,}6144\text{M}/136 \approx 75{,}3$ ph, tổng $137{,}9 \approx 138$ ph khớp Bảng 1.)*

### Bảng 3 (`tab:pytest` — Trang 2: "Kết quả `pytest -q`")
- **Vấn đề đọc:**
  - Rất gọn và sạch; chỉ có 3 điểm nhỏ: (1) ô góc trên trái để trống (nên ghi `Mô-đun`); (2) cột `Tổng` (`35/35`) không tách rõ hoặc tô nhấn so với 5 mô-đun con; (3) trong Mục 2 dòng 163, câu *"kiểm tra bằng `experiments/check_rules.sh` (Bảng 3)"* trỏ Bảng 3 ngay sau `check_rules.sh` thay vì sau câu nói về 35/35 bài kiểm tra `pytest`.
- **Đề xuất sửa cụ thể:**
  - Ghi `Mô-đun` ở góc trên trái, thêm khoảng cách nhẹ trước cột `Tổng` và tô `\hb{\textbf{35/35}}`.
  - Chuyển tham chiếu `(Bảng~\ref{tab:pytest})` về cuối đoạn `PPO và GAE` hoặc ghi rõ *"vượt 35/35 bài kiểm tra `pytest` (Bảng 3) và kiểm tra quy định bằng `check_rules.sh`"*.
  - **Giữ dạng bảng** (đúng yêu cầu Mục 6.1 của đề).

### Bảng 4 (`tab:factorial` — Trang 3: "Hiệu ứng chính lên `Y` ở màn 1-1")
- **Vấn đề đọc:**
  1. **Không sắp xếp theo độ lớn hiệu ứng:** Yếu tố nhiễu (`+0,009`) đứng xen giữa yếu tố mạnh (`+0,119`, `-0,510`), khiến mắt phải quét lại.
  2. **Thiếu cột `Quyết định` / trạng thái chọn cấu hình** và **không có chú thích ý nghĩa màu tô** (`\hb` xanh vs `\hw` cam nhạt) — giảng viên không biết màu đó đánh dấu "vượt nhiễu seed ~0,05" hay "được chọn".
  3. **Ký hiệu không đồng nhất:** `Trần cuối 10^{-4}` đứng ngay trên `Trần đầu 6e-4 thay 4e-4`; cột `Dự đoán` trộn lẫn bất đẳng thức (`> 0`, `< 0,04`) với 2 và 3 chữ số thập phân (`+0,03` vs `+0,025`).
  4. **Nhãn yếu tố chưa nêu rõ đối chứng:** "Tốc độ học theo KL" (so với tuyến tính?), "Entropy 0,01 → 0,001" (so với giữ 0,01?).
- **Đề xuất sửa cụ thể:**
  - **Sắp xếp trong từng đợt theo `|Hiệu ứng|` giảm dần.**
  - **Thống nhất ký hiệu** (`4\cdot10^{-4}`, `6\cdot10^{-4}`, `10^{-4}` hoặc cùng `e-4`) và làm tròn cột `Dự đoán` nhất quán.
  - **Thêm cột thứ 4: `Chọn?`** (`Giữ`, `Loại`, `Nhiễu` — ghi rõ trong chú thích: tô xanh/cam khi `|Hiệu ứng| > 0,05`, độ lệch chuẩn giữa các seed).
  - *Có nên chuyển thành hình không?* Bảng 4 có thể vẽ thành biểu đồ thanh ngang phân kỳ từ 0 (diverging bar) kèm dải xám `±0,05` (nhiễu seed) và dấu `◇` cho dự đoán; **tuy nhiên ưu tiên chuyển Bảng 5 thành hình trước**, còn Bảng 4 sửa lại dạng bảng 4 cột như dưới đây đã cực kỳ sắc nét và tiết kiệm công sức:
    ```latex
    \begin{tabularx}{\columnwidth}{@{}L r r l@{}}
    \toprule
    Yếu tố (so với đối chứng) & $\Delta\Y{}$ & Dự đoán & Kết luận \\
    \midrule
    \multicolumn{4}{@{}l}{\emph{Đợt 1 ($2^{3-1}$, seed 1, SE 0,035)}} \\
    $\gamma=0{,}97$, thưởng $\times0{,}3$ (vs $0{,}9$) & \hw{$-0{,}510$} & $\approx 0$ & Loại \\
    LR theo KL (vs tuyến tính) & \hb{$+0{,}140$} & $>0$ & Giữ \\
    Lô $16{\times}256$ (vs $8{\times}512$) & $+0{,}045$ & $<0{,}04$ & Nhiễu (giữ) \\
    \midrule
    \multicolumn{4}{@{}l}{\emph{Đợt 2 ($2^{4-1}$, seed 2, SE 0,016)}} \\
    Entropy $0{,}01{\to}0{,}001$ (vs $0{,}01$) & \hb{$+0{,}119$} & $+0{,}025$ & Giữ \\
    Trần đầu $6{\cdot}10^{-4}$ (vs $4{\cdot}10^{-4}$) & $+0{,}041$ & $+0{,}015$ & Nhiễu (dùng 4-1) \\
    Trần cuối $10^{-4}$ (vs $0$) & $-0{,}039$ & $+0{,}040$ & Loại \\
    $\lambda=0{,}95$ (vs $1{,}0$) & $+0{,}009$ & $+0{,}030$ & Nhiễu (giữ) \\
    \bottomrule
    \end{tabularx}
    ```

### Bảng 5 (`tab:try23` — Trang 4: "Lộ trình xây dựng checkpoint 2-3 nộp") — **NÊN CHUYỂN THÀNH HÌNH**
- **Vấn đề đọc:**
  1. **Thiếu cột `ΔY`:** Mục đích của bảng là cho thấy đóng góp từng bước, nhưng người đọc phải tự trừ nhẩm 7 cặp số (`0,665 → 0,705 → 0,780 → 0,835 → 0,875 → 0,915 → 0,955`).
  2. **Dòng đối chứng thụt lề làm đứt mạch cộng dồn:** Dòng `đối chứng: chặng 2 giữ γ 0,9` (`0,845`) xen ngay giữa `chặng 2: γ 0,95` (`0,875`) và `+ hệ số entropy −0,004` (`0,915`), phá vỡ quy tắc *"Mỗi dòng bổ sung một thay đổi vào dòng trên"* trong chú thích!
  3. **Xếp ngang hàng bước có bằng chứng mạnh với bước chưa có ý nghĩa thống kê:** `+ FailureRestart` (`+0,075`, 0 bước thêm, cùng máy A) nhìn giống hệt `+ right_only` (`+0,040`, đổi sang máy B và là seed tốt nhất trong 3, chưa có ý nghĩa thống kê).
- **Đề xuất mạnh: Chuyển Bảng 5 thành Biểu đồ thác nước / bậc thang nằm ngang (Horizontal Waterfall / Step Chart)** (chỉ dùng đúng số đã có trong Bảng 5 và đoạn `Tập hành động` Mục 6.3):
  - **Cấu trúc hình (`figsize=(3.5, 2.55)` đặt ngay cột 2 Trang 4 thay vị trí Bảng 5, hoặc `7.0 × 2.3` nếu muốn cực thoáng):**
    - Trục $x$: `Y` từ `0,60` đến `1,00`, có đường đứt nét dọc tại **`0,80`** ghi nhãn `"ngưỡng 0,8"`.
    - Trục $y$ (từ trên xuống dưới, 7 bậc cộng dồn):
      1. `Cấu hình 1-1 (1,23M)`: cột nền từ `0,60` đến `0,665` (màu xám, ghi `0,665`).
      2. `+ Lô 16×128, trần 8e-4`: thanh thác nước `0,665 → 0,705` (ghi `+0,040`).
      3. `+ FailureRestart`: thanh thác nước `0,705 → 0,780` (**tô đậm nhất**, ghi `+0,075` — bước nhảy lớn nhất ở 0 bước thêm!).
      4. `Kéo dài chặng 1 (→1,84M)`: thanh `0,780 → 0,835` (vượt vạch `0,80`! ghi `+0,055`).
      5. `Chặng 2: γ=0,95, w×0,5 (→2,46M)`: thanh gạch chéo nhạt `0,835 → 0,875` (ghi `+0,040*`, chú thích `dấu hiệu, z≈0,9`), đồng thời vẽ **vạch móc/chấm xám song song ở `0,845`** ghi `"đối chứng γ=0,9 (+0,010)"` — không còn làm đứt mạch chính!
      6. `+ Entropy −0,004`: thanh `0,875 → 0,915` (ghi `+0,040`).
      7. `+ right_only (máy B, nộp)`: thanh gạch chéo nhạt `0,915 → 0,955` (ghi `+0,040†`), đồng thời chấm 3 seed của `simple` (`0,810`, `0,915`, `0,950`) và 3 seed của `right_only` (`0,895`, `0,945`, `0,955`) ngay trên hàng cuối để chứng minh trực quan *chênh lệch chưa có ý nghĩa thống kê*!
    - Gom nhóm mốc bước (`1,23M`, `1,84M`, `2,46M`) bằng ngoặc mảnh ở lề trái.
  - *Phương án dự phòng (nếu vẫn giữ dạng bảng):* Thêm cột `ΔY`, bỏ dòng đối chứng ra khỏi chuỗi cộng dồn (ghi gọn trong ngoặc ở dòng 5: `0,875 (vs 0,845 giữ γ)`), và thêm ký hiệu `*` / `†` cho các bước chưa đủ ý nghĩa thống kê.

### Bảng 6 (`tab:multi` — Trang 5: "Một mạng, tám màn, 9.998.336 bước")
- **Vấn đề đọc:**
  1. **Thiếu đơn vị trong cột nhãn dòng:** Ghi trơn `Đề`, `10 seed`, `Y`, buộc đọc chú thích mới biết `/20` và `/200`.
  2. **Thiếu cột `TB` (Trung bình) hoặc `Thấp nhất`:** Người chấm phải quét hết 8 cột để kiểm chứng cả 8 màn đều qua ngưỡng `0,8` và xem mức trung bình tổng thể.
  3. **Không làm nổi bật 2 màn sát ngưỡng (`3-1`, `5-2`)** vốn được nhắc trực tiếp ở Mục 8 (xác suất dưới 16/20 là 14%) và chứa cặp đảo ngược rất thú vị (`5-2` có `Y` thấp nhất `0,84` nhưng `Đề` lại `20/20`, còn `3-1` có `Y = 0,87` nhưng `Đề = 16/20`).
- **Đề xuất sửa cụ thể:**
  - Giữ dạng bảng (nhỏ gọn, giữ số nguyên `/20` đúng định dạng chấm điểm), bổ sung:
    - Đơn vị ở cột 1: `Đề (/20)`, `10 seed (/200)`, `Y`.
    - Cột cuối `TB` tách bởi `\quad` hoặc vạch mảnh: `19,0`, `188,1`, `0,94` (kiểm tra: $\sum \text{Đề}=152/8=19{,}0$; $\sum \text{10 seed}=1505/8=188{,}1$; $\sum Y=7{,}51/8=0{,}939 \approx 0{,}94$).
    - Tô nền `\hw{}` nhẹ hai ô nhạy cảm nhất (`16` ở `3-1` và `0,84` ở `5-2`) hoặc xếp cột theo thứ tự `Y` giảm dần (`1-1, 6-1, 4-1, 1-4, 3-2, 5-1, 3-1, 5-2`) để nhóm hai màn sát ngưỡng về sát cột `TB`.
  - *Tùy chọn mở rộng (nếu còn dư chỗ ở Trang 5):* Nếu muốn biến Bảng 6 thành 1 hình nhỏ kèm bảng hoặc thay thế, biểu đồ thanh chấm (dot plot) 8 màn xếp theo `Y` với 3 điểm `Đề/20`, `10 seed/200`, `Y` và vạch dọc `0,80` sẽ phơi bày ngay biên độ nhiễu của giao thức 20 lượt ở `5-2` (`0,84` vs `1,00`). Tuy nhiên, sửa trực tiếp Bảng 6 đã đủ hiệu quả và ít tốn công hơn nhiều.

---

## C. Lời văn: insight thay cho liệt kê

Dưới đây là các đoạn đang đọc lại số đã có trong bảng/hình và phần *insight* nên viết thay thế (mọi số đều lấy từ `report.tex` hoặc tính trực tiếp kèm phép tính).

### 1. Mục 1 (`Giao thức đánh giá của nhóm`, dòng 93) — Bổ sung phân tích cho Bảng 1
- **Đoạn hiện tại (chưa khai thác Bảng 1):**
  > *"Nhóm đánh giá thêm 10 seed × 20 lượt (seed 2026 và 1--9) để đo độ dao động 20 lượt (Bảng 1)."*
- **Insight nên bổ sung:**
  - **Định lượng ngay độ tin cậy giữa giao thức 20 lượt và 200 lượt:** Trên Bảng 1, hai bộ đo 200 lượt độc lập (`10 seed` và `Y`) lệch nhau rất nhỏ: `0,990` vs `0,985` (lệch `0,005`), `0,985` vs `0,980` (`0,005`), và `0,975` vs `0,955` (`0,020`). Ngược lại, điểm `Đề` 20 lượt (`1,000`, `0,950`, `0,900`) lệch so với `Y` tới `−0,055` ở `2-3` — lớn gấp gần **3 lần** độ lệch giữa hai phép đo 200 lượt, minh họa trực tiếp lý do không thể dùng 20 lượt để so sánh siêu tham số.
  - **Tỉ lệ chi phí theo độ khó màn:** Số bước huấn luyện tăng theo tỉ lệ **`1 : 1,33 : 4,00`** (`614.400 : 819.200 : 2.457.600`), nhưng cả ba checkpoint cộng lại (`3,891M` bước, `242 phút`) mới chỉ dùng **`77,8%`** ngân sách mặc định 5M của *một màn* (riêng `1-1` dùng `12,3%` mức 5M; `4-1` dùng `8,2%` trần 10M của đề).
  - *Phép tính:* `198/200 − 0,985 = 0,005`; `195/200 − 0,955 = 0,020`; `18/20 − 0,955 = −0,055`; `819.200 / 614.400 = 1,33`; `2.457.600 / 614.400 = 4,00`; `3.891.200 / 5.000.000 = 77,8%`; `614.400 / 5.000.000 = 12,3%`; `819.200 / 10.000.000 = 8,2%`.

### 2. Mục 3 (`Thiết lập huấn luyện`, dòng 178 và 180) — Lặp lại Bảng 2 và Bảng 1
- **Đoạn đang lặp:**
  > *"Bảng 2 nêu cấu hình cuối từng màn; Bảng 1 ghi số bước và thời gian chạy. So với mặc định, nhóm tắt thưởng xu và địch, thêm cắt ngắn lượt kèm thưởng cờ, và tăng cập nhật mỗi lô (16 minibatch × 10 epoch) có giới hạn `target_kl`. Riêng 2-3 thêm `FailureRestart`, giảm cỡ lô và nối chặng 2 với γ = 0,95 (Mục 6.3)."*
  > *"Màn 2-3 chạy trên máy B (...), đạt 491 sps ở chặng 1 và 136 sps ở chặng 2."*
- **Insight nên viết thay:**
  - **Cơ chế đánh đổi phía sau lịch minibatch/epoch:** Tăng từ `8×4` lên `16×10` đẩy mật độ cập nhật gradient mỗi lô từ `32` lên `160` bước (**gấp 5,0 lần** mặc định), giảm cỡ minibatch một nửa (`512 → 256` mẫu) và tăng số lần tái sử dụng mỗi mẫu **2,5 lần** (`4 → 10` epoch). Chính việc ép tái sử dụng dữ liệu mạnh như vậy đòi hỏi phải siết biên cắt $\epsilon$ (`0,2 → 0,15`) và bật phanh `target_kl = 0,03` để tránh lệch chính sách. Ở `2-3`, giảm lô một nửa (`16×128 = 2048`) đi cùng `8×10` thực chất **giữ nguyên cỡ minibatch (256) và giữ nguyên tổng số bước gradient trên mỗi 4096 bước môi trường (`2 × 80 = 160`)**, nhưng làm mới dữ liệu thu thập **nhanh gấp đôi**.
  - **Chi phí thời gian bất cân xứng ở chặng 2 của `2-3`:** Trên máy B, tốc độ giảm **3,6 lần** từ chặng 1 (`491 sps`) sang chặng 2 (`136 sps`). Do đó, chặng 2 chỉ chiếm **25%** số bước (`0,614M / 2,458M`) nhưng tiêu tốn tới **~55%** tổng thời gian chạy (`~75 / 138 phút`) — một nút thắt thực tế cần tính tới khi chia chặng chạy trên máy nhiều tác vụ nền.
  - *Phép tính:* `16×256/8 = 512`, `16×256/16 = 256`, `16×128/8 = 256`; `(16×10)/(8×4) = 5,0`; `1.843.200 / 491 / 60 = 62,6 phút`, `614.400 / 136 / 60 = 75,3 phút`, `75,3 / 137,9 = 54,6%`, `491 / 136 = 3,61`.

### 3. Mục 4 (`Đường cong học`, dòng 193, 195, 197) — Lặp lại Hình 2
- **Đoạn đang lặp:**
  > *"Entropy giảm từ ln 7 = 1,95 xuống 0,44 (1-1) và 0,42 (4-1). Do dùng 5 hành động, 2-3 bắt đầu từ ln 5 = 1,61 và còn 0,19 cuối chặng 1. Sang chặng 2, hệ số entropy âm đưa xuống 0,16..."*
  > *"Sau 50--150 nghìn bước, approxKL đạt 0,02--0,023 rồi đứng yên trước khi giảm về 0 theo trần tốc độ học. Tỉ lệ cắt đạt đỉnh 0,36--0,39 rồi giảm tương tự."*
- **Insight nên viết thay:**
  - **Quy đổi entropy sang "số hành động hiệu dụng" $N_{\text{eff}} = e^H$:** Cuối lần chạy, `1-1` ($H=0{,}44$) và `4-1` ($H=0{,}42$) vẫn giữ $N_{\text{eff}} \approx \mathbf{1{,}55}$ và $\mathbf{1{,}52}$ hành động/trạng thái (còn `22–23%` entropy cực đại $\ln 7$), khớp trực tiếp với Mục 6.1 rằng chính sách lấy mẫu vẫn lệch khỏi hành động tham lam ở một phần đáng kể số bước. Ở `2-3`, hệ số entropy âm ép $N_{\text{eff}}$ xuống còn $\mathbf{1{,}17}$ (`e^{0,16}`, chỉ `9,9%` của $\ln 5$) — gần như tất định ở hầu hết trạng thái, giải thích tại sao mức giảm vỏn vẹn `0,03` nat ở chặng 2 vẫn kéo `Y` lên thêm `+0,040`.
  - **Nghịch lý "KL đi ngang nhưng tỉ lệ cắt giảm đều" ở Hình 2e–f (liên hệ chéo Mục 2):** Ở `2-3` đoạn `0,5M–1,5M`, `approxKL` giữ phẳng quanh `0,02` trong khi `clipfrac` giảm gần một nửa (từ `~0,22` xuống `~0,13`). Nguyên nhân khớp với khai triển Fisher ở Mục 2: khi entropy giảm, đa số trạng thái dễ ít bị cắt hơn, nhưng ở các trạng thái nhảy nhạy cảm độ cong Fisher $S$ phình mạnh (tăng 8 lần ở `1-1`, 56 lần ở `4-1`), nên một nhóm nhỏ mẫu vẫn giữ mức KL trung bình quanh `0,02`.
  - **Phân bổ ngân sách "qua màn" vs "làm mịn" và chi phí của cú sốc chặng 2:** `1-1` và `4-1` vượt ngưỡng `0,8` từ `0,385M` và `0,504M` bước, tức **~37–39% chặng cuối** không dùng để học đường đi mới mà để nén entropy và hạ lỗi lấy mẫu từ `~0,80` lên `0,98+`. Ở `2-3`, cú tụt tại `1,95M` làm `Y` rơi mất **61,5%** (`182/200 → 70/200`) rồi mới hồi phục — cùng cơ chế mất ổn định tạm thời của critic khi đổi $\gamma$ như quan sát ở Mục 5.1 (gradient critic vọt gấp 22 lần).
  - *Phép tính:* `e^{0,44}=1,55`, `e^{0,42}=1,52`, `e^{0,19}=1,21`, `e^{0,16}=1,17`; `0,44/1,95=22,6%`, `0,42/1,95=21,6%`, `0,16/1,61=9,9%`; `1 − 0,385/0,6144 = 37,3%`, `1 − 0,504/0,8192 = 38,5%`; `(182−70)/182 = 61,5%`.

### 4. Mục 5.1 & 5.2 (`Thí nghiệm so sánh: γ`, dòng 221 và 233) — Lặp lại Hình 3 và Bảng 4
- **Đoạn đang lặp:**
  > *"Nâng γ giúp số lượt chạm cờ tăng gần gấp đôi trên cả hai seed. Nhánh γ = 0,97 đạt 149 và 147/200, còn γ = 0,9 đạt 83/200 ở cả hai seed (Hình 3a...)... Trong các lượt tới tường, số lượt qua ngay trong 200 bước đầu là 148/149 và 141/147, so với 1/120 và 7/136."*
  > *"Trong thiết kế giai thừa từng phần ở 1-1 (Bảng 4), yếu tố 'γ = 0,97, phần thưởng ×0,3' tạo hiệu ứng chính −0,51 lên Y... Cặp lần chạy trực tiếp cho 0,610 so với 0,145 (Hình 3b)."*
- **Insight nên viết thay:**
  - **Tách hiệu ứng "tới tường" và "qua tường" ở `2-1`:** Nếu chỉ nhìn cột Hình 3a, người đọc thấy tổng tỉ lệ chạm cờ tăng `1,78×` (`0,415 → 0,740`). Nhưng tính tỉ lệ vượt tường có điều kiện trong 200 bước đầu cho thấy mức tăng thực sự lên tới **31 lần**: từ **`3,1%`** (`8/256` lượt tới tường ở $\gamma=0{,}9$) nhảy vọt lên **`97,6%`** (`289/296` ở $\gamma=0{,}97$). Hơn nữa, với $\gamma=0{,}97$, **100% lượt tới tường đều chạm cờ** (`149/149` và `147/147`), chứng tỏ bức tường đã bị xóa sổ hoàn toàn và **toàn bộ 26% thất bại còn lại** (`104/400`) nằm ở các đoạn phản xạ trước tường — khớp chính xác với dự đoán ghi trước! Ngược lại, ở $\gamma=0{,}9$, tới `64%` lượt (`256/400`) tới được tường nhưng chỉ vượt bằng may mắn sau khi kẹt >200 bước.
  - **Cơ chế tầm nhìn hiệu dụng giải thích đồng thời cả `2-1` lẫn `1-1`:** Nâng $\gamma$ từ `0,90` lên `0,97` kéo dài chân trời hiệu dụng $1/(1-\gamma)$ **gấp 3,33 lần** (`10 → 33,3` bước) và nâng trọng số phần thưởng cách 30 bước **gấp 9,5 lần** (`4,2% → 40,1%`) — đủ để thưởng vượt tường truyền ngược tới động tác lùi lấy đà ở `2-1`. Nhưng ở màn phản xạ ngắn như `1-1`, chính chân trời gấp 3,33 lần đó cộng nhiễu tương lai khiến tỉ số tín hiệu gradient chính sách giảm **3,75 lần** (`15% → 4%`) và làm `Y` rơi **4,2 lần** (kết quả phụ, kèm đổi thang thưởng).
  - **Sàng lọc tín hiệu vs nhiễu trong Bảng 4:** Trong 7 yếu tố ở Bảng 4, **chỉ 3 yếu tố** vượt độ lệch chuẩn giữa các seed (`~0,05`): $\gamma=0{,}97$ (gấp `10×` nhiễu seed), LR theo KL (`2,8×`), và giảm entropy (`2,4×`). Bốn yếu tố còn lại (`|ΔY| ≤ 0,045`) nằm gọn trong vùng nhiễu seed — giúp nhóm dừng tinh chỉnh vi mô để tập trung vào 3 đòn bẩy thật sự.
  - *Phép tính:* `8/256 = 3,125%`, `289/296 = 97,64%`, `97,64/3,125 = 31,2`; `256/400 = 64%`, `(400−296)/400 = 26%`; `(1/0,03)/(1/0,10) = 3,33`; `0,97^{30}/0,9^{30} = 0,401/0,0424 = 9,46`; `15/4 = 3,75`; `0,610/0,145 = 4,21`; `0,510/0,05 = 10,2`, `0,140/0,05 = 2,8`, `0,119/0,05 = 2,38`.

### 5. Mục 6.1–6.2 (`Lỗi do lấy mẫu` và `Màn 1-1, 4-1`, dòng 261, 265, 273, 275) — Lặp lại Hình 4 & liệt kê con số thô
- **Đoạn đang lặp:**
  > *"Trên 380 lượt, ba checkpoint nộp (1-1, 4-1, 2-3) thất bại 4, 6 và 14 lượt (Hình 4)."*
  > *"Mạng 1-1 cũ ở 1,2M bước tăng từ 89/100 lên 97/100; mạng 4-1 chuyển giao từ 81 lên 95; một mạng 2-3 từ 86 lên 96."*
  > *"Checkpoint nộp thất bại 4 lượt tại x 1956, 2018, 2470 và 2760."* / *"Checkpoint nộp thất bại 6 lượt tại x 533, 535 (2 lượt), 2406, 2417 và 2607."*
- **Insight nên viết thay:**
  - **Tỉ trọng lỗi do lấy mẫu ổn định đáng kinh ngạc (~71–74%) trên cả ba màn:** Thay vì chỉ liệt kê 3 cặp số `89→97`, `81→95`, `86→96`, chỉ thẳng rằng chuyển sang hành động tham lam xóa bỏ **`72,7%`** (`8/11`), **`73,7%`** (`14/19`) và **`71,4%`** (`10/14`) tổng số lượt thất bại! Gần **3/4 lỗi** ở mọi màn gần hội tụ đều do lấy mẫu chứ không do thiếu kỹ năng. Từ công thức $p^K$ ($K=10$), để nâng tỉ lệ chạm cờ từ `0,90` lên `0,98`, xác suất bấm đúng mỗi điểm then chốt phải tăng từ `99,0%` lên `99,8%` — tức phải **giảm xác suất bấm nhầm đi 5 lần** ở từng điểm nhảy!
  - **Khác biệt giữa "xóa nút thắt chính" và "nền lỗi phân tán" (thay cho liệt kê từng tọa độ $x$ đã có trên Hình 4):**
    - Ở `1-1`, tỉ lệ thất bại giảm **43 lần** (`45,0% → 1,05%`), và 4 lỗi còn lại chia đều mỗi vùng khó đúng 1 lỗi (`~0,26%`/vùng) — không còn điểm nghẽn nổi trội.
    - Ở `4-1`, tỉ lệ thất bại giảm **34 lần** (`54,0% → 1,58%`); vùng khó nhất là ống ăn thịt + Lakitu giảm từ `9,8%` (`19/193` ở bản `4e-4`) về **`0%`** (`0/380`) ở bản nộp, nhưng **một nửa số lỗi còn lại** (`3/6`) lại rơi vào một điểm rất sớm quanh `x ≈ 535` vốn dai dẳng từ `0,2M` bước — cho thấy học thêm xóa tốt chướng ngại kỹ năng lớn nhưng khó triệt tiêu hoàn toàn nền lỗi lấy mẫu nhỏ ở đầu màn.
  - *Phép tính:* `(11−3)/11 = 72,7%`, `(19−5)/19 = 73,7%`, `(14−4)/14 = 71,4%`; `0,99^{10} = 0,904`, `0,998^{10} = 0,980`, `(1−0,99)/(1−0,998) = 5`; `45% / (4/380) = 42,8×`; `54% / (6/380) = 34,2×`; `19/193 = 9,84%`.

### 6. Mục 6.3 (`Màn 2-3: Đã thử gì` & `Checkpoint nộp thất bại ở đâu`, dòng 303–309, 313) — Lặp lại Bảng 5 và Hình 4
- **Đoạn đang lặp:**
  > *"...Y chỉ tăng 0,04..."* / *"...và Y tăng từ 0,705 lên 0,780."* / *"Kết quả đạt 0,875 so với đối chứng 0,845..."* / *"...nâng Y từ 0,875 lên 0,915."*
  > *"Checkpoint nộp thất bại 14/380 lượt tại x 1336 (2 lượt), 1979 (2 lượt...), 2122, 2741--2744 (5 lượt), 3192, 3239, 3303 và 3586."*
- **Insight nên viết thay:**
  - **Hiệu quả biên trên mỗi triệu bước & bằng chứng "dẫn dữ liệu tới chỗ khó" đánh bại "thêm bước":**
    - Trong tổng mức tăng `+0,290` của lộ trình (`0,665 → 0,955`), có tới **`40%`** (`+0,115`) đạt được **không cần thêm một bước huấn luyện nào** (cùng mốc `1,23M`). Riêng `FailureRestart` mang lại bước nhảy đơn lớn nhất (`+0,075`) ở 0 bước thêm.
    - Ngược lại, **lợi nhuận biên của việc chỉ kéo dài bước giảm 5,5 lần**: từ `+0,090` / 1M bước khi kéo dài chặng 1 (`+0,055` trong `0,614M` bước) tụt xuống chỉ còn `+0,016` / 1M bước ở đối chứng chặng 2 giữ $\gamma=0{,}9$ (`+0,010` trong `0,614M` bước).
    - Kết hợp $\gamma=0{,}95$ + entropy âm trong cùng `0,614M` bước chặng 2 mang lại `+0,080` (**gấp 8 lần** đối chứng chỉ thêm bước), giúp đạt `0,915` (cùng tập `simple`) trong `2,46M` bước — **tiết kiệm ~59% số bước** (`~3,5M` bước) so với ngoại suy `~6M` bước nếu chỉ kéo dài huấn luyện.
  - **Kiểm chứng chéo định lượng cho `FailureRestart` từ luật lũy thừa ngay ở đoạn trên:** Với $d_z \propto V_z^{-\alpha_z}$ và $\alpha_z = 0{,}66\text{--}0{,}76$, tăng số lượt tới 3 vùng cuối lên `1,35×` theo lý thuyết cắt giảm xác suất chết ở *mỗi* vùng cuối đi **`18–20%`** ($1 - 1{,}35^{-0{,}66} = 18{,}0\%$; $1 - 1{,}35^{-0{,}76} = 20{,}4\%$), nhân dồn qua $\prod (1-d_z)$ tạo thẳng bước nhảy `+0,075` mà không tốn bước mới.
  - **Cấu trúc lỗi còn lại của bản nộp (thay liệt kê 14 tọa độ):** So với cuối chặng 1 (`18/200 = 9,0%`), tỉ lệ thất bại giảm **2,4 lần** xuống `3,68%` (`14/380`) và hố lên bệ cao (`2304–2592`) về **`0/380`**. Tuy nhiên, **64%** lỗi còn lại (`9/14`) tập trung ở nửa cuối màn ($x > 2700$), trong đó **hơn một phần ba** (`5/14 = 35,7%`) dồn vào một khe cực hẹp rộng chỉ 3 điểm ảnh (`2741–2744`) — dấu hiệu của một điểm trượt cục bộ mới phát sinh sau chặng 2 chứ không phải yếu toàn màn.
  - *Phép tính:* `0,115 / 0,290 = 39,7%`; `0,055 / 0,6144 = 0,090`, `0,010 / 0,6144 = 0,0163`, `0,090 / 0,0163 = 5,5`; `(0,915−0,835)/(0,845−0,835) = 8,0`; `(6 − 2,4576)/6 = 59,0%`; `9,0% / 3,68% = 2,44`; `9/14 = 64,3%`; `5/14 = 35,7%`.

### 7. Mục 7 (`Mở rộng: một mạng cho tám màn`, dòng 337) — Bổ sung phân tích cho Bảng 6
- **Đoạn hiện tại (quá ngắn, bỏ lỡ 2 insight lớn của Bảng 6):**
  > *"Cả tám màn đạt ngưỡng 0,8 ở cả ba cách đánh giá (Bảng 6). Trộn màn trong cùng lần cập nhật không gây quên..."*
- **Insight nên bổ sung:**
  - **Đối chiếu trực tiếp Bảng 6 với Bảng 1 (hiệu suất bước & dung lượng mạng):** Mạng tám màn đạt trung bình `Y = 0,94` (`19,0/20` trên Đề; `188,1/200` trên 10 seed) với chi phí bình quân chỉ **`1,25M` bước/màn** và **`~211 nghìn` tham số/màn** (`1.688.232 / 8`), không cần nhãn màn. Trên hai màn trùng Bảng 1, mạng đa màn **không hề giảm chất lượng** so với mạng chuyên biệt: `1-1` đạt `Y = 0,99` (vs `0,985`) và `4-1` đạt `Y = 0,98` (bằng `0,980`, thậm chí `Đề = 20/20` vs `19/20`). Kết hợp với kết quả `0/480` ở 24 màn chưa học, điều này chỉ ra một kết luận sắc nét: dung lượng 1,69M tham số dư sức *nén quỹ đạo* 8 màn không nhiễu nhau, nhưng học đa màn trên tập nhỏ vẫn là ghi nhớ chứ chưa tổng quát hóa.
  - **Cặp đảo ngược `5-2` vs `3-1` minh họa nhiễu giao thức 20 lượt:** Màn `5-2` có `Y` thấp nhất bảng (`0,84`) nhưng lại đạt tối đa **`20/20`** (`1,00`, lệch `+0,16`), còn `3-1` có `Y` cao hơn (`0,87`) nhưng tụt xuống sát ngưỡng **`16/20`** (`0,80`, lệch `−0,07`). Đây là ví dụ rõ nhất cho ước lượng rủi ro 14% ở Mục 8 và nhắc nhở không nên đánh giá mô hình chỉ từ 20 lượt.
  - *Phép tính:* `9.998.336 / 8 = 1.249.792` bước/màn; `1.688.232 / 8 = 211.029` tham số/màn; `TB Đề = 152/8 = 19,0`, `TB 10 seed = 1505/8 = 188,1`, `TB Y = 7,51/8 = 0,939`.

---

## D. Ưu tiên: 10 thay đổi đáng làm nhất (xếp theo lợi ích cho người chấm / công sức)

| Hạng | Thay đổi cụ thể | Thuộc mục | Lợi ích cho người chấm | Công sức |
|---:|---|---|---|---|
| **1** | **Chuẩn hóa trục $y$ Hình 4 (`xhist`) sang tỉ lệ thất bại (%)**, ghi bội số cụm `▼` (`×3`, `×5`), nới `xlim` tránh cắt `x=3586`, gắn nhãn vùng chết & làm dày dải bản đồ | A (Hình 4) | **Rất cao** — sửa lỗi trực quan nghiêm trọng (phóng đại cột nộp 1,9–3,8×) và giúp đọc ngay từng nút thắt | Nhỏ (~30 phút sửa `make_figures.py`) |
| **2** | **Chuyển chú giải Hình 2 (`curves`) lên trên lưới 2×3**, đổi `(e)` về `ylim(0, 0.035)` kèm vạch `target_kl = 0,03`, gắn nhãn `"ngưỡng 0,8"` ở `(c)`, tô dải nền `chặng 2`, tăng cỡ chữ | A (Hình 2) | **Rất cao** — hết đè legend, hết mâu thuẫn `0,02` vs `0,03`, bỏ 45% khoảng trống ở `(e)` | Nhỏ (~25 phút sửa `make_figures.py`) |
| **3** | **Sửa Hình 3 (`gamma`)**: thống nhất 3 chữ số (`0,415`, `0,740`), thêm mũi tên `×1,8` / `÷4,2`, gạch chéo cột phụ ở `(b)` và chấm 1 seed | A (Hình 3) | **Cao** — sửa lỗi làm tròn `0,415→0,41` và tách bạch ngay thí nghiệm chính vs kết quả phụ | Rất nhỏ (~15 phút) |
| **4** | **Chuyển Bảng 5 (lộ trình 2-3) thành biểu đồ thác nước / bậc thang (`waterfall`)** kèm vạch `0,80`, mốc đối chứng `γ=0,9` song song và 3 chấm seed `simple` vs `right_only` | B (Bảng 5) | **Rất cao** — biến bảng cộng dồn bị đứt mạch thành câu chuyện trực quan rõ $\Delta Y$ và độ bất định | Vừa (~45–60 phút viết hàm mới trong `make_figures.py`) |
| **5** | **Viết lại Mục 6.1–6.3 theo hướng insight** (`71–74%` lỗi do lấy mẫu; hiệu quả biên thêm bước giảm `5,5×`; kiểm chứng `18–20%` của `FailureRestart`; giảm `43×`/`34×` lỗi ở 1-1/4-1) | C (Mục 6) | **Cao** — nâng tầm phần Phân tích thất bại (Mục 6.5 của đề) từ liệt kê tọa độ lên phân tích cơ chế | Nhỏ (~30 phút sửa văn bản) |
| **6** | **Cấu trúc lại Bảng 2 (`tab:config`)**: tách riêng cột `1-1` và `4-1`, tách dòng ghép dấu `/`, chia 4 nhóm (gồm `Máy`, `Tốc độ sps`), tô nhẹ ô thay đổi | B (Bảng 2) | **Cao** — hết nhập nhằng dấu `/` và đáp ứng gọn yêu cầu Mục 6.2 của đề ngay trong 1 bảng | Vừa (~35 phút sửa LaTeX) |
| **7** | **Cập nhật Bảng 1 + bố cục Trang 1**: thêm dòng `Tổng`, đơn vị tiêu đề `(/20, ≥16)`, `(/200)`, thêm `\usepackage{flafter}` để Bảng 1/Hình 1 không nhảy lên trên tiêu đề Mục 1 | B (Bảng 1), A (Hình 1) | **Trung bình–cao** — ấn tượng Trang 1 sạch hẳn, thấy ngay tổng ngân sách `3,89M` (<78% mặc định 1 màn) | Rất nhỏ (~15 phút) |
| **8** | **Sửa Bảng 4 và Bảng 6**: sắp xếp Bảng 4 theo `\|ΔY\|` + thêm cột `Kết luận` + thống nhất `10^{-4}`; thêm đơn vị, cột `TB` và tô nhẹ `3-1`/`5-2` ở Bảng 6 | B (Bảng 4, 6) | **Trung bình–cao** — giảm mạnh thời gian quét và làm nổi bật ngay tín hiệu vs nhiễu | Rất nhỏ (~20 phút) |
| **9** | **Bổ sung insight chéo cho Mục 3, 4, 5 và 7**: mật độ grad `5×` & tốc độ chặng 2 chậm `3,6×`; $N_{\text{eff}}=e^H$ & KL đi ngang khi `clipfrac` giảm; tỉ lệ qua tường có điều kiện `31×` ở `2-1`; đối chiếu Bảng 6 vs Bảng 1 và cặp `5-2`/`3-1` | C (Mục 3–5, 7) | **Cao** — loại bỏ lặp số, kết nối chặt chẽ giữa các bảng/hình trong toàn bài | Vừa (~40 phút sửa văn bản) |
| **10** | **Nâng cấp Hình 1 (`frames`)**: cắt sạch thanh HUD (`[34:]`), chụp lại mốc đúng cho `4-1` (`x≈2000`) và `2-3` (`hố lên bệ cao`), thêm tọa độ `x`, mũi tên chỉ điểm khó và màu tiêu đề theo màn | A (Hình 1) | **Trung bình–cao** — sửa lỗi khung `2-3` không thấy hố và đồng bộ hoàn toàn với Hình 4 | Vừa (~30 phút chạy lại `capture_frames.py` và chỉnh mốc) |
