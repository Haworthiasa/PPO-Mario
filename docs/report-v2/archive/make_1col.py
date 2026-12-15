"""Sinh report-1col.tex (1 cột) từ report.tex (2 cột). Nội dung giữ nguyên; chỉ đổi bố cục.

    python3 docs/report-v2/make_1col.py && bash docs/report-v2/build.sh report-1col

Sửa nội dung ở report.tex rồi chạy lại script này; không sửa tay report-1col.tex.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / "report.tex").read_text()


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"cần {count} chỗ, thấy {n}: {old[:60]!r}")
    s = s.replace(old, new)


# Trang: 1 cột, chữ 11pt, lề rộng hơn để dòng không quá dài.
sub("\\documentclass[10pt,twocolumn,a4paper]{article}", "\\documentclass[11pt,a4paper]{article}")
sub("top=17mm,bottom=17mm,left=15mm,right=15mm,columnsep=6.5mm", "top=20mm,bottom=20mm,left=22mm,right=22mm")
sub("% Báo cáo đồ án", "% BẢN 1 CỘT, sinh tự động bởi make_1col.py từ report.tex. Không sửa tay.\n% Báo cáo đồ án")

# Cho phép giãn khoảng trắng thay vì tràn lề (tiếng Việt không ngắt âm tiết).
sub("\\begin{document}", "\\setlength{\\emergencystretch}{3em}\n\\begin{document}")

# Khối tiêu đề: bỏ \twocolumn[...].
sub("\\twocolumn[{%\n", "{%\n")
sub("\\vspace{4pt}\n}]\n", "\\vspace{4pt}\n}\n")

# Float rộng 2 cột thành float thường; cho phép đặt ngay tại chỗ.
s = s.replace("\\begin{table*}[t]", "\\begin{table}[!htb]").replace("\\end{table*}", "\\end{table}")
s = s.replace("\\begin{figure*}[t]", "\\begin{figure}[!htb]").replace("\\end{figure*}", "\\end{figure}")
s = s.replace("\\begin{table}[tb]", "\\begin{table}[!htb]").replace("\\begin{figure}[tb]", "\\begin{figure}[!htb]")

# Hình nhỏ vốn rộng 1 cột: thu lại để không quá to trên trang 1 cột.
sub("\\includegraphics[width=\\columnwidth]{figures/frames.pdf}", "\\includegraphics[width=0.64\\textwidth]{figures/frames.pdf}")
sub("\\includegraphics[width=\\columnwidth]{figures/gamma.pdf}", "\\includegraphics[width=0.55\\textwidth]{figures/gamma.pdf}")
sub("\\includegraphics[width=\\columnwidth]{figures/path23.pdf}", "\\includegraphics[width=0.6\\textwidth]{figures/path23.pdf}")

# Bảng hẹp vốn rộng 1 cột: thu về một phần bề ngang trang. Bảng nào không khớp mẫu thì giữ \columnwidth (= \textwidth).
for old, frac in [("\\begin{tabularx}{\\columnwidth}{@{}l R R R R R@{}}", "0.75"),  # kết quả chính
                  ("\\begin{tabularx}{\\columnwidth}{@{}L c c c c c c@{}}", "0.75"),  # pytest
                  ("\\begin{tabularx}{\\columnwidth}{@{}L r r l@{}}", "0.75"),        # giai thừa
                  ("\\begin{tabularx}{\\columnwidth}{@{}l *{8}", "0.8")]:            # tám màn
    s = s.replace(old, old.replace("{\\columnwidth}", "{" + frac + "\\textwidth}"))

# Căn giữa mọi bảng (bảng hẹp hơn bề ngang trang).
s = s.replace("\\begin{table}[!htb]\n", "\\begin{table}[!htb]\n\\centering\n")

(HERE / "report-1col.tex").write_text(s)
print("đã ghi report-1col.tex")
