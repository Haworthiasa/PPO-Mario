#!/usr/bin/env bash
# Dựng docs/report/report.pdf từ report.md: pandoc ra một tệp HTML (công thức MathML, hình nhúng sẵn), rồi Chrome
# không giao diện in ra PDF A4 theo style.css. Chạy trong Git Bash trên Windows:
#   bash docs/report/build.sh
# Vẽ lại hình trước nếu số liệu đổi: python experiments/report_figures.py (trong venv của WSL).
set -eu
cd "$(dirname "$0")"
PANDOC=${PANDOC:-pandoc}
CHROME=${CHROME:-"/c/Program Files/Google/Chrome/Application/chrome.exe"}
"$PANDOC" report.md --from markdown+tex_math_dollars --standalone --mathml --css style.css --embed-resources \
  --resource-path=. --metadata lang=vi -o report.html
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --run-all-compositor-stages-before-draw \
  --print-to-pdf="$(cygpath -w "$PWD/report.pdf")" "file:///$(cygpath -m "$PWD/report.html")" 2> /dev/null
echo "đã ghi $(pwd)/report.pdf"
