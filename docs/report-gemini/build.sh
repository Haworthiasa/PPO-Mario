#!/usr/bin/env bash
# Biên dịch report.pdf. Máy thiếu lệnh xelatex nhưng có xetex: dựng format xelatex.fmt cục bộ một lần.
set -euo pipefail
cd "$(dirname "$0")"
if command -v xelatex >/dev/null; then X=(xelatex); else
  mkdir -p .fmt
  [ -f .fmt/xelatex.fmt ] || (cd .fmt && xetex -ini -interaction=nonstopmode -etex -jobname=xelatex '*xelatex.ini' >/dev/null)
  X=(xetex -fmt=.fmt/xelatex)
fi
for i in 1 2; do "${X[@]}" -interaction=nonstopmode report.tex >build.log 2>&1 || true; done
grep -E "^!" build.log && exit 1
echo "report.pdf: $(pdfinfo report.pdf | awk '/Pages/{print $2}') trang"
