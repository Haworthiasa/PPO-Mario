#!/usr/bin/env bash
# Biên dịch <tên>.pdf (mặc định report): bash build.sh [report|report-1col]. Máy thiếu lệnh xelatex nhưng có xetex: dựng format xelatex.fmt cục bộ một lần.
set -euo pipefail
cd "$(dirname "$0")"
N="${1:-report}"
if command -v xelatex >/dev/null; then X=(xelatex); else
  mkdir -p .fmt
  [ -f .fmt/xelatex.fmt ] || (cd .fmt && xetex -ini -interaction=nonstopmode -etex -jobname=xelatex '*xelatex.ini' >/dev/null)
  X=(xetex -fmt=.fmt/xelatex)
fi
for i in 1 2; do "${X[@]}" -interaction=nonstopmode "$N.tex" >build.log 2>&1 || true; done
grep -E "^!" build.log && exit 1
echo "$N.pdf: $(pdfinfo "$N.pdf" | awk '/Pages/{print $2}') trang"
