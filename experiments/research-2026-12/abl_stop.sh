#!/usr/bin/env bash
# Dừng đợt abl_batch.sh: giết cả nhóm tiến trình của nó (huấn luyện, môi trường, vòng chấm).
cd "$(dirname "$0")/.."
pid=$(cat runs/research/batch.pid 2>/dev/null) || { echo "không có batch.pid"; exit 1; }
pgid=$(ps -o pgid= -p "$pid" | tr -d ' ')
[ -n "$pgid" ] && kill -TERM -- "-$pgid" && echo "đã dừng nhóm $pgid"
