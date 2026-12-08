#!/bin/bash
# Puzzle-tree anchors (Stage 0, step 7): every position of the three EPD files searched once at
# 30 s, 1 thread, by the baseline engine with AGGRO_EVALDUMP (every 1000th evaluated position).
# Three engine processes, each dumping to its own file; the files are then joined, ";0" is
# appended to every line (the trainer ignores the score of anchor files) and packed.
# usage: tools/retrain/make_anchors.sh <baseline engine> <out dir>
set -e
ENG=$1; OUT=$2
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"; mkdir -p "$OUT/trees"
for f in puzzles puzzles_extra famous; do
  AGGRO_EVALDUMP="$OUT/trees/$f.fen" AGGRO_EVALDUMP_N=1000 python3 tools/epd_run.py "$ENG" 30000 tests/$f.epd > "$OUT/trees/$f.txt" &
done
wait
cat "$OUT/trees/puzzles.fen" "$OUT/trees/puzzles_extra.fen" "$OUT/trees/famous.fen" | sed 's/$/;0/' > "$OUT/trees.fen"
"$ENG" packfens "$OUT/trees.fen" "$OUT/trees.bin"
wc -l "$OUT/trees.fen"; ls -la "$OUT/trees.bin"
