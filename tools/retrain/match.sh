#!/bin/bash
# Non-regression match of a candidate engine against the v4.7.0 baseline (nets/s0/aggro_chess).
# usage: tools/retrain/match.sh <candidate binary> <out dir> [rounds=1500] [concurrency=3]
# 10 s + 0.1 s, 1 thread each, default Hash, no Polyglot book (BookPath set to a missing file
# for both, so the nets decide every move after the opening), own balanced openings played
# from both sides, SPRT elo0=-10 elo1=0 alpha=beta=0.05 (logistic Elo), capped at 2*rounds games.
set -e
CAND=$1; OUT=$2; ROUNDS=${3:-1500}; CONC=${4:-3}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
FC=${FASTCHESS:-/home/user/tools/fastchess/fastchess}
mkdir -p "$OUT"
cp "$CAND" "$OUT/cand_bin"
"$FC" -engine cmd="$OUT/cand_bin" name=cand -engine cmd="$ROOT/nets/s0/aggro_chess" name=base \
  -each proto=uci tc=10+0.1 option.Threads=1 option.BookPath=nobook.bin \
  -openings file="$ROOT/nets/match/openings.epd" format=epd order=sequential \
  -games 2 -repeat -rounds "$ROUNDS" -concurrency "$CONC" \
  -sprt elo0=-10 elo1=0 alpha=0.05 beta=0.05 model=logistic \
  -pgnout file="$OUT/games.pgn" notation=san \
  -ratinginterval 50 -recover > "$OUT/fastchess.log" 2>&1
python3 "$ROOT/tools/retrain/sac_count.py" "$OUT/games.pgn" > "$OUT/sacs.txt"
tail -30 "$OUT/fastchess.log"
cat "$OUT/sacs.txt"
