#!/bin/bash
# EPD part of the gates, 3 engine processes at a time, each with 1 thread.
# usage: tools/retrain/gate_epd.sh full|quick <engine> <out dir>
#   full:  studies (puzzles.epd + puzzles_extra.epd) 8 runs at 30 s, famous.epd at 30 s and 5 s
#   quick: the three files once each at 30 s
# The engine reads AGGRO_NET from the environment when it is set (quick gate).
set -e
MODE=$1; ENG=$2; OUT=$3; P=${PAR:-3}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$OUT"
cd "$ROOT"
if [ "$MODE" = full ]; then
  JOBS="s1 s2 s3 s4 s5 s6 s7 s8 f30 f5"
else
  JOBS="q_puzzles q_extra q_famous"
fi
run() {
  case $1 in
    s*) python3 tools/epd_run.py "$ENG" 30000 tests/puzzles.epd tests/puzzles_extra.epd ;;
    f30) python3 tools/epd_run.py "$ENG" 30000 tests/famous.epd ;;
    f5) python3 tools/epd_run.py "$ENG" 5000 tests/famous.epd ;;
    q_puzzles) python3 tools/epd_run.py "$ENG" 30000 tests/puzzles.epd ;;
    q_extra) python3 tools/epd_run.py "$ENG" 30000 tests/puzzles_extra.epd ;;
    q_famous) python3 tools/epd_run.py "$ENG" 30000 tests/famous.epd ;;
  esac > "$OUT/$1.txt"
}
export -f run; export ENG OUT
echo $JOBS | tr ' ' '\n' | xargs -P "$P" -I{} bash -c 'run {}'
