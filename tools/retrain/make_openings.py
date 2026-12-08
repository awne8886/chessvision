#!/usr/bin/env python3
"""Balanced match openings made by AggroChess itself (no outside book).

Like `aggro_chess datagen`: 8 or 9 uniformly random plies from the start position. Each
candidate is searched by the given engine (1 thread, fixed nodes) and kept if |score| <= limit.
Duplicates are dropped. Deterministic for a given seed and engine.
usage: make_openings.py <engine> <out.epd> <count> <seed> [nodes=100000] [limit=50] [workers=4]
"""
import sys, random, re, subprocess
from concurrent.futures import ThreadPoolExecutor
import chess

engine, out, count, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
nodes = int(sys.argv[5]) if len(sys.argv) > 5 else 100000
limit = int(sys.argv[6]) if len(sys.argv) > 6 else 50
workers = int(sys.argv[7]) if len(sys.argv) > 7 else 4

rng = random.Random(seed)
def candidate():
    b = chess.Board()
    for _ in range(8 + rng.randrange(2)):
        moves = list(b.legal_moves)
        if not moves:
            return None
        b.push(rng.choice(moves))
    if b.is_game_over():
        return None
    return b.epd()

class Eng:
    def __init__(self):
        self.p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci"); self.send("setoption name Threads value 1"); self.send("setoption name BookPath value none"); self.ready()
    def send(self, s): self.p.stdin.write(s + "\n"); self.p.stdin.flush()
    def ready(self):
        self.send("isready")
        while self.p.stdout.readline().strip() != "readyok": pass
    def score(self, epd):
        self.send("ucinewgame"); self.send(f"position fen {epd} 0 1"); self.ready()
        self.send(f"go nodes {nodes}")
        sc = None
        while True:
            l = self.p.stdout.readline().strip()
            m = re.search(r" score (cp|mate) (-?\d+)", l)
            if m: sc = int(m.group(2)) if m.group(1) == "cp" else 100000
            if l.startswith("bestmove"): return sc

seen, cands = set(), []
while len(cands) < count * 12:
    e = candidate()
    if e and e not in seen:
        seen.add(e); cands.append(e)
engines = [Eng() for _ in range(workers)]
import threading
locks = [threading.Lock() for _ in range(workers)]
def score(i):
    w = i % workers
    with locks[w]:
        return engines[w].score(cands[i])
kept = []
batch = workers * 8
i = 0
with ThreadPoolExecutor(workers) as ex:
    while len(kept) < count and i < len(cands):
        idx = list(range(i, min(i + batch, len(cands))))
        for k, s in zip(idx, ex.map(score, idx)):
            if s is not None and abs(s) <= limit:
                kept.append(cands[k])
        i += batch
        print(f"{len(kept)} kept of {i} searched", file=sys.stderr, flush=True)
kept = kept[:count]
with open(out, "w") as f:
    for e in kept:
        f.write(e + "\n")
for e in engines:
    e.send("quit")
print(f"wrote {len(kept)} openings ({i} candidates searched)", file=sys.stderr)
