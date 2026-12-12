#!/usr/bin/env python3
"""Make balanced openings for tools/match.py.

    python3 tools/make_openings.py <engine> <out.epd> [--n 500] [--seed 7] [--workers 3]

From the start position, 4-8 uniformly random legal plies are played; the position is kept
when the game is not over and the engine's score at depth 10 (Threads 1, no Polyglot book) is
within +-60 cp. Duplicates are dropped. The engine is AggroChess itself (no outside book).
"""
import argparse, random, multiprocessing as mp, os
import chess, chess.engine


def work(args):
    engine, seed, count = args
    rnd = random.Random(seed)
    eng = chess.engine.SimpleEngine.popen_uci(os.path.abspath(engine), cwd="/")
    eng.configure({"Threads": 1, "BookPath": "/nonexistent.bin"})
    out = []
    try:
        while len(out) < count:
            b = chess.Board()
            ok = True
            for _ in range(rnd.randint(4, 8)):
                ms = list(b.legal_moves)
                if not ms:
                    ok = False
                    break
                b.push(rnd.choice(ms))
            if not ok or b.is_game_over():
                continue
            eng.protocol.send_line("ucinewgame")
            info = eng.analyse(b, chess.engine.Limit(depth=10))
            sc = info["score"].white()
            if sc.is_mate():
                continue
            cp = sc.score()
            if abs(cp) <= 60:
                out.append((b.epd(), cp))
    finally:
        eng.quit()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    per = a.n // a.workers + 20
    with mp.Pool(a.workers) as pool:
        res = pool.map(work, [(a.engine, a.seed * 1000 + i, per) for i in range(a.workers)])
    seen, lines = set(), []
    for r in res:
        for epd, cp in r:
            if epd not in seen:
                seen.add(epd)
                lines.append(f"{epd} ; c0 \"d10 {cp:+d}\";")
    with open(a.out, "w") as f:
        f.write("\n".join(lines[: a.n]) + "\n")
    print(f"{min(len(lines), a.n)} openings written to {a.out}")


if __name__ == "__main__":
    main()
