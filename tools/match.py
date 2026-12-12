#!/usr/bin/env python3
"""Engine-vs-engine match with a sacrifice count: Elo *and* style in one run.

    python3 tools/match.py <engineA> <engineB> --pairs 200 --tc 5+0.05 \
        --openings openings.epd --concurrency 3 [--envA K=V,K=V] [--envB K=V] [--pgn out.pgn]

Every opening is played twice, each engine taking each colour once (a "pair"), so a
pentanomial error bar can be given. Both engines run with Threads 1 (--threads N) and no Polyglot book
(the built-in gambit book still applies, as in real games).

Sacrifices are counted with exactly the rule the engine uses for itself (uci.rs,
`count_sacrifices`): a move is a sacrifice when, after the opponent's reply, the mover is at
least 1.5 pawns down on the material it had before the move (P100 N320 B330 R500 Q900); a
reply that captures, answered by taking back on the same square and ending within 1.5 pawns
again, is a trade; material the opponent gains by promoting is left out; a sacrifice on the
mover's next move extends the same sequence instead of counting again.

Adjudication: a win once both engines' scores agree on at least 1200 cp (or a mate) for the
same side for 8 plies in a row; a draw at 300 plies. Everything else is played out.

Needs `pip install chess`.
"""
import argparse
import math
import multiprocessing as mp
import os
import random
import sys
import time

import chess
import chess.engine
import chess.pgn

SAC_VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def material(board):
    s = 0
    for p, v in SAC_VAL.items():
        s += v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
    return s


def count_sacrifices(start_board, moves):
    """Port of uci.rs count_sacrifices_ex: returns {chess.WHITE: n, chess.BLACK: n}."""
    b = start_board.copy()
    mat, movers, caps, promos = [material(b)], [], [], []
    for m in moves:
        movers.append(b.turn)
        caps.append(m.to_square if b.is_capture(m) else None)
        promos.append(SAC_VAL[m.promotion] - SAC_VAL[chess.PAWN] if m.promotion else 0)
        b.push(m)
        mat.append(material(b))

    def is_sac(k, sign):
        if k + 2 >= len(mat):
            return False
        before = mat[k] * sign
        promoted = promos[k + 1] if k + 1 < len(promos) else 0
        if mat[k + 2] * sign + promoted > before - 150:
            return False
        traded = (k + 3 < len(mat) and caps[k + 1] is not None and caps[k + 2] == caps[k + 1]
                  and mat[k + 3] * sign > before - 150)
        return not traded

    out = {}
    for side in (chess.WHITE, chess.BLACK):
        sign = 1 if side == chess.WHITE else -1
        n, k = 0, 0
        while k < len(movers):
            if movers[k] == side and is_sac(k, sign):
                n += 1
                k += 4
                continue
            k += 1
        out[side] = n
    return out


def parse_env(s):
    env = dict(os.environ)
    if s:
        for kv in s.split(","):
            k, v = kv.split("=", 1)
            env[k] = v
    return env


THREADS = 1  # --threads


def open_engine(path, env, hash_mb):
    eng = chess.engine.SimpleEngine.popen_uci(os.path.abspath(path), env=env, cwd="/")
    eng.configure({"Threads": THREADS, "Hash": hash_mb, "BookPath": "/nonexistent.bin"})
    return eng


def score_white(info, turn):
    sc = info.get("score")
    if sc is None:
        return None
    return sc.white().score(mate_score=100000)


def play_game(engines, names, fen, base, inc, max_plies=300, movetime=0.0):
    """engines = (white_engine, black_engine). Returns (result str, moves, reason)."""
    board = chess.Board(fen)
    start = board.copy()
    clock = {chess.WHITE: base, chess.BLACK: base}
    hist = []  # (white_pov_score_of_mover) per ply
    for e in engines:
        e.protocol.send_line("ucinewgame")
        e.ping()
    reason = ""
    while True:
        if board.is_game_over(claim_draw=True):
            res = board.result(claim_draw=True)
            reason = "rules"
            break
        if board.ply() - start.ply() >= max_plies:
            res, reason = "1/2-1/2", "max plies"
            break
        eng = engines[0] if board.turn == chess.WHITE else engines[1]
        if movetime > 0:
            lim = chess.engine.Limit(time=movetime)
        else:
            lim = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                     white_inc=inc, black_inc=inc)
        t0 = time.perf_counter()
        r = eng.play(board, lim, info=chess.engine.INFO_SCORE)
        used = time.perf_counter() - t0
        clock[board.turn] -= used
        if movetime > 0:
            clock[board.turn] = base  # no clock: a fixed time per move
        elif clock[board.turn] < 0:
            res = "0-1" if board.turn == chess.WHITE else "1-0"
            reason = "time forfeit"
            break
        clock[board.turn] += inc
        if r.move is None or r.move not in board.legal_moves:
            res = "0-1" if board.turn == chess.WHITE else "1-0"
            reason = "illegal move"
            break
        hist.append(score_white(r.info, board.turn))
        board.push(r.move)
        last = hist[-8:]
        if len(last) == 8 and all(x is not None for x in last):
            if all(x >= 1200 for x in last):
                res, reason = "1-0", "adjudicated"
                break
            if all(x <= -1200 for x in last):
                res, reason = "0-1", "adjudicated"
                break
    return res, start, list(board.move_stack[len(start.move_stack):]), reason


def worker(args):
    (idx, fen, a_path, b_path, env_a, env_b, base, inc, hash_mb, movetime) = args
    # alternate, pair by pair, which engine is started first and which takes White first, so
    # neither engine always gets the same role
    if idx % 2 == 0:
        ea = open_engine(a_path, parse_env(env_a), hash_mb)
        eb = open_engine(b_path, parse_env(env_b), hash_mb)
    else:
        eb = open_engine(b_path, parse_env(env_b), hash_mb)
        ea = open_engine(a_path, parse_env(env_a), hash_mb)
    out = []
    try:
        for a_white in ((True, False) if idx % 2 == 0 else (False, True)):
            engines = (ea, eb) if a_white else (eb, ea)
            res, start, moves, reason = play_game(engines, None, fen, base, inc, movetime=movetime)
            sacs = count_sacrifices(start, moves)
            a_col = chess.WHITE if a_white else chess.BLACK
            a_score = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
            if not a_white:
                a_score = 1.0 - a_score
            out.append(dict(idx=idx, fen=fen, a_white=a_white, result=res, reason=reason,
                            a_score=a_score, sac_a=sacs[a_col], sac_b=sacs[not a_col],
                            plies=len(moves), moves=[m.uci() for m in moves]))
    finally:
        ea.quit()
        eb.quit()
    return out


def elo(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / p - 1)


def elo_ci(games):
    """(Elo, 95% low, 95% high) from the pentanomial pair scores, or None with < 2 pairs."""
    pairs = {}
    for g in games:
        pairs.setdefault(g["idx"], []).append(g["a_score"])
    ps = [sum(v) / 2 for v in pairs.values() if len(v) == 2]
    if len(ps) < 2:
        return None
    mu = sum(ps) / len(ps)
    var = sum((x - mu) ** 2 for x in ps) / (len(ps) - 1)
    se = math.sqrt(var / len(ps))
    return elo(mu), elo(mu - 1.96 * se), elo(mu + 1.96 * se)


def summary(games, name_a, name_b):
    n = len(games)
    if n == 0:
        return "no games"
    w = sum(1 for g in games if g["a_score"] == 1.0)
    l = sum(1 for g in games if g["a_score"] == 0.0)
    d = n - w - l
    score = (w + 0.5 * d) / n
    # pentanomial over pairs
    pairs = {}
    for g in games:
        pairs.setdefault(g["idx"], []).append(g["a_score"])
    ps = [sum(v) / 2 for v in pairs.values() if len(v) == 2]
    if len(ps) > 1:
        mu = sum(ps) / len(ps)
        var = sum((x - mu) ** 2 for x in ps) / (len(ps) - 1)
        se = math.sqrt(var / len(ps))
        lo, hi = elo(mu - 1.96 * se), elo(mu + 1.96 * se)
        ci = f"95%: {lo:+.0f} to {hi:+.0f}"
    else:
        ci = "n/a"
    ga = sum(1 for g in games if g["sac_a"] > 0)
    gb = sum(1 for g in games if g["sac_b"] > 0)
    sa = sum(g["sac_a"] for g in games) / n
    sb = sum(g["sac_b"] for g in games) / n
    reasons = {}
    for g in games:
        reasons[g["reason"]] = reasons.get(g["reason"], 0) + 1
    plies = sum(g["plies"] for g in games) / n
    # score in the games where each side sacrificed (better-chosen sacrifices win more of them)
    wa = [g["a_score"] for g in games if g["sac_a"] > 0]
    wb = [1.0 - g["a_score"] for g in games if g["sac_b"] > 0]
    fa = f"{100*sum(wa)/len(wa):.1f}%" if wa else "n/a"
    fb = f"{100*sum(wb)/len(wb):.1f}%" if wb else "n/a"
    return (f"{name_a} vs {name_b}: {n} games  +{w} ={d} -{l}  score {100*score:.1f}%  "
            f"Elo {elo(score):+.1f} ({ci})\n"
            f"  games with a sacrifice: {name_a} {ga}/{n} ({100*ga/n:.0f}%), {name_b} {gb}/{n} ({100*gb/n:.0f}%)\n"
            f"  sacrifices per game:    {name_a} {sa:.2f}, {name_b} {sb:.2f}\n"
            f"  score when it sacrificed: {name_a} {fa} ({len(wa)} games), {name_b} {fb} ({len(wb)} games)\n"
            f"  avg plies {plies:.0f}; endings {reasons}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--tc", default="5+0.05")
    ap.add_argument("--openings", required=True)
    ap.add_argument("--concurrency", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--envA", default="")
    ap.add_argument("--envB", default="")
    ap.add_argument("--nameA", default="A")
    ap.add_argument("--nameB", default="B")
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="Threads per engine (default 1)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pgn", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--movetime", type=float, default=0.0,
                    help="seconds per move instead of a clock (--tc is then ignored)")
    ap.add_argument("--resume", action="store_true",
                    help="keep the complete pairs already in --log and play only the rest")
    ap.add_argument("--stop-fail", type=int, default=0,
                    help="from this many pairs on, stop early once the 95%% upper bound of A's Elo is below 0")
    args = ap.parse_args()
    global THREADS
    THREADS = args.threads  # read by the workers (forked)

    base_s, inc_s = args.tc.split("+")
    base, inc = float(base_s), float(inc_s)
    fens = [l.split(";")[0].strip() for l in open(args.openings) if l.strip()]
    rnd = random.Random(args.seed)
    rnd.shuffle(fens)
    fens = (fens * (args.pairs // max(1, len(fens)) + 1))[: args.pairs]
    jobs = [(i, f, args.a, args.b, args.envA, args.envB, base, inc, args.hash, args.movetime)
            for i, f in enumerate(fens)]

    games = []
    if args.resume and args.log and os.path.exists(args.log):
        import json
        old = [json.loads(l) for l in open(args.log) if l.strip()]
        by = {}
        for g in old:
            by.setdefault(g["idx"], []).append(g)
        games = [g for v in by.values() if len(v) == 2 for g in v]
        done = {g["idx"] for g in games}
        jobs = [j for j in jobs if j[0] not in done]
        with open(args.log, "w") as f:  # drop half-finished pairs
            for g in games:
                f.write(json.dumps(g) + "\n")
        print(f"resuming: {len(done)} pairs kept, {len(jobs)} to play", flush=True)
    log = open(args.log, "a") if args.log else None
    t0 = time.time()
    with mp.Pool(args.concurrency) as pool:
        for k, res in enumerate(pool.imap_unordered(worker, jobs)):
            games.extend(res)
            if log:
                import json
                for g in res:
                    log.write(json.dumps(g) + "\n")
                log.flush()
            if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                print(f"[{time.time()-t0:.0f}s] {summary(games, args.nameA, args.nameB)}", flush=True)
                ci = elo_ci(games)
                if args.stop_fail and len(games) // 2 >= args.stop_fail and ci and ci[2] < 0:
                    print(f"stopped early after {len(games)//2} pairs: the 95% upper bound ({ci[2]:+.1f}) is below 0", flush=True)
                    pool.terminate()
                    break

    if args.pgn:
        with open(args.pgn, "w") as f:
            for g in games:
                game = chess.pgn.Game()
                game.setup(chess.Board(g["fen"]))
                game.headers["White"] = args.nameA if g["a_white"] else args.nameB
                game.headers["Black"] = args.nameB if g["a_white"] else args.nameA
                game.headers["Result"] = g["result"]
                game.headers["Termination"] = g["reason"]
                node = game
                for u in g["moves"]:
                    node = node.add_variation(chess.Move.from_uci(u))
                print(game, file=f, end="\n\n")
    print(summary(games, args.nameA, args.nameB))


if __name__ == "__main__":
    main()
