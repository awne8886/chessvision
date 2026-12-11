#!/usr/bin/env python3
"""Non-regression match of a candidate against the v4.7.0 baseline, in resumable batches.

Settings as in the gate: fastchess, 10 s + 0.1 s, 1 thread each, default Hash, no Polyglot
book (BookPath set to a missing file for both), own balanced openings (tools/retrain/
openings.epd) in order, each played from both sides, 3 games at a time. The match is run in
batches of BATCH openings (2 games each); a batch that was interrupted (container restart) is
played again from its first opening, so the record only ever holds whole batches.

After every batch the SPRT is evaluated on all pairs so far, exactly as fastchess does it
(logistic Elo, pentanomial, maximum-likelihood GLR; elo0 = -10, elo1 = 0, alpha = beta =
0.05): accept H0 -> fail, accept H1 -> pass. At MAX_PAIRS pairs (3000 games) it stops and
passes only if the Elo estimate is >= 0. Looking only at batch ends is slightly less eager to
stop than looking after every game.

usage: match_batched.py <candidate binary> <out dir> [max pairs=1500] [batch=25] [conc=3]
Writes <out>/status.json after every batch and <out>/result.json at the end.
"""
import json, math, os, re, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FASTCHESS = os.environ.get("FASTCHESS", "/home/user/tools/fastchess/fastchess")
BASE = os.path.join(ROOT, "nets", "s0", "aggro_chess")
OPENINGS = os.path.join(ROOT, "tools", "retrain", "openings.epd")
ELO0, ELO1, ALPHA, BETA = -10.0, 0.0, 0.05, 0.05
LOWER, UPPER = math.log(BETA / (1 - ALPHA)), math.log((1 - BETA) / ALPHA)

sys.path.insert(0, os.path.dirname(__file__))
import sac_count  # noqa: E402
import chess.pgn  # noqa: E402


def score_of(lelo):
    return 1 / (1 + 10 ** (-lelo / 400))


def llr_logistic(penta):
    """fastchess SPRT::getLLR (pentanomial, logistic). penta = [LL, LD, WL+DD, WD, WW] pair counts."""
    reg = [c if c > 0 else 1e-3 for c in penta]
    total = sum(reg)
    probs = [c / total for c in reg]
    scores = [0.0, 0.25, 0.5, 0.75, 1.0]

    def mle(s):
        def f(x):
            return sum(p * (a - s) / (1 + x * (a - s)) for a, p in zip(scores, probs))
        lo, hi = -1.0 / (scores[-1] - s), -1.0 / (scores[0] - s)
        # f decreases on (lo, hi), from +inf to -inf; bisection to well below fastchess's 1e-3
        a, b = lo, hi
        for _ in range(200):
            m = (a + b) / 2
            if m in (a, b):
                break
            if f(m) > 0:
                a = m
            else:
                b = m
        th = (a + b) / 2
        return [p / (1 + th * (a_ - s)) for a_, p in zip(scores, probs)]

    p0, p1 = mle(score_of(ELO0)), mle(score_of(ELO1))
    return total * sum(p * (math.log(x1) - math.log(x0)) for p, x0, x1 in zip(probs, p0, p1))


def elo_penta(penta):
    """Elo and 95% interval from pair scores, as fastchess's EloPentanomial."""
    n = sum(penta)
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    s = sum(x * c for x, c in zip(xs, penta)) / n
    var = sum(c / n * (x - s) ** 2 for x, c in zip(xs, penta))
    sd = math.sqrt(var / n)

    def elo(sc):
        sc = min(max(sc, 1e-9), 1 - 1e-9)
        return -400 * math.log10(1 / sc - 1)
    return elo(s), (elo(s + 1.959964 * sd) - elo(s - 1.959964 * sd)) / 2, s


def batch_games(path):
    games = []
    with open(path) as f:
        while (g := chess.pgn.read_game(f)) is not None:
            games.append(g)
    return games


def tally(batch_files):
    """W/D/L for the candidate, pentanomial pair counts, unusual endings, sacrifice counts."""
    w = d = l = 0
    penta = [0, 0, 0, 0, 0]
    odd = []
    sac_games = {"cand": 0, "base": 0}
    sacs = {"cand": 0, "base": 0}
    ngames = 0
    for bf in batch_files:
        rounds = {}
        for g in batch_games(bf):
            ngames += 1
            res = g.headers["Result"]
            cand_white = g.headers["White"] == "cand"
            pts = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
            cp = pts if cand_white else 1 - pts
            w += cp == 1.0; d += cp == 0.5; l += cp == 0.0
            rounds.setdefault(g.headers["Round"], []).append(cp)
            term = g.headers.get("Termination", "")
            node = g.end()  # python-chess 2 keeps a list of comments, 1.x one string
            end = " ".join(node.comments) if hasattr(node, "comments") else (node.comment or "")
            if re.search(r"time|illegal|crash|disconnect|stall|forfeit", term + " " + end, re.I):
                odd.append(f"{os.path.basename(bf)} round {g.headers['Round']}: {res} {term} {end}".strip())
            s = sac_count.count(g)
            for side, name in ((chess.WHITE, g.headers["White"]), (chess.BLACK, g.headers["Black"])):
                sac_games[name] += s[side] > 0
                sacs[name] += s[side]
        for r, cps in rounds.items():
            if len(cps) != 2:
                raise RuntimeError(f"{bf}: round {r} has {len(cps)} games")
            penta[int(round(sum(cps) * 2))] += 1
    return {"games": ngames, "W": w, "D": d, "L": l, "penta": penta, "odd": odd,
            "sac_games": sac_games, "sacs": sacs}


def summarize(t, done_reason=None):
    pairs = sum(t["penta"])
    out = dict(t)
    out["pairs"] = pairs
    if pairs:
        llr = llr_logistic(t["penta"])
        elo, err, score = elo_penta(t["penta"])
        out.update(llr=llr, elo=elo, elo_err=err, elo_lo=elo - err, elo_hi=elo + err, score=score,
                   sac_rate={k: 100.0 * v / t["games"] for k, v in t["sac_games"].items()})
    out["bounds"] = [LOWER, UPPER]
    if done_reason:
        out["decision"] = done_reason
    return out


def run(cand, out, max_pairs=1500, batch=25, conc=3):
    os.makedirs(os.path.join(out, "batches"), exist_ok=True)
    if os.path.exists(os.path.join(out, "result.json")):
        return json.load(open(os.path.join(out, "result.json")))
    cand_bin = os.path.join(out, "cand_bin")
    if not os.path.exists(cand_bin):
        shutil.copy2(cand, cand_bin + ".tmp")
        os.replace(cand_bin + ".tmp", cand_bin)
    bdir = os.path.join(out, "batches")
    nbatches = (max_pairs + batch - 1) // batch
    for k in range(nbatches):
        done = [os.path.join(bdir, f"b{i:03d}.pgn") for i in range(k)]
        t = tally(done) if done else None
        if t:
            st = summarize(t)
            json.dump(st, open(os.path.join(out, "status.json"), "w"), indent=1)
            if st["llr"] <= LOWER:
                return finish(out, st, "H0 accepted (fail)", False)
            if st["llr"] >= UPPER:
                return finish(out, st, "H1 accepted (pass)", True)
        final = os.path.join(bdir, f"b{k:03d}.pgn")
        if os.path.exists(final):
            continue
        tmp = os.path.join(bdir, f"b{k:03d}.tmp.pgn")
        for p in (tmp, os.path.join(bdir, "config.json")):
            if os.path.exists(p):
                os.remove(p)
        rounds = min(batch, max_pairs - k * batch)
        cmd = [FASTCHESS, "-engine", f"cmd={cand_bin}", "name=cand", "-engine", f"cmd={BASE}", "name=base",
               "-each", "proto=uci", f"tc={os.environ.get('MATCH_TC', '10+0.1')}", "option.Threads=1", "option.BookPath=nobook.bin",
               "-openings", f"file={OPENINGS}", "format=epd", "order=sequential", f"start={k * batch + 1}",
               "-games", "2", "-repeat", "-rounds", str(rounds), "-concurrency", str(conc),
               "-pgnout", f"file={tmp}", "notation=san", "-recover"]
        t0 = time.time()
        with open(os.path.join(bdir, f"b{k:03d}.log"), "w") as lf:
            r = subprocess.run(cmd, cwd=bdir, stdout=lf, stderr=subprocess.STDOUT)
        n = len(batch_games(tmp)) if os.path.exists(tmp) else 0
        if r.returncode != 0 or n != 2 * rounds:
            raise RuntimeError(f"batch {k}: fastchess exit {r.returncode}, {n} of {2 * rounds} games")
        os.replace(tmp, final)
        with open(os.path.join(out, "batches.log"), "a") as f:
            f.write(f"batch {k} openings {k * batch + 1}-{k * batch + rounds}: {n} games in {time.time() - t0:.0f}s\n")
    st = summarize(tally([os.path.join(bdir, f"b{i:03d}.pgn") for i in range(nbatches)]))
    passed = st["elo"] >= 0
    return finish(out, st, f"cap of {2 * max_pairs} games reached, Elo {st['elo']:+.1f} ({'>= 0: pass' if passed else '< 0: fail'})", passed)


def finish(out, st, reason, passed):
    st["decision"] = reason
    st["pass"] = passed
    # one PGN with every game, for the record
    with open(os.path.join(out, "games.pgn"), "w") as g:
        for f in sorted(os.listdir(os.path.join(out, "batches"))):
            if re.fullmatch(r"b\d{3}\.pgn", f):
                g.write(open(os.path.join(out, "batches", f)).read())
    json.dump(st, open(os.path.join(out, "result.json"), "w"), indent=1)
    return st


if __name__ == "__main__":
    a = sys.argv[1:]
    res = run(a[0], a[1], *(int(x) for x in a[2:5]))
    print(json.dumps({k: v for k, v in res.items() if k != "odd"}, indent=1))
