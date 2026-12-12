#!/usr/bin/env python3
"""Calibrate the sharpness factor (AGGRO_SHARP) on the sacrifices AggroChess really plays.

    python3 tools/sharp_calib.py <engine> <match log.jsonl>...

Finds every sacrifice in the games of tools/match.py logs (the engine's own rule, as
match.py counts them), writes the position before it and the move, and has the engine compute
the raw sharpness with the same function the root search uses (`aggro_chess sharpcal`). Prints
the median and percentiles and the SHARP_MED / SHARP_K that make the median sacrifice's factor
exactly 1.0 and send the 90th percentile to the top of the range (1.3).
"""
import json, os, subprocess, sys, tempfile
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import material, SAC_VAL  # noqa: E402


def sacrifice_plies(start, moves):
    """Indices of the moves that start a sacrifice (match.count_sacrifices's rule)."""
    b = start.copy()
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

    out = []
    for side in (chess.WHITE, chess.BLACK):
        sign = 1 if side == chess.WHITE else -1
        k = 0
        while k < len(movers):
            if movers[k] == side and is_sac(k, sign):
                out.append(k)
                k += 4
                continue
            k += 1
    return out


def main():
    engine, logs = sys.argv[1], sys.argv[2:]
    lines = []
    for log in logs:
        for l in open(log):
            g = json.loads(l)
            start = chess.Board(g["fen"])
            moves = [chess.Move.from_uci(u) for u in g["moves"]]
            for k in sacrifice_plies(start, moves):
                b = start.copy()
                for m in moves[:k]:
                    b.push(m)
                lines.append(f"{b.fen()};{moves[k].uci()}")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines) + "\n")
        path = f.name
    out = subprocess.run([os.path.abspath(engine), "sharpcal", path], capture_output=True, text=True).stdout
    os.unlink(path)
    xs = sorted(float(x) for x in out.split())
    n = len(xs)
    pct = lambda p: xs[min(n - 1, int(p * n))]
    med = pct(0.5)
    k = 0.3 / max(pct(0.9) - med, 1e-3)
    print(f"{n} sacrifices; raw sharpness p10 {pct(0.1):.3f} p25 {pct(0.25):.3f} median {med:.3f} "
          f"p75 {pct(0.75):.3f} p90 {pct(0.9):.3f}")
    print(f"AGGRO_SHARP_MED={round(med*1000)} AGGRO_SHARP_K={round(k*1000)}")
    f = lambda x: min(1.3, max(0.6, 1 + k * (x - med)))
    fs = sorted(f(x) for x in xs)
    print(f"factor: p10 {fs[int(0.1*n)]:.2f} median {fs[n//2]:.2f} p90 {fs[min(n-1,int(0.9*n))]:.2f}; "
          f"mean {sum(fs)/n:.3f}; at 0.6: {sum(1 for x in fs if x <= 0.6)}, at 1.3: {sum(1 for x in fs if x >= 1.3)}")


if __name__ == "__main__":
    main()
