#!/usr/bin/env python3
"""Count, per engine, the games in which it sacrificed (the README's definition, ported from
`count_sacrifices` in src/uci.rs): a move is a sacrifice when, after the opponent's reply, the
mover is at least 1.5 pawns down on the material it had before it (P 100, N 320, B 330, R 500,
Q 900); the reply's promotion gain is left out; it is a trade instead if the reply captured and
the mover's next move takes back on the same square, ending within 1.5 pawns again. Only moves
played in the game are counted (from the PGN's start position, i.e. after the opening).
usage: sac_count.py <file.pgn>
"""
import sys
import chess, chess.pgn

VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

def material(b):
    return sum(VAL[p] * (len(b.pieces(p, chess.WHITE)) - len(b.pieces(p, chess.BLACK))) for p in VAL)

def is_sac(mat, caps, promos, k, sign):
    if k + 2 >= len(mat):
        return False
    before = mat[k] * sign
    promoted = promos[k + 1] if k + 1 < len(promos) else 0
    if mat[k + 2] * sign + promoted > before - 150:
        return False
    traded = k + 3 < len(mat) and caps[k + 1] is not None and caps[k + 2] == caps[k + 1] and mat[k + 3] * sign > before - 150
    return not traded

def count(game):
    b = game.board()
    mat, movers, caps, promos = [material(b)], [], [], []
    for mv in game.mainline_moves():
        movers.append(b.turn)
        caps.append(mv.to_square if b.is_capture(mv) else None)
        promos.append(VAL[mv.promotion] - 100 if mv.promotion else 0)
        b.push(mv)
        mat.append(material(b))
    sacs = {chess.WHITE: 0, chess.BLACK: 0}
    for side in (chess.WHITE, chess.BLACK):
        sign = 1 if side == chess.WHITE else -1
        k = 0
        while k < len(movers):
            if movers[k] == side and is_sac(mat, caps, promos, k, sign):
                sacs[side] += 1
                k += 4
                continue
            k += 1
    return sacs

if __name__ == "__main__":
    games, with_sac, total_sacs = {}, {}, {}
    with open(sys.argv[1]) as f:
        while (g := chess.pgn.read_game(f)) is not None:
            s = count(g)
            for side, name in ((chess.WHITE, g.headers["White"]), (chess.BLACK, g.headers["Black"])):
                games[name] = games.get(name, 0) + 1
                with_sac[name] = with_sac.get(name, 0) + (s[side] > 0)
                total_sacs[name] = total_sacs.get(name, 0) + s[side]
    for name in sorted(games):
        print(f"{name}: sacrificed in {with_sac[name]} / {games[name]} games ({100.0 * with_sac[name] / games[name]:.1f}%), {total_sacs[name]} sacrifices")
