#!/usr/bin/env python3
"""Fit the win-rate model of src/wdl.rs on datagen records.

    python3 tools/fit_wdl.py <data.bin>... [--max N]

Model (Stockfish's win_rate_model): with v the score in centipawns from one side's view and
m the non-pawn material on the board in pawns (N 3, B 3, R 5, Q 9, both sides, clamped to
0..62), x = m / 62,
    P(win)  = 1 / (1 + exp((a(x) - v) / b(x)))
    P(loss) = 1 / (1 + exp((a(x) + v) / b(x)))
    P(draw) = 1 - P(win) - P(loss)
with a and b cubic polynomials in x. Fitted by maximum likelihood on (score, result) of the
32-byte datagen records (src/datagen.rs). Prints the constants to paste into src/wdl.rs.
Needs numpy and scipy.
"""
import sys
import numpy as np
from scipy.optimize import minimize

files = [a for a in sys.argv[1:] if not a.startswith("--")]
mx = None
if "--max" in sys.argv:
    mx = int(sys.argv[sys.argv.index("--max") + 1])

raw = b"".join(open(f, "rb").read() for f in files)
n = len(raw) // 32
rec = np.frombuffer(raw[: n * 32], dtype=np.uint8).reshape(n, 32)
if mx and n > mx:
    rec = rec[np.random.default_rng(1).choice(n, mx, replace=False)]
    n = mx
occ = rec[:, 0:8].copy().view("<u8").ravel()
cnt = np.array([bin(int(o)).count("1") for o in occ])
nib = np.zeros((n, 32), dtype=np.uint8)
nib[:, 0::2] = rec[:, 8:24] & 15
nib[:, 1::2] = rec[:, 8:24] >> 4
mask = np.arange(32)[None, :] < cnt[:, None]
piece = nib & 7
val = np.array([0, 3, 3, 5, 9, 0, 0, 0])
m = np.clip((val[piece] * mask).sum(1), 0, 62)
score = rec[:, 24:26].copy().view("<i2").ravel().astype(np.float64)
result = rec[:, 26].astype(int)  # 0 black won, 1 draw, 2 white won
keep = np.abs(score) < 3000  # no mate scores
x, v, r = m[keep] / 62.0, score[keep], result[keep]
print(f"{n} records, {keep.sum()} used; results: black {np.mean(r==0):.3f} draw {np.mean(r==1):.3f} white {np.mean(r==2):.3f}")


def unpack(p):
    a = p[0] + p[1] * x + p[2] * x**2 + p[3] * x**3
    b = p[4] + p[5] * x + p[6] * x**2 + p[7] * x**3
    return a, b


def nll(p):
    a, b = unpack(p)
    a = np.maximum(a, 1.0)
    b = np.maximum(b, 5.0)
    pw = 1 / (1 + np.exp((a - v) / b))
    pl = 1 / (1 + np.exp((a + v) / b))
    pd = np.clip(1 - pw - pl, 1e-9, 1)
    pr = np.where(r == 2, pw, np.where(r == 0, pl, pd))
    return -np.mean(np.log(np.clip(pr, 1e-9, 1)))


p0 = np.array([150.0, 50, 0, 0, 80.0, 20, 0, 0])
best = minimize(nll, p0, method="Nelder-Mead", options={"maxiter": 20000, "maxfev": 20000, "xatol": 1e-3, "fatol": 1e-9})
best = minimize(nll, best.x, method="Powell", options={"maxiter": 20000})
p = best.x
print(f"log loss {best.fun:.5f}")
for mm in (0, 10, 20, 30, 40, 50, 62):
    xx = mm / 62
    a = p[0] + p[1] * xx + p[2] * xx**2 + p[3] * xx**3
    b = p[4] + p[5] * xx + p[6] * xx**2 + p[7] * xx**3
    print(f"  m={mm:2d}: a={a:7.1f} b={b:6.1f}  P(draw | v=0) = {1 - 2/(1+np.exp(a/b)):.3f}")
print("pub const AS: [f64; 4] = [{:.3f}, {:.3f}, {:.3f}, {:.3f}];".format(*p[:4]))
print("pub const BS: [f64; 4] = [{:.3f}, {:.3f}, {:.3f}, {:.3f}];".format(*p[4:]))
