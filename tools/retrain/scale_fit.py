#!/usr/bin/env python3
"""Scale check: `aggro_chess evalcmp <data> 100` output ("classical nnue" per line) with the
v4.7.0 net and with the candidate. Least-squares slope through 0 of the candidate's network
column against v4.7.0's, leaving out positions where v4.7.0's |eval| > 1000 (selecting on the
regressor only, so the cut does not bias the slope).
usage: scale_fit.py <evalcmp baseline.txt> <evalcmp candidate.txt>"""
import sys
b = [int(l.split()[1]) for l in open(sys.argv[1]) if l.strip()]
c = [int(l.split()[1]) for l in open(sys.argv[2]) if l.strip()]
assert len(b) == len(c), (len(b), len(c))
pairs = [(x, y) for x, y in zip(b, c) if abs(x) <= 1000]
sxy = sum(x * y for x, y in pairs); sxx = sum(x * x for x, _ in pairs)
slope = sxy / sxx
print(f"slope {slope:.4f} over {len(pairs)} of {len(b)} positions ({'PASS' if 0.95 <= slope <= 1.05 else 'FAIL'}: 0.95-1.05)")
