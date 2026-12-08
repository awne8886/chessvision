#!/usr/bin/env python3
"""Summarise gate_epd.sh output: per position solved/runs, with each run's move and score.
usage: epd_summary.py <gate dir> [baseline gate dir]"""
import sys, os, re, glob
def parse(path):
    res = {}
    for l in open(path):
        m = re.match(r"(OK  |MISS|----) (\S+)\s+(\S+)\s+(?:want \S+\s+)?(.*)$", l.rstrip("\n"))
        if not m: continue
        st, pid, mv, rest = m.groups()
        sc = re.match(r"(\(.*?\)\s+)?((?:cp|mate) -?\d+)?", rest.strip())
        score = sc.group(2) if sc and sc.group(2) else ""
        res[pid] = (st.strip(), mv, score)
    return res
def load(d):
    runs = {}
    for f in sorted(glob.glob(os.path.join(d, "*.txt"))):
        runs[os.path.basename(f)[:-4]] = parse(f)
    return runs
def table(runs, prefix):
    keys = sorted(k for k in runs if re.fullmatch(prefix, k))
    pos = {}
    for k in keys:
        for pid, (st, mv, sc) in runs[k].items():
            pos.setdefault(pid, []).append((st, mv, sc))
    return keys, pos
if __name__ == "__main__":
    runs = load(sys.argv[1])
    base = load(sys.argv[2]) if len(sys.argv) > 2 else None
    for title, pat in (("studies, 30 s", r"s\d+|q_puzzles|q_extra"), ("famous, 30 s", r"f30|q_famous"), ("famous, 5 s", r"f5")):
        keys, pos = table(runs, pat)
        if not keys: continue
        bpos = table(base, pat)[1] if base else {}
        print(f"## {title} ({len(keys)} run{'s' if len(keys) > 1 else ''})")
        tot = btot = 0
        for pid, lst in pos.items():
            ok = sum(s == "OK" for s, _, _ in lst)
            nb = sum(s != "----" for s, _, _ in lst)
            moves = "  ".join(f"{mv} {sc}".strip() for _, mv, sc in lst)
            b = bpos.get(pid)
            bok = sum(s == "OK" for s, _, _ in b) if b else None
            if nb:
                tot += ok
                if bok is not None: btot += bok
                bstr = f"  (baseline {bok}/{len(b)})" if b else ""
                print(f"{pid:4} {ok}/{len(lst)}{bstr}  | {moves}")
            else:
                print(f"{pid:4} no bm  | {moves}")
        print(f"total {tot}" + (f"  (baseline {btot})" if base else ""))
        print()
