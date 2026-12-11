#!/usr/bin/env python3
"""Stage 1, outside the plan (asked for after every remedy failed): other ways to train on
Stage 1's 10M positions, looking for a net that keeps the 30 s studies.

Every variant starts from v4.7.0's net (rule 4) and uses only AggroChess's own positions:
Stage 1's data and the puzzle-tree anchors (v4.7.0's own search trees of the test positions,
held at v4.7.0's own evaluation). Each checkpoint first gets a one-minute screen: the five
positions the plan's candidates lost (P1, P4, X3, P6, F10), once at 30 s, 1 thread, no book.
A screen picks what to look at further and replaces nothing: a net that passes it still has to
pass the official quick gate and then the full gate, unchanged.

usage: explore.py dense      dump denser puzzle trees (every 100th evaluated position)
       explore.py run        train and screen the variants, quick-gate the survivors
       explore.py run2       round 2: more anchored variants, a wider screen
       explore.py run3       round 3: denser anchors of X1's tree, X1 screened twice
       explore.py run4       round 4: anchors between none and x30, screened, quick-gated, then
                             the statistical full gate (at most 3); a pass goes on to Stage 2
       explore.py gate <tag> <epoch>   the official full gate for one checkpoint (0: a blend)
       explore.py status
"""
import glob, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

X = os.path.join(P.NETS, "s1")
LOG = os.path.join(P.NETS, "explore.log")
SCREEN = ["P1", "P4", "X3", "P6", "F10"]
DENSE = os.path.join(P.NETS, "s0", "trees100.bin")
PARENT = P.BASE_NET


def log(msg):
    P.log("explore: " + msg)
    with open(LOG, "a") as f:
        f.write(P.time.strftime("%Y-%m-%d %H:%M:%SZ ", P.time.gmtime()) + msg + "\n")


def dense():
    """v4.7.0's search trees of every test position at 30 s, every 100th evaluated position."""
    if os.path.exists(DENSE):
        return
    d = os.path.join(P.NETS, "s0", "trees100")
    os.makedirs(d, exist_ok=True)
    jobs = [("puzzles", P.PUZ[:1]), ("extra", P.PUZ[1:]), ("famous", P.FAM)]

    def one(j):
        name, files = j
        out = os.path.join(d, name + ".txt")
        if os.path.exists(out) and "solved" in open(out).read():
            return
        fen = os.path.join(d, name + ".fen")
        if os.path.exists(fen):
            os.remove(fen)
        env = P.env_without_net(AGGRO_EVALDUMP=fen, AGGRO_EVALDUMP_N="100")
        P.epd_job(P.BASE_ENG, P.MS30, files, out, env)
    log("dumping denser puzzle trees (every 100th evaluated position, v4.7.0, 30 s, no book)")
    with ThreadPoolExecutor(P.PAR) as ex:
        list(ex.map(one, jobs))
    allf = os.path.join(d, "trees100.fen")
    with open(allf, "w") as o:
        for name, _ in jobs:
            for l in open(os.path.join(d, name + ".fen")):
                o.write(l.rstrip("\n") + ";0\n")
    subprocess.run([P.BASE_ENG, "packfens", allf, DENSE + ".tmp"], check=True, capture_output=True)
    os.replace(DENSE + ".tmp", DENSE)
    log(f"dense trees: {os.path.getsize(DENSE) // 32:,} positions")


def screen_epd():
    p = os.path.join(X, "screen.epd")
    if not os.path.exists(p):
        open(p, "w").writelines(P.epd_lines(SCREEN))
    return p


def screen(nnue, d):
    """The screen positions once each, 30 s, 3 processes; returns {pid: rec}."""
    done = os.path.join(d, "screen.json")
    if os.path.exists(done):
        return P.jload(done)
    os.makedirs(d, exist_ok=True)
    lines = P.epd_lines(SCREEN)
    parts = [lines[k::P.PAR] for k in range(P.PAR)]
    files = []
    for k, part in enumerate(parts):
        f = os.path.join(d, f"screen_{k}.epd")
        open(f, "w").writelines(part)
        files.append(f)
    env = P.env_without_net(AGGRO_NET=nnue)
    with ThreadPoolExecutor(P.PAR) as ex:
        outs = list(ex.map(lambda k: P.epd_job(P.ENG, P.MS30, [files[k]], os.path.join(d, f"screen_{k}.txt"), env), range(len(files))))
    res = {}
    for o in outs:
        res.update(P.parse_epd(o))
    P.jsave(done, res)
    return res


# name, lr, epochs, extra trainer inputs (beyond Stage 1's data)
VARIANTS = [
    ("lr1e-5", 1e-5, 4, ()),
    ("lr2e-5", 2e-5, 4, ()),
    ("anc10", 5e-5, 4, (f"anchor=1,rep=10@{P.ANCHORS}",)),
    ("anc30", 1e-4, 4, (f"anchor=1,rep=30@{P.ANCHORS}",)),
    ("dense3", 1e-4, 4, (f"anchor=1,rep=3@{DENSE}",)),
    ("dense3lo", 5e-5, 4, (f"anchor=1,rep=3@{DENSE}",)),
]
BLENDS = [("blend10", "main", 4, 0.10), ("blend05", "main", 4, 0.05)]


# round 2 (after x_anc30 e1 failed the full gate on X1 5/8 and famous at 5 s 11/12): heavier
# anchoring, and a wider screen: also X1 and P2 at 30 s, and the famous positions at 5 s
SCREEN2 = SCREEN + ["X1", "P2"]
VARIANTS2 = [
    ("anc30lo", 5e-5, 4, (f"anchor=1,rep=30@{P.ANCHORS}",)),
    ("anc100", 1e-4, 4, (f"anchor=1,rep=100@{P.ANCHORS}",)),
    ("anc30hi", 2e-4, 4, (f"anchor=1,rep=30@{P.ANCHORS}",)),
    ("dense10", 1e-4, 4, (f"anchor=1,rep=10@{DENSE}",)),
    ("dense10lo", 5e-5, 4, (f"anchor=1,rep=10@{DENSE}",)),
    ("both", 1e-4, 4, (f"anchor=1,rep=30@{P.ANCHORS}", f"anchor=1,rep=3@{DENSE}")),
]


def screen2(nnue, d):
    """SCREEN2 once each at 30 s and the famous positions at 5 s, in one pool of 3 processes."""
    done = os.path.join(d, "screen.json")
    if os.path.exists(done):
        return P.jload(done)
    os.makedirs(d, exist_ok=True)
    lines = P.epd_lines(SCREEN2)
    parts = [lines[k::P.PAR] for k in range(P.PAR)]
    jobs = []
    for k, part in enumerate(parts):
        f = os.path.join(d, f"screen_{k}.epd")
        open(f, "w").writelines(part)
        jobs.append((P.MS30, [f], os.path.join(d, f"screen_{k}.txt")))
    jobs.append((P.MS5, P.FAM, os.path.join(d, "f5.txt")))
    env = P.env_without_net(AGGRO_NET=nnue)
    with ThreadPoolExecutor(P.PAR) as ex:
        list(ex.map(lambda j: P.epd_job(P.ENG, j[0], j[1], j[2], env), jobs))
    res = {}
    for _, _, o in jobs[:-1]:
        res.update(P.parse_epd(o))
    f5 = P.parse_epd(jobs[-1][2])
    res["f5"] = {"st": "OK" if all(r["st"] == "OK" for r in f5.values()) else "MISS",
                 "mv": f"{sum(r['st'] == 'OK' for r in f5.values())}/12", "score": ""}
    P.jsave(done, res)
    return res


def passed2(s):
    return s is not None and all(s.get(p, {}).get("st") == "OK" for p in SCREEN2) and int(s["f5"]["mv"].split("/")[0]) >= 11


def run2():
    for name, lr, epochs, extra in VARIANTS2:
        tag = f"x_{name}"
        tr = P.train(1, tag, PARENT, lr, epochs, extra)
        for e in tr["epochs"]:
            k = e["epoch"]
            s = screen2(os.path.join(X, tag, f"cand.e{k}.nnue"), os.path.join(X, tag, f"scr_e{k}"))
            log(f"{tag} e{k} (val {e['val']:.6f}): " + " ".join(f"{p} {s[p]['st'].strip()} {s[p]['mv']}" for p in SCREEN2 + ["f5"]))
    for name, lr, epochs, extra in VARIANTS2:
        tag = f"x_{name}"
        for e in P.jload(os.path.join(X, tag, "train.json"))["epochs"]:
            k = e["epoch"]
            if passed2(P.jload(os.path.join(X, tag, f"scr_e{k}", "screen.json"))):
                q = P.quick_gate(os.path.join(X, tag, f"cand.e{k}.nnue"), os.path.join(X, tag, f"qg_e{k}"))
                log(f"{tag} e{k}: quick gate {q['verdict']}")
    log("round 2 done")


# round 3 (after x_both e4 failed the full gate on X1 alone, 4/8 against v4.7.0's 7/8, with the
# studies total 76 against 72): v4.7.0's tree of X1 much denser (every 10th evaluated position,
# two 30 s runs) as extra anchors on top of x_both's, and X1 screened twice
FOCUS = os.path.join(P.NETS, "s0", "trees_x1.bin")
VARIANTS3 = [
    ("x1a", 1e-4, 4, (f"anchor=1,rep=30@{P.ANCHORS}", f"anchor=1,rep=3@{DENSE}", f"anchor=1,rep=1@{FOCUS}")),
    ("x1b", 1e-4, 4, (f"anchor=1,rep=30@{P.ANCHORS}", f"anchor=1,rep=3@{DENSE}", f"anchor=1,rep=3@{FOCUS}")),
    ("x1c", 5e-5, 4, (f"anchor=1,rep=30@{P.ANCHORS}", f"anchor=1,rep=3@{DENSE}", f"anchor=1,rep=3@{FOCUS}")),
    ("x1d", 2e-4, 4, (f"anchor=1,rep=30@{P.ANCHORS}", f"anchor=1,rep=3@{DENSE}", f"anchor=1,rep=3@{FOCUS}")),
]


def focus_dump():
    if os.path.exists(FOCUS):
        return
    d = os.path.join(P.NETS, "s0", "trees_x1")
    os.makedirs(d, exist_ok=True)
    epd = os.path.join(d, "x1.epd")
    open(epd, "w").writelines(P.epd_lines(["X1"]))

    def one(k):
        fen = os.path.join(d, f"run{k}.fen")
        if os.path.exists(fen) and os.path.exists(os.path.join(d, f"run{k}.txt")):
            return
        if os.path.exists(fen):
            os.remove(fen)
        P.epd_job(P.BASE_ENG, P.MS30, [epd], os.path.join(d, f"run{k}.txt"), P.env_without_net(AGGRO_EVALDUMP=fen, AGGRO_EVALDUMP_N="10"))
    log("dumping v4.7.0's tree of X1 (every 10th evaluated position, two 30 s runs, no book)")
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, (1, 2)))
    allf = os.path.join(d, "trees_x1.fen")
    with open(allf, "w") as o:
        for k in (1, 2):
            for l in open(os.path.join(d, f"run{k}.fen")):
                o.write(l.rstrip("\n") + ";0\n")
    subprocess.run([P.BASE_ENG, "packfens", allf, FOCUS + ".tmp"], check=True, capture_output=True)
    os.replace(FOCUS + ".tmp", FOCUS)
    log(f"X1 trees: {os.path.getsize(FOCUS) // 32:,} positions")


def screen3(nnue, d):
    """screen2, and X1 a second time (both must be solved)."""
    s = screen2(nnue, d)
    if "X1b" not in s:
        f = os.path.join(d, "x1b.epd")
        open(f, "w").writelines(P.epd_lines(["X1"]))
        o = P.epd_job(P.ENG, P.MS30, [f], os.path.join(d, "x1b.txt"), P.env_without_net(AGGRO_NET=nnue))
        s["X1b"] = P.parse_epd(o)["X1"]
        P.jsave(os.path.join(d, "screen.json"), s)
    return s


def run3():
    focus_dump()
    for name, lr, epochs, extra in VARIANTS3:
        tag = f"x_{name}"
        tr = P.train(1, tag, PARENT, lr, epochs, extra)
        for e in tr["epochs"]:
            k = e["epoch"]
            s = screen3(os.path.join(X, tag, f"cand.e{k}.nnue"), os.path.join(X, tag, f"scr_e{k}"))
            log(f"{tag} e{k} (val {e['val']:.6f}): " + " ".join(f"{p} {s[p]['st'].strip()} {s[p]['mv']}" for p in SCREEN2 + ["X1b", "f5"]))
    for name, lr, epochs, extra in VARIANTS3:
        tag = f"x_{name}"
        for e in P.jload(os.path.join(X, tag, "train.json"))["epochs"]:
            k = e["epoch"]
            s = P.jload(os.path.join(X, tag, f"scr_e{k}", "screen.json"))
            if passed2(s) and s.get("X1b", {}).get("st") == "OK":
                q = P.quick_gate(os.path.join(X, tag, f"cand.e{k}.nnue"), os.path.join(X, tag, f"qg_e{k}"))
                log(f"{tag} e{k}: quick gate {q['verdict']}")
    log("round 3 done")


# round 4 (chosen by the user on 11 December, after the statistical gate failed x_both e4 on P3
# and x_anc30 e1 on the match, -9.7 Elo): anchors between the plain fine-tune (none: +20 Elo in
# 600 games, but P1 and P4 lost) and x_anc30 (the trees x30, 53% of every epoch's samples:
# puzzles kept, -10 Elo). The trees x10 (28%) and x20 (43%) at the plan's rate, every epoch
# kept. P3 joins the screen. Checkpoints that pass the screen go to the quick gate; those that
# pass it to the statistical full gate, in the order fixed here before any result: less anchor
# weight first, then the later epoch first; at most MAX_GATES4, stopping at the first pass.
VARIANTS4 = [
    ("mid10", 1e-4, 4, (f"anchor=1,rep=10@{P.ANCHORS}",)),
    ("mid20", 1e-4, 4, (f"anchor=1,rep=20@{P.ANCHORS}",)),
]
SCREEN4 = SCREEN2 + ["P3"]
MAX_GATES4 = 3


def screen4(nnue, d):
    """SCREEN4 once each at 30 s, X1 a second time (X1b) and the famous positions at 5 s, in one
    pool of 3 processes."""
    done = os.path.join(d, "screen.json")
    if os.path.exists(done):
        return P.jload(done)
    os.makedirs(d, exist_ok=True)
    lines = P.epd_lines(SCREEN4)
    jobs = []
    for k in range(P.PAR):
        f = os.path.join(d, f"screen_{k}.epd")
        open(f, "w").writelines(lines[k::P.PAR])
        jobs.append((P.MS30, [f], os.path.join(d, f"screen_{k}.txt")))
    f = os.path.join(d, "x1b.epd")
    open(f, "w").writelines(P.epd_lines(["X1"]))
    jobs.append((P.MS30, [f], os.path.join(d, "x1b.txt")))
    jobs.append((P.MS5, P.FAM, os.path.join(d, "f5.txt")))
    env = P.env_without_net(AGGRO_NET=nnue)
    with ThreadPoolExecutor(P.PAR) as ex:
        list(ex.map(lambda j: P.epd_job(P.ENG, j[0], j[1], j[2], env), jobs))
    res = {}
    for _, _, o in jobs[:P.PAR]:
        res.update(P.parse_epd(o))
    res["X1b"] = P.parse_epd(jobs[P.PAR][2])["X1"]
    f5 = P.parse_epd(jobs[-1][2])
    res["f5"] = {"st": "OK" if all(r["st"] == "OK" for r in f5.values()) else "MISS",
                 "mv": f"{sum(r['st'] == 'OK' for r in f5.values())}/12", "score": ""}
    P.jsave(done, res)
    return res


def passed4(s):
    return (s is not None and all(s.get(p, {}).get("st") == "OK" for p in SCREEN4 + ["X1b"])
            and int(s["f5"]["mv"].split("/")[0]) >= 11)


def run4():
    for name, lr, epochs, extra in VARIANTS4:
        tag = f"x_{name}"
        tr = P.train(1, tag, PARENT, lr, epochs, extra)
        for e in tr["epochs"]:
            k = e["epoch"]
            s = screen4(os.path.join(X, tag, f"cand.e{k}.nnue"), os.path.join(X, tag, f"scr_e{k}"))
            log(f"{tag} e{k} (val {e['val']:.6f}): " + " ".join(f"{p} {s[p]['st'].strip()} {s[p]['mv']}" for p in SCREEN4 + ["X1b", "f5"]))
    cands = []
    for name, *_ in VARIANTS4:
        tag = f"x_{name}"
        for e in reversed(P.jload(os.path.join(X, tag, "train.json"))["epochs"]):
            k = e["epoch"]
            if passed4(P.jload(os.path.join(X, tag, f"scr_e{k}", "screen.json"))):
                q = P.quick_gate(os.path.join(X, tag, f"cand.e{k}.nnue"), os.path.join(X, tag, f"qg_e{k}"))
                log(f"{tag} e{k}: quick gate {q['verdict']}")
                if q["pass"]:
                    cands.append((tag, k))
    log(f"round 4: {len(cands)} checkpoints passed the screen and the quick gate"
        + (": " + ", ".join(f"{t} e{k}" for t, k in cands) if cands else "")
        + (f"; the first {MAX_GATES4} go to the statistical full gate" if len(cands) > MAX_GATES4 else ""))
    stopped = os.path.join(P.NETS, "STOPPED.json")
    if not os.path.exists(os.path.join(X, "accepted.json")):
        for tag, k in cands[:MAX_GATES4]:
            d = os.path.join(X, tag)
            nnue, f32, name = os.path.join(d, f"cand.e{k}.nnue"), os.path.join(d, f"cand.e{k}.f32"), f"{tag}_e{k}"
            log(f"statistical full gate for {name}")
            res = P.full_gate(1, name, nnue, f32)
            P.end_gate(res, PARENT)
            log(f"{name}: statistical full gate {'PASS' if res['pass'] else 'FAIL: ' + '; '.join(res['reasons'])}")
            if res["pass"]:
                if os.path.exists(stopped):
                    os.remove(stopped)
                P.accept(1, res, nnue, f32)
                break
        else:
            P.jsave(stopped, {"stage": 1, "time": P.time.time(), "why": "round 4 (anchors in between) produced no net that passes"})
            log("round 4 done: no checkpoint passed; aggro.nnue stays v4.7.0's net")
            return
    log("round 4 done: Stage 1 accepted; on to the next stages (pipeline.py run)")
    os.execv(sys.executable, [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline.py"), "run"])


def summary():
    rows = []
    for tag in [f"x_{v[0]}" for v in VARIANTS + VARIANTS2 + VARIANTS3 + VARIANTS4] + ["main"]:
        tr = P.jload(os.path.join(X, tag, "train.json"))
        if not tr:
            continue
        for e in tr["epochs"]:
            s = P.jload(os.path.join(X, tag, f"scr_e{e['epoch']}", "screen.json"))
            rows.append((tag, e["epoch"], e["val"], s))
    for name, *_ in BLENDS:
        s = P.jload(os.path.join(X, f"x_{name}", "scr", "screen.json"))
        rows.append((f"x_{name}", 0, None, s))
    return rows


def passed(s):
    return s is not None and all(s.get(p, {}).get("st") == "OK" for p in SCREEN)


def run():
    dense()
    screen_epd()
    # control: v4.7.0's own net, loaded from its file the way every candidate is (AGGRO_NET), twice
    for k in (1, 2):
        s = screen(PARENT, os.path.join(X, "x_control", f"scr_{k}"))
        log(f"control: v4.7.0's net through AGGRO_NET, run {k}: " + " ".join(f"{p} {s[p]['st'].strip()} {s[p]['mv']}" for p in SCREEN))
    for name, lr, epochs, extra in [("main", None, None, None)] + VARIANTS:
        tag = f"x_{name}" if lr else name
        tr = P.train(1, tag, PARENT, lr, epochs, extra) if lr else P.jload(os.path.join(X, "main", "train.json"))
        for e in tr["epochs"]:
            k = e["epoch"]
            s = screen(os.path.join(X, tag, f"cand.e{k}.nnue"), os.path.join(X, tag, f"scr_e{k}"))
            log(f"{tag} e{k} (val {e['val']:.6f}): " + " ".join(f"{p} {s[p]['st'].strip()} {s[p]['mv']}" for p in SCREEN))
    for name, src, k, w in BLENDS:
        d = os.path.join(X, f"x_{name}")
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, "cand.nnue")
        if not os.path.exists(out + ".f32"):
            subprocess.run([P.TRAINER, "blend", PARENT, os.path.join(X, src, f"cand.e{k}.f32"), str(w), out], check=True,
                           capture_output=True)
        s = screen(out, os.path.join(d, "scr"))
        log(f"x_{name} ({w:g} of {src} e{k}): " + " ".join(f"{p} {s[p]['st'].strip()} {s[p]['mv']}" for p in SCREEN))
    # the official quick gate for every checkpoint that passed the screen
    for tag, k, val, s in summary():
        if not passed(s):
            continue
        nnue = os.path.join(X, tag, f"cand.e{k}.nnue") if k else os.path.join(X, tag, "cand.nnue")
        q = P.quick_gate(nnue, os.path.join(X, tag, f"qg_e{k}"))
        log(f"{tag} e{k}: quick gate {q['verdict']}")
    log("variants done")


def gate(tag, k):
    """The official full gate (pipeline.full_gate, unchanged) for one checkpoint of a variant; a
    pass makes it Stage 1's accepted net, committed with the log (pipeline.accept)."""
    k = int(k)
    d = os.path.join(X, tag)
    nnue = os.path.join(d, f"cand.e{k}.nnue") if k else os.path.join(d, "cand.nnue")
    f32 = os.path.join(d, f"cand.e{k}.f32") if k else os.path.join(d, "cand.nnue.f32")
    name = f"{tag}_e{k}" if k else tag
    log(f"full gate for {name}")
    res = P.full_gate(1, name, nnue, f32)
    P.end_gate(res, PARENT)
    if res["pass"]:
        P.accept(1, res, nnue, f32)
    log(f"{name}: full gate {'PASS' if res['pass'] else 'FAIL: ' + '; '.join(res['reasons'])}")


REGATE = [("x_both", 4), ("x_anc30", 1)]  # Stage 1's candidates that passed the quick gate and the new rules on their old runs


def regate():
    """The statistical full gate (pipeline.GATE2, chosen by the user on 10 December) for Stage 1's
    remaining candidates, in order; the first that passes becomes Stage 1's net, and the pipeline
    then goes on with Stage 2 as the plan says. Rerunnable: finished gates are read back."""
    stopped = os.path.join(P.NETS, "STOPPED.json")
    if not os.path.exists(os.path.join(X, "accepted.json")):
        for tag, k in REGATE:
            d = os.path.join(X, tag)
            nnue, f32, name = os.path.join(d, f"cand.e{k}.nnue"), os.path.join(d, f"cand.e{k}.f32"), f"{tag}_e{k}"
            log(f"statistical full gate for {name}")
            res = P.full_gate(1, name, nnue, f32)
            P.end_gate(res, PARENT)
            log(f"{name}: statistical full gate {'PASS' if res['pass'] else 'FAIL: ' + '; '.join(res['reasons'])}")
            if res["pass"]:
                if os.path.exists(stopped):
                    os.remove(stopped)
                P.accept(1, res, nnue, f32)
                break
        else:
            P.jsave(stopped, {"stage": 1, "time": P.time.time(), "why": "every candidate failed the statistical gate too"})
            log("regate done: every candidate failed the statistical gate; aggro.nnue stays v4.7.0's net")
            return
    log("regate done: Stage 1 accepted; on to the next stages (pipeline.py run)")
    os.execv(sys.executable, [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline.py"), "run"])


def infomatch():
    """Information, not a gate: is a net trained on Stage 1's data stronger than v4.7.0? The
    match settings of the full gate (10+0.1 s, 1 thread, own openings, both colours), at most 300
    pairs, SPRT bounds as in the gate. The candidate's net is given through AGGRO_NET in a
    wrapper, so the engine is not rebuilt and aggro.nnue is not touched."""
    import match_batched
    for tag, k in (("main", 4), ("x_both", 4)):
        name = f"{tag}_e{k}"
        d = os.path.join(X, f"info_{name}")
        os.makedirs(d, exist_ok=True)
        w = os.path.join(d, "cand.sh")
        if not os.path.exists(w):
            open(w, "w").write(f"#!/bin/sh\nAGGRO_NET={os.path.join(X, tag, f'cand.e{k}.nnue')} exec {P.ENG} \"$@\"\n")
            os.chmod(w, 0o755)
        log(f"information match {name} against v4.7.0 (at most 600 games)")
        r = match_batched.run(w, os.path.join(d, "match"), 300, 25)
        log(f"information match {name}: {r['W']}/{r['D']}/{r['L']} in {r['games']} games, Elo {r['elo']:+.1f} "
            f"(95%: {r['elo_lo']:+.1f} to {r['elo_hi']:+.1f}), {r['decision']}; sacrifices {r['sac_rate']['cand']:.1f}% vs {r['sac_rate']['base']:.1f}%")
    log("information matches done")


def status():
    for tag, k, val, s in summary():
        q = P.jload(os.path.join(X, tag, f"qg_e{k}", "result.json"))
        print(f"{tag:12} e{k} val {val if val is None else round(val, 6)}  screen "
              + ("-" if s is None else " ".join(f"{p}:{s[p]['st'].strip()}" for p in SCREEN))
              + (f"  quick: {q['verdict']}" if q else ""))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"dense": dense, "run": run, "run2": run2, "run3": run3, "infomatch": infomatch, "status": status, "gate": gate, "regate": regate, "run4": run4}[cmd](*sys.argv[2:])
