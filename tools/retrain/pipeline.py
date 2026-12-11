#!/usr/bin/env python3
"""Resumable driver for the staged retraining of aggro.nnue (see TRAINING_LOG.md).

Every step writes its result to disk (nets/, data/) and is skipped when that result exists, so
after a container restart `pipeline.py run` carries on where it stopped; at most the step that
was running is repeated (a datagen game per thread, a training run, one EPD job, one match
batch). Runs one thing at a time: datagen and training use the 4 cores; every engine test runs
3 engine processes of 1 thread each and nothing else.

  pipeline.py run      Stage 0 extras (no-book EPD baseline, calibration match), then stages 1-6
  pipeline.py status   where it is
  pipeline.py report   rewrite the stage sections of TRAINING_LOG.md from the results

Exit codes of `run`: 0 all six stages accepted, 3 stopped on a failed stage (see
nets/STOPPED.json), anything else an error.
"""
import glob, hashlib, json, math, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_batched  # noqa: E402

NETS, DATA = os.path.join(ROOT, "nets"), os.path.join(ROOT, "data")
ENG = os.path.join(ROOT, "target", "release", "aggro_chess")
BASE_ENG = os.path.join(NETS, "s0", "aggro_chess")
BASE_NET = os.path.join(NETS, "s0", "aggro.nnue")
TRAINER = os.path.join(ROOT, "trainer", "target", "release", "aggro_trainer")
EPD_RUN = os.path.join(ROOT, "tools", "epd_run.py")
TESTS = os.path.join(ROOT, "tests")
NOBOOK = os.path.join(NETS, "nobook_cwd")  # engines run here: no ph-gambitbook.bin, so no Polyglot book
ANCHORS = os.path.join(NETS, "s0", "trees.bin")
STAGES = {1: 10_000_000, 2: 15_000_000, 3: 25_000_000, 4: 50_000_000, 5: 50_000_000, 6: 50_000_000}
NODES, GEN_THREADS, TRAIN_THREADS, PAR = 3000, 4, 4, 3
LR, WDL, EPOCHS = 1e-4, 0.3, 4
CAL_PAIRS = 150  # baseline self-match: calibration only (300 games)
MS30, MS5 = 30000, 5000
MATCH_PAIRS, MATCH_BATCH = 1500, 25
# RETRAIN_TEST=1: a rehearsal of the whole procedure on tiny numbers, in a copy of the repository
TEST = os.environ.get("RETRAIN_TEST") == "1"
if TEST:
    STAGES = {1: 40_000, 2: 30_000}
    NODES, MS30, MS5, CAL_PAIRS, MATCH_PAIRS, MATCH_BATCH = 1000, 600, 200, 2, 4, 2
    LR = 1e-3


# ---------------------------------------------------------------- utilities

def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z {msg}"
    print(line, flush=True)
    with open(os.path.join(NETS, "pipeline.log"), "a") as f:
        f.write(line + "\n")


def jload(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else default


def jsave(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(p + ".tmp", p)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def env_without_net(**extra):
    e = {k: v for k, v in os.environ.items() if not k.startswith("AGGRO_")}
    e.update(extra)
    return e


def run_cmd(cmd, logfile, env=None, cwd=ROOT):
    t0 = time.time()
    with open(logfile, "w") as lf:
        r = subprocess.run(cmd, cwd=cwd, env=env or env_without_net(), stdout=lf, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0


def build():
    rc, secs = run_cmd(["cargo", "build", "--release"], os.path.join(NETS, "build.log"))
    if rc != 0:
        raise RuntimeError("cargo build --release failed, see nets/build.log")


def install_net(src):
    """Make `src` the working tree's aggro.nnue and rebuild the engine."""
    dst = os.path.join(ROOT, "aggro.nnue")
    if not os.path.exists(dst) or sha(dst) != sha(src):
        shutil.copyfile(src, dst + ".tmp")  # copyfile, not copy2: a new mtime, so cargo rebuilds
        os.replace(dst + ".tmp", dst)
    build()
    # the build must carry this net: its evaluation of a few positions equals AGGRO_NET's
    fens = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3\n8/3P3k/n2K3p/2p3n1/1b4N1/2p1p1P1/8/3B4 w - - 0 1\n"
    a = subprocess.run([ENG, "evalfen"], input=fens, capture_output=True, text=True, env=env_without_net()).stdout
    b = subprocess.run([ENG, "evalfen"], input=fens, capture_output=True, text=True, env=env_without_net(AGGRO_NET=src)).stdout
    if a != b or not a.strip():
        raise RuntimeError(f"built engine does not evaluate like {src}")


def parent_of(n):
    """(quantised, float or None) of the net stage n starts from."""
    if n == 1:
        return BASE_NET, None
    a = os.path.join(NETS, f"s{n - 1}", "accepted")
    return a + ".nnue", a + ".f32"


def last_accepted_net():
    for n in sorted(STAGES, reverse=True):
        p = os.path.join(NETS, f"s{n}", "accepted.nnue")
        if os.path.exists(p):
            return p
    return BASE_NET


# ---------------------------------------------------------------- EPD runs

def epd_job(engine, ms, files, out, env):
    """One tools/epd_run.py run (unchanged script), from the no-book directory. Skipped if done."""
    if os.path.exists(out) and re.search(r"^solved \d+/\d+", open(out).read(), re.M):
        return out
    os.makedirs(NOBOOK, exist_ok=True)
    with open(out + ".tmp", "w") as f:
        r = subprocess.run([sys.executable, EPD_RUN, engine, str(ms)] + files, cwd=NOBOOK, env=env,
                           stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"epd_run failed: {out}")
    os.replace(out + ".tmp", out)
    return out


def parse_epd(path):
    res = {}
    for l in open(path):
        m = re.match(r"(OK  |MISS|----) (\S+)\s+(\S+)\s+(?:want \S+\s+)?(.*)$", l.rstrip("\n"))
        if not m:
            continue
        st, pid, mv, rest = m.groups()
        if st == "----":  # "(c2 text) <score> <c0>"
            sc = re.match(r"\(.*?\)\s+((?:cp|mate) -?\d+)", rest)
        else:  # "<score> <c0>", the score empty for a book move
            sc = re.match(r"((?:cp|mate) -?\d+)", rest)
        res[pid] = {"st": st.strip(), "mv": mv, "score": sc.group(1) if sc else ""}
    return res


PUZ = [os.path.join(TESTS, "puzzles.epd"), os.path.join(TESTS, "puzzles_extra.epd")]
FAM = [os.path.join(TESTS, "famous.epd")]
FULL_JOBS = [(f"s{i}", MS30, PUZ) for i in range(1, 9)] + [("f30", MS30, FAM), ("f5", MS5, FAM)]


def epd_full(engine, d, env):
    os.makedirs(d, exist_ok=True)
    with ThreadPoolExecutor(PAR) as ex:
        list(ex.map(lambda j: epd_job(engine, j[1], j[2], os.path.join(d, j[0] + ".txt"), env), FULL_JOBS))
    return epd_tables(d)


def epd_full_pair(d_cand, d_base):
    """The candidate (built in) and v4.7.0 side by side in one pool of 3 processes, jobs alternating,
    so that both are measured under the same conditions. A restart can put the container on a
    host of a different speed, and the 30 s studies follow the speed (Stage 0 found X3 at 0/8 on
    one host and 8/8 on the next), so the bar for a candidate is v4.7.0 measured in the same gate."""
    os.makedirs(d_cand, exist_ok=True)
    os.makedirs(d_base, exist_ok=True)
    jobs = []
    for name, ms, files in FULL_JOBS:
        jobs.append((ENG, ms, files, os.path.join(d_cand, name + ".txt"), env_without_net()))
        jobs.append((BASE_ENG, ms, files, os.path.join(d_base, name + ".txt"), env_without_net()))
    with ThreadPoolExecutor(PAR) as ex:
        list(ex.map(lambda j: epd_job(*j), jobs))
    return epd_tables(d_cand), epd_tables(d_base)


def epd_tables(d):
    studies, f30, f5 = {}, {}, {}
    for i in range(1, 9):
        for pid, r in parse_epd(os.path.join(d, f"s{i}.txt")).items():
            studies.setdefault(pid, []).append(r)
    f30 = parse_epd(os.path.join(d, "f30.txt"))
    f5 = parse_epd(os.path.join(d, "f5.txt"))
    return {"studies": studies, "f30": f30, "f5": f5}


def solved(lst):
    return sum(r["st"] == "OK" for r in lst)


def baseline_tables():
    return epd_tables(os.path.join(NETS, "s0", "gate_nobook", "epd"))


def baseline_dirs():
    """Every complete no-book measurement of v4.7.0: Stage 0's and the one in each full gate
    (8 study runs in the gates of the plan's wording, 24 in the statistical gate)."""
    ds = [os.path.join(NETS, "s0", "gate_nobook", "epd")] + sorted(glob.glob(os.path.join(NETS, "s*", "fg_*", "epd_base")))
    ds = [d for d in ds if all(os.path.exists(os.path.join(d, j[0] + ".txt")) for j in FULL_JOBS)]
    ds2 = sorted(glob.glob(os.path.join(NETS, "s*", "fg2_*", "epd_base")))
    return ds + [d for d in ds2 if all(os.path.exists(os.path.join(d, j[0] + ".txt")) for j in FULL_JOBS2)]


def must_solve():
    """Positions v4.7.0 solves every time: studies solved in every 30 s run and famous positions
    solved in every 30 s run, over all its no-book measurements so far."""
    study_runs, fam_runs = {}, {}
    for f in sorted(glob.glob(os.path.join(NETS, "s0", "nobook", "f30*.txt"))):
        for pid, r in parse_epd(f).items():
            fam_runs.setdefault(pid, []).append(r)
    for d in baseline_dirs():
        t = epd_tables2(d)
        for pid, l in t["studies"].items():
            study_runs.setdefault(pid, []).extend(l)
        for pid, l in t["f30"].items():
            fam_runs.setdefault(pid, []).extend(l)
    st = [p for p, l in study_runs.items() if l[0]["st"] != "----" and solved(l) == len(l)]
    fam = [p for p, l in fam_runs.items() if solved(l) == len(l)]
    # v4.7.0's reruns in quick gates (below) of positions a checkpoint missed
    for f in glob.glob(os.path.join(NETS, "s*", "*", "qg_e*", "base_check.txt")):
        missed = [p for p, r in parse_epd(f).items() if r["st"] != "OK"]
        st, fam = [p for p in st if p not in missed], [p for p in fam if p not in missed]
    return st + fam


# ---------------------------------------------------------------- the full gate's puzzle checks, version 2
# Chosen by the user on 10 December (TRAINING_LOG.md, "The statistical gate"), after v4.7.0 measured
# against itself failed the 8-run checks about three times in four: more runs, the candidate and
# v4.7.0 side by side, and a position fails only when the candidate solves it fewer times than
# chance explains. Tests, match, sacrifice rate, scale, bench and the quick gate are unchanged.
GATE2 = True
STUDY_RUNS, FAM_RUNS, ALPHA = 24, 12, 0.02
if TEST:
    STUDY_RUNS, FAM_RUNS = 4, 2
FULL_JOBS2 = ([(f"s{i}", MS30, PUZ) for i in range(1, STUDY_RUNS + 1)]
              + [(f"f30_{i}", MS30, FAM) for i in range(1, FAM_RUNS + 1)]
              + [(f"f5_{i}", MS5, FAM) for i in range(1, FAM_RUNS + 1)])


def fg_dir(n, name):
    return os.path.join(NETS, f"s{n}", ("fg2_" if GATE2 else "fg_") + name)


def epd_full_pair2(d_cand, d_base):
    """FULL_JOBS2 for the candidate (built in) and v4.7.0, side by side in one pool of 3 processes:
    rounds of one study run each, with a famous run at 30 s and one at 5 s every other round, so
    every position's runs spread over the whole gate; who goes first alternates by round."""
    os.makedirs(d_cand, exist_ok=True)
    os.makedirs(d_base, exist_ok=True)
    studies = [j for j in FULL_JOBS2 if j[0].startswith("s")]
    fams = list(zip([j for j in FULL_JOBS2 if j[0].startswith("f30_")], [j for j in FULL_JOBS2 if j[0].startswith("f5_")]))
    every = max(1, len(studies) // max(1, len(fams)))
    jobs, used = [], 0
    for r, sj in enumerate(studies):
        group = [sj]
        if (r + 1) % every == 0 and used < len(fams):
            group += list(fams[used])
            used += 1
        for name, ms, files in group:
            pair = [(ENG, ms, files, os.path.join(d_cand, name + ".txt"), env_without_net()),
                    (BASE_ENG, ms, files, os.path.join(d_base, name + ".txt"), env_without_net())]
            jobs += pair if r % 2 == 0 else pair[::-1]
    for f30, f5 in fams[used:]:
        for name, ms, files in (f30, f5):
            jobs += [(ENG, ms, files, os.path.join(d_cand, name + ".txt"), env_without_net()),
                     (BASE_ENG, ms, files, os.path.join(d_base, name + ".txt"), env_without_net())]
    with ThreadPoolExecutor(PAR) as ex:
        list(ex.map(lambda j: epd_job(*j), jobs))
    return epd_tables2(d_cand), epd_tables2(d_base)


def epd_tables2(d):
    """Every finished run in a gate directory, old (s1-s8, f30, f5) or new (s1-s24, f30_k, f5_k):
    {"studies"|"f30"|"f5": {pid: [run, ...]}}, runs in the order they were numbered."""
    t = {"studies": {}, "f30": {}, "f5": {}}

    def kind(b):
        m = re.fullmatch(r"(s|f30|f5)_?(\d*)", b)
        return (None, 0) if not m else ({"s": "studies"}.get(m.group(1), m.group(1)), int(m.group(2) or 0))
    files = sorted((kind(os.path.basename(f)[:-4]), f) for f in glob.glob(os.path.join(d, "*.txt")))
    for (key, _), f in files:
        if key is None or not re.search(r"^solved \d+/\d+", open(f).read(), re.M):
            continue
        for pid, r in parse_epd(f).items():
            t[key].setdefault(pid, []).append(r)
    return t


def run_ok(r):
    """A run that counts: the right move, or for Penrose (no move asked) a draw verdict, a score
    within 50 cp of 0."""
    if r["st"] == "----":
        return bool(re.fullmatch(r"cp -?\d+", r["score"])) and abs(int(r["score"].split()[1])) <= 50
    return r["st"] == "OK"


def v47_history(exclude=None):
    """v4.7.0's runs on this machine, {(seconds, pid): [run, ...]}: its side of every full gate,
    the Stage 0 no-book runs and its reruns in quick gates. `exclude`: a gate's directory to leave
    out (the gate being judged, which is counted on its own)."""
    h = {}
    dirs = [os.path.join(NETS, "s0", "gate_nobook", "epd")] + glob.glob(os.path.join(NETS, "s*", "fg*_*", "epd_base"))
    for d in dirs:
        if exclude and os.path.abspath(d) == os.path.abspath(exclude):
            continue
        t = epd_tables2(d)
        for key, secs in (("studies", 30), ("f30", 30), ("f5", 5)):
            for pid, runs in t[key].items():
                h.setdefault((secs, pid), []).extend(runs)
    for secs in (30, 5):
        for f in sorted(glob.glob(os.path.join(NETS, "s0", "nobook", f"f{secs}*.txt"))):
            for pid, r in parse_epd(f).items():
                h.setdefault((secs, pid), []).append(r)
    for f in glob.glob(os.path.join(NETS, "s*", "*", "qg_e*", "base_check.txt")):
        for pid, r in parse_epd(f).items():
            h.setdefault((30, pid), []).append(r)
    return h


def _hyp(k, total, good, drawn):
    if k < max(0, good - (total - drawn)) or k > min(drawn, good):
        return 0.0
    return math.comb(good, k) * math.comb(total - good, drawn - k) / math.comb(total, drawn)


def p_fewer(c, nc, b, nb):
    """One-sided Fisher exact test: if the candidate and v4.7.0 solved a position at the same rate,
    the probability that the candidate (c of nc runs) would have solved it this few times or fewer,
    given that c + b of the nc + nb runs were solved."""
    return min(1.0, sum(_hyp(k, nc + nb, c + b, nc) for k in range(0, c + 1)))


def p_fewer_total(rows):
    """The same for a total, position by position (an exact stratified test): rows of (c, nc, b, nb);
    the probability, if every position were solved at the same rate by both, of a candidate total
    this low or lower, given each position's c + b."""
    dist = [1.0]
    for c, nc, b, nb in rows:
        pm = [_hyp(k, nc + nb, c + b, nc) for k in range(nc + 1)]
        new = [0.0] * (len(dist) + nc)
        for i, x in enumerate(dist):
            if x:
                for k, y in enumerate(pm):
                    new[i + k] += x * y
        dist = new
    return min(1.0, sum(dist[: sum(r[0] for r in rows) + 1]))


GATE2_KEYS = (("studies", 30, "studies"), ("f30", 30, "famous at 30 s"), ("f5", 5, "famous at 5 s"))


def judge2(tc, tb, hist, nstudy=None, nfam=None):
    """The puzzle checks of the full gate, version 2. tc, tb: epd_tables2 of the candidate and of
    v4.7.0 in the same gate; hist: v4.7.0's runs elsewhere on this machine (v47_history), used for
    a position it has never missed there or in this gate. Returns (rows, totals, reasons).
      - each position (study, Penrose's draw verdict, famous at 30 s, famous at 5 s) fails if
        p_fewer < ALPHA;
      - each total (studies, famous at 30 s, famous at 5 s) fails if p_fewer_total < ALPHA, against
        v4.7.0 in the same gate;
      - a position run fewer times than asked fails (an incomplete measurement)."""
    want = {"studies": nstudy or STUDY_RUNS, "f30": nfam or FAM_RUNS, "f5": nfam or FAM_RUNS}
    rows, totals, reasons = [], {}, []
    for key, secs, label in GATE2_KEYS:
        trows = []
        for pid, bl in tb[key].items():
            cl = tc[key].get(pid, [])
            c, nc, b, nb = sum(map(run_ok, cl)), len(cl), sum(map(run_ok, bl)), len(bl)
            h = hist.get((secs, pid), [])
            never = b == nb and nb > 0 and len(h) > 0 and all(map(run_ok, h))
            rb, rnb = (b + len(h), nb + len(h)) if never else (b, nb)
            p = p_fewer(c, nc, rb, rnb)
            fort = bl[0]["st"] == "----"
            ok = p >= ALPHA and nc == want[key]
            miss = {}
            for r in cl:
                if not run_ok(r):
                    m = r["score"] if fort else r["mv"]
                    miss[m] = miss.get(m, 0) + 1
            rows.append({"key": key, "pid": pid, "fortress": fort, "c": c, "nc": nc, "b": b, "nb": nb,
                         "hist": len(h) if never else 0, "p": p, "ok": ok, "misses": miss})
            if not ok:
                what = "a draw verdict" if fort else "solved"
                ref = f"v4.7.0 {b}/{nb}" + (f", and {len(h)}/{len(h)} in its earlier runs here" if never else "")
                reasons.append(f"{label}: {pid} {what} {c}/{nc} ({ref}; p = {p:.4f})" if nc == want[key]
                               else f"{label}: {pid} measured {nc} times, not {want[key]}")
            if not fort:
                trows.append((c, nc, b, nb))
        p = p_fewer_total(trows)
        tot = {"c": sum(r[0] for r in trows), "b": sum(r[2] for r in trows), "n": sum(r[1] for r in trows),
               "nb": sum(r[3] for r in trows), "p": p, "ok": p >= ALPHA}
        totals[key] = tot
        if not tot["ok"]:
            reasons.append(f"{label} total {tot['c']}/{tot['n']} (v4.7.0 {tot['b']}/{tot['nb']}; p = {p:.4f})")
    return rows, totals, reasons


def selfcheck2(tb):
    """Not part of the gate: v4.7.0's odd-numbered runs judged against its even-numbered ones with
    the same rules (half the runs, no history). A check that the gate passes v4.7.0 against itself."""
    odd = {k: {p: l[0::2] for p, l in v.items()} for k, v in tb.items()}
    even = {k: {p: l[1::2] for p, l in v.items()} for k, v in tb.items()}
    _, totals, reasons = judge2(odd, even, {}, nstudy=(STUDY_RUNS + 1) // 2, nfam=(FAM_RUNS + 1) // 2)
    return {"pass": not reasons, "reasons": reasons, "totals": totals}


def epd_lines(pids):
    """The EPD lines of the given positions, from the gate files."""
    out = []
    for f in PUZ + FAM:
        for l in open(f):
            m = re.search(r'id "([^"]+)";', l)
            if m and m.group(1) in pids:
                out.append(l if l.endswith("\n") else l + "\n")
    return out


# ---------------------------------------------------------------- Stage 0 extras

def stage0_extras():
    d = os.path.join(NETS, "s0", "gate_nobook", "epd")
    if not os.path.exists(os.path.join(NETS, "s0", "gate_nobook", "done.json")):
        log("stage 0: baseline EPD gate without the Polyglot book")
        epd_full(BASE_ENG, d, env_without_net())
        jsave(os.path.join(NETS, "s0", "gate_nobook", "done.json"), {"time": time.time()})
    cal = os.path.join(NETS, "s0", "match_cal")
    if not os.path.exists(os.path.join(cal, "result.json")):
        log(f"stage 0: calibration self-match, v4.7.0 against itself, {2 * CAL_PAIRS} games")
        r = match_batched.run(BASE_ENG, cal, CAL_PAIRS, MATCH_BATCH)
        log(f"stage 0: calibration match {r['W']}/{r['D']}/{r['L']}, Elo {r['elo']:+.1f} +/- {r['elo_err']:.1f}")


# ---------------------------------------------------------------- datagen and replay

def gen_files(n):
    return sorted(glob.glob(os.path.join(DATA, f"s{n}", "gen_*.bin")))


def count_records(files, fix=False):
    total = 0
    for f in files:
        sz = os.path.getsize(f)
        if fix and sz % 32:
            with open(f, "r+b") as h:  # a record cut off by a kill
                h.truncate(sz - sz % 32)
            sz -= sz % 32
        total += sz // 32
    return total


def datagen(n):
    d = os.path.join(DATA, f"s{n}")
    done = os.path.join(d, "gen.json")
    if os.path.exists(done):
        return jload(done)
    os.makedirs(d, exist_ok=True)
    target = STAGES[n]
    parent = parent_of(n)[0]
    segs_p = os.path.join(d, "segments.json")
    segs = jload(segs_p, [])
    for s_ in segs:
        if "secs" not in s_:  # interrupted by a restart: it ran until the files were last written
            last_write = max((os.path.getmtime(f) for f in gen_files(n)), default=s_["started"])
            s_.update(secs=max(0.0, last_write - s_["started"]), rc="interrupted")
            log_p = os.path.join(d, f"datagen_{segs.index(s_)}.log")
            lines = [l for l in open(log_p)] if os.path.exists(log_p) else []
            s_["last"] = ([l.strip() for l in lines if "pos/s" in l] or [""])[-1]
    jsave(segs_p, segs)
    while True:
        have = count_records(gen_files(n), fix=True)
        if have >= target:
            break
        seed = 20261209 * 1000 + n * 100 + len(segs)  # fresh for every stage and every resume
        k = len(segs)
        log(f"stage {n}: datagen segment {k}, {target - have} more positions, seed {seed}, {NODES} nodes, parent {os.path.relpath(parent, ROOT)}")
        segs.append({"seed": seed, "start": have, "remaining": target - have, "started": time.time()})
        jsave(segs_p, segs)
        rc, secs = run_cmd([ENG, "datagen", os.path.join(d, "gen"), str(GEN_THREADS), str(target - have), str(NODES), str(seed)],
                           os.path.join(d, f"datagen_{k}.log"), env=env_without_net(AGGRO_NET=parent))
        last = [l for l in open(os.path.join(d, f"datagen_{k}.log")) if "pos/s" in l]
        segs[-1].update(rc=rc, secs=secs, last=last[-1].strip() if last else "")
        jsave(segs_p, segs)
        if rc != 0:
            raise RuntimeError(f"datagen exited {rc}")
    # games: the last progress line of each segment (games finishing after it are not counted, at
    # most one per thread)
    games = 0
    for s in segs:
        m = re.match(r"(\d+) positions, (\d+) games", s.get("last", ""))
        games += int(m.group(2)) if m else 0
    res = {"positions": count_records(gen_files(n)), "games_reported": games, "seeds": [s["seed"] for s in segs],
           "segments": len(segs), "secs": sum(s.get("secs", 0) for s in segs), "nodes": NODES, "threads": GEN_THREADS,
           "parent": os.path.relpath(parent, ROOT), "files": [os.path.relpath(f, ROOT) for f in gen_files(n)]}
    jsave(done, res)
    log(f"stage {n}: datagen done, {res['positions']} positions, ~{games} games, {res['secs'] / 3600:.1f} h")
    return res


def replay(n):
    d = os.path.join(DATA, f"s{n}")
    done = os.path.join(d, "replay.json")
    if os.path.exists(done):
        return jload(done)
    import numpy as np
    earlier = [f for k in range(1, n) for f in gen_files(k)]
    sizes = [os.path.getsize(f) // 32 for f in earlier]
    total = sum(sizes)
    new = count_records(gen_files(n))
    want = min(new, total)
    out = os.path.join(d, "replay.bin")
    seed = 7000 + n
    if want:
        log(f"stage {n}: replay, {want} of {total} earlier positions, seed {seed}")
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(total, size=want, replace=False))
        with open(out + ".tmp", "wb") as o:
            start = 0
            for f, sz in zip(earlier, sizes):
                lo, hi = np.searchsorted(idx, [start, start + sz])
                if hi > lo:
                    mm = np.memmap(f, dtype=np.uint8, mode="r", shape=(sz, 32))
                    local = idx[lo:hi] - start
                    for c in range(0, len(local), 5_000_000):
                        o.write(np.ascontiguousarray(mm[local[c:c + 5_000_000]]).tobytes())
                    del mm
                start += sz
        os.replace(out + ".tmp", out)
    res = {"positions": want, "from": total, "seed": seed, "file": os.path.relpath(out, ROOT) if want else None}
    jsave(done, res)
    return res


# ---------------------------------------------------------------- training

def train(n, tag, start_net, lr, epochs, extra=()):
    d = os.path.join(NETS, f"s{n}", tag)
    done = os.path.join(d, "train.json")
    if os.path.exists(done):
        return jload(done)
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "cand*")):
        os.remove(f)
    inputs = gen_files(n) + ([os.path.join(DATA, f"s{n}", "replay.bin")] if jload(os.path.join(DATA, f"s{n}", "replay.json"))["positions"] else [])
    cmd = [TRAINER, "train", os.path.join(d, "cand.nnue"), str(epochs), str(lr), str(WDL), start_net] + inputs + list(extra)
    log(f"stage {n}: training '{tag}': lr {lr}, {epochs} epochs, from {os.path.relpath(start_net, ROOT)}" + (f", {' '.join(extra)}" if extra else ""))
    rc, secs = run_cmd(cmd, os.path.join(d, "train.log"), env=env_without_net(THREADS=str(TRAIN_THREADS), KEEP_EPOCHS="1"))
    if rc != 0:
        raise RuntimeError(f"trainer exited {rc}, see {d}/train.log")
    ep = []
    for l in open(os.path.join(d, "train.log")):
        m = re.match(r"epoch\s+(\d+)\s+train ([\d.]+)\s+val ([\d.]+)\s+(\d+)s", l)
        if m:
            ep.append({"epoch": int(m.group(1)), "train": float(m.group(2)), "val": float(m.group(3)), "secs": int(m.group(4))})
    if len(ep) != epochs:
        raise RuntimeError("trainer log is missing epochs")
    positions = [l.strip() for l in open(os.path.join(d, "train.log")) if re.match(r"^\d+ positions$", l.strip())]
    res = {"tag": tag, "cmd": " ".join(os.path.relpath(c, ROOT) if c.startswith(ROOT) else c for c in cmd), "lr": lr,
           "epochs": ep, "secs": secs, "positions": positions[0] if positions else "", "start": os.path.relpath(start_net, ROOT)}
    jsave(done, res)
    return res


# ---------------------------------------------------------------- quick gate

def cargo_test(logfile, env):
    rc, secs = run_cmd(["cargo", "test", "--release"], logfile, env=env)
    txt = open(logfile).read()
    failed = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", txt, re.M)))
    results = re.findall(r"^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored", txt, re.M)
    return {"ok": rc == 0 and not failed, "rc": rc, "failed": failed, "results": results, "secs": round(secs)}


def quick_gate(ckpt, qdir):
    done = os.path.join(qdir, "result.json")
    if os.path.exists(done):
        return jload(done)
    os.makedirs(qdir, exist_ok=True)
    env = env_without_net(AGGRO_NET=ckpt)
    tests = jload(os.path.join(qdir, "tests.json"))
    if tests is None:
        tests = cargo_test(os.path.join(qdir, "tests.log"), env)
        jsave(os.path.join(qdir, "tests.json"), tests)
    jobs = [("q_puzzles", PUZ[:1]), ("q_extra", PUZ[1:]), ("q_famous", FAM)]
    with ThreadPoolExecutor(PAR) as ex:
        list(ex.map(lambda j: epd_job(ENG, MS30, j[1], os.path.join(qdir, j[0] + ".txt"), env), jobs))
    res = {}
    for j, _ in jobs:
        res.update(parse_epd(os.path.join(qdir, j + ".txt")))
    must = must_solve()
    misses = [p for p in must if res.get(p, {}).get("st") != "OK"]
    base_missed = []
    if misses and tests["ok"]:
        # is it the net or the host? v4.7.0 on the same positions, here and now (3 processes, 1 thread each)
        bc = os.path.join(qdir, "base_check.txt")
        if not (os.path.exists(bc) and re.search(r"^solved \d+/\d+", open(bc).read(), re.M)):
            lines = epd_lines(misses)
            parts = [lines[k::PAR] for k in range(PAR) if lines[k::PAR]]
            files = []
            for k, part in enumerate(parts):
                f = os.path.join(qdir, f"base_check_{k}.epd")
                open(f, "w").writelines(part)
                files.append(f)
            with ThreadPoolExecutor(PAR) as ex:
                outs = list(ex.map(lambda k: epd_job(BASE_ENG, MS30, [files[k]], os.path.join(qdir, f"base_check_{k}.txt"), env_without_net()),
                                   range(len(files))))
            with open(bc + ".tmp", "w") as f:
                for o in outs:
                    f.write("".join(l for l in open(o) if not l.startswith("solved ")))
                f.write(f"solved {sum(r['st'] == 'OK' for o in outs for r in parse_epd(o).values())}/{len(lines)}\n")
            os.replace(bc + ".tmp", bc)
        base_missed = [p for p, r in parse_epd(bc).items() if r["st"] != "OK"]
        misses = [p for p in misses if p not in base_missed]
    retries = {}
    verdict = "pass"
    if not tests["ok"]:
        verdict = "fail: tests " + ", ".join(tests["failed"] or ["(cargo test failed)"])
    elif len(misses) >= 2:
        verdict = "fail: missed " + ", ".join(misses)
    elif len(misses) == 1:
        p = misses[0]
        src = [f for f in PUZ + FAM if re.search(rf'id "{re.escape(p)}";', open(f).read())][0]
        line = [l for l in open(src) if f'id "{p}";' in l][0]
        one = os.path.join(qdir, f"retry_{p}.epd")
        open(one, "w").write(line)
        with ThreadPoolExecutor(2) as ex:
            outs = list(ex.map(lambda k: epd_job(ENG, MS30, [one], os.path.join(qdir, f"retry_{p}_{k}.txt"), env), (1, 2)))
        retries = {p: [parse_epd(o)[p] for o in outs]}
        verdict = f"pass (warning: {p} missed once, solved in both reruns)" if all(r["st"] == "OK" for r in retries[p]) \
            else f"fail: {p} missed and missed again in a rerun"
    out = {"ckpt": os.path.relpath(ckpt, ROOT), "tests": tests, "positions": res, "misses": misses, "retries": retries,
           "base_missed": base_missed, "verdict": verdict, "pass": verdict.startswith("pass")}
    jsave(done, out)
    log(f"quick gate {os.path.relpath(ckpt, ROOT)}: {verdict}")
    return out


def quick_gates(n, tag, tr):
    """Quick gate on every epoch's checkpoint, in order; stop after two failures in a row."""
    d = os.path.join(NETS, f"s{n}", tag)
    results, fails = [], 0
    for e in tr["epochs"]:
        k = e["epoch"]
        q = quick_gate(os.path.join(d, f"cand.e{k}.nnue"), os.path.join(d, f"qg_e{k}"))
        results.append((k, e["val"], q["pass"]))
        fails = 0 if q["pass"] else fails + 1
        if fails >= 2:
            log(f"stage {n} {tag}: two checkpoints in a row failed the quick gate, stopping there")
            break
    return results


def choose(results, before=None):
    ok = [(val, k) for k, val, p in results if p and (before is None or k < before)]
    return min(ok)[1] if ok else None  # lowest val loss, ties to the earlier epoch


# ---------------------------------------------------------------- full gate

def old_puzzle_checks(g, reasons, checks):
    """The full gate's puzzle checks as the plan wrote them (8 study runs, 1 famous run per limit),
    used until 10 December; kept so that the gates run with them can be read and rerun."""
    tb, base = epd_full_pair(os.path.join(g, "epd"), os.path.join(g, "epd_base"))
    rows, tot, btot = [], 0, 0
    for pid, bl in base["studies"].items():
        cl = tb["studies"].get(pid, [])
        if bl[0]["st"] == "----":
            # the draw verdict: a score within 50 cp of 0; the candidate needs it in as many runs as
            # v4.7.0 in the same gate (all 8 on every host so far)
            def draws(lst):
                return sum(1 for r in lst if re.fullmatch(r"cp -?\d+", r["score"]) and abs(int(r["score"].split()[1])) <= 50)
            scores = [r["score"] for r in cl]
            ok = len(cl) == 8 and draws(cl) >= draws(bl)
            rows.append({"pid": pid, "fortress": True, "scores": scores, "base_scores": [r["score"] for r in bl],
                         "draws": draws(cl), "base_draws": draws(bl), "ok": ok})
            if not ok:
                reasons.append(f"{pid} (Penrose) scored as a draw in {draws(cl)}/8 runs (v4.7.0 {draws(bl)}/8): {' '.join(scores)}")
            continue
        c, b = solved(cl), solved(bl)
        tot += c
        btot += b
        ok = c >= b - 1 and not (b == 8 and c < 7)
        rows.append({"pid": pid, "solved": c, "base": b, "runs": [f"{r['mv']} {r['score']}".strip() for r in cl], "ok": ok})
        if not ok:
            reasons.append(f"{pid} {c}/8 (baseline {b}/8)")
    if tot < btot:
        reasons.append(f"studies total {tot} < baseline {btot}")
    checks["studies"] = {"rows": rows, "total": tot, "base_total": btot}
    for key in ("f30", "f5"):
        c = sum(r["st"] == "OK" for r in tb[key].values())
        b = sum(r["st"] == "OK" for r in base[key].values())
        checks[key] = {"solved": c, "base": b, "runs": {p: f"{r['st']} {r['mv']} {r['score']}".strip() for p, r in tb[key].items()}}
        if c < b:
            reasons.append(f"famous at {key[1:]} s: {c} < baseline {b}")


def full_gate(n, name, cand_nnue, cand_f32):
    g = fg_dir(n, name)
    done = os.path.join(g, "result.json")
    if os.path.exists(done):
        return jload(done)
    os.makedirs(g, exist_ok=True)
    jsave(os.path.join(NETS, "fullgate_active.json"), {"stage": n, "name": name, "nnue": cand_nnue, "f32": cand_f32})
    log(f"stage {n}: full gate '{name}' ({os.path.relpath(cand_nnue, ROOT)})")
    install_net(cand_nnue)
    env = env_without_net()
    reasons, checks = [], {}

    # 1. tests (the baseline has no failing test, so any failure fails)
    for kind, extra in (("fast", {}), ("slow", {"AGGRO_SLOW_TESTS": "1"})):
        p = os.path.join(g, f"tests_{kind}.json")
        t = jload(p)
        if t is None:
            t = cargo_test(os.path.join(g, f"tests_{kind}.log"), env_without_net(**extra))
            jsave(p, t)
        checks[f"tests_{kind}"] = t
        if not t["ok"]:
            # does v4.7.0's net fail the same tests here and now (a time-limited test on a slow host)?
            bp = os.path.join(g, f"tests_{kind}_base.json")
            bt = jload(bp)
            if bt is None:
                bt = cargo_test(os.path.join(g, f"tests_{kind}_base.log"), env_without_net(AGGRO_NET=BASE_NET, **extra))
                jsave(bp, bt)
            checks[f"tests_{kind}_base"] = bt
            added = [x for x in t["failed"] if x not in bt["failed"]] or ([] if t["failed"] or not bt["ok"] else ["cargo test error"])
            if added:
                reasons.append(f"{kind} tests failed: {', '.join(added)}")

    # 2-3. studies and famous (no Polyglot book, as the baseline)
    if GATE2:
        tc, tb2 = epd_full_pair2(os.path.join(g, "epd"), os.path.join(g, "epd_base"))
        rows, totals, rs = judge2(tc, tb2, v47_history(exclude=os.path.join(g, "epd_base")))
        reasons += rs
        checks["puzzles2"] = {"rows": rows, "totals": totals, "alpha": ALPHA, "study_runs": STUDY_RUNS, "fam_runs": FAM_RUNS}
        checks["selfcheck"] = selfcheck2(tb2)
    else:
        old_puzzle_checks(g, reasons, checks)

    # 5. scale
    ref = os.path.join(NETS, "s0", "evalcmp_s1_gen0.txt")
    s1 = os.path.join(DATA, "s1", "gen_0.bin")
    if not os.path.exists(ref):
        subprocess.run([ENG, "evalcmp", s1, "100"], stdout=open(ref + ".tmp", "w"), env=env_without_net(AGGRO_NET=BASE_NET), check=True)
        os.replace(ref + ".tmp", ref)
    cmpf = os.path.join(g, "evalcmp.txt")
    subprocess.run([ENG, "evalcmp", s1, "100"], stdout=open(cmpf, "w"), env=env, check=True)
    b = [int(l.split()[1]) for l in open(ref) if l.strip()]
    c = [int(l.split()[1]) for l in open(cmpf) if l.strip()]
    pairs = [(x, y) for x, y in zip(b, c) if abs(x) <= 1000]
    slope = sum(x * y for x, y in pairs) / sum(x * x for x, _ in pairs)
    checks["scale"] = {"slope": slope, "n": len(pairs), "of": len(b)}
    if not 0.95 <= slope <= 1.05:
        reasons.append(f"scale slope {slope:.4f} outside 0.95-1.05")

    # 6. bench
    r = subprocess.run([ENG, "bench"], capture_output=True, text=True, env=env)
    m = re.search(r"(\d+) nodes (\d+) nps", r.stdout + r.stderr)
    checks["bench"] = {"ok": r.returncode == 0 and bool(m), "nodes": int(m.group(1)) if m else None, "nps": int(m.group(2)) if m else None}
    rb = subprocess.run([BASE_ENG, "bench"], capture_output=True, text=True, env=env)
    mb = re.search(r"(\d+) nodes (\d+) nps", rb.stdout + rb.stderr)
    checks["bench_base"] = {"nodes": int(mb.group(1)) if mb else None, "nps": int(mb.group(2)) if mb else None}  # the host's speed
    if not checks["bench"]["ok"]:
        reasons.append("bench did not run")

    # 4. strength (skipped when the candidate has already failed: 3000 games cost about 8 hours)
    if reasons:
        checks["match"] = {"skipped": "the candidate had already failed: " + "; ".join(reasons)}
    else:
        mt = match_batched.run(ENG, os.path.join(g, "match"), MATCH_PAIRS, MATCH_BATCH)
        checks["match"] = {k: v for k, v in mt.items()}
        if not mt["pass"]:
            reasons.append(f"match: {mt['decision']}")
        cr, br = mt["sac_rate"]["cand"], mt["sac_rate"]["base"]
        if cr < br - 3.0:
            reasons.append(f"sacrifice rate {cr:.1f}% < v4.7.0's {br:.1f}% - 3 points")
    if TEST and os.environ.get("RETRAIN_TEST_FORCE") == "pass":
        reasons = []
    res = {"gate": 2 if GATE2 else 1, "stage": n, "name": name, "nnue": os.path.relpath(cand_nnue, ROOT), "f32": os.path.relpath(cand_f32, ROOT) if cand_f32 else None,
           "sha256": sha(cand_nnue), "checks": checks, "reasons": reasons, "pass": not reasons, "finished": time.time()}
    jsave(done, res)
    log(f"stage {n}: full gate '{name}': {'PASS' if not reasons else 'FAIL: ' + '; '.join(reasons)}")
    return res


def end_gate(res, parent_nnue):
    """After a gate: a failed candidate leaves the working tree (aggro.nnue back to the parent)."""
    if not res["pass"]:
        install_net(parent_nnue)
    if os.path.exists(os.path.join(NETS, "fullgate_active.json")):
        os.remove(os.path.join(NETS, "fullgate_active.json"))


# ---------------------------------------------------------------- stages

def accept(n, res, nnue, f32):
    d = os.path.join(NETS, f"s{n}")
    shutil.copy2(nnue, os.path.join(d, "accepted.nnue"))
    shutil.copy2(f32, os.path.join(d, "accepted.f32"))
    install_net(os.path.join(d, "accepted.nnue"))
    info = {"stage": n, "name": res["name"], "from": res["nnue"], "sha256": res["sha256"], "time": time.time(), "committed": False}
    jsave(os.path.join(d, "accepted.json"), info)
    if os.path.exists(os.path.join(NETS, "fullgate_active.json")):
        os.remove(os.path.join(NETS, "fullgate_active.json"))
    log(f"stage {n}: ACCEPTED '{res['name']}'")
    commit_stage(n, res)
    info["committed"] = True
    jsave(os.path.join(d, "accepted.json"), info)


def commit_stage(n, res):
    import report
    report.write_log()
    c = res["checks"]
    mt = c.get("match", {})
    if "puzzles2" in c:
        t = c["puzzles2"]["totals"]
        puzzles = (f"studies {t['studies']['c']}/{t['studies']['n']} (v4.7.0 in the same gate {t['studies']['b']}/{t['studies']['nb']}); "
                   f"famous {t['f30']['c']}/{t['f30']['n']} at 30 s (v4.7.0 {t['f30']['b']}), {t['f5']['c']}/{t['f5']['n']} at 5 s "
                   f"(v4.7.0 {t['f5']['b']}); no position or total below v4.7.0's at p < {c['puzzles2']['alpha']}")
    else:
        st = c["studies"]
        puzzles = (f"studies {st['total']}/{8 * len([r for r in st['rows'] if 'solved' in r])} "
                   f"(v4.7.0 in the same gate {st['base_total']}); famous {c['f30']['solved']}/12 at 30 s (v4.7.0 {c['f30']['base']}), "
                   f"{c['f5']['solved']}/12 at 5 s (v4.7.0 {c['f5']['base']})")
    msg = (f"Stage {n} accepted: aggro.nnue fine-tuned on {sum(STAGES[k] for k in range(1, n + 1)) // 1_000_000}M positions ({res['name']})\n\n"
           f"Gate: no test failure new against v4.7.0 (fast and slow); {puzzles}; match vs v4.7.0 {mt.get('W')}/{mt.get('D')}/{mt.get('L')}, "
           f"Elo {mt.get('elo', 0):+.1f} +/- {mt.get('elo_err', 0):.1f}, {mt.get('decision')}; sacrifices "
           f"{mt.get('sac_rate', {}).get('cand', 0):.1f}% vs {mt.get('sac_rate', {}).get('base', 0):.1f}%; "
           f"scale {c['scale']['slope']:.3f}; bench {c['bench']['nodes']}.\n\n"
           "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_01QRj7gk32iguz7fy4fNYLXm")
    subprocess.run(["git", "add", "aggro.nnue", "TRAINING_LOG.md"], cwd=ROOT, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0:
        subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, check=True)
    push()


def push():
    if TEST:
        return True
    for k in range(4):
        r = subprocess.run(["git", "push", "-u", "origin", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            return True
        log(f"git push failed ({r.stderr.strip()[-200:]}), retry {k + 1}")
        time.sleep(2 ** (k + 2))
    return False


def attempt(n, name, nnue, f32, parent_nnue):
    res = full_gate(n, name, nnue, f32)
    end_gate(res, parent_nnue)
    if res["pass"]:
        accept(n, res, nnue, f32)
    return res["pass"]


def run_stage(n):
    d = os.path.join(NETS, f"s{n}")
    acc = jload(os.path.join(d, "accepted.json"))
    if acc:
        if not acc.get("committed"):
            commit_stage(n, jload(os.path.join(fg_dir(n, acc["name"]), "result.json")))
            acc["committed"] = True
            jsave(os.path.join(d, "accepted.json"), acc)
        return True
    if os.path.exists(os.path.join(NETS, "STOPPED.json")):
        return False
    os.makedirs(d, exist_ok=True)
    datagen(n)
    replay(n)
    p_nnue, p_f32 = parent_of(n)
    start = p_f32 or p_nnue

    # the run itself
    tr = train(n, "main", start, LR, EPOCHS)
    qr = quick_gates(n, "main", tr)
    jsave(os.path.join(d, "main", "quick.json"), qr)
    best = choose(qr)
    md = os.path.join(d, "main")
    if best is not None and attempt(n, f"main_e{best}", os.path.join(md, f"cand.e{best}.nnue"), os.path.join(md, f"cand.e{best}.f32"), p_nnue):
        return True
    # remedy 1: an earlier checkpoint of the run that passed the quick gate
    if best is not None:
        e = choose(qr, before=best)
        if e is not None and attempt(n, f"main_e{e}", os.path.join(md, f"cand.e{e}.nnue"), os.path.join(md, f"cand.e{e}.f32"), p_nnue):
            return True
    # remedy 2: blends with the parent (of the chosen checkpoint, or the lowest-loss one if none passed)
    src = best if best is not None else min((e["val"], e["epoch"]) for e in tr["epochs"])[1]
    for w, tag in ((0.5, "blend50"), (0.25, "blend25")):
        out = os.path.join(d, tag + ".nnue")
        if not os.path.exists(out + ".f32"):
            subprocess.run([TRAINER, "blend", p_f32 or p_nnue, os.path.join(md, f"cand.e{src}.f32"), str(w), out], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if attempt(n, tag, out, out + ".f32", p_nnue):
            return True
    # remedies 3 and 4: retrain at half the rate for 2 epochs, then the same with the puzzle-tree anchors
    for tag, extra in (("half", ()), ("anchor", (f"anchor=1@{ANCHORS}",))):
        tr2 = train(n, tag, start, LR / 2, 2, extra)
        q2 = quick_gates(n, tag, tr2)
        jsave(os.path.join(d, tag, "quick.json"), q2)
        b2 = choose(q2)
        if b2 is not None:
            dd = os.path.join(d, tag)
            if attempt(n, f"{tag}_e{b2}", os.path.join(dd, f"cand.e{b2}.nnue"), os.path.join(dd, f"cand.e{b2}.f32"), p_nnue):
                return True
    jsave(os.path.join(NETS, "STOPPED.json"), {"stage": n, "time": time.time(), "why": "every remedy failed"})
    log(f"stage {n}: every remedy failed; stopping with the last accepted net")
    import report
    report.write_log()
    subprocess.run(["git", "add", "TRAINING_LOG.md"], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "-q", "-m", f"Stage {n} failed every remedy: log the regressions, aggro.nnue unchanged\n\n"
                    "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
                    "Claude-Session: https://claude.ai/code/session_01QRj7gk32iguz7fy4fNYLXm"], cwd=ROOT)
    push()
    return False


def resume_cleanup():
    """A gate interrupted by a restart: if it has a result, finish it; otherwise it is run on."""
    a = jload(os.path.join(NETS, "fullgate_active.json"))
    if a:
        res = jload(os.path.join(fg_dir(a["stage"], a["name"]), "result.json"))
        if res:
            n = a["stage"]
            end_gate(res, parent_of(n)[0])
            if res["pass"] and not os.path.exists(os.path.join(NETS, f"s{n}", "accepted.json")):
                accept(n, res, a["nnue"], a["f32"])
    elif sha(os.path.join(ROOT, "aggro.nnue")) != sha(last_accepted_net()):
        install_net(last_accepted_net())


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    os.makedirs(NETS, exist_ok=True)
    if cmd == "report":
        import report
        report.write_log()
        return 0
    if cmd == "status":
        print(open(os.path.join(NETS, "pipeline.log")).read()[-3000:] if os.path.exists(os.path.join(NETS, "pipeline.log")) else "not started")
        return 0
    if cmd != "run":
        print(__doc__)
        return 2
    open(os.path.join(NETS, "pipeline.pid"), "w").write(str(os.getpid()))
    log("pipeline start")
    resume_cleanup()
    stage0_extras()
    for n in sorted(STAGES):
        if not run_stage(n):
            return 3
    log(f"all {len(STAGES)} stages accepted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
