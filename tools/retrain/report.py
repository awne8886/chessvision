#!/usr/bin/env python3
"""Writes the generated part of TRAINING_LOG.md (between the auto markers) from the results the
pipeline left in nets/ and data/. Safe to run at any time; it only reads them."""
import glob, json, os, re, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NETS, DATA = os.path.join(ROOT, "nets"), os.path.join(ROOT, "data")
LOG = os.path.join(ROOT, "TRAINING_LOG.md")
BEGIN, END = "<!-- auto:begin -->", "<!-- auto:end -->"
STAGES = {1: 10, 2: 15, 3: 25, 4: 50, 5: 50, 6: 50}
NAMES = {"P1": "Plaskett, 1.Nf6+", "P1b": "Plaskett, 3.Bc2+", "P2": "Topalov-Shirov, ...Bh3", "P3": "Asauskas-Malisauskas, Qf6+",
         "P5": "Penrose (fortress)", "P6": "Weird Check, 1.Rd6+", "P7": "Friedel, 1.Ba4+", "P4": "Salai, 1.f4", "X1": "Amann, 1.Qd8",
         "X2": "1.Nc6", "X3": "1.Rxh1", "X4": "Smyslov, 1.f6"}


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def hours(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def short(score):
    return score.replace("cp ", "")


def parse_epd(path):
    import pipeline
    return pipeline.parse_epd(path)


def baseline_section():
    import pipeline
    out = []
    d = os.path.join(NETS, "s0", "gate_nobook")
    if os.path.exists(os.path.join(d, "done.json")):
        b = pipeline.baseline_tables()
        out.append("### The bar, measured without the Polyglot book\n")
        out.append("All EPD runs of the gates (baseline and candidates alike) start the engine in a directory "
                   "without `ph-gambitbook.bin`, so F2 is decided by the search instead of a random book pick (see "
                   "\"Findings\" above). `tools/epd_run.py` itself is unchanged. v4.7.0 measured that way, 3 processes "
                   "of 1 thread, nothing else running:\n")
        out.append("| Position | Solved | " + " | ".join(f"run {i}" for i in range(1, 9)) + " |")
        out.append("|---|---|" + "---|" * 8)
        tot = 0
        for pid, l in b["studies"].items():
            n = pipeline.solved(l)
            fort = l[0]["st"] == "----"
            tot += 0 if fort else n
            out.append(f"| {pid} {NAMES.get(pid, '')} | {'draw ' + str(sum(1 for r in l if r['score'] == 'cp 0')) + '/8' if fort else f'{n}/8'} | "
                       + " | ".join(f"{r['mv']} {short(r['score'])}".strip() for r in l) + " |")
        out.append(f"| **Total** | **{tot} / {8 * sum(1 for l in b['studies'].values() if l[0]['st'] != '----')}** | | | | | | | | |\n")
        for key, t in (("f30", "30 s"), ("f5", "5 s")):
            r = b[key]
            n = sum(x["st"] == "OK" for x in r.values())
            out.append(f"Famous at {t}: **{n}/12** — " + ", ".join(f"{p} {'✓' if x['st'] == 'OK' else '✗'} {x['mv']} {short(x['score'])}".strip() for p, x in r.items()) + "\n")
        out.append("Quick-gate positions \"solved every time\" by v4.7.0 (in every 30 s run of every no-book measurement "
                   "so far, this one and the v4.7.0 runs inside each full gate): " + ", ".join(pipeline.must_solve()) + ".\n")
    cal = jl(os.path.join(NETS, "s0", "match_cal", "result.json"))
    if cal:
        out.append("### Calibration self-match\n")
        out.append(f"v4.7.0 against itself with the match settings, {cal['games']} games (150 pairs; a check of the setup and of "
                   f"the noise, not a gate: the SPRT bar of every candidate is relative to v4.7.0 in its own games, and a "
                   f"3000-game self-match would cost about 8 hours): {cal['W']} / {cal['D']} / {cal['L']}, Elo {cal['elo']:+.1f} "
                   f"± {cal['elo_err']:.1f}, LLR {cal['llr']:.2f}. Pairs (LL, LD, WL+DD, WD, WW): {cal['penta']}. Games with a "
                   f"sacrifice: {cal['sac_games']['cand']} and {cal['sac_games']['base']} of {cal['games']} "
                   f"({cal['sac_rate']['cand']:.1f}% and {cal['sac_rate']['base']:.1f}%). "
                   f"Unusual endings (time, crash, illegal): {len(cal['odd'])}.\n")
    return out


def train_section(n, tag, tr):
    out = [f"**Training `{tag}`**: from `{tr['start']}`, learning rate {tr['lr']:g}, result weight 0.3, "
           f"{len(tr['epochs'])} epochs, {tr['positions']}, {hours(tr['secs'])}.\n",
           "| Epoch | Train loss | Validation loss | Quick gate |", "|---|---|---|---|"]
    for e in tr["epochs"]:
        q = jl(os.path.join(NETS, f"s{n}", tag, f"qg_e{e['epoch']}", "result.json"))
        qs = "not run" if q is None else q["verdict"]
        if q and q["misses"]:
            qs += " (missed " + ", ".join(f"{p} {q['positions'].get(p, {}).get('mv', '?')}" for p in q["misses"]) + ")"
        if q and q.get("base_missed"):
            qs += " (also missed " + ", ".join(q["base_missed"]) + ", which v4.7.0 missed too when rerun on the same host: not counted)"
        if q:
            qs += f"; tests {'pass' if q['tests']['ok'] else 'FAIL'}"
        out.append(f"| {e['epoch']} | {e['train']:.6f} | {e['val']:.6f} | {qs} |")
    out.append("")
    return out


def gate_section(n, res):
    c = res["checks"]
    out = [f"**{'Statistical full gate' if res.get('gate') == 2 else 'Full gate'} `{res['name']}`** (`{res['nnue']}`): **{'PASS' if res['pass'] else 'FAIL'}**"
           + ("" if res["pass"] else " — " + "; ".join(res["reasons"])) + "\n"]
    for kind in ("fast", "slow"):
        t, bt = c.get(f"tests_{kind}"), c.get(f"tests_{kind}_base")
        if t:
            out.append(f"- Tests ({kind}{', AGGRO_SLOW_TESTS=1' if kind == 'slow' else ''}): "
                       + ("pass" if t["ok"] else "failed " + (", ".join(t["failed"]) or "(cargo error)"))
                       + (f"; v4.7.0's net in the same run: {'pass' if bt['ok'] else 'failed ' + ', '.join(bt['failed'])}" if bt else "") + ".")
    if "puzzles2" in c:
        out += puzzles2_lines(c)
    st = c.get("studies")
    if st:
        out.append(f"- Studies: **{st['total']}** (v4.7.0 in the same gate: {st['base_total']}).\n")
        out.append("| Position | Solved | v4.7.0 | Candidate runs |")
        out.append("|---|---|---|---|")
        for r in st["rows"]:
            if r.get("fortress"):
                out.append(f"| {r['pid']} {NAMES.get(r['pid'], '')} | draw {r.get('draws', '?')}/8{'' if r['ok'] else ' ✗'} | draw {r.get('base_draws', '?')}/8 | {' '.join(short(s) for s in r['scores'])} (v4.7.0: {' '.join(short(s) for s in r['base_scores'])}) |")
            else:
                out.append(f"| {r['pid']} {NAMES.get(r['pid'], '')} | {r['solved']}/8{'' if r['ok'] else ' ✗'} | {r['base']}/8 | {' · '.join(short(x) for x in r['runs'])} |")
        out.append("")
    for key, t in (("f30", "30 s"), ("f5", "5 s")):
        if key in c:
            misses = [p for p, v in c[key]["runs"].items() if not v.startswith("OK")]
            out.append(f"- Famous at {t}: {c[key]['solved']}/12 (v4.7.0 in the same gate: {c[key]['base']})" + (f", missed {', '.join(c[key]['runs'][p][5:] and p + ' ' + c[key]['runs'][p][5:] for p in misses)}" if misses else "") + ".")
    m = c.get("match")
    if m:
        if "skipped" in m:
            out.append(f"- Match: not played ({m['skipped']}).")
        else:
            out.append(f"- Match against v4.7.0: {m['games']} games, {m['W']} / {m['D']} / {m['L']}, Elo **{m['elo']:+.1f}** "
                       f"(95%: {m['elo_lo']:+.1f} to {m['elo_hi']:+.1f}), LLR {m['llr']:.2f} ({m['bounds'][0]:.2f}, {m['bounds'][1]:.2f}): "
                       f"{m['decision']}. Pairs (LL, LD, WL+DD, WD, WW): {m['penta']}. Unusual endings: {len(m['odd'])}.")
            out.append(f"- Games with a sacrifice: candidate {m['sac_games']['cand']} ({m['sac_rate']['cand']:.1f}%), "
                       f"v4.7.0 {m['sac_games']['base']} ({m['sac_rate']['base']:.1f}%) of {m['games']}.")
    if "scale" in c:
        out.append(f"- Scale: slope {c['scale']['slope']:.4f} over {c['scale']['n']} positions of `data/s1/gen_0.bin` (every 100th).")
    if "bench" in c:
        bb = c.get("bench_base")
        out.append(f"- Bench: {c['bench']['nodes']} nodes, {c['bench']['nps']} nps"
                   + (f" (v4.7.0 binary on the same host: {bb['nodes']} nodes, {bb['nps']} nps)" if bb else "") + ".")
    out.append("")
    return out


def explore_section(n):
    """The variants tried outside the plan (tools/retrain/explore.py), if any."""
    sd = os.path.join(NETS, f"s{n}")
    if not glob.glob(os.path.join(sd, "x_*")):
        return []
    import explore
    out = ["**Outside the plan** (asked for after every remedy failed; `tools/retrain/explore.py`): more "
           "candidates trained on the same data from v4.7.0's net, each first screened once at 30 s on the five "
           "positions the plan's candidates lost (" + ", ".join(explore.SCREEN) + "); those that solve all five go "
           "through the official quick gate, and those that pass it through the full gate, both unchanged. Round 2 "
           "(the last six variants, after `x_anc30` e1 failed the full gate on X1 and on famous at 5 s) screens X1 "
           "and P2 too, and the famous positions once at 5 s (at least 11 of 12 to go on). Round 3 (`x_x1*`, after "
           "`x_both` e4 failed the full gate on X1 alone) adds v4.7.0's tree of X1, ten times denser, to `x_both`'s "
           "anchors, and screens X1 a second time (X1b). Round 4 (`x_mid*`, chosen by the user after the statistical gate "
           "failed `x_both` e4 on P3 and `x_anc30` e1 on the match) puts the anchors between none and x30 and screens P3 "
           "too; its quick-gate passers go to the statistical full gate, less anchor weight and later epochs first.\n",
           "| Candidate | How | Val loss | Screen (✗ = missed, with the move played) | Quick gate |", "|---|---|---|---|---|"]
    how = {f"x_{v[0]}": f"lr {v[1]:g}, {v[2]} epochs" + ("".join(", " + x.split("@")[0].replace("anchor=1,rep=", "anchors x")
                                                              + (" (dense trees)" if "trees100" in x else " (X1 trees)" if "trees_x1" in x else " (trees)") for x in v[3]))
           for v in explore.VARIANTS + explore.VARIANTS2 + explore.VARIANTS3 + explore.VARIANTS4}
    how["main"] = "the plan's main run (lr 0.0001)"
    how.update({f"x_{b[0]}": f"{b[3]:g} of `main` epoch {b[2]}, the rest v4.7.0" for b in explore.BLENDS})
    for k in (1, 2):
        s = jl(os.path.join(sd, "x_control", f"scr_{k}", "screen.json"))
        if s:
            out.append(f"| control {k} | v4.7.0's own net, loaded from its file like every candidate | | "
                       + " ".join(f"{p} {'✓' if s[p]['st'] == 'OK' else '✗ ' + s[p]['mv']}" for p in explore.SCREEN) + " | |")
    for tag, k, val, s in explore.summary():
        q = jl(os.path.join(sd, tag, f"qg_e{k}", "result.json"))
        out.append(f"| `{tag}`{f' e{k}' if k else ''} | {how.get(tag, '')} | {'' if val is None else f'{val:.6f}'} | "
                   + ("not run" if s is None else " ".join(f"{p} {'✓' if s[p]['st'] == 'OK' else '✗ ' + s[p]['mv']}" for p in explore.SCREEN4 + ["X1b"] if p in s)
                      + (f" · famous at 5 s {s['f5']['mv']}" if "f5" in s else ""))
                   + f" | {q['verdict'] if q else ''} |")
    out.append("\nValidation losses are comparable only between runs on the same files (the anchor runs' validation "
               "positions include anchors, held at v4.7.0's own scores).\n")
    return out


def puzzles2_lines(c):
    """The statistical gate's puzzle checks (pipeline.judge2)."""
    pz = c["puzzles2"]
    a, t = pz["alpha"], pz["totals"]
    out = [f"- Puzzles, the statistical gate: {pz['study_runs']} runs of every study and {pz['fam_runs']} of every famous "
           f"position at each limit, the candidate and v4.7.0 side by side; a position or a total fails when the candidate's "
           f"count is lower than v4.7.0's at p < {a} (one-sided exact tests; against all of v4.7.0's runs on this machine "
           f"where it has never missed). Totals: studies **{t['studies']['c']}/{t['studies']['n']}** (v4.7.0 {t['studies']['b']}/{t['studies']['nb']}, "
           f"p = {t['studies']['p']:.3f}), famous at 30 s **{t['f30']['c']}/{t['f30']['n']}** ({t['f30']['b']}/{t['f30']['nb']}, p = {t['f30']['p']:.3f}), "
           f"famous at 5 s **{t['f5']['c']}/{t['f5']['n']}** ({t['f5']['b']}/{t['f5']['nb']}, p = {t['f5']['p']:.3f}).\n"]
    out.append("| Position | Limit | Candidate | v4.7.0 | p | Candidate's misses |")
    out.append("|---|---|---|---|---|---|")
    for r in pz["rows"]:
        if r["key"] != "studies" and r["c"] == r["nc"] and r["b"] == r["nb"]:
            continue  # famous positions both solved every time: summed up below
        lim = "30 s" if r["key"] != "f5" else "5 s"
        ref = f"{r['b']}/{r['nb']}" + (f" (+{r['hist']}/{r['hist']} earlier)" if r["hist"] else "")
        what = "draw " if r["fortress"] else ""
        miss = ", ".join(f"{short(m) if r['fortress'] else m} ×{k}" for m, k in sorted(r["misses"].items(), key=lambda x: -x[1]))
        out.append(f"| {r['pid']} {NAMES.get(r['pid'], '')} | {lim} | {what}{r['c']}/{r['nc']}{'' if r['ok'] else ' ✗'} | {what}{ref} | "
                   f"{r['p']:.3f} | {miss} |")
    both = [r["pid"] for r in pz["rows"] if r["key"] != "studies" and r["c"] == r["nc"] and r["b"] == r["nb"]]
    out.append("")
    if both:
        out.append(f"Famous positions both solved in every run: {len(both)} of {sum(1 for r in pz['rows'] if r['key'] != 'studies')} (position × limit).\n")
    sc = c.get("selfcheck")
    if sc:
        out.append(f"- Check of the gate, not part of it: v4.7.0's odd-numbered runs judged against its even-numbered ones by the same rules "
                   f"(half the runs): {'pass' if sc['pass'] else 'fail — ' + '; '.join(sc['reasons'])}.")
    return out


def stage_section(n):
    sd, dd = os.path.join(NETS, f"s{n}"), os.path.join(DATA, f"s{n}")
    segs = jl(os.path.join(dd, "segments.json"))
    if not segs:
        return []
    import pipeline
    out = [f"## Stage {n}: {pipeline.STAGES[n]:,} new positions\n"]
    g = jl(os.path.join(dd, "gen.json"))
    if g:
        out.append(f"**Data**: {g['positions']:,} positions in about {g['games_reported']:,} games, generated by "
                   f"`{g['parent']}` at {g['nodes']} nodes, {g['threads']} threads, in {hours(g['secs'])}; "
                   f"seed{'s' if len(g['seeds']) > 1 else ''} {', '.join(map(str, g['seeds']))}"
                   + (f" ({g['segments']} segments: the run was resumed after a restart with a fresh seed each time)" if g["segments"] > 1 else "") + ".\n")
    else:
        have = sum(os.path.getsize(f) // 32 for f in glob.glob(os.path.join(dd, "gen_*.bin")))
        out.append(f"**Data**: generating, {have:,} of {pipeline.STAGES[n]:,} positions so far (seeds {', '.join(str(s['seed']) for s in segs)}).")
    r = jl(os.path.join(dd, "replay.json"))
    if r:
        out.append(f"**Replay**: {r['positions']:,} positions sampled from the {r['from']:,} of earlier stages (seed {r['seed']}).\n"
                   if r["positions"] else "**Replay**: none (no earlier stage).\n")
    else:
        out.append("")
    for tag in ("main", "half", "anchor"):
        tr = jl(os.path.join(sd, tag, "train.json"))
        if tr:
            out += train_section(n, tag, tr)
    out += explore_section(n)
    gates = sorted((jl(p) for p in glob.glob(os.path.join(sd, "fg_*", "result.json")) + glob.glob(os.path.join(sd, "fg2_*", "result.json"))),
                   key=lambda x: x["finished"])
    for res in gates:
        out += gate_section(n, res)
    acc = jl(os.path.join(sd, "accepted.json"))
    if acc:
        out.append(f"**Decision: accepted `{acc['name']}`** (sha256 `{acc['sha256'][:12]}…`), now `aggro.nnue`.\n")
    elif os.path.exists(os.path.join(NETS, "STOPPED.json")) and jl(os.path.join(NETS, "STOPPED.json"))["stage"] == n:
        out.append("**Decision: stopped.** Every candidate of this stage failed (above); `aggro.nnue` stays the last accepted net.\n")
    elif gates:
        tried = ", ".join(f"`{x['name']}`" for x in gates)
        out.append(f"Candidates so far: {tried}; the next remedy is being tried.\n")
    return out


def write_log():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    parts = ["## Stage 0, after the go-ahead\n"] + baseline_section()
    last = ""
    lp = os.path.join(NETS, "pipeline.log")
    if os.path.exists(lp):
        lines = open(lp).read().strip().splitlines()
        last = lines[-1] if lines else ""
    parts.append(f"**Pipeline status** ({time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC): {last}\n")
    import pipeline
    for n in sorted(pipeline.STAGES):
        parts += stage_section(n)
    text = open(LOG).read()
    body = "\n".join(parts)
    new = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda m: BEGIN + "\n" + body + "\n" + END, text, flags=re.S)
    if new == text and BEGIN not in text:
        new = text.rstrip() + "\n\n" + BEGIN + "\n" + body + "\n" + END + "\n"
    open(LOG, "w").write(new)


if __name__ == "__main__":
    write_log()
