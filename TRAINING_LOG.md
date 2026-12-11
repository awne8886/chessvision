# Main-net retraining log (from v4.7.0)

Goal: fine-tune `aggro.nnue` on 200M self-play positions in six gated stages (10M, 15M, 25M, 50M,
50M, 50M new positions). A stage is accepted only if it fails no test that v4.7.0 passes and
solves no fewer puzzles than v4.7.0. Only AggroChess's own data is used.

**Status: stopped after Stage 1; `aggro.nnue` is still v4.7.0's net.** Stage 0 found the plan
would take about 7 days on this machine, over the 72-hour limit, and stopped to ask; the answer
was to run all six stages here anyway, in a way that survives interruptions (see "How the run is
organised"). Stage 1 (10M positions) produced no net that passes the gate as the plan wrote it:
the main run and all four remedies regressed on the 30 s studies, P1 above all ("Stage 1
outcome"). The exploration that followed found that the gate's puzzle checks fail v4.7.0 against
itself about three times in four ("Outside the plan"); on 10 December the user chose a
statistical version of those checks ("The statistical gate"). With it, the two remaining Stage 1
candidates failed too, one on a puzzle and one on strength ("Stage 1 under the statistical
gate"). Asked whether to stop there, the user chose one more targeted try on 11 December:
anchors between the plain fine-tune and `x_anc30` ("Round 4"). No checkpoint of it passed the
screen, so the run stops with v4.7.0's net, as the plan says. The record of every run is in the
generated part before it.

## Machine

| | |
|---|---|
| CPU | Intel Xeon @ 2.10 GHz (KVM guest), 4 cores, 1 thread per core, AVX2/AVX-512 |
| RAM | 16 GB (15.6 GB available), no swap |
| Disk | 60 GB free |
| Software | Linux 6.18, Rust/cargo 1.97.0, Python 3.13.18, python-chess 2.0.0, fastchess `319f46b` (built from source, `-march=native`) |
| `aggro_chess bench` | 170599 nodes, 460–650 knps |

Parallelism used for every gate (baseline and candidates alike): 3 engine processes at a time
(physical cores − 1), each with 1 thread, nothing else running.

## Stage 0: baseline and measurements

### Build

`cargo build --release` and `cd trainer && cargo build --release` at v4.7.0 (`50bd721`).
`nets/s0/aggro_chess` (sha256 `3876a25b…`) is the v4.7.0 binary and match opponent,
`nets/s0/aggro.nnue` the v4.7.0 net. `data/` and `nets/` are in `.gitignore`.

### Baseline full gate (v4.7.0 against itself)

**1. Tests.** `cargo test --release`: 54 passed (42 unit, 12 UCI), 2 ignored (the
`#[ignore]` book dumps), 0 failed, 39 s. `AGGRO_SLOW_TESTS=1 cargo test --release`: the same,
54 passed, 2 ignored, 0 failed, 35 s. No test fails at baseline.

**2. Studies** (`tests/puzzles.epd` + `tests/puzzles_extra.epd`, `tools/epd_run.py`, 30 s,
1 thread, 8 runs; move and score of every run):

| Position | Solved | run 1 | run 2 | run 3 | run 4 | run 5 | run 6 | run 7 | run 8 |
|---|---|---|---|---|---|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 8/8 | g4f6 482 | g4f6 483 | g4f6 506 | g4f6 489 | g4f6 486 | g4f6 461 | g4f6 484 | g4f6 473 |
| P1b Plaskett, 3.Bc2+ | 8/8 | d1c2 411 | d1c2 428 | d1c2 402 | d1c2 398 | d1c2 388 | d1c2 382 | d1c2 481 | d1c2 404 |
| P2 Topalov-Shirov, ...Bh3 | 8/8 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 |
| P3 Asauskas-Malisauskas, Qf6+ | 8/8 | f3f6 705 | f3f6 705 | f3f6 705 | f3f6 705 | f3f6 705 | f3f6 705 | f3f6 705 | f3f6 705 |
| P5 Penrose (fortress, no bm) | draw 8/8 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 |
| P6 Weird Check, 1.Rd6+ | 8/8 | d4d6 806 | d4d6 806 | d4d6 806 | d4d6 806 | d4d6 806 | d4d6 806 | d4d6 806 | d4d6 806 |
| P7 Friedel, 1.Ba4+ | 8/8 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 |
| P4 Salai, 1.f4 | 8/8 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 |
| X1 Amann, 1.Qd8 | 8/8 | c7d8 130 | c7d8 130 | c7d8 130 | c7d8 130 | c7d8 130 | c7d8 130 | c7d8 130 | c7d8 130 |
| X2 1.Nc6 | 8/8 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 |
| X3 1.Rxh1 | 0/8 | h4b4 -401 | h4b4 -401 | h4b4 -401 | h4b4 -318 | h4b4 -401 | h4b4 -401 | h4b4 -401 | h4b4 -401 |
| X4 Smyslov, 1.f6 | 0/8 | c6c7 130 | c6c7 130 | c6c7 130 | c6c7 130 | c6c7 130 | c6c7 130 | c6c7 130 | c6c7 130 |
| **Total** | **72 / 88** | | | | | | | | |

The bar for candidates: total ≥ 72; no position more than 1 below its count; P1, P1b, P2, P3,
P6, P7, P4, X1 and X2 (8/8 here) at least 7/8; Penrose's fortress scored as a draw (here `cp 0`
in all 8 runs). X3 is 0/8 on this machine, where the README has 7/8 (a faster machine searches
deeper in 30 s; v4.7.0's notes describe the same move as depth-sensitive).

**3. Famous sacrifices** (`tests/famous.epd`, one run each):

| | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 | F11 | F12 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 s | c2c3 | **b1c3 ✗** | b2b4 | c3b5 520 | d1d7 1135 | b6a4 220 | e1e7 1004 | d3h7 125 | f3f6 705 | d4d6 806 | d1d4 184 | g4e6 244 | **11/12** |
| 5 s | c2c3 | c4f7 | b2b4 | c3b5 538 | d1d7 1057 | b6a4 195 | e1e7 979 | d3h7 438 | **f3f4 320 ✗** | d4d6 806 | d1d4 166 | g4e6 242 | **11/12** |

(No score: the move came from a book.) Bar for candidates: 11 at 30 s and 11 at 5 s.

**4. Strength.** A self-match (the v4.7.0 build against `nets/s0/aggro_chess`) with the
candidates' match settings is running; its result will be added here. See "Match setup" below.

**5. Scale.** `evalcmp` with the v4.7.0 net through `AGGRO_NET` and built in: slope 1.0000 over
147 positions (`data/s1/gen_0.bin` does not exist yet; a Stage 0 datagen file was used to check
the fit script). Candidates will be fitted on `data/s1/gen_0.bin`.

**6. Bench.** 170599 nodes (as in the README).

### Match setup

`tools/retrain/match.sh`: fastchess, 10 s + 0.1 s, 1 thread each, default Hash (128 MB),
3 games at a time, SPRT elo0 = −10, elo1 = 0, alpha = beta = 0.05 (logistic Elo, pentanomial),
capped at 1500 game pairs (3000 games). Each opening is played from both sides. Both engines get
`BookPath` set to a missing file, so after the opening the nets decide every move (the curated
built-in lines cannot be switched off, but they are the same for both).

Openings: 1600 balanced positions made by AggroChess itself, no outside book
(`tools/retrain/make_openings.py nets/s0/aggro_chess … 1600 20261208 100000 50 4`): 8 or 9
uniformly random plies from the start position as `datagen` does, kept when the v4.7.0 engine's
100k-node search scores them within ±50 cp. 8,896 candidates searched, 1,600 kept, no
duplicates. The file is `tools/retrain/openings.epd` (sha256 `b7adc1ae768e…`).

Sacrifice count: `tools/retrain/sac_count.py`, a port of the engine's own `count_sacrifices`
(`src/uci.rs`) to python-chess. It passes the engine's unit-test cases for that function.

A 6-game smoke test took 62 s at 3 games at a time, about 31 s per game per slot, so a match
that runs to the cap takes about 8.6 hours.

### Measurements

| | |
|---|---|
| datagen, 5000 nodes, 4 threads | 278 positions/s (33,388 positions in 354 games in 2 min, 94 per game) |
| datagen, 3000 nodes, 4 threads | 468 positions/s (56,121 positions in 614 games in 2 min, 91 per game) |
| trainer, `THREADS=4` | 1.6 s per epoch per million positions (33 s for 20.5M, 3 s for 2.05M) |
| trainer, `THREADS=2` (default) | 3.0 s per epoch per million positions |
| RAM for 100M positions | about 4.5 GB of 15.6 GB available: fits |
| disk | 6.4 GB for 200M new positions plus 5.9 GB of replay files (10+25+50+50+50M): fits in 60 GB |
| quick gate | `cargo test --release` about 40 s; the three EPD files at 3 processes about 6 min |
| full gate without the match | build, both test runs and the EPD part: about 25 min |

Node budget: 5000 is too slow on this machine; 3000 would be used for every stage.

### Wall-time estimate

| Part | 3000 nodes | 5000 nodes |
|---|---|---|
| datagen, 200M positions | 119 h | 200 h |
| training, 1.56 billion samples (4 epochs of 10+30+50+100+100+100M) | 0.7 h | 0.7 h |
| quick gates, 24 checkpoints at about 7 min | 3 h | 3 h |
| full gates, 6 at up to 9 h (match up to 8.6 h) | 45–54 h | 45–54 h |
| **Total, with no remedies** | **about 170–177 h (7 days)** | **about 250–258 h** |

Every extra candidate (a remedy) adds a full gate, about 9 hours. Datagen alone is over
72 hours at either node budget, so **the run stops here and asks**. For scale: Stages 1–3 only
(50M positions) at 3000 nodes would be about 30 h of datagen plus about 28 h of gates, about
58 h, which leaves room for one remedy within 72 h.

### Round-trip check

`THREADS=4 aggro_trainer train rt.nnue 1 0 0.3 aggro.nnue <file>`, then `cmp rt.nnue aggro.nnue`:

- On a 15,008-position file the output was byte-identical, but the run made no optimizer step
  (the file is smaller than one 16,384-position batch; the train loss printed as NaN), so that
  proved nothing.
- On a 93,137-position file (5 Adam steps at learning rate 0): **byte-identical**. The `.f32`
  written next to it holds exactly the quantised values divided by their scales (largest
  difference 0.0), and the 8 output biases (−187, −148, −18, 354, 153, 206, 199, 81) come back
  from f32 exactly. No weight of v4.7.0 is near the trainer's clip (|ft_w| ≤ 306 of 504,
  |out_w| ≤ 30 of 126), so resuming from the quantised net is lossless.

### `KEEP_EPOCHS`

`trainer/src/main.rs`: with `KEEP_EPOCHS=1` the trainer also writes every epoch's net as
`<out stem>.e<N>.nnue` and `<out stem>.e<N>.f32` (`nets/s1/cand.nnue` →
`nets/s1/cand.e1.nnue`, `nets/s1/cand.e1.f32`). `<out>` and `<out>.f32` are still overwritten
every epoch, so the default behaviour is unchanged. Checked at learning rate 0 over 2 epochs:
`cand.e1.nnue`, `cand.e2.nnue` and `cand.nnue` are all byte-identical to `aggro.nnue`, and
`cand.e2.f32` equals `cand.nnue.f32`.

### Anchors

`tools/retrain/make_anchors.sh nets/s0/aggro_chess nets/s0`: every position of the three EPD
files searched once at 30 s, 1 thread, by v4.7.0 with `AGGRO_EVALDUMP_N=1000` (three processes,
each dumping to its own file, joined afterwards), `;0` appended, packed with `packfens`:
**383,686 positions** in `nets/s0/trees.bin` (110,053 from `puzzles.epd`, 101,298 from
`puzzles_extra.epd`, 172,335 from `famous.epd`). Only used by remedy 4.

### Findings that affect the gates

1. **F2 (Göring, 6.Bxf7+) is decided by the opening book, not by the net.** `epd_run.py` starts
   the engine in the repository root, so it loads `ph-gambitbook.bin`, which has 6.Bxf7+ (weight
   49), 6.Nxc3 (33) and 6.O-O (4) there and picks one at random (time-seeded). So F2 is solved
   about 57% of the time whatever the net. The baseline drew Nxc3 at 30 s and Bxf7+ at 5 s.
   F1 and F3 come from the curated built-in book and are always solved.
   Run without the Polyglot book (from a directory without `ph-gambitbook.bin`, nothing else
   changed), v4.7.0 solved **12/12 at 30 s and 12/12 at 5 s in 3 runs each**, F2 by search
   (cp 418–652).
2. **F9 (Qf6+) at 5 s is on the edge**: missed in the gate run (Qf4, cp 320), found in all 3
   runs above (cp 832).
3. **The famous bar is one run each**, so with (1) and (2) an unchanged net fails the 5 s check
   (needs 11) about 10% of the time: when the book draws Nxc3 (43%) and F9 misses at 5 s
   (1 run in 4 so far). The 30 s bar (11) already counts F2 as missed. For the quick gate F2 is
   not a "solved every time" position, since the baseline missed it.
4. **The match gate is strict.** Simulated with 12% draws: a candidate exactly as strong as
   v4.7.0 passes about 48% of the time (SPRT accepts H1 25%, at the cap with Elo ≥ 0 23%); at
   +3 Elo 70%, at +5 Elo 83%, at +10 Elo 96%, at −5 Elo 16%. Six stages in a row, each +5 Elo,
   would all pass on the first try about a third of the time.

None of the gate rules, tests or `tools/epd_run.py` was changed.

## How the run is organised

The answer to Stage 0's question: run the full plan (200M positions, about 7 days) on this
machine, without losing progress. Two things shape how:

- **The container does not keep running on its own.** When the session went idle it was
  reclaimed within a minute and its processes were killed; the disk came back intact (the
  first self-match died after 31 games that way).
- So everything runs under one resumable driver, `tools/retrain/pipeline.py run`. Every step
  writes its result to disk and is skipped when the result is there, so a restart repeats at
  most the step that was running:
  - datagen: a few games; the cut-off record at the end of a file is dropped and the run goes
    on with a fresh seed (each seed is logged);
  - training: the run (at most about 15 minutes; it is deterministic, so the rerun gives the
    same nets);
  - EPD gates: one job (at most 6 minutes);
  - the match: one batch of 25 openings (50 games, about 7 minutes).
- A tracked background task keeps the session busy while the driver runs, and an hourly
  check-in restarts the driver if a restart killed it anyway.
- Each accepted stage is committed and pushed, together with this log. The data files (about
  12 GB) cannot go to git; if the disk itself were lost, only the current stage's data would
  have to be generated again, since the accepted nets are in git.

Choices made where the plan left room (the same for the baseline and every candidate):

- **Famous positions without the Polyglot book.** Every EPD run of the gates (studies too, which
  the book does not reach) starts the engine in a directory without `ph-gambitbook.bin`, so F2
  is decided by the search rather than a random book pick. The baseline was measured again that
  way for the bar. `tools/epd_run.py` is unchanged.
- **v4.7.0 is measured again in every full gate, next to the candidate.** The container's
  host changes when the session is reclaimed, and the 30 s studies follow the host's speed:
  the same v4.7.0 binary, no book either way on these positions, solved X3 in 0 of 8 runs
  before the restart of 8 December and in 8 of 8 after it (P1b 8→7, X1 8→7; bench measured
  460k–651k nps across sessions on the same CPU model). A bar from another host could
  fail a good net or pass a bad one. So the full gate runs the 88 study runs and the famous
  runs for the candidate (built in) and for `nets/s0/aggro_chess` in one pool of 3 processes,
  jobs alternating, and compares them; both are logged, with both bench speeds. A test that
  fails counts only if v4.7.0's net, run on the same host right after, passes it. The quick
  gate's "solved every time" list uses every v4.7.0 measurement so far (Stage 0's and each
  full gate's), so it can only get shorter; and when a checkpoint misses one of them, v4.7.0
  is run on that position on the same host right away, and a position v4.7.0 misses too is not
  counted against the checkpoint (it is then no longer "solved every time").
- **Penrose's fortress** keeps the baseline's verdict when a run scores within ±50 cp of 0, in
  as many of the 8 runs as v4.7.0 in the same gate (v4.7.0: 0 in every run so far, so all 8).
- **The match** is played in batches of 25 openings, and the SPRT (computed as fastchess does:
  logistic, pentanomial, the same formula, checked against fastchess's own output) is looked at
  after each batch. Batches can be resumed; the result is the same test, looked at slightly less
  often.
- **A full gate that has already failed** on tests, studies, famous positions, scale or bench
  does not play the 8-hour match; the log says so.
- **The baseline self-match** is a 300-game calibration (setup, noise, both sides' sacrifice
  rates). No gate needs a longer one: the match bar is relative to v4.7.0 in the candidate's own
  games.
- **Remedy 1** tries the earlier checkpoint with the lowest validation loss among those that
  passed the quick gate (one candidate). Remedy 2 blends the parent with the checkpoint chosen
  for the full gate; if no checkpoint passed the quick gate, it uses the one with the lowest
  validation loss. Remedies 3 and 4 go through the quick gate and then the full gate like the
  main run.

<!-- auto:begin -->
## Stage 0, after the go-ahead

### The bar, measured without the Polyglot book

All EPD runs of the gates (baseline and candidates alike) start the engine in a directory without `ph-gambitbook.bin`, so F2 is decided by the search instead of a random book pick (see "Findings" above). `tools/epd_run.py` itself is unchanged. v4.7.0 measured that way, 3 processes of 1 thread, nothing else running:

| Position | Solved | run 1 | run 2 | run 3 | run 4 | run 5 | run 6 | run 7 | run 8 |
|---|---|---|---|---|---|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 8/8 | g4f6 445 | g4f6 496 | g4f6 481 | g4f6 469 | g4f6 475 | g4f6 442 | g4f6 486 | g4f6 449 |
| P1b Plaskett, 3.Bc2+ | 7/8 | d1c2 365 | d1c2 408 | d1c2 349 | d1c2 362 | d1c2 385 | d1c2 435 | h5f4 -547 | d1c2 399 |
| P2 Topalov-Shirov, ...Bh3 | 8/8 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 | f5h3 223 |
| P3 Asauskas-Malisauskas, Qf6+ | 8/8 | f3f6 830 | f3f6 830 | f3f6 830 | f3f6 830 | f3f6 830 | f3f6 830 | f3f6 830 | f3f6 830 |
| P5 Penrose (fortress) | draw 8/8 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 | e2d1 0 |
| P6 Weird Check, 1.Rd6+ | 8/8 | d4d6 686 | d4d6 629 | d4d6 697 | d4d6 629 | d4d6 629 | d4d6 629 | d4d6 661 | d4d6 578 |
| P7 Friedel, 1.Ba4+ | 8/8 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 | c2a4 180 |
| P4 Salai, 1.f4 | 8/8 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 | f3f4 298 |
| X1 Amann, 1.Qd8 | 7/8 | c7d8 130 | c7d8 130 | c7d8 130 | c7d8 130 | c7d7 -38 | c7d8 130 | c7d8 130 | c7d8 130 |
| X2 1.Nc6 | 8/8 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 | b8c6 -50 |
| X3 1.Rxh1 | 8/8 | h4h1 199 | h4h1 199 | h4h1 199 | h4h1 199 | h4h1 199 | h4h1 199 | h4h1 199 | h4h1 199 |
| X4 Smyslov, 1.f6 | 0/8 | c6c7 155 | c6c7 155 | c6c7 155 | c6c7 155 | c6c7 155 | c6c7 155 | c6c7 155 | c6c7 155 |
| **Total** | **78 / 88** | | | | | | | | |

Famous at 30 s: **12/12** — F1 ✓ c2c3, F2 ✓ c4f7 551, F3 ✓ b2b4, F4 ✓ c3b5 525, F5 ✓ d1d7 1120, F6 ✓ b6a4 247, F7 ✓ e1e7 1004, F8 ✓ d3h7 125, F9 ✓ f3f6 830, F10 ✓ d4d6 671, F11 ✓ d1d4 152, F12 ✓ g4e6 242

Famous at 5 s: **11/12** — F1 ✓ c2c3, F2 ✓ c4f7 661, F3 ✓ b2b4, F4 ✓ c3b5 491, F5 ✓ d1d7 1056, F6 ✓ b6a4 202, F7 ✓ e1e7 955, F8 ✓ d3h7 438, F9 ✗ f3f4 320, F10 ✓ d4d6 819, F11 ✓ d1d4 229, F12 ✓ g4e6 184

Quick-gate positions "solved every time" by v4.7.0 (in every 30 s run of every no-book measurement so far, this one and the v4.7.0 runs inside each full gate): P1, P2, P3, P6, P7, P4, F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12.

### Calibration self-match

v4.7.0 against itself with the match settings, 300 games (150 pairs; a check of the setup and of the noise, not a gate: the SPRT bar of every candidate is relative to v4.7.0 in its own games, and a 3000-game self-match would cost about 8 hours): 144 / 19 / 137, Elo +8.1 ± 34.8, LLR 0.42. Pairs (LL, LD, WL+DD, WD, WW): [25, 9, 79, 8, 29]. Games with a sacrifice: 299 and 299 of 300 (99.7% and 99.7%). Unusual endings (time, crash, illegal): 0.

**Pipeline status** (2026-12-11 18:10 UTC): 2026-12-11 18:10:01Z explore: round 4 done: no checkpoint passed; aggro.nnue stays v4.7.0's net

## Stage 1: 10,000,000 new positions

**Data**: 10,000,436 positions in about 107,160 games, generated by `nets/s0/aggro.nnue` at 3000 nodes, 4 threads, in 7.4 h; seeds 20261209100, 20261209101, 20261209102 (3 segments: the run was resumed after a restart with a fresh seed each time).

**Replay**: none (no earlier stage).

**Training `main`**: from `nets/s0/aggro.nnue`, learning rate 0.0001, result weight 0.3, 4 epochs, 10000436 positions, 2 min.

| Epoch | Train loss | Validation loss | Quick gate |
|---|---|---|---|
| 1 | 0.011262 | 0.011117 | fail: missed P4, X3 (missed P4 e8d7, X3 h4b4); tests pass |
| 2 | 0.010813 | 0.010842 | fail: missed P1, X3 (missed P1 d7d8q, X3 h4b4); tests pass |
| 3 | 0.010619 | 0.010746 | not run |
| 4 | 0.010556 | 0.010727 | not run |

**Training `half`**: from `nets/s0/aggro.nnue`, learning rate 5e-05, result weight 0.3, 2 epochs, 10000436 positions, 1 min.

| Epoch | Train loss | Validation loss | Quick gate |
|---|---|---|---|
| 1 | 0.011428 | 0.011392 | fail: missed P1, P4 (missed P1 g4e3, P4 e8d7); tests pass |
| 2 | 0.011209 | 0.011330 | fail: missed P1, P4 (missed P1 g4e3, P4 e8d7); tests pass |

**Training `anchor`**: from `nets/s0/aggro.nnue`, learning rate 5e-05, result weight 0.3, 2 epochs, 10384122 positions, 1 min.

| Epoch | Train loss | Validation loss | Quick gate |
|---|---|---|---|
| 1 | 0.011006 | 0.010909 | fail: missed P1, F10 (missed P1 d7d8q, F10 d4c4); tests pass |
| 2 | 0.010795 | 0.010851 | fail: missed P1, P6, P4, X3 (missed P1 d7d8q, P6 d4c4, P4 e8d7, X3 h4b4); tests pass |

**Outside the plan** (asked for after every remedy failed; `tools/retrain/explore.py`): more candidates trained on the same data from v4.7.0's net, each first screened once at 30 s on the five positions the plan's candidates lost (P1, P4, X3, P6, F10); those that solve all five go through the official quick gate, and those that pass it through the full gate, both unchanged. Round 2 (the last six variants, after `x_anc30` e1 failed the full gate on X1 and on famous at 5 s) screens X1 and P2 too, and the famous positions once at 5 s (at least 11 of 12 to go on). Round 3 (`x_x1*`, after `x_both` e4 failed the full gate on X1 alone) adds v4.7.0's tree of X1, ten times denser, to `x_both`'s anchors, and screens X1 a second time (X1b). Round 4 (`x_mid*`, chosen by the user after the statistical gate failed `x_both` e4 on P3 and `x_anc30` e1 on the match) puts the anchors between none and x30 and screens P3 too; its quick-gate passers go to the statistical full gate, less anchor weight and later epochs first.

| Candidate | How | Val loss | Screen (✗ = missed, with the move played) | Quick gate |
|---|---|---|---|---|
| control 1 | v4.7.0's own net, loaded from its file like every candidate | | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ | |
| control 2 | v4.7.0's own net, loaded from its file like every candidate | | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ | |
| `x_lr1e-5` e1 | lr 1e-05, 4 epochs | 0.011664 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_lr1e-5` e2 | lr 1e-05, 4 epochs | 0.011585 | P1 ✓ P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_lr1e-5` e3 | lr 1e-05, 4 epochs | 0.011554 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `x_lr1e-5` e4 | lr 1e-05, 4 epochs | 0.011548 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✗ f5e7 F10 ✗ f5e7 |  |
| `x_lr2e-5` e1 | lr 2e-05, 4 epochs | 0.011562 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ |  |
| `x_lr2e-5` e2 | lr 2e-05, 4 epochs | 0.011445 | P1 ✓ P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `x_lr2e-5` e3 | lr 2e-05, 4 epochs | 0.011399 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✗ d4c4 F10 ✓ |  |
| `x_lr2e-5` e4 | lr 2e-05, 4 epochs | 0.011391 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_anc10` e1 | lr 5e-05, 4 epochs, anchors x10 (trees) | 0.010843 | P1 ✗ d7d8q P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `x_anc10` e2 | lr 5e-05, 4 epochs, anchors x10 (trees) | 0.010649 | P1 ✗ g4e3 P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `x_anc10` e3 | lr 5e-05, 4 epochs, anchors x10 (trees) | 0.010573 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_anc10` e4 | lr 5e-05, 4 epochs, anchors x10 (trees) | 0.010559 | P1 ✓ P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_anc30` e1 | lr 0.0001, 4 epochs, anchors x30 (trees) | 0.010535 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ | pass (warning: X3 missed once, solved in both reruns) |
| `x_anc30` e2 | lr 0.0001, 4 epochs, anchors x30 (trees) | 0.010283 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_anc30` e3 | lr 0.0001, 4 epochs, anchors x30 (trees) | 0.010187 | P1 ✗ d7d8r P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `x_anc30` e4 | lr 0.0001, 4 epochs, anchors x30 (trees) | 0.010172 | P1 ✗ g4e3 P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `x_dense3` e1 | lr 0.0001, 4 epochs, anchors x3 (dense trees) | 0.007967 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ |  |
| `x_dense3` e2 | lr 0.0001, 4 epochs, anchors x3 (dense trees) | 0.007779 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_dense3` e3 | lr 0.0001, 4 epochs, anchors x3 (dense trees) | 0.007711 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ | fail: P2 missed and missed again in a rerun |
| `x_dense3` e4 | lr 0.0001, 4 epochs, anchors x3 (dense trees) | 0.007701 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_dense3lo` e1 | lr 5e-05, 4 epochs, anchors x3 (dense trees) | 0.008146 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `x_dense3lo` e2 | lr 5e-05, 4 epochs, anchors x3 (dense trees) | 0.007998 | P1 ✗ d7d8q P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✗ f5e7 |  |
| `x_dense3lo` e3 | lr 5e-05, 4 epochs, anchors x3 (dense trees) | 0.007942 | P1 ✗ d7d8r P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_dense3lo` e4 | lr 5e-05, 4 epochs, anchors x3 (dense trees) | 0.007933 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_anc30lo` e1 | lr 5e-05, 4 epochs, anchors x30 (trees) | 0.010789 | P1 ✓ P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✗ a4a3 · famous at 5 s 10/12 |  |
| `x_anc30lo` e2 | lr 5e-05, 4 epochs, anchors x30 (trees) | 0.010589 | P1 ✗ g4e3 P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 12/12 |  |
| `x_anc30lo` e3 | lr 5e-05, 4 epochs, anchors x30 (trees) | 0.010511 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 10/12 |  |
| `x_anc30lo` e4 | lr 5e-05, 4 epochs, anchors x30 (trees) | 0.010499 | P1 ✓ P4 ✓ X3 ✗ h4b4 P6 ✗ d4c4 F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 12/12 |  |
| `x_anc100` e1 | lr 0.0001, 4 epochs, anchors x100 (trees) | 0.010467 | P1 ✗ d7d8r P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 10/12 |  |
| `x_anc100` e2 | lr 0.0001, 4 epochs, anchors x100 (trees) | 0.010234 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 11/12 |  |
| `x_anc100` e3 | lr 0.0001, 4 epochs, anchors x100 (trees) | 0.010155 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 10/12 |  |
| `x_anc100` e4 | lr 0.0001, 4 epochs, anchors x100 (trees) | 0.010138 | P1 ✓ P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✗ a4a3 · famous at 5 s 12/12 |  |
| `x_anc30hi` e1 | lr 0.0002, 4 epochs, anchors x30 (trees) | 0.010227 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✓ P2 ✓ · famous at 5 s 11/12 |  |
| `x_anc30hi` e2 | lr 0.0002, 4 epochs, anchors x30 (trees) | 0.009933 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 12/12 |  |
| `x_anc30hi` e3 | lr 0.0002, 4 epochs, anchors x30 (trees) | 0.009828 | P1 ✓ P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 11/12 |  |
| `x_anc30hi` e4 | lr 0.0002, 4 epochs, anchors x30 (trees) | 0.009813 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✗ d4c4 F10 ✗ d4c4 X1 ✗ c7d7 P2 ✓ · famous at 5 s 11/12 |  |
| `x_dense10` e1 | lr 0.0001, 4 epochs, anchors x10 (dense trees) | 0.007910 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 10/12 |  |
| `x_dense10` e2 | lr 0.0001, 4 epochs, anchors x10 (dense trees) | 0.007753 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✗ d4c4 F10 ✗ d4c4 X1 ✓ P2 ✓ · famous at 5 s 11/12 |  |
| `x_dense10` e3 | lr 0.0001, 4 epochs, anchors x10 (dense trees) | 0.007695 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✓ P2 ✓ · famous at 5 s 11/12 |  |
| `x_dense10` e4 | lr 0.0001, 4 epochs, anchors x10 (dense trees) | 0.007684 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 11/12 |  |
| `x_dense10lo` e1 | lr 5e-05, 4 epochs, anchors x10 (dense trees) | 0.008092 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 11/12 |  |
| `x_dense10lo` e2 | lr 5e-05, 4 epochs, anchors x10 (dense trees) | 0.007950 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 10/12 |  |
| `x_dense10lo` e3 | lr 5e-05, 4 epochs, anchors x10 (dense trees) | 0.007896 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✓ P2 ✗ a4a3 · famous at 5 s 11/12 |  |
| `x_dense10lo` e4 | lr 5e-05, 4 epochs, anchors x10 (dense trees) | 0.007886 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✓ P2 ✓ · famous at 5 s 11/12 |  |
| `x_both` e1 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees) | 0.007593 | P1 ✗ d7d8q P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 11/12 |  |
| `x_both` e2 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees) | 0.007408 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ · famous at 5 s 11/12 |  |
| `x_both` e3 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees) | 0.007352 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✗ d4c4 X1 ✗ c7d7 P2 ✓ · famous at 5 s 10/12 |  |
| `x_both` e4 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees) | 0.007341 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✓ P2 ✓ · famous at 5 s 11/12 | pass |
| `x_x1a` e1 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x1 (X1 trees) | 0.006151 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 10/12 |  |
| `x_x1a` e2 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x1 (X1 trees) | 0.006010 | P1 ✓ P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✓ P2 ✓ X1b ✓ · famous at 5 s 12/12 |  |
| `x_x1a` e3 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x1 (X1 trees) | 0.005962 | P1 ✓ P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `x_x1a` e4 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x1 (X1 trees) | 0.005954 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✗ d4c4 F10 ✗ d4c4 X1 ✓ P2 ✓ X1b ✓ · famous at 5 s 11/12 |  |
| `x_x1b` e1 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.006132 | P1 ✗ g4e3 P4 ✗ e8d7 X3 ✓ P6 ✗ d4c4 F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 12/12 |  |
| `x_x1b` e2 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.005993 | P1 ✓ P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✓ P2 ✓ X1b ✓ · famous at 5 s 11/12 |  |
| `x_x1b` e3 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.005951 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `x_x1b` e4 | lr 0.0001, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.005942 | P1 ✓ P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `x_x1c` e1 | lr 5e-05, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.006274 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✗ d4c4 X1 ✗ c7d7 P2 ✓ X1b ✓ · famous at 5 s 12/12 |  |
| `x_x1c` e2 | lr 5e-05, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.006154 | P1 ✗ g4e3 P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✓ P2 ✗ a4a3 X1b ✓ · famous at 5 s 11/12 |  |
| `x_x1c` e3 | lr 5e-05, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.006114 | P1 ✗ d7d8r P4 ✓ X3 ✓ P6 ✓ F10 ✗ d4c4 X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `x_x1c` e4 | lr 5e-05, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.006107 | P1 ✓ P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✓ P2 ✗ a4a3 X1b ✗ c7d7 · famous at 5 s 12/12 |  |
| `x_x1d` e1 | lr 0.0002, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.005971 | P1 ✓ P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✓ · famous at 5 s 10/12 |  |
| `x_x1d` e2 | lr 0.0002, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.005835 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✓ P2 ✓ X1b ✓ · famous at 5 s 11/12 |  |
| `x_x1d` e3 | lr 0.0002, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.005792 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 10/12 |  |
| `x_x1d` e4 | lr 0.0002, 4 epochs, anchors x30 (trees), anchors x3 (dense trees), anchors x3 (X1 trees) | 0.005783 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ X1b ✗ c7d7 · famous at 5 s 12/12 |  |
| `x_mid10` e1 | lr 0.0001, 4 epochs, anchors x10 (trees) | 0.010602 | P1 ✓ P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✓ P2 ✓ P3 ✓ X1b ✓ · famous at 5 s 10/12 |  |
| `x_mid10` e2 | lr 0.0001, 4 epochs, anchors x10 (trees) | 0.010343 | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ X1 ✓ P2 ✓ P3 ✓ X1b ✓ · famous at 5 s 10/12 |  |
| `x_mid10` e3 | lr 0.0001, 4 epochs, anchors x10 (trees) | 0.010247 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✓ P2 ✓ P3 ✓ X1b ✓ · famous at 5 s 12/12 |  |
| `x_mid10` e4 | lr 0.0001, 4 epochs, anchors x10 (trees) | 0.010230 | P1 ✗ d7d8r P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ P3 ✗ b3a4 X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `x_mid20` e1 | lr 0.0001, 4 epochs, anchors x20 (trees) | 0.010563 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ P3 ✓ X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `x_mid20` e2 | lr 0.0001, 4 epochs, anchors x20 (trees) | 0.010308 | P1 ✓ P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✗ a4a3 P3 ✓ X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `x_mid20` e3 | lr 0.0001, 4 epochs, anchors x20 (trees) | 0.010212 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ X1 ✗ d3d4 P2 ✓ P3 ✓ X1b ✗ d3d4 · famous at 5 s 11/12 |  |
| `x_mid20` e4 | lr 0.0001, 4 epochs, anchors x20 (trees) | 0.010196 | P1 ✓ P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ X1 ✗ c7d7 P2 ✓ P3 ✓ X1b ✗ c7d7 · famous at 5 s 11/12 |  |
| `main` e1 | the plan's main run (lr 0.0001) | 0.011117 | P1 ✓ P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ | fail: missed P4, X3 |
| `main` e2 | the plan's main run (lr 0.0001) | 0.010842 | P1 ✗ d7d8q P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✓ | fail: missed P1, X3 |
| `main` e3 | the plan's main run (lr 0.0001) | 0.010746 | P1 ✓ P4 ✓ X3 ✗ h4b4 P6 ✓ F10 ✓ |  |
| `main` e4 | the plan's main run (lr 0.0001) | 0.010727 | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✓ P6 ✓ F10 ✓ |  |
| `x_blend10` | 0.1 of `main` epoch 4, the rest v4.7.0 |  | P1 ✗ d7d8q P4 ✓ X3 ✓ P6 ✓ F10 ✓ |  |
| `x_blend05` | 0.05 of `main` epoch 4, the rest v4.7.0 |  | P1 ✗ d7d8q P4 ✗ e8d7 X3 ✗ h4b4 P6 ✓ F10 ✓ |  |

Validation losses are comparable only between runs on the same files (the anchor runs' validation positions include anchors, held at v4.7.0's own scores).

**Full gate `blend50`** (`nets/s1/blend50.nnue`): **FAIL** — fast tests failed: hash_option_sets_the_table_size; slow tests failed: hash_option_sets_the_table_size; P1 0/8 (baseline 8/8); P4 0/8 (baseline 8/8); X1 0/8 (baseline 5/8); X3 6/8 (baseline 8/8); studies total 54 < baseline 75

- Tests (fast): failed hash_option_sets_the_table_size; v4.7.0's net in the same run: pass.
- Tests (slow, AGGRO_SLOW_TESTS=1): failed hash_option_sets_the_table_size; v4.7.0's net in the same run: pass.
- Studies: **54** (v4.7.0 in the same gate: 75).

| Position | Solved | v4.7.0 | Candidate runs |
|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 0/8 ✗ | 8/8 | d7d8q -340 · d7d8q -357 · d7d8q -346 · g4e3 -424 · d7d8q -353 · g4e3 -347 · g4e5 -352 · d7d8q -344 |
| P1b Plaskett, 3.Bc2+ | 8/8 | 7/8 | d1c2 379 · d1c2 379 · d1c2 379 · d1c2 379 · d1c2 379 · d1c2 379 · d1c2 379 · d1c2 379 |
| P2 Topalov-Shirov, ...Bh3 | 8/8 | 8/8 | f5h3 253 · f5h3 253 · f5h3 253 · f5h3 253 · f5h3 253 · f5h3 253 · f5h3 253 · f5h3 253 |
| P3 Asauskas-Malisauskas, Qf6+ | 8/8 | 8/8 | f3f6 688 · f3f6 688 · f3f6 716 · f3f6 716 · f3f6 716 · f3f6 688 · f3f6 721 · f3f6 716 |
| P5 Penrose (fortress) | draw 8/8 | draw 8/8 | 0 0 0 0 0 0 0 0 (v4.7.0: 0 0 0 0 0 0 0 0) |
| P6 Weird Check, 1.Rd6+ | 8/8 | 8/8 | d4d6 644 · d4d6 644 · d4d6 586 · d4d6 586 · d4d6 586 · d4d6 586 · d4d6 586 · d4d6 586 |
| P7 Friedel, 1.Ba4+ | 8/8 | 8/8 | c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 |
| P4 Salai, 1.f4 | 0/8 ✗ | 8/8 | e8d7 181 · e8d7 181 · e8d7 181 · e8d7 181 · e8d7 181 · e8d7 181 · e8d7 181 · e8d7 181 |
| X1 Amann, 1.Qd8 | 0/8 ✗ | 5/8 | d3d4 -4 · c7d7 -38 · c7d7 -38 · d3d4 -4 · d3d4 -4 · d3d4 -4 · d3d4 -4 · d3d4 -4 |
| X2 1.Nc6 | 8/8 | 7/8 | b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 |
| X3 1.Rxh1 | 6/8 ✗ | 8/8 | h4h1 -123 · h4h1 -170 · h4b4 -167 · h4h1 -228 · h4h1 -114 · h4h1 -114 · h4h1 -113 · h4b4 -226 |
| X4 Smyslov, 1.f6 | 0/8 | 0/8 | c6c7 148 · c6c7 148 · c6c7 148 · c6c7 148 · c6c7 148 · c6c7 148 · c6c7 148 · c6c7 148 |

- Famous at 30 s: 12/12 (v4.7.0 in the same gate: 12).
- Famous at 5 s: 11/12 (v4.7.0 in the same gate: 11), missed F12 g4f3 cp 256.
- Match: not played (the candidate had already failed: fast tests failed: hash_option_sets_the_table_size; slow tests failed: hash_option_sets_the_table_size; P1 0/8 (baseline 8/8); P4 0/8 (baseline 8/8); X1 0/8 (baseline 5/8); X3 6/8 (baseline 8/8); studies total 54 < baseline 75).
- Scale: slope 0.9975 over 24391 positions of `data/s1/gen_0.bin` (every 100th).
- Bench: 175521 nodes, 468056 nps (v4.7.0 binary on the same host: 170599 nodes, 434094 nps).

**Full gate `blend25`** (`nets/s1/blend25.nnue`): **FAIL** — P1 0/8 (baseline 8/8); P6 2/8 (baseline 8/8); studies total 66 < baseline 72; famous at 30 s: 11 < baseline 12

- Tests (fast): pass.
- Tests (slow, AGGRO_SLOW_TESTS=1): pass.
- Studies: **66** (v4.7.0 in the same gate: 72).

| Position | Solved | v4.7.0 | Candidate runs |
|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 0/8 ✗ | 8/8 | g4e3 -278 · g4e3 -278 · g4e3 -278 · g4e3 -278 · g4e3 -278 · g4e3 -278 · g4e3 -278 · g4e3 -278 |
| P1b Plaskett, 3.Bc2+ | 8/8 | 4/8 | d1c2 377 · d1c2 370 · d1c2 349 · d1c2 389 · d1c2 367 · d1c2 462 · d1c2 403 · d1c2 423 |
| P2 Topalov-Shirov, ...Bh3 | 8/8 | 8/8 | f5h3 273 · f5h3 273 · f5h3 267 · f5h3 267 · f5h3 267 · f5h3 267 · f5h3 267 · f5h3 273 |
| P3 Asauskas-Malisauskas, Qf6+ | 8/8 | 8/8 | f3f6 884 · f3f6 884 · f3f6 870 · f3f6 870 · f3f6 870 · f3f6 826 · f3f6 870 · f3f6 870 |
| P5 Penrose (fortress) | draw 8/8 | draw 8/8 | -50 -50 -50 -50 -50 0 -50 -50 (v4.7.0: 0 0 0 0 0 0 0 0) |
| P6 Weird Check, 1.Rd6+ | 2/8 ✗ | 8/8 | f5e7 409 · f5e7 409 · f5e7 409 · d4d6 503 · f5e7 409 · d4d6 826 · f5e7 409 · f5e7 409 |
| P7 Friedel, 1.Ba4+ | 8/8 | 8/8 | c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 |
| P4 Salai, 1.f4 | 8/8 | 8/8 | f3f4 225 · f3f4 225 · f3f4 225 · f3f4 225 · f3f4 225 · f3f4 225 · f3f4 225 · f3f4 225 |
| X1 Amann, 1.Qd8 | 8/8 | 6/8 | c7d8 130 · c7d8 130 · c7d8 130 · c7d8 130 · c7d8 130 · c7d8 130 · c7d8 130 · c7d8 130 |
| X2 1.Nc6 | 8/8 | 6/8 | b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 · b8c6 -59 |
| X3 1.Rxh1 | 8/8 | 8/8 | h4h1 126 · h4h1 126 · h4h1 126 · h4h1 191 · h4h1 126 · h4h1 126 · h4h1 191 · h4h1 126 |
| X4 Smyslov, 1.f6 | 0/8 | 0/8 | c6c7 148 · c6c7 148 · c6c7 148 · c6c7 148 · c6c7 148 · c6c7 132 · c6c7 68 · c6c7 132 |

- Famous at 30 s: 11/12 (v4.7.0 in the same gate: 12), missed F10 f5e7 cp 409.
- Famous at 5 s: 12/12 (v4.7.0 in the same gate: 9).
- Match: not played (the candidate had already failed: P1 0/8 (baseline 8/8); P6 2/8 (baseline 8/8); studies total 66 < baseline 72; famous at 30 s: 11 < baseline 12).
- Scale: slope 1.0063 over 24391 positions of `data/s1/gen_0.bin` (every 100th).
- Bench: 128519 nodes, 413244 nps (v4.7.0 binary on the same host: 170599 nodes, 421232 nps).

**Full gate `x_anc30_e1`** (`nets/s1/x_anc30/cand.e1.nnue`): **FAIL** — X1 5/8 (baseline 7/8); famous at 5 s: 11 < baseline 12

- Tests (fast): pass.
- Tests (slow, AGGRO_SLOW_TESTS=1): pass.
- Studies: **74** (v4.7.0 in the same gate: 74).

| Position | Solved | v4.7.0 | Candidate runs |
|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 8/8 | 8/8 | g4f6 513 · g4f6 522 · g4f6 524 · g4f6 508 · g4f6 531 · g4f6 517 · g4f6 504 · g4f6 523 |
| P1b Plaskett, 3.Bc2+ | 8/8 | 7/8 | d1c2 405 · d1c2 427 · d1c2 416 · d1c2 380 · d1c2 417 · d1c2 392 · d1c2 400 · d1c2 373 |
| P2 Topalov-Shirov, ...Bh3 | 8/8 | 8/8 | f5h3 250 · f5h3 250 · f5h3 265 · f5h3 250 · f5h3 250 · f5h3 265 · f5h3 250 · f5h3 265 |
| P3 Asauskas-Malisauskas, Qf6+ | 8/8 | 8/8 | f3f6 854 · f3f6 854 · f3f6 854 · f3f6 854 · f3f6 864 · f3f6 854 · f3f6 854 · f3f6 854 |
| P5 Penrose (fortress) | draw 8/8 | draw 8/8 | 0 0 0 0 0 0 0 0 (v4.7.0: 0 0 0 0 0 0 0 0) |
| P6 Weird Check, 1.Rd6+ | 8/8 | 8/8 | d4d6 685 · d4d6 693 · d4d6 685 · d4d6 693 · d4d6 693 · d4d6 693 · d4d6 685 · d4d6 693 |
| P7 Friedel, 1.Ba4+ | 8/8 | 8/8 | c2a4 130 · c2a4 130 · c2a4 130 · c2a4 130 · c2a4 130 · c2a4 130 · c2a4 130 · c2a4 130 |
| P4 Salai, 1.f4 | 8/8 | 8/8 | f3f4 180 · f3f4 180 · f3f4 180 · f3f4 180 · f3f4 180 · f3f4 180 · f3f4 180 · f3f4 180 |
| X1 Amann, 1.Qd8 | 5/8 ✗ | 7/8 | c7d8 130 · c7d8 130 · c7d7 -38 · c7d8 130 · c7d8 130 · c7d8 130 · c7d7 -38 · c7d7 -38 |
| X2 1.Nc6 | 8/8 | 7/8 | b8c6 -58 · b8c6 -58 · b8c6 -58 · b8c6 -58 · b8c6 -58 · b8c6 -58 · b8c6 -58 · b8c6 -58 |
| X3 1.Rxh1 | 5/8 | 5/8 | h4h1 -119 · h4h1 -256 · h4h1 -112 · h4b4 -412 · h4b4 -392 · h4h1 -119 · h4b4 -398 · h4h1 -112 |
| X4 Smyslov, 1.f6 | 0/8 | 0/8 | c6c7 140 · c6c7 140 · c6c7 140 · c6c7 140 · c6c7 140 · c6c7 140 · c6c7 131 · c6c7 140 |

- Famous at 30 s: 12/12 (v4.7.0 in the same gate: 12).
- Famous at 5 s: 11/12 (v4.7.0 in the same gate: 12), missed F9 g3h3 cp 260.
- Match: not played (the candidate had already failed: X1 5/8 (baseline 7/8); famous at 5 s: 11 < baseline 12).
- Scale: slope 0.9880 over 24391 positions of `data/s1/gen_0.bin` (every 100th).
- Bench: 148722 nodes, 578684 nps (v4.7.0 binary on the same host: 170599 nodes, 592357 nps).

**Full gate `x_both_e4`** (`nets/s1/x_both/cand.e4.nnue`): **FAIL** — X1 4/8 (baseline 7/8)

- Tests (fast): pass.
- Tests (slow, AGGRO_SLOW_TESTS=1): pass.
- Studies: **76** (v4.7.0 in the same gate: 72).

| Position | Solved | v4.7.0 | Candidate runs |
|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 8/8 | 8/8 | g4f6 402 · g4f6 539 · g4f6 433 · g4f6 492 · g4f6 417 · g4f6 408 · g4f6 387 · g4f6 435 |
| P1b Plaskett, 3.Bc2+ | 8/8 | 8/8 | d1c2 384 · d1c2 384 · d1c2 401 · d1c2 384 · d1c2 384 · d1c2 384 · d1c2 384 · d1c2 384 |
| P2 Topalov-Shirov, ...Bh3 | 8/8 | 8/8 | f5h3 258 · f5h3 256 · f5h3 256 · f5h3 258 · f5h3 258 · f5h3 262 · f5h3 262 · f5h3 262 |
| P3 Asauskas-Malisauskas, Qf6+ | 8/8 | 8/8 | f3f6 846 · f3f6 762 · f3f6 840 · f3f6 823 · f3f6 862 · f3f6 855 · f3f6 782 · f3f6 846 |
| P5 Penrose (fortress) | draw 8/8 | draw 8/8 | 0 0 0 0 0 0 0 0 (v4.7.0: 0 0 0 0 0 0 0 0) |
| P6 Weird Check, 1.Rd6+ | 8/8 | 8/8 | d4d6 563 · d4d6 563 · d4d6 490 · d4d6 563 · d4d6 563 · d4d6 563 · d4d6 573 · d4d6 563 |
| P7 Friedel, 1.Ba4+ | 8/8 | 8/8 | c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 · c2a4 180 |
| P4 Salai, 1.f4 | 8/8 | 8/8 | f3f4 317 · f3f4 317 · f3f4 317 · f3f4 317 · f3f4 317 · f3f4 317 · f3f4 317 · f3f4 317 |
| X1 Amann, 1.Qd8 | 4/8 ✗ | 7/8 | c7d7 -38 · c7d8 431 · c7d8 389 · c7d8 389 · c7d7 -38 · c7d8 389 · c7d7 -38 · c7d7 -38 |
| X2 1.Nc6 | 8/8 | 8/8 | b8c6 -50 · b8c6 -50 · b8c6 -50 · b8c6 -50 · b8c6 -50 · b8c6 -50 · b8c6 -50 · b8c6 -50 |
| X3 1.Rxh1 | 8/8 | 1/8 | h4h1 189 · h4h1 174 · h4h1 -114 · h4h1 174 · h4h1 180 · h4h1 174 · h4h1 174 · h4h1 174 |
| X4 Smyslov, 1.f6 | 0/8 | 0/8 | c6c7 52 · c6c7 52 · c6c7 52 · c6c7 52 · c6c7 52 · c6c7 52 · c6c7 52 · c6c7 52 |

- Famous at 30 s: 12/12 (v4.7.0 in the same gate: 12).
- Famous at 5 s: 12/12 (v4.7.0 in the same gate: 12).
- Match: not played (the candidate had already failed: X1 4/8 (baseline 7/8)).
- Scale: slope 0.9845 over 24391 positions of `data/s1/gen_0.bin` (every 100th).
- Bench: 173072 nodes, 461525 nps (v4.7.0 binary on the same host: 170599 nodes, 506228 nps).

**Statistical full gate `x_both_e4`** (`nets/s1/x_both/cand.e4.nnue`): **FAIL** — studies: P3 solved 16/24 (v4.7.0 24/24, and 40/40 in its earlier runs here; p = 0.0000)

- Tests (fast): pass.
- Tests (slow, AGGRO_SLOW_TESTS=1): pass.
- Puzzles, the statistical gate: 24 runs of every study and 12 of every famous position at each limit, the candidate and v4.7.0 side by side; a position or a total fails when the candidate's count is lower than v4.7.0's at p < 0.02 (one-sided exact tests; against all of v4.7.0's runs on this machine where it has never missed). Totals: studies **220/264** (v4.7.0 216/264, p = 0.805), famous at 30 s **142/144** (144/144, p = 0.239), famous at 5 s **137/144** (135/144, p = 0.857).

| Position | Limit | Candidate | v4.7.0 | p | Candidate's misses |
|---|---|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 30 s | 24/24 | 24/24 (+45/45 earlier) | 1.000 |  |
| P1b Plaskett, 3.Bc2+ | 30 s | 24/24 | 24/24 | 1.000 |  |
| P2 Topalov-Shirov, ...Bh3 | 30 s | 24/24 | 24/24 (+41/41 earlier) | 1.000 |  |
| P3 Asauskas-Malisauskas, Qf6+ | 30 s | 16/24 ✗ | 24/24 (+40/40 earlier) | 0.000 | g3h3 ×8 |
| P5 Penrose (fortress) | 30 s | draw 24/24 | draw 24/24 (+40/40 earlier) | 1.000 |  |
| P6 Weird Check, 1.Rd6+ | 30 s | 22/24 | 24/24 (+41/41 earlier) | 0.070 | d4c4 ×2 |
| P7 Friedel, 1.Ba4+ | 30 s | 24/24 | 24/24 (+40/40 earlier) | 1.000 |  |
| P4 Salai, 1.f4 | 30 s | 24/24 | 24/24 (+44/44 earlier) | 1.000 |  |
| X1 Amann, 1.Qd8 | 30 s | 20/24 | 14/24 | 0.988 | c7d7 ×4 |
| X2 1.Nc6 | 30 s | 19/24 | 24/24 | 0.025 | b8d7 ×5 |
| X3 1.Rxh1 | 30 s | 23/24 | 10/24 | 1.000 | h4b4 ×1 |
| X4 Smyslov, 1.f6 | 30 s | 0/24 | 0/24 | 1.000 | c6c7 ×24 |
| F9  | 30 s | 10/12 | 12/12 (+8/8 earlier) | 0.133 | g3h3 ×2 |
| F9  | 5 s | 5/12 | 5/12 | 0.660 | g3h3 ×7 |
| F10  | 5 s | 12/12 | 11/12 | 1.000 |  |
| F12  | 5 s | 12/12 | 11/12 | 1.000 |  |

Famous positions both solved in every run: 20 of 24 (position × limit).

- Check of the gate, not part of it: v4.7.0's odd-numbered runs judged against its even-numbered ones by the same rules (half the runs): pass.
- Match: not played (the candidate had already failed: studies: P3 solved 16/24 (v4.7.0 24/24, and 40/40 in its earlier runs here; p = 0.0000)).
- Scale: slope 0.9845 over 24391 positions of `data/s1/gen_0.bin` (every 100th).
- Bench: 173072 nodes, 471585 nps (v4.7.0 binary on the same host: 170599 nodes, 495927 nps).

**Statistical full gate `x_anc30_e1`** (`nets/s1/x_anc30/cand.e1.nnue`): **FAIL** — match: cap of 3000 games reached, Elo -9.7 (< 0: fail)

- Tests (fast): pass.
- Tests (slow, AGGRO_SLOW_TESTS=1): pass.
- Puzzles, the statistical gate: 24 runs of every study and 12 of every famous position at each limit, the candidate and v4.7.0 side by side; a position or a total fails when the candidate's count is lower than v4.7.0's at p < 0.02 (one-sided exact tests; against all of v4.7.0's runs on this machine where it has never missed). Totals: studies **237/264** (v4.7.0 205/264, p = 1.000), famous at 30 s **144/144** (144/144, p = 1.000), famous at 5 s **135/144** (137/144, p = 0.350).

| Position | Limit | Candidate | v4.7.0 | p | Candidate's misses |
|---|---|---|---|---|---|
| P1 Plaskett, 1.Nf6+ | 30 s | 24/24 | 24/24 (+69/69 earlier) | 1.000 |  |
| P1b Plaskett, 3.Bc2+ | 30 s | 24/24 | 22/24 | 1.000 |  |
| P2 Topalov-Shirov, ...Bh3 | 30 s | 24/24 | 24/24 (+65/65 earlier) | 1.000 |  |
| P3 Asauskas-Malisauskas, Qf6+ | 30 s | 24/24 | 24/24 (+64/64 earlier) | 1.000 |  |
| P5 Penrose (fortress) | 30 s | draw 24/24 | draw 24/24 (+64/64 earlier) | 1.000 |  |
| P6 Weird Check, 1.Rd6+ | 30 s | 24/24 | 24/24 (+65/65 earlier) | 1.000 |  |
| P7 Friedel, 1.Ba4+ | 30 s | 24/24 | 24/24 (+64/64 earlier) | 1.000 |  |
| P4 Salai, 1.f4 | 30 s | 24/24 | 24/24 (+68/68 earlier) | 1.000 |  |
| X1 Amann, 1.Qd8 | 30 s | 24/24 | 15/24 | 1.000 |  |
| X2 1.Nc6 | 30 s | 24/24 | 24/24 | 1.000 |  |
| X3 1.Rxh1 | 30 s | 21/24 | 0/24 | 1.000 | h4b4 ×3 |
| X4 Smyslov, 1.f6 | 30 s | 0/24 | 0/24 | 1.000 | c6c7 ×24 |
| F9  | 5 s | 4/12 | 5/12 | 0.500 | f3f4 ×5, g3h3 ×3 |
| F10  | 5 s | 11/12 | 12/12 | 0.500 | d4c4 ×1 |

Famous positions both solved in every run: 22 of 24 (position × limit).

- Check of the gate, not part of it: v4.7.0's odd-numbered runs judged against its even-numbered ones by the same rules (half the runs): pass.
- Match against v4.7.0: 3000 games, 1362 / 192 / 1446, Elo **-9.7** (95%: -21.7 to +2.2), LLR -1.27 (-2.94, 2.94): cap of 3000 games reached, Elo -9.7 (< 0: fail). Pairs (LL, LD, WL+DD, WD, WW): [341, 101, 668, 81, 309]. Unusual endings: 0.
- Games with a sacrifice: candidate 2992 (99.7%), v4.7.0 2990 (99.7%) of 3000.
- Scale: slope 0.9880 over 24391 positions of `data/s1/gen_0.bin` (every 100th).
- Bench: 148722 nodes, 457606 nps (v4.7.0 binary on the same host: 170599 nodes, 472573 nps).

**Decision: stopped.** Every candidate of this stage failed (above); `aggro.nnue` stays the last accepted net.

<!-- auto:end -->

## Stage 1 outcome: what regressed

No candidate passed. Eight nets were tested (each listed in full above); the result is the
v4.7.0 net unchanged, as the plan provides.

| Candidate | How it was made | Gate | Below v4.7.0 (which solved these every time) |
|---|---|---|---|
| `main` epoch 1 | lr 1e-4, 1 epoch (val loss 0.011117) | quick: fail | P4, X3 |
| `main` epoch 2 | lr 1e-4, 2 epochs (0.010842) | quick: fail | P1, X3 |
| `blend50` | parent + epoch 4 (0.010727), half each | full: fail | test `hash_option_sets_the_table_size`; P1 0/8, P4 0/8, X1 0/8 (v4.7.0 5/8), X3 6/8; studies 54 vs 75 |
| `blend25` | 75% parent, 25% epoch 4 | full: fail | P1 0/8, P6 2/8; studies 66 vs 72; famous at 30 s 11 vs 12 (F10) |
| `half` epoch 1, 2 | lr 5e-5, 2 epochs (0.011392, 0.011330) | quick: fail, fail | P1, P4; P1, P4 |
| `anchor` epoch 1, 2 | the same plus 383,686 anchor positions from the puzzle trees | quick: fail, fail | P1, F10; P1, P6, P4, X3 |

Every miss was checked against v4.7.0 on the same host right after (quick gates) or in the same
gate (full gates): v4.7.0 solved every one of them. So these are the nets, not the host.

- **P1 (Plaskett, 1.Nf6+)** is lost by 7 of the 8 candidates, among them the 25% blend, whose
  static evaluations differ from v4.7.0's by a few centipawns. The candidates play 1.d8=Q or
  1.Ne3 with a losing score in all of their runs; v4.7.0 plays 1.Nf6+ (+4.4 to +5.0) in all of
  its runs, in every measurement so far.
- **P4 (Salai, 1.f4)** is lost by 5 candidates, **X3 (1.Rxh1)** by 4, **P6 (1.Rd6+)** by 2.
- **Static evaluations hardly move.** The net's own score of the studies' start positions and
  the positions after the key move and after the move played instead:

  | Position | v4.7.0 | main e2 | main e4 | half e2 | anchor e2 | blend25 |
  |---|---|---|---|---|---|---|
  | P1 start | -339 | -367 | -342 | -355 | -349 | -343 |
  | P1 after 1.Nf6+ | 210 | 231 | 266 | 234 | 220 | 213 |
  | P1 after 1.d8=Q | -678 | -612 | -579 | -644 | -659 | -675 |
  | P4 after 1.f4 | -274 | -256 | -235 | -266 | -266 | -271 |
  | X3 after 1.Rxh1 | 481 | 415 | 403 | 458 | 464 | 473 |

  The studies are won or lost by the 30 s search, 13+ plies deep, and that tips with small
  changes anywhere in the tree. Fine-tuning moves the net in the direction of its own games,
  and in that direction these positions tip the wrong way, even a quarter of the way along.
- **What held:** scale (slope 0.998 and 1.006), tests except the one above, Penrose (8/8), and
  the famous positions at 5 s (the 25% blend solved 12 of 12, v4.7.0 9 in the same gate).
  Validation loss fell from 0.01112 to 0.01073 over the main run's four epochs. No match was
  played: every candidate had failed before it.
- **One test** depends on the net: `hash_option_sets_the_table_size` wants a depth-12 search
  with a 1 MB hash to fill more than 800 per mille of it; with the 50% blend it filled 772.

Time used: Stage 1's datagen 7.4 h (three segments: the driver was restarted once to load
fixed gate code, and the container restarted once), the rest 1.8 h.

## Outside the plan: what was tried, and what the gate measures

Asked to try something else after Stage 1 stopped. The rules stay: AggroChess's own data
only, fine-tuning from v4.7.0's net, tests and gate thresholds untouched, and every candidate
through the official quick gate and full gate. The table of every variant is in Stage 1's
generated section above (`tools/retrain/explore.py`).

**What was tried.** 16 more training runs on Stage 1's 10M positions, 4 epochs each:
learning rates down to 1e-5; v4.7.0's own puzzle search trees as anchors (held at v4.7.0's
own evaluation), repeated up to 100 times; the same trees ten times denser (3.7M positions);
and, for X1, its tree a hundred times denser (3.6M positions). Plus 10% and 5% blends. With
the main run's epochs, 70 checkpoints. Each was screened once at 30 s on the positions that
had been lost (P1, P4, X3, P6, F10; later also X1, P2 and the famous positions at 5 s).

- A control first: v4.7.0's own net, loaded from its file the way every candidate is,
  solved all five screen positions twice. The way candidates are run is sound.
- Even the smallest steps lose studies: one epoch at learning rate 1e-5 loses P1 and P4; a
  5% blend loses P1, P4 and X3. Which studies a net loses changes from one epoch to the next
  with no trend. This is what the engine's authors found in v4.6 ("every such net moved one
  or another of the other studies (they hang on small evaluation differences)",
  `trainer/themes/README.md`).
- 3 of the 70 checkpoints passed the screen and went to the official quick gate; 2 passed it
  and went to the full gate; both failed it:
  - `x_anc30` e1 (anchors x30, lr 1e-4, 1 epoch): studies 74 (v4.7.0 74), P1, P4, P6 8/8,
    famous 12/12 at 30 s; failed on X1 5/8 (v4.7.0 7/8) and famous at 5 s 11/12 (12/12).
  - `x_both` e4 (anchors x30 and the dense trees x3, lr 1e-4, 4 epochs): studies **76**
    (v4.7.0 72), X3 8/8 (v4.7.0 1/8), famous 12/12 at 30 s and at 5 s; failed on X1 alone,
    4/8 (v4.7.0 7/8).

**What the gate measures on this machine.** v4.7.0 has now been measured five times (Stage
0 and in each full gate, always the same binary, the same 3 processes, nothing else
running). Its own results:

| v4.7.0 measured in | P1 | P1b | P2 | P3 | P6 | P7 | P4 | X1 | X2 | X3 | X4 | Studies | Famous 30 s | Famous 5 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 0 | 8 | 7 | 8 | 8 | 8 | 8 | 8 | 7 | 8 | 8 | 0 | 78 | 12 | 11 |
| gate of `blend50` | 8 | 7 | 8 | 8 | 8 | 8 | 8 | 5 | 7 | 8 | 0 | 75 | 12 | 11 |
| gate of `blend25` | 8 | 4 | 8 | 8 | 8 | 8 | 8 | 6 | 6 | 8 | 0 | 72 | 12 | 9 |
| gate of `x_anc30` e1 | 8 | 7 | 8 | 8 | 8 | 8 | 8 | 7 | 7 | 5 | 0 | 74 | 12 | 12 |
| gate of `x_both` e4 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 7 | 8 | 1 | 0 | 72 | 12 | 12 |

Scored against each other with the full gate's rules (per position, total, famous at 30 s and
5 s), **v4.7.0 passes against itself in 4 of the 20 pairings** — before tests and the match.
X3 goes from 8/8 to 1/8, P1b from 8/8 to 4/8, famous at 5 s from 12 to 9, with no change at
all. A net exactly as good as v4.7.0 would fail the full gate about four times in five, and a
net that passes after many tries has mostly drawn a lucky measurement. So the screening was
stopped after three rounds: going on would select on noise, not on quality.

What would make the gate measure the net rather than the noise is a decision about the gate,
which the rules leave to the user (see the summary to the user of 9 December).

**Does training on this data make the net stronger at all?** For information only (not a
gate), two candidates played v4.7.0 with the gate's match settings (10s+0.1s, 1 thread,
the gate's openings in pairs, `tools/retrain/match_batched.py`), 600 games each:

| Candidate vs v4.7.0 | Games | W / D / L | Pairs (0, ½, 1, 1½, 2) | Elo (95%) | LLR (−10, 0) | Sacrifice rate cand / v4.7.0 |
|---|---|---|---|---|---|---|
| main run e4 (the plan's settings) | 600 | 290 / 55 / 255 | 57, 22, 122, 27, 72 | +20 (−7 to +47) | 1.33 | 99.8% / 99.2% |
| `x_both` e4 (the closest full-gate fail) | 600 | 287 / 47 / 266 | 58, 15, 137, 28, 62 | +12 (−14 to +38) | 0.97 | 100.0% / 99.7% |

Both lean stronger and neither is proven so: each interval still includes 0, and neither SPRT
reached a decision. Both keep sacrificing as often as v4.7.0. So training on AggroChess's own
self-play data does not cost strength or style and probably adds a little. What it moves is
the puzzle results, and those, as above, the gate cannot yet tell from noise.

## The statistical gate (chosen by the user on 10 December)

Asked to choose between ending with v4.7.0's net, keeping the gate as written, and a gate that
measures the net rather than the noise, the user chose the last, with these numbers (proposed
before any candidate was run with them). Only the full gate's puzzle checks change; the quick
gate, the tests, the match, the sacrifice rate, the scale, the bench, the remedies and v4.7.0 as
the reference for every stage stay as the plan wrote them (`pipeline.GATE2`, `judge2`).

- **Runs**: 24 of every study (was 8) and 12 of every famous position at 30 s and at 5 s (was 1),
  the candidate and v4.7.0 taking turns in one pool of 3 processes, each position's runs spread
  over the whole gate (about 2.5 hours, was 35 minutes).
- **A position fails** (every study, Penrose's draw verdict, every famous position at each limit)
  when the candidate solves it fewer times than v4.7.0 and a one-sided Fisher exact test gives
  p < 0.02. Where v4.7.0 has never missed the position on this machine, all of its runs count
  (its side of every gate, the Stage 0 runs and its reruns in quick gates): P1, say, then fails at
  3 misses in 24.
- **A total fails** (studies, famous at 30 s, famous at 5 s) when it is below v4.7.0's in the same
  gate at p < 0.02 (an exact test position by position).
- **Not part of the gate, a check of it**: v4.7.0's odd-numbered runs judged against its
  even-numbered ones by the same rules.

What it does, from a model of v4.7.0's 40 runs per study (binomial, rates pooled or gate by
gate): a net exactly as good as v4.7.0 fails it about 5% of the time (the plan's checks: about
75%, even side by side). A study v4.7.0 always solves and the candidate solves half the time
fails it almost always; three times in four, about 84%; X1 down from 80% to 50%, about 55%; the
four hard studies each 15 points lower, 60-80%. Small losses can pass: one study down from 100%
to 90% fails only about a third of the time.

The four Stage 1 full gates, judged by these rules on their 8 runs: `blend50` and `blend25` fail
(P1 0/8 against 8/8, a real loss); `x_anc30` e1 and `x_both` e4 pass. So those two are gated
again with the full 24 runs, `x_both` e4 first (the most training, 4 epochs, and the better
earlier gate), then `x_anc30` e1 (`explore.py regate`). The first that passes is Stage 1's net
and Stage 2 starts as the plan says; if both fail, the run stops with v4.7.0's net.

## Stage 1 under the statistical gate: outcome

Both candidates were gated with the full 24 runs, v4.7.0 side by side, then (for the one that
passed the puzzles) the plan's match. Details in Stage 1's generated section above.

| | `x_both` e4 | `x_anc30` e1 |
|---|---|---|
| Tests, fast and slow | pass | pass |
| Studies total (v4.7.0 in the same gate) | 220/264 (216) | **237/264 (205)** |
| Positions below v4.7.0 at p < 0.02 | **P3 16/24** (v4.7.0 24/24, and 40/40 before) | none |
| Famous at 30 s / 5 s (v4.7.0) | 142/144 (144) / 137/144 (135) | 144/144 (144) / 135/144 (137) |
| Scale slope | 0.985 | 0.988 |
| Match against v4.7.0 | not played | **3000 games, 1362 / 192 / 1446, Elo -9.7 (95%: -21.7 to +2.2)**, LLR -1.27: the cap reached below 0 |
| Sacrifice rate (v4.7.0) | | 99.7% (99.7%) |
| Verdict | fail (P3) | fail (match) |

- `x_both` e4 solved P3 in all 12 of its runs before a container restart at 00:04 and in 4 of 12
  after it (it played `g3h3` instead; its two misses of F9 at 30 s were the same move), while
  v4.7.0 solved P3 every time on both hosts. Its study and famous totals were level or better,
  and X1 and X3 clearly better (20/24 against 14, 23/24 against 10).
- `x_anc30` e1 kept every puzzle and gained on the hard ones (X1 24/24 against 15, X3 21/24
  against 0), but over 3000 games it was about 10 Elo weaker than v4.7.0. The plan passes a
  match that reaches the cap only with Elo >= 0.
- In both gates v4.7.0's odd-numbered runs passed against its even-numbered ones, as the gate
  should let them.

**What Stage 1 shows.** On these 10M self-play positions, the candidates fall on one side or the
other of a trade-off. Fine-tuning as the plan says gains strength (the main run, e4: +20 Elo,
95% -7 to +47, in 600 games) but loses studies v4.7.0 never misses, P1 and P4 above all, in
every run, not by chance. Holding the net to v4.7.0's own puzzle trees (`x_anc30`: the trees
repeated 30 times, one epoch) keeps the puzzles and improves the hard ones, but costs about
10 Elo; in between (`x_both`, the trees and a denser copy, four epochs) loses P3 on one host.
No candidate both kept the puzzles and stayed as strong as v4.7.0, so none is accepted and
`aggro.nnue` is v4.7.0's net. Stages 2-6 were not started: the plan does not move to a new
stage's data from a failed one.


## Round 4: anchors in between (chosen by the user on 11 December)

Stage 1's candidates fall on either side of a trade-off: no anchors (the plan's main run) is
stronger but loses P1 and P4; v4.7.0's puzzle trees repeated 30 times (`x_anc30`, 11.5M of every
epoch's 21.5M samples, 53%) keep the puzzles but cost about 10 Elo. Round 4 tries the middle,
with the rules fixed here before any result (`explore.py run4`):

- Two runs from v4.7.0's net at the plan's rate (1e-4), 4 epochs, every epoch kept: the trees
  repeated 10 times (`x_mid10`, 28% of the samples) and 20 times (`x_mid20`, 43%).
- Every checkpoint is screened once: P1, P4, X3, P6, F10, X1, P2 and now P3 at 30 s, X1 a
  second time, the famous positions at 5 s (at least 11 of 12). All must pass.
- Screen passers go through the official quick gate. Those that pass it go to the statistical
  full gate (unchanged), in this order: less anchor weight first, then the later epoch first
  (the later epochs have learned more of the data, and strength came with that). At most three
  full gates; the first pass becomes Stage 1's net and Stage 2 starts as the plan says. If none
  passes, the run stops with v4.7.0's net.

**Outcome.** No checkpoint passed the screen, so none went on to the quick gate, and the run stops
with v4.7.0's net (`nets/STOPPED.json`):

| Checkpoint | Missed in the screen (move played) |
|---|---|
| `x_mid10` e1 | P4 (`e8d7`), X3 (`h4b4`), famous at 5 s 10/12 |
| `x_mid10` e2 | P1 (`d7d8q`), famous at 5 s 10/12 |
| `x_mid10` e3 | P1 (`d7d8q`), P4 (`e8d7`) |
| `x_mid10` e4 | P1 (`d7d8r`), P4 (`e8d7`), X1 twice (`c7d7`), P3 (`b3a4`) |
| `x_mid20` e1 | P1 (`d7d8q`), P4 (`e8d7`), X3 (`h4b4`), X1 twice (`c7d7`) |
| `x_mid20` e2 | P4 (`e8d7`), X3 (`h4b4`), X1 twice (`c7d7`), P2 (`a4a3`) |
| `x_mid20` e3 | P1 (`d7d8q`), P4 (`e8d7`), X1 twice (`d3d4`) |
| `x_mid20` e4 | P4 (`e8d7`), X3 (`h4b4`), X1 twice (`c7d7`) |

P4 was missed by 7 of the 8 checkpoints and P1 by 5, always with the moves the plain fine-tune
plays (`e8d7`, `d7d8q`); v4.7.0 has solved both in every one of its 68 and 69 runs here. So the
puzzles held only with the anchors at 30 times or more, and even there only after one epoch
(`x_anc30` e2-e4 lost P1 and P4 too), which is the net that was about 10 Elo weaker. On this
data and at these settings no middle ground turned up: Stage 1 has no net that keeps v4.7.0's
puzzles and its strength, and `aggro.nnue` stays v4.7.0's.
