# Main-net retraining log (from v4.7.0)

Goal: fine-tune `aggro.nnue` on 200M self-play positions in six gated stages (10M, 15M, 25M, 50M,
50M, 50M new positions). A stage is accepted only if it fails no test that v4.7.0 passes and
solves no fewer puzzles than v4.7.0. Only AggroChess's own data is used.

**Status: Stage 0 done; stopped before Stage 1.** The wall-time estimate for the full plan on
this machine is about 7 days (see "Wall-time estimate"), over the 72-hour limit, so the run waits
for a decision. `aggro.nnue` is unchanged (v4.7.0, sha256 `093029724bc4…8f1d8147843`).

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

## Stages

Not started. Stage 1 waits for a decision on the time budget.
