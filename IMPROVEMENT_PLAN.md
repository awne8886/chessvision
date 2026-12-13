# AggroChess: what to borrow from Stockfish, Lc0 and Torch without losing the sacrifices

Branch `claude/clever-cray-ureupy`, on top of v4.7.0 plus the audit fixes (commit `50bd721`).
Line numbers are for this branch.

## 0. Summary

AggroChess has two layers. Underneath is an **objective engine**: an NNUE plus an
alpha-beta search. On top sits the **personality**: aggression on the opponent's king,
trade aversion, the sacrifice bonus and its pressure, and the deep-think looks. Nearly every
idea worth taking from Stockfish and Torch belongs in the objective layer. Most of what Lc0
does differently (WDL, draw-aware contempt, sharpness, policy) can make the personality
smarter without making it tamer.

Three rules keep the style intact:

1. **Nothing that learns from search scores may learn from a score that carries the
   sacrifice bonus.** That covers history tables, correction history, training labels and
   time management. Otherwise the objective engine slowly "learns" that sacrifices are
   underrated and drifts away from them, or counts them twice. The prototype below follows
   this rule. Datagen already does: it runs with the personality off.
2. **Every change is accepted on two numbers, not one: Elo and the sacrifice rate.** The
   repo now has `tools/match.py`, which plays a match and counts sacrifices with the
   engine's own rule (`uci.rs` `count_sacrifices`).
3. **Re-run the studies at 30 s for anything that touches evaluation values or pruning,
   even when the match is fine.** The deep-think studies hang on hand-written values
   (fortress = 0, stalemate box, buried bishop) and on the mating-net rules. A change that
   is harmless in games can break them. Correction history did: it kept the sacrifice rate
   and passed the match, and lost Plaskett's Puzzle and Amann's study 3 times out of 3
   until it was restricted to searches shorter than a long think (§7).

Where the Elo is, roughly in order of size and of the work needed:

| # | Idea | From | Size | Work | Style risk |
|---|---|---|---|---|---|
| 1 | Bigger NNUE with king buckets, many more self-play positions, `bullet` trainer | Torch, SF, Lc0 (self-play) | large | weeks | low: improves how attacks are judged |
| 2 | Correction history, sacrifice-aware, outside long thinks (**prototyped here, `AGGRO_CORR=1`**) | SF 16-18 | medium elsewhere; not shown here (§7) | done | sacrifice rate unchanged; broke two studies until kept out of long thinks |
| 3 | Test infrastructure: SPRT with a sacrifice-rate gate; SPSA for search constants | Torch/OpenBench, fishtest | enables everything else | days | none if the personality is kept out of SPSA |
| 4 | Search refinements: continuous-history LMR, double/negative singular extensions, ProbCut, qsearch TT move and capture history, fail-high blending, ttPv | SF | medium in total | days each | low |
| 5 | Node-based time management; Lazy SMP vote at the root | SF, most engines | small–medium | a day each | none |
| 6 | Speed: the personality layer (about 10% of search speed); staged move generation; a `bench` that measures speed | SF | small | days | none |
| 7 | WDL model → draw-aware contempt and a "sharpness" term for the sacrifice bonus | Lc0 | style, not Elo | days | this one *adds* style |
| 8 | Smarter Tal's look: give time to the sacrifices whose lines keep getting better (successive halving), not equal shares | Lc0's search allocation | puzzles/long TC | days | adds style |

**v4.7.0 follow-up (§7, "v4.7.0 work order: results").** Items 1, 4, 5, 7 and 8 were built
and measured against the style gates:
- Now on by default: finer LMR with ttPv and node-share time management (both outside
  long thinks), and a 4-king-bucket net outside long thinks. Together they score
  +32 Elo at 5+0.05, with the sacrifice in 99% of games.
- Stay off: singular-extension and ProbCut changes, the qsearch changes, kept histories,
  the score-trend time management, successive halving and the sharpness-scaled bonus.

## 1. Where the engine stands (measured on this machine: Xeon 2.3 GHz, 4 vCPU, AVX2/AVX-512)

* **Speed.** About 0.96 M nodes/s on one thread in a middlegame (`go movetime 8000`,
  depth 21). That is modest for a 768→256 network, and the profile below shows where the time
  goes.
* **The personality layer costs more than the network.** `aggro_chess evalbench`:
  personality only 94 ns per evaluation, NNUE output 43 ns, NNUE incremental update 49 ns.
  The personality is added to every static evaluation (`search.rs:1459`) and calls
  `eval::compute(board, false)` (`eval.rs:450`). That still builds both sides' attack maps
  for every piece and runs the king-danger model. In a callgrind run of `bench 10`,
  `eval::compute` is 12% of all instructions; NNUE update and output together are under 3%.
  In a real search the hash table caches most evaluations, so the cost is smaller: 0.99 M
  nodes/s with the personality on against 1.08–1.11 M with it off (`x_aggression 100`,
  `go movetime 6000`, two runs each). That is about 10% of the speed.
* **`bench` doesn't measure speed.** It clears the 128 MB hash table before each of its six
  positions (`main.rs:153`), and the clearing plus first allocation is about a fifth of the
  instructions in the callgrind run. The node count (170599) is a good determinism check.
  The nps figure is mostly memset.
* **Search** (`search.rs:1675`–`2374`): PVS, aspiration windows (fixed delta 20,
  `search.rs:3990`), TT with 2-entry buckets (`search.rs:156`), check extension, RFP,
  razoring, null move (with optional verification), IIR, LMP, futility, SEE pruning,
  singular extension (+1 / −1 only, from depth 8, `search.rs:2080`–`2092`), LMR with an
  integer history term (`r -= hist / 8000`, `search.rs:2217`). Butterfly, 1- and 2-ply
  continuation and capture histories, killers and counter moves. All of them are allocated
  empty at every move (`Searcher::new`, `search.rs:1283`). qsearch orders by MVV-LVA only
  and ignores the TT move (`search.rs:2507`).
  Missing compared to Stockfish: correction history, ProbCut, double/triple and stronger
  negative singular extensions, ttPv, fail-high score blending, 4- and 6-ply continuation
  history, pawn history, history carried over between moves, staged move generation, TT
  prefetch.
* **Time management** (`uci.rs:648`): soft = time/30 + ¾·inc, hard = 4 × soft; a
  best-move-stability factor and a +30% on a falling score (`search.rs:3205`). No use of how
  the nodes were spread over the root moves.
* **Threads**: Lazy SMP; the main thread's last completed iteration decides, and helpers'
  deeper results are thrown away (`search.rs:3149`, audit item I5).
* **Network** (`nnue.rs`): (768 → 256) × 2 → SCReLU → 1 × 8 output buckets. Inputs are
  piece-square only, with no king buckets. Trained on its own self-play positions at a few
  thousand nodes a move (about 3.1 M at the v4.0 release), with a CPU trainer
  (`trainer/`, 2 threads by default).

## 2. From Stockfish: the objective search

These change the objective layer only. Each needs its own SPRT and sacrifice-rate check.
Expected sizes are what such changes usually brought in other engines. They are not
measured here, except item 2.1.

### 2.1 Correction history, sacrifice-aware — prototyped (`AGGRO_CORR=1`)

One of the most valuable search additions in Stockfish 16–18 (the Stockfish 18
announcement names it), and in most strong engines since. After each node, the gap between
the static evaluation and what the search found is learned per pawn structure and per
arrangement of each side's pieces. Later evaluations of positions with the same structure
are corrected by it. The corrected value feeds every estimate (improving, RFP, razoring,
null move, futility, stand pat). The hash table keeps the raw evaluation.

What is specific to AggroChess (`search.rs:1132`–`1205`, `1314`–`1355`, `2357`):

* **It doesn't learn at plies 0–4.** The sacrifice bonus is added at the root and at plies 2
  and 4 (`search.rs:1922`), and plies 1 and 3 receive it from their children. Learning there
  would teach the evaluation that "attacking positions are underrated by 3 pawns". That
  would double-count the bonus everywhere, and then fade as soon as a sacrifice had been
  made.
* The personality layer is in both the static and the searched values, so the correction
  doesn't learn it away. What it does learn is where the personality's king danger
  overestimates an attack that fizzles under search, which makes the sacrifices sounder.
* **Not at long thinks.** The first version corrected every search. It kept the
  sacrifice rate, but at 30 s it lost Plaskett's Puzzle and Amann's study in 3 runs out of
  3, and the Rxh1 study in 2 of 3. These are positions where the fortress, stalemate-box
  and mating-net rules fix the values the solution depends on, and a learned correction
  moved them. The correction is now only made for searches that are not long thinks
  (`deep()`, 4 s a move or more), so every long think runs exactly as before; Plaskett and
  Amann are solved again. Whether a narrower guard (no correction where a fortress rule
  or the mate prover applies) could keep it at long thinks is an open question.
* Off by default; with it off, `bench` stays at 170599 (137448 with it on).

Match result in §7.

### 2.2 Keep histories between moves — prototyped (`AGGRO_KEEPHIST=1`)

Audit item I6. The main thread's butterfly, continuation and capture histories and the
correction history are handed to the next move of the same game, halved. They are
forgotten at `ucinewgame` or when the game gets shorter. It is the cheapest
history-related gain there is, and it helps correction history most (pawn structures
persist).

### 2.3 Search refinements (one SPRT each)

| Change | Where | Note for the style |
|---|---|---|
| History in LMR at fine resolution (`r` in 1/1024 plies, `r -= statScore / ~8000` continuous, statScore = main + cont[1] + cont[2] history) | `search.rs:2199`–`2235` | Keep the explicit `attacks_zone` and check terms: they are what let quiet attacking moves through |
| Continuation history at 4 and 6 plies; pawn-structure history (SF `pawnHistory`) | `quiet_score`, `search.rs:1535` | none |
| Singular extensions: +2/+3 when far below `s_beta` (with a per-path cap), −2/−3 at cut nodes, start at depth 6 | `search.rs:2070`–`2095` | double extensions also deepen forcing sacrificial lines |
| ProbCut: captures with SEE ≥ threshold searched at depth−4 against beta+~200 | before the move loop | cuts only fail-high nodes; sacrifices are not touched |
| qsearch: TT move first, capture history in ordering, and SF's qsearch futility | `search.rs:2376`–`2575` | none |
| Fail-high blending in non-PV nodes: `(score·depth + beta) / (depth + 1)` | end of move loop | none |
| ttPv bit in the TT (node was ever on a PV): reduce less there | TT `write` | none |
| Bonus for the quiet move that led into a fail-low node ("prior countermove bonus") | after the move loop | none |
| Staged move generation: try the TT move before generating and scoring all moves | `search.rs:1904` | none; speed |
| TT: 3 entries per 32-byte bucket, prefetch the child's bucket | `search.rs:105`–`230` | none |

Things Stockfish dropped that should **stay**: the check extension (`search.rs:1681`) and
quiet checks in qsearch. They are cheap insurance for an engine whose whole point is
attacks on the king.

### 2.4 Time management and threads

* **Node-based time** (in practically every top engine): at the end of each iteration, if
  the best move used ≥ 90% of the nodes, stop at about half the soft limit; at ≤ 30%, allow
  about 1.5×. The root already counts nodes per move it could keep.
* **Lazy SMP root vote** (audit I5): use the deepest completed (depth, score) among all
  threads, or Stockfish's vote, instead of only the main thread's last completed iteration.
* The deep-think features switch on at 4 s per move (`DEEP_MIN_MS`). Most online games give
  far less than that, so in blitz the engine relies entirely on the main search, and that is
  where items 2.1–2.4 pay off.

### 2.5 Speed

* **The personality layer** (94 ns, against 43 ns for the network; about 10% of search
  speed): it only needs the engine side's attack maps and the defender's king zone, and it
  builds both sides' maps for every piece. Computing only what `full == false` uses should
  halve it, for about 5% more speed: a small gain, and free for the style.
* **Fix `bench`**: allocate and clear once, search to a deeper fixed depth, and keep the
  node count as the determinism check. Then nps becomes a usable regression number.
* AVX-512 is present on this CPU; the accumulator code relies on AVX2 auto-vectorisation.
  It is worth trying a `-C target-cpu=x86-64-v3` / `v4` build with explicit SIMD for the
  SCReLU dot, but only after the personality cost is down, since it dominates.

## 3. From Torch: process and data

Torch's code is closed. The [chess.com announcement](https://www.chess.com/news/view/torch-chess-engine)
credits open-source tooling (OpenBench, Cutechess, a PyTorch NNUE trainer), and its lead
developer wrote Ethereal and OpenBench. Its lesson is not one trick.
It is a discipline: every change on SPRT, and networks trained on very large amounts of
data.

* **SPRT for every change, with a style gate.** For each patch: SPRT for Elo, e.g.
  [0, 5] at 10+0.1 with an STC/LTC pair, plus a fixed bound on the sacrifice rate, e.g.
  "games with a sacrifice ≥ 97%" and "sacrifices per game no lower than baseline − 0.15".
  `tools/match.py` does both on one machine. For thousands of games, use fastchess or
  OpenBench and count sacrifices from the PGN with the same `count_sacrifices` function.
* **SPSA tuning of search constants only** (RFP `80·depth`, razor `200 + 150·depth`, LMP
  `(3 + d²)`, the SEE thresholds, the LMR divisor `2.25`, aspiration `20`, history bonus).
  **Keep `AGGRESSION`, `SACRIFICE_BONUS`, `SAC_FLOOR`, the pressure and the chain constants
  out of it.** Tuned for Elo alone they would drift towards zero.
* **Two networks with a purpose.** Torch ships a light and a full network. Stockfish has a
  big network and a small one for clearly unbalanced positions. AggroChess already has a
  second net for buried-bishop endings. A natural third is a **net for material-imbalanced
  positions** (≥ 2 pawns of material difference), trained on the `AGGRO_SACS` self-play
  games. Those are exactly the positions where "how much compensation does this attack
  have" is the whole question.

## 4. The network (largest single gain)

Keep the founding rule: **only AggroChess's own games**. It is the Lc0 "zero" approach and
part of what makes the engine distinct. The gains come from scale and architecture:

1. **Data.** About 3.1 M positions at v4.0. At about 1 M nodes/s, a 3000–5000-node search per
   position gives roughly 1 M positions per hour on 4 cores. 100–500 M positions is days on
   a desktop, or hours on rented cores. Iterate as Lc0 does: net N plays the games that
   train net N+1.
2. **Trainer.** Move from the CPU trainer to
   [bullet](https://github.com/jw1912/bullet), a Rust trainer widely used by open-source
   engines, or to a PyTorch trainer as Torch and Stockfish use. Either handles king buckets,
   larger hidden layers, output buckets, WDL-blend and LR schedules, and quantisation, on a
   GPU. The 32-byte record format (`datagen.rs`) converts with a short script.
3. **King buckets** (Stockfish's HalfKA idea, with horizontal mirroring): e.g. 768 × 8–16
   king buckets → 512–1024 → 1 × 8. This one matters for the style. Today the network sees
   pieces on squares, not pieces *relative to the king*, so king safety exists only as
   hidden-layer interactions. That is part of why a hand-written king-danger layer at 220%
   has to carry so much. A net that sees piece–king relations judges attacks, and the
   compensation for a sacrifice, objectively. Needs a refresh cache ("Finny table") so king
   moves don't trigger full refreshes.
4. **Distil the personality** (later, optional): once the net is bigger, train a second
   output head on `nn + personality`. The personality then costs nothing at search time.
   The cost is that it can no longer be tuned by editing a constant, so keep the
   hand-written layer as the source of truth and the head as a cache.

## 5. From Lc0: make the personality smarter, not weaker

Lc0's most relevant idea for this engine is not MCTS. It is the **WDL output** and what
it is used for: [WDL rescale/contempt](https://lczero.org/blog/2023/07/the-lc0-v0.30.0-wdl-rescale/contempt-implementation)
models a weaker opponent and steers away from draws, and [sharpness measured from W and
L](https://chessenginelab.substack.com/p/evaluating-sharpness-using-lc0s-wdl) quantifies
"double-edged".

1. **A WDL model, no new network needed.** Fit P(win), P(draw), P(loss) as logistic
   functions of (score, material on the board) on the datagen files that already exist
   (score, result, piece count). Stockfish's `win_rate_model` is the same idea. A day's work.
2. **Draw-aware contempt.** Contempt is a flat 50 cp today (`search.rs:27`). With the WDL
   model it can scale with how drawish the position is: large in dead-level endgames, near
   zero in sharp middlegames, where the trade-aversion terms already do the job. Lc0's
   "Contempt in Elo" maps directly: the engine assumes the human misses more, and that
   assumption should be largest exactly where humans go wrong, in sharp positions.
3. **Sharpness in the sacrifice bonus.** Scale the bonus by how decisive the sacrifice's line
   is: P(win) + P(loss) after it, against the quiet alternative. A sacrifice into a
   double-edged position gets the full bonus; one that heads for a drawn ending with less
   material gets less. This is a principled form of what `SAC_NEEDS_ATTACK` and the
   attack-unit scaling approximate by hand.
4. **Report honest scores** (audit B12): send `score cp` without the sacrifice bonus
   (`LAST_OBJ`), and optionally `wdl` from the model. Keep the bonus-inflated value only
   inside the pressure logic, or move the pressure logic to the objective score in an
   SPRT-checked change, as the audit suggested (I4).
5. **Best-first time allocation in Tal's look.** Lc0's search spends its visits where a line
   keeps looking good. Tal's look runs a fixed quick filter (1/12 of its budget each, cut at
   −9 pawns) and then gives the survivors equal shares in turn (`search.rs:3358`–`3520`).
   Successive halving would be the alpha-beta equivalent: search all candidates to a
   modest depth, drop the worse half, double the depth for the rest, and repeat. Deep
   sacrifices (Plaskett, Shirov's ...Bh3) would get most of the time instead of a fixed
   share. Directly a puzzle and long-time-control gain.
6. **Policy-like ordering for sacrifices (research).** Lc0 finds sacrifices partly because its
   policy head proposes them before any search. A cheap analogue is a **sacrifice history**:
   a table keyed by (piece, target square relative to the enemy king) that records which
   sacrifices held up under search, in this game and earlier ones. It would order
   `tal_candidates` and relax LMR for proven patterns. A real policy net is a much larger
   project.

What not to take from Lc0: replacing alpha-beta with MCTS. It would discard everything
the engine is built on (exact mate proofs, the mate prover, the fortress rules), and Lc0's
strength comes from a large GPU network the engine doesn't have.

## 6. Other

* **Syzygy tablebases** (Stockfish, Lc0): converting won endings after a successful
  sacrifice, and the rescue look's stalemate and fortress hunts. Optional, because it means
  extra files for users. `shakmaty-syzygy` would need a board conversion.
* **Fixed-node `datagen` with personality on for a small share of games**: not for training
  labels (which must stay objective) but for *openings*. The positions the engine reaches
  in real games are attacking positions, and the net should see many of them.

## 7. Measured here

All on this machine, 1 thread per engine, `tools/match.py`, 5 s + 0.05 s (no deep-think
features at this speed), 500 balanced openings (8 random plies, network score within
±0.6 pawns), each played from both sides. Correction history against the same binary with
it off (`--envA AGGRO_CORR=1`).

**Match (final, 800 games)**

| | correction history | baseline |
|---|---|---|
| Score | 367 W / 52 D / 381 L, 49.1% | |
| Elo | −6 (95%: −29 to +17) | |
| Games with a sacrifice | 789 / 800 (99%) | 787 / 800 (98%) |
| Sacrifices per game | 2.52 | 2.42 |

No Elo effect could be measured: the result is within noise, and the confidence interval
(±23) is wider than anything correction history is expected to gain. Stockfish-style
changes are typically worth a few to twenty Elo each, and proving that needs thousands of
games at more than one time control. So it stays off by default until a longer test
(SPRT, §3) shows a gain. What the match does show is the style: the sacrifice rate is
unchanged (99% vs 98% of games) and the sacrifices per game are, if anything, slightly
higher.

**Studies and famous sacrifices** (`tests/famous.epd`, `puzzles.epd`, `puzzles_extra.epd`;
30 s, 1 thread, `tools/epd_run.py`)

| | solved | missed |
|---|---|---|
| baseline | 22 / 23 | Smyslov 1.f6 (known) |
| correction history in every search | 19 / 23 | Plaskett 1.Nf6+, Amann 1.Qd8, Rxh1, Smyslov |
| ... the three it missed, run again twice | 1 / 6 | Plaskett 0/2, Amann 0/2, Rxh1 1/2 |
| correction history outside long thinks (committed) | Plaskett ✓, Amann ✓, Rxh1 ✗ | identical to the baseline at long thinks by construction; the baseline itself solves Rxh1 7/8 |

All twelve famous sacrifices were found in every configuration.

**Speed:** correction history reaches `bench`'s depth in 137448 nodes instead of 170599
(19% fewer), at the same speed per node within noise. Personality layer: about 10% of
search speed (§1).

### Found along the way: `score mate --27` (fixed)

During the match an engine printed `info ... score mate --27 ...`, which python-chess
rejects; other GUIs may misread it too. The cause is the sacrifice bonus's window shift.
At a node where the bonus applies, a move is searched with the window lowered by the bonus
(`wa = alpha - sb`). When alpha is already a mated score (say −29995, with the after-sacrifice
bonus of 60), the child's null window starts at 30054. That is above the best mate score
possible there, so mate-distance pruning returned it as the child's score. It came back up
the tree as −30054, below −MATE, and was printed as "mate --27".
Fixed in `search.rs` (mate-distance pruning returns `alpha.min(MATE - ply - 1)`, a fail-low
that stays in range). Test: `a_window_beyond_mate_gets_a_score_in_range` fails without the
fix. `bench` is unchanged (170599). It only affected positions where the engine was being
mated, so the effect on play is small; the effect on GUIs that parse the score was real.

### v4.7.0 work order: results

Branch `claude/beautiful-mayer-cgs5fr`, started from `claude/clever-cray-ureupy` at `c6124d2`.
Every feature has its own `AGGRO_*` switch, read in `init_experiments()`. With every switch
off, `bench` stays 170599 at every commit. The defaults flipped in separate commits
(FLMR, TM_NODES, KB4) take it to 213544. With `AGGRO_FLMR=0 AGGRO_TM_NODES=0 AGGRO_KB4=0`
it is 170599 again. `cargo test --release` passes at every commit.

**How it was measured**

- **Matches.** `tools/match.py` plays one binary against itself, with the feature on for
  side A only.
  - 1 thread per engine and 500 balanced openings, each played from both sides.
    `tools/openings.epd` has 4–8 random plies and |score| ≤ 60 cp at depth 10.
  - The 95% interval is pentanomial (from pairs).
  - Games with a sacrifice, sacrifices per game and score when it sacrificed (new in
    match.py) compare side A against side B of the same match.
  - Once FLMR passed, it was on for both sides of every later match.
  - A self-match of the base binary gave −14.6 Elo (95%: −36 to +6) over 1000 games;
    that is the noise to read the tables against.
  - That self-match also scored 47.9% vs 52.0% when it sacrificed. Differences of a few
    points in that column are noise.
- **Studies.** `tests/famous.epd` + `puzzles.epd` + `puzzles_extra.epd`, 30 s per position,
  1 thread, no Polyglot book (`epd_run.py --nobook`), 4 runs each.
- **Machine.** 4 vCPU Xeon. Three cores played the main match. The fourth ran the studies or
  a second match at concurrency 1. Datagen ran throughout at nice 10.

**Study control.** The first baseline runs (`c6124d2`, 78/92) were made beside other baseline
jobs, at a different load from the later runs. Run alone, the same binary solves P4 and X1
3/3. The comparable control is the dev binary with every switch off, run under the same
load as the feature runs: **85/92**. Its only misses were P1b 3/4, X1 2/4 and X4 0/4. Every
decision below holds against either control.

P4 and X2 depend on load. Under full load (a match on three cores, datagen, a fourth
process) both the final binary and a build from before this round's net and time changes
missed them in most runs. With the machine otherwise idle, the two binaries ran side by
side, 4 runs each, and both scored 83/92 with famous.epd 48/48 and P4 4/4. The final
binary scored P1b 3/4 and X2 2/4; the older build 4/4 and 1/4. Study counts within a
run or two of each other are noise, and only a same-load control can say otherwise.

| Task | Switch | 5+0.05 | 20+0.2 / 60+0.6 | Games with a sacrifice (A vs B) | Sacrifices per game | Score when it sacrificed | Studies, 4 runs (control 85/92) | Verdict |
|---|---|---|---|---|---|---|---|---|
| C | `AGGRO_FLMR` | **+20.2 (+5 to +35)**, 2000 | 20+0.2: **+21.5 (−6 to +49)**, 600 | 1992 vs 1991; 597 vs 598 | 2.58 vs 2.61; 2.41 vs 2.47 | 52.9% vs 47.1% | ungated: P1 0/3, X1 0/3 → `!deep()` | **passed: on by default** (`a449ad1`) |
| F | `AGGRO_QS2` | +6.6 (−8 to +21), 2000 | – | 1986 vs 1993 | 2.60 vs 2.58 | 51.1% vs 49.1% | 76/92: P1, P4, X2 0/4 → `!deep()` | failed (lower bound < −5): off |
| F | `AGGRO_QSBLEND` | +4.7 (−10 to +20), 2000 | – | 1992 vs 1986 | 2.58 vs 2.59 | 50.7% vs 49.3% | 79/92: P4, X1 0/4 → `!deep()` | failed (lower bound < −5): off |
| D | `AGGRO_SE2` | −36.0 (−63 to −9), 600 (early stop) | – | 598 vs 597 | 2.60 vs 2.47 | 45.0% vs 55.2% | 76/92: P1, P4, X1 0/4 → `!deep()` | failed: off |
| E | `AGGRO_PROBCUT` | +1.4 (−13 to +16), 2000 | – | 1988 vs 1990 | 2.63 vs 2.56 | 50.1% vs 49.8% | 66/92: **Greek gift (F8) 2/4**, P1, P4, X1, X2, X3 0/4 → `!deep()` | failed: off |
| G | `AGGRO_KEEPHIST` (÷2) | **+18.6 (+4 to +33)**, 2000 | 20+0.2: −9.3 (−36 to +17), 600 | 1986 vs 1990; 597 vs 596 | 2.56 vs 2.61; 2.48 vs 2.48 | 52.7% vs 47.4% | 88/92 | failed at 20+0.2 (Elo < −5): off |
| G | `AGGRO_KEEPHIST_DIV=4` vs ÷2 | −0.7 (−21 to +19), 1000 | – | 996 vs 995 | 2.57 vs 2.61 | 50.0% vs 49.9% | – | no difference: measured only |
| G | `AGGRO_KEEPHIST_DIV=8` vs ÷2 | −5.9 (−26 to +14), 1000 | – | 993 vs 996 | 2.56 vs 2.59 | 49.2% vs 50.8% | – | no better: measured only |
| G | `AGGRO_KEEPHIST_HELPERS` vs main thread only, Threads 2 | −1.2 (−39 to +37), 300 | – | 298 vs 298 | 2.59 vs 2.70 | 49.8% vs 50.0% | – | no difference seen: measured only |
| H | `AGGRO_TM_NODES` | **+14.3 (−0 to +29)**, 2000 | 20+0.2: −2.9 (−29 to +23), 600 | 1984 vs 1989; 594 vs 595 | 2.57 vs 2.57; 2.52 vs 2.48 | 52.2% vs 48.0% | n/a: no clock in the studies | **passed: on by default outside long thinks** (`a256e52`, `4f7dfe7`) |
| H | `AGGRO_TM_TREND` | +7.3 (−7 to +22), 2000 | – | 1989 vs 1992 | 2.56 vs 2.60 | 50.9% vs 48.8% | n/a: no clock in the studies | failed (lower bound < −5): off |
| B | `AGGRO_HALVING` | inactive (the look runs only at long thinks) | 60+0.6: −20.0 (−53 to +13), 400 | 393 vs 397 | 2.34 vs 2.21 | 46.7% vs 53.0% | **87/92**, every position ≥ control | failed (fewer games with a sacrifice; worse score when it sacrificed): off |
| A | `AGGRO_SHARP` | +9.4 (−12 to +31), 1000 | – (off at long thinks) | 998 vs 998 | **2.49 vs 2.59** | 51.4% vs 48.6% | 37/46 in 2 runs: P2 0/2, P3 1/2, F10 1/2 → `!deep()` | failed (sacrifices per game −0.10 > −0.05): off |
| I | 4 king buckets, 0.94M positions (`AGGRO_NET`) | −15.3 (−36 to +6), 1000 | – | 994 vs 997 | 2.59 vs 2.57 | 47.8% vs 52.1% | – | not shipped |
| I | 4 king buckets, 3.4M positions (`AGGRO_KB4`) | **+19.0 (+5 to +33)**, 2000 | 20+0.2: **+34.3 (+7 to +62)**, 600 | 1995 vs 1987; 598 vs 600 | 2.58 vs 2.61; 2.38 vs 2.46 | 52.6% vs 47.3% | everywhere: 66/92, **famous 44/48** (Weird Check F10/P6 0/4), X1, X2 0/4 → `!deep()` | **passed: on by default outside long thinks** (`5814780`, `e6bb2dd`) |
| I | 1 bucket, same 3.4M (control) | +23.8 (−3 to +51), 600 | – | 598 vs 598 | 2.58 vs 2.65 | 53.3% vs 46.7% | – | measured only |
| I | 4 buckets vs 1 bucket, same data | +19.1 (−8 to +47), 600 | – | 597 vs 597 | 2.54 vs 2.63 | 52.8% vs 47.3% | – | measured only |
| all | New defaults (FLMR, TM_NODES, KB4) vs all three off | **+31.7 (+11 to +53)**, 1000 | – | 994 vs 991 | 2.56 vs 2.68 | 54.5% vs 45.2% | idle, side by side with a pre-change build (`4717fc6`): 83/92 vs 83/92, famous 48/48 both | combined check |

The new defaults together keep the sacrifice in almost every game (994 vs 991). They make
0.12 fewer sacrifices per game, inside the −0.15 margin for strength features but a real
decrease, and they score 54.5% in the games where they sacrificed against 45.2%. In short,
they sacrifice slightly less often and win more of the sacrifices they make. Watch this
number in the next round.

Elo is side A against side B, with the 95% interval and the number of games. Where a row
gives two numbers per cell, the first is at 5+0.05 and the second at the longer time
control. "`!deep()`" means the study runs (made with the feature on everywhere) regressed,
so the feature is now off at long thinks (rule 6). Since then, the studies are those of the
control by construction.

**Notes per task**

- **C, FLMR** (`b330e86`, gate `ae9671e`, on by default in `a449ad1`).
  - Reductions are kept in 1/1024 ply and moved by statScore:
    2 × main history + two continuation histories, or capture history for captures.
  - Only the positive part of capture history is used for captures into the king zone, so
    a sacrifice there is never reduced more.
  - Nodes that were once on a principal variation get a ply less reduction; the ttPv flag
    is bit 15 of the TT data word.
  - Ungated, it lost P1 and X1 in all three 30 s runs, so it is off at long thinks.
  - It cleared every gate: +20 and +21 Elo, the sacrifice rate unchanged, and a better
    score in the games where it sacrificed.
- **F, QS2 and QSBLEND** (`647df2c`).
  - QS2: TT move first, captures by MVV plus capture history, futility (static eval + 200)
    that spares captures giving check, and SEE < 0 captures into the enemy king zone kept at
    the first qsearch ply, like the quiet checks.
  - QSBLEND returns (stand pat + beta) / 2 on a stand-pat fail high.
  - Both looked useful early (QS2 +39 after 320 games) and settled at +5 to +7, short of
    the −5 lower bound.
- **D, SE2** (`7d3b211`).
  - Double and triple extensions with a per-path cap, plus negative extensions.
  - Clearly worse at 5+0.05 (−36). Not investigated or tuned further. Extensions from
    depth 6 at this time control are one suspect.
- **E, ProbCut** (`2429d17`).
  - Never at plies with a sacrifice bonus, in stalemate-box or zugzwang nodes, in check, or
    when the TT fails low.
  - Even so, it cut the Greek gift line in 2 of 4 long thinks: famous.epd fell to 46/48.
    Elo-neutral at 5+0.05.
- **G, kept histories** (`0faf50f` for the variants).
  - +18.6 at 5+0.05 but −9.3 at 20+0.2, which fails the "≥ −5" rule. It stays off; the
    interval at 20+0.2 (−36 to +17) cannot tell whether it really loses there.
  - Divisors 4 and 8 and helper copies were measured against ÷2 and are no better.
  - Rule 3: the histories have always been updated at plies 0–4 inside the
    sacrifice-shifted windows. That is pre-existing behaviour, not changed here. Kept
    histories would carry those updates from move to move, which is one more reason to
    leave it off until it shows a gain at the longer time control.
- **H, time management** (`f305608`).
  - TM_NODES scales the soft limit by (1.6 − the share of the main thread's nodes spent on
    the best root move), clamped to [0.5, 1.6], after depth 6.
  - TM_TREND replaces the +30% rule with a factor from the trend of the objective score
    (best score minus the root's sacrifice bonus), clamped to [0.8, 1.4].
  - Until `4f7dfe7`, either switch also budgeted Tal's look from the full allotment. That
    part is now `AGGRO_TM_LOOK`; see below.
  - TM_NODES passed at both time controls and is on by default. TM_TREND was +7 at
    5+0.05 with a lower bound of −7, so it stays off.
  - The first default flip (`a256e52`) also turned on two things the matches never
    exercised, because Tal's look runs only at long thinks and 5+0.05 and 20+0.2 have none:
    - the look's budget from the full allotment, which also acted at fixed movetimes;
    - node-share scaling at long clock thinks, which shrinks the look's share.

    The first study run of that binary missed P4 and X2.
  - Fixed in `4f7dfe7`:
    - the look's budget is now its own switch, `AGGRO_TM_LOOK`, off and untested;
    - TM_NODES acts only outside long thinks.

    Long thinks are those of v4.7.0 again, and the final study runs below confirm it.
  - No game in any match was lost on time.
- **B, successive halving** (`1cfb889`).
  - The look's candidates get rounds of resumed iterative deepening, with a TT and a
    Searcher per candidate. The hopeless are dropped (−900 at depth 12, as the existing
    quick filter), then the better half is kept each round. The results go through the
    unchanged acceptance rule.
  - In the studies it was the best configuration: 87/92 against the control's 85/92, with
    X1 at 3/4 against 2/4.
  - In games at 60+0.6 it found the sacrifice in 4 fewer games (393 vs 397). It made more
    sacrifices per game (2.34 vs 2.21) but scored worse in the games where it sacrificed
    (46.7% vs 53.0%). Possibly the extra depth confirms sacrifices that do not work; not investigated.
  - The style gate (games with a sacrifice ≥ baseline) is not met, so it stays off.
  - It is only active with two or more candidates. That happens in a minority of moves;
    the studies have at most two.
- **A, sharpness** (`36722eb`, calibrated in `20e6852`).
  - `src/wdl.rs` is the win-rate model, fitted by `tools/fit_wdl.py` on the self-play
    records.
  - The factor is f = clamp(1 + k (raw − median), 0.6, 1.3), with raw =
    0.6 (1 − P(draw)) + 0.4 (king pressure, checks, open files).
  - It is calibrated so that f has median 1.0 (mean 1.005) over the 5213 sacrifices of the
    1000-game baseline match (`tools/sharp_calib.py`). `AGGRO_LOOKDBG` prints f at depth 10.
  - It failed on style: it lowers the bonus where the draw probability is high, and that
    removes about 0.1 sacrifices per game.
  - In the studies it does harm in two ways:
    - **Topalov–Shirov 47…Bh3:** in an ending P(draw) is high, so f falls to 0.6 and the
      bonus from 75 to 45. Lost 2 of 2.
    - **P3 and P6:** decoy sacrifices get a larger f than the right one (P3: Qf6+ 0.89,
      Rxh7 and Qxf7 1.08).
  - The draw probability says how likely a draw is, not how sharp the position is. A
    better raw sharpness would need the spread of outcomes after the sacrifice, not before
    it.
- **I, king-bucket NNUE** (code `12d3acb`, `b13c7db`; net `5814780`, on in `e6bb2dd`).
  - The code is done:
    - 4 king buckets with horizontal mirroring and a Finny table, in the new `AGN2` file
      format. The old `AGNN` format still loads unchanged.
    - Trainer support (`KB=4`) with a warm start that copies the one-bucket weights into
      every bucket.
    - Tests that incremental updates match a full refresh.
  - Datagen ran from the first day, with the personality off: 3.4M positions at 5000 nodes
    per move, on about one core at nice 10.
  - The net (`aggro-kb4.nnue`) is warm-started from `aggro.nnue` and trained 10 epochs at
    lr 5e-4, with 30% weight on game results.
  - Validation loss on held-out positions:

    | Net | 0.94M positions | 3.4M positions |
    |---|---|---|
    | current net | 0.01141 | 0.01129 |
    | 1 bucket, fine-tuned on the same data | 0.00890 | 0.00868 |
    | 4 buckets | 0.00844 | 0.00790 |

  - The output scale did not move (slope 0.98–0.99 against the current net on 2000
    positions), so `OUT_SCALE` stays at 67.
  - The 0.94M net lost −15 Elo in games. The 3.4M net gains +19 at 5+0.05 and +34 at
    20+0.2.
  - Most of the gain is the new data. A one-bucket net fine-tuned on the same positions
    gets +24 (600 games). Head to head the buckets add +19 (95%: −8 to +47).
  - With the new net everywhere, the studies lost the Weird Check (F10 = P6, 0/4), so
    famous.epd fell to 44/48. X1 and X2 also went 0/4.
  - So the new net is used only outside long thinks (`nnue::FAST_NET`, fixed for a whole
    search), and long thinks keep `aggro.nnue`. Rule 6 asks for that gate, and it keeps the
    studies those of the control.
  - Two nets now play one game: when a long think and a short one alternate, hash entries
    from the other net are reused. Their scales agree to within 1–2%. The match results
    above include this.
  - Next:
    - The 4-bucket net should be retrained on far more data: tens of millions of positions,
      not 3.4M.
    - Its loss of the Weird Check should be looked at before it replaces `aggro.nnue` at
      long thinks.
    - That is beyond this round's compute (rule 7).

**Rule deviations and other notes**

- `tools/match.py` stops early once at least N pairs are in and the upper bound of the 95%
  interval is below 0 (`--stop-fail`). Only SE2 stopped that way, at 600 games.
- Two matches were stopped by hand once their verdict was settled:
  - SHARP at 1000 games (the style gate fails on sacrifices per game);
  - KEEPHIST_HELPERS at 300 games (a measurement only).
- The SHARP studies stopped after 2 runs: P2 0/2 against 4/4 already decided them.
- `tools/match.py --threads` was added to measure helper copies (Threads 2).
- HALVING had no 5+0.05 match. Tal's look runs only at long thinks (deep mode), so at that
  time control the two sides are the same program.
- Studies run without the Polyglot book (`--nobook`). Otherwise F2 is decided by the
  book's random pick, not by the search.
- HALVING drops hopeless candidates at the existing −900 quick filter, not the −300 the
  work order suggested, to stay consistent with the look's existing give-up rule.
- QS2 keeps SEE < 0 captures into the king zone only at the first qsearch ply, like the
  quiet checks, so the extra captures stay bounded.
- The change that alternates colours pair by pair in `match.py` went into the SHARP commit
  (`36722eb`) by mistake. It is a tools change and does not affect the engine.
- `time_check.py` (`--warm`) on an idle machine: the queues were drained and datagen paused.
  The baseline already overruns:
  - `go wtime 60` (no time left) by 1–7 ms at every position, the same for every
    configuration;
  - at 4 threads, `movetime 6000` by +108 ms (worse) and +55 ms (rescue), and the rescue
    look's hard limit by +2 ms.

  The features only show the same kinds of overrun, at 4 threads:
  - TM_NODES: +3 ms on a movetime, which it does not touch;
  - HALVING: +48 ms on the rescue movetime;
  - KB4: +97 ms over the rescue look's hard limit, with 31 s on the clock.

  At 1 thread nothing goes over except `wtime 60`. The earlier runs under full load showed
  overruns of up to +157 ms for the baseline too. No match game was lost on time.
- Container restarts killed running jobs twice. Matches resume from their logs
  (`match.py --resume`), keeping complete pairs only.
- The bench rule (170599 with every switch off) cannot see changes at long thinks, because
  `bench` runs in short-think mode.

## 8. Suggested order

1. **Infrastructure (days):** fix `bench`; adopt fastchess/OpenBench with the sacrifice
   count from `tools/match.py`; agree the style gate (sacrifice rate, sacrifices per game,
   `tests/famous.epd` and `tests/puzzles*.epd` at 30 s).
2. **Cheap search gains (1–2 weeks):** correction history (2.1), kept histories (2.2),
   node-based time, Lazy SMP vote, qsearch TT move and capture history, then the 2.3 table
   one SPRT at a time. Then SPSA on the search constants.
3. **Speed (days):** personality layer at half cost, staged move generation.
4. **Network (weeks):** 100 M+ self-play positions, bullet, king buckets, a larger hidden
   layer; then the imbalance net.
5. **Personality 2.0 (weeks):** WDL model, draw-aware contempt, sharpness-scaled
   sacrifice bonus, honest reported scores, successive halving in Tal's look.

At every step, compare the sacrifice rate, the move number of the first sacrifice, and
the result of games with a sacrifice against the baseline. A stronger objective engine
refutes more speculative sacrifices: the 4.7.0 notes show the Greek gift dropped once the
look reached depth 20. The pressure mechanism will still force a sacrifice into every
game. What to watch is whether they turn into later, worse sacrifices.
