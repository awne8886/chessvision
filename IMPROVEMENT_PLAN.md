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
