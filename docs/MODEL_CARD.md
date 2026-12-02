# Model card: chessnet base

The network the engine plays with, released as **`chessnet-base-e1-20261126`** (preset
`base`, encoding version 1, trained on 2026-11-26) with chessnet 1.0.0. The file is
`base-best.pt` (42 MB, SHA-256 `370248af...`), attached to the
[v1.0.0 release](https://github.com/NikaAtanelishvili/chess-ai/releases/tag/v1.0.0) with its
ONNX export and the dataset's `manifest.json`. `chessnet download-weights` fetches and
checks it; [TRAINING.md](TRAINING.md#reproducing-the-released-network) says how it was made.
The same weights are on Hugging Face as
[nikaata007/chessnet-base](https://huggingface.co/nikaata007/chessnet-base)
(`model.safetensors`, `config.json` and the same ONNX file, tag `v1.0.0`; the tag `v1.1.0`
adds `model.fp16.onnx`, the same network with half-precision weights), with a card
generated from the recorded values (`chessnet hf-card`); `wide` is
[nikaata007/chessnet-wide](https://huggingface.co/nikaata007/chessnet-wide).

## Model

- **Architecture:** SE-ResNet with 10 residual blocks of 128 filters (squeeze-excitation
  ratio 4), a convolutional policy head with 4,672 move logits (73 move types x 64
  squares, AlphaZero's encoding) and a win/draw/loss value head; 3,526,092 parameters.
- **Input:** 19 planes of 8 x 8 from the side to move's perspective (pieces, castling,
  en passant, halfmove clock); `ENCODING_VERSION` 1. Details in
  [ARCHITECTURE.md](ARCHITECTURE.md).
- **Use in the engine:** priors for PUCT search and leaf values `P(win) - P(loss)`; or the
  policy alone (`Mode policy`).

## Training data

1,000,000 rated standard games from the Lichess open database (October 2026), both players
rated 2000 or more, base time of at least 3 minutes, ended normally or on time, at least 20
plies. Split by game: 77.1M training positions, 785k validation, 799k test. Each position
is labelled with the move played from it and the game's result for the side to move.
Recipe and figures: [TRAINING.md](TRAINING.md#data-recipe).

## Training

Supervised learning: policy cross-entropy (label smoothing 0.05) plus 0.5 x the WDL
cross-entropy, AdamW (learning rate 1e-3, warmup and cosine decay), batch 2048, 5 epochs,
fp16 on one Kaggle T4: 10.1 GPU hours (the whole project used about 24.5, the rest for
evaluation; see [TRAINING.md](TRAINING.md#gpu-hours-used)). The checkpoint is the one with
the lowest validation loss, at step 182,500 of 187,860.

On 51,200 positions from held-out games:

| Metric | Value |
|--------|------:|
| Top-1 / top-3 / top-5 move accuracy | 54.7% / 82.9% / 91.6% |
| Top-1, White / Black to move | 54.3% / 55.2% |
| WDL accuracy | 57.7% (always "win": 45.4%) |
| Value loss (cross-entropy) | 0.848 (constant label frequencies: 0.961) |

The value head is calibrated: positions given a 0.8 to 0.9 chance of winning are won
83% of the time. It is most informative in endgames and close to a coin flip in openings,
where human games are.

## Intended use and limitations

- Playing and analysis through UCI (`chessnet-uci`) or `chessnet play`; research and
  teaching.
- It imitates 2000+ rated humans: the policy proposes human moves, and the value is the
  outcome humans reach from a position, not a theoretical evaluation.
- The network does not calculate. Tactics come from the search, which is slow in Python:
  about 400 to 500 playouts per second on a laptop CPU, 1,300 on a T4. Strength grows by
  about 94 Elo per doubling of the playouts.
- Its rating is measured against limited-strength Stockfish, on Stockfish's UCI_Elo scale.
  That is not a human rating and is not comparable with FIDE or Lichess ratings (see the
  ladder below); a Lichess bot rating would be the real-world check.
- No opening book, tablebases or pondering. Standard chess only (no Chess960). Positions
  unlike human games, such as a missing queen in the starting setup, are judged poorly.

## Evaluation

`chessnet eval --suite quick|full` writes `eval/results/<checkpoint>.<suite>.json`, PGNs
of every game, and the tables below. Matches start from 50 balanced openings, each played
once with each colour. Elo differences come with 95% confidence intervals. Puzzles are
scored on the first move of the solution, by Lichess rating. `chessnet ladder` places MCTS
on Stockfish's UCI_Elo scale and measures strength against playouts (last section).

<!-- eval: base-best quick -->
### base-best.pt, quick suite

2026-11-27, 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (cpu, 1 worker(s)), chessnet 0.2.0.dev0. 50 balanced openings, each played with both colours.

| Match | Games | W / D / L | Score | Elo (95% CI) | Target |
|-------|------:|-----------|------:|--------------|--------|
| policy vs random | 20 | 16 / 4 / 0 | 90.0% | +382 (+255 to +761) | score >= 98% |
| policy-safe vs random | 20 | 20 / 0 / 0 | 100.0% | ≥ +287 (perfect score, upper bound undefined) | score >= 98% |
| MCTS 400 vs policy | 20 | 20 / 0 / 0 | 100.0% | ≥ +287 (perfect score, upper bound undefined) | score > 55% |

Puzzles, first move: 500 from lichess_puzzles_500.csv.

| Player | <=1000 | 1001-1500 | 1501-2000 | >2000 | All |
|--------|---:|---:|---:|---:|---:|
| policy | 84.8% | 73.6% | 62.4% | 44.0% | 66.2% |
| mcts-200 | 99.2% | 91.2% | 82.4% | 69.6% | 85.6% |
<!-- end eval: base-best quick -->

<!-- eval: base-best full -->
### base-best.pt, full suite

2026-11-27, 2 x Tesla T4 (cuda, 4 worker(s)), chessnet 0.2.0.dev0. 50 balanced openings, each played with both colours.

| Match | Games | W / D / L | Score | Elo (95% CI) | Target |
|-------|------:|-----------|------:|--------------|--------|
| policy vs random | 100 | 95 / 5 / 0 | 97.5% | +636 (+525 to +975) | score >= 98% |
| policy-safe vs random | 100 | 100 / 0 / 0 | 100.0% | ≥ +566 (perfect score, upper bound undefined) | score >= 98% |
| MCTS 400 vs policy | 100 | 100 / 0 / 0 | 100.0% | ≥ +566 (perfect score, upper bound undefined) | score > 55% |
| MCTS 800 vs Stockfish UCI_Elo 1320 | 50 | 50 / 0 / 0 | 100.0% | ≥ +446 (perfect score, upper bound undefined) | non-zero score |
| MCTS 800 vs Stockfish Skill Level 0 | 50 | 50 / 0 / 0 | 100.0% | ≥ +446 (perfect score, upper bound undefined) | - |
| wide-best vs base, 800 playouts each | 50 | 12 / 25 / 13 | 49.0% | -7 (-76 to +62) | - |
| wide-best vs base, 1 s per move each | 50 | 13 / 29 / 8 | 55.0% | +35 (-27 to +99) | - |
| wide-best vs base, 1 s per move each (laptop CPU) | 20 | 0 / 2 / 18 | 5.0% | -512 (≤ -353, lower bound undefined) | - |

Puzzles, first move: 2000 sampled from lichess_db_puzzle.csv.zst (seed 0).

| Player | <=1000 | 1001-1500 | 1501-2000 | >2000 | All |
|--------|---:|---:|---:|---:|---:|
| policy | 82.8% | 69.2% | 55.6% | 49.2% | 64.2% |
| mcts-800 | 99.4% | 98.0% | 92.2% | 84.6% | 93.5% |

The Kaggle run hung after MCTS 800 vs Stockfish UCI_Elo 1320 (fixed since). That match's results were recovered from the kernel log; its PGN was lost.

policy-safe vs random was played on 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (cpu), 1 game at a time.

wide-best vs base, 1 s per move each was played 2 games at a time.

wide-best vs base, 1 s per move each (laptop CPU) was played on 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz (cpu), 1 game at a time.
<!-- end eval: base-best full -->

### What the full suite shows

- **Against a random mover** (target: a 98% score) the raw policy scores 97.5%: 95 wins,
  5 draws (4 stalemates, 1 threefold repetition) and no losses. Policy-safe, the policy
  mode the engine ships (UCI `Mode policy`, `chessnet play --mode policy`), wins all 100
  games. **Decision (owner, 2026-11-28):** the 1.0.0 release counts policy-safe for this
  target, because it is what the engine plays in policy mode; the raw network's 97.5% is
  reported next to it so that the baseline stays visible.
- **Search over the policy:** MCTS with 400 playouts wins all 100 games against the raw
  policy (target: above 55%).
- **Stockfish at its weakest:** in Stockfish 16, `UCI_Elo 1320` converts to skill level
  0.0, the same setting as `Skill Level 0`, so the two matches face the same opponent. Their
  games differ because Stockfish's weakened move choice is random (seeded from the clock):
  no game of one match has the result and length of the same game in the other. MCTS 800
  won all 100 games, each by checkmate, which puts it at least 566 Elo above that level
  (95%). That is a floor, as the target (a non-zero score) intended, not a rating.
- **Wide vs base at equal playouts** (800 each, GPU): 12 / 25 / 13, no measurable
  difference (-7 Elo, -76 to +62). Per playout, wide's 2 epochs give as strong a network
  as base's 5.
- **Wide vs base at equal time:** on a T4, one game per GPU at 1 s per move each, wide
  scores 55% (+35, -27 to +99, not significant), most likely because the Python search
  loop, not the network, sets the pace on the GPU. On the laptop CPU wide loses 18 of 20
  (5%, -512, -inf to -353): there the network is most of the cost, and wide completes
  about 257 playouts in a 1 s move against base's 490. On a CPU, base is the network to
  play with.
- **Puzzles:** search lifts first-move accuracy from 64.2% (policy) to 93.5% (MCTS 800),
  and the gain grows with difficulty: +16.6 points at 1000 and below, +28.8 at 1001-1500,
  +36.6 at 1501-2000 and +35.4 above 2000. The policy alone falls from 82.8% to 49.2%
  across the buckets; MCTS 800 still finds the first move of 84.6% of puzzles rated above
  2000. Each bucket has 500 puzzles, so each figure is within about +-0.7 to +-4.4 points
  (95%).

<!-- eval: base-best ladder -->
### base-best.pt, Stockfish ladder, MCTS 800 and playout scaling

2026-11-27, 2 x Tesla T4 (cuda, 4 worker(s)), chessnet 0.2.0.dev0. MCTS 800 against Stockfish 16 with `UCI_LimitStrength`, 1 s per Stockfish move; 50 balanced openings, each played with both colours. Ratings are on Stockfish 16's UCI_Elo scale, which it anchors to CCRL engine ratings (goldfish 1.13 = 2000, games at 60 s + 0.6 s): an engine rating, not a FIDE or Lichess one.

| Stockfish UCI_Elo (skill level) | Games | W / D / L | Score | Elo difference (95% CI) |
|---------------------------------|------:|-----------|------:|-------------------------|
| 1500 (1.5) | 40 | 40 / 0 / 0 | 100.0% | ≥ +407 (perfect score, upper bound undefined) |
| 1700 (2.8) | 40 | 40 / 0 / 0 | 100.0% | ≥ +407 (perfect score, upper bound undefined) |
| 1900 (3.8) | 40 | 35 / 4 / 1 | 92.5% | +436 (+315 to +803) |
| 2100 (4.6) | 40 | 33 / 2 / 5 | 85.0% | +301 (+186 to +531) |
| 2300 (5.5) | 40 | 33 / 1 / 6 | 83.8% | +285 (+169 to +508) |
| 2500 (6.8) | 40 | 20 / 7 / 13 | 58.8% | +61 (-35 to +169) |
| 2700 (8.9) | 40 | 9 / 14 / 17 | 40.0% | -70 (-165 to +15) |

**Rating of MCTS 800 on Stockfish's scale: 2557 (95% CI 2493 to 2622)**, the maximum-likelihood fit to all 280 ladder games. It scored 50% or more up to UCI_Elo 2500, and less from 2700.

Strength against playouts, each budget against Stockfish at UCI_Elo 2300 (the level nearest 50% for MCTS 800 when the curve was played):

| Playouts | Games | W / D / L | Score | Elo vs UCI_Elo 2300 | Stockfish scale (95% CI) |
|---------:|------:|-----------|------:|---------------:|--------------------------|
| 50 | 32 | 7 / 5 / 20 | 29.7% | -150 | 2150 (2010 to 2277) |
| 100 | 32 | 11 / 7 / 14 | 45.3% | -33 | 2267 (2144 to 2388) |
| 200 | 32 | 7 / 9 / 16 | 35.9% | -100 | 2200 (2068 to 2322) |
| 400 | 32 | 15 / 7 / 10 | 57.8% | +55 | 2355 (2234 to 2480) |
| 800 | 40 | 33 / 1 / 6 | 83.8% | +285 | 2585 (2450 to 2747) |
| 1600 | 32 | 26 / 2 / 4 | 84.4% | +293 | 2593 (2442 to 2781) |

A straight line in log2(playouts) describes the points (fit p = 0.20): **+94 Elo per doubling of the playouts (95% CI +62 to +129)**. A curve adds nothing significant (p = 0.21).

![Rating against playouts on Stockfish's scale](../eval/results/base-best.ladder.svg)

The rating and the scaling points have likelihood-ratio intervals; the ladder table's intervals are the match tables' (normal approximation, Wilson for a sweep).

The 800-playout point is the ladder's match at UCI_Elo 2300.

Played in 2 runs: UCI_Elo 1500, 1700, 1900, 2100 and 2300 on 2026-11-27 (2 x Tesla T4, commit 9d55d22); UCI_Elo 2500 and 2700 on 2026-11-28 (2 x Tesla T4, commit 598b637).
<!-- end eval: base-best ladder -->

<!-- eval: base-best ladder-1600 -->
### base-best.pt, Stockfish ladder, MCTS 1600

2026-11-28, 2 x Tesla T4 (cuda, 4 worker(s)), chessnet 0.2.0.dev0. MCTS 1600 against Stockfish 16 with `UCI_LimitStrength`, 1 s per Stockfish move; 50 balanced openings, each played with both colours. Ratings are on Stockfish 16's UCI_Elo scale, which it anchors to CCRL engine ratings (goldfish 1.13 = 2000, games at 60 s + 0.6 s): an engine rating, not a FIDE or Lichess one.

| Stockfish UCI_Elo (skill level) | Games | W / D / L | Score | Elo difference (95% CI) |
|---------------------------------|------:|-----------|------:|-------------------------|
| 2100 (4.6) | 40 | 37 / 2 / 1 | 95.0% | +512 (≥ +367, upper bound undefined) |
| 2300 (5.5) | 40 | 34 / 2 / 4 | 87.5% | +338 (+218 to +613) |
| 2500 (6.8) | 40 | 29 / 6 / 5 | 80.0% | +241 (+140 to +399) |
| 2700 (8.9) | 40 | 12 / 14 / 14 | 47.5% | -17 (-107 to +70) |

**Rating of MCTS 1600 on Stockfish's scale: 2688 (95% CI 2617 to 2762)**, the maximum-likelihood fit to all 160 ladder games. It scored 50% or more up to UCI_Elo 2500, and less from 2700.
<!-- end eval: base-best ladder-1600 -->

### What the ladders and the scaling curve show

- **Ratings, now bracketed:** MCTS 800 scored 58.8% at UCI_Elo 2500 and 40% at 2700, and
  MCTS 1600 scored 80% at 2500 and 47.5% at 2700, so both 50% points lie inside the tested
  range. On Stockfish 16's limited-strength UCI_Elo scale, **MCTS 800 rates 2557 (95% CI
  2493 to 2622)** from 280 games at seven levels, and **MCTS 1600 rates 2688 (95% CI 2617
  to 2762)** from 160 games at four. (MCTS 800's first ladder, 1500 to 2300, had put it at
  2493 from above its top level.)
- **800 to 1,600 playouts: +131 Elo (95% CI +35 to +229)**, fitted to both ladders
  together. That agrees with the scaling curve's +94 per doubling (95% CI +62 to +129):
  no sign of flattening at the top. The curve's own 800 and 1,600 points, both 84%
  against UCI_Elo 2300, looked flat because a score that high measures Elo poorly; the
  ladders measure near 50%.
- **The levels still disagree for MCTS 800:** 1900 and 2100 imply about 2340 and 2400,
  while 2300, 2500 and 2700 agree at 2561 to 2630, and a single rating fits only
  marginally (chi-squared p = 0.07). The implied rating rises with the level: the score
  falls more slowly than the Elo model expects as Stockfish gets stronger, so UCI_Elo's
  200-point steps do not act as 200 Elo against this engine. MCTS 1600's four levels agree
  (p = 0.72).
- **What the numbers mean:** they are on Stockfish's limited-strength UCI_Elo scale.
  Stockfish 16 turns UCI_Elo into a skill level fitted to CCRL engine ratings at 60 s +
  0.6 s, and weakens itself by injecting deliberate mistakes, which a search engine
  exploits in its own way; the disagreeing levels show that the scale is not calibrated
  for this kind of opponent. **The numbers are not comparable with human FIDE or Lichess
  ratings**; a rating earned by a Lichess bot account would be the real-world check.
- **Scaling:** against UCI_Elo 2300, strength grows by **+94 Elo per doubling of the
  playouts (95% CI +62 to +129)** from 50 to 1,600, on a straight line in log2(playouts)
  fitted to every game (fit p = 0.20; a curve adds nothing significant, p = 0.21). Single
  points are only +-120 to +-170 Elo with 32 games each.
- **What 1,600 playouts cost:** on the laptop CPU (an i3-1115G4), a fresh search takes about
  2.0 s per move at 800 playouts and 4.0 s at 1,600, about 400 playouts per second (less
  within a game, where the tree and the cache carry over). On a T4, with two games sharing
  each GPU, 800 took 0.75 to 0.8 s per move and 1,600 took 1.5 s. Each doubling of the
  playouts doubles the thinking time for about +94 to +131 Elo.
