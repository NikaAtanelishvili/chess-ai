# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.1] - 2026-12-05

### Changed

- The web app has a calm, board-first design in light and dark themes: the board with
  coordinates and a slim win/draw/loss bar, chessnet's bar above it and yours below, a side
  panel that holds the game's setup before a game and its moves, chances and controls during
  one, and a header menu for the rest. Geist fonts and Lucide icons replace the retro ones.
  No new features; the Reduce effects setting gives way to the system's reduced-motion setting.
- Custom playouts are capped per device: at most what fits in about 30 seconds a move at the
  measured speed and in a memory budget for the search tree (6,144 playouts), with the
  estimated time a move shown beside the value. Every search stops at that budget, counting
  the tree reused from earlier moves. The strength list no longer marks a preset "best here".

## [1.1.0] - 2026-12-04

### Added

- Hugging Face model release. `chessnet export-safetensors` writes a checkpoint's network as
  `model.safetensors` plus `config.json`, which load without pickle and reproduce the
  checkpoint's outputs bit for bit; every `--weights` option and the UCI `Weights` option
  take them. `chessnet hf-card` writes a model card from recorded values only, listing any
  that are not recorded, and `chessnet hf-upload` (the new `hf` extra) stages and publishes
  a network, uploading only what changed and tagging it once.
- Hugging Face dataset release: `chessnet export-parquet` (the new `dataset` extra) writes
  the shards as Parquet files with readable columns in the game's own colours (FEN, the move
  in UCI and SAN, results, ply, rating, policy index, split), checking each shard's SHA-256
  and each move's legality, resumably and with a heartbeat and a wall-time limit.
  `chessnet hf-card --kind dataset` writes the dataset card, and `chessnet hf-upload --kind
  dataset` publishes the shards, the Parquet files and the card, uploading only what is
  missing. The Kaggle kernel `kaggle/hf-dataset/` runs all three on Kaggle.
- `chessnet download-weights --source hf` fetches `model.safetensors` and `config.json` from
  [nikaata007/chessnet-base](https://huggingface.co/nikaata007/chessnet-base) at the tag
  `v1.0.0`, SHA-256 checked; `--model wide` fetches chessnet-wide. The engine finds the
  Hugging Face copy when the training checkpoint is not there.
- `model.fp16.onnx` on chessnet-base, at its new tag `v1.1.0`: the same network with
  half-precision weights (7.3 MB, float32 inputs and outputs), for the browser app.
  `chessnet hf-upload` converts it reproducibly, so its SHA-256 is fixed, and publishes it
  only if it picks the same best move as PyTorch on at least 99% of 256 positions with a
  mean value difference of at most 0.01. `v1.0.0` is unchanged.
- The browser app's core in TypeScript (`web/src/core/`): the 19 input planes, the 4,672
  policy index, the legal mask, the value and the search's rules, with python-chess's
  semantics on top of chess.js (pinned, used through one adapter, checked by perft). Golden
  vectors from the Python reference (`scripts/export_golden_vectors.py`, 532 positions) hold
  it to Python exactly, and the network in ONNX Runtime Web to PyTorch's outputs; a new
  `Web` CI workflow runs them and fails if the vectors are stale.
- The browser app's engine in TypeScript (`web/src/engine/`): the PUCT search ported from
  Python (batched leaves with virtual loss, tree reuse, terminal rules with repetitions
  from the game's moves), the network as its evaluator with a cache, the model downloaded
  from the Hub at its pinned commit with a size and SHA-256 check and kept in Cache Storage,
  WebGPU when the browser has an adapter (64 leaves per call) and WebAssembly otherwise (16
  leaves, up to 2 threads), and a Web Worker with `init`, `newGame`, `position`, `go` and
  `stop` messages and progress reports. With the same evaluator it searches exactly as
  Python does: 29 search vectors match visit for visit, and v1's sign tests pass.
  `web/scripts/uci.ts` runs it as a UCI engine under Node, and
  `scripts/web_strength_parity.py` plays it against the Python engine.
- The web app's page (`web/index.html`, `web/about.html`): play chessnet on a board with
  drag, click or keyboard input, legal-move markers and a promotion dialog; strength presets
  (Instant, Normal, Strong, Max, Custom) scaled to the device by a speed measurement on the
  first visit, each showing its expected time per move; a GPU/CPU badge that explains
  itself; an evaluation bar, the engine's expected line and speed, the move list, PGN copy
  and download, starting from a FEN, takebacks, resigning, flipping the board, and light and
  dark themes. The About page gives the measured ratings with their caveat (Stockfish's
  UCI_Elo scale, not a human rating). Every colour, font and size is a design token in one
  stylesheet, and a test keeps styles out of the TypeScript. A dialog announces the end of
  a game, with Rematch and New game. The presets show their playouts per move, and the
  engine panel gives the network's speed (positions it evaluated per second, cache hits
  excluded) apart from what each move searched. Playwright tests play it in Chromium in CI.
- Deployment to a Hugging Face static Space with cross-origin isolation:
  `scripts/deploy_space.py` and the Deploy workflow. Staging gets every push to main;
  production only by a manual run. The app downloads ONNX Runtime's WebAssembly binary
  itself, checks its SHA-256 and keeps it in Cache Storage, so repeat visits load without
  the network. The site build leaves out the speed test (`pnpm build:bench` builds it).
- On GPUs without half-precision shaders (`shader-f16`), the web app runs the float32
  network on WebGPU (about 5× the processor's speed) instead of falling back to the
  processor. Software GPU renderers count as no GPU.
- The Space shows the app full-screen under Hugging Face's mini header, and the page keeps
  clear of that header when it is framed. The About page links the app's own address.
- Win, draw and loss chances through the search (as Leela): the evaluator returns the value
  head's probability of a draw, every node sums it, and search results report win, draw and
  loss for the side to move (`wdl`, and `move_wdl` for the chosen move), with win minus
  loss equal to the value. Moves, visits and values are unchanged. The UCI engine has the
  standard `UCI_ShowWDL` option (off by default), which adds `wdl W D L` in per mille to
  its info lines. The web app's outcome card and evaluation bar show White's win, draw and
  loss chances, and a finished game its result.
- The web app's new look: a retro console on notebook paper, in day and night themes that
  follow the system by default. A sidebar (an icon rail on tablets, a drawer on phones) has
  New game, Settings, About, the theme and links. The board sits in the console between
  chessnet's bar (with a playout counter while it thinks) and yours (with your captures).
  A PLAY tab chooses the colour and the strength before Start; a GAME tab shows the moves
  (each can be reviewed), the engine's speed, this move, White's chances and the expected
  line (whose first move the board draws as an arrow), and the controls. Settings switch
  the arrow, the expected line, the coordinates and the effects. Rematch swaps colours.
  The fonts (Press Start 2P, Silkscreen, VT323) and icons (pixelarticons) are served by
  the app; the About page credits them, and the app ships their licence texts.
- `chessnet hf-card --web-app <url>` also puts a "Play it in your browser" line under the
  base card's introduction. The fp16 row says that GPUs without half-precision shaders run
  `model.onnx`.

### Changed

- The `onnx` extra pins `onnxruntime` 1.32.0 and `onnxscript` 0.7.2, versions published
  before their GitHub repositories disappeared.
- `unpack_board` builds the board from its bitboards, about a quarter faster.
- Evaluation tables write an open-ended Elo interval in words: a perfect score reads
  `≥ +566 (perfect score, upper bound undefined)` instead of `+inf (+566 to +inf)`, and an
  interval open at one end `+512 (≥ +367, upper bound undefined)`.
- The Hugging Face cards say that the `e1` in a weights name is the encoding version, not
  an epoch; carry the model card's note on the matches against a random mover (policy-safe
  counts for 1.0.0); and say that `download-weights --source hf` needs chessnet 1.1 or later.
  `docs/TRAINING.md` records wide's GPU hours, which its card now shows.

### Fixed

- The model card gave base-best.pt's validation top-3 as 83.0% (the final step's); it is
  82.9%.

- Ratings and Elo differences were stored to 0.1 and rounded again for the tables, half to
  even, so a value like 2556.506 (stored as 2556.5) showed as 2556. They are now stored to
  0.01. The model card's ladder table now gives MCTS 800's rating as 2557, as the rest of
  the docs do.

## [1.0.0] - 2026-11-29

The first release with a trained network, `chessnet-base-e1-20261126`: `base-best.pt`, its
ONNX export, the dataset's `manifest.json` and `SHA256SUMS` are attached to the GitHub
release, and `chessnet download-weights` fetches and checks them. The network predicts the
move played 55% of the time on held-out games; with search it rates 2557 (MCTS 800) and
2688 (MCTS 1600) on Stockfish's limited-strength UCI_Elo scale, which is not a FIDE or
Lichess rating. Results and limitations: `docs/MODEL_CARD.md`.

### Added

- `chessnet download-weights`: the released network (and with `--onnx` its ONNX export),
  checked against the SHA-256 fixed in the code and saved where the engine looks, so a
  fresh clone can play without training.

- `chessnet train`: fp16 mixed-precision training on CUDA with warmup and cosine decay,
  validation on a fixed subset, wall-clock and end-of-epoch checkpoints, exact resume
  (including the position within an epoch), and a clean stop on SIGTERM or
  `--max-wall-time`. Logs go to the console, CSV and TensorBoard, with W&B opt-in.
  Validation metrics include the White/Black accuracy split. `compile` and `channels_last`
  config flags select `torch.compile` and the NHWC memory format.
- `scripts/benchmark_train.py`: training throughput per model, batch size, `torch.compile`
  and channels_last.
- Kaggle training kernel (`kaggle/train/`): GPU tests first, then a smoke session or the
  main run, continuing from a previous session's output. On a two-GPU machine it also
  trains an independent second run (the new `wide` preset) on the other GPU, sized by a
  short benchmark and isolated so that it cannot stop or slow the main run.
- `wide` model preset (10 blocks x 192 filters, 7,572,332 parameters).
- `chessnet.train.budget`: run-time estimates that pick the largest number of epochs that
  fits a wall-time budget.
- `scripts/benchmark_train.py --json` writes the measurements for programs, and every row
  now includes the validation (forward-only) speed.

- Search: `NetworkEvaluator` (priors over legal moves only, value for the side to move, an
  LRU cache keyed by the network input) and PUCT MCTS with batched leaf evaluation, virtual
  loss, first-play urgency, terminal scoring (repetitions over the real game history) and
  tree reuse.
- Players behind one `Player.choose(board)` interface: `RandomPlayer`, `PolicyPlayer` and
  `MCTSPlayer` (playouts or time per move, optional temperature for the first plies).
- `scripts/benchmark_search.py` and the Kaggle kernel `kaggle/search/`: search speed on CPU
  and GPU with the trained base network.
- UCI engine (`chessnet uci`, and `chessnet-uci` for GUIs): `uci`, `isready`, `ucinewgame`,
  `position`, `go` (nodes, movetime, clocks, infinite) with `stop` from a worker thread,
  options (Weights, Simulations, CPuct, Mode, LeafBatch, Device, MoveOverhead), `info` lines
  with centipawn scores, and time management that does not flag at short time controls.
- `chessnet play`: a game against the engine in the terminal.
- `chessnet export-onnx`: export a checkpoint's network to ONNX.
- MCTS: an external stop event, a node limit, progress callbacks, and the chosen move's value.
- `chessnet eval --suite quick|full`: matches over 50 balanced openings with alternating
  colours (W/D/L, score, Elo with a 95% interval, PGNs), against a random mover, the policy,
  Stockfish at its weakest settings and a second network; Lichess puzzle accuracy by rating
  bucket; `--estimate` for wall time; results in `eval/results/` and `docs/MODEL_CARD.md`.
- A 500-puzzle Lichess sample in `tests/fixtures/puzzles/`, and the Kaggle kernel
  `kaggle/eval/` for the full suite.
- `PolicySafePlayer`: the policy plus rules (take a mate in one; when the value head rates
  the position better than level, avoid moves that stalemate or allow a threefold-repetition
  claim while others exist). UCI `Mode policy` and
  `chessnet play --mode policy` now use it; the evaluation reports both it and the raw
  policy against a random mover. `chessnet eval --only` adds matches and puzzle runs to
  earlier results, which list the parts of the suite not run yet.
- Supervised evaluation runs: a game or puzzle that makes no progress for 5 minutes, takes
  more than an hour, or hits an external engine's call timeout is killed with its engines
  and recorded as an error; a heartbeat line every minute; results saved after every match;
  `chessnet eval --max-wall-time` for a clean stop, and `--heartbeat` to set the interval.
- `chessnet ladder`: MCTS 800 against Stockfish at rising UCI_Elo levels until it scores
  below 25%, a maximum-likelihood rating on Stockfish's UCI_Elo scale with a 95% interval,
  then strength against playouts (50 to 1,600) against the level nearest 50%: Elo per
  doubling from a line fitted to every game, a test for flattening, and an SVG chart for
  the model card. The Kaggle evaluation kernel runs it (`TASK = "ladder"`, several ladders
  sharing one wall-time limit); `--name` gives a run its own results and model card
  section, and `--import-results --merge` extends an earlier ladder with more levels.
- `chessnet eval --games/--label` (labelled variants of chosen matches, such as a 20-game
  run on a laptop CPU) and `--merge-results` (results from another machine, with PGNs).
  Matches with a time limit per move play one game per GPU, or one at a time on a CPU.

### Changed

- The Kaggle preprocessing kernel installs v0.1.0. Kaggle CLI setup is documented with API
  tokens (`~/.kaggle/access_token` or `KAGGLE_API_TOKEN`).
- Development Python is 3.13, matching Kaggle's GPU image; CI tests 3.11 to 3.13.
- Training defaults follow the T4 benchmark: batch 2048 with `torch.compile` on and
  channels_last off. The main Kaggle config trains the base model for 5 epochs.

### Fixed

- A full evaluation could hang forever: worker processes holding an external engine never
  exited, so the run stalled after its first Stockfish match. Workers now close their
  engines before exiting.
- Training on the CPU could differ from run to run, and a resumed run from the
  uninterrupted one: the first multithreaded call of MKL's vector math (Adam's square root)
  could compute part of its output at reduced accuracy. Training now calls MKL's vector
  math once on one thread first, and resumed runs match bit for bit.
- `go depth N` was ignored; it now limits the search to `10 x N^2` playouts, so a GUI's
  depth setting changes the engine's strength.
- `uv run kaggle` crashed because the Kaggle CLI imports `six` without declaring it; `six`
  is now in the `dev` group, and CI checks that the CLI starts.

### Removed

- The legacy code (`legacy/` and `scripts/legacy_bug_demo.py`); the `legacy-v0` tag keeps
  it, and `docs/AUDIT.md` says how to run its demo from the tag.

## [0.1.0] - 2026-11-25

First release of the rebuild: board and move encoding, the Lichess data pipeline and the
policy/value network. There are no trained weights yet.

### Added

- Policy/value network: SE-ResNet trunk with a convolutional policy head (in move-index
  order) and a WDL value head; `tiny`, `small` and `base` presets.
- Checkpoints with full training state that refuse weights from another encoding version,
  an inference wrapper, and ONNX export (`onnx` extra).
- `chessnet preprocess`: streams a Lichess `.pgn.zst` dump from a URL or a file (resuming
  dropped connections), filters games on their raw headers, parses survivors in parallel,
  splits by game, and writes globally shuffled shards with a `manifest.json`. A Kaggle CPU
  kernel runs it.
- `ShardDataset`: memory-mapped shards yielding packed batches for training.
- Encoding layer (`ENCODING_VERSION` 1): side-to-move board planes, the 4672-way
  AlphaZero move index with mirroring and legal-move mask, win/draw/loss targets, and a
  106-byte packed record format that unpacks to the same planes on CPU or GPU.
- `chessnet` package skeleton with a `chessnet` command-line entry point (`--help`, `--version`).
- uv-managed project (`pyproject.toml`, `uv.lock`, Python 3.11 pin) with CPU PyTorch by default.
- CI: ruff, mypy and tests on Python 3.11 and 3.12 with a coverage gate; nightly slow tests;
  gitleaks secret scanning; pull request title check.
- pre-commit hooks, including a Conventional Commits message check.
- Audit of the legacy engine (`docs/AUDIT.md`) and a decision log (`docs/DECISIONS.md`).
- MIT license.

### Changed

- Legacy code moved unchanged from `src/` to `legacy/`; it is kept only as reference until
  the rebuild replaces it.

### Removed

- The legacy PyQt GUI.
- Tracked Lichess PGN dumps (still available in history and in the `legacy-v0` tag).

[Unreleased]: https://github.com/NikaAtanelishvili/chess-ai/compare/v1.1.1...HEAD
[1.1.1]: https://github.com/NikaAtanelishvili/chess-ai/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/NikaAtanelishvili/chess-ai/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/NikaAtanelishvili/chess-ai/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/NikaAtanelishvili/chess-ai/releases/tag/v0.1.0
