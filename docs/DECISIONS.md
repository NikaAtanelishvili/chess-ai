# Decision log

Short records of non-obvious choices, newest last. Each entry: context, decision,
consequences.

## 2026-11-24: Freeze the legacy engine as `legacy-v0` and rebuild

**Context.** The audit (`docs/AUDIT.md`) found the training pipeline broken, the only
checkpoint incompatible with the code, and sign and perspective bugs in search.
**Decision.** Tag the last pushed commit as `legacy-v0` and rebuild from scratch. The
pending local changes (bytecode, PGN data, an invalid checkpoint) were not committed, and
the checkpoint was discarded. Published history is never rewritten; the PGN dumps in it
are CC0 data and contain no secrets.
**Consequences.** `legacy-v0` is the only place the old code and data live once `legacy/`
is deleted.

## 2026-11-24: Keep legacy code in `legacy/` with its imports untouched

**Context.** The new package needs `src/`, and the legacy modules import each other as
`src.*`.
**Decision.** Move the legacy modules unchanged to `legacy/`, exclude them from lint,
type checks, coverage and pre-commit, and let `scripts/legacy_bug_demo.py` alias `src`
to `legacy/` at runtime. The PyQt GUI was deleted instead of moved (owner decision: play
through UCI GUIs and a terminal command).
**Consequences.** The legacy code is not importable as a normal package; only the demo
script loads it.

## 2026-11-24: Build backend and versioning

**Decision.** Hatchling, with the version read from `chessnet.__version__`, so there is
one place to bump it.

## 2026-11-24: PyTorch from the CPU wheel index, lower bound only

**Context.** The development machine has no NVIDIA GPU (4 cores, 3.6 GiB RAM). Training
runs on Kaggle, where a CUDA build of torch is preinstalled.
**Decision.** `torch>=2.3` in the package metadata, and uv resolves it from the PyTorch
CPU index (`[[tool.uv.index]]` with `explicit = true` plus `[tool.uv.sources]`). Exact
pins live in `uv.lock`.
**Consequences.** Local and CI installs avoid multi-GB CUDA wheels. `pip install` on Kaggle
keeps the preinstalled CUDA torch because the metadata asks for no specific build.

## 2026-11-24: Python 3.11 for development, 3.11 and 3.12 in CI

**Decision.** `.python-version` pins 3.11 (close to Kaggle's images); `requires-python =
">=3.11"`; CI tests both 3.11 and 3.12.
**Follow-up.** When the Kaggle training kernel is set up, check the Python version of
Kaggle's current GPU image. If it is newer than the pin, align `.python-version` (and add
that version to the CI matrix).

## 2026-11-24: Dependencies and extras

**Decision.** The runtime dependencies every planned command needs (python-chess, NumPy,
PyTorch, typer, pydantic, PyYAML, zstandard) are declared now, so CI exercises the real
install from the start. Developer tools live in the PEP 735 `dev` group. The `train` extra
holds TensorBoard. An `eval` extra and an opt-in W&B extra will be added when they have
contents; Stockfish is an external binary, not a Python dependency.

## 2026-11-24: Per-package strict typing

**Context.** mypy's `strict` option cannot be set per module.
**Decision.** A moderate global baseline, plus an override listing the individual strict
flags for `chessnet.encoding`, `chessnet.search` and `chessnet.model`.

## 2026-11-24: Secret scanning

**Context.** The repository is public. The gitleaks GitHub Action only scans the new commit
range on push and pull request events, and the full history only on scheduled and manual
runs.
**Decision.** The `Secret scan` workflow runs the gitleaks Action (incremental, with PR
comments; full history weekly and on demand) and, on every push and pull request, a
full-history scan with the pinned `ghcr.io/gitleaks/gitleaks` image. The pre-commit hook
builds gitleaks from source, so nothing has to be installed locally.

## 2026-11-24: PR title check on `pull_request`

**Decision.** `amannn/action-semantic-pull-request` runs on `pull_request` rather than
`pull_request_target`. It only needs a read token for same-repository PRs, and it also
runs on the PR that introduces or changes it.

## 2026-11-24: Data and resource constraints (owner decisions)

**Decision.**
- The training data's rating floor is 2000 for both players.
- Preprocessing runs in a Kaggle CPU kernel, not locally.
- Local tests and evaluation stay memory-light: the tiny model in tests, memory-mapped
  shards, and no loading of whole datasets.
- lichess-bot is out of scope for now.

## 2026-11-24: Move-index layout details (encoding version 1)

**Context.** The 8x8x73 layout fixes the move-type groups but not their internal order.
**Decision.**
- Queen-like directions run clockwise from N (towards the opponent): N, NE, E, SE, S,
  SW, W, NW, each with distances 1-7, so `plane = 7 * direction + distance - 1`.
- Knight jumps run clockwise from (+2 ranks, +1 file).
- Underpromotions are direction-major: `64 + 3 * direction + piece`, with directions
  (towards the a-file, straight, towards the h-file) and pieces (knight, bishop, rook).
- `index_to_move` turns a queen-like step of the mover's pawn onto the last rank into a
  queen promotion. Underpromotion planes are valid only from the 7th rank. 1858 indices
  decode to on-board moves; the rest raise `ValueError`.

Golden indices in the unit tests pin all of this.

## 2026-11-24: En passant only when a capture is legal

**Context.** python-chess keeps a potential en-passant square after every double pawn push,
even when no pawn can capture.
**Decision.** Plane 16 (and the packed `ep` field) is set only if
`board.has_legal_en_passant()`. That is the only case where it matters for move choice,
and it matches python-chess's repetition key, so positions that are the same for
repetition purposes encode identically.

## 2026-11-24: Halfmove clock storage

**Decision.** Records store the clock clipped to 255 (one byte). The plane value
`min(clock, 100) / 100` comes from a single read-only float32 table used by both
`encode_board` and the torch unpacker, so the CPU and GPU paths agree bit for bit.

## 2026-11-24: Packed record details

**Decision.**
- The dtype is unaligned and little-endian, so a record is 106 bytes rather than the
  ~108 first estimated.
- `ply` comes from the original board, because `mirror()` shifts `Board.ply()` for
  Black-to-move positions.
- `pack_into` rejects moves that are not legal in the board being packed. This makes the
  legacy mislabelling (the position after the move, labelled with that move) impossible,
  at about 17 µs per record including the check.
- In torch, bitboards are int64 tensors holding the uint64 bits unchanged, because torch's
  uint64 support is limited. Arithmetic right shifts still give the right bit after `& 1`.
- Torch is imported lazily inside the torch-facing functions, so preprocessing workers that
  only pack records never load it.
- `batch_from_records` copies into freshly allocated arrays. `np.ascontiguousarray` can
  return the strided field view itself (for a single record), which torch rejects.

## 2026-11-24: Value targets in `encoding/value.py`

**Decision.** The result-to-WDL mapping (`wdl_from_result`) and the class constants live in
their own small module next to the other encodings, not in the data pipeline. Packing,
training and search share one definition of "win for the side to move". Unfinished games
(`*`) raise instead of being guessed.

## 2026-11-24: Property-test settings

**Decision.** Hypothesis runs 200 examples per property with no deadline. In CI (the `CI`
environment variable is set) the profile is derandomized, so a failure reproduces exactly;
locally it explores new examples. Generated positions come from random playouts, with
every move drawn through hypothesis, from the standard start and from promotion-,
castling- and en-passant-rich positions.

## 2026-11-25: Nightly property runs

**Context.** The derandomized pull-request profile always tries the same 200 examples.
**Decision.** A `nightly` hypothesis profile (2000 examples, fresh random seeds, a
reproduction blob printed on failure) runs every property test in the nightly workflow:
`pytest -m hypothesis --hypothesis-profile=nightly`. Hypothesis marks every `@given` test
with `hypothesis` automatically. Pull requests keep the fixed-seed profile.

## 2026-11-25: GPU tests and the Kaggle parity check

**Decision.** Tests that need CUDA carry the `gpu` marker. Without a GPU they are skipped,
unless `--require-gpu` is passed, in which case they run and fail. `pytest -m gpu
--require-gpu` therefore passes only on a machine where every GPU test passed.
**Follow-up.** The first Kaggle training kernel checks out the pinned commit and runs
`pytest -m gpu --require-gpu` before training starts (the tests are not part of the
installed package). This exercises the GPU unpacking path, which CI cannot.

## 2026-11-25: Sign-safe bitboard handling

**Context.** In torch, bitboards are int64, so a piece on h8 (bit 63) makes the value
negative.
**Decision.** Bits are always extracted with shifts and `& 1`, never with sign-dependent
tests such as `> 0`. Corner-square tests (a1, h1, a8, h8; mover and opponent; both
colours) and extreme bitboards (only bit 63 set, all bits set) guard this on the CPU path.

## 2026-11-25: Data pipeline structure

**Decision.** `chessnet.data` holds `pgn_stream` (sources and game splitting), `filters`,
`shards` (splits, shuffle, manifest) and `dataset` (loading). It also holds `pipeline`, the
orchestrator behind `chessnet preprocess`, which the original layout did not list. Two
top-level helpers were added: `chessnet.config` (pydantic models loaded from YAML) and
`chessnet.provenance` (the git commit for manifests and, later, checkpoints).

## 2026-11-25: Streaming sources

**Decision.**
- HTTP uses the standard library (`urllib`) rather than `requests`, so there are no extra
  dependencies.
- A dropped connection, or a body shorter than its `Content-Length`, is resumed with a
  `Range: bytes=<offset>-` request after an exponential backoff (1 s, 2 s, 4 s, ... up to
  8 retries). A server that ignores `Range` stops the run instead of silently restarting.
  Client errors (4xx except 408/429) are not retried. (`http.client` reports a premature
  end of the body as a normal end of file, so the length is checked explicitly.)
- Compression is detected from the zstd magic number, so `.pgn.zst` and plain `.pgn` both
  work. Lichess dumps start with a zstd *skippable* frame and consist of many frames, so
  skippable-frame magics count as zstd too, and the decompressor reads across frames.
  (python-zstandard's default stops at the end of the first frame.) Windows up to 2 GiB
  are allowed.
- Input that shows no game within its first 64 MiB is refused, and the skipped bytes are
  not buffered.
- Games are split on raw bytes at `\n[Event `, and the header filter reads raw bytes too.
  Most games are rejected without decoding text or running python-chess.

## 2026-11-25: Parallel parsing and determinism

**Decision.** Games that pass the header filter go in chunks of 64 to a `spawn`-started
process pool, with at most two chunks per worker in flight (`Pool.imap` would read the
whole dump into memory). Results are consumed in submission order, and bucket assignment
uses seeded generators, so the same source, config and seed give byte-identical shards.
`max_games` stops at exactly that many kept games. The byte and scan counters in the
manifest include the few chunks read ahead. `--workers 0` parses in-process, for tests and
debugging.

## 2026-11-25: Filter semantics

**Decision.**
- Results other than `1-0`, `0-1` and `1/2-1/2`, and games with `Variant`, `FEN` or
  `SetUp` headers, are always rejected; neither is configurable.
- Unknown ratings (`?`) are rejected even with a rating floor of 0.
- Each rejected game is counted under its first failing check, in this order: variant,
  result, termination, time control, rating, URL. Parse errors and games shorter than
  `min_plies` are counted by the workers.

## 2026-11-25: Split hash

**Decision.** The split is decided by BLAKE2b (8 bytes) of the full `Site` string, mod 100:
0-97 train, 98 val, 99 test. Python's built-in `hash()` is randomised per process, so it
cannot be used. Recent dumps use `https://lichess.org/game/<id>` URLs where older ones used
`https://lichess.org/<id>`, so the same game would land in different splits across URL
formats. That only matters when mixing months with different formats, which the pipeline
does not do.

## 2026-11-25: Shuffle and shard layout

**Decision.**
- Pass 1 appends records to random bucket files per split: `num_buckets` for train, and
  proportionally fewer for val and test, at least one each.
- Pass 2 permutes each bucket, deletes it at once, and cuts the stream of permuted buckets
  into shards of exactly `shard_size` positions (only the last shard of a split is
  shorter). Uniform shard sizes keep loading simple.
- Peak disk use is about one dataset plus one bucket, and peak memory about one bucket plus
  one shard.

## 2026-11-25: Manifest and failure handling

**Decision.**
- The manifest is a pydantic model, written atomically and **last**, so a directory without
  one is an incomplete run.
- It records the encoding version and record layout, config, source and byte counts,
  per-reason rejection counts, per-split game and position counts, a SHA-256 per shard,
  the package version, the git commit (from the installer record for `pip install
  git+...`, otherwise from git, with `-dirty` for uncommitted changes) and timings.
- Reading data built with another encoding version raises.
- If any move was unrepresentable, the run fails before writing a manifest.

## 2026-11-25: Training data loader

**Decision.**
- `ShardDataset` is an `IterableDataset` over memory-mapped shards, yielding `PackedBatch`
  objects (CPU tensors) of consecutive records.
- Each epoch permutes the shard order and starts every shard at a random offset below the
  batch size, both derived from `(seed, epoch)`.
- With DataLoader workers, each worker reads a disjoint subset of the shards.
- Pinned memory and resuming mid-epoch are left to the training loop, which is where they
  are needed.

## 2026-11-25: Pipeline test fixture

**Decision.**
- The fixture is 20 real games from the October 2026 dump (CC0), anonymized: player
  names and game URLs are replaced and title headers dropped.
- Game URLs are chosen so that one kept game lands in each of val and test.
- A few headers are edited so that every rejected game fails exactly one check, and so that
  cases absent from the rated dump (casual, unfinished, Chess960) are covered.
- The expected outcome of every game is tabulated in `tests/fixtures/README.md`.

## 2026-11-25: Mirroring without copying the move stack

**Context.** python-chess's `Board.mirror()` copies the board including its whole move stack,
then clears the stack. On a board that carries its game history (replayed games in the data
pipeline, game positions in search), each mirror cost O(game length).
**Decision.** `perspective_board` copies with `stack=False` and mirrors in place
(`apply_mirror`). The result is identical, and the preprocessing pipeline became 1.75x faster
(533 instead of 305 kept games/s on the development machine). A regression test checks
that the stack is not copied.

## 2026-11-25: Rated games are assumed from the source (owner decision)

**Context.** The first filter kept games whose Event contained `Rated`. Lichess names
rated Swiss games `Blitz swiss ...`, so that check dropped rated games: 0.4% of the dump,
about 0.2-0.3% of the usable data.
**Decision.** Rated-ness is not checked. The source must be a rated-games dump
(`lichess_db_standard_rated_*`); every manifest records this assumption under
`assumptions`, and the standard-variant check stays. A real rated Swiss game is part of the
pipeline fixture. Casual games in some other source would be kept, which is why the
assumption is written down.

## 2026-11-25: Commit provenance for local installs

**Context.** The Kaggle kernels install the package from a clone (`pip install
/tmp/chessnet`). The installer then records the source directory, not a VCS commit, so
manifests would have had no git commit.
**Decision.** `git_commit()` asks git in the directory a local install came from before
falling back to the package's own source tree.

## 2026-11-25: Network details

**Decision.**
- Every preset uses Leela-style squeeze-excitation (a learned per-channel scale and bias,
  reduction 4), not only `base`. The presets then differ in size only, and the tiny model
  in the tests exercises the same code paths as the Kaggle model.
- Both heads have BN and ReLU after their first convolution.
- The policy head is fully convolutional: the `(73, 8, 8)` output is flattened directly
  into the move-index order. A dense 4672-way layer (as in the legacy code, 21.8M
  parameters) is avoided.
- Parameter counts per preset are pinned by a test, so architecture changes are deliberate.

## 2026-11-25: Checkpoint format

**Decision.**
- Checkpoints are plain dictionaries with a format number, loaded with `weights_only=True`.
  RNG states are therefore stored as plain values (the NumPy state as a list), not as
  pickled objects.
- Files are written to a temporary name and renamed, so a session killed mid-save (Kaggle's
  12-hour limit) never leaves a corrupt checkpoint.
- The model config is always embedded, so `load_network` needs nothing but the file.
- `EncodingVersionError` now lives in `chessnet.encoding` and is raised both for datasets and
  for checkpoints of another encoding version.

## 2026-11-25: Inference and ONNX

**Decision.**
- Inference code (`InferenceModel`, `export_onnx`) lives in `model/inference.py`, a module
  the original layout did not list.
- ONNX export uses torch's current dynamo-based exporter with a dynamic batch dimension,
  opset 18 and `external_data=False` (one self-contained file).
- Its dependencies (`onnx`, `onnxscript`, `onnxruntime`) form an optional `onnx` extra.
- The ONNX parity and `torch.compile` tests are marked slow and run nightly.

## 2026-11-25: Kaggle CLI dependencies and authentication

**Context.** kaggle 2.2.5, the latest release, imports `six` without declaring it, so
`uv run kaggle` crashed once nothing else pulled `six` in. Kaggle now issues API tokens
instead of `kaggle.json` keys.
**Decision.** `six` is in the `dev` group, with a comment to drop it once kaggle declares it,
and CI runs `uv run kaggle --version`, which needs no credentials. The docs describe the
token in `~/.kaggle/access_token` or `KAGGLE_API_TOKEN` as the way to authenticate, which
2.2.5 checks first. Token files are gitignored.

## 2026-11-25: Python 3.13 to match Kaggle's GPU image

**Context.** Kaggle's GPU image is now built on Colab's 2026-10-27 runtime, whose Python is
3.13 (`/usr/local/lib/python3.13/dist-packages` in `Kaggle/docker-python`).
**Decision.** `.python-version` is now 3.13, and CI tests 3.11, 3.12 and 3.13.
`requires-python` stays `>=3.11`, and mypy still checks against 3.11 syntax. The full suite
passes on 3.13. This settles the earlier follow-up on the Python pin.

## 2026-11-25: Kaggle GPU choice

**Context.** Kaggle has retired the P100; the CLI warns that P100 requests run on a T4.
**Decision.** There is only a T4 training config. The training kernel requests
`machine_shape: NvidiaTeslaT4` (two T4s) and trains on one GPU. Multi-GPU training stays out
of scope unless the benchmark shows the data loader idle and one GPU saturated.

## 2026-11-25: Training loop details

**Decision.**
- **Precision:** fp16 autocast with a GradScaler on CUDA only, fp32 on the CPU (T4s handle
  bf16 poorly).
- **Optimisation:** biases and normalisation weights get no weight decay. Warmup plus cosine
  was chosen over one-cycle: one schedule is enough, and it is easy to resume.
- **Schedule length:** fixed when a run starts (`total_steps`, stored in every checkpoint),
  so a multi-session run keeps one schedule. Changing `epochs` later means a new run.
- **Validation subset:** the first `val_batches` batches of the unshuffled val split, the
  same positions every time.
- **Checkpoint names:** `checkpoints/step-NNNNNNNNN.pt` (last 3 kept) and `best.pt`.
  `--resume auto` picks the newest rolling checkpoint in the run directory and any
  `--resume-from` directories, never `best.pt`.
- **Resume checks:** resuming refuses a checkpoint from a different dataset (by manifest
  hash) or a different model.
- **Data position:** `ShardDataset.start_after` skips the batches already trained on, the
  way a DataLoader with N workers delivers them (round-robin over workers, passing over
  workers that have run dry). Worker roles are rotated so a fresh DataLoader continues with
  the worker that was due next. Skipped data is never read.
- **DataLoader workers** start through `forkserver`: forking a process that runs threads
  (TensorBoard, torch) can deadlock children.
- **No GPU syncs per step:** training metrics are summed on the GPU and read back only at
  log steps.
- **No pinned memory:** packed batches are about 150 KB, so pinning would not help.
- **Logging:** W&B is opt-in, imported lazily, and never fatal. TensorBoard needs the
  `train` extra, which the Kaggle kernel installs.

## 2026-11-25: Kill-and-resume test placement

**Decision.** The kill-and-resume equivalence test (60 steps without interruption vs. 30 +
resumed 30; per-step losses and final weights must match) runs on every CI run without
DataLoader workers. The variant with 2 workers takes another 12 s and runs nightly. Resuming
with workers is also unit-tested against a real DataLoader with 2 and 3 workers in the fast
suite.

## 2026-11-25: Kaggle training kernel

**Decision.**
- The kernel installs a pinned commit with the `train` extra plus pytest and hypothesis, and
  runs `pytest -m gpu --require-gpu` before anything else.
- It finds the dataset by globbing `/kaggle/input/**/manifest.json`, and previous runs by
  `run-base/runs.jsonl` and `run-wide/runs.jsonl`, failing on zero (dataset) or several
  matches.
- `MODE = "smoke"` benchmarks and runs the tiny model. `MODE = "train"` copies each run
  directory of an attached previous session into `/kaggle/working` and resumes it, so each
  session's output holds both runs so far. (Session 2 added the second run; see below.)

## 2026-11-25: Training speed options

**Context.** `torch.compile` and the channels_last memory format may or may not speed up
fp16 training on a T4, depending on the model size and the PyTorch build. With sessions
capped at 12 h, the choice should be measured, not guessed.
**Decision.**
- Both are `TrainConfig` flags (`compile`, `channels_last`), applied by one helper
  (`prepare_network`) that the training loop and the benchmark share. Their defaults are
  the fastest combination measured on Kaggle's T4 in session 1: compile on, channels_last
  off (channels_last helps an eager model but slows a compiled one). CPU tests turn
  compiling off; one slow test compiles.
- They never reach a checkpoint: the weights stay in the uncompiled network, and loading
  copies values whatever the memory format, so a run can change options between sessions.
- Validation always runs the eager network. It is a small share of the time, and calling
  the compiled module in eval mode would compile a second graph.
- The benchmark records a compiler failure in its table and carries on, so a broken
  compiler cannot end the smoke session.

## 2026-11-25: Main run settings

**Context.** Session 1 measured the base model on a T4 at 10,639 positions/s with batch 2048
and `torch.compile`, against 10,058 at batch 1024.
**Decision.**
- Batch 2048 (also the `TrainConfig` default): 6% faster than 1024, and it fits 5 epochs
  into one session instead of 4.
- The learning rate stays at 1e-3 without batch-size scaling: AdamW at 1e-3 is a safe
  setting at this batch size, and there is no budget for tuning runs. Warmup stays at 2000
  steps (4.1M positions).
- Validation every 2500 steps on 25 batches: the same 51,200 positions, every 5.1M
  positions, as at batch 1024.
- Epochs: the largest whole number whose estimated run time leaves at least 1 h of the
  11h15m wall-time budget. That is 5 epochs: 10.18 h, counting validation, checkpoints,
  start-up and compilation from measured speeds (`chessnet.train.budget`).
- One DataLoader worker instead of two, since the second run shares the machine's 4 vCPUs:
  one worker delivers about 180,000 positions/s, 17 times what base consumes.

## 2026-11-25: A second, isolated run on the second T4

**Context.** Every T4 session has two GPUs, and the main run uses one. The owner chose no DDP
for this run (see the backlog entry below) and asked for an independent run on the idle GPU.
**Decision.**
- The second run trains `wide` (10 blocks x 192 filters, 7.6M parameters) with the main
  run's settings, for an equal-time comparison with base at 5 epochs.
- Its epochs are chosen during the session from a 2-minute benchmark on GPU 1, with the same
  estimate as the main run's (`chessnet.train.budget`) but a 1.5 h margin, because its speed
  is measured only minutes before it starts. Its wall time ends with the main run's.
- Isolation from the main run:
  - separate processes, GPUs, output directories and logs;
  - the second run starts only after the main run has logged training progress;
  - it runs at the lowest CPU priority, with one compiler thread, one OpenMP thread and its
    own compiler caches;
  - one DataLoader worker per run;
  - the kernel never signals the main run, and stops a second run only once it is past its
    deadline (SIGTERM, then SIGKILL).
- `run-wide/epochs.json` records the measured speed and the chosen epochs. A resumed second
  run keeps its `run-wide/config.yaml`, so its schedule does not change.

## 2026-11-25: Backlog: DDP for the next, bigger-model run

**Context.** For session 2 the owner chose two independent runs over DDP. The next run, with
a bigger model, should use both T4s for one job.
**Decision (to implement then).**
- **Expected gain:** about 1.8x with 1024 positions per GPU, which keeps the hyperparameters
  of a 2048 batch (2 x 10,058 positions/s for base, at about 95% efficiency). Up to 1.95x
  with 2048 per GPU, but that 4096 batch needs an untested learning rate. Each step
  all-reduces the gradients (14 MB for base, 30 MB for wide) over PCIe in 2-3 ms, against
  a 100-190 ms step. In one 11h15m session with a 1 h margin that is 8 epochs of base instead
  of 5, or 5 epochs of a model with about 1.7 times base's compute (for example 18 blocks x
  128 filters, about 6M parameters).
- **Shape:** the kernel launches `torchrun --standalone --nproc_per_node=2`, with an NCCL
  process group and one GPU per rank. `ShardDataset` gives each rank a disjoint,
  deterministic share of every epoch's batches. Rank 0 alone logs, validates and writes
  checkpoints, and the logged metrics are all-reduced.
- **Hang safety.** A rank waiting in a collective while the other has stopped would idle
  the session until Kaggle's 12-hour limit and lose the final checkpoint. Against that:
  - every stop decision is collective: each step all-reduces a stop flag (SIGTERM, SIGINT,
    wall time, step limit), so all ranks stop after the same step;
  - every rank runs the same number of steps per epoch, computed from the shard sizes before
    the epoch starts; surplus batches are dropped, never waited for;
  - rank 0's validation and checkpoint writes sit between barriers, so the other rank waits
    at a barrier, never inside a gradient all-reduce;
  - the NCCL process group has a timeout (about 10 minutes) and asynchronous error handling
    (`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`), so a hang becomes a crash; rolling checkpoints
    bound the loss to 20 minutes of training;
  - an exception on any rank ends the whole job (torchrun's default), and the kernel reports
    it.
- **Exact resume:** checkpoints record the global step, and each rank derives its share of
  the remaining batches from it. A CPU test with two gloo processes checks kill-and-resume
  equivalence in CI.
- **Verification before a long run:** one short Kaggle session of about 0.5 h (GPU tests,
  two-GPU throughput with `torch.compile`, a short run stopped by `--max-wall-time` and
  resumed). Budget 1 h in case it finds a bug.

## 2026-11-26: Network for search and play

**Context.** Session 2 trained base (5 epochs) and wide (2 epochs) for about the same GPU
time. Both reached about 55% validation top-1, with wide ahead by 0.24 points, which is
within the noise of the validation subset.
**Decision.** Search, the UCI engine and evaluation use base, `checkpoints/session2/base-best.pt`
(SHA-256 `370248af...` in `docs/TRAINING.md`). It is as accurate as wide and about twice as
fast per evaluation, which buys more search in the same time, especially on a CPU. Wide
stays available for a fixed-node comparison in evaluation.

## 2026-11-26: Search conventions

**Decision.**
- **Value perspective:** a node keeps its value for the player who moved into it, so
  selection reads children's mean values directly and backup negates at every ply.
- **Terminal rules:** threefold repetition (`board.is_repetition(3)`) and the 50-move rule
  count as draws inside the tree, the claimable versions, because a player facing a loss
  would claim them. The root is never terminal while it has legal moves: an engine must
  still move when a draw could be claimed.
- **History:** the search works on a copy of the game board with its full move stack, so
  repetitions include the game before the root. A tree is reused only if the new board
  continues the same game, because terminal flags in the tree depend on that history.
- **Budget:** `simulations` counts the playouts added by one search, not the root's total, so
  tree reuse never shortens a search.
- **Batches:** a leaf selected twice in one batch ends the batch; no playout waits on a
  duplicate, and every batch makes progress.
- **Cache key:** the network input, including the halfmove clock up to 100. A Zobrist hash
  alone would mix positions whose clock feature differs, and the key is exact.
- No Dirichlet noise: it serves self-play exploration, which this engine does not do.

## 2026-11-26: UCI engine details

**Decision.**
- **Entry point for GUIs:** a `chessnet-uci` console script. GUIs such as En Croissant start
  an engine from a binary path without arguments, so the engine finds its network by itself:
  the `Weights` option, else `CHESSNET_WEIGHTS`, else `checkpoints/session2/base-best.pt`
  in the checkout (the package is installed in editable mode).
- **Lazy loading:** `uci` must be answered quickly, so torch and the network load on
  `isready` or at the first `go`.
- **Score mapping:** Lichess's win-chance model, `cp = ln((1 + v) / (1 - v)) / 0.00368208`.
  It is a standard logistic mapping, and it was fitted to the same population of games.
- **Depth:** reported as the principal variation's length. MCTS has no depth limit of its
  own, so `go depth N` becomes a playout budget, `10 x N^2` (capped at a million). It
  grows with N, puts depth 9 at about the default 800 playouts, and keeps the depths GUIs
  offer (up to about 20 to 30) at seconds per move on a CPU. (2026-11-27; it was ignored
  before.)
- **Defaults:** `LeafBatch` 32, the fastest batch on both CPUs measured; `Simulations` 800,
  about 1.5 s a move on a laptop CPU. `MoveOverhead` (100 ms) is an option, because the
  time lost per move depends on the GUI and the machine.
- **Memory bound:** search stops growing at half the memory available at start-up (about
  9 KB per playout). An infinite search keeps its result until `stop`. Storing children
  lazily, so that unvisited moves cost no node objects, would cut the tree's memory
  several times; that can come later.
- **Robustness:** errors (bad weights, illegal moves in `position`, malformed `go`) become
  `info string` lines, and the engine keeps running.

## 2026-11-27: Evaluation design

**Decision.**
- **Openings:** 50 balanced main lines (Stockfish 16, depth 20, within +-52 cp), each
  played with both colours. Without them, two deterministic players would replay one game.
- **Draws** end a game only when a repetition has happened or the 50-move rule applies.
  python-chess's `outcome(claim_draw=True)` also counts a repetition that one legal move
  could reach, which would end games a winning side is still pressing. This matches the
  search's own terminal rules.
- **Stockfish** gets 1 s per move, near the conditions its `UCI_Elo` is calibrated for,
  with one thread and 16 MB hash. Our MCTS plays a fixed number of playouts, as specified.
- **Elo intervals:** normal approximation of the score's per-game variance; Wilson's
  interval when all games had one result, which keeps a sweep's lower bound finite.
- **Puzzles:** first move only, with any mate accepted when the solution mates. Equal
  samples per rating bucket from well-established puzzles, so each bucket's accuracy has
  the same precision.
- **Where it runs:** the full suite takes hours on a laptop, so a Kaggle kernel runs it with
  4 parallel games. Results (JSON and PGNs) are committed under `eval/results/`, so the
  model card's numbers can be checked.

## 2026-11-27: Policy-safe player (owner decision)

**Context.** In the quick suite the raw policy scored 90% against a random mover, below the
98% target: 3 of 20 games were stalemates and one a threefold repetition, never a loss.
Without search the policy cannot tell that stalemating a lone king throws the win away.
**Decision.**
- The `policy` player stays the raw network, so the baseline measures the network honestly.
- `policy-safe` adds three rules: take a mate in one; otherwise skip moves that stalemate or
  leave a threefold repetition to claim (completed by the move, or reachable by the
  opponent's reply), unless every move does. It is no search: one ply of rules, applied in
  prior order.
- Both play the random mover in the suites. UCI `Mode policy` and `chessnet play --mode
  policy` use policy-safe, since a player wants the win.
- The Kaggle full suite was already running, so policy-safe's 100 games against the random
  mover were played on the laptop and merged into its results with `--only`.
- Refined the same day (owner decision): the draw rules apply only when the value head
  rates the side to move better (`v > 0`). Level or worse, a draw is welcome, so moves that
  stalemate or repeat are allowed. A mate in one is always taken. The results against the
  random mover were replayed with the refined player.

## 2026-11-27: Hang-proof evaluation runs

**Context.** The first full suite on Kaggle (2 x T4) finished three matches in 20 minutes
and then printed nothing for 8.5 hours, until it was stopped by hand. python-chess runs
each engine's event loop in a non-daemon thread. The worker processes (a
`ProcessPoolExecutor`) closed their players in an `atexit` handler, but Python joins
non-daemon threads before it runs `atexit` handlers, so a worker holding a Stockfish
process never exited, and the pool's shutdown after the first Stockfish match waited for
it forever. That match's results were still in memory; they were recovered from the log,
but its PGN was lost.
**Decision.**
- Workers close their players in a `finally` block, before the interpreter waits for
  threads. A regression test plays a match against an external engine in two workers.
- A small supervisor replaces the process pool. Each worker has its own pipes, so killing
  one cannot corrupt a shared queue, and leads its own process group, so killing it kills
  its engines. Limits: 5 minutes without a move, 1 hour per game or puzzle, the suite's
  `--max-wall-time`, and the engine call timeout of python-chess (move time + 30 s).
- A game that hits a limit is recorded with its reason and left out of the score, rather
  than retried: a retry could hang the same way, and the count of failures is reported.
- Retries of workers are bounded: after 4 in a row die without finishing anything, the
  rest of the run fails with the reason.
- A heartbeat line every 60 s, and results saved after every match.
- The evaluation kernel always runs with a wall-time limit (`MAX_WALL_TIME`, below the
  12-h session limit). The owner prefers the laptop or a Kaggle CPU kernel, and the GPU
  only when CPU time would be unreasonable, with an estimate first.
- Owner decision: the parts of the full suite still missing after the hang (Stockfish at
  Skill Level 0, wide vs base at equal playouts and at equal time, the MCTS 800 puzzles) run
  on the T4 x2 machine with `--max-wall-time 3h`, plus the policy's puzzle run again, so
  that both puzzle rows score one download of the database. The equal-time comparison then
  measures the GPU, so a 20-game equal-time comparison on the laptop CPU, the hardware the
  engine is played on, is recorded as its own labelled match.
- Matches with a time limit per move play one game per device (GPU, or the CPU): parallel
  games would share the compute and the time limit would buy fewer playouts.
**Alternatives.** Making python-chess's thread a daemon (not configurable); `os._exit` at
the end of each worker (skips closing the engines, which keep running); a timeout around
the pool's shutdown alone (a stuck engine in the middle of a game would still hang, and the
results would still be lost).

## 2026-11-27: Deterministic training on the CPU (MKL's vector math)

**Context.** The nightly kill-and-resume test failed now and then: a resumed run's losses
differed from the uninterrupted run's by 1e-6 relative or more. The first training run in
a fresh process sometimes differed from all later ones, at Adam's first step: the first
parallel call of an MKL vector-math function, here `torch.sqrt`, which torch splits across
threads in 2,048-element chunks, could compute one thread's chunk at reduced accuracy (up
to 3e-4 relative). Adam normalises every update, so the difference then grows. It
reproduces without training: the first two-thread `torch.sqrt` of 10,944 values in a fresh
process was wrong in exactly one thread's half in 2 of 30 processes, and never after a
one-thread call.
**Decision.**
- `train()` first calls each MKL-backed elementwise function of torch on 1,024 values,
  below the chunk size, so on the calling thread alone (`warm_up_vector_math`). The first
  and second runs of a fresh process differed in 3 of 24 processes before (7 of 11 in
  shorter samples) and in 0 of 30 after.
- The kill-and-resume test requires bit-for-bit equality, and a slow test compares first
  and second runs in 10 fresh processes.
**Alternatives.** A looser tolerance (it would hide real differences, which Adam
amplifies); training on one thread (slower); a warm-up in the tests only (the race breaks a
real resume on the CPU too).

## 2026-11-27: Stockfish ladder and playout scaling (owner request)

**Context.** The full suite's Stockfish matches are floors: MCTS 800 won all 100 games at
Stockfish's weakest setting. Stockfish 16's source converts `UCI_Elo` into a fractional
skill level, `e = (elo - 1320) / 1870`, `level = clamp(((37.2473e - 40.8525)e + 22.2943)e -
0.311438, 0, 19)`, anchored to CCRL ratings (goldfish 1.13 = 2000, fitted to games at 60 s +
0.6 s). So UCI_Elo 1320 is level 0.0, the same opponent as `Skill Level 0`; the games differ
only because its weakened move choice draws from a clock-seeded random generator.
**Decision.**
- A ladder at UCI_Elo 1500 to 2300 in steps of 200 (skill levels 1.5 to 5.5), 40 games per
  level, climbing until a level scores below 25%: above that, more levels add little.
- The rating is a maximum-likelihood fit to all ladder games with a likelihood-ratio
  interval, not an average of per-level estimates: levels near 50% weigh most, and a sweep
  at a low level still bounds the rating.
- Ratings are labelled as Stockfish 16's UCI_Elo scale (an engine scale anchored to CCRL),
  never as FIDE or Lichess ratings.
- The scaling curve plays against the ladder level nearest 50% for MCTS 800, where scores
  measure Elo best, rather than against MCTS 400: self-play inflates gains, and an external
  reference puts the curve on the ladder's scale. The 800 point reuses the ladder match.
- Elo per doubling comes from one straight line in log2(playouts) fitted to every scaling
  game (maximum likelihood, profile-likelihood interval), not from differences between
  neighbouring points, which are too noisy at 32 games each; a curvature term tested by
  likelihood ratio says whether gains flatten.
- The chart is an SVG written from the results (no plotting dependency), so it can be
  rebuilt with the tables.

## 2026-11-28: Release 1.0.0, and bracket the ratings first (owner decisions)

**Context.** Every "must" strength target is met except the raw policy against a random
mover: 97.5% (95 wins, 5 draws, no losses) against 98%. Policy-safe, the policy mode the
engine ships, scores 100%. The ladder rated MCTS 800 above its top level (84% at UCI_Elo
2300), so the rating was not bracketed.
**Decision.**
- Release as 1.0.0, counting policy-safe for the vs-random target. The model card shows
  both results and states the decision.
- Before the release, bracket the ratings on the T4 x2 machine, 40 games per level: MCTS
  800's ladder climbs on to UCI_Elo 2500 and 2700, and MCTS 1600 gets a ladder at 2100 to
  2700 (stopping below 25%). The Elo gap between them is checked against the scaling
  curve's +94 per doubling.
- The model card and the README say plainly that the rating is on Stockfish's
  limited-strength UCI_Elo scale, not comparable with human FIDE or Lichess ratings, and
  that a Lichess bot rating would be the real-world check.
- `chessnet ladder --name` gives a run its own results file and model card section, and
  `--import-results --merge` adds the levels of a later run to an earlier ladder.

## 2026-11-29: Groundwork for v1.1 (Hugging Face releases, browser app): checked facts

**Context.** v1.1 adds Hugging Face releases of the model and the dataset, and an app that
plays in the browser: the network in ONNX Runtime Web, the search in TypeScript in a Web
Worker, hosted on GitHub Pages. These facts were checked on 2026-11-29 against the PyPI and
npm registries, the libraries themselves, the vendors' docs and direct HTTP requests.
Versions move; check again before relying on them.

**Hugging Face Hub.**
- `huggingface_hub` 2.5.0 (PyPI, 2026-11-26), Apache-2.0, Python 3.10 or later. The CLI
  is `hf`: `hf auth login|whoami`, `hf repos create`, `hf repos tag create`, `hf upload`,
  `hf download`. In 2.x there is no `upload_large_folder` and no `upload-large-folder`
  command.
- Large, resumable uploads: `HfApi.upload_folder` (or `hf upload`) with `hf_xet`, which is
  installed by default. It streams the files, splits large folders into several commits,
  and resumes on a re-run: committed files are skipped and uploaded data is deduplicated.
  `upload_file` takes files up to 50 GB; `HfApi.create_tag` tags a revision.
- Credentials: the gitignored `.env` defines `HF_TOKEN` and `HF_USERNAME`, and `whoami`
  through the library and through the CLI returns that user. The token is fine-grained,
  with write access to all of the user's repositories (user-scoped `repo.write`).
- Browsers can fetch files from the Hub. With an `Origin` header for the Pages site,
  `https://huggingface.co/<repo>/resolve/<revision>/<file>` answers with
  `Access-Control-Allow-Origin` set to that origin, both directly and on the redirect for
  large files; the CDN behind the redirect (`us.aws.cdn.hf.co`, Xet storage) answers with
  `Access-Control-Allow-Origin: *`, and a preflight for `Range` requests is allowed.

**ONNX Runtime Web.**
- `onnxruntime-web` 1.31.1 (npm, 2026-10-26), MIT. Execution providers: `wasm` (the CPU,
  default, every operator), `webgpu`, `webnn` and `webgl`, which support a subset of the
  operators.
- Multithreaded WASM runs only when the browser supports WebAssembly threads and the page
  is `crossOriginIsolated`, which needs `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp` (or `credentialless`). `env.wasm.numThreads`
  defaults to 0, automatic (in browsers the smaller of 4 and half the logical cores); 1
  forces one thread. The docs imply, without stating it, that a page that is not isolated
  runs on one thread: to be measured.
- `env.wasm.proxy` runs inference in a worker of its own, but not with WebGPU and not
  under a strict content security policy; the app runs the engine in its own worker.
- WebGPU: out of the box in Chrome and Edge on Windows, macOS, Android and ChromeOS (the
  ONNX Runtime docs). caniuse: Chrome and Edge 113 and later, Chrome for Android, Safari 26
  on iOS (partial on macOS); Firefox only behind a flag. Secure contexts only; Pages serves
  HTTPS.
- **Risk:** the project's GitHub repository (github.com/microsoft/onnxruntime) answers
  404 since about 2026-11-18, without an official statement (press reports). The npm
  packages (`onnxruntime-web`, `-common` and `-node` 1.31.1) and the docs at
  onnxruntime.ai are still available. Mitigation: pin 1.31.1 in the lockfile, serve its
  WASM files from the app's own origin, and look again at the browser speed test.

**GitHub Pages.**
- It cannot set response headers, so no COOP or COEP: a feature request has been open
  since 2022, and GitHub staff wrote in 2023 that there is no ETA. If multithreaded WASM is
  needed, the options are the `coi-serviceworker` workaround (MIT: a service worker adds
  the headers; it reloads the page on the first visit, must be a separate file on the same
  origin, and users report reload loops and breakage), single-threaded WASM, WebGPU, or a
  host that sets headers (Cloudflare Pages or Netlify, with a `_headers` file).
- Limits: a published site of at most 1 GB, a soft bandwidth limit of 100 GB a month, and
  a 10-minute deployment timeout; the soft limit of 10 builds an hour does not apply to
  Actions workflows. The 14 MB model would fit if it had to be bundled.

**Web libraries** (licences from npm and from each repository's licence file):

| Library | Version | Licence | Note |
|---------|---------|---------|------|
| chess.js | 1.4.0 | BSD-2-Clause | rules, SAN, FEN, PGN; no dependencies |
| cm-chessboard | 8.15.8 | MIT | board UI without a framework or dependencies; extensions for markers, promotion, arrows, accessibility |
| react-chessboard | 5.12.4 | MIT | needs React (and dnd-kit) |
| chessboard-element | 1.2.0 | MIT | a web component (Lit) |
| chessboardjs | 1.0.0 | MIT | needs jQuery |
| chessground | 9.2.1 / 10.5.0 (`@lichess-org/chessground`) | GPL-3.0-or-later | excluded: copyleft |
| chessops | 0.15.2 | GPL-3.0-or-later | excluded: copyleft |
| onnxruntime-web | 1.31.1 | MIT | |
| coi-serviceworker | 0.1.7 | MIT | only if cross-origin isolation is needed |

**Proposed frontend toolchain** (pending the owner's decision):
- Vite 8.4 (MIT) and TypeScript 7.0 (Apache-2.0, the native compiler) in strict mode;
  Vitest 5.1 (MIT) with V8 coverage for unit and parity tests; Playwright 1.65
  (Apache-2.0) for end-to-end tests in Chromium and Firefox.
- Biome 2.6 (MIT or Apache-2.0) to lint and format: one tool, independent of the
  TypeScript compiler's API. typescript-eslint 8.74 accepts only TypeScript below 6.1, so
  ESLint with Prettier would hold the project at TypeScript 6.0.
- pnpm 12 (MIT; 12.15 installed, 12.23 current), pinned with `packageManager` in
  `web/package.json`, and Node 24 (24.22.1 installed) in `web/.nvmrc`. A web CI workflow
  of its own, triggered by changes under `web/`, so the Python CI stays independent.
- No UI framework: TypeScript with cm-chessboard and chess.js, and the engine in a Web
  Worker. React would bring react-chessboard, but the app does not need it.

## 2026-11-29: Hugging Face model release

**Context.** The released network (`base`, weights `chessnet-base-e1-20261126`) and the
equal-compute comparison network (`wide`) are published on the Hugging Face Hub, with cards
others can rely on. The owner decided (2026-11-29): the repositories
`nikaata007/chessnet-base`, `nikaata007/chessnet-wide` and the dataset
`nikaata007/chessnet-lichess-2000plus`, created empty with the owner's token; weights under
MIT, the dataset under CC0-1.0 with attribution to Lichess; `wide` with a shorter card that
base's card links to; `huggingface_hub` as an optional extra.

**Weights format.** `model.safetensors` (the state dict, batch-norm buffers included) plus
`config.json` (format 1: preset and sizes, input planes, policy size, value head, encoding
version, and the training commit, step and dataset manifest hash). Loading needs no pickle
and refuses another config format, encoding version or input and output sizes, as
checkpoints do. The safetensors file's only metadata is `{"format": "pt"}`, so an export is
byte-for-byte reproducible (a test checks), which lets the SHA-256 of the published files be
fixed in the code. Outputs match the `.pt` checkpoint bit for bit on the CPU.

**Dependencies.** `safetensors` 0.8.0 (Apache-2.0, abi3 wheels, no required dependencies)
is a core dependency, because the engine loads `.safetensors` files. `huggingface_hub` is
the `hf` extra: only `chessnet hf-upload` imports it. Downloading needs neither:
`download-weights --source hf` fetches the Hub's `resolve/v1.0.0/<file>` URLs with plain
HTTPS and checks the SHA-256 fixed in `chessnet.weights.HUB_MODELS`, exactly like the GitHub
path. Without `checkpoints/session2/base-best.pt` the engine's default falls back to
`checkpoints/hf/chessnet-base/model.safetensors`, so a fresh clone plays after either
download.

**The ONNX files.** Re-exporting `base-best.pt` reproduces the release's `base-best.onnx`
byte for byte (same SHA-256), so base's `model.onnx` is the released file. `wide`'s is a new
export. Staging compares ONNX Runtime with PyTorch on 256 positions from random legal games
(largest difference allowed 1e-4; measured 9e-6 for base and 6e-6 for wide). Uniformly random
planes are not positions: on them the two differ by up to 3e-3, so they are not used.

**The cards** (`chessnet hf-card`) are written from recorded values only: the checkpoint
(configuration, optimizer settings, training state, validation metrics), the dataset
manifest (which must have the SHA-256 the checkpoint records), `docs/TRAINING.md` (the
session results that name the checkpoint's commit, and the GPU hours table), `docs/MODEL_CARD.md`
(the 800 to 1,600 playouts gap, the comparison with wide), `README.md` (the rating caveat and
the limitations, verbatim), `LICENSE` (the author) and the evaluation results (which must
carry the checkpoint's SHA-256), whose tables are drawn by the code that writes
`docs/MODEL_CARD.md`. A missing value stops the card, except for the few in
`MAY_BE_UNRECORDED` (hardware, wall time, GPU hours, Adam's betas, the gap), which are
written as "not recorded" and listed. Tests: a snapshot of both cards from fixture sources,
each missing-value case, and the parsers against this repository's real docs, so an edit
that breaks a card fails CI. `wide` trained next to base in the same Kaggle session; at the
owner's request `docs/TRAINING.md` records its GPU hours (8.73 on the second T4, the quota
counted once), and its card reads them from there.

- **Evaluation metadata: none in the YAML.** The Hub's current format for evaluation
  results (`.eval_results/` files) accepts only Hub datasets registered as benchmarks (an
  allow-list, in beta); `model-index` was the spec made for Papers with Code's leaderboards.
  Neither fits a Stockfish ladder or puzzle accuracy, so the results are in the card's
  tables.
- `library_name: chessnet` (the library that loads the files; the Hub knows no such
  library, so there is no "use this model" snippet), the tags `chess`, `game-playing`,
  `alphazero`, `mcts`, `pytorch`, `onnx`, the dataset in `datasets:`, and no `pipeline_tag`
  (no Hub task fits a supervised policy-value network).

**Uploads** (`chessnet hf-upload`, `HfApi.upload_folder`): the staged folder is compared
with the repository's `main`, file by file (SHA-256 for LFS files, the git blob id for the
others), and only what differs is committed, in one commit; a re-run uploads nothing. The
tag `v1.0.0` is created once and never moved: an existing tag must hold the same weights,
and otherwise nothing is uploaded (new weights get a new tag). Later card edits go to
`main` only. The repository must exist; the token comes from `HF_TOKEN` in the environment
only (`uv run --env-file .env ...`) and is never printed. Tests use an in-memory Hub.

**Supply chain.** Besides `microsoft/onnxruntime`, the GitHub repository of `onnxscript`
(`microsoft/onnxscript`), which the ONNX export uses, returns 404. Their PyPI packages are
still served, so the `onnx` extra pins the versions locked before the removal:
`onnxruntime==1.32.0` (uploaded 2026-11-13) and `onnxscript==0.7.2` (2026-09-09), with the
lockfile's hashes.

## 2026-11-30: Hugging Face dataset release

**Context.** The training data goes to the Hub as
`datasets/nikaata007/chessnet-lichess-2000plus` (owner decisions: CC0-1.0 with attribution
to Lichess; tag `v1`), in its original packed shards and as Parquet, built and uploaded by
a Kaggle CPU kernel because the 8.34 GB of shards live on Kaggle.

**Parquet rows.** One row per position, in the game's own colours: the records store the
side to move's view, and their `ply` is python-chess's `Board.ply()`, computed from the
fullmove number and the side to move, so an odd ply means Black was to move and
`ply // 2 + 1` is the fullmove number (this holds for any starting position, not only the
standard one). Each move is decoded with `encoding/moves.py` (never reimplemented) and
checked to be legal before it is written. Columns: `fen`, `move_uci`, `move_san`,
`result_side_to_move` (`win`/`draw`/`loss`), `result_white` in PGN's notation (`1-0`,
`1/2-1/2`, `0-1`), `ply`, `mover_elo`, `policy_index`, `split` (`train`, `validation`,
`test`: the Hub's canonical names; the shards say `val`). Integers are `int32`: lossless for
the records' 16-bit fields, and readable everywhere (the Hub documents no support for
unsigned columns). The rows hold no player names or game URLs; the records never did.

**Files.** Four shards per file (about 100 MB, inside the Hub's suggested 100 to 500 MB),
one row group per shard, zstd level 9: on the real validation shard 13% smaller than the
default level for 4% more time, while levels 15 and 19 gain 4% and 7% more for 5 to 9
times the time. pyarrow 26 (the `dataset` extra, Apache-2.0) writes the same bytes for the
same shards, so the export can resume and a re-run uploads nothing.

**Speed.** `unpack_board` now sets python-chess's bitboards directly instead of placing each
piece: 68 instead of 92 µs per position in the export, the same boards (the encoding tests
and the round-trip property test compare them). Most of the rest is python-chess writing the
FEN and the SAN.

**The kernel** stops before any work unless the `HF_TOKEN` secret is attached (a first push
cannot have it), checks every shard against the manifest, prints a heartbeat line every
minute in every step, stops the export cleanly at 5 h and the upload at 3 h, and resumes on
a re-run: the Hub keeps the committed files and the uploader skips them. The token reaches
only the upload's environment and is never printed. The `v1` tag is created once and must
then hold the same shards and Parquet files; the card may change on `main`.

- The card's Parquet example and the record table are checked: the record table is
  `docs/ARCHITECTURE.md`'s and must name the code's fields; with `--parquet`, the files' row
  counts must equal the manifest's.
- `ruff format` also formats Python code blocks in Markdown files, which changed a card
  snapshot; `tests/fixtures/` is excluded from ruff, because fixtures are compared byte for
  byte.

## 2026-12-02: Browser speed test (go/no-go for the web app)

**Context.** Before building the web app, a speed test measured the network in ONNX Runtime
Web 1.31.1 and a prototype search in JavaScript on the development laptop (results and method
in `docs/WEB_PERF.md`). Target: 300 playouts/s end to end in Chrome, with a variant whose
top-1 agreement with fp32 is at least 99% and mean |Δv| at most 0.01.

- **Variant: fp16** (7.3 MB, 99.94% top-1 agreement, mean |Δv| 0.0006). int8 fails the bar
  (94.3%, |Δv| 0.033; 93.8% with fp32 stem and heads) and is slow on WebGPU.
- **Provider: WebGPU first, WebAssembly as the fallback.** Chrome WebGPU with fp16 and lean
  move generation: 625 playouts/s. WebAssembly (2 threads, Chrome or Firefox): about 100.
- **Move generation must not go through chess.js's public API** in the search: it limits the
  search to about 450 playouts/s in the middlegame by itself, and to 230 with the network.
  chess.js's internal functions remove the limit (11,000+ playouts/s without a network).
- **No cross-origin isolation is needed for WebGPU** (same speed without the headers). It
  only buys WebAssembly threads: 1.75 times faster than one thread.
- The speed test's page and scripts stay in `web/` (`bench.html`, `src/bench/`, `bench/`);
  the prototype search is not the engine port.

## 2026-12-02: The web app after the speed test (owner decisions)

**Context.** The speed test (previous entry) said go, with four questions left: how the
search generates moves, which model the app downloads, where it is hosted, and how it
adapts to the device. The owner decided:

- **Move generation through chess.js's internal functions, behind one adapter.** chess.js
  is pinned to exactly 1.4.0, and a single module in `web/` touches its internals; the rest
  of the app goes through that module. Perft tests in CI check the move generator against
  published node counts: the start position, Kiwipete, and the chessprogramming.org
  positions 3 to 6, which cover en passant, promotions and castling. A move generator of our
  own replaces chess.js only if the internals break on an upgrade or profiling demands it;
  that change gets its own entry here.
- **One model for every provider: fp16.** `model.fp16.onnx` (7,299,930 bytes, SHA-256
  `dc3603e6…`, fixed in `chessnet.weights`) is published on chessnet-base at a new tag
  `v1.1.0`, which holds the same weights as `v1.0.0` plus this file; `v1.0.0` and
  chessnet-wide are not touched, and `download-weights` still pins `v1.0.0`. `hf-upload`
  converts the file itself (ONNX Runtime's float16 converter, inputs and outputs kept in
  float32), which gives the same bytes every time, and refuses it unless it agrees with
  PyTorch on 256 positions: the same best legal move for at least 99% of them and a mean
  |dv| of at most 0.01, the bar of the speed test. The app downloads it by the commit hash
  of `v1.1.0`, not by the tag's name, and checks its SHA-256.
- **Hosting: Cloudflare Pages instead of GitHub Pages, cross-origin isolated.** A `_headers`
  file sends `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy:
  require-corp`, so WebAssembly can run 2 threads: about 100 playouts/s instead of 60 on the
  CPU path. Checked on 2026-12-02:
  - Isolation does not stop the model download. From an isolated page, headless Chrome 136
    and Firefox 159 on Linux fetched `model.onnx` from
    `huggingface.co/nikaata007/chessnet-base/resolve/<commit>/` with `require-corp` and
    with `credentialless`: the Hub redirects to its CDN (`us.aws.cdn.hf.co`), the response
    passes the CORS check, the SHA-256 matched, and SharedArrayBuffer was available.
    `require-corp` is enough, and it is the mode Safari supports, so the app uses it.
  - Cloudflare Pages' free plan: unlimited static requests and bandwidth, 500 builds a
    month, 20,000 files per site, 25 MiB per file, `_headers` with up to 100 rules.
  - The 25 MiB limit matters: the WebGPU build of ONNX Runtime Web loads
    `ort-wasm-simd-threaded.asyncify.wasm`, 28.7 MB. The app ships it gzip-compressed
    (7.3 MB), decompresses it in the browser (`DecompressionStream`), checks its SHA-256
    and hands the bytes to ONNX Runtime (`env.wasm.wasmBinary`). The WebAssembly-only build
    (14.8 MB) fits as it is.
  - Cloudflare's documentation now points new static sites to Workers Static Assets, which
    has the same per-file limit and also reads `_headers`; Pages is still offered. The
    choice between them is for the deployment checkpoint.
- **Defaults per provider:** 64 leaves per network call on WebGPU and 16 on WebAssembly;
  WebAssembly threads = min(2, physical cores). Browsers report logical processors only
  (`navigator.hardwareConcurrency`), so the app counts half of them as physical cores (at
  least 1): 2 threads from 4 logical processors up.
- **Calibration on first load:** the app measures playouts/s on the provider it uses, scales
  its strength presets so a move takes about 1 to 3 s, shows the expected time per move, and
  keeps the measurement (per provider, model and app version) for later visits.
- **No WebGPU, the CPU path.** Chrome on Linux needs flags for WebGPU, and Firefox on Linux
  has none; those browsers run the network on WebAssembly. `docs/WEB_PERF.md` says so, and
  so will the app's help.

## 2026-12-03: The TypeScript core and its golden vectors

**Context.** The browser app needs the encoding, the move index and the search's rules in
TypeScript. v1.0 lost weeks to a sign bug between components, so the port must be provably
the same as the Python reference, not just plausibly so.

**Decision.**

- **Five modules in `web/src/core/`.** `chess.ts` is the chess.js adapter: the only module
  that imports chess.js, and the only one that touches its internals (`_moves`, `_makeMove`,
  `_undoMove`, `_hash`, …). It checks at load time that every internal it uses exists, so an
  upgrade that removes one fails at once with a list of what is missing, and a test checks
  the pin (exactly 1.4.0). `encoding.ts` (the 19 planes), `moves.ts` (the 4,672 index, both
  directions, and the legal mask: the only TypeScript implementation of the index),
  `value.ts` (WDL logits to v, softmax over the legal moves) and `rules.ts` (the search's
  terminal value and the policy-safe move) are ports of their Python counterparts.
- **The adapter gives python-chess's answers where chess.js differs.** chess.js keeps
  castling rights and an en-passant square as the FEN states them; python-chess drops
  castling rights whose king or rook is not on its square, and treats an en-passant square
  as real only if an en-passant capture is legal. Both matter: they change planes 12 to 16
  and the repetition key. The adapter loads the board without them, cleans them as
  python-chess does and only then applies them, because chess.js does not validate them and
  an en-passant square with no pawn behind it corrupts its board when the capture is undone.
  The repetition key is chess.js's Zobrist hash with the en-passant part only when the
  capture is legal; repetitions count over the whole game, which gives the same answer as
  python-chess's scan back to the last irreversible move. Missing FEN fields default as in
  python-chess, a position whose side not to move is in check is refused, and insufficient
  material follows python-chess's rule.
- **Legal moves come in python-chess's order.** The search breaks ties by the order of a
  node's children (the first best PUCT score, the first most visited move, a stable sort of
  the priors for the policy-safe move), so an order that differed would make the port pick
  other moves on ties. The adapter sorts chess.js's moves into the order python-chess
  generates them (piece moves from the highest square down, castling, pawn captures, single
  pushes, double pushes, en passant; in check, king moves first), and the golden vectors
  compare the order exactly.
- **One deliberate difference.** python-chess accepts an en-passant square with no pawn
  behind it and then generates a capture of a phantom pawn; the adapter drops such a square.
  These positions are invalid (python-chess's `status()` flags them), so the golden vectors
  leave them out and unit tests cover the adapter's behaviour.
- **Golden vectors** (`scripts/export_golden_vectors.py` → `web/test/golden/`, 770 kB of
  JSON, committed): 532 positions, each a FEN plus the moves played from it so that
  repetitions count. Curated ones cover en passant (legal, pinned along a rank and a
  diagonal, resolving a check), castling rights, every promotion and underpromotion, the
  218-move position, a piece on h8 (bit 63 of a plane), halfmove clocks, mates, stalemates,
  insufficient material and repetitions; seeded random games (120 × 4) add the rest. Each
  holds the planes (a 64-bit mask per binary plane, the float32 bits of a constant one), the
  legal moves with their indices in python-chess's order, and the rules' answers. Also: the
  move of every index in four positions, and the network's outputs (PyTorch, float32, the
  released safetensors) with the policy-safe move. TypeScript must match planes, indices,
  moves and rules exactly.
- **The network is compared too.** ONNX Runtime Web (its WebAssembly build runs under Node)
  evaluates the port's planes for every golden position. The float32 export must match
  PyTorch within 1e-4 per logit and 1e-5 in v (measured: 9e-6 and 2e-6); the app's fp16
  model within 0.05 and 0.02 (measured 0.016 and 0.0044), with the same best move for at
  least 99% of the positions (99.8%) and a mean |dv| of at most 0.01 (0.0003). Both models
  come from the Hub at their pinned commits, SHA-256 checked (`pnpm models`).
- **CI.** A separate `Web` workflow lints (Biome), type-checks, runs perft, the parity tests
  and the network test (which fails instead of skipping in CI), requires 100% coverage of
  `src/core/`, and builds. A second job regenerates the golden vectors from Python and fails
  if the committed ones differ (floats within 2e-4 + 1e-5 relative: other machines sum in
  another order). It runs on every change, so a Python change that alters the encoding
  fails here, not later in the browser.
- **The speed test's bench uses the core.** Its own encoder, move index and public-API
  rules (`web/bench/check-prototype.ts`) are gone; c8ba544 has them.

**Why not** generate the TypeScript from Python, or share a WebAssembly build of
python-chess: either would add a toolchain for what are a few hundred lines; the golden
vectors give the same guarantee at test time.

## 2026-12-03: The TypeScript engine and its parity with Python

**Context.** The browser app searches in TypeScript. The search must be the same search as
the Python engine's, not a lookalike: v1.0 lost weeks to sign bugs.

**Decision.**

- **A line-for-line port** (`web/src/engine/mcts.ts` of `src/chessnet/search/mcts.py`):
  c_puct 2.0, FPU reduction 0.2, virtual loss, batched leaves, terminal values with
  repetitions counted over the game's real moves, the sign flipped at every ply, tree reuse
  when a position continues the previous search's game, the same tie-breaking (first best
  score, most visits then mean value then prior). The one change of interface: the
  evaluator receives leaves (planes, legal moves' policy indices and a cache key) instead of
  boards, so the search encodes each position once. The cache key is the position's
  repetition key plus the halfmove clock up to 100, which is exactly what Python's
  `position_key` holds.
- **Search vectors.** The golden-vector script also runs Python's search with two stub
  evaluators that TypeScript reproduces bit for bit (uniform priors and value 0, where every
  tie falls to the order of the moves; and priors and values from integer arithmetic on the
  planes and indices, divided once), over 29 cases: batch sizes 1 to 64, 1 to 1,000
  playouts, mates, a position that allows mate, threefold repetition from the game's
  moves and the same position without them, promotions, en passant and four searches in a
  row on one tree. TypeScript must match the visits of every root move, the move, the values
  and the principal variation exactly; it does.
- **v1's sign tests run in TypeScript too** (mate in one for both colours, avoiding moves
  that allow mate, winning hanging material, the value's side, threefold detection from the
  real moves, tree reuse, budgets). One Python test position is invalid (the side not to
  move is in check), which the adapter refuses, so the TypeScript test uses a valid one.
- **Stopping mid-search.** A Web Worker handles a `stop` message only between tasks, and
  ONNX Runtime's promises can resolve without one, so the search yields to the event loop
  every 25 ms (`setImmediate` under Node, `scheduler.yield` where browsers have it, else a
  message channel, which avoids timers' 4 ms clamping). Results do not change.
- **The worker.** `init` (provider, model, session), `newGame`, `position(fen, moves)`,
  `go({simulations | movetime | policy})`, `stop`; replies `loading`, `ready` (provider,
  why the CPU path if so, threads, leaves per call), `progress` and `result` (move, SAN,
  value, PV in UCI and SAN, playouts, playouts/s), `error`. The message handling is a
  function apart from the worker, so Node tests drive it through the app's client.
- **Providers.** WebGPU when `navigator.gpu` yields an adapter, else WebAssembly, with
  the reason (`no-webgpu`, `no-adapter`, or `webgpu-failed` when the session cannot be
  created on WebGPU and the engine falls back). 64 leaves per call on WebGPU, 16 on
  WebAssembly; threads = min(2, max(1, floor(hardwareConcurrency / 2))), and 1 if the page
  is not cross-origin isolated. Only the chosen provider's ONNX Runtime bundle is loaded.
- **The model** is fetched by commit, checked by size and SHA-256, and kept in Cache
  Storage; a cached copy that fails the check is dropped and fetched again.
- **Strength parity under Node with ONNX Runtime Web**, not `onnxruntime-node` as first
  planned: the native package is 300 MB of binaries for every platform, and ONNX Runtime
  Web is the runtime the browser runs. `web/scripts/uci.ts` makes the engine a UCI engine;
  `scripts/web_strength_parity.py` plays it against the Python MCTS player with the
  evaluation's harness (opening book, each opening with both colours, watchdog). Both use
  the float32 network, so only the port differs, and 100 playouts per move: under Node,
  ONNX Runtime Web reaches about 110 playouts/s with 4 threads against PyTorch's 560, so 40
  games take about 50 minutes on the laptop. Because both engines are deterministic and
  break ties alike, an opening tends to give the same game with either colour.

**Result (2026-12-03, 40 games at 100 playouts, float32 network):** 11 wins, 18 draws and
11 losses for the TypeScript engine: 50.0%, 95% interval 38.5% to 61.5%. Every one of the
20 openings gave the same game twice, move for move, with either engine as White: the two
engines chose the same move at every one of the 3,580 plies, so the port plays exactly as
Python does. Mean game 89.5 plies; 0.69 s a move for TypeScript under Node, 0.18 s for
Python; 26 minutes in all.

## 2026-12-03: The web app's interface

**Context.** The engine runs in the browser (previous entries); the page around it should
be easy to play on any device, honest about speed and strength, and testable.

**Decision.**

- **Board:** cm-chessboard 8.15.8 (MIT, pinned), with its markers (legal moves, last move),
  promotion dialog and accessibility extension (keyboard move input). It is plain
  JavaScript, so `web/src/app/cm-chessboard.d.ts` declares the parts the app uses. A move box
  also takes typed moves (SAN or UCI), for keyboards and screen readers.
- **Strength presets** (owner's strength UX): Instant (the policy-safe move, no search),
  Normal, Strong and Max (400, 800 and 1,600 playouts on a fast device), and Custom (32 to
  20,000 playouts). Each preset has a time cap of 1, 2 and 3 s: it searches
  max(32, min(nominal, playouts/s × cap)) playouts, so on WebGPU (about 600 playouts/s) the
  presets keep their nominal playouts and on the CPU (about 100) they search 100, 200 and
  300. Every choice shows its expected time per move on this device, and a hint compares it
  with Normal in thinking ("about 2× as much as Normal: stronger, and slower"). Normal is
  the default. The strength picker and the game show no Elo; an end-to-end test checks the
  play page for it.
- **Playouts per move, shown and confirmed** (owner's review): each preset's label gives
  its playouts on this device and the time they take ("120 playouts, about 1 s"), the
  Custom box shows only for Custom, and a line under the presets confirms what chessnet's
  next move will search. A change during a search applies from the next move, and the line
  says so. The review found the Custom box showing for every preset (`.row`'s
  `display: flex` overrode `hidden`); a `[hidden]` reset fixes it.
- **Speed, measured honestly** (owner's review): "Speed" is the positions the network
  evaluated per second in the last search, which is this device's speed. "This move" is
  the playouts the search added and how long it took. A playout ends at a new leaf, which
  the network evaluates unless the evaluator's cache already has it, or at a finished game
  (checkmate or a draw), which needs no evaluation. The cache outlives a game, so a
  repeated opening is answered almost entirely from it. The first version showed
  playouts/s, which read 8,000 to 15,000 in a repeated opening on a CPU that evaluates
  about 100 positions a second. Below 16 new positions a move the speed is not shown,
  because so few are noise. Calibration still measures playouts/s on a fresh worker (no
  cache), because the time a move takes follows its playouts.
- **Game over:** a dialog gives the result ("You win", "chessnet wins" or "Draw —
  <reason>") with Rematch (the same side and start), New game (the Play-as choice) and
  Close.
- **The badge names the provider that plays:** the worker runs one evaluation before
  reporting ready, so a GPU that creates a session but cannot run it falls back to the CPU
  before the badge is drawn. The "why?" dialog and the console say what is active:
  provider, threads, batch, cross-origin isolation and which ONNX Runtime build (the CPU
  path loads the 15 MB WebAssembly build and never the 29 MB WebGPU one).
- **Calibration:** on the first visit the page searches a middlegame position (32 playouts
  to warm up, then 1.5 s) and keeps the playouts/s in local storage under the provider, the
  model's SHA-256 and the app version, so a new model or release measures again.
- **Device badge:** "GPU" or "CPU, N threads", with a "why?" dialog that gives the reason
  (no WebGPU, no adapter, WebGPU failed, or forced with `?provider=wasm`) and the browser
  notes: Chrome on Linux needs flags, Firefox on Linux has no WebGPU.
- **Games** end on checkmate, stalemate, insufficient material, threefold repetition and
  the 50-move rule, as the engine's search and the evaluation arena treat them, or by
  resignation. A takeback removes the player's last move and the engine's reply (or stops
  the search if the engine is still thinking). Games can start from a FEN; PGN is copied or
  downloaded. Light and dark themes follow the system, with a toggle that is remembered.
- **About page** (owner's decision): the ratings with their caveat. MCTS 800 rates 2557
  (2493 to 2622) on Stockfish 16's UCI_Elo scale, with the playout curve's points; that
  scale is Stockfish's limited-strength mode anchored to engine rating lists, not a human
  rating and not comparable with FIDE or Lichess ratings, and a Lichess bot rating would be
  the real-world check. It links to the model card. The no-Elo rule covers the strength
  picker and the game only.
- **Styling apart from logic**, so a visual redesign never touches tested code: every
  colour, font, size, spacing and duration is a custom property in
  `web/src/app/styles/tokens.css`; `app.css` and `board.css` (the board's `chessnet` class,
  over cm-chessboard's base rules) use only those tokens; `theme.ts` names the board's
  class and assets (piece and marker sprites) and is the only TypeScript with visual
  choices. No TypeScript sets a style: the evaluation bar receives its value as the custom
  property `--white-chance`. `test/styles.test.ts` enforces this (no colour or length
  literals outside the tokens, every token used is defined, no style writes in the app's
  TypeScript).
- **End-to-end tests** (Playwright, Chromium, `pnpm e2e`, a CI job): the built app served
  by `vite preview` with cross-origin isolation; the network is served from the local cache
  in place of the Hub, so the app's size and SHA-256 checks still run. They cover loading,
  the device badge and its dialog, the presets' times and no Elo, the About page's ratings
  and caveat, playing 1.e4 and getting a
  legal reply with an expected line and a PGN, Instant answering at once, typed moves,
  takebacks, a new game as Black, an invalid and a valid FEN with a mate, and resigning.

## 2026-12-03: Hosting the web app on a Hugging Face static Space

**Context.** The page needs cross-origin isolation (COOP and COEP headers) for
multithreaded WebAssembly. The plan was Cloudflare Pages, but its 25 MiB per-file limit
does not fit ONNX Runtime's WebGPU build (`ort-wasm-simd-threaded.asyncify.wasm`,
28.7 MB). Shipping that file gzip-compressed would have needed a decompression step of our
own. The fallback was GitHub Pages, which cannot set headers, so WebAssembly would run on
one thread.

**Decision.** Host on Hugging Face static Spaces: `nikaata007/chessnet` for release and
`nikaata007/chessnet-staging` for tests. `scripts/deploy_space.py` uploads `web/dist` in one
commit, deletes files the build no longer has, and writes the Space README. The README sets
`sdk: static` and `custom_headers` (COEP `require-corp`, COOP `same-origin`, CORP
`cross-origin`). The Deploy workflow builds on every push to main that touches the app and
deploys to staging. Production deploys only on a manual run, which also needs
`--production` in the script. The token (`HF_SPACE_TOKEN`) is fine-grained and can write
only the two Spaces, so the CI secret cannot change the model or the dataset.

**Measured on staging** (2026-12-03, headless Chromium on the 4-thread laptop, CPU path):

- `crossOriginIsolated` is true, and WebAssembly runs on 2 threads. This holds on the
  Space's own address and inside the Space page on huggingface.co, which is isolated
  itself and lets its iframe be.
- The network loads from the model repo at its pinned commit under COEP; the Hub's CDN
  redirect sends CORS headers.
- The Space serves files over 10 MB (Xet) through a redirect to Hugging Face's CDN, whole,
  as `application/wasm`, with `Access-Control-Allow-Origin: *`. No gzip workaround is
  needed, and no file limit applies at this size. The redirect is `no-store` and its
  signed address changes on every request, so the browser's HTTP cache never reuses it.
  The app therefore caches ONNX Runtime's binary itself, as it does the model: it fetches
  it, checks its size and SHA-256 (pinned in `web/src/engine/runtime.ts`, and checked
  against the installed package by a test), keeps it in Cache Storage, and hands the bytes
  to ONNX Runtime (`env.wasm.wasmBinary`). Files of earlier versions are pruned from the
  cache.
- First visit: engine ready in 6.4 s (7.3 MB network plus the 14.8 MB CPU binary), and
  the page ready in 8.5 s including the one-time speed measurement. Repeat visit: ready
  in 2.1 s, with no network request for either file.
- WebGPU path: the 28.7 MB binary downloads through the same redirect, passes its
  checksum, is cached, and ONNX Runtime loads it. The test's software adapter
  (SwiftShader) lacks `shader-f16`, which the half-precision network needs, so the app
  falls back to the processor and says why. Real GPUs without `shader-f16` get the same
  fallback, and the console logs the reason.

**Rejected.**

- Cloudflare Pages: the 25 MiB limit, and the gzip workaround it would need.
- ONNX Runtime's binary on the model repo: it comes through the same CDN redirect, so
  the app would need the same caching, and it would split the app's files across two
  repositories.
- GitHub Pages: no headers, so one WebAssembly thread. It stays the fallback.

**Presentation** (owner's, 2026-12-04): the primary link everywhere (README, model card,
About page) is the Space's own address, <https://nikaata007-chessnet.static.hf.space/>,
where the app has the whole window. The Space page on huggingface.co frames the app under
Hugging Face's header, so the Space README sets `header: mini`, which shows the app
full-screen under a small floating header, and `fullWidth: true`; staging confirmed the
frame fills the window at desktop and phone sizes. The app stays cross-origin isolated
inside the frame. On wide screens the floating header covers the top right, so the page
marks itself when framed (`data-framed`) and its top bar keeps that corner clear (the
token `--framed-top-inset`). On phones the header shrinks to a button at the bottom right.
A browser opening the bare address is redirected to `/index.html`; only clients without a
browser's user agent (such as curl) are sent to huggingface.co.

## 2026-12-04: The float32 network on GPUs without half-precision shaders

**Context.** The half-precision network needs the WebGPU feature `shader-f16`. On an
adapter without it, ONNX Runtime refuses the session ("requires f16 but the device does
not support it"), and the app fell back to WebAssembly: about 100 playouts/s where the
GPU could run the float32 network at 482 (docs/WEB_PERF.md, Chrome WebGPU on Intel
Gen-12LP).

**Decision** (owner's): the worker picks one of three backends from what the browser
offers (`chooseBackend` in `web/src/engine/providers.ts`, unit-tested):

- **WebGPU with `shader-f16`:** WebGPU and the fp16 network (7.3 MB, tag v1.1.0).
- **WebGPU without `shader-f16`:** WebGPU and the fp32 network, which is the released
  `model.onnx` (14.3 MB, the v1.0.0 commit, pinned by commit and SHA-256 like the fp16).
- **No WebGPU, or no hardware adapter:** WebAssembly and the fp16 network.

A software fallback adapter (such as SwiftShader, which reports `isFallbackAdapter`)
counts as no adapter: it evaluated 1 position/s, far below WebAssembly. If WebGPU fails
anyway, the app falls back to WebAssembly with fp16 and logs ONNX Runtime's reason. The
badge reads "GPU, float32" in the fp32 case. The "why?" panel and the console name the
network file, and the speed measurement is kept per model file. Both networks and both
ONNX Runtime binaries go through the verified cache (size and SHA-256, Cache Storage), and
only the files the browser needs are downloaded.
`?provider=webgpu&model=fp32` forces the fp32 path, for checking it on a software
adapter.

**Checked:** with the fallback-adapter rule off, Chromium's software WebGPU (no
`shader-f16`) ran the fp32 network on WebGPU and played a move. The badge, the panel and
the console reported it, and Cache Storage held exactly the fp32 network and the WebGPU
binary.

## 2026-12-04: The web app's restyle, and where it differs from the design

**Context.** The owner commissioned a UI design for the web app (retro console on notebook
paper; desktop, tablet and phone screens in day and night themes, a component sheet, design
tokens, an asset list). The design was made from a brief written before the app existed, so
it disagrees with the app in places. The rule: the app's real, tested behaviour wins; the
design wins on visual style.

**Decision.** The tokens (`web/src/app/styles/tokens.css`) are the design's, under its
names, plus size tokens for every length the components use (the styles test allows no
other values); the board's colours and coordinates keep their previous token names as
aliases. Assets are self-hosted: the latin subsets of Press Start 2P, Silkscreen and VT323
(OFL 1.1, from Fontsource), 25 pixelarticons inlined as SVG symbols (MIT), and
cm-chessboard's "Standard" pieces (CC BY-SA 3.0, Cburnett and Rfc1394), already in use.
The board's markers and arrow head are chessnet's own sprites (plain squares and a
triangle). `web/src/app/licenses.txt` holds every licence text, linked from the About page.

Where the app differs from the design, and why:

- **Evaluation:** the design shows win, draw and loss. The first restyle showed White's
  chances in two bands, because the search kept only the expected outcome. Resolved: the
  search now carries the draw probability (see "Win, draw and loss through the search"
  below), and the bars and the card show the real win, draw and loss from White's view, as
  designed.
- **Presets:** the design gives each preset fixed playouts (400, 800, 1600) and a time. The
  app scales each preset's playouts to this device's measured speed (a move takes at most 1,
  2 or 3 s), so each preset shows its playouts here and the time. "Best for this device" is
  the strongest preset that plays its full playouts; on a slow processor, Normal. The custom
  slider runs from 32 playouts (fewer barely search) to 3200.
- **Speeds:** the PLAY tab gives the measured speed in playouts per second (the
  calibration's unit); the engine card's Speed counts network evaluations only, and "This
  move" gives the time, the playouts and how many came from memory (seen before, or a
  finished game). The times per move do not update during play; the note says they are
  measured on this device.
- **Badge:** "GPU", "GPU, float32" or "CPU, N threads", as before; the "why?" panel keeps
  the app's reason for the choice and its details, with the design's browser list. The
  design's "same moves, just slower" is not true (the presets search less on a processor),
  so the panel says so instead.
- **Game over:** the design's dialog has Close, Rematch and Copy PGN; the app keeps New
  game as well. Undo stays available after a checkmate (as before; only a resignation
  cannot be taken back). Rematch swaps colours in the same starting position, as the design
  and the original brief ask.
- **Start:** the app no longer starts a game on load: the PLAY tab chooses the colour and
  the strength, and Start begins. New game returns to the PLAY tab.
- **About:** a dialog, as designed, with the measured ratings by playouts (the design's
  per-preset placeholders cannot be filled: the presets scale with the device) and the
  caveat; the long About page stays for the intervals and the method.
- **Library limits:** the strength chip is a native select, styled as the design's list
  where the browser supports customisable selects (Chromium) and drawn by the system
  elsewhere. The arrow's ink outline is a hard drop shadow (cm-chessboard draws one line).
  The promotion picker keeps cm-chessboard's layout; the rest of the board dims behind it.
- **Dialogs** (settings, About, game over) are native modal dialogs, centred in the window
  rather than over the console; they trap the focus and close with Escape.
- **Captures:** a long list of captured pieces wraps inside your bar instead of running
  over your name.
- **Framed Space page:** on wide screens the page leaves room at the top for Hugging Face's
  floating header; on phones the Start bar leaves the bottom-right corner for its button.

## 2026-12-04: Win, draw and loss through the search

**Context.** The value head predicts win, draw and loss, but the search kept only
`v = P(win) - P(loss)`. The app's outcome card and evaluation bar were designed to show all
three, and GUIs can show them over UCI (`UCI_ShowWDL`).

**Decision** (owner's): carry the draw probability through MCTS, as Leela does, in Python
and in the TypeScript port, without changing how moves are chosen.

- Each evaluation returns P(draw) beside the value; each node sums it (`draw_sum`). Backup
  negates the value every ply but adds the draw unchanged: a draw is a draw for both sides.
- A result reports `wdl = ((1 + v - d) / 2, d, (1 - v - d) / 2)` from a node's mean value
  and mean draw, for the root (`wdl`) and the chosen move (`move_wdl`), so win minus loss is
  the value. Tiny negative results of rounding are clipped to 0.
- Terminal positions: a checkmate backs up no draw (the mating move reports win 1, draw 0,
  loss 0); stalemate and the draw rules back up a certain draw.
- Selection never reads the draws, so moves, visits and values are unchanged bit for bit.
  The Python tests compare searches with and without draws, and the regenerated golden
  vectors match the previous ones exactly in every existing field; the TypeScript search
  reproduces the new win/draw/loss numbers exactly. The stub evaluators of the vectors
  compute their draws with integer arithmetic and one division, so both languages get the
  same floats, and keep `draw <= 1 - |value|`.
- UCI: the standard `UCI_ShowWDL` check option, off by default, so v1.0.0's output is
  unchanged unless a GUI asks. When on, `wdl W D L` (per mille, summing to 1000 by largest
  remainder) follows the score, from the chosen move's chances like the score itself; in
  Mode policy, from the network's own evaluation.
- The web app shows the root's chances from White's view, in whole percentages summing to
  100. The 24-segment bar rounds the two band boundaries (not the bands), so it never
  overfills. A game decided on the board shows its result: checkmate 100% for the winner,
  stalemate or a draw rule 100% draw; after a resignation the last search's chances stay.
  Before the first search the bars are unlit.

## 2026-12-05: A calm, board-first redesign

**Context.** The retro console look (v1.1.0) was busy: tabs, a device badge, segmented
bars and three display fonts competed with the board. A new visual design puts the board
first and keeps everything else neutral.

**Decision:** restyle and re-lay-out the app; the engine, worker, search, encoding and game
logic are unchanged, and so are their tests. Where the design and the app's tested
behaviour disagree, the behaviour stays and the difference is listed here.

- **Palette ("Stone & berry"), light and dark:** berry is the player and actions (primary
  button, selections, the current move, focus, a light tint on the last move); teal is
  chessnet (its arrow, the first move of the line it expects, its search progress, its
  marker); red is check only; everything else is neutral. The tokens replace the old ones
  in `tokens.css`; the theme follows the system unless chosen, resolved before paint.
- **Type and icons:** Geist and Geist Mono (OFL 1.1) and Lucide icons (ISC; Feather's MIT),
  all self-hosted, credited in About and in the bundled licence texts. Pieces stay Cburnett.
- **Layout:** the board with coordinates outside it, a slim win/draw/loss bar beside it
  (above it on phones; unlit before the first search; off in Settings), chessnet's bar
  above (strength, thinking, `playouts / target` and a progress line) and yours below. The
  side panel has two states: before a game (colour, strength with the time per move here,
  Custom playouts, Start) and during one (moves with review, a typed-move field, chances and
  the expected line, Undo / Flip / Resign, Rematch after the end). The rest is in the header
  menu (a bottom sheet on phones): theme, PGN, FEN, engine info, Settings, About, links.
- **Kept from the app where the design differs:** the strength list marks the preset that
  is best for this device; the preset playouts and ratings stay per playout count (the
  presets scale to the device, so per-preset ratings would mislead); the engine info keeps
  the app's own explanation of a slower device (the presets search fewer playouts there, so
  it plays a little weaker; it does not play the same moves more slowly), the WebGPU help
  and the last move's search; Custom keeps the engine's bounds (32 to 20000 playouts); the
  evaluation bar turns with the board; a screen-reader line confirms the next move's search.
- **Dropped with the old design:** the "Slow here" tag, "Adaptive: coming soon", the Reduce
  effects setting (the system's reduced-motion setting still applies), the device badge (in
  Engine info now), the Play button of the move field (Enter plays), the game-over icon and
  copy button.
- **Styles test:** properties a stylesheet derives for one component (the board's size from
  the window, the evaluation bar's stops from its data) count as defined, and `--progress`
  (the search's and the download's progress) joins the values main.ts may set. Colours and
  lengths still come only from the tokens.
- **Contrast test:** the new pairs at AA in both themes, 3:1 for the focus ring and the
  marks, and the engine's arrow measured over its halo on both square colours.

## 2026-12-05: Custom playouts capped per device

**Context.** Custom accepted up to 20,000 playouts on any device: minutes a move on a
processor, and a search tree large enough to strain a phone's memory. The redesign also
marked the preset "best here", which the owner asked to remove.

**Decision** (owner's): Custom's most is the lower of what fits in about 30 s a move at the
device's measured speed and what fits in a memory budget for the search tree in the worker;
the estimated time a move always shows beside the value. The "best here" marker is gone.

- **Measured** with `node --expose-gc bench/tree-memory.ts` (the TS engine with a stand-in
  network that answers at once): 5.5 to 12.2 kB of heap per playout, more in wider
  positions; the evaluation cache is about 19 MB at its bound of 50,000 positions; with the
  opponent always playing the expected reply, the reused tree reached 1.07 times a move's
  playouts.
- **Budget:** 16 KiB a playout (rounded up) and 96 MiB for the tree, so at most 6,144 root
  visits. With the cache, the worker's heap stays near 115 MB, well under what phones give a
  page, beside the network's runtime.
- **Every search** passes that count to the engine as a node limit (`go` option `nodes`, the
  search's existing root-visit limit), so a tree reused from earlier moves can never grow
  past the budget. The presets (at most 1,600 playouts) never reach it.
- A value above the device's most shows as that most, and is what the next move searches;
  the typed value is kept, so a faster device later can use it.
