"""Hugging Face model cards, written from recorded values only.

Every value on a card is read from one of these sources, never assumed:

* the training checkpoint: the model and training configuration, the optimizer's settings,
  the training state and the validation metrics at its step;
* the dataset's ``manifest.json``, which must be the one the checkpoint records: source,
  filters, games and positions per split;
* ``docs/TRAINING.md``: the training run's hardware, run time, epochs and GPU hours (the
  session results that name the checkpoint's commit, and the table of GPU hours used);
* ``docs/MODEL_CARD.md``: the 800 to 1,600 playouts gap, and what the comparison of wide
  and base shows;
* ``README.md``: the rating caveat and the limitations, verbatim; ``LICENSE``: the author;
* the evaluation results in ``eval/results/``, which must be for the same checkpoint:
  every match, puzzle run, ladder and scaling curve, drawn by the code that writes
  ``docs/MODEL_CARD.md``.

Descriptions of the method (architecture, encoding, loss) come from this code. A value the
card needs that no source records stops it with :class:`CardError`. Only the values named in
:data:`MAY_BE_UNRECORDED` may be missing: they are written as "not recorded" and listed in
:attr:`Card.not_recorded`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

from chessnet import __version__
from chessnet.encoding.board import NUM_PLANES
from chessnet.encoding.moves import (
    KNIGHT_PLANE_OFFSET,
    NUM_MOVE_TYPES,
    POLICY_SIZE,
    UNDERPROMOTION_PLANE_OFFSET,
)
from chessnet.eval.ladder import ladder_table
from chessnet.eval.suite import summary_table
from chessnet.model.checkpoint import Checkpoint, load_checkpoint
from chessnet.model.resnet import ChessNet, count_parameters
from chessnet.weights import (
    GITHUB_REPOSITORY,
    HUB_DATASET,
    HUB_MODELS,
    HUB_REVISION,
    HubModel,
    sha256_of,
)

NOT_RECORDED: Final = "not recorded"
#: The values a card may lack. They are written as "not recorded" and reported instead of
#: stopping the card; any other missing value is an error.
MAY_BE_UNRECORDED: Final = frozenset(
    {"hardware", "wall time", "GPU hours", "Adam betas and epsilon", "800 to 1,600 gap"}
)
#: Where the card's chart goes in the Hub repository.
CHART_PATH: Final = "images/scaling.svg"
TAGS: Final = ("chess", "game-playing", "alphazero", "mcts", "pytorch", "onnx")
CAVEAT_START: Final = "**These ratings are not human ratings.**"
_TRAINING_DOC: Final = "docs/TRAINING.md"
_WEB_PERF_DOC: Final = "docs/WEB_PERF.md"
_COUNTS: Final = {4: "four", 5: "five", 6: "six"}
_MODEL_CARD_DOC: Final = "docs/MODEL_CARD.md"


class CardError(ValueError):
    """A value the card needs is not recorded in its sources, or the sources disagree."""


@dataclass(frozen=True)
class CardSources:
    """Where a card's values come from: a checkpoint, its dataset manifest and a checkout."""

    checkpoint: Path
    manifest: Path
    #: The repository checkout: README.md, LICENSE, docs/ and eval/results/.
    repository: Path = Path()

    @property
    def results(self) -> Path:
        return self.repository / "eval" / "results"


@dataclass(frozen=True)
class Card:
    """A rendered model card."""

    text: str
    #: The values written as "not recorded" (see :data:`MAY_BE_UNRECORDED`).
    not_recorded: tuple[str, ...]
    #: Files the card shows, to publish next to it: {path in the Hub repository: file}.
    files: dict[str, Path]


class _Unrecorded:
    """Collects the optional values that no source records."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def __call__(self, name: str) -> str:
        assert name in MAY_BE_UNRECORDED, name
        self.names.append(name)
        return NOT_RECORDED


def _need(mapping: Any, key: str, what: str, source: str) -> Any:
    value = mapping.get(key) if isinstance(mapping, dict) else None
    if value is None:
        raise CardError(f"{what} is not recorded in {source}")
    return value


# --- Markdown sources ----------------------------------------------------------------------


def _read(repository: Path, name: str) -> str:
    path = repository / name
    if not path.is_file():
        raise CardError(f"{path} is missing")
    return path.read_text(encoding="utf-8")


def _sections(text: str, pattern: str) -> list[tuple[str, str]]:
    """(heading, body) of every heading matching ``pattern``; a body ends at the next
    heading of the same or a higher level (code blocks are skipped)."""
    lines = text.splitlines()
    found = []
    for index, line in enumerate(lines):
        if not re.match(pattern, line):
            continue
        level = len(line) - len(line.lstrip("#"))
        body: list[str] = []
        fenced = False
        for following in lines[index + 1 :]:
            fenced ^= following.startswith("```")
            heading = re.match(r"(#+) ", following)
            if not fenced and heading and len(heading.group(1)) <= level:
                break
            body.append(following)
        found.append((line, "\n".join(body)))
    return found


def _section(text: str, heading: str, source: str) -> str:
    found = _sections(text, re.escape(heading))
    if not found:
        raise CardError(f"{source} has no section {heading!r}")
    return found[0][1]


def _table(text: str, what: str, source: str) -> tuple[list[str], list[list[str]]]:
    """The header and rows of the first Markdown table in ``text``."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif rows:
            break
    if len(rows) < 3:
        raise CardError(f"{source} has no table of {what}")
    return rows[0], rows[2:]


def _paragraph(text: str, start: str, what: str, source: str) -> str:
    for block in re.split(r"\n[ \t]*\n", text):
        if block.strip().startswith(start):
            return block.strip()
    raise CardError(f"{what} is not in {source} (a paragraph starting {start!r})")


def _list_items(text: str) -> list[str]:
    """The items of the Markdown bullet lists in ``text``, each with its continuation lines."""
    items: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("- "):
            items.append([line])
        elif items and line.startswith("  ") and line.strip():
            items[-1].append(line)
        elif not line.strip() and items and items[-1][-1] != "":
            items[-1].append("")
    return ["\n".join(item).strip() for item in items]


@dataclass(frozen=True)
class _Run:
    """What docs/TRAINING.md records about the training run of one model."""

    gpu: str | None
    machine: str | None
    wall_time: str | None
    epochs_steps: str | None
    gpu_hours: str | None
    #: What the docs add to the GPU hours, e.g. on which GPU and how the quota counted them.
    gpu_hours_note: str
    session_gpu_hours: str | None


def _training_run(repository: Path, preset: str, commit: str, *, released: bool) -> _Run:
    """The session results that name ``commit``, and the GPU hours table's row for them."""
    text = _read(repository, _TRAINING_DOC)
    session = next(
        (
            (heading, body)
            for heading, body in _sections(text, r"## Session \d+ results")
            if f"`{commit[:7]}`" in body
        ),
        None,
    )
    if session is None:
        raise CardError(f"{_TRAINING_DOC} has no session results for the commit {commit[:7]}")
    number = re.match(r"## Session (\d+)", session[0]).group(1)  # type: ignore[union-attr]
    header, rows = _table(session[1], "session results", _TRAINING_DOC)
    column = next((i for i, cell in enumerate(header) if cell.startswith(preset)), None)

    def cell(label: str) -> str | None:
        row = next((row for row in rows if row and row[0] == label), None)
        return row[column] if row is not None and column is not None else None

    run_time = cell("Run time")
    wall = re.match(r"([\d.]+ h)\b", run_time or "")
    gpu = re.search(r"GPU \d+", header[column]) if column is not None else None
    machine = session_hours = None
    used = _section(text, "### GPU hours used", _TRAINING_DOC)
    used_header, used_rows = _table(used, "GPU hours used", _TRAINING_DOC)
    if {"Kernel", "Machine", "GPU hours"} <= set(used_header):
        kernel, where, hours = (used_header.index(n) for n in ("Kernel", "Machine", "GPU hours"))
        row = next((r for r in used_rows if f"session {number}" in r[kernel]), None)
        if row is not None:
            machine, session_hours = row[where], row[hours]
    subject = "the released network" if released else f"`?{re.escape(preset)}`?"
    sentence = rf"Training {subject} took ([\d.]+) GPU[ -]hours(.*?)\.(?=\s|$)"
    recorded = re.search(sentence, text, re.S)
    return _Run(
        gpu=gpu.group(0) if gpu else None,
        machine=machine,
        wall_time=wall.group(1) if wall else None,
        epochs_steps=cell("Epochs, steps"),
        gpu_hours=recorded.group(1) if recorded else None,
        gpu_hours_note=" ".join(recorded.group(2).split()) if recorded else "",
        session_gpu_hours=session_hours,
    )


def _author(repository: Path) -> str:
    found = re.search(r"Copyright \(c\) [\d\s,-]+ (.+)", _read(repository, "LICENSE"))
    if not found:
        raise CardError("LICENSE names no copyright holder")
    return found.group(1).strip()


# --- Recorded data -------------------------------------------------------------------------


def _manifest(path: Path, checkpoint: Checkpoint) -> dict[str, Any]:
    if not path.is_file():
        raise CardError(f"the dataset manifest {path} is missing")
    if sha256_of(path) != checkpoint.dataset_manifest_hash:
        raise CardError(f"{path} is not the manifest of the data this checkpoint was trained on")
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


def _results(directory: Path, name: str, sha256: str) -> dict[str, Any]:
    path = directory / name
    if not path.is_file():
        raise CardError(f"the evaluation results {path} are missing")
    results: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if results.get("sha256") != sha256:
        raise CardError(f"{path} holds the results of another checkpoint")
    return results


def _ladders(directory: Path, stem: str, sha256: str) -> list[dict[str, Any]]:
    ladders = [
        _results(directory, path.name, sha256)
        for path in sorted(directory.glob(f"{stem}.ladder*.json"))
    ]
    ladders = [ladder for ladder in ladders if ladder.get("rating")]
    if not ladders:
        raise CardError(f"no ladder results with a rating for {stem} in {directory}")
    return sorted(ladders, key=lambda ladder: ladder["plan"]["simulations"])


# --- Formatting ----------------------------------------------------------------------------


def _demoted(section: str) -> str:
    """A generated MODEL_CARD.md section with its headings one level down."""
    return re.sub(r"^(#+) ", r"#\1 ", section.rstrip("\n"), flags=re.MULTILINE)


def _percent(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def _rating(rating: dict[str, Any]) -> str:
    """'2557 (95% CI 2493 to 2622)', or a bound when the ladder was swept."""
    value, low, high = rating["rating"], rating["low"], rating["high"]
    if value is None:
        return f"at least {low:.0f}" if low is not None else f"at most {high:.0f}"
    return f"{value:.0f} (95% CI {low:.0f} to {high:.0f})"


def _front_matter() -> list[str]:
    return [
        "---",
        "license: mit",
        "library_name: chessnet",
        "tags:",
        *(f"- {tag}" for tag in TAGS),
        "datasets:",
        f"- {HUB_DATASET}",
        "---",
        "",
    ]


def _weights_name(checkpoint: Checkpoint, preset: str) -> str:
    """The weights' name: preset, encoding version and training date (as in MODEL_CARD.md)."""
    day = checkpoint.created_at[:10].replace("-", "")
    return f"chessnet-{preset}-e{checkpoint.encoding_version}-{day}"


def _weights_text(checkpoint: Checkpoint, preset: str) -> str:
    """The weights' name, with what its "e" means (an encoding version, not an epoch)."""
    train = checkpoint.config.get("train") or {}
    state = checkpoint.extra.get("train_state") or {}
    version = checkpoint.encoding_version
    epoch = f"epoch {state['epoch'] + 1}" if "epoch" in state else "its last epoch"
    of = f" of {train['epochs']:g}" if "epochs" in train and "epoch" in state else ""
    return (
        f"Weights `{_weights_name(checkpoint, preset)}` (`e{version}` is input encoding version "
        f"{version}, not an epoch: the checkpoint is from {epoch}{of})"
    )


def _fp16_row(repository: Path, tag: str) -> str:
    """The files table's row for the fp16 export, with its accuracy from docs/WEB_PERF.md."""
    section = _section(_read(repository, _WEB_PERF_DOC), "## Model variants", _WEB_PERF_DOC)
    _, rows = _table(section, "model variants", _WEB_PERF_DOC)
    row = next((row for row in rows if row and row[0] == "fp16"), None)
    if row is None or len(row) < 4:
        raise CardError(f"the fp16 variant's accuracy is not recorded in {_WEB_PERF_DOC}")
    return (
        f"| `model.fp16.onnx` | the same network in half precision ({row[1]}), the browser "
        f"app's model, added in tag `{tag}`: its best move equals fp32's for {row[2]} of the "
        f"validation positions tested, and its value differs by {row[3]} on average "
        f"([docs/WEB_PERF.md]({GITHUB_REPOSITORY}/blob/main/docs/WEB_PERF.md)); on GPUs "
        "without half-precision shaders the app runs `model.onnx` |"
    )


def _sums_row(files: Collection[str]) -> str:
    count = _COUNTS.get(len(files), str(len(files)))
    return f"| `SHA256SUMS` | the SHA-256 of the {count} files above |"


def _hub_link(model: str) -> str:
    repo = HUB_MODELS[model].repo
    return f"[{repo.split('/')[1]}](https://huggingface.co/{repo})"


def _links(web_app: str | None) -> list[str]:
    lines = [
        "## Links",
        "",
        f"- Code, documentation and every evaluation game: <{GITHUB_REPOSITORY}>",
        f"- The chessnet {HUB_REVISION.removeprefix('v')} release (base's training checkpoint "
        f"and ONNX export): <{GITHUB_REPOSITORY}/releases/tag/{HUB_REVISION}>",
        f"- Training data: <https://huggingface.co/datasets/{HUB_DATASET}>",
    ]
    if web_app:
        lines.append(f"- Play it in the browser: <{web_app}>")
    return lines


def _citation(author: str, year: str) -> list[str]:
    return [
        "## Citation",
        "",
        "```bibtex",
        "@software{chessnet,",
        f"  author = {{{author}}},",
        "  title = {chessnet: an AlphaZero-style chess engine trained on Lichess games},",
        f"  year = {{{year}}},",
        f"  version = {{{HUB_REVISION.removeprefix('v')}}},",
        f"  url = {{{GITHUB_REPOSITORY}}},",
        "}",
        "```",
    ]


# --- Sections ------------------------------------------------------------------------------


def _architecture(checkpoint: Checkpoint, parameters: int, encoding: str) -> list[str]:
    model = checkpoint.model_config
    filters, se = model.filters, model.se_ratio
    se_text = (
        f"ratio {se}: global average pooling, {filters} → {max(filters // se, 1)} (ReLU) → "
        f"{2 * filters}, one half a sigmoid scale per channel and the other a bias"
        if se
        else "none"
    )
    return [
        "## Architecture",
        "",
        "| | |",
        "|---|---|",
        "| Type | SE-ResNet policy-value network (a Leela Chess Zero-style residual tower) |",
        f"| Trunk | 3x3 convolution of the {NUM_PLANES} input planes to {filters} channels, then "
        f"{model.blocks} residual blocks of {filters} filters (conv-BN-ReLU-conv-BN, "
        "squeeze-excitation, skip connection, ReLU) |",
        f"| Squeeze-excitation | {se_text} |",
        f"| Policy head | 3x3 convolution ({filters} → {filters}), BN, ReLU, 1x1 convolution "
        f"({filters} → {NUM_MOVE_TYPES}): {NUM_MOVE_TYPES} x 8 x 8 = {POLICY_SIZE:,} move "
        "logits |",
        f"| Value head | 1x1 convolution ({filters} → {model.value_channels}), BN, ReLU, fully "
        f"connected {model.value_channels * 64:,} → {model.value_hidden}, ReLU, "
        f"{model.value_hidden} → 3 logits: win, draw and loss for the side to move |",
        f"| Parameters | {parameters:,} |",
        f"| Input | {NUM_PLANES} x 8 x 8 planes from the side to move's perspective, encoding "
        f"version {checkpoint.encoding_version} ({encoding}) |",
    ]


def _encoding() -> list[str]:
    queen_like = KNIGHT_PLANE_OFFSET
    knight = UNDERPROMOTION_PLANE_OFFSET - KNIGHT_PLANE_OFFSET
    under = NUM_MOVE_TYPES - UNDERPROMOTION_PLANE_OFFSET
    return [
        "### Input and output encoding",
        "",
        "When Black is to move, the board is mirrored first (`board.mirror()` in python-chess: "
        "ranks flipped, colours, castling rights and the en-passant square swapped), so the "
        "side to move always looks like White. The planes are indexed `[plane, rank, file]` "
        "from that view, so `planes[:, 0, 0]` is a1:",
        "",
        "| Planes | Content |",
        "|--------|---------|",
        "| 0-5 | the mover's pawns, knights, bishops, rooks, queens, king (1 on each square "
        "holding one) |",
        "| 6-11 | the opponent's pieces, in the same order |",
        "| 12-15 | castling rights, each a constant plane: mover O-O, mover O-O-O, opponent "
        "O-O, opponent O-O-O |",
        "| 16 | the en-passant target square, only when an en-passant capture is legal |",
        "| 17 | the halfmove clock / 100, clipped to 1 (constant plane) |",
        "| 18 | all ones |",
        "",
        f"The policy's {POLICY_SIZE:,} logits are AlphaZero's {NUM_MOVE_TYPES} move types on "
        f"each of the 64 from-squares, flattened plane-major: index = plane x 64 + "
        f"from-square, with square = 8 x rank + file in the mover's view. Planes 0-"
        f"{queen_like - 1} are queen-like moves (8 directions x 1 to 7 squares), "
        f"{queen_like}-{queen_like + knight - 1} the {knight} knight jumps, and "
        f"{UNDERPROMOTION_PLANE_OFFSET}-{NUM_MOVE_TYPES - 1} the {under} underpromotions "
        "(3 directions x knight, bishop, rook); a queen promotion is the queen-like move. For "
        "Black to move, mirror the decoded squares back (`chess.square_mirror`). The value "
        "logits are win, draw and loss for the side to move; the engine uses "
        "v = P(win) - P(loss).",
        "",
        "The reference implementation, which the engine and the training data use, is "
        f"[`chessnet/encoding/`]({GITHUB_REPOSITORY}/tree/main/src/chessnet/encoding): "
        "`board.py` for the planes and `moves.py` for the move index.",
    ]


def _hyperparameters(
    checkpoint: Checkpoint, run: _Run, unrecorded: _Unrecorded, source: str
) -> list[str]:
    train = _need(checkpoint.config, "train", "the training configuration", source)

    def need(key: str, what: str) -> Any:
        return _need(train, key, what, source)

    state = _need(checkpoint.extra, "train_state", "the training state", source)
    total = _need(state, "total_steps", "the planned steps", source)
    groups = (checkpoint.optimizer_state or {}).get("param_groups") or []
    optimizer = need("optimizer", "the optimizer")
    if optimizer == "adamw" and groups and "betas" in groups[0]:
        beta1, beta2 = groups[0]["betas"]
        name = f"AdamW, β1 = {beta1:g}, β2 = {beta2:g}, ε = {groups[0]['eps']:g}"
    else:
        name = f"{'AdamW' if optimizer == 'adamw' else optimizer}; " + unrecorded(
            "Adam betas and epsilon"
        )
    decay = need("weight_decay", "the weight decay")
    network = ChessNet(checkpoint.model_config)
    matrices = sum(1 for p in network.parameters() if p.ndim > 1)
    decay_text = f"{decay:g}"
    if len(groups) == 2 and groups[1]["weight_decay"] == 0 and len(groups[0]["params"]) == matrices:
        decay_text += " on convolution and linear weights; none on biases and batch-norm parameters"
    epochs = need("epochs", "the epochs")
    epoch_text = f"{epochs:g}, {total:,} steps"
    if run.epochs_steps and "completed" in run.epochs_steps:
        epoch_text += " (completed)"
    best = state.get("best_val_loss") == checkpoint.metrics.get("loss")
    amp = need("amp", "the precision setting")
    precision = "fp16 autocast (AMP) with a GradScaler" if amp else "fp32"
    if amp and checkpoint.scaler_state is None:
        precision = "fp32 (AMP was on, but no GradScaler ran: not on a GPU)"
    if run.machine and run.gpu:
        hardware = f"one T4 GPU ({run.gpu} of Kaggle's {run.machine} machine)"
    else:
        hardware = unrecorded("hardware")
    if run.gpu_hours:
        gpu_hours = f"{run.gpu_hours} {run.gpu_hours_note}".strip()
    else:
        gpu_hours = unrecorded("GPU hours")
        if run.session_gpu_hours and run.wall_time:
            gpu_hours += (
                f" separately: this run took {run.wall_time} on its GPU, next to another run on "
                f"the session's other GPU; the session counted {run.session_gpu_hours} GPU hours"
            )
    return [
        "| Hyperparameter | Value |",
        "|----------------|-------|",
        f"| Optimizer | {name} |",
        f"| Learning rate | {need('lr', 'the learning rate'):g} (peak) |",
        f"| Weight decay | {decay_text} |",
        f"| Schedule | linear warmup over {need('warmup_steps', 'the warmup steps'):,} steps, "
        f"then cosine decay to {need('min_lr_ratio', 'the final learning-rate ratio'):g} x "
        f"the peak at step {total:,} |",
        f"| Batch size | {need('batch_size', 'the batch size'):,} positions |",
        f"| Epochs | {epoch_text} |",
        f"| Checkpoint | step {checkpoint.step:,} (epoch {state.get('epoch', 0) + 1})"
        + (", the lowest validation loss |" if best else " |"),
        f"| Label smoothing | {need('label_smoothing', 'the label smoothing'):g} (policy) |",
        f"| Value-loss weight | {need('value_loss_weight', 'the value-loss weight'):g} |",
        f"| Gradient clipping | global norm {need('grad_clip', 'the gradient clipping'):g} |",
        f"| Precision | {precision} |",
        f"| torch.compile | {'yes' if need('compile', 'the compile setting') else 'no'} |",
        f"| Seed | {need('seed', 'the seed')} |",
        f"| Hardware | {hardware} |",
        f"| Wall time | {run.wall_time or unrecorded('wall time')} |",
        f"| GPU hours | {gpu_hours} |",
    ]


def _training(checkpoint: Checkpoint, run: _Run, unrecorded: _Unrecorded) -> list[str]:
    source = f"the checkpoint ({_TRAINING_DOC} for the run)"
    train = _need(checkpoint.config, "train", "the training configuration", source)
    commit = checkpoint.git_sha or ""
    return [
        "## Training",
        "",
        "Supervised learning on human games: the policy learns the move played "
        "(cross-entropy with label smoothing) and the value the game's result for the side "
        "to move (win/draw/loss cross-entropy). The loss is policy cross-entropy + "
        f"{_need(train, 'value_loss_weight', 'the value-loss weight', source):g} x value "
        "cross-entropy, with no legal-move mask. It was trained with `chessnet train` "
        f"(chessnet {checkpoint.chessnet_version}, commit `{commit[:7]}`) on Kaggle.",
        "",
        *_hyperparameters(checkpoint, run, unrecorded, source),
    ]


def _data(manifest: dict[str, Any], checkpoint: Checkpoint) -> list[str]:
    source = "the dataset manifest"
    location = _need(_need(manifest, "source", "the source", source), "location", "the source",
                     source)  # fmt: skip
    month = re.search(r"(\d{4})-(\d{2})\.pgn", location)
    if not month:
        raise CardError(f"the source month is not recorded in {source}")
    when = date(int(month.group(1)), int(month.group(2)), 1).strftime("%B %Y")
    config = _need(manifest, "config", "the data configuration", source)
    filters = _need(config, "filters", "the filters", source)
    games = _need(manifest, "games", "the game counts", source)
    splits = _need(manifest, "splits", "the splits", source)
    names = {"train": "train", "val": "validation", "test": "test"}
    rows = [
        f"| {names.get(name, name)} | {split['games']:,} | {split['positions']:,} |"
        for name, split in splits.items()
    ]
    terminations = " or ".join(f"`{t}`" for t in filters["terminations"])
    return [
        "## Data",
        "",
        f"[{HUB_DATASET}](https://huggingface.co/datasets/{HUB_DATASET}) (CC0-1.0): positions "
        f"from the [Lichess open database](https://database.lichess.org/) dump of standard "
        f"rated games of {when} (`{location.rsplit('/', 1)[-1]}`), built by chessnet "
        f"{manifest['chessnet_version']} (commit `{manifest['git_commit'][:7]}`). The "
        f"checkpoint records the manifest's SHA-256 (`{checkpoint.dataset_manifest_hash}`).",
        "",
        f"A game was kept if both players were rated {filters['min_elo']} or more, its base "
        f"time was at least {filters['min_base_time']} s (no bullet), it ended by "
        f"{terminations}, it lasted at least {filters['min_plies']} plies and started from the "
        "standard position. The source is a dump of rated games only. "
        f"Of {games['scanned']:,} games scanned, {games['kept']:,} were kept, and split by "
        "game (a hash of the game's URL), so no game is in two splits:",
        "",
        "| Split | Games | Positions |",
        "|-------|------:|----------:|",
        *rows,
        "",
        "Each position is labelled with the move played from it and the game's result for "
        "the side to move.",
    ]


def _validation(checkpoint: Checkpoint) -> list[str]:
    metrics, source = checkpoint.metrics, "the checkpoint's metrics"
    train = checkpoint.config.get("train") or {}
    subset = _need(train, "val_batches", "the validation size", "the checkpoint") * _need(
        train, "batch_size", "the batch size", "the checkpoint"
    )

    def value(key: str) -> float:
        number: float = _need(metrics, key, key, source)
        return number

    return [
        f"On {subset:,} positions from held-out games (the validation subset, at the "
        "checkpoint's step):",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| Top-1 / top-3 / top-5 move accuracy | {_percent(value('top1'))} / "
        f"{_percent(value('top3'))} / {_percent(value('top5'))} |",
        f"| Top-1, White / Black to move | {_percent(value('top1_white'))} / "
        f"{_percent(value('top1_black'))} (gap {100 * value('top1_colour_gap'):.2f} points) |",
        f"| Top-1, opening / middlegame / endgame | {_percent(value('top1_opening'))} / "
        f"{_percent(value('top1_middlegame'))} / {_percent(value('top1_endgame'))} |",
        f"| WDL accuracy | {_percent(value('wdl_accuracy'))} |",
        f"| Value loss (WDL cross-entropy) | {value('value_loss'):.3f} |",
        f"| Policy loss (cross-entropy with label smoothing) | {value('policy_loss'):.3f} |",
    ]


def _gap(repository: Path, ladders: list[dict[str, Any]], unrecorded: _Unrecorded) -> str | None:
    """MODEL_CARD.md's gap between the first two ladders' playouts (both fitted together)."""
    if len(ladders) < 2:
        return None
    low, high = (ladder["plan"]["simulations"] for ladder in ladders[:2])
    found = re.search(
        rf"\*\*{low:,} to {high:,} playouts: ([+-]\d+) Elo \(95% CI ([+-]\d+) to ([+-]\d+)\)\*\*",
        _read(repository, _MODEL_CARD_DOC),
    )
    if not found:
        return f"{low:,} to {high:,} playouts: {unrecorded('800 to 1,600 gap')}"
    return (
        f"{low:,} to {high:,} playouts: **{found.group(1)} Elo** (95% CI {found.group(2)} to "
        f"{found.group(3)}), fitted to both ladders together"
    )


def _strength(
    repository: Path, full: dict[str, Any], ladders: list[dict[str, Any]], gap: str | None
) -> tuple[list[str], dict[str, Path]]:
    """The playing-strength section, and the chart it shows."""
    ratings = [
        f"- MCTS {ladder['plan']['simulations']}: **{_rating(ladder['rating'])}** "
        f"({ladder['rating']['games']} games against UCI_Elo "
        f"{ladder['plan']['levels'][0]} to {ladder['plan']['levels'][-1]})"
        for ladder in ladders
    ]
    lines = [
        "### Playing strength",
        "",
        "Measured with `chessnet eval` and `chessnet ladder`; every game is in "
        f"[eval/results/]({GITHUB_REPOSITORY}/tree/main/eval/results). Ratings on Stockfish "
        "16's limited-strength UCI_Elo scale (maximum-likelihood fits to each ladder):",
        "",
        *ratings,
    ]
    if gap:
        lines.append(f"- {gap}")
    files: dict[str, Path] = {}
    scaled = next((ladder for ladder in ladders if ladder.get("scaling_fit")), None)
    if scaled:
        fit, points = scaled["scaling_fit"], [p["simulations"] for p in scaled["scaling"]]
        verdict = "adds nothing significant" if fit["curvature_p"] >= 0.05 else "fits better"
        lines.append(
            f"- Strength against playouts, {points[0]:,} to {points[-1]:,} against UCI_Elo "
            f"{scaled['reference']}: **{fit['elo_per_doubling']:+.0f} Elo per doubling** (95% "
            f"CI {fit['low']:+.0f} to {fit['high']:+.0f}); a curve {verdict} (p = "
            f"{fit['curvature_p']:.2f})"
        )
    lines += ["", _paragraph(_read(repository, "README.md"), CAVEAT_START, "the rating caveat",
                             "README.md")]  # fmt: skip
    if scaled and scaled.get("chart"):
        chart = repository / scaled["chart"]
        if not chart.is_file():
            raise CardError(f"the scaling chart {chart} is missing")
        files[CHART_PATH] = chart
        lines += ["", f"![Rating against playouts on Stockfish's scale]({CHART_PATH})"]
    lines += [
        "",
        "### Full tables",
        "",
        "Generated from the results files by the code that writes the repository's "
        f"[docs/MODEL_CARD.md]({GITHUB_REPOSITORY}/blob/main/docs/MODEL_CARD.md), where "
        "`base-best.pt` is this network's training checkpoint.",
        "",
        _demoted(summary_table(_with_random_note(full, repository))),
    ]
    for ladder in ladders:
        lines += ["", _demoted(ladder_table({**ladder, "chart": None}))]
    return lines, files


def _with_random_note(full: dict[str, Any], repository: Path) -> dict[str, Any]:
    """The full suite with MODEL_CARD.md's note on the matches against a random mover
    (raw policy and policy-safe, and the decision about which counts), pointed to from the
    policy's row."""
    shows = _section(_read(repository, _MODEL_CARD_DOC), "### What the full suite shows",
                     _MODEL_CARD_DOC)  # fmt: skip
    note = next((item for item in _list_items(shows) if item.startswith("- **Against a random")),
                None)  # fmt: skip
    if note is None:
        raise CardError(f"{_MODEL_CARD_DOC} has no note on the matches against a random mover")
    matches = [
        {**match, "name": f"{match['name']} (see the note below)"}
        if match["name"] == "policy vs random"
        else match
        for match in full["matches"]
    ]
    return {**full, "matches": matches, "notes": [*full["notes"], " ".join(note[2:].split())]}


def _wide_matches(full: dict[str, Any], checkpoint: str) -> dict[str, Any]:
    """The full suite's results with only the matches played by ``checkpoint``."""
    matches = [
        m for m in full["matches"] if str(m["player"].get("weights", "")).endswith(checkpoint)
    ]
    if not matches:
        raise CardError(f"the full suite has no matches of {checkpoint}")
    return {**full, "matches": matches, "puzzles": [], "notes": [], "not_run": []}


def _wide_bullets(repository: Path) -> list[str]:
    shows = _section(_read(repository, _MODEL_CARD_DOC), "### What the full suite shows",
                     _MODEL_CARD_DOC)  # fmt: skip
    bullets = [item for item in _list_items(shows) if item.startswith("- **Wide vs base")]
    if not bullets:
        raise CardError(f"{_MODEL_CARD_DOC} does not say what the comparison with wide shows")
    return bullets


def _hub_source_note() -> str:
    """Which chessnet ``download-weights --source hf`` needs (from 1.1.0, released or not)."""
    note = "`download-weights --source hf` needs chessnet ≥ 1.1."
    if tuple(int(part) for part in re.findall(r"\d+", __version__)[:2]) < (1, 1):
        note += (" Until v1.1.0 is released, install chessnet from `main`, as below (`git clone` "
                 "checks out `main`).")  # fmt: skip
    return note


def _usage(model: str) -> list[str]:
    repo = HUB_MODELS[model].repo
    flag = "" if model == "base" else f" --model {model}"
    folder = f"checkpoints/hf/chessnet-{model}"
    lines = [
        "## How to use",
        "",
        "With [chessnet]("
        + GITHUB_REPOSITORY
        + "), which needs [uv](https://docs.astral.sh/uv/). "
        + _hub_source_note(),
        "",
        "```bash",
        f"git clone {GITHUB_REPOSITORY} && cd chess-ai",
        "uv sync",
        f"uv run chessnet download-weights --source hf{flag}  # {repo} at {HUB_REVISION}, "
        "SHA-256 checked",
    ]
    if model == "base":
        lines += [
            "uv run chessnet play                           # play it in the terminal",
            "```",
            "",
            f"`download-weights --source hf` saves `model.safetensors` and `config.json` in "
            f"`{folder}/`, where the engine finds them. For a chess GUI, add the UCI engine "
            "`.venv/bin/chessnet-uci` (`realpath .venv/bin/chessnet-uci` prints its full path); "
            f"the [README]({GITHUB_REPOSITORY}#in-a-chess-gui-uci) shows how for En Croissant "
            "and Cute Chess. chessnet 1.0.0 gets the same weights from the GitHub release "
            "(`download-weights` without `--source`).",
        ]
    else:
        lines += [
            f"uv run chessnet play --weights {folder}/model.safetensors",
            "```",
            "",
            "The UCI engine `.venv/bin/chessnet-uci` takes the same path in its `Weights` option.",
        ]
    lines += [
        "",
        "In Python, `load_network` builds the network from `config.json` and loads "
        "`model.safetensors`:",
        "",
        "```python",
        "from chessnet.model.checkpoint import load_network",
        "",
        f'network = load_network("{folder}/model.safetensors").eval()',
        "```",
    ]
    return lines


#: The card's raw-ONNX example; tests run it.
ONNX_EXAMPLE: Final = """import chess
import numpy as np
import onnxruntime as ort

from chessnet.encoding.board import encode_board  # the reference encoder
from chessnet.encoding.moves import index_to_move, legal_mask

session = ort.InferenceSession("model.onnx")
board = chess.Board()  # any position; encode_board mirrors it when Black is to move
planes = encode_board(board)[np.newaxis]  # (1, 19, 8, 8) float32
policy, wdl = session.run(["policy", "value"], {"planes": planes})

logits = np.where(legal_mask(board), policy[0], -np.inf)  # legal moves only
move = index_to_move(int(np.argmax(logits)), board)  # mirrored back for Black
win, draw, loss = np.exp(wdl[0]) / np.exp(wdl[0]).sum()  # for the side to move
print(board.san(move), f"v = {win - loss:+.3f}")
"""


def _onnx(spec: HubModel) -> list[str]:
    fp16 = (
        [
            "",
            f"`model.fp16.onnx` (from tag `{spec.tag}`) is used the same way: it also takes and "
            "returns float32, and holds the weights in half precision.",
        ]
        if "model.fp16.onnx" in spec.files
        else []
    )
    return [
        "### ONNX",
        "",
        f"`model.onnx` takes `planes`, float32 of shape (batch, {NUM_PLANES}, 8, 8), and returns "
        f"`policy` (batch, {POLICY_SIZE}) and `value` (batch, 3) logits. With ONNX Runtime, "
        "using chessnet's encoder for the planes and the move index:",
        "",
        "```python",
        ONNX_EXAMPLE.rstrip("\n"),
        "```",
        "",
        "Without chessnet, reproduce `encoding/board.py` and `encoding/moves.py` exactly; the "
        "layout is in the encoding section above.",
        *fp16,
    ]


def _limitations(repository: Path) -> list[str]:
    limits = _section(_read(repository, "README.md"), "## Limitations", "README.md").strip()
    return [
        "## Intended use and limitations",
        "",
        "Playing and analysis through chessnet's terminal game or any UCI chess GUI; "
        "research and teaching.",
        "",
        limits,
    ]


# --- Cards ---------------------------------------------------------------------------------


def model_card(model: str, sources: CardSources, *, web_app: str | None = None) -> Card:
    """The Hub model card for ``model`` ("base" or "wide").

    Raises:
        CardError: if a required value is not recorded, or a source belongs to another
            checkpoint or dataset.
    """
    if model not in HUB_MODELS:
        raise CardError(f"no published model {model!r}")
    spec = HUB_MODELS[model]
    sha256 = sha256_of(sources.checkpoint)
    if sha256 != spec.checkpoint_sha256:
        raise CardError(f"{sources.checkpoint} is not {spec.checkpoint} (its SHA-256 differs)")
    checkpoint = load_checkpoint(sources.checkpoint)
    preset = (checkpoint.config.get("train") or {}).get("model") or model
    manifest = _manifest(sources.manifest, checkpoint)
    run = _training_run(
        sources.repository, preset, checkpoint.git_sha or "", released=model == "base"
    )
    unrecorded = _Unrecorded()
    parameters = count_parameters(ChessNet(checkpoint.model_config))
    base = HUB_MODELS["base"]
    full = _results(sources.results, f"{Path(base.checkpoint).stem}.full.json",
                    base.checkpoint_sha256)  # fmt: skip
    if model == "base":
        lines, files = _base_card(checkpoint, manifest, run, unrecorded, parameters, full,
                                  sources, spec)  # fmt: skip
    else:
        lines, files = _wide_card(checkpoint, run, unrecorded, parameters, full, sources, spec)
    if web_app and model == "base":
        # After the title and the first paragraph: where to play it (the app plays base).
        play = (
            f"**Play it in your browser:** <{web_app}>. The search and the network run on "
            "your device (WebGPU, or WebAssembly on the processor)."
        )
        lines[3:3] = ["", play]
    author, year = _author(sources.repository), checkpoint.created_at[:4]
    lines += ["", *_links(web_app), "", *_citation(author, year)]
    text = "\n".join([*_front_matter(), *lines]) + "\n"
    return Card(text=text, not_recorded=tuple(unrecorded.names), files=files)


def _base_card(
    checkpoint: Checkpoint,
    manifest: dict[str, Any],
    run: _Run,
    unrecorded: _Unrecorded,
    parameters: int,
    full: dict[str, Any],
    sources: CardSources,
    spec: HubModel,
) -> tuple[list[str], dict[str, Path]]:
    ladders = _ladders(
        sources.results, Path(sources.checkpoint).stem, sha256_of(sources.checkpoint)
    )
    gap = _gap(sources.repository, ladders, unrecorded)
    strength, files = _strength(sources.repository, full, ladders, gap)
    splits = _need(manifest, "splits", "the splits", "the dataset manifest")
    metrics = checkpoint.metrics
    first = ladders[0]
    lines = [
        "# chessnet-base",
        "",
        f"The policy-value network of [chessnet]({GITHUB_REPOSITORY}), an AlphaZero-style "
        "chess engine. Unlike AlphaZero, it learned by supervised learning from "
        f"{splits['train']['positions']:,} positions of {splits['train']['games']:,} Lichess "
        "games between "
        "players rated "
        f"{manifest['config']['filters']['min_elo']} or more, not by self-play. "
        f"{_weights_text(checkpoint, 'base')}, released with chessnet 1.0.0 (tag "
        f"`{HUB_REVISION}` here and on GitHub)."
        + (
            f" Tag `{spec.tag}` holds the same weights and adds the browser app's fp16 export."
            if spec.tag != HUB_REVISION
            else ""
        ),
        "",
        "Given a position, the network returns a probability for each of its "
        f"{POLICY_SIZE:,} move slots (the policy) and the chances of a win, a draw and a loss "
        "for the side to move (the value). Monte Carlo tree search (PUCT) uses both: the "
        "policy steers which moves the search explores, and the value scores the positions "
        "it reaches, in place of playing games out. The network alone predicts the move a "
        f"2000+ player made {_percent(metrics['top1'], 1)} of the time; with "
        f"{first['plan']['simulations']} playouts of search per move it rates "
        f"{first['rating']['rating']:.0f} on Stockfish's limited-strength UCI_Elo scale, "
        "which is not a human rating (see the caveat below).",
        "",
        "| File | Contents |",
        "|------|----------|",
        "| `model.safetensors` | the weights (a PyTorch state dict), loadable without pickle |",
        "| `config.json` | the architecture, input and output sizes, encoding version and "
        "provenance |",
        "| `model.onnx` | the ONNX export (dynamic batch size), the same file as the GitHub "
        "release's `base-best.onnx` |",
        "| `manifest.json` | the training dataset's manifest |",
        *([_fp16_row(sources.repository, spec.tag)] if "model.fp16.onnx" in spec.files else []),
        _sums_row(spec.files),
        "",
        f"{_hub_link('wide')} is a wider network trained on the same data for equal compute; "
        "its card compares the two.",
        "",
        *_architecture(checkpoint, parameters, "below"),
        "",
        *_encoding(),
        "",
        *_training(checkpoint, run, unrecorded),
        "",
        *_data(manifest, checkpoint),
        "",
        "## Results",
        "",
        "### Prediction",
        "",
        *_validation(checkpoint),
        "",
        *strength,
        "",
        *_usage("base"),
        "",
        *_onnx(spec),
        "",
        *_limitations(sources.repository),
    ]
    return lines, files


def _wide_card(
    checkpoint: Checkpoint,
    run: _Run,
    unrecorded: _Unrecorded,
    parameters: int,
    full: dict[str, Any],
    sources: CardSources,
    spec: HubModel,
) -> tuple[list[str], dict[str, Path]]:
    base_link = _hub_link("base")
    model = checkpoint.model_config
    comparison = _wide_matches(full, spec.checkpoint)
    lines = [
        "# chessnet-wide",
        "",
        f"A wider version of {base_link}, the network chessnet plays with, trained on the same "
        f"data with the same recipe for an equal-compute comparison: {model.blocks} residual "
        f"blocks of {model.filters} filters ({parameters:,} parameters), trained on the "
        f"second GPU of the session that trained base. {_weights_text(checkpoint, 'wide')}, "
        f"published with chessnet 1.0.0's evaluation (tag `{HUB_REVISION}`). The input "
        f"encoding, the heads, the data, the usage and the limitations are those of "
        f"{base_link}; this card gives what differs.",
        "",
        "| File | Contents |",
        "|------|----------|",
        "| `model.safetensors` | the weights (a PyTorch state dict), loadable without pickle |",
        "| `config.json` | the architecture, input and output sizes, encoding version and "
        "provenance |",
        "| `model.onnx` | the ONNX export (dynamic batch size) |",
        "| `manifest.json` | the training dataset's manifest (the same as base's) |",
        _sums_row(spec.files),
        "",
        *_architecture(checkpoint, parameters, f"as for {base_link}"),
        "",
        *_training(checkpoint, run, unrecorded),
        "",
        "## Results",
        "",
        "### Prediction",
        "",
        *_validation(checkpoint),
        "",
        "### Against base",
        "",
        *_wide_bullets(sources.repository),
        "",
        "The matches, from base's full evaluation suite:",
        "",
        _demoted(summary_table(comparison)),
        "",
        *_usage("wide"),
    ]
    return lines, {}
