"""Command-line entry point (``chessnet``)."""

import logging
from pathlib import Path
from typing import Annotated

import typer

from chessnet import __version__

app = typer.Typer(
    name="chessnet",
    help="AlphaZero-style chess engine: preprocess, train, play and evaluate.",
    no_args_is_help=True,
    add_completion=False,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"chessnet {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """AlphaZero-style chess engine: preprocess, train, play and evaluate."""


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


@app.command()
def preprocess(
    config: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Data config (YAML), e.g. configs/data/lichess_2000plus.yaml.",
        ),
    ],
    source: Annotated[
        str,
        typer.Option(help="URL or local path of a Lichess PGN dump (.pgn.zst or .pgn)."),
    ],
    out: Annotated[
        Path,
        typer.Option(help="Output directory for the shards and manifest.json (must be empty)."),
    ],
    max_games: Annotated[
        int | None,
        typer.Option(min=1, help="Stop after this many games are kept (overrides the config)."),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option(min=0, help="Parser processes (default: CPU count; 0: in-process)."),
    ] = None,
) -> None:
    """Stream a PGN dump, filter its games and write shuffled training shards."""
    from chessnet.config import load_data_config
    from chessnet.data.pipeline import preprocess as run_preprocess

    _configure_logging()
    manifest = run_preprocess(
        load_data_config(config), source, out, max_games=max_games, workers=workers
    )
    for split, info in manifest.splits.items():
        shards = len(info.shards)
        typer.echo(f"{split}: {info.games:,} games, {info.positions:,} positions, {shards} shards")


@app.command()
def train(
    config: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Training config (YAML), e.g. configs/train/kaggle_t4.yaml.",
        ),
    ],
    data: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Dataset written by chessnet preprocess."),
    ],
    out: Annotated[
        Path,
        typer.Option(help="Run directory for checkpoints and logs; reuse it to resume."),
    ],
    resume: Annotated[
        str,
        typer.Option(
            help="'auto' (newest checkpoint in --out or --resume-from), 'none', or a path."
        ),
    ] = "auto",
    resume_from: Annotated[
        list[Path] | None,
        typer.Option(help="Extra directories to search for checkpoints (e.g. a previous run)."),
    ] = None,
    max_wall_time: Annotated[
        str | None,
        typer.Option(help="Stop cleanly with a checkpoint after this long, e.g. 11h15m."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option(min=1, help="Step budget for a new run (overrides the config)."),
    ] = None,
    logger: Annotated[
        list[str] | None,
        typer.Option(help="Extra metric logger: 'wandb' (needs WANDB_API_KEY)."),
    ] = None,
    device: Annotated[
        str | None,
        typer.Option(help="'cuda' or 'cpu' (default: cuda if available)."),
    ] = None,
) -> None:
    """Train the network on a preprocessed dataset, resuming from the newest checkpoint."""
    from chessnet.config import load_train_config
    from chessnet.train.loop import parse_duration
    from chessnet.train.loop import train as run_training

    loggers = set(logger or [])
    if loggers - {"wandb"}:
        raise typer.BadParameter(
            f"unknown logger(s): {', '.join(sorted(loggers - {'wandb'}))}; console, CSV and "
            "TensorBoard are always on, and 'wandb' is the only optional one",
            param_hint="--logger",
        )
    train_config = load_train_config(config)
    if max_steps is not None:
        train_config = train_config.model_copy(update={"max_steps": max_steps})
    _configure_logging()
    result = run_training(
        train_config,
        data,
        out,
        resume=resume,
        resume_dirs=resume_from or [],
        max_wall_time=parse_duration(max_wall_time) if max_wall_time else None,
        wandb="wandb" in loggers,
        device=device,
    )
    typer.echo(
        f"stopped at step {result.state.step:,} of {result.state.total_steps:,} "
        f"({result.stopped_because}); last checkpoint: {result.last_checkpoint}"
    )


def _missing_weights(path: Path) -> str:
    return f"no checkpoint at {path} (run `chessnet download-weights` to get the released one)"


WeightsOption = Annotated[
    Path | None,
    typer.Option(
        dir_okay=False,
        help="Network checkpoint (default: CHESSNET_WEIGHTS, else the chosen base network "
        "in checkpoints/session2/).",
    ),
]
DeviceOption = Annotated[str, typer.Option(help="'auto', 'cpu' or 'cuda'.")]


@app.command()
def uci(weights: WeightsOption = None, device: DeviceOption = "auto") -> None:
    """Run the UCI engine on stdin and stdout, for chess GUIs (same as chessnet-uci)."""
    from chessnet.engine.uci import main as serve

    serve(weights=str(weights) if weights else None, device=device)


@app.command()
def play(
    color: Annotated[
        str, typer.Option(help="Your colour: 'white', 'black' or 'random'.")
    ] = "white",
    weights: WeightsOption = None,
    device: DeviceOption = "auto",
    mode: Annotated[
        str, typer.Option(help="'mcts' (search) or 'policy' (instant, with safety rules).")
    ] = "mcts",
    simulations: Annotated[int, typer.Option(min=1, help="Playouts per engine move.")] = 800,
    movetime: Annotated[
        float | None, typer.Option(min=0.01, help="Seconds per engine move, instead of playouts.")
    ] = None,
) -> None:
    """Play a game against the engine in the terminal."""
    import random

    import chess

    from chessnet.engine.play import play_game
    from chessnet.engine.player import MCTSPlayer, Player, PolicySafePlayer
    from chessnet.engine.uci import default_weights, resolve_device, value_to_cp
    from chessnet.search.evaluator import NetworkEvaluator
    from chessnet.search.mcts import SearchConfig

    colours = {"white": chess.WHITE, "black": chess.BLACK}
    if color not in (*colours, "random"):
        raise typer.BadParameter("use 'white', 'black' or 'random'", param_hint="--color")
    if mode not in ("mcts", "policy"):
        raise typer.BadParameter("use 'mcts' or 'policy'", param_hint="--mode")
    path = weights or Path(default_weights())
    if not path.is_file():
        raise typer.BadParameter(_missing_weights(path), param_hint="--weights")
    human = colours[color] if color in colours else random.choice([chess.WHITE, chess.BLACK])
    evaluator = NetworkEvaluator.from_checkpoint(path, device=resolve_device(device))
    player: Player
    describe = None
    if mode == "policy":
        player = PolicySafePlayer(evaluator)
    else:
        search_player = MCTSPlayer(
            evaluator,
            simulations=None if movetime else simulations,
            movetime=movetime,
            config=SearchConfig(batch_size=32),
        )
        player = search_player

        def describe() -> str:
            result = search_player.last_result
            assert result is not None
            # The value is the engine's; show it for White, as GUIs do.
            white = result.move_value if human == chess.BLACK else -result.move_value
            return (
                f"eval {value_to_cp(white) / 100:+.2f} for White, {result.playouts} playouts "
                f"in {result.seconds:.1f} s"
            )

    play_game(player, human, describe=describe)


@app.command("export-onnx")
def export_onnx(
    weights: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Checkpoint to export.")
    ],
    out: Annotated[Path, typer.Option(help="ONNX file to write.")],
    opset: Annotated[int, typer.Option(min=17, help="ONNX opset.")] = 18,
) -> None:
    """Export a checkpoint's network to ONNX, for fast CPU inference (needs the onnx extra)."""
    from chessnet.model.checkpoint import load_network
    from chessnet.model.inference import export_onnx as run_export

    try:
        written = run_export(load_network(weights), out, opset=opset)
    except ModuleNotFoundError as error:
        raise typer.BadParameter(
            f"{error.name} is missing: install the onnx extra (uv sync --extra onnx)"
        ) from error
    typer.echo(f"wrote {written}")


@app.command("export-parquet")
def export_parquet(
    shards: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="Dataset directory (shards and manifest)."),
    ],
    out: Annotated[Path, typer.Option(file_okay=False, help="Directory for the Parquet files.")],
    workers: Annotated[
        int | None, typer.Option(min=1, help="Worker processes (default: one per CPU).")
    ] = None,
    verify: Annotated[
        bool, typer.Option(help="Check the shards' SHA-256 against the manifest first.")
    ] = True,
    max_wall_time: Annotated[
        str | None, typer.Option(help="Stop cleanly after this long, e.g. 5h (resumable).")
    ] = None,
    heartbeat: Annotated[float, typer.Option(min=1, help="Seconds between progress lines.")] = 60.0,
) -> None:
    """Write the dataset's positions as Parquet files (needs the dataset extra)."""
    try:
        from chessnet.data.parquet import export_parquet as run_export
    except ModuleNotFoundError as error:  # pragma: no cover - pyarrow is imported lazily
        raise typer.BadParameter(f"{error.name} is missing: install the dataset extra") from error
    try:
        import pyarrow  # noqa: F401
    except ModuleNotFoundError as error:
        raise typer.BadParameter(
            "pyarrow is missing: install the dataset extra (uv sync --extra dataset)"
        ) from error
    from chessnet.config import parse_duration

    try:
        seconds = parse_duration(max_wall_time) if max_wall_time else None
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--max-wall-time") from error
    try:
        result = run_export(shards, out, workers=workers, verify=verify, max_wall_time=seconds,
                            heartbeat=heartbeat, report=typer.echo)  # fmt: skip
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    rows = sum(result.files.values())
    typer.echo(f"{len(result.files)} of {result.planned} files, {rows:,} positions, "
               f"{result.seconds / 60:.1f} min")  # fmt: skip
    if not result.complete:
        raise typer.Exit(3)


@app.command("export-safetensors")
def export_safetensors(
    weights: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Checkpoint to export.")
    ],
    out: Annotated[Path, typer.Option(file_okay=False, help="Directory to write into.")],
) -> None:
    """Write a checkpoint's network as model.safetensors and config.json (no pickle)."""
    from chessnet.model.safetensors_format import export_safetensors as run_export

    for path in run_export(weights, out):
        typer.echo(f"wrote {path}")


def _hub_model(model: str) -> str:
    from chessnet.weights import HUB_MODELS

    if model not in HUB_MODELS:
        raise typer.BadParameter(f"use {' or '.join(map(repr, HUB_MODELS))}", param_hint="--model")
    return model


def _kind(kind: str) -> str:
    if kind not in ("model", "dataset"):
        raise typer.BadParameter("use 'model' or 'dataset'", param_hint="--kind")
    return kind


HubModelOption = Annotated[
    str, typer.Option(help="The published network: 'base' or 'wide'.", callback=_hub_model)
]
KindOption = Annotated[
    str, typer.Option(help="What to publish: 'model' or 'dataset'.", callback=_kind)
]
CheckpointOption = Annotated[
    Path | None,
    typer.Option(
        exists=True,
        dir_okay=False,
        help="Its training checkpoint (default: checkpoints/session2/<model>-best.pt).",
    ),
]
ManifestOption = Annotated[
    Path | None,
    typer.Option(
        exists=True,
        dir_okay=False,
        help="The dataset's manifest.json (default: the GitHub release's, downloaded).",
    ),
]
WebAppOption = Annotated[
    str | None, typer.Option(help="URL of the web app, to link from the card.")
]


def _staging(name: str, staging: Path | None) -> Path:
    from chessnet.engine.uci import REPOSITORY_ROOT

    return staging or REPOSITORY_ROOT / "runs" / "hf" / name


def _release_manifest(folder: Path) -> Path:
    """The GitHub release's dataset manifest, downloaded into ``folder`` and checked."""
    from chessnet.weights import RELEASE_FILES, fetch

    return fetch("manifest.json", folder / "manifest.json", expected=RELEASE_FILES["manifest.json"],
                 force=True, report=typer.echo)  # fmt: skip


def _checkpoint(model: str, weights: Path | None) -> Path:
    from chessnet.engine.uci import REPOSITORY_ROOT
    from chessnet.weights import HUB_MODELS

    path = weights or REPOSITORY_ROOT / "checkpoints" / "session2" / HUB_MODELS[model].checkpoint
    if not path.is_file():
        raise typer.BadParameter(f"no checkpoint at {path}", param_hint="--weights")
    return path


RepositoryOption = Annotated[
    Path | None,
    typer.Option(
        exists=True,
        file_okay=False,
        help="The chessnet checkout whose docs the card reads (default: this one).",
    ),
]


@app.command("hf-card")
def hf_card(
    kind: KindOption = "model",
    model: HubModelOption = "base",
    weights: CheckpointOption = None,
    manifest: ManifestOption = None,
    parquet: Annotated[
        Path | None,
        typer.Option(exists=True, file_okay=False, help="Dataset: the Parquet files, counted."),
    ] = None,
    built_with: Annotated[
        str | None, typer.Option(help="Dataset: the commit or tag that wrote the Parquet files.")
    ] = None,
    repository: RepositoryOption = None,
    out: Annotated[
        Path | None,
        typer.Option(dir_okay=False, help="Card to write (default: runs/hf/<repo>/README.md)."),
    ] = None,
    web_app: WebAppOption = None,
) -> None:
    """Write a Hugging Face card (a network's or the dataset's), from recorded values only."""
    from chessnet.engine.uci import REPOSITORY_ROOT
    from chessnet.hf.card import CardError, CardSources, model_card

    checkout = repository or REPOSITORY_ROOT
    folder = _staging("chessnet-lichess-2000plus" if kind == "dataset" else f"chessnet-{model}",
                      None)  # fmt: skip
    try:
        source = manifest or _release_manifest(folder)
        if kind == "dataset":
            from chessnet.data.shards import Manifest
            from chessnet.hf.dataset_card import dataset_card

            described = Manifest.model_validate_json(source.read_text(encoding="utf-8"))
            card = dataset_card(described, repository=checkout, parquet=parquet,
                                built_with=built_with)  # fmt: skip
        else:
            sources = CardSources(_checkpoint(model, weights), source, checkout)
            card = model_card(model, sources, web_app=web_app)
    except (CardError, ValueError, OSError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    target = out or folder / "README.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(card.text, encoding="utf-8")
    typer.echo(f"wrote {target}")
    typer.echo("not recorded: " + (", ".join(card.not_recorded) or "nothing"))


@app.command("hf-upload")
def hf_upload(
    kind: KindOption = "model",
    model: HubModelOption = "base",
    weights: CheckpointOption = None,
    manifest: ManifestOption = None,
    onnx: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="The ONNX export to publish (default: export the checkpoint; needs the onnx "
            "extra).",
        ),
    ] = None,
    shards: Annotated[
        Path | None,
        typer.Option(
            exists=True, file_okay=False, help="Dataset: the shards and manifest to publish."
        ),
    ] = None,
    staging: Annotated[
        Path | None,
        typer.Option(
            file_okay=False,
            help="Folder of the other files: staged here for a model; for the dataset it holds "
            "data/ (export-parquet) and README.md (hf-card). Default: runs/hf/<repo>.",
        ),
    ] = None,
    repo: Annotated[
        str | None,
        typer.Option(help="Hub repository (default: <HF_USERNAME>/<name>)."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option(help="Compare with the Hub (after staging), but upload nothing.")
    ] = False,
    repository: RepositoryOption = None,
    web_app: WebAppOption = None,
) -> None:
    """Publish a network or the dataset to its Hugging Face repository and tag it once
    (re-running uploads nothing new). Needs the hf extra, and HF_TOKEN in the environment."""
    import os

    from chessnet.engine.uci import REPOSITORY_ROOT
    from chessnet.hf.card import CardError
    from chessnet.weights import HUB_DATASET, HUB_DATASET_REVISION, HUB_MODELS, HUB_REVISION

    try:
        from chessnet.hf import upload
    except ModuleNotFoundError as error:
        raise typer.BadParameter(
            f"{error.name} is missing: install the hf extra (uv sync --extra hf)"
        ) from error
    name = "chessnet-lichess-2000plus" if kind == "dataset" else f"chessnet-{model}"
    pinned = HUB_DATASET if kind == "dataset" else HUB_MODELS[model].repo
    user = os.environ.get("HF_USERNAME")
    target = repo or (f"{user}/{name}" if user else pinned)
    if target != pinned:
        typer.echo(f"note: chessnet's pinned repository is {pinned}, not {target}")
    token = os.environ.get("HF_TOKEN")
    if not token and not dry_run:
        raise typer.BadParameter(
            "set HF_TOKEN in the environment (e.g. uv run --env-file .env chessnet hf-upload ...)"
        )
    folder = _staging(name, staging)
    try:
        if kind == "dataset":
            if shards is None:
                raise typer.BadParameter("give the dataset's --shards", param_hint="--shards")
            if not (folder / "README.md").is_file() or not any(folder.glob("data/*.parquet")):
                raise upload.UploadError(
                    f"{folder} needs data/*.parquet (chessnet export-parquet) and README.md "
                    "(chessnet hf-card --kind dataset)"
                )
            hub = upload.HfHub(token or None, repo_type="dataset")
            if dry_run:
                sources, known = upload.dataset_sources(shards, folder)
                plan = upload.plan_upload(hub, target, sources, known)
                listed = f": {', '.join(plan.changed[:8])}" if plan.changed else ""
                typer.echo(f"would upload to {target}: {len(plan.changed)} file(s){listed}")
                return
            upload.upload_dataset(hub, target, shards, folder, tag=HUB_DATASET_REVISION,
                                  report=typer.echo)  # fmt: skip
            typer.echo(f"https://huggingface.co/datasets/{target}")
            return
        card = upload.stage_model(
            model, folder, checkpoint=_checkpoint(model, weights),
            repository=repository or REPOSITORY_ROOT, manifest=manifest, onnx=onnx,
            web_app=web_app, report=typer.echo,
        )  # fmt: skip
        typer.echo(f"staged {folder}; not recorded: {', '.join(card.not_recorded) or 'nothing'}")
        hub = upload.HfHub(token or None)
        if dry_run:
            plan = upload.plan_upload(hub, target, folder)
            typer.echo(f"would upload to {target}: {', '.join(plan.changed) or 'nothing'}")
            return
        upload.upload_model(hub, target, folder, tag=HUB_REVISION, immutable=spec_files(model),
                            report=typer.echo)  # fmt: skip
    except (CardError, upload.UploadError, ValueError, OSError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"https://huggingface.co/{target}")


def spec_files(model: str) -> list[str]:
    """The files a model's tag must keep (its weights, config and manifest)."""
    from chessnet.weights import HUB_MODELS

    return list(HUB_MODELS[model].files)


@app.command("eval")
def evaluate(
    suite: Annotated[
        str, typer.Option(help="'quick' (about 10 minutes on a laptop CPU) or 'full'.")
    ] = "quick",
    weights: WeightsOption = None,
    compare: Annotated[
        Path | None,
        typer.Option(dir_okay=False, help="A second network to play against the first (full)."),
    ] = None,
    workers: Annotated[
        int, typer.Option(min=1, help="Games or puzzles in parallel, one process each.")
    ] = 1,
    device: DeviceOption = "auto",
    stockfish: Annotated[
        str | None, typer.Option(help="Stockfish binary (default: stockfish on PATH).")
    ] = None,
    puzzles: Annotated[
        Path | None,
        typer.Option(
            dir_okay=False,
            help="Puzzle CSV, or the Lichess puzzle database (.csv.zst) to sample 2,000 from in "
            "the full suite (default: the 500-puzzle sample in tests/fixtures).",
        ),
    ] = None,
    out: Annotated[Path, typer.Option(help="Directory for results JSON and PGNs.")] = Path(
        "eval/results"
    ),
    model_card: Annotated[Path, typer.Option(help="Model card for the summary table.")] = Path(
        "docs/MODEL_CARD.md"
    ),
    estimate: Annotated[
        bool,
        typer.Option(help="Time a few games and puzzles, estimate the suite's wall time, stop."),
    ] = False,
    from_results: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Only write the model card table from a results JSON."
        ),
    ] = None,
    only: Annotated[
        str | None,
        typer.Option(
            help="Comma-separated parts of the suite (e.g. policy-safe-vs-random,puzzles-policy): "
            "run only these, and merge them into the suite's existing results.",
        ),
    ] = None,
    max_wall_time: Annotated[
        str | None,
        typer.Option(help="Stop the suite cleanly after this long, e.g. 6h; saved as incomplete."),
    ] = None,
    heartbeat: Annotated[
        float, typer.Option(min=1, help="Seconds between heartbeat lines during long matches.")
    ] = 60.0,
    games: Annotated[
        int | None,
        typer.Option(min=1, help="Games per match for the matches chosen with --only."),
    ] = None,
    label: Annotated[
        str | None,
        typer.Option(
            help="Record the matches chosen with --only as labelled variants, e.g. 'laptop CPU' "
            "(kept next to the planned matches)."
        ),
    ] = None,
    merge_results: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Merge a results JSON of this suite from another machine (PGNs next to it) "
            "into ours, then stop.",
        ),
    ] = None,
) -> None:
    """Evaluate a network: matches (Elo with 95% CI, PGNs saved) and Lichess puzzles."""
    import json
    import shutil

    from chessnet.engine.uci import default_weights
    from chessnet.eval.suite import (
        estimate_suite,
        merge_suite_results,
        plan_suite,
        run_suite,
        update_model_card,
    )
    from chessnet.eval.workers import Watchdog
    from chessnet.train.loop import parse_duration

    if from_results is not None:
        update_model_card(model_card, json.loads(from_results.read_text(encoding="utf-8")))
        typer.echo(f"updated {model_card}")
        return
    path = weights or Path(default_weights())
    if not path.is_file():
        raise typer.BadParameter(_missing_weights(path), param_hint="--weights")
    try:
        plan = plan_suite(
            suite,
            str(path),
            compare=str(compare) if compare else None,
            stockfish=stockfish or shutil.which("stockfish"),
            puzzles=puzzles,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--suite") from error
    for note in plan.notes:
        typer.echo(note)
    if estimate:
        estimate_suite(plan, workers=workers, device=device, report=typer.echo)
        return
    if merge_results is not None:
        try:
            merge_suite_results(
                plan, str(path), merge_results, out=out, model_card=model_card, report=typer.echo
            )
        except ValueError as error:
            raise typer.BadParameter(str(error), param_hint="--merge-results") from error
        return
    selected = {name.strip() for name in only.split(",")} if only else None
    if (games is not None or label) and selected is None:
        raise typer.BadParameter(
            "needs --only: it applies to the chosen matches", param_hint="--games/--label"
        )
    try:
        run_suite(
            plan, str(path), workers=workers, device=device, out=out, model_card=model_card,
            report=typer.echo, only=selected, watchdog=Watchdog(heartbeat=heartbeat),
            max_wall_time=parse_duration(max_wall_time) if max_wall_time else None,
            games=games, label=label,
        )  # fmt: skip
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--only") from error


def _numbers(text: str, option: str) -> tuple[int, ...]:
    try:
        values = tuple(int(part) for part in text.split(",") if part.strip())
    except ValueError as error:
        raise typer.BadParameter(f"not a list of numbers: {text!r}", param_hint=option) from error
    if not values:
        raise typer.BadParameter("needs at least one number", param_hint=option)
    return values


@app.command()
def ladder(
    weights: WeightsOption = None,
    stockfish: Annotated[
        str | None, typer.Option(help="Stockfish binary (default: stockfish on PATH).")
    ] = None,
    levels: Annotated[
        str, typer.Option(help="Stockfish UCI_Elo levels to climb, lowest first.")
    ] = "1500,1700,1900,2100,2300",
    games: Annotated[int, typer.Option(min=2, help="Games per ladder level.")] = 40,
    stop_below: Annotated[
        float, typer.Option(min=0, max=1, help="Stop climbing after a level scored below this.")
    ] = 0.25,
    simulations: Annotated[int, typer.Option(min=1, help="Playouts per move on the ladder.")] = 800,
    scaling: Annotated[
        str, typer.Option(help="Playout budgets for the scaling curve ('' for none).")
    ] = "50,100,200,400,800,1600",
    scaling_games: Annotated[int, typer.Option(min=2, help="Games per scaling point.")] = 32,
    workers: Annotated[int, typer.Option(min=1, help="Games in parallel, one process each.")] = 1,
    device: DeviceOption = "auto",
    out: Annotated[Path, typer.Option(help="Directory for results JSON and PGNs.")] = Path(
        "eval/results"
    ),
    model_card: Annotated[Path, typer.Option(help="Model card for the tables.")] = Path(
        "docs/MODEL_CARD.md"
    ),
    max_wall_time: Annotated[
        str | None, typer.Option(help="Stop cleanly after this long, e.g. 3h30m.")
    ] = None,
    heartbeat: Annotated[
        float, typer.Option(min=1, help="Seconds between heartbeat lines during matches.")
    ] = 60.0,
    import_results: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="Bring a ladder results JSON from another machine (PGNs next to it) here, "
            "write the chart and the model card section, then stop.",
        ),
    ] = None,
    merge: Annotated[
        bool,
        typer.Option(
            help="With --import-results: add its levels to our results of the same name "
            "instead of replacing them (a ladder extended in a later run)."
        ),
    ] = False,
    name: Annotated[
        str,
        typer.Option(
            help="The run's name, 'ladder' or 'ladder-...': its results file "
            "<checkpoint>.<name>.json and its model card section."
        ),
    ] = "ladder",
) -> None:
    """Rate MCTS on Stockfish's UCI_Elo scale (a ladder), and its strength against playouts."""
    import shutil

    from chessnet.engine.uci import default_weights
    from chessnet.eval.ladder import LadderPlan, import_ladder_results, run_ladder
    from chessnet.eval.workers import Watchdog
    from chessnet.train.loop import parse_duration

    if import_results is not None:
        try:
            import_ladder_results(
                import_results, out=out, model_card=model_card, report=typer.echo, merge=merge
            )
        except (ValueError, FileNotFoundError) as error:
            raise typer.BadParameter(str(error), param_hint="--import-results") from error
        typer.echo(f"updated {model_card}")
        return
    path = weights or Path(default_weights())
    if not path.is_file():
        raise typer.BadParameter(_missing_weights(path), param_hint="--weights")
    command = stockfish or shutil.which("stockfish")
    if command is None:
        raise typer.BadParameter("Stockfish was not found", param_hint="--stockfish")
    plan = LadderPlan(
        weights=str(path),
        stockfish=(command,),
        name=name,
        levels=tuple(sorted(_numbers(levels, "--levels"))),
        games=games,
        stop_below=stop_below,
        simulations=simulations,
        scaling=_numbers(scaling, "--scaling") if scaling.strip() else (),
        scaling_games=scaling_games,
    )
    try:
        run_ladder(
            plan, workers=workers, device=device, out=out, model_card=model_card,
            report=typer.echo, watchdog=Watchdog(heartbeat=heartbeat),
            max_wall_time=parse_duration(max_wall_time) if max_wall_time else None,
        )  # fmt: skip
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--name") from error
    typer.echo(f"results: {out / f'{path.stem}.{name}.json'}")


@app.command("download-weights")
def download_weights(
    source: Annotated[
        str,
        typer.Option(
            help="'github': the release's training checkpoint (base-best.pt). 'hf': Hugging "
            "Face's model.safetensors and config.json."
        ),
    ] = "github",
    model: Annotated[
        str, typer.Option(help="'base' or 'wide' (wide is only on Hugging Face).")
    ] = "base",
    out: Annotated[
        Path | None,
        typer.Option(
            dir_okay=False,
            help="Where to save the weights (default: where the engine looks in this checkout: "
            "checkpoints/session2/base-best.pt, or for Hugging Face "
            "checkpoints/hf/chessnet-<model>/model.safetensors, with config.json beside it).",
        ),
    ] = None,
    onnx: Annotated[
        bool, typer.Option(help="Also fetch the ONNX export, saved next to the weights.")
    ] = False,
    force: Annotated[
        bool, typer.Option(help="Replace a file that is there with another SHA-256.")
    ] = False,
) -> None:
    """Download a released network and check its SHA-256, so the engine can play."""
    from chessnet.engine.uci import REPOSITORY_WEIGHTS, repository_hub_weights
    from chessnet.weights import HUB_MODELS, HUB_REVISION, RELEASE_TAG, fetch, fetch_from_hub

    if source not in ("github", "hf"):
        raise typer.BadParameter("use 'github' or 'hf'", param_hint="--source")
    if model not in HUB_MODELS:
        raise typer.BadParameter(f"use {' or '.join(map(repr, HUB_MODELS))}", param_hint="--model")
    if source == "github" and model != "base":
        raise typer.BadParameter(
            f"the GitHub release holds only base; {model} is on Hugging Face (--source hf)",
            param_hint="--model",
        )
    try:
        if source == "github":
            target = out or REPOSITORY_WEIGHTS
            typer.echo(f"chessnet {RELEASE_TAG} weights")
            fetch("base-best.pt", target, force=force, report=typer.echo)
            if onnx:
                fetch("base-best.onnx", target.with_suffix(".onnx"), force=force, report=typer.echo)
        else:
            target = out or repository_hub_weights(model)
            typer.echo(f"{HUB_MODELS[model].repo} at {HUB_REVISION} (Hugging Face)")
            fetch_from_hub(model, target, onnx=onnx, force=force, report=typer.echo)
    except (FileExistsError, ValueError, OSError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from error
    if source == "hf" and target != repository_hub_weights():
        typer.echo(f"use it with --weights {target} (or the Weights UCI option)")
