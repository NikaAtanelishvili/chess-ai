"""Fixtures for the Hugging Face tests: a tiny "released" checkpoint and a repository checkout
with the docs and results its card reads (``tests/fixtures/hf/``)."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parents[1] / "fixtures" / "hf"
MANIFEST = FIXTURES / "manifest.json"
COMMIT = "fd50dcf" + "0" * 33

#: What the real runs recorded, per preset: (epochs, step, epoch index, total steps, top-1).
RUNS = {
    "base": (5.0, 182_500, 4, 187_860, 0.54732421875),
    "wide": (2.0, 75_000, 1, 75_144, 0.54939453125),
}


def release_checkpoint(path: Path, preset: str = "base", seed: int = 0) -> Path:
    """A tiny network saved like a real training run's best checkpoint for ``preset``."""
    import torch

    from chessnet.config import MODEL_PRESETS
    from chessnet.model.checkpoint import save_checkpoint
    from chessnet.model.resnet import ChessNet
    from chessnet.weights import sha256_of

    epochs, step, epoch, total, top1 = RUNS[preset]
    torch.manual_seed(seed)
    network = ChessNet(MODEL_PRESETS["tiny"])
    groups = [
        {"params": [p for p in network.parameters() if p.ndim > 1], "weight_decay": 1e-4},
        {"params": [p for p in network.parameters() if p.ndim <= 1], "weight_decay": 0.0},
    ]
    train = {
        "model": preset, "batch_size": 2048, "epochs": epochs, "optimizer": "adamw",
        "lr": 0.001, "weight_decay": 0.0001, "warmup_steps": 2000, "min_lr_ratio": 0.01,
        "value_loss_weight": 0.5, "label_smoothing": 0.05, "grad_clip": 5.0, "amp": True,
        "compile": True, "val_batches": 25, "seed": 0,
    }  # fmt: skip
    metrics = {
        "policy_loss": 1.91, "value_loss": 0.848, "loss": 2.334, "top1": top1,
        "top3": 0.82921875, "top5": 0.91578125, "wdl_accuracy": 0.57685546875,
        "top1_white": 0.5428, "top1_black": 0.5518, "top1_opening": 0.5476,
        "top1_middlegame": 0.5344, "top1_endgame": 0.5673, "top1_colour_gap": 0.009,
    }  # fmt: skip
    state = {"step": step, "total_steps": total, "epoch": epoch, "best_val_loss": 2.334}
    save_checkpoint(
        path, network, optimizer=torch.optim.AdamW(groups, lr=1e-3),
        scaler=torch.amp.GradScaler("cpu"), step=step, epoch=epoch,
        config={"train": train, "data": "/data/shards"}, metrics=metrics,
        dataset_manifest_hash=sha256_of(MANIFEST), extra={"train_state": state},
    )  # fmt: skip
    payload = torch.load(path, weights_only=True)  # a real run's provenance, fixed
    payload.update(git_sha=COMMIT, created_at="2026-11-26T02:24:33+00:00",
                   chessnet_version="0.2.0.dev0")  # fmt: skip
    torch.save(payload, path)
    return path


def card_repository(directory: Path, base_sha256: str) -> Path:
    """A copy of the fixture checkout whose results belong to the checkpoint ``base_sha256``."""
    repository = directory / "repository"
    shutil.copytree(FIXTURES / "repository", repository)
    for path in (repository / "eval" / "results").glob("*.json"):
        results = json.loads(path.read_text(encoding="utf-8"))
        results["sha256"] = base_sha256
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return repository


def publish_as(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    checkpoint: Path,
    files: dict[str, str] | None = None,
) -> None:
    """Make ``checkpoint`` the one ``model`` is published from (and ``files`` its files)."""
    from chessnet.weights import HUB_MODELS, sha256_of

    spec = HUB_MODELS[model]
    monkeypatch.setitem(
        HUB_MODELS,
        model,
        replace(spec, checkpoint_sha256=sha256_of(checkpoint), files=files or spec.files),
    )
