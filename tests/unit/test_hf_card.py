"""Hugging Face model cards: recorded values only, a hard stop when one is missing."""

import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest
import torch

from chessnet.config import MODEL_PRESETS
from chessnet.hf import card as card_module
from chessnet.hf.card import (
    CAVEAT_START,
    CHART_PATH,
    NOT_RECORDED,
    ONNX_EXAMPLE,
    CardError,
    CardSources,
    model_card,
)
from chessnet.model.resnet import ChessNet
from chessnet.weights import sha256_of

from helpers.hf import FIXTURES, MANIFEST, card_repository, publish_as, release_checkpoint

REPO = Path(__file__).parents[2]
#: Set to rewrite the snapshots after a deliberate change to the cards.
UPDATE = bool(os.environ.get("CHESSNET_UPDATE_SNAPSHOTS"))


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, CardSources]:
    """Card sources for base and wide, with the fixture checkpoints published."""
    base = release_checkpoint(tmp_path / "base-best.pt", "base")
    wide = release_checkpoint(tmp_path / "wide-best.pt", "wide", seed=1)
    publish_as(monkeypatch, "base", base)
    publish_as(monkeypatch, "wide", wide)
    repository = card_repository(tmp_path, sha256_of(base))
    return {
        "base": CardSources(base, MANIFEST, repository),
        "wide": CardSources(wide, MANIFEST, repository),
    }


@pytest.mark.parametrize("model", ["base", "wide"])
def test_the_cards_match_their_snapshots(model: str, sources: dict[str, CardSources]) -> None:
    card = model_card(model, sources[model], web_app="https://example.org/play")
    snapshot = FIXTURES / f"model-card-{model}.md"
    if UPDATE:
        snapshot.write_text(card.text, encoding="utf-8")
    assert card.text == snapshot.read_text(encoding="utf-8")
    assert card.text.startswith("---\nlicense: mit\nlibrary_name: chessnet\n")
    assert "- nikaata007/chessnet-lichess-2000plus\n---\n" in card.text
    assert NOT_RECORDED not in card.text.replace("not recorded separately", "")


def test_the_base_card_holds_every_required_value(sources: dict[str, CardSources]) -> None:
    card = model_card("base", sources["base"])
    assert card.not_recorded == ()
    chart = sources["base"].repository / "eval/results/base-best.ladder.svg"
    assert card.files == {CHART_PATH: chart}
    text, tiny = card.text, ChessNet(MODEL_PRESETS["tiny"])
    for expected in (
        "AdamW, β1 = 0.9, β2 = 0.999, ε = 1e-08",
        "| Learning rate | 0.001 (peak) |",
        "0.0001 on convolution and linear weights; none on biases and batch-norm parameters",
        "linear warmup over 2,000 steps, then cosine decay to 0.01 x the peak at step 187,860",
        "| Batch size | 2,048 positions |",
        "| Epochs | 5, 187,860 steps (completed) |",
        "| Checkpoint | step 182,500 (epoch 5), the lowest validation loss |",
        "| Label smoothing | 0.05 (policy) |",
        "| Value-loss weight | 0.5 |",
        "| Gradient clipping | global norm 5 |",
        "| Precision | fp16 autocast (AMP) with a GradScaler |",
        "| torch.compile | yes |",
        "| Seed | 0 |",
        "| Hardware | one T4 GPU (GPU 0 of Kaggle's T4 x2 machine) |",
        "| Wall time | 10.08 h |",
        "| GPU hours | 10.1 |",
        "of October 2026 (`lichess_db_standard_rated_2026-10.pgn.zst`)",
        "| train | 979,935 | 77,107,653 |",
        f"| Parameters | {sum(p.numel() for p in tiny.parameters()):,} |",
        "| Top-1 / top-3 / top-5 move accuracy | 54.73% / 82.92% / 91.58% |",
        "- MCTS 800: **2557 (95% CI 2493 to 2622)**",
        "- MCTS 1600: **2688 (95% CI 2617 to 2762)**",
        "800 to 1,600 playouts: **+131 Elo** (95% CI +35 to +229)",
        "**+94 Elo per doubling** (95% CI +62 to +129)",
        f"![Rating against playouts on Stockfish's scale]({CHART_PATH})",
        "  author = {Test Author},",
        "Weights `chessnet-base-e1-20261126` (`e1` is input encoding version 1, not an epoch: "
        "the checkpoint is from epoch 5 of 5)",
        "| policy vs random (see the note below) | 100 | 95 / 5 / 0 | 97.5% |",
        "\n**Against a random mover** the policy scores well.\n",
        "| policy-safe vs random | 100 | 100 / 0 / 0 | 100.0% | ≥ +566 (perfect score, upper "
        "bound undefined) |",
        "`download-weights --source hf` needs chessnet ≥ 1.1.\n",
        "(tag `v1.0.0` here and on GitHub). Tag `v1.1.0` holds the same weights and adds the "
        "browser app's fp16 export.",
        "| `model.fp16.onnx` | the same network in half precision (7.3 MB), the browser app's "
        "model, added in tag `v1.1.0`: its best move equals fp32's for 99.94% of the validation "
        "positions tested, and its value differs by 0.0006 on average",
        "| `SHA256SUMS` | the SHA-256 of the five files above |",
        "`model.fp16.onnx` (from tag `v1.1.0`) is used the same way",
    ):
        assert expected in text, expected
    caveat = (sources["base"].repository / "README.md").read_text().split("\n\n")[3]
    assert caveat.startswith(CAVEAT_START)
    assert caveat in text  # verbatim
    assert text.count(f"]({CHART_PATH})") == 1  # the chart once, not again in the full tables


def test_the_wide_card_reads_its_gpu_hours(sources: dict[str, CardSources]) -> None:
    card = model_card("wide", sources["wide"])
    assert card.not_recorded == ()
    assert (
        "| GPU hours | 8.73 on the second T4, in the same Kaggle session as base (quota counted "
        "once: 10.1 h total) |"
    ) in card.text
    assert "the checkpoint is from epoch 2 of 2)" in card.text
    assert "-512 (≤ -353, lower bound undefined)" in card.text
    assert "| Hardware | one T4 GPU (GPU 1 of Kaggle's T4 x2 machine) |" in card.text
    assert "- **Wide vs base at equal time:** on a T4, wide scores 55%" in card.text
    assert card.text.count("| wide-best vs base") == 3  # only wide's matches
    assert card.files == {}
    assert "| `SHA256SUMS` | the SHA-256 of the four files above |" in card.text
    assert "fp16.onnx" not in card.text
    assert "Tag `v1.1.0`" not in card.text
    edit(sources["wide"].repository / "docs/TRAINING.md", "Training `wide` took", "Wide took")
    unrecorded = model_card("wide", sources["wide"])
    assert unrecorded.not_recorded == ("GPU hours",)
    assert (
        "| GPU hours | not recorded separately: this run took 8.73 h on its GPU, next to another "
        "run on the session's other GPU; the session counted 10.10 GPU hours |"
    ) in unrecorded.text


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, old
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_values_that_may_be_missing_are_marked_and_listed(sources: dict[str, CardSources]) -> None:
    docs = sources["base"].repository / "docs"
    edit(docs / "TRAINING.md", "Training the released network took 10.1 GPU hours.", "")
    edit(docs / "TRAINING.md", "| T4 x2 | base (10.08 h)", "| | base (10.08 h)")
    edit(docs / "MODEL_CARD.md", "**800 to 1,600 playouts:", "**From 800 to 1,600 playouts:")
    card = model_card("base", sources["base"])
    assert card.not_recorded == ("800 to 1,600 gap", "hardware", "GPU hours")
    assert "| Hardware | not recorded |" in card.text
    assert "800 to 1,600 playouts: not recorded" in card.text


def drop_learning_rate(sources: CardSources) -> None:
    payload = torch.load(sources.checkpoint, weights_only=True)
    del payload["config"]["train"]["lr"]
    torch.save(payload, sources.checkpoint)
    for path in (sources.repository / "eval/results").glob("*.json"):  # still its results
        results = json.loads(path.read_text())
        results["sha256"] = sha256_of(sources.checkpoint)
        path.write_text(json.dumps(results))


def other_results(sources: CardSources) -> None:
    path = sources.repository / "eval/results/base-best.ladder.json"
    results = json.loads(path.read_text())
    results["sha256"] = "0" * 64
    path.write_text(json.dumps(results))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (drop_learning_rate, "the learning rate is not recorded in the checkpoint"),
        (lambda s: edit(s.repository / "README.md", CAVEAT_START, "**Caveat.**"),
         "the rating caveat is not in README.md"),
        (other_results, "holds the results of another checkpoint"),
        (lambda s: (s.repository / "eval/results/base-best.full.json").unlink(),
         "base-best.full.json are missing"),
        (lambda s: edit(s.repository / "docs/TRAINING.md", "`fd50dcf`", "`1234567`"),
         "no session results for the commit fd50dcf"),
        (lambda s: edit(s.repository / "README.md", "## Limitations", "## Known issues"),
         "README.md has no section '## Limitations'"),
        (lambda s: (s.repository / "LICENSE").write_text("MIT License\n"),
         "LICENSE names no copyright holder"),
        (lambda s: edit(s.repository / "docs/MODEL_CARD.md", "- **Against a random mover**",
                        "- **Random mover**"),
         "no note on the matches against a random mover"),
        (lambda s: edit(s.repository / "docs/WEB_PERF.md", "| fp16 |", "| half |"),
         "the fp16 variant's accuracy is not recorded in docs/WEB_PERF.md"),
        (lambda s: (s.repository / "docs/WEB_PERF.md").unlink(), r"WEB_PERF\.md is missing"),
    ],
)  # fmt: skip
def test_a_missing_required_value_stops_the_card(
    damage: Any, message: str, sources: dict[str, CardSources], monkeypatch: pytest.MonkeyPatch
) -> None:
    damage(sources["base"])
    publish_as(monkeypatch, "base", sources["base"].checkpoint)  # the edited checkpoint
    with pytest.raises(CardError, match=message):
        model_card("base", sources["base"])


def test_the_sources_must_belong_together(
    sources: dict[str, CardSources], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(MANIFEST.read_text().replace("15800813", "15800814"))
    with pytest.raises(CardError, match="not the manifest of the data"):
        model_card("base", CardSources(sources["base"].checkpoint, manifest,
                                       sources["base"].repository))  # fmt: skip
    publish_as(monkeypatch, "base", MANIFEST)  # another file's SHA-256 is published
    with pytest.raises(CardError, match=r"is not base-best\.pt"):
        model_card("base", sources["base"])
    with pytest.raises(CardError, match="no published model"):
        model_card("huge", sources["base"])


def test_the_card_reads_the_repository_docs() -> None:
    """The parsers find their values in this repository's real docs."""
    commit = "fd50dcfaa92f4af7c8135ba0b501d04069478643"
    base = card_module._training_run(REPO, "base", commit, released=True)
    assert (base.gpu, base.machine, base.wall_time) == ("GPU 0", "T4 x2", "10.08 h")
    assert (base.epochs_steps, base.gpu_hours) == ("5, 187,860 (completed)", "10.1")
    wide = card_module._training_run(REPO, "wide", commit, released=False)
    assert (wide.gpu, wide.wall_time, wide.gpu_hours) == ("GPU 1", "8.73 h", "8.73")
    assert wide.gpu_hours_note == (
        "on the second T4, in the same Kaggle session as base (quota counted once: 10.1 h total)"
    )
    assert wide.session_gpu_hours == "10.10"
    readme = (REPO / "README.md").read_text()
    caveat = card_module._paragraph(readme, CAVEAT_START, "the caveat", "README.md")
    assert "Lichess bot account" in caveat
    assert card_module._author(REPO) == "Nikoloz Atanelishvili"
    assert len(card_module._wide_bullets(REPO)) == 2
    full = json.loads((REPO / "eval/results/base-best.full.json").read_text())
    noted = card_module._with_random_note(full, REPO)
    assert "the 1.0.0 release counts policy-safe" in noted["notes"][-1]
    ladders = card_module._ladders(REPO / "eval/results", "base-best",
                                   card_module.HUB_MODELS["base"].checkpoint_sha256)  # fmt: skip
    gap = card_module._gap(REPO, ladders, card_module._Unrecorded())
    assert gap is not None
    assert "**+131 Elo** (95% CI +35 to +229)" in gap
    fp16 = card_module._fp16_row(REPO, "v1.1.0")
    assert "(7.3 MB)" in fp16
    assert "for 99.94% of" in fp16
    assert "by 0.0006 on" in fp16


class FakeSession:
    """onnxruntime.InferenceSession, running the tiny network in PyTorch instead."""

    def __init__(self, path: str, **options: Any) -> None:
        torch.manual_seed(0)
        self.network = ChessNet(MODEL_PRESETS["tiny"]).eval()

    def run(self, names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert names == ["policy", "value"]
        (planes,) = feeds.values()
        assert planes.shape == (1, 19, 8, 8)
        assert planes.dtype == np.float32
        with torch.no_grad():
            output = self.network(torch.from_numpy(planes))
        return [output.policy.numpy(), output.value.numpy()]


def test_the_onnx_example_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    exec(compile(ONNX_EXAMPLE, "example", "exec"), {"__name__": "example"})
    move, *_, value = capsys.readouterr().out.split()  # "e4 v = +0.012"
    assert chess.Board().parse_san(move) in chess.Board().legal_moves
    assert -1 <= float(value) <= 1


@pytest.mark.slow
def test_the_onnx_example_runs_with_onnx_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("onnxruntime")
    from chessnet.model.inference import export_onnx

    export_onnx(ChessNet(MODEL_PRESETS["tiny"]), tmp_path / "model.onnx")
    monkeypatch.chdir(tmp_path)
    exec(compile(ONNX_EXAMPLE, "example", "exec"), {"__name__": "example"})
    assert "v = " in capsys.readouterr().out


@pytest.mark.parametrize(
    ("version", "until_released"), [("1.0.0", True), ("1.1.0", False), ("1.2.0.dev1", False)]
)
def test_the_hub_note_points_to_main_until_1_1_is_released(
    monkeypatch: pytest.MonkeyPatch, version: str, until_released: bool
) -> None:
    monkeypatch.setattr(card_module, "__version__", version)
    note = card_module._hub_source_note()
    assert note.startswith("`download-weights --source hf` needs chessnet ≥ 1.1.")
    assert ("install chessnet from `main`" in note) is until_released
