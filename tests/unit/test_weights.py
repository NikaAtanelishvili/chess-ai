"""Downloading the released weights: SHA-256 checked, nothing left behind on failure."""

import hashlib
import io
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chessnet.cli import app
from chessnet.weights import (
    HUB_MODELS,
    HUB_REVISION,
    RELEASE_FILES,
    RELEASE_URL,
    fetch,
    fetch_from_hub,
    hub_url,
    sha256_of,
)

REPO = Path(__file__).parents[2]
PAYLOAD = b"released weights" * 1000
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


class Server:
    """An opener that serves ``payload`` and records the URLs asked for."""

    def __init__(self, payload: bytes = PAYLOAD) -> None:
        self.payload = payload
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        self.urls.append(url)
        return io.BytesIO(self.payload)


def test_a_download_is_checked_and_moved_into_place(tmp_path: Path) -> None:
    server, lines = Server(), []
    target = tmp_path / "checkpoints" / "base-best.pt"
    fetch("base-best.pt", target, expected=DIGEST, opener=server, report=lines.append)
    assert target.read_bytes() == PAYLOAD
    assert server.urls == [RELEASE_URL.format(tag="v1.0.0", name="base-best.pt")]
    assert lines[-1].endswith("MB, SHA-256 verified")
    fetch("base-best.pt", target, expected=DIGEST, opener=server, report=lines.append)
    assert len(server.urls) == 1  # already there and verified: not downloaded again
    assert lines[-1].endswith("already there, SHA-256 verified")


def test_an_altered_download_is_refused_and_leaves_nothing(tmp_path: Path) -> None:
    target = tmp_path / "base-best.pt"
    with pytest.raises(ValueError, match="is not the released"):
        fetch("base-best.pt", target, expected=DIGEST, opener=Server(b"tampered"),
              report=lambda line: None)  # fmt: skip
    assert list(tmp_path.iterdir()) == []  # neither the file nor a .part


def test_a_different_file_is_replaced_only_with_force(tmp_path: Path) -> None:
    target = tmp_path / "base-best.pt"
    target.write_bytes(b"my own network")
    with pytest.raises(FileExistsError, match="--force"):
        fetch("base-best.pt", target, expected=DIGEST, opener=Server(), report=lambda line: None)
    assert target.read_bytes() == b"my own network"
    fetch("base-best.pt", target, expected=DIGEST, opener=Server(), force=True,
          report=lambda line: None)  # fmt: skip
    assert sha256_of(target) == DIGEST


def test_the_pinned_checkpoint_hash_is_the_one_in_the_training_docs() -> None:
    docs = (REPO / "docs" / "TRAINING.md").read_text(encoding="utf-8")
    row = next(line for line in docs.splitlines() if line.startswith("| `base-best.pt`"))
    assert re.search(r"`([0-9a-f]{64})`", row).group(1) == RELEASE_FILES["base-best.pt"]  # type: ignore[union-attr]


def test_cli_download_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, Path, bool]] = []
    monkeypatch.setattr(
        "chessnet.weights.fetch",
        lambda name, destination, *, force, report: calls.append((name, destination, force)),
    )
    target = tmp_path / "w" / "base-best.pt"
    done = CliRunner().invoke(app, ["download-weights", "--out", str(target), "--onnx"])
    assert done.exit_code == 0, done.output
    assert calls == [
        ("base-best.pt", target, False),
        ("base-best.onnx", target.with_suffix(".onnx"), False),
    ]

    def refuse(name, destination, *, force, report):  # type: ignore[no-untyped-def]
        raise ValueError("the download's SHA-256 is wrong")

    monkeypatch.setattr("chessnet.weights.fetch", refuse)
    failed = CliRunner().invoke(app, ["download-weights", "--out", str(target)])
    assert failed.exit_code == 1
    assert "SHA-256 is wrong" in failed.output


def test_the_pinned_wide_checkpoint_hash_is_the_one_in_the_training_docs() -> None:
    docs = (REPO / "docs" / "TRAINING.md").read_text(encoding="utf-8")
    row = next(line for line in docs.splitlines() if line.startswith("| `wide-best.pt`"))
    found = re.search(r"`([0-9a-f]{64})`", row)
    assert found is not None
    assert found.group(1) == HUB_MODELS["wide"].checkpoint_sha256


def test_the_hub_holds_the_released_onnx_and_manifest() -> None:
    base = HUB_MODELS["base"]
    assert base.files["model.onnx"] == RELEASE_FILES["base-best.onnx"]
    assert base.checkpoint_sha256 == RELEASE_FILES["base-best.pt"]
    released = {"model.safetensors", "config.json", "model.onnx", "manifest.json"}
    for spec in HUB_MODELS.values():
        assert spec.files["manifest.json"] == RELEASE_FILES["manifest.json"]
    # base's tag v1.1.0 adds the browser app's fp16 export; wide is as released.
    assert (set(base.files), base.tag) == (released | {"model.fp16.onnx"}, "v1.1.0")
    assert (set(HUB_MODELS["wide"].files), HUB_MODELS["wide"].tag) == (released, HUB_REVISION)


class Hub:
    """An opener that serves each Hub URL its own payload."""

    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        self.urls.append(url)
        return io.BytesIO(self.payloads[url])


def test_hub_downloads_are_pinned_to_the_tag_and_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    names = ("config.json", "model.safetensors", "model.onnx")
    payloads = {name: name.encode() * 100 for name in names}
    spec = replace(HUB_MODELS["wide"], files={n: hashlib.sha256(p).hexdigest()
                                              for n, p in payloads.items()})  # fmt: skip
    monkeypatch.setitem(HUB_MODELS, "wide", spec)
    hub = Hub({hub_url(spec.repo, name): payload for name, payload in payloads.items()})
    weights = tmp_path / "wide" / "model.safetensors"
    paths = fetch_from_hub("wide", weights, onnx=True, opener=hub, report=lambda line: None)
    assert paths == [weights.with_name("config.json"), weights, weights.with_suffix(".onnx")]
    assert hub.urls == [
        f"https://huggingface.co/nikaata007/chessnet-wide/resolve/v1.0.0/{name}" for name in names
    ]
    assert all(path.read_bytes() == payloads[path.name] for path in paths)
    hub.payloads[hub_url(spec.repo, "config.json")] = b"tampered"
    with pytest.raises(ValueError, match="is not the released"):
        fetch_from_hub("wide", tmp_path / "other" / "model.safetensors", opener=hub,
                       report=lambda line: None)  # fmt: skip


def test_cli_download_weights_from_the_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chessnet.engine.uci import repository_hub_weights

    calls: list[tuple[str, Path, bool]] = []
    monkeypatch.setattr(
        "chessnet.weights.fetch_from_hub",
        lambda model, weights, *, onnx, force, report: calls.append((model, weights, onnx)),
    )
    runner = CliRunner()
    done = runner.invoke(app, ["download-weights", "--source", "hf"])
    assert done.exit_code == 0, done.output
    target = tmp_path / "w" / "model.safetensors"
    done = runner.invoke(app, ["download-weights", "--source", "hf", "--model", "wide",
                               "--out", str(target), "--onnx"])  # fmt: skip
    assert done.exit_code == 0, done.output
    assert f"--weights {target}" in done.output  # not where the engine looks by itself
    assert calls == [("base", repository_hub_weights("base"), False), ("wide", target, True)]
    for arguments, problem in (
        (["--model", "wide"], "only base"),
        (["--source", "s3"], "'github' or 'hf'"),
        (["--source", "hf", "--model", "huge"], "'base' or 'wide'"),
    ):
        refused = runner.invoke(app, ["download-weights", *arguments])
        assert refused.exit_code != 0
        assert problem in refused.output
