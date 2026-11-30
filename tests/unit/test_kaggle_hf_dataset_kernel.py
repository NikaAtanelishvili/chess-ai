"""The Kaggle dataset kernel: it needs its secret, finds the shards, and runs the three steps."""

import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).parents[2]
FOLDER = REPO / "kaggle" / "hf-dataset"


@pytest.fixture
def kernel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "kaggle_hf_dataset_kernel", FOLDER / "hf_dataset.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # defines functions only; main() is guarded
    monkeypatch.setattr(module, "INPUT", tmp_path / "input")
    monkeypatch.setattr(module, "STAGING", tmp_path / "working" / "hf")
    monkeypatch.delitem(sys.modules, "kaggle_secrets", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    return module


def secrets(get_secret: object) -> ModuleType:
    """A stand-in for Kaggle's kaggle_secrets module."""
    module = types.ModuleType("kaggle_secrets")

    class UserSecretsClient:
        def get_secret(self, name: str) -> object:
            return get_secret(name) if callable(get_secret) else get_secret

    module.UserSecretsClient = UserSecretsClient  # type: ignore[attr-defined]
    return module


def test_the_token_comes_from_the_kaggle_secret(
    kernel: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert kernel.hf_token() is None  # outside Kaggle, without HF_TOKEN
    monkeypatch.setenv("HF_TOKEN", "from-env")
    assert kernel.hf_token() == "from-env"
    monkeypatch.setitem(sys.modules, "kaggle_secrets", secrets("from-secret"))
    assert kernel.hf_token() == "from-secret"

    def not_attached(name: str) -> str:
        raise RuntimeError("secret not attached")

    monkeypatch.setitem(sys.modules, "kaggle_secrets", secrets(not_attached))
    assert kernel.hf_token() is None


def test_nothing_runs_without_a_pinned_commit_or_the_secret(
    kernel: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(kernel, "run", lambda *command, **options: calls.append(command))
    monkeypatch.setattr(kernel, "CHESSNET_REF", "<commit to pin>")
    with pytest.raises(SystemExit, match="Set CHESSNET_REF"):
        kernel.main()
    monkeypatch.setattr(kernel, "CHESSNET_REF", "0" * 40)
    with pytest.raises(SystemExit, match="Add-ons > Secrets, attach HF_TOKEN"):
        kernel.main()
    assert calls == []


def test_the_shards_are_the_one_attached_dataset(kernel: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="found 0"):
        kernel.find_shards()
    manifest = tmp_path / "input" / "datasets" / "someone" / "chessnet" / "shards" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    assert kernel.find_shards() == manifest.parent
    (tmp_path / "input" / "other").mkdir()
    (tmp_path / "input" / "other" / "manifest.json").write_text("{}")
    with pytest.raises(SystemExit, match="found 2"):
        kernel.find_shards()


def test_the_steps_and_where_the_token_goes(
    kernel: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    shards = tmp_path / "input" / "chessnet" / "shards"
    shards.mkdir(parents=True)
    (shards / "manifest.json").write_text("{}")
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    def record(*command: object, **options: object) -> None:
        calls.append((tuple(map(str, command)), options))

    monkeypatch.setattr(kernel, "run", record)
    monkeypatch.setattr(kernel, "CHESSNET_REF", "a" * 40)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", secrets("hf_secret_value"))
    kernel.main()
    steps = [
        command[3] if command[1:3] == ("-m", "chessnet") else command[0] for command, _ in calls
    ]
    assert steps == ["git", "git", sys.executable, "export-parquet", "hf-card", "hf-upload"]
    export, card, upload = (command for command, _ in calls[3:])
    assert export[export.index("--max-wall-time") :][:2] == (
        "--max-wall-time",
        kernel.EXPORT_WALL_TIME,
    )
    assert export[export.index("--shards") + 1] == str(shards)
    assert card[card.index("--built-with") + 1] == "a" * 40
    assert card[card.index("--repository") + 1] == str(kernel.CHECKOUT)
    assert upload[upload.index("--staging") + 1] == str(kernel.STAGING)
    options = calls[-1][1]
    assert options["timeout"] == kernel.UPLOAD_TIMEOUT
    assert options["env"]["HF_TOKEN"] == "hf_secret_value"  # type: ignore[index]
    assert all("env" not in options for _, options in calls[:-1])  # only the upload sees it
    assert all("hf_secret_value" not in " ".join(command) for command, _ in calls)
    assert "hf_secret_value" not in capsys.readouterr().out


def test_the_kernel_runs_on_a_cpu_with_the_dataset_attached() -> None:
    metadata = json.loads((FOLDER / "kernel-metadata.json").read_text())
    assert metadata["id"] == "nikaatanelishvili/chessnet-hf-dataset"
    assert metadata["code_file"] == "hf_dataset.py"
    assert (metadata["enable_gpu"], metadata["enable_internet"]) == (False, True)
    assert metadata["dataset_sources"] == ["nikaatanelishvili/chessnet-lichess-2000plus-v1"]
    assert metadata["is_private"] is True


def test_the_pinned_ref_is_a_commit_or_a_tag(kernel: ModuleType) -> None:
    ref = kernel.CHESSNET_REF
    assert ref.startswith("<") or re.fullmatch(r"[0-9a-f]{40}|v\d+\.\d+\.\d+", ref)
