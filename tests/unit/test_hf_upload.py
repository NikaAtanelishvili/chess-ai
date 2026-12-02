"""Publishing on the Hub: staged files, idempotent uploads, tags that never move (no network)."""

import hashlib
import subprocess
from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner

from chessnet.cli import app
from chessnet.hf.card import Card
from chessnet.hf.upload import (
    HfHub,
    RemoteFile,
    UploadError,
    git_blob_id,
    plan_upload,
    stage_model,
    upload_model,
)
from chessnet.model.safetensors_format import export_safetensors
from chessnet.weights import HUB_MODELS, sha256_of

from helpers.hf import MANIFEST, card_repository, publish_as, release_checkpoint

REPO = "someone/chessnet-base"
LFS = (".safetensors", ".onnx")


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


class FakeHub:
    """An in-memory Hub: commits of {path: bytes}, a ``main`` branch per repository, tags."""

    def __init__(self, *repos: str) -> None:
        self.commits: dict[str, dict[str, bytes]] = {}
        self.main: dict[str, str] = {}
        self.refs: dict[str, dict[str, str]] = {}
        self.uploads: list[list[str]] = []
        self.messages: list[str] = []
        for repo in repos:
            self._commit(repo, {".gitattributes": b"*.onnx filter=lfs\n"})
            self.refs[repo] = {}

    def _commit(self, repo: str, files: dict[str, bytes]) -> str:
        commit = hashlib.sha1(f"{repo} {len(self.commits)}".encode()).hexdigest()
        self.commits[commit], self.main[repo] = files, commit
        return commit

    def exists(self, repo: str) -> bool:
        return repo in self.main

    def files(self, repo: str, revision: str) -> dict[str, RemoteFile]:
        commit = self.main[repo] if revision == "main" else self.refs[repo].get(revision, revision)
        listing = {}
        for path, data in self.commits[commit].items():
            sha256 = hashlib.sha256(data).hexdigest() if path.endswith(LFS) else None
            listing[path] = RemoteFile(len(data), sha256, blob(data))
        return listing

    def upload(
        self, repo: str, folder: Path, paths: list[str], message: str, path_in_repo: str = ""
    ) -> str:
        placed = [f"{path_in_repo}/{path}" if path_in_repo else path for path in paths]
        self.uploads.append(placed)
        self.messages.append(message)
        files = dict(self.commits[self.main[repo]])
        for name, path in zip(placed, paths, strict=True):
            files[name] = (folder / path).read_bytes()
        return self._commit(repo, files)

    def head(self, repo: str) -> str:
        return self.main[repo]

    def tags(self, repo: str) -> dict[str, str]:
        return dict(self.refs[repo])

    def tag(self, repo: str, tag: str, revision: str, message: str) -> None:
        assert tag not in self.refs[repo], "a tag was moved"
        self.refs[repo][tag] = revision


def folder_with(directory: Path, **files: bytes) -> Path:
    for name, data in files.items():
        path = directory / name.replace("__", "/").replace("_", ".")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return directory


@pytest.fixture
def staged(tmp_path: Path) -> Path:
    return folder_with(
        tmp_path / "staged",
        model_safetensors=b"weights",
        model_onnx=b"onnx",
        config_json=b"{}",
        README_md=b"# card",
        images__chart_svg=b"<svg/>",
    )


IMMUTABLE = ("model.safetensors", "model.onnx", "config.json")


def test_a_second_upload_sends_nothing_and_keeps_the_tag(staged: Path) -> None:
    hub, lines = FakeHub(REPO), []
    first = upload_model(hub, REPO, staged, tag="v1.0.0", immutable=IMMUTABLE,
                         report=lines.append)  # fmt: skip
    assert first.tag_created
    assert sorted(first.plan.changed) == ["README.md", "config.json", "images/chart.svg",
                                          "model.onnx", "model.safetensors"]  # fmt: skip
    assert hub.refs[REPO] == {"v1.0.0": first.commit}
    again = upload_model(hub, REPO, staged, tag="v1.0.0", immutable=IMMUTABLE,
                         report=lines.append)  # fmt: skip
    assert (again.commit, again.tag_created, again.plan.changed) == (None, False, ())
    assert len(hub.uploads) == 1
    assert any("nothing to upload" in line for line in lines)


def test_only_what_changed_is_uploaded_and_the_tag_stays(staged: Path) -> None:
    hub = FakeHub(REPO)
    first = upload_model(hub, REPO, staged, tag="v1.0.0", immutable=IMMUTABLE,
                         report=lambda line: None)  # fmt: skip
    (staged / "README.md").write_bytes(b"# a better card")
    second = upload_model(hub, REPO, staged, tag="v1.0.0", immutable=IMMUTABLE,
                          report=lambda line: None)  # fmt: skip
    assert hub.uploads[-1] == ["README.md"]
    assert hub.refs[REPO] == {"v1.0.0": first.commit}  # main moved on, the tag did not
    assert second.commit == hub.main[REPO]


def test_a_tag_is_never_moved(staged: Path) -> None:
    hub = FakeHub(REPO)
    upload_model(hub, REPO, staged, tag="v1.0.0", immutable=IMMUTABLE, report=lambda line: None)
    (staged / "model.safetensors").write_bytes(b"retrained")
    with pytest.raises(UploadError, match="never moved"):
        upload_model(hub, REPO, staged, tag="v1.0.0", immutable=IMMUTABLE,
                     report=lambda line: None)  # fmt: skip
    assert len(hub.uploads) == 1  # nothing was uploaded
    result = upload_model(hub, REPO, staged, tag="v1.1.0", immutable=IMMUTABLE,
                          report=lambda line: None)  # fmt: skip
    assert result.plan.changed == ("model.safetensors",)
    assert set(hub.refs[REPO]) == {"v1.0.0", "v1.1.0"}


def test_the_repository_must_exist_and_extra_files_are_kept(staged: Path) -> None:
    with pytest.raises(UploadError, match="does not exist"):
        upload_model(FakeHub(), REPO, staged, tag="v1", immutable=(), report=lambda line: None)
    hub = FakeHub(REPO)
    hub._commit(REPO, {**hub.commits[hub.main[REPO]], "notes.txt": b"by hand"})
    lines: list[str] = []
    upload_model(hub, REPO, staged, tag="v1", immutable=(), report=lines.append)
    assert "notes.txt" in hub.files(REPO, "main")
    assert any("notes.txt is on the Hub" in line for line in lines)
    assert plan_upload(hub, REPO, staged).extra == ("notes.txt",)


def test_git_blob_ids_are_gits(tmp_path: Path) -> None:
    path = tmp_path / "file.json"
    path.write_bytes(b'{"a": 1}\n')
    expected = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
    assert git_blob_id(path) == expected


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A tiny checkpoint published as base, with a fake ONNX file and the fixture checkout."""
    checkpoint = release_checkpoint(tmp_path / "base-best.pt")
    weights, config = export_safetensors(checkpoint, tmp_path / "export")
    onnx = tmp_path / "base.onnx"
    onnx.write_bytes(b"an onnx file")
    files = {
        "model.safetensors": sha256_of(weights),
        "config.json": sha256_of(config),
        "model.onnx": sha256_of(onnx),
        "manifest.json": sha256_of(MANIFEST),
    }
    publish_as(monkeypatch, "base", checkpoint, files)
    checked: list[Path] = []
    monkeypatch.setattr("chessnet.hf.upload._check_onnx", lambda onnx, *_: checked.append(onnx))
    repository = card_repository(tmp_path, sha256_of(checkpoint))
    return {"checkpoint": checkpoint, "onnx": onnx, "repository": repository, "checked": checked}


def test_staging_writes_every_file_of_the_repository(
    release: dict[str, Any], tmp_path: Path
) -> None:
    folder = tmp_path / "staged"
    card = stage_model("base", folder, checkpoint=release["checkpoint"], manifest=MANIFEST,
                       onnx=release["onnx"], repository=release["repository"],
                       report=lambda line: None)  # fmt: skip
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    assert names == ["README.md", "SHA256SUMS", "config.json", "images/scaling.svg",
                     "manifest.json", "model.onnx", "model.safetensors"]  # fmt: skip
    assert (folder / "README.md").read_text() == card.text
    sums = (folder / "SHA256SUMS").read_text().splitlines()
    order = ("config.json", "manifest.json", "model.onnx", "model.safetensors")
    assert sums == [f"{HUB_MODELS['base'].files[name]}  {name}" for name in order]
    assert release["checked"] == [folder / "model.onnx"]
    (folder / "notes.txt").write_text("left over")
    with pytest.raises(UploadError, match=r"other files \(notes\.txt\)"):
        stage_model("base", folder, checkpoint=release["checkpoint"], manifest=MANIFEST,
                    onnx=release["onnx"], repository=release["repository"],
                    report=lambda line: None)  # fmt: skip


def test_staging_refuses_files_other_than_the_pinned_ones(
    release: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other.onnx"
    other.write_bytes(b"another onnx file")
    with pytest.raises(UploadError, match=r"model\.onnx in .* differ from the SHA-256 fixed"):
        stage_model("base", tmp_path / "staged", checkpoint=release["checkpoint"],
                    manifest=MANIFEST, onnx=other, repository=release["repository"],
                    report=lambda line: None)  # fmt: skip
    with pytest.raises(UploadError, match="its SHA-256 differs"):
        stage_model("base", tmp_path / "staged", checkpoint=MANIFEST, manifest=MANIFEST,
                    onnx=release["onnx"], repository=release["repository"])  # fmt: skip


def test_staging_converts_and_checks_the_fp16_model(
    release: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def convert(source: Path, target: Path) -> Path:
        target.write_bytes(b"half of " + source.read_bytes())
        return target

    monkeypatch.setattr("chessnet.model.inference.convert_fp16", convert)
    checked: list[Path] = []
    monkeypatch.setattr("chessnet.hf.upload._check_fp16", lambda onnx, *_: checked.append(onnx))
    half = hashlib.sha256(b"half of " + release["onnx"].read_bytes()).hexdigest()
    files = {**HUB_MODELS["base"].files, "model.fp16.onnx": half}
    publish_as(monkeypatch, "base", release["checkpoint"], files)
    folder = tmp_path / "staged"
    card = stage_model("base", folder, checkpoint=release["checkpoint"], manifest=MANIFEST,
                       onnx=release["onnx"], repository=release["repository"],
                       report=lambda line: None)  # fmt: skip
    assert checked == [folder / "model.fp16.onnx"]
    sums = (folder / "SHA256SUMS").read_text().splitlines()
    assert f"{half}  model.fp16.onnx" in sums
    assert len(sums) == 5
    assert "| `model.fp16.onnx` |" in card.text
    assert "the five files above" in card.text

    def missing(source: Path, target: Path) -> Path:
        raise ModuleNotFoundError("No module named 'onnx'", name="onnx")

    monkeypatch.setattr("chessnet.model.inference.convert_fp16", missing)
    with pytest.raises(UploadError, match="onnx is missing: install the onnx extra"):
        stage_model("base", tmp_path / "again", checkpoint=release["checkpoint"],
                    manifest=MANIFEST, onnx=release["onnx"], repository=release["repository"],
                    report=lambda line: None)  # fmt: skip


def test_the_fp16_check_holds_the_browser_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    """At least 99% the same best (legal) move and mean |dv| at most 0.01, else refused."""
    import numpy as np

    from chessnet.encoding.moves import legal_mask
    from chessnet.hf.upload import _check_fp16

    rng = np.random.default_rng(0)
    expected = rng.normal(size=(256, 4672)).astype(np.float32)
    wdl = rng.normal(size=(256, 3)).astype(np.float32)
    damage: dict[str, Any] = {"flips": 0, "value": 0.0}

    def outputs(onnx: Path, weights: Path, boards: list[Any]) -> tuple[Any, Any, Any, Any]:
        policy = expected.copy()
        for row in range(damage["flips"]):  # another legal move becomes the best
            legal = np.flatnonzero(legal_mask(boards[row]))
            best = legal[np.argmax(expected[row, legal])]
            policy[row, legal[legal != best][0]] = expected[row, best] + 1
        return policy, wdl + np.array([damage["value"], 0, 0], np.float32), expected, wdl

    monkeypatch.setattr("chessnet.hf.upload._outputs", outputs)
    lines: list[str] = []
    damage["flips"] = 2  # 99.2%
    _check_fp16(Path("model.fp16.onnx"), Path("w"), lines.append)
    assert lines == ["model.fp16.onnx agrees with PyTorch on 99.2% of 256 positions "
                     "(mean |dv| 0.0000)"]  # fmt: skip
    damage["flips"] = 3  # 98.8%
    with pytest.raises(UploadError, match=r"top-1 agreement 98\.83%"):
        _check_fp16(Path("model.fp16.onnx"), Path("w"), lines.append)
    damage.update(flips=0, value=0.1)
    with pytest.raises(UploadError, match=r"mean \|dv\| 0\.0\d+"):
        _check_fp16(Path("model.fp16.onnx"), Path("w"), lines.append)


@pytest.mark.slow
def test_fp16_conversion_is_reproducible_and_keeps_float32_io(tmp_path: Path) -> None:
    """The fp16 file's SHA-256 is pinned, so converting again must give the same bytes."""
    pytest.importorskip("onnxruntime")
    import numpy as np
    import onnx
    import onnxruntime

    from chessnet.model.checkpoint import load_network
    from chessnet.model.inference import convert_fp16, export_onnx

    from helpers.search import tiny_checkpoint

    weights, _ = export_safetensors(tiny_checkpoint(tmp_path / "a.pt"), tmp_path / "a")
    source = export_onnx(load_network(weights), tmp_path / "a.onnx")
    first = convert_fp16(source, tmp_path / "first.onnx")
    second = convert_fp16(source, tmp_path / "second.onnx")
    assert first.read_bytes() == second.read_bytes()
    graph = onnx.load(str(first)).graph
    float32, float16 = onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16
    assert [i.type.tensor_type.elem_type for i in graph.input] == [float32]
    assert [o.type.tensor_type.elem_type for o in graph.output] == [float32, float32]
    assert any(tensor.data_type == float16 for tensor in graph.initializer)
    planes = np.random.default_rng(0).integers(0, 2, (8, 19, 8, 8)).astype(np.float32)
    run = lambda path: onnxruntime.InferenceSession(  # noqa: E731
        str(path), providers=["CPUExecutionProvider"]).run(None, {"planes": planes})  # fmt: skip
    for full, half in zip(run(source), run(first), strict=True):
        assert half.dtype == np.float32
        assert np.abs(full - half).max() < 0.05


@pytest.mark.slow
def test_the_onnx_check_compares_with_pytorch(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from chessnet.hf.upload import _check_onnx
    from chessnet.model.checkpoint import load_network
    from chessnet.model.inference import export_onnx

    from helpers.search import tiny_checkpoint

    weights, _ = export_safetensors(tiny_checkpoint(tmp_path / "a.pt"), tmp_path / "a")
    export_onnx(load_network(weights), tmp_path / "a.onnx")
    lines: list[str] = []
    _check_onnx(tmp_path / "a.onnx", weights, lines.append)
    assert "matches PyTorch" in lines[0]
    other, _ = export_safetensors(tiny_checkpoint(tmp_path / "b.pt", seed=1), tmp_path / "b")
    with pytest.raises(UploadError, match="differs from the PyTorch network"):
        _check_onnx(tmp_path / "a.onnx", other, lines.append)


class FakeApi:
    """huggingface_hub.HfApi, recording calls and answering like the Hub."""

    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, {"args": args, **kwargs}))
            return self.answers[name]

        return call

    answers: ClassVar[dict[str, Any]] = {}


def test_hf_hub_speaks_to_huggingface_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from huggingface_hub.hf_api import RepoFile, RepoFolder

    tree = [
        RepoFile(
            path="model.onnx",
            size=4,
            oid="b1",
            lfs={"size": 4, "oid": "c" * 64, "pointerSize": 130},
        ),
        RepoFile(path="README.md", size=6, oid="b2"),
        RepoFolder(path="images", oid="t1"),
    ]
    FakeApi.answers = {
        "repo_exists": True,
        "list_repo_tree": iter(tree),
        "upload_folder": SimpleNamespace(oid="c0ffee"),
        "repo_info": SimpleNamespace(sha="head"),
        "list_repo_refs": SimpleNamespace(tags=[SimpleNamespace(name="v1", target_commit="t")]),
        "create_tag": None,
    }
    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    hub = HfHub("a-token", repo_type="dataset")
    assert hub.api.token == "a-token"
    assert hub.exists(REPO)
    assert hub.files(REPO, "v1") == {
        "model.onnx": RemoteFile(4, "c" * 64, "b1"),
        "README.md": RemoteFile(6, None, "b2"),
    }
    assert hub.upload(REPO, tmp_path, ["README.md"], "v1: README.md") == "c0ffee"
    assert hub.head(REPO) == "head"
    assert hub.tags(REPO) == {"v1": "t"}
    hub.tag(REPO, "v2", "c0ffee", "weights v2")
    calls = dict(hub.api.calls)
    assert calls["upload_folder"] == {
        "args": (),
        "repo_id": REPO,
        "folder_path": tmp_path,
        "path_in_repo": None,
        "allow_patterns": ["README.md"],
        "commit_message": "v1: README.md",
        "repo_type": "dataset",
    }
    hub.upload(REPO, tmp_path, ["a.npy"], "shards", "shards")
    assert hub.api.calls[-1][1]["path_in_repo"] == "shards"
    assert calls["create_tag"] == {
        "args": (REPO,),
        "tag": "v2",
        "revision": "c0ffee",
        "tag_message": "weights v2",
        "repo_type": "dataset",
    }
    assert all(call["repo_type"] == "dataset" for _, call in hub.api.calls)


def test_cli_hf_upload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hub = FakeHub("someone/chessnet-base")
    staged = folder_with(tmp_path / "staged", model_safetensors=b"w", README_md=b"# card")
    monkeypatch.setattr("chessnet.hf.upload.HfHub", lambda token, **kw: hub)
    monkeypatch.setattr("chessnet.hf.upload.stage_model",
                        lambda model, folder, **kw: Card("# card", ("GPU hours",), {}))  # fmt: skip
    monkeypatch.setenv("HF_USERNAME", "someone")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    runner = CliRunner()
    arguments = ["hf-upload", "--weights", str(MANIFEST), "--staging", str(staged)]
    refused = runner.invoke(app, arguments)
    assert refused.exit_code != 0
    assert "HF_TOKEN" in refused.output
    dry = runner.invoke(app, [*arguments, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "not recorded: GPU hours" in dry.output
    assert "would upload to someone/chessnet-base: README.md, model.safetensors" in dry.output
    assert "pinned repository is nikaata007/chessnet-base, not someone/chessnet-base" in dry.output
    assert hub.uploads == []
    monkeypatch.setenv("HF_TOKEN", "a-token")
    done = runner.invoke(app, arguments)
    assert done.exit_code == 0, done.output
    assert hub.uploads == [["README.md", "model.safetensors"]]
    assert "https://huggingface.co/someone/chessnet-base" in done.output
    assert "a-token" not in done.output
    assert runner.invoke(app, [*arguments, "--kind", "dataset"]).exit_code != 0


def test_cli_hf_card_and_export(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def card(model: str, sources: object, web_app: str | None) -> Card:
        return Card(f"# {model} card", (), {})

    monkeypatch.setattr("chessnet.hf.card.model_card", card)
    out = tmp_path / "README.md"
    done = CliRunner().invoke(app, ["hf-card", "--model", "wide", "--weights", str(MANIFEST),
                                    "--manifest", str(MANIFEST), "--out", str(out)])  # fmt: skip
    assert done.exit_code == 0, done.output
    assert out.read_text() == "# wide card"
    assert "not recorded: nothing" in done.output

    from helpers.search import tiny_checkpoint

    checkpoint = tiny_checkpoint(tmp_path / "tiny.pt")
    exported = CliRunner().invoke(app, ["export-safetensors", "--weights", str(checkpoint),
                                        "--out", str(tmp_path / "published")])  # fmt: skip
    assert exported.exit_code == 0, exported.output
    assert sorted(p.name for p in (tmp_path / "published").iterdir()) == [
        "config.json", "model.safetensors"]  # fmt: skip


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path]:
    """A small dataset's shards, and a staged folder with its Parquet files and a card."""
    from chessnet.data.parquet import export_parquet

    from helpers.datasets import make_dataset

    pytest.importorskip("pyarrow")
    shards = make_dataset(tmp_path / "shards", positions=700, shard_size=300)
    staged = tmp_path / "staged"
    assert export_parquet(shards, staged / "data", workers=1, report=lambda line: None).complete
    (staged / "README.md").write_text("# dataset card\n")
    return shards, staged


DATASET = "someone/chessnet-lichess-2000plus"


def test_the_dataset_is_published_once_and_its_tag_never_moves(dataset: tuple[Path, Path]) -> None:
    from chessnet.hf.upload import dataset_sources, upload_dataset

    shards, staged = dataset
    hub, lines = FakeHub(DATASET), []
    first = upload_dataset(hub, DATASET, shards, staged, tag="v1", report=lines.append)
    assert first.tag_created
    shard_names = sorted(p.name for p in shards.iterdir())
    assert sorted(hub.uploads[0]) == [f"shards/{name}" for name in shard_names]
    parquet_names = [f"data/{p.name}" for p in (staged / "data").iterdir()]
    assert sorted(hub.uploads[1]) == sorted(["README.md", *parquet_names])
    assert all(message.startswith("Publish v1:") for message in hub.messages)
    _, known = dataset_sources(shards, staged)
    assert set(known) == {f"shards/{n}" for n in shard_names if n.endswith(".npy")}
    again = upload_dataset(hub, DATASET, shards, staged, tag="v1", report=lines.append)
    assert (again.commit, again.tag_created) == (None, False)
    (staged / "README.md").write_text("# a better dataset card\n")
    upload_dataset(hub, DATASET, shards, staged, tag="v1", report=lines.append)
    assert hub.uploads[-1] == ["README.md"]
    assert hub.messages[-1] == "Update README.md"
    parquet = next((staged / "data").glob("*.parquet"))
    parquet.write_bytes(parquet.read_bytes() + b"x")
    with pytest.raises(UploadError, match="never moved"):
        upload_dataset(hub, DATASET, shards, staged, tag="v1", report=lines.append)


def test_cli_hf_upload_for_the_dataset(
    dataset: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shards, staged = dataset
    hub = FakeHub(DATASET)
    monkeypatch.setattr("chessnet.hf.upload.HfHub", lambda token, **kw: hub)
    monkeypatch.setenv("HF_USERNAME", "someone")
    monkeypatch.setenv("HF_TOKEN", "a-token")
    runner = CliRunner()
    base = ["hf-upload", "--kind", "dataset"]
    missing = runner.invoke(app, base)
    assert missing.exit_code != 0
    assert "give the dataset" in missing.output  # (CI colours the option names)
    empty = runner.invoke(app, [*base, "--shards", str(shards), "--staging", str(tmp_path / "x")])
    assert empty.exit_code == 1
    assert "needs data/*.parquet" in empty.output
    arguments = [*base, "--shards", str(shards), "--staging", str(staged)]
    dry = runner.invoke(app, [*arguments, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "would upload to someone/chessnet-lichess-2000plus:" in dry.output
    assert hub.uploads == []
    done = runner.invoke(app, arguments)
    assert done.exit_code == 0, done.output
    assert "https://huggingface.co/datasets/someone/chessnet-lichess-2000plus" in done.output
    assert hub.refs[DATASET].keys() == {"v1"}
    assert "a-token" not in done.output
