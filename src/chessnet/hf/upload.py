"""Publishing a network on the Hugging Face Hub: stage its files, then upload what differs.

:func:`stage_model` writes everything a model repository holds into one folder:
``model.safetensors`` and ``config.json`` exported from the training checkpoint, the ONNX
export, the dataset's ``manifest.json``, ``SHA256SUMS``, the card (``README.md``) and the
files the card shows. The four weights files must have the SHA-256 fixed in
:data:`chessnet.weights.HUB_MODELS`, the ones ``download-weights --source hf`` checks.

:func:`upload_model` compares the folder with the repository's ``main`` branch, file by
file (SHA-256 for LFS files, the git blob id for the others), and uploads only what
differs, in one commit; when nothing differs it uploads nothing. It then tags the revision,
unless the tag exists: a tag is never moved, and an existing tag must hold the same weights.

The Hub is reached through the small :class:`Hub` interface; :class:`HfHub` implements it
with ``huggingface_hub`` (the ``hf`` extra), and tests use an in-memory one.
"""

from __future__ import annotations

import hashlib
import random
import shutil
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import chess

from chessnet.hf.card import Card, CardSources, model_card
from chessnet.weights import HUB_MODELS, RELEASE_FILES, fetch, sha256_of

SUMS_NAME: Final = "SHA256SUMS"
#: The browser's half-precision model, staged when a model's files list it.
FP16_NAME: Final = "model.fp16.onnx"
FP16_AGREEMENT: Final = 0.99
FP16_VALUE_ERROR: Final = 0.01
CARD_NAME: Final = "README.md"
#: Largest difference allowed between ONNX Runtime's and PyTorch's logits (real positions
#: differ by about 1e-5).
ONNX_TOLERANCE: Final = 1e-4


class UploadError(RuntimeError):
    """The files cannot be staged or published as they are."""


@dataclass(frozen=True)
class RemoteFile:
    """A file in a Hub repository: its SHA-256 if stored with LFS, and its git blob id."""

    size: int
    sha256: str | None
    git_oid: str


class Hub(Protocol):
    """What publishing needs from the Hub, for one kind of repository."""

    def exists(self, repo: str) -> bool: ...

    def files(self, repo: str, revision: str) -> dict[str, RemoteFile]: ...

    def upload(
        self, repo: str, folder: Path, paths: list[str], message: str, path_in_repo: str = ""
    ) -> str:
        """Commit ``paths`` (relative to ``folder``, placed under ``path_in_repo``) to
        ``main``; return the commit id."""
        ...

    def head(self, repo: str) -> str: ...

    def tags(self, repo: str) -> dict[str, str]:
        """Each tag and the commit it points to."""
        ...

    def tag(self, repo: str, tag: str, revision: str, message: str) -> None: ...


class HfHub:
    """:class:`Hub` through ``huggingface_hub`` (the ``hf`` extra)."""

    def __init__(self, token: str | None, *, repo_type: str = "model") -> None:
        from huggingface_hub import HfApi

        self.api = HfApi(token=token)
        self.repo_type = repo_type

    def exists(self, repo: str) -> bool:
        return bool(self.api.repo_exists(repo, repo_type=self.repo_type))

    def files(self, repo: str, revision: str) -> dict[str, RemoteFile]:
        from huggingface_hub.hf_api import RepoFile

        tree = self.api.list_repo_tree(
            repo, revision=revision, recursive=True, repo_type=self.repo_type
        )
        return {
            item.path: RemoteFile(item.size, item.lfs.sha256 if item.lfs else None, item.blob_id)
            for item in tree
            if isinstance(item, RepoFile)
        }

    def upload(
        self, repo: str, folder: Path, paths: list[str], message: str, path_in_repo: str = ""
    ) -> str:
        info: Any = self.api.upload_folder(
            repo_id=repo,
            folder_path=folder,
            path_in_repo=path_in_repo or None,
            allow_patterns=paths,
            commit_message=message,
            repo_type=self.repo_type,
        )
        return str(info.oid)

    def head(self, repo: str) -> str:
        return str(self.api.repo_info(repo, repo_type=self.repo_type).sha)

    def tags(self, repo: str) -> dict[str, str]:
        refs = self.api.list_repo_refs(repo, repo_type=self.repo_type)
        return {ref.name: ref.target_commit for ref in refs.tags}

    def tag(self, repo: str, tag: str, revision: str, message: str) -> None:
        self.api.create_tag(
            repo, tag=tag, revision=revision, tag_message=message, repo_type=self.repo_type
        )


def git_blob_id(path: Path) -> str:
    """The git object id of a file's contents (SHA-1 of ``blob <size>\\0`` + contents)."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def same_file(local: Path, remote: RemoteFile, sha256: str | None = None) -> bool:
    """Whether ``local`` holds what ``remote`` holds (``sha256``: the local file's, if known)."""
    if remote.sha256 is not None:
        if remote.size != local.stat().st_size:
            return False
        return (sha256 or sha256_of(local)) == remote.sha256
    return git_blob_id(local) == remote.git_oid


def local_files(folder: Path) -> dict[str, Path]:
    """The files under ``folder``, by their path in the repository."""
    return {
        path.relative_to(folder).as_posix(): path
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@dataclass(frozen=True)
class Source:
    """Files to publish: those under ``folder`` (or only ``names``), at ``prefix`` in the
    repository."""

    folder: Path
    prefix: str = ""
    names: tuple[str, ...] | None = None

    def files(self) -> dict[str, Path]:
        """The files, by their path in the repository."""
        found = local_files(self.folder)
        if self.names is not None:
            missing = [name for name in self.names if name not in found]
            if missing:
                raise UploadError(f"{self.folder} lacks {', '.join(missing[:5])}")
            found = {name: found[name] for name in self.names}
        return {f"{self.prefix}/{name}" if self.prefix else name: path
                for name, path in found.items()}  # fmt: skip


@dataclass(frozen=True)
class UploadPlan:
    """How a staged folder differs from a repository's ``main``."""

    changed: tuple[str, ...]
    unchanged: tuple[str, ...]
    #: Files only on the Hub; they are kept.
    extra: tuple[str, ...]


def plan_upload(
    hub: Hub, repo: str, sources: Path | list[Source], known: dict[str, str] | None = None
) -> UploadPlan:
    """How the files of ``sources`` (a folder, or several) differ from ``repo``'s ``main``.

    ``known`` gives the SHA-256 of local files that are already checked, by repository path.
    """
    files = _files(sources)
    remote, known = hub.files(repo, "main"), known or {}
    changed: list[str] = []
    unchanged: list[str] = []
    for name, path in files.items():
        same = name in remote and same_file(path, remote[name], known.get(name))
        (unchanged if same else changed).append(name)
    extra = sorted(set(remote) - set(files) - {".gitattributes"})
    return UploadPlan(tuple(changed), tuple(unchanged), tuple(extra))


def _files(sources: Path | list[Source]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for source in [Source(sources)] if isinstance(sources, Path) else sources:
        found.update(source.files())
    return found


@dataclass(frozen=True)
class UploadResult:
    plan: UploadPlan
    #: The commit made, or None when every file was there already.
    commit: str | None
    tag_created: bool


def publish(
    hub: Hub,
    repo: str,
    sources: list[Source],
    *,
    tag: str,
    immutable: Collection[str],
    known: dict[str, str] | None = None,
    report: Callable[[str], None] = print,
) -> UploadResult:
    """Upload the files of ``sources`` that differ from ``repo``'s ``main``, then tag.

    ``immutable`` names the files a tag must keep (the weights or the data), by repository
    path. If the tag exists with other versions of them, nothing is uploaded and
    :class:`UploadError` is raised: tags are never moved, so new files need a new tag.
    """
    if not hub.exists(repo):
        raise UploadError(f"{repo} does not exist on the Hub; create it first")
    files, known = _files(sources), known or {}
    tags = hub.tags(repo)
    if tag in tags:
        tagged = hub.files(repo, tag)
        moved = [
            name
            for name in sorted(immutable)
            if name not in tagged or not same_file(files[name], tagged[name], known.get(name))
        ]
        if moved:
            raise UploadError(
                f"{repo}'s tag {tag} holds other versions of {', '.join(moved[:5])}; a tag is "
                "never moved, so publish new files under a new tag"
            )
    plan = plan_upload(hub, repo, sources, known)
    commit = None
    verb = "Update" if tag in tags else f"Publish {tag}:"
    for source in sources:
        names = [name for name in plan.changed if name in source.files()]
        if not names:
            continue
        inside = [name.removeprefix(f"{source.prefix}/") if source.prefix else name
                  for name in names]  # fmt: skip
        shown = (
            ", ".join(names)
            if len(names) <= 6
            else f"{len(names)} files under {source.prefix or '/'}"
        )
        report(f"uploading to {repo}: {shown}")
        commit = hub.upload(repo, source.folder, inside, f"{verb} {shown}", source.prefix)
        report(f"committed {commit[:8]}")
    if commit is None:
        report(f"{repo}: nothing to upload, every file is there")
    for name in plan.extra:
        report(f"note: {name} is on the Hub but not among the files to publish; it is kept")
    if tag in tags:
        report(f"tag {tag} is there and holds these files")
        return UploadResult(plan, commit, tag_created=False)
    revision = commit or hub.head(repo)
    hub.tag(repo, tag, revision, f"chessnet {tag}")
    report(f"tagged {revision[:8]} as {tag}")
    return UploadResult(plan, commit, tag_created=True)


def upload_model(
    hub: Hub,
    repo: str,
    folder: Path,
    *,
    tag: str,
    immutable: Collection[str],
    report: Callable[[str], None] = print,
) -> UploadResult:
    """Publish a staged model folder (see :func:`publish`)."""
    return publish(hub, repo, [Source(folder)], tag=tag, immutable=immutable, report=report)


def dataset_sources(shards: Path, staged: Path) -> tuple[list[Source], dict[str, str]]:
    """The dataset's files: the shards and their manifest under ``shards/``, and the staged
    ``data/`` and card at the top; plus the shards' SHA-256 from the manifest."""
    from chessnet.data.shards import MANIFEST_NAME, read_manifest

    manifest = read_manifest(shards)
    listed = [shard for info in manifest.splits.values() for shard in info.shards]
    names = (MANIFEST_NAME, *(shard.file for shard in listed))
    known = {f"shards/{shard.file}": shard.sha256 for shard in listed}
    return [Source(shards, "shards", names), Source(staged)], known


def upload_dataset(
    hub: Hub,
    repo: str,
    shards: Path,
    staged: Path,
    *,
    tag: str,
    report: Callable[[str], None] = print,
) -> UploadResult:
    """Publish the dataset: shards, manifest, Parquet files and card; tag them once.

    The shards' SHA-256 come from the manifest, which the export has checked them against.
    """
    sources, known = dataset_sources(shards, staged)
    immutable = [name for name in _files(sources) if name != CARD_NAME]
    return publish(hub, repo, sources, tag=tag, immutable=immutable, known=known,
                   report=report)  # fmt: skip


# --- Staging -------------------------------------------------------------------------------


def _positions(count: int, seed: int = 0) -> list[chess.Board]:
    """Positions from random legal games (reproducible), both colours to move."""
    rng = random.Random(seed)
    boards: list[chess.Board] = []
    while len(boards) < count:
        board = chess.Board()
        for _ in range(rng.randrange(80)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if not board.is_game_over():
            boards.append(board)
    return boards


def _outputs(onnx: Path, weights: Path, boards: list[chess.Board]) -> tuple[Any, Any, Any, Any]:
    """ONNX Runtime's and PyTorch's outputs on ``boards`` (policy and value each)."""
    import numpy as np
    import onnxruntime
    import torch

    from chessnet.encoding.board import encode_board
    from chessnet.model.checkpoint import load_network

    network = load_network(weights).eval()
    planes = np.stack([encode_board(board) for board in boards])
    session = onnxruntime.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    policy, value = session.run(["policy", "value"], {"planes": planes})
    with torch.no_grad():
        expected = network(torch.from_numpy(planes))
    return policy, value, expected.policy.numpy(), expected.value.numpy()


def _check_fp16(onnx: Path, weights: Path, report: Callable[[str], None]) -> None:
    """The fp16 model meets the browser's accuracy bar against PyTorch on 256 positions:
    the same best move for at least 99% of them, mean |dv| at most 0.01 (docs/WEB_PERF.md)."""
    import numpy as np

    from chessnet.encoding.moves import legal_mask

    boards = _positions(256)
    policy, value, expected_policy, expected_value = _outputs(onnx, weights, boards)
    masks = np.stack([legal_mask(board) for board in boards])
    best = np.where(masks, policy, -np.inf).argmax(1)
    agreement = float(np.mean(best == np.where(masks, expected_policy, -np.inf).argmax(1)))

    def v(logits: Any) -> Any:
        exp = np.exp(logits - logits.max(1, keepdims=True))
        probabilities = exp / exp.sum(1, keepdims=True)
        return probabilities[:, 0] - probabilities[:, 2]

    dv = float(np.mean(np.abs(v(value) - v(expected_value))))
    if agreement < FP16_AGREEMENT or dv > FP16_VALUE_ERROR:
        raise UploadError(f"{onnx.name} is too far from the network: top-1 agreement "
                          f"{agreement:.2%}, mean |dv| {dv:.4f}")  # fmt: skip
    report(f"{onnx.name} agrees with PyTorch on {agreement:.1%} of 256 positions "
           f"(mean |dv| {dv:.4f})")  # fmt: skip


def _check_onnx(onnx: Path, weights: Path, report: Callable[[str], None]) -> None:
    """ONNX Runtime and PyTorch agree on real positions (skipped without onnxruntime)."""
    try:
        import onnxruntime  # noqa: F401
    except ModuleNotFoundError:
        report("onnxruntime is not installed: the ONNX file was not compared with PyTorch")
        return
    import numpy as np

    policy, value, expected_policy, expected_value = _outputs(onnx, weights, _positions(256))
    difference = max(
        float(np.abs(policy - expected_policy).max()),
        float(np.abs(value - expected_value).max()),
    )
    if difference > ONNX_TOLERANCE:
        raise UploadError(f"{onnx} differs from the PyTorch network by up to {difference:.2g}")
    report(f"model.onnx matches PyTorch on 256 positions (largest difference {difference:.1g})")


def stage_model(
    model: str,
    folder: Path,
    *,
    checkpoint: Path,
    repository: Path,
    manifest: Path | None = None,
    onnx: Path | None = None,
    web_app: str | None = None,
    report: Callable[[str], None] = print,
) -> Card:
    """Write everything ``model``'s Hub repository holds into ``folder``; return its card.

    ``manifest`` defaults to the GitHub release's, downloaded and checked; ``onnx`` to a new
    export of the checkpoint (which needs the ``onnx`` extra).
    """
    from chessnet.model.inference import export_onnx
    from chessnet.model.safetensors_format import export_safetensors

    spec = HUB_MODELS[model]
    if sha256_of(checkpoint) != spec.checkpoint_sha256:
        raise UploadError(f"{checkpoint} is not {spec.checkpoint} (its SHA-256 differs)")
    folder.mkdir(parents=True, exist_ok=True)
    weights, _ = export_safetensors(checkpoint, folder)
    if onnx is not None:
        shutil.copyfile(onnx, folder / "model.onnx")
    else:
        from chessnet.model.checkpoint import load_network

        try:
            export_onnx(load_network(checkpoint), folder / "model.onnx")
        except ModuleNotFoundError as error:
            raise UploadError(
                f"{error.name} is missing: install the onnx extra, or pass the ONNX file"
            ) from error
    staged_manifest = folder / "manifest.json"
    if manifest is not None:
        shutil.copyfile(manifest, staged_manifest)
    else:
        fetch("manifest.json", staged_manifest, expected=RELEASE_FILES["manifest.json"],
              force=True, report=report)  # fmt: skip
    if FP16_NAME in spec.files:
        from chessnet.model.inference import convert_fp16

        try:
            convert_fp16(folder / "model.onnx", folder / FP16_NAME)
        except ModuleNotFoundError as error:
            raise UploadError(f"{error.name} is missing: install the onnx extra") from error
    wrong = [name for name, digest in spec.files.items() if sha256_of(folder / name) != digest]
    if wrong:
        raise UploadError(
            f"{', '.join(wrong)} in {folder} differ from the SHA-256 fixed in chessnet.weights "
            "(the ones download-weights checks)"
        )
    _check_onnx(folder / "model.onnx", weights, report)
    if FP16_NAME in spec.files:
        _check_fp16(folder / FP16_NAME, weights, report)
    sums = "".join(f"{spec.files[name]}  {name}\n" for name in sorted(spec.files))
    (folder / SUMS_NAME).write_text(sums, encoding="utf-8")
    card = model_card(model, CardSources(checkpoint, staged_manifest, repository), web_app=web_app)
    (folder / CARD_NAME).write_text(card.text, encoding="utf-8")
    for name, source in card.files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, folder / name)
    expected = {*spec.files, SUMS_NAME, CARD_NAME, *card.files}
    stray = sorted(set(local_files(folder)) - expected)
    if stray:
        raise UploadError(f"{folder} holds other files ({', '.join(stray)}); stage into an "
                          "empty folder")  # fmt: skip
    return card
