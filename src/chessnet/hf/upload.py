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

    def upload(self, repo: str, folder: Path, paths: list[str], message: str) -> str:
        """Commit ``paths`` (relative to ``folder``) to ``main``; return the commit id."""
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

    def upload(self, repo: str, folder: Path, paths: list[str], message: str) -> str:
        info: Any = self.api.upload_folder(
            repo_id=repo,
            folder_path=folder,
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


def same_file(local: Path, remote: RemoteFile) -> bool:
    if remote.sha256 is not None:
        return remote.size == local.stat().st_size and sha256_of(local) == remote.sha256
    return git_blob_id(local) == remote.git_oid


def local_files(folder: Path) -> dict[str, Path]:
    """The files under ``folder``, by their path in the repository."""
    return {
        path.relative_to(folder).as_posix(): path
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@dataclass(frozen=True)
class UploadPlan:
    """How a staged folder differs from a repository's ``main``."""

    changed: tuple[str, ...]
    unchanged: tuple[str, ...]
    #: Files only on the Hub; they are kept.
    extra: tuple[str, ...]


def plan_upload(hub: Hub, repo: str, folder: Path) -> UploadPlan:
    remote = hub.files(repo, "main")
    changed: list[str] = []
    unchanged: list[str] = []
    for name, path in local_files(folder).items():
        (unchanged if name in remote and same_file(path, remote[name]) else changed).append(name)
    extra = sorted(set(remote) - set(local_files(folder)) - {".gitattributes"})
    return UploadPlan(tuple(changed), tuple(unchanged), tuple(extra))


@dataclass(frozen=True)
class UploadResult:
    plan: UploadPlan
    #: The commit made, or None when every file was there already.
    commit: str | None
    tag_created: bool


def upload_model(
    hub: Hub,
    repo: str,
    folder: Path,
    *,
    tag: str,
    immutable: Collection[str],
    report: Callable[[str], None] = print,
) -> UploadResult:
    """Upload the files of ``folder`` that differ from ``repo``'s ``main``, then tag.

    ``immutable`` names the files a tag must keep (the weights). If the tag exists with other
    versions of them, nothing is uploaded and :class:`UploadError` is raised: tags are never
    moved, so new weights need a new tag.
    """
    if not hub.exists(repo):
        raise UploadError(f"{repo} does not exist on the Hub; create it first")
    tags = hub.tags(repo)
    if tag in tags:
        tagged = hub.files(repo, tag)
        moved = [
            name
            for name in sorted(immutable)
            if name not in tagged or not same_file(folder / name, tagged[name])
        ]
        if moved:
            raise UploadError(
                f"{repo}'s tag {tag} holds other versions of {', '.join(moved)}; a tag is never "
                "moved, so publish new weights under a new tag"
            )
    plan = plan_upload(hub, repo, folder)
    commit = None
    if plan.changed:
        report(f"uploading to {repo}: {', '.join(plan.changed)}")
        commit = hub.upload(repo, folder, list(plan.changed), f"{tag}: {', '.join(plan.changed)}")
        report(f"committed {commit[:8]}")
    else:
        report(f"{repo}: nothing to upload, every file is there")
    for name in plan.extra:
        report(f"note: {name} is on the Hub but not in {folder}; it is kept")
    if tag in tags:
        report(f"tag {tag} is there ({tags[tag][:8]}) and holds these weights")
        return UploadResult(plan, commit, tag_created=False)
    revision = commit or hub.head(repo)
    hub.tag(repo, tag, revision, f"chessnet weights {tag}")
    report(f"tagged {revision[:8]} as {tag}")
    return UploadResult(plan, commit, tag_created=True)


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


def _check_onnx(onnx: Path, weights: Path, report: Callable[[str], None]) -> None:
    """ONNX Runtime and PyTorch agree on real positions (skipped without onnxruntime)."""
    try:
        import onnxruntime  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        report("onnxruntime is not installed: the ONNX file was not compared with PyTorch")
        return
    import numpy as np
    import torch

    from chessnet.encoding.board import encode_board
    from chessnet.model.checkpoint import load_network

    network = load_network(weights).eval()
    planes = np.stack([encode_board(board) for board in _positions(256)])
    session = onnxruntime.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    policy, value = session.run(["policy", "value"], {"planes": planes})
    with torch.no_grad():
        expected = network(torch.from_numpy(planes))
    difference = max(
        float(np.abs(policy - expected.policy.numpy()).max()),
        float(np.abs(value - expected.value.numpy()).max()),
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
    wrong = [name for name, digest in spec.files.items() if sha256_of(folder / name) != digest]
    if wrong:
        raise UploadError(
            f"{', '.join(wrong)} in {folder} differ from the SHA-256 fixed in chessnet.weights "
            "(the ones download-weights checks)"
        )
    _check_onnx(folder / "model.onnx", weights, report)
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
