"""The released networks: download them, check them, and put them where the engine looks.

Two places hold the same weights:

* the GitHub release ``RELEASE_TAG``: the training checkpoint ``base-best.pt``, its ONNX
  export and the dataset's ``manifest.json``;
* the Hugging Face model repositories in ``HUB_MODELS``, at the tag ``HUB_REVISION``:
  ``model.safetensors`` with its ``config.json``, and ``model.onnx``. Only they hold
  ``wide``.

Every file's SHA-256 is fixed here, so a download that differs in any byte is refused.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Final

from chessnet import __version__

GITHUB_REPOSITORY = "https://github.com/NikaAtanelishvili/chess-ai"
RELEASE_TAG = "v1.0.0"
RELEASE_URL = GITHUB_REPOSITORY + "/releases/download/{tag}/{name}"
#: The released files and their SHA-256 (also in the release's SHA256SUMS).
RELEASE_FILES = {
    "base-best.pt": "370248af31086c8de72b9df0ef03a41a426e446a1fe31d6714fd0fe2306deb78",
    "base-best.onnx": "6c02a7d241e5d44d25d962c4e7c8cd5642595badcb7da64c1496ea07788df165",
    "manifest.json": "88d5cdddfdd8708a9f8bc7c6371b8ef823472ad2f3ac3304b73ebf01cd6793ea",
}

HUB_REVISION = "v1.0.0"
HUB_URL = "https://huggingface.co/{repo}/resolve/{revision}/{name}"
#: The training data's Hugging Face dataset repository, and the tag of its first version.
HUB_DATASET = "nikaata007/chessnet-lichess-2000plus"
HUB_DATASET_REVISION = "v1"


@dataclass(frozen=True)
class HubModel:
    """A network published in a Hugging Face model repository."""

    repo: str
    #: The training checkpoint the files were exported from, and its SHA-256.
    checkpoint: str
    checkpoint_sha256: str
    #: The published files and their SHA-256 (also in the repository's SHA256SUMS).
    files: Mapping[str, str]
    #: The tag a publish creates, which holds all ``files`` (``download-weights`` pins
    #: ``HUB_REVISION`` instead, whose files are the same weights).
    tag: str = "v1.0.0"


HUB_MODELS: Final = {
    "base": HubModel(
        repo="nikaata007/chessnet-base",
        checkpoint="base-best.pt",
        checkpoint_sha256=RELEASE_FILES["base-best.pt"],
        files={
            "model.safetensors": "33218066fdfc2bc3ae20046bfa1208d331df4ea17eb79c5e5b62358a85972ed2",
            "config.json": "d77de80c7782645b2e2123bc97046456e8f9f931c906ee0913dd612604060c03",
            "model.onnx": RELEASE_FILES["base-best.onnx"],  # the same bytes as the release's
            "manifest.json": RELEASE_FILES["manifest.json"],
            # The browser app's model: the same weights in half precision, from tag v1.1.0.
            "model.fp16.onnx": "dc3603e6d8dc6179dadb2eb9227be09c3b7d10eccfb797f6ce44216c90e3a71f",
        },
        tag="v1.1.0",
    ),
    "wide": HubModel(
        repo="nikaata007/chessnet-wide",
        checkpoint="wide-best.pt",
        checkpoint_sha256="7a3d263826103e6f85fa74c55f95b21ab988a8e7680b8eb1be94ac4e1cd4ca74",
        files={
            "model.safetensors": "63248cd3654ab9de22e3cf648a0304fe320cb84d61aad055b17928d7d8355e14",
            "config.json": "d6673959bba8d41af5f8febad739c99014950198ebef58e33776c21cddabfbdd",
            "model.onnx": "f1432d2e657183f3ed7c4dd060984fb78357dbf8f3c9fd4786845e09064a7813",
            "manifest.json": RELEASE_FILES["manifest.json"],
        },
    ),
}
_CHUNK = 1 << 20

Opener = Callable[..., Any]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _open(url: str, timeout: float) -> IO[bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": f"chessnet/{__version__}"})
    response: IO[bytes] = urllib.request.urlopen(request, timeout=timeout)
    return response


def fetch(
    name: str,
    destination: Path,
    *,
    tag: str = RELEASE_TAG,
    url: str | None = None,
    expected: str | None = None,
    force: bool = False,
    report: Callable[[str], None] = print,
    opener: Opener = _open,
) -> Path:
    """Download the release file ``name`` (or ``url``) to ``destination``; check its SHA-256.

    A file already at ``destination`` with the right SHA-256 is kept; one with another is
    replaced only with ``force``. The download goes to a temporary file first, so a broken
    or altered transfer never leaves a file in place.
    """
    expected = expected or RELEASE_FILES[name]
    if destination.exists():
        if sha256_of(destination) == expected:
            report(f"{destination}: already there, SHA-256 verified")
            return destination
        if not force:
            raise FileExistsError(
                f"{destination} exists with another SHA-256; pass --force to replace it"
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = url or RELEASE_URL.format(tag=tag, name=name)
    partial = destination.with_name(destination.name + ".part")
    digest, size = hashlib.sha256(), 0
    report(f"downloading {url}")
    try:
        with opener(url, timeout=60) as response, partial.open("wb") as out:
            while chunk := response.read(_CHUNK):
                digest.update(chunk)
                out.write(chunk)
                size += len(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(
                f"{name}: the download's SHA-256 {digest.hexdigest()} is not the released "
                f"{expected}"
            )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    report(f"{destination}: {size / 1e6:.1f} MB, SHA-256 verified")
    return destination


def hub_url(repo: str, name: str, revision: str = HUB_REVISION) -> str:
    """The download URL of the file ``name`` of a Hub repository, at a fixed revision."""
    return HUB_URL.format(repo=repo, revision=revision, name=name)


def fetch_from_hub(
    model: str,
    weights: Path,
    *,
    onnx: bool = False,
    force: bool = False,
    report: Callable[[str], None] = print,
    opener: Opener = _open,
) -> list[Path]:
    """Download a Hub model's ``model.safetensors`` to ``weights`` and its ``config.json``
    next to it (where loading looks for it); with ``onnx``, also ``model.onnx`` to
    ``weights`` with the suffix ``.onnx``. Each file is checked against its fixed SHA-256.
    """
    spec = HUB_MODELS[model]
    targets = {"config.json": weights.with_name("config.json"), "model.safetensors": weights}
    if onnx:
        targets["model.onnx"] = weights.with_suffix(".onnx")
    paths = []
    for name, target in targets.items():
        url = hub_url(spec.repo, name)
        paths.append(fetch(name, target, url=url, expected=spec.files[name], force=force,
                           report=report, opener=opener))  # fmt: skip
    return paths
