"""Publish the built web app (web/dist) to a Hugging Face static Space.

The Space serves the files as they are: its README sets `sdk: static` and the
cross-origin isolation headers (COOP and COEP) that multithreaded WebAssembly needs.
One commit replaces the Space's files with the build's and deletes files the build no
longer has. Files over 10 MB (ONNX Runtime's binaries) are stored with Xet; the Space
serves them through a CDN redirect.

The token comes from HF_SPACE_TOKEN (scoped to the Spaces only). The production Space
needs --production, so a test deploy cannot reach it by a typo.

    uv run --extra hf python scripts/deploy_space.py --space nikaata007/chessnet-staging
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PRODUCTION_SPACE = "nikaata007/chessnet"
KEEP = {".gitattributes"}

README = """---
title: chessnet
emoji: ♟️
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
header: mini
fullWidth: true
license: mit
short_description: Play chess against a neural network in your browser
models:
  - nikaata007/chessnet-base
datasets:
  - nikaata007/chessnet-lichess-2000plus
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# chessnet

**Play it full-screen: https://nikaata007-chessnet.static.hf.space/**

Play chess against chessnet, an AlphaZero-style engine trained on rated human games,
running entirely in your browser (WebGPU, or WebAssembly on the processor).

This Space only hosts the built web app ({revision}). The source, the training code and
the Python engine are at https://github.com/NikaAtanelishvili/chess-ai; the network is
https://huggingface.co/nikaata007/chessnet-base.
"""


def readme(revision: str) -> str:
    return README.format(revision=revision)


def local_files(dist: Path) -> dict[str, Path]:
    """The build's files by their path in the Space."""
    if not (dist / "index.html").is_file():
        raise SystemExit(f"{dist} has no index.html: run `pnpm build` in web/ first")
    return {p.relative_to(dist).as_posix(): p for p in sorted(dist.rglob("*")) if p.is_file()}


def stale_files(remote: list[str], local: set[str]) -> list[str]:
    """Remote files the new build replaces with nothing (README.md is always rewritten)."""
    return sorted(f for f in remote if f not in local and f not in KEEP and f != "README.md")


def check_space(space: str, production: bool) -> None:
    if (space == PRODUCTION_SPACE) != production:
        raise SystemExit(
            f"--production is required for {PRODUCTION_SPACE} and only for it (got {space})"
        )


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True
        )
        return f"commit {out.stdout.strip()}"
    except (OSError, subprocess.CalledProcessError):
        return "a local build"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--space", required=True, help="owner/name of the static Space")
    parser.add_argument("--dist", type=Path, default=Path("web/dist"))
    parser.add_argument("--production", action="store_true", help=f"allow {PRODUCTION_SPACE}")
    args = parser.parse_args(argv)
    check_space(args.space, args.production)
    token = os.environ.get("HF_SPACE_TOKEN")
    if not token:
        raise SystemExit("HF_SPACE_TOKEN is not set")

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=token)
    files = local_files(args.dist)
    revision = git_revision()
    remote = api.list_repo_files(args.space, repo_type="space")
    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
        for name, path in files.items()
    ]
    operations.append(
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme(revision).encode())
    )
    operations += [CommitOperationDelete(path_in_repo=f) for f in stale_files(remote, set(files))]
    commit = api.create_commit(
        args.space,
        repo_type="space",
        operations=operations,
        commit_message=f"Deploy the web app from {revision}",
    )
    host = args.space.replace("/", "-").replace(".", "-").lower()
    print(f"deployed {len(files)} files: {commit.commit_url}")
    print(f"site: https://{host}.static.hf.space/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
