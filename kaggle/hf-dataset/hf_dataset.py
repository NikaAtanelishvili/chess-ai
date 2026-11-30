"""Kaggle script kernel (CPU, internet on): publish the training data on Hugging Face.

Input: the Kaggle Dataset chessnet-lichess-2000plus-v1 (the shards and manifest.json). The
kernel installs chessnet at CHESSNET_REF (with the dataset and hf extras), then:

1. exports the shards to Parquet with `chessnet export-parquet`, which first checks every
   shard against the manifest's SHA-256 and stops cleanly at EXPORT_WALL_TIME;
2. writes the dataset card with `chessnet hf-card --kind dataset`, which checks the Parquet
   row counts against the manifest;
3. uploads shards/, data/ and README.md to the Hub with `chessnet hf-upload --kind dataset`,
   only the files that are not there yet (so a re-run continues an interrupted upload), and
   tags them v1 once.

Every step prints a heartbeat line once a minute, and the upload is stopped after
UPLOAD_TIMEOUT. The Hugging Face token is the Kaggle Secret HF_TOKEN, which must be attached
to this kernel (Add-ons > Secrets); without it the kernel stops before doing anything. The
token is passed to the upload in its environment and never printed. The Parquet files and
the card stay in /kaggle/working/hf, the kernel's output.

Before pushing, set CHESSNET_REF to a tag or commit SHA (never a branch). Push from the
repository root:

    uv run kaggle kernels push -p kaggle/hf-dataset
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPOSITORY = "https://github.com/NikaAtanelishvili/chess-ai"
CHESSNET_REF = "556fa1847611a9c42c1316dee989aa57927aaef9"  # main: the dataset release (#29)
CHECKOUT = Path("/tmp/chessnet")  # outside /kaggle/working, so it is not saved as output
INPUT = Path("/kaggle/input")
STAGING = Path("/kaggle/working/hf")
#: The export stops cleanly at this wall time (estimate: 1 to 1.5 h on Kaggle's 4 CPUs).
EXPORT_WALL_TIME = "5h"
#: The upload (about 10.4 GB) is stopped after this many seconds; a re-run continues it.
UPLOAD_TIMEOUT = 3 * 3600
HEARTBEAT_SECONDS = 60
SECRET = "HF_TOKEN"


def hf_token() -> str | None:
    """The Kaggle Secret HF_TOKEN, or None when it is not attached (never printed)."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:  # outside Kaggle
        return os.environ.get(SECRET) or None
    try:
        token: str | None = UserSecretsClient().get_secret(SECRET)
    except Exception:  # Kaggle raises when the secret is not attached to the kernel
        return None
    return token or None


def find_shards(root: Path | None = None) -> Path:
    """The attached dataset's directory: the only one holding a manifest.json."""
    found = sorted((root or INPUT).glob("**/manifest.json"))
    if len(found) != 1:
        sys.exit(f"Expected one attached dataset with a manifest.json under {root or INPUT}, "
                 f"found {len(found)}: {', '.join(map(str, found)) or 'none'}")  # fmt: skip
    return found[0].parent


def run(*command: object, env: dict[str, str] | None = None, timeout: float | None = None) -> None:
    """Run a command, printing a heartbeat line every HEARTBEAT_SECONDS while it runs."""
    arguments = [str(part) for part in command]
    print("+", " ".join(arguments), flush=True)
    started, stop = time.monotonic(), threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            minutes = (time.monotonic() - started) / 60
            print(f"[kernel] {arguments[3] if len(arguments) > 3 else arguments[0]} running, "
                  f"{minutes:.0f} min", flush=True)  # fmt: skip

    threading.Thread(target=beat, daemon=True).start()
    try:
        subprocess.run(arguments, check=True, env=env, timeout=timeout)
    finally:
        stop.set()


def main() -> None:
    if CHESSNET_REF.startswith("<"):
        sys.exit("Set CHESSNET_REF to a tag or commit SHA before pushing this kernel.")
    token = hf_token()
    if token is None:
        sys.exit(
            f"The Kaggle Secret {SECRET} is not attached to this kernel. Open the kernel on "
            f"Kaggle, choose Add-ons > Secrets, attach {SECRET}, and run it again."
        )
    shards = find_shards()
    print(f"dataset: {shards}", flush=True)
    run("git", "clone", "--quiet", REPOSITORY, CHECKOUT)
    run("git", "-C", CHECKOUT, "checkout", "--quiet", CHESSNET_REF)
    run(sys.executable, "-m", "pip", "install", "--quiet", f"{CHECKOUT}[dataset,hf]")
    chessnet = (sys.executable, "-m", "chessnet")
    started = time.monotonic()
    run(*chessnet, "export-parquet", "--shards", shards, "--out", STAGING / "data",
        "--max-wall-time", EXPORT_WALL_TIME, "--heartbeat", HEARTBEAT_SECONDS)  # fmt: skip
    print(f"[kernel] export took {(time.monotonic() - started) / 3600:.2f} h", flush=True)
    run(*chessnet, "hf-card", "--kind", "dataset", "--manifest", shards / "manifest.json",
        "--parquet", STAGING / "data", "--built-with", CHESSNET_REF, "--repository", CHECKOUT,
        "--out", STAGING / "README.md")  # fmt: skip
    env = {**os.environ, SECRET: token, "HF_HUB_DISABLE_PROGRESS_BARS": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1"}  # fmt: skip
    run(*chessnet, "hf-upload", "--kind", "dataset", "--shards", shards, "--staging", STAGING,
        env=env, timeout=UPLOAD_TIMEOUT)  # fmt: skip


if __name__ == "__main__":
    main()
