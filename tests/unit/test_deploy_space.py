"""The Space deploy script's pure parts: the README, the files it replaces, the guard."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "deploy_space.py"
spec = importlib.util.spec_from_file_location("deploy_space", SCRIPT)
assert spec is not None
assert spec.loader is not None
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def test_readme_sets_static_sdk_and_isolation_headers() -> None:
    text = deploy.readme("commit abc")
    front = yaml.safe_load(text.split("---")[1])
    assert front["sdk"] == "static"
    assert front["app_file"] == "index.html"
    # The app full-screen under a small floating header, not squeezed under Hugging Face's.
    assert front["header"] == "mini"
    assert front["fullWidth"] is True
    assert "https://nikaata007-chessnet.static.hf.space/" in text
    assert front["custom_headers"] == {
        "cross-origin-embedder-policy": "require-corp",
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "cross-origin",
    }
    assert "commit abc" in text


def test_stale_files_keep_gitattributes_and_readme() -> None:
    remote = [".gitattributes", "README.md", "index.html", "style.css", "assets/old.js"]
    assert deploy.stale_files(remote, {"index.html", "assets/new.js"}) == [
        "assets/old.js",
        "style.css",
    ]


def test_local_files_need_a_build(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="pnpm build"):
        deploy.local_files(tmp_path)
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html>")
    (tmp_path / "assets" / "a.js").write_text("")
    assert list(deploy.local_files(tmp_path)) == ["assets/a.js", "index.html"]


def test_production_space_needs_the_flag() -> None:
    deploy.check_space("nikaata007/chessnet-staging", production=False)
    deploy.check_space("nikaata007/chessnet", production=True)
    with pytest.raises(SystemExit):
        deploy.check_space("nikaata007/chessnet", production=False)
    with pytest.raises(SystemExit):
        deploy.check_space("nikaata007/chessnet-staging", production=True)
