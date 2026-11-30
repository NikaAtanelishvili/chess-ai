"""The Hugging Face dataset card: recorded values only, checked against the code and the data."""

import os
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from chessnet.cli import app
from chessnet.data.shards import Manifest, read_manifest
from chessnet.hf.card import CardError
from chessnet.hf.dataset_card import dataset_card, size_category

from helpers.datasets import make_dataset
from helpers.hf import FIXTURES, MANIFEST

UPDATE = bool(os.environ.get("CHESSNET_UPDATE_SNAPSHOTS"))
REPOSITORY = FIXTURES / "repository"


def fixture_manifest(**changes: object) -> Manifest:
    manifest = Manifest.model_validate_json(MANIFEST.read_text())
    return manifest.model_copy(update=changes)


def test_the_card_matches_its_snapshot() -> None:
    card = dataset_card(fixture_manifest(), repository=REPOSITORY, built_with="0123456789abcdef")
    snapshot = FIXTURES / "dataset-card.md"
    if UPDATE:
        snapshot.write_text(card.text, encoding="utf-8")
    assert card.text == snapshot.read_text(encoding="utf-8")
    assert card.not_recorded == ()


def test_the_front_matter_configures_the_parquet_splits() -> None:
    card = dataset_card(fixture_manifest(), repository=REPOSITORY)
    front = yaml.safe_load(card.text.split("---\n")[1])
    assert front["license"] == "cc0-1.0"
    assert front["size_categories"] == ["10M<n<100M"]
    assert front["configs"] == [{
        "config_name": "default",
        "data_files": [
            {"split": "train", "path": "data/train-*.parquet"},
            {"split": "validation", "path": "data/validation-*.parquet"},
            {"split": "test", "path": "data/test-*.parquet"},
        ],
    }]  # fmt: skip
    text = card.text
    for expected in (
        "78,692,049 chess positions from 1,000,000 rated standard games",
        "October 2026 dump of standard rated games (`lichess_db_standard_rated_2026-10.pgn.zst`)",
        "| validation | 9,983 | 785,383 |",
        "| `bb` | 12 x `<u8` | Bitboards: mover's P, N, B, R, Q, K, then the opponent's |",
        "`chessnet preprocess` (chessnet 0.1.0, commit `873a1af`)",
        "They take about 8.3 GB.",
        "author = {Test Author}",
        "no player names and no game URLs",
    ):
        assert expected in text, expected
    assert "- Parquet: `chessnet export-parquet --shards shards --out data`.\n" in text


def test_size_categories() -> None:
    assert size_category(999) == "n<1K"
    assert size_category(78_692_049) == "10M<n<100M"
    assert size_category(2_000_000_000) == "n>1B"


def test_the_parquet_row_counts_must_match_the_manifest(tmp_path: Path) -> None:
    from chessnet.data.parquet import export_parquet

    shards = make_dataset(tmp_path / "shards", positions=900, shard_size=300)
    assert export_parquet(shards, tmp_path / "data", workers=1, report=lambda line: None).complete
    synthetic = read_manifest(shards)
    lichess = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst"
    source = synthetic.source.model_copy(update={"location": lichess})
    manifest = synthetic.model_copy(update={"source": source, "git_commit": "0" * 40})
    card = dataset_card(manifest, repository=REPOSITORY, parquet=tmp_path / "data")
    assert "| Split | Games | Positions | Parquet files |" in card.text
    assert "| train |" in card.text
    next(iter((tmp_path / "data").glob("train-*.parquet"))).unlink()
    with pytest.raises(CardError, match="the train Parquet files hold 0 rows, the manifest"):
        dataset_card(manifest, repository=REPOSITORY, parquet=tmp_path / "data")


def test_missing_or_inconsistent_values_stop_the_card(tmp_path: Path) -> None:
    source = fixture_manifest().source
    with pytest.raises(CardError, match="source month"):
        dataset_card(fixture_manifest(source=source.model_copy(update={"location": "x.pgn"})),
                     repository=REPOSITORY)  # fmt: skip
    with pytest.raises(CardError, match="commit that built the shards"):
        dataset_card(fixture_manifest(git_commit=None), repository=REPOSITORY)
    repository = tmp_path / "repository"
    shutil.copytree(REPOSITORY, repository)
    architecture = repository / "docs" / "ARCHITECTURE.md"
    architecture.write_text(architecture.read_text().replace("| `elo` |", "| `rating` |"))
    with pytest.raises(CardError, match="describes the fields"):
        dataset_card(fixture_manifest(), repository=repository)


def test_cli_hf_card_for_the_dataset(tmp_path: Path) -> None:
    out = tmp_path / "README.md"
    done = CliRunner().invoke(app, ["hf-card", "--kind", "dataset", "--manifest", str(MANIFEST),
                                    "--repository", str(REPOSITORY), "--built-with", "abc1234",
                                    "--out", str(out)])  # fmt: skip
    assert done.exit_code == 0, done.output
    assert out.read_text().startswith("---\nlicense: cc0-1.0\n")
    assert "commit `abc1234`" in out.read_text()
    bad = CliRunner().invoke(app, ["hf-card", "--kind", "graph"])
    assert bad.exit_code != 0
