"""The Parquet export: every row is a legal move from its position, in the game's colours."""

import json
from pathlib import Path

import chess
import numpy as np
import pytest

from chessnet.config import DataConfig
from chessnet.data.parquet import (
    COLUMNS,
    SHARDS_PER_FILE,
    decode_record,
    export_parquet,
    plan_files,
)
from chessnet.data.pipeline import preprocess
from chessnet.data.shards import load_shard, read_manifest
from chessnet.encoding.moves import index_to_move, move_to_index
from chessnet.encoding.packed import PACKED_DTYPE, pack_position

from helpers.datasets import make_dataset

pq = pytest.importorskip("pyarrow.parquet")

MINI_ZST = Path(__file__).parents[1] / "fixtures" / "mini.pgn.zst"


@pytest.fixture(scope="module")
def lichess(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Shards of the real games in tests/fixtures/mini.pgn (train, val and test)."""
    out = tmp_path_factory.mktemp("lichess") / "shards"
    preprocess(DataConfig(shard_size=200, num_buckets=4, seed=7), str(MINI_ZST), out, workers=0)
    return out


@pytest.fixture(scope="module")
def exported(lichess: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("parquet")
    result = export_parquet(lichess, out, workers=2, report=lambda line: None)
    assert result.complete
    return out


def rows_of(directory: Path) -> dict[str, list[dict[str, object]]]:
    return {
        path.name: pq.read_table(path).to_pylist() for path in sorted(directory.glob("*.parquet"))
    }


def check_row(row: dict[str, object]) -> None:
    """The properties every row has, from its own columns alone."""
    board = chess.Board(str(row["fen"]))
    move = chess.Move.from_uci(str(row["move_uci"]))
    assert board.is_valid(), row
    assert move in board.legal_moves, row
    assert board.san(move) == row["move_san"]
    assert index_to_move(int(row["policy_index"]), board) == move  # type: ignore[call-overload]
    assert move_to_index(move, board) == row["policy_index"]
    assert board.ply() == row["ply"]  # the side to move and the move number agree with ply
    mover_won = {"win": True, "loss": False}.get(str(row["result_side_to_move"]))
    if mover_won is None:
        assert row["result_side_to_move"] == "draw"
        assert row["result_white"] == "1/2-1/2"
    else:
        assert row["result_white"] == ("1-0" if mover_won == board.turn else "0-1")


def test_every_lichess_row_is_a_legal_move_in_the_games_colours(
    lichess: Path, exported: Path
) -> None:
    manifest = read_manifest(lichess)
    files = rows_of(exported)
    assert sorted(files) == sorted(file.name for file in plan_files(manifest))
    by_split: dict[str, int] = {}
    turns = set()
    for name, rows in files.items():
        split = name.split("-")[0]
        for row in rows:
            check_row(row)
            assert row["split"] == split
            assert int(row["mover_elo"]) >= 2000  # type: ignore[call-overload]
            turns.add(chess.Board(str(row["fen"])).turn)
        by_split[split] = by_split.get(split, 0) + len(rows)
    assert turns == {chess.WHITE, chess.BLACK}
    expected = {"train": "train", "validation": "val", "test": "test"}
    assert by_split == {
        name: manifest.splits[split].positions
        for name, split in expected.items()  # type: ignore[index]
    }


def test_the_files_group_shards_and_record_their_source(lichess: Path, exported: Path) -> None:
    manifest = read_manifest(lichess)
    train = [file for file in plan_files(manifest) if file.split == "train"]
    assert len(manifest.splits["train"].shards) == 5  # type: ignore[index]
    assert [len(file.shards) for file in train] == [SHARDS_PER_FILE, 1]
    first = exported / train[0].name
    metadata = pq.read_metadata(first)
    assert metadata.num_row_groups == SHARDS_PER_FILE  # one row group per shard
    schema = pq.read_schema(first)
    assert schema.names == [name for name, _, _ in COLUMNS]
    assert schema.metadata[b"chessnet.encoding_version"] == b"1"
    assert schema.metadata[b"chessnet.source"] == str(MINI_ZST).encode()


def test_an_export_is_reproducible_and_resumes(
    lichess: Path, exported: Path, tmp_path: Path
) -> None:
    lines: list[str] = []
    again = export_parquet(lichess, tmp_path, workers=1, verify=False, report=lines.append)
    for path in exported.glob("*.parquet"):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name
    (tmp_path / sorted(again.files)[0]).unlink()
    lines.clear()
    resumed = export_parquet(lichess, tmp_path, workers=1, verify=False, report=lines.append)
    assert resumed.complete
    assert f"{len(again.files) - 1} file(s) already complete; resuming" in lines
    assert any(line.startswith("writing 1 of") for line in lines)


def test_random_games_from_many_starts_decode_too(tmp_path: Path) -> None:
    """Castling, en passant, promotions and odd starts (helpers.positions.PLAYOUT_STARTS)."""
    shards = make_dataset(tmp_path / "shards", positions=1500, shard_size=400)
    result = export_parquet(shards, tmp_path / "out", workers=1, report=lambda line: None)
    assert result.complete
    rows = [row for file in rows_of(tmp_path / "out").values() for row in file]
    assert (
        len(rows)
        == read_manifest(shards).splits["train"].positions
        + read_manifest(  # type: ignore[index]
            shards
        )
        .splits["val"]
        .positions
    )  # type: ignore[index]
    for row in rows:
        check_row(row)


def test_a_record_with_an_illegal_move_is_refused() -> None:
    record = pack_position(chess.Board(), chess.Move.from_uci("e2e4"), 0)[0]
    record["move"] = move_to_index(chess.Move.from_uci("e2e5"), chess.Board())  # not legal
    with pytest.raises(ValueError, match="illegal in"):
        decode_record(record)


def test_shards_are_checked_against_the_manifest(lichess: Path, tmp_path: Path) -> None:
    import shutil

    copy = tmp_path / "shards"
    shutil.copytree(lichess, copy)
    first = sorted(copy.glob("train-*.npy"))[0]
    records = np.load(first)
    records["elo"][0] += 1
    np.save(first, records)
    with pytest.raises(ValueError, match=f"differ from the manifest: {first.name}"):
        export_parquet(copy, tmp_path / "out", workers=1, report=lambda line: None)
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        ({"max_wall_time": 0.001}, "the wall-time limit"),
        ({"stall_timeout": 0.001}, "no file finished"),
    ],
)
def test_a_run_stops_cleanly_at_its_limits(
    lichess: Path, tmp_path: Path, limits: dict[str, float], reason: str
) -> None:
    lines: list[str] = []
    result = export_parquet(lichess, tmp_path, workers=1, verify=False, report=lines.append,
                            **limits)  # type: ignore[arg-type]  # fmt: skip
    assert not result.complete
    assert result.stopped_because is not None
    assert result.stopped_because.startswith(reason)
    assert not list(tmp_path.glob("*.part"))  # nothing half-written is left
    assert any("run again to finish" in line for line in lines)


def test_the_records_and_rows_hold_no_names_or_urls() -> None:
    """Privacy: a record is numbers only, and no column can carry a name or a game URL."""
    assert all(PACKED_DTYPE[name].base.kind in "iu" for name in PACKED_DTYPE.names or ())
    for name, _, _ in COLUMNS:
        assert not any(word in name for word in ("name", "player", "url", "site", "game_id"))


def test_the_cli_exports(lichess: Path, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from chessnet.cli import app

    done = CliRunner().invoke(app, ["export-parquet", "--shards", str(lichess), "--out",
                                    str(tmp_path), "--workers", "1"])  # fmt: skip
    assert done.exit_code == 0, done.output
    assert "4 of 4 files" in done.output
    bad = CliRunner().invoke(app, ["export-parquet", "--shards", str(lichess), "--out",
                                   str(tmp_path), "--max-wall-time", "soon"])  # fmt: skip
    assert bad.exit_code != 0
    assert "not a duration" in bad.output
    manifest = json.loads((lichess / "manifest.json").read_text())
    assert manifest["encoding_version"] == 1
    assert load_shard(sorted(lichess.glob("val-*.npy"))[0]).dtype == PACKED_DTYPE


def test_one_file_is_written_in_process(lichess: Path, tmp_path: Path) -> None:
    """write_file is what the workers run; here it runs in the test's own process."""
    from chessnet.data.parquet import write_file
    from chessnet.data.shards import manifest_hash

    manifest = read_manifest(lichess)
    file = next(file for file in plan_files(manifest) if file.split == "validation")
    name, rows = write_file(file, lichess, tmp_path, (manifest, manifest_hash(lichess)))
    assert (name, rows) == (file.name, file.rows)
    table = pq.read_table(tmp_path / name)
    assert table.schema.metadata[b"chessnet.manifest_sha256"] == manifest_hash(lichess).encode()
    for row in table.to_pylist():
        check_row(row)
