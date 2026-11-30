"""The dataset as Parquet: one row per position, in plain columns that any tool can read.

The packed shards (:mod:`chessnet.encoding.packed`) store each position as the side to move
sees it, mirrored when Black is to move, because that is what training needs. The Parquet
export undoes the mirroring, so a row reads like the game it comes from. Each record's
``ply`` is python-chess's ``Board.ply()``, which counts from the fullmove number and the
side to move, so an odd ply means Black was to move and ``ply // 2 + 1`` is the fullmove
number. Every move is checked to be legal in its position before it is written.

Each output file holds :data:`SHARDS_PER_FILE` shards of one split, one row group per
shard, compressed with zstd (level :data:`ZSTD_LEVEL`), written to a temporary name and
renamed when complete. Writing the same shards again gives the same bytes, and complete
files are skipped, so an export can be resumed. Files are written by worker processes,
the largest first; the run reports progress at a fixed interval, stops cleanly at a
wall-time limit, and gives up on workers that finish no file for too long.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import chess

from chessnet.data.shards import Manifest, Split, load_shard, manifest_hash, read_manifest
from chessnet.encoding import ENCODING_VERSION
from chessnet.encoding.moves import index_to_move
from chessnet.encoding.packed import PackedRecords, unpack_board

if TYPE_CHECKING:
    import pyarrow as pa

#: Split names in the Parquet files and on the Hub (the shards call validation "val").
SPLIT_NAMES: Final = {Split.TRAIN: "train", Split.VAL: "validation", Split.TEST: "test"}
#: The result for the side to move, indexed by a record's ``wdl`` (0 win, 1 draw, 2 loss).
RESULTS: Final = ("win", "draw", "loss")
#: Shards per file: four shards of 1,000,000 positions give files of about 120 MB.
SHARDS_PER_FILE: Final = 4
#: The columns: name, Arrow type and meaning (the dataset card shows this table).
COLUMNS: Final = (
    ("fen", "string", "the position before the move, in its original colours and with the "
     "real side to move (FEN; an en-passant square only when the capture is legal)"),
    ("move_uci", "string", "the move played from the position, in UCI notation"),
    ("move_san", "string", "the same move in SAN"),
    ("result_side_to_move", "string", "the game's result for the side to move: win, draw or "
     "loss"),
    ("result_white", "string", "the game's result: 1-0, 1/2-1/2 or 0-1"),
    ("ply", "int32", "half-moves played before the position"),
    ("mover_elo", "int32", "the Lichess rating of the player to move"),
    ("policy_index", "int32", "the move's index in chessnet's 4,672-way policy (encoding "
     f"version {ENCODING_VERSION}, chessnet/encoding/moves.py)"),
    ("split", "string", "train, validation or test; games are split by a hash of their URL, "
     "so a game's positions are all in one split"),
)  # fmt: skip
#: zstd level: 13% smaller than the default for 4% more time (higher levels gain little more).
ZSTD_LEVEL: Final = 9
_CHUNK: Final = 200_000  # records decoded before they become Arrow arrays (bounds memory)

Row = tuple[str, str, str, str, str, int, int, int]
Report = Callable[[str], None]


def decode_record(record: Any) -> Row:
    """One record as a row (all but ``split``), in the game's own colours.

    Raises:
        ValueError: if the record's move is not legal in its position.
    """
    view = unpack_board(record)
    ply = int(record["ply"])
    board = view.mirror() if ply % 2 else view  # an odd ply: Black was to move
    board.halfmove_clock = int(record["halfmove"])
    board.fullmove_number = ply // 2 + 1
    index = int(record["move"])
    move = index_to_move(index, board)
    if not board.is_legal(move):
        raise ValueError(f"policy index {index} decodes to {move.uci()}, illegal in {board.fen()}")
    wdl = int(record["wdl"])
    white_won = (wdl == 0) == (board.turn == chess.WHITE)
    white = "1/2-1/2" if wdl == 1 else "1-0" if white_won else "0-1"
    san = board.san(move)
    return board.fen(), move.uci(), san, RESULTS[wdl], white, ply, int(record["elo"]), index


def schema(manifest: Manifest | None = None, manifest_sha256: str | None = None) -> pa.Schema:
    """The Arrow schema of the Parquet files, with where the rows come from as metadata."""
    import pyarrow as pa

    types = {"string": pa.string(), "int32": pa.int32()}
    metadata = {"chessnet.encoding_version": str(ENCODING_VERSION)}
    if manifest is not None:
        metadata["chessnet.source"] = manifest.source.location
    if manifest_sha256 is not None:
        metadata["chessnet.manifest_sha256"] = manifest_sha256
    return pa.schema([(name, types[kind]) for name, kind, _ in COLUMNS], metadata=metadata)


def records_table(records: PackedRecords, split: str, table_schema: pa.Schema) -> pa.Table:
    """The rows of ``records``, decoded in chunks so that Python objects stay bounded."""
    import pyarrow as pa

    chunks = []
    for start in range(0, len(records), _CHUNK):
        rows = [decode_record(record) for record in records[start : start + _CHUNK]]
        columns: list[Sequence[object]] = [list(column) for column in zip(*rows, strict=True)]
        columns.append([split] * len(rows))
        arrays = [pa.array(values, kind)
                  for values, kind in zip(columns, table_schema.types, strict=True)]  # fmt: skip
        chunks.append(pa.Table.from_arrays(arrays, schema=table_schema))
        _advance(len(rows))
    return pa.concat_tables(chunks) if chunks else table_schema.empty_table()


@dataclass(frozen=True)
class ParquetFile:
    """One output file: its split, name, the shards it holds and their positions."""

    split: str
    name: str
    shards: tuple[str, ...]
    rows: int


def plan_files(manifest: Manifest) -> list[ParquetFile]:
    """The files of an export, largest first (the small ones fill the end of the run)."""
    files = []
    for split, info in manifest.splits.items():
        name = SPLIT_NAMES[split]
        groups = [info.shards[i : i + SHARDS_PER_FILE]
                  for i in range(0, len(info.shards), SHARDS_PER_FILE)]  # fmt: skip
        for index, group in enumerate(groups):
            files.append(ParquetFile(
                split=name,
                name=f"{name}-{index:05d}-of-{len(groups):05d}.parquet",
                shards=tuple(shard.file for shard in group),
                rows=sum(shard.positions for shard in group),
            ))  # fmt: skip
    return sorted(files, key=lambda file: (-file.rows, file.name))


# Progress shared by the worker processes: positions written so far.
_progress: Any = None


def _init_worker(progress: Any) -> None:
    global _progress
    _progress = progress


def _advance(rows: int) -> None:
    if _progress is not None:
        with _progress.get_lock():
            _progress.value += rows


def write_file(
    file: ParquetFile, shards: Path, out: Path, metadata: tuple[Manifest | None, str | None]
) -> tuple[str, int]:
    """Write one Parquet file (one row group per shard); returns its name and row count."""
    import pyarrow.parquet as pq

    table_schema = schema(*metadata)
    target = out / file.name
    partial = target.with_name(target.name + ".part")
    rows = 0
    with pq.ParquetWriter(partial, table_schema, compression="zstd",
                          compression_level=ZSTD_LEVEL) as writer:  # fmt: skip
        for shard in file.shards:
            table = records_table(load_shard(shards / shard), file.split, table_schema)
            writer.write_table(table, row_group_size=max(len(table), 1))
            rows += len(table)
    os.replace(partial, target)
    return file.name, rows


def _write_task(task: tuple[ParquetFile, Path, Path, tuple[Manifest, str]]) -> tuple[str, int]:
    return write_file(*task)


def complete_rows(path: Path) -> int | None:
    """The row count of a finished Parquet file, or None if there is none."""
    if not path.is_file():
        return None
    import pyarrow.parquet as pq

    try:
        return int(pq.read_metadata(path).num_rows)
    except (OSError, ValueError):
        return None


def verify_shards(directory: Path, manifest: Manifest, report: Report = print) -> None:
    """Check every shard's SHA-256 against the manifest.

    Raises:
        ValueError: naming the shards that are missing or differ.
    """
    shards = [shard for info in manifest.splits.values() for shard in info.shards]

    def digest(name: str) -> str | None:
        path = directory / name
        if not path.is_file():
            return None
        sha = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 22), b""):
                sha.update(block)
        return sha.hexdigest()

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        digests = list(pool.map(digest, [shard.file for shard in shards]))
    wrong = [shard.file for shard, found in zip(shards, digests, strict=True)
             if found != shard.sha256]  # fmt: skip
    if wrong:
        raise ValueError(f"{len(wrong)} shard(s) are missing or differ from the manifest: "
                         f"{', '.join(wrong[:5])}")  # fmt: skip
    report(f"{len(shards)} shards match the manifest's SHA-256 "
           f"({time.monotonic() - started:.0f} s)")  # fmt: skip


@dataclass
class ExportResult:
    """What an export wrote, and why it stopped early if it did."""

    files: dict[str, int] = field(default_factory=dict)  # name: rows
    planned: int = 0
    stopped_because: str | None = None
    seconds: float = 0.0

    @property
    def complete(self) -> bool:
        return self.stopped_because is None and len(self.files) == self.planned


def _heartbeat(
    every: float, progress: Any, total: int, result: ExportResult, stop: threading.Event,
    report: Report,
) -> None:  # fmt: skip
    started, first = time.monotonic(), progress.value
    while not stop.wait(every):
        done = progress.value
        rate = (done - first) / max(time.monotonic() - started, 1e-9)
        left = f", about {(total - done) / rate / 60:.0f} min left" if rate > 0 else ""
        report(f"heartbeat: {len(result.files)}/{result.planned} files, {done:,}/{total:,} "
               f"positions, {rate:,.0f}/s{left}")  # fmt: skip


def export_parquet(
    shards: Path,
    out: Path,
    *,
    workers: int | None = None,
    verify: bool = True,
    max_wall_time: float | None = None,
    heartbeat: float = 60.0,
    stall_timeout: float = 1800.0,
    report: Report = print,
) -> ExportResult:
    """Write the dataset in ``shards`` as Parquet files into ``out``.

    Shards are checked against the manifest first (unless ``verify`` is false). Files that
    are already complete are kept. The run stops cleanly when ``max_wall_time`` seconds have
    passed, or when no file has finished for ``stall_timeout`` seconds, and then reports why
    in :attr:`ExportResult.stopped_because`; unfinished files are removed.
    """
    started = time.monotonic()
    deadline = started + max_wall_time if max_wall_time else None
    manifest = read_manifest(shards)
    if verify:
        verify_shards(shards, manifest, report)
    files = plan_files(manifest)
    out.mkdir(parents=True, exist_ok=True)
    result = ExportResult(planned=len(files))
    for file in files:
        rows = complete_rows(out / file.name)
        if rows == file.rows:
            result.files[file.name] = rows
    if result.files:
        report(f"{len(result.files)} file(s) already complete; resuming")
    todo = [file for file in files if file.name not in result.files]
    total = sum(file.rows for file in files)
    metadata = (manifest, manifest_hash(shards))
    context = multiprocessing.get_context("spawn")
    progress = context.Value("q", sum(result.files.values()))
    count = max(1, min(workers or os.cpu_count() or 1, len(todo) or 1))
    report(f"writing {len(todo)} of {len(files)} file(s), {total:,} positions, "
           f"{count} worker(s)")  # fmt: skip
    stop = threading.Event()
    beat = threading.Thread(target=_heartbeat, daemon=True,
                            args=(heartbeat, progress, total, result, stop, report))  # fmt: skip
    pool = context.Pool(count, initializer=_init_worker, initargs=(progress,))
    try:
        beat.start()
        written: Any = pool.imap_unordered(  # its next() takes a timeout
            _write_task, [(file, shards, out, metadata) for file in todo]
        )
        expected = {file.name: file.rows for file in todo}
        while len(result.files) < len(files):
            wait = stall_timeout
            if deadline is not None:
                wait = min(wait, deadline - time.monotonic())
            try:
                name, rows = written.next(timeout=max(wait, 0.001))
            except multiprocessing.TimeoutError:
                limited = deadline is not None and time.monotonic() >= deadline
                result.stopped_because = (
                    "the wall-time limit" if limited
                    else f"no file finished for {stall_timeout:.0f} s"
                )  # fmt: skip
                break
            if rows != expected[name]:
                raise ValueError(f"{name} has {rows:,} rows, the manifest {expected[name]:,}")
            result.files[name] = rows
            report(f"{name}: {rows:,} positions ({len(result.files)}/{len(files)})")
    finally:
        stop.set()
        pool.terminate()
        pool.join()
        for partial in out.glob("*.parquet.part"):
            partial.unlink()
    result.seconds = time.monotonic() - started
    if result.stopped_because:
        report(f"stopped at {result.stopped_because}: {len(result.files)} of {len(files)} "
               "files are complete; run again to finish")  # fmt: skip
    return result
