"""The Hugging Face dataset card, written from recorded values only.

Its sources: the dataset's ``manifest.json`` (source, filters, counts, how and when the
shards were built), ``docs/ARCHITECTURE.md`` (the packed record layout, checked against the
code's record type), the Parquet export's column table (:data:`chessnet.data.parquet.COLUMNS`),
``LICENSE`` (the author) and, when given, the Parquet files themselves, whose row counts
must equal the manifest's. A missing value stops the card with
:class:`~chessnet.hf.card.CardError`.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Final

from chessnet.data.parquet import COLUMNS, SPLIT_NAMES, complete_rows
from chessnet.data.shards import Manifest
from chessnet.encoding.packed import PACKED_DTYPE, RECORD_SIZE
from chessnet.hf.card import Card, CardError, _author, _read, _section, _table
from chessnet.weights import GITHUB_REPOSITORY, HUB_DATASET, HUB_DATASET_REVISION, HUB_MODELS

TAG: Final = HUB_DATASET_REVISION
#: The Hub's size categories, by their upper bound.
SIZE_CATEGORIES: Final = (
    (1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"),
    (1_000_000, "100K<n<1M"), (10_000_000, "1M<n<10M"), (100_000_000, "10M<n<100M"),
    (1_000_000_000, "100M<n<1B"),
)  # fmt: skip
_ARCHITECTURE: Final = "docs/ARCHITECTURE.md"


def size_category(rows: int) -> str:
    return next((name for bound, name in SIZE_CATEGORIES if rows < bound), "n>1B")


def _record_layout(repository: Path) -> str:
    """ARCHITECTURE.md's table of the packed record, checked against the record type."""
    section = _section(_read(repository, _ARCHITECTURE), "### Packed records", _ARCHITECTURE)
    _, rows = _table(section, "packed record fields", _ARCHITECTURE)
    names = [re.sub(r"[`\s]", "", row[0]) for row in rows]
    if names != list(PACKED_DTYPE.names or ()):
        raise CardError(f"{_ARCHITECTURE} describes the fields {names}, the code has "
                        f"{list(PACKED_DTYPE.names or ())}")  # fmt: skip
    lines = section.strip().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    return "\n".join(lines[start:end])


def _parquet_files(parquet: Path, manifest: Manifest) -> dict[str, list[tuple[str, int, int]]]:
    """Each split's Parquet files as (name, rows, bytes); the rows must equal the manifest's."""
    found: dict[str, list[tuple[str, int, int]]] = {}
    for split, info in manifest.splits.items():
        name = SPLIT_NAMES[split]
        files = sorted(parquet.glob(f"{name}-*.parquet"))
        counts = [(file.name, complete_rows(file) or 0, file.stat().st_size) for file in files]
        rows = sum(count for _, count, _ in counts)
        if rows != info.positions:
            raise CardError(f"the {name} Parquet files hold {rows:,} rows, the manifest "
                            f"{info.positions:,}")  # fmt: skip
        found[name] = counts
    return found


def _front_matter(rows: int) -> list[str]:
    lines = [
        "---",
        "license: cc0-1.0",
        "pretty_name: chessnet Lichess 2000+ positions",
        "tags:",
        "- chess",
        "- lichess",
        "- games",
        "size_categories:",
        f"- {size_category(rows)}",
        "configs:",
        "- config_name: default",
        "  data_files:",
    ]
    for name in SPLIT_NAMES.values():
        lines += [f"  - split: {name}", f"    path: data/{name}-*.parquet"]
    return [*lines, "---", ""]


def dataset_card(
    manifest: Manifest,
    *,
    repository: Path = Path(),
    parquet: Path | None = None,
    built_with: str | None = None,
) -> Card:
    """The dataset card for the dataset described by ``manifest``.

    ``parquet`` is the export's directory (its files are counted and listed); ``built_with``
    the commit or tag of the code that exported them.
    """
    location = manifest.source.location
    month = re.search(r"(\d{4})-(\d{2})\.pgn", location)
    if not month:
        raise CardError("the source month is not recorded in the manifest")
    when = date(int(month.group(1)), int(month.group(2)), 1).strftime("%B %Y")
    dump = location.rsplit("/", 1)[-1]
    splits = {SPLIT_NAMES[split]: info for split, info in manifest.splits.items()}
    rows = sum(info.positions for info in splits.values())
    games = manifest.games
    filters = manifest.config.filters
    files = _parquet_files(parquet, manifest) if parquet is not None else None
    if manifest.git_commit is None:
        raise CardError("the commit that built the shards is not recorded in the manifest")
    if not manifest.assumptions:
        raise CardError("the manifest records no assumptions about its source")
    base, wide = (HUB_MODELS[name].repo for name in ("base", "wide"))
    lines = _front_matter(rows)
    lines += [
        "# chessnet Lichess 2000+ positions",
        "",
        f"{rows:,} chess positions from {games.kept:,} rated standard games played on "
        f"[Lichess](https://lichess.org) in {when} between players rated "
        f"{filters.min_elo} or more. Each position is labelled with the move played from it "
        "and the game's result. They trained the networks of "
        f"[chessnet]({GITHUB_REPOSITORY}), an AlphaZero-style chess engine: "
        f"[{base.split('/')[1]}](https://huggingface.co/{base}) and "
        f"[{wide.split('/')[1]}](https://huggingface.co/{wide}).",
        "",
        "Two formats of the same positions:",
        "",
        "- `data/`: Parquet files with readable columns (FEN, the move in UCI and SAN, the "
        "result, the ply, the mover's rating), for any tool;",
        "- `shards/`: the packed records chessnet trains on (NumPy files of "
        f"{RECORD_SIZE}-byte records) with their `manifest.json`.",
        "",
        "## Source and licence",
        "",
        f"The [Lichess open database](https://database.lichess.org/), the {when} dump of "
        f"standard rated games (`{dump}`), released by Lichess under CC0. This dataset is "
        "released under [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) too. "
        "Please credit the source anyway: \"Data from the Lichess open database "
        "(https://database.lichess.org/).\"",
        "",
        "The records hold no player names and no game URLs: only the position, the move, "
        "the result, the ply and the mover's rating.",
        "",
        "## Which games",
        "",
        f"A game was kept if both players were rated {filters.min_elo} or more, its base time "
        f"was at least {filters.min_base_time} s (no bullet), it ended by "
        + " or ".join(f"`{t}`" for t in filters.terminations)
        + f", it lasted at least {filters.min_plies} plies, and it started from the standard "
        f"position with a decided or drawn result. {manifest.assumptions[0]}",
        "",
        f"The run read {manifest.source.bytes_read / 1e9:.2f} GB of the compressed dump and "
        f"scanned {games.scanned:,} games, of which {games.passed_header_filter:,} passed the "
        f"header checks and {games.kept:,} were kept"
        + (f", stopping at {manifest.config.max_games:,} games"
           if manifest.source.stopped_because == "max_games" and manifest.config.max_games
           else ", reading the whole dump")
        + ". Rejected: "
        + ", ".join(f"{reason.replace('_', ' ')} {count:,}"
                    for reason, count in sorted(games.rejected.items(), key=lambda i: -i[1]))
        + ".",
        "",
        "Games are split by a hash of their URL (BLAKE2b, mod 100: 0-97 train, 98 validation, "
        "99 test), so all positions of a game are in one split:",
        "",
    ]  # fmt: skip
    header = "| Split | Games | Positions |"
    rule = "|-------|------:|----------:|"
    if files is not None:
        header, rule = header + " Parquet files |", rule + "--------------:|"
    lines += [header, rule]
    for name, info in splits.items():
        row = f"| {name} | {info.games:,} | {info.positions:,} |"
        if files is not None:
            row += f" {len(files[name])} ({sum(size for *_, size in files[name]) / 1e6:,.0f} MB) |"
        lines.append(row)
    lines += [
        "",
        "## Parquet (`data/`)",
        "",
        "One row per position, in the order of the shards (which are shuffled within each "
        "split):",
        "",
        "| Column | Type | Content |",
        "|--------|------|---------|",
        *(f"| `{name}` | {kind} | {meaning} |" for name, kind, meaning in COLUMNS),
        "",
        "The records store each position as the side to move sees it; the export turns them "
        "back into the game's colours and checks that every move is legal in its position. "
        "The halfmove clock in the FEN is clipped at 255, as in the records.",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        "rows = load_dataset(",
        f'    "{HUB_DATASET}", split="validation", streaming=True, revision="{TAG}"',
        ")",
        "for row in rows.take(3):",
        '    print(row["fen"], row["move_san"], row["result_side_to_move"])',
        "```",
        "",
        "## Packed shards (`shards/`)",
        "",
        f"`train-00000.npy` and so on: NumPy arrays of {RECORD_SIZE}-byte records, "
        "little-endian and unaligned, with the position already from the side to move's "
        f"view (encoding version {manifest.encoding_version}; when Black is to move the board "
        "is mirrored). `manifest.json` records the source, the filters, the counts and each "
        "shard's SHA-256.",
        "",
        _record_layout(repository),
        "",
        f"They take about {rows * RECORD_SIZE / 1e9:.1f} GB. With chessnet, which reads "
        "them directly:",
        "",
        "```python",
        "from huggingface_hub import snapshot_download",
        "",
        "path = snapshot_download(",
        f'    "{HUB_DATASET}", repo_type="dataset", revision="{TAG}", allow_patterns=["shards/*"]',
        ")",
        "```",
        "",
        "then `chessnet train --data <path>/shards ...`; chessnet refuses records of another "
        "encoding version.",
        "",
        "## How it was built",
        "",
        f"- Shards: `chessnet preprocess` (chessnet {manifest.chessnet_version}, commit "
        f"`{manifest.git_commit[:7]}`) streamed the dump and wrote them in "
        f"{manifest.elapsed_seconds / 3600:.2f} h on {manifest.created_at[:10]}, with seed "
        f"{manifest.config.seed} for the shuffling.",
    ]  # fmt: skip
    export = "- Parquet: `chessnet export-parquet --shards shards --out data`"
    lines.append(export + (f" (commit `{built_with[:7]}`)." if built_with else "."))
    lines += [
        "",
        f"The code is at <{GITHUB_REPOSITORY}>.",
        "",
        "## Uses and limitations",
        "",
        "- Learning to predict human moves and game results (as chessnet does), studying "
        "how strong online players play, opening statistics.",
        f"- Online play of Lichess players rated {filters.min_elo} or more, at time controls "
        f"of {filters.min_base_time} s or longer, from one month: not all players, not over-"
        "the-board chess, and Lichess ratings are not FIDE ratings.",
        "- Results are what happened in the game, time forfeits included, not an evaluation "
        "of the position.",
        "- Positions are not deduplicated: every game contributes its opening moves, so "
        "common openings appear many times.",
        "",
        "## Citation",
        "",
        "```bibtex",
        "@misc{chessnet_lichess_2000plus,",
        f"  author = {{{_author(repository)}}},",
        "  title = {chessnet Lichess 2000+ positions},",
        f"  year = {{{manifest.created_at[:4]}}},",
        f"  howpublished = {{\\url{{https://huggingface.co/datasets/{HUB_DATASET}}}}},",
        "  note = {Positions from the Lichess open database, https://database.lichess.org/},",
        "}",
        "```",
    ]
    return Card(text="\n".join(lines) + "\n", not_recorded=(), files={})
