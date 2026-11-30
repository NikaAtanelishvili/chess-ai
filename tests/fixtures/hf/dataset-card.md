---
license: cc0-1.0
pretty_name: chessnet Lichess 2000+ positions
tags:
- chess
- lichess
- games
size_categories:
- 10M<n<100M
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*.parquet
  - split: validation
    path: data/validation-*.parquet
  - split: test
    path: data/test-*.parquet
---

# chessnet Lichess 2000+ positions

78,692,049 chess positions from 1,000,000 rated standard games played on [Lichess](https://lichess.org) in October 2026 between players rated 2000 or more. Each position is labelled with the move played from it and the game's result. They trained the networks of [chessnet](https://github.com/NikaAtanelishvili/chess-ai), an AlphaZero-style chess engine: [chessnet-base](https://huggingface.co/nikaata007/chessnet-base) and [chessnet-wide](https://huggingface.co/nikaata007/chessnet-wide).

Two formats of the same positions:

- `data/`: Parquet files with readable columns (FEN, the move in UCI and SAN, the result, the ply, the mover's rating), for any tool;
- `shards/`: the packed records chessnet trains on (NumPy files of 106-byte records) with their `manifest.json`.

## Source and licence

The [Lichess open database](https://database.lichess.org/), the October 2026 dump of standard rated games (`lichess_db_standard_rated_2026-10.pgn.zst`), released by Lichess under CC0. This dataset is released under [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) too. Please credit the source anyway: "Data from the Lichess open database (https://database.lichess.org/)."

The records hold no player names and no game URLs: only the position, the move, the result, the ply and the mover's rating.

## Which games

A game was kept if both players were rated 2000 or more, its base time was at least 180 s (no bullet), it ended by `Normal` or `Time forfeit`, it lasted at least 20 plies, and it started from the standard position with a decided or drawn result. The source is a rated-games dump (lichess_db_standard_rated_*), so every game is rated and the Event header is not checked. Rated Swiss games, whose Event reads e.g. 'Blitz swiss ...' without 'Rated', are kept; casual games in another source would be too.

The run read 5.18 GB of the compressed dump and scanned 15,800,813 games, of which 1,014,144 passed the header checks and 1,000,000 were kept, stopping at 1,000,000 games. Rejected: elo 9,013,617, time control 5,726,173, termination 45,146, too short 13,651, result 1,733.

Games are split by a hash of their URL (BLAKE2b, mod 100: 0-97 train, 98 validation, 99 test), so all positions of a game are in one split:

| Split | Games | Positions |
|-------|------:|----------:|
| train | 979,935 | 77,107,653 |
| validation | 9,983 | 785,383 |
| test | 10,082 | 799,013 |

## Parquet (`data/`)

One row per position, in the order of the shards (which are shuffled within each split):

| Column | Type | Content |
|--------|------|---------|
| `fen` | string | the position before the move, in its original colours and with the real side to move (FEN; an en-passant square only when the capture is legal) |
| `move_uci` | string | the move played from the position, in UCI notation |
| `move_san` | string | the same move in SAN |
| `result_side_to_move` | string | the game's result for the side to move: win, draw or loss |
| `result_white` | string | the game's result: 1-0, 1/2-1/2 or 0-1 |
| `ply` | int32 | half-moves played before the position |
| `mover_elo` | int32 | the Lichess rating of the player to move |
| `policy_index` | int32 | the move's index in chessnet's 4,672-way policy (encoding version 1, chessnet/encoding/moves.py) |
| `split` | string | train, validation or test; games are split by a hash of their URL, so a game's positions are all in one split |

The records store each position as the side to move sees it; the export turns them back into the game's colours and checks that every move is legal in its position. The halfmove clock in the FEN is clipped at 255, as in the records.

```python
from datasets import load_dataset

rows = load_dataset(
    "nikaata007/chessnet-lichess-2000plus", split="validation", streaming=True, revision="v1"
)
for row in rows.take(3):
    print(row["fen"], row["move_san"], row["result_side_to_move"])
```

## Packed shards (`shards/`)

`train-00000.npy` and so on: NumPy arrays of 106-byte records, little-endian and unaligned, with the position already from the side to move's view (encoding version 1; when Black is to move the board is mirrored). `manifest.json` records the source, the filters, the counts and each shard's SHA-256.

| Field | Type | Content |
|-------|------|---------|
| `bb` | 12 x `<u8` | Bitboards: mover's P, N, B, R, Q, K, then the opponent's |
| `castle` | `u1` | Bits 0-3: mover O-O, mover O-O-O, opponent O-O, opponent O-O-O |
| `ep` | `i1` | En-passant target square if a legal capture exists, else -1 |
| `halfmove` | `u1` | Halfmove clock, clipped to 255 |
| `move` | `<u2` | Policy index of the move played **from** this position |
| `wdl` | `u1` | Outcome for the mover (0 win, 1 draw, 2 loss) |
| `ply` | `<u2` | Half-moves since the game start, from the original board |
| `elo` | `<u2` | Mover's rating, 0 if unknown |

They take about 8.3 GB. With chessnet, which reads them directly:

```python
from huggingface_hub import snapshot_download

path = snapshot_download(
    "nikaata007/chessnet-lichess-2000plus", repo_type="dataset", revision="v1", allow_patterns=["shards/*"]
)
```

then `chessnet train --data <path>/shards ...`; chessnet refuses records of another encoding version.

## How it was built

- Shards: `chessnet preprocess` (chessnet 0.1.0, commit `873a1af`) streamed the dump and wrote them in 0.92 h on 2026-11-24, with seed 20261125 for the shuffling.
- Parquet: `chessnet export-parquet --shards shards --out data` (commit `0123456`).

The code is at <https://github.com/NikaAtanelishvili/chess-ai>.

## Uses and limitations

- Learning to predict human moves and game results (as chessnet does), studying how strong online players play, opening statistics.
- Online play of Lichess players rated 2000 or more, at time controls of 180 s or longer, from one month: not all players, not over-the-board chess, and Lichess ratings are not FIDE ratings.
- Results are what happened in the game, time forfeits included, not an evaluation of the position.
- Positions are not deduplicated: every game contributes its opening moves, so common openings appear many times.

## Citation

```bibtex
@misc{chessnet_lichess_2000plus,
  author = {Test Author},
  title = {chessnet Lichess 2000+ positions},
  year = {2026},
  howpublished = {\url{https://huggingface.co/datasets/nikaata007/chessnet-lichess-2000plus}},
  note = {Positions from the Lichess open database, https://database.lichess.org/},
}
```
