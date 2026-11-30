# Architecture (fixture)

### Packed records

Training data is stored as fixed-size records, already in the mover's frame, so training
never calls python-chess (`encoding/packed.py`):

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

Records are little-endian and unaligned, 106 bytes each. `pack_into` refuses moves that are
not legal in the packed position, so a record can never be labelled with the move that led
to it. `batch_from_records` turns records into int64 tensors on the CPU (bitboards
reinterpreted bit for bit), and `unpack_batch_torch` expands them to `(N, 19, 8, 8)` planes
on the batch's device with vectorised bit operations. The result equals `encode_board`
bit for bit, which the tests check.

Measured on the development machine (4 CPU cores): `encode_board` about 20 µs per
position, `legal_mask` about 31 µs, `pack_into` about 17 µs including the legality check,
and batching plus unpacking about 230k positions/s on the CPU.
