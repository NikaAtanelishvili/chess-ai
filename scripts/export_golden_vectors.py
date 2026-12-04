"""Golden vectors for the TypeScript port of the encoding, the move index and the rules.

Writes ``web/test/golden/`` from the Python reference:

* ``positions.json``: about 500 positions (a FEN plus the moves played from it, so that
  repetitions count), each with its 19 input planes, its legal moves in python-chess's order
  with their policy indices, and what the rules say (check, mate, stalemate, draws, the
  search's terminal value). Curated positions cover castling, en passant (legal, pinned,
  resolving check), every promotion, the 218-move position, pieces on h8 (bit 63),
  halfmove clocks, insufficient material and repetitions; the rest come from seeded random
  games.
* ``decode.json``: the move of every one of the 4,672 policy indices in four positions.
* ``network.json``: the network's outputs (PyTorch, fp32) for every position: the logits of
  the legal moves, the WDL logits, the value, the probability of a draw, and the policy-safe
  move.
* ``safe.json``: policy-safe choices with made-up priors, where the rules matter.
* ``search.json``: searches with two stub evaluators that TypeScript reproduces exactly
  (uniform priors, value 0 and draw 1/2, where every tie falls to the order of the moves; and
  priors, values and draws from integer arithmetic on the planes and indices), at several
  batch sizes and budgets, some continuing a game so that the tree is reused: the visits of
  every root move, the move, the values, the win/draw/loss chances, the principal variation.

The TypeScript tests must match planes, indices, moves, rules and searches exactly, and the
network within the tolerance of the model variant they run. ``--check`` regenerates everything in
memory and fails if the committed files differ (floats within a small tolerance).

    uv run chessnet download-weights --source hf   # the weights, SHA-256 checked
    uv run python scripts/export_golden_vectors.py [--check]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np

from chessnet.encoding import ENCODING_VERSION
from chessnet.encoding.board import NUM_PLANES, encode_board
from chessnet.encoding.moves import POLICY_SIZE, index_to_move, move_to_index
from chessnet.engine.player import safe_policy_move
from chessnet.search.evaluator import Evaluation, legal_priors
from chessnet.search.mcts import MCTS, SearchConfig, SearchResult, terminal_value

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "web" / "test" / "golden"
WEIGHTS = REPO / "checkpoints" / "hf" / "chessnet-base" / "model.safetensors"
FORMAT = 1
RANDOM_GAMES = 120
RANDOM_PER_GAME = 4
SEED = 20261202
#: --check: committed floats may differ from regenerated ones by this much (other machines
#: compute the network's float32 outputs in a different order).
ATOL, RTOL = 2e-4, 1e-5

START = chess.STARTING_FEN
KNIGHTS_OUT_AND_BACK = ["g1f3", "g8f6", "f3g1", "f6g8"]
#: (name, FEN, moves played from it). Each one tests what its name says (checked below).
CURATED: list[tuple[str, str, list[str]]] = [
    ("start", START, []),
    ("ep square without a capture", START, ["e2e4"]),
    ("sicilian", START, ["e2e4", "c7c5", "g1f3"]),
    ("ep legal, white", START, ["e2e4", "a7a6", "e4e5", "d7d5"]),
    ("ep legal, black", START, ["g1f3", "d7d5", "f3g1", "d5d4", "e2e4"]),
    ("ep on the h-file", START, ["g2g4", "a7a6", "g4g5", "h7h5"]),
    ("ep on the a-file, black", START, ["h2h3", "b7b5", "h3h4", "b5b4", "a2a4"]),
    ("two ep captures", START, ["e2e4", "a7a6", "e4e5", "a6a5", "c2c4", "a5a4", "c4c5", "d7d5"]),
    ("ep pinned on the rank", "8/3p4/8/K3P2r/8/8/8/7k b - - 0 1", ["d7d5"]),
    ("ep pinned on a diagonal", "7b/3p4/8/4P3/8/2K5/8/7k b - - 0 1", ["d7d5"]),
    ("ep removes the checking pawn", "8/8/8/2k5/4p3/8/3P4/4K3 w - - 0 1", ["d2d4"]),
    ("castling, all rights", START,
     ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b1c3", "g8f6", "d2d3", "d7d6", "c1g5",
      "c8g4", "d1d2", "d8d7"]),
    ("castling, all rights, black to move", START,
     ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b1c3", "g8f6", "d2d3", "d7d6", "c1g5",
      "c8g4", "d1d2", "d8d7", "a2a3"]),
    ("castling right claimed without the rook", "r3k3/8/8/8/8/8/8/R3K2R w KQkq - 0 1", []),
    ("castling rights claimed without the king", "r3k2r/8/8/8/8/8/8/R2K3R b KQkq - 0 1", []),
    ("castling through an attacked square", "r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1", []),
    ("castling out of check", "r3k2r/8/8/8/8/8/4r3/R3K2R w KQkq - 0 1", []),
    ("castling blocked on the queenside", "r3k2r/8/8/8/8/8/8/RN2K2R w KQkq - 0 1", []),
    ("rights lost when the rook is taken", "r3k2r/8/8/8/8/8/6B1/R3K2R w KQkq - 0 1", ["g2a8"]),
    ("promotions, white", "r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1", []),
    ("promotions, black", "4k3/8/8/8/8/8/1p6/R1R1K3 b - - 0 1", []),
    ("promotion on h8", "6r1/7P/8/8/8/8/8/K5k1 w - - 0 1", []),
    ("promotion on a1", "K7/8/8/8/8/7k/p7/1R6 b - - 0 1", []),
    ("promotion with check", "7k/1P6/8/8/8/8/8/K7 w - - 0 1", []),
    ("promotions everywhere, black", "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", []),
    ("promotions everywhere, white", "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1", []),
    ("underpromotion played", "r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1", ["b7c8n"]),
    ("218 moves", "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1", []),
    ("corners, white to move", "7k/8/8/8/8/8/8/K6B w - - 0 1", []),
    ("corners, black in check", "7k/8/8/8/8/8/8/K6R b - - 0 1", []),
    ("queen on h8 checks a1", "7Q/8/8/8/8/8/8/k1K5 b - - 0 1", []),
    ("knights in the corners", "N6n/8/8/3k4/8/8/8/n2K3N w - - 0 1", []),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", []),
    ("kiwipete, black to move",
     "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1", []),
    ("perft 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", []),
    ("perft 4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", []),
    ("perft 4, mirrored", "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", []),
    ("perft 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", []),
    ("perft 6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", []),
    *[(f"halfmove clock {clock}", f"8/8/4k3/8/8/4K3/8/R7 w - - {clock} 80", [])
      for clock in (1, 50, 99, 100, 101, 150, 255, 256, 999)],
    ("halfmove clock 99, black to move", "8/8/4k3/8/8/4K3/8/R7 b - - 99 80", []),
    ("checkmate on the 100th halfmove", "R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 80", []),
    ("checkmate, white mated", "6k1/8/8/8/8/8/5PPP/r5K1 w - - 0 1", []),
    ("stalemate, black", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", []),
    ("stalemate, white", "8/8/8/8/8/6k1/5q2/7K w - - 0 1", []),
    ("double check", "4r1k1/8/8/4n3/8/8/8/4K3 b - - 0 1", ["e5d3"]),
    ("king against king", "8/8/4k3/8/8/4K3/8/8 w - - 0 1", []),
    ("king and knight against king", "8/8/4k3/8/8/4K3/8/6N1 w - - 0 1", []),
    ("king and bishop against king", "8/8/4k3/8/8/4K3/8/5B2 b - - 0 1", []),
    ("bishops on squares of one colour", "8/8/4k3/8/2b5/4K3/8/5B2 w - - 0 1", []),
    ("bishops on squares of both colours", "8/8/4k3/2b5/8/4K3/8/5B2 w - - 0 1", []),
    ("two bishops of one colour", "8/8/4k3/8/8/3BK3/8/5B2 w - - 0 1", []),
    ("knight against queen", "8/8/4k3/8/8/4K3/8/5N1q w - - 0 1", []),
    ("two knights", "8/8/4k3/8/8/4K3/8/5NN1 w - - 0 1", []),
    ("bishop against knight", "8/8/4k3/8/8/4K3/8/5Bn1 w - - 0 1", []),
    ("threefold repetition", START, KNIGHTS_OUT_AND_BACK * 2),
    ("threefold claimable by the next move", START, (KNIGHTS_OUT_AND_BACK * 2)[:-1]),
    ("repetitions count castling rights", START,
     ["e2e4", "e7e5", "e1e2", "e8e7", "e2e1", "e7e8", "e1e2", "e8e7", "e2e1", "e7e8", "e1e2",
      "e8e7"]),
    ("repetition with an ep square that cannot be taken", "8/3p4/8/K3P2r/8/8/8/7k b - - 0 1",
     ["d7d5", "a5a4", "h1h2", "a4a5", "h2h1", "a5a4", "h1h2", "a4a5", "h2h1"]),
    ("a legal ep square is part of the position", START,
     ["e2e4", "g8f6", "e4e5", "d7d5", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8", "f3g1",
      "g8f6"]),
]  # fmt: skip

#: Positions whose decoding table covers every policy index: White and Black to move, with
#: and without pawns that can promote.
DECODE = [
    START,
    "r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/1p6/R1R1K3 b - - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
]

#: (name, FEN, moves, the moves the priors rank first, value): policy-safe cases.
SAFE: list[tuple[str, str, list[str], list[str], float]] = [
    ("mate in one ranked low", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", [], ["a1a2", "g1f1"], 0.5),
    ("mate in one when worse", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", [], ["a1a2", "g1f1"], -0.5),
    ("the likelier of two mates", "6k1/5ppp/8/8/8/8/8/R2R2K1 w - - 0 1", [],
     ["g1f1", "d1d8", "a1a8"], 0.2),
    ("better: avoid stalemate", "7k/8/4Q3/8/8/8/8/6K1 w - - 0 1", [], ["e6f7", "e6e7"], 0.8),
    ("worse: stalemate is welcome", "7k/8/4Q3/8/8/8/8/6K1 w - - 0 1", [], ["e6f7", "e6e7"], -0.2),
    ("level: stalemate is welcome", "7k/8/4Q3/8/8/8/8/6K1 w - - 0 1", [], ["e6f7", "e6e7"], 0.0),
    ("better: avoid completing a threefold", START, (KNIGHTS_OUT_AND_BACK * 2)[:-1],
     ["f6g8", "e7e5"], 0.3),
    ("worse: complete the threefold", START, (KNIGHTS_OUT_AND_BACK * 2)[:-1], ["f6g8", "e7e5"],
     -0.3),
    ("better: avoid a threefold the reply completes", START, (KNIGHTS_OUT_AND_BACK * 2)[:-2],
     ["f3g1", "e2e4"], 0.4),
    # White's only move lets Black claim a threefold repetition.
    ("better: every move draws", "8/8/8/8/8/7p/4k2P/7K w - - 0 1",
     ["h1g1", "e2e3", "g1h1", "e3e2"] * 2, ["h1g1"], 0.9),
]  # fmt: skip


def board_of(fen: str, moves: list[str]) -> chess.Board:
    board = chess.Board(fen)
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"{uci} is not legal in {board.fen()}")
        board.push(move)
    return board


def random_positions(rng: random.Random) -> Iterator[tuple[str, str, list[str]]]:
    """Positions from seeded random games that favour captures and promotions, so that
    they also reach endgames, both colours to move."""
    for game in range(RANDOM_GAMES):
        board = chess.Board()
        length = rng.randrange(8, 220)
        plies = set(rng.sample(range(1, length + 1), min(RANDOM_PER_GAME, length)))
        for ply in range(1, length + 1):
            moves = list(board.legal_moves)
            if not moves:
                break
            promotions = [m for m in moves if m.promotion]
            captures = [m for m in moves if board.is_capture(m)]
            if promotions and rng.random() < 0.7:
                move = rng.choice(promotions)
            elif captures and rng.random() < 0.5:
                move = rng.choice(captures)
            else:
                move = rng.choice(moves)
            board.push(move)
            if ply in plies:
                yield f"random {game} ply {ply}", board.fen(), []


def plane_codes(planes: np.ndarray) -> list[str]:
    """Each plane as a 64-bit mask in hex (bit i = cell i), or "=" and the float32 bits of
    a constant plane."""
    codes = []
    for plane in planes.reshape(NUM_PLANES, 64):
        if np.isin(plane, (0.0, 1.0)).all():
            # Python ints: a numpy int64 would overflow at bit 63 (a piece on h8).
            codes.append(f"{sum(1 << int(i) for i in np.flatnonzero(plane)):016x}")
        else:
            assert (plane == plane[0]).all(), "a plane is neither binary nor constant"
            codes.append("=" + np.float32(plane[0]).view(np.uint32).item().to_bytes(4).hex())
    return codes


def rules_of(board: chess.Board) -> dict[str, Any]:
    return {
        "check": board.is_check(),
        "checkmate": board.is_checkmate(),
        "stalemate": board.is_stalemate(),
        "insufficient": board.is_insufficient_material(),
        "fifty": board.is_fifty_moves(),
        "repetition": board.is_repetition(3),
        "claim": board.can_claim_threefold_repetition(),
        "terminal": terminal_value(board),
    }


def check_curated(name: str, board: chess.Board) -> None:
    """The curated positions test what their names say."""
    # FENs may claim castling rights without the pieces: python-chess drops them, as must
    # the port. Other invalid positions are not compared (python-chess's play is undefined).
    status = board.status() & ~chess.STATUS_BAD_CASTLING_RIGHTS
    assert status == chess.STATUS_VALID, f"{name}: {board.status()!r}"
    legal_ep = board.has_legal_en_passant()
    expect = {
        "ep square without a capture": board.ep_square is not None and not legal_ep,
        "ep legal, white": legal_ep and board.turn == chess.WHITE,
        "ep legal, black": legal_ep and board.turn == chess.BLACK,
        "ep on the h-file": board.ep_square == chess.H6 and legal_ep,
        "ep on the a-file, black": board.ep_square == chess.A3 and legal_ep,
        "two ep captures": sum(board.is_en_passant(m) for m in board.legal_moves) == 2,
        "ep pinned on the rank": board.has_pseudo_legal_en_passant() and not legal_ep,
        "ep pinned on a diagonal": board.has_pseudo_legal_en_passant() and not legal_ep,
        "ep removes the checking pawn": board.is_check() and legal_ep,
        "castling right claimed without the rook": board.castling_xfen() == "KQq",
        "castling rights claimed without the king": board.castling_xfen() == "kq",
        "castling through an attacked square": not board.has_kingside_castling_rights(chess.WHITE)
        or chess.Move.from_uci("e1g1") not in board.legal_moves,
        "castling out of check": board.is_check(),
        "rights lost when the rook is taken": board.castling_xfen() == "KQk",
        "218 moves": board.legal_moves.count() == 218,
        "checkmate on the 100th halfmove": board.is_checkmate() and board.halfmove_clock == 100,
        "double check": len(board.checkers()) == 2,
        "threefold repetition": board.is_repetition(3),
        "threefold claimable by the next move": not board.is_repetition(3)
        and board.can_claim_threefold_repetition(),
        "repetitions count castling rights": board.is_repetition(3),
        "repetition with an ep square that cannot be taken": board.is_repetition(3),
        "a legal ep square is part of the position": not board.is_repetition(3)
        and board.can_claim_threefold_repetition(),
    }
    assert expect.get(name, True), f"{name} does not test what it says: {board.fen()}"


def positions() -> list[dict[str, Any]]:
    entries = []
    names: set[str] = set()
    for name, fen, moves in [*CURATED, *random_positions(random.Random(SEED))]:
        assert name not in names, name
        names.add(name)
        board = board_of(fen, moves)
        if not name.startswith("random"):
            check_curated(name, board)
        entry: dict[str, Any] = {"name": name, "fen": fen}
        if moves:
            entry["moves"] = moves
        if board.fen() != fen:
            entry["final"] = board.fen()
        entry["planes"] = plane_codes(encode_board(board))
        entry["legal"] = [[move_to_index(m, board), m.uci()] for m in board.legal_moves]
        entry["rules"] = rules_of(board)
        entries.append(entry)
    return entries


def decode_tables() -> list[dict[str, Any]]:
    tables = []
    for fen in DECODE:
        board = chess.Board(fen)
        table: list[str | None] = []
        for index in range(POLICY_SIZE):
            try:
                table.append(index_to_move(index, board).uci())
            except ValueError:
                table.append(None)
        tables.append({"fen": fen, "moves": table})
    return tables


def f32(value: float) -> float:
    """A float32 value, written with 9 significant digits (enough to read it back exactly)."""
    return float(f"{float(np.float32(value)):.9g}")


def network_outputs(weights: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    from chessnet.encoding.value import DRAW
    from chessnet.model.checkpoint import load_network
    from chessnet.model.resnet import scalar_value
    from chessnet.weights import HUB_MODELS, HUB_REVISION, sha256_of

    expected = HUB_MODELS["base"].files["model.safetensors"]
    if sha256_of(weights) != expected:
        raise SystemExit(f"{weights} is not chessnet-base's model.safetensors (SHA-256 differs)")
    torch.set_num_threads(1)
    network = load_network(weights).eval()
    boards = [board_of(entry["fen"], entry.get("moves", [])) for entry in entries]
    planes = torch.from_numpy(np.stack([encode_board(board) for board in boards]))
    with torch.inference_mode():
        output = network(planes)
    logits = output.policy.numpy()
    wdl = output.value.numpy()
    values = scalar_value(output.value).numpy()
    draws = torch.softmax(output.value, dim=-1)[..., DRAW].numpy()
    outputs = []
    for entry, board, row, w, v, d in zip(entries, boards, logits, wdl, values, draws,
                                          strict=True):  # fmt: skip
        moves = list(board.legal_moves)
        result: dict[str, Any] = {
            "name": entry["name"],
            "policy": [f32(row[move_to_index(m, board)]) for m in moves],
            "wdl": [f32(x) for x in w],
            "value": f32(v),
            "draw": f32(d),
        }
        if moves:
            # The priors from the logits as written, as the TypeScript test reads them.
            written = np.zeros(POLICY_SIZE, dtype=np.float32)
            for m, logit in zip(moves, result["policy"], strict=True):
                written[move_to_index(m, board)] = logit
            priors = legal_priors(written, board)
            result["safe"] = safe_policy_move(board, priors, value=result["value"]).uci()
        outputs.append(result)
    return {
        "model": {"repo": HUB_MODELS["base"].repo, "revision": HUB_REVISION,
                  "file": "model.safetensors", "sha256": expected, "runtime": "PyTorch, fp32"},
        "outputs": outputs,
    }  # fmt: skip


def safe_cases() -> list[dict[str, Any]]:
    cases = []
    for name, fen, moves, preferred, value in SAFE:
        board = board_of(fen, moves)
        assert board.is_valid(), f"{name}: {board.status()!r}"
        legal = list(board.legal_moves)
        first = [chess.Move.from_uci(uci) for uci in preferred]
        assert all(move in legal for move in first), name
        ranked = first + [move for move in legal if move not in first]
        # Distinct priors, falling with rank, in python-chess's order of the legal moves.
        weights = {move: 1.0 / (rank + 1) for rank, move in enumerate(ranked)}
        total = sum(weights.values())
        priors = {move: weights[move] / total for move in legal}
        chosen = safe_policy_move(board, priors, value=value)
        case: dict[str, Any] = {"name": name, "fen": fen}
        if moves:
            case["moves"] = moves
        case.update(priors=[[m.uci(), p] for m, p in priors.items()], value=value,
                    expected=chosen.uci())  # fmt: skip
        cases.append(case)
    assert {c["expected"] for c in cases if c["name"].startswith("better: every")} == {"h1g1"}
    return cases


class UniformStub:
    """Uniform priors, value 0 and draw 1/2: every tie in the search falls to the order of the
    moves."""

    def evaluate(self, boards: Sequence[chess.Board]) -> list[Evaluation]:
        evaluations = []
        for board in boards:
            moves = list(board.legal_moves)
            evaluations.append(Evaluation({move: 1 / len(moves) for move in moves}, 0.0, 0.5))
        return evaluations


#: The value of the pieces of planes 0-5 (and 6-11): pawn, knight, bishop, rook, queen, king.
STUB_PIECE_VALUES = (1, 3, 3, 5, 9, 0)


class HashedStub:
    """Priors, a value and a draw from integer arithmetic on the planes and the policy indices,
    so that TypeScript computes the same floats: a seed from the occupied cells of planes 0-16,
    prior weights ``1 + (37 * index + seed) % 101``, a value from the material balance and the
    seed, and a draw from the seed within what the value leaves (``draw <= 1 - |value|``, so
    that win and loss are not negative), each divided once."""

    def evaluate(self, boards: Sequence[chess.Board]) -> list[Evaluation]:
        evaluations = []
        for board in boards:
            planes = encode_board(board).reshape(NUM_PLANES, 64)
            occupied = np.flatnonzero(planes[:17])  # plane * 64 + cell
            seed = int((occupied + 1).sum()) % 1009
            balance = sum(
                value * (int(planes[k].sum()) - int(planes[k + 6].sum()))
                for k, value in enumerate(STUB_PIECE_VALUES)
            )
            moves = list(board.legal_moves)
            weights = [1 + (37 * move_to_index(move, board) + seed) % 101 for move in moves]
            total = sum(weights)
            priors = {move: weight / total for move, weight in zip(moves, weights, strict=True)}
            score = max(-190, min(190, 10 * balance + seed % 13 - 6))
            draw = (200 - abs(score)) * (seed % 5) / 800
            evaluations.append(Evaluation(priors, score / 200, draw))
        return evaluations


STUBS = {"uniform": UniformStub, "hashed": HashedStub}
MIDDLEGAME = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8"
ENDGAME = "8/5pk1/6p1/3R4/5P2/r5PP/5K2/8 b - - 0 41"
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
BACK_RANK = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
BACK_RANK_BLACK = "3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"
ALLOWS_MATE = "3r2k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
#: Black is four points down; after the shuffle, ...Qd8 repeats the position a third time.
LOSING = "3qk3/8/8/8/8/8/8/R3K1NR w - - 0 1"
SHUFFLE = ["g1f3", "d8d7", "f3g1", "d7d8", "g1f3", "d8d7", "f3g1"]
#: (name, stub, batch size, FEN, moves, steps): each step plays some moves on from the last
#: position (none for the first) and searches it with the same tree for some playouts.
SEARCHES: list[tuple[str, str, int, str, list[str], list[tuple[list[str], int]]]] = [
    ("start, one playout", "uniform", 16, START, [], [([], 1)]),
    ("start, two playouts", "hashed", 16, START, [], [([], 2)]),
    *[(f"start, batch {batch}", stub, batch, START, [], [([], 300)])
      for stub in ("uniform", "hashed") for batch in (1, 3, 16, 64)],
    *[(f"{name}, {stub}", stub, 16, fen, [], [([], 400)])
      for name, fen in (("middlegame", MIDDLEGAME), ("endgame", ENDGAME), ("kiwipete", KIWIPETE))
      for stub in ("uniform", "hashed")],
    ("kiwipete, black to move, batch 64", "hashed", 64, KIWIPETE.replace(" w ", " b "), [],
     [([], 800)]),
    ("mate in one, white", "uniform", 16, BACK_RANK, [], [([], 200)]),
    ("mate in one, black", "uniform", 1, BACK_RANK_BLACK, [], [([], 200)]),
    ("mate in one, hashed", "hashed", 8, BACK_RANK, [], [([], 200)]),
    ("avoid allowing mate", "uniform", 16, ALLOWS_MATE, [], [([], 1000)]),
    ("threefold from the game's moves", "hashed", 16, LOSING, SHUFFLE, [([], 400)]),
    ("threefold, uniform", "uniform", 4, LOSING, SHUFFLE, [([], 400)]),
    ("the same position without its history", "hashed", 16,
     "4k3/3q4/8/8/8/8/8/R3K1NR b - - 7 4", [], [([], 400)]),
    ("a root where a draw can be claimed", "uniform", 16, LOSING, [*SHUFFLE, "d7d8"],
     [([], 50)]),
    ("promotions", "hashed", 16, "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1", [], [([], 400)]),
    ("en passant", "hashed", 16, START, ["e2e4", "a7a6", "e4e5", "d7d5"], [([], 300)]),
    ("tree reuse over a game", "hashed", 16, START, [],
     [([], 300), (["e2e4", "e7e5"], 200), (["g1f3"], 100), (["b8c6", "f1b5"], 150)]),
    ("tree reuse, uniform", "uniform", 8, START, [], [([], 200), (["d2d4", "d7d5"], 200)]),
]  # fmt: skip


def result_of(result: SearchResult) -> dict[str, Any]:
    return {
        "move": result.move.uci(),
        "visits": [[move.uci(), count] for move, count in result.visits.items()],
        "value": result.value,
        "move_value": result.move_value,
        "wdl": list(result.wdl),
        "move_wdl": list(result.move_wdl),
        "mate_in_one": result.mate_in_one,
        "pv": [move.uci() for move in result.pv],
        "playouts": result.playouts,
        "nodes": result.nodes,
    }


def search_cases() -> list[dict[str, Any]]:
    cases = []
    for name, stub, batch, fen, moves, steps in SEARCHES:
        mcts = MCTS(STUBS[stub](), SearchConfig(batch_size=batch))
        board = board_of(fen, moves)
        results = []
        for played, simulations in steps:
            for uci in played:
                board.push(chess.Move.from_uci(uci))
            result = mcts.search(board, simulations=simulations)
            results.append({"moves": played, "simulations": simulations, **result_of(result)})
        case: dict[str, Any] = {"name": name, "stub": stub, "batch": batch, "fen": fen}
        if moves:
            case["moves"] = moves
        case["steps"] = results
        cases.append(case)
    return cases


def document(meta: dict[str, Any], key: str, items: list[Any]) -> str:
    """JSON with one item per line, so that a change shows as a readable diff."""
    head = json.dumps(meta, separators=(",", ":"))[:-1]
    lines = ",\n".join(json.dumps(item, separators=(",", ":")) for item in items)
    return f'{head},"{key}":[\n{lines}\n]}}\n'


def build(weights: Path) -> dict[str, str]:
    entries = positions()
    meta = {"format": FORMAT, "generator": "scripts/export_golden_vectors.py",
            "encoding_version": ENCODING_VERSION}  # fmt: skip
    network = network_outputs(weights, entries)
    network_meta = {**meta, "model": network["model"]}
    return {
        "positions.json": document(meta, "positions", entries),
        "decode.json": document(meta, "tables", decode_tables()),
        "network.json": document(network_meta, "outputs", network["outputs"]),
        "safe.json": document(meta, "cases", safe_cases()),
        "search.json": document(meta, "cases", search_cases()),
    }


def differences(old: Any, new: Any, path: str = "") -> Iterator[str]:
    if isinstance(old, float) or isinstance(new, float):
        if not (isinstance(old, int | float) and isinstance(new, int | float)) or not math.isclose(
            old, new, rel_tol=RTOL, abs_tol=ATOL
        ):
            yield f"{path}: {old!r} != {new!r}"
    elif isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys()):
            if key not in old or key not in new:
                yield f"{path}/{key}: only in the {'new' if key in new else 'committed'} file"
            else:
                yield from differences(old[key], new[key], f"{path}/{key}")
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            yield f"{path}: {len(old)} items != {len(new)}"
        for index, (a, b) in enumerate(zip(old, new, strict=False)):
            yield from differences(a, b, f"{path}/{index}")
    elif old != new:
        yield f"{path}: {old!r} != {new!r}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--weights",
        type=Path,
        default=WEIGHTS,
        help="chessnet-base's model.safetensors (download-weights --source hf)",
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--check", action="store_true", help="fail if the committed files differ from new ones"
    )
    args = parser.parse_args()
    files = build(args.weights)
    if args.check:
        stale = []
        for name, text in files.items():
            path = args.out / name
            if not path.is_file():
                stale.append(f"{name}: missing")
                continue
            found = list(differences(json.loads(path.read_text()), json.loads(text), name))
            more = [f"{name}: ... {len(found) - 10} more"] if len(found) > 10 else []
            stale += found[:10] + more
        if stale:
            command = "uv run python scripts/export_golden_vectors.py"
            print(f"The golden vectors are stale; regenerate them with `{command}`:", *stale,
                  sep="\n  ")  # fmt: skip
            sys.exit(1)
        print(f"golden vectors up to date ({', '.join(files)})")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.out / name).write_text(text, encoding="utf-8")
        print(f"{args.out / name}: {len(text.encode()) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
