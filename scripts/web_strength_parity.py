"""The browser engine against the Python engine at equal playouts: a check for port bugs.

The TypeScript search with ONNX Runtime Web under Node (``web/scripts/uci.ts``, as a UCI
engine) plays chessnet's Python MCTS player over the evaluation's opening book, each
opening once with each colour. Both search the same number of playouts per move with 16
leaves per network call and the same network (the float32 export by default, so that only
the port differs). A port without bugs scores about 50%; the 95% interval must include it.
Since both engines are deterministic and the port follows Python's tie-breaking, most
openings should give the same game twice, move for move (``identical_pairs``).

    cd web && pnpm install && pnpm models && cd ..
    uv run python scripts/web_strength_parity.py [--games 40] [--simulations 100]

About 50 minutes on a 4-core laptop at the defaults. Results (JSON and PGN) go to
``runs/web-parity/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from chessnet.eval.arena import run_match, write_pgn
from chessnet.eval.elo import score_interval
from chessnet.eval.openings import load_openings
from chessnet.eval.players import PlayerSpec
from chessnet.eval.workers import Watchdog

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--model", choices=("fp32", "fp16"), default="fp32",
                        help="the browser engine's network (fp16 is the app's)")  # fmt: skip
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime Web's threads")
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO / "checkpoints" / "session2" / "base-best.pt",
        help="the Python engine's network (the released checkpoint, or its safetensors)",
    )
    parser.add_argument("--out", type=Path, default=REPO / "runs" / "web-parity")
    args = parser.parse_args()
    if not args.weights.is_file():
        sys.exit(f"no weights at {args.weights} (uv run chessnet download-weights)")

    web = PlayerSpec(
        name=f"chessnet-web ({args.model})",
        kind="uci",
        command=("node", str(REPO / "web" / "scripts" / "uci.ts"), "--model", args.model),
        nodes=args.simulations,
        options=(("Threads", args.threads), ("LeafBatch", 16)),
        timeout=120.0,
    )
    python = PlayerSpec(
        name="chessnet (Python)",
        kind="mcts",
        weights=str(args.weights),
        simulations=args.simulations,
        leaf_batch=16,
    )
    result = run_match(
        "web-vs-python", web, python, games=args.games, openings=load_openings(),
        watchdog=Watchdog(move_timeout=300.0, task_timeout=3600.0),
    )  # fmt: skip
    summary = result.summary()
    # Two deterministic engines that choose alike play the same game with either colour.
    games: dict[str, list[tuple[str, ...]]] = {}
    for record in result.records:
        games.setdefault(record.opening, []).append(record.moves)
    pairs = [pair for pair in games.values() if len(pair) == 2]
    summary["identical_pairs"] = sum(pair[0] == pair[1] for pair in pairs)
    summary["pairs"] = len(pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"web-{args.model}-vs-python-{args.simulations}"
    (args.out / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_pgn(result, args.out / f"{stem}.pgn")
    shown = ("games", "wins", "draws", "losses", "score", "identical_pairs", "pairs", "errors")
    print(json.dumps({key: summary[key] for key in shown}))
    stats = result.stats
    if stats.games == 0:
        sys.exit("no game finished")
    low, high = score_interval(stats.wins, stats.draws, stats.losses)
    print(f"score {stats.score:.3f}, 95% interval [{low:.3f}, {high:.3f}]")
    if not low <= 0.5 <= high:
        sys.exit("the interval excludes 50%: look for a port bug")


if __name__ == "__main__":
    main()
