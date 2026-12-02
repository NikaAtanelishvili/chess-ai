/**
 * Perft: the number of move sequences of each length from a position, against published
 * counts (chessprogramming.org, "Perft Results"). The engine's move generation is chess.js's
 * internals (through src/core/chess.ts); a chess.js upgrade that breaks them fails here.
 */
import { describe, expect, test } from "vitest";
import { type Position, START_FEN } from "../src/core/chess.ts";
import { play } from "./golden.ts";

function perft(position: Position, depth: number): number {
  const moves = position.legalMoves();
  if (depth === 1) return moves.length;
  let nodes = 0;
  for (const move of moves) {
    position.push(move);
    nodes += perft(position, depth - 1);
    position.pop();
  }
  return nodes;
}

// [name, FEN, counts at depth 1, 2, ...]; deep enough to cover the special moves, quick in CI.
const PUBLISHED: [string, string, number[]][] = [
  ["initial position", START_FEN, [20, 400, 8_902, 197_281]],
  // Castling, en passant and promotions in the middlegame.
  ["Kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", [48, 2_039, 97_862]],
  // En passant with discovered checks along the rank, in an endgame.
  ["position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", [14, 191, 2_812, 43_238, 674_624]],
  // Promotions, captures and castling rights; and the same position with colours swapped.
  ["position 4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", [6, 264, 9_467, 422_333]],
  [
    "position 4, mirrored",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    [6, 264, 9_467, 422_333],
  ],
  // A promotion with check and a castling right next to it.
  ["position 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", [44, 1_486, 62_379]],
  ["position 6", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", [46, 2_079, 89_890]],
];

describe("perft matches the published counts", () => {
  for (const [name, fen, counts] of PUBLISHED) {
    test(name, () => {
      const position = play(fen);
      expect(counts.map((_, depth) => perft(position, depth + 1))).toEqual(counts);
      expect(position.fen()).toBe(play(fen).fen()); // every move was taken back
    });
  }
});
