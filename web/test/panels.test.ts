/** The panels' helpers: the engine tiles, the presets' marks, captures, the line, review. */
import { describe, expect, test } from "vitest";
import { captures, formatBalance } from "../src/app/captured.ts";
import { numberedLine } from "../src/app/line.ts";
import { fenAfter, lastMoveAt } from "../src/app/review.ts";
import { meterLevel, recommendedPreset, SLOW_SECONDS, searchTiles, shortSeconds } from "../src/app/strength.ts";
import { type Piece, Position, START_FEN } from "../src/core/chess.ts";

const piecesOf = (fen: string): Piece[] => {
  const pieces: Piece[] = [];
  Position.fromFen(fen).forEachPiece((_, piece) => pieces.push(piece));
  return pieces;
};

describe("the engine tiles", () => {
  test("speed counts the network only; the move tile has time, playouts and cache hits", () => {
    expect(searchTiles({ playouts: 412, evaluated: 336, seconds: 0.71, evaluatedPerSecond: 480.4 })).toEqual({
      speed: "480",
      speedUnit: "positions/s (network)",
      seconds: "0.7 s",
      detail: "412 playouts · 76 from memory",
    });
  });

  test("too few new positions give no speed; no search says so", () => {
    expect(searchTiles({ playouts: 40, evaluated: 3, seconds: 0.05, evaluatedPerSecond: 60 })).toMatchObject({
      speed: "–",
      speedUnit: "too few new positions to measure",
      seconds: "50 ms",
      detail: "40 playouts · 37 from memory",
    });
    expect(searchTiles({ playouts: 0, evaluated: 1, seconds: 0.02, evaluatedPerSecond: 50 })).toEqual({
      speed: "–",
      speedUnit: "no search this move",
      seconds: "20 ms",
      detail: "no search: the network's first choice",
    });
  });
});

describe("the presets' marks", () => {
  test("short times", () => {
    expect(shortSeconds(0)).toBe("instant");
    expect(shortSeconds(0.04)).toBe("<0.1 s");
    expect(shortSeconds(1.44)).toBe("~1.4 s");
    expect(shortSeconds(2)).toBe("~2 s");
    expect(shortSeconds(16.4)).toBe("~16 s");
    expect(SLOW_SECONDS).toBe(5);
  });

  test("the best preset is the strongest at full playouts, else Normal", () => {
    expect(recommendedPreset(625)).toBe("max"); // 1600 in 2.6 s
    expect(recommendedPreset(500)).toBe("strong"); // 800 in 1.6 s; 1600 would take 3.2 s
    expect(recommendedPreset(420)).toBe("strong"); // 800 in 1.9 s
    expect(recommendedPreset(380)).toBe("normal"); // Normal itself scaled down
    expect(recommendedPreset(103)).toBe("normal"); // a slow processor: every preset scaled down
  });

  test("the meter grows with the playouts", () => {
    expect([0, 100, 400, 800, 1600].map(meterLevel)).toEqual([1, 2, 3, 4, 5]);
  });
});

describe("captures", () => {
  test("the start: nothing taken, level", () => {
    expect(captures(piecesOf(START_FEN), "w")).toEqual({ byPlayer: [], balance: 0 });
    expect(formatBalance(0)).toBe("=");
  });

  test("the player's captures, strongest first, and the balance from the player's side", () => {
    // White has taken a black knight and two pawns; Black has taken a white bishop.
    const fen = "r1bqkb1r/ppp2ppp/8/8/8/8/PPPPPPPP/RN1QKBNR w KQkq - 0 1";
    expect(captures(piecesOf(fen), "w")).toEqual({ byPlayer: ["bn", "bn", "bp", "bp"], balance: 5 });
    expect(captures(piecesOf(fen), "b")).toEqual({ byPlayer: ["wb"], balance: -5 });
    expect(formatBalance(5)).toBe("+5");
    expect(formatBalance(-7)).toBe("−7");
  });

  test("a promoted piece counts for its value", () => {
    const fen = "4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"; // a queen from a promotion, no other pieces
    expect(captures(piecesOf(fen), "w").balance).toBe(9);
    expect(captures(piecesOf(fen), "w").byPlayer).toHaveLength(15); // every black piece but the king
  });
});

describe("the expected line", () => {
  test("numbers from the side to move", () => {
    expect(numberedLine(["Qd6", "Nh4", "Rad8", "Nhf5"], 14, "b")).toEqual([
      { number: "14…", san: "Qd6" },
      { number: "15.", san: "Nh4" },
      { san: "Rad8" },
      { number: "16.", san: "Nhf5" },
    ]);
    expect(numberedLine(["e4", "e5", "Nf3"], 1, "w")).toEqual([
      { number: "1.", san: "e4" },
      { san: "e5" },
      { number: "2.", san: "Nf3" },
    ]);
    expect(numberedLine([], 1, "w")).toEqual([]);
  });
});

describe("review", () => {
  test("the position after any move, and that move's squares", () => {
    const moves = ["e2e4", "e7e5", "g1f3"];
    expect(fenAfter(START_FEN, moves, 0)).toBe(START_FEN);
    expect(fenAfter(START_FEN, moves, 1)).toBe("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    expect(fenAfter(START_FEN, moves, 3)).toMatch(/^rnbqkbnr\/pppp1ppp\/8\/4p3\/4P3\/5N2\/PPPP1PPP\/RNBQKB1R b /);
    expect(lastMoveAt(moves, 0)).toBeUndefined();
    expect(lastMoveAt(moves, 2)).toEqual({ from: "e7", to: "e5" });
  });

  test("a ply outside the game, or an illegal move, is an error", () => {
    expect(() => fenAfter(START_FEN, ["e2e4"], 2)).toThrow(RangeError);
    expect(() => fenAfter(START_FEN, ["e2e4"], -1)).toThrow(RangeError);
    expect(() => fenAfter(START_FEN, ["e2e5"], 1)).toThrow("illegal move e2e5");
  });
});
