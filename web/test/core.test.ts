/** The core's own behaviour, beyond what the golden vectors compare with Python. */
import { readFileSync } from "node:fs";
import type { Chess } from "chess.js";
import { describe, expect, test } from "vitest";
import { assertInternals, Position, parseSquare, START_FEN, squareName } from "../src/core/chess.ts";
import { encode } from "../src/core/encoding.ts";
import { indexToMove, legalMask, moveIndices, moveToIndex, NUM_VALID_INDICES, POLICY_SIZE } from "../src/core/moves.ts";
import { safePolicyMove, terminalValue } from "../src/core/rules.ts";
import { legalPriors, scalarValue } from "../src/core/value.ts";
import { play } from "./golden.ts";

describe("the chess.js adapter", () => {
  test("chess.js is pinned to 1.4.0, whose internals the adapter uses", () => {
    const pinned = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
    const installed = JSON.parse(
      readFileSync(new URL("../node_modules/chess.js/package.json", import.meta.url), "utf8"),
    );
    expect(pinned.dependencies["chess.js"]).toBe("1.4.0");
    expect(installed.version).toBe("1.4.0");
    expect(() => assertInternals()).not.toThrow();
    expect(() => assertInternals({} as Chess)).toThrow(/chess.js has changed: _moves, _makeMove/);
  });

  test("FEN fields left out default as in python-chess", () => {
    expect(Position.fromFen("8/8/4k3/8/8/4K3/8/R7").fen()).toBe("8/8/4k3/8/8/4K3/8/R7 w - - 0 1");
    expect(Position.fromFen("8/8/4k3/8/8/4K3/8/R7 b").fen()).toBe("8/8/4k3/8/8/4K3/8/R7 b - - 0 1");
    expect(Position.fromFen().fen()).toBe(START_FEN);
  });

  test("invalid FENs are refused", () => {
    expect(() => Position.fromFen("8/8/8/8/8/8/8/8 w - - 0 1")).toThrow(/king/);
    expect(() => Position.fromFen("7k/8/8/8/8/8/8/K6R w - - 0 1")).toThrow(/side not to move is in check/);
  });

  test("an en-passant square with no pawn behind it is dropped (python-chess would take a phantom pawn)", () => {
    const position = Position.fromFen("4k3/8/8/4P3/8/8/8/4K3 w - d6 0 1");
    expect(position.fen()).toBe("4k3/8/8/4P3/8/8/8/4K3 w - - 0 1");
    expect(position.epSquare()).toBeUndefined();
    expect(position.legalMoves().map((move) => move.uci)).not.toContain("e5d6");
    expect(position.pieceAt(parseSquare("d5"))).toBeUndefined();
  });

  test.each([
    ["a knight, not a pawn, in front", "4k3/8/8/3nP3/8/8/8/4K3 w - d6 0 1"],
    ["the mover's own pawn in front", "4k3/8/8/3PP3/8/8/8/4K3 w - d6 0 1"],
    ["the square itself taken", "4k3/8/3n4/3pP3/8/8/8/4K3 w - d6 0 1"],
    ["the pawn's start square taken", "4k3/3n4/8/3pP3/8/8/8/4K3 w - d6 0 1"],
    ["Black to move, no pawn", "4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1"],
  ])("an en-passant square is dropped: %s", (_, fen) => {
    const position = Position.fromFen(fen);
    expect(position.fen().split(" ")[3]).toBe("-");
    expect(position.legalMoves().some((move) => move.enPassant)).toBe(false);
  });

  test("an en-passant square whose capture is illegal is dropped, a legal one kept", () => {
    expect(Position.fromFen("8/8/8/K2pP2r/8/8/8/7k w - d6 0 2").fen()).toBe("8/8/8/K2pP2r/8/8/8/7k w - - 0 2");
    const legal = Position.fromFen("rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3");
    expect(legal.epSquare()).toBe(parseSquare("d6"));
    expect(legal.legalMoves().find((move) => move.uci === "e5d6")?.enPassant).toBe(true);
    const black = Position.fromFen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3");
    expect(black.epSquare()).toBe(parseSquare("e3"));
  });

  test("castling rights without the king and rook in place are dropped", () => {
    expect(Position.fromFen("r3k3/8/8/8/8/8/8/R3K2R w KQkq - 0 1").castlingRights()).toEqual({
      whiteKingside: true,
      whiteQueenside: true,
      blackKingside: false,
      blackQueenside: true,
    });
    expect(Position.fromFen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1").fen()).toBe("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  });

  test("moves, history and copies", () => {
    const position = play(START_FEN, ["e2e4", "e7e5", "g1f3"]);
    expect(position.initialFen).toBe(START_FEN);
    expect(position.moves.map((move) => move.uci)).toEqual(["e2e4", "e7e5", "g1f3"]);
    expect([position.ply, position.fullmoveNumber, position.halfmoveClock, position.turn]).toEqual([3, 2, 1, "b"]);
    const copy = position.clone();
    expect(copy.fen()).toBe(position.fen());
    expect(copy.key()).toBe(position.key());
    copy.push(copy.moveFromUci("b8c6") as NonNullable<ReturnType<Position["moveFromUci"]>>);
    expect(position.ply).toBe(3);
    expect(position.pop().uci).toBe("g1f3");
    expect(position.moveFromUci("e1e2")?.uci).toBe("e1e2");
    expect(position.moveFromUci("e1e3")).toBeUndefined();
    expect(() => Position.fromFen().pop()).toThrow(/no move to take back/);
  });

  test("a copy keeps the history that repetitions count", () => {
    const shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"];
    const position = play(START_FEN, [...shuffle, ...shuffle]);
    expect(position.isRepetition(3)).toBe(true);
    expect(position.clone().isRepetition(3)).toBe(true);
    expect(position.clone().isRepetition(4)).toBe(false);
  });

  test("move properties and notation", () => {
    const position = play("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1");
    const move = (uci: string) => position.moveFromUci(uci) as NonNullable<ReturnType<Position["moveFromUci"]>>;
    expect([move("e1g1").castling, move("e1c1").castling, move("e1f1").castling]).toEqual([true, true, false]);
    expect([move("e5d6").enPassant, move("e5d6").capture, move("a1a8").capture, move("e5e6").capture]).toEqual([
      true,
      true,
      true,
      false,
    ]);
    expect([position.san(move("e1g1")), position.san(move("e5d6")), position.san(move("a1a8"))]).toEqual([
      "O-O",
      "exd6",
      "Rxa8+",
    ]);
    expect(
      play("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").san(play("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").legalMoves()[0] as never),
    ).toMatch(/^[RK]/);
    expect(squareName(0) + squareName(63)).toBe("a1h8");
    expect(parseSquare("h8")).toBe(63);
    expect(() => parseSquare("i9")).toThrow(/not a square/);
    expect(() => parseSquare("a10")).toThrow(/not a square/);
  });
});

describe("the policy index", () => {
  test("1,858 indices decode to a move on the board", () => {
    const position = Position.fromFen();
    let valid = 0;
    for (let index = 0; index < POLICY_SIZE; index++) {
      try {
        indexToMove(index, position);
        valid++;
      } catch (error) {
        expect(String(error)).toMatch(/does not encode an on-board move/);
      }
    }
    expect(valid).toBe(NUM_VALID_INDICES);
  });

  test("indices out of range are refused", () => {
    const position = Position.fromFen();
    for (const index of [-1, POLICY_SIZE, 1.5, Number.NaN]) {
      expect(() => indexToMove(index, position)).toThrow(/out of range/);
    }
  });

  test("moves that cannot be represented are refused, as in Python", () => {
    const e2 = parseSquare("e2");
    expect(() => moveToIndex({ from: e2, to: parseSquare("e4"), promotion: "q" }, "w")).toThrow(/not a step onto/);
    const b7 = parseSquare("b7");
    expect(() => moveToIndex({ from: b7, to: parseSquare("b8"), promotion: "k" }, "w")).toThrow(/piece is not/);
    expect(() => moveToIndex({ from: parseSquare("a1"), to: parseSquare("d2") }, "w")).toThrow(/not representable/);
    expect(moveToIndex({ from: b7, to: parseSquare("b8"), promotion: "q" }, "w")).toBe(
      moveToIndex({ from: b7, to: parseSquare("b8") }, "w"),
    );
  });

  test("the legal mask marks exactly the legal moves", () => {
    const position = Position.fromFen();
    const mask = legalMask(position);
    expect(mask.reduce((sum, bit) => sum + bit, 0)).toBe(20);
    for (const index of moveIndices(position)) expect(mask[index]).toBe(1);
    expect(legalMask(Position.fromFen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")).every((bit) => bit === 0)).toBe(true);
    expect(encode(position).length).toBe(19 * 64);
  });
});

describe("values, priors and rules", () => {
  test("the value is P(win) - P(loss)", () => {
    expect(scalarValue([0, 0, 0])).toBeCloseTo(0, 12);
    expect(scalarValue([100, 0, 0])).toBeCloseTo(1, 12);
    expect(scalarValue([0, 0, 100])).toBeCloseTo(-1, 12);
    expect(scalarValue([9, 1, 2, 3], 1)).toBeCloseTo(
      (Math.E ** 1 - Math.E ** 3) / (Math.E + Math.E ** 2 + Math.E ** 3),
      12,
    );
  });

  test("priors are a softmax over the given moves only", () => {
    const logits = new Float32Array(POLICY_SIZE);
    logits[3] = Math.log(3);
    logits[7] = 0;
    const priors = legalPriors(logits, [3, 7]);
    expect(priors[0]).toBeCloseTo(0.75, 7); // log(3) in float32
    expect(priors[1]).toBeCloseTo(0.25, 7);
    expect(legalPriors(logits, []).length).toBe(0);
  });

  test("terminal values and the policy-safe move's arguments", () => {
    expect(terminalValue(Position.fromFen())).toBeNull();
    expect(terminalValue(Position.fromFen("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1"))).toBe(-1);
    const position = Position.fromFen();
    expect(() => safePolicyMove(position, [], [], 0)).toThrow(/at least one move/);
    expect(() => safePolicyMove(position, position.legalMoves(), [1], 0)).toThrow(/a prior for each/);
    const moves = position.legalMoves();
    const equal = moves.map(() => 1 / moves.length);
    expect(safePolicyMove(position, moves, equal, 0.5)).toBe(moves[0]); // ties keep the order
  });
});
