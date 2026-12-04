/**
 * The port against the Python reference (test/golden/, written by
 * scripts/export_golden_vectors.py): planes bit for bit, policy indices, moves and rules
 * exactly.
 */
import { describe, expect, test } from "vitest";
import { Position } from "../src/core/chess.ts";
import { encode, INPUT_SIZE } from "../src/core/encoding.ts";
import { indexToMove, moveIndices, POLICY_SIZE } from "../src/core/moves.ts";
import { safePolicyMove, terminalValue } from "../src/core/rules.ts";
import { drawProbability, legalPriors, scalarValue } from "../src/core/value.ts";
import { expectedPlanes, outputs, play, positions, safeCases, tables } from "./golden.ts";

const uciOf = (move: { from: number; to: number; promotion?: string | undefined }) =>
  String.fromCharCode(97 + (move.from & 7), 49 + (move.from >> 3), 97 + (move.to & 7), 49 + (move.to >> 3)) +
  (move.promotion ?? "");

test("the golden vectors cover what they should", () => {
  expect(positions.length).toBeGreaterThanOrEqual(500);
  const turns = new Set(positions.map((entry) => (entry.final ?? entry.fen).split(" ")[1]));
  expect(turns).toEqual(new Set(["w", "b"]));
  const moves = positions.flatMap((entry) => entry.legal.map(([, uci]) => uci));
  for (const promotion of ["q", "r", "b", "n"]) {
    expect(moves.some((uci) => uci.length === 5 && uci.endsWith(promotion) && uci[3] === "8")).toBe(true);
    expect(moves.some((uci) => uci.length === 5 && uci.endsWith(promotion) && uci[3] === "1")).toBe(true);
  }
  expect(positions.some((entry) => entry.legal.length === 218)).toBe(true);
  expect(positions.some((entry) => entry.planes[16] !== "0000000000000000")).toBe(true); // en passant
  expect(outputs.map((output) => output.name)).toEqual(positions.map((entry) => entry.name));
});

describe("each position", () => {
  test.each(positions.map((entry) => [entry.name, entry] as const))("%s", (_, entry) => {
    const position = play(entry.fen, entry.moves);
    expect(position.fen()).toBe(entry.final ?? entry.fen);

    // Planes: bit for bit.
    const planes = encode(position);
    const expected = expectedPlanes(entry.planes);
    const got = new Uint32Array(planes.buffer);
    const want = new Uint32Array(expected.buffer);
    const wrong = got.findIndex((bits, cell) => bits !== want[cell]);
    expect(wrong === -1 ? "" : `plane ${Math.floor(wrong / 64)}, cell ${wrong % 64}`).toBe("");
    expect(planes.length).toBe(INPUT_SIZE);

    // Legal moves and their policy indices, in both directions.
    const moves = position.legalMoves();
    const indices = moveIndices(position, moves);
    const pairs = moves.map((move, i) => [indices[i], move.uci] as [number, string]);
    expect(pairs).toEqual(entry.legal); // in python-chess's order, which the search's ties follow
    for (const [index, uci] of entry.legal) expect(uciOf(indexToMove(index, position))).toBe(uci);

    // The rules.
    expect({
      check: position.isCheck(),
      checkmate: position.isCheckmate(),
      stalemate: position.isStalemate(),
      insufficient: position.isInsufficientMaterial(),
      fifty: position.isFiftyMoves(),
      repetition: position.isRepetition(3),
      claim: position.canClaimThreefoldRepetition(),
      terminal: terminalValue(position),
    }).toEqual(entry.rules);
    expect(position.fen()).toBe(entry.final ?? entry.fen); // the rules restored the position
  });
});

describe("every policy index decodes as in Python", () => {
  test.each(tables.map((table) => [table.fen, table] as const))("%s", (fen, table) => {
    const position = Position.fromFen(fen);
    const decoded = Array.from({ length: POLICY_SIZE }, (_, index) => {
      try {
        return uciOf(indexToMove(index, position));
      } catch {
        return null;
      }
    });
    expect(decoded).toEqual(table.moves);
  });
});

describe("the network's outputs as the search reads them", () => {
  test("values and policy-safe moves from Python's logits", () => {
    let safeChecked = 0;
    positions.forEach((entry, i) => {
      const output = outputs[i];
      if (output === undefined) throw new Error(`no output for ${entry.name}`);
      expect(Math.abs(scalarValue(output.wdl) - output.value)).toBeLessThan(1e-6);
      expect(Math.abs(drawProbability(output.wdl) - output.draw)).toBeLessThan(1e-6);
      if (output.safe === undefined) {
        expect(entry.legal).toEqual([]);
        return;
      }
      const position = play(entry.fen, entry.moves);
      const logits = new Float32Array(POLICY_SIZE);
      entry.legal.forEach(([index], k) => {
        logits[index] = output.policy[k] as number;
      });
      const moves = position.legalMoves();
      const priors = legalPriors(logits, moveIndices(position, moves));
      expect(Math.abs(priors.reduce((sum, prior) => sum + prior, 0) - 1)).toBeLessThan(1e-12);
      expect(safePolicyMove(position, moves, priors, output.value).uci).toBe(output.safe);
      safeChecked++;
    });
    expect(safeChecked).toBeGreaterThan(500);
  });
});

describe("policy-safe moves where the rules matter", () => {
  test.each(safeCases.map((entry) => [entry.name, entry] as const))("%s", (_, entry) => {
    const position = play(entry.fen, entry.moves);
    const moves = position.legalMoves();
    const prior = new Map(entry.priors);
    const priors = moves.map((move) => prior.get(move.uci) as number);
    expect(priors.every((p) => p !== undefined)).toBe(true);
    const fen = position.fen();
    expect(safePolicyMove(position, moves, priors, entry.value).uci).toBe(entry.expected);
    expect(position.fen()).toBe(fen);
  });
});
