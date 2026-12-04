/** The golden vectors written by scripts/export_golden_vectors.py (the Python reference). */
import { readFileSync } from "node:fs";
import { Position } from "../src/core/chess.ts";
import { INPUT_SIZE } from "../src/core/encoding.ts";

export interface GoldenPosition {
  name: string;
  fen: string;
  moves?: string[];
  /** python-chess's FEN after the moves, when it differs from `fen`. */
  final?: string;
  /** Each plane: a 64-bit mask in hex (bit i = cell i), or "=" and a constant's float32 bits. */
  planes: string[];
  /** [policy index, UCI] of every legal move, in python-chess's order. */
  legal: [number, string][];
  rules: {
    check: boolean;
    checkmate: boolean;
    stalemate: boolean;
    insufficient: boolean;
    fifty: boolean;
    repetition: boolean;
    claim: boolean;
    terminal: number | null;
  };
}

export interface GoldenOutput {
  name: string;
  /** Logits of the legal moves, in the order of `GoldenPosition.legal`. */
  policy: number[];
  wdl: [number, number, number];
  value: number;
  /** P(draw), from the WDL logits. */
  draw: number;
  safe?: string;
}

export interface GoldenSafeCase {
  name: string;
  fen: string;
  moves?: string[];
  priors: [string, number][];
  value: number;
  expected: string;
}

export interface GoldenSearchStep {
  /** Moves played on from the previous step's position before this search. */
  moves: string[];
  simulations: number;
  move: string;
  /** [UCI, visits] of every root move, in python-chess's order. */
  visits: [string, number][];
  value: number;
  move_value: number;
  /** Win, draw and loss chances of `value` and of `move_value`. */
  wdl: [number, number, number];
  move_wdl: [number, number, number];
  mate_in_one: boolean;
  pv: string[];
  playouts: number;
  nodes: number;
}

export interface GoldenSearch {
  name: string;
  stub: "uniform" | "hashed";
  batch: number;
  fen: string;
  moves?: string[];
  /** Searches with one tree, each continuing the game of the one before. */
  steps: GoldenSearchStep[];
}

function read<T>(name: string, key: string): T[] {
  const document = JSON.parse(readFileSync(new URL(`./golden/${name}`, import.meta.url), "utf8"));
  if (document.format !== 1 || document.encoding_version !== 1) throw new Error(`${name}: unexpected format`);
  return document[key] as T[];
}

export const positions = read<GoldenPosition>("positions.json", "positions");
export const tables = read<{ fen: string; moves: (string | null)[] }>("decode.json", "tables");
export const outputs = read<GoldenOutput>("network.json", "outputs");
export const safeCases = read<GoldenSafeCase>("safe.json", "cases");
export const searches = read<GoldenSearch>("search.json", "cases");

/** The position after the moves, with the game's history. */
export function play(fen: string, moves: readonly string[] = []): Position {
  const position = Position.fromFen(fen);
  for (const uci of moves) {
    const move = position.moveFromUci(uci);
    if (move === undefined) throw new Error(`${uci} is not legal in ${position.fen()}`);
    position.push(move);
  }
  return position;
}

/** The planes a golden entry describes. */
export function expectedPlanes(codes: readonly string[]): Float32Array {
  const planes = new Float32Array(INPUT_SIZE);
  codes.forEach((code, plane) => {
    if (code.startsWith("=")) {
      const value = new Float32Array(new Uint32Array([Number.parseInt(code.slice(1), 16)]).buffer)[0] as number;
      planes.fill(value, plane * 64, plane * 64 + 64);
      return;
    }
    const mask = BigInt(`0x${code}`);
    for (let cell = 0; cell < 64; cell++) {
      if ((mask >> BigInt(cell)) & 1n) planes[plane * 64 + cell] = 1;
    }
  });
  return planes;
}
