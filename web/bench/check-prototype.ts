import { readFileSync } from "node:fs";
import { Chess } from "chess.js";
import { encode, moveIndex, PLANES } from "../src/bench/prototype.ts";
const cases = JSON.parse(readFileSync(process.argv[2] as string, "utf8"));
let planeErrors = 0, moveErrors = 0, moves = 0;
const out = new Float32Array(PLANES * 64);
for (const c of cases) {
  const game = new Chess(c.fen);
  const legal = game.moves({ verbose: true });
  encode(game, legal, out, 0);
  for (let i = 0; i < out.length; i++) {
    const want = c.planes[i] ?? 0;
    if (Math.abs((out[i] as number) - want) > 1e-6) { planeErrors++; if (planeErrors < 4) console.log("plane", c.fen, i, out[i], want); }
  }
  const black = game.turn() === "b";
  for (const move of legal) {
    moves++;
    const uci = move.from + move.to + (move.promotion ?? "");
    if (moveIndex(move, black) !== c.moves[uci]) { moveErrors++; if (moveErrors < 4) console.log("move", c.fen, uci, moveIndex(move, black), c.moves[uci]); }
  }
  if (legal.length !== Object.keys(c.moves).length) console.log("legal move count differs", c.fen);
}
console.log(`${cases.length} positions: ${planeErrors} plane values differ; ${moves} legal moves, ${moveErrors} indices differ`);

// The fast rules (chess.js internals) must encode the same planes and indices.
import { fastRules } from "../src/bench/prototype.ts";
const algebraic = (square: number) => "abcdefgh"[square & 15] + String(8 - (square >> 4));
let fastPlaneErrors = 0, fastMoveErrors = 0, fastMoves = 0;
for (const c of cases) {
  const rules = fastRules(c.fen);
  const legal = rules.legal() as { from: number; to: number; promotion?: string }[];
  const indices = rules.encode(legal as never, out, 0);
  for (let i = 0; i < out.length; i++) if (Math.abs((out[i] as number) - (c.planes[i] ?? 0)) > 1e-6) fastPlaneErrors++;
  legal.forEach((move, i) => {
    fastMoves++;
    if (indices[i] !== c.moves[algebraic(move.from) + algebraic(move.to) + (move.promotion ?? "")]) fastMoveErrors++;
  });
  if (legal.length !== Object.keys(c.moves).length) console.log("fast: legal move count differs", c.fen);
}
console.log(`fast rules: ${fastPlaneErrors} plane values differ; ${fastMoves} legal moves, ${fastMoveErrors} indices differ`);
