/**
 * The search's memory: bytes of JavaScript heap per playout in the worker's engine (the TS
 * search tree), the evaluation cache's fixed cost, and the tree's peak over a game in which
 * the opponent always plays the move the engine expects (the most of each tree is reused).
 * The network is a stand-in that answers at once with pseudo-random logits, so the tree has
 * an uneven shape like a real search; only the search's own allocations are measured.
 *
 *   node --expose-gc bench/tree-memory.ts
 */
import { INPUT_SIZE } from "../src/core/encoding.ts";
import { POLICY_SIZE } from "../src/core/moves.ts";
import { Engine } from "../src/engine/engine.ts";
import { NetworkEvaluator } from "../src/engine/network.ts";

const gc = (globalThis as { gc?: () => void }).gc;
if (gc === undefined) throw new Error("run with node --expose-gc");

let seed = 12345;
const random = () => {
  seed ^= seed << 13;
  seed ^= seed >>> 17;
  seed ^= seed << 5;
  return (seed >>> 0) / 2 ** 32;
};
const run = async (planes: Float32Array, count: number) => {
  if (planes.length !== count * INPUT_SIZE) throw new Error("bad planes");
  const policy = new Float32Array(count * POLICY_SIZE);
  for (let i = 0; i < policy.length; i++) policy[i] = 4 * random();
  const wdl = new Float32Array(count * 3);
  for (let i = 0; i < wdl.length; i++) wdl[i] = random();
  return { policy, wdl };
};

function heap(): number {
  gc?.();
  gc?.();
  return process.memoryUsage().heapUsed;
}

const POSITIONS = [
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8",
  "r2qr1k1/bpp2pp1/p1n2n1p/3bp3/8/2PP1NNP/PPB2PP1/R1BQR1K1 b - - 0 14",
  "8/5pk1/6p1/3R4/5P2/r5PP/5K2/8 b - - 0 41",
];

// 1. The tree alone (no cache): bytes per playout of one search.
for (const playouts of [2_000, 8_000]) {
  const perPlayout: number[] = [];
  for (const fen of POSITIONS) {
    const engine = new Engine(new NetworkEvaluator(run, { cacheSize: 0 }));
    engine.position(fen);
    const before = heap();
    const info = await engine.go({ simulations: playouts });
    const after = heap();
    perPlayout.push((after - before) / info.playouts);
    if (engine.mcts.root === null) throw new Error("no tree"); // keeps the tree alive until measured
  }
  console.log(
    `tree, ${playouts} playouts: ${perPlayout.map((b) => b.toFixed(0)).join(", ")} bytes per playout ` +
      `(max ${Math.max(...perPlayout).toFixed(0)})`,
  );
}

// 2. The evaluation cache at its bound (50,000 positions by default).
{
  const evaluator = new NetworkEvaluator(run);
  const engine = new Engine(evaluator, {});
  engine.position(POSITIONS[1]);
  await engine.go({ simulations: 2_000 }); // warm-up: compiled code, interned strings
  engine.newGame();
  const before = heap();
  for (const fen of POSITIONS) {
    engine.position(fen);
    await engine.go({ simulations: 20_000 });
    engine.newGame(); // drops the tree, keeps the cache
  }
  const after = heap();
  console.log(`cache, ${evaluator.positions} positions evaluated: ${((after - before) / 1e6).toFixed(1)} MB`);
}

// 3. A game with the most reuse: each side searches, the opponent plays the expected reply.
for (const playouts of [2_000, 8_000]) {
  const engine = new Engine(new NetworkEvaluator(run, { cacheSize: 0 }));
  const moves: string[] = [];
  const base = heap();
  let peak = 0;
  let maxNodes = 0;
  for (let ply = 0; ply < 24; ply++) {
    engine.position(undefined, moves);
    if (engine.game.legalMoves().length === 0) break;
    const info = await engine.go({ simulations: playouts });
    maxNodes = Math.max(maxNodes, info.nodes);
    peak = Math.max(peak, heap() - base);
    moves.push(info.move);
    const reply = info.pv[1]; // the opponent plays what the engine expected
    engine.position(undefined, moves);
    if (reply === undefined || engine.game.legalMoves().length === 0) break;
    moves.push(reply);
  }
  console.log(
    `game, ${playouts} playouts a move: peak ${(peak / 1e6).toFixed(1)} MB, ` +
      `largest tree ${maxNodes} root visits (${(maxNodes / playouts).toFixed(2)}x a move's playouts), ` +
      `${(peak / maxNodes).toFixed(0)} bytes per root visit`,
  );
}
