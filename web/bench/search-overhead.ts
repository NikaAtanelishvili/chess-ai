/**
 * The prototype search's own cost, with a network that costs nothing (uniform policy,
 * zero value): the most playouts per second it could reach with an infinitely fast network.
 *
 *   node bench/search-overhead.ts
 */
import { fastRules, POLICY_SIZE, publicRules, type Rules, search } from "../src/bench/prototype.ts";

const POSITIONS = [
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8",
  "8/5pk1/6p1/3R4/5P2/r5PP/5K2/8 b - - 0 41",
];
const stub = async (_planes: Float32Array, count: number) => ({
  policy: new Float32Array(count * POLICY_SIZE),
  value: new Float32Array(count * 3),
});
const adapters: [string, (fen: string) => Rules<unknown>][] = [["public", publicRules], ["fast", fastRules]];
for (const [name, rules] of adapters) {
  for (const leaf of [16, 64]) {
    const rates = [];
    for (const fen of POSITIONS) {
      await search(rules(fen), 200, leaf, stub);
      const started = performance.now();
      const result = await search(rules(fen), 800, leaf, stub);
      rates.push(result.playouts / ((performance.now() - started) / 1000));
    }
    console.log(`${name} rules, leaf ${leaf}: ${rates.map((r) => r.toFixed(0)).join(", ")} playouts/s without a network`);
  }
}
