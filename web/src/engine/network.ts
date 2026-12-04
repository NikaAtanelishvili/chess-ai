/**
 * The network as the search's evaluator: leaves in, priors over the legal moves and a value
 * out, as `NetworkEvaluator` in src/chessnet/search/evaluator.py. Leaves are batched into one
 * call, the softmax runs over the legal moves only, values are P(win) - P(loss) for the side
 * to move with P(draw) alongside, and results are cached by what the network sees (`Leaf.key`).
 */
import { INPUT_SIZE } from "../core/encoding.ts";
import { POLICY_SIZE } from "../core/moves.ts";
import { drawProbability, legalPriors, scalarValue } from "../core/value.ts";
import type { Evaluation, Evaluator, Leaf } from "./mcts.ts";

/** One network call: `count` positions' planes in, their policy logits and WDL logits out. */
export type RunNetwork = (
  planes: Float32Array,
  count: number,
) => Promise<{ readonly policy: Float32Array; readonly wdl: Float32Array }>;

export class NetworkEvaluator implements Evaluator {
  readonly run: RunNetwork;
  readonly cacheSize: number;
  /** Positions the network evaluated (cache misses) and network calls. */
  positions = 0;
  batches = 0;
  readonly #cache = new Map<bigint, Evaluation>();

  /** `cacheSize` bounds the cached positions; each takes well under a kilobyte. */
  constructor(run: RunNetwork, { cacheSize = 50_000 }: { cacheSize?: number } = {}) {
    this.run = run;
    this.cacheSize = cacheSize;
  }

  async evaluate(leaves: readonly Leaf[]): Promise<Evaluation[]> {
    const found = new Map<bigint, Evaluation>();
    const missing = new Map<bigint, Leaf>();
    for (const leaf of leaves) {
      const cached = this.#cache.get(leaf.key);
      if (cached !== undefined) {
        this.#cache.delete(leaf.key); // most recently used last
        this.#cache.set(leaf.key, cached);
        found.set(leaf.key, cached);
      } else if (!missing.has(leaf.key)) {
        missing.set(leaf.key, leaf);
      }
    }
    if (missing.size > 0) {
      const batch = [...missing.values()];
      const planes = new Float32Array(batch.length * INPUT_SIZE);
      batch.forEach((leaf, i) => {
        planes.set(leaf.planes, i * INPUT_SIZE);
      });
      const { policy, wdl } = await this.run(planes, batch.length);
      this.positions += batch.length;
      this.batches += 1;
      batch.forEach((leaf, i) => {
        const evaluation = {
          priors: legalPriors(policy, leaf.indices, i * POLICY_SIZE),
          value: scalarValue(wdl, i * 3),
          draw: drawProbability(wdl, i * 3),
        };
        found.set(leaf.key, evaluation);
        this.#remember(leaf.key, evaluation);
      });
    }
    return leaves.map((leaf) => found.get(leaf.key) as Evaluation);
  }

  clearCache(): void {
    this.#cache.clear();
  }

  #remember(key: bigint, evaluation: Evaluation): void {
    if (this.cacheSize <= 0) return;
    this.#cache.set(key, evaluation);
    if (this.#cache.size > this.cacheSize) this.#cache.delete(this.#cache.keys().next().value as bigint);
  }
}
