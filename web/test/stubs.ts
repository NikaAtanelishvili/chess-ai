/**
 * Stub evaluators for search tests, so that they check the search itself. `UniformStub` and
 * `HashedStub` are scripts/export_golden_vectors.py's, computing the same floats.
 */
import type { Evaluation, Evaluator, Leaf } from "../src/engine/mcts.ts";

/** Uniform priors and value 0 (or `valueFor`): every tie falls to the order of the moves. */
export class UniformStub implements Evaluator {
  calls = 0;
  positions = 0;
  readonly batchSizes: number[] = [];
  readonly valueFor: (leaf: Leaf) => number;

  constructor(valueFor: (leaf: Leaf) => number = () => 0) {
    this.valueFor = valueFor;
  }

  async evaluate(leaves: readonly Leaf[]): Promise<Evaluation[]> {
    this.calls++;
    this.positions += leaves.length;
    this.batchSizes.push(leaves.length);
    return leaves.map((leaf) => ({
      priors: Array.from(leaf.indices, () => 1 / leaf.indices.length),
      value: this.valueFor(leaf),
    }));
  }
}

/** The value of the pieces of planes 0-5 (and 6-11): pawn, knight, bishop, rook, queen, king. */
const PIECE_VALUES = [1, 3, 3, 5, 9, 0];

/** The material balance for the side to move, from the planes. */
export function balance(planes: Float32Array): number {
  let total = 0;
  for (let cell = 0; cell < 64; cell++) {
    for (let k = 0; k < 6; k++) {
      total +=
        (PIECE_VALUES[k] as number) * ((planes[k * 64 + cell] as number) - (planes[(k + 6) * 64 + cell] as number));
    }
  }
  return total;
}

/** Priors and a value from integer arithmetic on the planes and indices (see the Python stub). */
export class HashedStub implements Evaluator {
  async evaluate(leaves: readonly Leaf[]): Promise<Evaluation[]> {
    return leaves.map(({ planes, indices }) => {
      let seed = 0;
      for (let i = 0; i < 17 * 64; i++) if (planes[i] !== 0) seed += i + 1;
      seed %= 1009;
      const weights = Array.from(indices, (index) => 1 + ((37 * index + seed) % 101));
      const total = weights.reduce((sum, weight) => sum + weight, 0);
      const value = Math.max(-190, Math.min(190, 10 * balance(planes) + (seed % 13) - 6)) / 200;
      return { priors: weights.map((weight) => weight / total), value };
    });
  }
}

/** Uniform priors and `tanh(balance / 5)` as the value (the Python tests' MaterialEvaluator). */
export class MaterialStub extends UniformStub {
  constructor() {
    super((leaf) => Math.tanh(balance(leaf.planes) / 5));
  }
}
