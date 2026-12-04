/**
 * Stub evaluators for search tests, so that they check the search itself. `UniformStub` and
 * `HashedStub` are scripts/export_golden_vectors.py's, computing the same floats.
 */
import type { Evaluation, Evaluator, Leaf } from "../src/engine/mcts.ts";

/**
 * Uniform priors, value 0 (or `valueFor`) and a draw of (1 - |value|) / 2 (or `drawFor`): every
 * tie falls to the order of the moves.
 */
export class UniformStub implements Evaluator {
  calls = 0;
  positions = 0;
  readonly batchSizes: number[] = [];
  readonly valueFor: (leaf: Leaf) => number;
  readonly drawFor: (leaf: Leaf, value: number) => number;

  constructor(
    valueFor: (leaf: Leaf) => number = () => 0,
    drawFor: (leaf: Leaf, value: number) => number = (_, value) => (1 - Math.abs(value)) / 2,
  ) {
    this.valueFor = valueFor;
    this.drawFor = drawFor;
  }

  async evaluate(leaves: readonly Leaf[]): Promise<Evaluation[]> {
    this.calls++;
    this.positions += leaves.length;
    this.batchSizes.push(leaves.length);
    return leaves.map((leaf) => {
      const value = this.valueFor(leaf);
      return {
        priors: Array.from(leaf.indices, () => 1 / leaf.indices.length),
        value,
        draw: this.drawFor(leaf, value),
      };
    });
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

/** Priors, a value and a draw from integer arithmetic on the planes and indices (see the Python stub). */
export class HashedStub implements Evaluator {
  async evaluate(leaves: readonly Leaf[]): Promise<Evaluation[]> {
    return leaves.map(({ planes, indices }) => {
      let seed = 0;
      for (let i = 0; i < 17 * 64; i++) if (planes[i] !== 0) seed += i + 1;
      seed %= 1009;
      const weights = Array.from(indices, (index) => 1 + ((37 * index + seed) % 101));
      const total = weights.reduce((sum, weight) => sum + weight, 0);
      const score = Math.max(-190, Math.min(190, 10 * balance(planes) + (seed % 13) - 6));
      const draw = ((200 - Math.abs(score)) * (seed % 5)) / 800;
      return { priors: weights.map((weight) => weight / total), value: score / 200, draw };
    });
  }
}

/** `tanh(balance / 5)` for the side to move: the Python tests' material value. */
export const materialValue = (leaf: Leaf) => Math.tanh(balance(leaf.planes) / 5);

/**
 * Uniform priors, `tanh(balance / 5)` as the value and a draw of (1 - |value|) / 2 (the Python
 * tests' MaterialEvaluator with draws).
 */
export class MaterialStub extends UniformStub {
  constructor() {
    super(materialValue);
  }
}
