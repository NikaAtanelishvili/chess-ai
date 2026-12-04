/**
 * The network's outputs as the search uses them: the port of `scalar_value`
 * (src/chessnet/model/resnet.py), the probability of a draw and `legal_priors`
 * (src/chessnet/search/evaluator.py).
 */

export const WIN = 0;
export const DRAW = 1;
export const LOSS = 2;

/** The expected outcome P(win) - P(loss) in [-1, 1] from the WDL logits at `offset`. */
export function scalarValue(wdl: ArrayLike<number>, offset = 0): number {
  const win = wdl[offset + WIN] as number;
  const draw = wdl[offset + DRAW] as number;
  const loss = wdl[offset + LOSS] as number;
  const top = Math.max(win, draw, loss);
  const w = Math.exp(win - top);
  const d = Math.exp(draw - top);
  const l = Math.exp(loss - top);
  return (w - l) / (w + d + l);
}

/** The probability of a draw, P(draw), from the WDL logits at `offset`. */
export function drawProbability(wdl: ArrayLike<number>, offset = 0): number {
  const win = wdl[offset + WIN] as number;
  const draw = wdl[offset + DRAW] as number;
  const loss = wdl[offset + LOSS] as number;
  const top = Math.max(win, draw, loss);
  const d = Math.exp(draw - top);
  return d / (Math.exp(win - top) + d + Math.exp(loss - top));
}

/**
 * The softmax of the policy logits (at `offset`, 4672 per position) over the given move
 * indices only, in double precision as Python computes it.
 */
export function legalPriors(logits: ArrayLike<number>, indices: ArrayLike<number>, offset = 0): Float64Array {
  const priors = new Float64Array(indices.length);
  if (priors.length === 0) return priors;
  let top = -Infinity;
  for (let i = 0; i < priors.length; i++) {
    const logit = logits[offset + (indices[i] as number)] as number;
    priors[i] = logit;
    if (logit > top) top = logit;
  }
  let total = 0;
  for (let i = 0; i < priors.length; i++) {
    priors[i] = Math.exp((priors[i] as number) - top);
    total += priors[i] as number;
  }
  for (let i = 0; i < priors.length; i++) priors[i] = (priors[i] as number) / total;
  return priors;
}
