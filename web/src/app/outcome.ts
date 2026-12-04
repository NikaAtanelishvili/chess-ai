/**
 * Win, draw and loss chances as the outcome card and the evaluation bar show them: from
 * White's view, in whole percentages, and in the bar's segments. A game decided on the board
 * shows its result instead of the search's: a checkmate is a certain win for the side that
 * gave it, stalemate and the draw rules a certain draw.
 */
import type { Wdl } from "../engine/mcts.ts";
import type { Color, Outcome } from "./game.ts";

/** The evaluation bar's segments. */
export const SEGMENTS = 24;

/** `wdl` (the chances of `side`) as White's: win, draw and loss for White. */
export function whiteView(wdl: Wdl, side: Color): Wdl {
  return side === "w" ? wdl : [wdl[2], wdl[1], wdl[0]];
}

/**
 * Whole percentages that sum to 100: the largest remainders round up (ties in the order win,
 * draw, loss). The chances sum to 1 up to rounding.
 */
export function percentages(wdl: Wdl): [number, number, number] {
  const clipped = wdl.map((chance) => Math.max(0, chance));
  const total = clipped.reduce((sum, chance) => sum + chance, 0);
  const scaled = clipped.map((chance) => (chance / total) * 100);
  const whole = scaled.map(Math.floor);
  const remainder = scaled.map((part, i) => part - (whole[i] as number));
  const order = [0, 1, 2].sort((a, b) => (remainder[b] as number) - (remainder[a] as number)); // stable
  const missing = 100 - whole.reduce((sum, part) => sum + part, 0);
  for (const i of order.slice(0, missing)) whole[i] = (whole[i] as number) + 1;
  return whole as [number, number, number];
}

/**
 * The segments of the bar that White's wins and the draws fill (Black's wins fill the rest),
 * from whole percentages. The two boundaries are rounded, not the bands, so the segments
 * never add up to more than the bar.
 */
export function segments([win, draw]: readonly [number, number, number]): { white: number; draw: number } {
  const white = Math.round((win * SEGMENTS) / 100);
  return { white, draw: Math.round(((win + draw) * SEGMENTS) / 100) - white };
}

/** The chances of a game decided on the board, from White's view; null otherwise (a resignation, or no result yet). */
export function finalChances(outcome: Outcome | null): Wdl | null {
  if (outcome === null || outcome.reason === "resignation") return null;
  if (outcome.result === "1/2-1/2") return [0, 1, 0];
  return outcome.result === "1-0" ? [1, 0, 0] : [0, 0, 1];
}
