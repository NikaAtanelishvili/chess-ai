/**
 * The engine's expected line with move numbers, as a chess player writes it:
 * "14… Qd6 15.Nh4 Rad8" when Black is to move at move 14.
 */
import type { Color } from "../core/chess.ts";

export interface LineMove {
  /** "14." before a White move, "14…" before a line that starts with Black's move. */
  readonly number?: string;
  readonly san: string;
}

export function numberedLine(pvSan: readonly string[], fullmove: number, turn: Color): LineMove[] {
  let number = fullmove;
  let white = turn === "w";
  return pvSan.map((san, i) => {
    const label = white ? `${number}.` : i === 0 ? `${number}…` : undefined;
    const move: LineMove = label === undefined ? { san } : { number: label, san };
    if (!white) number++;
    white = !white;
    return move;
  });
}
