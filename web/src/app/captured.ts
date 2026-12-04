/**
 * The pieces each side has captured, and the material balance, from the pieces on the
 * board: what is missing from a side's starting set was captured by the other side.
 * (A promotion makes a pawn missing and adds a piece; the balance still adds up.)
 */
import type { Color, Piece, PieceType } from "../core/chess.ts";

const START: Record<Exclude<PieceType, "k">, number> = { q: 1, r: 2, b: 2, n: 2, p: 8 };
export const VALUES: Record<Exclude<PieceType, "k">, number> = { q: 9, r: 5, b: 3, n: 3, p: 1 };
const ORDER = ["q", "r", "b", "n", "p"] as const;

export interface Captures {
  /** The opponent's pieces the player has taken, strongest first ("bq", "bp", …). */
  readonly byPlayer: string[];
  /** The player's material minus the opponent's (pawn = 1, knight and bishop = 3, …). */
  readonly balance: number;
}

export function captures(pieces: Iterable<Piece>, player: Color): Captures {
  const counts = { w: { q: 0, r: 0, b: 0, n: 0, p: 0 }, b: { q: 0, r: 0, b: 0, n: 0, p: 0 } };
  const material = { w: 0, b: 0 };
  for (const piece of pieces) {
    if (piece.type === "k") continue;
    counts[piece.color][piece.type]++;
    material[piece.color] += VALUES[piece.type];
  }
  const opponent: Color = player === "w" ? "b" : "w";
  const byPlayer: string[] = [];
  for (const type of ORDER) {
    for (let i = counts[opponent][type]; i < START[type]; i++) byPlayer.push(`${opponent}${type}`);
  }
  return { byPlayer, balance: material[player] - material[opponent] };
}

/** "+3", "−2" (a minus sign), "=". */
export function formatBalance(balance: number): string {
  if (balance === 0) return "=";
  return balance > 0 ? `+${balance}` : `−${-balance}`;
}
