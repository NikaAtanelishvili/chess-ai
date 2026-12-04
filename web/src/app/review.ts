/** Reviewing a game: the position after any of its moves. */
import { Position } from "../core/chess.ts";

/** The FEN after the first `ply` moves (UCI) from `startFen`. */
export function fenAfter(startFen: string, moves: readonly string[], ply: number): string {
  if (ply < 0 || ply > moves.length) throw new RangeError(`ply ${ply} is outside 0..${moves.length}`);
  const position = Position.fromFen(startFen);
  for (const uci of moves.slice(0, ply)) {
    const move = position.moveFromUci(uci);
    if (move === undefined) throw new Error(`illegal move ${uci} in the game`);
    position.push(move);
  }
  return position.fen();
}

/** The last move of the first `ply` moves, as squares (for the board's markers). */
export function lastMoveAt(moves: readonly string[], ply: number): { from: string; to: string } | undefined {
  const uci = moves[ply - 1];
  return uci === undefined ? undefined : { from: uci.slice(0, 2), to: uci.slice(2, 4) };
}
