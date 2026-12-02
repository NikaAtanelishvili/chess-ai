/**
 * Position to input planes, from the side-to-move perspective: the port of
 * src/chessnet/encoding/board.py (encoding version 1), held to it bit for bit by the golden
 * vectors (test/golden/).
 *
 * If Black is to move, the board is seen mirrored (flipped vertically, colours swapped), so
 * the side to move is always "White". Planes are `[plane, rank, file]`, float32, with a1 at
 * cell 0 from the mover's view:
 *
 *   0-5    mover's pawns, knights, bishops, rooks, queens, king
 *   6-11   opponent's pawns, knights, bishops, rooks, queens, king
 *   12-15  constant: mover O-O, mover O-O-O, opponent O-O, opponent O-O-O
 *   16     en-passant square, only if an en-passant capture is legal
 *   17     constant: halfmove clock / 100, clipped to 1
 *   18     constant: all ones
 */
import type { PieceType, Position } from "./chess.ts";

export const ENCODING_VERSION = 1;
export const NUM_PLANES = 19;
/** Floats per encoded position (19 x 8 x 8). */
export const INPUT_SIZE = NUM_PLANES * 64;

const PIECE_PLANES: Record<PieceType, number> = { p: 0, n: 1, b: 2, r: 3, q: 4, k: 5 };
const OPPONENT_PIECE_PLANE = 6;
const CASTLING_PLANE = 12;
const EN_PASSANT_PLANE = 16;
const HALFMOVE_PLANE = 17;
const ONES_PLANE = 18;
const HALFMOVE_SATURATION = 100;
const HALFMOVE_CLOCK_MAX = 255;

/**
 * Plane 17's value for each halfmove clock up to 255, as Python computes it: the clock over
 * 100 in double precision, rounded to float32.
 */
export const HALFMOVE_FEATURE: Float32Array = Float32Array.from(
  { length: HALFMOVE_CLOCK_MAX + 1 },
  (_, clock) => Math.min(clock, HALFMOVE_SATURATION) / HALFMOVE_SATURATION,
);

/** The square seen from the side to move: mirrored vertically when Black is to move. */
export function perspectiveSquare(square: number, black: boolean): number {
  return black ? square ^ 56 : square;
}

/** Write the planes of `position` into `out` at `offset` (`INPUT_SIZE` floats). */
export function encodePosition(position: Position, out: Float32Array, offset = 0): void {
  out.fill(0, offset, offset + INPUT_SIZE);
  const turn = position.turn;
  const black = turn === "b";
  position.forEachPiece((square, piece) => {
    const plane = (piece.color === turn ? 0 : OPPONENT_PIECE_PLANE) + PIECE_PLANES[piece.type];
    out[offset + plane * 64 + perspectiveSquare(square, black)] = 1;
  });
  const rights = position.castlingRights();
  const flags = black
    ? [rights.blackKingside, rights.blackQueenside, rights.whiteKingside, rights.whiteQueenside]
    : [rights.whiteKingside, rights.whiteQueenside, rights.blackKingside, rights.blackQueenside];
  flags.forEach((right, index) => {
    if (right) out.fill(1, offset + (CASTLING_PLANE + index) * 64, offset + (CASTLING_PLANE + index + 1) * 64);
  });
  const ep = position.epSquare();
  if (ep !== undefined) out[offset + EN_PASSANT_PLANE * 64 + perspectiveSquare(ep, black)] = 1;
  const feature = HALFMOVE_FEATURE[Math.min(position.halfmoveClock, HALFMOVE_CLOCK_MAX)] as number;
  out.fill(feature, offset + HALFMOVE_PLANE * 64, offset + (HALFMOVE_PLANE + 1) * 64);
  out.fill(1, offset + ONES_PLANE * 64, offset + (ONES_PLANE + 1) * 64);
}

/** The planes of `position` in a new array. */
export function encode(position: Position): Float32Array {
  const out = new Float32Array(INPUT_SIZE);
  encodePosition(position, out);
  return out;
}
