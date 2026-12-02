/**
 * Move <-> policy index (8 x 8 x 73 = 4672), from the side-to-move perspective: the port of
 * src/chessnet/encoding/moves.py, held to it by the golden vectors (test/golden/). This is
 * the only TypeScript implementation of the index.
 *
 * `index = plane * 64 + fromSquare`, with squares in the mover's frame (mirrored vertically
 * when Black is to move) and 73 move types:
 *
 * - 0-55, queen-like moves: `plane = 7 * direction + (distance - 1)` for the directions N,
 *   NE, E, SE, S, SW, W, NW (N = towards the opponent) and distances 1-7. Queen promotions
 *   and castling (the king's two-square move) use these planes.
 * - 56-63, knight moves, clockwise from (+2 ranks, +1 file).
 * - 64-72, underpromotions: `plane = 64 + 3 * direction + piece` for the directions
 *   "capture towards the a-file", "straight", "capture towards the h-file" and the pieces
 *   knight, bishop, rook.
 */
import type { Move, Position, PromotionPiece } from "./chess.ts";
import { perspectiveSquare } from "./encoding.ts";

export const NUM_MOVE_TYPES = 73;
export const POLICY_SIZE = NUM_MOVE_TYPES * 64;
/** Indices that decode to an on-board move. */
export const NUM_VALID_INDICES = 1858;

/** (rank step, file step) of the queen-like directions, in plane order. */
const QUEEN_DIRECTIONS = [
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1],
  [0, -1],
  [1, -1],
] as const;
const MAX_DISTANCE = 7;
const KNIGHT_PLANE_OFFSET = QUEEN_DIRECTIONS.length * MAX_DISTANCE; // 56
/** (rank step, file step) of the knight jumps, in plane order. */
const KNIGHT_JUMPS = [
  [2, 1],
  [1, 2],
  [-1, 2],
  [-2, 1],
  [-2, -1],
  [-1, -2],
  [1, -2],
  [2, -1],
] as const;
const UNDERPROMOTION_PLANE_OFFSET = KNIGHT_PLANE_OFFSET + KNIGHT_JUMPS.length; // 64
const UNDERPROMOTION_FILE_STEPS = [-1, 0, 1] as const;
const UNDERPROMOTION_PIECES = ["n", "b", "r"] as const;
const PROMOTION_FROM_RANK = 6; // the 7th rank, in the mover's frame
const LAST_RANK = 7;

/** (rank step, file step) of every plane. */
function planeSteps(): [number, number][] {
  const steps: [number, number][] = [];
  for (const [rankStep, fileStep] of QUEEN_DIRECTIONS) {
    for (let distance = 1; distance <= MAX_DISTANCE; distance++) steps.push([rankStep * distance, fileStep * distance]);
  }
  for (const [rankStep, fileStep] of KNIGHT_JUMPS) steps.push([rankStep, fileStep]);
  for (const fileStep of UNDERPROMOTION_FILE_STEPS) {
    for (const _ of UNDERPROMOTION_PIECES) steps.push([1, fileStep]);
  }
  return steps;
}

/** The queen-like or knight plane of each `from * 64 + to` (-1 if none). */
const PLANE_BY_FROM_TO = new Int8Array(64 * 64).fill(-1);
/** The destination of each policy index (-1 if it does not encode an on-board move). */
const DESTINATION = new Int8Array(POLICY_SIZE).fill(-1);
planeSteps().forEach(([rankStep, fileStep], plane) => {
  const underpromotion = plane >= UNDERPROMOTION_PLANE_OFFSET;
  for (let from = 0; from < 64; from++) {
    const fromRank = from >> 3;
    const rank = fromRank + rankStep;
    const file = (from & 7) + fileStep;
    if (rank < 0 || rank > 7 || file < 0 || file > 7) continue;
    if (underpromotion && fromRank !== PROMOTION_FROM_RANK) continue;
    const to = rank * 8 + file;
    DESTINATION[plane * 64 + from] = to;
    if (!underpromotion) PLANE_BY_FROM_TO[from * 64 + to] = plane;
  }
});

/** Whether a move (in the mover's frame) steps from the 7th rank onto the last rank. */
function isPromotionStep(from: number, to: number): boolean {
  return from >> 3 === PROMOTION_FROM_RANK && to >> 3 === LAST_RANK && Math.abs((to & 7) - (from & 7)) <= 1;
}

/** A move by its squares (a1 = 0) and promotion piece, the form `moveToIndex` takes. */
export interface MoveSquares {
  readonly from: number;
  readonly to: number;
  readonly promotion?: string | undefined;
}

/**
 * The policy index of a move played by `turn` ("w" or "b"). Only the move's geometry and
 * promotion piece are encoded; legality is not checked. Throws for moves that cannot be
 * represented, as `move_to_index` does.
 */
export function moveToIndex(move: MoveSquares, turn: "w" | "b"): number {
  const black = turn === "b";
  const from = perspectiveSquare(move.from, black);
  const to = perspectiveSquare(move.to, black);
  const name = () => `${move.from}-${move.to}${move.promotion ?? ""}`;
  if (move.promotion !== undefined) {
    if (!isPromotionStep(from, to)) throw new RangeError(`promotion is not a step onto the last rank: ${name()}`);
    if (move.promotion !== "q") {
      const direction = (UNDERPROMOTION_FILE_STEPS as readonly number[]).indexOf((to & 7) - (from & 7));
      const piece = (UNDERPROMOTION_PIECES as readonly string[]).indexOf(move.promotion);
      if (piece < 0) throw new RangeError(`promotion piece is not representable: ${name()}`);
      return (UNDERPROMOTION_PLANE_OFFSET + 3 * direction + piece) * 64 + from;
    }
  }
  const plane = PLANE_BY_FROM_TO[from * 64 + to] as number;
  if (plane < 0) throw new RangeError(`move is not representable: ${name()}`);
  return plane * 64 + from;
}

/**
 * The inverse of `moveToIndex` in `position`: the real (un-mirrored) squares and promotion.
 * Queen-like planes that move one of the mover's pawns onto the last rank decode to a queen
 * promotion. Legality is not checked. Throws for indices out of range or off the board.
 */
export function indexToMove(index: number, position: Position): MoveSquares & { promotion?: PromotionPiece } {
  if (!Number.isInteger(index) || index < 0 || index >= POLICY_SIZE) {
    throw new RangeError(`policy index out of range: ${index}`);
  }
  const destination = DESTINATION[index] as number;
  if (destination < 0) throw new RangeError(`policy index does not encode an on-board move: ${index}`);
  const plane = index >> 6;
  const black = position.turn === "b";
  const from = perspectiveSquare(index & 63, black);
  const to = perspectiveSquare(destination, black);
  if (plane >= UNDERPROMOTION_PLANE_OFFSET) {
    return { from, to, promotion: UNDERPROMOTION_PIECES[(plane - UNDERPROMOTION_PLANE_OFFSET) % 3] };
  }
  const pawn = position.pieceAt(from);
  if (isPromotionStep(index & 63, destination) && pawn?.type === "p" && pawn.color === position.turn) {
    return { from, to, promotion: "q" };
  }
  return { from, to };
}

/** The policy index of each move, for the side to move in `position`. */
export function moveIndices(position: Position, moves: readonly Move[] = position.legalMoves()): Int32Array {
  const turn = position.turn;
  return Int32Array.from(moves, (move) => moveToIndex(move, turn));
}

/** A mask of shape (4672,) that is 1 exactly at the legal moves' indices. */
export function legalMask(position: Position): Uint8Array {
  const mask = new Uint8Array(POLICY_SIZE);
  for (const index of moveIndices(position)) mask[index] = 1;
  return mask;
}
