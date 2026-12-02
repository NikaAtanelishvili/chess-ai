/**
 * A quick prototype of the engine's hot path, for the browser speed test only: the board
 * encoding, the policy index of legal moves, and PUCT search with batched leaf evaluation.
 *
 * It follows chessnet/encoding/ and chessnet/search/mcts.py closely enough to time them,
 * but it is not the port: that one comes with golden vectors and parity tests.
 */
import { Chess, type Move } from "chess.js";

export const PLANES = 19;
export const POLICY_SIZE = 4672;
const PIECES = "pnbrqk";
// (rank step, file step), as in encoding/moves.py.
const QUEEN_DIRECTIONS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
const KNIGHT_JUMPS = [[2, 1], [1, 2], [-1, 2], [-2, 1], [-2, -1], [-1, -2], [1, -2], [2, -1]];
const UNDERPROMOTION_FILE_STEPS = [-1, 0, 1];
const UNDERPROMOTION_PIECES = "nbr";

function rankFile(square: string, black: boolean): [number, number] {
  const rank = square.charCodeAt(1) - 49;
  return [black ? 7 - rank : rank, square.charCodeAt(0) - 97];
}

/** Policy index of a legal move, from the side to move's view. */
export function moveIndex(move: Move, black: boolean): number {
  const [fromRank, fromFile] = rankFile(move.from, black);
  const [toRank, toFile] = rankFile(move.to, black);
  return indexOf(fromRank, fromFile, toRank, toFile, move.promotion);
}

/** Policy index from the mover's-view coordinates of a move (encoding/moves.py). */
export function indexOf(
  fromRank: number, fromFile: number, toRank: number, toFile: number, promotion?: string,
): number {  // prettier-ignore
  const from = fromRank * 8 + fromFile;
  const rankStep = toRank - fromRank;
  const fileStep = toFile - fromFile;
  if (promotion && promotion !== "q") {
    const plane =
      64 + 3 * UNDERPROMOTION_FILE_STEPS.indexOf(fileStep) + UNDERPROMOTION_PIECES.indexOf(promotion);
    return plane * 64 + from;
  }
  const knight = KNIGHT_JUMPS.findIndex(([r, f]) => r === rankStep && f === fileStep);
  if (knight >= 0) return (56 + knight) * 64 + from;
  const distance = Math.max(Math.abs(rankStep), Math.abs(fileStep));
  const direction = QUEEN_DIRECTIONS.findIndex(
    ([r, f]) => r === Math.sign(rankStep) && f === Math.sign(fileStep),
  );
  return (direction * 7 + distance - 1) * 64 + from;
}

/** Write the 19 x 8 x 8 planes of the position into ``out`` at ``offset``. */
export function encode(game: Chess, legal: Move[], out: Float32Array, offset: number): void {
  out.fill(0, offset, offset + PLANES * 64);
  const turn = game.turn();
  const black = turn === "b";
  const board = game.board();
  for (let row = 0; row < 8; row++) {
    const pieces = board[row];
    if (!pieces) continue;
    for (let file = 0; file < 8; file++) {
      const piece = pieces[file];
      if (!piece) continue;
      const rank = black ? row : 7 - row; // board()[0] is rank 8
      const plane = (piece.color === turn ? 0 : 6) + PIECES.indexOf(piece.type);
      out[offset + plane * 64 + rank * 8 + file] = 1;
    }
  }
  const mover = game.getCastlingRights(turn);
  const opponent = game.getCastlingRights(black ? "w" : "b");
  const rights = [mover.k, mover.q, opponent.k, opponent.q];
  rights.forEach((right, index) => {
    if (right) out.fill(1, offset + (12 + index) * 64, offset + (13 + index) * 64);
  });
  const passant = legal.find((move) => move.flags.includes("e"));
  if (passant) {
    const [rank, file] = rankFile(passant.to, black);
    out[offset + 16 * 64 + rank * 8 + file] = 1;
  }
  const halfmove = Number(game.fen().split(" ")[4]);
  out.fill(Math.min(halfmove, 100) / 100, offset + 17 * 64, offset + 18 * 64);
  out.fill(1, offset + 18 * 64, offset + 19 * 64);
}

export type Evaluate = (planes: Float32Array, count: number) => Promise<{
  policy: Float32Array;
  value: Float32Array;
}>;

class Node {
  visits = 0;
  valueSum = 0; // from the view of the player who moved into this node
  virtual = 0;
  children: Node[] | null = null;
  terminal: number | null = null; // the value for the side to move, if the game is over
  pending = false;
  readonly prior: number;
  constructor(prior: number) {
    this.prior = prior;
  }
  get q(): number {
    return this.visits ? this.valueSum / this.visits : 0;
  }
}

const C_PUCT = 2.0;
const FPU_REDUCTION = 0.2;

function select(node: Node): number {
  const children = node.children as Node[];
  const explore = C_PUCT * Math.sqrt(Math.max(node.visits + node.virtual, 1));
  const unvisited = -node.q - FPU_REDUCTION;
  let best = 0;
  let bestScore = -Infinity;
  for (let i = 0; i < children.length; i++) {
    const child = children[i] as Node;
    const visits = child.visits + child.virtual;
    const mean = visits ? (child.valueSum - child.virtual) / visits : unvisited;
    const score = mean + (explore * child.prior) / (1 + visits);
    if (score > bestScore) {
      bestScore = score;
      best = i;
    }
  }
  return best;
}

function backup(path: Node[], value: number): void {
  // ``value`` is for the side to move at the leaf; the leaf's own sum is for the other side.
  let sign = -1;
  for (let i = path.length - 1; i >= 0; i--) {
    const node = path[i] as Node;
    node.visits += 1;
    node.valueSum += sign * value;
    sign = -sign;
  }
}

/** The rules the search needs: a position it can change and restore, and its encoding. */
export interface Rules<M> {
  legal(): M[];
  play(move: M): void;
  undo(): void;
  /** The value for the side to move if the game is over (``legal`` are its legal moves). */
  terminal(legal: M[]): number | null;
  /** The planes into ``out`` at ``offset``, and each legal move's policy index. */
  encode(legal: M[], out: Float32Array, offset: number): number[];
  name(move: M): string;
}

/** chess.js through its public API (each move is validated again and gets its SAN). */
export function publicRules(fen: string): Rules<Move> {
  const game = new Chess(fen);
  return {
    legal: () => game.moves({ verbose: true }),
    play: (move) => void game.move(move),
    undo: () => void game.undo(),
    terminal: (legal) => {
      if (legal.length === 0) return game.inCheck() ? -1 : 0;
      return game.isDraw() ? 0 : null;
    },
    encode: (legal, out, offset) => {
      encode(game, legal, out, offset);
      const black = game.turn() === "b";
      return legal.map((move) => moveIndex(move, black));
    },
    name: (move) => move.san,
  };
}

type Internal = { from: number; to: number; promotion?: string; flags: number };
type ChessInternals = {
  _moves(options: { legal: boolean }): Internal[];
  _makeMove(move: Internal): void;
  _undoMove(): unknown;
  _incPositionCount(): void;
  _decPositionCount(hash: bigint): void;
  _isKingAttacked(color: string): boolean;
  _hash: bigint;
  _turn: "w" | "b";
  _halfMoves: number;
  _board: ({ type: string; color: string } | undefined)[];
  _castling: { w: number; b: number };
};
const EP_CAPTURE = 8;
const KSIDE = 32;
const QSIDE = 64;

/**
 * chess.js through its internal functions: legal moves without SAN, moves applied without
 * being validated again. Squares are 0x88 (a8 = 0, h1 = 119). For the speed test only: an
 * estimate of what a lean move generator gives the search.
 */
export function fastRules(fen: string): Rules<Internal> {
  const chess = new Chess(fen);
  const game = chess as unknown as ChessInternals;
  const coordinates = (square: number, black: boolean): [number, number] => {
    const rank = 7 - (square >> 4);
    return [black ? 7 - rank : rank, square & 15];
  };
  return {
    legal: () => game._moves({ legal: true }),
    play: (move) => {
      game._makeMove(move);
      game._incPositionCount();
    },
    undo: () => {
      const hash = game._hash;
      game._undoMove();
      game._decPositionCount(hash);
    },
    terminal: (legal) => {
      if (legal.length === 0) return game._isKingAttacked(game._turn) ? -1 : 0;
      if (game._halfMoves >= 100 || chess.isInsufficientMaterial() || chess.isThreefoldRepetition()) {
        return 0;
      }
      return null;
    },
    encode: (legal, out, offset) => {
      out.fill(0, offset, offset + PLANES * 64);
      const turn = game._turn;
      const black = turn === "b";
      for (let square = 0; square < 120; square++) {
        if (square & 0x88) {
          square += 7;
          continue;
        }
        const piece = game._board[square];
        if (!piece) continue;
        const [rank, file] = coordinates(square, black);
        const plane = (piece.color === turn ? 0 : 6) + PIECES.indexOf(piece.type);
        out[offset + plane * 64 + rank * 8 + file] = 1;
      }
      const mover = game._castling[turn];
      const opponent = game._castling[black ? "w" : "b"];
      [mover & KSIDE, mover & QSIDE, opponent & KSIDE, opponent & QSIDE].forEach((right, index) => {
        if (right) out.fill(1, offset + (12 + index) * 64, offset + (13 + index) * 64);
      });
      const passant = legal.find((move) => move.flags & EP_CAPTURE);
      if (passant) {
        const [rank, file] = coordinates(passant.to, black);
        out[offset + 16 * 64 + rank * 8 + file] = 1;
      }
      out.fill(Math.min(game._halfMoves, 100) / 100, offset + 17 * 64, offset + 18 * 64);
      out.fill(1, offset + 18 * 64, offset + 19 * 64);
      return legal.map((move) => {
        const [fromRank, fromFile] = coordinates(move.from, black);
        const [toRank, toFile] = coordinates(move.to, black);
        return indexOf(fromRank, fromFile, toRank, toFile, move.promotion);
      });
    },
    name: (move) => `${move.from}-${move.to}`,
  };
}

/** Run ``simulations`` playouts, ``batch`` leaves per network call. */
export async function search<M>(
  rules: Rules<M>,
  simulations: number,
  batch: number,
  evaluate: Evaluate,
): Promise<{ playouts: number; evaluations: number; best: string }> {
  const root = new Node(1);
  const moves = new Map<Node, M[]>();
  const planes = new Float32Array(batch * PLANES * 64);
  let evaluations = 0;
  while (root.visits < simulations) {
    const leaves: { path: Node[]; legal: M[]; indices: number[] }[] = [];
    const goal = Math.min(batch, simulations - root.visits);
    let attempts = 0;
    while (leaves.length < goal && attempts < goal * 2) {
      attempts++;
      const path = [root];
      let node = root;
      let depth = 0;
      while (node.children && node.terminal === null) {
        const index = select(node);
        rules.play((moves.get(node) as M[])[index] as M);
        depth++;
        node = node.children[index] as Node;
        path.push(node);
      }
      if (node.terminal !== null || node.pending) {
        if (node.terminal !== null) backup(path, node.terminal);
        for (let i = 0; i < depth; i++) rules.undo();
        if (node.pending) break; // a collision: evaluate what is collected
        continue;
      }
      const legal = rules.legal();
      const over = rules.terminal(legal);
      if (over !== null) {
        node.terminal = over;
        backup(path, over);
      } else {
        const indices = rules.encode(legal, planes, leaves.length * PLANES * 64);
        node.pending = true;
        for (const visited of path) visited.virtual += 1;
        leaves.push({ path, legal, indices });
      }
      for (let i = 0; i < depth; i++) rules.undo();
    }
    if (leaves.length === 0) continue;
    const { policy, value } = await evaluate(planes, leaves.length);
    evaluations += leaves.length;
    leaves.forEach(({ path, legal, indices }, index) => {
      const leaf = path[path.length - 1] as Node;
      const logits = indices.map((move) => policy[index * POLICY_SIZE + move] ?? 0);
      const top = Math.max(...logits);
      const weights = logits.map((logit) => Math.exp(logit - top));
      const total = weights.reduce((sum, weight) => sum + weight, 0);
      moves.set(leaf, legal);
      leaf.children = weights.map((weight) => new Node(weight / total));
      leaf.pending = false;
      const w = Math.exp(value[index * 3] as number);
      const d = Math.exp(value[index * 3 + 1] as number);
      const l = Math.exp(value[index * 3 + 2] as number);
      for (const visited of path) visited.virtual -= 1;
      backup(path, (w - l) / (w + d + l));
    });
  }
  const children = root.children ?? [];
  let best = 0;
  children.forEach((child, index) => {
    if (child.visits > (children[best] as Node).visits) best = index;
  });
  const chosen = moves.get(root)?.[best];
  return { playouts: root.visits, evaluations, best: chosen === undefined ? "-" : rules.name(chosen) };
}
