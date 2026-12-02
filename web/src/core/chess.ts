/**
 * The rules of chess for the engine: chess.js 1.4.0 (pinned exactly), wrapped so that it
 * behaves like python-chess, which the Python engine uses.
 *
 * This is the only module that imports chess.js. For speed it calls chess.js's internal
 * functions (legal moves without SAN, moves applied without being validated again); a new
 * chess.js version may change them, so `assertInternals` checks they are there and the
 * perft tests check the move generator. Elsewhere the app uses `Position` and `Move` only.
 *
 * Where chess.js and python-chess differ, this module follows python-chess:
 *
 * - Castling rights count only with the king and the rook on their original squares
 *   (python-chess's "clean" castling rights), also when a FEN claims more.
 * - An en-passant square counts only if an en-passant capture is legal: for the encoding,
 *   for repetitions and in FENs. chess.js keeps one whenever an enemy pawn stands next to
 *   the pawn that moved two squares.
 * - Repetitions compare python-chess's transposition keys (pieces, side to move, castling
 *   rights, a legal en-passant square) over the game's real history.
 * - Insufficient material is python-chess's rule.
 *
 * Squares are numbered as in python-chess: a1 = 0, b1 = 1, ..., h8 = 63.
 */
import { Chess, validateFen } from "chess.js";

export type Color = "w" | "b";
export type PieceType = "p" | "n" | "b" | "r" | "q" | "k";
export type PromotionPiece = "q" | "r" | "b" | "n";
export interface Piece {
  readonly type: PieceType;
  readonly color: Color;
}

export const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// chess.js's internal move and state (chess.js 1.4.0, src/chess.ts).
interface InternalMove {
  color: Color;
  from: number; // 0x88: a8 = 0, h1 = 119
  to: number;
  piece: PieceType;
  captured?: PieceType;
  promotion?: PieceType;
  flags: number;
}
interface Internals {
  _board: (Piece | undefined)[];
  _turn: Color;
  _castling: Record<Color, number>;
  _epSquare: number;
  _halfMoves: number;
  _moveNumber: number;
  _hash: bigint;
  _kings: Record<Color, number>;
  _moves(options: { legal: boolean; piece?: PieceType }): InternalMove[];
  _makeMove(move: InternalMove): void;
  _undoMove(): InternalMove | null;
  _isKingAttacked(color: Color): boolean;
  _epKey(): bigint;
  _moveToSan(move: InternalMove, moves: InternalMove[]): string;
}
const INTERNAL_FUNCTIONS = ["_moves", "_makeMove", "_undoMove", "_isKingAttacked", "_epKey", "_moveToSan"];
const EMPTY = -1;
const BITS = { capture: 2, bigPawn: 4, enPassant: 8, kingside: 32, queenside: 64 } as const;
const PROMOTION_ORDER: Record<string, number> = { q: 0, r: 1, b: 2, n: 3 };

/**
 * A move's place in python-chess's order of legal moves, which the search's ties follow:
 * piece moves (from the highest square down, then by destination), castling (kingside
 * first), pawn captures, single pushes, double pushes, en passant; promotions as queen, rook,
 * bishop, knight. In check, python-chess yields the king's moves first.
 */
function generationOrder(move: Move, check: boolean): number {
  const flags = move.internal.flags;
  let group: number;
  if (move.piece !== "p") {
    if (flags & (BITS.kingside | BITS.queenside)) group = 2;
    else group = check && move.piece === "k" ? 0 : 1;
  } else if (flags & BITS.enPassant) group = 6;
  else if (flags & BITS.capture) group = 3;
  else group = flags & BITS.bigPawn ? 5 : 4;
  const promotion = move.promotion === undefined ? 0 : (PROMOTION_ORDER[move.promotion] as number);
  return ((group * 64 + 63 - move.from) * 64 + 63 - move.to) * 4 + promotion;
}

/** Throws if chess.js lacks the internal functions and state this module relies on. */
export function assertInternals(chess: Chess = new Chess()): void {
  const game = chess as unknown as Record<string, unknown>;
  const missing = INTERNAL_FUNCTIONS.filter((name) => typeof game[name] !== "function");
  if (typeof game._hash !== "bigint" || !Array.isArray(game._board)) missing.push("_hash/_board");
  if (missing.length > 0) {
    throw new Error(`chess.js has changed: ${missing.join(", ")} missing (see web/src/core/chess.ts)`);
  }
}

/** The python-chess square (a1 = 0) of a 0x88 square (a8 = 0). */
function fromX88(square: number): number {
  return ((7 - (square >> 4)) << 3) | (square & 7);
}

/** The 0x88 square of a python-chess square. */
function toX88(square: number): number {
  return ((7 - (square >> 3)) << 4) | (square & 7);
}

export function squareName(square: number): string {
  return String.fromCharCode(97 + (square & 7), 49 + (square >> 3));
}

export function parseSquare(name: string): number {
  const file = name.charCodeAt(0) - 97;
  const rank = name.charCodeAt(1) - 49;
  if (name.length !== 2 || file < 0 || file > 7 || rank < 0 || rank > 7) throw new Error(`not a square: ${name}`);
  return rank * 8 + file;
}

/** A legal move in a `Position`. */
export class Move {
  readonly from: number;
  readonly to: number;
  readonly piece: PieceType;
  readonly promotion: PromotionPiece | undefined;
  /** chess.js's move: read by this module only. */
  readonly internal: InternalMove;

  constructor(internal: InternalMove) {
    this.internal = internal;
    this.from = fromX88(internal.from);
    this.to = fromX88(internal.to);
    this.piece = internal.piece;
    this.promotion = internal.promotion as PromotionPiece | undefined;
  }

  get enPassant(): boolean {
    return (this.internal.flags & BITS.enPassant) !== 0;
  }

  get castling(): boolean {
    return (this.internal.flags & (BITS.kingside | BITS.queenside)) !== 0;
  }

  get capture(): boolean {
    return (this.internal.flags & (BITS.capture | BITS.enPassant)) !== 0;
  }

  /** The move in UCI notation, as python-chess writes it (castling is the king's move). */
  get uci(): string {
    return squareName(this.from) + squareName(this.to) + (this.promotion ?? "");
  }
}

/** Castling rights as python-chess counts them: the king and the rook on their squares. */
export interface CastlingRights {
  readonly whiteKingside: boolean;
  readonly whiteQueenside: boolean;
  readonly blackKingside: boolean;
  readonly blackQueenside: boolean;
}

/**
 * A position with the game's history (for repetitions): moves are pushed and popped as on
 * a python-chess board.
 */
export class Position {
  readonly #chess: Chess;
  readonly #game: Internals;
  readonly #initialFen: string;
  readonly #played: Move[] = [];
  /** The transposition key of every position of the game so far, the current one last. */
  readonly #keys: bigint[] = [];
  readonly #counts = new Map<bigint, number>();
  #legal: Move[] | null = null;

  private constructor(fen: string) {
    this.#chess = new Chess(fen);
    this.#game = this.#chess as unknown as Internals;
    this.#initialFen = fen;
    this.#remember(this.#key());
  }

  /**
   * The position of a FEN, with python-chess's castling rights and en-passant square.
   * Missing fields default as in python-chess. Throws on a FEN that chess.js rejects, or
   * where the side that is not to move is in check.
   */
  static fromFen(fen: string = START_FEN): Position {
    const fields = fen.trim().split(/\s+/);
    const defaults = ["", "w", "-", "-", "0", "1"];
    while (fields.length < 6) fields.push(defaults[fields.length] as string);
    const checked = validateFen(fields.join(" "));
    if (!checked.ok) throw new Error(checked.error);
    const [placement, turn, claimed, ep, halfmoves, fullmoves] = fields as [
      string,
      Color,
      string,
      string,
      string,
      string,
    ];
    // chess.js generates castling and en-passant moves from what a FEN claims, without
    // checking that the pieces are there (and taking back such an en-passant capture adds
    // a pawn), so the pieces are loaded first, without either.
    const bare = new Position([placement, turn, "-", "-", halfmoves, fullmoves].join(" "));
    if (bare.#game._isKingAttacked(turn === "w" ? "b" : "w")) {
      throw new Error("Invalid FEN: the side not to move is in check");
    }
    const castling = bare.#cleanCastling(claimed);
    if (ep !== "-" && bare.#validEpSquare(parseSquare(ep))) {
      const withEp = new Position([placement, turn, castling, ep, halfmoves, fullmoves].join(" "));
      if (withEp.legalMoves().some((move) => move.enPassant)) return withEp;
    }
    return new Position([placement, turn, castling, "-", halfmoves, fullmoves].join(" "));
  }

  /** A copy with the same initial position and history. */
  clone(): Position {
    const copy = new Position(this.#initialFen);
    for (const move of this.#played) copy.push(move); // chess.js's moves are plain data
    return copy;
  }

  get turn(): Color {
    return this.#game._turn;
  }

  get halfmoveClock(): number {
    return this.#game._halfMoves;
  }

  get fullmoveNumber(): number {
    return this.#game._moveNumber;
  }

  /** The FEN this game started from, and the moves played since. */
  get initialFen(): string {
    return this.#initialFen;
  }

  get moves(): readonly Move[] {
    return this.#played;
  }

  /** Plies played since the initial position. */
  get ply(): number {
    return this.#played.length;
  }

  pieceAt(square: number): Piece | undefined {
    return this.#game._board[toX88(square)];
  }

  /** Calls `visit` with every piece and its square. */
  forEachPiece(visit: (square: number, piece: Piece) => void): void {
    const board = this.#game._board;
    for (let x88 = 0; x88 < 120; x88++) {
      if (x88 & 0x88) {
        x88 += 7;
        continue;
      }
      const piece = board[x88];
      if (piece) visit(fromX88(x88), piece);
    }
  }

  castlingRights(): CastlingRights {
    // chess.js removes rights when the king or a rook moves or a rook is captured; FENs are
    // cleaned on loading, so its rights are python-chess's clean ones.
    const { w, b } = this.#game._castling;
    return {
      whiteKingside: (w & BITS.kingside) !== 0,
      whiteQueenside: (w & BITS.queenside) !== 0,
      blackKingside: (b & BITS.kingside) !== 0,
      blackQueenside: (b & BITS.queenside) !== 0,
    };
  }

  /** The en-passant square, if an en-passant capture is legal (python-chess's `has_legal_en_passant`). */
  epSquare(): number | undefined {
    const square = this.#game._epSquare;
    if (square === EMPTY || !this.legalMoves().some((move) => move.enPassant)) return undefined;
    return fromX88(square);
  }

  /** The legal moves, in python-chess's order. */
  legalMoves(): Move[] {
    if (this.#legal === null) {
      const check = this.isCheck();
      this.#legal = this.#game
        ._moves({ legal: true })
        .map((internal) => {
          const move = new Move(internal);
          return { move, order: generationOrder(move, check) };
        })
        .sort((a, b) => a.order - b.order)
        .map(({ move }) => move);
    }
    return this.#legal;
  }

  push(move: Move): void {
    this.#game._makeMove(move.internal);
    this.#played.push(move);
    this.#legal = null;
    this.#remember(this.#key());
  }

  pop(): Move {
    const move = this.#played.pop();
    if (move === undefined) throw new Error("no move to take back");
    const key = this.#keys.pop() as bigint;
    const count = (this.#counts.get(key) as number) - 1;
    if (count === 0) this.#counts.delete(key);
    else this.#counts.set(key, count);
    this.#game._undoMove();
    this.#legal = null;
    return move;
  }

  /** The legal move written in UCI notation, or undefined. */
  moveFromUci(uci: string): Move | undefined {
    return this.legalMoves().find((move) => move.uci === uci);
  }

  /** The move in standard algebraic notation (for display). */
  san(move: Move): string {
    return this.#game._moveToSan(
      move.internal,
      this.legalMoves().map((legal) => legal.internal),
    );
  }

  /** The FEN, as python-chess writes it (en-passant square only if the capture is legal). */
  fen(): string {
    return this.#chess.fen();
  }

  isCheck(): boolean {
    return this.#game._isKingAttacked(this.turn);
  }

  isCheckmate(): boolean {
    return this.isCheck() && this.legalMoves().length === 0;
  }

  isStalemate(): boolean {
    return !this.isCheck() && this.legalMoves().length === 0;
  }

  /** Whether neither side can checkmate, by python-chess's rule (`is_insufficient_material`). */
  isInsufficientMaterial(): boolean {
    const count = { w: 0, b: 0 };
    const heavy = { w: false, b: false }; // pawns, rooks or queens
    const knights = { w: 0, b: 0 };
    const bishops = { w: 0, b: 0 };
    const others = { w: false, b: false }; // pieces other than kings and queens (for selfmate)
    const bishopSquareColours = new Set<number>();
    let pawns = 0;
    this.forEachPiece((square, { type, color }) => {
      count[color]++;
      if (type === "p" || type === "r" || type === "q") heavy[color] = true;
      if (type === "p") pawns++;
      if (type === "n") knights[color]++;
      if (type === "b") {
        bishops[color]++;
        bishopSquareColours.add(((square >> 3) + (square & 7)) & 1);
      }
      if (type !== "k" && type !== "q") others[color] = true;
    });
    const insufficient = (color: Color): boolean => {
      const them = color === "w" ? "b" : "w";
      if (heavy[color]) return false;
      if (knights[color] > 0) return count[color] <= 2 && !others[them];
      if (bishops[color] > 0) return bishopSquareColours.size === 1 && pawns === 0 && knights.w + knights.b === 0;
      return true;
    };
    return insufficient("w") && insufficient("b");
  }

  /** The 50-move rule (python-chess's `is_fifty_moves`): 100 plies without a capture or pawn move. */
  isFiftyMoves(): boolean {
    return this.halfmoveClock >= 100 && this.legalMoves().length > 0;
  }

  /** Whether the current position has occurred `count` times in the game (python-chess's `is_repetition`). */
  isRepetition(count = 3): boolean {
    return (this.#counts.get(this.key()) as number) >= count;
  }

  /**
   * Whether a threefold repetition can be claimed: the position has occurred three times,
   * or a legal move makes it so (python-chess's `can_claim_threefold_repetition`).
   */
  canClaimThreefoldRepetition(): boolean {
    if (this.isRepetition(3)) return true;
    for (const move of this.legalMoves()) {
      this.push(move);
      const repeated = this.isRepetition(3);
      this.pop();
      if (repeated) return true;
    }
    return false;
  }

  /** python-chess's transposition key of the current position (as a Zobrist hash). */
  key(): bigint {
    return this.#keys[this.#keys.length - 1] as bigint;
  }

  #key(): bigint {
    const game = this.#game;
    if (game._epSquare === EMPTY) return game._hash;
    // chess.js hashes an en-passant square next to an enemy pawn even if the capture is illegal.
    const legal = game._moves({ legal: true, piece: "p" }).some((move) => (move.flags & BITS.enPassant) !== 0);
    return legal ? game._hash : game._hash ^ game._epKey();
  }

  #remember(key: bigint): void {
    this.#keys.push(key);
    this.#counts.set(key, (this.#counts.get(key) ?? 0) + 1);
  }

  /** The castling rights of `claimed` that python-chess keeps: king and rook on their squares. */
  #cleanCastling(claimed: string): string {
    const is = (square: number, type: PieceType, color: Color) =>
      this.pieceAt(square)?.type === type && this.pieceAt(square)?.color === color;
    const rights: [string, boolean][] = [
      ["K", is(4, "k", "w") && is(7, "r", "w")],
      ["Q", is(4, "k", "w") && is(0, "r", "w")],
      ["k", is(60, "k", "b") && is(63, "r", "b")],
      ["q", is(60, "k", "b") && is(56, "r", "b")],
    ];
    return rights.map(([flag, kept]) => (kept && claimed.includes(flag) ? flag : "")).join("") || "-";
  }

  /**
   * python-chess's `_valid_ep_square`: on the 6th (3rd) rank, behind an enemy pawn that has
   * just moved two squares, with the square it passed and the one it came from empty.
   */
  #validEpSquare(square: number): boolean {
    const forward = this.turn === "w" ? 8 : -8; // towards the pawn's start square
    const pawn = this.pieceAt(square - forward);
    return (
      square >> 3 === (this.turn === "w" ? 5 : 2) &&
      pawn?.type === "p" &&
      pawn.color !== this.turn &&
      this.pieceAt(square) === undefined &&
      this.pieceAt(square + forward) === undefined
    );
  }
}

assertInternals();
