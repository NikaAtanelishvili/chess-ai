/**
 * A game against the engine: the moves from a starting FEN, the side the player has, how
 * it ended, takebacks and the PGN. The board, the engine and the panels follow it.
 */
import { type Move, Position, START_FEN } from "../core/chess.ts";

export type Color = "w" | "b";

export type Outcome =
  | { readonly result: "1-0" | "0-1"; readonly reason: "checkmate" | "resignation" }
  | {
      readonly result: "1/2-1/2";
      readonly reason: "stalemate" | "insufficient material" | "threefold repetition" | "50-move rule";
    };

/** How a finished game reads to the player: "You win", "chessnet wins" or "Draw — <reason>". */
export function outcomeMessage(outcome: Outcome, player: Color): { title: string; detail: string } {
  if (outcome.result === "1/2-1/2") return { title: `Draw — ${outcome.reason}`, detail: outcome.result };
  const winner: Color = outcome.result === "1-0" ? "w" : "b";
  const how =
    outcome.reason === "checkmate" ? "By checkmate" : winner === player ? "chessnet resigned" : "You resigned";
  return { title: winner === player ? "You win" : "chessnet wins", detail: `${how}. ${outcome.result}` };
}

export class Game {
  readonly startFen: string;
  readonly player: Color;
  #position: Position;
  #resigned: Color | null = null;

  constructor(player: Color = "w", startFen: string = START_FEN) {
    this.#position = Position.fromFen(startFen);
    this.startFen = this.#position.fen();
    this.player = player;
  }

  get position(): Position {
    return this.#position;
  }

  /** The moves played, in UCI. */
  get moves(): string[] {
    return this.#position.moves.map((move) => move.uci);
  }

  /** The moves played, in SAN. */
  get sanMoves(): string[] {
    const replay = Position.fromFen(this.startFen);
    return this.#position.moves.map((move) => {
      const legal = replay.moveFromUci(move.uci) as Move;
      const san = replay.san(legal);
      replay.push(legal);
      return san;
    });
  }

  get turn(): Color {
    return this.#position.turn;
  }

  get playerToMove(): boolean {
    return this.outcome === null && this.turn === this.player;
  }

  get engineToMove(): boolean {
    return this.outcome === null && this.turn !== this.player;
  }

  get outcome(): Outcome | null {
    const position = this.#position;
    if (this.#resigned !== null) return { result: this.#resigned === "w" ? "0-1" : "1-0", reason: "resignation" };
    if (position.isCheckmate()) return { result: position.turn === "w" ? "0-1" : "1-0", reason: "checkmate" };
    if (position.isStalemate()) return { result: "1/2-1/2", reason: "stalemate" };
    if (position.isInsufficientMaterial()) return { result: "1/2-1/2", reason: "insufficient material" };
    if (position.isRepetition(3)) return { result: "1/2-1/2", reason: "threefold repetition" };
    if (position.isFiftyMoves()) return { result: "1/2-1/2", reason: "50-move rule" };
    return null;
  }

  /** The legal moves of the piece on `square` ("e2"), for the board's markers. */
  movesFrom(square: string): Move[] {
    return this.#position.legalMoves().filter((move) => move.uci.startsWith(square));
  }

  /** Whether moving from one square to another is a promotion (the board then asks for the piece). */
  isPromotion(from: string, to: string): boolean {
    return this.movesFrom(from).some((move) => move.uci.slice(2, 4) === to && move.promotion !== undefined);
  }

  /** Play a move (UCI); returns its SAN, or undefined if it is not legal or the game is over. */
  play(uci: string): string | undefined {
    if (this.outcome !== null) return undefined;
    const move = this.#position.moveFromUci(uci);
    if (move === undefined) return undefined;
    const san = this.#position.san(move);
    this.#position.push(move);
    return san;
  }

  /**
   * Take back the player's last move, and the engine's reply if it made one. Returns how
   * many moves were taken back (none before the player's first move).
   */
  undo(): number {
    if (this.#resigned !== null) return 0;
    const position = this.#position;
    const startTurn = Position.fromFen(this.startFen).turn;
    const playerMoves = position.moves.filter((_, ply) => (ply % 2 === 0) === (startTurn === this.player)).length;
    if (playerMoves === 0) return 0;
    let taken = 0;
    while (position.ply > 0) {
      position.pop();
      taken++;
      if (this.turn === this.player) break; // the move taken back was the player's
    }
    return taken;
  }

  resign(): void {
    if (this.outcome === null) this.#resigned = this.player;
  }
}
