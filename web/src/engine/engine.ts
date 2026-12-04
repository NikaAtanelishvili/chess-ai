/**
 * The engine behind the Web Worker and the Node UCI wrapper: a game, its search tree and the
 * evaluator. `position` sets the game (FEN plus moves, so repetitions count), `go` searches
 * it with a playout or time budget, or answers with the policy-safe move at once, and `stop`
 * ends a search early, which still answers with a move.
 */
import { type Move, Position } from "../core/chess.ts";
import { safePolicyMove } from "../core/rules.ts";
import { type Evaluator, leafOf, MCTS, type SearchConfig, type SearchResult, type Wdl, wdlOf } from "./mcts.ts";

export interface GoOptions {
  /** Playouts. */
  readonly simulations?: number;
  /** Seconds. */
  readonly movetime?: number;
  /** The policy-safe move without a search (the "Instant" strength). */
  readonly policy?: boolean;
  /**
   * Stop once the tree's root has this many visits, counting those reused from earlier
   * searches (UCI's `go nodes`): bounds the tree's memory. The first batch always runs.
   */
  readonly nodes?: number;
}

/** A search's state (interim or final), from the side to move's perspective. */
export interface SearchInfo {
  readonly move: string;
  readonly san: string;
  /** Expected outcome for the side to move, in [-1, 1]. */
  readonly value: number;
  /** Win, draw and loss chances for the side to move (win - loss is `value`). */
  readonly wdl: Wdl;
  /** The expected line, in UCI and SAN. */
  readonly pv: readonly string[];
  readonly pvSan: readonly string[];
  /**
   * Playouts this search added to the tree. A playout ends at a new leaf (evaluated by the
   * network, or answered from the evaluator's cache when the position was seen before, in
   * this game or an earlier one) or at a finished game (checkmate or a draw), which needs
   * no evaluation; so playouts can run far faster than the network.
   */
  readonly playouts: number;
  /** Positions the network evaluated in this search: playouts minus cache hits and finished games. */
  readonly evaluated: number;
  readonly nodes: number;
  readonly seconds: number;
  readonly playoutsPerSecond: number;
  /** The network's speed in this search: `evaluated` per second. */
  readonly evaluatedPerSecond: number;
}

export class Engine {
  readonly evaluator: Evaluator;
  readonly mcts: MCTS;
  #game: Position = Position.fromFen();
  #search: AbortController | null = null;

  constructor(evaluator: Evaluator, config: Partial<SearchConfig> = {}) {
    this.evaluator = evaluator;
    this.mcts = new MCTS(evaluator, config);
  }

  get game(): Position {
    return this.#game;
  }

  get searching(): boolean {
    return this.#search !== null;
  }

  /** Forget the search tree. */
  newGame(): void {
    this.mcts.reset();
    this.#game = Position.fromFen();
  }

  /** The game: a FEN (default: the start) and the moves played from it, in UCI. */
  position(fen?: string, moves: readonly string[] = []): void {
    const game = Position.fromFen(fen);
    for (const uci of moves) {
      const move = game.moveFromUci(uci);
      if (move === undefined) throw new RangeError(`illegal move ${uci} in ${game.fen()}`);
      game.push(move);
    }
    this.#game = game;
  }

  /** Search the game's position (or take the policy-safe move); `onProgress` gets interim results. */
  async go(options: GoOptions, onProgress?: (info: SearchInfo) => void, progressInterval = 0.25): Promise<SearchInfo> {
    if (this.#search !== null) throw new Error("a search is already running");
    const game = this.#game;
    if (game.legalMoves().length === 0) throw new RangeError("no legal moves: the game is over");
    const controller = new AbortController();
    this.#search = controller;
    const evaluatedBefore = this.evaluator.positions ?? 0;
    try {
      if (options.policy) return await this.#policyMove(game, evaluatedBefore);
      if (options.simulations === undefined && options.movetime === undefined) {
        throw new RangeError("give simulations, movetime or policy");
      }
      if (options.nodes !== undefined && !(options.nodes >= 1)) {
        throw new RangeError(`nodes must be positive, not ${options.nodes}`);
      }
      const result = await this.mcts.search(game, {
        ...(options.simulations !== undefined && { simulations: options.simulations }),
        ...(options.movetime !== undefined && { movetime: options.movetime }),
        ...(options.nodes !== undefined && { maxNodes: options.nodes }),
        signal: controller.signal,
        ...(onProgress && {
          onProgress: (interim: SearchResult) => onProgress(this.#info(game, interim, evaluatedBefore)),
        }),
        progressInterval,
      });
      return this.#info(game, result, evaluatedBefore);
    } finally {
      this.#search = null;
    }
  }

  /** End the search in progress; it still answers with its best move so far. */
  stop(): void {
    this.#search?.abort();
  }

  async #policyMove(game: Position, evaluatedBefore: number): Promise<SearchInfo> {
    const started = performance.now();
    const [evaluation] = await this.evaluator.evaluate([leafOf(game)]);
    if (evaluation === undefined) throw new Error("the evaluator returned nothing");
    const moves = game.legalMoves();
    const move = safePolicyMove(game, moves, evaluation.priors, evaluation.value);
    const seconds = (performance.now() - started) / 1000;
    return {
      move: move.uci,
      san: game.san(move),
      value: evaluation.value,
      wdl: wdlOf(evaluation.value, evaluation.draw),
      pv: [move.uci],
      pvSan: [game.san(move)],
      playouts: 0,
      evaluated: (this.evaluator.positions ?? 0) - evaluatedBefore,
      nodes: 0,
      seconds,
      playoutsPerSecond: 0,
      evaluatedPerSecond: 0,
    };
  }

  #info(game: Position, result: SearchResult, evaluatedBefore: number): SearchInfo {
    const line = game.clone();
    const pvSan: string[] = [];
    for (const move of result.pv) {
      pvSan.push(line.san(move as Move));
      line.push(move);
    }
    const evaluated = (this.evaluator.positions ?? 0) - evaluatedBefore;
    const seconds = Math.max(result.seconds, 1e-9);
    return {
      move: result.move.uci,
      san: game.san(result.move),
      value: result.value,
      wdl: result.wdl,
      pv: result.pv.map((move) => move.uci),
      pvSan,
      playouts: result.playouts,
      evaluated,
      nodes: result.nodes,
      seconds: result.seconds,
      playoutsPerSecond: result.playouts / seconds,
      evaluatedPerSecond: evaluated / seconds,
    };
  }
}
