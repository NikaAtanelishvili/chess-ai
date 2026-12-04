/**
 * Monte Carlo tree search: PUCT with batched leaf evaluation, virtual loss and tree reuse,
 * the port of src/chessnet/search/mcts.py, held to it by the search vectors
 * (test/golden/search.json): the same visits, move and values with the same evaluator.
 *
 * Values are expected outcomes in [-1, 1]. A node's `valueSum` is seen from the player who
 * made the move into it, so a parent compares its children's mean values directly, and
 * `backup` negates the value at every ply. Each node also sums the probability of a draw (as
 * Leela does), which is the same for both players, so `backup` adds it unchanged; the result
 * reports win, draw and loss chances from the two, with win - loss equal to the value. The
 * draws are only reported: they take no part in choosing moves.
 *
 * Terminal positions are scored without the network (`terminalValue`): checkmate is -1 for
 * the side to move, with no chance of a draw; stalemate, insufficient material, threefold
 * repetition and the 50-move rule are certain draws. Repetitions are counted over the real game: the search plays its moves on
 * a copy of the game that keeps every move. The root itself is always searched, even where a
 * draw could be claimed.
 */
import type { Move, Position } from "../core/chess.ts";
import { encodePosition, INPUT_SIZE } from "../core/encoding.ts";
import { moveIndices } from "../core/moves.ts";
import { terminalValue } from "../core/rules.ts";

/** PUCT settings. */
export interface SearchConfig {
  /** Weight of the prior-driven exploration term. */
  readonly cPuct: number;
  /** Unvisited children score the parent's value minus this. */
  readonly fpuReduction: number;
  /** Leaves evaluated together in one network call. */
  readonly batchSize: number;
}

export const DEFAULT_CONFIG: SearchConfig = { cPuct: 2.0, fpuReduction: 0.2, batchSize: 16 };

/** A position waiting for the network: what it sees, and the legal moves' policy indices. */
export interface Leaf {
  /** Equal for two leaves exactly when the network sees the same input. */
  readonly key: bigint;
  /** The 19 x 8 x 8 input planes. */
  readonly planes: Float32Array;
  /** The policy index of each legal move, in the order of `Position.legalMoves()`. */
  readonly indices: Int32Array;
}

/** An evaluation of one leaf, from its side to move's perspective. */
export interface Evaluation {
  /** One prior per legal move, in the leaf's order, summing to 1. */
  readonly priors: ArrayLike<number>;
  /** Expected outcome in [-1, 1]: P(win) - P(loss). */
  readonly value: number;
  /** P(draw). */
  readonly draw: number;
}

/** Win, draw and loss chances, in that order. */
export type Wdl = readonly [win: number, draw: number, loss: number];

/** Anything that evaluates leaves for the search: the network, or a test stub. */
export interface Evaluator {
  evaluate(leaves: readonly Leaf[]): Promise<Evaluation[]>;
  /** Positions the network itself has evaluated so far (not cache hits), if it counts them. */
  readonly positions?: number;
}

/** What the network sees: the position (repetition key) and the halfmove clock up to 100. */
export function leafKey(position: Position): bigint {
  return (position.key() << 7n) | BigInt(Math.min(position.halfmoveClock, 100));
}

/** The leaf of a position: its planes, legal moves' indices and key. */
export function leafOf(position: Position): Leaf {
  const planes = new Float32Array(INPUT_SIZE);
  encodePosition(position, planes);
  return { key: leafKey(position), planes, indices: moveIndices(position) };
}

/** A position in the search tree, reached from its parent by one move. */
export class Node {
  visits = 0;
  /** For the player who made the move into this node. */
  valueSum = 0;
  /** The probability of a draw, the same for both players. */
  drawSum = 0;
  /** Selections through this node still waiting for an evaluation. */
  virtual = 0;
  /** The legal moves and their nodes, in python-chess's order; null until expanded. */
  moves: Move[] | null = null;
  children: Node[] | null = null;
  /** The game is over here: the value for the side to move. */
  terminal: number | null = null;
  /** Waiting for the network call in progress. */
  pending = false;
  readonly prior: number;

  constructor(prior: number) {
    this.prior = prior;
  }

  /** Mean value for the player who made the move into this node; 0 if unvisited. */
  get q(): number {
    return this.visits ? this.valueSum / this.visits : 0;
  }

  /** Mean probability of a draw; 0 if unvisited. */
  get d(): number {
    return this.visits ? this.drawSum / this.visits : 0;
  }
}

/** The outcome of one search, seen from the side to move at the root. */
export interface SearchResult {
  /** The most visited root move. */
  readonly move: Move;
  /** Every root move with its visits, in python-chess's order. */
  readonly visits: readonly { readonly move: Move; readonly visits: number }[];
  /** Expected outcome for the side to move. */
  readonly value: number;
  /** Expected outcome for the side to move after `move`. */
  readonly moveValue: number;
  /** Win, draw and loss chances of `value`. */
  readonly wdl: Wdl;
  /** Win, draw and loss chances of `moveValue`. */
  readonly moveWdl: Wdl;
  /** `move` checkmates. */
  readonly mateInOne: boolean;
  /** The principal variation: the most visited line. */
  readonly pv: readonly Move[];
  /** Playouts in this search (each adds one visit to the root). */
  readonly playouts: number;
  /** Root visits, including those of a reused tree. */
  readonly nodes: number;
  readonly seconds: number;
}

/** The probability of a draw in a finished game of `value`: 0 after a checkmate (-1), 1 after a draw (0). */
export function terminalDraw(value: number): number {
  return 1 - Math.abs(value);
}

/**
 * Win, draw and loss chances from an expected outcome `value` = win - loss and the
 * probability of a `draw` (rounding below 0 is clipped).
 */
export function wdlOf(value: number, draw: number): Wdl {
  return [Math.max(0, (1 + value - draw) / 2), draw, Math.max(0, (1 - value - draw) / 2)];
}

/**
 * Add a leaf's `value` (for its side to move) and its probability of a `draw` to every node
 * on `path`, root first. The sign of the value flips at every ply, because each node keeps
 * the value for the player who made the move into it; a draw is a draw for both players, so
 * it does not.
 */
export function backup(path: readonly Node[], value: number, draw: number): void {
  let v = value;
  for (let i = path.length - 1; i >= 0; i--) {
    v = -v;
    const node = path[i] as Node;
    node.visits += 1;
    node.valueSum += v;
    node.drawSum += draw;
  }
}

/** The index of the child with the most visits (ties: better mean value, then larger prior; then the first). */
export function mostVisited(node: Node): number {
  const children = node.children;
  if (!children || children.length === 0) throw new Error("the node has no children");
  let best = 0;
  for (let i = 1; i < children.length; i++) {
    const a = children[i] as Node;
    const b = children[best] as Node;
    if (a.visits > b.visits || (a.visits === b.visits && (a.q > b.q || (a.q === b.q && a.prior > b.prior)))) {
      best = i;
    }
  }
  return best;
}

export interface SearchOptions {
  readonly simulations?: number;
  /** Seconds. */
  readonly movetime?: number;
  readonly signal?: AbortSignal;
  /** Stop at this many root visits (bounds memory). */
  readonly maxNodes?: number;
  readonly onProgress?: (result: SearchResult) => void;
  /** Seconds between progress reports. */
  readonly progressInterval?: number;
}

const now = () => performance.now() / 1000;

/** Seconds between yields to the event loop, so that a stop message is handled mid-search. */
const YIELD_INTERVAL = 0.025;
let channel: MessageChannel | undefined;
const waiting: (() => void)[] = [];

/** Let queued tasks (a stop message) run, without a timer's minimum delay. */
export function yieldToEventLoop(): Promise<void> {
  if (typeof setImmediate === "function") return new Promise((resolve) => setImmediate(resolve)); // Node
  const scheduler = (globalThis as { scheduler?: { yield?: () => Promise<void> } }).scheduler;
  if (scheduler?.yield) return scheduler.yield();
  if (channel === undefined) {
    channel = new MessageChannel();
    channel.port1.onmessage = () => waiting.shift()?.();
  }
  const port = channel.port2;
  return new Promise((resolve) => {
    waiting.push(resolve);
    port.postMessage(null);
  });
}

/**
 * PUCT search over positions, reusing the subtree of the moves actually played. Each call
 * of `search` adds playouts to the tree of the given position; if it continues the game of
 * the previous search, the tree below the moves played since is kept.
 */
export class MCTS {
  readonly evaluator: Evaluator;
  readonly config: SearchConfig;
  root: Node | null = null;
  #rootGame: { initialFen: string; moves: string[] } | null = null;

  constructor(evaluator: Evaluator, config: Partial<SearchConfig> = {}) {
    const merged = { ...DEFAULT_CONFIG, ...config };
    if (!(merged.cPuct > 0) || !(merged.fpuReduction >= 0) || !(merged.batchSize >= 1)) {
      throw new RangeError(`invalid search settings: ${JSON.stringify(merged)}`);
    }
    this.evaluator = evaluator;
    this.config = merged;
  }

  /**
   * Search `position` until the first of: `simulations` playouts, `movetime` seconds, the
   * signal aborting, or `maxNodes` root visits. Give at least one of `simulations`,
   * `movetime` and `signal`. The first playout always runs, so there is a move to play even
   * if the signal has already aborted. `position` is left as it was.
   */
  async search(position: Position, options: SearchOptions): Promise<SearchResult> {
    const { simulations, movetime, signal, maxNodes, onProgress, progressInterval = 1 } = options;
    if (simulations === undefined && movetime === undefined && signal === undefined) {
      throw new RangeError("give simulations, movetime or a stop signal");
    }
    if (simulations !== undefined && !(simulations >= 1)) {
      throw new RangeError(`simulations must be positive, not ${simulations}`);
    }
    if (position.legalMoves().length === 0) throw new RangeError("no legal moves: the game is over");
    const root = this.#setRoot(position);
    const game = position.clone(); // keeps the moves, so repetitions include the real game
    const started = now();
    let lastReport = started;
    let lastYield = started;
    let playouts = 0;
    for (;;) {
      let limit = this.config.batchSize;
      if (simulations !== undefined) limit = Math.min(limit, simulations - playouts);
      playouts += await this.#runBatch(root, game, limit);
      let time = now();
      if (time - lastYield >= YIELD_INTERVAL) {
        await yieldToEventLoop();
        time = lastYield = now();
      }
      if (
        (simulations !== undefined && playouts >= simulations) ||
        (movetime !== undefined && time - started >= movetime) ||
        signal?.aborted ||
        (maxNodes !== undefined && root.visits >= maxNodes)
      ) {
        break;
      }
      if (onProgress !== undefined && time - lastReport >= progressInterval) {
        onProgress(this.#result(root, playouts, time - started));
        lastReport = time;
      }
    }
    return this.#result(root, playouts, now() - started);
  }

  /** The most visited line from the root. */
  principalVariation(): Move[] {
    const line: Move[] = [];
    let node = this.root;
    while (node?.children && node.children.length > 0 && node.visits > 1) {
      const best = mostVisited(node);
      const child = node.children[best] as Node;
      if (child.visits === 0) break;
      line.push((node.moves as Move[])[best] as Move);
      node = child;
    }
    return line;
  }

  /** Forget the tree (a new game). */
  reset(): void {
    this.root = null;
    this.#rootGame = null;
  }

  #setRoot(position: Position): Node {
    const node = this.#reusableNode(position) ?? new Node(1);
    node.terminal = null; // the root is searched even where a draw could be claimed
    this.root = node;
    this.#rootGame = { initialFen: position.initialFen, moves: position.moves.map((move) => move.uci) };
    return node;
  }

  /** The node of `position` in the current tree, if `position` continues its game. */
  #reusableNode(position: Position): Node | null {
    const old = this.#rootGame;
    let node = this.root;
    if (node === null || old === null || position.initialFen !== old.initialFen) return null;
    const moves = position.moves;
    if (moves.length < old.moves.length || old.moves.some((uci, i) => moves[i]?.uci !== uci)) return null;
    for (let i = old.moves.length; i < moves.length; i++) {
      const uci = (moves[i] as Move).uci;
      const k = node.moves?.findIndex((move) => move.uci === uci) ?? -1;
      if (k < 0) return null;
      node = (node.children as Node[])[k] as Node;
    }
    return node;
  }

  #selectChild(node: Node): number {
    const children = node.children as Node[];
    const explore = this.config.cPuct * Math.sqrt(Math.max(node.visits + node.virtual, 1));
    const unvisited = -node.q - this.config.fpuReduction; // the parent's value for its mover
    let bestScore = -Infinity;
    let best = 0;
    for (let i = 0; i < children.length; i++) {
      const child = children[i] as Node;
      const visits = child.visits + child.virtual;
      // Each pending selection counts as a loss for the player who chose the child.
      const mean = visits ? (child.valueSum - child.virtual) / visits : unvisited;
      const score = mean + (explore * child.prior) / (1 + visits);
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    return best;
  }

  /** Up to `limit` playouts that share one network call; returns how many finished. */
  async #runBatch(root: Node, game: Position, limit: number): Promise<number> {
    const leaves: { path: Node[]; moves: Move[]; leaf: Leaf }[] = [];
    let finished = 0;
    for (let n = 0; n < limit; n++) {
      let node = root;
      const path = [root];
      let pushed = 0;
      while (node.children !== null && node.terminal === null) {
        const k = this.#selectChild(node);
        game.push((node.moves as Move[])[k] as Move);
        node = node.children[k] as Node;
        path.push(node);
        pushed++;
      }
      const collided = node.pending;
      if (node.terminal !== null) {
        backup(path, node.terminal, terminalDraw(node.terminal));
        finished++;
      } else if (!collided) {
        const value = pushed ? terminalValue(game) : null;
        if (value !== null) {
          node.terminal = value;
          backup(path, value, terminalDraw(value));
          finished++;
        } else {
          node.pending = true;
          for (const visited of path) visited.virtual++;
          leaves.push({ path, moves: game.legalMoves(), leaf: leafOf(game) });
        }
      }
      for (let i = 0; i < pushed; i++) game.pop();
      if (collided) break; // the leaf is already waiting in this batch
    }
    if (leaves.length > 0) {
      const evaluations = await this.evaluator.evaluate(leaves.map(({ leaf }) => leaf));
      leaves.forEach(({ path, moves }, i) => {
        const evaluation = evaluations[i] as Evaluation;
        const leaf = path[path.length - 1] as Node;
        leaf.moves = moves;
        leaf.children = Array.from(moves, (_, k) => new Node(evaluation.priors[k] as number));
        leaf.pending = false;
        for (const visited of path) visited.virtual--;
        backup(path, evaluation.value, evaluation.draw);
        finished++;
      });
    }
    return finished;
  }

  #result(root: Node, playouts: number, seconds: number): SearchResult {
    const children = root.children as Node[];
    const moves = root.moves as Move[];
    const best = mostVisited(root);
    const chosen = children[best] as Node;
    const value = -root.q;
    const draw = root.d;
    const moveValue = chosen.visits ? chosen.q : value;
    const moveDraw = chosen.visits ? chosen.d : draw;
    return {
      move: moves[best] as Move,
      visits: moves.map((move, i) => ({ move, visits: (children[i] as Node).visits })),
      value,
      moveValue,
      wdl: wdlOf(value, draw),
      moveWdl: wdlOf(moveValue, moveDraw),
      mateInOne: chosen.terminal === -1,
      pv: this.principalVariation(),
      playouts,
      nodes: root.visits,
      seconds,
    };
  }
}
