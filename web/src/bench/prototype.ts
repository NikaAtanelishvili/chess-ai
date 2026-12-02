/**
 * A quick PUCT search for the browser speed test only: batched leaf evaluation with
 * virtual loss, on the engine's core modules (rules, encoding, move index). It is not the
 * engine's search, which follows src/chessnet/search/mcts.py with parity tests.
 *
 * The speed test's first version also timed chess.js's public API and carried its own
 * encoder; that code is in commit c8ba544 (web/src/bench/prototype.ts).
 */
import type { Move, Position } from "../core/chess.ts";
import { encodePosition, INPUT_SIZE } from "../core/encoding.ts";
import { moveIndices, POLICY_SIZE } from "../core/moves.ts";
import { terminalValue } from "../core/rules.ts";
import { legalPriors, scalarValue } from "../core/value.ts";

export { POLICY_SIZE };
export const PLANES = INPUT_SIZE / 64;

export type Evaluate = (
  planes: Float32Array,
  count: number,
) => Promise<{
  policy: Float32Array;
  value: Float32Array;
}>;

class Node {
  visits = 0;
  valueSum = 0; // from the view of the player who moved into this node
  virtual = 0;
  children: Node[] | null = null;
  moves: Move[] = [];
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
  // `value` is for the side to move at the leaf; the leaf's own sum is for the other side.
  let sign = -1;
  for (let i = path.length - 1; i >= 0; i--) {
    const node = path[i] as Node;
    node.visits += 1;
    node.valueSum += sign * value;
    sign = -sign;
  }
}

/** Run `simulations` playouts from `position`, `batch` leaves per network call. */
export async function search(
  position: Position,
  simulations: number,
  batch: number,
  evaluate: Evaluate,
): Promise<{ playouts: number; evaluations: number; best: string }> {
  const root = new Node(1);
  const planes = new Float32Array(batch * INPUT_SIZE);
  let evaluations = 0;
  while (root.visits < simulations) {
    const leaves: { path: Node[]; indices: Int32Array }[] = [];
    const goal = Math.min(batch, simulations - root.visits);
    let attempts = 0;
    while (leaves.length < goal && attempts < goal * 2) {
      attempts++;
      const path = [root];
      let node = root;
      let depth = 0;
      while (node.children && node.terminal === null) {
        const index = select(node);
        position.push(node.moves[index] as Move);
        depth++;
        node = node.children[index] as Node;
        path.push(node);
      }
      if (node.terminal !== null || node.pending) {
        if (node.terminal !== null) backup(path, node.terminal);
        for (let i = 0; i < depth; i++) position.pop();
        if (node.pending) break; // a collision: evaluate what is collected
        continue;
      }
      const over = depth > 0 ? terminalValue(position) : null;
      if (over !== null) {
        node.terminal = over;
        backup(path, over);
      } else {
        node.moves = position.legalMoves();
        encodePosition(position, planes, leaves.length * INPUT_SIZE);
        node.pending = true;
        for (const visited of path) visited.virtual += 1;
        leaves.push({ path, indices: moveIndices(position, node.moves) });
      }
      for (let i = 0; i < depth; i++) position.pop();
    }
    if (leaves.length === 0) continue;
    const { policy, value } = await evaluate(planes, leaves.length);
    evaluations += leaves.length;
    leaves.forEach(({ path, indices }, index) => {
      const leaf = path[path.length - 1] as Node;
      const priors = legalPriors(policy, indices, index * POLICY_SIZE);
      leaf.children = Array.from(priors, (prior) => new Node(prior));
      leaf.pending = false;
      for (const visited of path) visited.virtual -= 1;
      backup(path, scalarValue(value, index * 3));
    });
  }
  const children = root.children ?? [];
  let best = 0;
  children.forEach((child, index) => {
    if (child.visits > (children[best] as Node).visits) best = index;
  });
  return { playouts: root.visits, evaluations, best: root.moves[best]?.uci ?? "-" };
}
