/**
 * Game-ending positions and the policy's safety rules: ports of `terminal_value`
 * (src/chessnet/search/mcts.py) and `safe_policy_move` (src/chessnet/engine/player.py).
 */
import type { Move, Position } from "./chess.ts";

/**
 * The result for the side to move if the game is over, counting claimable draws: -1 if it
 * is checkmated; 0 for stalemate, insufficient material, the 50-move rule or a threefold
 * repetition; otherwise null.
 */
export function terminalValue(position: Position): number | null {
  if (position.legalMoves().length === 0) return position.isCheck() ? -1 : 0;
  if (position.isInsufficientMaterial() || position.isFiftyMoves() || position.isRepetition(3)) return 0;
  return null;
}

/**
 * The most likely move after these rules, in prior order (`priors[i]` belongs to `moves[i]`):
 *
 * 1. a move that checkmates, if there is one;
 * 2. when the side to move is better (`value` above 0), the first move that neither
 *    stalemates nor leaves a threefold repetition to claim, since a draw would give the
 *    advantage away;
 * 3. otherwise the most likely move. Also when every move would draw.
 *
 * Equal priors keep the order of `moves`. `position` is restored before returning.
 */
export function safePolicyMove(
  position: Position,
  moves: readonly Move[],
  priors: ArrayLike<number>,
  value: number,
): Move {
  if (moves.length === 0 || moves.length !== priors.length) {
    throw new RangeError(`need a prior for each of at least one move, not ${priors.length} for ${moves.length}`);
  }
  const ranked = moves
    .map((move, index) => ({ move, prior: priors[index] as number, index }))
    .sort((a, b) => b.prior - a.prior || a.index - b.index)
    .map(({ move }) => move);
  for (const move of ranked) {
    position.push(move);
    const mates = position.isCheckmate();
    position.pop();
    if (mates) return move;
  }
  const best = ranked[0] as Move;
  if (value <= 0) return best;
  for (const move of ranked) {
    position.push(move);
    const unsafe = position.isStalemate() || position.canClaimThreefoldRepetition();
    position.pop();
    if (!unsafe) return move;
  }
  return best;
}
