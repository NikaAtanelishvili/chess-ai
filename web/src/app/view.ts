/**
 * Words and labels the page shows that depend on the game or the engine: the game-over
 * dialog, the result under the moves, the engine info and the coordinates beside the board.
 */
import type { Color, Outcome } from "./game.ts";

const COLOUR_NAME: Record<Color, string> = { w: "White", b: "Black" };

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

/** The game-over dialog: "You win", "chessnet wins" or "Draw", and one line on how. */
export function overText(
  outcome: Outcome,
  player: Color,
  plies: number,
  moveNumber: number,
): { title: string; reason: string } {
  const moves = plural(Math.ceil(plies / 2), "move");
  if (outcome.result === "1/2-1/2") {
    const how: Record<typeof outcome.reason, string> = {
      stalemate: "Stalemate",
      "insufficient material": "Insufficient material",
      "threefold repetition": "Threefold repetition",
      "50-move rule": "The 50-move rule",
    };
    return { title: "Draw", reason: `${how[outcome.reason]} after ${moves}.` };
  }
  const winner: Color = outcome.result === "1-0" ? "w" : "b";
  const title = winner === player ? "You win" : "chessnet wins";
  if (outcome.reason === "checkmate") return { title, reason: `Checkmate in ${moves}.` };
  const who = winner === player ? "chessnet" : "You";
  return { title, reason: `${who} resigned on move ${moveNumber}.` };
}

/** The result under the move list: the score and the reason ("1–0", "Checkmate"). */
export function resultLine(outcome: Outcome, player: Color): { score: string; reason: string } {
  const score = outcome.result === "1-0" ? "1–0" : outcome.result === "0-1" ? "0–1" : "½–½";
  const reason: Record<Outcome["reason"], string> = {
    checkmate: "Checkmate",
    resignation: (outcome.result === "1-0" ? "w" : "b") === player ? "chessnet resigned" : "You resigned",
    stalemate: "Stalemate",
    "insufficient material": "Insufficient material",
    "threefold repetition": "Draw by repetition",
    "50-move rule": "Draw by the 50-move rule",
  };
  return { score, reason: reason[outcome.reason] };
}

/** "Rematch as Black": a rematch swaps colours. */
export function rematchLabel(player: Color): string {
  return `Rematch as ${COLOUR_NAME[player === "w" ? "b" : "w"]}`;
}

/** Where the network runs, for the engine info. */
export function runningOn(provider: string, model: string | undefined): string {
  if (provider !== "webgpu") return "Processor (WebAssembly)";
  return model === "fp32" ? "Graphics card (WebGPU, float32)" : "Graphics card (WebGPU)";
}

/** The CPU threads: on the graphics card they are only the fallback's. */
export function threadsText(provider: string, threads: number): string {
  return provider === "webgpu" ? `${threads} (fallback only)` : String(threads);
}

/** The share of a search's playouts answered without the network ("–" without a search). */
export function memoryShare(playouts: number, evaluated: number): string {
  if (playouts === 0) return "–";
  return `${Math.round((100 * (playouts - evaluated)) / playouts)}%`;
}

/** The labels beside the board, top to bottom and left to right, for its orientation. */
export function coordinates(orientation: Color): { ranks: string[]; files: string[] } {
  const ranks = ["8", "7", "6", "5", "4", "3", "2", "1"];
  const files = ["a", "b", "c", "d", "e", "f", "g", "h"];
  return orientation === "w" ? { ranks, files } : { ranks: ranks.reverse(), files: files.reverse() };
}
