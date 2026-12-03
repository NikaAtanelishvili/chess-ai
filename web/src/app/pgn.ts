/** The game in PGN, for copying and downloading. */
import { START_FEN } from "../core/chess.ts";
import type { Game } from "./game.ts";

export const ENGINE_NAME = "chessnet";

export function toPgn(game: Game, date: Date = new Date(), site = "chessnet in the browser"): string {
  const result = game.outcome?.result ?? "*";
  const day = date.toISOString().slice(0, 10).replaceAll("-", ".");
  const [white, black] = game.player === "w" ? ["Player", ENGINE_NAME] : [ENGINE_NAME, "Player"];
  const headers: [string, string][] = [
    ["Event", "Casual game"],
    ["Site", site],
    ["Date", day],
    ["Round", "-"],
    ["White", white],
    ["Black", black],
    ["Result", result],
  ];
  if (game.startFen !== START_FEN) headers.push(["SetUp", "1"], ["FEN", game.startFen]);
  if (game.outcome) headers.push(["Termination", game.outcome.reason]);
  const [, startTurn, , , , startNumber] = game.startFen.split(" ") as string[]; // a full FEN
  let number = Number(startNumber);
  let turn = startTurn;
  const tokens: string[] = [];
  game.sanMoves.forEach((san, i) => {
    if (turn === "w") tokens.push(`${number}.`);
    else if (i === 0) tokens.push(`${number}...`);
    tokens.push(san);
    if (turn === "b") number++;
    turn = turn === "w" ? "b" : "w";
  });
  tokens.push(result);
  // Lines of at most 80 characters, as PGN export format asks.
  const lines: string[] = [];
  let line = "";
  for (const token of tokens) {
    if (line && line.length + 1 + token.length > 80) {
      lines.push(line);
      line = token;
    } else line = line ? `${line} ${token}` : token;
  }
  lines.push(line);
  const quote = (value: string) => value.replaceAll("\\", "\\\\").replaceAll('"', '\\"');
  return `${headers.map(([key, value]) => `[${key} "${quote(value)}"]`).join("\n")}\n\n${lines.join("\n")}\n`;
}
