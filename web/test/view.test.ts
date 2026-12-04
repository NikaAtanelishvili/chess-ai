import { describe, expect, test } from "vitest";
import type { Outcome } from "../src/app/game.ts";
import {
  coordinates,
  memoryShare,
  overText,
  rematchLabel,
  resultLine,
  runningOn,
  threadsText,
} from "../src/app/view.ts";

describe("the game-over dialog", () => {
  test.each<[Outcome, "w" | "b", number, number, string, string]>([
    [{ result: "1-0", reason: "checkmate" }, "w", 13, 7, "You win", "Checkmate in 7 moves."],
    [{ result: "1-0", reason: "checkmate" }, "b", 1, 1, "chessnet wins", "Checkmate in 1 move."],
    [{ result: "0-1", reason: "resignation" }, "w", 27, 14, "chessnet wins", "You resigned on move 14."],
    [{ result: "0-1", reason: "resignation" }, "b", 10, 6, "You win", "chessnet resigned on move 6."],
    [
      { result: "1/2-1/2", reason: "threefold repetition" },
      "w",
      36,
      19,
      "Draw",
      "Threefold repetition after 18 moves.",
    ],
    [{ result: "1/2-1/2", reason: "stalemate" }, "b", 1, 1, "Draw", "Stalemate after 1 move."],
    [
      { result: "1/2-1/2", reason: "insufficient material" },
      "w",
      80,
      41,
      "Draw",
      "Insufficient material after 40 moves.",
    ],
    [{ result: "1/2-1/2", reason: "50-move rule" }, "w", 120, 61, "Draw", "The 50-move rule after 60 moves."],
  ])("%o for %s after %i plies", (outcome, player, plies, moveNumber, title, reason) => {
    expect(overText(outcome, player, plies, moveNumber)).toEqual({ title, reason });
  });

  test("Rematch swaps colours", () => {
    expect(rematchLabel("w")).toBe("Rematch as Black");
    expect(rematchLabel("b")).toBe("Rematch as White");
  });
});

describe("the result under the moves", () => {
  test.each<[Outcome, "w" | "b", string, string]>([
    [{ result: "1-0", reason: "checkmate" }, "w", "1–0", "Checkmate"],
    [{ result: "0-1", reason: "resignation" }, "w", "0–1", "You resigned"],
    [{ result: "1-0", reason: "resignation" }, "w", "1–0", "chessnet resigned"],
    [{ result: "1/2-1/2", reason: "threefold repetition" }, "b", "½–½", "Draw by repetition"],
    [{ result: "1/2-1/2", reason: "stalemate" }, "w", "½–½", "Stalemate"],
    [{ result: "1/2-1/2", reason: "insufficient material" }, "w", "½–½", "Insufficient material"],
    [{ result: "1/2-1/2", reason: "50-move rule" }, "w", "½–½", "Draw by the 50-move rule"],
  ])("%o for %s", (outcome, player, score, reason) => {
    expect(resultLine(outcome, player)).toEqual({ score, reason });
  });
});

describe("the engine info", () => {
  test("where the network runs and the threads", () => {
    expect(runningOn("webgpu", "fp16")).toBe("Graphics card (WebGPU)");
    expect(runningOn("webgpu", "fp32")).toBe("Graphics card (WebGPU, float32)");
    expect(runningOn("wasm", undefined)).toBe("Processor (WebAssembly)");
    expect(threadsText("webgpu", 4)).toBe("4 (fallback only)");
    expect(threadsText("wasm", 2)).toBe("2");
  });

  test("the share answered from memory", () => {
    expect(memoryShare(0, 0)).toBe("–");
    expect(memoryShare(100, 82)).toBe("18%");
    expect(memoryShare(32, 32)).toBe("0%");
  });
});

test("the coordinates follow the board's orientation", () => {
  expect(coordinates("w")).toEqual({
    ranks: ["8", "7", "6", "5", "4", "3", "2", "1"],
    files: ["a", "b", "c", "d", "e", "f", "g", "h"],
  });
  expect(coordinates("b")).toEqual({
    ranks: ["1", "2", "3", "4", "5", "6", "7", "8"],
    files: ["h", "g", "f", "e", "d", "c", "b", "a"],
  });
});
