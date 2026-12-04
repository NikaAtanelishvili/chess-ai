/** The app's logic apart from the page: the game, its PGN and the strength presets. */
import { describe, expect, test } from "vitest";
import { markFramed } from "../src/app/framed.ts";
import { Game, outcomeMessage } from "../src/app/game.ts";
import { toPgn } from "../src/app/pgn.ts";
import {
  CALIBRATION_FEN,
  calibrationKey,
  formatPlayouts,
  formatSeconds,
  loadCalibration,
  MAX_CUSTOM_SECONDS,
  MAX_TREE_NODES,
  MIN_SIMULATIONS,
  maxCustomSimulations,
  PRESETS,
  saveCalibration,
  scaledSimulations,
  searchSummary,
  secondsPerMove,
  simulationsFor,
  strengthHint,
  TREE_BYTES_PER_PLAYOUT,
  TREE_MEMORY_BUDGET,
} from "../src/app/strength.ts";
import { START_FEN } from "../src/core/chess.ts";

const play = (game: Game, moves: string[]) => {
  for (const uci of moves) expect(game.play(uci)).toBeDefined();
  return game;
};

describe("the game", () => {
  test("moves, turns, SAN and the board's helpers", () => {
    const game = new Game("w");
    expect([game.playerToMove, game.engineToMove, game.turn]).toEqual([true, false, "w"]);
    expect(game.movesFrom("e2").map((m) => m.uci)).toEqual(["e2e3", "e2e4"]);
    expect(game.play("e2e5")).toBeUndefined();
    play(game, ["e2e4", "e7e5", "g1f3"]);
    expect(game.moves).toEqual(["e2e4", "e7e5", "g1f3"]);
    expect(game.sanMoves).toEqual(["e4", "e5", "Nf3"]);
    expect([game.playerToMove, game.engineToMove]).toEqual([false, true]);
    const promoting = new Game("w", "4k3/1P6/8/8/8/8/8/4K3 w - - 0 1");
    expect(promoting.isPromotion("b7", "b8")).toBe(true);
    expect(promoting.isPromotion("e1", "e2")).toBe(false);
  });

  test.each([
    ["6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", ["a1a8"], { result: "1-0", reason: "checkmate" }],
    ["r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", ["a8a1"], { result: "0-1", reason: "checkmate" }],
    ["7k/8/6K1/8/8/8/8/5Q2 w - - 0 1", ["f1f7"], { result: "1/2-1/2", reason: "stalemate" }],
    [START_FEN, ["e2e4", "e7e5"], null],
    ["8/8/4k3/8/8/4K3/4r3/8 w - - 0 1", ["e3e2"], { result: "1/2-1/2", reason: "insufficient material" }],
    ["4k3/8/8/8/8/8/8/R3K3 w - - 99 80", ["a1a2"], { result: "1/2-1/2", reason: "50-move rule" }],
    [
      START_FEN,
      ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"],
      { result: "1/2-1/2", reason: "threefold repetition" },
    ],
  ])("how a game ends: %s", (fen, moves, outcome) => {
    const game = play(new Game("w", fen), moves);
    expect(game.outcome).toEqual(outcome);
    if (outcome) {
      expect(game.playerToMove || game.engineToMove).toBe(false);
      expect(game.play(game.position.legalMoves()[0]?.uci ?? "a1a1")).toBeUndefined();
    }
  });

  test("resigning", () => {
    const white = new Game("w");
    white.resign();
    expect(white.outcome).toEqual({ result: "0-1", reason: "resignation" });
    expect(white.undo()).toBe(0);
    const black = new Game("b");
    black.resign();
    expect(black.outcome?.result).toBe("1-0");
    const over = new Game("w", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
    over.play("a1a8");
    over.resign(); // the game is already over
    expect(over.outcome?.reason).toBe("checkmate");
  });

  test("taking back: the player's move and the engine's reply", () => {
    const game = play(new Game("w"), ["e2e4", "e7e5"]);
    expect(game.undo()).toBe(2);
    expect(game.moves).toEqual([]);
    expect(game.undo()).toBe(0);
    play(game, ["d2d4"]); // the engine is thinking: only the player's move goes
    expect(game.undo()).toBe(1);
    const black = new Game("b");
    play(black, ["e2e4"]); // the engine opened; nothing of the player's to take back
    expect(black.undo()).toBe(0);
    play(black, ["c7c5", "g1f3"]);
    expect(black.undo()).toBe(2);
    expect(black.moves).toEqual(["e2e4"]);
    const fromBlack = new Game("w", "4k3/8/8/8/8/8/8/R3K3 b - - 0 1");
    play(fromBlack, ["e8d8", "a1a2"]); // the engine moved first, as Black
    expect(fromBlack.undo()).toBe(1);
    expect(fromBlack.moves).toEqual(["e8d8"]);
  });
});

describe("the PGN", () => {
  test("headers, numbered moves, the result", () => {
    const game = play(new Game("w"), ["e2e4", "e7e5", "g1f3"]);
    const pgn = toPgn(game, new Date("2026-12-03T10:00:00Z"), "https://example.org");
    expect(pgn).toContain('[Date "2026.12.03"]');
    expect(pgn).toContain('[Site "https://example.org"]');
    expect(pgn).toContain('[White "Player"]\n[Black "chessnet"]');
    expect(pgn).toContain('[Result "*"]');
    expect(pgn).not.toContain("FEN");
    expect(pgn.endsWith("\n\n1. e4 e5 2. Nf3 *\n")).toBe(true);
  });

  test("from a FEN with Black to move, finished, long and quoted", () => {
    const game = play(new Game("w", "r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 30"), ["a8a2", "g1h1", "a2a1"]);
    const pgn = toPgn(game, new Date("2026-12-03T10:00:00Z"), 'a "quoted" \\ site');
    expect(pgn).toContain('[White "Player"]\n[Black "chessnet"]');
    expect(toPgn(new Game("b"))).toContain('[White "chessnet"]\n[Black "Player"]');
    expect(pgn).toContain('[SetUp "1"]\n[FEN "r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 30"]');
    expect(pgn).toContain('[Termination "checkmate"]');
    expect(pgn).toContain('[Site "a \\"quoted\\" \\\\ site"]');
    expect(pgn).toContain("30... Ra2 31. Kh1 Ra1# 0-1");
    const long = new Game("w");
    while (long.outcome === null && long.moves.length < 120) long.play(long.position.legalMoves().at(-1)?.uci ?? "");
    expect(long.moves.length).toBeGreaterThan(40);
    const lines = toPgn(long).split("\n\n")[1]?.trim().split("\n") ?? [];
    expect(lines.every((line) => line.length <= 80)).toBe(true);
  });
});

describe("strength", () => {
  const [instant, normal, strong, max] = PRESETS as unknown as [
    (typeof PRESETS)[number],
    (typeof PRESETS)[number],
    (typeof PRESETS)[number],
    (typeof PRESETS)[number],
  ];

  test("presets keep their playouts on a fast device and scale down on a slow one", () => {
    expect([instant, normal, strong, max].map((p) => scaledSimulations(p, 625))).toEqual([0, 400, 800, 1600]);
    expect([instant, normal, strong, max].map((p) => scaledSimulations(p, 100))).toEqual([0, 100, 200, 300]);
    expect(scaledSimulations(normal, 5)).toBe(MIN_SIMULATIONS);
    expect(secondsPerMove(300, 100)).toBe(3);
    expect(secondsPerMove(0, 100)).toBe(0);
  });

  test("times and hints for people, without ratings", () => {
    expect([0, 0.05, 0.64, 1, 2.56, 12.4].map(formatSeconds)).toEqual([
      "instant",
      "under 0.1 s",
      "about 0.6 s",
      "about 1 s",
      "about 2.6 s",
      "about 12 s",
    ]);
    expect(strengthHint(0, 400)).toMatch(/first instinct/);
    expect(strengthHint(400, 400)).toMatch(/solid/);
    expect(strengthHint(200, 400)).toBe("Thinks about 2× less than Normal: weaker.");
    expect(strengthHint(1600, 400)).toBe("Thinks about 4× as much as Normal: stronger, and slower.");
    expect(strengthHint(20_000, 400)).toMatch(/about 50×/);
    for (const hint of [0, 100, 400, 1600].map((n) => strengthHint(n, 400))) expect(hint).not.toMatch(/elo/i);
  });

  test("the measurement is kept per provider, model and version", () => {
    const store = new Map<string, string>();
    const storage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => void store.set(key, value),
    };
    const key = calibrationKey("wasm", "dc3603e6d8dc6179dadb2eb9227be09c3b7d10eccfb797f6ce44216c90e3a71f", "1.1.0");
    expect(key).toBe("chessnet.calibration.wasm.dc3603e6d8dc6179.1.1.0");
    expect(loadCalibration(storage, key)).toBeNull();
    expect(saveCalibration(storage, key, 97.5).rate).toBe(97.5);
    expect(loadCalibration(storage, key)?.rate).toBe(97.5);
    store.set(key, "not json");
    expect(loadCalibration(storage, key)).toBeNull();
    store.set(key, '{"rate": -1}');
    expect(loadCalibration(storage, key)).toBeNull();
    expect(loadCalibration(undefined, key)).toBeNull();
    const full = {
      setItem: () => {
        throw new Error("quota");
      },
    };
    expect(saveCalibration(full, key, 10).rate).toBe(10);
    expect(saveCalibration(undefined, key, 10).rate).toBe(10);
    expect(CALIBRATION_FEN.split(" ")).toHaveLength(6);
  });
});

describe("the end of a game", () => {
  test.each([
    [{ result: "1-0", reason: "checkmate" }, "w", "You win", "By checkmate. 1-0"],
    [{ result: "1-0", reason: "checkmate" }, "b", "chessnet wins", "By checkmate. 1-0"],
    [{ result: "0-1", reason: "resignation" }, "w", "chessnet wins", "You resigned. 0-1"],
    [{ result: "0-1", reason: "resignation" }, "b", "You win", "chessnet resigned. 0-1"],
    [{ result: "1/2-1/2", reason: "stalemate" }, "w", "Draw — stalemate", "1/2-1/2"],
    [{ result: "1/2-1/2", reason: "threefold repetition" }, "b", "Draw — threefold repetition", "1/2-1/2"],
  ] as const)("%o for %s: %s", (outcome, player, title, detail) => {
    expect(outcomeMessage(outcome, player)).toEqual({ title, detail });
  });

  test("a real game's outcome reads the same", () => {
    const game = play(new Game("b"), ["f2f3", "e7e5", "g2g4", "d8h4"]);
    expect(outcomeMessage(game.outcome as NonNullable<Game["outcome"]>, game.player).title).toBe("You win");
  });
});

describe("playouts per move", () => {
  // One test per preset: each gives the engine its own playouts, on a fast and a slow device.
  test.each([
    ["instant", 0, 0],
    ["normal", 400, 100],
    ["strong", 800, 200],
    ["max", 1600, 300],
  ] as const)("%s searches %i playouts on a fast device and %i on a slow one", (preset, fast, slow) => {
    expect(simulationsFor(preset, 625, 999)).toBe(fast);
    expect(simulationsFor(preset, 100, 999)).toBe(slow);
  });

  test("custom searches what was typed, within this device's most", () => {
    expect(simulationsFor("custom", 625, 1234)).toBe(1234);
    expect(simulationsFor("custom", 625, 1234.6)).toBe(1235);
    expect(simulationsFor("custom", 625, 1)).toBe(MIN_SIMULATIONS);
    expect(simulationsFor("custom", 625, 1e9)).toBe(MAX_TREE_NODES); // the memory budget binds
    expect(simulationsFor("custom", 100, 1e9)).toBe(3000); // 30 s at 100 playouts/s binds
    expect(simulationsFor("custom", 5, 1234)).toBe(150); // a very slow device: 30 s of playouts
    expect(() => simulationsFor("blitz" as never, 625, 0)).toThrow(/unknown preset/);
  });

  test("Custom's most: about 30 s a move and the tree's memory budget, whichever is less", () => {
    // The budget: 96 MiB at 16 KiB a playout (rounded up from 12.2 kB measured) is 6144 visits.
    expect(TREE_BYTES_PER_PLAYOUT * MAX_TREE_NODES).toBeLessThanOrEqual(TREE_MEMORY_BUDGET);
    expect(MAX_TREE_NODES).toBe(6144);
    expect(MAX_CUSTOM_SECONDS).toBe(30);
    expect(maxCustomSimulations(0)).toBe(MIN_SIMULATIONS); // not measured yet
    expect(maxCustomSimulations(0.5)).toBe(MIN_SIMULATIONS); // never below the minimum
    expect(maxCustomSimulations(103)).toBe(3090); // a processor: the time binds
    expect(maxCustomSimulations(204.8)).toBe(6144); // exactly both
    expect(maxCustomSimulations(205)).toBe(6144);
    expect(maxCustomSimulations(590)).toBe(6144); // a graphics card: the memory binds
    // At the most, a move takes 30 s at most.
    for (const rate of [3, 50, 103, 400, 2000]) {
      expect(maxCustomSimulations(rate) / rate).toBeLessThanOrEqual(MAX_CUSTOM_SECONDS + MIN_SIMULATIONS / rate);
    }
  });

  test("the presets differ from each other on any device", () => {
    for (const rate of [20, 100, 625]) {
      const values = (["instant", "normal", "strong", "max"] as const).map((p) => simulationsFor(p, rate, 0));
      expect(values[0]).toBe(0);
      expect(values[1]).toBeLessThanOrEqual(values[2] as number);
      expect(values[2]).toBeLessThanOrEqual(values[3] as number);
    }
    expect(formatPlayouts(0)).toBe("no search");
    expect(formatPlayouts(1)).toBe("1 playout");
    expect(formatPlayouts(1600)).toBe("1,600 playouts");
  });
});

describe("the engine panel's speed", () => {
  test("speed counts the network's positions, not playouts answered from the cache", () => {
    // A repeated opening: 48 playouts, 3 of them new to the network, in 5 ms.
    expect(searchSummary({ playouts: 48, evaluated: 3, seconds: 0.005, evaluatedPerSecond: 600 })).toEqual({
      speed: "– (too few new positions this move to measure)",
      move: "48 playouts in 5 ms (45 without the network: seen before, or game over)",
    });
    expect(searchSummary({ playouts: 111, evaluated: 111, seconds: 1.06, evaluatedPerSecond: 104.7 })).toEqual({
      speed: "105 positions/s on the network",
      move: "111 playouts in 1.1 s",
    });
    expect(searchSummary({ playouts: 0, evaluated: 1, seconds: 0.012, evaluatedPerSecond: 0 })).toEqual({
      speed: "–",
      move: "no search: the network's first choice, in 12 ms",
    });
  });
});

describe("inside a frame", () => {
  const root = () => ({ dataset: {} as Record<string, string> }) as unknown as HTMLElement;

  test("the root is marked only when the page is framed", () => {
    const self = {} as Window;
    const top = root();
    expect(markFramed({ self, top: self } as unknown as Window, top)).toBe(false);
    expect(top.dataset.framed).toBeUndefined();
    const framed = root();
    expect(markFramed({ self, top: {} as Window } as unknown as Window, framed)).toBe(true);
    expect(framed.dataset.framed).toBe("true");
  });

  test("a parent that refuses the comparison counts as a frame", () => {
    const refusing = {
      self: {},
      get top(): Window {
        throw new DOMException("blocked", "SecurityError");
      },
    } as unknown as Window;
    const framed = root();
    expect(markFramed(refusing, framed)).toBe(true);
    expect(framed.dataset.framed).toBe("true");
  });
});
