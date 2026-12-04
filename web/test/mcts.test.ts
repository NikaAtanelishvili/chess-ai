/**
 * The search with stub evaluators: v1's sign tests (tests/unit/test_search_mcts.py) in
 * TypeScript, and the search's budgets, batches and tree reuse.
 */
import { describe, expect, test } from "vitest";
import { type Move, Position } from "../src/core/chess.ts";
import {
  backup,
  type Evaluation,
  type Leaf,
  MCTS,
  mostVisited,
  Node,
  terminalDraw,
  wdlOf,
} from "../src/engine/mcts.ts";
import { play } from "./golden.ts";
import { MaterialStub, materialValue, UniformStub } from "./stubs.ts";

const MATE_IN_ONE = [
  "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", // back rank: Rd8#
  // Queen and king: Qg8#. (Python's test has the queen on h1, which already checks a8 with
  // White to move: an invalid position, which the adapter refuses.)
  "k7/8/1K6/8/8/8/8/6Q1 w - - 0 1",
  "6rk/6pp/8/6N1/8/8/8/6K1 w - - 0 1", // smothered: Nf7#
];
/** Seven moves let Black mate at once: the rook leaving the first rank (...Rd1#), or Rd1 (...Rxd1#). */
const ALLOWS_MATE = "3r2k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1";
const HANGING = [
  "4k3/8/8/8/3n4/8/8/3RK3 w - - 0 1", // Rxd4 wins an undefended knight
  "4k3/8/8/1r6/8/8/4B3/4K3 w - - 0 1", // Bxb5+ wins an undefended rook
];
/** Black is four points down here, and up eleven in WINNING; White shuffles a knight. */
const LOSING = "3qk3/8/8/8/8/8/8/R3K1NR w - - 0 1";
const WINNING = "r2qk3/8/8/8/8/8/8/4K1N1 w - - 0 1";
/** After these moves the start position has occurred twice, and ...Qd8 brings it back a third time. */
const SHUFFLE = ["g1f3", "d8d7", "f3g1", "d7d8", "g1f3", "d8d7", "f3g1"];

/** The FEN with colours swapped and the board mirrored (python-chess's `Board.mirror()`). */
function mirror(fen: string): string {
  const [board, turn, castling, ep, ...rest] = fen.split(" ") as [string, string, string, string, ...string[]];
  const swap = (text: string) =>
    text.replace(/[a-zA-Z]/g, (c) => (c === c.toUpperCase() ? c.toLowerCase() : c.toUpperCase()));
  const flippedEp = ep === "-" ? "-" : `${ep[0]}${9 - Number(ep[1])}`;
  const flippedCastling = castling === "-" ? "-" : [...swap(castling)].sort((a, b) => (a < b ? -1 : 1)).join("");
  return [
    swap(board.split("/").reverse().join("/")),
    turn === "w" ? "b" : "w",
    flippedCastling,
    flippedEp,
    ...rest,
  ].join(" ");
}
const bothColours = (fen: string) => [Position.fromFen(fen), Position.fromFen(mirror(fen))];
const after = (position: Position, move: Move) => {
  const copy = position.clone();
  copy.push(move);
  return copy;
};
const allowsMate = (position: Position, move: Move) => {
  const following = after(position, move);
  return following.legalMoves().some((reply) => after(following, reply).isCheckmate());
};
const uciMove = (position: Position, uci: string) => position.moveFromUci(uci) as Move;
function* walk(node: Node): Generator<Node> {
  yield node;
  for (const child of node.children ?? []) yield* walk(child);
}
const childOf = (mcts: MCTS, uci: string) => {
  const root = mcts.root as Node;
  return (root.children as Node[])[(root.moves as Move[]).findIndex((move) => move.uci === uci)] as Node;
};

/** Priors from a table of UCI moves (the rest share what is left), value 0. */
class FixedPriorStub extends UniformStub {
  readonly table: Record<string, number>;
  readonly position: Position;
  constructor(position: Position, table: Record<string, number>) {
    super();
    this.position = position;
    this.table = table;
  }
  override async evaluate(leaves: readonly Leaf[]): Promise<Evaluation[]> {
    // Only the root has a table entry: its indices are the start position's.
    const rootIndices = this.position.legalMoves().map((move) => move.uci);
    return (await super.evaluate(leaves)).map((evaluation, i) => {
      const indices = (leaves[i] as Leaf).indices;
      if (indices.length !== rootIndices.length) return evaluation;
      const named = rootIndices.map((uci) => this.table[uci]);
      const left = 1 - named.reduce<number>((sum, p) => sum + (p ?? 0), 0);
      const rest = left / Math.max(named.filter((p) => p === undefined).length, 1);
      return { ...evaluation, priors: named.map((p) => p ?? rest) };
    });
  }
}

describe("signs", () => {
  test("backup negates the value at every ply", () => {
    const [root, child, grandchild] = [new Node(1), new Node(0.5), new Node(0.5)];
    backup([root, child], 0.7, 0.2);
    expect(child.q).toBeCloseTo(-0.7);
    expect(root.q).toBeCloseTo(0.7);
    backup([root, child, grandchild], 0.5, 0.1);
    expect(grandchild.q).toBeCloseTo(-0.5);
    expect(child.valueSum).toBeCloseTo(-0.7 + 0.5);
    expect(root.valueSum).toBeCloseTo(0.7 - 0.5);
    expect([root.visits, child.visits, grandchild.visits]).toEqual([2, 2, 1]);
  });

  test("backup adds the draw unchanged at every ply (a draw is a draw for both players)", () => {
    const [root, child, grandchild] = [new Node(1), new Node(0.5), new Node(0.5)];
    backup([root, child], 0.7, 0.2);
    backup([root, child, grandchild], -0.5, 0.1);
    expect(root.drawSum).toBeCloseTo(0.3);
    expect(child.drawSum).toBeCloseTo(0.3);
    expect(grandchild.drawSum).toBeCloseTo(0.1);
    expect(root.d).toBeCloseTo(0.15);
    expect(new Node(1).d).toBe(0); // unvisited
  });

  test.each([
    ["4k3/8/8/8/8/8/8/QQQ1K3 w - - 0 1", true],
    ["qqq1k3/8/8/8/8/8/8/4K3 w - - 0 1", false],
  ])("the value is for the side to move: %s", async (fen, winning) => {
    for (const position of bothColours(fen)) {
      const { value } = await new MCTS(new MaterialStub()).search(position, { simulations: 200 });
      if (winning) expect(value).toBeGreaterThan(0.5);
      else expect(value).toBeLessThan(-0.5);
    }
  });
});

describe("mates and material", () => {
  test.each(MATE_IN_ONE.flatMap((fen) => [1, 16].map((batch) => [fen, batch] as const)))(
    "finds mate in one for both colours: %s, batch %i",
    async (fen, batchSize) => {
      for (const position of bothColours(fen)) {
        const result = await new MCTS(new UniformStub(), { batchSize }).search(position, { simulations: 200 });
        expect(after(position, result.move).isCheckmate()).toBe(true);
        expect(result.value).toBeGreaterThan(0.5);
      }
    },
  );

  test.each([1, 16])("avoids moves that allow mate in one, batch %i", async (batchSize) => {
    for (const position of bothColours(ALLOWS_MATE)) {
      const losing = new Set(
        position
          .legalMoves()
          .filter((move) => allowsMate(position, move))
          .map((m) => m.uci),
      );
      expect(losing.size).toBe(7);
      const result = await new MCTS(new UniformStub(), { batchSize }).search(position, { simulations: 2000 });
      expect(losing.has(result.move.uci)).toBe(false);
    }
  });

  test.each(HANGING)("wins hanging material for both colours: %s", async (fen) => {
    for (const position of bothColours(fen)) {
      const result = await new MCTS(new MaterialStub()).search(position, { simulations: 400 });
      expect(result.move.capture).toBe(true);
      expect(["n", "r"]).toContain(position.pieceAt(result.move.to)?.type);
    }
  });

  test("priors steer the search", async () => {
    const position = Position.fromFen();
    const result = await new MCTS(new FixedPriorStub(position, { d2d4: 0.9 })).search(position, { simulations: 100 });
    expect(result.move.uci).toBe("d2d4");
  });
});

describe("repetition: required regression test", () => {
  test("threefold repetition is detected from the real moves", async () => {
    const position = play(LOSING, SHUFFLE);
    const mcts = new MCTS(new MaterialStub());
    const result = await mcts.search(position, { simulations: 800 });
    expect(childOf(mcts, "d7d8").terminal).toBe(0); // the third occurrence: a draw
    expect(result.move.uci).toBe("d7d8"); // which the losing side takes
    expect(result.moveWdl).toEqual([0, 1, 0]); // a certain draw

    const fresh = new MCTS(new MaterialStub());
    await fresh.search(Position.fromFen(position.fen()), { simulations: 800 });
    const child = childOf(fresh, "d7d8");
    expect(child.visits).toBeGreaterThan(0);
    expect(child.terminal).toBeNull();
  });

  test("the winning side avoids the repetition", async () => {
    const result = await new MCTS(new MaterialStub()).search(play(WINNING, SHUFFLE), { simulations: 800 });
    expect(result.move.uci).not.toBe("d7d8");
    expect(result.value).toBeGreaterThan(0.9);
  });

  test("a root where a draw could be claimed is still searched", async () => {
    const position = play(LOSING, [...SHUFFLE, "d7d8"]);
    expect(position.isRepetition(3)).toBe(true);
    const result = await new MCTS(new UniformStub()).search(position, { simulations: 50 });
    expect(position.moveFromUci(result.move.uci)).toBeDefined();
  });

  test("the search leaves the game alone", async () => {
    const position = play(LOSING, SHUFFLE);
    const before = [position.fen(), position.moves.map((move) => move.uci)];
    await new MCTS(new UniformStub()).search(position, { simulations: 300 });
    expect([position.fen(), position.moves.map((move) => move.uci)]).toEqual(before);
  });

  test("a finished game cannot be searched", async () => {
    const mated = Position.fromFen("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1");
    await expect(new MCTS(new UniformStub()).search(mated, { simulations: 9 })).rejects.toThrow(/no legal moves/);
  });
});

describe("budgets, batches and statistics", () => {
  test.each([1, 3, 16, 64])("simulations are counted exactly, batch %i", async (batchSize) => {
    const stub = new UniformStub();
    const mcts = new MCTS(stub, { batchSize });
    const result = await mcts.search(Position.fromFen(), { simulations: 137 });
    expect([result.playouts, result.nodes, (mcts.root as Node).visits]).toEqual([137, 137, 137]);
    expect(result.visits.reduce((sum, { visits }) => sum + visits, 0)).toBe(136);
    expect(Math.max(...stub.batchSizes)).toBeLessThanOrEqual(batchSize);
    for (const node of walk(mcts.root as Node)) expect([node.virtual, node.pending]).toEqual([0, false]);
  });

  test("virtual loss fills batches with different positions", async () => {
    const stub = new UniformStub();
    const mcts = new MCTS(stub, { batchSize: 16 });
    await mcts.search(Position.fromFen(), { simulations: 400 });
    expect(stub.batchSizes[0]).toBe(1);
    expect(Math.max(...stub.batchSizes)).toBe(16);
    expect([...walk(mcts.root as Node)].filter((node) => node.children !== null).length).toBe(stub.positions);
  });

  test("movetime bounds the search", async () => {
    const result = await new MCTS(new UniformStub()).search(Position.fromFen(), { movetime: 0.2 });
    expect(result.seconds).toBeGreaterThanOrEqual(0.2);
    expect(result.seconds).toBeLessThan(2);
    expect(result.playouts).toBeGreaterThan(1);
  });

  test("a budget is required and settings are checked", async () => {
    const mcts = new MCTS(new UniformStub());
    await expect(mcts.search(Position.fromFen(), {})).rejects.toThrow(/simulations, movetime or a stop signal/);
    await expect(mcts.search(Position.fromFen(), { simulations: 0 })).rejects.toThrow(/positive/);
    for (const settings of [{ cPuct: 0 }, { fpuReduction: -0.1 }, { batchSize: 0 }]) {
      expect(() => new MCTS(new UniformStub(), settings)).toThrow(/invalid search settings/);
    }
  });

  test("the principal variation is the most visited legal line", async () => {
    const position = Position.fromFen(MATE_IN_ONE[0]);
    const result = await new MCTS(new UniformStub()).search(position, { simulations: 300 });
    expect(result.pv[0]?.uci).toBe(result.move.uci);
    const replay = position.clone();
    for (const move of result.pv) {
      const legal = replay.moveFromUci(move.uci);
      expect(legal).toBeDefined();
      replay.push(legal as Move);
    }
  });

  test("a stop signal ends the search and still yields a move", async () => {
    const stopped = new AbortController();
    stopped.abort();
    const result = await new MCTS(new UniformStub()).search(Position.fromFen(), { signal: stopped.signal });
    expect(result.playouts).toBe(1);

    const later = new AbortController();
    setTimeout(() => later.abort(), 200);
    const started = performance.now();
    // A stub that yields to the event loop, as the network does.
    const slow = new UniformStub();
    const evaluate = slow.evaluate.bind(slow);
    slow.evaluate = async (leaves) => {
      await new Promise((resolve) => setTimeout(resolve, 1));
      return evaluate(leaves);
    };
    const timed = await new MCTS(slow).search(Position.fromFen(), { signal: later.signal });
    expect(performance.now() - started).toBeGreaterThanOrEqual(190);
    expect(timed.playouts).toBeGreaterThan(1);
  });

  test("maxNodes bounds the tree", async () => {
    const result = await new MCTS(new UniformStub(), { batchSize: 8 }).search(Position.fromFen(), {
      simulations: 10_000,
      maxNodes: 300,
    });
    expect(result.nodes).toBeGreaterThanOrEqual(300);
    expect(result.nodes).toBeLessThan(308);
  });

  test("progress reports arrive during a search", async () => {
    const slow = new UniformStub();
    const evaluate = slow.evaluate.bind(slow);
    slow.evaluate = async (leaves) => {
      await new Promise((resolve) => setTimeout(resolve, 20));
      return evaluate(leaves);
    };
    const reports: number[] = [];
    await new MCTS(slow, { batchSize: 4 }).search(Position.fromFen(), {
      simulations: 200,
      onProgress: (interim) => reports.push(interim.playouts),
      progressInterval: 0.1,
    });
    expect(reports.length).toBeGreaterThanOrEqual(3);
    expect(reports).toEqual([...reports].sort((a, b) => a - b));
    expect(reports.every((playouts) => playouts > 0 && playouts < 200)).toBe(true);
  });

  test("the result reports the chosen move's value and a mate in one", async () => {
    const result = await new MCTS(new UniformStub()).search(Position.fromFen(MATE_IN_ONE[0]), { simulations: 200 });
    expect(result.mateInOne).toBe(true);
    expect(result.moveValue).toBeCloseTo(1);
    expect(result.moveWdl).toEqual([1, 0, 0]); // a win, certainly
    const quiet = await new MCTS(new UniformStub()).search(Position.fromFen(), { simulations: 50 });
    expect(quiet.mateInOne).toBe(false);
  });

  test("mostVisited needs children", () => {
    expect(() => mostVisited(new Node(1))).toThrow(/no children/);
  });

  test("the principal variation stops at an unvisited child", () => {
    const mcts = new MCTS(new UniformStub());
    const root = new Node(1);
    root.visits = 2;
    root.moves = Position.fromFen().legalMoves();
    root.children = root.moves.map(() => new Node(0.05));
    mcts.root = root;
    expect(mcts.principalVariation()).toEqual([]);
  });
});

describe("win, draw and loss", () => {
  test("terminal draws: none after a checkmate, certain after a draw", () => {
    expect(terminalDraw(-1)).toBe(0);
    expect(terminalDraw(0)).toBe(1);
  });

  test("wdlOf splits a value and a draw into win and loss", () => {
    const [win, draw, loss] = wdlOf(0.2, 0.5);
    expect([win, draw, loss].map((x) => x.toFixed(12))).toEqual(["0.350000000000", "0.500000000000", "0.150000000000"]);
    expect(wdlOf(1, 0)).toEqual([1, 0, 0]);
    expect(wdlOf(0, 1)).toEqual([0, 1, 0]);
    expect(wdlOf(-1, 1e-17)).toEqual([0, 1e-17, 1]); // rounding below 0 is clipped
  });

  test("the root reports the draws the search backed up", async () => {
    const result = await new MCTS(
      new UniformStub(
        () => 0,
        () => 0.4,
      ),
    ).search(Position.fromFen(), { simulations: 100 });
    for (const wdl of [result.wdl, result.moveWdl]) {
      expect(wdl[0]).toBeCloseTo(0.3, 12);
      expect(wdl[1]).toBeCloseTo(0.4, 12);
      expect(wdl[2]).toBeCloseTo(0.3, 12);
    }
  });

  const START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  test.each([START, ...HANGING, LOSING, MATE_IN_ONE[0] as string])("win - loss is the value: %s", async (fen) => {
    for (const position of bothColours(fen)) {
      const result = await new MCTS(new MaterialStub()).search(position, { simulations: 300 });
      for (const [[win, draw, loss], value] of [
        [result.wdl, result.value],
        [result.moveWdl, result.moveValue],
      ] as const) {
        expect(win - loss).toBeCloseTo(value, 12);
        expect(win + draw + loss).toBeCloseTo(1, 12);
        expect(Math.min(win, draw, loss)).toBeGreaterThanOrEqual(0);
      }
    }
  });

  test.each([1, 16])("draws leave the search unchanged (batch %i)", async (batchSize) => {
    const games = [Position.fromFen(), ...HANGING.map((fen) => Position.fromFen(fen)), play(LOSING, SHUFFLE)];
    for (const game of games) {
      const plain = new MCTS(new UniformStub(materialValue, () => 0), { batchSize });
      const drawn = new MCTS(new MaterialStub(), { batchSize });
      for (let ply = 0; ply < 3 && game.legalMoves().length > 0; ply++) {
        const a = await plain.search(game, { simulations: 150 });
        const b = await drawn.search(game, { simulations: 150 });
        const same = (r: typeof a) => [
          r.move.uci,
          r.visits.map((v) => v.visits),
          r.value,
          r.moveValue,
          r.pv.map((m) => m.uci),
          r.nodes,
        ];
        expect(same(b)).toEqual(same(a));
        expect(b.wdl).not.toEqual(a.wdl); // the draws are there
        game.push(a.move);
      }
    }
  });
});

describe("tree reuse", () => {
  test("keeps the visits of the chosen subtree", async () => {
    const position = Position.fromFen();
    const mcts = new MCTS(new MaterialStub());
    const result = await mcts.search(position, { simulations: 600 });
    const played = childOf(mcts, result.move.uci);
    const reply = mostVisited(played);
    const kept = (played.children as Node[])[reply] as Node;
    const visits = kept.visits;
    expect(visits).toBeGreaterThan(1);
    position.push(uciMove(position, result.move.uci));
    position.push(uciMove(position, ((played.moves as Move[])[reply] as Move).uci));
    const again = await mcts.search(position, { simulations: 100 });
    expect(mcts.root).toBe(kept);
    expect([again.nodes, (mcts.root as Node).visits, again.playouts]).toEqual([visits + 100, visits + 100, 100]);
  });

  test("a position from another game starts a new tree", async () => {
    const mcts = new MCTS(new UniformStub());
    const e4 = play(Position.fromFen().fen(), ["e2e4"]);
    await mcts.search(e4, { simulations: 50 });
    expect((await mcts.search(play(Position.fromFen().fen(), ["d2d4"]), { simulations: 50 })).nodes).toBe(50);
    await mcts.search(e4, { simulations: 50 });
    expect((await mcts.search(Position.fromFen(e4.fen()), { simulations: 50 })).nodes).toBe(50);
    // Two moves on, through a node the tree never expanded: a new tree.
    await mcts.search(Position.fromFen(), { simulations: 1 });
    expect((await mcts.search(play(Position.fromFen().fen(), ["e2e4", "e7e5"]), { simulations: 5 })).nodes).toBe(5);
    mcts.reset();
    expect(mcts.root).toBeNull();
  });
});

describe("yielding to the event loop", () => {
  test("uses setImmediate, scheduler.yield or a message channel, whichever there is", async () => {
    const { vi } = await import("vitest");
    const { yieldToEventLoop } = await import("../src/engine/mcts.ts");
    await yieldToEventLoop(); // Node: setImmediate
    vi.stubGlobal("setImmediate", undefined);
    try {
      let yielded = 0;
      vi.stubGlobal("scheduler", { yield: async () => void yielded++ });
      await yieldToEventLoop();
      expect(yielded).toBe(1);
      vi.stubGlobal("scheduler", undefined);
      await yieldToEventLoop(); // a message channel
      await Promise.all([yieldToEventLoop(), yieldToEventLoop()]);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
