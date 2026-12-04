/**
 * The search against the Python reference: the same visits, move, values and win/draw/loss
 * chances, bit for bit, with the same stub.
 */
import { describe, expect, test } from "vitest";
import { MCTS } from "../src/engine/mcts.ts";
import { play, searches } from "./golden.ts";
import { HashedStub, UniformStub } from "./stubs.ts";

describe("searches match Python's exactly", () => {
  test.each(searches.map((entry) => [entry.name, entry] as const))("%s", async (_, entry) => {
    const mcts = new MCTS(entry.stub === "uniform" ? new UniformStub() : new HashedStub(), { batchSize: entry.batch });
    const position = play(entry.fen, entry.moves);
    for (const step of entry.steps) {
      for (const uci of step.moves)
        position.push(position.moveFromUci(uci) as NonNullable<ReturnType<typeof position.moveFromUci>>);
      const result = await mcts.search(position, { simulations: step.simulations });
      expect({
        move: result.move.uci,
        visits: result.visits.map(({ move, visits }) => [move.uci, visits]),
        value: result.value,
        move_value: result.moveValue,
        wdl: result.wdl,
        move_wdl: result.moveWdl,
        mate_in_one: result.mateInOne,
        pv: result.pv.map((move) => move.uci),
        playouts: result.playouts,
        nodes: result.nodes,
      }).toEqual({ ...step, moves: undefined, simulations: undefined });
    }
  });
});
