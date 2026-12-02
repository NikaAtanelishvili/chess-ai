/**
 * The browser engine as a UCI engine under Node: the same TypeScript search and ONNX Runtime
 * Web (its WebAssembly build), for matches against the Python engine
 * (scripts/web_strength_parity.py). It understands what a match needs: uci, isready,
 * ucinewgame, position, go (nodes, movetime, infinite), stop, quit, and the LeafBatch,
 * Threads and Mode options.
 *
 *   node scripts/uci.ts [--model fp16|fp32]
 *
 * The model comes from `pnpm models` (.cache/models/).
 */
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";
import * as ort from "onnxruntime-web";
import { Engine, type GoOptions } from "../src/engine/engine.ts";
import { NetworkEvaluator } from "../src/engine/network.ts";
import { createRunner } from "../src/engine/providers.ts";
import type { ModelName } from "../src/models.ts";
import { cachedModel } from "./fetch-models.ts";

const CP_SLOPE = 0.00368208; // as the Python engine: Lichess's model of winning chances
const valueToCp = (value: number) => {
  const v = Math.max(-0.999, Math.min(0.999, value));
  return Math.round(Math.log((1 + v) / (1 - v)) / CP_SLOPE);
};

const flag = process.argv.indexOf("--model");
const modelName = (flag >= 0 ? process.argv[flag + 1] : "fp16") as ModelName;
let leafBatch = 16;
let threads = 1;
let mode: "mcts" | "policy" = "mcts";
let enginePromise: Promise<Engine> | null = null;
let fen: string | undefined;
let moves: string[] = [];
let newGame = false;

const say = (line: string) => process.stdout.write(`${line}\n`);

function engine(): Promise<Engine> {
  enginePromise ??= (async () => {
    const runner = await createRunner(ort, readFileSync(cachedModel(modelName)), {
      provider: "wasm",
      batchSize: leafBatch,
      threads,
    });
    return new Engine(new NetworkEvaluator(runner.run, { cacheSize: 20_000 }), { batchSize: leafBatch });
  })();
  return enginePromise;
}

async function go(words: string[]): Promise<void> {
  const ready = await engine();
  if (newGame) ready.newGame();
  newGame = false;
  ready.position(fen, moves);
  const number = (name: string) => {
    const at = words.indexOf(name);
    return at >= 0 ? Number(words[at + 1]) : undefined;
  };
  const nodes = number("nodes");
  const movetime = number("movetime");
  let options: GoOptions;
  if (mode === "policy") options = { policy: true };
  else if (nodes !== undefined) options = { simulations: nodes };
  else if (movetime !== undefined) options = { movetime: movetime / 1000 };
  else options = { movetime: 1e9 }; // infinite: until stop
  const info = await ready.go(options);
  say(
    `info depth ${Math.max(info.pv.length, 1)} score cp ${valueToCp(info.value)} nodes ${info.nodes} ` +
      `nps ${Math.round(info.playoutsPerSecond)} time ${Math.round(info.seconds * 1000)} pv ${info.pv.join(" ")}`,
  );
  say(`bestmove ${info.move}`);
}

let queue: Promise<void> = Promise.resolve();
const input = createInterface({ input: process.stdin });
input.on("line", (line) => {
  const words = line.trim().split(/\s+/);
  const command = words[0];
  if (command === "stop") {
    void enginePromise?.then((ready) => ready.stop());
    return;
  }
  if (command === "quit") process.exit(0);
  if (command === "isready") {
    // Answered at once, even during a search, once the model is loaded.
    void engine().then(() => say("readyok"));
    return;
  }
  queue = queue.then(async () => {
    if (command === "uci") {
      say("id name chessnet-web");
      say("id author chessnet");
      say(`option name LeafBatch type spin default ${leafBatch} min 1 max 256`);
      say(`option name Threads type spin default ${threads} min 1 max 16`);
      say(`option name Mode type combo default ${mode} var mcts var policy`);
      say("uciok");
    } else if (command === "setoption") {
      const name = words[words.indexOf("name") + 1];
      const value = words[words.indexOf("value") + 1];
      // The batch and threads are fixed once the model is loaded (at the first isready).
      if (name === "LeafBatch" && enginePromise === null) leafBatch = Number(value);
      if (name === "Threads" && enginePromise === null) threads = Number(value);
      if (name === "Mode") mode = value === "policy" ? "policy" : "mcts";
    } else if (command === "ucinewgame") {
      newGame = true;
    } else if (command === "position") {
      const at = words.indexOf("moves");
      moves = at >= 0 ? words.slice(at + 1) : [];
      fen = words[1] === "fen" ? words.slice(2, at >= 0 ? at : undefined).join(" ") : undefined;
    } else if (command === "go") {
      await go(words).catch((error) => say(`info string error ${error}`));
    }
  });
});
