/** The engine, its evaluator, model loading, provider settings and the worker protocol. */
import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { Position } from "../src/core/chess.ts";
import { INPUT_SIZE } from "../src/core/encoding.ts";
import { POLICY_SIZE } from "../src/core/moves.ts";
import { EngineClient, type WorkerLike } from "../src/engine/client.ts";
import { Engine, type SearchInfo } from "../src/engine/engine.ts";
import { type Boot, createHandler } from "../src/engine/handler.ts";
import { type Leaf, leafOf } from "../src/engine/mcts.ts";
import { CACHE_NAME, loadModel, loadVerified, ModelError, pruneCache, sha256Hex } from "../src/engine/model.ts";
import { NetworkEvaluator, type RunNetwork } from "../src/engine/network.ts";
import type { Reply, Request } from "../src/engine/protocol.ts";
import {
  BATCH_SIZE,
  chooseBackend,
  createRunner,
  detectGpu,
  settingsFor,
  wasmThreads,
} from "../src/engine/providers.ts";
import { ORT_BINARIES } from "../src/engine/runtime.ts";
import { type ModelFile, modelUrl } from "../src/models.ts";
import { play } from "./golden.ts";
import { UniformStub } from "./stubs.ts";

/** A network that prefers one policy index and rates every position `value` for its mover. */
function fakeNetwork(prefer: number, wdl: [number, number, number] = [0, 0, 0]) {
  const calls: number[] = [];
  const run: RunNetwork = async (planes, count) => {
    calls.push(count);
    expect(planes.length).toBeGreaterThanOrEqual(count * INPUT_SIZE);
    const policy = new Float32Array(count * POLICY_SIZE);
    const out = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      policy[i * POLICY_SIZE + prefer] = 10;
      out.set(wdl, i * 3);
    }
    return { policy, wdl: out };
  };
  return { run, calls };
}

describe("the network evaluator", () => {
  test("batches, deduplicates and caches leaves", async () => {
    const { run, calls } = fakeNetwork(0, [2, 0, 0]);
    const evaluator = new NetworkEvaluator(run, { cacheSize: 2 });
    const start = leafOf(Position.fromFen());
    const e4 = leafOf(play(Position.fromFen().fen(), ["e2e4"]));
    const d4 = leafOf(play(Position.fromFen().fen(), ["d2d4"]));
    const [a, b, c] = await evaluator.evaluate([start, e4, start]);
    expect(calls).toEqual([2]); // the start position once
    expect(a).toBe(c);
    expect(a?.priors.length).toBe(20);
    expect(a?.value).toBeCloseTo((Math.E ** 2 - 1) / (Math.E ** 2 + 2), 6);
    expect(a?.draw).toBeCloseTo(1 / (Math.E ** 2 + 2), 6); // softmax [2, 0, 0]: P(draw)
    expect(b?.priors.length).toBe(20);
    await evaluator.evaluate([start]); // cached, and now the most recent
    expect(calls).toEqual([2]);
    await evaluator.evaluate([d4]); // evicts e4, the least recently used
    await evaluator.evaluate([start, e4]);
    expect(calls).toEqual([2, 1, 1]);
    expect([evaluator.positions, evaluator.batches]).toEqual([4, 3]);
    evaluator.clearCache();
    await evaluator.evaluate([start]);
    expect(calls).toEqual([2, 1, 1, 1]);
    const uncached = new NetworkEvaluator(run, { cacheSize: 0 });
    await uncached.evaluate([start]);
    await uncached.evaluate([start]);
    expect(uncached.batches).toBe(2);
  });

  test("the cache key covers the halfmove clock up to 100 only", () => {
    const at = (clock: number) => leafOf(Position.fromFen(`8/8/4k3/8/8/4K3/8/R7 w - - ${clock} 80`)).key;
    expect(at(5)).not.toBe(at(6));
    expect(at(100)).toBe(at(150));
  });
});

describe("the engine", () => {
  test("searches the position it was given, with progress", async () => {
    const engine = new Engine(new UniformStub(), { batchSize: 4 });
    engine.position(undefined, ["e2e4", "e7e5"]);
    expect(engine.game.ply).toBe(2);
    const progress: SearchInfo[] = [];
    const slow = engine.evaluator as UniformStub;
    const evaluate = slow.evaluate.bind(slow);
    slow.evaluate = async (leaves) => {
      await new Promise((resolve) => setTimeout(resolve, 5));
      return evaluate(leaves);
    };
    const info = await engine.go({ simulations: 120 }, (interim) => progress.push(interim), 0.02);
    expect(info.playouts).toBe(120);
    expect(engine.game.moveFromUci(info.move)).toBeDefined();
    expect(info.pv[0]).toBe(info.move);
    expect(info.pvSan.length).toBe(info.pv.length);
    expect(info.san).toBe(info.pvSan[0]);
    expect(info.playoutsPerSecond).toBeGreaterThan(0);
    expect(info.wdl[0] - info.wdl[2]).toBeCloseTo(info.value, 12); // the root's chances
    expect(progress.length).toBeGreaterThan(0);
    expect(progress.every((interim) => interim.wdl.length === 3)).toBe(true);
    expect(engine.searching).toBe(false);
  });

  test("stop ends a search, which still answers", async () => {
    const engine = new Engine(new UniformStub());
    const searching = engine.go({ movetime: 30 });
    expect(engine.searching).toBe(true);
    await expect(engine.go({ simulations: 1 })).rejects.toThrow(/already running/);
    setTimeout(() => engine.stop(), 50);
    const info = await searching;
    expect(info.seconds).toBeLessThan(5);
    expect(info.move).toMatch(/^[a-h][1-8][a-h][1-8]/);
  });

  test("the policy-safe move, without a search", async () => {
    const { run } = fakeNetwork(3590, [0, 0, 0]); // g1h3 in the start position
    const engine = new Engine(new NetworkEvaluator(run));
    const info = await engine.go({ policy: true });
    expect([info.move, info.san, info.playouts, info.pv]).toEqual(["g1h3", "Nh3", 0, ["g1h3"]]);
    // The network's own chances: equal logits, a third each.
    for (const chance of info.wdl) expect(chance).toBeCloseTo(1 / 3, 12);
  });

  test("errors: illegal moves, finished games, no budget", async () => {
    const engine = new Engine(new UniformStub());
    expect(() => engine.position(undefined, ["e2e5"])).toThrow(/illegal move e2e5/);
    await expect(engine.go({})).rejects.toThrow(/simulations, movetime or policy/);
    engine.position("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1");
    await expect(engine.go({ simulations: 5 })).rejects.toThrow(/game is over/);
    const empty = new Engine({ evaluate: async () => [] });
    await expect(empty.go({ policy: true })).rejects.toThrow(/returned nothing/);
  });

  test("a node limit bounds the tree, counting the visits reused from the last search", async () => {
    const engine = new Engine(new UniformStub(), { batchSize: 8 });
    // The limit is checked after each batch of 8 (a fresh root's first playout runs alone).
    const first = await engine.go({ simulations: 200, nodes: 64 });
    expect(first.playouts).toBe(65); // stopped at 65 root visits, long before its 200 playouts
    expect(engine.mcts.root?.visits).toBe(65);
    // The same position again: the tree is reused, so the limit leaves room for 40 more.
    const second = await engine.go({ simulations: 200, nodes: 100 });
    expect(second.playouts).toBe(40);
    expect(engine.mcts.root?.visits).toBe(105);
    // Already at the limit: the first batch still runs, so there is a move.
    const third = await engine.go({ simulations: 200, nodes: 50 });
    expect(third.playouts).toBe(8);
    await expect(engine.go({ simulations: 10, nodes: 0 })).rejects.toThrow(/nodes must be positive/);
  });

  test("a new game forgets the tree", async () => {
    const engine = new Engine(new UniformStub());
    await engine.go({ simulations: 20 });
    expect(engine.mcts.root).not.toBeNull();
    engine.newGame();
    expect(engine.mcts.root).toBeNull();
    expect(engine.game.ply).toBe(0);
  });
});

describe("the model file", () => {
  const bytes = new TextEncoder().encode("not really a network");
  const model = async (): Promise<ModelFile> => ({
    repo: "someone/model",
    revision: "0".repeat(40),
    tag: "v0",
    file: "model.onnx",
    sha256: await sha256Hex(bytes),
    bytes: bytes.byteLength,
  });
  const serve = (body: Uint8Array, status = 200) => {
    const urls: string[] = [];
    const fetchFn = (async (url: string) => {
      urls.push(url);
      return new Response(status === 200 ? (body as Uint8Array<ArrayBuffer>) : null, { status });
    }) as unknown as typeof fetch;
    return { fetchFn, urls };
  };
  /** Cache Storage in memory. */
  const memoryCaches = () => {
    const entries = new Map<string, Uint8Array>();
    const cache = {
      match: async (url: string) => {
        const found = entries.get(url);
        return found ? new Response(found as Uint8Array<ArrayBuffer>) : undefined;
      },
      put: async (url: string, response: Response) =>
        void entries.set(url, new Uint8Array(await response.arrayBuffer())),
      delete: async (key: string | globalThis.Request) => entries.delete(typeof key === "string" ? key : key.url),
      keys: async () => [...entries.keys()].map((url) => new globalThis.Request(url)),
    };
    const names: string[] = [];
    const storage = {
      open: async (name: string) => {
        names.push(name);
        return cache;
      },
    } as unknown as CacheStorage;
    return { storage, entries, names };
  };

  test("is fetched by commit, checked, cached and then read from the cache", async () => {
    const file = await model();
    const { fetchFn, urls } = serve(bytes);
    const { storage, entries, names } = memoryCaches();
    const progress: number[] = [];
    const loaded = await loadModel(file, { fetch: fetchFn, caches: storage, onProgress: (n) => progress.push(n) });
    expect(new TextDecoder().decode(loaded)).toBe("not really a network");
    expect(urls).toEqual([`https://huggingface.co/someone/model/resolve/${"0".repeat(40)}/model.onnx`]);
    expect(urls[0]).toBe(modelUrl(file));
    expect(progress.at(-1)).toBe(bytes.byteLength);
    expect(names).toEqual([CACHE_NAME]);
    expect(entries.size).toBe(1);
    await loadModel(file, { fetch: fetchFn, caches: storage });
    expect(urls.length).toBe(1); // from the cache
  });

  test("a damaged cached copy is fetched again; a wrong download is refused", async () => {
    const file = await model();
    const { storage, entries } = memoryCaches();
    entries.set(modelUrl(file), new TextEncoder().encode("damaged"));
    const { fetchFn, urls } = serve(bytes);
    await loadModel(file, { fetch: fetchFn, caches: storage });
    expect(urls.length).toBe(1);
    const wrong = serve(new TextEncoder().encode("something else"));
    await expect(loadModel(file, { fetch: wrong.fetchFn, caches: undefined })).rejects.toThrow(ModelError);
    const missing = serve(bytes, 404);
    await expect(loadModel(file, { fetch: missing.fetchFn, caches: undefined })).rejects.toThrow(/HTTP 404/);
  });

  test("ONNX Runtime's binary goes through the same verified cache", async () => {
    const file = {
      url: "https://example.org/assets/ort.wasm",
      bytes: bytes.byteLength,
      sha256: await sha256Hex(bytes),
    };
    const { fetchFn, urls } = serve(bytes);
    const { storage } = memoryCaches();
    await loadVerified(file, { fetch: fetchFn, caches: storage });
    await loadVerified(file, { fetch: fetchFn, caches: storage });
    expect(urls).toEqual([file.url]);
    await expect(
      loadVerified({ ...file, sha256: "0".repeat(64) }, { fetch: fetchFn, caches: undefined }),
    ).rejects.toThrow(/SHA-256/);
  });

  test("pruning keeps this version's files and drops older ones", async () => {
    const { storage, entries } = memoryCaches();
    for (const url of ["https://a.example/old.onnx", "https://a.example/new.onnx", "https://a.example/ort.wasm"]) {
      entries.set(url, bytes);
    }
    await pruneCache(["https://a.example/new.onnx", "https://a.example/ort.wasm"], storage);
    expect([...entries.keys()]).toEqual(["https://a.example/new.onnx", "https://a.example/ort.wasm"]);
    await pruneCache([], undefined); // no Cache Storage: nothing to do
  });

  test.each(Object.entries(ORT_BINARIES))(
    "the pinned %s ONNX Runtime binary is the installed package's file",
    async (_provider, binary) => {
      const path = new URL(`../node_modules/onnxruntime-web/dist/${binary.file}`, import.meta.url);
      const installed = new Uint8Array(readFileSync(path));
      expect(installed.byteLength).toBe(binary.bytes);
      expect(await sha256Hex(installed)).toBe(binary.sha256);
      expect(binary.url).toContain(binary.file.replace(/\.wasm$/, ""));
    },
  );

  test("the pinned fp16 file in the local cache has its SHA-256", async () => {
    const { cachedModel } = await import("../scripts/fetch-models.ts");
    const { MODELS } = await import("../src/models.ts");
    const { existsSync } = await import("node:fs");
    const path = cachedModel("fp16");
    if (!existsSync(path)) return;
    expect(await sha256Hex(readFileSync(path))).toBe(MODELS.fp16.sha256);
  });
});

describe("providers", () => {
  test("leaves per call and threads", () => {
    expect(BATCH_SIZE).toEqual({ webgpu: 64, wasm: 16 });
    expect([1, 2, 3, 4, 8, 16, undefined].map((n) => wasmThreads(n, true))).toEqual([1, 1, 1, 2, 2, 2, 1]);
    expect(wasmThreads(16, false)).toBe(1);
    expect(settingsFor("webgpu", 8, true)).toEqual({ provider: "webgpu", batchSize: 64, threads: 2 });
    expect(settingsFor("wasm", 2, true)).toEqual({ provider: "wasm", batchSize: 16, threads: 1 });
  });

  const adapter = (...features: string[]) => ({ requestAdapter: async () => ({ features: new Set(features) }) });

  test("what the browser's WebGPU offers", async () => {
    expect(await detectGpu(undefined)).toBe("no-webgpu");
    expect(await detectGpu({ requestAdapter: async () => null })).toBe("no-adapter");
    const throwing = {
      requestAdapter: async () => {
        throw new Error("disabled");
      },
    };
    expect(await detectGpu(throwing)).toBe("no-adapter");
    expect(await detectGpu(adapter("shader-f16", "timestamp-query"))).toEqual({ shaderF16: true });
    expect(await detectGpu(adapter("timestamp-query"))).toEqual({ shaderF16: false });
    expect(await detectGpu({ requestAdapter: async () => ({}) })).toEqual({ shaderF16: false });
    // A software renderer (fallback adapter) is slower than WebAssembly.
    const software = { features: new Set(["shader-f16"]), info: { isFallbackAdapter: true } };
    expect(await detectGpu({ requestAdapter: async () => software })).toBe("no-adapter");
    expect(await detectGpu({ requestAdapter: async () => ({ isFallbackAdapter: true }) })).toBe("no-adapter");
  });

  test("shader-f16 available: WebGPU with the fp16 network", async () => {
    expect(chooseBackend(await detectGpu(adapter("shader-f16")))).toEqual({ provider: "webgpu", model: "fp16" });
  });

  test("WebGPU without shader-f16: WebGPU with the fp32 network, not the CPU", async () => {
    expect(chooseBackend(await detectGpu(adapter()))).toEqual({
      provider: "webgpu",
      model: "fp32",
      reason: "no-shader-f16",
    });
  });

  test("no WebGPU or no adapter: WebAssembly with the fp16 network", () => {
    expect(chooseBackend("no-webgpu")).toEqual({ provider: "wasm", model: "fp16", reason: "no-webgpu" });
    expect(chooseBackend("no-adapter")).toEqual({ provider: "wasm", model: "fp16", reason: "no-adapter" });
  });

  test("a forced provider", () => {
    expect(chooseBackend({ shaderF16: true }, "wasm")).toEqual({
      provider: "wasm",
      model: "fp16",
      reason: "requested",
    });
    expect(chooseBackend("no-webgpu", "webgpu")).toEqual({ provider: "webgpu", model: "fp16" });
    expect(chooseBackend({ shaderF16: false }, "webgpu")).toMatchObject({ provider: "webgpu", model: "fp32" });
  });
});

describe("the worker protocol", () => {
  /** A client wired to the handler in this thread, as a Worker would carry the messages. */
  function connect(boot: Boot) {
    const listeners: ((event: { data: Reply }) => void)[] = [];
    const replies: Reply[] = [];
    const post = (reply: Reply) => {
      replies.push(reply);
      queueMicrotask(() => {
        for (const listener of listeners) listener({ data: reply });
      });
    };
    const handle = createHandler(post, boot);
    const worker: WorkerLike = {
      postMessage: (request: Request) => void handle(request),
      addEventListener: (_, listener) => listeners.push(listener),
    };
    return { client: new EngineClient(worker), replies };
  }
  const stubBoot: Boot = async (_, post) => {
    post({ type: "loading", loaded: 5, total: 10 });
    return {
      engine: new Engine(new UniformStub()),
      ready: { type: "ready", provider: "wasm", reason: "requested", threads: 1, batchSize: 16 },
    };
  };

  test("init, position, go with progress, stop, new game", async () => {
    const { client } = connect(stubBoot);
    const loading: number[] = [];
    const ready = await client.init({ provider: "wasm" }, (loaded) => loading.push(loaded));
    expect(ready).toMatchObject({ provider: "wasm", reason: "requested", threads: 1, batchSize: 16 });
    expect(loading).toEqual([5]);
    client.newGame();
    client.position(undefined, ["e2e4"]);
    const info = await client.go({ simulations: 50 });
    expect(info.playouts).toBe(50);
    client.position("8/8/4k3/8/8/4K3/8/R7 w - - 0 1");
    const progress: SearchInfo[] = [];
    const long = client.go({ movetime: 30 }, (interim) => progress.push(interim));
    setTimeout(() => client.stop(), 400); // after a progress report (every 0.25 s)
    const stopped = await long;
    expect(stopped.seconds).toBeLessThan(5);
    expect(progress.length).toBeGreaterThan(0);
  });

  test("errors reach the right promise or the error callback", async () => {
    const { client } = connect(stubBoot);
    const errors: string[] = [];
    client.onError = (text) => errors.push(text);
    client.position(undefined, []); // before init
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(errors).toEqual(["the engine is not ready for position"]);
    await client.init();
    client.position(undefined, ["e2e5"]);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(errors[1]).toMatch(/illegal move/);
    await expect(client.go({})).rejects.toThrow(/simulations, movetime or policy/);
    const quiet = connect(stubBoot); // no error callback set: the error is dropped
    quiet.client.position(undefined, []);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const failing = connect(async () => {
      throw new Error("no model");
    });
    await expect(failing.client.init()).rejects.toThrow(/no model/);
    const thrown = connect(async () => {
      throw "plain";
    });
    await expect(thrown.client.init()).rejects.toThrow(/plain/);
  });
});

describe("playouts and network evaluations per move", () => {
  // Each preset's playouts (Normal, Strong and Max on a fast and a slow device, the Custom
  // floor) reach the search exactly.
  test.each([32, 100, 200, 300, 400, 800, 1600])("go with %i playouts searches exactly that many", async (n) => {
    const engine = new Engine(new NetworkEvaluator(fakeNetwork(0).run));
    const info = await engine.go({ simulations: n });
    expect(info.playouts).toBe(n);
  });

  test("the network's count excludes cache hits, so a repeated opening is not 'faster'", async () => {
    const evaluator = new NetworkEvaluator(fakeNetwork(0, [1, 1, 0]).run);
    const engine = new Engine(evaluator);
    const first = await engine.go({ simulations: 64 });
    expect(first.evaluated).toBe(evaluator.positions);
    expect(first.evaluated).toBeGreaterThan(0);
    expect(first.evaluatedPerSecond).toBeCloseTo(first.evaluated / first.seconds, 3);
    engine.newGame(); // a new tree, the same cache: the second game repeats the first
    const second = await engine.go({ simulations: 64 });
    expect(second.playouts).toBe(64);
    expect(second.evaluated).toBe(0);
    expect(second.evaluatedPerSecond).toBe(0);
    const policy = await engine.go({ policy: true });
    expect([policy.playouts, policy.evaluated]).toEqual([0, 0]);
  });

  test("an evaluator that does not count gives zero network evaluations", async () => {
    const silent = { evaluate: (leaves: readonly Leaf[]) => new UniformStub().evaluate(leaves) };
    const info = await new Engine(silent).go({ simulations: 10 });
    expect([info.playouts, info.evaluated]).toEqual([10, 0]);
    const policy = await new Engine(silent).go({ policy: true });
    expect([policy.playouts, policy.evaluated]).toEqual([0, 0]);
  });
});

describe("the runner", () => {
  test("hands ONNX Runtime the verified binary, so it fetches nothing itself", async () => {
    const env = { wasm: {} as Record<string, unknown> };
    const created: unknown[] = [];
    const ort = {
      env,
      InferenceSession: { create: async (...args: unknown[]) => created.push(args) && { release: async () => {} } },
    } as unknown as Parameters<typeof createRunner>[0];
    const binary = new Uint8Array([0, 97, 115, 109]);
    await createRunner(ort, new Uint8Array(1), settingsFor("wasm", 4, true), binary);
    expect(env.wasm).toMatchObject({ numThreads: 2, proxy: false, wasmBinary: binary });
    expect(created).toHaveLength(1);
  });
});
