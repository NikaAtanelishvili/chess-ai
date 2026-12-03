/**
 * The engine worker's message handling, apart from the worker itself so that it runs in
 * tests: `init` boots the engine (provider, model, session), then `newGame`, `position`,
 * `go` and `stop` drive it. A `go` runs while later messages (a `stop`) are handled.
 */
import { INPUT_SIZE } from "../core/encoding.ts";
import { MODELS, type ModelName, modelUrl } from "../models.ts";
import { Engine } from "./engine.ts";
import { loadModel, loadVerified, pruneCache } from "./model.ts";
import { NetworkEvaluator } from "./network.ts";
import type { InitRequest, Ready, Reply, Request } from "./protocol.ts";
import {
  type Backend,
  chooseBackend,
  createRunner,
  detectGpu,
  loadOrt,
  type Provider,
  settingsFor,
} from "./providers.ts";
import { ORT_BINARIES } from "./runtime.ts";

export type Boot = (request: InitRequest, post: (reply: Reply) => void) => Promise<{ engine: Engine; ready: Ready }>;

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

export function createHandler(post: (reply: Reply) => void, boot: Boot): (request: Request) => Promise<void> {
  let engine: Engine | null = null;
  return async (request) => {
    try {
      if (request.type === "init") {
        const booted = await boot(request, post);
        engine = booted.engine;
        post(booted.ready);
        return;
      }
      if (engine === null) throw new Error(`the engine is not ready for ${request.type}`);
      if (request.type === "newGame") engine.newGame();
      else if (request.type === "position") engine.position(request.fen, request.moves);
      else if (request.type === "stop") engine.stop();
      else {
        const { id, type: _, ...options } = request;
        try {
          const info = await engine.go(options, (interim) => post({ type: "progress", id, info: interim }));
          post({ type: "result", id, info });
        } catch (error) {
          post({ type: "error", id, message: message(error) });
        }
      }
    } catch (error) {
      post({ type: "error", message: message(error) });
    }
  };
}

/* v8 ignore start -- @preserve browser only (navigator, WebGPU, Cache Storage): the end-to-end tests run it */
/** The browser's engine: provider, model from the Hub (cached, SHA-256 checked), session. */
export const bootBrowser: Boot = async (request, post) => {
  // Where to run and which network file: WebGPU with fp16, WebGPU with fp32 on a GPU
  // without shader-f16, or the CPU (see chooseBackend).
  const gpu = request.provider === "wasm" ? "no-webgpu" : await detectGpu();
  const chosen = chooseBackend(gpu, request.provider ?? "auto");
  const backend: Backend = request.model ? { ...chosen, model: request.model } : chosen;
  // The network and the provider's ONNX Runtime binary, from the verified cache or the
  // network, with one progress bar for both.
  const downloads = new Map<string, { loaded: number; total: number }>();
  const progress = (name: string) => (loaded: number, total: number) => {
    downloads.set(name, { loaded, total });
    let sum = 0;
    let size = 0;
    for (const entry of downloads.values()) {
      sum += entry.loaded;
      size += entry.total;
    }
    post({ type: "loading", loaded: sum, total: size });
  };
  const network = (name: ModelName) => {
    if (!downloads.has(name)) downloads.set(name, { loaded: 0, total: MODELS[name].bytes });
    return loadModel(MODELS[name], { onProgress: progress(name) });
  };
  const binary = (provider: Provider) => {
    if (!downloads.has(provider)) downloads.set(provider, { loaded: 0, total: ORT_BINARIES[provider].bytes });
    return loadVerified(ORT_BINARIES[provider], { onProgress: progress(provider) });
  };
  downloads.set(backend.model, { loaded: 0, total: MODELS[backend.model].bytes });
  downloads.set(backend.provider, { loaded: 0, total: ORT_BINARIES[backend.provider].bytes });
  const start = async ({ provider, model }: Backend) => {
    const [bytes, wasmBinary] = await Promise.all([network(model), binary(provider)]);
    const settings = settingsFor(provider, navigator.hardwareConcurrency, globalThis.crossOriginIsolated === true);
    const runner = await createRunner(await loadOrt(provider), bytes, settings, wasmBinary);
    // One evaluation before answering: a GPU that creates a session but cannot run it falls
    // back to the CPU here, so the badge names the provider that really plays.
    await runner.run(new Float32Array(INPUT_SIZE), 1);
    return { settings, runner };
  };
  let started: Awaited<ReturnType<typeof start>>;
  let active = backend;
  try {
    started = await start(backend);
  } catch (error) {
    if (backend.provider !== "webgpu") throw error;
    console.warn(`chessnet: WebGPU could not run the network (${message(error)}); using the processor`);
    active = { provider: "wasm", model: "fp16", reason: "webgpu-failed" };
    started = await start(active);
  }
  // Earlier versions' files go; this version's (either network, either binary) stay.
  const current = [...Object.values(MODELS).map(modelUrl), ORT_BINARIES.webgpu.url, ORT_BINARIES.wasm.url];
  await pruneCache(current).catch(() => undefined);
  const { settings, runner } = started;
  const engine = new Engine(new NetworkEvaluator(runner.run), { batchSize: settings.batchSize });
  const ready: Ready = {
    type: "ready",
    ...settings,
    model: active.model,
    isolated: globalThis.crossOriginIsolated === true,
    ...(active.reason && { reason: active.reason }),
  };
  return { engine, ready };
};
/* v8 ignore stop -- @preserve */
