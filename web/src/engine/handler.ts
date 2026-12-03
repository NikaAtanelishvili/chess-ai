/**
 * The engine worker's message handling, apart from the worker itself so that it runs in
 * tests: `init` boots the engine (provider, model, session), then `newGame`, `position`,
 * `go` and `stop` drive it. A `go` runs while later messages (a `stop`) are handled.
 */
import { INPUT_SIZE } from "../core/encoding.ts";
import { MODELS } from "../models.ts";
import { Engine } from "./engine.ts";
import { loadModel } from "./model.ts";
import { NetworkEvaluator } from "./network.ts";
import type { InitRequest, Ready, Reply, Request } from "./protocol.ts";
import { type CpuReason, createRunner, detectProvider, loadOrt, type Provider, settingsFor } from "./providers.ts";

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
  const model = await loadModel(MODELS[request.model ?? "fp16"], {
    onProgress: (loaded, total) => post({ type: "loading", loaded, total }),
  });
  let provider: Provider;
  let reason: CpuReason | undefined;
  if (request.provider === "webgpu" || request.provider === "wasm") {
    provider = request.provider;
    if (provider === "wasm") reason = "requested";
  } else {
    ({ provider, reason } = await detectProvider());
  }
  const start = async (chosen: Provider) => {
    const settings = settingsFor(chosen, navigator.hardwareConcurrency, globalThis.crossOriginIsolated === true);
    const runner = await createRunner(await loadOrt(chosen), model, settings);
    // One evaluation before answering: a GPU that creates a session but cannot run it falls
    // back to the CPU here, so the badge names the provider that really plays.
    await runner.run(new Float32Array(INPUT_SIZE), 1);
    return { settings, runner };
  };
  let started: Awaited<ReturnType<typeof start>>;
  try {
    started = await start(provider);
  } catch (error) {
    if (provider !== "webgpu") throw error;
    reason = "webgpu-failed";
    started = await start("wasm");
  }
  const { settings, runner } = started;
  const engine = new Engine(new NetworkEvaluator(runner.run), { batchSize: settings.batchSize });
  const ready: Ready = {
    type: "ready",
    ...settings,
    isolated: globalThis.crossOriginIsolated === true,
    ...(reason && { reason }),
  };
  return { engine, ready };
};
/* v8 ignore stop -- @preserve */
