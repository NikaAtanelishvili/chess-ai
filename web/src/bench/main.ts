/**
 * The browser speed test: ONNX Runtime Web with one execution provider (WebAssembly or
 * WebGPU), every model variant and batch size, then the prototype search end to end.
 * Results go to ``window.__benchResults`` (read by bench/run.ts) and to the dev server.
 */
import type { InferenceSession, Tensor } from "onnxruntime-web";
import { fastRules, PLANES, POLICY_SIZE, publicRules, type Rules, search } from "./prototype.ts";

type Ort = typeof import("onnxruntime-web");

const params = new URLSearchParams(location.search);
const ep = params.get("ep") === "webgpu" ? "webgpu" : "wasm";
const threads = Number(params.get("threads") ?? Math.min(4, navigator.hardwareConcurrency || 1));
const variants = (params.get("variants") ?? "fp32,fp16,int8").split(",");
const batches = (params.get("batches") ?? "1,16,32,64").split(",").map(Number);
const simulations = Number(params.get("simulations") ?? 800);
const leafBatches = (params.get("leaf") ?? "16,32").split(",").map(Number);
// "public": chess.js's public API; "fast": its internals (an estimate of a lean move generator).
const rulesNames = (params.get("rules") ?? "public").split(",");
// Opening, middlegame and endgame positions for the search.
const POSITIONS = [
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8",
  "8/5pk1/6p1/3R4/5P2/r5PP/5K2/8 b - - 0 41",
];

const status = document.querySelector("#status") as HTMLElement;
const log = document.querySelector("#log") as HTMLElement;
const say = (line: string) => {
  status.textContent = line;
  log.textContent += `${line}\n`;
};

function randomPlanes(count: number): Float32Array {
  const planes = new Float32Array(count * PLANES * 64);
  let seed = 12345;
  for (let i = 0; i < planes.length; i++) {
    seed = (seed * 1103515245 + 12345) >>> 0;
    planes[i] = seed % 7 === 0 ? 1 : 0;
  }
  return planes;
}

async function time(run: () => Promise<unknown>, seconds = 1.5): Promise<number> {
  for (let i = 0; i < 3; i++) await run();
  let runs = 0;
  const started = performance.now();
  while (performance.now() - started < seconds * 1000 || runs < 5) {
    await run();
    runs++;
  }
  return (performance.now() - started) / runs;
}

async function main(): Promise<void> {
  // The WebGPU bundle for WebGPU; the plain WebAssembly build (no WebGPU code) otherwise.
  const ort: Ort = ep === "webgpu" ? await import("onnxruntime-web/webgpu") : await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.proxy = false;
  const environment: Record<string, unknown> = {
    userAgent: navigator.userAgent,
    ep,
    threads,
    crossOriginIsolated,
    hardwareConcurrency: navigator.hardwareConcurrency,
    deviceMemory: (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? null,
    ortVersion: ort.env.versions.web,
  };
  if (ep === "webgpu") {
    type Adapter = { info?: Record<string, unknown>; isFallbackAdapter?: boolean };
    const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    const adapter = (gpu ? await gpu.requestAdapter() : null) as Adapter | null;
    // GPUAdapterInfo's fields are getters, which JSON.stringify skips: copy them.
    const info: Record<string, unknown> = adapter?.info ?? {};
    environment.webgpu = adapter
      ? {
          ...Object.fromEntries(
            ["vendor", "architecture", "device", "description"].map((key) => [key, info[key]]),
          ),
          fallback: adapter.isFallbackAdapter ?? info.isFallbackAdapter ?? null,
        }
      : null;
    if (!adapter) {
      finish({ environment, error: gpu ? "no WebGPU adapter" : "navigator.gpu is missing" });
      return;
    }
  }
  say(`ORT ${environment.ortVersion}, ${ep}, ${threads} thread(s), isolated: ${crossOriginIsolated}`);
  const inference: Record<string, unknown>[] = [];
  const mcts: Record<string, unknown>[] = [];
  for (const variant of variants) {
    const response = await fetch(`/models/${variant}.onnx`);
    const model = new Uint8Array(await response.arrayBuffer());
    const created = performance.now();
    let session: InferenceSession;
    try {
      session = await ort.InferenceSession.create(model, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
      });
    } catch (error) {
      inference.push({ variant, error: String(error) });
      say(`${variant}: ${error}`);
      continue;
    }
    const createMs = performance.now() - created;
    const run = async (planes: Float32Array, count: number) => {
      const input = new ort.Tensor("float32", planes.subarray(0, count * PLANES * 64), [count, PLANES, 8, 8]);
      const output = await session.run({ planes: input });
      const policy = (await (output.policy as Tensor).getData()) as Float32Array;
      const value = (await (output.value as Tensor).getData()) as Float32Array;
      return { policy, value };
    };
    for (const batch of batches) {
      const planes = randomPlanes(batch);
      const ms = await time(() => run(planes, batch));
      inference.push({ variant, bytes: model.byteLength, createMs, batch, ms, positionsPerSecond: (batch / ms) * 1000 });
      say(`${variant} batch ${batch}: ${ms.toFixed(1)} ms, ${((batch / ms) * 1000).toFixed(0)} positions/s`);
    }
    for (const rulesName of rulesNames) {
      const rules: (fen: string) => Rules<unknown> = rulesName === "fast" ? fastRules : publicRules;
      for (const leaf of leafBatches) {
        const rates: number[] = [];
        for (const fen of POSITIONS) {
          await search(rules(fen), 64, leaf, run); // warm-up
          const started = performance.now();
          const result = await search(rules(fen), simulations, leaf, run);
          const seconds = (performance.now() - started) / 1000;
          rates.push(result.playouts / seconds);
          mcts.push({ variant, rules: rulesName, leaf, fen, playouts: result.playouts, evaluations: result.evaluations, seconds, best: result.best });
        }
        const mean = rates.reduce((sum, rate) => sum + rate, 0) / rates.length;
        say(`${variant} search (${rulesName}), ${leaf} leaves per call: ${rates.map((r) => r.toFixed(0)).join(", ")} playouts/s (mean ${mean.toFixed(0)})`);
      }
    }
    await session.release();
  }
  finish({ environment, inference, mcts, policySize: POLICY_SIZE });
}

function finish(results: Record<string, unknown>): void {
  const target = window as Window & { __benchResults?: unknown; __benchDone?: boolean };
  target.__benchResults = results;
  target.__benchDone = true;
  say("done");
  void fetch("/__bench-results", { method: "POST", body: JSON.stringify(results) }).catch(() => {});
}

main().catch((error) => {
  say(`failed: ${error}`);
  finish({ error: String(error) });
});
