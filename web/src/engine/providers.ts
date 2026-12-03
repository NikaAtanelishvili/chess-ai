/**
 * Where the network runs: WebGPU when the browser has an adapter, else WebAssembly on the
 * CPU, with the settings the speed test chose (docs/WEB_PERF.md, docs/DECISIONS.md).
 */
import type * as Ort from "onnxruntime-web";
import { INPUT_SIZE } from "../core/encoding.ts";
import type { RunNetwork } from "./network.ts";

export type Provider = "webgpu" | "wasm";

/** Why the CPU path was taken, for the app's status badge. */
export type CpuReason = "no-webgpu" | "no-adapter" | "webgpu-failed" | "requested";

export interface ProviderSettings {
  readonly provider: Provider;
  /** Leaves per network call. */
  readonly batchSize: number;
  /** WebAssembly threads (1 unless the page is cross-origin isolated). */
  readonly threads: number;
}

/** Leaves per network call: larger batches pay off on the GPU, not on the CPU. */
export const BATCH_SIZE: Record<Provider, number> = { webgpu: 64, wasm: 16 };

/**
 * min(2, physical cores). Browsers report logical processors only, so half of them count as
 * physical cores (at least one): 2 threads from 4 logical processors up. More than 2 threads
 * made the speed test slower.
 */
export function wasmThreads(hardwareConcurrency: number | undefined, isolated: boolean): number {
  if (!isolated) return 1; // SharedArrayBuffer, which threads need, requires isolation
  return Math.min(2, Math.max(1, Math.floor((hardwareConcurrency ?? 1) / 2)));
}

export function settingsFor(provider: Provider, hardwareConcurrency: number | undefined, isolated: boolean) {
  return { provider, batchSize: BATCH_SIZE[provider], threads: wasmThreads(hardwareConcurrency, isolated) };
}

interface Gpu {
  requestAdapter(): Promise<unknown>;
}

/** WebGPU if the browser offers an adapter, else WebAssembly and the reason. */
export async function detectProvider(
  gpu: Gpu | undefined = (globalThis.navigator as { gpu?: Gpu } | undefined)?.gpu,
): Promise<{ provider: Provider; reason?: CpuReason }> {
  if (gpu === undefined) return { provider: "wasm", reason: "no-webgpu" };
  try {
    if ((await gpu.requestAdapter()) !== null) return { provider: "webgpu" };
  } catch {
    // An adapter request can throw where WebGPU is disabled: the CPU path.
  }
  return { provider: "wasm", reason: "no-adapter" };
}

/* v8 ignore start -- @preserve the browser's bundles: the end-to-end tests load them */
/** ONNX Runtime Web's WebGPU bundle only for WebGPU; the plain WebAssembly build otherwise. */
export async function loadOrt(provider: Provider): Promise<typeof Ort> {
  return provider === "webgpu" ? await import("onnxruntime-web/webgpu") : await import("onnxruntime-web/wasm");
}
/* v8 ignore stop -- @preserve */

/** An inference session on `model` and the function the evaluator calls. */
export async function createRunner(
  ort: typeof Ort,
  model: Uint8Array,
  settings: ProviderSettings,
  wasmBinary?: Uint8Array,
): Promise<{ run: RunNetwork; release: () => Promise<void> }> {
  ort.env.wasm.numThreads = settings.threads;
  ort.env.wasm.proxy = false;
  if (wasmBinary !== undefined) ort.env.wasm.wasmBinary = wasmBinary;
  const session = await ort.InferenceSession.create(model, {
    executionProviders: [settings.provider],
    graphOptimizationLevel: "all",
  });
  const run: RunNetwork = async (planes, count) => {
    const input = new ort.Tensor("float32", planes.subarray(0, count * INPUT_SIZE), [count, 19, 8, 8]);
    const output = await session.run({ planes: input });
    const policy = (await (output.policy as Ort.Tensor).getData()) as Float32Array;
    const wdl = (await (output.value as Ort.Tensor).getData()) as Float32Array;
    return { policy, wdl };
  };
  return { run, release: () => session.release() };
}
