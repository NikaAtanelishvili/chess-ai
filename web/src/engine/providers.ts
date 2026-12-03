/**
 * Where the network runs: WebGPU when the browser has an adapter, else WebAssembly on the
 * CPU, with the settings the speed test chose (docs/WEB_PERF.md, docs/DECISIONS.md).
 */
import type * as Ort from "onnxruntime-web";
import { INPUT_SIZE } from "../core/encoding.ts";
import type { ModelName } from "../models.ts";
import type { RunNetwork } from "./network.ts";

export type Provider = "webgpu" | "wasm";

/** Why the CPU path was taken, for the app's status badge. */
export type CpuReason = "no-webgpu" | "no-adapter" | "webgpu-failed" | "requested";

/**
 * Why the engine runs other than on the default (WebGPU with the half-precision network):
 * a CPU reason, or a GPU without half-precision shaders, which runs the float32 network.
 */
export type BackendReason = CpuReason | "no-shader-f16";

/** Where the network runs and which file of it. */
export interface Backend {
  readonly provider: Provider;
  readonly model: ModelName;
  readonly reason?: BackendReason;
}

/** What the browser offers: no WebGPU, WebGPU without an adapter, or an adapter. */
export type GpuSupport = "no-webgpu" | "no-adapter" | { readonly shaderF16: boolean };

/**
 * The backend for what the browser offers. The half-precision network needs the GPU's
 * `shader-f16` feature; a GPU without it runs the float32 network (about 5x the CPU's speed
 * in the speed test) rather than falling back to the CPU. The CPU runs the half-precision
 * file (ONNX Runtime converts its weights once). `requested` forces a provider.
 */
export function chooseBackend(gpu: GpuSupport, requested: Provider | "auto" = "auto"): Backend {
  if (requested === "wasm") return { provider: "wasm", model: "fp16", reason: "requested" };
  if (typeof gpu === "string") {
    // Forced WebGPU is attempted anyway (it falls back to the CPU if it fails).
    return requested === "webgpu"
      ? { provider: "webgpu", model: "fp16" }
      : { provider: "wasm", model: "fp16", reason: gpu };
  }
  return gpu.shaderF16
    ? { provider: "webgpu", model: "fp16" }
    : { provider: "webgpu", model: "fp32", reason: "no-shader-f16" };
}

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
  requestAdapter(): Promise<{
    readonly features?: { has(feature: string): boolean };
    readonly info?: { readonly isFallbackAdapter?: boolean };
    readonly isFallbackAdapter?: boolean;
  } | null>;
}

/**
 * What this browser's WebGPU offers: no WebGPU, no (hardware) adapter, or an adapter and
 * whether it has half-precision shaders.
 */
export async function detectGpu(
  gpu: Gpu | undefined = (globalThis.navigator as { gpu?: Gpu } | undefined)?.gpu,
): Promise<GpuSupport> {
  if (gpu === undefined) return "no-webgpu";
  try {
    const adapter = await gpu.requestAdapter();
    // A fallback adapter is a software renderer, far slower than WebAssembly: the CPU path.
    const software = adapter?.info?.isFallbackAdapter === true || adapter?.isFallbackAdapter === true;
    if (adapter !== null && !software) return { shaderF16: adapter.features?.has("shader-f16") === true };
  } catch {
    // An adapter request can throw where WebGPU is disabled: the CPU path.
  }
  return "no-adapter";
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
