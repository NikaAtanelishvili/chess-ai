/**
 * ONNX Runtime Web's WebAssembly binaries, pinned by size and SHA-256 (onnxruntime-web
 * 1.31.1; test/engine.test.ts checks these against the installed package). The worker
 * downloads the one its provider needs through the app's verified cache and hands the bytes
 * to ONNX Runtime (`env.wasm.wasmBinary`), so ONNX Runtime fetches nothing itself.
 */
import webgpuUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import type { VerifiedFile } from "./model.ts";
import type { Provider } from "./providers.ts";

export const ORT_BINARIES: Record<Provider, VerifiedFile & { readonly file: string }> = {
  /** The WebGPU build (asyncify): over Cloudflare Pages' 25 MiB file limit. */
  webgpu: {
    file: "ort-wasm-simd-threaded.asyncify.wasm",
    url: webgpuUrl,
    bytes: 28_747_738,
    sha256: "ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec",
  },
  /** The plain WebAssembly build, for the CPU. */
  wasm: {
    file: "ort-wasm-simd-threaded.wasm",
    url: wasmUrl,
    bytes: 14_848_852,
    sha256: "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
  },
};
