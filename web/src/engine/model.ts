/**
 * Large files the engine needs (the network, from the Hugging Face Hub at its pinned commit,
 * and ONNX Runtime's WebAssembly binary): checked by size and SHA-256 before use, and kept
 * in the browser's Cache Storage so that later visits load them without the network. A
 * cached copy that fails the check is dropped and fetched again. The app caches them itself
 * because the host's large files arrive through signed CDN addresses that change on every
 * request, which the browser's HTTP cache never reuses.
 */
import { type ModelFile, modelUrl } from "../models.ts";

export class ModelError extends Error {
  override name = "ModelError";
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes as Uint8Array<ArrayBuffer>);
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

export interface LoadOptions {
  readonly fetch?: typeof fetch;
  /** Cache Storage (default: the browser's, if any). */
  readonly caches?: CacheStorage | undefined;
  /** Bytes received so far and the file's size. */
  readonly onProgress?: (loaded: number, total: number) => void;
}

export const CACHE_NAME = "chessnet-models";

/** A file known by its address, size and SHA-256. */
export interface VerifiedFile {
  readonly url: string;
  readonly bytes: number;
  readonly sha256: string;
}

async function verified(file: VerifiedFile, bytes: Uint8Array): Promise<boolean> {
  return bytes.byteLength === file.bytes && (await sha256Hex(bytes)) === file.sha256;
}

/** The model's bytes, from the cache or the Hub, SHA-256 checked. */
export function loadModel(model: ModelFile, options: LoadOptions = {}): Promise<Uint8Array> {
  return loadVerified({ url: modelUrl(model), bytes: model.bytes, sha256: model.sha256 }, options);
}

/**
 * Drop cached files other than `keep` (earlier models and runtimes), so that the cache
 * holds one copy of each file the current version uses.
 */
export async function pruneCache(keep: readonly string[], storage: CacheStorage | undefined = globalThis.caches) {
  if (!storage) return;
  const cache = await storage.open(CACHE_NAME);
  const wanted = new Set(keep.map((url) => new URL(url, globalThis.location?.href).href));
  for (const request of await cache.keys()) if (!wanted.has(request.url)) await cache.delete(request);
}

/** A file's bytes, from the cache or the network, size and SHA-256 checked. */
export async function loadVerified(file: VerifiedFile, options: LoadOptions = {}): Promise<Uint8Array> {
  const { fetch: fetchFn = fetch, caches: storage = globalThis.caches, onProgress } = options;
  const { url } = file;
  const cache = storage ? await storage.open(CACHE_NAME) : undefined;
  const cached = await cache?.match(url);
  if (cached) {
    const bytes = new Uint8Array(await cached.arrayBuffer());
    if (await verified(file, bytes)) {
      onProgress?.(bytes.byteLength, file.bytes);
      return bytes;
    }
    await cache?.delete(url);
  }
  const response = await fetchFn(url);
  if (!response.ok || response.body === null) throw new ModelError(`${url}: HTTP ${response.status}`);
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.(loaded, file.bytes);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  if (!(await verified(file, bytes))) {
    throw new ModelError(`${url}: the download is not the expected file (size or SHA-256 differs)`);
  }
  await cache?.put(url, new Response(bytes as Uint8Array<ArrayBuffer>));
  return bytes;
}
