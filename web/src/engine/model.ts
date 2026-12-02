/**
 * The network file: downloaded from the Hugging Face Hub at its pinned commit, checked by
 * size and SHA-256 before use, and kept in the browser's Cache Storage so that later visits
 * load it without the network. A cached copy that fails the check is dropped and fetched
 * again.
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

async function verified(model: ModelFile, bytes: Uint8Array): Promise<boolean> {
  return bytes.byteLength === model.bytes && (await sha256Hex(bytes)) === model.sha256;
}

/** The model's bytes, from the cache or the Hub, SHA-256 checked. */
export async function loadModel(model: ModelFile, options: LoadOptions = {}): Promise<Uint8Array> {
  const { fetch: fetchFn = fetch, caches: storage = globalThis.caches, onProgress } = options;
  const url = modelUrl(model);
  const cache = storage ? await storage.open(CACHE_NAME) : undefined;
  const cached = await cache?.match(url);
  if (cached) {
    const bytes = new Uint8Array(await cached.arrayBuffer());
    if (await verified(model, bytes)) {
      onProgress?.(bytes.byteLength, model.bytes);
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
    onProgress?.(loaded, model.bytes);
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  if (!(await verified(model, bytes))) {
    throw new ModelError(`${url}: the download is not the expected file (size or SHA-256 differs)`);
  }
  await cache?.put(url, new Response(bytes as Uint8Array<ArrayBuffer>));
  return bytes;
}
