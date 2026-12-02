/**
 * Download the network files the tests run (src/models.ts) into .cache/models/, named by
 * their SHA-256, from the Hugging Face Hub at pinned commits. A file already there with the
 * right SHA-256 is kept; a download that differs in any byte is refused.
 *
 *   node scripts/fetch-models.ts [fp16] [fp32] [--from fp16=path/to/model.fp16.onnx]
 *
 * `--from` takes a local copy instead (its SHA-256 is checked the same way).
 */
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { MODELS, type ModelName, modelUrl } from "../src/models.ts";

export const CACHE = resolve(import.meta.dirname, "..", ".cache", "models");

export function cachedModel(name: ModelName): string {
  return resolve(CACHE, `${MODELS[name].sha256}.onnx`);
}

const sha256 = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");

async function fetchModel(name: ModelName, from?: string): Promise<void> {
  const model = MODELS[name];
  const target = cachedModel(name);
  if (existsSync(target) && sha256(readFileSync(target)) === model.sha256) {
    console.log(`${name}: ${target} already there, SHA-256 verified`);
    return;
  }
  let bytes: Uint8Array;
  if (from) {
    bytes = readFileSync(from);
  } else {
    const url = modelUrl(model);
    console.log(`${name}: downloading ${url}`);
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    bytes = new Uint8Array(await response.arrayBuffer());
  }
  const digest = sha256(bytes);
  if (digest !== model.sha256) throw new Error(`${name}: SHA-256 ${digest} is not the pinned ${model.sha256}`);
  mkdirSync(CACHE, { recursive: true });
  writeFileSync(`${target}.part`, bytes);
  renameSync(`${target}.part`, target);
  console.log(`${name}: ${target} (${(bytes.byteLength / 1e6).toFixed(1)} MB), SHA-256 verified`);
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  const sources = new Map<string, string>();
  const names: ModelName[] = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i] as string;
    if (arg === "--from") {
      const [name, path] = (args[++i] ?? "").split("=");
      if (!name || !path) throw new Error("--from takes <model>=<path>");
      sources.set(name, path);
    } else if (arg in MODELS) {
      names.push(arg as ModelName);
    } else {
      throw new Error(`unknown model ${arg} (known: ${Object.keys(MODELS).join(", ")})`);
    }
  }
  for (const name of names.length > 0 ? names : (Object.keys(MODELS) as ModelName[])) {
    await fetchModel(name, sources.get(name));
  }
}
