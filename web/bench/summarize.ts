/**
 * Markdown tables from the speed test's results (bench/results/*.json) and the variants'
 * accuracy (public/models/variants.json): inference per provider, variant and batch, and
 * the search's playouts per second.
 *
 *   node bench/summarize.ts
 */
import { readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

type Inference = { variant: string; bytes?: number; batch?: number; ms?: number; error?: string };
type Search = { variant: string; rules?: string; leaf: number; playouts: number; seconds: number };
type Run = {
  browser: string;
  environment?: { ep: string; threads: number; webgpu?: { vendor?: string; architecture?: string } };
  inference?: Inference[];
  mcts?: Search[];
  error?: string;
};

const folder = resolve(import.meta.dirname, "results");
// bench/results/ and, for configurations not run again, bench/results/first-pass/.
const read = (directory: string) =>
  readdirSync(directory)
    .filter((name) => name.endsWith(".json") && !name.startsWith("manual-"))
    .sort()
    .map((name) => JSON.parse(readFileSync(resolve(directory, name), "utf8")) as Run);
const latest = read(folder);
const key = (run: Run) => `${run.browser}|${run.environment?.ep}|${run.environment?.threads}`;
const earlier = read(resolve(folder, "first-pass")).filter((run) => !latest.some((other) => key(other) === key(run)));
const runs: Run[] = [...latest, ...earlier];
const accuracy = JSON.parse(
  readFileSync(resolve(import.meta.dirname, "..", "public", "models", "variants.json"), "utf8"),
) as { variants: Record<string, { bytes: number; top1_agreement: number; mean_abs_dv: number; acceptable: boolean }> };

function provider(run: Run): string {
  const environment = run.environment;
  if (!environment) return "?";
  const gpu = environment.webgpu;
  const where =
    environment.ep === "webgpu"
      ? `WebGPU (${[gpu?.vendor, gpu?.architecture].filter(Boolean).join(" ") || "GPU"})`
      : `WASM, ${environment.threads} thread${environment.threads === 1 ? "" : "s"}`;
  return `${run.browser.split(" ")[0]} ${where}`;
}

const lines = [
  "### Variants",
  "",
  "| Variant | Size | Top-1 agreement | Mean \\|Δv\\| | Acceptable |",
  "|---|---:|---:|---:|---|",
];
for (const [name, entry] of Object.entries(accuracy.variants)) {
  lines.push(
    `| ${name} | ${(entry.bytes / 1e6).toFixed(1)} MB | ${(100 * entry.top1_agreement).toFixed(2)}% | ${entry.mean_abs_dv.toFixed(4)} | ${entry.acceptable ? "yes" : "no"} |`,
  );
}
const batches = [1, 16, 32, 64];
lines.push(
  "",
  "### Inference (ms per batch, positions/s at batch 64)",
  "",
  `| Provider | Variant | ${batches.map((b) => `batch ${b}`).join(" | ")} | positions/s (64) |`,
  `|---|---|${batches.map(() => "---:").join("|")}|---:|`,
);
for (const run of runs) {
  if (run.error) {
    lines.push(`| ${run.browser} ${run.environment?.ep ?? ""} | - | ${run.error} |`);
    continue;
  }
  const byVariant = new Map<string, Inference[]>();
  for (const entry of run.inference ?? [])
    byVariant.set(entry.variant, [...(byVariant.get(entry.variant) ?? []), entry]);
  for (const [variant, entries] of byVariant) {
    if (entries[0]?.error) {
      lines.push(`| ${provider(run)} | ${variant} | ${entries[0].error.slice(0, 80)} |`);
      continue;
    }
    const ms = (batch: number) => entries.find((entry) => entry.batch === batch)?.ms;
    const last = ms(64);
    lines.push(
      `| ${provider(run)} | ${variant} | ${batches.map((b) => ms(b)?.toFixed(1) ?? "-").join(" | ")} | ${last ? ((64 / last) * 1000).toFixed(0) : "-"} |`,
    );
  }
}
lines.push(
  "",
  "### Search (800 playouts, mean playouts/s over three positions, min to max)",
  "",
  "| Provider | Variant | Move generation | Leaves per call | Playouts/s | Range | 800 playouts take |",
  "|---|---|---|---:|---:|---|---:|",
);
for (const run of runs) {
  const groups = new Map<string, Search[]>();
  for (const entry of run.mcts ?? []) {
    const key = `${entry.variant}|${entry.rules ?? "public"}|${entry.leaf}`;
    groups.set(key, [...(groups.get(key) ?? []), entry]);
  }
  for (const [key, entries] of groups) {
    const [variant, rules, leaf] = key.split("|");
    const rates = entries.map((entry) => entry.playouts / entry.seconds);
    const mean = entries.reduce((sum, e) => sum + e.playouts, 0) / entries.reduce((sum, e) => sum + e.seconds, 0);
    // Results before c8ba544's follow-up name "public" or "fast"; later ones "core" (internals).
    const generation = rules === "public" ? "chess.js public API" : "chess.js internals";
    lines.push(
      `| ${provider(run)} | ${variant} | ${generation} | ${leaf} | ${mean.toFixed(0)} | ${Math.min(...rates).toFixed(0)} to ${Math.max(...rates).toFixed(0)} | ${(800 / mean).toFixed(1)} s |`,
    );
  }
}
console.log(lines.join("\n"));
