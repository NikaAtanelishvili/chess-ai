/**
 * Runs the speed test page headless in a browser and saves each configuration's results.
 *
 *   node bench/run.ts chrome "ep=wasm&threads=4" "ep=wasm&threads=1"
 *   WEBGPU=1 node bench/run.ts chrome "ep=webgpu"
 *   node bench/run.ts firefox "ep=wasm&threads=4"
 *
 * "chrome" is the installed Google Chrome (Playwright's chrome channel), with a throwaway
 * profile; "firefox" is Playwright's Firefox. The page must be served with the isolation
 * headers (pnpm build:bench && pnpm preview). Results go to bench/results/<browser>-<configuration>.json.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { chromium, firefox } from "@playwright/test";

const base = process.env.BENCH_URL ?? "http://localhost:4173/bench.html";
const [name = "chrome", ...configurations] = process.argv.slice(2);
const webgpuFlags = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan"];
const browser =
  name === "firefox"
    ? await firefox.launch({ headless: true })
    : await chromium.launch({ channel: "chrome", headless: true, args: process.env.WEBGPU ? webgpuFlags : [] });
const folder = resolve(import.meta.dirname, "results");
mkdirSync(folder, { recursive: true });
console.log(`${name} ${browser.version()}`);
for (const configuration of configurations.length ? configurations : ["ep=wasm&threads=4"]) {
  const page = await browser.newPage();
  page.on("pageerror", (error) => console.log(`page error: ${error.message}`));
  await page.goto(`${base}?${configuration}`);
  const started = Date.now();
  const beat = setInterval(async () => {
    const status = await page
      .locator("#status")
      .textContent()
      .catch(() => "?");
    console.log(`[${Math.round((Date.now() - started) / 1000)} s] ${status}`);
  }, 30_000);
  try {
    await page.waitForFunction(() => (window as { __benchDone?: boolean }).__benchDone, null, {
      timeout: 25 * 60_000,
      polling: 1000,
    });
  } finally {
    clearInterval(beat);
  }
  const results = await page.evaluate(() => (window as { __benchResults?: unknown }).__benchResults);
  const file = resolve(folder, `${name}-${configuration.replace(/[&=]/g, "-")}.json`);
  writeFileSync(
    file,
    `${JSON.stringify({ browser: `${name} ${browser.version()}`, configuration, ...(results as object) }, null, 2)}\n`,
  );
  console.log(`saved ${file}`);
  await page.close();
}
await browser.close();
