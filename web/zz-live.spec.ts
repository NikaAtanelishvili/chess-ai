import { expect, test } from "@playwright/test";

const NAME = process.env.TARGET === "production" ? "chessnet" : "chessnet-staging";
const APP = `https://nikaata007-${NAME}.static.hf.space/`;
const SPACE = `https://huggingface.co/spaces/nikaata007/${NAME}`;
const OUT = "/tmp/claude-1000/s/273460191386/scratchpad";

for (const [name, viewport] of [
  ["desktop", { width: 1440, height: 940 }],
  ["phone", { width: 390, height: 844 }],
] as const) {
  test(`${NAME} app on ${name}`, async ({ browser }) => {
    const c = await browser.newContext({ viewport, ...(name === "phone" && { isMobile: true, hasTouch: true }) });
    const p = await c.newPage();
    const fromNetwork: string[] = [];
    p.on("response", (r) => {
      if (/\.onnx|\.wasm/.test(r.url())) fromNetwork.push(`${r.status()} ${r.url().split("/").pop()}`);
    });
    const t0 = Date.now();
    await p.goto(APP);
    await expect(p.locator("#start")).toHaveText("Start game", { timeout: 300_000 });
    const first = (Date.now() - t0) / 1000;
    const isolated = await p.evaluate(() => crossOriginIsolated);
    const headers = (await p.request.get(APP)).headers();
    const device = await p.locator("#device-text").textContent();
    const threads = await p.locator("#threads").textContent();
    await expect(p.locator("#presets")).not.toContainText("best");
    await p.locator(".opt:has(input[value=custom])").click();
    const most = await p.locator("#custom").getAttribute("max");
    const customTime = await p.locator("#custom-time").textContent();
    await p.locator(".opt:has(input[value=instant])").click();
    await p.locator("#start").click();
    await p.locator('#board rect[data-square="e2"]').click();
    await p.locator('#board rect[data-square="e4"]').click();
    await expect(p.locator("#moves li .mv").nth(1)).not.toHaveText("", { timeout: 120_000 });
    await p.screenshot({ path: `${OUT}/${NAME}-${name}.png` });
    // A second visit: from the browser's cache, no network download.
    const networkBefore = fromNetwork.length;
    const t1 = Date.now();
    await p.reload();
    await expect(p.locator("#start")).toHaveText("Start game", { timeout: 120_000 });
    const second = (Date.now() - t1) / 1000;
    const cached = await p.evaluate(async () => (await (await caches.open((await caches.keys())[0] ?? "")).keys()).map((r) => r.url.split("/").pop()));
    console.log(
      JSON.stringify({ name, isolated, coop: headers["cross-origin-opener-policy"], coep: headers["cross-origin-embedder-policy"],
        device, threads, most, customTime, first: first.toFixed(1), second: second.toFixed(1),
        downloadsFirstVisit: fromNetwork.slice(0, networkBefore), downloadsSecondVisit: fromNetwork.slice(networkBefore), cached }),
    );
    expect(isolated).toBe(true);
    await c.close();
  });
}

test(`${NAME} framed Space page`, async ({ browser }) => {
  const c = await browser.newContext({ viewport: { width: 1440, height: 940 } });
  const p = await c.newPage();
  await p.goto(SPACE);
  const frame = p.frameLocator("iframe").first();
  await expect(frame.locator("#start")).toHaveText("Start game", { timeout: 300_000 });
  const menuTop = await frame.locator("#menu").evaluate((m) => m.getBoundingClientRect().top);
  console.log(JSON.stringify({ framed: true, menuTop, device: await frame.locator("#device-text").textContent() }));
  expect(menuTop).toBeGreaterThanOrEqual(64);
  await p.screenshot({ path: `${OUT}/${NAME}-space.png` });
});
