/**
 * The app in a real browser: it loads the network (served from the local cache in place of
 * the Hugging Face Hub, with the same checks), the player moves, chessnet answers.
 */
import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";
import { cachedModel } from "../scripts/fetch-models.ts";
import { MODELS, modelUrl } from "../src/models.ts";

const model = readFileSync(cachedModel("fp16"));

test.beforeEach(async ({ context }) => {
  await context.route(modelUrl(MODELS.fp16), (route) =>
    route.fulfill({
      body: model,
      headers: { "content-type": "application/octet-stream", "access-control-allow-origin": "*" },
    }),
  );
});

async function open(page: Page, query = ""): Promise<void> {
  await page.goto(`/${query}`);
  await expect(page.locator("#loading")).toBeHidden({ timeout: 90_000 });
}

async function choose(page: Page, preset: string, custom?: number): Promise<void> {
  await page.locator(`input[name=preset][value=${preset}]`).check();
  if (custom !== undefined) await page.locator("#custom").fill(String(custom));
}

async function move(page: Page, from: string, to: string): Promise<void> {
  await page.locator(`#board rect[data-square="${from}"]`).click();
  await page.locator(`#board rect[data-square="${to}"]`).click();
}

const moveCells = (page: Page) => page.locator("#moves li span:not(.number)");

test("the page loads the engine and shows where it runs", async ({ page }) => {
  await open(page);
  await expect(page).toHaveTitle(/chessnet/);
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#device")).toHaveText(/GPU|CPU/);
  await page.locator("#why").click();
  await expect(page.locator("#why-dialog")).toBeVisible();
  await expect(page.locator("#why-text")).not.toBeEmpty();
  await expect(page.locator("#why-details")).toContainText(/Active now: (WebGPU|WebAssembly)/);
  await page.locator("#why-dialog button").click();
  // The presets show the time a move takes on this device; the strength picker and the game
  // show no Elo (ratings, with their caveat, are on the About page only).
  await expect(page.locator("#presets .time").first()).toHaveText("no search, instant");
  await expect(page.locator("#presets .time").nth(1)).toHaveText(/^[\d,]+ playouts, (about .* s|under 0.1 s)$/);
  await expect(page.locator("body")).not.toContainText(/elo/i);
});

test("the badge names the provider the engine really runs on", async ({ page }) => {
  const logs: string[] = [];
  page.on("console", (message) => logs.push(message.text()));
  await open(page, "?provider=wasm");
  await expect(page.locator("#device")).toHaveText(/^CPU, \d threads?$/);
  await expect(page.locator("#device")).toHaveAttribute("data-provider", "wasm");
  await expect(page.locator("#why-details")).toContainText("Active now: WebAssembly on the processor");
  await expect(page.locator("#why-details")).toContainText("Cross-origin isolated: yes");
  expect(logs.some((line) => line.startsWith("chessnet: Active now: WebAssembly"))).toBe(true);
});

test("the player plays 1.e4 and chessnet replies with a legal move", async ({ page }) => {
  await open(page);
  await choose(page, "custom", 32);
  await move(page, "e2", "e4");
  await expect(moveCells(page).nth(0)).toHaveText("e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#pv")).not.toHaveText("–");
  await expect(page.locator("#speed")).toContainText("positions/s on the network");
  await expect(page.locator("#this-move")).toContainText("32 playouts in");
  // The PGN has both moves.
  await page.locator("#download-pgn").click();
  await expect(page.locator("#pgn")).toBeVisible();
  const reply = await moveCells(page).nth(1).textContent();
  await expect(page.locator("#pgn")).toHaveValue(new RegExp(`1\\. e4 ${reply?.replace(/[+]/g, "\\+")}`));
});

test("Instant answers at once, with the policy", async ({ page }) => {
  await open(page);
  await choose(page, "instant");
  const started = Date.now();
  await move(page, "d2", "d4");
  await expect(moveCells(page).nth(1)).not.toHaveText("", { timeout: 5_000 });
  expect(Date.now() - started).toBeLessThan(5_000);
  await expect(page.locator("#this-move")).toContainText("no search: the network's first choice");
});

test("typed moves, takeback, a new game as Black and a FEN", async ({ page }) => {
  await open(page);
  await choose(page, "instant");
  await page.locator("#move-input").fill("Nf3");
  await page.locator("#move-form button").click();
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await page.locator("#undo").click();
  await expect(moveCells(page)).toHaveCount(0);
  await page.locator("#colour").selectOption("b");
  await page.locator("#new-game").click();
  await expect(moveCells(page).nth(0)).not.toHaveText(""); // chessnet opens as White
  await expect(page.locator("#status")).toHaveText("Your move.");
  await page.locator("#fen").fill("7k/8/8/8/8/8/8/K6R w - - 0 1");
  await page.locator("#fen-form button").click();
  await expect(page.locator("#status")).toContainText("Not a valid position");
  await page.locator("#colour").selectOption("w");
  await page.locator("#new-game").click();
  await page.locator("#fen").fill("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
  await page.locator("#fen-form button").click();
  await move(page, "a1", "a8");
  await expect(page.locator("#status")).toContainText("You win. By checkmate. 1-0");
  // The game-over dialog: the result, and Rematch starts the same position again.
  const over = page.locator("#game-over");
  await expect(over).toBeVisible();
  await expect(page.locator("#game-over-title")).toHaveText("You win");
  await expect(page.locator("#game-over-detail")).toHaveText("By checkmate. 1-0");
  await page.locator("#rematch").click();
  await expect(over).toBeHidden();
  await expect(moveCells(page)).toHaveCount(0);
  await expect(page.locator("#status")).toHaveText("Your move.");
  await move(page, "a1", "a8"); // the same position again: the same mate
  await expect(page.locator("#game-over-title")).toHaveText("You win");
});

test("resigning ends the game", async ({ page }) => {
  await open(page);
  await page.locator("#resign").click();
  await expect(page.locator("#status")).toContainText("chessnet wins. You resigned. 0-1");
  await expect(page.locator("#game-over-title")).toHaveText("chessnet wins");
  await page.getByRole("button", { name: "Close" }).click();
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(page.locator("#resign")).toBeDisabled();
});

test("New game in the game-over dialog starts a game", async ({ page }) => {
  await open(page);
  await choose(page, "instant");
  await move(page, "e2", "e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await page.locator("#resign").click();
  await page.locator("#game-over-new").click();
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(moveCells(page)).toHaveCount(0);
  await expect(page.locator("#status")).toHaveText("Your move.");
});

// One test per preset: the label shows its playouts, the confirmation line repeats them,
// and chessnet's next move searches exactly that many.
for (const preset of ["normal", "strong", "max", "custom"] as const) {
  test(`the ${preset} preset sets the playouts of chessnet's next move`, async ({ page }) => {
    test.setTimeout(120_000);
    await open(page);
    await choose(page, preset, preset === "custom" ? 48 : undefined);
    const label = page.locator(`#presets label:has(input[value=${preset}]) .time`);
    const playouts = Number((await label.textContent())?.match(/([\d,]+) playouts/)?.[1]?.replace(",", ""));
    expect(playouts).toBeGreaterThanOrEqual(32);
    if (preset === "custom") expect(playouts).toBe(48);
    await expect(page.locator("#custom-row")).toBeVisible({ visible: preset === "custom" });
    const shown = playouts.toLocaleString("en");
    await expect(page.locator("#next-move")).toContainText(`chessnet's next move: ${shown} playouts`);
    await move(page, "e2", "e4");
    await expect(page.locator("#status")).toHaveText("Your move.", { timeout: 60_000 });
    await expect(page.locator("#this-move")).toContainText(`${shown} playouts in`);
  });
}

test("the presets differ, and a change during a search applies to the next move", async ({ page }) => {
  test.setTimeout(120_000);
  await open(page);
  const values = [];
  for (const preset of ["normal", "strong", "max"]) {
    const text = await page.locator(`#presets label:has(input[value=${preset}]) .time`).textContent();
    values.push(Number(text?.match(/([\d,]+) playouts/)?.[1]?.replace(",", "")));
  }
  expect(values[0]).toBeLessThan(values[2] as number);
  await choose(page, "max");
  await move(page, "e2", "e4");
  await expect(page.locator("#next-move")).toContainText("chessnet is searching");
  await choose(page, "custom", 32);
  await expect(page.locator("#next-move")).toContainText("Changed: from chessnet's next move, 32 playouts");
  await expect(page.locator("#status")).toHaveText("Your move.", { timeout: 60_000 });
  await expect(page.locator("#this-move")).toContainText(`${(values[2] as number).toLocaleString("en")} playouts`);
  await move(page, "d2", "d4");
  await expect(page.locator("#status")).toHaveText("Your move.", { timeout: 60_000 });
  await expect(page.locator("#this-move")).toContainText("32 playouts in");
});

test("the About page gives the ratings with their caveat", async ({ page }) => {
  await page.goto("/about.html");
  await expect(page.locator(".ratings")).toContainText("2585");
  await expect(page.locator("main")).toContainText("Stockfish's UCI_Elo scale");
  await expect(page.locator("main")).toContainText("not a human rating");
  await expect(page.locator("main")).toContainText("Lichess");
  await expect(page.getByRole("link", { name: "model card" })).toHaveAttribute(
    "href",
    "https://huggingface.co/nikaata007/chessnet-base",
  );
});
