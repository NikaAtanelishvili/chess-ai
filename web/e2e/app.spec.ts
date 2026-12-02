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
  await page.locator("#why-dialog button").click();
  // The presets show the time a move takes on this device; the strength picker and the game
  // show no Elo (ratings, with their caveat, are on the About page only).
  await expect(page.locator("#presets .time").first()).toHaveText("instant");
  await expect(page.locator("#presets .time").nth(1)).toHaveText(/about .* s|under 0.1 s/);
  await expect(page.locator("body")).not.toContainText(/elo/i);
});

test("the player plays 1.e4 and chessnet replies with a legal move", async ({ page }) => {
  await open(page);
  await choose(page, "custom", 32);
  await move(page, "e2", "e4");
  await expect(moveCells(page).nth(0)).toHaveText("e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#pv")).not.toHaveText("–");
  await expect(page.locator("#speed")).toContainText("playouts/s");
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
  await expect(page.locator("#speed")).toHaveText("policy only, no search");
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
  await expect(page.locator("#status")).toContainText("You win (checkmate)");
});

test("resigning ends the game", async ({ page }) => {
  await open(page);
  await page.locator("#resign").click();
  await expect(page.locator("#status")).toContainText("chessnet wins (resignation)");
  await expect(page.locator("#resign")).toBeDisabled();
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
