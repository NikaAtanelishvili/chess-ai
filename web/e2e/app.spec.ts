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
  if (custom !== undefined) {
    await page.locator("#custom").evaluate((input, value) => {
      (input as HTMLInputElement).value = String(value);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }, custom);
  }
}

/** Choose a colour and a strength on the PLAY tab and press Start. */
async function start(page: Page, preset?: string, colour: "w" | "b" = "w", custom?: number): Promise<void> {
  if (preset) await choose(page, preset, custom);
  await page.locator(`input[name=colour][value=${colour}]`).check();
  await page.locator("#start").click();
  await expect(page.locator("#tab-game")).toHaveAttribute("aria-selected", "true");
}

async function move(page: Page, from: string, to: string): Promise<void> {
  await page.locator(`#board rect[data-square="${from}"]`).click();
  await page.locator(`#board rect[data-square="${to}"]`).click();
}

async function loadFen(page: Page, fen: string): Promise<void> {
  // The FEN form is in the GAME tab (after New game, the PLAY tab is open).
  await page.locator("#tab-game").click();
  const advanced = page.locator(".advanced");
  if (!(await advanced.evaluate((details) => (details as HTMLDetailsElement).open))) {
    await advanced.locator("summary").click();
  }
  await page.locator("#fen").fill(fen);
  await page.locator("#fen-form button").click();
}

const moveCells = (page: Page) => page.locator("#moves li .mv");
const playouts = (text: string | null) => Number(text?.match(/([\d,]+) playouts/)?.[1]?.replace(",", ""));

test("the page loads the engine, shows where it runs, and waits for Start", async ({ page }) => {
  await open(page);
  await expect(page).toHaveTitle(/chessnet/);
  await expect(page.locator("#status")).toContainText("press Start");
  await expect(page.locator("#start")).toBeEnabled();
  await expect(page.locator("#device-text")).toHaveText(/GPU|CPU/);
  await page.locator("#device").click();
  await expect(page.locator("#why-dialog")).toBeVisible();
  await expect(page.locator("#why-text")).not.toBeEmpty();
  await expect(page.locator("#why-details")).toContainText(/Active now: (WebGPU|WebAssembly)/);
  await page.locator("#why-close").click();
  await expect(page.locator("#why-dialog")).toBeHidden();
  // The presets show the playouts and the time a move takes on this device; the strength
  // picker and the game show no Elo (ratings, with their caveat, are in About only).
  const instant = page.locator(".preset:has(input[value=instant])");
  await expect(instant.locator(".preset-desc")).toHaveText("Intuition only, no search");
  const normal = page.locator(".preset:has(input[value=normal])");
  await expect(normal.locator(".preset-desc")).toHaveText(/^[\d,]+ playouts$/);
  await expect(normal.locator(".time")).toHaveText(/^(~[\d.]+ s|<0\.1 s)$/);
  await expect(page.locator(".preset:has(input[value=adaptive]) input")).toBeDisabled();
  await expect(page.locator("#controls")).not.toContainText(/elo/i);
  await expect(page.locator(".console")).not.toContainText(/elo/i);
});

test("the badge names the provider the engine really runs on", async ({ page }) => {
  const logs: string[] = [];
  page.on("console", (message) => logs.push(message.text()));
  await open(page, "?provider=wasm");
  await expect(page.locator("#device-text")).toHaveText(/^CPU, \d threads?$/);
  await expect(page.locator("#device")).toHaveAttribute("data-provider", "wasm");
  await expect(page.locator("#why-details")).toContainText("Active now: WebAssembly on the processor");
  await expect(page.locator("#why-details")).toContainText("Cross-origin isolated: yes");
  expect(logs.some((line) => line.startsWith("chessnet: Active now: WebAssembly"))).toBe(true);
});

test("the player plays 1.e4 and chessnet replies with a legal move", async ({ page }) => {
  await open(page);
  await start(page, "custom", "w", 32);
  await move(page, "e2", "e4");
  await expect(moveCells(page).nth(0)).toHaveText("e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#pv")).not.toHaveText("–");
  await expect(page.locator("#pv .first")).toHaveText(/\S/);
  await expect(page.locator("#speed-unit")).toHaveText(/positions\/s \(network\)|too few new positions/);
  await expect(page.locator("#move-detail")).toContainText(/^32 playouts · \d+ from memory$/);
  await expect(page.locator("#engine-status")).toHaveText("Waiting");
  // The PGN has both moves.
  await page.locator("#download-pgn").click();
  await expect(page.locator("#pgn")).toBeVisible();
  const reply = await moveCells(page).nth(1).textContent();
  await expect(page.locator("#pgn")).toHaveValue(new RegExp(`1\\. e4 ${reply?.replace(/[+]/g, "\\+")}`));
});

test("Instant answers at once, with the policy", async ({ page }) => {
  await open(page);
  await start(page, "instant");
  const started = Date.now();
  await move(page, "d2", "d4");
  await expect(moveCells(page).nth(1)).not.toHaveText("", { timeout: 5_000 });
  expect(Date.now() - started).toBeLessThan(5_000);
  await expect(page.locator("#move-detail")).toHaveText("no search: the network's first choice");
});

test("typed moves, takeback, a game as Black and a FEN", async ({ page }) => {
  await open(page);
  await start(page, "instant");
  await page.locator("#move-input").fill("Nf5");
  await page.locator("#move-input").press("Enter");
  await expect(page.locator("#move-error")).toContainText("Illegal move: Nf5");
  await expect(page.locator("#move-input")).toHaveAttribute("aria-invalid", "true");
  await page.locator("#move-input").fill("Nf3");
  await expect(page.locator("#move-error")).toBeHidden();
  await page.locator("#move-input").press("Enter");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await page.locator("#undo").click();
  await expect(moveCells(page)).toHaveCount(0);
  // New game: back to the PLAY tab; a game as Black, chessnet opens.
  await page.locator("#new-game").click();
  await expect(page.locator("#tab-play")).toHaveAttribute("aria-selected", "true");
  await start(page, undefined, "b");
  await expect(moveCells(page).nth(0)).not.toHaveText("");
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#player-sub")).toHaveText("Black");
  await loadFen(page, "7k/8/8/8/8/8/8/K6R w - - 0 1");
  await expect(page.locator("#fen-error")).toContainText("Not a valid position");
  await expect(page.locator("#status")).toContainText("Not a valid position");
  await page.locator("#new-game").click();
  await page.locator("input[name=colour][value=w]").check();
  await loadFen(page, "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
  await move(page, "a1", "a8");
  await expect(page.locator("#status")).toContainText("You win. By checkmate. 1-0");
  // The game-over dialog: the result; Rematch swaps colours in the same position.
  const over = page.locator("#game-over");
  await expect(over).toBeVisible();
  await expect(over).toHaveAttribute("data-result", "win");
  await expect(page.locator("#game-over-title")).toHaveText("You win");
  await expect(page.locator("#game-over-detail")).toHaveText("By checkmate. 1-0");
  await expect(page.locator("#rematch-note")).toHaveText("Rematch swaps colours: you play Black.");
  await page.locator("#rematch").click();
  // chessnet, now White in the same position, moves first (here it has the same mate in
  // one, so the dialog may come straight back: the closing is checked after a resignation).
  await expect(page.locator("#player-sub")).toHaveText("Black");
  await expect(moveCells(page).nth(0)).not.toHaveText("");
});

test("resigning ends the game; Rematch replaces Resign", async ({ page }) => {
  await open(page);
  await start(page, "instant");
  await page.locator("#resign").click();
  await expect(page.locator("#status")).toContainText("chessnet wins. You resigned. 0-1");
  await expect(page.locator("#game-over-title")).toHaveText("chessnet wins");
  await expect(page.locator("#game-over")).toHaveAttribute("data-result", "loss");
  await page.locator("#game-over").getByRole("button", { name: "Close" }).first().click();
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(page.locator("#resign")).toBeHidden();
  await expect(page.locator("#rematch-panel")).toBeVisible();
  await expect(page.locator("#engine-status")).toHaveText("Game over");
  // Rematch closes the result and starts again from the start, colours swapped.
  await page.locator("#rematch-panel").click();
  await expect(page.locator("#player-sub")).toHaveText("Black");
  await expect(moveCells(page).nth(0)).not.toHaveText("");
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(page.locator("#resign")).toBeVisible();
});

test("New game in the game-over dialog goes back to the PLAY tab", async ({ page }) => {
  await open(page);
  await start(page, "instant");
  await move(page, "e2", "e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await page.locator("#resign").click();
  await page.locator("#game-over-new").click();
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(page.locator("#tab-play")).toHaveAttribute("aria-selected", "true");
  await start(page, "instant");
  await expect(moveCells(page)).toHaveCount(0);
  await expect(page.locator("#status")).toHaveText("Your move.");
});

test("the outcome card shows win, draw and loss from White's view; a finished game its result", async ({ page }) => {
  await open(page);
  const chances = async () =>
    Promise.all(["#chance-white", "#chance-draw", "#chance-black"].map((id) => page.locator(id).textContent()));
  expect(await chances()).toEqual(["–", "–", "–"]);
  await expect(page.locator(".eval")).toHaveAttribute("data-empty", "true");
  await start(page, "custom", "w", 32);
  await move(page, "e2", "e4");
  await expect(page.locator("#status")).toHaveText("Your move.");
  const shown = (await chances()).map((text) => Number(text?.replace("%", "")));
  expect(shown.every((n) => Number.isInteger(n) && n >= 0)).toBe(true);
  expect(shown.reduce((sum, n) => sum + n, 0)).toBe(100);
  await expect(page.locator(".eval")).toHaveAttribute("data-empty", "false");
  await expect(page.locator(".eval")).toHaveAttribute(
    "aria-valuetext",
    /^White wins \d+%, draw \d+%, Black wins \d+%$/,
  );
  // Stalemate: a certain draw.
  await loadFen(page, "k7/8/1Q6/8/8/8/8/7K w - - 0 1");
  await move(page, "b6", "c7");
  await expect(page.locator("#game-over")).toBeVisible();
  expect(await chances()).toEqual(["0%", "100%", "0%"]);
  await page.locator("#game-over").getByRole("button", { name: "Close" }).first().click();
  // Checkmate: a certain win for White.
  await loadFen(page, "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
  await move(page, "a1", "a8");
  await expect(page.locator("#game-over")).toBeVisible();
  expect(await chances()).toEqual(["100%", "0%", "0%"]);
});

test("keyboard play: a move on the board with the arrow keys and Enter, and one typed", async ({ page }) => {
  await open(page);
  await start(page, "instant");
  const board = page.locator("#board svg.cm-chessboard");
  await board.focus(); // the focus starts on a1
  for (const key of ["ArrowRight", "ArrowRight", "ArrowRight", "ArrowRight", "ArrowUp", "Enter"]) {
    await page.keyboard.press(key);
  }
  for (const key of ["ArrowUp", "ArrowUp", "Enter"]) await page.keyboard.press(key);
  await expect(moveCells(page).nth(0)).toHaveText("e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await page.locator("#move-input").focus();
  await page.keyboard.type("d4");
  await page.keyboard.press("Enter");
  await expect(moveCells(page).nth(2)).toHaveText("d4");
});

test("reviewing the moves: earlier positions, then back to the game", async ({ page }) => {
  await open(page);
  await start(page, "instant");
  await move(page, "e2", "e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await expect(page.locator("#review-note")).toHaveText("Live");
  await moveCells(page).nth(0).click();
  await expect(page.locator("#review-note")).toHaveText("Reviewing 1 of 2");
  await expect(moveCells(page).nth(0)).toHaveAttribute("aria-current", "step");
  await expect(page.locator("#move-input")).toBeDisabled();
  await page.locator("#prev").click();
  await expect(page.locator("#review-note")).toHaveText("Reviewing 0 of 2");
  await expect(page.locator('#board [data-piece="wp"][data-square="e4"], #board .piece[data-square="e4"]')).toHaveCount(
    0,
  );
  await page.locator("#next").click();
  await page.locator("#next").click();
  await expect(page.locator("#review-note")).toHaveText("Live");
  await expect(page.locator("#move-input")).toBeEnabled();
});

test("settings: theme, coordinates, the expected line and reduced effects are kept", async ({ page }) => {
  await open(page);
  await page.locator("#open-settings").click();
  const dialog = page.locator("#settings-dialog");
  await expect(dialog).toBeVisible();
  await dialog.locator("label:has(input[value=dark])").click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await dialog.locator('[data-setting="coords"]').click();
  await expect(page.locator("html")).toHaveAttribute("data-coords", "off");
  await dialog.locator('[data-setting="line"]').click();
  await dialog.locator('[data-setting="reduce"]').click();
  await expect(page.locator(".scan")).toBeHidden();
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(page.locator("#open-settings")).toBeFocused();
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.locator("html")).toHaveAttribute("data-coords", "off");
  await expect(page.locator("html")).toHaveAttribute("data-line", "off");
  await expect(page.locator("html")).toHaveAttribute("data-reduce", "true");
  await expect(page.locator("input[name=theme][value=dark]")).toBeChecked();
});

test("About opens as a dialog with the caveated ratings and the credits", async ({ page }) => {
  await open(page);
  await page.locator("#open-about").click();
  const about = page.locator("#about-dialog");
  await expect(about).toBeVisible();
  await expect(about.locator(".ratings-grid")).toContainText("2585");
  await expect(about).toContainText("not comparable to human ratings");
  await expect(about.locator(".credits")).toContainText("CC BY-SA 3.0");
  await expect(about.locator(".credits")).toContainText("OFL 1.1");
});

test("phones: the drawer opens from the menu and closes again", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page);
  await expect(page.locator("#sidebar")).not.toBeInViewport();
  await page.locator("#menu").click();
  await expect(page.locator("#sidebar")).toBeInViewport();
  await expect(page.locator("#new-game")).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.locator("#sidebar")).not.toBeInViewport();
  await expect(page.locator("#start")).toBeInViewport(); // the Start bar stays in reach
});

// One test per preset: the label shows its playouts, the confirmation line repeats them,
// and chessnet's next move searches exactly that many.
for (const preset of ["normal", "strong", "max", "custom"] as const) {
  test(`the ${preset} preset sets the playouts of chessnet's next move`, async ({ page }) => {
    test.setTimeout(120_000);
    await open(page);
    await choose(page, preset, preset === "custom" ? 48 : undefined);
    const desc = page.locator(`.preset:has(input[value=${preset}]) .preset-desc`);
    const count = playouts(await desc.textContent());
    expect(count).toBeGreaterThanOrEqual(32);
    if (preset === "custom") expect(count).toBe(48);
    await expect(page.locator("#custom-row")).toBeVisible({ visible: preset === "custom" });
    const shown = count.toLocaleString("en");
    await expect(page.locator("#next-move")).toContainText(`chessnet's next move: ${shown} playouts`);
    await start(page);
    await move(page, "e2", "e4");
    await expect(page.locator("#status")).toHaveText("Your move.", { timeout: 60_000 });
    await expect(page.locator("#move-detail")).toContainText(`${shown} playouts ·`);
  });
}

test("the presets differ, and a change during a search applies to the next move", async ({ page }) => {
  test.setTimeout(120_000);
  await open(page);
  const values = [];
  for (const preset of ["normal", "strong", "max"]) {
    values.push(playouts(await page.locator(`.preset:has(input[value=${preset}]) .preset-desc`).textContent()));
  }
  expect(values[0]).toBeLessThan(values[2] as number);
  await start(page, "max");
  await move(page, "e2", "e4");
  await expect(page.locator("#next-move")).toContainText("chessnet is searching");
  await expect(page.locator("#counter")).toBeVisible();
  await page.locator("#strength").selectOption("instant");
  await expect(page.locator("#next-move")).toContainText("Changed: from chessnet's next move, no search");
  await expect(page.locator("#status")).toHaveText("Your move.", { timeout: 60_000 });
  await expect(page.locator("#move-detail")).toContainText(`${(values[2] as number).toLocaleString("en")} playouts`);
  await move(page, "d2", "d4");
  await expect(page.locator("#status")).toHaveText("Your move.", { timeout: 60_000 });
  await expect(page.locator("#move-detail")).toHaveText("no search: the network's first choice");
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
