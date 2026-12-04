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
  await page.locator(`.opt:has(input[value=${preset}])`).click();
  if (custom !== undefined) {
    await page.locator("#custom").evaluate((input, value) => {
      (input as HTMLInputElement).value = String(value);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }, custom);
  }
}

/** Choose a colour and a strength in the panel and press Start. */
async function start(page: Page, preset?: string, colour: "w" | "b" = "w", custom?: number): Promise<void> {
  if (preset) await choose(page, preset, custom);
  await page.locator(`.seg label:has(input[name=colour][value=${colour}])`).click();
  await page.locator("#start").click();
  await expect(page.locator("#panel-game")).toBeVisible();
}

async function move(page: Page, from: string, to: string): Promise<void> {
  await page.locator(`#board rect[data-square="${from}"]`).click();
  await page.locator(`#board rect[data-square="${to}"]`).click();
}

/** A menu item, from the header menu. */
async function menu(page: Page, id: string): Promise<void> {
  await page.locator("#menu").click();
  await page.locator(`#${id}`).click();
}

async function loadFen(page: Page, fen: string): Promise<void> {
  await menu(page, "open-fen");
  await page.locator("#fen").fill(fen);
  await page.locator("#fen-form button[type=submit]").click();
}

const closeGameOver = (page: Page) => page.locator("#game-over .over-close").click();
const moveCells = (page: Page) => page.locator("#moves li .mv");
const presetPlayouts = async (page: Page, preset: string) =>
  Number(await page.locator(`.opt:has(input[value=${preset}])`).getAttribute("data-playouts"));

test("the page loads the engine, shows where it runs, and waits for Start", async ({ page }) => {
  await open(page);
  await expect(page).toHaveTitle(/chessnet/);
  await expect(page.locator("#status")).toContainText("press Start");
  await expect(page.locator("#start")).toBeEnabled();
  await expect(page.locator("#start")).toHaveText("Start game");
  await expect(page.locator(".eval")).toHaveAttribute("data-empty", "true");
  await menu(page, "open-engine");
  const dialog = page.locator("#engine-dialog");
  await expect(dialog).toBeVisible();
  await expect(page.locator("#device-text")).toHaveText(/Graphics card|Processor/);
  await expect(page.locator("#why-text")).not.toBeEmpty();
  await expect(page.locator("#why-details")).toContainText(/Active now: (WebGPU|WebAssembly)/);
  await expect(page.locator("#search-speed")).toHaveText(/playouts\/s \(measured\)/);
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(page.locator("#menu")).toBeFocused();
  // The presets show the time a move takes on this device (the playouts in a tooltip); no
  // Elo anywhere in the game (the ratings, with their caveat, are in About only).
  await expect(page.locator(".opt:has(input[value=instant]) .time")).toHaveText("instant");
  await expect(page.locator(".opt:has(input[value=normal]) .time")).toHaveText(/^(~[\d.]+ s|<0\.1 s)$/);
  await expect(page.locator(".opt:has(input[value=normal])")).toHaveAttribute("title", /^[\d,]+ playouts per move/);
  await expect(page.locator("#controls")).not.toContainText(/elo/i);
  await expect(page.locator(".board-col")).not.toContainText(/elo/i);
});

test("the engine info names the provider the engine really runs on", async ({ page }) => {
  const logs: string[] = [];
  page.on("console", (message) => logs.push(message.text()));
  await open(page, "?provider=wasm");
  await expect(page.locator("#device-text")).toHaveText("Processor (WebAssembly)");
  await expect(page.locator("#device-text")).toHaveAttribute("data-provider", "wasm");
  await expect(page.locator("#threads")).toHaveText(/^\d+$/);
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
  await expect(page.locator("#speed-num")).toHaveText(/positions\/s|too few new positions/);
  await expect(page.locator("#move-detail")).toContainText(/^32 playouts · \d+ from memory$/);
  await expect(page.locator("#engine-status")).toHaveText("Waiting");
  await expect(page.locator("#engine-status")).toHaveAttribute("data-quiet", "true");
  // The PGN, downloaded, has both moves.
  const download = page.waitForEvent("download");
  await menu(page, "download-pgn");
  const file = await (await download).path();
  const reply = await moveCells(page).nth(1).textContent();
  expect(readFileSync(file, "utf8")).toContain(`1. e4 ${reply}`);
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
  // New game: back to the panel before a game; a game as Black, chessnet opens.
  await page.locator("#new-game").click();
  await expect(page.locator("#panel-play")).toBeVisible();
  await start(page, undefined, "b");
  await expect(moveCells(page).nth(0)).not.toHaveText("");
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#player-sub")).toHaveText("Black");
  await expect(page.locator("#ranks span").first()).toHaveText("1");
  await loadFen(page, "7k/8/8/8/8/8/8/K6R w - - 0 1");
  await expect(page.locator("#fen-error")).toContainText("Not a valid position");
  await expect(page.locator("#status")).toContainText("Not a valid position");
  await page.locator("#fen-dialog [data-close]").first().click();
  await page.locator("#new-game").click();
  await page.locator(".seg label:has(input[name=colour][value=w])").click();
  await loadFen(page, "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1");
  await move(page, "a1", "a8");
  await expect(page.locator("#status")).toContainText("You win. By checkmate. 1-0");
  // The game-over dialog: the result; Rematch swaps colours in the same position.
  const over = page.locator("#game-over");
  await expect(over).toBeVisible();
  await expect(over).toHaveAttribute("data-result", "win");
  await expect(page.locator("#game-over-title")).toHaveText("You win");
  await expect(page.locator("#game-over-detail")).toHaveText("Checkmate in 1 move.");
  await expect(page.locator("#result")).toContainText("1–0");
  await expect(page.locator("#rematch")).toHaveText("Rematch as Black");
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
  await closeGameOver(page);
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(page.locator("#resign")).toBeHidden();
  await expect(page.locator("#rematch-panel")).toBeVisible();
  await expect(page.locator("#undo")).toBeDisabled();
  await expect(page.locator("#result")).toContainText("You resigned");
  await expect(page.locator("#engine-status")).toHaveText("Game over");
  // Rematch closes the result and starts again from the start, colours swapped.
  await page.locator("#rematch-panel").click();
  await expect(page.locator("#player-sub")).toHaveText("Black");
  await expect(moveCells(page).nth(0)).not.toHaveText("");
  await expect(page.locator("#status")).toHaveText("Your move.");
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(page.locator("#resign")).toBeVisible();
});

test("New game in the game-over dialog goes back to the panel before a game", async ({ page }) => {
  await open(page);
  await start(page, "instant");
  await move(page, "e2", "e4");
  await expect(moveCells(page).nth(1)).not.toHaveText("");
  await page.locator("#resign").click();
  await page.locator("#game-over-new").click();
  await expect(page.locator("#game-over")).toBeHidden();
  await expect(page.locator("#panel-play")).toBeVisible();
  await start(page, "instant");
  await expect(moveCells(page)).toHaveCount(0);
  await expect(page.locator("#status")).toHaveText("Your move.");
});

test("the chances show win, draw and loss from White's view; a finished game its result", async ({ page }) => {
  await open(page);
  const chances = async () =>
    Promise.all(["#chance-white", "#chance-draw", "#chance-black"].map((id) => page.locator(id).textContent()));
  await start(page, "custom", "w", 32);
  expect(await chances()).toEqual(["–", "–", "–"]);
  await expect(page.locator(".eval")).toHaveAttribute("data-empty", "true");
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
  await expect(page.locator("#game-over-detail")).toHaveText("Stalemate after 1 move.");
  expect(await chances()).toEqual(["0%", "100%", "0%"]);
  await closeGameOver(page);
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
  await expect(page.locator("#review-note")).toHaveText("");
  await expect(page.locator("#last")).toBeDisabled();
  await moveCells(page).nth(0).click();
  await expect(page.locator("#review-note")).toHaveText("Reviewing 1 of 2");
  await expect(moveCells(page).nth(0)).toHaveAttribute("aria-current", "step");
  await expect(page.locator("#move-input")).toBeDisabled();
  await page.locator("#prev").click();
  await expect(page.locator("#review-note")).toHaveText("Reviewing 0 of 2");
  await expect(page.locator("#first")).toBeDisabled();
  await expect(page.locator('#board [data-piece="wp"][data-square="e4"], #board .piece[data-square="e4"]')).toHaveCount(
    0,
  );
  await page.locator("#next").click();
  await expect(page.locator("#review-note")).toHaveText("Reviewing 1 of 2");
  await page.locator("#last").click();
  await expect(page.locator("#review-note")).toHaveText("");
  await expect(page.locator("#move-input")).toBeEnabled();
  // The arrow keys review from the focused move list.
  await page.locator("#move-list").focus();
  await page.keyboard.press("Home");
  await expect(page.locator("#review-note")).toHaveText("Reviewing 0 of 2");
  await page.keyboard.press("End");
  await expect(page.locator("#review-note")).toHaveText("");
});

test("settings: theme, the evaluation bar, coordinates and the expected line are kept", async ({ page }) => {
  await open(page);
  await menu(page, "open-settings");
  const dialog = page.locator("#settings-dialog");
  await expect(dialog).toBeVisible();
  await dialog.locator("label:has(input[value=dark])").click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await dialog.locator('[data-setting="eval"]').click();
  await expect(page.locator(".eval")).toBeHidden();
  await dialog.locator('[data-setting="coords"]').click();
  await expect(page.locator("#files")).toBeHidden();
  await dialog.locator('[data-setting="line"]').click();
  await expect(dialog.locator('[data-setting="line"]')).toHaveAttribute("aria-checked", "false");
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await expect(page.locator("#menu")).toBeFocused();
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.locator("html")).toHaveAttribute("data-eval", "off");
  await expect(page.locator("html")).toHaveAttribute("data-coords", "off");
  await expect(page.locator("html")).toHaveAttribute("data-line", "off");
  await expect(page.locator("input[name=theme-settings][value=dark]")).toBeChecked();
  // The menu's theme choice is the same setting.
  await page.locator("#menu").click();
  await page.locator('#menu-panel [data-theme-choice="light"]').click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await expect(page.locator('#menu-panel [data-theme-choice="light"]')).toHaveAttribute("aria-checked", "true");
});

test("the menu opens with the keyboard and closes with Escape", async ({ page }) => {
  await open(page);
  await page.locator("#menu").focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#menu-panel")).toBeVisible();
  await expect(page.locator("#menu")).toHaveAttribute("aria-expanded", "true");
  await page.keyboard.press("End");
  await expect(page.locator("#menu-panel a").last()).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.locator("#menu-panel")).toBeHidden();
  await expect(page.locator("#menu")).toBeFocused();
});

test("About opens as a dialog with the caveated ratings and the credits", async ({ page }) => {
  await open(page);
  await menu(page, "open-about");
  const about = page.locator("#about-dialog");
  await expect(about).toBeVisible();
  await expect(about.locator(".ratings-table")).toContainText("2585");
  await expect(about).toContainText("not comparable to human ratings");
  await expect(about.locator(".credits")).toContainText("CC BY-SA 3.0");
  await expect(about.locator(".credits")).toContainText("OFL 1.1");
  await expect(about.locator(".credits")).toContainText("Lucide");
});

test("phones: a full-width board, and the menu as a sheet with New game", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page);
  const width = await page.locator("#board").evaluate((board) => board.getBoundingClientRect().width);
  expect(width).toBeGreaterThan(360);
  await expect(page.locator("#new-game")).toBeHidden();
  await page.locator("#menu").click();
  await expect(page.locator("#menu-panel")).toBeInViewport();
  await expect(page.locator("#menu-scrim")).toBeVisible();
  await expect(page.locator("#menu-new-game")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.locator("#menu-panel")).toBeHidden();
  await expect(page.locator("#menu")).toBeFocused();
  await page.locator("#start").scrollIntoViewIfNeeded();
  await expect(page.locator("#start")).toBeInViewport();
});

// One test per preset: the option carries its playouts, the confirmation line repeats them,
// and chessnet's next move searches exactly that many.
for (const preset of ["normal", "strong", "max", "custom"] as const) {
  test(`the ${preset} preset sets the playouts of chessnet's next move`, async ({ page }) => {
    test.setTimeout(120_000);
    await open(page);
    await choose(page, preset, preset === "custom" ? 48 : undefined);
    const count = await presetPlayouts(page, preset);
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

test("Custom: this device's most, with the time a move beside the value", async ({ page }) => {
  await open(page);
  await choose(page, "custom", 100);
  const most = Number(await page.locator("#custom").getAttribute("max"));
  expect(most).toBeGreaterThanOrEqual(32);
  expect(most).toBeLessThanOrEqual(6144); // the search tree's memory budget
  await expect(page.locator("#custom-time")).toHaveText(
    new RegExp(`^(~[\\d.]+ s|<0\\.1 s) a move · up to ${most.toLocaleString("en")} here$`),
  );
  // More than the most: it shows as the most, and that is what the next move searches.
  await page.locator("#custom").fill("1000000");
  await expect(page.locator("#custom-time")).toHaveText(new RegExp(`^${most.toLocaleString("en")}, the most here · `));
  await page.locator("#custom").press("Tab");
  await expect(page.locator("#custom")).toHaveValue(String(most));
  await expect(page.locator(".opt:has(input[value=custom])")).toHaveAttribute("data-playouts", String(most));
  await expect(page.locator("#presets")).not.toContainText("best");
});

test("the presets differ, and a change during a search applies to the next move", async ({ page }) => {
  test.setTimeout(120_000);
  await open(page);
  const values = [];
  for (const preset of ["normal", "strong", "max"]) values.push(await presetPlayouts(page, preset));
  expect(values[0]).toBeLessThan(values[2] as number);
  await start(page, "max");
  await move(page, "e2", "e4");
  await expect(page.locator("#next-move")).toContainText("chessnet is searching");
  await expect(page.locator("#counter")).toBeVisible();
  await expect(page.locator("#counter")).toHaveText(new RegExp(` / ${(values[2] as number).toLocaleString("en")}$`));
  await page.locator("#strength-button").click();
  await expect(page.locator("#strength-list")).toBeFocused();
  await page.locator("#strength-instant").click();
  await expect(page.locator("#strength-pop")).toBeHidden();
  await expect(page.locator("#strength-name")).toHaveText("Instant");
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
  await expect(page.locator("main")).toContainText("Lucide");
  await expect(page.getByRole("link", { name: "model card" })).toHaveAttribute(
    "href",
    "https://huggingface.co/nikaata007/chessnet-base",
  );
});

test("in a frame (the Space page), the header starts below the host's floating header", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 940 });
  await page.route("http://localhost:4173/framed-host.html", (route) =>
    route.fulfill({
      contentType: "text/html",
      body: '<body style="margin:0"><iframe src="/" style="border:0;width:100vw;height:100vh"></iframe></body>',
    }),
  );
  await page.goto("/framed-host.html");
  const app = page.frameLocator("iframe");
  await expect(app.locator("html")).toHaveAttribute("data-framed", "true");
  const top = await app.locator("#menu").evaluate((menu) => menu.getBoundingClientRect().top);
  expect(top).toBeGreaterThanOrEqual(64);
});
