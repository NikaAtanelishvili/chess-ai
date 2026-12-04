/**
 * The app: the board, the player bars and the side panel around a `Game`, with the engine in
 * a Web Worker. Before a game the panel chooses a colour and a strength; then the player
 * moves by dragging, clicking, the keyboard (on the board, or typed in the move field), and
 * the engine answers with the chosen strength, scaled to this device by a measurement on the
 * first visit. During a game the panel shows the moves (each one can be reviewed), what the
 * engine expects and the game's controls; the header menu holds the rest.
 */
import "./styles/index.css";
import { Chessboard, INPUT_EVENT_TYPE, type MoveInputEvent } from "cm-chessboard";
import { Accessibility } from "cm-chessboard/src/extensions/accessibility/Accessibility.js";
import { Arrows } from "cm-chessboard/src/extensions/arrows/Arrows.js";
import { Markers } from "cm-chessboard/src/extensions/markers/Markers.js";
import { PromotionDialog } from "cm-chessboard/src/extensions/promotion-dialog/PromotionDialog.js";
import { type Piece, Position, squareName } from "../core/chess.ts";
import { EngineClient } from "../engine/client.ts";
import type { GoOptions, SearchInfo } from "../engine/engine.ts";
import type { Wdl } from "../engine/mcts.ts";
import type { Ready } from "../engine/protocol.ts";
import { MODELS } from "../models.ts";
import { captures } from "./captured.ts";
import { markFramed } from "./framed.ts";
import { type Color, Game, outcomeMessage } from "./game.ts";
import { numberedLine } from "./line.ts";
import { finalChances, percentages, whiteView } from "./outcome.ts";
import { toPgn } from "./pgn.ts";
import { fenAfter, lastMoveAt } from "./review.ts";
import {
  CALIBRATION_FEN,
  calibrationKey,
  formatPlayouts,
  formatSeconds,
  loadCalibration,
  MAX_TREE_NODES,
  MIN_SIMULATIONS,
  maxCustomSimulations,
  PRESETS,
  type PresetId,
  saveCalibration,
  scaledSimulations,
  searchTiles,
  secondsPerMove,
  shortSeconds,
  simulationsFor,
} from "./strength.ts";
import {
  ARROW_HEAD,
  ARROWS_SPRITE,
  BOARD_STYLE,
  ENGINE_ARROW,
  MARKERS,
  MARKERS_SPRITE,
  PIECES_SPRITE,
} from "./theme.ts";
import { APP_VERSION } from "./version.ts";
import { coordinates, memoryShare, overText, rematchLabel, resultLine, runningOn, threadsText } from "./view.ts";

markFramed();

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search);
const storage = (() => {
  try {
    return window.localStorage;
  } catch {
    return undefined;
  }
})();
const root = document.documentElement;
const COLOUR_NAME: Record<Color, string> = { w: "White", b: "Black" };
const phone = matchMedia("(max-width: 767px)");

// --- theme and settings ------------------------------------------------------------------

type ThemeChoice = "auto" | "light" | "dark";
const systemDark = matchMedia("(prefers-color-scheme: dark)");

function applyTheme(choice: ThemeChoice, save = true): void {
  root.dataset.theme = choice === "auto" ? (systemDark.matches ? "dark" : "light") : choice;
  if (save) {
    if (choice === "auto") storage?.removeItem("chessnet.theme");
    else storage?.setItem("chessnet.theme", choice);
  }
  for (const button of document.querySelectorAll<HTMLButtonElement>("button[data-theme-choice]")) {
    button.setAttribute("aria-checked", String(button.dataset.themeChoice === choice));
  }
  for (const input of document.querySelectorAll<HTMLInputElement>("input[name=theme-settings]")) {
    input.checked = input.value === choice;
  }
}
const savedTheme = storage?.getItem("chessnet.theme");
let theme: ThemeChoice = savedTheme === "light" || savedTheme === "dark" ? savedTheme : "auto";
applyTheme(theme, false);
systemDark.addEventListener("change", () => {
  if (theme === "auto") applyTheme(theme, false);
});
for (const button of document.querySelectorAll<HTMLButtonElement>("button[data-theme-choice]")) {
  button.addEventListener("click", () => {
    theme = button.dataset.themeChoice as ThemeChoice;
    applyTheme(theme);
  });
}
for (const input of document.querySelectorAll<HTMLInputElement>("input[name=theme-settings]")) {
  input.addEventListener("change", () => {
    theme = input.value as ThemeChoice;
    applyTheme(theme);
  });
}

type Setting = "eval" | "arrow" | "line" | "coords";
const settings: Record<Setting, boolean> = (() => {
  const defaults = { eval: true, arrow: true, line: true, coords: true };
  try {
    return { ...defaults, ...JSON.parse(storage?.getItem("chessnet.settings") ?? "{}") };
  } catch {
    return defaults;
  }
})();
function applySettings(): void {
  root.dataset.eval = settings.eval ? "on" : "off";
  root.dataset.line = settings.line ? "on" : "off";
  root.dataset.coords = settings.coords ? "on" : "off";
  for (const button of document.querySelectorAll<HTMLButtonElement>("[data-setting]")) {
    button.setAttribute("aria-checked", String(settings[button.dataset.setting as Setting]));
  }
  if (!settings.arrow) board?.removeArrows();
}
for (const button of document.querySelectorAll<HTMLButtonElement>("[data-setting]")) {
  button.addEventListener("click", () => {
    const name = button.dataset.setting as Setting;
    settings[name] = !settings[name];
    try {
      storage?.setItem("chessnet.settings", JSON.stringify(settings));
    } catch {
      // Storage can be full or disabled: the setting lasts for this visit.
    }
    applySettings();
  });
}

// --- the header menu ---------------------------------------------------------------------

const menuItems = () =>
  [...$("menu-panel").querySelectorAll<HTMLElement>("[role=menuitem], [role=menuitemradio]")].filter(
    (item) => item.offsetParent !== null,
  );

function setMenu(open: boolean, focusButton = true): void {
  const panel = $("menu-panel");
  if (open === !panel.hidden) return;
  panel.hidden = !open;
  $("menu-scrim").hidden = !open || !phone.matches;
  $("menu").setAttribute("aria-expanded", String(open));
  if (open) menuItems()[0]?.focus();
  else if (focusButton) $("menu").focus();
}
$("menu").addEventListener("click", () => setMenu($("menu-panel").hidden !== false));
$("menu-scrim").addEventListener("click", () => setMenu(false));
$("menu-panel").addEventListener("keydown", (event) => {
  const items = menuItems();
  const index = items.indexOf(document.activeElement as HTMLElement);
  const next: Record<string, number> = {
    ArrowDown: (index + 1) % items.length,
    ArrowUp: (index - 1 + items.length) % items.length,
    Home: 0,
    End: items.length - 1,
  };
  if (event.key in next) {
    event.preventDefault();
    items[next[event.key] as number]?.focus();
  } else if (event.key === "Escape") {
    event.preventDefault();
    setMenu(false);
  } else if (event.key === "Tab") setMenu(false, false);
});
// A menu action closes the menu (the theme's choices keep it open).
for (const item of $("menu-panel").querySelectorAll<HTMLElement>("[role=menuitem]")) {
  item.addEventListener("click", () => setMenu(false, false));
}

// Dialogs: native modal dialogs (focus stays inside, Esc closes). The menu that opened one
// is gone by then, so the focus returns to the menu button.
function openDialog(dialog: HTMLDialogElement): void {
  dialog.showModal();
  dialog.addEventListener("close", () => $("menu").focus(), { once: true });
}
$("open-settings").addEventListener("click", () => openDialog($<HTMLDialogElement>("settings-dialog")));
$("open-about").addEventListener("click", () => openDialog($<HTMLDialogElement>("about-dialog")));
$("open-engine").addEventListener("click", () => openDialog($<HTMLDialogElement>("engine-dialog")));
$("open-fen").addEventListener("click", () => {
  fieldError($<HTMLInputElement>("fen"), $("fen-error"), null);
  openDialog($<HTMLDialogElement>("fen-dialog"));
});
for (const button of document.querySelectorAll<HTMLButtonElement>("dialog [data-close]")) {
  button.addEventListener("click", () => button.closest("dialog")?.close());
}

let toastTimer: ReturnType<typeof setTimeout> | undefined;
function toast(message: string): void {
  const element = $("toast");
  element.textContent = message;
  element.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    element.hidden = true;
  }, 2500);
}

// --- state -------------------------------------------------------------------------------

let game = new Game("w");
/** Choosing the next game (the panel before a game) or playing one. */
let phase: "setup" | "playing" = "setup";
let ready: Ready | null = null;
/** True while the first visit measures this device. */
let measuring = false;
/** Measured playouts per second on this device. */
let rate = 0;
let preset: PresetId = (storage?.getItem("chessnet.preset") as PresetId | null) ?? "normal";
if (![...PRESETS.map((p) => p.id), "custom"].includes(preset)) preset = "normal";
/** Increases whenever a search's answer stops mattering (new game, takeback, resignation). */
let generation = 0;
let search: Promise<unknown> | null = null;
let thinking = false;
/** The playouts of the search in progress (null: none). */
let running: number | null = null;
/** The colour the board takes moves for (null: none). */
let inputColour: Color | null = null;
/** The move being reviewed (plies from the start), or null for the game as it stands. */
let viewPly: number | null = null;
/** Where the search in progress started: the expected line is numbered from there. */
let searchFrom = { fullmove: 1, turn: "w" as Color };

// --- board -------------------------------------------------------------------------------

const board: Chessboard = new Chessboard($("board"), {
  position: game.position.fen(),
  orientation: "w",
  assetsUrl: "",
  style: BOARD_STYLE,
  extensions: [
    { class: Markers, props: { sprite: MARKERS_SPRITE, autoMarkers: MARKERS.selected } },
    { class: Arrows, props: { sprite: ARROWS_SPRITE, slice: ARROW_HEAD, headSize: 4, offsetTo: 0.1 } },
    { class: PromotionDialog },
    {
      class: Accessibility,
      props: { keyboardMoveInput: true, movePieceForm: false, boardAsTable: false, piecesAsList: false },
    },
  ],
});
applySettings();

/** The board's orientation, with the coordinates and the evaluation bar that follow it. */
function orient(color: Color, animated = false): void {
  void board.setOrientation(color, animated);
  const labels = coordinates(color);
  const span = (text: string) => Object.assign(document.createElement("span"), { textContent: text });
  $("ranks").replaceChildren(...labels.ranks.map(span));
  $("files").replaceChildren(...labels.files.map(span));
  document.querySelector(".eval")?.setAttribute("data-flipped", String(color === "b"));
}
orient("w");

function onBoardInput(event: MoveInputEvent): boolean | undefined {
  if (event.type === INPUT_EVENT_TYPE.movingOverSquare) return undefined;
  if (event.type !== INPUT_EVENT_TYPE.moveInputFinished) board.removeLegalMovesMarkers();
  if (event.type === INPUT_EVENT_TYPE.moveInputStarted) {
    const moves = game.movesFrom(event.squareFrom);
    board.addLegalMovesMarkers(moves.map((move) => ({ to: squareName(move.to), promotion: move.promotion ?? "" })));
    return moves.length > 0;
  }
  if (event.type === INPUT_EVENT_TYPE.validateMoveInput) {
    const from = event.squareFrom;
    const to = event.squareTo as string;
    if (game.isPromotion(from, to)) {
      board.showPromotionDialog(to, game.player, (result) => {
        if (result.type === "pieceSelected" && result.piece) playerMove(`${from}${to}${result.piece.charAt(1)}`);
        else render(false);
      });
      return true;
    }
    const legal = game.movesFrom(from).some((move) => move.uci === `${from}${to}`);
    if (legal) void board.state.moveInputProcess.then(() => playerMove(`${from}${to}`));
    return legal;
  }
  return undefined;
}

// --- rendering ---------------------------------------------------------------------------

const reviewing = () => viewPly !== null && viewPly < game.moves.length;
const other = (color: Color): Color => (color === "w" ? "b" : "w");

function piecesOf(position: Position): Piece[] {
  const pieces: Piece[] = [];
  position.forEachPiece((_, piece) => pieces.push(piece));
  return pieces;
}

function kingSquare(position: Position, color: Color): string | undefined {
  let square: string | undefined;
  position.forEachPiece((at, piece) => {
    if (piece.type === "k" && piece.color === color) square = squareName(at);
  });
  return square;
}

function render(animated = true): void {
  const ply = viewPly ?? game.moves.length;
  const shown = reviewing() ? Position.fromFen(fenAfter(game.startFen, game.moves, ply)) : game.position;
  void board.setPosition(shown.fen(), animated);
  for (const kind of [MARKERS.lastMove, MARKERS.check, MARKERS.checkFrame]) board.removeMarkers(kind);
  const last = lastMoveAt(game.moves, ply);
  if (last) for (const square of [last.from, last.to]) board.addMarker(MARKERS.lastMove, square);
  const king = shown.isCheck() ? kingSquare(shown, shown.turn) : undefined;
  if (king) {
    board.addMarker(MARKERS.check, king);
    board.addMarker(MARKERS.checkFrame, king);
  }
  // Move input for the player's colour only, on the game as it stands.
  const canMove = ready !== null && phase === "playing" && !reviewing() && game.playerToMove && !thinking;
  const input = canMove ? game.player : null;
  if (input !== inputColour) {
    if (inputColour !== null) board.disableMoveInput();
    if (input !== null) board.enableMoveInput(onBoardInput, input);
    inputColour = input;
  }
  $("panel-play").hidden = phase !== "setup";
  $("panel-game").hidden = phase === "setup";
  renderMoves();
  renderStatus();
  renderBars(shown);
  renderNextMove();
  renderChances();
  const busy = !ready || phase !== "playing";
  const over = game.outcome !== null;
  $<HTMLButtonElement>("undo").disabled = busy || game.outcome?.reason === "resignation" || game.moves.length === 0;
  $<HTMLButtonElement>("resign").hidden = over;
  $<HTMLButtonElement>("resign").disabled = busy || over;
  $<HTMLButtonElement>("rematch-panel").hidden = !over;
  $("line-block").hidden = over; // the game is over: nothing more to expect
  $<HTMLButtonElement>("start").disabled = !ready;
  $("start").textContent = ready ? "Start game" : "Loading engine…";
  $<HTMLInputElement>("move-input").disabled = !canMove;
  announceOutcome();
}

/** The game-over dialog, once per game. */
let announced: Game | null = null;
function announceOutcome(): void {
  const outcome = game.outcome;
  if (outcome === null || announced === game || !ready) return;
  announced = game;
  const { title, reason } = overText(outcome, game.player, game.moves.length, game.position.fullmoveNumber);
  const dialog = $<HTMLDialogElement>("game-over");
  dialog.dataset.result = outcome.result === "1/2-1/2" ? "draw" : title === "You win" ? "win" : "loss";
  $("game-over-title").textContent = title;
  $("game-over-detail").textContent = reason;
  $("rematch").textContent = rematchLabel(game.player);
  if (!dialog.open) dialog.showModal();
}

function presetLabel(): string {
  if (preset === "custom") return `Custom · ${simulationsFor("custom", rate, customValue()).toLocaleString("en")}`;
  return PRESETS.find((p) => p.id === preset)?.label ?? "Normal";
}

function renderMoves(): void {
  const list = $("moves");
  list.replaceChildren();
  const fields = game.startFen.split(" ");
  const blackFirst = fields[1] === "b";
  let number = Number(fields[5] ?? 1);
  const current = viewPly ?? game.moves.length;
  const san = game.sanMoves;
  const cells: (string | null)[] = blackFirst ? [null, ...san] : [...san];
  const pending = thinking && phase === "playing";
  if (pending) cells.push("…");
  for (let i = 0; i < cells.length; i += 2) {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.className = "number";
    label.textContent = `${number}.`;
    item.append(label);
    for (const index of [i, i + 1]) {
      const text = cells[index];
      const ply = index + (blackFirst ? 0 : 1); // the ply this move leads to
      if (text === undefined || text === null) {
        item.append(document.createElement("span"));
      } else if (pending && index === cells.length - 1) {
        const dots = document.createElement("span");
        dots.className = "pending";
        dots.textContent = "…";
        dots.setAttribute("aria-label", "chessnet is thinking");
        item.append(dots);
      } else {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "mv";
        button.textContent = text;
        button.dataset.ply = String(ply);
        if (ply === current) button.setAttribute("aria-current", "step");
        button.addEventListener("click", () => review(ply));
        item.append(button);
      }
    }
    list.append(item);
    number++;
  }
  const outcome = game.outcome;
  const result = $("result");
  result.hidden = outcome === null;
  if (outcome) {
    const line = resultLine(outcome, game.player);
    const score = Object.assign(document.createElement("span"), { className: "mono", textContent: line.score });
    const reason = Object.assign(document.createElement("span"), { className: "muted", textContent: line.reason });
    result.replaceChildren(score, " ", reason);
  }
  $<HTMLButtonElement>("first").disabled = current === 0;
  $<HTMLButtonElement>("prev").disabled = current === 0;
  $<HTMLButtonElement>("next").disabled = !reviewing();
  $<HTMLButtonElement>("last").disabled = !reviewing();
  $("review-note").textContent = reviewing() ? `Reviewing ${current} of ${game.moves.length}` : "";
  const box = $("move-list");
  const active = list.querySelector('[aria-current="step"]');
  if (reviewing() && active) active.scrollIntoView({ block: "nearest" });
  else box.scrollTop = box.scrollHeight;
}

/** Show the position after `ply` moves (the last one: the game as it stands). */
function review(ply: number): void {
  const last = game.moves.length;
  viewPly = ply >= last ? null : Math.max(0, ply);
  render(false);
}
const viewing = () => viewPly ?? game.moves.length;
$("first").addEventListener("click", () => review(0));
$("prev").addEventListener("click", () => review(viewing() - 1));
$("next").addEventListener("click", () => review(viewing() + 1));
$("last").addEventListener("click", () => review(game.moves.length));
$("move-list").addEventListener("keydown", (event) => {
  const to: Record<string, number> = {
    ArrowLeft: viewing() - 1,
    ArrowRight: viewing() + 1,
    Home: 0,
    End: game.moves.length,
  };
  if (!(event.key in to)) return;
  event.preventDefault();
  review(to[event.key] as number);
});

function renderStatus(): void {
  const outcome = game.outcome;
  let text: string;
  if (!ready) text = "Loading…";
  else if (phase === "setup") text = "Choose your colour and chessnet's strength, then press Start.";
  else if (outcome) {
    const { title, detail } = outcomeMessage(outcome, game.player);
    text = `${title}. ${detail}`;
  } else if (thinking) text = "chessnet is thinking…";
  else if (game.playerToMove) text = game.position.isCheck() ? "Your move: check!" : "Your move.";
  else text = "";
  $("status").textContent = text;
}

const PIECE_NAME: Record<string, string> = { q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };

/** One side's captured pieces, and its material lead (shown by the side that leads). */
function showCaptures(wrap: string, pieces: string, material: string, taken: ReturnType<typeof captures>): void {
  $(pieces).replaceChildren(
    ...taken.byPlayer.map((piece) => {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("role", "img");
      svg.setAttribute("viewBox", "0 0 40 40");
      svg.setAttribute(
        "aria-label",
        `captured ${COLOUR_NAME[piece.charAt(0) as Color].toLowerCase()} ${PIECE_NAME[piece.charAt(1)]}`,
      );
      const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
      use.setAttribute("href", `${PIECES_SPRITE}#${piece}`);
      svg.append(use);
      return svg;
    }),
  );
  $(material).textContent = taken.balance > 0 ? `+${taken.balance}` : "";
  $(material).setAttribute("aria-label", taken.balance > 0 ? `ahead by ${taken.balance}` : "");
  $(wrap).hidden = phase === "setup" || !ready || (taken.byPlayer.length === 0 && taken.balance <= 0);
}

/** The bars above and below the board: who plays what, the engine's state, the captures. */
function renderBars(shown: Position): void {
  let state: string;
  if (!ready) state = measuring ? "Measuring" : "Loading";
  else if (phase === "setup") state = "Ready";
  else if (game.outcome) state = "Game over";
  else if (thinking) state = "Thinking";
  else state = "Waiting";
  $("engine-status").textContent = state;
  // Loading, Ready and Waiting are said to screen readers only (the loading card shows the
  // loading); the bar stays quiet.
  $("engine-status").dataset.quiet = String(["Loading", "Measuring", "Ready", "Waiting"].includes(state));
  $("dots").hidden = !thinking;
  $("counter").hidden = !thinking || !running;
  $("progress").dataset.active = String(thinking && Boolean(running));
  $("strength-name").textContent = presetLabel();
  $("strength-button").setAttribute("aria-label", `Strength: ${presetLabel()}. Change strength`);
  $("player-sub").textContent = COLOUR_NAME[phase === "setup" ? chosenColourPreview() : game.player];
  const pieces = piecesOf(shown);
  showCaptures("captured-wrap", "captured", "material", captures(pieces, game.player));
  showCaptures("engine-captured", "engine-pieces", "engine-material", captures(pieces, other(game.player)));
}

/** The colour chosen before the game (Random shows White until the game starts). */
function chosenColourPreview(): Color {
  const choice = document.querySelector<HTMLInputElement>("input[name=colour]:checked")?.value;
  return choice === "b" ? "b" : "w";
}

/** White's win, draw and loss chances from the latest search (null before one reports). */
let searchedChances: Wdl | null = null;

/**
 * The evaluation bar and the engine section's chances, from White's view: the chances are
 * data (custom properties, the ARIA value, the numbers); CSS draws them.
 */
function showChances(wdl: Wdl | null): void {
  const meter = document.querySelector(".eval") as HTMLElement;
  const card = document.querySelector(".outcome") as HTMLElement;
  meter.dataset.empty = card.dataset.empty = String(wdl === null);
  const [win, draw, loss] = wdl === null ? [0, 0, 0] : percentages(wdl);
  root.style.setProperty("--white-chance", String(win));
  root.style.setProperty("--draw-chance", String(draw));
  meter.setAttribute("aria-valuenow", String(win));
  const label =
    wdl === null
      ? "Evaluation appears after chessnet has searched"
      : `White wins ${win}%, draw ${draw}%, Black wins ${loss}%`;
  meter.setAttribute("aria-valuetext", label);
  meter.title = label;
  $("chance-white").textContent = wdl === null ? "–" : `${win}%`;
  $("chance-draw").textContent = wdl === null ? "–" : `${draw}%`;
  $("chance-black").textContent = wdl === null ? "–" : `${loss}%`;
}

/** A game decided on the board shows its result; otherwise, the latest search's chances. */
function renderChances(): void {
  showChances(finalChances(game.outcome) ?? searchedChances);
}

function showInfo(info: SearchInfo, engineSide: Color, final: boolean): void {
  searchedChances = whiteView(info.wdl, engineSide);
  renderChances();
  const pv = $("pv");
  if (info.pvSan.length === 0) pv.textContent = "–";
  else {
    pv.replaceChildren(
      ...numberedLine(info.pvSan, searchFrom.fullmove, searchFrom.turn).flatMap((move, i) => {
        const parts: (string | HTMLElement)[] = [];
        if (i === 0) {
          const first = document.createElement("span");
          first.className = "first";
          first.textContent = move.number ? `${move.number} ${move.san}` : move.san;
          parts.push(first);
        } else parts.push(move.number ? `${move.number} ${move.san}` : move.san);
        parts.push(" ");
        return parts;
      }),
    );
  }
  const tiles = searchTiles(info);
  $("speed-num").textContent = tiles.speed === "–" ? tiles.speedUnit : `${tiles.speed} positions/s`;
  $("search-speed").textContent =
    info.playouts > 0 ? `${Math.round(info.playoutsPerSecond).toLocaleString("en")} playouts/s` : "–";
  $("memory").textContent = memoryShare(info.playouts, info.evaluated);
  $("move-detail").textContent = tiles.detail;
  $("move-secs").textContent = `· ${tiles.seconds}`;
  if (running) {
    $("counter").textContent = `${info.playouts.toLocaleString("en")} / ${running.toLocaleString("en")}`;
    $("progress").style.setProperty("--progress", String(Math.min(100, (100 * info.playouts) / running)));
  }
  board.removeArrows();
  const plan = info.pv[0];
  if (!final && settings.arrow && plan) board.addArrow(ENGINE_ARROW, plan.slice(0, 2), plan.slice(2, 4));
}

function clearInfo(): void {
  $("pv").textContent = "–";
  for (const id of ["speed-num", "memory", "move-detail"]) $(id).textContent = "–";
  $("move-secs").textContent = "";
  $("search-speed").textContent = rate > 0 ? `${Math.round(rate).toLocaleString("en")} playouts/s (measured)` : "–";
  searchedChances = null;
  showChances(null);
  board.removeArrows();
}

// --- strength ----------------------------------------------------------------------------

function customValue(): number {
  const value = Number($<HTMLInputElement>("custom").value);
  return Number.isFinite(value) && value > 0 ? value : 400;
}

function chosenSimulations(): number {
  return simulationsFor(preset, rate, customValue());
}

function goOptions(): GoOptions {
  const simulations = chosenSimulations();
  // Every search stops at the tree's memory budget, counting the visits reused from earlier moves.
  return simulations === 0 ? { policy: true } : { simulations, nodes: MAX_TREE_NODES };
}

function setPreset(choice: PresetId): void {
  preset = choice;
  storage?.setItem("chessnet.preset", preset);
  renderPresets();
  renderBars(game.position);
}

/** A preset's time per move on this device: "instant", "~1 s", or "–" until measured. */
function presetTime(simulations: number): string {
  if (rate === 0) return "–"; // not measured yet
  if (simulations === 0) return "instant";
  return rate > 0 ? shortSeconds(secondsPerMove(simulations, rate)) : "–";
}

/** The strength choices: the presets scaled to this device, then Custom. */
function strengthChoices(): { id: PresetId; label: string; simulations: number }[] {
  return [
    ...PRESETS.map((p) => ({ id: p.id, label: p.label, simulations: scaledSimulations(p, rate) })),
    { id: "custom" as PresetId, label: "Custom", simulations: simulationsFor("custom", rate, customValue()) },
  ];
}

function renderPresets(): void {
  const group = $("presets");
  group.replaceChildren(
    ...strengthChoices().map((choice) => {
      const label = document.createElement("label");
      label.className = "opt";
      label.dataset.playouts = String(choice.simulations);
      if (rate > 0) {
        label.title =
          choice.simulations === 0
            ? "No search: the network's first choice"
            : `${formatPlayouts(choice.simulations)} per move on this device`;
      }
      const input = document.createElement("input");
      input.type = "radio";
      input.name = "preset";
      input.value = choice.id;
      input.checked = choice.id === preset;
      input.addEventListener("change", () => setPreset(choice.id));
      const dot = Object.assign(document.createElement("span"), { className: "dot" });
      dot.setAttribute("aria-hidden", "true");
      const name = Object.assign(document.createElement("span"), { textContent: choice.label });
      label.append(input, dot, name);
      const time = document.createElement("span");
      time.className = "t mono time";
      time.textContent = choice.id === "custom" && preset !== "custom" ? "" : presetTime(choice.simulations);
      label.append(time);
      return label;
    }),
  );
  $("custom-row").hidden = preset !== "custom" || !ready;
  renderCustomTime();
  renderStrengthList();
  renderNextMove();
}

/** The strength picker in chessnet's bar: the same choice, for a change during a game. */
let strengthActive = 0;
function renderStrengthList(): void {
  const list = $("strength-list");
  const choices = strengthChoices();
  list.replaceChildren(
    ...choices.map((choice, i) => {
      const option = document.createElement("span");
      option.id = `strength-${choice.id}`;
      option.className = "menu-item";
      option.setAttribute("role", "option");
      option.setAttribute("aria-selected", String(choice.id === preset));
      option.dataset.value = choice.id;
      option.dataset.active = String(i === strengthActive && !$("strength-pop").hidden);
      const name = choice.id === "custom" ? `Custom · ${choice.simulations.toLocaleString("en")}` : choice.label;
      option.append(
        name,
        Object.assign(document.createElement("span"), {
          className: "opt-time mono",
          textContent: presetTime(choice.simulations),
        }),
      );
      option.addEventListener("click", () => pickStrength(choice.id));
      return option;
    }),
  );
  const active = choices[strengthActive];
  if (active) list.setAttribute("aria-activedescendant", `strength-${active.id}`);
}

function setStrengthPop(open: boolean, focusButton = true): void {
  const pop = $("strength-pop");
  if (open === !pop.hidden) return;
  pop.hidden = !open;
  $("strength-button").setAttribute("aria-expanded", String(open));
  if (open) {
    strengthActive = Math.max(
      0,
      strengthChoices().findIndex((choice) => choice.id === preset),
    );
    renderStrengthList();
    $("strength-list").focus();
  } else if (focusButton) $("strength-button").focus();
}

function pickStrength(choice: PresetId): void {
  setPreset(choice);
  setStrengthPop(false);
}

$("strength-button").addEventListener("click", () => setStrengthPop($("strength-pop").hidden !== false));
$("strength-list").addEventListener("keydown", (event) => {
  const count = strengthChoices().length;
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    strengthActive = (strengthActive + (event.key === "ArrowDown" ? 1 : count - 1)) % count;
    renderStrengthList();
  } else if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    const choice = strengthChoices()[strengthActive];
    if (choice) pickStrength(choice.id);
  } else if (event.key === "Escape") {
    event.preventDefault();
    setStrengthPop(false);
  } else if (event.key === "Tab") setStrengthPop(false, false);
});

/** Confirms (to screen readers) what chessnet's next move will search; a change applies from that move. */
function renderNextMove(): void {
  if (rate === 0) return;
  const simulations = chosenSimulations();
  const what =
    simulations === 0
      ? "no search (the network's first choice)"
      : `${formatPlayouts(simulations)} (${formatSeconds(secondsPerMove(simulations, rate))})`;
  $("next-move").textContent =
    thinking && running !== null && running !== simulations
      ? `Changed: from chessnet's next move, ${what}. This move keeps its search (${formatPlayouts(running)}).`
      : thinking
        ? `chessnet is searching: ${what}.`
        : `chessnet's next move: ${what}.`;
}
/**
 * Custom's estimated time a move, beside its value, and its most playouts on this device
 * (what fits in about 30 s a move and in the search tree's memory budget).
 */
function renderCustomTime(): void {
  if (rate === 0) return;
  const cap = maxCustomSimulations(rate);
  const simulations = simulationsFor("custom", rate, customValue());
  custom.max = String(cap);
  const time = `${shortSeconds(secondsPerMove(simulations, rate))} a move`;
  $("custom-time").textContent =
    Math.round(customValue()) > cap
      ? `${cap.toLocaleString("en")}, the most here · ${time}`
      : `${time} · up to ${cap.toLocaleString("en")} here`;
}
const custom = $<HTMLInputElement>("custom");
custom.min = String(MIN_SIMULATIONS);
custom.value = String(Math.round(Number(storage?.getItem("chessnet.custom") ?? "400")) || 400);
custom.addEventListener("input", () => {
  storage?.setItem("chessnet.custom", String(Math.round(customValue())));
  renderPresets();
  renderBars(game.position);
});
// Once typed, a value above this device's most shows as that most.
custom.addEventListener("change", () => {
  custom.value = String(simulationsFor("custom", rate, customValue()));
  storage?.setItem("chessnet.custom", custom.value);
  renderPresets();
  renderBars(game.position);
});
for (const input of document.querySelectorAll<HTMLInputElement>("input[name=colour]")) {
  input.addEventListener("change", () => renderBars(game.position));
}

// Popovers close on a click elsewhere.
document.addEventListener("click", (event) => {
  const target = event.target as Node;
  if (!$("menu-panel").hidden && !$("menu-panel").contains(target) && !$("menu").contains(target)) {
    setMenu(false, false);
  }
  if (!$("strength-pop").hidden && !$("strength-pop").contains(target) && !$("strength-button").contains(target)) {
    setStrengthPop(false, false);
  }
});

// --- engine ------------------------------------------------------------------------------

const engine = new EngineClient(new Worker(new URL("../engine/worker.ts", import.meta.url), { type: "module" }));
engine.onError = (message) => {
  $("status").textContent = `Engine error: ${message}`;
  toast(`Engine error: ${message}`);
};

async function engineMove(): Promise<void> {
  if (!ready || phase !== "playing" || !game.engineToMove) return;
  const mine = ++generation;
  const side = game.turn;
  await search?.catch(() => undefined); // a stopped search still has to answer first
  if (mine !== generation) return;
  thinking = true;
  viewPly = null;
  searchFrom = { fullmove: game.position.fullmoveNumber, turn: game.turn };
  const options = goOptions();
  running = options.simulations ?? 0;
  $("counter").textContent = running ? `0 / ${running.toLocaleString("en")}` : "";
  $("progress").style.setProperty("--progress", "0");
  render(false);
  engine.position(game.startFen, game.moves);
  const answer = engine.go(options, (info) => {
    if (mine === generation) showInfo(info, side, false);
  });
  search = answer;
  try {
    const info = await answer;
    if (mine !== generation) return;
    showInfo(info, side, true);
    thinking = false;
    game.play(info.move);
  } catch (error) {
    if (mine === generation) {
      $("status").textContent = `Engine error: ${error}`;
      toast(`Engine error: ${error}`);
    }
  } finally {
    if (mine === generation) {
      thinking = false;
      running = null;
      board.removeArrows();
      render();
    }
  }
}

/** Forget the search in progress (its answer is ignored). */
function cancelSearch(): void {
  generation++;
  if (thinking) engine.stop();
  thinking = false;
  running = null;
  board.removeArrows();
}

function playerMove(uci: string): void {
  if (phase !== "playing" || !game.playerToMove || thinking || reviewing()) return;
  if (game.play(uci) === undefined) return;
  viewPly = null;
  render();
  void engineMove();
}

function closeGameOver(): void {
  const over = $<HTMLDialogElement>("game-over");
  if (over.open) over.close();
}

/** Start a game: chessnet moves first when the player has Black. */
function newGame(player: Color, fen?: string): void {
  cancelSearch();
  game = new Game(player, fen);
  phase = "playing";
  viewPly = null;
  engine.newGame();
  orient(player);
  clearInfo();
  closeGameOver();
  render(false);
  void engineMove();
}

/** Back to the panel before a game, to choose the next one. */
function setup(): void {
  cancelSearch();
  closeGameOver();
  phase = "setup";
  game = new Game(chosenColourPreview());
  viewPly = null;
  orient(game.player);
  clearInfo();
  render(false);
  $<HTMLButtonElement>("start").focus();
}

// --- controls ----------------------------------------------------------------------------

function chosenColour(): Color {
  const choice = document.querySelector<HTMLInputElement>("input[name=colour]:checked")?.value ?? "w";
  return choice === "random" ? (Math.random() < 0.5 ? "w" : "b") : (choice as Color);
}

$("start").addEventListener("click", () => newGame(chosenColour()));
$("new-game").addEventListener("click", setup);
$("menu-new-game").addEventListener("click", setup);
$("game-over-new").addEventListener("click", setup);
const rematch = () => newGame(other(game.player), game.startFen);
$("rematch").addEventListener("click", rematch);
$("rematch-panel").addEventListener("click", rematch);
$("undo").addEventListener("click", () => {
  cancelSearch();
  game.undo();
  viewPly = null;
  render(false);
  void engineMove(); // if the engine moved first and that was all, it moves again
});
$("resign").addEventListener("click", () => {
  cancelSearch();
  game.resign();
  render(false);
});
$("flip").addEventListener("click", () => orient(board.getOrientation() === "w" ? "b" : "w", true));

function fieldError(input: HTMLInputElement, error: HTMLElement, message: string | null): void {
  error.hidden = message === null;
  error.textContent = message ?? "";
  if (message === null) input.removeAttribute("aria-invalid");
  else input.setAttribute("aria-invalid", "true");
}
$("move-input").addEventListener("input", () => fieldError($<HTMLInputElement>("move-input"), $("move-error"), null));
$("move-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $<HTMLInputElement>("move-input");
  const text = input.value.trim().replace(/[+#!?]+$/, "");
  if (!text) return;
  const position = game.position;
  const move = position
    .legalMoves()
    .find((m) => m.uci === text.toLowerCase() || position.san(m).replace(/[+#]$/, "") === text.replace(/0/g, "O"));
  if (move === undefined) {
    const message = `Illegal move: ${input.value.trim()} is not a legal move here. Use SAN (Nf3, O-O) or squares (g1f3).`;
    fieldError(input, $("move-error"), message);
    $("status").textContent = `"${input.value}" is not a legal move here.`;
    return;
  }
  input.value = "";
  fieldError(input, $("move-error"), null);
  playerMove(move.uci);
});
$("fen").addEventListener("input", () => fieldError($<HTMLInputElement>("fen"), $("fen-error"), null));
$("fen-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $<HTMLInputElement>("fen");
  const fen = input.value.trim();
  if (!fen) return;
  try {
    const player = phase === "setup" ? chosenColour() : game.player;
    new Game(player, fen); // validates
    fieldError(input, $("fen-error"), null);
    $<HTMLDialogElement>("fen-dialog").close();
    input.value = "";
    newGame(player, fen);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    fieldError(input, $("fen-error"), `Not a valid position: ${reason}. Check it and paste again.`);
    $("status").textContent = `Not a valid position: ${reason}`;
  }
});

const pgnText = () => toPgn(game, new Date(), location.origin);
$("copy-pgn").addEventListener("click", async () => {
  const text = pgnText();
  try {
    await navigator.clipboard.writeText(text);
    $("status").textContent = "The PGN is copied.";
    toast("PGN copied");
  } catch {
    // No clipboard here: show the PGN to copy by hand.
    const area = $<HTMLTextAreaElement>("pgn");
    area.value = text;
    openDialog($<HTMLDialogElement>("pgn-dialog"));
    area.select();
  }
});
$("download-pgn").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([pgnText()], { type: "application/x-chess-pgn" }));
  link.download = `chessnet-${new Date().toISOString().slice(0, 10)}.pgn`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

// --- where it runs: the engine info ----------------------------------------------------

const WHY: Record<string, string> = {
  webgpu: "This browser runs the network on the graphics card (WebGPU), the fastest way.",
  "no-webgpu":
    "chessnet runs fastest on the graphics card through WebGPU. This browser has no WebGPU, so the network runs on the processor.",
  "no-adapter":
    "This browser knows WebGPU but offered no hardware graphics adapter (it is often switched off or blocked for " +
    "this graphics card, or only a slow software renderer is available), so the network runs on the processor.",
  "webgpu-failed": "WebGPU could not start the network on this graphics card, so it runs on the processor.",
  requested: "The processor was chosen for this page (provider=wasm in the address).",
  "no-shader-f16":
    "This graphics card runs WebGPU but not half-precision shaders, so it runs the full-precision (float32) " +
    "network on the graphics card: the released weights themselves, a larger download.",
};
const SLOWER =
  " On the processor the engine is about a sixth as fast as on a graphics card, so the strength presets search fewer playouts to keep each move to a few seconds: a slower device plays a little weaker.";

function showDevice(state: Ready): void {
  const device = $("device-text");
  device.textContent = runningOn(state.provider, state.model);
  device.dataset.provider = state.provider;
  $("threads").textContent = threadsText(state.provider, state.threads);
  $("model-size").textContent = `${(MODELS[state.model ?? "fp16"].bytes / 1e6).toFixed(1)} MB, cached`;
  $("why-text").textContent = (WHY[state.reason ?? state.provider] ?? "") + (state.provider === "webgpu" ? "" : SLOWER);
  $("why-details").textContent = deviceDetails(state);
  console.info(`chessnet: ${deviceDetails(state)}`);
}

/** What runs now, from the engine's own report (after any fallback to the CPU). */
function deviceDetails(state: Ready): string {
  const isolated = state.isolated ? "yes" : "no";
  const model = MODELS[state.model ?? "fp16"];
  const network =
    `the ${state.model === "fp32" ? "full-precision (float32)" : "half-precision (float16)"} network ` +
    `(${(model.bytes / 1e6).toFixed(1)} MB)`;
  return state.provider === "webgpu"
    ? `Active now: WebGPU on the graphics card, ${network}, ${state.batchSize} positions per network call, ` +
        "with ONNX Runtime's WebGPU build (a 29 MB file, downloaded once)."
    : `Active now: WebAssembly on the processor, ${network}, ${state.threads} thread${state.threads > 1 ? "s" : ""}, ` +
        `${state.batchSize} positions per network call, with ONNX Runtime's WebAssembly build (a 15 MB file, ` +
        `downloaded once); the WebGPU build is not needed. Cross-origin isolated: ${isolated}.`;
}

// --- loading -----------------------------------------------------------------------------

function showProgress(fraction: number | null): void {
  const bar = $("loading-bar");
  bar.dataset.busy = String(fraction === null);
  bar.style.setProperty("--progress", String(fraction === null ? 100 : Math.round(fraction * 100)));
  if (fraction === null) bar.removeAttribute("aria-valuenow");
  else bar.setAttribute("aria-valuenow", String(Math.round(fraction * 100)));
}

async function calibrate(state: Ready): Promise<number> {
  const key = calibrationKey(state.provider, MODELS[state.model ?? "fp16"].sha256, APP_VERSION);
  const cached = loadCalibration(storage, key);
  if (cached) return cached.rate;
  measuring = true;
  $("loading-head").textContent = "Measuring this device";
  $("loading-text").textContent = "";
  $("loading-text").hidden = true;
  $("loading-note").textContent = "A few seconds. This sets the time per move for each strength.";
  showProgress(null);
  renderBars(game.position);
  engine.position(CALIBRATION_FEN);
  await engine.go({ simulations: MIN_SIMULATIONS }); // warm-up: the first calls compile
  const info = await engine.go({ movetime: 1.5 });
  engine.newGame();
  measuring = false;
  return saveCalibration(storage, key, info.playoutsPerSecond).rate;
}

async function start(): Promise<void> {
  renderPresets();
  render(false);
  if (typeof WebAssembly === "undefined" || typeof Worker === "undefined") {
    throw new Error("this browser lacks WebAssembly or Web Workers, which the engine needs");
  }
  // ?provider=webgpu|wasm and ?model=fp16|fp32 override the choice (for checking each path).
  const provider = params.get("provider");
  const model = params.get("model");
  const state = await engine.init(
    {
      provider: provider === "webgpu" || provider === "wasm" ? provider : "auto",
      ...((model === "fp16" || model === "fp32") && { model }),
    },
    (loaded, total) => {
      $("loading-text").textContent = `${(loaded / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
      showProgress(loaded / total);
    },
  );
  performance.mark("chessnet-engine-ready");
  showDevice(state);
  rate = await calibrate(state);
  performance.mark("chessnet-ready");
  ready = state;
  $("loading").hidden = true;
  clearInfo();
  renderPresets();
  render(false);
}

start().catch((error: unknown) => {
  $("loading").classList.add("error");
  $("loading-head").textContent = "The engine could not start";
  $("loading-text").hidden = false;
  $("loading-text").textContent = error instanceof Error ? error.message : String(error);
  $("loading-note").textContent = "Reload the page to try again.";
  $("loading-bar").hidden = true;
  $("device-text").textContent = "Not started";
  $("status").textContent = "The engine could not start.";
});
