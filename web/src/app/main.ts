/**
 * The app: the board, the controls and the panels around a `Game`, with the engine in a
 * Web Worker. The player picks a colour and a strength on the PLAY tab and presses Start;
 * then moves by dragging, clicking, the keyboard (on the board, or typed in the move box);
 * the engine answers with the chosen strength, scaled to this device by a measurement on
 * the first visit. The GAME tab shows the moves (each one can be reviewed), what the
 * engine found and the game's controls.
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
import { captures, formatBalance } from "./captured.ts";
import { markFramed } from "./framed.ts";
import { type Color, Game, outcomeMessage } from "./game.ts";
import { numberedLine } from "./line.ts";
import { finalChances, percentages, SEGMENTS, segments, whiteView } from "./outcome.ts";
import { toPgn } from "./pgn.ts";
import { fenAfter, lastMoveAt } from "./review.ts";
import {
  CALIBRATION_FEN,
  calibrationKey,
  formatPlayouts,
  formatSeconds,
  loadCalibration,
  MIN_SIMULATIONS,
  meterLevel,
  PRESETS,
  type PresetId,
  recommendedPreset,
  SLOW_SECONDS,
  saveCalibration,
  scaledSimulations,
  searchSummary,
  searchTiles,
  secondsPerMove,
  shortSeconds,
  simulationsFor,
  strengthHint,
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
/** The custom slider's range (the engine accepts more; the slider stops at 3200). */
const CUSTOM_MAX = 3200;

for (const use of document.querySelectorAll<SVGUseElement>("use[data-piece]")) {
  use.setAttribute("href", `${PIECES_SPRITE}#${use.dataset.piece}`);
}

// --- theme, settings, sidebar ------------------------------------------------------------

type ThemeChoice = "auto" | "light" | "dark";

function applyTheme(choice: ThemeChoice, save = true): void {
  if (choice === "auto") delete root.dataset.theme;
  else root.dataset.theme = choice;
  if (save) {
    if (choice === "auto") storage?.removeItem("chessnet.theme");
    else storage?.setItem("chessnet.theme", choice);
  }
  for (const input of document.querySelectorAll<HTMLInputElement>("input[name=theme], input[name=theme-settings]")) {
    input.checked = input.value === choice;
  }
  const dark = choice === "dark" || (choice === "auto" && matchMedia("(prefers-color-scheme: dark)").matches);
  $("theme-cycle")
    .querySelector("use")
    ?.setAttribute("href", dark ? "#i-moon" : "#i-sun");
  $("theme-cycle").setAttribute("aria-label", `Theme: ${choice === "auto" ? "auto" : dark ? "night" : "day"}; change`);
}
const savedTheme = storage?.getItem("chessnet.theme");
let theme: ThemeChoice = savedTheme === "light" || savedTheme === "dark" ? savedTheme : "auto";
applyTheme(theme, false);
for (const input of document.querySelectorAll<HTMLInputElement>("input[name=theme], input[name=theme-settings]")) {
  input.addEventListener("change", () => {
    theme = input.value as ThemeChoice;
    applyTheme(theme);
  });
}
$("theme-cycle").addEventListener("click", () => {
  theme = theme === "auto" ? "light" : theme === "light" ? "dark" : "auto";
  applyTheme(theme);
});

type Setting = "arrow" | "line" | "coords" | "reduce";
const settings: Record<Setting, boolean> = (() => {
  const defaults = {
    arrow: true,
    line: true,
    coords: true,
    reduce: matchMedia("(prefers-reduced-motion: reduce)").matches,
  };
  try {
    return { ...defaults, ...JSON.parse(storage?.getItem("chessnet.settings") ?? "{}") };
  } catch {
    return defaults;
  }
})();
function applySettings(): void {
  root.dataset.line = settings.line ? "on" : "off";
  root.dataset.coords = settings.coords ? "on" : "off";
  root.dataset.reduce = String(settings.reduce);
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

function setCollapsed(collapsed: boolean, save = true): void {
  root.dataset.collapsed = String(collapsed);
  $("collapse").setAttribute("aria-expanded", String(!collapsed));
  $("collapse").setAttribute("aria-label", collapsed ? "Expand the sidebar" : "Collapse the sidebar");
  if (save) storage?.setItem("chessnet.sidebar", collapsed ? "collapsed" : "expanded");
}
const savedSidebar = storage?.getItem("chessnet.sidebar");
setCollapsed(savedSidebar ? savedSidebar === "collapsed" : window.innerWidth < 1200, false);
$("collapse").addEventListener("click", () => setCollapsed(root.dataset.collapsed !== "true"));

// The drawer (phones): the sidebar slides in over the page.
function setDrawer(open: boolean): void {
  const sidebar = $("sidebar");
  if (open === (sidebar.dataset.open === "true")) return;
  sidebar.dataset.open = String(open);
  $("drawer-backdrop").hidden = !open;
  $("menu").setAttribute("aria-expanded", String(open));
  if (open) $<HTMLButtonElement>("new-game").focus();
  else $<HTMLButtonElement>("menu").focus();
}
$("menu").addEventListener("click", () => setDrawer(true));
$("drawer-close").addEventListener("click", () => setDrawer(false));
$("drawer-backdrop").addEventListener("click", () => setDrawer(false));
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if ($("sidebar").dataset.open === "true") setDrawer(false);
  if (!$("why-dialog").hidden) showWhy(false);
});
const closeDrawer = () => {
  if ($("sidebar").dataset.open === "true") setDrawer(false);
};

// Dialogs: Settings and About (native modal dialogs: focus stays inside, Esc closes, and
// focus returns to the opener).
function openDialog(dialog: HTMLDialogElement, opener: HTMLElement): void {
  closeDrawer();
  dialog.showModal();
  opener.setAttribute("aria-expanded", "true");
  dialog.addEventListener("close", () => opener.setAttribute("aria-expanded", "false"), { once: true });
}
$("open-settings").addEventListener("click", () =>
  openDialog($<HTMLDialogElement>("settings-dialog"), $("open-settings")),
);
$("open-about").addEventListener("click", () => openDialog($<HTMLDialogElement>("about-dialog"), $("open-about")));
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
/** Choosing the next game (the PLAY tab) or playing one. */
let phase: "setup" | "playing" = "setup";
let ready: Ready | null = null;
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
  for (const kind of [MARKERS.lastMove, MARKERS.lastMoveFrame, MARKERS.check, MARKERS.checkFrame]) {
    board.removeMarkers(kind);
  }
  const last = lastMoveAt(game.moves, ply);
  if (last) {
    for (const square of [last.from, last.to]) {
      board.addMarker(MARKERS.lastMove, square);
      board.addMarker(MARKERS.lastMoveFrame, square);
    }
  }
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
  $<HTMLButtonElement>("start").disabled = !ready;
  $("start").textContent = ready ? "Press start" : "Loading…";
  $("start-note").textContent = ready
    ? "The times per move are measured on this device."
    : "Start unlocks once the engine is ready.";
  const input$ = $<HTMLInputElement>("move-input");
  input$.disabled = !canMove;
  input$.placeholder = canMove ? "e.g. e4, Nf3, O-O" : "e4 · Nf3 · O-O";
  ($("move-form").querySelector("button") as HTMLButtonElement).disabled = !canMove;
  $("engine-meta").textContent = thinking ? "Thinking" : "Idle";
  $("move-label").textContent = over ? "Last move" : "This move";
  announceOutcome();
}

/** The game-over dialog, once per game. */
let announced: Game | null = null;
function announceOutcome(): void {
  const outcome = game.outcome;
  if (outcome === null || announced === game || !ready) return;
  announced = game;
  const { title, detail } = outcomeMessage(outcome, game.player);
  const dialog = $<HTMLDialogElement>("game-over");
  const draw = outcome.result === "1/2-1/2";
  const won = !draw && title === "You win";
  dialog.dataset.result = draw ? "draw" : won ? "win" : "loss";
  $("game-over-icon").setAttribute("href", draw ? "#i-chess" : won ? "#i-trophy" : "#i-robot-face");
  // A draw's reason is too long for the banner: "Draw" there, the reason underneath.
  $("game-over-title").textContent = draw ? "Draw" : title;
  $("game-over-detail").textContent = draw
    ? `${outcome.reason.charAt(0).toUpperCase()}${outcome.reason.slice(1)}. ${outcome.result}`
    : detail;
  const moves = Math.ceil(game.moves.length / 2);
  $("game-over-meta").textContent =
    `You played ${COLOUR_NAME[game.player]} · chessnet on ${presetLabel()} · ${moves} move${moves === 1 ? "" : "s"}`;
  $("rematch-note").textContent = `Rematch swaps colours: you play ${COLOUR_NAME[other(game.player)]}.`;
  if (!dialog.open) dialog.showModal();
}

const other = (color: Color): Color => (color === "w" ? "b" : "w");

function presetLabel(): string {
  if (preset === "custom") return `Custom ${simulationsFor("custom", rate, customValue())}`;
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
  $("result").hidden = outcome === null;
  if (outcome) $("result").textContent = `${outcome.result} · ${outcome.reason}`;
  $("moves-meta").textContent = `Move ${game.position.fullmoveNumber}`;
  $<HTMLButtonElement>("prev").disabled = current === 0;
  $<HTMLButtonElement>("next").disabled = !reviewing();
  $("review-note").textContent = reviewing()
    ? `Reviewing ${current} of ${game.moves.length}`
    : outcome
      ? "Final position"
      : "Live";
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
$("prev").addEventListener("click", () => review((viewPly ?? game.moves.length) - 1));
$("next").addEventListener("click", () => review((viewPly ?? game.moves.length) + 1));
$("move-list").addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft") review((viewPly ?? game.moves.length) - 1);
  else if (event.key === "ArrowRight") review((viewPly ?? game.moves.length) + 1);
  else return;
  event.preventDefault();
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

/** The bars above and below the board: who plays what, the engine's state, the captures. */
function renderBars(shown: Position): void {
  const engineSide = other(game.player);
  let state: string;
  if (!ready) state = rate === 0 && $("step-measure").dataset.state === "active" ? "Measuring" : "Loading";
  else if (phase === "setup") state = "Ready";
  else if (game.outcome) state = "Game over";
  else if (thinking) state = "Thinking";
  else state = "Waiting";
  $("engine-status").textContent = state;
  $("dots").hidden = !thinking;
  $("counter").hidden = !thinking || !running;
  $("opponent-sub").textContent = !ready
    ? "Booting"
    : phase === "setup"
      ? `Strength: ${presetLabel()}`
      : `${COLOUR_NAME[engineSide]} · ${presetLabel()}`;
  $("player-sub").textContent = COLOUR_NAME[phase === "setup" ? chosenColourPreview() : game.player];
  const taken = captures(piecesOf(shown), game.player);
  $("captured-wrap").hidden = phase === "setup" || !ready;
  const box = $("captured");
  box.replaceChildren(
    ...taken.byPlayer.map((piece) => {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("role", "img");
      svg.setAttribute(
        "aria-label",
        `${COLOUR_NAME[piece.charAt(0) as Color].toLowerCase()} ${PIECE_NAME[piece.charAt(1)]}`,
      );
      const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
      use.setAttribute("href", `${PIECES_SPRITE}#${piece}`);
      svg.append(use);
      return svg;
    }),
  );
  box.hidden = taken.byPlayer.length === 0;
  $("material").textContent = formatBalance(taken.balance);
  $("material").setAttribute("aria-label", `Material: ${taken.balance === 0 ? "level" : formatBalance(taken.balance)}`);
}
const PIECE_NAME: Record<string, string> = { q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn" };

/** The colour the PLAY tab has chosen (Random shows White until the game starts). */
function chosenColourPreview(): Color {
  const choice = document.querySelector<HTMLInputElement>("input[name=colour]:checked")?.value;
  return choice === "b" ? "b" : "w";
}

/** White's win, draw and loss chances from the latest search (null before one reports). */
let searchedChances: Wdl | null = null;

/**
 * The outcome card and the evaluation bar, from White's view: the chances are data (custom
 * properties, the ARIA value, the numbers); CSS draws them.
 */
function showChances(wdl: Wdl | null): void {
  const meter = document.querySelector(".eval") as HTMLElement;
  const card = document.querySelector(".outcome") as HTMLElement;
  meter.dataset.empty = card.dataset.empty = String(wdl === null);
  const [win, draw, loss] = wdl === null ? [0, 0, 0] : percentages(wdl);
  // The bars move in steps of one of their segments.
  const filled = segments([win, draw, loss]);
  root.style.setProperty("--white-chance", String((filled.white * 100) / SEGMENTS));
  root.style.setProperty("--draw-chance", String((filled.draw * 100) / SEGMENTS));
  meter.setAttribute("aria-valuenow", String(win));
  const label =
    wdl === null ? "White's chances: not measured yet" : `White wins ${win}%, draw ${draw}%, Black wins ${loss}%`;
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
        if (move.number) parts.push(`${move.number} `);
        if (i === 0) {
          const first = document.createElement("span");
          first.className = "first";
          first.textContent = move.san;
          parts.push(first);
        } else parts.push(move.san);
        parts.push(" ");
        return parts;
      }),
    );
  }
  const tiles = searchTiles(info);
  $("speed-num").textContent = tiles.speed;
  $("speed-unit").textContent = tiles.speedUnit;
  $("move-secs").textContent = tiles.seconds;
  $("move-detail").textContent = tiles.detail;
  const summary = searchSummary(info);
  $("speed").title = `Speed: ${summary.speed}. Positions the network evaluated per second: this device's speed.`;
  $("this-move").title = `This move: ${summary.move}.`;
  if (running) $("counter").textContent = `${info.playouts.toLocaleString("en")}/${running.toLocaleString("en")}`;
  board.removeArrows();
  const plan = info.pv[0];
  if (!final && settings.arrow && plan) board.addArrow(ENGINE_ARROW, plan.slice(0, 2), plan.slice(2, 4));
}

function clearInfo(): void {
  for (const id of ["pv", "speed-num", "move-secs"]) $(id).textContent = "–";
  $("move-detail").textContent = "";
  $("speed-unit").textContent = "positions/s (network)";
  searchedChances = null;
  showChances(null);
  board.removeArrows();
}

// --- strength ----------------------------------------------------------------------------

function normalSimulations(): number {
  return scaledSimulations(PRESETS[1] as (typeof PRESETS)[number], rate);
}

function customValue(): number {
  const value = Number($<HTMLInputElement>("custom").value);
  return Number.isFinite(value) ? value : 400;
}

function chosenSimulations(): number {
  return simulationsFor(preset, rate, customValue());
}

function goOptions(): GoOptions {
  const simulations = chosenSimulations();
  return simulations === 0 ? { policy: true } : { simulations };
}

function setPreset(choice: PresetId): void {
  preset = choice;
  storage?.setItem("chessnet.preset", preset);
  renderPresets();
  renderBars(game.position);
}

function presetTime(simulations: number): string {
  if (simulations === 0) return "<0.1 s";
  return rate > 0 ? shortSeconds(secondsPerMove(simulations, rate)) : "…";
}

function renderPresets(): void {
  const fieldset = $("presets");
  for (const label of fieldset.querySelectorAll("label")) label.remove();
  const best = rate > 0 ? recommendedPreset(rate) : null;
  const choices: { id: PresetId | "adaptive"; label: string; simulations: number; desc: string }[] = [
    ...PRESETS.map((p) => {
      const simulations = scaledSimulations(p, rate);
      return {
        id: p.id,
        label: p.label,
        simulations,
        desc:
          simulations === 0
            ? "Intuition only, no search"
            : rate > 0
              ? formatPlayouts(simulations)
              : `up to ${formatPlayouts(p.simulations)}`,
      };
    }),
    {
      id: "custom",
      label: "Custom",
      simulations: simulationsFor("custom", rate, customValue()),
      desc:
        preset === "custom" ? formatPlayouts(simulationsFor("custom", rate, customValue())) : "Pick a playout count…",
    },
    { id: "adaptive", label: "Adaptive", simulations: -1, desc: "Matches your level as you play" },
  ];
  for (const choice of choices) {
    const label = document.createElement("label");
    label.className = "preset";
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "preset";
    input.value = choice.id;
    const adaptive = choice.id === "adaptive";
    input.disabled = adaptive;
    input.checked = choice.id === preset;
    if (!adaptive) input.addEventListener("change", () => setPreset(choice.id as PresetId));
    const text = document.createElement("span");
    text.className = "preset-text";
    const name = document.createElement("span");
    name.className = "preset-name";
    const title = document.createElement("span");
    title.className = "label preset-title";
    title.textContent = choice.label;
    name.append(title);
    const seconds = choice.simulations > 0 && rate > 0 ? secondsPerMove(choice.simulations, rate) : 0;
    const tags: [string, string][] = [];
    if (choice.id === best) tags.push(["tag tag-best", "Best for this device"]);
    if (seconds > SLOW_SECONDS) tags.push(["tag", "Slow here"]);
    if (adaptive) tags.push(["tag", "Coming soon"]);
    for (const [cls, words] of tags) {
      const tag = document.createElement("span");
      tag.className = cls;
      tag.textContent = words;
      name.append(tag);
    }
    const desc = document.createElement("span");
    desc.className = "preset-desc";
    desc.textContent = choice.desc;
    text.append(name, desc);
    const right = document.createElement("span");
    right.className = "preset-right";
    const time = document.createElement("span");
    time.className = "time";
    time.textContent = adaptive ? "" : presetTime(choice.simulations);
    const meter = document.createElement("span");
    meter.className = "meter";
    meter.setAttribute("aria-hidden", "true");
    const lit = adaptive ? 0 : meterLevel(choice.simulations);
    for (let i = 1; i <= 5; i++) {
      const bar = document.createElement("i");
      if (i <= lit) bar.className = "on";
      meter.append(bar);
    }
    right.append(time, meter);
    label.append(input, text, right);
    fieldset.append(label);
  }
  $("custom-row").hidden = preset !== "custom";
  const custom = simulationsFor("custom", rate, customValue());
  $("custom-value").textContent = `${custom.toLocaleString("en")} · ${presetTime(custom)}`;
  $("hint").textContent = rate > 0 ? strengthHint(chosenSimulations(), normalSimulations()) : "";
  renderStrengthSelect();
  renderNextMove();
}

/** The GAME tab's strength chip: the same choice, open as a list. */
function renderStrengthSelect(): void {
  const select = $<HTMLSelectElement>("strength");
  select.replaceChildren(
    ...[
      ...PRESETS.map((p) => ({ id: p.id as PresetId, label: p.label, simulations: scaledSimulations(p, rate) })),
      {
        id: "custom" as PresetId,
        label: `Custom ${simulationsFor("custom", rate, customValue())}`,
        simulations: simulationsFor("custom", rate, customValue()),
      },
    ].map((choice) => {
      const option = document.createElement("option");
      option.value = choice.id;
      option.textContent = `${choice.label} · ${presetTime(choice.simulations)}`;
      option.selected = choice.id === preset;
      return option;
    }),
  );
}
$("strength").addEventListener("change", () => setPreset($<HTMLSelectElement>("strength").value as PresetId));

/** Confirms what chessnet's next move will search; a change applies from that move. */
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
$("custom").addEventListener("input", () => {
  storage?.setItem("chessnet.custom", String(simulationsFor("custom", rate, customValue())));
  renderPresets();
  renderBars(game.position);
});
$<HTMLInputElement>("custom").value = String(
  Math.min(CUSTOM_MAX, Number(storage?.getItem("chessnet.custom") ?? "400") || 400),
);
for (const input of document.querySelectorAll<HTMLInputElement>("input[name=colour]")) {
  input.addEventListener("change", () => renderBars(game.position));
}

// --- tabs --------------------------------------------------------------------------------

type Tab = "play" | "game";
function selectTab(tab: Tab, focus = false): void {
  for (const name of ["play", "game"] as const) {
    const button = $(`tab-${name}`);
    button.setAttribute("aria-selected", String(name === tab));
    button.tabIndex = name === tab ? 0 : -1;
    $(`panel-${name}`).hidden = name !== tab;
  }
  $("speed-note").hidden = tab !== "play";
  $("strength").hidden = tab !== "game";
  if (focus) $(`tab-${tab}`).focus();
}
$("tab-play").addEventListener("click", () => selectTab("play"));
$("tab-game").addEventListener("click", () => selectTab("game"));
for (const id of ["tab-play", "tab-game"]) {
  $(id).addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    selectTab(id === "tab-play" ? "game" : "play", true);
  });
}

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
  $("counter").textContent = running ? `0/${running.toLocaleString("en")}` : "";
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

/** Start a game: chessnet moves first when the player has Black. */
function newGame(player: Color, fen?: string): void {
  cancelSearch();
  game = new Game(player, fen);
  phase = "playing";
  viewPly = null;
  engine.newGame();
  void board.setOrientation(player);
  document.querySelector(".eval")?.setAttribute("data-flipped", String(player === "b"));
  $("pgn").hidden = true;
  clearInfo();
  const over = $<HTMLDialogElement>("game-over");
  if (over.open) over.close();
  selectTab("game");
  render(false);
  void engineMove();
}

/** Back to the PLAY tab to choose the next game. */
function setup(): void {
  cancelSearch();
  closeDrawer();
  const over = $<HTMLDialogElement>("game-over");
  if (over.open) over.close();
  phase = "setup";
  game = new Game(chosenColourPreview());
  viewPly = null;
  void board.setOrientation(game.player);
  document.querySelector(".eval")?.setAttribute("data-flipped", String(game.player === "b"));
  clearInfo();
  selectTab("play");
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
$("flip").addEventListener("click", () => {
  const next = board.getOrientation() === "w" ? "b" : "w";
  void board.setOrientation(next, true);
  document.querySelector(".eval")?.setAttribute("data-flipped", String(next === "b"));
});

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
    newGame(player, fen);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    fieldError(input, $("fen-error"), `Not a valid position: ${reason}. Check it and paste again.`);
    $("status").textContent = `Not a valid position: ${reason}`;
  }
});

function showPgn(): string {
  const text = toPgn(game, new Date(), location.origin);
  const area = $<HTMLTextAreaElement>("pgn");
  area.value = text;
  area.hidden = false;
  return text;
}
async function copyPgn(): Promise<void> {
  const text = showPgn();
  try {
    await navigator.clipboard.writeText(text);
    $("status").textContent = "The PGN is copied.";
    toast("PGN copied");
  } catch {
    $<HTMLTextAreaElement>("pgn").select();
    toast("Select the PGN below and copy it");
  }
}
$("copy-pgn").addEventListener("click", copyPgn);
$("game-over-copy").addEventListener("click", copyPgn);
$("download-pgn").addEventListener("click", () => {
  const text = showPgn();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "application/x-chess-pgn" }));
  link.download = `chessnet-${new Date().toISOString().slice(0, 10)}.pgn`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

// --- where it runs: the badge and "why?" -----------------------------------------------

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
  " On the processor the engine is about a sixth as fast as on a graphics card, so the strength presets search fewer playouts to keep each move to a few seconds.";

function deviceLabel(state: Ready): string {
  return state.provider === "webgpu"
    ? state.model === "fp32"
      ? "GPU, float32"
      : "GPU"
    : `CPU, ${state.threads} thread${state.threads > 1 ? "s" : ""}`;
}

function showDevice(state: Ready): void {
  const badge = $("device");
  const label = deviceLabel(state);
  $("device-text").textContent = label;
  $("device-icon").setAttribute("href", state.provider === "webgpu" ? "#i-zap" : "#i-cpu");
  badge.dataset.provider = state.provider;
  badge.setAttribute(
    "aria-label",
    `${label}: the network runs on the ${state.provider === "webgpu" ? "graphics card" : "processor"}. Why?`,
  );
  badge.hidden = false;
  $("checking").hidden = true;
  const top = $("device-top");
  top.textContent = state.provider === "webgpu" ? "GPU" : "CPU";
  top.dataset.provider = state.provider;
  top.hidden = false;
  $("why-heading").textContent = state.provider === "webgpu" ? "Why GPU mode?" : "Why CPU mode?";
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

function showWhy(open: boolean): void {
  const popover = $("why-dialog");
  if (open === !popover.hidden) return;
  popover.hidden = !open;
  $("device").setAttribute("aria-expanded", String(open));
  if (open) $<HTMLButtonElement>("why-close").focus();
  else $<HTMLButtonElement>("device").focus();
}
$("device").addEventListener("click", () => showWhy($("why-dialog").hidden !== false));
$("why-close").addEventListener("click", () => showWhy(false));
$("device-top").addEventListener("click", () => {
  $("device").scrollIntoView({ block: "center" });
  showWhy(true);
});
document.addEventListener("click", (event) => {
  const target = event.target as Node;
  if (
    !$("why-dialog").hidden &&
    !$("why-dialog").contains(target) &&
    !$("device").contains(target) &&
    !$("device-top").contains(target)
  ) {
    showWhy(false);
  }
});

// --- loading -----------------------------------------------------------------------------

function showProgress(fraction: number | null): void {
  const segments = [...$("loading-bar").children];
  const lit = fraction === null ? segments.length : Math.round(fraction * segments.length);
  segments.forEach((segment, i) => {
    segment.classList.toggle("on", i < lit);
  });
  $("loading-bar").dataset.busy = String(fraction === null);
  if (fraction === null) $("loading-bar").removeAttribute("aria-valuenow");
  else $("loading-bar").setAttribute("aria-valuenow", String(Math.round(fraction * 100)));
  $("loading-pct").textContent = fraction === null ? "" : `${Math.round(fraction * 100)}%`;
}

function step(name: "download" | "measure" | "ready", state: "todo" | "active" | "done"): void {
  $(`step-${name}`).dataset.state = state;
}

async function calibrate(state: Ready): Promise<number> {
  const key = calibrationKey(state.provider, MODELS[state.model ?? "fp16"].sha256, APP_VERSION);
  const cached = loadCalibration(storage, key);
  if (cached) return cached.rate;
  step("download", "done");
  step("measure", "active");
  $("loading-head").textContent = "Measuring your device…";
  $("loading-text").textContent =
    `Test searches on the ${state.provider === "webgpu" ? "GPU" : "CPU"} · a few seconds, once`;
  $("loading-note").textContent = "Sets the time-per-move estimates";
  $("speed-note").textContent = "Measuring speed…";
  showProgress(null);
  renderBars(game.position);
  engine.position(CALIBRATION_FEN);
  await engine.go({ simulations: MIN_SIMULATIONS }); // warm-up: the first calls compile
  const info = await engine.go({ movetime: 1.5 });
  engine.newGame();
  return saveCalibration(storage, key, info.playoutsPerSecond).rate;
}

async function start(): Promise<void> {
  selectTab("play");
  renderPresets();
  render(false);
  $("speed-note").textContent = "Measuring speed…";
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
      $("loading-text").textContent = `${(loaded / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`;
      $("step-download-text").textContent = `Download the engine · ${(total / 1e6).toFixed(1)} MB`;
      showProgress(loaded / total);
    },
  );
  performance.mark("chessnet-engine-ready");
  showDevice(state);
  rate = await calibrate(state);
  step("download", "done");
  step("measure", "done");
  step("ready", "done");
  performance.mark("chessnet-ready");
  ready = state;
  $("loading").hidden = true;
  $("speed-note").textContent = `Measured: ${Math.round(rate).toLocaleString("en")} playouts/s`;
  renderPresets();
  render(false);
}

start().catch((error: unknown) => {
  const loading = $("loading");
  loading.classList.add("error");
  $("loading-head").textContent = "The engine could not start";
  $("loading-text").textContent = error instanceof Error ? error.message : String(error);
  $("loading-pct").textContent = "";
  $("loading-note").textContent = "Reload the page to try again";
  $("loading-bar").hidden = true;
  $("checking").hidden = true;
  $("status").textContent = "The engine could not start.";
});
