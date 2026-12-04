/**
 * The app: the board, the controls and the panels around a `Game`, with the engine in a
 * Web Worker. The player moves by dragging, clicking, the keyboard (on the board, or typed
 * in the move box); the engine answers with the chosen strength, scaled to this device by a
 * measurement on the first visit.
 */
import "./styles/index.css";
import { Chessboard, INPUT_EVENT_TYPE, type MoveInputEvent } from "cm-chessboard";
import { Accessibility } from "cm-chessboard/src/extensions/accessibility/Accessibility.js";
import { MARKER_TYPE, Markers } from "cm-chessboard/src/extensions/markers/Markers.js";
import { PromotionDialog } from "cm-chessboard/src/extensions/promotion-dialog/PromotionDialog.js";
import { squareName } from "../core/chess.ts";
import { EngineClient } from "../engine/client.ts";
import type { GoOptions, SearchInfo } from "../engine/engine.ts";
import type { Ready } from "../engine/protocol.ts";
import { MODELS } from "../models.ts";
import { markFramed } from "./framed.ts";
import { type Color, Game, outcomeMessage } from "./game.ts";
import { toPgn } from "./pgn.ts";
import {
  CALIBRATION_FEN,
  calibrationKey,
  formatPlayouts,
  formatSeconds,
  loadCalibration,
  MIN_SIMULATIONS,
  PRESETS,
  type PresetId,
  saveCalibration,
  scaledSimulations,
  searchSummary,
  secondsPerMove,
  simulationsFor,
  strengthHint,
} from "./strength.ts";
import { BOARD_STYLE, MARKERS_SPRITE } from "./theme.ts";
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

// --- theme -------------------------------------------------------------------------------

const root = document.documentElement;
const savedTheme = storage?.getItem("chessnet.theme");
if (savedTheme === "light" || savedTheme === "dark") root.dataset.theme = savedTheme;
$("theme").addEventListener("click", () => {
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : window.matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  storage?.setItem("chessnet.theme", root.dataset.theme);
});

// --- state -------------------------------------------------------------------------------

let game = new Game("w");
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

// --- board -------------------------------------------------------------------------------

const board = new Chessboard($("board"), {
  position: game.position.fen(),
  orientation: "w",
  assetsUrl: "",
  style: BOARD_STYLE,
  extensions: [
    { class: Markers, props: { sprite: MARKERS_SPRITE, autoMarkers: MARKER_TYPE.frame } },
    { class: PromotionDialog },
    {
      class: Accessibility,
      props: { keyboardMoveInput: true, movePieceForm: false, boardAsTable: false, piecesAsList: false },
    },
  ],
});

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

function render(animated = true): void {
  void board.setPosition(game.position.fen(), animated);
  board.removeMarkers(MARKER_TYPE.square);
  const last = game.position.moves.at(-1);
  if (last) {
    board.addMarker(MARKER_TYPE.square, squareName(last.from));
    board.addMarker(MARKER_TYPE.square, squareName(last.to));
  }
  // Move input for the player's colour only (which changes with a new game).
  const input = ready && game.playerToMove && !thinking ? game.player : null;
  if (input !== inputColour) {
    if (inputColour !== null) board.disableMoveInput();
    if (input !== null) board.enableMoveInput(onBoardInput, input);
    inputColour = input;
  }
  renderMoves();
  renderStatus();
  renderNextMove();
  const busy = !ready;
  $<HTMLButtonElement>("undo").disabled = busy || game.outcome?.reason === "resignation" || game.moves.length === 0;
  $<HTMLButtonElement>("resign").disabled = busy || game.outcome !== null;
  $<HTMLButtonElement>("new-game").disabled = busy;
  $<HTMLInputElement>("move-input").disabled = busy || !game.playerToMove || thinking;
  announceOutcome();
}

/** The game-over dialog, once per game. */
let announced: Game | null = null;
function announceOutcome(): void {
  const outcome = game.outcome;
  if (outcome === null || announced === game || !ready) return;
  announced = game;
  const { title, detail } = outcomeMessage(outcome, game.player);
  $("game-over-title").textContent = title;
  $("game-over-detail").textContent = detail;
  const dialog = $<HTMLDialogElement>("game-over");
  if (!dialog.open) dialog.showModal();
}
$("rematch").addEventListener("click", () => newGame(game.player, game.startFen));
$("game-over-new").addEventListener("click", () => $("new-game").click());

function renderMoves(): void {
  const list = $("moves");
  list.replaceChildren();
  const fields = game.startFen.split(" ");
  let number = Number(fields[5] ?? 1);
  let cells: string[] = fields[1] === "b" ? ["…"] : [];
  const flush = () => {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.className = "number";
    label.textContent = `${number}.`;
    item.append(label);
    for (const text of [cells[0] ?? "", cells[1] ?? ""]) {
      const cell = document.createElement("span");
      cell.textContent = text;
      item.append(cell);
    }
    list.append(item);
    number++;
    cells = [];
  };
  for (const san of game.sanMoves) {
    cells.push(san);
    if (cells.length === 2) flush();
  }
  if (cells.length > 0) flush();
  list.scrollTop = list.scrollHeight;
}

function renderStatus(): void {
  const outcome = game.outcome;
  let text: string;
  if (!ready) text = "Loading…";
  else if (outcome) {
    const { title, detail } = outcomeMessage(outcome, game.player);
    text = `${title}. ${detail}`;
  } else if (thinking) text = "chessnet is thinking…";
  else if (game.playerToMove) text = game.position.isCheck() ? "Your move: check!" : "Your move.";
  else text = "";
  $("status").textContent = text;
}

/** The evaluation bar: the chance is data (a custom property and the ARIA value); CSS draws it. */
function showChance(chance: number): void {
  const meter = document.querySelector(".eval") as HTMLElement;
  meter.style.setProperty("--white-chance", String(chance));
  meter.setAttribute("aria-valuenow", String(chance));
}

function showInfo(info: SearchInfo, engineSide: Color): void {
  const white = engineSide === "w" ? info.value : -info.value;
  const chance = Math.round(((white + 1) / 2) * 100);
  $("evaluation").textContent = `${white >= 0 ? "+" : ""}${white.toFixed(2)} (White's chances ${chance}%)`;
  showChance(chance);
  $("pv").textContent = info.pvSan.join(" ") || "–";
  const summary = searchSummary(info);
  $("speed").textContent = summary.speed;
  $("this-move").textContent = summary.move;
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

function renderPresets(): void {
  const fieldset = $("presets");
  fieldset.querySelectorAll("label").forEach((label) => {
    label.remove();
  });
  const choices: { id: PresetId; label: string; simulations: number }[] = [
    ...PRESETS.map((p) => ({ id: p.id, label: p.label, simulations: scaledSimulations(p, rate) })),
    { id: "custom", label: "Custom", simulations: simulationsFor("custom", rate, customValue()) },
  ];
  for (const choice of choices) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "preset";
    input.value = choice.id;
    input.checked = choice.id === preset;
    input.addEventListener("change", () => {
      preset = choice.id;
      storage?.setItem("chessnet.preset", preset);
      renderPresets();
    });
    const name = document.createElement("span");
    name.append(input, choice.label);
    const time = document.createElement("span");
    time.className = "time";
    time.textContent =
      choice.simulations === 0
        ? "no search, instant"
        : rate > 0
          ? `${formatPlayouts(choice.simulations)}, ${formatSeconds(secondsPerMove(choice.simulations, rate))}`
          : "";
    label.append(name, time);
    fieldset.append(label);
  }
  $("custom-row").hidden = preset !== "custom";
  $("hint").textContent = rate > 0 ? strengthHint(chosenSimulations(), normalSimulations()) : "";
  renderNextMove();
}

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
});
$<HTMLInputElement>("custom").value = storage?.getItem("chessnet.custom") ?? "400";

// --- engine ------------------------------------------------------------------------------

const engine = new EngineClient(new Worker(new URL("../engine/worker.ts", import.meta.url), { type: "module" }));
engine.onError = (message) => {
  $("status").textContent = `Engine error: ${message}`;
};

async function engineMove(): Promise<void> {
  if (!ready || !game.engineToMove) return;
  const mine = ++generation;
  const side = game.turn;
  await search?.catch(() => undefined); // a stopped search still has to answer first
  if (mine !== generation) return;
  thinking = true;
  const options = goOptions();
  running = options.simulations ?? 0;
  render(false);
  engine.position(game.startFen, game.moves);
  const answer = engine.go(options, (info) => {
    if (mine === generation) showInfo(info, side);
  });
  search = answer;
  try {
    const info = await answer;
    if (mine !== generation) return;
    showInfo(info, side);
    thinking = false;
    game.play(info.move);
  } catch (error) {
    if (mine === generation) $("status").textContent = `Engine error: ${error}`;
  } finally {
    if (mine === generation) {
      thinking = false;
      running = null;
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
}

function playerMove(uci: string): void {
  if (!game.playerToMove || thinking) return;
  if (game.play(uci) === undefined) return;
  render();
  void engineMove();
}

function newGame(player: Color, fen?: string): void {
  cancelSearch();
  game = new Game(player, fen);
  engine.newGame();
  void board.setOrientation(player);
  document.querySelector(".eval")?.setAttribute("data-flipped", String(player === "b"));
  $("pgn").hidden = true;
  $("evaluation").textContent = "–";
  $("pv").textContent = "–";
  $("speed").textContent = "–";
  $("this-move").textContent = "–";
  const over = $<HTMLDialogElement>("game-over");
  if (over.open) over.close();
  showChance(50);
  render(false);
  void engineMove();
}

// --- controls ----------------------------------------------------------------------------

$("new-game").addEventListener("click", () => {
  const choice = $<HTMLSelectElement>("colour").value;
  newGame(choice === "random" ? (Math.random() < 0.5 ? "w" : "b") : (choice as Color));
});
$("undo").addEventListener("click", () => {
  cancelSearch();
  game.undo();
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
$("move-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const input = $<HTMLInputElement>("move-input");
  const text = input.value.trim().replace(/[+#!?]+$/, "");
  const position = game.position;
  const move = position
    .legalMoves()
    .find((m) => m.uci === text.toLowerCase() || position.san(m).replace(/[+#]$/, "") === text);
  if (move === undefined) {
    $("status").textContent = `"${input.value}" is not a legal move here.`;
    return;
  }
  input.value = "";
  playerMove(move.uci);
});
$("fen-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const fen = $<HTMLInputElement>("fen").value.trim();
  if (!fen) return;
  try {
    const player = game.player;
    new Game(player, fen); // validates
    newGame(player, fen);
  } catch (error) {
    $("status").textContent = `Not a valid position: ${error instanceof Error ? error.message : error}`;
  }
});

function showPgn(): string {
  const text = toPgn(game, new Date(), location.origin);
  const area = $<HTMLTextAreaElement>("pgn");
  area.value = text;
  area.hidden = false;
  return text;
}
$("copy-pgn").addEventListener("click", async () => {
  const text = showPgn();
  try {
    await navigator.clipboard.writeText(text);
    $("status").textContent = "The PGN is copied.";
  } catch {
    $<HTMLTextAreaElement>("pgn").select();
  }
});
$("download-pgn").addEventListener("click", () => {
  const text = showPgn();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "application/x-chess-pgn" }));
  link.download = `chessnet-${new Date().toISOString().slice(0, 10)}.pgn`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

// --- start -------------------------------------------------------------------------------

const WHY: Record<string, string> = {
  webgpu: "This browser runs the network on the graphics card (WebGPU).",
  "no-webgpu": "This browser has no WebGPU, so the network runs on the processor.",
  "no-adapter":
    "This browser knows WebGPU but offered no hardware graphics adapter (it is often switched off or blocked for " +
    "this graphics card, or only a slow software renderer is available), so the network runs on the processor.",
  "webgpu-failed": "WebGPU could not start the network on this graphics card, so it runs on the processor.",
  requested: "The processor was chosen for this page (provider=wasm in the address).",
  "no-shader-f16":
    "This graphics card runs WebGPU but not half-precision shaders, so it runs the full-precision (float32) " +
    "network on the graphics card: the released weights themselves, a larger download.",
};

function showDevice(state: Ready): void {
  const badge = $("device");
  badge.textContent =
    state.provider === "webgpu"
      ? state.model === "fp32"
        ? "GPU, float32"
        : "GPU"
      : `CPU, ${state.threads} thread${state.threads > 1 ? "s" : ""}`;
  badge.dataset.provider = state.provider;
  badge.title =
    state.provider === "webgpu" ? "The network runs on the graphics card" : "The network runs on the processor";
  badge.hidden = false;
  $("why").hidden = false;
  $("why-text").textContent = WHY[state.reason ?? state.provider] ?? "";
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
$("why").addEventListener("click", () => $<HTMLDialogElement>("why-dialog").showModal());

async function calibrate(state: Ready): Promise<number> {
  const key = calibrationKey(state.provider, MODELS[state.model ?? "fp16"].sha256, APP_VERSION);
  const cached = loadCalibration(storage, key);
  if (cached) return cached.rate;
  $("loading-text").textContent = "Measuring this device's speed (a few seconds, once)…";
  $<HTMLProgressElement>("loading-bar").removeAttribute("value");
  engine.position(CALIBRATION_FEN);
  await engine.go({ simulations: MIN_SIMULATIONS }); // warm-up: the first calls compile
  const info = await engine.go({ movetime: 1.5 });
  engine.newGame();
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
      $("loading-text").textContent =
        `Downloading the engine: ${(loaded / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB`;
      $<HTMLProgressElement>("loading-bar").value = loaded / total;
    },
  );
  performance.mark("chessnet-engine-ready");
  showDevice(state);
  rate = await calibrate(state);
  performance.mark("chessnet-ready");
  ready = state;
  $("loading").hidden = true;
  renderPresets();
  render(false);
  void engineMove();
}

start().catch((error: unknown) => {
  const loading = $("loading");
  loading.classList.add("error");
  $("loading-text").textContent = `The engine could not start: ${error instanceof Error ? error.message : error}`;
  $("loading-bar").hidden = true;
  $("status").textContent = "The engine could not start.";
});
