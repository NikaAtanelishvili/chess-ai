/**
 * Strength presets, scaled to the device. The first visit measures playouts per second on
 * the provider in use; each preset then searches its nominal playouts, or fewer if this
 * device would take longer than the preset's time for a move. The measurement is kept per
 * provider, model and app version.
 */
export type PresetId = "instant" | "normal" | "strong" | "max" | "custom";

export interface Preset {
  readonly id: Exclude<PresetId, "custom">;
  readonly label: string;
  /** Playouts on a fast device; 0 = the policy-safe move, no search. */
  readonly simulations: number;
  /** The longest a move should take (seconds). */
  readonly seconds: number;
}

export const PRESETS: readonly Preset[] = [
  { id: "instant", label: "Instant", simulations: 0, seconds: 0 },
  { id: "normal", label: "Normal", simulations: 400, seconds: 1 },
  { id: "strong", label: "Strong", simulations: 800, seconds: 2 },
  { id: "max", label: "Max", simulations: 1600, seconds: 3 },
];

/** Fewer playouts than this barely search. */
export const MIN_SIMULATIONS = 32;

/** A Custom move takes at most about this long on the device (from its measured speed). */
export const MAX_CUSTOM_SECONDS = 30;
/**
 * Bytes of the worker's heap per playout of the search tree, rounded up from the most
 * `node --expose-gc bench/tree-memory.ts` measured (12.2 kB, in the widest position).
 */
export const TREE_BYTES_PER_PLAYOUT = 16 * 1024;
/**
 * The search tree's memory budget in the worker, well under what a phone gives a page (the
 * evaluation cache, about 19 MB at its bound, and the network's runtime come on top).
 */
export const TREE_MEMORY_BUDGET = 96 * 1024 * 1024;
/**
 * The most root visits the tree may hold (6144), from the budget. Every search stops there,
 * counting the visits reused from earlier moves, and Custom asks for no more.
 */
export const MAX_TREE_NODES = Math.floor(TREE_MEMORY_BUDGET / TREE_BYTES_PER_PLAYOUT);

/**
 * Custom's most playouts on a device that runs `rate` playouts per second: what fits in
 * about `MAX_CUSTOM_SECONDS` a move and in the tree's memory budget (never below the minimum).
 */
export function maxCustomSimulations(rate: number): number {
  const byTime = Math.floor(rate * MAX_CUSTOM_SECONDS);
  return Math.max(MIN_SIMULATIONS, Math.min(MAX_TREE_NODES, byTime));
}

/** A preset's playouts on a device that runs `rate` playouts per second. */
export function scaledSimulations(preset: Preset, rate: number): number {
  if (preset.simulations === 0) return 0;
  const affordable = Math.floor(rate * preset.seconds);
  return Math.max(MIN_SIMULATIONS, Math.min(preset.simulations, affordable));
}

/** The playouts per move a choice gives the engine (0 = the policy-safe move, no search). */
export function simulationsFor(choice: PresetId, rate: number, custom: number): number {
  if (choice === "custom") return Math.max(MIN_SIMULATIONS, Math.min(maxCustomSimulations(rate), Math.round(custom)));
  const preset = PRESETS.find((p) => p.id === choice);
  if (preset === undefined) throw new RangeError(`unknown preset ${choice}`);
  return scaledSimulations(preset, rate);
}

/** "400 playouts", "1 playout", "no search". */
export function formatPlayouts(simulations: number): string {
  if (simulations === 0) return "no search";
  return `${simulations.toLocaleString("en")} playout${simulations === 1 ? "" : "s"}`;
}

/** Fewer network evaluations than this in a move make its speed noise. */
export const MIN_EVALUATED_FOR_SPEED = 16;

/**
 * The engine panel's two lines for a search: the network's speed (positions it evaluated
 * per second; cache hits and finished games excluded, so it measures this device), and
 * what this move did.
 */
export function searchSummary(info: {
  playouts: number;
  evaluated: number;
  seconds: number;
  evaluatedPerSecond: number;
}): { speed: string; move: string } {
  if (info.playouts === 0) {
    return { speed: "–", move: `no search: the network's first choice, in ${formatTime(info.seconds)}` };
  }
  const reused = info.playouts - info.evaluated;
  const move =
    `${formatPlayouts(info.playouts)} in ${formatTime(info.seconds)}` +
    (reused > 0 ? ` (${reused.toLocaleString("en")} without the network: seen before, or game over)` : "");
  const speed =
    info.evaluated >= MIN_EVALUATED_FOR_SPEED
      ? `${Math.round(info.evaluatedPerSecond).toLocaleString("en")} positions/s on the network`
      : "– (too few new positions this move to measure)";
  return { speed, move };
}

function formatTime(seconds: number): string {
  return seconds < 0.1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(1)} s`;
}

/** The expected seconds per move for `simulations` playouts. */
export function secondsPerMove(simulations: number, rate: number): number {
  return simulations === 0 ? 0 : simulations / rate;
}

/** "about 0.8 s", "about 3 s", "instant". */
export function formatSeconds(seconds: number): string {
  if (seconds === 0) return "instant";
  if (seconds < 0.1) return "under 0.1 s";
  return `about ${seconds < 10 ? seconds.toFixed(1).replace(/\.0$/, "") : Math.round(seconds)} s`;
}

/**
 * How a choice compares with Normal on this device, in thinking rather than rating: the
 * app shows no Elo.
 */
export function strengthHint(simulations: number, normal: number): string {
  if (simulations === 0) return "Plays its first instinct: the network's best move, with no search.";
  const ratio = simulations / normal;
  if (Math.abs(ratio - 1) < 0.15) return "Searches before each move: a solid opponent.";
  if (ratio < 1) return `Thinks about ${formatRatio(1 / ratio)} less than Normal: weaker.`;
  return `Thinks about ${formatRatio(ratio)} as much as Normal: stronger, and slower.`;
}

function formatRatio(ratio: number): string {
  return `${ratio < 10 ? ratio.toFixed(1).replace(/\.0$/, "") : Math.round(ratio)}×`;
}

export interface Calibration {
  readonly rate: number;
  readonly measuredAt: string;
}

/** The storage key of a measurement: per provider, model file and app version. */
export function calibrationKey(provider: string, modelSha256: string, appVersion: string): string {
  return `chessnet.calibration.${provider}.${modelSha256.slice(0, 16)}.${appVersion}`;
}

export function loadCalibration(storage: Pick<Storage, "getItem"> | undefined, key: string): Calibration | null {
  try {
    const parsed = JSON.parse(storage?.getItem(key) ?? "null") as Calibration | null;
    return parsed && Number.isFinite(parsed.rate) && parsed.rate > 0 ? parsed : null;
  } catch {
    return null;
  }
}

export function saveCalibration(storage: Pick<Storage, "setItem"> | undefined, key: string, rate: number): Calibration {
  const calibration = { rate, measuredAt: new Date().toISOString() };
  try {
    storage?.setItem(key, JSON.stringify(calibration));
  } catch {
    // Storage can be full or disabled: measure again next time.
  }
  return calibration;
}

/** A middlegame position whose search speed stands for a game's. */
export const CALIBRATION_FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 8";

/**
 * The engine card's two tiles for a search: the network's speed (as in `searchSummary`)
 * and this move's time, playouts and playouts answered without the network ("from
 * memory": positions seen before, or finished games).
 */
export function searchTiles(info: {
  playouts: number;
  evaluated: number;
  seconds: number;
  evaluatedPerSecond: number;
}): {
  speed: string;
  speedUnit: string;
  seconds: string;
  detail: string;
} {
  const seconds = formatTime(info.seconds);
  if (info.playouts === 0) {
    return { speed: "–", speedUnit: "no search this move", seconds, detail: "no search: the network's first choice" };
  }
  const measured = info.evaluated >= MIN_EVALUATED_FOR_SPEED;
  return {
    speed: measured ? Math.round(info.evaluatedPerSecond).toLocaleString("en") : "–",
    speedUnit: measured ? "positions/s (network)" : "too few new positions to measure",
    seconds,
    detail: `${formatPlayouts(info.playouts)} · ${(info.playouts - info.evaluated).toLocaleString("en")} from memory`,
  };
}

/** "~1.4 s", "<0.1 s", "instant": a preset's time per move, short. */
export function shortSeconds(seconds: number): string {
  if (seconds === 0) return "instant";
  if (seconds < 0.1) return "<0.1 s";
  return `~${seconds < 10 ? seconds.toFixed(1).replace(/\.0$/, "") : Math.round(seconds)} s`;
}

/** A move that takes longer than this is marked "slow here". */
export const SLOW_SECONDS = 5;

/** The strength meter's lit bars (of 5) for a number of playouts. */
export function meterLevel(simulations: number): number {
  if (simulations === 0) return 1;
  if (simulations < 200) return 2;
  if (simulations < 600) return 3;
  if (simulations < 1200) return 4;
  return 5;
}
