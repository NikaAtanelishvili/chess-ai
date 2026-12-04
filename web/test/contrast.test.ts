/**
 * WCAG AA contrast, from the values in styles/tokens.css, in both themes: 4.5:1 for every
 * text colour the stylesheets put on a fill, 3:1 for the focus ring and the marks that carry
 * meaning, and the engine's arrow readable on both square colours.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";

const css = readFileSync(join(import.meta.dirname, "../src/app/styles/tokens.css"), "utf8").replace(
  /\/\*[\s\S]*?\*\//g,
  "",
);

function block(selector: string): Record<string, string> {
  const start = css.indexOf(selector);
  const body = css.slice(css.indexOf("{", start) + 1, css.indexOf("}", start));
  return Object.fromEntries([...body.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], (m[2] ?? "").trim()]));
}

const light = block(':root,\n[data-theme="light"]');
const dark = { ...light, ...block('[data-theme="dark"] {') };

type Rgb = [number, number, number];

/** A colour as sRGB channels in 0..1 and its alpha: "#RRGGBB" or "rgba(r, g, b, a)". */
function parse(value: string): { rgb: Rgb; alpha: number } {
  if (value.startsWith("#")) {
    return { rgb: [1, 3, 5].map((i) => Number.parseInt(value.slice(i, i + 2), 16) / 255) as Rgb, alpha: 1 };
  }
  const [r, g, b, a] = (value.match(/[\d.]+/g) ?? []).map(Number) as [number, number, number, number];
  return { rgb: [r / 255, g / 255, b / 255], alpha: a ?? 1 };
}

/** `top` painted over the opaque `under`. */
function over(top: string, under: string): Rgb {
  const { rgb, alpha } = parse(top);
  const base = parse(under).rgb;
  return rgb.map((c, i) => alpha * c + (1 - alpha) * (base[i] as number)) as Rgb;
}

function luminance([r, g, b]: Rgb): number {
  const linear = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
}

function contrast(a: Rgb, b: Rgb): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
}

/** [text, fill, where]: 4.5:1. */
const TEXT: [string, string, string][] = [
  ["--text", "--bg", "page text, the move list, the player bars"],
  ["--text", "--surface", "popovers, dialogs, fields, buttons"],
  ["--text", "--surface-2", "hovered rows, the segmented controls' track"],
  ["--text-2", "--bg", "section labels, coordinates, move numbers, the engine's state"],
  ["--text-2", "--surface", "placeholders, the strength list's times, notes in dialogs"],
  ["--text-2", "--surface-2", "muted text on a hovered row"],
  ["--accent-ink", "--accent", "primary buttons"],
  ["--accent-ink", "--accent-hover", "a hovered primary button"],
  ["--accent-text", "--accent-soft", "the chosen strength's time, the current move"],
  ["--text", "--accent-soft", "the chosen strength's name"],
  ["--text-2", "--accent-soft", "the chosen strength's recommendation"],
  ["--accent-text", "--surface", "the chosen segment, links in dialogs"],
  ["--accent-text", "--bg", "links on the About page"],
  ["--engine-text", "--engine-tint", "the expected line's first move"],
];

/** [mark, fill, where]: 3:1 (WCAG 1.4.11, non-text contrast). */
const MARKS: [string, string, string][] = [
  ["--focus", "--bg", "the focus ring on the page"],
  ["--focus", "--surface", "the focus ring in popovers and dialogs"],
  ["--accent", "--surface", "the chosen segment's ring, a toggle that is on, the chosen option's dot"],
  ["--accent", "--surface-2", "the chosen segment's ring on its track"],
  ["--engine", "--bg", "chessnet's marker and its search progress"],
];

describe.each([
  ["light", light],
  ["dark", dark],
])("%s theme", (_, theme) => {
  const colour = (name: string) => parse(theme[name] as string).rgb;

  test.each(TEXT)("text %s on %s (%s) meets AA", (text, fill) => {
    const ratio = contrast(colour(text), colour(fill));
    expect(ratio, `${text} on ${fill}: ${ratio.toFixed(2)}:1`).toBeGreaterThanOrEqual(4.5);
  });

  test.each(MARKS)("mark %s on %s (%s) has 3:1", (mark, fill) => {
    const ratio = contrast(colour(mark), colour(fill));
    expect(ratio, `${mark} on ${fill}: ${ratio.toFixed(2)}:1`).toBeGreaterThanOrEqual(3);
  });

  // The arrow sits on a halo: the teal must stand out from the halo, and the arrow with its
  // halo from the square (the teal itself on light squares, the halo on dark ones).
  test.each(["--board-light", "--board-dark"])("the engine's arrow reads on %s", (square) => {
    const halo = over(theme["--arrow-halo"] as string, theme[square] as string);
    const arrow = colour("--arrow");
    const onSquare = Math.max(contrast(arrow, colour(square)), contrast(halo, colour(square)));
    expect(contrast(arrow, halo), "arrow on its halo").toBeGreaterThanOrEqual(3);
    expect(onSquare, "arrow and halo on the square").toBeGreaterThanOrEqual(3);
  });
});
