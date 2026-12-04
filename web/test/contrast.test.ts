/**
 * WCAG AA contrast for every text colour the stylesheets put on a fill, in both themes:
 * 4.5:1 for text (the app has no text large enough for the 3:1 allowance to matter
 * everywhere), from the values in styles/tokens.css.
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

function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16) / 255);
  const linear = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * linear(r as number) + 0.7152 * linear(g as number) + 0.0722 * linear(b as number);
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
}

/** [text, fill, where] */
const PAIRS: [string, string, string][] = [
  ["--ink", "--paper", "page text, the move list, fields"],
  ["--ink", "--console", "cards"],
  ["--ink", "--console-hi", "chips, the theme switch, hovers"],
  ["--ink-muted", "--paper", "placeholders, move numbers"],
  ["--ink-muted", "--console", "notes in cards"],
  ["--ink", "--highlight-tint", "the chosen preset"],
  ["--on-dark", "--teal", "the sidebar, neutral headers"],
  ["--on-dark", "--teal-deep", "the sidebar's theme switch"],
  ["--teal-ink-muted", "--teal", "sidebar headings"],
  ["--teal-ink-muted", "--screen", "the loading screen's note"],
  ["--on-dark", "--berry", "the engine's bar and header"],
  ["--on-light", "--highlight", "your bar, selected tab, current move"],
  ["--on-light", "--sky", "the Moves header, the GPU badge"],
  ["--primary-ink", "--primary", "primary buttons"],
  ["--on-dark", "--accent", "Resign"],
  ["--tab-off-ink", "--tab-off", "the other tab"],
  ["--info", "--sky-tint", "the speed tile"],
  ["--berry-ink", "--berry-tint", "the move tile"],
  ["--berry-ink", "--paper", "ratings"],
  ["--info", "--console-hi", "the why? link"],
  ["--info", "--paper", "links on the About page"],
  ["--lcd", "--screen", "the loading screen, the counter"],
  ["--on-light", "--board-light", "coordinates on light squares"],
  ["--on-dark", "--board-dark", "coordinates on dark squares"],
];

describe.each([
  ["light", light],
  ["dark", dark],
])("%s theme", (_, theme) => {
  test.each(PAIRS)("%s on %s (%s) meets AA", (text, fill) => {
    const ratio = contrast(theme[text] as string, theme[fill] as string);
    expect(ratio, `${text} on ${fill}: ${ratio.toFixed(2)}:1`).toBeGreaterThanOrEqual(4.5);
  });
});
