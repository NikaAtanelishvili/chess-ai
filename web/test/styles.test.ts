/**
 * Styling stays apart from logic: every colour, font and size is a token in
 * styles/tokens.css, the other stylesheets only use tokens, and no TypeScript sets a style
 * (theme.ts names the board's class and assets; main.ts hands the bars their values as
 * custom properties). A restyle then changes tokens.css and theme.ts only.
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";

const STYLES = join(import.meta.dirname, "../src/app/styles");
const APP = join(import.meta.dirname, "../src/app");
const read = (path: string) => readFileSync(path, "utf8").replace(/\/\*[\s\S]*?\*\//g, "");

const COLOUR = /#[0-9a-f]{3,8}\b|\b(?:rgba?|hsla?|oklch|lab|lch)\(/i;
// Lengths a design would choose; 1px (visually hidden) and -999px (skip link) are mechanics.
const LENGTH = /(?<![\w-])(?!1px\b)(?!-999px\b)-?\d*\.?\d+(?:px|rem|em|vw|vh|ch|s|ms)\b/;
/**
 * The custom properties main.ts may set: the bars' data (White's win and draw chances; the
 * search's and the download's progress, in percent).
 */
const BAR_DATA = ["--white-chance", "--draw-chance", "--progress"];

describe("styles", () => {
  const sheets = readdirSync(STYLES).filter((f) => f.endsWith(".css") && f !== "tokens.css");

  test.each(sheets)("%s takes colours, fonts and sizes from the tokens only", (file) => {
    const lines = read(join(STYLES, file))
      .split("\n")
      .filter((line) => !line.trim().startsWith("@media") && !line.trim().startsWith("@import"));
    for (const line of lines) {
      // calc(… * 1%), calc(… * 1em) and calc(100vh - …) scale a token; the literal unit is not a value.
      const value = line.replace(/\* 1%|\* 1em|100vh/g, "");
      expect(value, `${file}: ${line.trim()}`).not.toMatch(COLOUR);
      expect(value, `${file}: ${line.trim()}`).not.toMatch(LENGTH);
      if (/^\s*font(-family)?:/.test(value)) expect(value).toMatch(/var\(|inherit/);
    }
  });

  test("every token used is defined", () => {
    // The tokens, and properties a sheet derives from them for one component (the board's
    // size from the window, a bar's stops from its data).
    const defined = new Set(
      [...readdirSync(STYLES).filter((f) => f.endsWith(".css"))].flatMap((file) =>
        [...read(join(STYLES, file)).matchAll(/(--[\w-]+):/g)].map((m) => m[1]),
      ),
    );
    for (const data of BAR_DATA) defined.add(data); // the bars' data, set by main.ts
    for (const file of sheets) {
      for (const [, name] of read(join(STYLES, file)).matchAll(/var\((--[\w-]+)\)/g)) expect(defined).toContain(name);
    }
  });

  test.each(readdirSync(APP).filter((f) => f.endsWith(".ts") && !f.endsWith(".d.ts")))("%s sets no style", (file) => {
    const source = readFileSync(join(APP, file), "utf8");
    const styleWrites = [...source.matchAll(/\.style\.(\w+)/g)].map((m) => m[1]);
    expect(styleWrites.every((name) => name === "setProperty")).toBe(true);
    for (const [, name] of source.matchAll(/setProperty\("([^"]+)"/g)) expect(BAR_DATA).toContain(name);
    expect(source).not.toMatch(COLOUR);
  });
});
