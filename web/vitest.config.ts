import { defineConfig } from "vitest/config";

const full = { lines: 100, functions: 100, branches: 100, statements: 100 };

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    environment: "node",
    testTimeout: 300_000,
    coverage: {
      provider: "v8",
      include: [
        "src/core/**/*.ts",
        "src/engine/**/*.ts",
        "src/app/game.ts",
        "src/app/pgn.ts",
        "src/app/strength.ts",
        "src/app/framed.ts",
        "src/app/captured.ts",
        "src/app/line.ts",
        "src/app/review.ts",
        "src/app/outcome.ts",
        "src/app/view.ts",
      ],
      // The worker's entry point only wires the handler to the worker (end-to-end tests).
      exclude: ["src/engine/worker.ts"],
      reporter: ["text", "json-summary"],
      // The port is held to Python by the golden vectors: every line of the core (the
      // adapter, encoding, move index, values and rules) runs in the tests.
      // The engine's code is held to the same bar; its browser-only parts are marked.
      // The app's page is tested end to end (e2e/); its logic here, fully.
      thresholds: { "src/core/**/*.ts": full, "src/engine/**/*.ts": full, "src/app/**/*.ts": full },
    },
  },
});
