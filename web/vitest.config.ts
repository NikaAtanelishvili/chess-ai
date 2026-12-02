import { defineConfig } from "vitest/config";

const full = { lines: 100, functions: 100, branches: 100, statements: 100 };

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    environment: "node",
    testTimeout: 300_000,
    coverage: {
      provider: "v8",
      include: ["src/core/**/*.ts"],
      reporter: ["text", "json-summary"],
      // The port is held to Python by the golden vectors: every line of the core (the
      // adapter, encoding, move index, values and rules) runs in the tests.
      thresholds: { "src/core/**/*.ts": full },
    },
  },
});
