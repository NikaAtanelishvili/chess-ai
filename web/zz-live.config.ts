import { defineConfig } from "@playwright/test";

export default defineConfig({ testDir: ".", testMatch: "zz-live.spec.ts", timeout: 600_000, workers: 1, reporter: "line" });
