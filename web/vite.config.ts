import { mkdirSync, writeFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import { resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";

// Multithreaded WebAssembly needs a cross-origin isolated page.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

/** POST /__bench-results saves a run of the speed test (a page opened by hand) in bench/results/. */
function benchResults(): Plugin {
  const save = (request: IncomingMessage, response: ServerResponse, next: () => void) => {
    if (request.url !== "/__bench-results" || request.method !== "POST") return next();
    let body = "";
    request.on("data", (chunk) => (body += chunk));
    request.on("end", () => {
      const folder = resolve(import.meta.dirname, "bench", "results");
      mkdirSync(folder, { recursive: true });
      writeFileSync(resolve(folder, `manual-${Date.now()}.json`), body);
      response.end("saved");
    });
  };
  return {
    name: "bench-results",
    configureServer: (server) => void server.middlewares.use(save),
    configurePreviewServer: (server) => void server.middlewares.use(save),
  };
}

export default defineConfig({
  server: { headers: isolation },
  preview: { headers: isolation },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
  // The engine's worker loads ONNX Runtime's bundles on demand, which needs module workers.
  worker: { format: "es" },
  build: {
    target: "es2022",
    rollupOptions: {
      input: {
        app: resolve(import.meta.dirname, "index.html"),
        about: resolve(import.meta.dirname, "about.html"),
        bench: resolve(import.meta.dirname, "bench.html"),
      },
    },
  },
  plugins: [benchResults()],
});
