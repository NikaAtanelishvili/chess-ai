/**
 * The network in ONNX Runtime Web (WebAssembly, under Node) on the port's planes, against
 * PyTorch's outputs in the golden vectors: the float32 export within float32 rounding, the
 * browser's fp16 model within the accuracy bar of the speed test (docs/WEB_PERF.md).
 *
 * The models come from `pnpm models` (.cache/models/). Without them the test is skipped,
 * except in CI, where it fails.
 */
import { existsSync, readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { describe, expect, test } from "vitest";
import { cachedModel } from "../scripts/fetch-models.ts";
import { encodePosition, INPUT_SIZE } from "../src/core/encoding.ts";
import { POLICY_SIZE } from "../src/core/moves.ts";
import { scalarValue } from "../src/core/value.ts";
import type { ModelName } from "../src/models.ts";
import { outputs, play, positions } from "./golden.ts";

const BATCH = 64;
/**
 * Per model: the largest difference allowed in any logit and in the value. Measured on the
 * golden positions (2026-12-02): fp32 9e-6 and 2e-6; fp16 0.016 and 0.0044, with the best
 * move the same for 99.8% of the positions and the value 0.0003 off on average.
 */
const TOLERANCE: Record<ModelName, { logit: number; value: number }> = {
  fp32: { logit: 1e-4, value: 1e-5 },
  fp16: { logit: 0.05, value: 0.02 },
};

interface Comparison {
  maxLogit: number;
  maxValue: number;
  meanValue: number;
  top1: number;
}

async function compare(path: string): Promise<Comparison> {
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(path), { executionProviders: ["wasm"] });
  let maxLogit = 0;
  let maxValue = 0;
  let sumValue = 0;
  let agree = 0;
  let rated = 0;
  for (let start = 0; start < positions.length; start += BATCH) {
    const batch = positions.slice(start, start + BATCH);
    const planes = new Float32Array(batch.length * INPUT_SIZE);
    batch.forEach((entry, i) => {
      encodePosition(play(entry.fen, entry.moves), planes, i * INPUT_SIZE);
    });
    const result = await session.run({ planes: new ort.Tensor("float32", planes, [batch.length, 19, 8, 8]) });
    const policy = result.policy?.data as Float32Array;
    const wdl = result.value?.data as Float32Array;
    batch.forEach((entry, i) => {
      const expected = outputs[start + i];
      if (expected === undefined) throw new Error(`no output for ${entry.name}`);
      const logits = entry.legal.map(([index]) => policy[i * POLICY_SIZE + index] as number);
      logits.forEach((logit, k) => {
        maxLogit = Math.max(maxLogit, Math.abs(logit - (expected.policy[k] as number)));
      });
      expected.wdl.forEach((logit, k) => {
        maxLogit = Math.max(maxLogit, Math.abs((wdl[i * 3 + k] as number) - logit));
      });
      const dv = Math.abs(scalarValue(wdl, i * 3) - expected.value);
      maxValue = Math.max(maxValue, dv);
      sumValue += dv;
      if (logits.length > 0) {
        const argmax = (values: readonly number[]) => values.indexOf(Math.max(...values));
        agree += argmax(logits) === argmax(expected.policy) ? 1 : 0;
        rated++;
      }
    });
  }
  await session.release();
  return { maxLogit, maxValue, meanValue: sumValue / positions.length, top1: agree / rated };
}

describe("ONNX Runtime Web reproduces PyTorch on the port's planes", () => {
  for (const name of ["fp32", "fp16"] as const) {
    const path = cachedModel(name);
    const missing = !existsSync(path);
    if (missing && process.env.CI) throw new Error(`${name}: ${path} is missing (run pnpm models)`);
    test.skipIf(missing)(name, async () => {
      const result = await compare(path);
      console.log(`${name}: ${JSON.stringify(result)}`);
      expect(result.maxLogit).toBeLessThanOrEqual(TOLERANCE[name].logit);
      expect(result.maxValue).toBeLessThanOrEqual(TOLERANCE[name].value);
      // The speed test's bar for a model variant: the same best move for 99% of the
      // positions, and the value within 0.01 on average.
      expect(result.top1).toBeGreaterThanOrEqual(name === "fp32" ? 1 : 0.99);
      expect(result.meanValue).toBeLessThanOrEqual(0.01);
    });
  }
});
