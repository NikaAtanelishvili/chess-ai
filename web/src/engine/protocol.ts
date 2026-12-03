/** Messages between the app and the engine's Web Worker. */
import type { ModelName } from "../models.ts";
import type { GoOptions, SearchInfo } from "./engine.ts";
import type { CpuReason, Provider } from "./providers.ts";

export interface InitRequest {
  readonly type: "init";
  /** Default: WebGPU if the browser has an adapter, else WebAssembly. */
  readonly provider?: Provider | "auto";
  readonly model?: ModelName;
}

export type Request =
  | InitRequest
  | { readonly type: "newGame" }
  | { readonly type: "position"; readonly fen?: string; readonly moves: readonly string[] }
  | ({ readonly type: "go"; readonly id: number } & GoOptions)
  | { readonly type: "stop" };

export interface Ready {
  readonly type: "ready";
  readonly provider: Provider;
  /** Why the network runs on the CPU, if it does. */
  readonly reason?: CpuReason;
  readonly threads: number;
  readonly batchSize: number;
  /** Whether the page is cross-origin isolated (needed for more than one thread). */
  readonly isolated?: boolean;
}

export type Reply =
  | { readonly type: "loading"; readonly loaded: number; readonly total: number }
  | Ready
  | { readonly type: "progress"; readonly id: number; readonly info: SearchInfo }
  | { readonly type: "result"; readonly id: number; readonly info: SearchInfo }
  | { readonly type: "error"; readonly id?: number; readonly message: string };
