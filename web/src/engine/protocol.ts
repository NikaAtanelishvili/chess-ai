/** Messages between the app and the engine's Web Worker. */
import type { ModelName } from "../models.ts";
import type { GoOptions, SearchInfo } from "./engine.ts";
import type { BackendReason, Provider } from "./providers.ts";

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
  /** The network file in use (fp16 by default; fp32 on a GPU without shader-f16). */
  readonly model?: ModelName;
  /** Why the engine runs other than on WebGPU with fp16, if it does. */
  readonly reason?: BackendReason;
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
