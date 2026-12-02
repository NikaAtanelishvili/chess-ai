/** The app's side of the engine worker: promises over its messages. */
import type { GoOptions, SearchInfo } from "./engine.ts";
import type { InitRequest, Ready, Reply, Request } from "./protocol.ts";

/** What the client needs of a Worker (a test can connect it to the handler directly). */
export interface WorkerLike {
  postMessage(request: Request): void;
  addEventListener(type: "message", listener: (event: { data: Reply }) => void): void;
}

export class EngineClient {
  readonly #worker: WorkerLike;
  #nextId = 1;
  readonly #searches = new Map<
    number,
    { resolve: (info: SearchInfo) => void; reject: (error: Error) => void; onProgress?: (info: SearchInfo) => void }
  >();
  #booting: {
    resolve: (ready: Ready) => void;
    reject: (error: Error) => void;
    onLoading?: (loaded: number, total: number) => void;
  } | null = null;
  /** Errors that belong to no request (a bad position). */
  onError: (message: string) => void = () => {};

  constructor(worker: WorkerLike) {
    this.#worker = worker;
    worker.addEventListener("message", ({ data }) => this.#receive(data));
  }

  /** Load the model and start the engine; `onLoading` follows the download. */
  init(options: Omit<InitRequest, "type"> = {}, onLoading?: (loaded: number, total: number) => void): Promise<Ready> {
    return new Promise((resolve, reject) => {
      this.#booting = { resolve, reject, ...(onLoading && { onLoading }) };
      this.#worker.postMessage({ type: "init", ...options });
    });
  }

  newGame(): void {
    this.#worker.postMessage({ type: "newGame" });
  }

  position(fen: string | undefined, moves: readonly string[] = []): void {
    this.#worker.postMessage({ type: "position", ...(fen !== undefined && { fen }), moves: [...moves] });
  }

  go(options: GoOptions, onProgress?: (info: SearchInfo) => void): Promise<SearchInfo> {
    const id = this.#nextId++;
    return new Promise((resolve, reject) => {
      this.#searches.set(id, { resolve, reject, ...(onProgress && { onProgress }) });
      this.#worker.postMessage({ type: "go", id, ...options });
    });
  }

  stop(): void {
    this.#worker.postMessage({ type: "stop" });
  }

  #receive(reply: Reply): void {
    if (reply.type === "loading") this.#booting?.onLoading?.(reply.loaded, reply.total);
    else if (reply.type === "ready") {
      this.#booting?.resolve(reply);
      this.#booting = null;
    } else if (reply.type === "progress") this.#searches.get(reply.id)?.onProgress?.(reply.info);
    else if (reply.type === "result") {
      this.#searches.get(reply.id)?.resolve(reply.info);
      this.#searches.delete(reply.id);
    } else if (reply.id !== undefined) {
      this.#searches.get(reply.id)?.reject(new Error(reply.message));
      this.#searches.delete(reply.id);
    } else if (this.#booting !== null) {
      this.#booting.reject(new Error(reply.message));
      this.#booting = null;
    } else {
      this.onError(reply.message);
    }
  }
}
