/** The engine's Web Worker: see handler.ts for the messages. */
import { bootBrowser, createHandler } from "./handler.ts";
import type { Request } from "./protocol.ts";

const handle = createHandler((reply) => postMessage(reply), bootBrowser);
addEventListener("message", (event: MessageEvent<Request>) => void handle(event.data));
