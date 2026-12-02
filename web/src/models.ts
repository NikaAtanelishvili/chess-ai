/**
 * The network files: chessnet-base on the Hugging Face Hub, loaded by commit (a tag can be
 * moved, a commit cannot) and checked by SHA-256 before use.
 */
export interface ModelFile {
  readonly repo: string;
  /** The commit of the repository's tag that holds the file. */
  readonly revision: string;
  readonly tag: string;
  readonly file: string;
  readonly sha256: string;
  readonly bytes: number;
}

export const HUB = "https://huggingface.co";

export const MODELS = {
  /** The browser app's model: the released weights in half precision (float32 in and out). */
  fp16: {
    repo: "nikaata007/chessnet-base",
    revision: "0727be94e5745cfb1509d64931652155d19626bf",
    tag: "v1.1.0",
    file: "model.fp16.onnx",
    sha256: "dc3603e6d8dc6179dadb2eb9227be09c3b7d10eccfb797f6ce44216c90e3a71f",
    bytes: 7_299_930,
  },
  /** The released ONNX export in float32: the parity tests' reference for the port. */
  fp32: {
    repo: "nikaata007/chessnet-base",
    revision: "b97a35a610a54b9c02122f8be9272d8a85348ed6",
    tag: "v1.0.0",
    file: "model.onnx",
    sha256: "6c02a7d241e5d44d25d962c4e7c8cd5642595badcb7da64c1496ea07788df165",
    bytes: 14_345_753,
  },
} as const satisfies Record<string, ModelFile>;

export type ModelName = keyof typeof MODELS;

export function modelUrl(model: ModelFile): string {
  return `${HUB}/${model.repo}/resolve/${model.revision}/${model.file}`;
}
