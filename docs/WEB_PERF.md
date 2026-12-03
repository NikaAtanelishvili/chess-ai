# Browser speed test

Can a browser run chessnet fast enough to play, with the network in ONNX Runtime Web and
the search in JavaScript? Measured on 2026-12-02 on the development laptop, before any of
the web app is built. The target was at least 300 playouts per second end to end in Chrome,
so that 800 playouts take under about 3 s, with a model variant that keeps the network's
moves and values (top-1 agreement with fp32 of at least 99%, mean |Δv| at most 0.01).

**Result: 625 playouts/s in Chrome on WebGPU with the fp16 model** (800 playouts in 1.3 s),
once move generation is lean; the CPU path (WebAssembly) reaches about 100 playouts/s.

## Setup

- **Machine:** the 4 GB laptop the engine is played on: Intel Core i3-1115G4 (2 cores, 4
  threads, AVX-512), Intel UHD Graphics (Tiger Lake, gen-12lp), Ubuntu with Wayland.
- **Browsers:** Google Chrome 136 (the installed one) and Firefox 159 (Playwright's build),
  headless through Playwright. WebGPU in this Chrome on Linux needs
  `--enable-unsafe-webgpu --enable-features=Vulkan`; the adapter was the real GPU
  (`intel gen-12lp`, not the software fallback). Firefox on Linux has no WebGPU.
- **ONNX Runtime Web 1.31.1**, served by `vite preview` with the cross-origin isolation
  headers (needed for more than one WebAssembly thread).
- **Model variants** (`scripts/web_variants.py`): fp32 is the released `model.onnx`; fp16 its
  weights in half precision (inputs and outputs stay fp32); int8 static per-channel QDQ
  quantization calibrated on 512 validation positions; int8-dynamic weight-only. Accuracy is
  measured against fp32 on 5,000 validation positions in Python with ONNX Runtime.
- **Inference:** the time per batch of positions, after a warm-up, for batches of 1, 16, 32
  and 64.
- **Search:** a prototype PUCT search (`web/src/bench/prototype.ts`: c_puct 2.0, FPU
  reduction 0.2, virtual loss, batched leaves), 800 playouts from an opening, a middlegame
  and an endgame position. It is a prototype for timing, not the engine's search. When
  measured (c8ba544) it had its own encoder and move index, checked against Python on 300
  validation positions; it now runs on the app's core modules (`web/src/core/`), which the
  golden vectors hold to Python.
- **Move generation:** chess.js's public API validates each move again and computes its SAN,
  which the search does not need. Measured with a network that costs nothing
  (`web/bench/search-overhead.ts`), it limits the search to 420 to 1,260 playouts/s
  (middlegame about 450), 90% of the time inside chess.js. Through chess.js's internal
  functions (legal moves without SAN, moves applied without validation) the same search runs
  at 11,000 to 24,000 playouts/s. Both are in the table; the internal one shows what a lean
  move generator gives. The bench now runs only the internal path, through the app's chess.js
  adapter (`web/src/core/chess.ts`); the public-API runs are in c8ba544.

## Model variants

| Variant | Size | Top-1 agreement | Mean \|Δv\| | Acceptable |
|---|---:|---:|---:|---|
| fp32 | 14.3 MB | 100.00% | 0.0000 | yes |
| fp16 | 7.3 MB | 99.94% | 0.0006 | yes |
| int8 | 3.9 MB | 94.26% | 0.0335 | no |
| int8-dynamic | 3.7 MB | 92.74% | 0.0524 | no |

int8 was also tried with the stem and both heads in fp32 (93.8% top-1): the error comes from
the residual trunk. Percentile calibration needed more than 900 MB and was not pursued. int8
is also slow on WebGPU (below), so it is out.

### Inference (ms per batch, positions/s at batch 64)

| Provider | Variant | batch 1 | batch 16 | batch 32 | batch 64 | positions/s (64) |
|---|---|---:|---:|---:|---:|---:|
| chrome WASM, 2 threads | fp32 | 10.3 | 150.9 | 313.1 | 621.7 | 103 |
| chrome WASM, 2 threads | fp16 | 13.1 | 156.3 | 308.5 | 615.6 | 104 |
| chrome WASM, 2 threads | int8 | 6.3 | 85.2 | 167.1 | 328.9 | 195 |
| chrome WebGPU (intel gen-12lp) | fp32 | 19.0 | 36.9 | 63.6 | 118.8 | 539 |
| chrome WebGPU (intel gen-12lp) | fp16 | 14.3 | 30.1 | 49.6 | 87.4 | 732 |
| chrome WebGPU (intel gen-12lp) | int8 | 570.0 | 693.8 | 819.1 | 916.8 | 70 |
| firefox WASM, 2 threads | fp32 | 9.9 | 145.9 | 287.9 | 578.5 | 111 |
| firefox WASM, 2 threads | fp16 | 10.8 | 157.8 | 329.5 | 643.7 | 99 |
| firefox WASM, 2 threads | int8 | 6.9 | 95.3 | 189.4 | 375.9 | 170 |
| firefox WASM, 4 threads | fp32 | 15.7 | 232.1 | 455.3 | 918.7 | 70 |
| firefox WASM, 4 threads | fp16 | 15.0 | 221.3 | 447.1 | 888.7 | 72 |
| chrome WASM, 1 thread | fp32 | 15.8 | 235.9 | 481.0 | 936.3 | 68 |
| chrome WASM, 1 thread | fp16 | 15.6 | 235.8 | 476.4 | 941.6 | 68 |
| chrome WASM, 1 thread | int8 | 8.3 | 121.2 | 245.2 | 475.4 | 135 |
| chrome WASM, 4 threads | fp32 | 15.4 | 205.5 | 400.4 | 807.0 | 79 |
| chrome WASM, 4 threads | fp16 | 21.5 | 202.7 | 391.7 | 808.6 | 79 |
| chrome WASM, 4 threads | int8 | 8.6 | 111.4 | 212.7 | 437.5 | 146 |

## Search

The best leaf batch for each configuration (all of them are listed under "Every search run"):

| Provider | Variant | Move generation | Best leaves per call | Playouts/s | 800 playouts take |
|---|---|---|---:|---:|---:|
| Chrome WebGPU (intel gen-12lp) | fp32 | chess.js internals | 64 | 482 | 1.7 s |
| Chrome WebGPU (intel gen-12lp) | fp32 | chess.js public API | 64 | 209 | 3.8 s |
| Chrome WebGPU (intel gen-12lp) | fp16 | chess.js internals | 64 | 625 | 1.3 s |
| Chrome WebGPU (intel gen-12lp) | fp16 | chess.js public API | 64 | 230 | 3.5 s |
| Chrome WebGPU (intel gen-12lp) | int8 | chess.js internals | 64 | 55 | 14.5 s |
| Chrome WebGPU (intel gen-12lp) | int8 | chess.js public API | 64 | 47 | 17.2 s |
| Chrome WASM, 1 thread | fp32 | chess.js public API | 16 | 59 | 13.6 s |
| Chrome WASM, 1 thread | fp16 | chess.js public API | 32 | 58 | 13.9 s |
| Chrome WASM, 1 thread | int8 | chess.js public API | 32 | 99 | 8.1 s |
| Chrome WASM, 2 threads | fp32 | chess.js internals | 16 | 101 | 7.9 s |
| Chrome WASM, 2 threads | fp32 | chess.js public API | 16 | 82 | 9.7 s |
| Chrome WASM, 2 threads | fp16 | chess.js internals | 16 | 103 | 7.8 s |
| Chrome WASM, 2 threads | fp16 | chess.js public API | 32 | 80 | 10.0 s |
| Chrome WASM, 2 threads | int8 | chess.js internals | 32 | 189 | 4.2 s |
| Chrome WASM, 2 threads | int8 | chess.js public API | 32 | 126 | 6.3 s |
| Chrome WASM, 4 threads | fp32 | chess.js public API | 16 | 61 | 13.1 s |
| Chrome WASM, 4 threads | fp16 | chess.js public API | 32 | 62 | 12.9 s |
| Chrome WASM, 4 threads | int8 | chess.js public API | 32 | 98 | 8.2 s |
| Firefox WASM, 2 threads | fp32 | chess.js internals | 16 | 98 | 8.2 s |
| Firefox WASM, 2 threads | fp32 | chess.js public API | 16 | 88 | 9.1 s |
| Firefox WASM, 2 threads | fp16 | chess.js internals | 16 | 99 | 8.1 s |
| Firefox WASM, 2 threads | fp16 | chess.js public API | 32 | 82 | 9.8 s |
| Firefox WASM, 2 threads | int8 | chess.js internals | 32 | 168 | 4.8 s |
| Firefox WASM, 2 threads | int8 | chess.js public API | 32 | 124 | 6.4 s |
| Firefox WASM, 4 threads | fp32 | chess.js internals | 32 | 70 | 11.5 s |
| Firefox WASM, 4 threads | fp32 | chess.js public API | 32 | 59 | 13.5 s |
| Firefox WASM, 4 threads | fp16 | chess.js internals | 32 | 70 | 11.4 s |
| Firefox WASM, 4 threads | fp16 | chess.js public API | 32 | 60 | 13.4 s |

### Every search run

800 playouts; mean playouts/s over the three positions, and the range.

| Provider | Variant | Move generation | Leaves per call | Playouts/s | Range | 800 playouts take |
|---|---|---|---:|---:|---|---:|
| chrome WASM, 2 threads | fp32 | chess.js public API | 16 | 82 | 80 to 84 | 9.7 s |
| chrome WASM, 2 threads | fp32 | chess.js public API | 32 | 79 | 74 to 84 | 10.1 s |
| chrome WASM, 2 threads | fp32 | chess.js internals | 16 | 101 | 101 to 101 | 7.9 s |
| chrome WASM, 2 threads | fp32 | chess.js internals | 32 | 101 | 101 to 102 | 7.9 s |
| chrome WASM, 2 threads | fp16 | chess.js public API | 16 | 79 | 74 to 82 | 10.2 s |
| chrome WASM, 2 threads | fp16 | chess.js public API | 32 | 80 | 74 to 85 | 10.0 s |
| chrome WASM, 2 threads | fp16 | chess.js internals | 16 | 103 | 103 to 103 | 7.8 s |
| chrome WASM, 2 threads | fp16 | chess.js internals | 32 | 103 | 103 to 104 | 7.7 s |
| chrome WASM, 2 threads | int8 | chess.js public API | 16 | 121 | 110 to 133 | 6.6 s |
| chrome WASM, 2 threads | int8 | chess.js public API | 32 | 126 | 113 to 139 | 6.3 s |
| chrome WASM, 2 threads | int8 | chess.js internals | 16 | 186 | 185 to 186 | 4.3 s |
| chrome WASM, 2 threads | int8 | chess.js internals | 32 | 189 | 188 to 189 | 4.2 s |
| chrome WebGPU (intel gen-12lp) | fp32 | chess.js public API | 16 | 201 | 192 to 215 | 4.0 s |
| chrome WebGPU (intel gen-12lp) | fp32 | chess.js public API | 32 | 192 | 163 to 221 | 4.2 s |
| chrome WebGPU (intel gen-12lp) | fp32 | chess.js public API | 64 | 209 | 178 to 243 | 3.8 s |
| chrome WebGPU (intel gen-12lp) | fp32 | chess.js internals | 16 | 386 | 384 to 387 | 2.1 s |
| chrome WebGPU (intel gen-12lp) | fp32 | chess.js internals | 32 | 445 | 444 to 446 | 1.8 s |
| chrome WebGPU (intel gen-12lp) | fp32 | chess.js internals | 64 | 482 | 481 to 484 | 1.7 s |
| chrome WebGPU (intel gen-12lp) | fp16 | chess.js public API | 16 | 201 | 175 to 225 | 4.0 s |
| chrome WebGPU (intel gen-12lp) | fp16 | chess.js public API | 32 | 215 | 181 to 249 | 3.7 s |
| chrome WebGPU (intel gen-12lp) | fp16 | chess.js public API | 64 | 230 | 192 to 274 | 3.5 s |
| chrome WebGPU (intel gen-12lp) | fp16 | chess.js internals | 16 | 468 | 463 to 471 | 1.7 s |
| chrome WebGPU (intel gen-12lp) | fp16 | chess.js internals | 32 | 559 | 541 to 570 | 1.4 s |
| chrome WebGPU (intel gen-12lp) | fp16 | chess.js internals | 64 | 625 | 604 to 642 | 1.3 s |
| chrome WebGPU (intel gen-12lp) | int8 | chess.js public API | 16 | 20 | 19 to 21 | 40.3 s |
| chrome WebGPU (intel gen-12lp) | int8 | chess.js public API | 32 | 31 | 30 to 33 | 25.4 s |
| chrome WebGPU (intel gen-12lp) | int8 | chess.js public API | 64 | 47 | 44 to 48 | 17.2 s |
| chrome WebGPU (intel gen-12lp) | int8 | chess.js internals | 16 | 22 | 21 to 22 | 37.0 s |
| chrome WebGPU (intel gen-12lp) | int8 | chess.js internals | 32 | 36 | 35 to 37 | 22.5 s |
| chrome WebGPU (intel gen-12lp) | int8 | chess.js internals | 64 | 55 | 53 to 57 | 14.5 s |
| firefox WASM, 2 threads | fp32 | chess.js public API | 16 | 88 | 81 to 97 | 9.1 s |
| firefox WASM, 2 threads | fp32 | chess.js public API | 32 | 87 | 80 to 95 | 9.2 s |
| firefox WASM, 2 threads | fp32 | chess.js internals | 16 | 98 | 97 to 99 | 8.2 s |
| firefox WASM, 2 threads | fp32 | chess.js internals | 32 | 98 | 96 to 99 | 8.2 s |
| firefox WASM, 2 threads | fp16 | chess.js public API | 16 | 81 | 75 to 88 | 9.9 s |
| firefox WASM, 2 threads | fp16 | chess.js public API | 32 | 82 | 76 to 89 | 9.8 s |
| firefox WASM, 2 threads | fp16 | chess.js internals | 16 | 99 | 98 to 99 | 8.1 s |
| firefox WASM, 2 threads | fp16 | chess.js internals | 32 | 98 | 98 to 99 | 8.1 s |
| firefox WASM, 2 threads | int8 | chess.js public API | 16 | 122 | 109 to 141 | 6.5 s |
| firefox WASM, 2 threads | int8 | chess.js public API | 32 | 124 | 111 to 141 | 6.4 s |
| firefox WASM, 2 threads | int8 | chess.js internals | 16 | 167 | 167 to 168 | 4.8 s |
| firefox WASM, 2 threads | int8 | chess.js internals | 32 | 168 | 168 to 169 | 4.8 s |
| firefox WASM, 4 threads | fp32 | chess.js public API | 32 | 59 | 55 to 63 | 13.5 s |
| firefox WASM, 4 threads | fp32 | chess.js internals | 32 | 70 | 69 to 70 | 11.5 s |
| firefox WASM, 4 threads | fp16 | chess.js public API | 32 | 60 | 56 to 63 | 13.4 s |
| firefox WASM, 4 threads | fp16 | chess.js internals | 32 | 70 | 70 to 71 | 11.4 s |
| chrome WASM, 1 thread | fp32 | chess.js public API | 16 | 59 | 57 to 60 | 13.6 s |
| chrome WASM, 1 thread | fp32 | chess.js public API | 32 | 57 | 54 to 59 | 14.1 s |
| chrome WASM, 1 thread | fp16 | chess.js public API | 16 | 57 | 54 to 59 | 14.1 s |
| chrome WASM, 1 thread | fp16 | chess.js public API | 32 | 58 | 55 to 60 | 13.9 s |
| chrome WASM, 1 thread | int8 | chess.js public API | 16 | 97 | 90 to 104 | 8.2 s |
| chrome WASM, 1 thread | int8 | chess.js public API | 32 | 99 | 90 to 107 | 8.1 s |
| chrome WASM, 4 threads | fp32 | chess.js public API | 16 | 61 | 59 to 63 | 13.1 s |
| chrome WASM, 4 threads | fp32 | chess.js public API | 32 | 61 | 58 to 64 | 13.2 s |
| chrome WASM, 4 threads | fp16 | chess.js public API | 16 | 59 | 56 to 62 | 13.6 s |
| chrome WASM, 4 threads | fp16 | chess.js public API | 32 | 62 | 59 to 65 | 12.9 s |
| chrome WASM, 4 threads | int8 | chess.js public API | 16 | 89 | 82 to 97 | 9.0 s |
| chrome WASM, 4 threads | int8 | chess.js public API | 32 | 98 | 89 to 105 | 8.2 s |

## Two checks

- **WebGPU needs no cross-origin isolation.** Served without the COOP/COEP headers (one
  WebAssembly thread), WebGPU fp16 with lean move generation ran at 611 to 626 playouts/s,
  the same as with them. The headers only buy WebAssembly threads.
- **Chrome 136 on Linux has no WebGPU without the flags** ("no WebGPU adapter"); with them
  it uses the GPU. Firefox 159 on Linux has no `navigator.gpu`.

## What it shows

- **On WebGPU the network is fast enough:** fp16 runs 64 positions in 87 ms (732
  positions/s), and with lean move generation the search keeps up: 625 playouts/s, 2.1 times
  the target. fp16 is 1.4 times faster than fp32 here and half the download (7.3 MB), with
  99.94% top-1 agreement.
- **The search's move generation must be lean.** With chess.js's public API, WebGPU reaches
  only 209 to 230 playouts/s: the search, not the network, sets the pace.
- **On the CPU (WebAssembly) it is about 100 playouts/s** with the acceptable variants in both
  browsers, with 2 threads: 800 playouts take about 8 s, 200 about 2 s. WebAssembly is about
  5 times slower than native ONNX Runtime on this CPU (128-bit SIMD against AVX-512). Two
  threads beat one by 1.75 times; four are slower than two on 2 physical cores. fp16 does
  not speed up WebAssembly (it computes in fp32), but it halves the download.
- **Not measured:** a phone, and Chrome or Edge on Windows or macOS (where WebGPU is on by
  default), and Chrome with a desktop window (headless here).

## What the app does with it

Decided after the test (details in `docs/DECISIONS.md`, 2026-12-02):

- **fp16 everywhere.** The app downloads `model.fp16.onnx` from
  [nikaata007/chessnet-base](https://huggingface.co/nikaata007/chessnet-base) (tag
  `v1.1.0`, the same weights as `v1.0.0`) by commit hash and checks its SHA-256.
- **WebGPU when the browser has it, WebAssembly otherwise.** 64 leaves per network call on
  WebGPU, 16 on WebAssembly, with up to 2 threads: the site is served cross-origin isolated
  (COOP/COEP headers), which the model download from the Hub survives.
- **Browsers without WebGPU take the CPU path.** Chrome on Linux needs flags for WebGPU
  (`--enable-unsafe-webgpu --enable-features=Vulkan`), and Firefox on Linux has none; there
  the app runs on WebAssembly, at about 100 playouts/s on this laptop.
- **Calibrated per device.** On first load the app measures playouts/s on the provider it
  uses and scales its strength presets so a move takes about 1 to 3 s.
- **Lean move generation:** chess.js's internal functions, behind one adapter module,
  checked by perft tests.

## Reproduce

```bash
uv run --extra onnx python scripts/web_variants.py --onnx <model.onnx> \
    --shards data/val-shard/shards --out web/public/models
cd web && pnpm install && pnpm build:bench && pnpm preview &
pnpm exec playwright install firefox
WEBGPU=1 node bench/run.ts chrome "ep=webgpu&leaf=16,32,64"
node bench/run.ts chrome "ep=wasm&threads=2"
node bench/run.ts firefox "ep=wasm&threads=2"
node bench/summarize.ts
```

Or open `http://localhost:4173/bench.html?ep=webgpu` in a browser: results show
on the page.
