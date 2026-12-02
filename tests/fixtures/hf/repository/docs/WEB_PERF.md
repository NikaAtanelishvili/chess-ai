# Browser speed test

## Model variants

| Variant | Size | Top-1 agreement | Mean \|Δv\| | Acceptable |
|---|---:|---:|---:|---|
| fp32 | 14.3 MB | 100.00% | 0.0000 | yes |
| fp16 | 7.3 MB | 99.94% | 0.0006 | yes |
| int8 | 3.9 MB | 94.26% | 0.0335 | no |
| int8-dynamic | 3.7 MB | 92.74% | 0.0524 | no |

### Inference (ms per batch, positions/s at batch 64)

| Provider | Variant | batch 1 |
|---|---|---:|
| chrome WASM, 2 threads | fp16 | 13.1 |
