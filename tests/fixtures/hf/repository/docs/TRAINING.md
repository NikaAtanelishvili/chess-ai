# Training data and runs (fixture)

### GPU hours used

| Date | Kernel | Machine | What | GPU hours |
|------|--------|---------|------|----------:|
| 2026-11-25 | `chessnet-train`, session 1 | T4 x2 | smoke run | 0.12 |
| 2026-11-25 | `chessnet-train`, session 2 | T4 x2 | base (10.08 h) and wide (8.73 h) at once | 10.10 |
| | | | **Total** | **about 10.2** |

Training the released network took 10.1 GPU hours. Training `wide` took 8.73 GPU-hours on the second T4, in the
same Kaggle session as base (quota counted once: 10.1 h total).

## Session 1 results (2026-11-25)

Session 1 (code `abc1234`) only benchmarked.

| | base | wide |
|---|---:|---:|
| Run time | 0.1 h | 0.1 h |

## Session 2 results (2026-11-25)

Both runs of session 2 (code `fd50dcf`) finished.

| | base (main run, GPU 0) | wide (second run, GPU 1) |
|---|---:|---:|
| Epochs, steps | 5, 187,860 (completed) | 2, 75,144 (completed) |
| Run time | 10.08 h (estimated 10.18 h) | 8.73 h (estimated 7.83 h) |

```text
## Not a heading: inside a code block
```

## Reproducing the released network

Not read by the card.
