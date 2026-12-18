| Context | Forward pass (ms/token) | Sampler, no penalty | Repetition penalty, extra | DRY, extra | DRY overhead | DRY overhead, fully repetitive context |
|---|---|---|---|---|---|---|
| 4K | 8.42 | 0.81 | +0.68 ms | +0.18 ms | 2.0% | 1.9% |
| 32K | 9.62 | 0.82 | +1.50 ms | +0.36 ms | 3.5% | 2.9% |
| 64K | 10.99 | 0.83 | +1.62 ms | +0.52 ms | 4.4% | 4.0% |
| 128K | 13.83 | 0.85 | +1.43 ms | +0.84 ms | 5.7% | 5.5% |
