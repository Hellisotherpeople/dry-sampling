| Method | Qwen2.5-1.5B: all / seen / unseen | Llama-3.2-3B: all / seen / unseen | Qwen2.5-7B: all / seen / unseen |
|---|---|---|---|
| No intervention | 61.0 / 61.7 / 58.4 | 61.5 / 61.5 / 61.2 | 75.1 / 74.6 / 76.9 |
| No-repeat 3-gram, prompt + generation | 21.0 / 0.3 / 91.4 | 22.1 / 1.8 / 91.4 | 22.2 / 1.0 / 94.5 |
| No-repeat 4-gram, prompt + generation | 31.4 / 16.2 / 83.3 | 31.5 / 16.1 / 83.9 | 34.6 / 18.5 / 89.6 |
| No-repeat 8-gram, prompt + generation | 58.6 / 58.5 / 58.6 | 58.2 / 57.4 / 61.0 | 70.8 / 69.0 / 76.9 |
| No-repeat 4-gram, generation only | 61.0 / 61.8 / 58.4 | 61.4 / 61.5 / 61.0 | 75.1 / 74.6 / 76.9 |
| No-repeat 4-gram + breakers, prompt + generation | 61.0 / 61.8 / 58.4 | 61.4 / 61.5 / 61.0 | 75.1 / 74.6 / 76.9 |
| **DRY** | 61.0 / 61.7 / 58.4 | 61.5 / 61.5 / 61.2 | 75.1 / 74.6 / 76.9 |
| DRY, no breakers | 58.0 / 52.6 / 76.2 | 55.1 / 47.9 / 79.7 | 70.8 / 67.0 / 83.7 |
| Soft fixed-n (λ=4) + breakers | 61.0 / 61.8 / 58.4 | 61.4 / 61.5 / 61.0 | 75.1 / 74.6 / 76.9 |
| Repetition penalty 1.10 | 57.8 / 52.0 / 77.5 | 54.1 / 46.3 / 80.8 | 73.9 / 70.5 / 85.2 |
| Repetition penalty 1.20 | 51.2 / 41.8 / 83.0 | 46.5 / 35.3 / 84.6 | 70.6 / 65.7 / 87.2 |
| Frequency penalty 0.5 | 60.3 / 58.0 / 68.1 | 57.5 / 53.0 / 72.7 | 74.5 / 72.8 / 80.4 |
| Presence penalty 0.5 | 61.2 / 60.2 / 64.8 | 60.6 / 58.3 / 68.3 | 75.1 / 73.7 / 80.2 |
