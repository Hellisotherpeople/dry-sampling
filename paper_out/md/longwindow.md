| Method (Qwen2.5-7B) | Scope | SER@8 red. % | Planted loops left % | GSM8K % | Nec. rep. % | JSON % |
|---|---|---|---|---|---|---|
| No intervention | -- | -- | 51 | 90.9 | 97.2 | 100 |
| **DRY** (L=2) | prompt + gen. | 54 | 14 | 87.8 | 65.1 | 100 |
| DRY, L=4 | prompt + gen. | 36 | 14 | 89.9 | 78.4 | 100 |
| DRY, L=7 | prompt + gen. | 24 | 20 | 90.4 | 92.2 | 100 |
| DRY, L=11 | prompt + gen. | 16 | 34 | 90.6 | 94.9 | 100 |
| DRY (L=2) | gen. only | 12 | 12 | 89.5 | 73.0 | 100 |
| DRY, L=4 | gen. only | 8 | 14 | 89.3 | 85.6 | 100 |
| DRY, L=7 | gen. only | 2 | 36 | 90.2 | 96.7 | 100 |
| No-repeat 4-gram + breakers | gen. only | 24 | 4 | 46.9 | 56.1 | 87 |
| No-repeat 8-gram | gen. only | 23 | 0 | 84.5 | 62.7 | 46 |
| No-repeat 8-gram + breakers | gen. only | 11 | 16 | 87.9 | 69.6 | 100 |
| No-repeat 12-gram | gen. only | 15 | 0 | 89.5 | 79.9 | 22 |
| No-repeat 12-gram + breakers | gen. only | 5 | 18 | 90.1 | 91.3 | 100 |
| No-repeat 8-gram + breakers | prompt + gen. | 57 | 18 | 84.6 | 59.8 | 100 |
| No-repeat 12-gram + breakers | prompt + gen. | 23 | 24 | 89.5 | 82.9 | 100 |
