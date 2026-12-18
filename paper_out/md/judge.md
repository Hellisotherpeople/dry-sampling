| Model | Outputs | A | B | N | Repetition | Fluency | Instruction | Overall |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | long form | DRY | Frequency penalty 0.5 | 179 | 54 / 26 / 20\* | 93 / 0 / 7\* | 84 / 0 / 16\* | 88 / 0 / 12\* |
| Llama-3.2-3B | long form | DRY | No-repeat 4-gram (gen. only) | 179 | 35 / 40 / 25 | 98 / 1 / 1\* | 77 / 1 / 23\* | 85 / 0 / 15\* |
| Llama-3.2-3B | long form | DRY | No intervention | 179 | 65 / 18 / 17\* | 52 / 5 / 43 | 60 / 2 / 38\* | 61 / 0 / 39\* |
| Llama-3.2-3B | long form | DRY | Repetition penalty 1.20 | 180 | 30 / 40 / 30 | 90 / 0 / 10\* | 84 / 0 / 16\* | 87 / 0 / 13\* |
| Llama-3.2-3B | loop suite | DRY | Frequency penalty 0.5 | 504 | 13 / 72 / 16 | 35 / 31 / 33 | 31 / 19 / 50\* | 38 / 10 / 52\* |
| Llama-3.2-3B | loop suite | DRY | No-repeat 4-gram (gen. only) | 504 | 10 / 79 / 12 | 37 / 41 / 22\* | 31 / 36 / 34 | 40 / 26 / 34 |
| Llama-3.2-3B | loop suite | DRY | No intervention | 403 | 11 / 78 / 11 | 16 / 53 / 31\* | 15 / 38 / 46\* | 22 / 28 / 50\* |
| Llama-3.2-3B | loop suite | DRY | Repetition penalty 1.15 | 504 | 7 / 74 / 19\* | 32 / 28 / 40 | 38 / 16 / 46 | 41 / 5 / 54\* |
| Llama-3.2-3B | loop suite | DRY, generation-only scope | No intervention | 252 | 9 / 87 / 4 | 9 / 77 / 15 | 11 / 71 / 18 | 16 / 61 / 23 |
| Qwen2.5-7B | long form | DRY | Frequency penalty 0.5 | 175 | 49 / 42 / 9\* | 95 / 1 / 4\* | 78 / 0 / 22\* | 83 / 0 / 17\* |
| Qwen2.5-7B | long form | DRY | No-repeat 4-gram (gen. only) | 179 | 28 / 62 / 9\* | 99 / 1 / 1\* | 79 / 1 / 20\* | 85 / 0 / 15\* |
| Qwen2.5-7B | long form | DRY | No intervention | 178 | 32 / 54 / 13\* | 43 / 24 / 34 | 58 / 0 / 42 | 58 / 0 / 42 |
| Qwen2.5-7B | long form | DRY | Repetition penalty 1.20 | 177 | 54 / 33 / 13\* | 96 / 1 / 3\* | 82 / 1 / 18\* | 90 / 0 / 10\* |
| Qwen2.5-7B | loop suite | DRY | Soft fixed-n (n=4, λ=4) + breakers | 336 | 5 / 88 / 7 | 12 / 56 / 31\* | 15 / 49 / 37\* | 18 / 40 / 41\* |
| Qwen2.5-7B | loop suite | DRY | Frequency penalty 0.5 | 336 | 6 / 84 / 10 | 27 / 36 / 37 | 23 / 26 / 51\* | 32 / 12 / 57\* |
| Qwen2.5-7B | loop suite | DRY | No-repeat 4-gram (prompt+gen.) | 336 | 10 / 85 / 5 | 62 / 27 / 11\* | 52 / 32 / 15\* | 61 / 21 / 18\* |
| Qwen2.5-7B | loop suite | DRY | No-repeat 4-gram (gen. only) | 336 | 7 / 86 / 7 | 36 / 41 / 23\* | 22 / 40 / 38\* | 31 / 30 / 39 |
| Qwen2.5-7B | loop suite | DRY | No-repeat 8-gram (gen. only) | 334 | 6 / 87 / 7 | 16 / 52 / 31\* | 15 / 45 / 40\* | 21 / 36 / 43\* |
| Qwen2.5-7B | loop suite | DRY | No intervention | 336 | 4 / 90 / 6 | 12 / 55 / 32\* | 10 / 48 / 42\* | 15 / 39 / 46\* |
| Qwen2.5-7B | loop suite | DRY | Repetition penalty 1.15 | 336 | 4 / 82 / 15\* | 28 / 31 / 42\* | 34 / 22 / 44 | 39 / 7 / 54\* |
| Qwen2.5-7B | loop suite | DRY, generation-only scope | No intervention | 336 | 3 / 94 / 3 | 9 / 79 / 12 | 10 / 77 / 13 | 16 / 66 / 18 |
