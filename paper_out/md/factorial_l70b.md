| Penalty | Breakers | Scope | SER@4 red. % | SER@8 red. % | Planted loops left % | TV/step | GSM8K % | Nec. rep. % | JSON % | Copy % |
|---|---|---|---|---|---|---|---|---|---|---|
| none | -- | -- | -- | -- | 32 | -- | 95.3 | 100.0 | 100 | 100 |
| hard (∞) | no | prompt+gen | 100 | 100 | 0 | .030 | 90.8 | 34.5 | 0 | 40 |
| hard (∞) | no | gen only | 29 | 30 | 0 | .017 | 93.1 | 61.3 | 0 | 99 |
| hard (∞) | yes | prompt+gen | 80 | 94 | 8 | .025 | 91.5 | 38.2 | 24 | 44 |
| hard (∞) | yes | gen only | 23 | 29 | 2 | .012 | 92.3 | 73.5 | 90 | 99 |
| constant (λ=4) | no | prompt+gen | 6 | 6 | 30 | .004 | 94.8 | 100.0 | 100 | 100 |
| constant (λ=4) | no | gen only | 3 | 2 | 30 | .003 | 95.0 | 100.0 | 100 | 100 |
| constant (λ=4) | yes | prompt+gen | 4 | 4 | 35 | .003 | 95.2 | 100.0 | 100 | 100 |
| constant (λ=4) | yes | gen only | 1 | 1 | 30 | .002 | 94.9 | 100.0 | 100 | 100 |
| exponential (λ=1.4) | no | prompt+gen | 36 | 85 | 0 | .009 | 95.0 | 61.1 | 0 | 75 |
| exponential (λ=1.4) | no | gen only | 11 | 25 | 0 | .004 | 95.4 | 80.0 | 0 | 100 |
| exponential (λ=1.4) | yes | prompt+gen | 19 | 44 | 28 | .006 | 95.1 | 83.5 | 100 | 75 |
| exponential (λ=1.4) | yes | gen only | 5 | 11 | 22 | .003 | 95.3 | 91.0 | 100 | 100 |
| **DRY default** (exp., L=2, λ=0.8) | yes | prompt+gen | 19 | 44 | 22 | .007 | 95.0 | 84.3 | 100 | 72 |
