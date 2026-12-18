| Penalty | Breakers | Scope | SER@4 red. % | SER@8 red. % | Planted loops left % | TV/step | GSM8K % | Nec. rep. % | JSON % | Copy % |
|---|---|---|---|---|---|---|---|---|---|---|
| none | -- | -- | -- | -- | 52 | -- | 90.9 | 97.2 | 100 | 99 |
| hard (∞) | no | prompt+gen | 100 | 100 | 0 | .021 | 37.8 | 24.4 | 0 | 35 |
| hard (∞) | no | gen only | 26 | 24 | 0 | .010 | 45.0 | 44.3 | 0 | 97 |
| hard (∞) | yes | prompt+gen | 78 | 92 | 15 | .016 | 39.0 | 29.8 | 34 | 35 |
| hard (∞) | yes | gen only | 20 | 23 | 8 | .007 | 46.9 | 56.1 | 87 | 97 |
| constant (λ=4) | no | prompt+gen | 23 | 34 | 38 | .007 | 90.2 | 97.4 | 100 | 99 |
| constant (λ=4) | no | gen only | 3 | 3 | 40 | .003 | 90.4 | 97.4 | 100 | 99 |
| constant (λ=4) | yes | prompt+gen | 13 | 16 | 45 | .005 | 91.1 | 96.3 | 100 | 99 |
| constant (λ=4) | yes | gen only | 1 | 2 | 50 | .002 | 91.1 | 97.1 | 100 | 99 |
| exponential (λ=1.4) | no | prompt+gen | 52 | 96 | 0 | .008 | 86.5 | 54.3 | 25 | 60 |
| exponential (λ=1.4) | no | gen only | 11 | 22 | 0 | .003 | 87.9 | 61.7 | 25 | 99 |
| exponential (λ=1.4) | yes | prompt+gen | 32 | 54 | 18 | .006 | 88.0 | 65.0 | 100 | 62 |
| exponential (λ=1.4) | yes | gen only | 6 | 11 | 12 | .002 | 89.5 | 72.6 | 100 | 99 |
| **DRY default** (exp., L=2, λ=0.8) | yes | prompt+gen | 32 | 54 | 15 | .007 | 87.8 | 65.1 | 100 | 61 |
