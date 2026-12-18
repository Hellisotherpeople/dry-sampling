| Penalty | Breakers | Scope | SER@4 red. % | SER@8 red. % | Planted loops left % | TV/step | GSM8K % | Nec. rep. % | JSON % | Copy % |
|---|---|---|---|---|---|---|---|---|---|---|
| none | -- | -- | -- | -- | 50 | -- | 80.1 | 92.4 | 100 | 100 |
| hard (∞) | no | prompt+gen | 100 | 100 | 0 | .021 | 47.2 | 30.1 | 0 | 59 |
| hard (∞) | no | gen only | 27 | 27 | 0 | .010 | 55.9 | 46.4 | 0 | 99 |
| hard (∞) | yes | prompt+gen | 75 | 89 | 12 | .016 | 46.9 | 37.2 | 28 | 60 |
| hard (∞) | yes | gen only | 20 | 25 | 10 | .007 | 57.5 | 62.3 | 90 | 99 |
| constant (λ=4) | no | prompt+gen | 26 | 34 | 32 | .009 | 77.8 | 92.0 | 98 | 99 |
| constant (λ=4) | no | gen only | 6 | 5 | 30 | .004 | 78.4 | 91.3 | 98 | 100 |
| constant (λ=4) | yes | prompt+gen | 17 | 23 | 38 | .006 | 77.9 | 92.3 | 100 | 100 |
| constant (λ=4) | yes | gen only | 4 | 5 | 32 | .003 | 79.0 | 91.6 | 100 | 100 |
| exponential (λ=1.4) | no | prompt+gen | 52 | 98 | 0 | .010 | 75.2 | 51.8 | 6 | 70 |
| exponential (λ=1.4) | no | gen only | 14 | 24 | 0 | .004 | 77.0 | 58.7 | 6 | 100 |
| exponential (λ=1.4) | yes | prompt+gen | 28 | 53 | 28 | .007 | 76.5 | 66.3 | 100 | 71 |
| exponential (λ=1.4) | yes | gen only | 6 | 11 | 20 | .002 | 78.3 | 72.0 | 100 | 100 |
| **DRY default** (exp., L=2, λ=0.8) | yes | prompt+gen | 28 | 52 | 22 | .009 | 77.0 | 66.1 | 100 | 69 |
