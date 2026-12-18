| Penalty | Breakers | Scope | SER@4 red. % | SER@8 red. % | Planted loops left % | TV/step | GSM8K % | Nec. rep. % | JSON % | Copy % |
|---|---|---|---|---|---|---|---|---|---|---|
| none | -- | -- | -- | -- | 22 | -- | 71.6 | 81.7 | 99 | 98 |
| hard (∞) | no | prompt+gen | 100 | 100 | 0 | .015 | 12.7 | 21.2 | 0 | 47 |
| hard (∞) | no | gen only | 26 | 25 | 0 | .009 | 21.2 | 36.9 | 0 | 95 |
| hard (∞) | yes | prompt+gen | 80 | 92 | 2 | .012 | 14.0 | 25.7 | 29 | 48 |
| hard (∞) | yes | gen only | 18 | 22 | 5 | .006 | 20.7 | 50.5 | 87 | 95 |
| constant (λ=4) | no | prompt+gen | 39 | 57 | 5 | .009 | 68.4 | 70.2 | 99 | 61 |
| constant (λ=4) | no | gen only | 9 | 10 | 10 | .004 | 67.6 | 79.6 | 99 | 98 |
| constant (λ=4) | yes | prompt+gen | 25 | 36 | 18 | .006 | 69.7 | 71.6 | 99 | 61 |
| constant (λ=4) | yes | gen only | 3 | 0 | 15 | .003 | 68.5 | 81.4 | 99 | 98 |
| exponential (λ=1.4) | no | prompt+gen | 52 | 99 | 0 | .007 | 57.5 | 43.2 | 16 | 62 |
| exponential (λ=1.4) | no | gen only | 13 | 23 | 0 | .004 | 59.8 | 55.8 | 16 | 97 |
| exponential (λ=1.4) | yes | prompt+gen | 30 | 60 | 18 | .005 | 60.7 | 53.4 | 99 | 62 |
| exponential (λ=1.4) | yes | gen only | 4 | 5 | 10 | .002 | 64.7 | 67.4 | 99 | 97 |
| **DRY default** (exp., L=2, λ=0.8) | yes | prompt+gen | 32 | 62 | 18 | .007 | 61.3 | 53.2 | 99 | 61 |
