| Penalty | Breakers | Scope | SER@4 red. % | SER@8 red. % | Planted loops left % | TV/step | GSM8K % | Nec. rep. % | JSON % | Copy % |
|---|---|---|---|---|---|---|---|---|---|---|
| none | -- | -- | -- | -- | 48 | -- | 94.5 | 98.9 | 100 | 99 |
| hard (∞) | no | prompt+gen | 100 | 100 | 0 | .023 | 50.7 | 26.0 | 6 | 32 |
| hard (∞) | no | gen only | 30 | 28 | 0 | .012 | 60.8 | 46.0 | 11 | 90 |
| hard (∞) | yes | prompt+gen | 83 | 94 | 10 | .018 | 50.3 | 28.2 | 15 | 33 |
| hard (∞) | yes | gen only | 22 | 26 | 15 | .009 | 57.5 | 56.7 | 90 | 90 |
| constant (λ=4) | no | prompt+gen | 21 | 24 | 40 | .007 | 94.3 | 98.4 | 100 | 98 |
| constant (λ=4) | no | gen only | 7 | 8 | 35 | .003 | 94.5 | 98.5 | 100 | 99 |
| constant (λ=4) | yes | prompt+gen | 12 | 14 | 40 | .005 | 94.5 | 98.5 | 100 | 99 |
| constant (λ=4) | yes | gen only | 5 | 6 | 40 | .002 | 94.6 | 98.8 | 100 | 99 |
| exponential (λ=1.4) | no | prompt+gen | 54 | 94 | 0 | .009 | 92.7 | 60.1 | 72 | 40 |
| exponential (λ=1.4) | no | gen only | 13 | 25 | 0 | .003 | 93.7 | 69.3 | 72 | 99 |
| exponential (λ=1.4) | yes | prompt+gen | 38 | 61 | 15 | .006 | 92.9 | 65.5 | 100 | 42 |
| exponential (λ=1.4) | yes | gen only | 7 | 12 | 15 | .002 | 93.9 | 74.5 | 100 | 99 |
| **DRY default** (exp., L=2, λ=0.8) | yes | prompt+gen | 38 | 60 | 15 | .008 | 92.9 | 65.8 | 100 | 43 |
