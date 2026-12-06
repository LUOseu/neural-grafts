# Turn39 Countdown output adaptation at matched isolated KL

The fit used 37 verified pairs across 28 support questions. Scale calibration used 160 fixed positions from 10 disjoint support questions, with the final checkpoints evaluated on the 64 independent dev puzzles.
The two adapter arms use an upstream official PEFT checkout at `3c7b6e7f0252cb18386d86b056a9b100a8160792`. KL calibration uses Transformers BF16/SDPA on saved prefixes. Serving uses vLLM V0.

| Arm | Exact mean raw full-vocabulary KL | Scale |
|---|---:|---:|
| exit32 | 0.011321 | 1 |
| last2 | 0.008948 | 12 |
| full | 0.009894 | 2 |

Only four q/v matrices in the final two blocks changed in the physically merged arm. Its saved BF16 tensors reproduced a mean KL of 0.008948 nats. All arms used the same RTX 3090 and safe request window of 64.

| Mode | Arm | Ordinary plurality | Author verify-first | Certainty-tie author accuracy | Tokens | Measured GPU-s | Preemptions |
|---|---|---:|---:|---:|---:|---:|---:|
| greedy_k1 | base | 40.62% | 40.62% | 40.62% | 30,694 | 26.97 | 0 |
| greedy_k1 | exit32 | 37.50% | 37.50% | 37.50% | 38,463 | 27.82 | 0 |
| greedy_k1 | last2 | 43.75% | 43.75% | 43.75% | 31,079 | 26.80 | 0 |
| greedy_k1 | full | 45.31% | 43.75% | 43.75% | 42,634 | 30.62 | 0 |
| sample_k4 | base | 59.38% | 60.94% | 57.81% | 133,099 | 116.36 | 0 |
| sample_k4 | exit32 | 57.81% | 62.50% | 59.38% | 149,651 | 118.90 | 0 |
| sample_k4 | last2 | 57.81% | 62.50% | 56.25% | 135,056 | 116.65 | 0 |
| sample_k4 | full | 60.94% | 64.06% | 62.50% | 171,893 | 131.67 | 0 |
| sample_k10 | base | 65.62% | 75.00% | 64.06% | 333,386 | 288.38 | 0 |
| sample_k10 | exit32 | 65.62% | 75.00% | 68.75% | 381,045 | 300.61 | 0 |
| sample_k10 | last2 | 65.62% | 78.12% | 67.19% | 323,672 | 289.14 | 0 |
| sample_k10 | full | 70.31% | 79.69% | 71.88% | 415,124 | 326.46 | 0 |

| Mode | Arm | Author verify-first Δ vs Base [question-paired 95% CI] | Gains / losses |
|---|---|---:|---:|
| greedy_k1 | exit32 | -3.12 [-17.19, +10.94] pp | 9 / 11 |
| greedy_k1 | last2 | +3.12 [-9.38, +15.62] pp | 10 / 8 |
| greedy_k1 | full | +3.12 [-9.38, +15.62] pp | 10 / 8 |
| sample_k4 | exit32 | +1.56 [-9.38, +14.06] pp | 8 / 7 |
| sample_k4 | last2 | +1.56 [-9.38, +12.50] pp | 7 / 6 |
| sample_k4 | full | +3.12 [-7.81, +14.06] pp | 8 / 6 |
| sample_k10 | exit32 | +0.00 [-9.38, +9.38] pp | 4 / 4 |
| sample_k10 | last2 | +3.12 [-4.73, +12.50] pp | 5 / 3 |
| sample_k10 | full | +4.69 [-3.12, +12.50] pp | 5 / 2 |

| Mode | Arm | Chronological verify calls / tokens | Certainty-ranked verify calls / tokens | Cap hits |
|---|---|---:|---:|---:|
| greedy_k1 | base | 1.00 / 30,694 | 1.00 / 30,694 | 12 |
| greedy_k1 | exit32 | 1.00 / 38,463 | 1.00 / 38,463 | 21 |
| greedy_k1 | last2 | 1.00 / 31,079 | 1.00 / 31,079 | 14 |
| greedy_k1 | full | 1.00 / 42,634 | 1.00 / 42,634 | 25 |
| sample_k4 | base | 2.58 / 94,196 | 2.30 / 78,060 | 60 |
| sample_k4 | exit32 | 2.59 / 109,491 | 2.25 / 88,989 | 64 |
| sample_k4 | last2 | 2.70 / 103,268 | 2.31 / 80,988 | 58 |
| sample_k4 | full | 2.36 / 113,826 | 2.12 / 100,819 | 100 |
| sample_k10 | base | 4.39 / 170,204 | 3.52 / 130,054 | 135 |
| sample_k10 | exit32 | 4.59 / 207,110 | 3.55 / 148,479 | 192 |
| sample_k10 | last2 | 4.44 / 169,351 | 3.23 / 116,145 | 123 |
| sample_k10 | full | 3.66 / 189,111 | 2.92 / 141,672 | 233 |

| Arm | Original-vocabulary Triton reference rows | Maximum absolute FP32 error | Plain / same-pass GPU-s on 8 unscored tickets | Same draws |
|---|---:|---:|---:|---:|
| base | 32 | 3.81e-06 | 22.64 / 22.80 | 8/8 |
| exit32 | 32 | 3.81e-06 | 22.63 / 22.55 | 8/8 |
| last2 | 32 | 3.81e-06 | 22.06 / 22.18 | 8/8 |
| full | 32 | 3.81e-06 | 23.99 / 23.91 | 1/8 |

The bounded Full PEFT follow-up reused the original eight prompts without scoring. The two plain executions matched 5/8 draws. Adding the observer matched 3/8 and 3/8 against the first and second plain runs.

The measured GPU-s cover complete native generation with same-pass certainty. Certainty readout is validated against PyTorch over the original vocabulary. The ranking uses the committed prefix before the final complete answer tag. Certainty-based verify ordering and call/token counts replay complete ballots and have no independent online wall-time measurement. The eight-ticket timing sentinel is a small paired integration check. Certainty can switch the raw representative within an unchanged plurality group. The JSON distinguishes those author-score changes from changes to the selected normalized answer itself.
