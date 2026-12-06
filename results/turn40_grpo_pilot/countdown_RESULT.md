# Countdown GRPO on a single RTX 3090

| Arm | Optimizer updates | On-policy draws | Train GPU-s | K1 verify-first | K4 verify-first | K10 verify-first | K10 GPU-s | K10 tokens | K10 Δ vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | — | — | — | 40.62% | 60.94% | 75.00% | 280.21 | 333,386 | — |
| last2 | 24 | 960 | 2422.07 | 39.06% | 57.81% | 71.88% | 280.30 | 331,215 | -3.12 [-12.50, +6.25] pp |
| last4 | 24 | 960 | 2457.22 | 32.81% | 59.38% | 71.88% | 279.13 | 319,985 | -3.12 [-9.38, +3.12] pp |
| full | 24 | 960 | 3471.37 | 39.06% | 62.50% | 76.56% | 276.89 | 323,454 | +1.56 [-6.25, +9.38] pp |

| Arm | K10 certainty tie official accuracy | Offline verify calls before / after certainty sort | Offline verify tokens before / after certainty sort | Plain / observed eight-ticket GPU-s | Identical draws |
|---|---:|---:|---:|---:|---:|
| base | 64.06% | 4.39 / 3.52 | 170,204 / 130,054 | 22.67 / 22.49 | 8/8 |
| last2 | 62.50% | 4.48 / 3.89 | 179,233 / 143,125 | 21.98 / 22.01 | 8/8 |
| last4 | 65.62% | 4.33 / 3.73 | 167,367 / 137,577 | 22.10 / 22.10 | 8/8 |
| full | 64.06% | 3.94 / 3.44 | 159,141 / 129,068 | 22.02 / 22.08 | 8/8 |

| Arm | Scoped weights that change after BF16 merge | FP32 delta RMS | BF16 rounding RMS |
|---|---:|---:|---:|
| last2 | 16.42% | 1.257e-05 | 1.024e-05 |
| last4 | 16.85% | 1.293e-05 | 1.050e-05 |
| full | 16.25% | 1.118e-05 | 9.300e-06 |

All scored arms use the same conservative 64-sequence window with no native scheduler preemptions. GPU-s measure complete native generation with original-vocabulary Triton certainty on physically merged BF16 checkpoints. The unscored eight-ticket plain/observed timing runs after a separate observer warm-up and FP32 reference check. An instrumentation-only timing comparison requires identical sampled draws. The verifier and certainty policies replay the complete recorded ballots. Online verification stopping was not timed.
