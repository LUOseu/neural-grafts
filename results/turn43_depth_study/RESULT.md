# Turn 43 depth study

All new scores use frozen Dev64. Native timing stays within physical-card comparison blocks. The three MATH decode seeds resample the same 64 development questions.

## First-batch LoRA factor gradient energy

| Last layers | Countdown | MATH L5 |
|---:|---:|---:|
| 2 | 7.13% | 9.28% |
| 4 | 8.87% | 12.24% |
| 8 | 18.57% | 25.27% |
| 14 | 51.48% | 62.10% |

## Countdown depth curve

The Base trajectories are identical across the two Countdown panels. GPU-s shown here are the measurements from each arm’s own card.

| Depth | GPU | Greedy K1 | K4 verified coverage | K10 verified coverage | K10 plurality | K10 GPU-s |
|---|---:|---:|---:|---:|---:|---:|
| Base | 1 | 40.62% | 60.94% | 75.00% | 65.62% | 279.79 |
| Last2 | 1 | 53.12% | 70.31% | 75.00% | 75.00% | 289.32 |
| Last4 | 1 | 46.88% | 67.19% | 71.88% | 70.31% | 288.40 |
| Last8 | 3 | 53.12% | 64.06% | 75.00% | 70.31% | 287.69 |
| Full‑28 | 1 | 59.38% | 70.31% | 81.25% | 79.69% | 289.40 |

GPU3’s same-card Base K10 cost was 280.75s.

## MATH L5 new suffixes

Cells report mean accuracy and measured mean GPU-s over the applicable decode seeds.

| GPU | Arm | Greedy K1 | K4 · 2 seeds | K8 · 3 seeds | K12 · 3 seeds |
|---:|---|---:|---:|---:|---:|
| 0 | Base | 59.38% · 48.56s | 64.06% · 158.14s | 64.58% · 277.19s | 66.67% · 411.89s |
| 0 | Last8 | 59.38% · 49.39s | 64.84% · 165.33s | 66.67% · 290.17s | 67.71% · 429.29s |
| 1 | Base | 59.38% · 48.49s | 64.06% · 158.19s | 64.58% · 277.25s | 66.67% · 411.78s |
| 1 | Last14 | 51.56% · 60.66s | 62.50% · 164.14s | 61.46% · 296.18s | 65.62% · 432.41s |

## Turn 42 checkpoint replay on GPU2

| Checkpoint | K8 · 3 seeds | K12 · 3 seeds |
|---|---:|---:|
| Base | 64.58% · 277.27s | 66.67% · 412.42s |
| Last4 step 15 | 63.02% · 293.30s | 65.62% · 432.12s |
| Last4 step 30 | 63.54% · 275.62s | 64.06% · 405.40s |
| Full‑28 step 15 | 65.62% · 303.76s | 68.23% · 440.42s |
| Full‑28 step 30 | 67.19% · 299.11s | 69.79% · 439.01s |

## Turn 43 training cost and BF16 fidelity

| Task | Arm | GPU-h | Optimizer GPU-h | Peak KL | BF16 RMS error/update |
|---|---|---:|---:|---:|---:|
| countdown | Last8 | 0.992 | 0.299 | 0.11494 | 0.13521 |
| math | Last8 | 2.896 | 0.748 | 0.04207 | 0.09527 |
| math | Last14 | 3.698 | 1.295 | 0.05241 | 0.13864 |

The earlier Last14 attempt stopped at step 4 with CUDA OOM. It used approximately 0.395 additional GPU-h, measured from the worker log’s file timestamps. The Last14 fit in the table uses cached-tail activation rematerialization.

## Verified inputs

- [checkpoint_probe/audited_summary.json](checkpoint_probe/audited_summary.json) · SHA-256 `43afddee9df4e00d2744b0ba53eb3bacebac2929f7abb6385390d6deeb84b280`
- [countdown/pairs/gpu3/last8/audited_summary.json](countdown/pairs/gpu3/last8/audited_summary.json) · SHA-256 `88401541d103d3b6274aee518dd067d61be2166e78ced0252e9736efb81e88c8`
- [turn42/countdown/canonical_gpu1/audited_summary.json](../turn42/countdown/canonical_gpu1/audited_summary.json) · SHA-256 `f05aed3b1f3f302575287581685c13d100691296ab9e2e52d0bd9e447555a756`
- [countdown/base_cross_card_token_parity.json](countdown/base_cross_card_token_parity.json) · SHA-256 `4f489d7285e4623c6f65e2c2cd48850967158cb11f25bb6537127134da0b7a0a`
- [gradient_spectrum_audit.json](gradient_spectrum_audit.json) · SHA-256 `a4a7bdf433cad1049962f30d7f05c431963b507cf8552d7d1067505bb30318d7`
- [training_audit.json](training_audit.json) · SHA-256 `860bffec151c0a46dd83863c35a2b8bd7dda0058fd65495e533b367f021b0cec`
- [math/pairs/gpu0/last8/audited_summary.json](math/pairs/gpu0/last8/audited_summary.json) · SHA-256 `4b959e08c1207857ab1758d5208576e3067547466feb6e23beac035704a45e23`
- [math/pairs/gpu1/last14/audited_summary.json](math/pairs/gpu1/last14/audited_summary.json) · SHA-256 `21c2a8a6a14a970b675ef1d5a5291be7c37878d7fff227fe5c109bfd92f6479c`
- [math/fit_attempts/last14_failed_attempt_cost.json](math/fit_attempts/last14_failed_attempt_cost.json) · SHA-256 `c0c4d0eab98e9602a074b405ba1d61b8e9f8a57ec4ff6538895c7c28dc8fcdfa`
