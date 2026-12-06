# Turn 42 Dev64 scorecard

Countdown uses one physical GPU. Each MATH score and time is paired with its own unchanged Base on the same physical GPU.

## Countdown on GPU1

| Arm | K1 coverage | K4 coverage | K10 coverage | K10 plurality | K10 certainty tie | K1 / K4 / K10 GPU-s |
|---|---:|---:|---:|---:|---:|---:|
| Base | 40.62% | 60.94% | 75.00% | 65.62% | 64.06% | 26.02 / 112.17 / 279.79 |
| Last2 | 53.12% | 70.31% | 75.00% | 75.00% | 75.00% | 26.81 / 114.30 / 289.32 |
| Last4 | 46.88% | 67.19% | 71.88% | 70.31% | 70.31% | 27.03 / 114.99 / 288.40 |
| Full‑28 | 59.38% | 70.31% | 81.25% | 79.69% | 76.56% | 26.89 / 114.72 / 289.40 |

## MATH Level 5

Each cell shows accuracy and native generation GPU-s. The split contains 64 frozen development questions.

| GPU | Arm | Greedy K1 | K4 seed 1 | K4 seed 2 | K8 seed 1 | K8 seed 2 | K12 seed 1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Base | 59.38% · 48.60 | 62.50% · 156.19 | 65.62% · 159.74 | 67.19% · 282.32 | 64.06% · 276.93 | 67.19% · 415.10 |
| 0 | Last2 | 53.12% · 60.45 | 60.94% · 160.70 | 65.62% · 155.57 | 65.62% · 282.41 | 65.62% · 276.76 | 64.06% · 424.21 |
| 2 | Base | 59.38% · 48.85 | 62.50% · 156.43 | 65.62% · 161.28 | 67.19% · 284.51 | 64.06% · 279.34 | 67.19% · 417.30 |
| 2 | Last4 | 53.12% · 59.75 | 57.81% · 152.56 | 60.94% · 147.29 | 65.62% · 270.04 | 62.50% · 282.70 | 65.62% · 406.64 |
| 3 | Base | 59.38% · 48.95 | 62.50% · 156.71 | 65.62% · 160.05 | 67.19% · 282.61 | 64.06% · 277.32 | 67.19% · 415.66 |
| 3 | Full‑28 | 60.94% · 49.55 | 65.62% · 161.24 | 59.38% · 159.57 | 70.31% · 296.71 | 65.62% · 312.07 | 71.88% · 440.78 |

## Training and BF16 rounding

| Task | Arm | Training GPU-h | Optimizer GPU-h | Peak KL | Caps | Support rewards, by epoch | BF16 error / ideal update RMS |
|---|---|---:|---:|---:|---:|---|---:|
| countdown | Last2 | 0.845 | 0.192 | 0.0684 | 22.29% | 36.46% | 0.07161 |
| countdown | Last4 | 0.857 | 0.214 | 0.1106 | 12.40% | 43.02% | 0.07624 |
| countdown | Full‑28 | 1.769 | 0.926 | 0.1249 | 26.15% | 44.79% | 0.29513 |
| math | Last2 | 2.690 | 0.496 | 0.0231 | 0.89% | 52.92% / 53.44% | 0.04947 |
| math | Last4 | 2.828 | 0.579 | 0.0429 | 0.89% | 53.65% / 52.19% | 0.05148 |
| math | Full‑28 | 4.918 | 2.190 | 0.0434 | 1.30% | 51.35% / 54.58% | 0.22552 |

All 48 scored cells recorded zero scheduler preemptions. The 256-question locked panels were excluded.

## Audited inputs

- [countdown/canonical_gpu1/audited_summary.json](countdown/canonical_gpu1/audited_summary.json) · SHA-256 `f05aed3b1f3f302575287581685c13d100691296ab9e2e52d0bd9e447555a756`
- [math/paired_panel/audited_summary.json](math/paired_panel/audited_summary.json) · SHA-256 `dea866547ab669c44f106f63fdde1f989bee81cfbd6f4bd7d82ff9ab9166213f`
- [training_audit.json](training_audit.json) · SHA-256 `e24c7c5d4f31936405b35bc678a5af81c581ce68691b54d5f15be400ed66ae0f`
