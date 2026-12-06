# MATH Level 5 · 4+12 probability-fork audit

Pooled GPU-hour is measured on the actual 184-question batch. Partition rows share that batch. Shorter-depth and certainty-tie results are fixed-bank replays. Native cache counters are recorded as engine telemetry. Scheduler reuse and recompute can make them exceed logical prompt-token counts.

The original comparison aborted before generating random suffixes after 392 of 736 seeded token streams and 242 normalized answers disagreed. The original contiguous resample completed at 0.33868 GPU-h. The recovered comparison uses its exact complete canonical Base4, and the native K12 reference is copied byte-for-byte.

Recovered gated costs add one original measured head to each independently timed, cold-prefix suffix arm. Only the original resample and native K12 have contiguous end-to-end cost.

## support · n=120

| Arm | Accuracy | Coverage | First-wave zero hits | Novel candidate / genuinely novel winner | Forks / fallback | GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| `gated_resample` | 57.50% | 71.67% | 45 | 11 / 1 | 0 / 0 | — |
| `gated_random_pos_fork` | 61.67% | 73.33% | 45 | 13 / 6 | 864 / 0 | — |
| `gated_entropy_fork` | 60.00% | 66.67% | 45 | 5 / 2 | 864 / 0 | — |
| `base_k12` | 62.50% | 70.00% | — | — | 0 / 0 | — |

Entropy vs random -1.67 pp [-6.67, +3.33], 3 gains and 5 losses.
On 48 gated 4/4 cases, gated Base4 and native K12 get 45 and 42 correct. Per-question correctness matches on 45 cases and normalized answers match on 45 cases.

At matched real forks, the entropy arm shifts mean parent-token entropy by +0.836 nats on 72 questions.

- `gated_resample` 4+12 vs same-bank 4+8 2 gains and 0 losses. Certainty changed 8 original co-leader answers.
- `gated_random_pos_fork` 4+12 vs same-bank 4+8 2 gains and 0 losses. Certainty changed 7 original co-leader answers.
  Unique fork prompts within questions 864 of 864 executed forks. Across-parent duplicates use distinct seeds.
- `gated_entropy_fork` 4+12 vs same-bank 4+8 0 gains and 0 losses. Certainty changed 9 original co-leader answers.
  Unique fork prompts within questions 835 of 864 executed forks. Across-parent duplicates use distinct seeds.
- Native K12 certainty replay has no matched pre-box telemetry.

## dev · n=64

| Arm | Accuracy | Coverage | First-wave zero hits | Novel candidate / genuinely novel winner | Forks / fallback | GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| `gated_resample` | 62.50% | 73.44% | 30 | 13 / 9 | 0 / 0 | — |
| `gated_random_pos_fork` | 56.25% | 71.88% | 30 | 12 / 7 | 492 / 0 | — |
| `gated_entropy_fork` | 56.25% | 68.75% | 30 | 10 / 5 | 492 / 0 | — |
| `base_k12` | 62.50% | 70.31% | — | — | 0 / 0 | — |

Entropy vs random +0.00 pp [-7.81, +7.81], 3 gains and 3 losses.
On 23 gated 4/4 cases, gated Base4 and native K12 get 21 and 19 correct. Per-question correctness matches on 21 cases and normalized answers match on 21 cases.

At matched real forks, the entropy arm shifts mean parent-token entropy by +1.083 nats on 41 questions.

- `gated_resample` 4+12 vs same-bank 4+8 0 gains and 0 losses. Certainty changed 3 original co-leader answers.
- `gated_random_pos_fork` 4+12 vs same-bank 4+8 0 gains and 2 losses. Certainty changed 5 original co-leader answers.
  Unique fork prompts within questions 490 of 492 executed forks. Across-parent duplicates use distinct seeds.
- `gated_entropy_fork` 4+12 vs same-bank 4+8 2 gains and 1 losses. Certainty changed 5 original co-leader answers.
  Unique fork prompts within questions 482 of 492 executed forks. Across-parent duplicates use distinct seeds.
- Native K12 certainty replay has no matched pre-box telemetry.

## pooled · n=184

| Arm | Accuracy | Coverage | First-wave zero hits | Novel candidate / genuinely novel winner | Forks / fallback | GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| `gated_resample` | 59.24% | 72.28% | 75 | 24 / 10 | 0 / 0 | 0.31156 |
| `gated_random_pos_fork` | 59.78% | 72.83% | 75 | 25 / 13 | 1356 / 0 | 0.27727 |
| `gated_entropy_fork` | 58.70% | 67.39% | 75 | 15 / 7 | 1356 / 0 | 0.34635 |
| `base_k12` | 62.50% | 70.11% | — | — | 0 / 0 | 0.24323 |

Entropy vs random -1.09 pp [-5.43, +2.72], 6 gains and 8 losses.
On 71 gated 4/4 cases, gated Base4 and native K12 get 66 and 61 correct. Per-question correctness matches on 66 cases and normalized answers match on 66 cases.

At matched real forks, the entropy arm shifts mean parent-token entropy by +0.926 nats on 113 questions.

- `gated_resample` 4+12 vs same-bank 4+8 2 gains and 0 losses. Certainty changed 11 original co-leader answers.
- `gated_random_pos_fork` 4+12 vs same-bank 4+8 2 gains and 2 losses. Certainty changed 12 original co-leader answers.
  Unique fork prompts within questions 1354 of 1356 executed forks. Across-parent duplicates use distinct seeds.
- `gated_entropy_fork` 4+12 vs same-bank 4+8 2 gains and 1 losses. Certainty changed 14 original co-leader answers.
  Unique fork prompts within questions 1317 of 1356 executed forks. Across-parent duplicates use distinct seeds.
- Native K12 certainty replay has no matched pre-box telemetry.

## Development anchors

Dev q12 is `prealgebra/train:1141` (global q132).

| Run | Correct first four | Correct suffix prefix8 / balanced8 / full | Plurality correct prefix8 / balanced8 / full |
|---|---:|---:|---:|
| `gated_resample` | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `gated_random_pos_fork` | 0 | 3 / 2 / 3 | 1 / 0 / 0 |
| `gated_entropy_fork` | 0 | 1 / 1 / 1 | 0 / 0 / 0 |
| `base_k12` | 0 | — / — / 0 | — / — / 0 |
| Original contiguous resample | 0 | 1 / 1 / 1 | 0 / 0 / 0 |

Dev q18 is `number_theory/train:343` (global q138).

| Run | Correct first four | Correct suffix prefix8 / balanced8 / full | Plurality correct prefix8 / balanced8 / full |
|---|---:|---:|---:|
| `gated_resample` | 1 | 3 / 2 / 3 | 0 / 0 / 0 |
| `gated_random_pos_fork` | 1 | 3 / 2 / 3 | 1 / 0 / 0 |
| `gated_entropy_fork` | 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| `base_k12` | 2 | — / — / 3 | — / — / 1 |
| Original contiguous resample | 1 | 3 / 3 / 5 | 0 / 0 / 1 |


Certainty ranks only equally frequent answers by their best finite pre-box score. Chronology breaks remaining ties. Agreement is an empirical routing rule and cannot guarantee truth or equality with an independently scheduled K12 bank. A genuinely novel winner has no correct candidate in shared Base4.
