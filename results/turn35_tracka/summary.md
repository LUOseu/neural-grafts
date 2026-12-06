# K12 token certainty and causal pruning

Development contains 64 frozen held-out MATH Level 5 questions.
Support-only selections were `pre_boxed_rolling_min_64` and `entropy_top_20` on 11 common aggregation-loss questions.

## Within-question AUROC on aggregation-loss questions

| Readout | Eligible questions | Baseline mean | Feature | Paired ∆ AUC [95% CI] |
|---|---:|---:|---:|---:|
| `pre_boxed_mean` | 6 | 0.527 | 0.527 | 0.000 [0.000, 0.000] |
| `entropy_top_05` | 6 | 0.527 | 0.553 | 0.026 [-0.040, 0.083] |
| `entropy_top_10` | 6 | 0.527 | 0.533 | 0.006 [-0.039, 0.052] |
| `entropy_top_20` | 6 | 0.527 | 0.533 | 0.006 [-0.019, 0.037] |
| `pre_boxed_rolling_min_32` | 6 | 0.527 | 0.582 | 0.055 [-0.073, 0.165] |
| `pre_boxed_rolling_min_64` | 6 | 0.527 | 0.497 | -0.030 [-0.140, 0.067] |
| `pre_boxed_rolling_min_128` | 6 | 0.527 | 0.439 | -0.088 [-0.252, 0.025] |
| `pre_boxed_bottom_certainty_05` | 6 | 0.527 | 0.548 | 0.021 [-0.025, 0.071] |
| `pre_boxed_bottom_certainty_10` | 6 | 0.527 | 0.524 | -0.003 [-0.058, 0.062] |
| `first_32` | 6 | 0.527 | 0.560 | 0.034 [-0.495, 0.530] |
| `first_64` | 6 | 0.527 | 0.581 | 0.054 [-0.410, 0.561] |
| `first_128` | 6 | 0.527 | 0.604 | 0.077 [-0.366, 0.500] |

### Matched controls for `entropy_top_20`

| Slots assigning loss stratum | Eligible questions | Baseline mean | High-entropy | Random | Low-entropy |
|---|---:|---:|---:|---:|---:|
| `same_bank` | 6 | 0.527 | 0.533 | 0.499 | 0.514 |
| `disjoint_slots` | 4 | 0.506 | 0.475 | 0.584 | 0.581 |

## Causal whole-ticket pruning replay

| Frozen policy | Tokens saved | Winner ∆ pp [95% CI] | Coverage ∆ pp [95% CI] | Killed / correct |
|---|---:|---:|---:|---:|
| `w32_tail05` | 2.31% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 35 / 6 |
| `w32_tail10` | 3.85% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 63 / 9 |
| `w64_tail05` | 2.10% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 31 / 2 |
| `w64_tail10` | 4.21% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 65 / 6 |
| `w128_tail05` | 2.68% | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 36 / 2 |
| `w128_tail10` | 4.87% | +1.56 [+0.00, +4.69] | +0.00 [+0.00, +0.00] | 66 / 6 |

## Whole-answer filtering after generation

Support selected `pre_boxed_mean` and 1 of 12 ballots per question before dev.

| Filter at same count | Accuracy | Coverage | Winner rescues / losses |
|---|---:|---:|---:|
| `pre_boxed_mean` | 67.19% | 75.00% | 0 / 0 |
| `pre_boxed_mean_raw_logprob` | 67.19% | 76.56% | 0 / 0 |
| `negative_length` | 67.19% | 75.00% | 0 / 0 |
| `seeded_random` | 67.19% | 76.56% | 0 / 0 |

The JSON ledger includes same-token entropy controls, disjoint-slot strata and per-question paired deltas. AUROC uses only nonempty normalized answers and paired finite scores within each question. The strata use correctness labels for analysis.

Pruning checks the first strict crossing after its minimum prefix while a trace is alive. It removes that entire ballot and never reallocates its saved tokens. The counterfactual random control matches the number of excluded slots within each question. Reported savings measure archived token counts. Acquisition timings are reported separately.

Whole-answer filtering drops the lowest-scoring completed ballots before plurality. All filtering controls remove identical numbers of eligible slots per question. Filtering operates after full generation, so it saves no generation tokens.

The entropy hypothesis concerns where a confidence signal is informative. These diagnostics test association and archived replay, with no intervention on token probabilities.
