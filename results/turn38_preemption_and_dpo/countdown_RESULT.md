# Turn38 · Countdown length-normalized exit DPO

The active rank-32 exit trained one fixed pass over 38 support questions and 50 length-nearest same-question pairs that satisfy the pinned author judge. 8 archival candidate pairs disagreed with that judge and were omitted.

Trimming only whitespace inside the last answer tag restores the intended official pair labels for 8 of those omitted pairs. The timed run uses the unmodified author validator.

The retained chosen completions were shorter in 33 pairs and longer in 17, with median absolute length gap 71.0 tokens. The objective uses mean log-ratio per completion.

The sampled support forward KL after training was 0.08357 nats. This is an in-sample magnitude diagnostic.

| Arm | Mode | Archival plurality | Author-verified plurality representative | Author verify-first | Generated tokens | Actual GPU-s | Native preemptions |
|---|---|---:|---:|---:|---:|---:|---:|
| base | greedy_k1 | 43.75% | 42.19% | 42.19% | 27,610 | 65.86 | 0 |
| exit_ln_dpo | greedy_k1 | 39.06% | 39.06% | 39.06% | 43,824 | 69.34 | 0 |
| base | sample_k1 | 40.62% | 39.06% | 39.06% | 34,073 | 70.16 | 0 |
| exit_ln_dpo | sample_k1 | 26.56% | 26.56% | 26.56% | 48,514 | 74.11 | 0 |
| base | sample_k4 | 53.12% | 50.00% | 57.81% | 141,658 | 262.24 | 0 |
| exit_ln_dpo | sample_k4 | 56.25% | 56.25% | 59.38% | 189,003 | 271.76 | 0 |
| base | sample_k10 | 64.06% | 62.50% | 71.88% | 339,952 | 636.18 | 0 |
| exit_ln_dpo | sample_k10 | 64.06% | 64.06% | 68.75% | 479,121 | 668.00 | 0 |

| Mode | Author verify-first exit minus Base [question-paired 95% CI] | Gains / losses |
|---|---:|---:|
| greedy_k1 | -3.12 [-15.62, +9.38] pp | 8 / 10 |
| sample_k1 | -12.50 [-28.12, +1.56] pp | 9 / 17 |
| sample_k4 | +1.56 [-10.94, +14.06] pp | 9 / 8 |
| sample_k10 | -3.12 [-10.94, +4.69] pp | 3 / 5 |

| Mode | Base verify-first calls / tokens | Exit verify-first calls / tokens |
|---|---:|---:|
| greedy_k1 | 1.00 / 27,610 | 1.00 / 43,824 |
| sample_k1 | 1.00 / 34,073 | 1.00 / 48,514 |
| sample_k4 | 2.56 / 99,066 | 2.72 / 138,358 |
| sample_k10 | 4.70 / 193,494 | 5.42 / 286,516 |

Author verify-first and representative verification replay complete archived ballots. The measured GPU-s charge the native full-ballot generation and decoding of each arm, with all observed scheduler preemptions checked. No online verifier stop was timed.
