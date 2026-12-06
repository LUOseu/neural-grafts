# Turn39-A · static merge and depth comparison

The two decoders use separate seed streams on the same 64 questions. For seed-pooled intervals, the resampling unit is the question.
Each profile uses a single physical RTX 3090. All published cells report zero preemptions.

## low · GPU-12f867e4-0321-d796-ac8d-d5e97883d1f0

| Seed / depth | Arm | Normalized | Strict | Coverage | Repeated outputs | Cap | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| seed_370633/greedy_k1 | base | 59.38% | 60.94% | 59.38% | 0 | 2 | 49.00 |
| seed_370633/sample_k4 | base | 62.50% | 64.06% | 71.88% | 1 | 5 | 158.30 |
| seed_390729/sample_k4 | base | 65.62% | 67.19% | 70.31% | 0 | 4 | 161.52 |
| seed_370633/greedy_k1 | last2 | 56.25% | 57.81% | 56.25% | 0 | 1 | 50.29 |
| seed_370633/sample_k4 | last2 | 64.06% | 65.62% | 67.19% | 0 | 7 | 155.14 |
| seed_390729/sample_k4 | last2 | 62.50% | 64.06% | 67.19% | 0 | 3 | 149.64 |
| seed_370633/greedy_k1 | full | 56.25% | 57.81% | 56.25% | 0 | 1 | 49.38 |
| seed_370633/sample_k4 | full | 60.94% | 64.06% | 68.75% | 0 | 3 | 160.25 |
| seed_390729/sample_k4 | full | 60.94% | 62.50% | 71.88% | 0 | 6 | 158.09 |
| seed_370633/greedy_k1 | last4 | 56.25% | 57.81% | 56.25% | 0 | 2 | 49.79 |
| seed_370633/sample_k4 | last4 | 65.62% | 67.19% | 67.19% | 0 | 4 | 160.80 |
| seed_370633/greedy_k1 | joint | 59.38% | 60.94% | 59.38% | 2 | 2 | 59.06 |
| seed_370633/sample_k4 | joint | 65.62% | 67.19% | 68.75% | 2 | 7 | 157.62 |
| seed_370633/sample_k4 | joint_tail_only | 64.06% | 65.62% | 71.88% | 2 | 4 | 151.00 |

## k8 · GPU-dc3a1e64-31d9-7119-f292-487343d1fa33

| Seed / depth | Arm | Normalized | Strict | Coverage | Repeated outputs | Cap | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| seed_370633/sample_k8 | base | 67.19% | 67.19% | 70.31% | 2 | 11 | 283.52 |
| seed_370633/sample_k12 | base | 67.19% | 68.75% | 73.44% | 1 | 14 | 424.28 |
| seed_390729/sample_k8 | base | 64.06% | 65.62% | 73.44% | 0 | 6 | 282.33 |
| seed_370633/sample_k8 | last2 | 65.62% | 67.19% | 68.75% | 0 | 10 | 285.13 |
| seed_390729/sample_k8 | last2 | 65.62% | 67.19% | 70.31% | 1 | 13 | 306.51 |
| seed_370633/sample_k8 | full | 65.62% | 67.19% | 70.31% | 2 | 12 | 272.82 |
| seed_390729/sample_k8 | full | 65.62% | 67.19% | 73.44% | 0 | 11 | 278.61 |
| seed_370633/sample_k8 | last4 | 67.19% | 68.75% | 75.00% | 0 | 13 | 285.55 |
| seed_370633/sample_k8 | joint | 70.31% | 71.88% | 75.00% | 2 | 13 | 287.77 |
| seed_370633/sample_k8 | joint_tail_only | 65.62% | 67.19% | 73.44% | 3 | 11 | 280.28 |

## k12 · GPU-c2315efa-1eda-22b3-3fea-3afe285fa62a

| Seed / depth | Arm | Normalized | Strict | Coverage | Repeated outputs | Cap | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| seed_370633/sample_k12 | base | 67.19% | 68.75% | 73.44% | 1 | 14 | 423.42 |
| seed_370633/sample_k12 | last2 | 67.19% | 68.75% | 71.88% | 2 | 16 | 420.28 |
| seed_370633/sample_k12 | full | 65.62% | 67.19% | 76.56% | 1 | 14 | 414.78 |
| seed_370633/sample_k12 | last4 | 65.62% | 67.19% | 73.44% | 2 | 15 | 417.63 |
| seed_370633/sample_k12 | joint | 65.62% | 67.19% | 73.44% | 5 | 17 | 417.17 |

Equal work, unscored median: Base 13.300s, merged Last2 13.462s. Each observation contains exactly 16,384 generated tokens.
