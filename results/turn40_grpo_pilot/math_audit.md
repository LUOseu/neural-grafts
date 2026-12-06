# MATH L5 merged GRPO · Dev64

Train rewards are in-sample. Grade diagnostics are same-card within each native profile and every audited evaluation reports 0 preemptions. Both seed streams use the same 64 question identities.

## low

| Seed/mode | Arm | Accuracy | Strict | Coverage | Cap | Repetition | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| seed_370633/greedy_k1 | base | 59.38% | 60.94% | 59.38% | 2 | 0 | 48.80 |
| seed_370633/sample_k4 | base | 62.50% | 64.06% | 71.88% | 5 | 1 | 156.06 |
| seed_390729/sample_k4 | base | 65.62% | 67.19% | 70.31% | 4 | 0 | 159.05 |
| seed_370633/sample_k12 | base | 67.19% | 68.75% | 73.44% | 14 | 1 | 413.70 |
| seed_370633/greedy_k1 | last4 | 60.94% | 62.50% | 60.94% | 3 | 0 | 49.94 |
| seed_370633/sample_k4 | last4 | 64.06% | 65.62% | 68.75% | 3 | 2 | 159.32 |
| seed_390729/sample_k4 | last4 | 65.62% | 67.19% | 75.00% | 3 | 0 | 158.66 |
| seed_370633/greedy_k1 | full | 62.50% | 64.06% | 62.50% | 2 | 1 | 58.54 |
| seed_370633/sample_k4 | full | 60.94% | 62.50% | 67.19% | 2 | 0 | 150.06 |
| seed_390729/sample_k4 | full | 67.19% | 68.75% | 70.31% | 5 | 1 | 152.78 |

## k8

| Seed/mode | Arm | Accuracy | Strict | Coverage | Cap | Repetition | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| seed_370633/sample_k8 | base | 67.19% | 67.19% | 70.31% | 11 | 2 | 283.46 |
| seed_390729/sample_k8 | base | 64.06% | 65.62% | 73.44% | 6 | 0 | 278.33 |
| seed_370633/sample_k12 | base | 67.19% | 68.75% | 73.44% | 14 | 1 | 417.00 |
| seed_370633/sample_k8 | last4 | 64.06% | 65.62% | 71.88% | 10 | 1 | 288.28 |
| seed_390729/sample_k8 | last4 | 65.62% | 67.19% | 75.00% | 8 | 1 | 283.42 |
| seed_370633/sample_k8 | full | 67.19% | 67.19% | 75.00% | 6 | 2 | 287.34 |
| seed_390729/sample_k8 | full | 70.31% | 71.88% | 73.44% | 9 | 1 | 273.37 |

## k12

| Seed/mode | Arm | Accuracy | Strict | Coverage | Cap | Repetition | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|
| seed_370633/sample_k12 | base | 67.19% | 68.75% | 73.44% | 14 | 1 | 414.89 |
| seed_370633/sample_k12 | last4 | 64.06% | 65.62% | 76.56% | 17 | 0 | 427.88 |
| seed_370633/sample_k12 | full | 64.06% | 65.62% | 76.56% | 20 | 4 | 431.68 |
