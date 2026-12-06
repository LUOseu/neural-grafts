# Turn38-A · MATH L5, no-recompute rerun

| Arm | Turn37 accuracy | Clean accuracy | Clean coverage | Repeat old→clean | Clean cap count | Clean seconds | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|
| dpo/sample_k12 | 56.25% | 67.19% | 73.44% | 39→4 | 18 | 421.00 | 0 |
| base/sample_k12 | 65.62% | 67.19% | 73.44% | 6→1 | 14 | 422.07 | 0 |
| base/sample_k4 | 64.06% | 62.50% | 71.88% | 0→1 | 5 | 157.46 | 0 |
| dpo/sample_k4 | 67.19% | 62.50% | 64.06% | 0→1 | 1 | 150.37 | 0 |
| base/sample_k8 | 62.50% | 67.19% | 70.31% | 5→2 | 11 | 284.78 | 0 |
| dpo/sample_k8 | 65.62% | 64.06% | 73.44% | 14→2 | 8 | 290.60 | 0 |

| Arm | K4-overlap correct slots, old K4→K | K4-overlap correct slots, clean K4→K | Clean exact token mismatches |
|---|---:|---:|---:|
| base/sample_k8 | 156→141 | 152→147 | 159/256 |
| base/sample_k12 | 156→148 | 152→152 | 171/256 |
| dpo/sample_k8 | 155→142 | 151→153 | 161/256 |
| dpo/sample_k12 | 155→127 | 151→154 | 182/256 |

Same question/slot seeds define paired coordinates; bootstrap resamples the questions. The rerun changes adapter-runtime configuration and the effective batch capacity as well as eliminating recompute. It measures the clean operating condition. Isolation of the individual scheduler mechanism requires a matched one-factor intervention.
