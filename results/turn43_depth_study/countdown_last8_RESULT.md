# Turn42 countdown Dev64 GPU3

| Arm | Cell | Accuracy | Generated tokens | Service GPU-s | Preemptions |
|---|---|---:|---:|---:|---:|
| base | greedy_k1 | 40.62% | 30,694 | 26.13 | 0 |
| base | sample_k4 | 60.94% | 133,099 | 112.27 | 0 |
| base | sample_k10 | 75.00% | 333,386 | 280.75 | 0 |
| last8 | greedy_k1 | 53.12% | 35,555 | 26.54 | 0 |
| last8 | sample_k4 | 64.06% | 149,369 | 114.88 | 0 |
| last8 | sample_k10 | 75.00% | 369,363 | 287.69 | 0 |

| Arm | K10 certainty tie accuracy | Same-pass sentinel parity | Plain/observed GPU-s |
|---|---:|---:|---:|
| base | 64.06% | 8/8 | 22.25/22.22 |
| last8 | 68.75% | 8/8 | 22.02/22.08 |
