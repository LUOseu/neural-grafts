# Neural Grafts (Private Research Snapshot — Through Turn 43)

**Prefix-Frozen Suffix RLVR, BF16 Physical Merging, and Zero-Overhead Same-Pass Readout for 7B/8B Reasoning**

> **Snapshot status:** This private repository packages the clean source code, unit tests, frozen dataset splits, pinned upstream baseline commits, and SHA-256 audited experiment results through **Turn 43**. All architecture exploration (Turns 34–43) stays strictly on non-test splits (`support120` / `dev64`); the 256-question locked test panels remain sealed until the final frozen method is selected.

---

## Motivation → Observation → Method

1. **Motivation:** Improving 7B/8B reasoning under realistic single-GPU serving (vLLM on RTX 3090) faces a sharp wall: test-time compute scaling (`Self-Consistency K=12/20`, multi-LoRA ensembles, extra-pass verifiers) multiplies serving GPU-hours, whereas full-parameter RLVR is expensive to train and hard to share across tasks.
2. **Observations (Empirically Verified on 7B/8B):**
   - **Serving-Physics Reality Check:** On 7B MATH Level 5 (256-Q locked), random perturbation ensembles (`RandOpt` 53.12%, `Logit PSV` 49.22%) and linear exit-head compression (`Rank-8` KL 0.0377 > `Base` KL 0.0219) underperform native `Self-Consistency`; `vLLM Multi-LoRA` incurs `1.77×` serving slowdown; `CISC` adds `+60%` GPU-h for `0.00 pp` gain; and vLLM KV-block `RECOMPUTE` preemption causes a causal `−18.75 pp` accuracy collapse (`0 → 69` preemptions).
   - **Task-Dependent Suffix Depth:** On `Countdown`, freezing 92.9% of layers and updating only `Last2` (`layers 26–27`) yields `+12.50 pp` K1 (`40.62% → 53.12%`) and `+9.38 pp` K10 plurality (`65.62% → 75.00%`) at `−52.2%` training GPU-h. On `MATH Level 5`, `Last2/Last4` stall at the same policy KL (`~0.043`), while unlocking deeper suffixes (`Last8`, `Full-28`) restores monotonic gains.
   - **BF16 Physical Merge Dilution Law:** Spreading a fixed KL budget across all 28 layers loses `22.6%–29.5%` of update RMS to BF16 rounding upon merging; concentrating updates into compact suffixes cuts BF16 merge error **2.4×–4.6×** (`0.049–0.095`) and accelerates optimizer steps **3×–4.8×**, while serving at **`+0.0%` latency overhead** once physically merged.
3. **Method:**
   - **Prefix-Frozen Suffix GRPO + Physical BF16 Merging:** Freeze the base trunk, apply on-policy GRPO to the task-appropriate suffix block, and physically merge into BF16 weights for zero-tax serving (`preemptions == 0`).
   - **Same-Pass FP32 Triton `self-certainty` Readout:** Compute exact full-vocab `logsumexp(logits) - mean(logits) - log(V)` inside the native vLLM sampler (`256/256` token-exact parity, `0.26%–0.94%` wall-clock overhead vs `+60%` for CISC).

---

## Key Audited Results

### 1. Sealed Locked-256 Baselines (`Qwen2.5-7B-Instruct`, MATH Level 5)
Full ledger: [`results/locked_turn33_baselines/MASTER_LEDGER_TURN33.md`](results/locked_turn33_baselines/MASTER_LEDGER_TURN33.md)

| Method | Platform | Normalized Acc (%) | Coverage (%) | Serving GPU-h |
|---|---|---:|---:|---:|
| `Base (K=1)` | RTX 3090 (vLLM) | 50.39 | 50.39 | 0.0543 |
| `Self-Consistency K=4` | RTX 3090 (vLLM) | 53.12 | 64.84 | 0.1363 |
| `Self-Consistency K=8` | RTX 3090 (vLLM) | 57.81 | 75.00 | 0.2597 |
| `Self-Consistency K=12` | RTX 3090 (vLLM) | 58.20 | 72.66 | 0.3760 |
| `Self-Consistency K=20` | RTX 3090 (vLLM) | 57.81 | 76.56 | 0.6138 |
| `Official CISC (K=20 bank)` | RTX 3090 | 57.81 | 76.56 | 0.9818 (+0.3680) |
| `Official CAA (+1.0, K=1)` | RTX 3090 (serial HF) | 48.83 | 48.83 | 1.1926 |
| `Official RandOpt (N=8 Top-4)` | RTX A6000 (vLLM) | 53.12 | 62.89 | 0.3021 |
| `Official Logit PSV (N=8 Top-4)` | RTX A6000 (vLLM) | 49.22 | 62.50 | 0.2399 |

### 2. Dev64 Suffix Depth Study & BF16 Merge Fidelity (Turns 42–43, Zero Preemption)
Full reports: [`results/turn42_grpo_breakthrough/RESULT.md`](results/turn42_grpo_breakthrough/RESULT.md) · [`results/turn43_depth_study/RESULT.md`](results/turn43_depth_study/RESULT.md) · [`results/turn43_depth_study/GRADIENT_SPECTRUM.md`](results/turn43_depth_study/GRADIENT_SPECTRUM.md)

**Countdown (`Dev64`, RTX 3090):**

| Arm | Train GPU-h | BF16 Error / Update RMS | Greedy K1 | K4 Cov | K10 Plurality | K10 GPU-s |
|---|---:|---:|---:|---:|---:|---:|
| `Base` | 0 | — | 40.62% | 60.94% | 65.62% | 279.8 |
| `Last2` (92.9% frozen) | **0.845** | **0.0716** | **53.12%** | **70.31%** | **75.00%** | 289.3 |
| `Last4` (85.7% frozen) | 0.857 | 0.0762 | 46.88% | 67.19% | 70.31% | 288.4 |
| `Last8` (71.4% frozen) | 0.992 | 0.1352 | 53.12% | 64.06% | 70.31% | 287.7 |
| `Full-28` (0% frozen) | 1.769 | 0.2951 | **59.38%** | **70.31%** | **79.69%** | 289.4 |

**MATH Level 5 (`Dev64`, 3-seed decode mean, RTX 3090 same-card paired):**

| Arm | Train GPU-h | BF16 Error / Update RMS | Greedy K1 | K8 (3-seed) | K12 (3-seed) |
|---|---:|---:|---:|---:|---:|
| `Base` | 0 | — | 59.38% | 64.58% | 66.67% |
| `Last4` (step 30) | 2.828 | **0.0515** | 53.12% | 63.54% | 64.06% |
| `Last8` (step 30) | **2.896** | **0.0953** | 59.38% | **66.67%** | **67.71%** |
| `Last14` (step 30) | 3.698 | 0.1386 | 51.56% | 61.46% | 65.62% |
| `Full-28` (step 30) | 4.918 | 0.2255 | **60.94%** | **67.19%** | **69.79%** |

---

## Repository Layout

```text
neural-grafts/
├── README.md              # Overview and audited summary tables
├── baselines.json         # Pinned upstream URLs and commit SHAs for all official baselines
├── pyproject.toml         # Python / pytest configuration
├── src/                   # Experiment, training, BF16 merge audit, Triton readout, and eval code
├── tests/                 # Unit test suite
├── splits/                # Frozen dataset split manifests (support120, dev64, locked256)
└── results/               # SHA-256 audited markdown reports and summary JSONs (Turns 29–43)
```

*Note: Large raw rollout dumps, model weights, checkpoints (`*.safetensors`, `*.pt`), and third-party baseline checkouts are intentionally excluded to keep the repository lightweight and clean.*

---

## Running Unit Tests

```bash
python3 -m pytest -q tests/test_turn42_*.py tests/test_turn43_*.py
```
