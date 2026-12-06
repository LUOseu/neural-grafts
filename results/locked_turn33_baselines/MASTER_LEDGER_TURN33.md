# Master Ledger — locked MATH L5 256

所有 MATH 主块使用同一组 256 道冻结题。以下在线 GPU-hour 来自各自运行回执。Qwen 与 Llama 的 K20 前缀回放、真机不同 K 批量生成、官方基线原生评分，以及 Countdown/GSM8K 外部参照分别记账。

冻结协议 SHA-256 `d039526fff98cd65e581baad8c049a2dba6d115c57cd6819763feb28fe0e9d86`。题集 SHA-256 `b923c3ca9f4289874027678f0f2aac44e1d93bcf5475b6dc3c2a8703763c6414`。 [冻结协议](inputs/math_l5_locked_protocol_turn29.json) · [机器读总账](MASTER_LEDGER_TURN33.json) · [输出校验](MASTER_LEDGER_TURN33.sha256)

## 平台与推理后端

| 数据块 | 实测平台 | 推理/测量环境 |
|---|---|---|
| qwen 原生 K 曲线 | BKS GPU1 · NVIDIA GeForce RTX 3090 | vLLM 0.8.5.post1 (V1=0) · Torch 2.6.0+cu124 · CUDA 12.4 |
| llama 原生 K 曲线 | BKS GPU1 · NVIDIA GeForce RTX 3090 | vLLM 0.8.5.post1 (V1=0) · Torch 2.6.0+cu124 · CUDA 12.4 |
| Track2 gpu2 | BKS GPU2 · RTX 3090 | Hugging Face BF16 SDPA · Torch 2.6.0+cu124 · Transformers 4.52.0.dev0 · 官方 PEFT 0.15.2 |
| Track2 gpu0 | BKS GPU0 · RTX 3090 | Hugging Face BF16 SDPA · Torch 2.6.0+cu124 · Transformers 4.52.0.dev0 · 官方 PEFT 0.15.2 |
| CAA | BKS GPU3 · RTX 3090 | 官方 CAA 原生 Hugging Face BF16 逐题生成 · author top-k 1 |
| randopt | OAB · RTX A6000 | 官方原生 vLLM 0.22.1 · Torch 2.11.0 · Transformers 5.11.0 |
| logit_psv | OAB · RTX A6000 | 官方原生 vLLM 0.19.0 · Torch 2.10.0+cu128 · Transformers 4.57.6 |

MATH 置信度轨迹后读出采用原生 token ID 的 BF16 Hugging Face SDPA 前向。成本留在各自平台和账本口径。

## MATH 原生生成与同票箱读出

### Qwen2.5-7B-Instruct

| 独立真机 K | 规范化准确率 / 覆盖 % | Strict 准确率 / 覆盖 % | 生成 token | GPU-hour | 规范化 Δ vs 原生 K20 pp [95% CI] |
|---:|---:|---:|---:|---:|---|
| 1 | 50.39 / 50.39 | 51.17 / 51.17 | 188,968 | 0.05429 | -7.42 [-12.11, -2.34] |
| 4 | 53.12 / 64.84 | 53.91 / 66.02 | 737,303 | 0.13627 | -4.69 [-8.98, -0.39] |
| 8 | 57.81 / 75.00 | 58.59 / 76.17 | 1,494,443 | 0.25973 | +0.00 [-3.12, +3.12] |
| 12 | 58.20 / 72.66 | 59.77 / 74.61 | 2,235,244 | 0.37596 | +0.39 [-2.34, +3.12] |
| 20 | 57.81 / 76.56 | 58.98 / 78.91 | 3,724,922 | 0.61384 | +0.00 [+0.00, +0.00] |

成本采用连续批量原生生成与同批计时。独立 K 的区间按相同题目配对，票箱由各自独立调度生成。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track1/native/summary.json)

| 同 K20 票箱前缀 | 规范化均匀 % | 规范化 certainty % | Δ pp [95% CI] | 救 / 损 | Certainty 平均认证调用 | 翻转 |
|---:|---:|---:|---|---:|---:|---:|
| k1 | 45.31 | 45.31 | +0.00 [+0.00, +0.00] | 0/0 | 1.000 | 0 |
| k4 | 51.95 | 54.30 | +2.34 [+0.39, +4.69] | 7/1 | 3.586 | 0 |
| k8 | 55.47 | 53.91 | -1.56 [-3.52, +0.00] | 1/5 | 6.707 | 0 |
| k12 | 56.64 | 55.86 | -0.78 [-1.95, +0.00] | 0/2 | 9.824 | 0 |
| k20 | 57.81 | 57.42 | -0.39 [-1.95, +0.78] | 1/2 | 16.199 | 0 |

K20 生成 0.61384 GPU-hour，归档轨迹读出增量 0.31885 GPU-hour，另记冷启动秒数 —。认证是离线回放，尚无实测在线节省。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track1/readout/summary.json)

### Llama-3.1-8B-Instruct

| 独立真机 K | 规范化准确率 / 覆盖 % | Strict 准确率 / 覆盖 % | 生成 token | GPU-hour | 规范化 Δ vs 原生 K20 pp [95% CI] |
|---:|---:|---:|---:|---:|---|
| 1 | 18.75 / 18.75 | 19.14 / 19.14 | 243,495 | 0.10767 | -9.77 [-14.45, -5.08] |
| 4 | 23.05 / 36.33 | 24.61 / 37.50 | 999,789 | 0.38796 | -5.47 [-10.16, -0.78] |
| 8 | 26.95 / 43.75 | 27.34 / 44.14 | 1,999,540 | 0.75764 | -1.56 [-5.86, +2.73] |
| 20 | 28.52 / 55.86 | 30.86 / 57.81 | 4,973,315 | 1.86111 | +0.00 [+0.00, +0.00] |

成本采用连续批量原生生成与同批计时。独立 K 的区间按相同题目配对，票箱由各自独立调度生成。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn31_llama_replication/native/summary.json)

| 同 K20 票箱前缀 | 规范化均匀 % | 规范化 certainty % | Δ pp [95% CI] | 救 / 损 | Certainty 平均认证调用 | 翻转 |
|---:|---:|---:|---|---:|---:|---:|
| k1 | 17.97 | 17.97 | +0.00 [+0.00, +0.00] | 0/0 | 1.000 | 0 |
| k4 | 21.48 | 24.22 | +2.73 [+0.00, +5.47] | 10/3 | 3.887 | 0 |
| k8 | 24.22 | 24.22 | +0.00 [-2.73, +2.73] | 6/6 | 7.574 | 0 |
| k20 | 28.52 | 29.69 | +1.17 [-0.78, +3.12] | 5/2 | 18.621 | 0 |

K20 生成 1.86111 GPU-hour，归档轨迹读出增量 0.45288 GPU-hour，另记冷启动秒数 4.57。认证是离线回放，尚无实测在线节省。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn31_llama_replication/readout/summary.json)

### Qwen K20 官方 CISC

| 判分 | 同票箱作者均匀 / CISC | Δ pp [95% CI] | 救 / 损 |
|---|---:|---|---:|
| native | 145/256 / 145/256 | +0.00 [-1.56, +1.56] | 2/2 |
| normalized | 148/256 / 148/256 | +0.00 [-1.56, +1.56] | 2/2 |

原生二元置信度读取额外消耗 0.36797 GPU-hour，未重新生成答案。作者判分保留为 native。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track1/cisc/summary.json)

### 读出机制核对

| 模型 | K | 变化中严格并列破平 | 覆写原唯一多数 | 精确配对 p |
|---|---:|---:|---:|---:|
| qwen | k4 | 40/40 | 0 | 0.0703 |
| qwen | k20 | 9/9 | 0 | 1.0000 |
| llama | k4 | 95/95 | 0 | 0.0923 |
| llama | k20 | 55/55 | 0 | 0.4531 |

| 模型 | K20 mixed-MV-win AUROC [95%] | K20 mixed aggregation-loss AUROC [95%] |
|---|---|---|
| qwen | 0.670 [0.623, 0.716] (n=101) | 0.519 [0.452, 0.585] (n=48) |
| llama | 0.727 [0.689, 0.764] (n=65) | 0.515 [0.446, 0.582] (n=70) |

| 模型 | 奇偶交错 MV-win AUROC [95%] | 奇偶交错聚合失败 AUROC [95%] |
|---|---|---|
| qwen | 0.664 [0.611, 0.716] (n=79) | 0.542 [0.475, 0.613] (n=41) |
| llama | 0.687 [0.630, 0.741] (n=63) | 0.613 [0.542, 0.684] (n=43) |

交错检验用半箱分层、另半箱测量，且两个半箱均须混合。Llama 失败层分数由全票箱 0.515 变为交错 0.613，题集也变化。 因此“失败层恒等随机”超出证据。[规范分层审计](../gpu_runs/method_sprint/stratified_readout_audit.json)

qwen 的独立原生 K4 与 K20 前缀 K4 有 427/1024 张规范化票不一致。 K20 缺失 pre-boxed 分数 82/5120。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track1/readout/summary.json)
llama 的独立原生 K4 与 K20 前缀 K4 有 743/1024 张规范化票不一致。 K20 缺失 pre-boxed 分数 1216/5120。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn31_llama_replication/readout/summary.json)

## MATH Qwen 深层与输出控制

| 真机 | 臂 | 规范化准确 / 覆盖 % | Strict 准确 / 覆盖 % | 规范化 Δ vs 同卡 Base pp [95% CI] | Strict Δ [95% CI] | 覆盖救 / 损 | suffix GPU-hour | 同卡 Base4+suffix GPU-hour |
|---|---|---:|---:|---|---|---:|---:|---:|
| gpu2 | [base](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2/contrasts/base.json) | 56.25/69.53 | 57.42/71.09 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0/0 | 1.33402 | 2.84412 |
| gpu2 | [peft12](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2/contrasts/peft12.json) | 55.08/70.31 | 56.25/71.09 | -1.17 [-4.30, +1.56] | -1.17 [-4.30, +1.56] | 13/11 | 1.17861 | 2.68871 |
| gpu2 | [lora_rank0](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2/contrasts/lora_rank0.json) | 55.86/69.92 | 57.03/71.48 | -0.39 [-3.52, +2.34] | -0.39 [-3.52, +2.34] | 9/8 | 1.35347 | 2.86357 |
| gpu2 | [lora_rank8](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2/contrasts/lora_rank8.json) | 55.86/67.97 | 57.03/69.14 | -0.39 [-3.52, +2.73] | -0.39 [-3.52, +2.73] | 9/13 | 1.37915 | 2.88925 |
| gpu0 | [base](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2_residual_split/contrasts/base.json) | 56.25/69.53 | 57.42/71.09 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0/0 | 1.33215 | — |
| gpu0 | [residual_plus](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2_residual_split/contrasts/residual_plus.json) | 55.86/70.70 | 56.25/72.66 | -0.39 [-3.12, +2.35] | -1.17 [-4.30, +1.95] | 12/9 | 1.42373 | — |
| gpu0 | [residual_minus](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2_residual_split/contrasts/residual_minus.json) | 55.47/69.14 | 56.64/70.70 | -0.78 [-3.91, +1.95] | -0.78 [-3.91, +1.95] | 9/10 | 1.14199 | — |
| gpu0 | [residual_rank0](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2_residual_split/contrasts/residual_rank0.json) | 54.69/69.92 | 56.25/71.09 | -1.56 [-5.08, +1.95] | -1.17 [-4.70, +2.34] | 12/11 | 1.32935 | — |
| gpu0 | [residual_rank8](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2_residual_split/contrasts/residual_rank8.json) | 54.69/68.75 | 55.86/70.31 | -1.56 [-5.08, +1.95] | -1.56 [-5.08, +1.95] | 7/9 | 1.33361 | — |

共享 Base4 在 GPU2 实测 1.51010 GPU-hour。GPU0 借用该票箱提供质量比较，GPU0 的成本仅计同卡 suffix。 双卡 Base suffix 的 64 批、1015 票及 694,476 token 逐行一致， GPU0 wall 差 -0.140%。[跨卡 Base 核验](track2_base_suffix_crosscard_audit.json)

| 固定前缀 T | 臂 | KL(Base‖臂) | KL(教师‖控制器) | argmax 变化 | 复现教师变化 % | 最重 1% KL 质量 | 最重 5% KL 质量 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1.0 | peft12 | 0.01217 | — | 176 | — | 34.1% | 73.8% |
| 1.0 | residual_plus | 0.01481 | — | 167 | — | 37.2% | 77.5% |
| 1.0 | residual_minus | 0.01592 | — | 172 | — | 38.8% | 77.7% |
| 1.0 | lora_rank0 | 0.01287 | 0.02462 | 188 | 29.0 | 37.3% | 79.1% |
| 1.0 | lora_rank8 | 0.01241 | 0.02367 | 185 | 30.1 | 41.1% | 79.9% |
| 1.0 | residual_rank0 | 0.01359 | 0.02507 | 189 | 29.9 | 37.3% | 77.7% |
| 1.0 | residual_rank8 | 0.01316 | 0.02286 | 175 | 31.1 | 36.2% | 79.3% |
| 0.6 | peft12 | 0.01823 | — | 176 | — | 44.9% | 85.9% |
| 0.6 | residual_plus | 0.02304 | — | 167 | — | 48.8% | 87.7% |
| 0.6 | residual_minus | 0.02542 | — | 172 | — | 49.4% | 88.2% |
| 0.6 | lora_rank0 | 0.02191 | 0.03923 | 188 | 29.0 | 48.4% | 89.1% |
| 0.6 | lora_rank8 | 0.02123 | 0.03770 | 185 | 30.1 | 51.1% | 89.6% |
| 0.6 | residual_rank0 | 0.02320 | 0.04150 | 189 | 29.9 | 46.9% | 88.2% |
| 0.6 | residual_rank8 | 0.02263 | 0.03785 | 175 | 31.1 | 45.9% | 89.4% |

固定前缀覆盖 256 题、8192 个位置，校验了基座恢复和未合并 PEFT 权重哈希。 KL 审计独立于在线计时。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_track2/fixed_prefix.json)

## MATH Qwen 官方基线

### BKS CAA 同卡原生 top-1

| 臂 | 规范化 / Strict 正确数 | 生成 token | serial GPU-hour | P50 / P95 秒 |
|---|---:|---:|---:|---:|
| base | 116/117 | 186,161 | 1.21092 | 15.37/33.26 |
| positive | 125/125 | 182,065 | 1.19264 | 14.95/30.61 |
| negative | 120/120 | 186,497 | 1.20973 | 15.46/31.66 |

| 配对 | 规范化 Δ pp [95% CI] | Strict Δ pp [95% CI] | 规范化 精确双侧 p |
|---|---|---|---:|
| positive_vs_base | +3.52 [-0.78, +7.81] | +3.12 [-1.17, +7.42] | 0.1496 |
| positive_vs_negative | +1.95 [-2.73, +7.03] | +1.95 [-2.73, +7.03] | 0.5327 |
| negative_vs_base | +1.56 [-2.73, +5.86] | +1.17 [-3.12, +5.86] | 0.6076 |

CAA 保留原生单题 top-1，GPU-hour 为聚合单题请求时间。随机干预仅有 dev 对照。[源回执](../gpu_runs/method_sprint/bks/math_l5_locked_turn29_caa/summary.json)

### A6000 官方 RandOpt 与 Logit PSV

| 原生实现 | K | 作者准则 % | 公共规范化准确 / 覆盖 % | 规范化 Δ vs 该实现的贪心 Base pp [95% CI] | 完整运行 GPU-hour |
|---|---:|---:|---:|---|---:|
| [randopt](../gpu_runs/method_sprint/a6000/math_l5_locked_turn29_randopt/summary.json) | 1 | 45.70 | 44.92/44.92 | -7.03 [-12.50, -1.95] | 0.30211 |
| [randopt](../gpu_runs/method_sprint/a6000/math_l5_locked_turn29_randopt/summary.json) | 2 | 45.70 | 45.31/56.64 | -6.64 [-11.72, -1.56] | 0.30211 |
| [randopt](../gpu_runs/method_sprint/a6000/math_l5_locked_turn29_randopt/summary.json) | 4 | 53.91 | 53.12/62.89 | +1.17 [-3.52, +5.86] | 0.30211 |
| [logit_psv](../gpu_runs/method_sprint/a6000/math_l5_locked_turn29_logit_psv/summary.json) | 1 | 46.09 | 45.31/45.31 | -5.47 [-10.94, +0.00] | 0.23990 |
| [logit_psv](../gpu_runs/method_sprint/a6000/math_l5_locked_turn29_logit_psv/summary.json) | 2 | 46.09 | 45.31/54.69 | -5.47 [-10.94, +0.00] | 0.23990 |
| [logit_psv](../gpu_runs/method_sprint/a6000/math_l5_locked_turn29_logit_psv/summary.json) | 4 | 49.61 | 49.22/62.50 | -1.56 [-7.03, +3.91] | 0.23990 |

两条 A6000 轨迹遵循各自原生 prompt、搜索、解码及评分。成本是每次运行共用的搜索和生成总墙钟。RandOpt 成功重试调度器的 GPU 准入阈值发生变化，方法代码及已冻结题集 SHA-256 保留在原始签名和成功派发回执。

## Countdown 独立外部参照

| 固定 20 票格 | T | 准确 % | 覆盖 % | 聚合损失 pp | 错误相关 | Δ vs 归档 Base K50 pp [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| base_1x20 | 0.3 | 63.28 | 75.00 | 11.72 | 0.485 | -1.95 [-5.86, +1.95] |
| top_2x10 | 0.3 | 63.28 | 73.44 | 10.16 | 0.485 | -1.95 [-5.47, +1.95] |
| top_4x5 | 0.3 | 64.45 | 74.61 | 10.16 | 0.459 | -0.78 [-4.69, +3.12] |
| top_5x4 | 0.3 | 64.84 | 75.00 | 10.16 | 0.445 | -0.39 [-4.30, +3.52] |
| top_10x2 | 0.3 | 63.67 | 75.00 | 11.33 | 0.442 | -1.56 [-5.08, +1.95] |
| top_20x1 | 0.3 | 62.50 | 75.39 | 12.89 | 0.439 | -2.73 [-6.25, +0.78] |
| top_20x1_greedy | 0.0 | 63.28 | 72.27 | 8.98 | 0.459 | -1.95 [-5.86, +1.95] |
| tandem_2x10 | 0.3 | 63.28 | 73.44 | 10.16 | 0.485 | -1.95 [-5.47, +1.95] |
| tandem_4x5 | 0.3 | 64.45 | 74.61 | 10.16 | 0.452 | -0.78 [-5.08, +3.52] |
| tandem_5x4 | 0.3 | 63.28 | 75.00 | 11.72 | 0.453 | -1.95 [-5.86, +2.34] |
| tandem_10x2 | 0.3 | 62.89 | 75.00 | 12.11 | 0.447 | -2.34 [-6.25, +1.17] |
| tandem_20x1 | 0.3 | 64.84 | 76.17 | 11.33 | 0.450 | -0.39 [-4.30, +3.12] |
| tandem_20x1_greedy | 0.0 | 64.45 | 73.05 | 8.59 | 0.464 | -0.78 [-4.69, +3.12] |
| random_2x10 | 0.3 | 63.67 | 71.88 | 8.20 | 0.497 | -1.56 [-5.08, +1.95] |
| random_4x5 | 0.3 | 62.50 | 72.66 | 10.16 | 0.500 | -2.73 [-6.25, +0.78] |
| random_5x4 | 0.3 | 64.45 | 73.05 | 8.59 | 0.489 | -0.78 [-4.30, +2.73] |
| random_10x2 | 0.3 | 64.45 | 73.05 | 8.59 | 0.479 | -0.78 [-4.69, +2.73] |
| random_20x1 | 0.3 | 64.06 | 74.61 | 10.55 | 0.443 | -1.17 [-4.69, +2.34] |
| random_20x1_greedy | 0.0 | 63.28 | 74.22 | 10.94 | 0.454 | -1.95 [-5.86, +1.95] |

归档 Base K50 为 65.23%。19 格累计各自使用的票箱结果，各臂独立线上 GPU-hour 未实测。 [源回执](../gpu_runs/method_sprint/locked_countdown_verdict.json)

| BKS 官方 LoRARequest 三臂 | 准确率 % | 实测在线 GPU-hour | 生成 token | 峰值设备占用 MiB |
|---|---:|---:|---:|---:|
| base_k10_batched | 57.03 | 0.19367 | 1,176,218 | 20021 |
| base_k50_batched | 65.23 | 1.05852 | 7,014,490 | 20021 |
| tandem10_uniform_exact | 58.20 | 0.34271 | 1,382,693 | 19831 |

同卡 Tandem 相对 Base K50 的 Δ 为 -7.03 [-11.33, -2.73] pp。GPU-hour 下降同时准确率下降，正式非劣判断为 False。 [源回执](../gpu_runs/method_sprint/bks/bks_3090_frontier/summary.json)

| BKS 正式 11 臂 | 准确率 % | 服务 GPU-hour | 翻转 |
|---|---:|---:|---:|
| base_k10_batched | 56.25 | 0.31705 | None |
| base_k10_exact | 57.03 | 0.44730 | 0 |
| base_k50_batched | 62.11 | 1.48701 | None |
| base_k50_exact | 64.06 | 1.98942 | 0 |
| top10_uniform_exact | 53.12 | 2.08511 | 0 |
| tandem10_uniform_exact | 57.03 | 2.08071 | 0 |
| tandem10_softmax_exact | 59.77 | 2.07620 | 0 |
| random_pool_top10_exact | 60.16 | 2.11957 | 0 |
| top10_uniform_exact_mixed | 56.64 | 1.06715 | 0 |
| tandem10_uniform_exact_mixed | 56.25 | 1.06910 | 0 |
| tandem10_softmax_exact_mixed | 58.98 | 1.06680 | 0 |

[独立正式 11 臂、离线发现与回收测算](../gpu_runs/bks_lora_campaign/qwen_countdown_seed2861/serving/summary.json)

| Countdown K50 同票箱读出 | 准确率 % | 覆盖 % | 聚合损失 pp | 回放调用 | Δ vs 同票箱均匀 pp [95% CI] |
|---|---:|---:|---:|---:|---|
| uniform | 62.89 | 80.08 | 17.19 | 40.637 | +0.00 [+0.00, +0.00] |
| length_logprob | 63.67 | 80.08 | 16.41 | 42.090 | +0.78 [+0.00, +1.95] |
| hidden | 68.36 | 80.08 | 11.72 | 46.785 | +5.47 [+1.56, +9.38] |
| simple_confidence | 69.53 | 80.08 | 10.55 | 46.871 | +6.64 [+2.73, +10.55] |
| prompt_verifier_first | 80.08 | 80.08 | 0.00 | 14.500 | +17.19 [+12.89, +21.88] |

公开验证器优先命中是 Countdown 任务专属读出，占用这份完整归档而回放调用。[源回执](../gpu_runs/method_sprint/bks/bks_3090_frontier/countdown_k50_full_readout.json)

## GSM8K 判分格式诊断

| 口径 | 票箱读出 | 准确率 % | 覆盖 % | 聚合损失 pp | Δ vs 同口径均匀 pp [95% CI] |
|---|---|---:|---:|---:|---|
| official | uniform | 91.02 | 95.31 | 4.30 | +0.00 [+0.00, +0.00] |
| official | simple_confidence | 91.02 | 95.31 | 4.30 | +0.00 [+0.00, +0.00] |
| official | length_logprob | 91.02 | 95.31 | 4.30 | +0.00 [+0.00, +0.00] |
| official | hidden | 92.58 | 95.31 | 2.73 | +1.56 [+0.39, +3.12] |
| numeric | uniform | 94.14 | 96.09 | 1.95 | +0.00 [+0.00, +0.00] |
| numeric | simple_confidence | 94.14 | 96.09 | 1.95 | +0.00 [+0.00, +0.00] |
| numeric | length_logprob | 94.14 | 96.09 | 1.95 | +0.00 [+0.00, +0.00] |
| numeric | hidden | 93.36 | 96.09 | 2.73 | -0.78 [-1.95, +0.00] |

官方口径的 4 次 hidden 救题全部是已数值等价的格式差异。规范化重分组后 hidden 相对均匀为 −0.78 pp。[源回执](../gpu_runs/method_sprint/gsm8k_format_audit.json)

机器读账本封存 2,485 个经 SHA-256 核验的源文件。
