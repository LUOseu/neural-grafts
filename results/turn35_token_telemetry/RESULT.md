# Track A K12 原生逐 token 读出

Qwen2.5-7B-Instruct，vLLM 0.8.5.post1 V0，BKS RTX 3090 GPU3。一张卡使用同一引擎顺序跑原有 MATH Level 5 支持集 120 题及 dev 64 题，每题 12 条轨迹。生成只加载这两个独立导出。

| 面板 | 题数 | 轨迹 | 已提交 token | 暖 GPU-s | 暖 GPU-h | 首框前信号缺失票 |
|---|---:|---:|---:|---:|---:|---:|
| support | 120 | 1,440 | 1,021,953 | 719.735 | 0.199926 | 12 |
| dev | 64 | 768 | 568,680 | 391.094 | 0.108637 | 15 |

合计 2,208 条轨迹、1,590,633 个已提交 token、1,110.829 暖 GPU-s。引擎初始化单列，为 29.584 秒。暖计时包含原生生成、评分与读出重建，回执写盘在计时之外。

在 32 行真实原始 logits 上，Triton 与 PyTorch FP32 的最大绝对差分别为 entropy 1.15e-07、certainty 3.81e-06、所选 token 原始 logprob 1.73e-06。稳定排序的 top-4 token ID 不一致行数为 0。4 条短烟测轨迹独立对照前后原生 token 序列完全相同。

正式采集逐票核验已提交 token ID，将每票恰好一个异步丢弃的末尾采样排除。分数取自原生 sampler 的未加温原始全词表 logits。正式 Track A 按预定方案关闭 top-k 保存，Track B 的接口支持稳定 top-4。每条正式票有完整 entropy、certainty、所选 token raw logprob 和预测步坐标。

CPU 复核核验 12 份回执 SHA-256、导出题目与种子绑定、评分别名、三个分数数组有限且对齐，首框回溯和计时可从原票复算。运行 verify_token_telemetry_turn35.py 可重做全部核验。GPU3 于 13:58:30 核验回到 1 MiB、0% 利用率。
