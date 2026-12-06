# MATH Level 5 锁定评估

2026-12-04 22:22（北京时间）按 Turn 29 授权冻结。256 道非多选 Level 5 题按原测试划分和题序导出。120 support、64 dev 和 256 test 共 440 个不同题目。所有方法设置沿用独立 dev 或既有协议，锁定结果不参与参数选择。

## 哈希回执

- [冻结清单](inputs/math_l5_locked_protocol_turn29.json)绑定题序、计时口径、作者提交、关闭的开发分支及 37 份源工件。
- [SHA-256 校验表](inputs/SHA256SUMS)绑定冻结清单、256 题导出及 RandOpt 作者格式输入。
- [A6000 官方入口脚本校验表](official_runner_sha256sums.txt)单列实现哈希。各 BKS 启动回执另外记录实际 runner 与数据清单哈希。

## 面板和计时

| 分组 | 卡位 | 固定对照及计时范围 |
|---|---|---|
| Base 生产前沿和出口读出 | BKS GPU1 | 原生 vLLM，同卡 K1/4/8/12/20。K20 的 self-certainty、平均 log-prob、精确退场与官方 CISC 复用同一份票箱。逐票读出额外开销单列。固定票箱证书记录复算的 winner 等价。 |
| 出口可约简性 | BKS GPU2 | 同一 Torch BF16/PEFT 运行时。Base 共用首波四票，每个第二波至多四票、共 4,096 tokens。8 臂为 Base、PEFT、LoRA Rank-0/8、l14 正/反号以及残差 Rank-0/8。两份 Rank-8 均为原 support 拟合的等权控制器。固定前缀 KL 与自由生成分别计时。 |
| 官方 CAA | BKS GPU3 | 固定归档向量，原生 top-1 Base、+1、−1。同题共享冻结种子。TP1 单卡串行，初始化及历史向量拟合单列。 |
| 官方 RandOpt | A6000 空卡队列 | N=8、Top-4，120 support。官方 GPU 快照与 7B 权重同时驻留需要超过单张 3090 容量。 |
| 官方 Logit PSV | A6000 空卡队列 | N=8、Top-4，24 support。复用通过验证的 CUDA 12.8 钉版作者环境。BKS 当前驱动 API 为 12070。 |

同卡对比在各表块内部。入口、生成策略与引擎在块间保留各自账本，汇总统一规范化得分时保留作者原生判分。CAA 编译和 Lever 1 的 dev 结论留在开发账本。CASE 官方特征提取缺件状态单列。Countdown 3090 前沿使用已完成的独立任务账本。
