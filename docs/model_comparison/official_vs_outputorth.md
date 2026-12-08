# Matched Model Comparison

主对照使用训练 Seed 44 的 E80 EMA、开发起点 18240–18279、每起点三份配对噪声。G2 比本地 Official-MLP-8L 高 **34.17 pp**，95% CI **[+25.83, +42.50]**。 [协议](../../results/evidence/official_comparison/protocol.json) · [原始 360 回合](../../results/evidence/official_comparison/episodes.json) · [只读复算](../../results/evidence/official_comparison/analysis.json)

| 模型 | 全批成功 | A 段 18240–18259 | B 段 18260–18279 | 达 ≥90% 后严格成功 | 平均峰值 / 峰末回落 |
|---|---:|---:|---:|---:|---:|
| Official-MLP-8L | 8/120 | 4/60 | 4/60 | 8/21（38.10%） | 67.72% / 14.49 pp |
| OutputOrth-G2 | 49/120 | 27/60 | 22/60 | 49/99（49.49%） | 92.33% / 4.18 pp |
| E1-8L | 60/120 | 27/60 | 33/60 | 60/103（58.25%） | 91.86% / 4.12 pp |

## Fairness and interpretation

- **数据匹配。** 同一 PushT Zarr、episode 划分 Seed 42、185/21 条示教、21,739/2,469 训练/验证滑窗。归一化 buffer 和固定验证噪声指纹一致。 [数据证据](../../results/evidence/official_comparison/data_fingerprint.json)
- **训练预算匹配。** Batch 32、末批 11，80 epochs、54,400 次 AdamW 和 EMA 更新。原审计核验了实际批序、训练 `z/t` 和逐步 LR。Official 的 Dropout 使用额外隔离随机流。 [训练指标](../../results/evidence/official_comparison/training_diagnostic.json) · [R1 配置](../../configs/r1.yaml)
- **闭环案例匹配。** `noise_seed = 1_700_000 + env_seed + offset`，offset 为 0/1000/2000。逐回合的初始 5 维状态完全匹配。同一环境、CPU、H/E/K=8/8/40，300 步上限，严格峰值覆盖率 `>0.95`。 [冻结协议](../../results/evidence/official_comparison/protocol.json) · [权重绑定](../../results/evidence/official_comparison/checkpoint_binding.json)
- **区间适用范围。** A/B 分层内以起点为单位抽取，每次保留三份噪声、所有模型响应，共 50,000 次，取 2.5/97.5 百分位。区间以固定 Seed 44 权重为条件。E1-8L−G2 为 +9.17 [−1.67, +20.00] pp。 [统计实现](../../src/statistics.py)
- **架构级差异。** Official 的完整结构包括输入和最终 LayerNorm、两处 Dropout、官方 s/t、正交 gain=1。E1-8L 属于本地消融分支。官方论文的完整训练管线和报告成绩超出本地速度场对照范围。 [模型定义](../architecture.md) · [上游网络](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/networks/mlp.py)

## Historical attribution

在历史 17960–17999 批次，原始 `OutputOrth` 组为 72/120，`Combined` 组为 52/120。前者的 E80 EMA SHA-256 以 `5b8bab03` 开头，后者以 `48a39d4a` 开头。「组合正交」在部分诊断归档中是来源目录标签。17960–17999 的 G2 独立复跑复现同一 72/120，同一批回合用于不同分析时保留其重复关系。 [原始组](../../results/evidence/m2_combined_orthogonal_seed44/episodes.json) · [原始绑定](../../results/evidence/m2_combined_orthogonal_seed44/checkpoint_binding.json) · [复跑核验](../../results/evidence/e1_8l_vs_g2_dev17960_seed44/checkpoint_binding.json)

Seed 45 的正式输出正交实验在 17920–17959 上为 55/120，对应 M2 49/120。其 gain 为 `0.579096165661986`，与 Seed 44 的 `0.5800915072562592` 遵循同一尺度匹配规则。这两批支持 G2 相对 M2 的多种子点估计，Official 的直接匹配证据只见于 Seed 44。 [Seed 45 原始回合](../../results/evidence/m2_output_orthogonal_seed45/episodes.json) · [权重清单](../../results/checkpoints.json)
