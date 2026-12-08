# Flow Matching for Robotic Manipulation

**Official Reproduction and Architecture Optimization on PushT**

> **OutputOrth-G2 历史开发集最高严格成功率 · 60.00%（72/120）**
>
> 开发起点 **17960–17999** · 训练 Seed 44 · E80 EMA。 [原始逐回合记录](results/evidence/m2_combined_orthogonal_seed44/episodes.json)

从 Much Ado About Noising 官方 MLP 架构出发，在 PyTorch 中复现 8×512 Residual MLP，并设计 6×512 的 **OutputOrth-G2**。在共用开发批 **18240–18279** 上，G2 相对本地官方架构复现的严格成功率提高 **34.17 个百分点**，参数量减少 **25.46%**。输出头初始化的两次单变量消融在 Seed 44、45 上均取得正向点估计。 [同批原始回合](results/evidence/official_comparison/episodes.json) · [比较审计](docs/model_comparison/official_vs_outputorth.md)

> **English abstract.** We reproduce the Much Ado About Noising MLP architecture within a local, state-based PushT Flow Matching pipeline. OutputOrth-G2 achieved a historical best of 60.00% (72/120) on development starts 17960–17999. On the matched development starts 18240–18279 (training seed 44), G2 achieved 49/120 versus 8/120 for the local official-architecture reproduction. The paired gain is 34.17 percentage points (95% CI 25.83–42.50), with 25.46% fewer parameters. The claim is scoped to the local training and evaluation protocol.

## Project Overview

PushT 要求二维推杆把 T 形物块推到目标位姿。策略从当前 5 维状态生成未来 8 步动作，执行后重规划。项目考察残差 MLP 的深度与宽度、速度场的时间条件，以及初始化如何影响闭环覆盖率。对照复现沿用本地数据、速度 MSE 和 Euler 采样，比较范围为本地架构实验。官方论文报告的训练管线与成绩属于另一实验口径。

## Key Results

### Closed-Loop Success

训练 Seed 44 · E80 EMA · 每批 40 个起点，每起点三份噪声。

| 开发批次 | 模型 | 严格成功（峰值覆盖率 >95%） | 平均峰值 | 平均峰末回落 | 参数量 |
|---|---|---:|---:|---:|---:|
| 18240–18279 · 同批对照 | Official-MLP-8L | 6.67%（8/120） | 67.72% | 14.49 pp | 16.99M |
| 18240–18279 · 同批对照 | OutputOrth-G2 | 40.83%（49/120） | 92.33% | 4.18 pp | 12.66M |
| 18240–18279 · 同批对照 | E1-8L | 50.00%（60/120） | 91.86% | 4.12 pp | 16.99M |
| 17960–17999 · 历史最高 | OutputOrth-G2 | **60.00%（72/120）** | 93.49% | 3.53 pp | 12.66M |

![Strict success rates for the matched 18240–18279 batch and the separate G2 historical best of 60.00% on 17960–17999](results/figures/strict_success.png)

### Matched Development Comparison

下列配对差与置信区间使用 `18240–18279` 的共同起点和噪声。

| 配对比较 | 差值（pp） | 95% CI（pp） |
|---|---:|---:|
| OutputOrth-G2 − Official-MLP-8L | **+34.17** | **[+25.83, +42.50]** |
| E1-8L − Official-MLP-8L | +43.33 | [+32.50, +54.17] |
| E1-8L − OutputOrth-G2 | +9.17 | [−1.67, +20.00] |

E1-8L 对 G2 的区间跨零，该批证据不足以认定 E1-8L 优于 G2。 [共用开发协议](results/evidence/official_comparison/protocol.json) · [全部汇总](results/summary.csv)

![Paired effects and 95% bootstrap intervals](results/figures/paired_success_gain.png)

## Official vs. Proposed Architecture

| 组件 | Official-MLP-8L | OutputOrth-G2 | E1-8L |
|---|---|---|---|
| 残差块 | 8×512，扩张 4× | 6×512，扩张 4× | 8×512，扩张 4× |
| 时间条件 | `s/t` 各 128 维，线性频率 | `t` 32 维，对数频率 | `s/t` 各 128 维，线性频率 |
| 投影后 / 头前 LayerNorm | 两端均有 | 两端均无 | 两端均无 |
| Dropout | 每块两处，`p=0.1` | 0 | 0 |
| 速度头初始权重 | 行正交，gain 1 | 行正交，gain 约 0.58 | 继承 G2 E0 |

E1-8L 是 G2 派生的时间编码与深度分支。它继承 G2 的速度头，用岭回归将原单时间特征映射到 `s/t` 两槽，并追加两个残差块。各模型的块内 LayerNorm 均保留。 [可维护 Mermaid 架构图](docs/architecture.md) · [模型源码](src/models.py)

![Parameter counts of the official reproduction and G2](results/figures/model_complexity.png)

## Flow Matching Method

先在训练窗上计算状态与动作的 Z-score。对归一化示教动作块 $a$，采标准高斯 $z$ 和均匀时间 $t$，构造 $x_t=(1-t)z+ta$，预测速度 $a-z$。推理从高斯动作块出发，以 40 步 Euler 积分至 $t=1$，再还原为环境坐标。 [推导与实现](docs/flow_matching_theory.md)

## Architecture Optimization

在 M2 的 6×512 主干上，G2 只改变 E0 速度头权重。行正交 gain 按原权重 Frobenius 范数除以 $\sqrt{16}$ 计算。Seed 44/45 的单层消融分别从 51/120 到 67/120、从 49/120 到 55/120，两组采用各自同种子的 M2 和各自的开发批。95% CI 分别为 [0.00, +25.83]、[−7.50, +16.67] pp。 [Seed 44 逐回合](results/evidence/m2_output_orthogonal_seed44/episodes.json) · [Seed 45 逐回合](results/evidence/m2_output_orthogonal_seed45/episodes.json)

历史 RTX 5070 环境中，Seed 44 Official/G2 的训练用时为 **711.48/517.90 秒**，峰值已分配显存为 **456.47/357.44 MiB**。两组训练预算均为 80 轮、54,400 次更新。资源数据是归档实测值，随硬件、依赖和运行条件变化。 [训练归档指标](results/evidence/official_comparison/training_diagnostic.json)

![Training wall time and peak CUDA allocation](results/figures/training_resources.png)

## Ablation Studies

历史实验覆盖深度与宽度、时间维度、官方 `s/t`、两端 LayerNorm、FiLM、输入/输出正交、gain 和完整官方结构。保留负向结果与停止理由，例如附加 Final LayerNorm 的两组验证 MSE 降低，闭环成功率同时下降。 [实验历史、配对区间和决策](docs/experiment_history.md)

## Closed-loop Evaluation

CPU 推理，H/E/K 分别为 8/8/40，单回合上限 300 步。相同环境起点和噪声种子逐回合配对。95% 区间按开发 A/B 分层，使用 **50,000 次环境起点聚类配对 Bootstrap**，每次抽中的起点保留三份噪声和各模型结果。该区间描述固定训练权重下的起点变异。 [逐回合统计实现](src/statistics.py) · [评估口径](docs/model_comparison/official_vs_outputorth.md)

## Reproducibility

在项目根目录执行离线复算、绘图和 CPU 前向。需要权重的训练与闭环命令单独列在复现文档中。

```bash
python -m pip install -r requirements.txt
python -B -m scripts.analyze
python -B -m scripts.plot_results
python -B -m scripts.smoke
```

依赖以 Python 3.10 与 PyTorch 2.7.0 为基准。数据使用原发布方下载，历史 E80 EMA 文件可按模型、种子与 SHA-256 加载。 [安装、数据与命令](docs/reproducibility.md) · [项目目录树](docs/project_tree.md) · [历史权重清单](results/checkpoints.json) · [源文件与哈希](results/source_manifest.json)

## Failure Analysis

在开发起点 `18240`、噪声种子 `1718240` 的同起点示例中，G2 曾达到 92.99% 覆盖率，终点跌至 69.49%。Official 的峰值为 51.29%。下图为 G2 首次达到峰值时两个历史回放的同一仿真帧。 [双画面视频](results/videos/matched_initial_state_18240.mp4) · [G2 成功案例](results/videos/g2_success_18260.mp4) · [末端失败案例](results/videos/g2_terminal_failure_18240.mp4) · [失败分析](docs/failure_analysis.md)

![Same initial state and same noise, aligned archived snapshots](results/figures/matched_replay_frame.png)

## Limitations and Future Work

主对照仅覆盖一个训练种子、一个开发批和五维 PushT 状态。E1-8L 与 G2 的相对点估计在两个开发批中方向不同。完整官方对照同时改变深度、时间编码、LayerNorm、Dropout 和初始化，提升归因于整体配置。可验证的后续问题包括复现 Official 的跨种子表现、独立测试泛化和末端稳定性。 [公平性与适用范围](docs/model_comparison/official_vs_outputorth.md) · [发布审查和待办](docs/release_audit.md)

## References

- Much Ado About Noising，固定提交的 [MLP 源码](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/networks/mlp.py) 与 [配置快照](experiments/official_comparison/upstream_mlp.yaml)。
- Lipman et al. [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)。
- Chi et al. [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137)，PushT [示教数据](https://github.com/real-stanford/diffusion_policy#download-training-data) 与 [Gymnasium 环境](https://github.com/huggingface/gym-pusht)。
- [第三方来源与版权声明](NOTICE.md)。
