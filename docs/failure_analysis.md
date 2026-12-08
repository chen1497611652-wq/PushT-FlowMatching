# Failure Analysis

## Archived replays

| 案例 | 模型 | 环境 / 噪声种子 | 峰值 / 末值覆盖率 | 链接 |
|---|---|---|---:|---|
| 成功推入目标 | OutputOrth-G2 | 18260 / 1718260 | 95.40% / 95.40% | [成功视频](../results/videos/g2_success_18260.mp4) |
| 达到近目标后回落 | OutputOrth-G2 | 18240 / 1718240 | 92.99% / 69.49% | [末端失败视频](../results/videos/g2_terminal_failure_18240.mp4) |
| 同初态、同噪声 | Official-MLP-8L | 18240 / 1718240 | 51.29% / 0.00% | [官方回放](../results/videos/official_matched_failure_18240.mp4) |

[左右拼接视频](../results/videos/matched_initial_state_18240.mp4) 的左侧为 Official，右侧为 G2。两段录像从环境 reset 开始按仿真帧对齐，截图取 G2 首次到达峰值的第 251 步。该案例两组均失败。 [原始回合](../results/evidence/official_comparison/episodes.json) · [演示索引](../results/videos/cases.json)

## Patterns across development cases

同一 G2 Seed 44 权重在五个历史开发批有 600 个回合，536 个曾达 90%，322 个严格成功。进入 90% 后的转化率为 60.07%。历史诊断对 214 个近成功失败逐步分析。按该诊断规则，120 个伴随接触回落，80 个出现低接触停滞，14 个主要存在残余位姿偏差。这是按覆盖率和接触时窗归类的仿真观测。 [诊断复放清单](../results/evidence/g2_near_success_diagnostics/replay_audit.json) · [诊断指标](../results/evidence/g2_near_success_diagnostics/diagnostic_metrics.json)

历史动态重规划实验将达到 90% 后的执行长度改为 E=4 或 E=2。全程 E=8、动态 E=4、动态 E=2 分别为 322/600、290/600、287/600。两支动态策略减少平均峰末回落，严格成功数同时减少。相对全程 E=8，两者成功率差为 −5.33 [−10.00, −0.67] 和 −5.83 [−10.33, −1.17] pp。公开主配置沿用 E=8。 [动态协议](../results/evidence/g2_near_goal_replan_ablation/protocol.json) · [配对结果](../results/evidence/g2_near_goal_replan_ablation/summary.json)
