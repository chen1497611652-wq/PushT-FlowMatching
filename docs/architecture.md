# Architecture

三种核心策略均以当前 5 维 PushT 状态和当前 8×2 归一化动作块查询速度。形状、拼接次序和归一化位置与 checkpoint 兼容。 [公开模型实现](../src/models.py) · [官方配置快照](../experiments/official_comparison/upstream_mlp.yaml)

## Official-MLP-8L and OutputOrth-G2

```mermaid
flowchart TB
  subgraph O[Official-MLP-8L]
    direction TB
    OX["xₜ flatten · 16"] --> OC
    OS["s, t · 128 dims each<br/>linear frequencies 0…100 · s=t for velocity"] --> OC
    OO["state Z-score · 5"] --> OC
    OC["concat action, s, t, observation · 277"] --> OP["Linear 277 → 512<br/>orthogonal gain 1"]
    OP --> ON["Input LayerNorm → GELU"] --> OB["8 residual blocks · width 512 · dropout 0.1"] --> OF["Final LayerNorm"]
    OF --> OH["Linear 512 → 16 · orthogonal gain 1"] --> OV["reshape velocity · 8 × 2"]
    OF -.-> OSC["scalar head · 512 → 1 · zero initialized"]
  end
  subgraph G[OutputOrth-G2]
    direction TB
    GO["state Z-score · 5"] --> GC
    GX["xₜ flatten · 16"] --> GC
    GT["single t · 32 dims<br/>log-spaced 1…100 · phase 2πtf"] --> GC
    GC["concat observation, action, t · 53"] --> GP["Linear 53 → 512 · archived M2 initialization"]
    GP --> GB["6 residual blocks · width 512 · dropout disabled"]
    GB --> GH["Linear 512 → 16 · output weight row-orthogonal<br/>gain ≈ 0.58 · M2 bias preserved"]
    GH --> GV["reshape velocity · 8 × 2"]
  end
```

Official 的速度适配器给两个时间槽传入同一个 `t`。标量头初值为零，在本任务的速度 MSE 下无梯度。两者均在归一化动作空间积分，由 Euler 采样器反归一化。

## Shared Residual Block

```mermaid
flowchart LR
  X["h · 512"] --> N1["LayerNorm 512"] --> W1["Linear 512 → 2048"] --> A[GELU]
  A --> D1["Dropout slot 1"] --> N2["LayerNorm 2048"] --> W2["Linear 2048 → 512"]
  W2 --> D2["Dropout slot 2"] --> Y["add · 512"]
  X --> Y
```

块内两层 Linear 初始权重正交 gain=1，偏置为零。Official 的两个 Dropout 槽在训练时均为 0.1，G2 与 E1-8L 使用 `Identity`。E1-8L 保留 G2 的无外围层结构，把输入投影换成 277→512，使用 Official 的 `s/t` 特征和拼接顺序。投影的旧动作列、观测列和 bias 逐值保留。32 维旧时间投影经 4,097 点、岭系数 0.01 的 FP64 拟合后折半复制到两槽，速度头继承 G2 E0，新增两块各用隔离子种子构造。 [E1-8L 配置](../configs/e1_8l.yaml) · [初始化实现](../src/models.py)

`R1-Plain-MLP` 是历史 4×256 普通 SiLU MLP，使用 32 维单时间编码，用于说明深度路线的起点。主对照表固定使用三种核心网络。 [普通 MLP 配置](../configs/r1_plain_mlp.yaml)
