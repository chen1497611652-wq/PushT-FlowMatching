# Reproducibility

## Environment and offline commands

归档为 Python 3.10、PyTorch `2.7.0+cu128`、NumPy 2.2.6、gymnasium 0.29.1、gym-pusht 0.1.8、pymunk 6.11.1。训练是 CUDA FP32，闭环是 CPU。依赖版本见 [requirements.txt](../requirements.txt)。建议新建隔离 Python 3.10 环境，在本目录根运行。

```bash
# CPU-only for offline statistics and forward/sampling smoke tests
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -B -m scripts.analyze
python -B -m scripts.smoke

# Bash entry point also regenerates the four statistical figures
bash scripts/reproduce.sh
```

需要 CUDA 训练时，用支持 CUDA 12.8 的安装源替代 CPU 安装行。 [PyTorch 版本与平台说明](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Dataset

从 Diffusion Policy 公开入口下载 PushT 并解压。Bash 例子如下。Windows PowerShell 中将 `mkdir -p` 换为 `New-Item -ItemType Directory -Force`，使用 `curl.exe` 下载。

```bash
mkdir -p data
curl --fail --location https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip -o data/pusht.zip
python -m zipfile -e data/pusht.zip data
python -B -m scripts.smoke --data data/pusht/pusht_cchi_v7_replay.zarr
```

训练读取 `data/state`、`data/action` 和 `meta/episode_ends` 三个 Zarr 数组。原始记录含 25,650 个 5 维状态、对齐的 2 维动作和 206 条示教。先以 Seed 42 在 episode 级切分，再在每条示教内用 H=8 步长 1 滑窗。共 185/21 条训练/验证示教和 21,739/2,469 个完整动作窗，末尾短窗丢弃。归一化统计以训练窗为准，动作位置随窗口重叠计数。 [上游下载说明](https://github.com/real-stanford/diffusion_policy#download-training-data) · [分割与归一化实现](../src/data.py) · [数据指纹](../results/evidence/official_comparison/data_fingerprint.json)

## Archived checkpoints

权重清单列出四份 E80 EMA 的公开候选文件名、训练种子、SHA-256 和本地历史归档的相对索引。模型文件由项目所有者在批准后另行提供，可放在被 Git 忽略的 `checkpoints/`。加载器使用 `weights_only=True`，检查架构标签和训练种子，并严格匹配 state dict。传入 SHA-256 可校验整个文件。 [权重清单](../results/checkpoints.json)

本地原始归档可用于只读验证。例如 `ORIGINAL_ARCHIVE` 指向持有原项目子目录 `data/` 和 `outputs/` 的根目录。命令加载历史权重做 CPU 前向与 Euler 40，闭环环境无需启动。

```bash
python -B -m scripts.smoke --archive-root "$ORIGINAL_ARCHIVE" \
  --data "$ORIGINAL_ARCHIVE/data/pusht/pusht_cchi_v7_replay.zarr"
```

## Training and evaluation entry points

下列命令供确认后按需运行。各命令要求新输出目录。公开训练脚本保留 R1 训练窗、初始化、独立随机流、损失、AdamW、梯度裁剪、EMA 与步进余弦 LR，输出新的本地 checkpoint 和逐轮指标。旧实验的可视化、数据和闭环复算均直接使用归档数据。正向轻量验证已覆盖初始张量与加载后的前向，高成本训练和真实环境评估本次待验证。

```bash
python -B -m scripts.train --config configs/official_mlp_8l.yaml --output runs/official_seed44
python -B -m scripts.train --config configs/outputorth_g2.yaml --output runs/g2_seed44
python -B -m scripts.train --config configs/outputorth_g2.yaml --seed 45 --output runs/g2_seed45
python -B -m scripts.train --config configs/e1_8l.yaml --output runs/e1_8l_seed44
```

评估默认使用 Seed 44 共用开发协议。模型配置可替换为相应的三份 YAML。对历史权重，`--sha256` 取权重清单中的值。`--video` 记录冻结协议中的两个回放案例。重训权重的结果属于独立实验产物，历史指标可直接用 `scripts.analyze` 复算。

```bash
python -B -m scripts.evaluate --config configs/outputorth_g2.yaml \
  --checkpoint checkpoints/outputorth_g2_seed44_e80_ema.pt \
  --sha256 5b8bab03624809b14700c9572855d63fe3d5762b5c3b8706cf38cf3fb0fd30f0 \
  --output runs/eval_g2_seed44 --video

# Read-only statistics on a chosen pair of previously generated record files
python -B -m scripts.analyze --episodes runs/eval_official_seed44/episodes.json runs/eval_g2_seed44/episodes.json
```

## File layout

| 路径 | 内容 |
|---|---|
| `configs/` | 三个主模型、历史普通 MLP 和共享 R1 YAML |
| `src/data.py` | Zarr、episode 划分、滑窗、Z-score |
| `src/models.py` | 普通 MLP、Residual MLP、时间编码、正交初始化、权重加载 |
| `src/training.py` | FM loss、训练随机流、AdamW、EMA、checkpoint |
| `src/sampling.py` | CPU/CUDA 通用 Euler 采样 |
| `src/evaluation.py` | 冻结开发批闭环、动作裁剪、逐回合 JSON、可选录制 |
| `src/statistics.py` | 严格成功率、覆盖率、两开发分段、配对聚类 Bootstrap |
| `scripts/` | 训练、评估、统计、图表、smoke 与 Bash 复算 |
| `experiments/` | 按研究问题归类的历史原始汇总及上游 YAML |
| `results/` | 29 条汇总、历史逐回合证据、哈希清单、图表、视频 |
| `docs/` | 模型、理论、消融、失败、比较与公开审查 |
