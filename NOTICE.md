# Source and License Notices

`src/models.py` 中的官方 MLP 及双 LayerNorm 残差块参考并移植自 Much Ado About Noising。完整网络依据提交 `9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4`，本地早期块移植记录对应 `5b1fbeede9e6ed9934dd20025be9fc13a84d6646`。保留上游 **Copyright (c) 2025 Chaoyi Pan** 与原始 MIT 许可证全文。`experiments/official_comparison/upstream_mlp.yaml` 为固定提交的配置快照。 [上游 MLP](https://github.com/simchowitzlabpublic/much-ado-about-noising/blob/9f28318b6f913dda9a63aa65cdab2f1bf4c2a0e4/mip/networks/mlp.py) · [MIT 原文](licenses/much-ado-MIT.txt)

`gym-pusht` 作为 Apache-2.0 依赖安装，环境代码由上游发布。本仓库的演示为该仿真环境的本地历史渲染。PushT 示教数据由 Diffusion Policy 项目提供，下载与使用遵循原发布方条款。 [gym-pusht 配置与许可证](https://github.com/huggingface/gym-pusht/blob/main/pyproject.toml) · [Diffusion Policy 数据说明](https://github.com/real-stanford/diffusion_policy#download-training-data)

自研代码和实验材料的仓库级公开许可待项目所有者选择。上游许可证继续适用于其代码与衍生部分。
