# Local Release Audit

2026 年 12 月 8 日 · 本地验收范围为 `PushT-FlowMatching-public/` 内的候选公开材料。

## Reproducibility checks

| 项目 | 结果 |
|---|---|
| 依赖与运行环境 | 使用 Python 3.10.21、PyTorch 2.7.0+cu128 和 [固定版本依赖表](../requirements.txt)。核验版本、导入及 `pip check`。CLI 训练与评估入口通过参数帮助检查。 |
| 数据下载 | 从 Diffusion Policy 的公开地址下载至临时目录，解码后的 `state`、`action`、`episode_ends` 与本地原始 Zarr 逐元素一致。公开加载器复现 21,739/2,469 个训练/验证窗及 G2 训练前张量哈希。 [下载与预处理](reproducibility.md) |
| 训练前张量 | Official Seed 44、G2 Seed 44/45、E1-8L Seed 44 和 R1 普通 MLP Seed 43 的 state dict SHA-256 均与归档一致。 |
| 权重与前向 | 四份核心历史 E80 EMA 文件哈希匹配，模型/种子元数据匹配且 state dict 严格加载。固定 CPU 输入上与各原模型实现的速度前向和 Euler 40 动作逐元素一致。 [权重清单](../results/checkpoints.json) |
| 数据与图表 | 29 条历史模型组汇总对应原始回合文件。主对照 360 个回合按冻结键复算为 8/49/60 次严格成功，三项配对区间与原档一致。四张图由该批数据和训练归档指标生成。 [公开汇总](../results/summary.csv) · [原始回合](../results/evidence/official_comparison/episodes.json) · [绘图脚本](../scripts/plot_results.py) |
| 视频 | 三段 MP4 源文件通过 SHA-256 核对，双画面由同起点的两条归档视频拼接。 [案例索引](../results/videos/cases.json) |
| 本轮实验预算 | 新训练更新、新闭环回合、独立测试回合均为 0。 |

## Publication safety checks

| 项目 | 核查范围与结果 |
|---|---|
| 凭据与个人信息 | 检查候选公开文本的常见服务令牌、密码或密钥赋值、私钥头、账号邮箱、本机用户名及用户目录/驱动器路径。首次扫描发现两份历史 JSON 的哈希字典使用已安装环境源码的绝对路径作键。公开副本将其改成相对标签，原始与公开文件哈希均入清单。复扫为零命中。 |
| Git 历史 | 原项目根目录无 Git 历史。历史目录内的第三方嵌套 Git 不属于公开版。公开版初始化为空的本地 `main`，无提交和远程；检查提交候选文件和忽略规则。 |
| 模型权重、数据与大小 | Git 候选为 115 个文件，约 10.17 MiB。单文件最大为约 0.96 MiB 的逐回合 JSON。中间模型、最终模型、原始示教、完整训练日志、视频缓存和打包文件均在忽略规则或目录边界之外。 [忽略配置](../.gitignore) · [候选目录树](project_tree.md) |
| 许可证 | 原样保留上游 Much Ado MIT 文本，区分上游模型、gym-pusht 依赖和外部数据来源。自研代码和实验材料的仓库级许可由项目所有者确认。 [来源声明](../NOTICE.md) |
| 可追溯性 | 逐项核验了 70 个归档文件及公开副本的 SHA-256。主对照权重、配置、逐回合数据和运行时指标可交叉核验。Git 属性保留按原始字节核验的存档文件换行并固定 Bash 脚本为 LF。 [证据清单](../results/source_manifest.json) · [Git 属性](../.gitattributes) |

## Outstanding items

- 项目所有者审阅展示措辞、演示视频、候选文件与自研代码的仓库级许可证。
- 决定发布时的署名和 Git 提交身份，再创建正式提交及远程仓库。
- 决定是否通过 Release 或模型托管服务提供四份核心 E80 EMA。当前只提供文件名、哈希和加载方法。
- 需在获批的后续运行中验证公开脚本的完整 CUDA 训练与闭环重跑。本轮完成的验证覆盖数据、初始化、权重加载、CPU 前向、采样与历史统计。
