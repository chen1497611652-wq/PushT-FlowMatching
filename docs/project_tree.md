# Project Tree

以下为本地 Git 提交候选目录树。源数据、模型权重与训练产物路径由忽略规则管理。

```text
PushT-FlowMatching-public/
├── configs/
│   ├── e1_8l.yaml
│   ├── official_mlp_8l.yaml
│   ├── outputorth_g2.yaml
│   ├── r1.yaml
│   └── r1_plain_mlp.yaml
├── docs/
│   ├── model_comparison/
│   │   └── official_vs_outputorth.md
│   ├── architecture.md
│   ├── experiment_history.md
│   ├── failure_analysis.md
│   ├── flow_matching_theory.md
│   ├── project_tree.md
│   ├── release_audit.md
│   └── reproducibility.md
├── experiments/
│   ├── architecture/
│   │   ├── depth512.json
│   │   ├── depth512_confirmation.json
│   │   ├── full_peripheral.json
│   │   ├── width512.json
│   │   ├── width512_confirmation.json
│   │   └── width768_dropout.json
│   ├── initialization/
│   │   ├── input_seed44.json
│   │   └── input_seed45.json
│   ├── normalization/
│   │   └── layernorm.json
│   ├── official_comparison/
│   │   └── upstream_mlp.yaml
│   └── time_embedding/
│       ├── time128.json
│       ├── time128_confirmation.json
│       └── time_dimensions.json
├── licenses/
│   └── much-ado-MIT.txt
├── results/
│   ├── evidence/
│   │   ├── e1_8l_vs_g2_dev17960_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── e1_depth8_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── g2_e1_official_st_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── g2_e2_two_frame_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── g2_near_goal_replan_ablation/
│   │   │   ├── baseline_e8_episodes.json
│   │   │   ├── experiment_a_e4_episodes.json
│   │   │   ├── experiment_b_e2_episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── g2_near_success_diagnostics/
│   │   │   ├── diagnostic_metrics.json
│   │   │   └── replay_audit.json
│   │   ├── m2_combined_orthogonal_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── m2_film_b_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── m2_ot96_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── m2_output_gain_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── m2_output_orthogonal_seed44/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   ├── m2_output_orthogonal_seed45/
│   │   │   ├── checkpoint_binding.json
│   │   │   ├── episodes.json
│   │   │   ├── protocol.json
│   │   │   └── summary.json
│   │   └── official_comparison/
│   │       ├── analysis.json
│   │       ├── checkpoint_binding.json
│   │       ├── data_fingerprint.json
│   │       ├── episodes.json
│   │       ├── initial_state_audit.json
│   │       ├── protocol.json
│   │       ├── summary.json
│   │       └── training_diagnostic.json
│   ├── figures/
│   │   ├── matched_replay_frame.png
│   │   ├── model_complexity.png
│   │   ├── paired_success_gain.png
│   │   ├── strict_success.png
│   │   └── training_resources.png
│   ├── videos/
│   │   ├── cases.json
│   │   ├── g2_success_18260.mp4
│   │   ├── g2_terminal_failure_18240.mp4
│   │   ├── matched_initial_state_18240.mp4
│   │   ├── official_matched_failure_18240.mp4
│   │   └── README.md
│   ├── checkpoints.json
│   ├── source_manifest.json
│   └── summary.csv
├── scripts/
│   ├── analyze.py
│   ├── evaluate.py
│   ├── plot_results.py
│   ├── reproduce.sh
│   ├── smoke.py
│   └── train.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── models.py
│   ├── sampling.py
│   ├── statistics.py
│   └── training.py
├── .gitattributes
├── .gitignore
├── NOTICE.md
├── README.md
└── requirements.txt
```
