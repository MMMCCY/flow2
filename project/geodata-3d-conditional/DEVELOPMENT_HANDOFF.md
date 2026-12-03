# Development handoff

## Stage30-R · 2026-12-03

正式运行位于 [run_20261203_v1](experiments/stage30_wave_physics_generation/robustness/runs/run_20261203_v1/REPORT.md)，来源是保留的原 Stage30 `run_20261202_v2`。R1 两个源、辅助 FWI 和 R0 16 炮全部封存。两个源的 R1 独立评价均为 POSITIVE。

R2 的公开校准与 16 炮 h/3 新观测均已封存。首个全尺寸 h/2 伴随超出单卡显存，R2 源优化保留 PARTIAL_RESOURCE_LIMIT。训练 H 带实际信噪比为 30.000000 dB。恢复使用原运行的检查点与缓存，沿用最初的 12 小时截止时间。实际命令、环境与验证记录随运行目录保存。

恢复后已完成新观测上两源 A / B30 / R1 及可用 FWI 的独立 h/3 与校正 h/2 评价。补充 R08 七组图已验收。[独立评价补充报告](experiments/stage30_wave_physics_generation/robustness/runs/run_20261203_v1/reports/R2_REFERENCE.md)
