# 三维地质 Flow 科研展示图件

LabRS 原检出 `main ab34a026e6d0f9f336c259cf4af08404d0918e35`。正式 Stage30 和 Stage30-R 的输入分别来自
`/home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/experiments/stage30_wave_physics_generation/runs/run_20261202_v2` 与 `/home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/experiments/stage30_wave_physics_generation/robustness/runs/run_20261203_v1`。代码改动及 SHA-256 见 [CODE_VERSION.json](manifests/CODE_VERSION.json)。

资产审计核对 1864 个文件。MISSING 63，SAVED_UNVERIFIED 1386，SAVED_VERIFIED 415。
本次生成 87 张组合图及 611 份独立 PNG。图面检查与图件完整性见 [VERIFICATION.json](manifests/VERIFICATION.json)。

## 正式数据与新增计算

F01、F02、F05、F06、F08、F09、F10、F11、F12 和 F07 h/3 直接使用历史资产或确定性派生。F03 记录封存 seed42 源的真实投影积分，F04 添加 2026、2027 的普通无梯度推理，F07 h 捕获原参考速度的 shot 0。
F03 和 F04 使用正式 EMA、等距 32 步 fixed Euler 和逐步硬投影。F07 保持原 8 阶声波求解、61 m 量级网格、16 格 PML、8 s 记录时长、原注入时延和位置。

| 运行 | 墙钟秒 | 峰值 allocated GiB | 峰值 reserved GiB |
|---|---:|---:|---:|
| flow_trajectory | 21.90 | 1.59 | 1.68 |
| realization_seed2026 | 21.44 | 1.59 | 1.68 |
| realization_seed2027 | 10.16 | 1.82 | 1.86 |
| wavefield_h | 0.78 | 0.07 | 0.10 |

F03 endpoint 最大绝对差 0，相对 L2 0，raw/effective 同时一致 100.00%。EMA 验证哈希 10d2181fe3eeeb406afc3da5e78ded64e9f92abfb2b3c352ee57e60e06da9b68。

F07 回调道集与同配置无回调比较最大绝对差 0，相对 L2 0。与封存 clean 比较最大绝对差 0，相对 L2 0。

## 地质和地震展示指标

| seed | 阶段 | U 内 mIoU | raw 2 IoU | 留出炮组正式 F 失配 r |
|---|---|---:|---:|---:|
| 42 | A | 0.2476 | 0.7101 | 1.0530 |
| 42 | B30 | 0.3181 | 0.8711 | 0.2282 |
| 42 | R1 | 0.3290 | 0.9013 | 0.1091 |
| 142 | A | 0.2310 | 0.7263 | 1.1351 |
| 142 | B30 | 0.2496 | 0.8311 | 0.4642 |
| 142 | R1 | 0.2835 | 0.8730 | 0.1183 |

单炮 F10 相对 L2 的分母为同炮带内带噪观测振幅范数，正式评价的 r 使用背景增量能量为分母。

| 单炮 | A | B30 | R1 |
|---|---:|---:|---:|
| F10_seed42_train_shot00 | 0.02165 | 0.00484 | 0.00240 |
| F10_seed42_heldout_shot01 | 0.02454 | 0.00509 | 0.00281 |
| F10_seed142_heldout_shot01 | 0.02201 | 0.01020 | 0.00282 |

现有回归测试结果为 `23 passed, 13 warnings in 4.29s`。详见 [tests.log](logs/tests.log)。

Stage28 名义前端阻抗更新的观测相对 L2 从 1.8493 到 1.1396。最终 A、D、Selected 的相对 L2 为 1.8493、4.0067、3.0979，保留了端点退化结果。F11 展示两种速度参数化的差别。

## 交付

- [图件索引](FIGURES.md)、[三页选图](PRESENTATION_GUIDE.md)、[运行命令](COMMANDS.md)
- [缺失资产](MISSING_ASSETS.md)、[科学和图件核验](manifests/VERIFICATION.json)
- Git 建议纳入新脚本、三处既有 API 扩展、小型报告、协议及少量代表 PNG。完整数值派生、快照、高分辨率全集与日志留在 LabRS。
