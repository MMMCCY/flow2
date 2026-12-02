# Stage30 demo_final_v1 正式结果

**run_20261202_v2 主源 seed 42 · `COMPLETED_POSITIVE`**

实际主候选 `G-H_step04`。判定使用共同未知域 `U=S & ~M0` 和封存的独立留出炮。

## 仓库、环境和完整性

仓库 HEAD `49d84781d7b4e6f065b55a4643db0c913c1eeac7`。本阶段实现及每阶段源码哈希见 `manifests/`。
checkpoint SHA-256 `561e94bfda770ec41fc4cbed43436a7e2130eef5dfb7e5d666fcefc0724ff94c`，EMA 覆盖记录见 `baseline/BASELINE_SEALED.json`。
冻结模型前后 aggregate SHA-256 `10d2181fe3eeeb406afc3da5e78ded64e9f92abfb2b3c352ee57e60e06da9b68`，基线与制导的每项参数哈希已比较。
使用独立 Deepwave 0.1.0 环境、Torch 2.8.0+cu128 和单张 RTX 4090 D。
此前小三维 CUDA 数值验收按 `manifests/ACCEPTANCE_REUSE.json` 复用。方向导数达到 5% 容差，分离 VJP 相对误差 5.901e-08。

## 原生资产与正式观测

以 seed 30030 的第 1 个候选封存。地下类别 [0, 1, 2, 4]，主目标 raw 2，上界面峰谷差 8.96333 格（546.336 m）。
8 口原语义固定井和公开地表确定输入 `M0`、`S` 和 `U`。几何选取只读原生候选的真实地质测量。
实际注入波子最高显著频率 4.93813 Hz，得到 8.3059 点/最短显著波长，超过网格频率上限的能量占比 6.201e-07。
间距 60.95238095 m，求解时间步 0.00266667 s，内部步比 1。16 炮、441 道、1001 点，12 炮训练，4 炮留出。
封存训练全频 SNR 为 30.00000021 dB。各集合低频与全频实测及能量见 `evaluation/signal_noise_metrics.csv`。

## 基线、FWI 与制导

基线使用原 seed 源和原 solver 一次执行 32 次速度网络调用。
FWI 共 16 次更新，选择 `F`，速度 MAE/RMSE 见下表。
制导更新 {'G-L': 8, 'G-M': 12, 'G-H': 4}，选择 `G-H_step04`，回退基线为 `False`。候选使用训练炮完整全频硬目标及同一正则选择。
入选训练硬数据项 0.019820913，软数据项 0.019875178，硬减软为 -5.426478e-05。
制导只优化固定自由域中的初始噪声，直接使用训练观测。FWI 速度图独立封存，留出和隐藏真值在两种选择封存后由评价进程访问。

## 同源配对主指标

| 指标 | A | B |
|---|---:|---:|
| accuracy | 0.781089 | 0.920448 |
| macro_f1 | 0.292129 | 0.339048 |
| miou | 0.247614 | 0.318084 |
| target_iou | 0.710127 | 0.871065 |
| boundary_f1 | 0.742076 | 0.923668 |
| assd_m | 92.381828 | 37.642903 |
| condition_fraction | 1.000000 | 1.000000 |
| 12 训练炮硬场 R | 1.037093 | 0.199103 |
| 4 留出炮硬场 R | 1.053016 | 0.228221 |

地质绝对变化 {'miou': 0.07046941866904108, 'target_iou': 0.1609387087701699, 'boundary_f1': 0.18159174548037516}。留出硬场相对降低 0.783269。
逐项正向条件 {'miou_gain': True, 'paired_target_or_boundary_gain': True, 'train_hard_error_decreased': True, 'heldout_hard_error_decreased': True, 'conditions_complete': True, 'frozen_weights': True}。实质改善项 {'miou': True, 'target_iou': True, 'boundary_f1': True, 'heldout': True}。

按冻结阈值，地质恢复实质改善为 `True`，独立物理拟合实质改善为 `True`。
资格阈值与连续误差均见 `evaluation/EVALUATION.json`。训练和留出硬场 R 的变化可与地质变化方向不同。

| FWI 速度场 | MAE (m/s) | RMSE (m/s) |
|---|---:|---:|
| background | 132.102 | 173.370 |
| FWI | 122.336 | 163.709 |

## 梯度诊断与结论边界

首次完整炮组的物性、端点、源数据梯度 RMS 分别为 6.288e-08、5.626e-06、0.000283。
最大端点重算误差 0。更新中源扰动 RMS 最大为 0.105。
全频硬场的变化见逐候选 `GENERATION_SEALED.json`。所有温度、概率饱和、梯度、边缘和变化体素见 `evaluation/gradient_diagnostics.csv`。
同一离散正演用于观测和反演。固定码本、有限照明、训练差异归一化、软硬代理差及单案例更新均限制解释范围。

## 资源与产物

阶段实测耗时（秒） {'prepare': 2.0043931007385254, 'observe': 20.670860290527344, 'baseline': 22.857709407806396, 'invert': 23.920414209365845, 'generate': 679.3768684864044, 'evaluate': 14.445667028427124, 'render': 32.556142807006836}。FWI 及制导首个梯度和 CUDA 峰值见 `RESOURCE_PLAN.json`。
观测正演 32 炮次，FWI 88 炮次、制导 216 炮次，核心独立评价新增 12 炮次。
共 8 组真实 PNG/PDF 科研图。源数据、命令、环境和协议分别见 `evaluation/`、`COMMANDS.md`、`ENVIRONMENT.json` 和 `PROTOCOL.json`。
图件及色标记录见 `figures/FIGURE_MANIFEST.json` 和 `figures/COLOR_LIMITS.json`。
