# Stage30 demo_final_v1 执行报告

**状态 `BLOCKED_ASSET_OR_ENGINE`，原因 `ASSET`。** 已通过必要三维 CUDA 检查。在 seed 30030 顺序扫描的 20 个原生候选中，所有主目标层的上界面去趋势峰谷差均超过冻结上限。

## 原生地质资产

候选均有 4 个地下岩类。选定主目标层的有效柱覆盖率为 100%，厚度和相对深度通过。峰谷差范围为 11.32649–14.32364 格，接受区间为 6–10 格。第 15 个候选起伏最小，实测 690.377 m（11.32649 格）。各候选界面、厚度、掩码、拟合平面和去趋势数组均已保存。8 口井按原 jittered-grid 机制固定并用于各候选的公开条件推导。公开地表推导的地下域与各候选的地下标签一致。

## 运行环境和必要验收

HEAD `e31f50365f493630ffd324fbb75ff8be72a1c418`，Python 与 Torch 分别取自记录的独立环境与原依赖。Deepwave 0.1.0 官方 wheel 的 SHA-256 已核验。GPU 为 RTX 4090 D。`NECESSARY_CHECKS.json` 记录 XYZ 往返通过、编译后端的三维正演与伴随、内部步比 1、PML 及边缘延拓反传。理论与拾取到时差分别为 50.286 和 50.000 ms。两个方向的最佳中心差分相对误差分别为 0.0065661 和 2.84882e-05。分离 VJP 相对误差为 5.90119e-08。小型验收峰值分配显存为 403.3 MiB。最初的 CFL 调用错误已修正，完整栈留在 `RUN.log`。

checkpoint 与历史 seed42 文件已定位并计算哈希。正式 Flow 尚未加载，因此 EMA 实际覆盖项数、权重前后哈希及硬条件逐步检查未产生。实际通过的 18 次小型必要正演仅用于验收。正式观测、基线、FWI、三段制导、A/B 指标和 8 组科研图均未生成。两组真实验收图见 `figures/FIGURE_MANIFEST.json`。

## 产物及恢复条件

`PROTOCOL.json`、`DECISIONS.md`、`ENVIRONMENT.json`、`NECESSARY_CHECKS.json`、`RUN_STATUS.json`、`COMMANDS.md`、`RESOURCE_PLAN.json` 和 `VERIFICATION.json` 位于本目录。逐候选几何结果为 `private/geometry/CANDIDATES.json` 和 `candidate_*.npz`。本次未到达正式单炮测速点，正式阶段耗时与资源无法从小网格验收外推。现有 20 个候选已耗尽，按相同协议重跑不会解决阻塞。后续需要符合原规则的可复现原生资产，或用户明确授权新的 native 参数预设和候选序列。保留本次阻塞记录，另建唯一 run。
