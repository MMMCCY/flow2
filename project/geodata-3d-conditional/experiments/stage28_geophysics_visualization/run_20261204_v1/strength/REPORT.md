# Stage28 Strength 前端离线评价

Strength 的冻结协议规划了 3 个案例和 3 个 seed。以下先核对实际保存的预测、回执及复用记录，再评价已完成的地球物理前端。
不同案例分别使用各自真值、观测、布局和固定 mask。Laccolith 的复用预测与主实验相同，属于同一份证据。
fullgeo 的剖面固定用网格中点，各案例不套用 Laccolith 的目标帽部和 raw9 分母。

- Strength 正式预测封存文件缺失。
- 在 Stage28 Strength 目录找到 0 个预测、回执、运行日志、评价或报告候选文件。
- 完整的文件及复用关联见 [STRENGTH_STATUS.json](STRENGTH_STATUS.json)。

## fullgeo_case02

已核对 0 份 Strength 新预测，1 份历史复用预测，11 份缺少已核验的 Strength 推理结果。
历史复用包括 seed42 A。
历史 A42 在真实地下含 6 个空气体素。历史前端构建先验时处理了这些体素，精确连续先验未单独保存。本次只评价保存的连续更新、分类标签和掩码。

| 连续场 | 全记录地震相对 L2 | 地下阻抗 MAE（MRayl） |
| --- | --- | --- |
| Updated x1.0 | 1.0291 | 2.7736 |
| Updated x0.5 | 1.0301 | 2.7585 |
| Updated x2.0 | 1.0286 | 2.7839 |
| Truth | 0.0000 | 0.0000 |


| 条件 | 候选体素 | 保留 | 错误保留 | 保留准确率 |
| --- | --- | --- | --- | --- |
| Stage28 | 25476 | 9650 | 5666 | 41.28% |
| Strong | 25476 | 3533 | 1366 | 61.34% |
| Strong-prior | 25476 | 3533 | 1347 | 61.87% |
| Md | 25476 | 25476 | 19053 | 25.21% |
| stricter_distance | 25476 | 6816 | 3976 | 41.67% |
| after_wider_support | 25476 | 4830 | 2274 | 52.92% |
| Prior on Md | 25476 | 25476 | 15095 | 40.75% |

[数值汇总](fullgeo_case02/metrics/physics_summary.csv) · [图件](fullgeo_case02/figures/CAPTIONS.md)

## fullgeo_case03

已核对 0 份 Strength 新预测，3 份历史复用预测，9 份缺少已核验的 Strength 推理结果。
历史复用包括 seed142 A、seed242 A、seed42 A。
历史 A42 在真实地下含 1 个空气体素。历史前端构建先验时处理了这些体素，精确连续先验未单独保存。本次只评价保存的连续更新、分类标签和掩码。

| 连续场 | 全记录地震相对 L2 | 地下阻抗 MAE（MRayl） |
| --- | --- | --- |
| Updated x1.0 | 0.9432 | 2.7477 |
| Updated x0.5 | 0.9455 | 2.7655 |
| Updated x2.0 | 0.9421 | 2.7307 |
| Truth | 0.0000 | 0.0000 |


| 条件 | 候选体素 | 保留 | 错误保留 | 保留准确率 |
| --- | --- | --- | --- | --- |
| Stage28 | 18555 | 7147 | 4752 | 33.51% |
| Strong | 18555 | 2308 | 1245 | 46.06% |
| Strong-prior | 18555 | 2308 | 1240 | 46.27% |
| Md | 18555 | 18555 | 14466 | 22.04% |
| stricter_distance | 18555 | 4863 | 3262 | 32.92% |
| after_wider_support | 18555 | 3190 | 1869 | 41.41% |
| Prior on Md | 18555 | 18555 | 11006 | 40.68% |

[数值汇总](fullgeo_case03/metrics/physics_summary.csv) · [图件](fullgeo_case03/figures/CAPTIONS.md)

## laccolith

已核对 0 份 Strength 新预测，2 份历史复用预测，10 份缺少已核验的 Strength 推理结果。
历史复用包括 seed42 A、seed42 Stage28。

| 连续场 | 全记录地震相对 L2 | 地下阻抗 MAE（MRayl） |
| --- | --- | --- |
| A prior | 1.8493 | 0.5200 |
| Updated x1.0 | 1.1396 | 0.4865 |
| Updated x0.5 | 1.1234 | 0.4817 |
| Updated x2.0 | 1.1614 | 0.4907 |
| Truth | 0.0000 | 0.0000 |


| 条件 | 候选体素 | 保留 | 错误保留 | 保留准确率 |
| --- | --- | --- | --- | --- |
| Stage28 | 26156 | 21917 | 1808 | 91.75% |
| Strong | 26156 | 19601 | 602 | 96.93% |
| Strong-prior | 26156 | 19601 | 569 | 97.10% |
| Md | 26156 | 26156 | 5237 | 79.98% |
| stricter_distance | 26156 | 20373 | 1174 | 94.24% |
| after_wider_support | 26156 | 20180 | 1005 | 95.02% |
| Prior on Md | 26156 | 26156 | 3494 | 86.64% |

[数值汇总](laccolith/metrics/physics_summary.csv) · [图件](laccolith/figures/CAPTIONS.md)

上述前端结果只支持案例内的描述比较。跨 seed 的 Strong 或 Strong-prior 生成结果仍需对应的冻结预测、完整回执及模型和随机源身份验证。
