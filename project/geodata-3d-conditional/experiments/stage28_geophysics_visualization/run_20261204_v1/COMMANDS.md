# LabRS 运行记录

工作目录 `/home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional`。

原始仓库提交 `70b7110c809960f93d85ef3703142510f6cdf59e`。新增脚本 SHA-256 见 PROTOCOL.json。

运行命令与执行结果

- `/home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/../../.venv/bin/python -u scripts/stage28_geophysics_visualization/run.py --out experiments/stage28_geophysics_visualization/run_20261204_v1`
- 状态 interrupted，起始 2026-12-03T21:31:42.461752+00:00，耗时 106.15 秒。
- 故障 `First figure rendering interrupted after review of panel arrangement. Applied standard geophysical palette, display limits and compact layouts before resuming.`。后续记录保留复跑信息。
- `/home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/../../.venv/bin/python -u scripts/stage28_geophysics_visualization/run.py --out experiments/stage28_geophysics_visualization/run_20261204_v1 --resume`
- 状态 failed，起始 2026-12-03T21:35:43.185989+00:00，耗时 198.11 秒。
- 故障 `KeyError: 'A prior'`。后续记录保留复跑信息。
- `/home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/../../.venv/bin/python -u scripts/stage28_geophysics_visualization/run.py --out experiments/stage28_geophysics_visualization/run_20261204_v1 --resume`
- 状态 completed，起始 2026-12-03T21:39:59.580774+00:00，耗时 94.55 秒。

CPU 线程 4。PyTorch 2.8.0+cu128，NumPy 1.26.4，SciPy 1.15.3，Matplotlib 3.8.4。

## 全新目录复现

从 `project/geodata-3d-conditional` 运行。选择尚未使用的运行目录。

```bash
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/stage28_geophysics_matplotlib   ../../.venv/bin/python -u scripts/stage28_geophysics_visualization/run.py   --out experiments/stage28_geophysics_visualization/run_20261204_v2
```

## 最终图件复核

从仓库根目录运行了下列三维局部重绘与校核，使用同一份已保存物性、固定剖面和原色标。两次局部重绘记录保存在 PROTOCOL.json 和 logs/redraw_volume.log。

```bash
out=project/geodata-3d-conditional/experiments/stage28_geophysics_visualization/run_20261204_v1
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/stage28_geophysics_matplotlib   .venv/bin/python "$out/logs/redraw_volume.py" "$out"
.venv/bin/python "$out/logs/verify_figures.py" "$out" /tmp/stage28_review --sheets --validate
```

打开全部组合图的实际 PNG，并 rasterize 三维组合图与独立面板的 PDF 检查轴标签和单位。修正三维图边距以及独立面板色标单位的位置。交付文件校核结果见 VERIFICATION.json。
