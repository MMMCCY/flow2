# GeoViz 科研图件接口

GeoViz 接收数组和实际物理坐标。在 Stage30-V 中，Stage30 adapter 按封存文件读取、比对预测与观测，并将数组交给绘图函数。公共绘图接口可在独立脚本中导入，依赖 NumPy 和 Matplotlib。三维体素输出使用 PyVista/VTK。

## Stage30 批量重绘

从 `project/geodata-3d-conditional` 运行，使用仓库的 Python 环境。例如

```bash
../../.venv/bin/python -m scripts.stage30_viz.run \
  --run-dir experiments/stage30_wave_physics_generation/runs/run_20261202_v2 \
  --preset geoviz/presets/stage30_viz_v1.yaml \
  --style geoviz/presets/paper_v1.yaml \
  --output-dir experiments/stage30_wave_physics_generation/visualizations/stage30_viz_example_01 \
  --figures all --seeds 42 142
```

用 `--list-figures` 查询图件与图族。`--figures P06,P12 --seeds 42` 在新目录绘制单源子集。`--validate-only` 检查资产、轴和炮集代数契约。`--resume` 使用输入、代码、选图和配置均相同的输出目录，可补齐缺文件。完整运行另保存无损数组、VTK、图注和清单。

## Stage31 和其他项目

对于新实验，在独立 adapter 中把保存的数据构造成 `Geometry`、`VolumeData`、`ConditionData`、`SurveyData` 与 `GatherData`，在写图前验证轴及数据哈希。`Geometry` 接收递增的米制 XYZ 坐标，Z 向上。连续节点值以 VTK point data 导出，离散类别以中点 Voronoi 单元导出。节点域内裁剪的离散单元避免将样本原点错当成角点。

`render_geology_comparison` 接收同网格硬岩性与固定相机。`render_target_bodies` 可用于任一明确离散目标，例如断层或侵入体。`contact_faces` 返回精确的类别接触四边形。`plot_velocity_comparison` 使用明确的 m/s 输入并显示 km/s；其他物性可通过 `plot_section` 保留自有单位和公共色标。`occurrence_frequency` 使用调用者提供的真实硬场，返回频率、样本数及定义。`plot_snapshots` 和 `render_trajectory` 接收实际保存的状态和时间标识。

`paper_v1.yaml` 集中定义物理图幅、字体、曲线和色标，可以用另存的新样式调整。Stage1 `LABEL_COLORS` 保持类别颜色固定。当前通用接口从历史源码中抽取色板和切角函数，复用已有语义而无需导入旧模型工具。以前的 `visualization_standards` 入口可继续处理其自身历史 manifest。

运行小型独立示例

```bash
../../.venv/bin/python -m scripts.stage30_viz.example --output /tmp/geoviz_example.png
```

PNG 具有实际 DPI。二维矢量曲线保留 PDF/SVG 文字，炮集和体素表面在 PDF 中按图幅嵌入高分辨率栅格。ParaView 可直接打开 `vtk/*.vtr` 或 `vtk/*.vtp`。原始米制坐标、值单位和数据是点还是单元记录在 VTK 中。缺失面板在清单中记录具体原因，P05 只接受有时间标识的真实传播快照。
