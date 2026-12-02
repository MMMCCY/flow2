# Actual plotting invocation

2026-12-03T02:45:34.815083+08:00

```bash
cd /home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional
/home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/../../.venv/bin/python -m scripts.stage30_viz.run --run-dir experiments/stage30_wave_physics_generation/runs/run_20261202_v2 --preset geoviz/presets/stage30_viz_v1.yaml --style geoviz/presets/paper_v1.yaml --seeds 42 142 --output-dir experiments/stage30_wave_physics_generation/visualizations/stage30_viz_run_20261203_v3 --figures all
```

## 渲染环境与复核命令

从上文的项目目录运行。全量出图和独立重绘均使用以下环境变量。

```bash
export MPLCONFIGDIR=/tmp/stage30_viz_mpl PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=8 OMP_NUM_THREADS=4
export VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
base=experiments/stage30_wave_physics_generation
out="$base/visualizations/stage30_viz_run_20261203_v3"
redraw="$base/visualizations/stage30_viz_run_20261203_v3_redraw"
../../.venv/bin/python -m scripts.stage30_viz.run \
  --run-dir "$base/runs/run_20261202_v2" --preset geoviz/presets/stage30_viz_v1.yaml \
  --style geoviz/presets/paper_v1.yaml --seeds 42 142 --output-dir "$redraw" --figures P06,P12
../../.venv/bin/python -m scripts.stage30_viz.check_delivery \
  --output-dir "$out" --redraw-dir "$redraw" --preview-dir /tmp/stage30_viz_v3_plate_review
../../.venv/bin/python -m pytest -q tests/test_geoviz_contracts.py
git diff --check
```
