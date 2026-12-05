# 复现命令

在 LabRS 登录后执行。新 `--out` 必须位于独立展示实验目录。

```bash
cd /home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional
export MPLBACKEND=Agg OMP_NUM_THREADS=4
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task all --resume --out /home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task all --out /home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/experiments/research_presentation_visualization/run_20261205_v2
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task flow_trajectory --render-only --out /home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task wavefield --compute-only --out /home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task verify --out /home/xmj/mcy/flowtrain_stochastic_interpolation-main/project/geodata-3d-conditional/experiments/research_presentation_visualization/run_20261205_v1
```

本次运行实际命令按 RUN_STATUS.json 记录。

```bash
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task conditions --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task property_mapping --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task acquisition --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task guidance_trajectory --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task geology_comparison --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task seismic_comparison --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task fwi_comparison --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task conditions --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task seismic_comparison --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task flow_trajectory --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task wavefield --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task samples --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task realizations --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task flow_trajectory --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task wavefield --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task realizations --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task stage28 --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task flow_trajectory --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task realizations --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task property_mapping --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task guidance_trajectory --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task seismic_comparison --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task wavefield --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task conditions --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task acquisition --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task guidance_trajectory --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task geology_comparison --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task fwi_comparison --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task flow_trajectory --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task wavefield --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task realizations --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task samples --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task stage28 --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task conditions --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task property_mapping --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task acquisition --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task guidance_trajectory --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task geology_comparison --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task seismic_comparison --render-only --out experiments/research_presentation_visualization/run_20261205_v1
/tmp/stage30_demo_final_v1.gzVRCHVT/bin/python -m scripts.research_presentation_viz.run --task verify --out experiments/research_presentation_visualization/run_20261205_v1
```
