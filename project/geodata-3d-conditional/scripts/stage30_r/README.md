# Stage30-R

本目录使用 Stage30 封存的单案例、两初始源与同一观测。R1 从各自 z24 延续，变量仍为原 64³ Flow 的源。R0 由独立评价进程读取已经封存的候选和原始真值，在统一 h/2 算子下比较。R2 先用纯公开候选完成双算子校准，校准门槛通过后才生成新独立观测。读取训练数据的进程使用明确的路径白名单和 Python 文件审计，评价和渲染分别运行。

从本项目目录运行。使用原 Stage30 封存的 Deepwave 0.1.0 环境，正式 GPU 运算只使用一张 CUDA 卡。以新输出目录、明确的父运行及固定配置调用：

    export CUDA_VISIBLE_DEVICES=0
    base=experiments/stage30_wave_physics_generation
    python -m scripts.stage30_r.run --parent-run "$base/runs/run_20261202_v2" \
      --run-dir "$base/robustness/runs/<new_run_id>" --phase all

续跑保持同一路径、原配置及运行时间预算，追加 --resume。可分别执行 audit、r1、r1_fwi、evaluate_r1、r0、r2、evaluate、render 和 verify。r2 包括公开校准、隔离观测、优化三个进程。设置 --audit-started ISO-8601 可以将已经开展的审计计入正式 12 小时预算。输出目录的文件锁用于保护并发写入。

当 R2 的观测已封存但源优化受资源限制，且原时间预算仍可容纳完整分割的正演评价时，可用 --phase r2_reference --resume 复用公开校准缓存，评价封存的 A、B30、R1 及可用 FWI。--phase render_reference --resume 将独立评价的 R08 补入图件索引。原优化封存状态及原报告保留。

输入和决策见 PROTOCOL.json、PUBLIC_INPUTS.json、private/PRIVATE_INPUTS.json 和 RESOURCE_PLAN.json。R1/R2 的源与 Adam 恢复状态保留在各自 seed 子目录。独立评价的分类逐类、接触类别对及分层结果在 evaluation 中。绘图通过 GeoViz 读取封存数组，分卷、VTK 及输入清单见报告。published 图件的固定相机和物理尺度来自 stage30_r_v1.yaml 与 paper_v1.yaml。

重绘入口依赖原科学产物及阶段封存，不触发训练、反演或传播。
