# 图注

## F01

历史 StructuralGeo 基准数据的五个原生地质体。构造名称取自各案例元数据。

`F01_geological_samples`

## F02

八口原井及公开地表约束。浅表已知岩性与井柱分开渲染，未知地下区域用透明框表示。

`F02_conditions_3d`, `F02_well_layout`, `F02_well_logs`

## F03

封存 seed42 A 源在 32 步生成积分中的投影后状态。早期面板是中间状态解码。

`F03_flow_trajectory_3d`, `F03_flow_trajectory_3d_raw`, `F03_flow_trajectory_features`, `F03_flow_trajectory_sections`, `F03_flow_trajectory_sections_raw`, `F03_step00_raw_section`, `F03_step00_section`, `F03_step04_raw_section`, `F03_step04_section`, `F03_step08_raw_section`, `F03_step08_section`, `F03_step12_raw_section`, `F03_step12_section`, `F03_step16_raw_section`, `F03_step16_section`, `F03_step24_raw_section`, `F03_step24_section`, `F03_step32_raw_section`, `F03_step32_section`

## F04

同一公开井和地表条件下的四个冻结 Flow 实现。仅初始噪声不同。

`F04_realizations_3d`, `F04_realizations_sections`

## F05

Stage30 正式岩性查表得到硬 Vp，覆盖层与侧向和底部扩展属于物理域。

`F05_codebook`, `F05_extended_physical_domain`, `F05_lithology_to_vp_3d`, `F05_lithology_to_vp_sections`

## F06

原 h 网格的真实震源与接收器位置。采集平面、高程基准和 PML 均沿用封存配置。

`F06_acquisition_3d`, `F06_acquisition_top`, `F06_computational_domain`, `F06_single_shot_geometry`

## F07

参考 Vp 的数值正演瞬时波场，采用 Deepwave 振幅单位和每组统一对称色标。h/3 图来自历史参考观测正演。

`F07_wavefield_h_3d`, `F07_wavefield_h_div_3_3d`, `F07_wavefield_h_div_3_sequence`, `F07_wavefield_h_late`, `F07_wavefield_h_overlay`, `F07_wavefield_h_sequence`, `F07_wavefield_h_shot_gather`

## F08

每幅表示一次完整 Flow 求解的端点。Stage30 更新与后续 R1 的尝试、接受计数分别记录。

`F08_R1_continuation_seed142`, `F08_R1_continuation_seed142_3d`, `F08_R1_continuation_seed142_Vp`, `F08_R1_continuation_seed42`, `F08_R1_continuation_seed42_3d`, `F08_R1_continuation_seed42_Vp`, `F08_guidance_trajectory_seed142_Vp`, `F08_guidance_trajectory_seed142_sections`, `F08_guidance_trajectory_seed42_3d`, `F08_guidance_trajectory_seed42_Vp`, `F08_guidance_trajectory_seed42_sections`, `F08_guidance_trajectory_seed42_target`

## F09

同源同条件的有效硬岩性比较。目标 raw 2 保留全部体素，界面线采用单连续区间的评价定义。

`F09_seed142_geology_3d`, `F09_seed142_geology_cutaway`, `F09_seed142_sections`, `F09_seed142_target_3d`, `F09_seed42_error_map`, `F09_seed42_geology_3d`, `F09_seed42_geology_cutaway`, `F09_seed42_interface_overlay`, `F09_seed42_presentation`, `F09_seed42_sections`, `F09_seed42_target_3d`

## F10

同炮同接收线的带噪合成观测与 A、B30、R1 预测，采用正式 F 频带、有效道掩码及共享振幅标度。

`F10_seed142_heldout_shot01_gathers`, `F10_seed142_heldout_shot01_receiver_plane`, `F10_seed142_heldout_shot01_residuals`, `F10_seed142_heldout_shot01_traces`, `F10_seed42_heldout_shot01_gathers`, `F10_seed42_heldout_shot01_presentation`, `F10_seed42_heldout_shot01_receiver_plane`, `F10_seed42_heldout_shot01_residuals`, `F10_seed42_heldout_shot01_traces`, `F10_seed42_train_shot00_gathers`, `F10_seed42_train_shot00_presentation`, `F10_seed42_train_shot00_receiver_plane`, `F10_seed42_train_shot00_residuals`, `F10_seed42_train_shot00_traces`

## F11

独立连续 FWI 与离散岩性查表的 D-Flow 速度共用 m/s 标度。

`F11_dflow_velocity_comparison`, `F11_fwi_velocity_comparison`, `F11_fwi_vs_dflow`

## F12

历史 Stage28 叠后合成观测、阻抗、候选与保留伪井，以及 A、D、Selected 端点。最终地震拟合较 A 退化。

`F12_classification`, `F12_final_flow_impedance`, `F12_flow_comparison`, `F12_frontend_impedance`, `F12_observed_poststack`, `F12_pseudo_wells_3d`, `F12_selected_conditions`
