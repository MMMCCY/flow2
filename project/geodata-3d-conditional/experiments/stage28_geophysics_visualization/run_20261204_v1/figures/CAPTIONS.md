# 图件说明

所有剖面为固定索引处的原始样点。色标规则见 COLOR_LIMITS.json。
超出分位色标的范围由色标箭头表示，数值评价使用完整原始场。

## Acoustic impedance  |  Y index 26 · Y = -0.335 km

物性标尺覆盖全体模型，剖面无重采样。
[PNG](fig01_frontend_z.png) · [PDF](fig01_frontend_z.pdf)

## P-wave velocity · common fixed inversion velocity  |  Y index 26 · Y = -0.335 km

物性标尺覆盖全体模型，剖面无重采样。
[PNG](fig01_frontend_vp.png) · [PDF](fig01_frontend_vp.pdf)

## Density implied by impedance and fixed velocity  |  Y index 26 · Y = -0.335 km

物性标尺覆盖全体模型，剖面无重采样。
[PNG](fig01_frontend_rho.png) · [PDF](fig01_frontend_rho.pdf)

## Synthetic seismic  |  Y index 26 · Y = -0.335 km

同一历史时间坐标和振幅标尺，向下为较晚双程走时。
[PNG](fig02_frontend_amplitude.png) · [PDF](fig02_frontend_amplitude.pdf)

## Seismic residual  |  Y index 26 · Y = -0.335 km

模拟减原始观测。使用足长记录及共用对称色标。
[PNG](fig02_frontend_residual.png) · [PDF](fig02_frontend_residual.pdf)

## Full XY trace error

灰色为原观测道近零分母，标记为未定义。所有道仍纳入全局振幅评价。
[PNG](fig02_frontend_trace_l2.png) · [PDF](fig02_frontend_trace_l2.pdf)

## Observed and simulated waveforms

固定中心道及帽部评价盒两端（如已定义）。全部时间样点保留。
[PNG](fig02_frontend_waveforms.png) · [PDF](fig02_frontend_waveforms.pdf) · [SVG](fig02_frontend_waveforms.svg)

## Synthetic seismic  |  Y index 26 · Y = -0.335 km

同一历史时间坐标和振幅标尺，向下为较晚双程走时。
[PNG](fig02_flow_amplitude.png) · [PDF](fig02_flow_amplitude.pdf)

## Seismic residual  |  Y index 26 · Y = -0.335 km

模拟减原始观测。使用足长记录及共用对称色标。
[PNG](fig02_flow_residual.png) · [PDF](fig02_flow_residual.pdf)

## Full XY trace error

灰色为原观测道近零分母，标记为未定义。所有道仍纳入全局振幅评价。
[PNG](fig02_flow_trace_l2.png) · [PDF](fig02_flow_trace_l2.pdf)

## Observed and simulated waveforms

固定中心道及帽部评价盒两端（如已定义）。全部时间样点保留。
[PNG](fig02_flow_waveforms.png) · [PDF](fig02_flow_waveforms.pdf) · [SVG](fig02_flow_waveforms.svg)

## Signed impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_residual_z_frontend.png) · [PDF](fig03_residual_z_frontend.pdf)

## Signed impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_residual_z_flow.png) · [PDF](fig03_residual_z_flow.pdf)

## Absolute impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_absolute_z_frontend.png) · [PDF](fig03_absolute_z_frontend.pdf)

## Absolute impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_absolute_z_flow.png) · [PDF](fig03_absolute_z_flow.pdf)

## Log-impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_log_z_frontend.png) · [PDF](fig03_log_z_frontend.pdf)

## Log-impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_log_z_flow.png) · [PDF](fig03_log_z_flow.pdf)

## Change versus A absolute impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_delta_z_frontend.png) · [PDF](fig03_delta_z_frontend.pdf)

## Change versus A absolute impedance error  |  Y index 26 · Y = -0.335 km

细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。
[PNG](fig03_delta_z_flow.png) · [PDF](fig03_delta_z_flow.pdf)

## Target and background error distributions

raw9 与背景岩石使用真值固定掩码，经验分布使用全区域。
[PNG](fig03_error_distributions.png) · [PDF](fig03_error_distributions.pdf) · [SVG](fig03_error_distributions.svg)

## Impedance-to-lithology classification

0.4×局部码本距离对应粗线带。距离带只表示单场阻抗位置，最终筛选还需跨三场一致、唯一和连通。
[PNG](fig04_codebook_classification.png) · [PDF](fig04_codebook_classification.pdf) · [SVG](fig04_codebook_classification.svg)

## Signed impedance bias by true lithology


[PNG](fig04_class_bias.png) · [PDF](fig04_class_bias.pdf) · [SVG](fig04_class_bias.svg)

## Three-inversion impedance spread  |  Y index 26 · Y = -0.335 km

同一体素三组反演的对数阻抗极差。灰色为真实地表上方。
[PNG](fig04_inversion_spread.png) · [PDF](fig04_inversion_spread.pdf)

## Nearest class on candidate positions  |  Y index 26 · Y = -0.335 km

灰色表示候选域外。三组最近类别顺序按历史 SELECTION 记录。
[PNG](fig04_nearest_classes.png) · [PDF](fig04_nearest_classes.pdf)

## Candidate voxel evidence  |  Y index 26 · Y = -0.335 km

着色体素满足面板标签的掩码。灰色底表示未标记位置。细线为真值 raw9边界。
[PNG](fig05_candidate_quality.png) · [PDF](fig05_candidate_quality.pdf)

## Stability and connected support  |  Y index 26 · Y = -0.335 km

着色体素满足面板标签的掩码。灰色底表示未标记位置。细线为真值 raw9边界。
[PNG](fig05_selection_filters.png) · [PDF](fig05_selection_filters.pdf)

## Candidate and rejected voxels by column

统计沿整根垂向列，不限于 Y=26。拒绝体素仍处于未知状态。
[PNG](fig05_column_counts.png) · [PDF](fig05_column_counts.pdf)

## Condition retention and label quality

分母为固定完整候选域或真实 raw9 候选体素。拒绝项单列。
[PNG](fig05_quality_comparison.png) · [PDF](fig05_quality_comparison.pdf) · [SVG](fig05_quality_comparison.svg)

## Acoustic impedance  |  Y index 26 · Y = -0.335 km

各生成模型使用自身岩性声学码本阻抗、速度及密度。
[PNG](fig06_final_z.png) · [PDF](fig06_final_z.pdf)

## P-wave velocity  |  Y index 26 · Y = -0.335 km

各生成模型使用自身岩性声学码本阻抗、速度及密度。
[PNG](fig06_final_vp.png) · [PDF](fig06_final_vp.pdf)

## Density  |  Y index 26 · Y = -0.335 km

各生成模型使用自身岩性声学码本阻抗、速度及密度。
[PNG](fig06_final_rho.png) · [PDF](fig06_final_rho.pdf)

## Three-dimensional impedance sections

固定 X=35、Y=26 正交剖切，同一相机、无额外光照、全域阻抗色标。
[PNG](fig06_impedance_3d.png) · [PDF](fig06_impedance_3d.pdf)

## Acoustic impedance error  |  Y index 26 · Y = -0.335 km

预测减真值，地下空气使用历史空气属性。
[PNG](fig06_final_residual_z.png) · [PDF](fig06_final_residual_z.pdf)

## P-wave velocity error  |  Y index 26 · Y = -0.335 km

预测减真值，地下空气使用历史空气属性。
[PNG](fig06_final_residual_vp.png) · [PDF](fig06_final_residual_vp.pdf)

## Density error  |  Y index 26 · Y = -0.335 km

预测减真值，地下空气使用历史空气属性。
[PNG](fig06_final_residual_rho.png) · [PDF](fig06_final_residual_rho.pdf)

## Underground air in generated sections  |  Y index 26 · Y = -0.335 km

着色体素满足面板标签的掩码。灰色底表示未标记位置。细线为固定真值地下支持域边界。
[PNG](fig06_underground_air.png) · [PDF](fig06_underground_air.pdf)

## Underground-air anomalies across all columns

体素按原始预测的空气标签与真实地下固定支持域求交。
[PNG](fig06_underground_air_xy.png) · [PDF](fig06_underground_air_xy.pdf)

## Physical error along the processing chain

连续更新、全体积直接分类与 Flow D 是机制链上的不同信息预算。各物理量单独保留单位。
[PNG](fig07_error_propagation.png) · [PDF](fig07_error_propagation.pdf) · [SVG](fig07_error_propagation.svg)

## Final generation · geology and physics

U 固定排除完整候选伪井。raw9 与背景阻抗统计均来自真实固定掩码。
[PNG](fig07_final_metrics.png) · [PDF](fig07_final_metrics.pdf) · [SVG](fig07_final_metrics.svg)

## Physical error and target recovery outside candidate wells

每个点为同一案例与 seed 的一个生成臂。图示描述性关系。
[PNG](fig07_physics_vs_iou.png) · [PDF](fig07_physics_vs_iou.pdf) · [SVG](fig07_physics_vs_iou.svg)
