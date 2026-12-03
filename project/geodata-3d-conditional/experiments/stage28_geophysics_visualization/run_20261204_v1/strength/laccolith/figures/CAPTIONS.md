# 图件说明

所有剖面为固定索引处的原始样点。色标规则见 COLOR_LIMITS.json。
超出分位色标的范围由色标箭头表示，数值评价使用完整原始场。

## Acoustic impedance  |  Y index 26 · Y = -0.335 km

Strength 已保存反演场。密度由阻抗与固定速度派生。
[PNG](fig01_frontend_z.png) · [PDF](fig01_frontend_z.pdf)

## P-wave velocity · common fixed inversion velocity  |  Y index 26 · Y = -0.335 km

Strength 已保存反演场。密度由阻抗与固定速度派生。
[PNG](fig01_frontend_vp.png) · [PDF](fig01_frontend_vp.pdf)

## Density implied by impedance and fixed velocity  |  Y index 26 · Y = -0.335 km

Strength 已保存反演场。密度由阻抗与固定速度派生。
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

## Strength front-end conditions  |  Y index 26 · Y = -0.335 km

着色体素满足面板标签的掩码。灰色底表示未标记位置。细线为真值 raw9边界。
[PNG](fig03_selection.png) · [PDF](fig03_selection.pdf)

## Condition retention and label quality

分母为固定完整候选域或真实 raw9 候选体素。拒绝项单列。
[PNG](fig03_condition_quality.png) · [PDF](fig03_condition_quality.pdf) · [SVG](fig03_condition_quality.svg)
