# Stage30-V captions

## P01 Acquisition and Vp

真值 Vp、采集位置与沿剖面的扩展域。PML 边界表示数值计算范围。

## P02 Source wavelet

实际注入波子和归一化振幅谱采用求解器时轴，阴影标示声明频带。

## P03 Common-shot gathers

使用封存顺序中的第一训练炮与第一留出炮，选择距炮点最近的正交接收线。灰色缺道及叉号表示排除的近偏移道。原始炮集、噪声各有共同色标。

## P04 Background-difference response

观察与计算记录均减对应炮道的同一背景预测，使用固定对称灰度。差分包含多种传播成分。

## P05 Wavefield snapshots

历史资产仅保存末时刻波场，传播快照序列未保存。

## P06 True / Initial / FWI Vp

原始固定剖面的真值、公开背景、封存入选 FWI 速度，地下完整有限范围共用色标。

## P07 Vp errors

背景减真值与 FWI 减真值在原地下域 U 上比较，全部固定剖面共用零对称色标。

## P08 Vertical Vp profiles

公开几何预设的井外柱。真值用离散阶梯，其他模型以原样本连线。位置图使用实际世界坐标。

## P09 Observed / Calculated / Residual

同炮同线的标准三列对照。残差为计算减观测。背景差分版本对观测和计算执行相同变换，残差保持原定义。

## P10 Fixed trace comparison

按有效道绝对偏移距的固定分位点取样。波形采用原时轴和振幅。频带收敛历史独立显示。

## P11 Geology and sparse conditions

真值完整体、公开条件及带原井的真值切角。条件体只显示 M0 内已观测地下岩性。

## P12 Geological reconstruction

两个源分别展示真值、Flow-only 与制导有效硬场。上下排共用正交相机与包围盒，下排为固定 L 形显示切角。

## P13 Target lithology

目标 raw 类别由资产读取。保留全部目标碎片，线框与原井作为空间参考。

## P14 Sections and target geometry

固定正交剖面与封存界面点。厚度为各柱目标体素物理支撑长度之和。高程差仅在双方单段有效柱上显示。

## P15 Changes and target errors

只在 U 内绘制纠正、新错误、持续正确和持续错误，以及目标类别的 TP、FP、FN。

## P16 Two-source comparison

分别读取两源封存指标和硬岩性预测。三维重建详见同相机的两份 P12。

## D01 FWI diagnostics

按频带分开显示批损失与完整检查点指标。梯度为保存的一次 Vp 目标导数。

## D02 Guidance diagnostics

数值来自各源的封存更新和完整炮组候选评分，竖线为频带或硬前向阶段切换。

## D03 Fine-grid shot

同炮同接收线的粗细网格记录与实际噪声。背景归一差异是离散敏感诊断。

## D04 Raw decoding and codebook

对比原始和有效映射，并展示 Stage30 保存的速度码本。
