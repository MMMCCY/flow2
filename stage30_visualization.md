# Stage30-V｜科研可视化模块重构与 Stage30 正式图件重绘

## 0. 执行目标与边界

你是远端服务器上当前 `MMMCCY/flow2` 工作树中的 Codex 开发代理。本文件是一份独立、完整的开发任务书，无需其他对话上下文。请实际检查代码、编写并封装可复用的科研绘图模块、读取既有 Stage30 数值产物、生成正式图件及可重绘的数据资产、运行必要检查并提交中文交付报告。**不是仅给出绘图建议或生成几张示意图。**

本轮阶段名 `stage30_viz`（简称 Stage30-V）。研究目标是将已有科研计算与绘图彻底解耦，建立一套后续 Stage30-R、Stage31、其他地球物理与生成模型实验可以统一调用的固定可视化工具包。它应当提供标准地震正演、FWI 速度反演、三维离散地质体、稀疏约束及制导生成结果的正式图件，适用于论文、报告及后续对比。图内保留必要坐标、单位、色标、图例和短面板标题，删除重复解释性文字、大段标题、指标堆叠、运行状态和文件路径等内容；详细说明放在独立 caption/报告中。

**不做新的科学试验。** 不改变既有真值、采集、正反演、Flow、物性、优化参数、指标、随机源、候选选择及原始结果；不重新运行 FWI、D-Flow、训练、完整正演或搜索最优 seed；不修改历史 run 的源码快照、封存记录或图件。不将后处理显示增强作为新观测或新的反演结果。不根据图件视觉效果改动数值。默认完全 CPU 后处理（VTK 可使用软件渲染或可用图形后端），不要占用正在用于科研计算的 GPU。确有缺失资产先恢复、校验原资产；不存在则如实标记 unavailable，不伪造。原则上无需重新进行任何数值模拟；只有已经存在的波场快照才可画传播图，本轮不为补图重新传播。

## 1. 已知工作基础与需要核对的实际资产

基准仓库 `https://github.com/MMMCCY/flow2`，之前审查 commit `88c70fe5904536b998b533886f9f27c379fa4e66`；远端当前 HEAD 可能不同，先记录实际 HEAD、branch、status、remote、AGENTS.md 和项目约定。只读检查历史文件，保留工作区已有修改，不 reset/checkout 覆盖、不提交或推送。

工程根下相关路径：

```text
project/geodata-3d-conditional/
  scripts/stage30/figures.py
  scripts/stage30/common.py
  scripts/stage30/flow.py
  scripts/stage30/evaluate.py
  scripts/stage30/postprocess.py
  scripts/stage1/visualize_probability_guidance.py
  experiments/stage30_wave_physics_generation/runs/run_20261202_v2/
    RUN_CONFIG.json
    REPORT.md
    DECISIONS.md
    INVERSION_SEALED.json
    GENERATION_SEALED.json
    public/conditions.npz
    public/survey.npz
    public/survey.json
    public/velocity_background.npz
    private/truth.npz
    private/observations.npz
    private/geometry/CANDIDATES.json
    inversion/candidate_L.pt
    inversion/candidate_F.pt
    baseline/A.pt
    guided/candidates/...
    evaluation/EVALUATION.json
    evaluation/predictions.npz
    evaluation/class_metrics.csv
    evaluation/signal_noise_metrics.csv
    figures/
    optional_seed142/
    optional_fine_grid/
```

以上是已审查版本的路径线索，不是保证服务器中每个二进制文件都存在；最终以当前封存 JSON 中实际记录的资产路径、字段、哈希及文件为准。尤其 `GENERATION_SEALED.json` 的 `asset` 与 `INVERSION_SEALED.json` 的 `chosen` 决定最终 B/FWI，不得假定末次 checkpoint 必为入选项。seed42 是主源，seed142 是补充源，两者对应同一真值和同一观测。v1 只用于历史阻塞记录，不作为正式图件输入。

已知实验：原生 64³ 多厚层—宽缓褶皱，原始坐标 XYZ、Z 向上，名义轴范围约 −1920 至 1920 m，历史实际节点间距约 60.9524 m；非空气真值类别 raw 0、1、2、4，目标层 raw 2；固定 8 口真实井；三维常密度标量声学，1–5 Hz，有效记录时间间隔 8 ms，16 炮，每炮 441 道，12 训练、4 留出。所有数字仍应以运行资产核对。不要为图件重新定义地质体的范围或将覆盖层称为海水、将标量记录擅自标为 Pa。

现有绘图存在的问题：`scripts/stage30/figures.py::block()` 实际仅画三个相交剖面；现有 FWI 面板混合速度、梯度、误差和评分；炮集图将强直达波及弱背景差异共用动态范围，地下事件难以观察；现有标题较长、三维坐标文字可能重叠。已有 `scripts/stage1/visualize_probability_guidance.py` 提供 `LABEL_COLORS`、`_image_grid()`、`_binary_surface()`、`_cutaway_keep()`、`_add_categorical_volume()`、`_add_target_geometry()`、`_add_boreholes()`、`render_triplet()`、`export_vtk_volumes()` 等，优先抽取/复用成熟实现而非重复编写。但 `_image_grid()` 使用单位间距的 cell-data，不能不经坐标适配直接当作 Stage30 物理坐标网格；原绘图函数只读复用或通过兼容包装，避免破坏历史调用。

参考原论文 Ghyselincks et al. (2026), *Synthetic Geology: Structural Geology Meets Deep Learning*, DOI: [10.1029/2025JH000986](https://doi.org/10.1029/2025JH000986)。参考其 Figure 4（完整三维体与切角）、Figure 5（真值与稀疏条件）、Figure 7（上排完整体、下排切角，统一视角与岩性图例）、Figure 8（透明外部、单独显示目标岩性）。Figure 6 的生成轨迹只在实际保存中间 ODE 状态时使用；Figure 9 的概率等值面是多实现统计，不可用仅两个优化源冒充校准后验。本轮**参考版式和空间表达，不复制论文图片或硬套岩性颜色/真实岩石名称**。统一色表以仓库实际类别映射和历史 `LABEL_COLORS` 为权威。FWI 图件参考 Virieux & Operto (2009), DOI: [10.1190/1.3238367](https://doi.org/10.1190/1.3238367) 所代表的波形反演展示习惯：真值、初始、反演速度、共同色标、误差与观测/预测/残差独立展示；不是要求复现其算法或图件数值。

## 2. 模块架构：建立固定接口，而不是一次性脚本

先检查仓库是否已经有正式通用可视化包；有则扩展其公开接口，避免出现多个重复绘图工具。若无，建议在项目下新增 `geoviz/` Python 包，使用实际项目 import/PYTHONPATH 规范（不要引入 pip 全局同名包冲突）。以下为推荐组织，允许按仓库实际规范调整，但公共接口及数据契约必须完整：

```text
project/geodata-3d-conditional/
  geoviz/
    __init__.py                # 对外稳定接口与版本
    contracts.py               # volume/survey/gather/metrics 数据契约
    styles.py                  # rc_context、类别颜色、物性色标、单位、布局
    coordinates.py             # XYZ、剖面、物理坐标与 VTK 支撑转换
    geology.py                 # PyVista 完整体、切角、目标体、井及 2D 剖面
    seismic.py                 # 采集系统、子波、炮集、显示增益、道曲线
    inversion.py               # 速度模型、误差、剖面曲线、收敛曲线
    comparison.py              # 同源 A/B/Truth、接触界面、错分区域
    export.py                  # PNG/PDF/SVG/VTK、manifest、caption
    adapters/
      stage30.py               # 只此处知道 Stage30 文件名和键
    presets/
      paper_v1.yaml            # 统一长期默认科研样式
      stage30_viz_v1.yaml      # 当前数据选择、图件清单和视图设置
    cli.py
    README.md
  scripts/stage30_viz/
    run.py                     # 薄 CLI 包装，调用公用 geoviz
  tests/test_geoviz_*.py
  experiments/stage30_wave_physics_generation/visualizations/
    stage30_viz_<run_id>/
      figures/paper/
      figures/diagnostic/
      panels/
      data/
      vtk/
      reports/
      manifests/
```

公共层不得依赖 Stage30 目录、checkpoint 类、网络权重或 Deepwave。只接受纯数值数组、坐标、公开条件、采集和显示配置；所有 Stage30 读取逻辑集中到 adapter。禁止在绘图 import 时触发训练模型加载、CUDA 初始化、求解器初始化、正反演或数据修改。对于 `baseline_state()` 或历史 `.pt` 文件，优先直接读取保存的张量/数组并 CPU 加载；仅可信本地封存资产且确需旧类反序列化时按安全的既有契约处理，不能以重新加载模型/推理替代缺失结果。不得在 adapter 中重新解码并替换最终硬场，除非封存资产本身只存了明确的原始离散标签表示且转换是原始确定性数据契约的一部分；记录转换。

建议公共接口（名称可按已有包适配，功能必须提供）：

```python
render_geology(volume, geometry, style, view, *, condition=None, ax=None)
render_geology_comparison(volumes, geometry, style, view, *, condition=None)
render_target_bodies(volumes, geometry, labels, style, view, *, condition=None)
plot_section(volume, geometry, axis, index, style, *, ax=None)
plot_survey(survey, geometry, style, *, ax=None)
plot_shot_gather(gather, time, receiver_coordinates, style, *, display=None, ax=None)
plot_trace_comparison(traces, time, style, *, ax=None)
plot_velocity_comparison(models, geometry, sections, style)
plot_velocity_profiles(models, geometry, locations, style)
export_figure(figure, output, style, provenance)
```

以上是接口示意，正式实现须统一类型、输入验证、可组合面板、色标及错误消息；不需要为每种实验创建新 renderer。明确区分 `VolumeData`（离散/连续/布尔）、`Geometry`（坐标、轴向、单位、支撑语义）、`ConditionData`（S/M0/井/地表）、`SurveyData`（shot ID、receiver ID、世界坐标）、`GatherData`（shot、receiver、time）、`DisplaySpec`（显示窗、色标、增益、裁剪、相机）和 `FigureSpec`（面板顺序、数据来源）。可选字段缺失显式报告，不静默填零。提供一个独立小合成数组示例，仅供调用演示/单元测试，绝不能进入 Stage30 正式图件。

## 3. 统一科研视觉规范（paper_v1，未来默认复用）

- 白色背景，深灰文字，低饱和连续色标，适度留白，统一线宽/字号/面板边距。不加渐变背景、阴影、彩色状态徽章、装饰边框、大型总标题或大段说明。默认英文短标签以便论文使用（True, Initial, FWI, Flow-only, Guided, Residual 等）；中文解释在 `CAPTIONS_zh.md` 与报告。可配置中文标签，不强依赖特定字体文件；使用合法已安装字体，记录回退，不上传字体文件。
- 字体统一无衬线，例如 Arial/Liberation Sans/DejaVu Sans 按可用性回退；最终版面标签约8–10 pt，面板字母 (a), (b) 等约10 pt；轴标签和刻度不过密。以实际输出物理尺寸检查可读性。优先单栏约85 mm、双栏约180 mm 宽的版式；多面板过密就拆图，不以缩小字号解决。线宽约0.8–1.2 pt；不同方法在曲线中有固定颜色及线型双重区分。上述值可在 preset 内配置但同一批不得逐图临场改变。
- 岩性色板沿用 `LABEL_COLORS` 的 raw −1..13 语义；统一 category→color→名称映射，必要时只显示实际出现类别的共同图例（Truth/A/B 并集，包含误生成类别），颜色不可按当次唯一值重排。空气/域外默认透明或白，保留单独说明；不得把不存在于真值的预测类别隐藏。`ListedColormap` + 离散 BoundaryNorm 或精确单元材质，禁止线性插值造成假岩性。若未来需要低饱和替代配色，应作为另一命名 preset，保留对应关系，当前默认历史色板以便与原论文/旧实验一致。
- 连续 Vp 默认 `viridis`（或仓库中统一并已批准的连续顺序色图），单位 km/s，所有可直接比较的面板共享 min/max；主图严格涵盖相关数据的完整有限范围（至少包括真值、背景、选定 FWI；不把水/空气错误参与地下色标）；附加“细节增强”图可使用真值范围或预先声明的共同固定窗口，但必须标明 clip 范围、上下溢出比例和扩展色标，不取代主图。跨实验可配置固定物理范围。速度差/残差用以0为中心的发散色标（如 `RdBu_r`），同组共用对称界限；地震炮集以灰度 `seismic`/`gray` 中一套固定黑白极性约定，优先灰度，正负对称，不混淆振幅极性；残差可独立色标并明确单位。缺测/无效域透明或灰底，不当作0。
- 三维模型使用正交相机、统一视角、固定包围盒/物理轴比例、统一照明与材质、统一切角，不开启每个 mesh 自适应 camera fit。推荐沿既有渲染器 `(1.72,-1.35,1.38)` 相对中心的相机方向（Z 向上），parallel projection，统一 parallel_scale。使用中性白背景、适度方向光/抗锯齿，避免过强环境阴影导致岩性颜色难辨。保留小型 XYZ 方向标或共同尺度说明，避免每个立体面板塞满坐标标签；至少共同图例或坐标/尺度信息。井符号、线宽、真实井颜色统一。
- 正式论文图仅保留科学必要信息；梯度统计、源 RMS、NFE、耗时、详细优化/日志曲线统一放 `diagnostic/`，不进入主图。一个图只表达一个主要科学问题。全局标题、文件路径、参数长句全部移入 caption 或 manifest。
- 默认 PNG（600 dpi 或与物理尺寸等价的真实像素密度，最低300 dpi）、PDF；二维曲线/剖面/矢量标注可额外 SVG，3D 网格图采用高分辨率栅格嵌入 PDF/SVG 时如实记录，不宣称完全矢量化。保存单面板高清图与组图，保留无损原图、字体及版本元数据，不使用截图放大冒充高清。不输出透明背景造成论文白底对比变化；透明版仅作可选附加资产。

## 4. 数值坐标与资产适配（优先验收）

Stage30 原始数组为 XYZ，Z 向上；求解器可能是 `[depth,Y,X]`。adapter 从真实 `origin_xyz`、`spacing_xyz`、`xyz_to_m`/坐标数组构建物理坐标，验证轴序及翻转，不用图像外观猜测。64 个节点跨63个间距的物理跨度与64个中心采样单元的渲染支撑不同：若资产是节点样本，连续场使用 point-data 节点坐标；离散标签体以样本中心 Voronoi 支撑绘制（边界裁剪至真实节点域，或显式记录半格扩展），推荐用 `RectilinearGrid` 的中点单元边界并在已知物理范围裁剪；若资产是 cell-centered，使用实际单元边界。不要将原点作为 cell corner 后整体平移半格。统一记录科学坐标范围和显示包围盒。VTK 的 x-fastest 展平应与 XYZ 数组 `ravel(order='F')` 对应，验证非对称标记位置、地表、井列、切片与标签一致。

二维剖面 XZ/YZ 可将垂直轴转换为从统一已知基准向下的 `Depth (km)`（明确基准，如最高原地质 Z 节点），或保留 `Elevation (km)` 向上；同一组所有面板一致，不混用局部地表相对深度和全局深度。XY 水平图保留 X/Y 物理坐标。原坐标转换与剖面 `extent` 使用真实物理边界/半格约定；绘制二维剖面默认不夸大垂直比例。井位置严格从 `boreholes`/M0、公开 `surface_z` 和真实几何读取，不能把未观测井段或整个 S 当作已知条件。

Stage30 adapter 首先生成 `ASSET_INVENTORY.json`，逐项记录 path、SHA256、大小、shape、dtype、键、坐标、封存身份和存在状态。需要的实际数组优先从以下既有内容读取（核对实际键）：

- `private/truth.npz` 中 `raw`、`vp`、`target_raw_id`；`public/conditions.npz` 中原 M0、S、井位置、已知值、地表、坐标；评价未知域严格 `U=S & ~M0`。
- 读取 `baseline/A.pt` 或封存指向的 A 数值；B 从 `GENERATION_SEALED.json` 指向的 `asset` 获取；明确区分原始 raw 和物理有效解码，主 A/B 图使用与原正式评价相同的 effective hard labels，另输出 raw 对比/空气修正诊断（若不同）。不要以软概率 argmax 重造结果。
- 背景速度 `public/velocity_background.npz['vp']`；低频/全频反演资产实际 `vp`；按 `INVERSION_SEALED.json` 选择正式 FWI，若选背景则明确说明。选定候选与阶段末态不是同一个概念。
- `public/survey.npz` / `survey.json` 中 source/receiver 坐标与索引、采样、子波及频谱；`evaluation/predictions.npz` 中 train/heldout 的 shot ID 与 noisy/background/FWI/A/B 对应记录；`private/observations.npz` 中 clean、realized_noise；按真实 ID 映射，不把数组第0行误认作 shot 0。确认 shape/time 轴、接收器排序、可用掩码。读取固定剖面 `RUN_CONFIG.json` 的 `fixed_section_index_xyz`。
- seed142 读取其独立封存和评价，不用 seed42 的 B、预测或源替代；精网格图只用 `optional_fine_grid/` 的现有数据与已记录的比较尺度。若波场快照或 ODE 中间状态未保存，不生成这些图；只保存当前真实末态时明确其含义。

正式重绘前记录原始输入哈希；后续再次校验未改变。所有对比图必须使用同一资产/同一 seed/同一坐标/同一方法的封存记录。评价进程允许只读真值与留出记录，不能回写优化器；本轮绘图不是推理过程。

## 5. 标准地球物理正演图件（P01–P05）

### P01 — Acquisition and velocity model

- 真实 Vp 三维体或可读的 XZ/YZ 剖面，加真实震源和接收器采集平面；独立 XY 平面采集图，区分训练炮、留出炮、接收器和真实钻井（如果显示）。
- 原地质域、声学覆盖/扩展区及 PML 用单独几何小图或简洁边界符号，不把整个 PML 放进速度反演主图。说明理想化声学覆盖层、常密度，数值边界不是真实地层。
- 物性码本可作为单独诊断图，不能把 Vp 图误称为密度、阻抗或反射地震解释结果。

### P02 — Source wavelet and spectrum

读取真实注入子波与时间轴，画子波时序和归一化振幅谱（两个面板，时间 s、频率 Hz、振幅实际记录单位或归一化无量纲），标记实际有效频带，若有 solver/record 两种采样明确用哪种。不用重新生成理论 Ricker 波形替代实际波子。

### P03 — Common-shot gathers（标准炮集）

固定第一训练炮和第一留出炮（从实际 sealed shot ID 列表读取；如果预注册顺序不明确，取最小 ID 并记录）。每炮选离该炮世界坐标最近的接收器 X 向线（固定 Y）与 Y 向线（固定 X），最近并列取低坐标；接收器沿实际物理位置/带符号偏移距排序，线的选择由公开几何决定，不挑最清晰的事件。横轴 `Receiver X/Y (km)` 或 `Signed offset (km)`，纵轴 `Time (s)` 向下增大。保留有效道掩码，标明被排除的近偏移距；不将 X/Y 混为一条折线，不把任意接收器索引当物理距离。原始完整炮集用共同零对称灰度振幅色标（默认按共同有效样本绝对值99.5分位仅作显示截断，记录截断比例；必要时同时给未截断范围）。Clean/Observed/Noise 可拆分为独立组，不把噪声和全场图强行用同一巨大色标导致不可见。

### P04 — Background-difference response（地下敏感显示）

标准炮集之外，另画 `d_obs - d_bg`，可用已存在的 `d_clean - d_bg` 作为事后参考；观察、FWI、A、B 均减**同一炮、同一接收线、同一背景预测**，物理残差 `d_pred-d_obs` 保持原定义。背景差分是包含多种传播成分的诊断信号，**不等于已严格分离的反射波**。图名用 `Background-difference` 或 `Enhanced gather`，禁止未经分离标作纯反射、RTM 或 LSRTM。

主增强图优先仅采用共同背景差分与固定对称振幅色标（同组99.5分位，记录 clip）；如增加显示级时间增益/AGC/直达波 mute，必须另输出附图、固定同一参数与掩码并标 `Display gain`/`Muted display`；默认不做逐道 AGC，也不根据真值挑窗。所有变换仅作用于内存中的显示副本，不写回原炮集或更改误差/评价。若增强后仍无法辨认弱事件，如实说明，不画人工同相轴。

### P05 — Wavefield snapshots（条件可用）

只在存在真实传播快照且具备时间、网格和单位信息时绘制固定 3–4 个时刻的三维波场剖面，统一振幅色标、显示震源/接收平面。没有真实快照则写 `UNAVAILABLE_NOT_SAVED`，不重新传播、不以炮集插值或绘制路径假冒波场。P05 可缺失，不阻塞其他图件。

## 6. 标准 FWI 反演结果图件（P06–P10）

### P06 — True / Initial / FWI velocity

这是连续反演核心主图。列固定 `True`, `Initial`, `FWI`；每行对应固定 XZ、YZ 或必要的 XY 剖面。为保证单个面板清晰，可输出 XZ、YZ、XY 三张独立组图，不把所有剖面强塞进一张图。采用共同物理色标、物理长宽比、固定位置，显示地下连续速度；需要展示覆盖层时另作图或用公共遮罩。原始数值不能重采样平滑后冒充更精细的结果。主图无梯度/指标表/柱状图。

### P07 — Velocity errors

独立比较 `Initial - True` 和 `FWI - True`，统一对称差值色标、同剖面、单位 km/s（或全部 m/s，preset 固定）。必要时另画绝对误差；地表外和原未知域之外按说明处理，不以空区0误差美化。可附 low/full FWI 阶段剖面对比，但必须区分最终入选模型。色标截断量进入 manifest。

### P08 — Vertical velocity profiles

沿固定公开几何位置提取垂向曲线，至少中心与沿 X、Y 方向的两个井外位置（推荐索引候选 `(32,32),(16,32),(48,32),(32,16),(32,48)`，按固定顺序，跳过真实井，若地下有效范围为空则记录；实际原始条件和轴语义优先）。固定位置表在渲染前保存。Truth、Initial、FWI 在同一轴叠加，Vp 横轴、Depth/Elevation 纵轴；真值类别查表采用阶梯曲线、连续 FWI 使用原始样本连线；所有位置共享速度与深度显示范围。标出剖面位置对应地图，不根据 FWI 最好处筛选。

### P09 — Observed / Calculated / Residual

标准三列 `Observed`, `Calculated`, `Residual`，分别为背景、FWI 的正式数据；优先 FWI 主图，背景单独对照图。第一训练与第一留出按 P03 固定选择，可分图。观测与预测同色标，残差单独对称色标，明确为 Calculated − Observed；使用真实保存波形，不做事后时移、振幅重新拟合。附同一炮/接收线的背景差分三列图用于看地下敏感事件；图内不混用不同处理的观测与预测。

### P10 — Trace comparison and convergence

从有效接收线中预先取近、中、远偏移距分位点（如25%、50%、75%，按绝对偏移距排序，重复索引去重，记录实际 receiver ID），画观测、背景、FWI 的波形叠加；统一实际时轴、振幅单位；可另给背景差分的对应曲线。曲线不作独立时间对齐、不逐条归一化。FWI 收敛历史独立出图（诊断或附图），不同频带目标不能直接连成同一收敛曲线；优先使用已存固定频带比较值；小批量误差明确标注。已存在首轮梯度可作诊断，不能称之为 RTM 成像或分辨率/后验概率。没有真实结果就标不可用。

## 7. 原论文风格的三维地质生成主图（P11–P16）

采用 PyVista/VTK 真正提取体素单元外表面和内部切角，不再以三个交叉二维切面作为主三维体。对于离散岩性使用原始体素单元及其暴露面，禁止 Gaussian smoothing、Marching Cubes 平滑、闭运算、填补孔洞、去除小块等改变地质结果的处理；可对显示网格抗锯齿。每类独立绘制或提取整个可见边界，确保相邻类别接触无重叠闪烁、无遗漏和无伪透明。目标体可用外边界 mesh 但不能移动界面；若为显示附加等值面，标记算法与非定量用途，不取代 voxel 主图。

### P11 — Geological model and sparse conditions

两列或三列：真实完整三维岩性体、仅公开地表+8口真实钻井、真实切角与井位置（可拆图）。已知条件可用真实岩性柱段显示，井轨迹/点按几何标注；其余未观测区域透明。展示与原论文 Figure 5 相近的信息组织，绝不把地下真值或伪井画成已知条件。统一图例与相机。

### P12 — Geological reconstruction（最重要的生成主图）

参考原论文 Figure 7：对 seed42 生成一张 `2 × 3` 图，上排完整体，下排相同角落 L 形切角，三列 `True`, `Flow-only`, `Guided`。seed142 生成完全相同配置的独立组图；如需要双源总览，可附一张共用真值的多面板图，但不压缩主图。

切角配置固定 `cut_fraction=0.5`，默认使用已有 `_cutaway_keep()` 的语义（移除 `x>=mid_x & y<mid_y` 的竖直角块，对64³约为 x≥32、y<32）；切除方向必须朝共同相机可见角；必要时依据世界轴与相机几何统一选择朝向，不以生成效果调切角。完整体与切角沿用相同包围盒、相机平行尺度；不要对每个方法或切角后剩余体重新 fit。切角只作用于显示 mask，不修改原始岩性。每个面板仅面板字母和必要短标题，图例放整组外部。

### P13 — Target lithology geometry

参考原论文 Figure 8，隐藏非目标岩性，真实域仅用浅灰线框/低透明边界，分别显示真值、A、B 的目标岩性 raw2（读取实际 target_raw_id，不硬编码通用 renderer）。固定相机与裁剪范围；保留全部目标体碎片，不隐藏误报。附可选真值轮廓/半透明叠加，单独输出，不掩盖差异。井只显示实际观测位置。对每个 seed 生成一张独立比较图。可另外输出错误类别（真值未出现但 A/B 实际出现的所有类别），使用共同图例；不宣称所有虚假类别都是侵入体，按已核实语义描述。

### P14 — Sections and interface geometry

固定 XYZ 三剖面同列 Truth/A/B，离散颜色与三维完全一致；目标层上/下边界可提取真实物理高程，但多重交叉、缺失、分支时不能强行取单个表面掩盖错误。若采用逐柱 top/bottom，必须保存存在 mask、连续性/多段统计，并标为最上/最下目标体素边界；共同有效柱上的高程差单独色标，未命中柱显式 mask，不填零。另输出目标厚度地图（按实际支撑与已保存/同定义重算厚度；不得用首末跨度代替不连续目标总厚度），Truth/A/B 共同色标、差值图与缺失区域。若计算新的派生诊断，不覆盖原指标或原状态，公式写在报告。

### P15 — Geological errors and changes

仅在原未知地下域 U 对真实标签计算分类：A正确/B正确、A错误/B正确（纠正）、A正确/B错误（新错误）、A错误/B错误（仍错）；另目标层 TP/FP/FN 图（同一 U，TP 可单列，不以错误体素比例代替位置）。采用固定语义颜色及独立图例；三维可将错误区域作为真实体素 mesh 叠加淡色域边框，二维剖面清晰呈现修正位置。不要把井/地表及空气的天然高准确率计入井外改善。不使用原始预测与有效预测混合比较。

### P16 — Two-source reconstruction and seismic consistency

正式 seed42、补充 seed142 以相同相机、相同颜色展示对应 A/B 的三维体与切角；提供简洁指标对比独立小图（mIoU、目标 IoU、Boundary-F1、留出炮硬误差，读取原封存数值，完整指标表留在报告）。如需展示波形一致性，另输出 A/B 各自的 Observed/Calculated/Residual 标准三列或固定道曲线，沿用 P09 约定并明确使用硬岩性预测。不要用两个 seed 构造连续概率置信区间或称为后验；不画未经保存的 ODE 轨迹。本轮不是优化结果选择实验，两个 seed 都必须展示，不能仅挑 seed42。

## 8. 诊断图与扩展能力

已有 Fig06 等开发诊断图从原数据重绘、与主图分离：固定硬目标随更新次数、soft/hard gap、梯度链 RMS、Softmax 饱和、源偏移、边缘/内部变化、资源与时间。仅画真实存在且有明确语义的数据，不添加曲线平滑导致虚假收敛；频带切换用短分隔线，图注解释。已有精网格单炮比较绘成独立诊断图，使用同物理接收线、同时间、共同显示增益和实际报告数值，不重新计算；背景归一化的粗细网格差异不得误称为纯反射误差。保留原 Stage30 科学结论及跨网格局限。

公共模块同时提供未来可直接调用的可选组件：独立地质类别接触界面、断层/侵入体目标 mesh、多个真实生成实现的经验出现频率图、真实保存的 ODE 轨迹、独立波场快照、未来其他连续物性图。**本轮仅开发通用接口和必要小数组测试，不虚构 Stage30 并不存在的数据，不要求运行未来实验。** 多实现频率必须注明样本数和统计定义，不能默认为后验置信度。

## 9. 可复现导出、CLI、配置与自动化

使用固定 `paper_v1` 样式和 Stage30 数据 preset。全部图件由一条 CLI 批量生成，另外支持按单图 ID 或图件族重绘。建议命令（按真实项目环境调整并实际执行，报告提供准确命令）：

```bash
cd project/geodata-3d-conditional
python -m scripts.stage30_viz.run \
  --run-dir experiments/stage30_wave_physics_generation/runs/run_20261202_v2 \
  --preset geoviz/presets/stage30_viz_v1.yaml \
  --style geoviz/presets/paper_v1.yaml \
  --output-dir experiments/stage30_wave_physics_generation/visualizations/stage30_viz_<run_id> \
  --figures all --seeds 42 142
# 同一程序支持 --figures P06,P12,P13 --seeds 42；另提供 --list-figures、--validate-only
```

输出目录必须实际唯一，不把 `<run_id>` 字面当路径；已有目录仅在 manifest/config/asset hash 完全一致且显式 `--resume` 时补缺；默认不覆盖任何结果。支持从新目录重绘同配置。CLI 在启动时冻结并保存解析后的 YAML/JSON 配置、实际轴、每个图的 panel 顺序、切片/井/炮/道 ID、相机 pose/parallel_scale、切角 mask 规则、图幅尺寸、色标、处理方式、数据路径及 hash。对同一数据的绘图不得每次随机变更。尽量在 headless server 使用 Matplotlib Agg + PyVista off_screen，核实当前 VTK 的 EGL/OSMesa/Xvfb 能力再选择；优先已安装依赖、隔离环境、不升级破坏原 Torch/CUDA；若无3D后端，安装兼容绘图依赖或使用可用软件渲染，不能将旧交叉切片冒充完整3D。仍不可用则保留二维图和明确 blocker；不修改科研模型环境。所有计算时间记录，不需要运行 GPU 反演。

导出 `data/stage30_plot_assets.npz` 或按大小拆分的压缩 NPZ：原始真值/有效及 raw A/B、S、M0、已知值、物理坐标、背景/FWI/低频全频速度、目标体与必要派生图、真实炮集及索引（如可用）、指标及数据字典。用原数组的准确 dtype/无损压缩，控制 Git 文件大小（单文件建议小于50 MiB；大型原始资产可保留在服务器/外部存储并给 hash 和路径索引）。不要擅自 push；公开同步范围需用户决定。保存原有科研数据身份，绘图用导出副本不得替换原资产。导出真实地质/物性 VTK（按 geometry 使用 VTI 或 VTR）、目标体 VTP（如适用）供 ParaView/PyVista 统一查看，保留类别/单位与坐标元数据，避免误导性的平滑网格。验证 VTK 重新读取后类别、坐标、数量一致。

每张图写 `FIGURE_MANIFEST.json`：图件 ID、文件路径及 SHA256、绘图模块/版本、源码 commit、输入资产 hash、seed、选定方法、色标范围/clip 比例、时轴/坐标/切片/相机/切角、掩码和显示变换、渲染尺寸/实际 DPI、可用状态。`CAPTIONS_zh.md` 与 `CAPTIONS_en.md` 给出短正式图注，包含必要实验与图件处理定义；不把 caption 写入图内。保存 `STYLE_RESOLVED.json`、`ASSET_INVENTORY.json`、`DISPLAY_METADATA.json`、`COMMANDS.md`、`ENVIRONMENT.json`、`VERIFICATION.json`，以及主图索引（`FIGURES.md`，按 P01–P16 排列并使用相对链接）。诊断数据保留 CSV/JSON；大型数组不嵌入 Markdown。

## 10. 验收与交付

必要检查（小数组单测 + 真实 Stage30 重绘，不进行额外科学模拟）：

1. 非对称 3D 标签体 XYZ→VTK→切片回读一致；节点/单元坐标、Z/depth 转换、井位置、裁剪后可见范围无半格误差；完整体与切角使用同相机。分类色板与历史 raw label 对应，不出现插值假类或隐藏误报。
2. 速度、炮集轴和单位正确；shot ID 与 receiver ID 一致；时间向下、预测/观测同振幅尺度；背景差分及残差由原始数组验证等式；显示变换不改变原数组。用数组 hash/数值断言验证。图件有效域与既有评价一致。
3. 真实源的硬岩性、选定 FWI、公开条件以及封存预测的资产 hash 与原记录一致；重绘前后原 run 文件无修改。既有正式指标/状态未被重算覆盖；新的派生统计仅作绘图诊断并说明定义。
4. 实际生成并打开检查所有 PNG/PDF（至少逐图查看完整画面和典型局部）。检查裁边、字体缺字、3D 轴标题重叠、图例遮挡、颜色/相机/范围不一致、空白误渲染、矢量与栅格输出实际分辨率。不接受只有文件存在的形式验收。必要时在同一配置内修复版式并重绘；不改科研数据。记录真实逐图验收结果和修订原因。
5. 用新 CLI 在另一输出子目录重绘 P06 和 P12 至少各一次，验证数据/样式/视图 metadata 一致；图像哈希因不同后端抗锯齿或时间戳可能不同，不能无依据要求跨机器逐像素一致。可在同一环境比较渲染差异，记录误差；不得为了追求字节一致修改地质数据。检查 API 可由独立脚本 import、示例调用，无 Deepwave/模型权重依赖。
6. 执行新增单测、`git diff --check`，记录实际结果；保留用户已有修改。更新 README：如何在后续 Stage31/其他项目中通过 adapter 和统一 preset 调用，不需要复制整份绘图脚本；如何扩展物性/目标、覆盖样式、单图重绘、VTK 查看和缺失资产处理。

最终交付应包括：新可复用绘图模块及固定 preset、可直接运行的 CLI、真实 Stage30 seed42/142 论文图件和诊断图、单面板高清文件、对应数值与 VTK 导出、完整图注与 manifest、实际命令/环境/验收、中文 `REPORT.md`（逐项列出实际生成路径、图件清单、样式决策、数据来源及任何缺失资产）。状态区分 `COMPLETED`（所有必需且有数据支持的图件生成并验收）、`PARTIAL_ASSET_MISSING`、`PARTIAL_RENDER_BACKEND`、`FAILED_VALIDATION`；可选 P05 等未保存不算必需图件失败，但须在清单中说明。若核心硬岩性或 FWI 资产缺失，报告具体文件与 hash，其他可用图仍完成，不从旧图像反推数值，不以旧 PNG 冒充重新渲染。

**现在开始实际开发和重绘，不再提出另一套科研实验。** 先核对数据、实现公共模块和样式，随后生成正式图件、查看并修订版式，最后输出可复用调用说明和真实交付路径。本轮任何内容都不得作为提高 Stage30 生成精度的新算法结果；之后 Stage30-R 等科研扩展直接使用这套模块。
