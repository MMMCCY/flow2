"""Render the evidence and limitations directly from the evaluated numbers."""
from pathlib import Path

from .common import CONTINUOUS, FLOW


def number(x, places=4):
    return "—" if x is None else f"{x:.{places}f}"


def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def append_table(lines, heads, rows):
    lines.extend(["", "| " + " | ".join(heads) + " |",
                  "| " + " | ".join("---" for _ in heads) + " |"])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def strength_report(out, evaluations, strength):
    lines = ["# Stage28 Strength 前端离线评价", "",
             "Strength 的冻结协议规划了 3 个案例和 3 个 seed。以下先核对实际保存的预测、回执及复用记录，再评价已完成的地球物理前端。",
             "不同案例分别使用各自真值、观测、布局和固定 mask。Laccolith 的复用预测与主实验相同，属于同一份证据。",
             "fullgeo 的剖面固定用网格中点，各案例不套用 Laccolith 的目标帽部和 raw9 分母。", ""]
    lines += [f"- Strength 正式预测封存文件{'存在' if strength['prediction_seal_exists'] else '缺失'}。",
              f"- 在 Stage28 Strength 目录找到 {len(strength['found_run_files'])} 个预测、回执、运行日志、评价或报告候选文件。",
              "- 完整的文件及复用关联见 [STRENGTH_STATUS.json](STRENGTH_STATUS.json)。"]
    for case, record in strength["cases"].items():
        lines += ["", f"## {case}", ""]
        result = evaluations.get(case)
        reused = [(s, a) for s, group in record["reused"].items() for a, detail in group.items() if detail["verified"]]
        saved = sum(v == "verified saved prediction" for group in record["predictions"].values() for v in group.values())
        absent = sum(v == "missing verified Strength inference" for group in record["predictions"].values() for v in group.values())
        lines += [f"已核对 {saved} 份 Strength 新预测，{len(reused)} 份历史复用预测，{absent} 份缺少已核验的 Strength 推理结果。",
                  "历史复用包括 " + ("、".join(f"seed{seed} {arm}" for seed, arm in reused) or "零份预测") + "。"]
        if record["prior_source_underground_air"]:
            lines += [f"历史 A42 在真实地下含 {record['prior_source_underground_air']} 个空气体素。历史前端构建先验时处理了这些体素，"
                      "精确连续先验未单独保存。本次只评价保存的连续更新、分类标签和掩码。"]
        if result:
            append_table(lines, ["连续场", "全记录地震相对 L2", "地下阻抗 MAE（MRayl）"],
                         [(r["arm"], number(r["seismic_relative_l2"]),
                           number(r["underground_Z_mae"]/1e6) if r["underground_Z_mae"] is not None else "—")
                          for r in result.summary])
            append_table(lines, ["条件", "候选体素", "保留", "错误保留", "保留准确率"],
                         [(r["arm"], r["candidates"], r["retained"], r["wrong"], pct(r["accuracy"]))
                          for r in result.quality if r["raw_label"] == "ALL"])
            lines += [f"[数值汇总]({case}/metrics/physics_summary.csv) · [图件]({case}/figures/CAPTIONS.md)"]
    lines += ["", "上述前端结果只支持案例内的描述比较。跨 seed 的 Strong 或 Strong-prior 生成结果仍需对应的冻结预测、完整回执及模型和随机源身份验证。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(out, case, data, metadata, strength, verification, command, elapsed):
    s = {r["arm"]: r for r in data.summary}

    def at(method, field):
        return s.get(method, {}).get(field)

    def zmae(method, region="underground"):
        v = at(method, f"{region}_Z_mae")
        return v/1e6 if v is not None else None

    def rel(method):
        return at(method, "seismic_relative_l2")

    def delta_note(region):
        before = zmae("A prior", region)
        after = zmae(CONTINUOUS[1.0], region)
        if before is None or after is None:
            return "缺少可比较的前端物性资产。"
        return f"阻抗 MAE 从 {number(before)} 变为 {number(after)} MRayl，变化 {after-before:+.4f} MRayl。"

    nominal = CONTINUOUS[1.0]
    q = {(v["arm"], v["raw_label"]): v for v in data.quality}
    original = q.get(("D0", "ALL"), {})
    d = q.get(("D", "ALL"), {})
    selected = q.get(("Selected", "ALL"), {})
    selected9 = q.get(("Selected", 9), {})
    prior = q.get(("Prior-same-mask", "ALL"), {})
    matched = q.get(("Matched-thinning", "ALL"), {})
    statuses = {}
    for e in verification["audit"].values():
        st = e["status"]
        statuses[st] = statuses.get(st, 0) + 1

    lines = ["# Stage28 地球物理全流程离线评价", "",
             "主实验为 LabRS 上历史 Laccolith、seed42 的 Stage28 Selective。比较链从已保存的原始合成观测和 A 先验开始，"
             "沿三组连续阻抗反演、直接分类、选择性条件及六组冻结 Flow 硬岩性预测开展。", ""]
    if rel("A prior") is not None and rel(nominal) is not None:
        direction = "下降" if rel(nominal) < rel("A prior") else "变为"
        lines += [f"完整观测窗相对 L2 从 A 先验的 **{number(rel('A prior'))}** {direction}名义连续更新的 "
                  f"**{number(rel(nominal))}**。真实地下{delta_note('underground')} 真实 raw9 区{delta_note('raw9')}"]
    if selected and prior:
        lines += [f"Selected 在固定 {selected['candidates']:,} 个候选体素中保留 {selected['retained']:,} 个，"
                  f"保留标签准确率 {pct(selected['accuracy'])}。同一掩码的先验标签准确率 {pct(prior['accuracy'])}。"
                  f"真实 raw9 候选只正确保留 {selected9['correct']}/{selected9['candidates']}，"
                  f"有 {selected9['rejected']} 个被拒绝。"]
    if all(rel(n) is not None for n in ("D", "Selected", "Prior-same-mask")):
        lines += [f"Flow D、Selected 和 Prior-same-mask 的地震相对 L2 分别为 **{number(rel('D'))}**、"
                  f"**{number(rel('Selected'))}**、**{number(rel('Prior-same-mask'))}**。"
                  "选择性保留减轻了完整 D 的退化，制导链的连续拟合改善没有保留到 Selected。"]

    lines += ["", "## 历史资产与物理口径", "",
              "Stage25 提供真值、原井和地表、固定 E_original_free、E_holdout、帽部 ROI 及原始地震。"
              "Stage26 提供 512 总布局、声学码本、地震正演配置、名义反演和 D0/D。Stage28 提供两组扰动、"
              "筛选中间量、三组新增条件与三组已封存预测。已对输入张量核验文件及内容哈希、维序、数值、"
              "原条件保留和相应注册表。输入资产和依赖的历史源码见 [ASSET_AUDIT.json](ASSET_AUDIT.json)。",
              "资产状态计数为 " + "、".join(f"{k} {v}" for k, v in sorted(statuses.items())) + "。"
              "元数据身份限制及 Strength 缺失项见 [MISSING_ASSETS.md](MISSING_ASSETS.md)。",
              "XYZ 网格保留 64³ 个原始样点，Z 向上，各轴从 −1920 至 1920 m。中心图采用 Y=26，三维图用 X=35 与 Y=26 正交剖切。"
              "真值用于参考和事后解释。地下及目标域由历史真值与冻结条件固定。背景定义为真实地下非 raw9 岩石，地表空气单列。"
              "E_holdout 沿用 Stage25 冻结评价掩码，holdout_layout 保存原始井位布局；两者均未被写入新增硬条件，柱内地震参与反演。",
              "连续反演的速度固定为 A 慢度的倒数。连续场的密度为 Z×s 派生量。每份硬岩性模型使用其自身岩性查完整声学码本，"
              "含地下出现的 raw−1。合成记录使用同一真实地下支持域、8 ms 间隔、400 点、25 Hz Ricker 子波和历史有限窗处理。",
              "保存的原观测是唯一残差基准。对真值物性正演用于重复性核对。时窗在完整记录上预定为四个连续 100 样点区间，"
              "全局与逐道数值保留所有时间样点。逐道近零分母在图件和派生有效掩码中标记，全记录振幅指标仍包含这些道。"]

    lines += ["", "## 物性空间、观测空间与地质指标"]
    order = ("Truth", "A prior", CONTINUOUS[.5], nominal, CONTINUOUS[2.0],
             "DIRECT_PRIOR", "DIRECT_UPDATED", *FLOW)
    append_table(lines, ["模型", "地下 Z MAE（MRayl）", "地下 Vp MAE（m/s）", "地下 ρ MAE（kg/m³）",
                         "真实 raw9 Z MAE（MRayl）", "背景 Z MAE（MRayl）", "地震相对 L2", "目标 IoU（U）"],
                 [(n, number(zmae(n)), number(at(n, "underground_Vp_mae"), 2), number(at(n, "underground_rho_mae"), 2),
                   number(zmae(n, "raw9")), number(zmae(n, "background")), number(rel(n)), number(at(n, "U_target_iou")))
                  for n in order if n in s])
    for key, title in (("FULL", "全场"), ("raw9", "真实 raw9 区"), ("background", "背景岩石区")):
        lines.append(f"- {title}名义更新相对 A 先验。{delta_note(key)}")
    for key, name in (("raw9", "真实 raw9 区"), ("background", "背景岩石区")):
        changes = next((r for r in data.impedance_changes if r["arm"] == nominal and r["region"] == key), None)
        if changes:
            lines.append(f"- {name}有 {changes['improved']:,} 个体素绝对阻抗误差减小，"
                         f"{changes['deteriorated']:,} 个增大，{changes['unchanged']:,} 个不变。")
    rooms = [r for r in data.seismic_rows if r["arm"] in FLOW]
    append_table(lines, ["Flow", "相关系数", "振幅 RMSE", "地下空气体素", "超窗界面", "最晚有效到时（ms）"],
                 [(r["arm"], number(r["pearson"]), number(r["rmse"], 6),
                   at(r["arm"], "underground_air"), r["interfaces_after_recording_end"],
                   number(r["max_valid_twt_ms"], 2)) for r in sorted(rooms, key=lambda row: FLOW.index(row["arm"]))])
    lines += ["历史沉积实现按样点线性分配。最后一个采样间隔内的个别超窗到时仍可能向末样点分配权重，"
              "这些数量在 [seismic_errors.csv](metrics/seismic_errors.csv) 单列。最高延迟时间和超窗统计不参与残差分母。",
              "地下空气的低阻抗和慢速度直接进入正演。D 和 Selected 的当前物理误差与地下空气、晚到时并存。"
              "这些并存关系不足以量化空气对组间误差差异的独立贡献。",
              "全域、固定区域、逐岩性的 MAE、RMSE、Relative L2、偏差与 P50/P90/P95 见 [数值指标目录](metrics/)。"]

    lines += ["", "## 分类与伪井筛选"]
    append_table(lines, ["条件", "保留", "正确", "错误", "拒绝", "保留准确率", "raw9 正确保留", "raw9 错误保留", "raw9 拒绝"],
                 [(n, r["retained"], r["correct"], r["wrong"], r["rejected"], pct(r["accuracy"]),
                   q[n, 9]["correct"], q[n, 9]["wrong"], q[n, 9]["rejected"])
                  for n in ("D0", "D", "Stable-Z only", "Selected", "Prior-same-mask", "Matched-thinning")
                  if (r := q.get((n, "ALL"))) is not None])
    if original and d and selected and prior and matched:
        prior9 = q["D0", 9]
        d9 = q["D", 9]
        match9 = q["Matched-thinning", 9]
        lines += [f"在完整 Md 上，地震更新后的标签从 {original['wrong']:,} 个错误增至 {d['wrong']:,} 个。"
                  f"真实 raw9 候选命中从 {prior9['correct']} 降为 {d9['correct']}，"
                  f"背景错误从 {original['wrong']-prior9['wrong']:,} 增至 {d['wrong']-d9['wrong']:,}。"
                  f"Selected 相对匹配稀疏化在相同数量与名义类别配额下少 "
                  f"{matched['wrong']-selected['wrong']} 个错误并多保留 {selected9['correct']-match9['correct']} 个正确的 raw9。",
                  f"同位置的 Prior-same-mask 比 Selected 少 {selected['wrong']-prior['wrong']} 个总错误，"
                  f"两者 raw9 正确保留各 {selected9['correct']} 个。掩码本身使用了地震更新信息，配对比较识别的是同位置换标签的影响。"]
    for key in ("D0-to-D", "Prior-same-mask-to-Selected"):
        counts = {r["transition"]: r["count"] for r in data.transitions
                  if r["comparison"] == key and r["truth_raw_label"] == "ALL"}
        if counts:
            lines.append(f"{key} 的错→对为 {counts['wrong_to_right']}，对→错为 {counts['right_to_wrong']}，"
                         f"错→其他错误为 {counts['wrong_to_other_wrong']}。")
    background_switches = sorted((r for r in data.changed_classes if r["comparison"] == "D0-to-D"
                                  and r["truth_raw_label"] != 9 and r["truth_raw_label"] == r["prior_label"]),
                                 key=lambda r: -r["count"])[:3]
    if background_switches:
        switches = "、".join(f"raw{r['prior_label']}→raw{r['updated_label']}（{r['count']} 个）"
                            for r in background_switches)
        lines.append(f"完整候选中原本正确的背景改错最常见于 {switches}。这些体素的名义阻抗已跨过原类别的最近邻边界。")
    if selected9:
        rows = {(r["arm"], r["raw_class"]): r for r in data.classification if r["region"] == "Md"}
        values = [rows.get((n, 9)) for n in ("A prior", CONTINUOUS[.5], nominal, CONTINUOUS[2.0])]
        lines.append("真实 raw9 候选进入 raw9 最近邻区间的数量按先验、0.5×、名义、2×顺序为 "
                     + "、".join(str(v["nearest_class_interval_hits"]) if v else "缺数据" for v in values)
                     + "。稳定阈值进一步要求三组一致、最近类别唯一、最大 log 阻抗距离不超过局部码本间距的 0.4，并满足空间连通性。")
        if values[0] and values[2]:
            lines.append(f"raw9 候选的平均 log 阻抗偏差由 {values[0]['log_Z_bias']:+.4f} 变为 "
                         f"{values[2]['log_Z_bias']:+.4f}，同时 raw9 最近邻命中减少。连续误差的改善和跨分类边界是不同的变化。")
    lines += ["逐类 Precision 按已保留的该预测类别计算，Recall 按固定候选中真实类别计算，拒绝计入覆盖缺失。"
              "[筛选统计](metrics/pseudo_well_diagnostics.csv) 保存三种保留状态和分母。"
              "[变化明细](metrics/class_transition_detail.csv) 列出类间错分方向。"]

    lines += ["", "## 误差传播及可归因范围", ""]
    if rel(nominal) is not None and rel("DIRECT_UPDATED") is not None:
        lines += [f"名义连续场到硬分类的全记录地震相对 L2 从 {number(rel(nominal))} 变为 "
                  f"{number(rel('DIRECT_UPDATED'))}，地下阻抗 MAE 从 {number(zmae(nominal))} 变为 "
                  f"{number(zmae('DIRECT_UPDATED'))} MRayl。硬分类同时改变阻抗和按岩性确定的速度，所以该差值包含两个物理量的联动。"
                  f"其后 Flow D 的相对 L2 为 {number(rel('D'))}，井外共同域目标 IoU 为 {number(at('D', 'U_target_iou'))}。"
                  "全场 DIRECT 和只接收井条件的 Flow 组具备不同的信息预算，直接场用于诊断转换环节。"]
    if "A" in s and "Selected" in s:
        lines.append(f"A 与 Selected 的 U 目标 IoU 分别为 {number(at('A', 'U_target_iou'))}、"
                     f"{number(at('Selected', 'U_target_iou'))}，固定帽部 IoU 分别为 "
                     f"{number(at('A', 'cap_target_iou'))}、{number(at('Selected', 'cap_target_iou'))}。"
                     f"同掩码先验的两项 IoU 为 {number(at('Prior-same-mask', 'U_target_iou'))}、"
                     f"{number(at('Prior-same-mask', 'cap_target_iou'))}。地质局部指标与完整观测窗指标显示不同变化方向。")
    lines += ["可直接确认的环节包括波形拟合与真实物性的分离、目标候选在离散化及筛选时的覆盖不足，"
              "以及井条件进入冻结 Flow 后的物理一致性退化。当前资料只支持本案例、同一随机源下的配对比较。",
              "固定 A 时深误差、带限叠后响应、一次线性化、码本的类别间距及稀疏条件对网络的影响都可能参与上述退化。"
              "现有对照无法为这些因素分配独立因果贡献。区分固定速度和单次线性化的作用需要独立前端对照，"
              "区分条件稀疏与生成器利用能力需要单独设计的同位置高质量条件对照，验证泛化需要已封存的其他案例与种子。"
              "当前真值、码本及无噪声合成记录也限定了结论的解释范围。",
              "", "## 图件与 Strength", "",
              "[主实验图件索引与图注](figures/CAPTIONS.md) 依次收录连续物性、地震记录与残差、阻抗改善分布、"
              "分类机制、伪井质量、最终三维物性及传播汇总。[绘图清单](figures/PLOT_MANIFEST.json) "
              "记录 Y=26、X=35、固定道位置、TWT 与输出文件。图件用统一色标，具体分位裁切仅作用于显示。",
              f"Strength 识别出 {len(strength['cases'])} 个案例的前端和冻结条件。各案例的实际预测状态、历史复用关系"
              "和可执行前端评价保存在 [Strength 扩展报告](strength/REPORT.md)。",
              "", "## 复现和检查", "",
              f"`{command}`", "",
              f"本次在 LabRS CPU 运行。记录时长 {elapsed:.1f} 秒，详细版本、命令、审计、测试和数值回归结果见 "
              "[COMMANDS.md](COMMANDS.md)、[VERIFICATION.json](VERIFICATION.json) 和 [PROTOCOL.json](PROTOCOL.json)。"
              "派生文件的轴、单位和哈希见 [derived/INDEX.json](derived/INDEX.json)。"]
    Path(out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
