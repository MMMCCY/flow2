"""Verify Stage30-R asset identity and write the delivery report."""

from pathlib import Path
import shlex
import subprocess
import sys
import time
from math import isclose

import numpy as np

from scripts.stage30.common import PROJECT, REPO, read_json, write_json
from .support import checked


def verify_r1_trace(run, seal):
    from .continue_source import improved

    protocol = read_json(run / "PROTOCOL.json")["config"]
    acceptance = protocol["acceptance"]
    shots = read_json(run / "PUBLIC_INPUTS.json")["training_shots"]
    trace_summary = {}
    for seed, record in seal["seeds"].items():
        initial = read_json(run / "R1" / f"seed{seed}" / "initial.json")["B30"]["total_hard"]
        attempt_number = 24
        accepted = 0
        for block, cfg in zip(record["blocks"], protocol["r1"]):
            if block["block"] != cfg["id"] or len(block["history"]) > cfg["attempts"]:
                raise ValueError(f"seed {seed}: R1 block differs from registered order or attempt cap")
            if block["status"] != "RESOURCE_LIMITED" and len(block["history"]) < cfg["minimum"]:
                raise ValueError(f"seed {seed}: R1 stopped before the required minimum")
            for row in block["history"]:
                attempt_number += 1
                proposals = row["proposed_scores"]
                if (row["cumulative_attempt"] != attempt_number or row["shots"] != shots
                        or row["adjoint_calls"] != len(shots) or not 1 <= len(proposals) <= 2
                        or row["source_rms_shift"] > .350001):
                    raise ValueError(f"seed {seed}: R1 attempt contract failed at {attempt_number}")
                total = row["total_hard"]
                if row["accepted"]:
                    if not improved(initial, total, acceptance) or total != proposals[-1]["total_hard"]:
                        raise ValueError(f"seed {seed}: accepted R1 proposal failed monotone acceptance")
                    accepted += 1
                elif total != initial:
                    raise ValueError(f"seed {seed}: rejected R1 proposal changed the committed state")
                initial = total
            if not isclose(block["score"]["total_hard"], initial, rel_tol=1e-5, abs_tol=1e-10):
                raise ValueError(f"seed {seed}: R1 final representative differs from its attempt trace")
            initial = block["score"]["total_hard"]
        if accepted != record["accepted_updates"] or attempt_number - 24 != record["added_attempts"]:
            raise ValueError(f"seed {seed}: R1 attempts or acceptances disagree")
        trace_summary[seed] = {"attempts": attempt_number - 24, "accepted": accepted, "checked_complete_train": True}
    return trace_summary


def fmt(value):
    return f"{value:.6g}" if value is not None else "NA"


def r1_summary(result, seal):
    output = ["| Seed | 指标 | B30 | R1 |", "|---|---|---:|---:|"]
    rows = (("miou","共同 mIoU"),("truth_miou","真值出现类平均 IoU"),("accuracy","准确率"),
            ("target_iou","目标层 IoU"),("boundary_f1","Boundary-F1"),("assd_m","ASSD（m）"),
            ("absent_class_fraction","不存在类误报比例"))
    bullets = []
    for seed, item in seal["seeds"].items():
        before = next(candidate["score"]["total_hard"] for candidate in item["candidates"] if candidate["name"]=="B30")
        after = item["score"]["total_hard"]
        decision = result["scientific_R1"][seed]
        bullets.append(f"- seed {seed} · **{decision['status']}**。追加 {item['added_attempts']} 次尝试，"
                       f"接受 {item['accepted_updates']} 次，封存 {item['selected']}。硬训练目标 {before:.8g} → {after:.8g}。")
        models = result["geology"]["effective"][seed]["models"]
        for key, title in rows:
            output.append(f"| {seed} | {title} | {fmt(models['B30'][key])} | {fmt(models['R1'][key])} |")
        for split, title in (("train","训练炮硬场 R"),("heldout","留出炮硬场 R")):
            physical = result["physical"][seed][split]
            output.append(f"| {seed} | {title} | {fmt(physical['B30']['r'])} | {fmt(physical['R1']['r'])} |")
    averages = ["| 配对增量 | 两源均值 | 最差源 |", "|---|---:|---:|"]
    for key,title in (("miou","共同 mIoU"),("truth_miou","真值出现类平均 IoU"),("heldout_relative","留出 R 相对下降")):
        values = [(seed,row["changes"][key]) for seed,row in result["scientific_R1"].items() if row["changes"][key] is not None]
        if values:
            worst = min(values,key=lambda pair:pair[1])
            averages.append(f"| {title} | {fmt(np.mean([x[1] for x in values]))} | seed {worst[0]} · {fmt(worst[1])} |")
    return [*bullets,"",*output,"",*averages]


def documentation(run, parent, verification):
    result = read_json(run/"evaluation/EVALUATION.json")
    r1, cal = result["r1"],result["r2_calibration"]
    seal = read_json(run/"R1_SEALED.json")
    r0 = read_json(run/"R0/SEALED.json")
    r2 = read_json(run/"R2_SEALED.json")
    env = read_json(run/"ENVIRONMENT.json")
    fwi = read_json(run/"R1/FWI_SEALED.json")
    protocol = read_json(run/"PROTOCOL.json")
    lines = [
        "# Stage30-R 科研运行报告","",
        f"工程状态 **{verification['status']}**。正式配置 {protocol['id']}，工作树基准 {protocol['git_head']}。",
        f"原始数据来自 {parent.name}。运行于 {env['host']}，单张 {env['gpu']}，Torch {env['torch']}，Deepwave {env['deepwave']}。"
        "两个源使用同一个地质案例和观测。", "",
        "## R1 原观测续跑","",
        "从各自 B30 的 z24 出发，保留原 z0 正则中心。完整 12 炮使用固定旧分母，"
        "硬前向查表与分离 STE VJP 使用原 Flow。全训练硬目标验收每次提议，失败时最多回溯一次半步，再恢复状态。","",
        *r1_summary(r1,seal),"",
        "续跑同时改变批量、步幅与后续的反向代理温度。两源配对差衡量这一案例内的稳定性。"
        "训练收敛、独立留出拟合与地质恢复需分别解释。", "",
        "### 连续 FWI","",
        f"FWI 状态 {fwi['status']}，实际 {len(fwi['trace'])} 次尝试，封存 {fwi['selected']}。", "",
        "| 模型 | 未知域 MAE（m/s） | RMSE（m/s） |","|---|---:|---:|"]
    for key,row in r1["fwi_errors"].items():
        lines.append(f"| {key} | {fmt(row['MAE_m_s'])} | {fmt(row['RMSE_m_s'])} |")
    lines.extend(["","## R0 原观测对应的跨网格诊断","",
                  f"状态 {r0['status']}。炮 {r0.get('selected_shots',[])} 使用同一个 h/2 映射和原频带。"
                  "总差拆为公开背景离散差和候选增量差。历史单炮采用半开最近类别，本轮使用 Voronoi 重叠体积平均。"
                  "两种结果同时包含材料表达和波场离散的差异。","",
                  "| 模型 | 留出 h/2 真值事后 R | 增量离散差 | 增量误差相对噪声 |","|---|---:|---:|---:|"])
    for row in r0.get("aggregate",[]):
        if row["band"]=="F" and row["set"]=="heldout":
            lines.append(f"| {row['model']} | {fmt(row['R_f_clean'])} | {fmt(row['e_inc'])} | {fmt(row['increment_error_vs_noise'])} |")
    lines.extend(["","R0 的比较属于同一 h/2 算子下的事后迁移诊断。背景增量包含多种传播成分。"
                  "同网格结果不足也可能与照明、先验多解性和离散代理有关。","","## R2 公开校准及细网格结果","",
                  f"校准状态 **{cal['status']}**。校准炮 {cal.get('shots',[])}。H 带汇总比 {fmt(cal.get('high_group_ratio'))}，"
                  f"冻结上限 {fmt(cal.get('limit_high_group'))}。单项上限 {fmt(cal.get('limit_model_shot_band'))}。"])
    if cal.get("rows"):
        worst = max((r for r in cal["rows"] if r["corrected_ratio"] is not None),
                    key=lambda item:item["corrected_ratio"],default=None)
        if worst:
            lines.append(f"最大单项在 {worst['model']}、炮 {worst['shot']}、{worst['band']} 带，为 "
                         f"{fmt(worst['corrected_ratio'])}。单项超限数量 {len(cal.get('failures',[]))}。")
        unity = cal["homogeneous_source_units"]
        lines.append(f"均匀介质的 h/2 与 h/3 峰值到时分别为 {fmt(unity['i']['time_s'])} s 和 "
                     f"{fmt(unity['o']['time_s'])} s，直接波峰值比 {fmt(unity['peak_o_over_i'])}。")
    ext = result["r2"]
    lines.append(f"R2 封存状态 **{r2['status']}**。{r2.get('reason','')}")
    if ext.get("reference_only"):
        lines.extend(["", "可用预算已用于新数据上的独立基准评价。下表比较封存旧模型，R2 未执行源更新。", "",
                      "| Seed | A 留出 R_o | B30 留出 R_o | R1 留出 R_o | R1 留出 R_corr |", "|---|---:|---:|---:|---:|"])
        for seed, data in ext["physical"].items():
            hold = data["heldout"]
            lines.append(f"| {seed} | {fmt(hold['A']['R_o'])} | {fmt(hold['B30']['R_o'])} | "
                         f"{fmt(hold['R1']['R_o'])} | {fmt(hold['R1']['R_corr'])} |")
        for split, row in ext["truth_mismatch"].items():
            lines.append(f"{split} H 带背景校正后的真值失配为 {fmt(row['H']['R_mismatch_truth'])}，"
                         f"相对实际噪声 {fmt(row['H']['mismatch_vs_noise'])}。")
    elif "physical" in ext:
        lines.extend(["","| Seed | 状态 | R1→R2 留出 R_o | R1→R2 训练 R_corr |","|---|---|---:|---:|"])
        for seed, fits in ext["physical"].items():
            train,held = fits["train"],fits["heldout"]
            lines.append(f"| {seed} | {ext['scores'][seed]['status']} | {fmt(held['R1']['R_o'])} → {fmt(held['R2']['R_o'])} | "
                         f"{fmt(train['R1']['R_corr'])} → {fmt(train['R2']['R_corr'])} |")
        for split, row in ext["truth_mismatch"].items():
            lines.append(f"{split} H 带真值失配 {fmt(row['H']['R_mismatch_truth'])}，相对噪声 {fmt(row['H']['mismatch_vs_noise'])}。")
    else:
        lines.append("本轮仅有已实现的公开校准结果。独立 h/3 新观测评价及 R2 优化结果按可用状态记录。")
    lines.extend(["","## 复核与复现","",
                  f"核验历史目录快照、公开与私有输入 SHA-256、冻结权重、{verification['figure_groups']} 组 PNG/PDF、"
                  f"{verification['npz_shards']} 个无损 NPZ 分卷、{verification['vtk_products']} 个物理坐标 VTK 文件"
                  "以及 R04/R05 独立重绘。",
                  "分类表中的双空类保留 NA。固定共同分母中双空类贡献为 0。接触匹配使用同一无序类别对的物理面中心，"
                  "两向最近邻及 2h 容差。地层厚度按各目标体素的真实支撑长度求和，上下界面差限定于共同连续柱。","",
                  "- [正式图件索引](FIGURES.md) · [中文图注](CAPTIONS_zh.md)",
                  "- [R1 封存](R1_SEALED.json) · [R0 诊断](R0/SEALED.json) · [R2 校准](R2_CALIBRATION_SEALED.json) · [R2 封存](R2_SEALED.json)",
                  "- [独立评价](evaluation/EVALUATION.json) · [资源和命令](COMMANDS.md)",
                  "- [资产清单](ASSET_MANIFEST.json) · [分卷与 VTK](data/DATA_EXPORTS.json) · [验证](VERIFICATION.json)",""])
    (run/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    command = [sys.executable,"-m","scripts.stage30_r.run","--run-dir",str(run),"--parent-run",str(parent),"--phase","all","--resume"]
    with (run/"COMMANDS.md").open("a",encoding="utf-8") as logfile:
        logfile.write("\n## 续跑命令\n\n    cd "+shlex.quote(str(PROJECT))+"\n    "+shlex.join(command)+"\n")


def verify(run, parent):
    inventory = read_json(run/"ASSET_MANIFEST.json")
    for root, original in inventory["trees"].items():
        root = Path(root)
        actual = {str(p.relative_to(root)): [p.stat().st_size,p.stat().st_mtime_ns] for p in root.rglob("*") if p.is_file()}
        if original != actual:
            changed = sorted(name for name in actual.keys() | original.keys() if actual.get(name)!=original.get(name))
            raise ValueError(f"Protected history changed: {root}, {changed[:10]}")
    private = checked(run/"private/PRIVATE_INPUTS.json",inventory["private_inventory_sha256"])
    registered = {**inventory["public"],**read_json(private)["files"]}
    for filename, digest in registered.items():
        checked(Path(filename),digest)
    r1 = read_json(run/"R1_SEALED.json")
    r2 = read_json(run/"R2_SEALED.json")
    trace_receipt = verify_r1_trace(run, r1)
    r0 = read_json(run / "R0/SEALED.json")
    for row in r0.get("shot_records", {}).values():
        checked(run / row["asset"], row["sha256"])
    for stage in (r1,r2):
        if "seeds" in stage:
            for row in stage["seeds"].values():
                checked(run/row["asset"],row["sha256"])
            if stage["model"]["before_entries"] != stage["model"]["after_entries"]:
                raise ValueError("Frozen condition model changed")
    records = read_json(run/"figures/FIGURE_MANIFEST.json")
    for filename, digest in records["array_assets"].items():
        checked(run/filename,digest)
    count=0
    for values in records["figures"].values():
        for row in values:
            if row["status"] != "RENDERED":
                continue
            folder = (run/"figures"/row["path"]).parent
            for filename, digest in row["group_files"].items():
                checked(folder/filename,digest)
            for panel in row["panels"]:
                checked(run/"figures/panels"/panel["file"],panel["sha256"])
            count += 1
    assets = read_json(run/"data/DATA_EXPORTS.json")
    for row in assets["shards"]:
        checked(run/"data"/row["file"],row["sha256"])
    for row in assets["vtk"]:
        checked(run/row["file"],row["sha256"])
    review = read_json(run/"figures/FIGURE_REVIEW_RECEIPT.json")
    if len(review["opened"])!=count or len(review["redraw"])!=2:
        raise ValueError("Incomplete review and redraw receipt")
    subprocess.run(["git","diff","--check"],cwd=REPO,check=True)
    status = "COMPLETED" if r1["status"]=="COMPLETED" else r1["status"]
    if r2["status"] in ("FAILED_NUMERICS","PARTIAL_RESOURCE_LIMIT"):
        status = r2["status"]
    verification = {"status":status,"r2_status":r2["status"],"r0_status":r0["status"],"r1_trace_checks":trace_receipt,
                    "historical_trees_unchanged":len(inventory["trees"]),"verified_input_hashes":len(registered),
                    "frozen_model_sha256":r1["model"]["after_hash"],"git_diff_check":True,"figure_groups":count,
                    "independent_redraw":review["redraw"],"npz_shards":len(assets["shards"]),"vtk_products":len(assets["vtk"]),
                    "role_probes":{name:read_json(run/"manifests"/(name+"_READ_POLICY.json"))["negative_open_probes"]
                                   for name in ("r1","r1_fwi","r2_calibrate")},"verified_epoch_s":time.time()}
    documentation(run,parent,verification)
    write_json(run/"VERIFICATION.json",verification)
