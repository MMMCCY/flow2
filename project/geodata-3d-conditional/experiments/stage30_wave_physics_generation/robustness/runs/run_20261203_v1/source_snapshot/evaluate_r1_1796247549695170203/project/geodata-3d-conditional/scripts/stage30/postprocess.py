"""Read sealed outputs for Stage30 evaluation, figure rendering, and delivery."""

import csv
import math
import time

import numpy as np
import torch

from .common import (
    REPO, AssetError, NumericalError, assets, atomic_write, device_setup, file_sha256,
    read_json, read_npz, read_pt, save_npz, write_json,
)
from .evaluate import evaluate_boundaries
from .flow import baseline_state
from .wave import Acoustic, DataBands


def csv_file(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))

    def encode(stream):
        from io import StringIO
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.write(buffer.getvalue().encode())

    atomic_write(path, encode)


def class_scores(truth, prediction, unknown, classes, selected, voxel_volume, model, representation):
    actual, estimated = truth[unknown], prediction[unknown]
    per_class = []
    for label in range(-1, 14):
        hit, declared = actual == label, estimated == label
        intersection = int((hit & declared).sum())
        targets, predicted = int(hit.sum()), int(declared.sum())
        union = targets + predicted - intersection
        per_class.append(dict(model=model, representation=representation, raw_id=label, tp=intersection,
                              truth_voxels=targets, predicted_voxels=predicted, fp=predicted - intersection,
                              fn=targets - intersection, iou=intersection / union if union else None,
                              f1=2 * intersection / (targets + predicted) if targets + predicted else None))
    used = [row for row in per_class if row["raw_id"] in classes]
    target = per_class[selected + 1]
    target_counts = {"target_truth_voxels": target["truth_voxels"], "target_predicted_voxels": target["predicted_voxels"],
                     "target_true_positive_voxels": target["tp"], "target_false_positive_voxels": target["fp"],
                     "target_false_negative_voxels": target["fn"]}
    summary = {
        "accuracy": float((actual == estimated).mean()), "u_voxels": int(actual.size),
        "miou": float(np.mean([(row["iou"] or 0.0) for row in used])),
        "macro_f1": float(np.mean([(row["f1"] or 0.0) for row in used])),
        "target_iou": target["iou"], **target_counts,
        "target_truth_volume_m3": target["truth_voxels"] * voxel_volume,
        "target_predicted_volume_m3": target["predicted_voxels"] * voxel_volume,
    }
    return summary, per_class


def full_physical(pred, obs, bg, mask, bands, eps):
    prediction, observed, background = (torch.as_tensor(a, dtype=torch.float64) for a in (pred, obs, bg))
    residual = prediction - observed
    raw_error = float((residual * mask[..., None]).square().sum())
    raw_data = float((observed * mask[..., None]).square().sum())
    band_error = float(bands.energy(residual, mask, "F"))
    band_bg = float(bands.energy(observed - background, mask, "F"))
    count = int(mask.sum()) * prediction.shape[-1]
    return dict(r=math.sqrt(band_error / band_bg) if band_bg > eps else None,
                band_error_energy=band_error, band_background_energy=band_bg,
                raw_relative_l2=math.sqrt(raw_error / raw_data) if raw_data > eps else None,
                raw_residual_rms=math.sqrt(raw_error / count), valid_samples=count)


def snr_rows(clean, noisy, bg, a, mask, shot_ids, name, bands, eps):
    clean, noisy, bg, a = (torch.as_tensor(values, dtype=torch.float64) for values in (clean, noisy, bg, a))
    noise = noisy - clean
    rows = []
    for indices in [list(range(len(shot_ids))), *[[i] for i in range(len(shot_ids))]]:
        ms = mask[indices]
        count = int(ms.sum()) * clean.shape[-1]
        row = dict(set=name, shot="all" if len(indices) > 1 else shot_ids[indices[0]], valid_samples=count,
                   injected_noise_rms=float((noise[indices] * ms[..., None]).square().sum().div(count).sqrt()))
        for band in ("L", "F"):
            prefix = "low" if band == "L" else "full"
            snr_signal = float(bands.energy(clean[indices] - bg[indices], ms, band))
            snr_noise = float(bands.energy(noise[indices], ms, band))
            row.update({f"{prefix}_signal_energy": snr_signal, f"{prefix}_noise_energy": snr_noise,
                        f"{prefix}_filtered_noise_rms": math.sqrt(snr_noise / count),
                        f"{prefix}_snr_db": 10 * math.log10(snr_signal / snr_noise) if snr_signal > eps and snr_noise > eps else None})
        base_energy = float(bands.energy(a[indices] - clean[indices], ms, "F"))
        row.update(baseline_difference_energy=base_energy,
                   r_baseline_signal=math.sqrt(base_energy / row["full_noise_energy"]) if row["full_noise_energy"] > eps else None)
        rows.append(row)
    return rows


def delta(a, b):
    return b - a if a is not None and b is not None else None


def greater(value, threshold):
    return value is not None and value >= threshold


def final_status(a, b, guided, config, eps):
    geology = {key: delta(a[key], b[key]) for key in ("miou", "target_iou", "boundary_f1")}
    train = a["train"]["r"], b["train"]["r"]
    held = a["heldout"]["r"], b["heldout"]["r"]
    heldout_gain = ((held[0] - held[1]) / held[0]) if held[0] is not None and held[0] > eps and held[1] is not None else None
    pos = config["evaluation"]["positive"]
    min_gain = pos["one_of_target_iou_or_boundary_f1_absolute_gain_min"]
    max_drop = pos["other_target_iou_or_boundary_f1_max_absolute_drop"]
    iou, boundary = geology["target_iou"], geology["boundary_f1"]
    checks = {
        "miou_gain": greater(geology["miou"], pos["miou_absolute_gain_min"]),
        "paired_target_or_boundary_gain": ((greater(iou, min_gain) and greater(boundary, -max_drop)) or
                                          (greater(boundary, min_gain) and greater(iou, -max_drop))),
        "train_hard_error_decreased": train[0] is not None and train[1] is not None and train[1] < train[0],
        "heldout_hard_error_decreased": greater(heldout_gain, pos["heldout_hard_relative_error_decrease_min"]),
        "conditions_complete": a["condition_fraction"] == 1 and b["condition_fraction"] == 1,
        "frozen_weights": guided["model"]["before_entries"] == guided["model"]["after_entries"],
    }
    mixed = config["confirmed_decisions"]["final_status"]["mixed_any_of"]
    material = {key: greater(value, mixed[f"{key}_absolute_gain_min"]) for key, value in geology.items()}
    material["heldout"] = greater(heldout_gain, mixed["heldout_hard_relative_error_decrease_min"])
    ceiling = config["evaluation"]["ceiling"]
    ceilings = (a["miou"] >= ceiling["miou_min"] or all(greater(a[key], ceiling["both_target_iou_and_boundary_f1_min"])
                                                        for key in ("target_iou", "boundary_f1")))
    if not checks["conditions_complete"] or not checks["frozen_weights"]:
        status = "FAILED_NUMERICS"
    elif guided["resource_partial"]:
        status = "PARTIAL_RESOURCE_LIMIT"
    elif all(checks.values()):
        status = "COMPLETED_POSITIVE"
    elif ceilings:
        status = "CEILING_LIMITED"
    elif any(material.values()) and not guided["baseline_fallback"]:
        status = "COMPLETED_MIXED"
    else:
        status = "COMPLETED_NEGATIVE"
    return dict(status=status, positive_checks=checks, meaningful_improvement=material,
                geology_gains=geology, heldout_relative_gain=heldout_gain,
                train_r_difference=delta(train[0], train[1]), ceiling=ceilings)


def evaluate(run, config):
    started = time.monotonic()
    device = device_setup()
    folder = run / "evaluation"
    guided = read_json(run / "GENERATION_SEALED.json")
    inversion = read_json(run / "INVERSION_SEALED.json")
    if file_sha256(run / guided["asset"]) != guided["sha256"] or file_sha256(run / inversion["path"]) != inversion["sha256"]:
        raise AssetError("A sealed candidate is missing or has changed")
    for relative, digest in read_json(run / "manifests/OBSERVATIONS_SEALED.json").items():
        if file_sha256(run / relative) != digest:
            raise AssetError(f"Observation seal differs: {relative}")
    truth = read_npz(run / "private/truth.npz")
    public = read_npz(run / "public/conditions.npz")
    train = read_npz(run / "observations/train.npz")
    hold = read_npz(run / "observations/heldout/heldout.npz")
    a0, base = baseline_state(run)
    a = read_pt(run / "guided/candidates/A.pt")
    b = read_pt(run / guided["asset"])
    if not torch.equal(a["effective"], a0["effective"]) or not torch.equal(a["source"], a0["source"]):
        raise NumericalError("The full baseline score separated from the sealed A field")
    if base["model"]["before_entries"] != guided["model"]["after_entries"]:
        raise NumericalError("Baseline and selection do not use identical weights")
    s, m0 = public["S"], public["M0"]
    unknown = s & ~m0
    target = int(truth["target_raw_id"])
    classes = sorted(set.union(*(set(np.unique(array[unknown]).tolist()) for array in
                              (truth["raw"], a["effective"].numpy(), b["effective"].numpy()))) - {-1})
    class_rows, results = [], {}
    voxel_volume = float(np.prod(public["spacing_xyz"]))
    for arm in ("raw", "effective"):
        path = folder / f"interface_scores_{arm}.npz"
        if path.exists():
            import json
            with np.load(path, allow_pickle=False) as registered:
                boundary = json.loads(registered["metadata_json"].item())
        else:
            boundary = evaluate_boundaries(
                truth_labels=truth["raw"], flow_only_labels=a[arm].numpy(), physics_guided_labels=b[arm].numpy(),
                support=s, original_mask=m0, xyz_to_m=public["xyz_to_m"], grid_spacing_m=public["spacing_xyz"][0], output_path=path,
            )
        coverage = {}
        for method, candidate, scorer in (("A", a, "flow_only"), ("B", b, "physics_guided")):
            raw = candidate[arm].numpy()
            row, per_class = class_scores(truth["raw"], raw, unknown, classes, target, voxel_volume, method, arm)
            row.update(boundary["scores"][scorer], condition_fraction=float((raw[m0] == public["values"][m0]).mean()),
                       known_well_voxels=int((m0 & ~public["surface_mask"]).sum()), surface_voxels=int(public["surface_mask"].sum()),
                       underground_air_voxels=int(((raw == -1) & s).sum()))
            class_rows.extend(per_class)
            coverage[method] = row
        results[arm] = coverage

    wave = Acoustic(run, config, device)
    bands = DataBands(wave.settings["record_count"], wave.settings["record_dt_s"], config["misfit"])
    eps = config["misfit"]["noisy_background_energy_epsilon"]
    fwi = read_pt(run / inversion["path"]) if inversion["chosen"] != "background" else None
    predictions, metrics, noise = {}, [], []
    private = read_npz(run / "private/observations.npz")
    for name, observed in (("train", train), ("heldout", hold)):
        shots = observed["shots"].tolist()
        mask = wave.mask[shots].cpu()
        if name == "train":
            ap, bp = a["train_predictions"].numpy(), b["train_predictions"].numpy()
            fp = fwi["train_predictions"].numpy() if fwi else observed["bg"]
        else:
            path = folder / "heldout_hard_predictions.npz"
            if path.exists():
                saved = read_npz(path)
                ap, bp, fp = (saved[key] for key in ("A", "B", "FWI"))
            else:
                with torch.no_grad():
                    ap = torch.stack([wave.forward(a["vp"].to(device), shot) for shot in shots]).cpu().numpy()
                    bp = ap if guided["baseline_fallback"] else torch.stack([wave.forward(b["vp"].to(device), shot) for shot in shots]).cpu().numpy()
                    fp = (torch.stack([wave.forward(fwi["vp"].to(device), shot) for shot in shots]).cpu().numpy()
                          if fwi else observed["bg"])
                save_npz(path, A=ap, B=bp, FWI=fp)
        for method, pred in (("background", observed["bg"]), ("FWI", fp), ("A", ap), ("B", bp)):
            physical = full_physical(pred, observed["noisy"], observed["bg"], mask, bands, eps)
            if method in ("A", "B"):
                results["effective"][method][name] = physical
            metrics.append(dict(model=method, set=name, **physical))
            predictions[f"{name}_{method}"] = pred
        predictions[f"{name}_noisy"] = observed["noisy"]
        predictions[f"{name}_shots"] = observed["shots"]
        noise.extend(snr_rows(private["clean"][shots], observed["noisy"], observed["bg"], ap, mask, shots, name, bands, eps))

    def save_data(path, **values):
        if not path.exists():
            save_npz(path, **values)

    save_data(folder / "predictions.npz", **predictions)
    bg = read_npz(run / "public/velocity_background.npz")["vp"]
    fwi_velocity = fwi["vp"].numpy() if fwi else bg
    speed = {}
    for method, model in (("background", bg), ("FWI", fwi_velocity)):
        residual = (model.astype(np.float64) - truth["vp"])[unknown]
        speed[method] = dict(mae_m_s=float(np.abs(residual).mean()), rmse_m_s=float(np.sqrt((residual**2).mean())))
    summary = final_status(results["effective"]["A"], results["effective"]["B"], guided, config, eps)
    summary.update(seed=config["flow"]["primary_source_seed"], chosen=guided["chosen"], baseline_fallback=guided["baseline_fallback"],
                   geology=results, physical=metrics, class_union=classes, target_raw_id=target, fwi_velocity_errors=speed,
                   fwi_status=inversion["status"], new_heldout_wave_calls=wave.calls,
                   elapsed_s=time.monotonic() - started)
    metric_rows = [{"model": name, "representation": key, **{k: v for k, v in values.items() if not isinstance(v, dict)}}
                   for key, models in results.items() for name, values in models.items()]
    for file, rows in (("metrics.csv", [*metric_rows, *metrics]), ("class_metrics.csv", class_rows),
                       ("signal_noise_metrics.csv", noise), ("gradient_diagnostics.csv", guided["trace"]),
                       ("fwi_trace.csv", inversion["trace"])):
        if not (folder / file).exists():
            csv_file(folder / file, rows)
    write_json(folder / "EVALUATION.json", summary)
    print(f"Paired seed {summary['seed']} evaluated: {summary['status']}, selected {guided['chosen']['name']}", flush=True)


def render(run, config):
    from .figures import render as render_figures

    render_figures(run, config)


def format_value(value, places=6):
    return "NA" if value is None else f"{value:.{places}f}"


def write_primary_report(run, environment, evaluation, inv, gen, baseline, geometry, survey, checks, figure_manifest):
    timing = {name: read_json(run / f"manifests/{name}_TIMING.json")["elapsed_s"] for name in (
        "prepare", "observe", "baseline", "invert", "generate", "evaluate", "render",
    )}
    models = evaluation["geology"]["effective"]
    lines = [
        "# Stage30 demo_final_v1 正式结果", "",
        f"**{run.name} 主源 seed {evaluation['seed']} · `{evaluation['status']}`**", "",
        f"实际主候选 `{gen['chosen']['name']}`。判定使用共同未知域 `U=S & ~M0` 和封存的独立留出炮。", "",
        "## 仓库、环境和完整性", "",
        f"仓库 HEAD `{environment['git_head']}`。本阶段实现及每阶段源码哈希见 `manifests/`。",
        f"checkpoint SHA-256 `{environment['checkpoint']['sha256']}`，EMA 覆盖记录见 `baseline/BASELINE_SEALED.json`。",
        f"冻结模型前后 aggregate SHA-256 `{gen['model']['before_hash']}`，基线与制导的每项参数哈希已比较。",
        f"使用独立 Deepwave {environment['deepwave_version']} 环境、Torch {environment['torch']} 和单张 RTX 4090 D。",
        f"此前小三维 CUDA 数值验收按 `manifests/ACCEPTANCE_REUSE.json` 复用。方向导数达到 5% 容差，分离 VJP 相对误差 {checks['split_vjp_relative_error']:.4g}。", "",
        "## 原生资产与正式观测", "",
        f"以 seed 30030 的第 {geometry['candidate']} 个候选封存。地下类别 {geometry['present_rock_classes']}，主目标 raw {geometry['target_raw_id']}，上界面峰谷差 {geometry['fold']['relief_cells']:.5f} 格（{geometry['fold']['relief_m']:.3f} m）。",
        "8 口原语义固定井和公开地表确定输入 `M0`、`S` 和 `U`。几何选取只读原生候选的真实地质测量。",
        f"实际注入波子最高显著频率 {survey['significant_frequency_hz']:.5f} Hz，得到 {survey['points_per_wavelength']:.4f} 点/最短显著波长，超过网格频率上限的能量占比 {survey['energy_fraction_above_grid_limit']:.4g}。",
        f"间距 {survey['spacing_xyz'][0]:.8f} m，求解时间步 {survey['solver_dt_s']:.8f} s，内部步比 {survey['internal_step_ratio']}。16 炮、441 道、1001 点，12 炮训练，4 炮留出。",
        f"封存训练全频 SNR 为 {read_json(run / 'private/NOISE_CALIBRATION.json')['verified_train_snr_full_db']:.8f} dB。各集合低频与全频实测及能量见 `evaluation/signal_noise_metrics.csv`。", "",
        "## 基线、FWI 与制导", "",
        f"基线使用原 seed 源和原 solver 一次执行 {baseline['model']['nfe']} 次速度网络调用。",
        f"FWI 共 {len(inv['trace'])} 次更新，选择 `{inv['chosen']}`，速度 MAE/RMSE 见下表。",
        f"制导更新 {gen['updates']}，选择 `{gen['chosen']['name']}`，回退基线为 `{gen['baseline_fallback']}`。候选使用训练炮完整全频硬目标及同一正则选择。",
        f"入选训练硬数据项 {gen['chosen']['data_hard']:.8g}，软数据项 {gen['chosen']['data_soft']:.8g}，硬减软为 {gen['chosen']['soft_hard_gap']:.8g}。",
        "制导只优化固定自由域中的初始噪声，直接使用训练观测。FWI 速度图独立封存，留出和隐藏真值在两种选择封存后由评价进程访问。", "",
        "## 同源配对主指标", "",
        "| 指标 | A | B |", "|---|---:|---:|",
    ]
    for key in ("accuracy", "macro_f1", "miou", "target_iou", "boundary_f1", "assd_m", "condition_fraction"):
        lines.append(f"| {key} | {format_value(models['A'][key])} | {format_value(models['B'][key])} |")
    for key, name in (("train", "12 训练炮硬场 R"), ("heldout", "4 留出炮硬场 R")):
        lines.append(f"| {name} | {format_value(models['A'][key]['r'])} | {format_value(models['B'][key]['r'])} |")
    lines += ["", f"地质绝对变化 {evaluation['geology_gains']}。留出硬场相对降低 {format_value(evaluation['heldout_relative_gain'])}。",
              f"逐项正向条件 {evaluation['positive_checks']}。实质改善项 {evaluation['meaningful_improvement']}。", ""]
    improvements = evaluation["meaningful_improvement"]
    geo_improved = any(improvements[key] for key in ("miou", "target_iou", "boundary_f1"))
    hold_improved = improvements["heldout"]
    lines.extend([
        f"按冻结阈值，地质恢复实质改善为 `{geo_improved}`，独立物理拟合实质改善为 `{hold_improved}`。",
        "资格阈值与连续误差均见 `evaluation/EVALUATION.json`。训练和留出硬场 R 的变化可与地质变化方向不同。", "",
        "| FWI 速度场 | MAE (m/s) | RMSE (m/s) |", "|---|---:|---:|",
    ])
    for name, row in evaluation["fwi_velocity_errors"].items():
        lines.append(f"| {name} | {row['mae_m_s']:.3f} | {row['rmse_m_s']:.3f} |")
    trace = gen["trace"]
    if trace:
        first = trace[0]
        lines += ["", "## 梯度诊断与结论边界", "",
                  f"首次完整炮组的物性、端点、源数据梯度 RMS 分别为 {first['vp_gradient_rms']:.4g}、{first['endpoint_gradient_rms']:.4g}、{first['source_data_gradient_rms']:.4g}。",
                  f"最大端点重算误差 {max(row['endpoint_max_error'] for row in trace):.4g}。更新中源扰动 RMS 最大为 {max(row['source_rms_shift'] for row in trace):.4g}。",
                  f"全频硬场的变化见逐候选 `GENERATION_SEALED.json`。所有温度、概率饱和、梯度、边缘和变化体素见 `evaluation/gradient_diagnostics.csv`。",
                  "同一离散正演用于观测和反演。固定码本、有限照明、训练差异归一化、软硬代理差及单案例更新均限制解释范围。", ""]
    lines += ["## 资源与产物", "",
              f"阶段实测耗时（秒） {timing}。FWI 及制导首个梯度和 CUDA 峰值见 `RESOURCE_PLAN.json`。",
              f"观测正演 32 炮次，FWI {inv['new_shot_forward_calls']} 炮次、制导 {gen['new_shot_forward_calls']} 炮次，核心独立评价新增 {evaluation['new_heldout_wave_calls']} 炮次。",
              f"共 {figure_manifest['count']} 组真实 PNG/PDF 科研图。源数据、命令、环境和协议分别见 `evaluation/`、`COMMANDS.md`、`ENVIRONMENT.json` 和 `PROTOCOL.json`。",
              "图件及色标记录见 `figures/FIGURE_MANIFEST.json` 和 `figures/COLOR_LIMITS.json`。", ""]
    (run / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def verify(run, config):
    import subprocess
    from PIL import Image

    protocol = read_json(run / "PROTOCOL.json")
    environment = read_json(run / "ENVIRONMENT.json")
    inv = read_json(run / "INVERSION_SEALED.json")
    gen = read_json(run / "GENERATION_SEALED.json")
    evaluation = read_json(run / "evaluation/EVALUATION.json")
    geometry = read_json(run / "private/geometry/CANDIDATES.json")[-1]
    survey = read_json(run / "public/survey.json")
    checks = read_json(run / "NECESSARY_CHECKS.json")
    _, baseline = baseline_state(run)
    figure_manifest = read_json(run / "figures/FIGURE_MANIFEST.json")
    if protocol["run_config"] != config or not geometry["accepted"] or not survey["accepted"]:
        raise NumericalError("Formal protocol or native acceptance does not verify")
    if figure_manifest["count"] != config["evaluation"]["figure_groups"] or figure_manifest["pde_calls_in_render"] != 0:
        raise NumericalError("Core figure count or render data contract was not satisfied")
    for entry in protocol["files"].values():
        if file_sha256(REPO / entry["path"]) != entry["sha256"]:
            raise AssetError(f"Protocol asset changed: {entry['path']}")
    figures = []
    for group in figure_manifest["figures"].values():
        for name, digest in group.items():
            path = run / name
            if file_sha256(path) != digest:
                raise AssetError(f"Figure hash differs: {name}")
            if path.suffix == ".png":
                with Image.open(path) as im:
                    if any(dpi < 299.95 for dpi in im.info["dpi"]):
                        raise NumericalError(f"Insufficient figure resolution: {path}")
                    im.verify()
            else:
                subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True)
            figures.append(path)
    subprocess.run(["git", "diff", "--check"], cwd=REPO, check=True)
    write_primary_report(run, environment, evaluation, inv, gen, baseline, geometry, survey, checks, figure_manifest)
    paths = [run / name for name in ("PROTOCOL.json", "ENVIRONMENT.json", "NECESSARY_CHECKS.json", "INVERSION_SEALED.json",
             "GENERATION_SEALED.json", "evaluation/EVALUATION.json", "REPORT.md", "figures/FIGURE_MANIFEST.json")]
    write_json(run / "VERIFICATION.json", {
        "primary_status": evaluation["status"], "geometry_accepted": True, "waves_compiled_cuda": checks["cuda_native"],
        "model_state_verified": baseline["model"]["before_entries"] == gen["model"]["after_entries"],
        "conditions_verified": evaluation["positive_checks"]["conditions_complete"],
        "git_diff_check_passed": True, "figure_readability_checked": len(figures), "verified_artifacts": assets(run, [*paths, *figures]),
    })
