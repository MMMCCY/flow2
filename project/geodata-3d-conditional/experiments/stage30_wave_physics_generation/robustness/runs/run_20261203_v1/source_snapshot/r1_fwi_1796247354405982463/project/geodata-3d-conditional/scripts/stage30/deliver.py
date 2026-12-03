"""Assemble the verified Stage30 delivery without modifying the primary seals."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.stage30.common import assets, file_sha256, read_json, write_json
from scripts.stage30.figures import save


def check_firewall(run):
    program = """
from pathlib import Path
import sys
from scripts.stage30.common import inference_firewall
run, role = Path(sys.argv[1]), sys.argv[2]
inference_firewall(run, role)
paths = ['private/truth.npz', 'private/observations.npz', 'observations/heldout/heldout.npz']
if role == 'baseline':
    paths.append('observations/train.npz')
if role == 'generate':
    paths.append('inversion/candidate_F.pt')
for name in paths:
    try:
        with (run / name).open('rb'):
            raise AssertionError(f'access wrongly permitted: {name}')
    except PermissionError:
        pass
print(role, 'denied', ', '.join(paths))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT)
    reports = {}
    for role in ("baseline", "invert", "generate"):
        result = subprocess.run([sys.executable, "-c", program, str(run), role], check=True, cwd=REPO,
                                env=env, capture_output=True, text=True)
        reports[role] = result.stdout.strip()
    return reports


def comparison_figure(run, primary, secondary, fine):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    keys = ("miou", "target_iou", "boundary_f1")
    offsets = np.arange(3)
    for ax, row in zip(axes[:2], (primary, secondary)):
        result = row["geology"]["effective"]
        for offset, name in ((-.16, "A"), (.16, "B")):
            ax.bar(offsets + offset, [result[name][key] for key in keys], width=.29, label=name)
        ax.set(title=f"Seed {row['seed']} · {row['status']}", xticks=offsets,
               xticklabels=["mIoU", "Target IoU", "Boundary F1"], ylim=(0, 1))
        ax.legend(frameon=False)
    for j, row in enumerate((primary, secondary)):
        a, b = (row["geology"]["effective"][name] for name in "AB")
        axes[2].bar([j - .16, j + .16], [a["heldout"]["r"], b["heldout"]["r"]], width=.29,
                    color=["#1f77b4", "#ff7f0e"], label=["A", "B"] if j == 0 else None)
    axes[2].set(title="Independent heldout hard error", ylabel="R", xticks=[0, 1], xticklabels=[primary["seed"], secondary["seed"]])
    axes[2].legend(frameon=False)
    manifest = {}
    save(run / "optional_seed142", manifest, "Fig08_seed_comparison", fig)
    manifest = {f"optional_seed142/{path}": digest for group in manifest.values() for path, digest in group.items()}
    if fine:
        from scripts.stage30.common import read_npz
        data = read_npz(run / "optional_fine_grid/fine_shot.npz")
        shot = np.flatnonzero(data["valid_receivers"])[len(np.flatnonzero(data["valid_receivers"])) // 2]
        time_s = np.arange(data["coarse"].shape[-1]) * read_json(run / "public/survey.json")["record_dt_s"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        axes[0].plot(time_s, data["coarse"][shot], label="Coarse")
        axes[0].plot(time_s, data["fine"][shot], "--", label="Fine")
        axes[0].set(xlabel="Time (s)", ylabel="Scalar amplitude", title=f"Fixed comparison, shot {fine['shot']}, receiver {shot}")
        axes[0].legend(frameon=False)
        axes[1].plot(time_s, data["fine"][shot] - data["coarse"][shot], label="Fine minus coarse")
        axes[1].plot(time_s, data["noise"][shot], label="Injected noise", alpha=.75)
        axes[1].set(xlabel="Time (s)", ylabel="Scalar amplitude", title="Discretization difference and noise")
        axes[1].legend(frameon=False)
        local = {}
        save(run / "optional_fine_grid", local, "fine_grid_fixed_shot", fig)
        manifest.update({f"optional_fine_grid/{path}": digest for group in local.values() for path, digest in group.items()})
    return manifest


def delivery(run):
    if (run / "DELIVERY.json").exists():
        raise FileExistsError("Delivery is already sealed")
    before = read_json(run / "VERIFICATION.json")["verified_artifacts"]
    for relative, digest in before.items():
        if file_sha256(run / relative) != digest:
            raise ValueError(f"Primary seal changed: {relative}")
    primary = read_json(run / "evaluation/EVALUATION.json")
    guide = read_json(run / "GENERATION_SEALED.json")
    fwi = read_json(run / "INVERSION_SEALED.json")
    optional_path = run / "optional_seed142/evaluation/EVALUATION.json"
    secondary = read_json(optional_path) if optional_path.exists() else None
    fine_path = run / "optional_fine_grid/SEALED.json"
    fine = read_json(fine_path) if fine_path.exists() else None
    plots = comparison_figure(run, primary, secondary, fine) if secondary else {}
    firewall = check_firewall(run)
    source_root = run / "source_snapshot"
    source_files = sorted((PROJECT / "scripts/stage30").glob("*.py")) + [PROJECT / name for name in (
        "boreholes.py", "guidance/dflow.py", "guidance/probability_sampling.py", "inference_runtime.py",
        "model_train_sh_inference_cond.py", "guided_geophysical_sampling.py", "scripts/stage1/visualize_probability_guidance.py",
    )]
    source_files += [REPO / "StructuralGeo-main/src/geogen/model" / name for name in ("geomodel.py", "geoprocess.py", "util.py")]
    for path in source_files:
        saved = source_root / path.relative_to(REPO)
        saved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, saved)
    write_json(run / "manifests/FINAL_SOURCE.json", assets(REPO, source_files))
    geometry_artifacts = [run / "private/truth.npz", *sorted((run / "private/geometry").glob("*"))]
    write_json(run / "manifests/PRIVATE_GEOMETRY_INVENTORY.json", {
        "verified_after_core_evaluation": True, "artifacts": assets(run, geometry_artifacts),
    })
    v1 = run.parent / "run_20261202_v1"
    if read_json(v1 / "RUN_STATUS.json")["state"] != "BLOCKED_ASSET_OR_ENGINE":
        raise ValueError("v1 historical terminal status changed")
    old_proof = read_json(v1 / "VERIFICATION.json")["verified_artifacts"]
    for rel, value in old_proof.items():
        if file_sha256(v1 / rel) != value:
            raise ValueError(f"v1 sealed output changed: {rel}")
    old_source = read_json(max(v1.glob("manifests/audit_SOURCE_*.json")))
    for path, digest in old_source.items():
        if file_sha256(run / "provenance/v1_code_snapshot" / path) != digest:
            raise ValueError(f"v1 source snapshot no longer matches: {path}")
    report_dir = run / "reports"
    report_dir.mkdir(exist_ok=True)
    lines = ["# Stage30 v2 正式交付与补充诊断", "", "[主运行报告](../REPORT.md)", "",
             f"主源 seed 42 状态 `{primary['status']}`。首个合格的原生资产和观测在正式推理前封存。",
             f"v1 的 {len(old_proof)} 项已封存资产通过哈希复核。", ""]

    ph = {name: {r["set"]: r for r in primary["physical"] if r["model"] == name} for name in ("background", "FWI")}
    fwi_mae = primary["fwi_velocity_errors"]
    lines += ["## 主源最早偏差", "",
              f"独立 FWI 的背景与选入场的速度 MAE 分别为 {fwi_mae['background']['mae_m_s']:.3f} 和 {fwi_mae['FWI']['mae_m_s']:.3f} m/s。"
              f"训练硬数据指标 R 从 {ph['background']['train']['r']:.5f} 到 {ph['FWI']['train']['r']:.5f}，留出从 {ph['background']['heldout']['r']:.5f} 到 {ph['FWI']['heldout']['r']:.5f}。", ""]
    if fwi_mae["FWI"]["mae_m_s"] > fwi_mae["background"]["mae_m_s"] and ph["FWI"]["train"]["r"] < ph["background"]["train"]["r"]:
        lines += ["该前端最早出现的指标分离为训练数据误差下降而真实速度 MAE 上升。", ""]
    fixed_band_path = run / "evaluation/FWI_FIXED_BAND_DIAGNOSTICS.json"
    if fixed_band_path.exists():
        scores = {row["candidate"]: row for row in read_json(fixed_band_path)["candidates"]}
        low_end = scores.get("L")
        if low_end is not None:
            lines += [f"同一模型的最早频带偏差出现在 FWI 低频末。完整训练低频项从 {scores['background']['train_D_low']:.5f} 降到 "
                      f"{low_end['train_D_low']:.5f}，同时完整训练全频项从 {scores['background']['train_D_full']:.5f} 变为 "
                      f"{low_end['train_D_full']:.5f}。该比较直接读取已保存的预测记录。", ""]
    if guide["trace"]:
        first = guide["trace"][0]
        lines += [f"首次主源完整更新的分离链是非零的，源数据梯度 RMS 为 {first['source_data_gradient_rms']:.5g}，"
                  f"端点重算最大绝对差为 {first['endpoint_max_error']:.3g}。"
                  f"首次更新的自由地下 q_max≥0.99 比例为 {first['q_max_ge_0p99_fraction']:.2%}。"
                  f"首个制导候选 `{guide['candidates'][1]['name']}` 的硬减软全频项为 {guide['candidates'][1]['soft_hard_gap']:.5g}。", ""]
    lines += ["这些观察允许追踪拟合变化首次出现的位置。单案例有限预算无法唯一识别原因。", ""]
    if fine:
        lines += ["## 精网格检查", "",
                  f"固定训练首炮只执行一次 h/2 无梯度复算。Deepwave 的源单元不自动除体积，细网格源振幅乘 {fine['source_amplitude_multiplier']:.1f} 保持积分源强。"
                  f"带内全记录相对 L2 为 {fine['full_band_relative_l2']:.5g}，背景差异归一误差为 {fine['reflection_sensitive_relative_l2']:.5g}，"
                  f"相对实际注入噪声为 {fine['noise_relative_discrepancy']:.5g}。相位加权 RMS 为 {fine['full_band_cross_spectral_phase_rms_rad']:.5g} rad，"
                  f"幅度 RMS 比为 {fine['full_band_rms_amplitude_ratio']:.5g}。", "",
                  "精网格结果仅用于诊断。主实验的科学范围为同离散合成机制。", ""]
    if secondary:
        lines += ["## 预注册独立源 seed 142", "",
                  f"本源独立状态 `{secondary['status']}`，选择 `{secondary['chosen']['name']}`。使用同一封存观测与 FWI。", "",
                  "| 指标 | A | B |", "|---|---:|---:|"]
        for key in ("miou", "target_iou", "boundary_f1"):
            a, b = (secondary["geology"]["effective"][name][key] for name in "AB")
            lines.append(f"| {key} | {a:.6f} | {b:.6f} |")
        for split in ("train", "heldout"):
            a, b = (secondary["geology"]["effective"][name][split]["r"] for name in "AB")
            lines.append(f"| {split} R | {a:.6f} | {b:.6f} |")
        lines += ["", "分别保留两个源的状态和指标。", ""]
    lines += ["## 产物", "", "八组主图、峰值显存、运行命令和完整评价见主运行报告。补充图独立列在 `DELIVERY.json`。", ""]
    report = report_dir / "DELIVERY.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    checks = subprocess.run(["git", "diff", "--check"], cwd=REPO, check=True, capture_output=True)
    write_json(run / "DELIVERY.json", {
        "primary_status": primary["status"], "secondary_status": secondary["status"] if secondary else None,
        "fine_status": fine["status"] if fine else None, "primary_model_for_conclusion": 42,
        "geometry_amplitude_change_only": True, "firewall_probes": firewall,
        "historical_verified_assets_unchanged": len(old_proof), "historical_snapshot_verified_files": len(old_source),
        "supplementary_figures": plots,
        "primary_report_sha256": before["REPORT.md"], "delivery_report_sha256": file_sha256(report),
        "elapsed_since_first_audit_s": time.time() - read_json(run / "RESOURCE_BUDGET.json")["first_audit_epoch_s"],
        "git_diff_check_passed": checks.returncode == 0,
    })
    print(f"Stage30 delivery sealed: {primary['status']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    delivery(parser.parse_args().run_dir.resolve())
