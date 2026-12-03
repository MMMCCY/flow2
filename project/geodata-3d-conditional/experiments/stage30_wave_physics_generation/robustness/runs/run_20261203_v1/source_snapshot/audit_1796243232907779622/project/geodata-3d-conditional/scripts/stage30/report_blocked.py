"""Render and verify completed data when Stage30 stops at the native asset gate."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.stage30.common import assets, file_sha256, read_json, read_npz, write_json


def save_figure(figure, out, stem):
    for suffix in ("png", "pdf"):
        path = out / f"{stem}.{suffix}"
        if not path.exists():
            figure.savefig(path, dpi=300)
    plt.close(figure)


def render_geometry(run, figures, prepared, near, limits):
    all_relief = [row["fold"]["relief_cells"] for row in prepared]
    candidate_file = run / f"private/geometry/candidate_{near['candidate']:02d}.npz"
    arrays = read_npz(candidate_file)
    residual = arrays["detrended_upper_m"]
    cap = float(np.nanmax(np.abs(residual)))
    grid = run / "PROTOCOL.json"
    bounds = read_json(grid)["run_config"]["geology"]["nominal_bounds_m_xyz"]
    box = (*bounds[0], *bounds[1])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), layout="constrained")
    ax, field = axes
    ax.axhspan(*limits, color="#dfefdd", label="Accepted interval")
    ax.plot(np.arange(1, len(prepared) + 1), all_relief, "o-", color="#315a78", ms=4, label="Native candidates")
    ax.scatter(near["candidate"], near["fold"]["relief_cells"], color="#d27524", zorder=4, label="Smallest measured relief")
    ax.set(xticks=[1, 5, 10, 15, 20], xlabel="Candidate index", ylabel="Peak-to-trough relief (grid cells)")
    ax.legend(frameon=False, fontsize=8)
    field_image = field.imshow(residual.T, origin="lower", extent=box, cmap="RdBu_r", vmin=-cap, vmax=cap,
                                interpolation="nearest")
    field.set(xlabel="X (m)", ylabel="Y (m)", title=f"Candidate {near['candidate']:02d}: detrended upper contact")
    fig.colorbar(field_image, ax=field, label="Residual contact elevation (m)")
    save_figure(fig, figures, "stage30_native_candidate_audit")
    return {"relative_path": str(candidate_file.relative_to(run)), "residual_elevation_m": [-cap, cap], "clipped": 0}


def render_acceptance(run, figures, checks):
    wave = read_npz(run / "audit/necessary_wave_traces.npz")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), layout="constrained")
    ax, fd = axes
    for n, gather in enumerate(wave["records"][:2], start=1):
        ax.plot(wave["time_s"], gather, label=f"Receiver {n}")
    ax.set(xlabel="Time (s)", ylabel="Scalar recording (code units)", title="Necessary CUDA homogeneous test")
    ax.legend(frameon=False)
    for direction in (1, 2):
        points = [row for row in checks["directional_derivatives"] if row["direction"] == direction]
        fd.loglog([row["step"] for row in points], [row["relative_error"] for row in points], "o-", label=f"Direction {direction}")
    fd.axhline(0.05, color="#6e6e6e", ls="--", label="Acceptance limit")
    fd.set(xlabel="Relative perturbation", ylabel="Relative derivative error", title="Central difference vs. adjoint")
    fd.legend(frameon=False)
    save_figure(fig, figures, "stage30_cuda_acceptance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    run = parser.parse_args().run_dir.resolve()
    status = read_json(run / "RUN_STATUS.json")
    if status["state"] != "BLOCKED_ASSET_OR_ENGINE" or status["phase"] != "prepare":
        raise RuntimeError("This report requires a run blocked at native preparation")
    checks = read_json(run / "NECESSARY_CHECKS.json")
    environment = read_json(run / "ENVIRONMENT.json")
    candidates = read_json(run / "private/geometry/CANDIDATES.json")
    protocol = read_json(run / "PROTOCOL.json")
    limits = protocol["confirmed_decisions"]["fold_relief"]["accepted_relief_cells_inclusive"]
    assert len(candidates) == protocol["run_config"]["geology"]["max_geometry_candidates"]
    assert all(not row["accepted"] and row["fold"]["relief_cells"] > limits[1] for row in candidates)
    assert checks["status"] == "passed" and checks["cuda_native"]
    assert not (run / "manifests/INPUTS_PUBLIC.json").exists()
    for entry in protocol["files"].values():
        assert file_sha256(REPO / entry["path"]) == entry["sha256"], entry["path"]

    # Verify the saved surfaces and fitted fields directly without resampling a
    # candidate or rerunning the model. The authoritative threshold is unchanged.
    bounds = protocol["run_config"]["geology"]["nominal_bounds_m_xyz"]
    h = (bounds[2][1] - bounds[2][0]) / 63
    candidate_files = []
    for row in candidates:
        path = run / f"private/geometry/candidate_{row['candidate']:02d}.npz"
        candidate_files.append(path)
        a = read_npz(path)
        xyz = a[f"raw{row['target_raw_id']}_upper_z_m"]
        region = a["fold_fit_mask"]
        residual = a["detrended_upper_m"][region]
        np.testing.assert_array_equal(xyz[region] - a["fitted_plane_m"][region], residual)
        np.testing.assert_allclose(np.ptp(residual) / h, row["fold"]["relief_cells"], atol=1e-12, rtol=0)

    near = min(candidates, key=lambda row: row["fold"]["relief_cells"])
    low, high = near["fold"]["relief_cells"], max(row["fold"]["relief_cells"] for row in candidates)
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    color = render_geometry(run, figures, candidates, near, limits)
    render_acceptance(run, figures, checks)
    figure_files = sorted(path for path in figures.iterdir() if path.suffix in (".png", ".pdf"))
    figure_manifest = {"type": "completed diagnostics", "formal_figure_groups": "unavailable", "files": assets(run, figure_files),
                       "native_input": color["relative_path"], "test_input": "audit/necessary_wave_traces.npz", "png_dpi": 300}
    write_json(figures / "FIGURE_MANIFEST.json", figure_manifest)
    write_json(figures / "COLOR_LIMITS.json", {"native_residual_elevation_m": color["residual_elevation_m"], "clipped_count": color["clipped"]})
    (figures / "CAPTIONS.md").write_text(
        "# 已完成验收图\n\n"
        "`stage30_native_candidate_audit` 显示正式候选的去趋势峰谷差，以及起伏最小的未通过候选的实测上部接触界面。绿色区间是预冻结的 6–10 格。\n\n"
        "`stage30_cuda_acceptance` 使用必要验收的真实均匀介质记录和双方向差分数据。该测试源用于小网格到时检查。\n",
        encoding="utf-8",
    )
    audit_timing = read_json(run / "manifests/audit_TIMING.json")
    write_json(run / "RESOURCE_PLAN.json", [{
        "event": "asset_gate_reached_before_formal_observation", "native_candidates": len(candidates),
        "cuda_acceptance_seconds": checks["seconds"], "passes_wave_calls": checks["wave_calls"],
        "peak_cuda_allocated_bytes": checks["peak_cuda_allocated_bytes"],
        "peak_cuda_reserved_bytes": checks["peak_cuda_reserved_bytes"],
        "audit_phase_elapsed_s": audit_timing["elapsed_s"],
        "formal_runtime_estimate": None,
        "reason": "There were no formal shot, FWI, or Flow timings before the native asset stop.",
    }])
    subprocess.run(["git", "diff", "--check"], cwd=REPO, check=True)
    verified = [run / "private/geometry/CANDIDATES.json", *candidate_files, run / "NECESSARY_CHECKS.json",
                run / "ENVIRONMENT.json", run / "PROTOCOL.json", run / "audit/necessary_wave_traces.npz", *figure_files]
    write_json(run / "VERIFICATION.json", {
        "state": "BLOCKED_ASSET_OR_ENGINE", "reason_type": "ASSET", "verified_artifacts": assets(run, verified),
        "verified_relative_to_saved_interface": len(candidate_files), "protocol_sha256_verified": True,
        "git_diff_check_passed": True, "formal_observation_or_flow_executed": False,
    })
    direction_best = [min(row["relative_error"] for row in checks["directional_derivatives"] if row["direction"] == d) for d in (1, 2)]
    (run / "REPORT.md").write_text(
        f"# Stage30 demo_final_v1 执行报告\n\n"
        f"**状态 `BLOCKED_ASSET_OR_ENGINE`，原因 `ASSET`。** 已通过必要三维 CUDA 检查。"
        f"在 seed 30030 顺序扫描的 {len(candidates)} 个原生候选中，所有主目标层的上界面去趋势峰谷差均超过冻结上限。\n\n"
        f"## 原生地质资产\n\n"
        f"候选均有 4 个地下岩类。选定主目标层的有效柱覆盖率为 100%，厚度和相对深度通过。"
        f"峰谷差范围为 {low:.5f}–{high:.5f} 格，接受区间为 6–10 格。"
        f"第 {near['candidate']} 个候选起伏最小，实测 {near['fold']['relief_m']:.3f} m（{low:.5f} 格）。"
        f"各候选界面、厚度、掩码、拟合平面和去趋势数组均已保存。8 口井按原 jittered-grid 机制固定并用于各候选的公开条件推导。"
        f"公开地表推导的地下域与各候选的地下标签一致。\n\n"
        f"## 运行环境和必要验收\n\n"
        f"HEAD `{environment['git_head']}`，Python 与 Torch 分别取自记录的独立环境与原依赖。"
        f"Deepwave 0.1.0 官方 wheel 的 SHA-256 已核验。GPU 为 RTX 4090 D。"
        f"`NECESSARY_CHECKS.json` 记录 XYZ 往返通过、编译后端的三维正演与伴随、内部步比 1、PML 及边缘延拓反传。"
        f"理论与拾取到时差分别为 {checks['expected_lag_s'] * 1000:.3f} 和 {checks['picked_lag_s'] * 1000:.3f} ms。"
        f"两个方向的最佳中心差分相对误差分别为 {direction_best[0]:.6g} 和 {direction_best[1]:.6g}。"
        f"分离 VJP 相对误差为 {checks['split_vjp_relative_error']:.6g}。"
        f"小型验收峰值分配显存为 {checks['peak_cuda_allocated_bytes'] / 2**20:.1f} MiB。"
        f"最初的 CFL 调用错误已修正，完整栈留在 `RUN.log`。\n\n"
        f"checkpoint 与历史 seed42 文件已定位并计算哈希。正式 Flow 尚未加载，因此 EMA 实际覆盖项数、权重前后哈希及硬条件逐步检查未产生。"
        f"实际通过的 18 次小型必要正演仅用于验收。正式观测、基线、FWI、三段制导、A/B 指标和 8 组科研图均未生成。"
        f"两组真实验收图见 `figures/FIGURE_MANIFEST.json`。\n\n"
        f"## 产物及恢复条件\n\n"
        f"`PROTOCOL.json`、`DECISIONS.md`、`ENVIRONMENT.json`、`NECESSARY_CHECKS.json`、`RUN_STATUS.json`、"
        f"`COMMANDS.md`、`RESOURCE_PLAN.json` 和 `VERIFICATION.json` 位于本目录。"
        f"逐候选几何结果为 `private/geometry/CANDIDATES.json` 和 `candidate_*.npz`。"
        f"本次未到达正式单炮测速点，正式阶段耗时与资源无法从小网格验收外推。"
        f"现有 20 个候选已耗尽，按相同协议重跑不会解决阻塞。后续需要符合原规则的可复现原生资产，或用户明确授权新的 native 参数预设和候选序列。"
        f"保留本次阻塞记录，另建唯一 run。\n",
        encoding="utf-8",
    )
    status.update(reason_type="ASSET", candidate_count=len(candidates), fold_relief_range_cells=[low, high], report="REPORT.md")
    write_json(run / "RUN_STATUS.json", status, replace=True)
    print(f"Verified and reported {len(candidates)} rejected candidates in {run}")


if __name__ == "__main__":
    main()
