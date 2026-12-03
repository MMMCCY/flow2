"""Render Stage30's eight figure groups from previously sealed arrays."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from scripts.stage1.visualize_probability_guidance import LABEL_COLORS

from .common import file_sha256, read_json, read_npz, read_pt, write_json
from .flow import baseline_state


PALETTE = ListedColormap([LABEL_COLORS[code] for code in range(-1, 14)])
LABEL_NORM = BoundaryNorm(np.arange(-1.5, 14.5, 1), PALETTE.N)


def extent(x, y):
    halfx, halfy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    return x[0] - halfx, x[-1] + halfx, y[0] - halfy, y[-1] + halfy


def slab(field, coordinates, axis, index):
    horizontal, vertical = [values for i, values in enumerate(coordinates) if i != axis]
    return np.take(field, index, axis=axis).T, extent(horizontal, vertical)


def section(ax, field, coordinates, axis, index, **kwargs):
    values, box = slab(field, coordinates, axis, index)
    names = [name for i, name in enumerate("XYZ") if i != axis]
    ax.set(xlabel=f"{names[0]} (m)", ylabel=f"{names[1]} (m)")
    return ax.imshow(values, extent=box, origin="lower", interpolation="nearest", **kwargs)


def block(ax, field, coords, index):
    grids = np.meshgrid(*coords, indexing="ij")
    for dim in range(3):
        arrays = [np.take(grid, index[dim], axis=dim) for grid in grids]
        colors = PALETTE(LABEL_NORM(np.take(field, index[dim], axis=dim)))
        ax.plot_surface(*arrays, facecolors=colors, rstride=1, cstride=1, shade=False, linewidth=0)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax.set_box_aspect([np.ptp(axis) for axis in coords])
    ax.view_init(elev=24, azim=-57)


def symmetric(values, percentile=100):
    samples = np.concatenate([np.abs(np.asarray(v)).ravel() for v in values])
    samples = samples[np.isfinite(samples)]
    bound = max(float(np.percentile(samples, percentile)), np.finfo(float).eps)
    return {"vmin": -bound, "vmax": bound, "cmap": "RdBu_r"}, dict(min=-bound, max=bound, samples=int(samples.size),
                                                                      clip_fraction=float((samples > bound).mean()))


def gather(ax, traces, receiver_x, time_s, limits):
    box = extent(receiver_x, time_s)
    ax.set(xlabel="Receiver X (m)", ylabel="Time (s)")
    return ax.imshow(traces.T, extent=(box[0], box[1], box[3], box[2]), aspect="auto", interpolation="nearest", **limits)


def save(run, manifest, name, fig):
    directory = run / "figures"
    directory.mkdir(exist_ok=True)
    files = {}
    for suffix in ("png", "pdf"):
        final = directory / f"{name}.{suffix}"
        if not final.exists():
            temporary = final.with_name(f".{name}.tmp.{suffix}")
            fig.savefig(temporary, dpi=300)
            temporary.replace(final)
        files[str(final.relative_to(run))] = file_sha256(final)
    manifest[name] = files
    plt.close(fig)


def render(run, config):
    truth = read_npz(run / "private/truth.npz")
    public = read_npz(run / "public/conditions.npz")
    survey = read_npz(run / "public/survey.npz")
    sampling = read_json(run / "public/survey.json")
    evaluation = read_json(run / "evaluation/EVALUATION.json")
    gen = read_json(run / "GENERATION_SEALED.json")
    inv = read_json(run / "INVERSION_SEALED.json")
    a, _ = baseline_state(run)
    b = read_pt(run / gen["asset"])
    geometry = read_json(run / "private/geometry/CANDIDATES.json")[-1]
    root = run / f"private/geometry/candidate_{geometry['candidate']:02d}.npz"
    shape = read_npz(root)
    spacing, origin = public["spacing_xyz"], public["origin_xyz"]
    coords = [axis + step * np.arange(64) for axis, step in zip(origin, spacing)]
    index = config["evaluation"]["fixed_section_index_xyz"]
    wells = public["boreholes"]
    data = read_npz(run / "evaluation/predictions.npz")
    private = read_npz(run / "private/observations.npz")
    nt = sampling["record_count"]
    time_s = np.arange(nt) * sampling["record_dt_s"]
    receiver_xy = survey["receiver_xy_indices"]
    receiver_slice = np.flatnonzero(receiver_xy[:, 1] == receiver_xy[len(receiver_xy) // 2, 1])
    receiver_x = coords[0][receiver_xy[receiver_slice, 0]]
    manifest, limits = {}, {}
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False})

    fig = plt.figure(figsize=(12.3, 7.2), layout="constrained")
    block(fig.add_subplot(231, projection="3d"), truth["raw"], coords, index)
    for k in range(3):
        ax = fig.add_subplot(2, 3, k + 2)
        section(ax, truth["raw"], coords, k, index[k], cmap=PALETTE, norm=LABEL_NORM)
        ax.set_title(f"{'XYZ'[k]} index {index[k]}")
        if k == 2:
            ax.scatter(coords[0][wells[:, 0]], coords[1][wells[:, 1]], facecolors="none", edgecolors="k", label="Wells")
            ax.legend(frameon=False)
    target = int(truth["target_raw_id"])
    ax = fig.add_subplot(235)
    im = ax.imshow(shape[f"raw{target}_thickness_m"].T, origin="lower", extent=extent(*coords[:2]), cmap="viridis")
    ax.set(xlabel="X (m)", ylabel="Y (m)", title="Target thickness")
    fig.colorbar(im, ax=ax, label="m")
    ax = fig.add_subplot(236)
    clip, limits["fig01_fold"] = symmetric([shape["detrended_upper_m"]])
    im = ax.imshow(shape["detrended_upper_m"].T, origin="lower", extent=extent(*coords[:2]), **clip)
    ax.set(xlabel="X (m)", ylabel="Y (m)", title="Detrended upper contact")
    fig.colorbar(im, ax=ax, label="m")
    fig.suptitle("Native geology and fixed measurement geometry")
    save(run, manifest, "Fig01_native_geology", fig)

    cv = config["petrophysics"]["raw_class_vp_m_s"]
    speed = {"cmap": "viridis", "vmin": min(cv), "vmax": max(cv)}
    limits["vp"] = {"min_m_s": min(cv), "max_m_s": max(cv), "clip_fraction": 0}
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.0), layout="constrained")
    im = section(axes[0], truth["vp"], coords, 1, index[1], **speed)
    axes[0].plot(coords[0], public["surface_z"][:, index[1]], "w--", lw=1, label="Public surface")
    axes[0].axhline(sampling["plane_z_m"], color="#df7c30", lw=1, label="Acquisition plane")
    edge = sampling["edge_padding"] * spacing[0]
    pml = sampling["pml_width_cells"] * spacing[0]
    top = sampling["top_cover"] * spacing[2]
    bottom = sampling["bottom_padding"] * spacing[2]
    from matplotlib.patches import Rectangle
    axes[0].add_patch(Rectangle((coords[0][0] - edge, coords[2][0] - bottom), np.ptp(coords[0]) + 2 * edge,
                                np.ptp(coords[2]) + top + bottom, fill=False, ec="#44505b", ls="-.", label="Extended domain"))
    axes[0].add_patch(Rectangle((coords[0][0] - edge - pml, coords[2][0] - bottom - pml), np.ptp(coords[0]) + 2 * (edge + pml),
                                np.ptp(coords[2]) + top + bottom + 2 * pml, fill=False, ec="#8a638c", ls=":", label="Outer PML edge"))
    axes[0].set(xlim=(coords[0][0] - edge - pml, coords[0][-1] + edge + pml),
                ylim=(coords[2][0] - bottom - pml, coords[2][-1] + top + pml), title="Vp section, extension and PML")
    axes[0].legend(loc="lower right", frameon=False, fontsize=6)
    fig.colorbar(im, ax=axes[0], label="Vp (m/s)")
    axes[1].bar(range(14), cv, color=[LABEL_COLORS[i] for i in range(14)])
    axes[1].set(xticks=range(14), xlabel="Raw class", ylabel="Vp (m/s)", title="Frozen codebook")
    xy = survey["source_xy_indices"]
    axes[2].scatter(coords[0][receiver_xy[:, 0]], coords[1][receiver_xy[:, 1]], s=2, color="#626b78", label="Receivers")
    for name, shots, marker in (("Training", data["train_shots"], "^"), ("Heldout", data["heldout_shots"], "s")):
        axes[2].scatter(coords[0][xy[shots, 0]], coords[1][xy[shots, 1]], s=25, marker=marker, label=name)
    axes[2].set(xlabel="X (m)", ylabel="Y (m)", title="Public acquisition geometry", aspect="equal")
    axes[2].legend(frameon=False, fontsize=7)
    save(run, manifest, "Fig02_vp_and_survey", fig)

    shot = int(data["train_shots"][0])
    recordings = [private["clean"][shot], data["train_noisy"][0], private["clean"][shot] - data["train_background"][0]]
    clip, limits["fig03_gathers"] = symmetric([value[receiver_slice] for value in recordings], 99.5)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, values, title in zip(axes[0], recordings, ("Clean", "Noisy", "Clean minus background")):
        im = gather(ax, values[receiver_slice], receiver_x, time_s, clip)
        ax.set_title(f"Shot {shot} · {title}")
    fig.colorbar(im, ax=axes[0], label="Scalar amplitude (code units)")
    ax = axes[1, 0]
    spectrum = survey["amplitude_spectrum"] / survey["amplitude_spectrum"].max()
    ax.semilogy(survey["frequencies_hz"], np.maximum(spectrum, 1e-9))
    ax.axhline(0.01, ls="--", color=".5", label="1% cutoff")
    ax.axvline(sampling["grid_frequency_limit_hz"], ls=":", color="k", label="8-point limit")
    ax.set(xlim=(0, 8), ylim=(1e-4, 1.2), xlabel="Frequency (Hz)", ylabel="Normalized amplitude", title="Injected source spectrum")
    ax.legend(frameon=False)
    noise_clip, limits["fig03_noise"] = symmetric([private["realized_noise"][shot, receiver_slice]], 99.5)
    im = gather(axes[1, 1], private["realized_noise"][shot, receiver_slice], receiver_x, time_s, noise_clip)
    axes[1, 1].set_title("Realized injected noise")
    fig.colorbar(im, ax=axes[1, 1], label="Scalar amplitude (code units)")
    rows = list(csv.DictReader((run / "evaluation/signal_noise_metrics.csv").open()))
    pairs = {row["set"]: row for row in rows if row["shot"] == "all"}
    x = np.arange(2)
    for offset, (name, row) in zip((-0.16, 0.16), pairs.items()):
        axes[1, 2].bar(x + offset, [float(row[k]) for k in ("low_snr_db", "full_snr_db")], width=0.3, label=name)
    axes[1, 2].set(xticks=x, xticklabels=["Low", "Full"], ylabel="SNR (dB)", title="Effective background-difference SNR")
    axes[1, 2].legend(frameon=False)
    save(run, manifest, "Fig03_observations_and_snr", fig)

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.4), layout="constrained")
    bg = read_npz(run / "public/velocity_background.npz")["vp"]
    fwi = [read_pt(run / f"inversion/candidate_{band}.pt")["vp"].numpy() if (run / f"inversion/candidate_{band}.pt").exists() else None for band in "LF"]
    for ax, v, title in zip(axes[0], [bg, *fwi, truth["vp"]], ["Public background", "Low-band end", "Full-band end", "Truth"]):
        if v is None:
            ax.set_visible(False)
            continue
        im = section(ax, v, coords, 1, index[1], **speed)
        ax.set_title(title)
    fig.colorbar(im, ax=axes[0], label="Vp (m/s)")
    best = next((v for name, v in zip("LF", fwi) if name == inv["chosen"]), bg)
    errors = [bg - truth["vp"], best - truth["vp"]]
    clip, limits["fig04_vp_error"] = symmetric(errors)
    for ax, v, title in zip(axes[1, :2], errors, ("Background minus truth", "Selected FWI minus truth")):
        im = section(ax, v, coords, 1, index[1], **clip)
        ax.set_title(title)
    fig.colorbar(im, ax=axes[1, :2], label="Vp difference (m/s)")
    checkpoints = list((run / "inversion/checkpoints").glob("*.pt"))
    if checkpoints:
        first = read_pt(run / "inversion/checkpoints/L_step01.pt")["gradient"].numpy()
        clip, limits["fig04_gradient"] = symmetric([first])
        im = section(axes[1, 2], first, coords, 1, index[1], **clip)
        axes[1, 2].set_title("First Vp gradient")
        fig.colorbar(im, ax=axes[1, 2], label="Objective derivative per m/s")
    else:
        axes[1, 2].set_visible(False)
    axes[1, 3].bar([row["name"] for row in inv["candidates"]], [row["total"] for row in inv["candidates"]])
    axes[1, 3].set(title="Full-band FWI candidate scores", ylabel="Data + regularizer")
    save(run, manifest, "Fig04_independent_fwi", fig)

    sets = ("train", "heldout")
    columns = ("noisy", "background", "FWI", "A", "B")
    panels = {name: [data[f"{name}_{method}"][0, receiver_slice] for method in columns] for name in sets}
    residuals = {name: [v - panels[name][0] for v in panels[name][1:]] for name in sets}
    clip, limits["fig05_gather"] = symmetric([v for key in sets for v in panels[key]], 99.5)
    res_clip, limits["fig05_residual"] = symmetric([v for key in sets for v in residuals[key]], 99.5)
    fig, axes = plt.subplots(4, 5, figsize=(15.6, 11), layout="constrained")
    for k, name in enumerate(sets):
        label = f"{name} shot {data[name + '_shots'][0]}"
        for j, method in enumerate(columns):
            im = gather(axes[2 * k, j], panels[name][j], receiver_x, time_s, clip)
            axes[2 * k, j].set_title(f"{label} · {method}")
            if j:
                res = gather(axes[2 * k + 1, j], residuals[name][j - 1], receiver_x, time_s, res_clip)
                axes[2 * k + 1, j].set_title(f"{method} minus noisy")
            else:
                axes[2 * k + 1, j].set_visible(False)
        fig.colorbar(im, ax=axes[2 * k], label="Amplitude")
        fig.colorbar(res, ax=axes[2 * k + 1, 1:], label="Residual amplitude")
    save(run, manifest, "Fig05_train_heldout_predictions", fig)

    fig, grid = plt.subplots(3, 4, figsize=(14.5, 8.3), layout="constrained")
    axes = grid.ravel()
    trace = gen["trace"]
    updates = np.arange(1, len(trace) + 1)
    plots = [
        ("Batch objective", ["batch_data", "regularizer"], False),
        ("Gradient chain RMS", ["vp_gradient_rms", "endpoint_gradient_rms", "source_data_gradient_rms", "source_regularizer_gradient_rms"], True),
        ("Source displacement", ["source_rms_shift"], False),
        ("Saturation", ["q_max_ge_0p99_fraction", "source_nonzero_fraction"], False),
        ("Border and interior Vp gradient", ["edge_vp_gradient_rms", "interior_vp_gradient_rms"], True),
        ("Labels changed", ["raw_changed_voxels", "effective_changed_voxels"], False),
        ("Update timing", ["seconds", "wave_vjp_s", "flow_vjp_s"], False),
    ]
    for ax, (title, keys, logarithmic) in zip(axes, plots):
        for key in keys:
            values = np.asarray([r[key] for r in trace])
            ax.plot(updates, np.where(values > 0, values, np.nan) if logarithmic else values, label=key.replace("_", " "))
        if logarithmic:
            ax.set_yscale("log")
        ax.set(xlabel="Committed update", title=title)
        ax.legend(frameon=False, fontsize=6)
    for ax, key, title in ((axes[7], "q_max_quantiles", "Maximum class probability"), (axes[8], "cosine_gap_quantiles", "Top-two cosine gap")):
        if trace:
            stats = np.asarray([r[key] for r in trace])
            for q, values in zip((10, 50, 90, 99), stats.T):
                ax.plot(updates, values, label=f"P{q}")
        ax.set(xlabel="Committed update", title=title)
        ax.legend(frameon=False, fontsize=6)
    axes[9].plot(updates, [r["edge_changed_voxels"] / max(1, r["edge_voxels"]) for r in trace], label="Edge")
    axes[9].plot(updates, [r["interior_changed_voxels"] / max(1, r["interior_voxels"]) for r in trace], label="Interior")
    axes[9].set(xlabel="Committed update", title="Fraction of effective labels changed")
    axes[9].legend(frameon=False)
    names = [r["name"] for r in gen["candidates"]]
    axes[10].plot(names, [r["total_hard"] for r in gen["candidates"]], "o-")
    axes[10].set_title("Complete training hard objective")
    axes[11].bar(names, [r["soft_hard_gap"] for r in gen["candidates"]])
    axes[11].set_title("Hard minus soft data term")
    for ax in axes[-2:]:
        ax.tick_params(axis="x", rotation=32, labelsize=6)
    save(run, manifest, "Fig06_guidance_diagnostics", fig)

    fig = plt.figure(figsize=(12.5, 13), layout="constrained")
    labels = (truth["raw"], a["effective"].numpy(), b["effective"].numpy())
    points = read_npz(run / "evaluation/interface_scores_effective.npz")
    names = ("Truth", "A · Flow-only", "B · Guided selection")
    for column, (name, values, point_name) in enumerate(zip(names, labels, ("truth", "flow_only", "physics_guided"))):
        ax = fig.add_subplot(5, 3, 1 + column, projection="3d")
        block(ax, values, coords, index)
        ax.set_title(name)
        for row, axis in enumerate((0, 1, 2), start=1):
            ax = fig.add_subplot(5, 3, 1 + row * 3 + column)
            section(ax, values, coords, axis, index[axis], cmap=PALETTE, norm=LABEL_NORM)
            mask2d, box = slab(points[point_name + "_interface_mask"], coords, axis, index[axis])
            y, x = np.nonzero(mask2d)
            h_axes = [i for i in range(3) if i != axis]
            ax.scatter(coords[h_axes[0]][x], coords[h_axes[1]][y], c="k", s=0.4, alpha=.48)
            ax.set_title(f"{'XYZ'[axis]}={index[axis]} · {name}")
        ax = fig.add_subplot(5, 3, 13 + column)
        unknown = public["S"] & ~public["M0"]
        target_truth, target_pred = unknown & (labels[0] == target), unknown & (values == target)
        delta = np.select([target_truth & target_pred, target_pred & ~target_truth, target_truth & ~target_pred], [1, 2, 3])
        section(ax, delta, coords, 1, index[1], cmap=ListedColormap(["white", "#397b5e", "#d25d51", "#557fb7"]), vmin=0, vmax=3)
        ax.set_title("Target layer: TP / FP / FN")
    save(run, manifest, "Fig07_hard_geology_and_interfaces", fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.1), layout="constrained")
    geo = evaluation["geology"]["effective"]
    keys = ("accuracy", "macro_f1", "miou", "target_iou", "boundary_f1")
    x = np.arange(len(keys))
    for offset, name in ((-.16, "A"), (.16, "B")):
        axes[0, 0].bar(x + offset, [geo[name][key] if geo[name][key] is not None else np.nan for key in keys], width=.30, label=name)
        axes[0, 1].bar(np.arange(2) + offset, [geo[name][key]["r"] if geo[name][key]["r"] is not None else np.nan for key in sets], width=.30, label=name)
    axes[0, 0].set(xticks=x, xticklabels=["Accuracy", "Macro F1", "mIoU", "Target IoU", "Boundary F1"], title="Hard labels in common unknown domain", ylim=(0, 1))
    axes[0, 1].set(xticks=range(2), xticklabels=["Train", "Heldout"], ylabel="Normalized full-band hard error R", title="Physical fit")
    for ax in axes[0]:
        ax.legend(frameon=False)
    names = ["observe", "baseline", "invert", "generate", "evaluate"]
    axes[1, 0].barh(names, [read_json(run / f"manifests/{name}_TIMING.json")["elapsed_s"] for name in names])
    axes[1, 0].set(xlabel="Wall-clock seconds", title="Measured stage time")
    fwi_count = len(inv["trace"])
    axes[1, 1].bar(["FWI", *gen["updates"]], [fwi_count, *gen["updates"].values()])
    axes[1, 1].set(ylabel="Committed updates", title=f"Seed {evaluation['seed']} · {evaluation['status']}")
    save(run, manifest, "Fig08_metrics_and_resources", fig)

    captions = (
        "# Stage30 科研图说明\n\n"
        "Fig01 使用封存原生标签、固定索引剖面和实际层界面。井位在 Z 剖面按 XY 坐标标出。\n\n"
        "Fig02 使用同一码本、地下速度、采集面和实际扩展区。虚框标出 PML 的外沿。\n\n"
        "Fig03 展示训练首炮的干净记录、注入噪声、背景差异、实际波子频谱和两集合 SNR。炮记录沿固定接收 Y 截线展示。\n\n"
        "Fig04 展示独立连续 FWI 的频带边界、同剖面速度误差、第一炮组梯度和完整全频选择分数。缺失阶段省略。\n\n"
        "Fig05 展示固定训练与留出代表炮。每个预测及残差来自封存的实际三维传播记录。\n\n"
        "Fig06 展示源优化链诊断及完整训练评分。循环炮组的批损失用于追踪梯度过程。\n\n"
        "Fig07 所有三维视角及正交剖面固定，黑点为 U 内去重界面端点。目标层绿、红、蓝依次为正确检出、误报与漏报。\n\n"
        "Fig08 概括配对科学指标和实际资源。状态由冻结协议阈值自动判定。\n"
    )
    (run / "figures/CAPTIONS.md").write_text(captions, encoding="utf-8")
    if not (run / "figures/COLOR_LIMITS.json").exists():
        write_json(run / "figures/COLOR_LIMITS.json", limits)
    write_json(run / "figures/FIGURE_MANIFEST.json", {"dpi": 300, "count": len(manifest), "figures": manifest,
               "render_source_sha256": file_sha256(Path(__file__)),
               "fixed_sections_xyz": index, "pde_calls_in_render": 0})
