"""Manifest-driven cross sections and profiles on the original voxel centers."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Panel:
    name: str
    title: str
    values: np.ndarray
    kind: str
    scale: str | None = None


class Sections:
    def __init__(self, path):
        self.path = path.resolve()
        m = self.manifest = json.loads(self.path.read_text())
        if m["schema"] != "geophysical_inversion_v1":
            raise ValueError("Unknown figure manifest schema")
        config_path = self.path.parent / m["figure_config"]
        self.config = json.loads(config_path.read_text())
        if self.config["schema"] != "geophysical_inversion_style_v1":
            raise ValueError("Unknown figure style schema")
        self.palette = json.loads((config_path.parent / self.config["palette_source"]).read_text())["label_colors"]
        self.assets = m["assets"]
        self.y, self.x = m["y_index"], m["column_x_index"]
        if m["column_y_index"] != self.y:
            raise ValueError("The profile column must be on the plotted section")
        self.cache = {}
        self.missing = set(m.get("missing", []))
        self.rock = self.get(m["masks"]["rock"])
        nx, nz = self.rock.shape
        axes = m["axes"]
        dx, _, dz = axes["cell_size_m"]
        self.x_coordinates = axes["x_index0_m"] + np.arange(nx) * dx
        self.depths = np.arange(nz) * dz
        self.x_extent = [self.x_coordinates[0] - dx / 2, self.x_coordinates[-1] + dx / 2]
        self.depth_extent = [self.depths[-1] + dz / 2, -dz / 2]
        self.observed = self.get("observed")
        dt = axes["dt_ms"]
        time_start = axes["observation_window_ms"][0]
        self.times = time_start + np.arange(self.observed.shape[-1]) * dt
        self.time_extent = [self.times[-1] + dt / 2, self.times[0] - dt / 2]
        self.time_window = axes["observation_window_ms"]

    def get(self, asset):
        if asset not in self.assets:
            self.missing.add(asset)
            return None
        if asset not in self.cache:
            record = self.assets[asset]
            path = self.path.parent / record["path"]
            if not path.is_file():
                self.missing.add(asset)
                return None
            if file_digest(path) != record["file_sha256"]:
                raise ValueError(f"Plot asset hash mismatch: {path}")
            tensor = torch.load(path, map_location="cpu", weights_only=True)
            if list(tensor.shape) != record["shape"]:
                raise ValueError(f"Plot asset shape changed: {path}")
            section = tensor[0, 0, :, self.y, :].numpy()
            if record["axes"][-1] == "Z":
                section = section[:, ::-1]
            self.cache[asset] = section.copy()
        return self.cache[asset]

    def property_panel(self, asset, title, scale, divisor=1):
        values = self.get(asset)
        if values is not None:
            return Panel(asset, title, np.where(self.rock, values / divisor, np.nan), "depth", scale)

    def labels(self, asset, title):
        values = self.get(asset)
        if values is not None:
            return Panel(asset, title, values, "labels")

    def condition(self, variant, title):
        labels = self.get(f"{variant}_values")
        mask = self.get(self.manifest["masks"][variant])
        if labels is None or mask is None:
            return None
        values = label_rgba(labels, self.palette)
        values[self.rock & ~mask] = to_rgba(self.config["unassigned_color"])
        candidate = self.get(self.manifest["masks"]["candidates"])
        values[candidate & ~mask] = to_rgba(self.config["rejected_color"])
        return Panel(f"{variant}_wells", title, values, "condition")


def compact(panels):
    return [p for p in panels if p is not None]


def label_rgba(values, palette):
    colors = ListedColormap([palette[str(i)] for i in range(-1, 14)])
    return colors(BoundaryNorm(np.arange(-1.5, 14.5), colors.N)(values))


def limits_for(panels):
    limits = {}
    for panel in panels:
        if panel.scale is None:
            continue
        values = panel.values[np.isfinite(panel.values)]
        if values.size == 0:
            continue
        bounds = [float(values.min()), float(values.max())]
        if panel.scale in ("amplitude", "residual", "impedance_error"):
            maximum = max(abs(bounds[0]), abs(bounds[1]), 1e-12)
            bounds = [-maximum, maximum]
        if panel.scale in limits:
            prior = limits[panel.scale]
            bounds = [min(prior[0], bounds[0]), max(prior[1], bounds[1])]
        if bounds[0] == bounds[1]:
            bounds = [bounds[0] - 1e-9, bounds[1] + 1e-9]
        limits[panel.scale] = bounds
    return limits


COLOR_UNITS = {
    "density": "Density (kg/m³)", "velocity": "P-wave velocity (m/s)",
    "impedance": "Acoustic impedance (MRayl)", "amplitude": "Amplitude",
    "residual": "Observed − predicted amplitude", "impedance_error": "Prediction − reference (MRayl)",
}


def panel_sets(s):
    obs = Panel("observed", "Observed synthetic seismic", s.observed, "time", "amplitude")
    synth = compact([
        s.labels("truth", "Reference lithology"),
        s.property_panel("truth_density", "Reference density", "density"),
        s.property_panel("truth_vp", "Reference P-wave velocity", "velocity"),
        s.property_panel("truth_impedance", "Reference impedance", "impedance", 1e6),
    ])
    time = [obs]
    residuals = []
    for name, title in (("prior_seismic", "A prior"), ("updated_seismic", "Stage26"),
                        ("new_seismic", "Depth inversion")):
        values = s.get(name)
        if values is None or (not s.manifest["same_observation"] and name != "new_seismic"):
            continue
        time.append(Panel(name, title, values, "time", "amplitude"))
        if name != "prior_seismic":
            residuals.append(Panel(f"{name}_residual", f"{title} residual", s.observed - values,
                                   "time", "residual"))
    figures = (
        ("truth_impedance", "Reference"), ("prior_exact", "A prior"),
        ("updated", "Stage26"), ("updated_depth", "Depth inversion"),
    )
    model = compact([s.property_panel(k, title, "impedance", 1e6) for k, title in figures])
    errors = []
    reference = next((p.values for p in model if p.name == "truth_impedance"), None)
    if reference is not None:
        for p in model:
            if p.name in ("updated", "updated_depth"):
                errors.append(Panel(f"{p.name}_error", f"{p.title} error", p.values - reference,
                                    "depth", "impedance_error"))
    lith = compact([s.labels(key, title) for key, title in (
        ("truth", "Reference"), ("classification_D", "Stage26 nearest"),
        ("new_nearest", "Depth inversion · nearest"), ("new_hmm", "Depth inversion · HMM"))])
    wells = compact([s.condition("ordinary", "Ordinary HMM pseudo-wells"),
                     s.condition("selective", "Selective HMM pseudo-wells")])
    return obs, synth, time, residuals, model, errors, lith, wells


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.6, color="#55616E")


def draw_panel(ax, panel, s, scales, letter=None):
    time = panel.kind == "time"
    extent = s.x_extent + (s.time_extent if time else s.depth_extent)
    options = dict(origin="upper", interpolation="nearest", aspect="auto", extent=extent)
    if panel.scale:
        cmap = ("amplitude_colormap" if panel.scale == "amplitude" else
                "signed_colormap" if panel.scale in ("residual", "impedance_error") else
                "continuous_colormap")
        lo, hi = scales[panel.scale]
        image = ax.imshow(panel.values.T, vmin=lo, vmax=hi, cmap=s.config[cmap], **options)
    else:
        rgba = label_rgba(panel.values, s.palette) if panel.kind == "labels" else panel.values
        image = ax.imshow(rgba.swapaxes(0, 1), **options)
        if panel.kind == "condition":
            original = s.get(s.manifest["masks"]["original"]) & s.rock
            if original.any():
                ax.contour(s.x_coordinates, s.depths, original.T.astype(float), [0.5],
                           colors=[s.config["original_color"]], linewidths=0.6)
    ax.set_title(f"{letter}   {panel.title}" if letter else panel.title, loc="left", fontweight="medium")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Two-way time (ms)" if time else "Depth (m)")
    ax.set_xlim(s.x_extent)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_ylim(s.time_extent if time else s.depth_extent)
    if time:
        ax.set_ylim(s.time_window[::-1])
    ax.axvline(s.x_coordinates[s.x], color=s.config["column_color"], linewidth=0.75,
               linestyle=(0, (4, 3)), alpha=0.95)
    style_axis(ax)
    return image


def draw_row(container, panels, s, scales, start, shared=True):
    axes = container.subplots(1, len(panels), squeeze=False)[0]
    groups = {}
    for i, (ax, panel) in enumerate(zip(axes, panels)):
        image = draw_panel(ax, panel, s, scales, chr(ord("a") + start + i))
        if shared and i:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        if panel.scale:
            groups.setdefault(panel.scale, []).append((image, ax))
    for scale, group in groups.items():
        container.colorbar(group[0][0], ax=[ax for _, ax in group], location="right",
                           label=COLOR_UNITS[scale], pad=0.025, shrink=0.86, aspect=24)


def profile(ax, s, panels, scales, letter=None):
    indices = {"truth_impedance": 0, "prior_exact": 1, "updated": 2, "updated_depth": 3}
    for panel in panels:
        i = indices[panel.name]
        ax.plot(panel.values[s.x], s.depths, label=panel.title, linewidth=1.4,
                color=s.config["profile_colors"][i], linestyle=s.config["profile_linestyles"][i])
    ax.set_xlim(scales["impedance"])
    ax.set_ylim(s.depth_extent)
    ax.set_xlabel("Acoustic impedance (MRayl)")
    ax.set_ylabel("Depth (m)")
    ax.set_title(f"{letter}   Off-well impedance" if letter else "Off-well impedance", loc="left")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(alpha=0.18, linewidth=0.5)
    style_axis(ax)


def waveform(ax, s, scales, letter=None):
    ax.plot(s.observed[s.x], s.times, color="#293946", linewidth=0.95)
    ax.set_ylim(s.time_window[::-1])
    ax.set_xlim(scales["amplitude"])
    ax.set_ylabel("Two-way time (ms)")
    ax.set_xlabel("Amplitude")
    ax.set_title(f"{letter}   Off-well waveform" if letter else "Off-well waveform", loc="left")
    ax.grid(alpha=0.18, linewidth=0.5)
    style_axis(ax)


def lithology_legend(s, panels, condition=False):
    classes = sorted({int(v) for p in panels if p.kind == "labels" for v in np.unique(p.values) if v >= 0})
    handles = [Patch(facecolor=s.palette[str(i)], label=f"Raw {i}") for i in classes]
    handles.append(Patch(facecolor="white", edgecolor="#B5BAC1", label="Known air" if condition else "Air"))
    if condition:
        handles.extend([
            Patch(facecolor=s.config["unassigned_color"], label="Unassigned"),
            Patch(facecolor=s.config["rejected_color"], label="Rejected candidate"),
            Patch(facecolor="white", edgecolor=s.config["original_color"], label="Original constraint"),
        ])
    return handles


def save(fig, path, dpi):
    for extension in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=dpi)
    plt.close(fig)


def heading(fig, title, s):
    fig.suptitle(f"{title}   |   Y={s.y}   ·   Off-well X={s.x} ({s.x_coordinates[s.x]:.0f} m)",
                 x=0.015, ha="left", fontweight="semibold", fontsize=13)


def render(manifest_path, out):
    """Render named plates and individual PNG/PDF panels, returning the receipt."""
    s = Sections(manifest_path)
    out.mkdir(parents=True, exist_ok=True)
    (out / "panels").mkdir(exist_ok=True)
    obs, synth, time, residuals, model, errors, lith, wells = panel_sets(s)
    panels = {p.name: p for p in [*synth, *time, *residuals, *model, *errors, *lith, *wells]}
    color_path = s.path.parent / s.manifest["color_limits"]
    actual_limits = limits_for(panels.values())
    if color_path.exists():
        scales = json.loads(color_path.read_text())["limits"]
        absent = set(actual_limits) - scales.keys()
        if absent:
            raise ValueError(f"Saved figure limits are missing scales: {sorted(absent)}")
    else:
        scales = actual_limits
        temporary = color_path.with_suffix(".partial")
        temporary.write_text(json.dumps(dict(method="common displayed-panel extrema", y_index=s.y,
                                             limits=scales), indent=2) + "\n")
        temporary.replace(color_path)
    clipped = [name for name, data in actual_limits.items()
               if data[0] < scales[name][0] or data[1] > scales[name][1]]
    dpi = s.config["dpi"]
    rendered = []

    def emit(fig, name):
        save(fig, out / name, dpi)
        rendered.append(name)

    with plt.rc_context({"font.size": s.config["font_pt"], "figure.facecolor": "white",
                         "axes.facecolor": "white", "pdf.fonttype": 42}):
        if synth:
            fig = plt.figure(figsize=(14.4, 8.2), layout="constrained")
            heading(fig, "Rock physics and synthetic observation", s)
            top, bottom = fig.subfigures(2, 1)
            draw_row(top, synth, s, scales, 0, shared=False)
            ax0, ax1 = bottom.subplots(1, 2, gridspec_kw={"width_ratios": [1.7, 1]})
            im = draw_panel(ax0, obs, s, scales, chr(ord("a") + len(synth)))
            bottom.colorbar(im, ax=ax0, label=COLOR_UNITS["amplitude"], shrink=0.88)
            waveform(ax1, s, scales, chr(ord("a") + len(synth) + 1))
        else:
            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
            heading(fig, "Synthetic observation", s)
            im = draw_panel(ax0, obs, s, scales, "a")
            fig.colorbar(im, ax=ax0, label=COLOR_UNITS["amplitude"])
            waveform(ax1, s, scales, "b")
        emit(fig, "fig01_rock_physics_observation")

        fig = plt.figure(figsize=(14.4, 8.1 if residuals else 4.5), layout="constrained")
        heading(fig, "Seismic data fit", s)
        if residuals:
            upper, lower = fig.subfigures(2, 1)
            draw_row(upper, time, s, scales, 0)
            draw_row(lower, residuals, s, scales, len(time))
        else:
            draw_row(fig, time, s, scales, 0)
        emit(fig, "fig02_time_domain")

        if model:
            fig = plt.figure(figsize=(14.4, 8.4), layout="constrained")
            heading(fig, "Acoustic impedance in depth", s)
            upper, lower = fig.subfigures(2, 1)
            draw_row(upper, model, s, scales, 0)
            axs = lower.subplots(1, len(errors) + 1, squeeze=False)[0]
            for i, p in enumerate(errors):
                image = draw_panel(axs[i], p, s, scales, chr(ord("a") + len(model) + i))
            if errors:
                lower.colorbar(image, ax=axs[:-1].tolist(), label=COLOR_UNITS["impedance_error"], shrink=0.86)
            profile(axs[-1], s, model, scales, chr(ord("a") + len(model) + len(errors)))
            emit(fig, "fig03_depth_domain")

        if lith or wells:
            fig = plt.figure(figsize=(14.4, 8.8 if wells and lith else 4.8), layout="constrained")
            heading(fig, "Lithology mappings and pseudo-wells", s)
            grid = fig.add_gridspec((2 if lith and wells else 1) + 1, 1,
                                    height_ratios=[1] * (2 if lith and wells else 1) + [.12])
            for row, group in enumerate([g for g in (lith, wells) if g]):
                subfigure = fig.add_subfigure(grid[row, 0])
                draw_row(subfigure, group, s, scales, len(lith) if group is wells else 0)
            legend = fig.add_subplot(grid[-1, 0])
            legend.set_axis_off()
            handles = lithology_legend(s, lith, bool(wells))
            legend.legend(handles=handles, loc="center", ncol=min(10, len(handles)), frameon=False,
                          fontsize=8, columnspacing=0.9)
            emit(fig, "fig04_lithology_pseudo_wells")

        for panel in panels.values():
            fig, ax = plt.subplots(figsize=(5.2, 4.3), layout="constrained")
            im = draw_panel(ax, panel, s, scales)
            if panel.scale:
                fig.colorbar(im, ax=ax, label=COLOR_UNITS[panel.scale], shrink=0.9)
            else:
                handles = lithology_legend(s, [panel] if panel.kind == "labels" else lith,
                                          panel.kind == "condition")
                fig.legend(handles=handles, ncol=min(5, len(handles)), loc="outside lower center",
                           frameon=False, fontsize=8, columnspacing=0.8)
            emit(fig, f"panels/{panel.name}")
        fig, ax = plt.subplots(figsize=(4.2, 4.4), layout="constrained")
        waveform(ax, s, scales)
        emit(fig, "panels/observed_waveform")
        if model:
            fig, ax = plt.subplots(figsize=(4.8, 4.7), layout="constrained")
            profile(ax, s, model, scales)
            emit(fig, "panels/impedance_profile")

    wavelet = s.manifest["wavelet"]
    captions = (
        f"# {s.manifest['case']}\n\n"
        f"All sections show Y={s.y}. The dashed marker is the X={s.x} off-well column "
        f"at {s.x_coordinates[s.x]:.2f} m. Grid-top depth zero corresponds to elevation "
        f"{s.manifest['axes']['depth_datum_elevation_m']} m. Two-way time zero follows the local surface of each trace.\n\n"
        f"**Figure 1.** Reference properties use the frozen {s.manifest['codebook']} codebook. "
        f"The {wavelet['peak_frequency_hz']:g} Hz zero-phase Ricker wavelet has "
        f"{wavelet['duration_ms']:g} ms duration and unit peak. "
        f"The record uses {s.manifest['axes']['dt_ms']:g} ms sampling, "
        f"{s.time_window[0]:g}–{s.time_window[-1]:g} ms, with no added noise. "
        f"Observation provenance is {s.manifest['observation_identity']}.\n\n"
        "**Figure 2.** Predictions and observations share the full time window and amplitude scale. "
        "Residuals are observed minus predicted.\n\n"
        "**Figure 3.** All predictions use frozen A slowness. Depth error is prediction minus reference. "
        "Only underground impedance is shown.\n\n"
        "**Figure 4.** Raw labels use the approved geology palette. The teal outline indicates original "
        "subsurface constraints. The selective condition leaves rejected candidate cells blank.\n"
    )
    if clipped:
        captions += "\nClipping to the saved color limits applies to " + ", ".join(clipped) + ".\n"
    (out / "CAPTIONS.md").write_text(captions)
    receipt = dict(manifest=str(s.path), color_limits=scales, rendered=rendered, missing=sorted(s.missing),
                   y_index=s.y, column_x_index=s.x, figure_config=s.manifest["figure_config"],
                   clipped_scales=clipped, matplotlib=matplotlib.__version__,
                   renderer_sha256=file_digest(Path(__file__)))
    (out / "RENDER_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
