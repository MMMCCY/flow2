"""Fixed-section and trace visualizations for the retrospective evaluation."""
from dataclasses import dataclass
from math import ceil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from scripts.stage21.common import PROJECT, file_hash, read_json, write_json

from .common import CONTINUOUS, DIRECT, FLOW, FRONTEND, name_for_path, section, xyz
from .evaluate import transition_maps

STYLE_PATH = PROJECT / "visualization_standards/geophysical_inversion_v1/figure_config.json"
STYLE = read_json(STYLE_PATH)
PALETTE_PATH = (STYLE_PATH.parent / STYLE["palette_source"]).resolve()
CLASS_COLORS = read_json(PALETTE_PATH)["label_colors"]
DPI = STYLE["dpi"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": STYLE["font_pt"], "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": "#293849",
    "text.color": "#233347", "xtick.color": "#3a495a", "ytick.color": "#3a495a",
    "axes.edgecolor": "#9aa5b2", "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none", "axes.titlepad": 8,
})
PALETTE = ["#355d89", "#2f8179", "#ba5b3c", "#806495", "#bf8c38", "#5f91a9", "#506070"]
NICE = {"Updated x0.5": "Update 0.5×", "Updated x1.0": "Nominal update", "Updated x2.0": "Update 2×",
        "DIRECT_UPDATED": "Direct updated", "DIRECT_PRIOR": "Direct prior",
        "Prior-same-mask": "Prior, same mask", "Matched-thinning": "Matched thinning"}
PROPERTY_STYLE = {
    "Z": ("Acoustic impedance", r"MRayl", 1e6, STYLE["continuous_colormap"]),
    "Vp": ("P-wave velocity", r"km s$^{-1}$", 1e3, "cividis"),
    "rho": ("Density", r"g cm$^{-3}$", 1e3, STYLE["continuous_colormap"]),
}
MASK = ListedColormap([STYLE["column_color"]])
UNKNOWN = STYLE["unassigned_color"]


def pretty(key):
    return NICE.get(key, key)


def edges(v):
    d = (v[1]-v[0]) / 2
    return v[0]-d, v[-1]+d


def column_count(panel_count):
    return panel_count if panel_count <= 4 else ceil(panel_count / 2)


def property_arms(arms, properties, quantity):
    available = tuple(arm for arm in arms if arm in properties)
    updates = tuple(arm for arm in CONTINUOUS.values() if arm in available)
    if quantity != "Vp" or not updates:
        return available
    reference = "A prior" if "A prior" in available else updates[0]
    if all(np.array_equal(properties[arm][quantity], properties[reference][quantity]) for arm in updates):
        return tuple(arm for arm in available if arm == reference or arm not in updates)
    return available


def solid_range(arrays):
    return float(min(np.min(a) for a in arrays)), float(max(np.max(a) for a in arrays))


def symmetric_range(arrays, q=0.995):
    values = np.concatenate([a.ravel() for a in arrays])
    limit = float(np.quantile(np.abs(values), q))
    return (-limit, limit) if limit else (-1.0, 1.0)


@dataclass
class Scale:
    limits: tuple
    cmap: str
    label: str
    extend: str = "neither"


def color_scales(case, evaluation):
    props, traces = evaluation.properties, evaluation.traces
    scales = {}
    settings = {}
    for key, (title, unit, scale, cmap) in PROPERTY_STYLE.items():
        values = [v[key]/scale for v in props.values()]
        if values:
            scales[key] = Scale(solid_range(values), cmap, f"{title} ({unit})")
            settings[key] = "min/max across all available full volumes"
    truth = props.get("Truth")
    if truth is not None:
        for key in (*PROPERTY_STYLE, "log_Z"):
            factor = PROPERTY_STYLE[key][2] if key in PROPERTY_STYLE else 1.0
            unit = PROPERTY_STYLE[key][1] if key in PROPERTY_STYLE else "natural log ratio"
            diff = [(v[key]-truth[key])/factor for a, v in props.items() if a != "Truth"]
            if diff:
                bounds = symmetric_range(diff)
                scales[f"residual_{key}"] = Scale(bounds, STYLE["signed_colormap"], f"Signed error ({unit})", "both")
                settings[f"residual_{key}"] = "pooled absolute 99.5th percentile across non-truth full volumes"
                if key == "Z":
                    scales["abs_Z"] = Scale((0, bounds[1]), "magma_r", "Absolute error (MRayl)", "max")
                    settings["abs_Z"] = settings["residual_Z"]
        if "A prior" in props:
            baseline = np.abs(props["A prior"]["Z"]-truth["Z"])
            changes = [(np.abs(v["Z"]-truth["Z"])-baseline)/1e6 for a, v in props.items() if a != "Truth"]
            scales["delta_Z"] = Scale(symmetric_range(changes), "PuOr_r", "Change in absolute error (MRayl)", "both")
            settings["delta_Z"] = "pooled absolute 99.5th percentile of changes versus A prior"
    if traces:
        obs = xyz(case.observed) if case.observed is not None else None
        amplitudes = list(traces.values()) + ([obs] if obs is not None else [])
        scales["amplitude"] = Scale(symmetric_range(amplitudes), STYLE["amplitude_colormap"], "Amplitude", "both")
        settings["amplitude"] = "pooled absolute 99.5th percentile across full gathers"
        if obs is not None:
            diffs = [v-obs for a, v in traces.items() if a != "Truth"]
            if diffs:
                scales["seismic_residual"] = Scale(symmetric_range(diffs), STYLE["signed_colormap"], "Residual amplitude", "both")
                settings["seismic_residual"] = "pooled absolute 99.5th percentile across full residual gathers"
    if evaluation.trace_maps:
        valid = [a.compressed() for a in evaluation.trace_maps.values() if a.count()]
        if valid:
            maximum = float(np.quantile(np.concatenate(valid), .99))
            scales["trace"] = Scale((0, maximum or 1.0), "magma_r", "Relative L2", "max")
            settings["trace"] = "pooled 99th percentile over defined XY trace errors"
    return scales, settings


class Figures:
    def __init__(self, case, output, scales):
        self.case = case
        self.out = output
        self.scales = scales
        self.items = {}
        self.coords = tuple(v / 1000 for v in case.coords)
        x, y, z = self.coords
        self.horizontal_label = f"Y index {case.y} · Y = {y[case.y]:.3f} km"
        self.xz = (*edges(x), *edges(z))
        self.xy = (*edges(x), *edges(y))
        self.xt = (*edges(x), *edges(case.time))

    def save(self, fig, key, title, names, svg=False, caption=None, tight=True):
        fig.suptitle(title, fontweight="bold", fontsize=13, ha="left", x=.025)
        figures = self.out / "figures"
        files = []
        for ext in ("png", "pdf", "svg") if svg else ("png", "pdf"):
            file = figures / f"{key}.{ext}"
            file.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(file, dpi=DPI, bbox_inches="tight" if tight else None, pad_inches=.12)
            files.append(str(file.relative_to(self.out)))
        self.items[key] = dict(title=title, panels=names, files=files, caption=caption)
        plt.close(fig)

    def image(self, ax, data, scale, kind):
        cmap = plt.get_cmap(scale.cmap).copy()
        cmap.set_bad(UNKNOWN)
        extent = {"xz": self.xz, "xy": self.xy, "xt": self.xt}[kind]
        p = ax.imshow(data, origin="lower", extent=extent, cmap=cmap, vmin=scale.limits[0],
                      vmax=scale.limits[1], interpolation="nearest", aspect="auto" if kind == "xt" else "equal")
        ax.set_xlabel("X (km)")
        if kind == "xt":
            ax.set_ylim(self.xt[3], self.xt[2])
            starts = [x[0] for x in np.array_split(self.case.time, 4)]
            ax.set_yticks([*starts, self.case.time[-1]])
            ax.set_ylabel("Two-way time (ms)")
        else:
            ax.set_ylabel("Z (km, upward)" if kind == "xz" else "Y (km)")
            ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        return p

    def grid(self, key, title, images, color_key, kind="xz", caption=None, target=None, panels=True):
        if not images or color_key not in self.scales:
            return
        scale = self.scales[color_key]
        n = len(images)
        cols = column_count(n)
        rows = ceil(n/cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.25*cols + .6, 3.12*rows + .48),
                                 squeeze=False, layout="constrained")
        for ax, (name, data) in zip(axes.flat, images.items()):
            p = self.image(ax, data, scale, kind)
            ax.set_title(pretty(name), loc="left")
            if target is not None and target.any() and not target.all():
                ax.contour(self.coords[0], self.coords[2], target.astype(float),
                           [.5], colors=["#233847"], linewidths=.55)
        for ax in list(axes.flat)[n:]:
            ax.remove()
        fig.colorbar(p, ax=list(axes.flat)[:n], shrink=.87, pad=.025, label=scale.label, extend=scale.extend)
        self.save(fig, key, title, list(images), caption=caption)
        if panels:
            for name, data in images.items():
                fig, ax = plt.subplots(figsize=(4.3, 3.55), layout="constrained")
                p = self.image(ax, data, scale, kind)
                if target is not None and target.any() and not target.all():
                    ax.contour(self.coords[0], self.coords[2], target.astype(float), [.5], colors=["#233847"], linewidths=.55)
                fig.colorbar(p, ax=ax, pad=.035, shrink=.85, label=scale.label, extend=scale.extend)
                self.save(fig, f"panels/{key}__{name_for_path(name)}", pretty(name), [name], caption=caption)

    def property_sections(self, key, arms, props, note=None):
        for q, (title, unit, factor, _) in PROPERTY_STYLE.items():
            names = property_arms(arms, props, q)
            plots = {arm: section(props[arm][q], self.case.y)/factor for arm in names}
            label = "Density implied by impedance and fixed velocity" if q == "rho" and any(
                n in CONTINUOUS.values() for n in arms) else title
            if q == "Vp" and any(n in arms for n in CONTINUOUS.values()):
                label = "P-wave velocity · common fixed inversion velocity"
            self.grid(f"{key}_{q.lower()}", f"{label}  |  {self.horizontal_label}", plots, q,
                      caption=note or "物性标尺覆盖全体模型，剖面无重采样。")

    def gathers(self, key, arms, evaluation):
        obs = xyz(self.case.observed) if self.case.observed is not None else None
        traces = {arm: evaluation.traces[arm] for arm in arms if arm in evaluation.traces}
        plot = ({"Observed": obs} if obs is not None else {}) | traces
        section_map = {name: section(v, self.case.y) for name, v in plot.items()}
        self.grid(f"{key}_amplitude", f"Synthetic seismic  |  {self.horizontal_label}", section_map,
                  "amplitude", "xt", "同一历史时间坐标和振幅标尺，向下为较晚双程走时。")
        if obs is None:
            return
        residuals = {name: section(v-obs, self.case.y) for name, v in traces.items()}
        self.grid(f"{key}_residual", f"Seismic residual  |  {self.horizontal_label}", residuals,
                  "seismic_residual", "xt", "模拟减原始观测。使用足长记录及共用对称色标。")
        maps = {name: evaluation.trace_maps[name].T for name in traces}
        self.grid(f"{key}_trace_l2", "Full XY trace error", maps, "trace", "xy",
                  "灰色为原观测道近零分母，标记为未定义。所有道仍纳入全局振幅评价。")

    def waveforms(self, name, arms, data):
        if self.case.observed is None:
            return
        obs = xyz(self.case.observed)
        points = self.trace_points()
        fig, axes = plt.subplots(len(points), 1, figsize=(10.8, 2.35*len(points)+.8), sharex=True,
                                 sharey=True, layout="constrained", squeeze=False)
        names = [a for a in arms if a in data]
        for ax, (x, y) in zip(axes.flat, points):
            ax.plot(self.case.time, obs[x, y], color="#252c33", lw=1.35, label="Observed")
            for i, arm in enumerate(names):
                ax.plot(self.case.time, data[arm][x, y], color=PALETTE[i % len(PALETTE)], alpha=.86,
                        lw=1.04, label=pretty(arm))
            ax.set_ylabel("Amplitude")
            ax.set_title(f"X index {x} (X={self.coords[0][x]:.3f} km)  ·  Y index {y}", loc="left")
            ax.grid(axis="y", color="#e9edf0")
            ax.margins(x=0)
        axes[0, 0].legend(ncol=min(4, len(names)+1), frameon=False, loc="lower left",
                          bbox_to_anchor=(0, 1.18), borderaxespad=0, fontsize=8)
        axes[-1, 0].set_xlabel("Two-way time (ms)")
        self.save(fig, name, "Observed and simulated waveforms", ["Observed", *names], True,
                  "固定中心道及帽部评价盒两端（如已定义）。全部时间样点保留。")

    def trace_points(self):
        box = self.case.geometry.get("cap_evaluation_box_indices")
        return [(x, self.case.y) for x in
                ([box["x"][0], self.case.x, box["x"][1]] if box else [self.case.x])]

    def save_manifests(self, scale_settings):
        write_json(self.out / "COLOR_LIMITS.json", {k: dict(**vars(s), rule=scale_settings[k])
                                                   for k, s in self.scales.items()})
        write_json(self.out / "figures" / "PLOT_MANIFEST.json", {
            "case": self.case.name, "Y_index": self.case.y, "Y_m": float(self.case.coords[1][self.case.y]),
            "X_index": self.case.x, "X_m": float(self.case.coords[0][self.case.x]),
            "selection_basis": "historical Laccolith geometry and cap bounds; fullgeo fixed grid midpoint",
            "axes": "XYZ; Z up; TWT increasing down; sample centers with half-cell bounds",
            "trace_XY_indices": self.trace_points(), "TWT_ms": self.case.time.tolist(),
            "style": {"config": str(STYLE_PATH.relative_to(PROJECT)), "sha256": file_hash(STYLE_PATH),
                      "categorical_palette_sha256": file_hash(PALETTE_PATH)},
            "figure_formats": [f"PNG ({DPI} dpi)", "PDF", "SVG where suitable"], "entries": self.items,
        })
        lines = ["# 图件说明", "", "所有剖面为固定索引处的原始样点。色标规则见 COLOR_LIMITS.json。",
                 "超出分位色标的范围由色标箭头表示，数值评价使用完整原始场。", ""]
        for key, info in self.items.items():
            if key.startswith("panels/"):
                continue
            lines.extend([f"## {info['title']}", "", info["caption"] or "",
                          " · ".join(f"[{file.rsplit('.', 1)[1].upper()}]({file.removeprefix('figures/')})"
                                     for file in info["files"]), ""])
        (self.out / "figures" / "CAPTIONS.md").write_text("\n".join(lines), encoding="utf-8")


def error_maps(figs, evaluation):
    arrays = evaluation.properties
    if "Truth" not in arrays:
        return
    t = arrays["Truth"]
    order = ("A prior", *CONTINUOUS.values(), *DIRECT, *FLOW[1:])
    target = section(figs.case.regions["raw9"], figs.case.y) if "raw9" in figs.case.regions else None
    signed = {n: (arrays[n]["Z"]-t["Z"])/1e6 for n in order if n in arrays}
    groups = {"residual_z": (signed, "residual_Z", "Signed impedance error"),
              "absolute_z": ({n: np.abs(s) for n, s in signed.items()}, "abs_Z", "Absolute impedance error"),
              "log_z": ({n: arrays[n]["log_Z"]-t["log_Z"] for n in signed}, "residual_log_Z", "Log-impedance error")}
    if "A prior" in signed:
        baseline = np.abs(signed["A prior"])
        groups["delta_z"] = ({n: np.abs(s)-baseline for n, s in signed.items()},
                             "delta_Z", "Change versus A absolute impedance error")
    for key, (values, scale, title) in groups.items():
        for group, names in (("frontend", ("A prior", *CONTINUOUS.values(), *DIRECT)),
                             ("flow", FLOW[1:])):
            products = {n: section(values[n], figs.case.y) for n in names if n in values}
            figs.grid(f"fig03_{key}_{group}", f"{title}  |  {figs.horizontal_label}", products, scale,
                      target=target, caption="细线为事后真值 raw9 边界。变化图的负值表示绝对阻抗误差减小。")
    if "raw9" not in figs.case.regions:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), layout="constrained", sharey=True)
    selections = [k for k in ("A prior", CONTINUOUS[.5], CONTINUOUS[1.0], CONTINUOUS[2.0],
                               "DIRECT_UPDATED", "D", "Selected", "Prior-same-mask") if k in signed]
    for ax, region in zip(axes, ("raw9", "background")):
        for i, n in enumerate(selections):
            x = np.sort(np.abs(signed[n][figs.case.regions[region]]))
            if x.size:
                ax.step(x, (np.arange(x.size)+1)/x.size, color=PALETTE[i % len(PALETTE)],
                        lw=1.25, ls="--" if i >= len(PALETTE) else "-", label=pretty(n))
        ax.set_title("True raw9" if region == "raw9" else "True non-target rock", loc="left")
        ax.set_xlabel("Absolute impedance error (MRayl)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Cumulative fraction")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    figs.save(fig, "fig03_error_distributions", "Target and background error distributions", selections, True,
              "raw9 与背景岩石使用真值固定掩码，经验分布使用全区域。")


def classification_plots(figs, e):
    if not e.codebook or "Truth" not in e.properties:
        return
    code = sorted(e.codebook, key=lambda row: row["log_impedance"])
    target = next(r for r in code if r["raw_class"] == 9)
    t = xyz(figs.case.truth)
    prop = e.properties
    scope = figs.case.regions["underground"]
    arms = [n for n in ("A prior", CONTINUOUS[0.5], CONTINUOUS[1.0], CONTINUOUS[2.0]) if n in prop]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.3), layout="constrained")
    ax = axes[0, 0]
    for i, row in enumerate(code):
        z = row["log_impedance"]
        highlight = row["raw_class"] == 9
        color = PALETTE[2] if highlight else PALETTE[0]
        ax.plot([row["stable_low"], row["stable_high"]], [i, i], color=color, lw=5, alpha=.4)
        ax.scatter(z, i, s=15, c=color, zorder=3)
        if row["nearest_low"] is not None:
            ax.axvline(row["nearest_low"], c="#b8c1c9", ls=":", lw=.65)
    ax.set_yticks(np.arange(len(code)), labels=[f"raw{c['raw_class']}" for c in code])
    ax.set_xlabel("ln(Z / 1 Rayl)")
    ax.set_title("Codebook, nearest-class boundaries and acceptance", loc="left")

    ax = axes[0, 1]
    classwise = [row for row in e.classification if row["region"] == "underground"]
    truth_present = sorted(np.unique(t[scope]).tolist())
    for i, arm in enumerate(arms):
        rows = [next((r for r in classwise if r["arm"] == arm and r["raw_class"] == c), None) for c in truth_present]
        loc = np.arange(len(truth_present)) + (i - (len(arms)-1)/2)*.12
        mid = np.array([r["log_Z_p50"] if r else np.nan for r in rows])
        lo = np.array([r["log_Z_p05"] if r else np.nan for r in rows])
        hi = np.array([r["log_Z_p95"] if r else np.nan for r in rows])
        ax.errorbar(loc, mid, yerr=[mid-lo, hi-mid], fmt="o", ms=3.5, capsize=1.7, lw=.9,
                    color=PALETTE[i], label=pretty(arm))
    ax.scatter(np.arange(len(truth_present)), [next(r["log_impedance"] for r in code if r["raw_class"] == c)
                                              for c in truth_present], marker="x", c="black", s=23, label="Truth")
    ax.set_xticks(np.arange(len(truth_present)), labels=[f"raw{c}" for c in truth_present])
    ax.set_ylabel("ln(Z / 1 Rayl)")
    ax.set_title("True classes · median and 5–95% interval", loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=.2)

    ax = axes[1, 0]
    if CONTINUOUS[1.0] in prop:
        x = prop["Truth"]["log_Z"][scope]
        y = prop[CONTINUOUS[1.0]]["log_Z"][scope]
        bounds = (min(x.min(), y.min()), max(x.max(), y.max()))
        density = ax.hist2d(x, y, bins=56, range=[bounds, bounds], norm="log", cmap="viridis", cmin=1)
        ax.plot(bounds, bounds, ls="--", c="#555f6c", lw=.8)
        fig.colorbar(density[3], ax=ax, label="Voxel count", shrink=.9)
        ax.set_xlabel("Truth ln(Z / 1 Rayl)")
        ax.set_ylabel("Nominal update ln(Z / 1 Rayl)")
        ax.set_title("Truth versus nominal impedance", loc="left")
    else:
        ax.remove()

    ax = axes[1, 1]
    if "Md" in figs.case.regions:
        points = figs.case.regions["Md"] & (t == 9)
        if points.any():
            for i, arm in enumerate(arms):
                x = np.sort(prop[arm]["log_Z"][points])
                ax.step(x, (np.arange(x.size)+1)/x.size, color=PALETTE[i], label=pretty(arm))
            ax.axvspan(target["stable_low"], target["stable_high"], color=PALETTE[2], alpha=.20,
                       label="raw9 distance band")
            if target["nearest_low"] is not None:
                ax.axvline(target["nearest_low"], c=PALETTE[2], ls="--", lw=1, label="Nearest raw9 starts")
            ax.axvline(target["log_impedance"], c="#272c32", lw=1, label="True raw9")
            ax.set_xlabel("ln(Z / 1 Rayl)")
            ax.set_ylabel("Cumulative fraction")
            ax.set_title("True raw9 candidates", loc="left")
            ax.grid(axis="y", alpha=.2)
            ax.legend(frameon=False, fontsize=7, loc="lower right")
        else:
            ax.remove()
    else:
        ax.remove()
    figs.save(fig, "fig04_codebook_classification", "Impedance-to-lithology classification", arms, True,
              "0.4×局部码本距离对应粗线带。距离带只表示单场阻抗位置，最终筛选还需跨三场一致、唯一和连通。")

    fig, ax = plt.subplots(figsize=(9.25, 3.8), layout="constrained")
    p = np.arange(len(truth_present))
    width = .76 / max(len(arms), 1)
    for i, arm in enumerate(arms):
        vals = [next((r["log_Z_bias"] for r in classwise if r["arm"] == arm and r["raw_class"] == c), np.nan)
                for c in truth_present]
        ax.bar(p+(i - (len(arms)-1)/2)*width, vals, width*.94, label=pretty(arm), color=PALETTE[i])
    ax.axhline(0, color="#3b4752", lw=.7)
    ax.set_xticks(p, labels=[f"raw{c}" for c in truth_present])
    ax.set_ylabel("Mean signed log-impedance error")
    ax.grid(axis="y", alpha=.2)
    ax.legend(ncol=4, frameon=False, fontsize=8)
    figs.save(fig, "fig04_class_bias", "Signed impedance bias by true lithology", arms, True)

    if all(n in prop for n in CONTINUOUS.values()) and "agreement" in figs.case.flags:
        stack = np.stack([prop[n]["log_Z"] for n in CONTINUOUS.values()])
        md = figs.case.regions["Md"]
        spreads = np.ptp(stack, axis=0)
        spread_limits = (0, float(spreads[scope].max()) or 1)
        figs.scales["log_spread"] = Scale(spread_limits, "magma_r", "Range of ln(Z / 1 Rayl)")
        figs.grid("fig04_inversion_spread", f"Three-inversion impedance spread  |  {figs.horizontal_label}",
                  {"Maximum minus minimum": np.ma.masked_where(~section(scope, figs.case.y),
                                                                section(spreads, figs.case.y))},
                  "log_spread", caption="同一体素三组反演的对数阻抗极差。灰色为真实地表上方。")
        nearest = figs.case.flags.get("nearest")
        if nearest is not None:
            # Show the actual nearest labels in the order registered in SELECTION.json.
            import matplotlib.colors as mcolors
            colors = [CLASS_COLORS[str(k)] for k in range(14)]
            palette = ListedColormap(colors)
            palette.set_bad(UNKNOWN)
            norm = mcolors.BoundaryNorm(np.arange(-.5, 14.5), 14)
            fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.8), layout="constrained")
            for ax, n, labels in zip(axes, CONTINUOUS.values(), nearest.numpy()):
                z = np.ma.masked_where(~section(md, figs.case.y), section(labels, figs.case.y))
                ax.set_facecolor(UNKNOWN)
                obj = ax.imshow(z, origin="lower", interpolation="nearest", extent=figs.xz, cmap=palette, norm=norm)
                ax.set_title(pretty(n), loc="left")
                ax.set_xlabel("X (km)")
            axes[0].set_ylabel("Z (km, upward)")
            fig.colorbar(obj, ax=axes, ticks=np.arange(14), label="Nearest raw class", shrink=.85)
            figs.save(fig, "fig04_nearest_classes", f"Nearest class on candidate positions  |  {figs.horizontal_label}",
                      list(CONTINUOUS.values()), caption="灰色表示候选域外。三组最近类别顺序按历史 SELECTION 记录。")


def mask_plots(figs, m, e):
    if not m.pseudo or m.truth is None or "Md" not in m.regions:
        return
    y = figs.case.y
    md, truth = m.regions["Md"], xyz(m.truth)
    target = truth == 9
    masks = {"Candidates": md}
    if "Selected" in m.pseudo:
        v, ms = m.pseudo["Selected"]
        masks.update({"Selected retained": ms, "Rejected": md & ~ms,
                      "Correctly retained": ms & (v == truth), "Incorrectly retained": ms & (v != truth),
                      "True raw9 rejected": md & ~ms & target})
    if "D0" in m.pseudo and "D" in m.pseudo:
        changes = transition_maps(m.pseudo["D0"][0], m.pseudo["D"][0], truth)
        masks.update({"Prior wrong → right": md & changes["wrong_to_right"],
                      "Prior right → wrong": md & changes["right_to_wrong"]})
    categorical_grid(figs, "fig05_candidate_quality", "Candidate voxel evidence",
                     {k: v for k, v in masks.items()}, target)
    selection = {}
    display = {"agreement": "Three-way agreement", "unique": "Unique nearest class",
               "within_tolerance": "Within distance band", "stable_Z": "Stable before connected support",
               "spatial_support": "After connected support", "Ms": "Selected retained", "Mt": "Matched thinning"}
    for label, title in display.items():
        if label in m.flags:
            selection[title] = md & m.flags[label].numpy()
    if selection:
        categorical_grid(figs, "fig05_selection_filters", "Stability and connected support",
                         selection, target)
    maps = {k: a.sum(2).T for k, a in masks.items() if k in
            ("Candidates", "Selected retained", "Rejected", "True raw9 rejected", "Incorrectly retained")}
    figs.scales["mask_columns"] = Scale((0, float(max(v.max() for v in maps.values())) or 1),
                                       "viridis", "Voxels per XY column")
    figs.grid("fig05_column_counts", "Candidate and rejected voxels by column", maps, "mask_columns", "xy",
              "统计沿整根垂向列，不限于 Y=26。拒绝体素仍处于未知状态。")
    quality_chart(figs, e, "fig05_quality_comparison",
                  ("D0", "D", "Stable-Z only", "Selected", "Prior-same-mask", "Matched-thinning"), True)


def categorical_grid(figs, key, title, masks, target=None, boundary="真值 raw9"):
    if not masks:
        return
    cols = column_count(len(masks))
    rows = ceil(len(masks)/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.15*cols, 2.84*rows+.53), layout="constrained", squeeze=False)
    x, _, z = figs.coords
    y = figs.case.y
    for ax, (name, mask) in zip(axes.flat, masks.items()):
        bits = section(mask, y)
        ax.set_facecolor(UNKNOWN)
        ax.imshow(np.ma.masked_where(~bits, np.ones(bits.shape)), cmap=MASK, vmin=0, vmax=1,
                  extent=figs.xz, origin="lower", interpolation="nearest")
        if target is not None and section(target, y).any():
            ax.contour(x, z, section(target, y).astype(float), [.5], colors=["#45515e"], linewidths=.46)
        ax.set_title(f"{name}  ·  {int(bits.sum()):,}", loc="left", fontsize=9)
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Z (km, upward)")
    for ax in list(axes.flat)[len(masks):]:
        ax.remove()
    figs.save(fig, key, f"{title}  |  {figs.horizontal_label}", list(masks),
              caption=f"着色体素满足面板标签的掩码。灰色底表示未标记位置。细线为{boundary}边界。")
    for name, mask in masks.items():
        fig, ax = plt.subplots(figsize=(3.9, 3.55), layout="constrained")
        bits = section(mask, y)
        ax.set_facecolor(UNKNOWN)
        ax.imshow(np.ma.masked_where(~bits, np.ones(bits.shape)), cmap=MASK, vmin=0, vmax=1,
                  extent=figs.xz, origin="lower", interpolation="nearest")
        if target is not None and section(target, y).any():
            ax.contour(x, z, section(target, y).astype(float), [.5], colors=["#45515e"], linewidths=.46)
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Z (km, upward)")
        figs.save(fig, f"panels/{key}__{name_for_path(name).replace('→', 'to')}", name, [name])


def quality_chart(figs, evaluation, key, order, show_raw9):
    q = {(v["arm"], v["raw_label"]): v for v in evaluation.quality}
    names = [n for n in order if (n, "ALL") in q]
    if not names:
        return
    classes = ["ALL", 9] if show_raw9 and q[names[0], 9]["candidates"] else ["ALL"]
    fig, axes = plt.subplots(1, len(classes), figsize=(6.0*len(classes), 3.8),
                             layout="constrained", squeeze=False)
    for ax, cls in zip(axes.flat, classes):
        left = np.zeros(len(names))
        data = [q[n, cls] for n in names]
        for key2, title, color in (("correct_fraction", "Correct retained", "#388379"),
                                   ("wrong_fraction", "Wrong retained", "#c26951"),
                                   ("reject_fraction", "Rejected", "#ced6de")):
            vals = np.array([v[key2] or 0 for v in data])
            ax.barh(np.arange(len(names)), vals, left=left, label=title, color=color, height=.67)
            left += vals
        ax.set_yticks(np.arange(len(names)), labels=[pretty(n) for n in names])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("Fraction of fixed candidates")
        ax.set_title(f"{'All candidates' if cls == 'ALL' else 'True raw9 candidates'} · n={data[0]['candidates']:,}", loc="left")
    axes[0, -1].legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.10), fontsize=7)
    figs.save(fig, key, "Condition retention and label quality", names, True,
              "分母为固定完整候选域或真实 raw9 候选体素。拒绝项单列。")


def volume_plot(figs, evaluation):
    props = evaluation.properties
    arms = [a for a in ("Truth", "A", "D", "Selected", "Prior-same-mask", "D0", "Matched-thinning") if a in props]
    if not arms:
        return
    x, y, z = figs.coords
    xi, yi = figs.case.x, figs.case.y
    norm = Normalize(*figs.scales["Z"].limits)
    cmap = plt.get_cmap(figs.scales["Z"].cmap)

    def quads(a, b, fixed, along_x):
        aa, bb = np.meshgrid(np.linspace(*edges(a), len(a)+1), np.linspace(*edges(b), len(b)+1), indexing="ij")
        cc = np.full_like(aa, fixed)
        grid = np.stack([aa, cc, bb] if along_x else [cc, aa, bb], axis=-1)
        return np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], axis=2).reshape(-1, 4, 3)

    polygons = np.concatenate([quads(x, z, y[yi], True), quads(y, z, x[xi], False)])

    def draw(ax, model):
        v = props[model]["Z"] / 1e6
        colors = cmap(norm(np.r_[v[:, yi, :].ravel(), v[xi, :, :].ravel()]))
        ax.add_collection3d(Poly3DCollection(polygons, facecolors=colors, linewidths=0,
                                            antialiaseds=False, shade=False, rasterized=True))
        ax.set_proj_type("ortho")
        ax.view_init(elev=24, azim=-55)
        ax.set(xlim=edges(x), ylim=edges(y), zlim=edges(z), xlabel="X (km)", ylabel="Y (km)", zlabel="Z (km)")
        ax.set_box_aspect((1, 1, 1))
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.set_zticks([-1, 0, 1])
        ax.tick_params(labelsize=6, pad=-1)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = False
        ax.set_title(pretty(model), loc="left")

    n = len(arms)
    fig, axes = plt.subplots(ceil(n/4), min(n, 4), figsize=(13.9, 7.9),
                             subplot_kw=dict(projection="3d"), squeeze=False)
    fig.subplots_adjust(left=.035, right=.899, bottom=.10, top=.89, wspace=.22, hspace=.26)
    for ax, model in zip(axes.flat, arms):
        draw(ax, model)
    for ax in list(axes.flat)[n:]:
        ax.remove()
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes((.931, .177, .018, .651)),
                 label="Acoustic impedance (MRayl)")
    figs.save(fig, "fig06_impedance_3d", "Three-dimensional impedance sections", arms,
              caption=f"固定 X={xi}、Y={yi} 正交剖切，同一相机、无额外光照、全域阻抗色标。", tight=False)
    for model in arms:
        fig, ax = plt.subplots(figsize=(4.7, 4.6), subplot_kw=dict(projection="3d"))
        fig.subplots_adjust(left=.06, right=.78, bottom=.11, top=.87)
        draw(ax, model)
        ax.set_title("", loc="left")
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                                cax=fig.add_axes((.865, .23, .034, .54)))
        colorbar.ax.set_title("MRayl", pad=6)
        figs.save(fig, f"panels/fig06_impedance_3d__{name_for_path(model)}", pretty(model), [model], tight=False)


def final_properties(figs, case, result):
    arms = ("Truth", *FLOW)
    figs.property_sections("fig06_final", arms, result.properties,
                           "各生成模型使用自身岩性声学码本阻抗、速度及密度。")
    volume_plot(figs, result)
    truth = result.properties.get("Truth")
    if truth is None:
        return
    for q, (title, _, scale, _) in PROPERTY_STYLE.items():
        delta = {a: section((result.properties[a][q]-truth[q])/scale, case.y)
                 for a in FLOW if a in result.properties}
        figs.grid(f"fig06_final_residual_{q.lower()}", f"{title} error  |  {figs.horizontal_label}",
                  delta, f"residual_{q}", caption="预测减真值，地下空气使用历史空气属性。")
    a = {k: v for k, v in result.air.items() if k in FLOW}
    if a:
        categorical_grid(figs, "fig06_underground_air", "Underground air in generated sections", a,
                         case.regions.get("underground"), "固定真值地下支持域")
        counts = {k: m.sum(2).T for k, m in a.items()}
        figs.scales["underground_air"] = Scale((0, float(max(v.max() for v in counts.values())) or 1),
                                             "magma_r", "Underground air voxels per column")
        figs.grid("fig06_underground_air_xy", "Underground-air anomalies across all columns",
                  counts, "underground_air", "xy", "体素按原始预测的空气标签与真实地下固定支持域求交。")


def metric_bars(ax, rows, arm_order, field, label, convert=1, points=False):
    data = [r for a in arm_order for r in rows if r["arm"] == a and r.get(field) is not None]
    if not data:
        ax.remove()
        return False
    y = np.arange(len(data))
    values = [r[field]/convert for r in data]
    colors = [PALETTE[arm_order.index(r["arm"]) % len(PALETTE)] for r in data]
    if points:
        ax.plot(values, y, lw=1, color="#9aaabd")
        ax.scatter(values, y, color=colors, zorder=3, s=32)
    else:
        ax.barh(y, values, height=.66, color=colors)
    ax.set_yticks(y, labels=[pretty(r["arm"]) for r in data], fontsize=8)
    ax.set_xlabel(label)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color="#e7ebee")
    ax.set_axisbelow(True)
    return True


def propagation(figs, evaluation):
    rows = evaluation.summary
    chain = ("A prior", CONTINUOUS[1.0], "DIRECT_UPDATED", "D")
    stats = (("underground_Z_mae", "Underground impedance MAE (MRayl)", 1e6),
             ("underground_Vp_mae", r"Underground velocity MAE (km s$^{-1}$)", 1e3),
             ("underground_rho_mae", r"Underground density MAE (g cm$^{-3}$)", 1e3),
             ("seismic_relative_l2", "Complete seismic relative L2", 1))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.3), layout="constrained")
    for ax, (key, axis, div) in zip(axes.flat, stats):
        metric_bars(ax, rows, chain, key, axis, div, points=True)
    figs.save(fig, "fig07_error_propagation", "Physical error along the processing chain", list(chain), True,
              "连续更新、全体积直接分类与 Flow D 是机制链上的不同信息预算。各物理量单独保留单位。")
    for key, label, div in stats:
        fig, ax = plt.subplots(figsize=(6.15, 3.4), layout="constrained")
        if metric_bars(ax, rows, chain, key, label, div, points=True):
            figs.save(fig, f"panels/fig07_error_propagation__{key.lower()}", label, list(chain), True)
        else:
            plt.close(fig)

    specs = (("seismic_relative_l2", "Complete seismic relative L2", 1),
             ("U_target_iou", "Target IoU on U", 1), ("cap_target_iou", "Target IoU in fixed cap", 1),
             ("raw9_Z_mae", "True raw9 impedance MAE (MRayl)", 1e6),
             ("background_Z_mae", "Background rock impedance MAE (MRayl)", 1e6),
             ("underground_air", "Underground air voxels", 1))
    fig, axes = plt.subplots(2, 3, figsize=(13.9, 7.2), layout="constrained")
    for ax, (key, axis, div) in zip(axes.flat, specs):
        metric_bars(ax, rows, FLOW, key, axis, div)
    figs.save(fig, "fig07_final_metrics", "Final generation · geology and physics", list(FLOW), True,
              "U 固定排除完整候选伪井。raw9 与背景阻抗统计均来自真实固定掩码。")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained")
    plotted = []
    for ax, xkey, xaxis, div in ((axes[0], "underground_Z_mae", "Underground impedance MAE (MRayl)", 1e6),
                                 (axes[1], "seismic_relative_l2", "Complete seismic relative L2", 1)):
        for i, a in enumerate(FLOW):
            r = next((r for r in rows if r["arm"] == a), None)
            if r is None or r.get(xkey) is None or r.get("U_target_iou") is None:
                continue
            plotted.append(a)
            ax.scatter(r[xkey]/div, r["U_target_iou"], s=42, color=PALETTE[i], label=pretty(a), zorder=3)
        ax.set_xlabel(xaxis)
        ax.set_ylabel("Target IoU on U")
        ax.grid(color="#e7ebee")
    axes[-1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.015), ncol=3, fontsize=7)
    if plotted:
        figs.save(fig, "fig07_physics_vs_iou", "Physical error and target recovery outside candidate wells",
                  list(dict.fromkeys(plotted)), True,
                  "每个点为同一案例与 seed 的一个生成臂。图示描述性关系。")
    else:
        plt.close(fig)


def make_main_figures(out, case, e):
    limits, settings = color_scales(case, e)
    figs = Figures(case, out, limits)
    figs.property_sections("fig01_frontend", FRONTEND, e.properties)
    front = (*FRONTEND[1:], "DIRECT_UPDATED")
    final = FLOW
    for tag, arms in (("frontend", front), ("flow", final)):
        figs.gathers(f"fig02_{tag}", arms, e)
        figs.waveforms(f"fig02_{tag}_waveforms", arms, e.traces)
    error_maps(figs, e)
    classification_plots(figs, e)
    mask_plots(figs, case, e)
    final_properties(figs, case, e)
    propagation(figs, e)
    settings.update({k: "maximum across displayed volume or mask maps" for k in limits if k not in settings})
    figs.save_manifests(settings)
    return figs.items


def make_strength_figures(out, case, evaluation):
    limits, settings = color_scales(case, evaluation)
    figs = Figures(case, out, limits)
    figs.property_sections("fig01_frontend", FRONTEND, evaluation.properties,
                           "Strength 已保存反演场。密度由阻抗与固定速度派生。")
    figs.gathers("fig02_frontend", FRONTEND[1:], evaluation)
    figs.waveforms("fig02_frontend_waveforms", FRONTEND[1:], evaluation.traces)
    categorical_grid(figs, "fig03_selection", "Strength front-end conditions",
                     {k: case.regions[k] for k in ("Md", "Stage28", "stricter_distance", "after_wider_support", "Strong")
                      if k in case.regions}, case.regions.get("raw9"))
    quality_chart(figs, evaluation, "fig03_condition_quality",
                  ("Prior on Md", "Md", "Stage28", "stricter_distance", "after_wider_support", "Strong", "Strong-prior"),
                  "raw9" in case.regions)
    figs.save_manifests(settings)
    return figs.items
