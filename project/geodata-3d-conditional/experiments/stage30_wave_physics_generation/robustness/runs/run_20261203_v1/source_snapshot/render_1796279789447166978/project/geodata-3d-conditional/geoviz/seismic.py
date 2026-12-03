"""Survey, receiver-line gathers and trace overlays on true physical axes."""

from matplotlib import colormaps, pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .coordinates import sample_edges
from .contracts import DisplaySpec
from .styles import apply_limits


def plot_survey(survey, geometry, style, *, ax=None, condition=None):
    ax = ax if ax is not None else plt.subplots()[1]
    receivers = survey.receiver_xyz_m / 1000
    ax.scatter(*receivers[:, :2].T, s=2, color="#929eaa", alpha=.68, label="Receivers", rasterized=True)
    for label, ids, mark, color in (("Training", survey.train_ids, "^", "#176194"), ("Held-out", survey.heldout_ids, "s", "#bf6029")):
        pos = survey.source_xyz_m[[survey.shot_index(i) for i in ids], :2] / 1000
        ax.scatter(*pos.T, label=label, marker=mark, color=color, s=22)
    if condition is not None:
        i, j = condition.well_xy.T
        ax.scatter(geometry.axes[0][i] / 1000, geometry.axes[1][j] / 1000, s=22, marker="+",
                   color=style["well_color"], label="Wells")
    bounds = np.asarray(geometry.bounds) / 1000
    ax.set(xlabel="X (km)", ylabel="Y (km)", aspect="equal", xlim=bounds[:2], ylim=bounds[2:4])
    ax.legend(fontsize=style["font_pt"], loc="upper left", bbox_to_anchor=(1.01, 1))
    return ax


def display_values(data, display):
    start, stop = display.window_s if display.window_s is not None else (data.time_s[0], data.time_s[-1])
    use = (data.time_s >= start) & (data.time_s <= stop)
    if use.sum() < 2:
        raise ValueError("Display time window excludes all or nearly all actual samples")
    if display.gain != "none":
        raise ValueError("Only the fixed no-gain publication display is implemented")
    return np.where(data.valid[:, None], data.amplitudes[:, use], np.nan), data.time_s[use]


def plot_shot_gather(gather, style, *, display=None, ax=None, annotate_excluded=False):
    ax = ax if ax is not None else plt.subplots()[1]
    display = display if display is not None else DisplaySpec()
    values, time = display_values(gather, display)
    if display.limits is None:
        scale = apply_limits([values], symmetric=True, percentile=display.clip_percentile)
        lo, hi = scale["vmin"], scale["vmax"]
    else:
        lo, hi = display.limits
    cmap = colormaps[style["amplitude_cmap"]].copy()
    cmap.set_bad("#e2e6ea")
    coords = gather.receiver_coordinate_m / 1000
    image = ax.pcolormesh(sample_edges(coords), sample_edges(time), values.T, shading="flat", cmap=cmap,
                         vmin=lo, vmax=hi, rasterized=True)
    ax.set(xlabel=f"Receiver {gather.axis} (km)", ylabel="Time (s)", ylim=(time[-1], time[0]))
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if annotate_excluded and not gather.valid.all():
        ax.plot(coords[~gather.valid], np.full((~gather.valid).sum(), time[0]), "x", markeredgewidth=.7,
                color="#486478", markersize=3, clip_on=False)
    return image


def trace_indices(survey, shot_id, indices, quantiles=(.25, .50, .75)):
    shot_index = survey.shot_index(shot_id)
    valid = indices[survey.valid[shot_index, indices]]
    if not len(valid):
        raise ValueError(f"Shot {shot_id}: the fixed receiver line has no valid traces")
    offsets = np.linalg.norm(survey.receiver_xyz_m[valid, :2] - survey.source_xyz_m[shot_index, :2], axis=1)
    order = np.lexsort((survey.receiver_ids[valid], offsets))
    indices = valid[order[np.rint(np.asarray(quantiles) * (len(valid) - 1)).astype(int)]]
    return list(dict.fromkeys(indices.tolist()))


def plot_trace_comparison(traces, time_s, style, *, ax=None):
    ax = ax if ax is not None else plt.subplots()[1]
    for name, values in traces.items():
        if np.shape(values) != np.shape(time_s):
            raise ValueError(f"Trace {name} does not align with its actual time axis")
        color, line = style["methods"][name]
        ax.plot(time_s, values, label=name, color=color, linestyle=line)
    ax.set(xlabel="Time (s)", ylabel="Amplitude")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    return ax
