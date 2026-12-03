"""Shared physical velocity planes and unsmoothed original vertical profiles."""

from matplotlib import pyplot as plt
import numpy as np

from .contracts import VolumeData
from .geology import plot_section
from .styles import apply_limits


def plot_velocity_comparison(models, geometry, sections, style, *, support=None, difference=False):
    values = {name: np.where(support, v.values / 1000, np.nan) if support is not None else v.values / 1000
              for name, v in models.items()}
    if any(volume.unit != "m/s" for volume in models.values()):
        raise ValueError("Input velocities must be explicitly identified in m/s")
    limits = apply_limits(values.values(), symmetric=difference)
    fig, axes = plt.subplots(len(sections), len(models), figsize=(style["double_width_mm"] / 25.4, 2.43 * len(sections)),
                             squeeze=False, layout="constrained")
    for row, (axis, index) in enumerate(sections):
        for col, (name, field) in enumerate(values.items()):
            ax = axes[row, col]
            image = plot_section(VolumeData(field, "continuous", "km/s"), geometry, axis, index, style, ax=ax,
                                 cmap=style["difference_cmap"] if difference else style["continuous_cmap"],
                                 vmin=limits["vmin"], vmax=limits["vmax"])
            if support is not None and axis != "Z":
                mask_slice = np.take(support, index, axis="XYZ".index(axis))
                zids = np.flatnonzero(mask_slice.any(axis=0))
                if zids.size:
                    ax.set_ylim(geometry.edges[2][[zids[0], zids[-1] + 1]] / 1000)
            ax.set_title(name)
    fig.colorbar(image, ax=list(axes.ravel()), label="ΔVp (km/s)" if difference else "Vp (km/s)", shrink=.82,
                 pad=.02, extend=limits["extend"])
    return fig, list(axes.ravel()), limits


def plot_velocity_profiles(models, geometry, locations, style, *, support):
    if not locations:
        raise ValueError("At least one registered vertical profile is required")
    cols = min(3, len(locations))
    rows = (len(locations) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(style["double_width_mm"] / 25.4, 2.15 * rows), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    axes = list(axes.ravel())
    limits = apply_limits([np.where(support, volume.values / 1000, np.nan) for volume in models.values()])
    z = geometry.axes[2] / 1000
    for (i, j), ax in zip(locations, axes):
        exists = support[i, j]
        for name, field in models.items():
            color, line = style["methods"][name]
            v = np.where(exists, field.values[i, j] / 1000, np.nan)
            if name == "True":
                ax.step(v, z, where="mid", color=color, linestyle=line, label=name)
            else:
                ax.plot(v, z, color=color, linestyle=line, label=name)
        ax.set(title=f"X {geometry.axes[0][i]/1000:.2f}, Y {geometry.axes[1][j]/1000:.2f} km",
               xlabel="Vp (km/s)", ylabel="Elevation (km)", xlim=(limits["vmin"], limits["vmax"]))
    for ax in axes[len(locations):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.get_layout_engine().set(rect=(0, 0, 1, .9))
    fig.legend(handles, labels, loc="upper center", ncol=len(models), bbox_to_anchor=(.5, .98))
    return fig, axes[:len(locations)], limits
