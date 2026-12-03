"""Panels for supplied, explicitly sampled physical or generation states."""

from matplotlib import pyplot as plt

from .geology import plot_section, render_geology
from .styles import apply_limits


def plot_snapshots(states, geometry, axis, index, style, *, time_unit="s"):
    """Time-indexed continuous arrays supplied by the caller, under one symmetric scale."""
    if not states or any(state.kind != "continuous" for state in states.values()):
        raise ValueError("Supply real continuous snapshots and their actual times")
    units = set(state.unit for state in states.values())
    if len(units) != 1:
        raise ValueError("All snapshots must use the same physical amplitude unit")
    fig, axes = plt.subplots(1, len(states), squeeze=False, layout="constrained")
    scale = apply_limits([state.values for state in states.values()], symmetric=True)
    for ax, (when, state) in zip(axes[0], states.items()):
        field = plot_section(state, geometry, axis, index, style, ax=ax, cmap=style["difference_cmap"],
                             vmin=scale["vmin"], vmax=scale["vmax"])
        ax.set_title(f"{when:g} {time_unit}")
    fig.colorbar(field, ax=list(axes[0]), label=units.pop())
    return fig, axes[0], scale


def render_trajectory(states, geometry, style, view):
    """Compare supplied discrete states at their known algorithm coordinates."""
    if not states:
        raise ValueError("Supply actual archived states before rendering the trajectory")
    fig, axes = plt.subplots(1, len(states), squeeze=False, layout="constrained")
    poses = []
    for ax, (coordinate, state) in zip(axes[0], states.items()):
        _, pose = render_geology(state, geometry, style, view, ax=ax, outline=True)
        ax.set_title(str(coordinate))
        poses.append(pose)
    return fig, axes[0], poses
