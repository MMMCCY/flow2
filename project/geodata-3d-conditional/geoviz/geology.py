"""Exact voxel surfaces, shared cameras, and physical raster sections."""

import os
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from .contracts import VolumeData
from .coordinates import section_data, vtk_grid
from .styles import cutaway_keep, label_cmap


def plot_section(volume, geometry, axis, index, style, *, ax=None, **kwargs):
    ax = ax if ax is not None else plt.subplots()[1]
    values, edges, names = section_data(volume, geometry, axis, index)
    if volume.kind == "categorical":
        kwargs["cmap"], kwargs["norm"] = label_cmap(style)
    raster = ax.pcolormesh(*edges, np.ma.masked_invalid(values), shading="flat", rasterized=True, **kwargs)
    ax.set(xlabel=f"{names[0]} (km)", ylabel=f"{'Elevation' if names[1] == 'Z' else names[1]} (km)", aspect="equal")
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    return raster


def visible_surface(volume, geometry, selected):
    """Extract the exposed faces of the complete selected-cell union."""
    if selected.shape != geometry.shape or selected.dtype != np.bool_:
        raise ValueError("The display cell mask must match the XYZ grid")
    grid = vtk_grid(volume, geometry, "value")
    return grid.extract_cells(np.flatnonzero(selected.ravel(order="F"))).extract_surface(algorithm="dataset_surface")


def camera_pose(geometry, view):
    lo, hi = np.asarray(geometry.bounds).reshape(3, 2).T
    center = (lo + hi) / 2
    span = float(np.max(hi - lo))
    return {"position_m": (center + span * np.asarray(view["direction"])).tolist(), "focal_point_m": center.tolist(),
            "view_up": [0, 0, 1], "parallel_projection": True, "parallel_scale_m": span * view["parallel_scale_fraction"],
            "display_bounds_m": list(geometry.bounds), "viewport_px": view["viewport_px"],
            "cut_fraction": view["cut_fraction"], "cut_rule": "remove x >= nX*fraction and y < nY*fraction"}


def _viewer(view):
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
    os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
    mesa_icd = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    if mesa_icd.is_file():
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(mesa_icd)
    import pyvista as pv

    plotter = pv.Plotter(off_screen=True, window_size=tuple(view["viewport_px"]))
    plotter.set_background("white")
    plotter.enable_anti_aliasing("ssaa")
    return pv, plotter


def render_geology(volume, geometry, style, view, *, condition=None, ax=None, cut=False, target=None,
                   known_only=False, outline=False, wells=False, directions=False):
    """Render a fixed-camera physical voxel scene or place it in a panel."""
    volume.validate_geometry(geometry)
    if volume.kind != "categorical":
        raise ValueError("Opaque voxel rendering requires categorical labels")
    if (known_only or wells) and condition is None:
        raise ValueError("An explicit ConditionData is required to show known geology or wells")
    values = condition.values if known_only else volume.values
    selected = values != -1
    if known_only:
        selected &= condition.known & condition.support
    if cut:
        selected &= cutaway_keep(geometry.shape, view["cut_fraction"])
    if target is not None:
        selected &= values == target
    pose = camera_pose(geometry, view)
    pv, plotter = _viewer(view)
    try:
        if selected.any():
            mesh = visible_surface(VolumeData(values, "categorical"), geometry, selected)
            colors = style["category_colors"]
            rgb = np.asarray([[int(colors[str(i)][j:j + 2], 16) for j in (1, 3, 5)] for i in range(-1, 14)], dtype=np.uint8)
            mesh.cell_data["rgb"] = rgb[mesh.cell_data["value"] + 1]
            plotter.add_mesh(mesh, scalars="rgb", rgb=True, ambient=view["ambient"], diffuse=1 - view["ambient"],
                             smooth_shading=False, show_scalar_bar=False, specular=0)
        if outline:
            plotter.add_mesh(pv.Box(bounds=geometry.bounds).outline(), color="#b0b5ba", opacity=.55, line_width=1)
        if wells:
            x, y, _ = geometry.axes
            edges = geometry.edges[2]
            for i, j in condition.well_xy:
                observed = np.flatnonzero(condition.known[i, j] & condition.support[i, j])
                if not observed.size:
                    continue
                segments = np.split(observed, np.flatnonzero(np.diff(observed) > 1) + 1)
                for segment in segments:
                    bottom, top = edges[segment[0]], min(edges[segment[-1] + 1], condition.surface_z_m[i, j])
                    if top > bottom:
                        plotter.add_mesh(pv.Line((x[i], y[j], bottom), (x[i], y[j], top)), color=style["well_color"],
                                         line_width=3, render_lines_as_tubes=True)
        if directions:
            plotter.add_axes(line_width=2, viewport=(0, 0, .17, .19))
        plotter.camera_position = [pose["position_m"], pose["focal_point_m"], pose["view_up"]]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = pose["parallel_scale_m"]
        plotter.show(auto_close=False, interactive=False)
        np.testing.assert_allclose(plotter.camera.position, pose["position_m"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(plotter.camera.focal_point, pose["focal_point_m"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(plotter.camera.parallel_scale, pose["parallel_scale_m"], rtol=0, atol=1e-7)
        if not plotter.camera.parallel_projection:
            raise RuntimeError("VTK changed the frozen orthographic camera")
        image = plotter.screenshot(return_img=True)
        window_type = plotter.render_window.GetClassName()
        capabilities = plotter.render_window.ReportCapabilities()
        renderer = next((s.strip() for s in capabilities.splitlines() if "renderer string" in s), None)
        if not renderer or not any(name in renderer.lower() for name in ("llvmpipe", "softpipe", "swrast")):
            raise RuntimeError(f"Stage30-V requires a software VTK renderer; observed {renderer!r}")
        pose.update(render_window=window_type, renderer=renderer,
                    visible_cells=int(selected.sum()), cut=cut)
    finally:
        plotter.close()
    if not np.any(image[..., :3] < 240) and selected.any():
        raise RuntimeError("VTK returned an empty view for a nonempty voxel selection")
    if ax is not None:
        ax.imshow(image, interpolation="none")
        ax.set_axis_off()
    return image, pose


def class_legend(fig, style, volumes, *, wells=False):
    present = sorted(set.union(*(set(np.unique(v.values).tolist()) for v in volumes)) - {-1})
    entries = [Patch(facecolor=style["category_colors"][str(i)], label=f"Raw {i}") for i in present]
    if wells:
        from matplotlib.lines import Line2D
        entries.append(Line2D([], [], color=style["well_color"], label="Observed wells"))
    if entries:
        fig.legend(handles=entries, loc="lower center", ncol=min(len(entries), 8), fontsize=style["font_pt"])


def render_geology_comparison(volumes, geometry, style, view, *, condition=None):
    fig, axes = plt.subplots(2, len(volumes), figsize=(style["double_width_mm"] / 25.4, 4.7), squeeze=False)
    fig.subplots_adjust(left=.02, right=.98, top=.94, bottom=.13, wspace=.035, hspace=.08)
    metadata = []
    for i, (title, volume) in enumerate(volumes.items()):
        for row in range(2):
            _, scene = render_geology(volume, geometry, style, view, ax=axes[row, i], cut=bool(row), directions=i == row == 0)
            metadata.append({"panel": row * len(volumes) + i, "method": title, **scene})
            if row == 0:
                axes[row, i].set_title(title)
    class_legend(fig, style, volumes.values())
    return fig, list(axes.ravel()), sorted(metadata, key=lambda row: row["panel"])


def render_target_bodies(volumes, geometry, labels, style, view, *, condition=None):
    target = int(labels)
    fig, axes = plt.subplots(1, len(volumes), figsize=(style["double_width_mm"] / 25.4, 2.5), squeeze=False)
    axes = list(axes.ravel())
    fig.subplots_adjust(left=.015, right=.985, top=.91, bottom=.11, wspace=.04)
    views = []
    for ax, (name, volume) in zip(axes, volumes.items()):
        _, meta = render_geology(volume, geometry, style, view, ax=ax, target=target, condition=condition,
                                 wells=condition is not None, outline=True)
        ax.set_title(name)
        views.append({"method": name, "raw_target": target, **meta})
    color = style["category_colors"][str(target)]
    fig.legend(handles=[Patch(facecolor=color, label=f"Raw {target}")], loc="lower center")
    return fig, axes, views
