"""Frozen appearance and adapters to the established repository palette."""

import ast
from collections.abc import Sequence
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
PALETTE_SOURCE = PROJECT / "scripts/stage1/visualize_probability_guidance.py"


def historical_palette():
    for node in ast.parse(PALETTE_SOURCE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "LABEL_COLORS"
                                                 for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("The required Stage1 LABEL_COLORS mapping is unavailable")


def cutaway_keep(shape, fraction):
    source = PALETTE_SOURCE.read_text(encoding="utf-8")
    function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "_cutaway_keep")
    namespace = {"np": np, "Sequence": Sequence}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(PALETTE_SOURCE), "exec"), namespace)
    return namespace["_cutaway_keep"](shape, fraction)


def resolve_style(config):
    available = {item.name for item in font_manager.fontManager.ttflist}
    font = next((name for name in config["font_candidates"] if name in available), None)
    if font is None or config["dpi"] < 300:
        raise ValueError("Paper style requires an available font and at least 300 DPI")
    return {**config, "font": font, "category_colors": {str(k): v for k, v in historical_palette().items()},
            "palette_reference": str(PALETTE_SOURCE.relative_to(PROJECT))}


def plot_context(style):
    return rc_context({
        "font.family": style["font"], "font.size": style["font_pt"], "axes.labelsize": style["font_pt"],
        "axes.titlesize": style["label_pt"], "axes.titleweight": "normal", "text.color": "#242b35",
        "axes.labelcolor": "#242b35", "axes.edgecolor": "#626b75", "xtick.color": "#242b35",
        "ytick.color": "#242b35", "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "xtick.major.size": 2.7, "ytick.major.size": 2.7,
        "lines.linewidth": style["line_width_pt"], "legend.frameon": False,
        "legend.fontsize": style["font_pt"], "pdf.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white", "image.interpolation": "nearest",
    })


def label_cmap(style):
    palette = style["category_colors"]
    colors = ListedColormap([palette[str(label)] for label in range(-1, 14)])
    colors.set_bad("#f4f5f6")
    return colors, BoundaryNorm(np.arange(-1.5, 14.5), colors.N)


def apply_limits(arrays, *, symmetric=False, percentile=100.0):
    finite = [np.asarray(a).ravel() for a in arrays]
    combined = np.concatenate([a[np.isfinite(a)] for a in finite])
    if not combined.size:
        raise ValueError("A shared scale requires at least one finite displayed sample")
    low, high = float(combined.min()), float(combined.max())
    if symmetric:
        bound = max(float(np.percentile(np.abs(combined), percentile)), np.finfo(float).eps)
        limits = (-bound, bound)
    else:
        limits = (low, high) if low != high else (low - 1e-9, high + 1e-9)
    below, above = float((combined < limits[0]).mean()), float((combined > limits[1]).mean())
    extension = "both" if below and above else ("min" if below else ("max" if above else "neither"))
    return {"vmin": limits[0], "vmax": limits[1], "raw_min": low, "raw_max": high,
            "clip_below_fraction": below, "clip_above_fraction": above, "percentile": percentile,
            "finite_samples": int(combined.size), "extend": extension}
