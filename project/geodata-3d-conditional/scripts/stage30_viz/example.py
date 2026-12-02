"""Small array-only example. Synthetic fixtures are never Stage30 figure inputs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import yaml

from geoviz import Geometry, VolumeData, export_figure, plot_section
from geoviz.styles import PROJECT, plot_context, resolve_style


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    style = resolve_style(yaml.safe_load((PROJECT/"geoviz/presets/paper_v1.yaml").read_text()))
    g = Geometry.uniform((4, 5, 6), (0, 10, -31), (11, 13, 7))
    labels = np.zeros(g.shape, dtype=np.int8)
    labels[..., 3:5] = 2
    labels[..., 5] = -1
    with plot_context(style):
        figure, ax = plt.subplots(figsize=(style["single_width_mm"] / 25.4, 2.5), layout="constrained")
        plot_section(VolumeData(labels, "categorical"), g, "Y", 2, style, ax=ax)
        export_figure(figure, args.output, style, {"fixture": "independent API example"})


if __name__ == "__main__":
    main()
