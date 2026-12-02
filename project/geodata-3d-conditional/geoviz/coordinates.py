"""Physical grid conversions shared by Matplotlib and VTK."""

import numpy as np


def section_data(volume, geometry, axis, index):
    volume.validate_geometry(geometry)
    if axis not in "XYZ" or len(axis) != 1:
        raise ValueError(f"Unknown section axis {axis!r}")
    axis_number = "XYZ".index(axis)
    if not 0 <= index < geometry.shape[axis_number]:
        raise IndexError(f"Section {axis} index {index} is outside the physical grid")
    edges = [e / 1000 for i, e in enumerate(geometry.edges) if i != axis_number]
    other_axes = [name for name in "XYZ" if name != axis]
    return np.take(volume.values, index, axis=axis_number).T, edges, other_axes


def vtk_grid(volume, geometry, name=None):
    """Put nodal continuous values on points and exact voxel categories on cells."""
    import pyvista as pv

    volume.validate_geometry(geometry)
    on_points = geometry.support == "nodes" and volume.kind == "continuous"
    coordinate_arrays = geometry.axes if on_points else geometry.edges
    grid = pv.RectilinearGrid(*coordinate_arrays)
    attribute = grid.point_data if on_points else grid.cell_data
    key = name or volume.name or "values"
    attribute[key] = volume.values.ravel(order="F")
    grid.field_data["coordinate_unit"] = ["m"]
    grid.field_data["axis_order"] = ["XYZ, Z up"]
    grid.field_data["sample_support"] = [geometry.support]
    grid.field_data["value_unit"] = [volume.unit or "dimensionless"]
    return grid


def sample_edges(centers):
    centered = (centers[1:] + centers[:-1]) / 2
    return np.r_[2 * centers[0] - centered[0], centered, 2 * centers[-1] - centered[-1]]
