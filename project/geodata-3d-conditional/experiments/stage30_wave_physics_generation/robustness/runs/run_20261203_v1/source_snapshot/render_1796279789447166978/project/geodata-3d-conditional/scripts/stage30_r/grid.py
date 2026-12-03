"""Physical nested node grids with conservative dual-cell material mapping."""

from dataclasses import dataclass

import numpy as np
import torch

from scripts.stage30.common import NumericalError
from scripts.stage30.wave import extended_velocity


def dual_weights(count, refine):
    if count < 2 or refine < 1:
        raise ValueError("Dual control volumes require at least two nodes and positive refinement")
    coarse = np.arange(count, dtype=np.float64)
    fine = np.arange((count - 1) * refine + 1, dtype=np.float64) / refine
    fine_left = np.maximum(0.0, fine - .5 / refine)
    fine_right = np.minimum(coarse[-1], fine + .5 / refine)
    first = np.floor(fine_left + .5).astype(np.int64).clip(0, count - 1)
    indices = np.stack((first, np.minimum(first + 1, count - 1)), axis=1)
    coarse_left = np.maximum(0.0, indices - .5)
    coarse_right = np.minimum(coarse[-1], indices + .5)
    overlap = (np.minimum(fine_right[:, None], coarse_right) -
               np.maximum(fine_left[:, None], coarse_left)).clip(min=0.0)
    overlap[indices[:, 0] == indices[:, 1], 1] = 0
    lengths = fine_right - fine_left
    weights = overlap / lengths[:, None]
    np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-14)
    # The weighted fine support integrates each coarse support exactly.
    integrals = np.zeros(count)
    np.add.at(integrals, indices.ravel(), (weights * lengths[:, None]).ravel())
    np.testing.assert_allclose(integrals, np.r_[.5, np.ones(count - 2), .5], rtol=0, atol=1e-12)
    return indices, weights


@dataclass
class Grid:
    refinement: int
    coarse_shape: tuple
    spacing_xyz: tuple
    top: int
    side: int
    bottom: int
    cover: float
    pml_coarse: int
    origin_xyz: tuple
    device: torch.device

    def __post_init__(self):
        nx, ny, nz = self.coarse_shape
        scales = self.refinement
        self.expanded_coarse_shape = (nz + self.top + self.bottom, ny + 2 * self.side, nx + 2 * self.side)
        self.shape = tuple((n - 1) * scales + 1 for n in self.expanded_coarse_shape)
        self.spacing = tuple(x / scales for x in self.spacing_xyz[::-1])
        self.pml = self.pml_coarse * scales
        self.maps = [dual_weights(n, scales) for n in self.expanded_coarse_shape]
        self.tensors = [(torch.as_tensor(indices, device=self.device),
                         torch.as_tensor(weights, device=self.device)) for indices, weights in self.maps]

    @classmethod
    def make(cls, survey, conditions, old, ratio, device):
        return cls(ratio, conditions["S"].shape, tuple(conditions["spacing_xyz"]), survey["top_cover"],
                   survey["edge_padding"], survey["bottom_padding"], old["petrophysics"]["cover_vp_m_s"],
                   survey["pml_width_cells"], tuple(conditions["origin_xyz"]), device)

    def specification(self):
        return {
            "refinement": self.refinement, "axis_order": "depth,Y,X",
            "original_origin_xyz_m": self.origin_xyz, "coarse_nodal_shape_xyz": self.coarse_shape,
            "original_spacing_xyz_m": self.spacing_xyz, "wave_shape_depth_y_x": self.shape,
            "wave_spacing_depth_y_x_m": self.spacing, "pml_cells": self.pml,
            "fine_subject_shape_xyz": [(n - 1) * self.refinement + 1 for n in self.coarse_shape],
            "coarse_extensions_depth_side_bottom": [self.top, self.side, self.bottom],
            "constant_cover_velocity_m_s": self.cover,
            "map": "overlap-volume averaging of coarse clipped Voronoi slowness squared",
        }

    def mapping_arrays(self):
        return {f"{axis}_{key}": value for axis, pair in zip(("depth", "y", "x"), self.maps)
                for key, value in zip(("indices", "weights"), pair)}

    def coarse_to_fine(self, vp):
        coarse = extended_velocity(vp, self.top, self.side, self.bottom, self.cover)
        if self.refinement == 1:
            return coarse
        material = coarse.reciprocal().square()
        for dim, (indices, weights) in enumerate(self.tensors):
            length = len(indices)
            expand = [1, 1, 1]
            expand[dim] = length
            w0, w1 = (weights[:, j].to(material.dtype).reshape(expand) for j in (0, 1))
            material = material.index_select(dim, indices[:, 0]) * w0 + material.index_select(dim, indices[:, 1]) * w1
        return material.rsqrt().contiguous()

    def verify_coordinates(self, coarse, fine):
        coordinates = np.asarray(coarse) * np.asarray(self.spacing) * self.refinement
        mapped = np.asarray(fine) * np.asarray(self.spacing)
        if not np.allclose(mapped, coordinates, rtol=0, atol=1e-10):
            raise NumericalError("Nested-grid world positions differ")
        if np.any(fine < 0) or np.any(fine >= self.shape):
            raise NumericalError("A source or receiver lies outside the extended domain")
