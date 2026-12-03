"""Array-only contracts for publication figures."""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Geometry:
    """Increasing sample centers in XYZ meters, with Z up."""

    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    support: Literal["nodes", "cell_centers"] = "nodes"

    def __post_init__(self):
        axes = tuple(np.asarray(a, dtype=float) for a in self.axes)
        if len(axes) != 3 or any(a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all()
                                 or np.any(np.diff(a) <= 0) for a in axes):
            raise ValueError("Geometry requires three finite, strictly increasing XYZ axes")
        if self.support not in ("nodes", "cell_centers"):
            raise ValueError(f"Unknown sample support: {self.support}")
        object.__setattr__(self, "axes", axes)

    @classmethod
    def uniform(cls, shape, origin, spacing, *, support="nodes"):
        if len(shape) != 3 or len(origin) != 3 or len(spacing) != 3:
            raise ValueError("Shape, origin and spacing must each have three XYZ components")
        return cls(tuple(start + step * np.arange(n) for n, start, step in zip(shape, origin, spacing)), support)

    @property
    def shape(self):
        return tuple(len(a) for a in self.axes)

    @property
    def edges(self):
        def edges(a):
            mid = (a[1:] + a[:-1]) / 2
            if self.support == "nodes":
                return np.r_[a[0], mid, a[-1]]
            return np.r_[2 * a[0] - mid[0], mid, 2 * a[-1] - mid[-1]]
        return tuple(edges(a) for a in self.axes)

    @property
    def bounds(self):
        return tuple(float(v) for edges in self.edges for v in (edges[0], edges[-1]))


@dataclass(frozen=True)
class VolumeData:
    values: np.ndarray
    kind: Literal["categorical", "continuous", "mask"]
    unit: str = ""
    name: str = ""

    def __post_init__(self):
        values = np.asarray(self.values)
        if values.ndim != 3:
            raise ValueError(f"{self.name or 'Volume'} requires shape [X,Y,Z]")
        if self.kind == "categorical" and values.dtype.kind not in "iu":
            raise TypeError("Categorical volumes require integer labels")
        if self.kind == "mask" and values.dtype != np.bool_:
            raise TypeError("Mask volumes require boolean data")
        if self.kind == "continuous" and values.dtype.kind not in "fiu":
            raise TypeError("Continuous volumes require real numeric data")
        if self.kind not in ("categorical", "continuous", "mask"):
            raise ValueError(f"Unknown volume kind: {self.kind}")
        object.__setattr__(self, "values", values)

    def validate_geometry(self, geometry):
        if self.values.shape != geometry.shape:
            raise ValueError(f"{self.name}: shape {self.values.shape} differs from XYZ geometry {geometry.shape}")


@dataclass(frozen=True)
class ConditionData:
    support: np.ndarray
    known: np.ndarray
    values: np.ndarray
    surface_z_m: np.ndarray
    well_xy: np.ndarray

    def __post_init__(self):
        if (self.support.ndim != 3 or self.support.dtype != np.bool_ or self.known.dtype != np.bool_
                or self.known.shape != self.support.shape or self.values.shape != self.support.shape
                or self.values.dtype.kind not in "iu" or self.surface_z_m.shape != self.support.shape[:2]
                or not np.isfinite(self.surface_z_m).all() or self.well_xy.ndim != 2 or self.well_xy.shape[1] != 2
                or self.well_xy.dtype.kind not in "iu" or np.any(self.well_xy < 0)
                or np.any(self.well_xy >= np.asarray(self.support.shape[:2]))):
            raise ValueError("Condition shapes, mask types or well indices are inconsistent")

    @property
    def unknown(self):
        return self.support & ~self.known


@dataclass(frozen=True)
class SurveyData:
    source_xyz_m: np.ndarray
    receiver_xyz_m: np.ndarray
    valid: np.ndarray
    shot_ids: np.ndarray
    receiver_ids: np.ndarray
    train_ids: tuple[int, ...]
    heldout_ids: tuple[int, ...]

    def __post_init__(self):
        for coords, ids in ((self.source_xyz_m, self.shot_ids), (self.receiver_xyz_m, self.receiver_ids)):
            if coords.shape != (len(ids), 3) or not np.isfinite(coords).all() or len(np.unique(ids)) != len(ids):
                raise ValueError("Survey coordinates/IDs must identify unique XYZ source and receiver locations")
        if self.valid.shape != (len(self.shot_ids), len(self.receiver_ids)) or self.valid.dtype != np.bool_:
            raise ValueError("Survey mask must have shape [shot,receiver] and boolean dtype")
        if (set(self.train_ids) & set(self.heldout_ids) or set(self.train_ids) | set(self.heldout_ids) != set(self.shot_ids)
                or len(self.train_ids) + len(self.heldout_ids) != len(self.shot_ids)):
            raise ValueError("Training and held-out shot IDs must partition the survey")

    def shot_index(self, shot_id):
        found = np.flatnonzero(self.shot_ids == shot_id)
        if len(found) != 1:
            raise KeyError(f"Unknown shot ID {shot_id}")
        return int(found[0])

    def line(self, shot_id, axis):
        """Select the closest orthogonal receiver line, breaking ties at lower coordinates."""
        if axis not in ("X", "Y"):
            raise ValueError("Gather line must run along X or Y")
        along = "XY".index(axis)
        fixed = 1 - along
        source = self.source_xyz_m[self.shot_index(shot_id)]
        levels = np.unique(self.receiver_xyz_m[:, fixed])
        distance = np.abs(levels - source[fixed])
        nearest = levels[np.flatnonzero(np.isclose(distance, distance.min(), rtol=0, atol=1e-9))[0]]
        selected = np.flatnonzero(self.receiver_xyz_m[:, fixed] == nearest)
        return selected[np.argsort(self.receiver_xyz_m[selected, along], kind="stable")]


@dataclass(frozen=True)
class GatherData:
    amplitudes: np.ndarray
    time_s: np.ndarray
    receiver_coordinate_m: np.ndarray
    valid: np.ndarray
    shot_id: int
    receiver_ids: np.ndarray
    axis: str
    unit: str = "code units"

    def __post_init__(self):
        if (self.time_s.ndim != 1 or self.receiver_coordinate_m.ndim != 1 or len(self.time_s) < 2
                or len(self.receiver_coordinate_m) < 2 or not np.isfinite(self.time_s).all()
                or not np.isfinite(self.receiver_coordinate_m).all() or np.any(np.diff(self.time_s) <= 0)
                or np.any(np.diff(self.receiver_coordinate_m) <= 0)
                or self.amplitudes.shape != (len(self.receiver_ids), len(self.time_s))
                or self.valid.dtype != np.bool_ or self.valid.shape != self.receiver_coordinate_m.shape
                or not np.isfinite(self.amplitudes[self.valid]).all() or len(self.receiver_ids) != len(self.valid)):
            raise ValueError("Gather arrays must align [receiver,time] with increasing physical coordinates and valid mask")


@dataclass(frozen=True)
class DisplaySpec:
    limits: tuple[float, float] | None = None
    clip_percentile: float = 99.5
    window_s: tuple[float, float] | None = None
    gain: Literal["none"] = "none"


@dataclass(frozen=True)
class FigureSpec:
    id: str
    family: str
    title_en: str
    caption_zh: str
    caption_en: str
    optional: bool = False
