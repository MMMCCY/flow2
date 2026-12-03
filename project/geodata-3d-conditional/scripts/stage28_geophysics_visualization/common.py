"""Shared contracts for the Stage28 retrospective evaluation."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from guidance.seismic import hard_labels_to_acoustic
from scripts.stage21.common import PROJECT, REPO, file_hash, save_tensor, write_json

EXPERIMENTS = PROJECT / "experiments"
STAGE25 = EXPERIMENTS / "stage25_laccolith_shape/run_20261019_v3"
STAGE26 = EXPERIMENTS / "stage26_physical_seismic/run_20261019_v1"
SELECTIVE = EXPERIMENTS / "stage28_selective_pseudo_wells/run_20261111_v1"
STRENGTH = EXPERIMENTS / "stage28_strength/run_20261111_v1"
STAGE21 = EXPERIMENTS / "stage21v2_dense_virtual_boreholes/run_20261016_v1"
DESTINATION = EXPERIMENTS / "stage28_geophysics_visualization"
FLOW = ("A", "D0", "D", "Selected", "Prior-same-mask", "Matched-thinning")
PSEUDO = FLOW[1:]
FACTORS = (1.0, 0.5, 2.0)  # order frozen in the stability record
CONTINUOUS = {f: f"Updated x{f}" for f in FACTORS}
FRONTEND = ("Truth", "A prior", CONTINUOUS[0.5], CONTINUOUS[1.0], CONTINUOUS[2.0])
DIRECT = ("DIRECT_PRIOR", "DIRECT_UPDATED")
PROPERTIES = {"Z": "kg m^-2 s^-1", "Vp": "m/s", "rho": "kg/m^3", "log_Z": "ln(Z/Z_ref)"}


def require(predicate, description):
    if not predicate:
        raise ValueError(description)


def name_for_path(name):
    return name.lower().replace(" ", "_").replace(".", "p")


def properties(acoustic):
    z, s = acoustic[0].numpy()
    return {"Z": z, "Vp": 1.0 / s, "rho": z * s, "log_Z": np.log(z)}


def hard_field(labels, table):
    return hard_labels_to_acoustic(labels, table)


def xyz(tensor):
    return tensor.numpy()[0, 0]


def section(values, y):
    return values[:, y, :].T


def safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def record_derived(out, prefix, name, value, units, method, sources):
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(np.ascontiguousarray(value))
    record = save_tensor(out / "derived" / prefix / f"{name_for_path(name)}.pt", value)
    return {**record, "shape": list(value.shape), "dtype": str(value.dtype),
            "units": units, "method": method, "sources": sources}


@dataclass
class Case:
    name: str
    geometry: dict
    table: torch.Tensor
    operator: object
    observed: torch.Tensor | None
    subsurface: torch.Tensor | None
    truth: torch.Tensor | None
    labels: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)
    regions: dict = field(default_factory=dict)
    flags: dict = field(default_factory=dict)
    pseudo: dict = field(default_factory=dict)
    saved_records: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    @property
    def coords(self):
        return tuple(np.linspace(a, b, n) for (a, b), n in
                     zip(self.geometry["bounds"], self.operator.grid_shape))

    @property
    def time(self):
        return np.arange(self.operator.num_time_samples) * self.operator.sample_interval_ms

    @property
    def x(self):
        return self.geometry["center_xy_indices"][0]

    @property
    def y(self):
        return self.geometry["center_xy_indices"][1]
