"""Read-only adapter for the sealed Stage30 layout."""

from functools import cached_property
import hashlib
import json
from pathlib import Path

import numpy as np

from ..contracts import ConditionData, GatherData, Geometry, SurveyData, VolumeData


def sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_identity(root):
    return {str(p.relative_to(root)): (info.st_size, info.st_mtime_ns, info.st_ino)
            for p in root.rglob("*") if p.is_file() and (info := p.stat())}


class Stage30:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.records = {}
        self.data = {}
        self.expected = {}
        self.initial_tree = tree_identity(self.root)
        for name, key, parent in (
            ("VERIFICATION.json", "verified_artifacts", ""),
            ("manifests/INPUTS_PUBLIC.json", None, "public/"),
            ("manifests/OBSERVATIONS_SEALED.json", None, ""),
            ("manifests/PRIVATE_GEOMETRY_INVENTORY.json", "artifacts", ""),
            ("optional_seed142/SEALED.json", "artifacts", "optional_seed142/"),
        ):
            source = self.load(name)
            hashes = source[key] if key else source
            self.expected.update({parent + filename: digest for filename, digest in hashes.items()})
        for seed in (42, 142):
            base = self.base(seed)
            a = self.load(base + "baseline/BASELINE_SEALED.json")
            b = self.load(base + "GENERATION_SEALED.json")
            inv = self.load(base + "INVERSION_SEALED.json")
            self.expected.update({base + "baseline/A.pt": a["asset_sha256"], base + b["asset"]: b["sha256"],
                                  base + inv["path"]: inv["sha256"]})
        self.expected["optional_fine_grid/fine_shot.npz"] = self.load("optional_fine_grid/SEALED.json")["data_sha256"]
        self.expected["RUN_CONFIG.json"] = self.load("PROTOCOL.json")["run_config_sha256"]
        for key in self.records:
            self._check(key)

    @staticmethod
    def base(seed):
        if seed not in (42, 142):
            raise ValueError(f"Seed {seed} has no Stage30 seal")
        return "" if seed == 42 else "optional_seed142/"

    def _check(self, relative):
        expect = self.expected.get(relative)
        record = self.records[relative]
        if record.get("sha256") and expect and expect != record["sha256"]:
            raise ValueError(f"Historical SHA-256 mismatch for {relative}")
        record["sealed_sha256"] = expect

    def load(self, relative):
        if relative in self.data:
            return self.data[relative]
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Unsafe asset path {relative}")
        if not path.is_file():
            self.records[relative] = {"status": "UNAVAILABLE", "path": str(path), "sealed_sha256": self.expected.get(relative)}
            raise FileNotFoundError(f"Stage30 asset missing: {path}")
        self.records[relative] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path), "status": "AVAILABLE"}
        self._check(relative)
        result = None
        if path.suffix == ".json":
            result = json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                result = {key: archive[key] for key in archive.files}
        elif path.suffix == ".pt":
            import torch
            loaded = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            result = {key: tensor.detach().numpy() if isinstance(tensor, torch.Tensor) else tensor for key, tensor in loaded.items()}
        else:
            result = path.read_text(encoding="utf-8")
        if isinstance(result, dict):
            self.records[relative]["fields"] = {key: {"shape": list(a.shape), "dtype": str(a.dtype)} if isinstance(a, np.ndarray)
                                                else {"type": type(a).__name__} for key, a in result.items()}
        for array in result.values() if isinstance(result, dict) else ():
            if isinstance(array, np.ndarray):
                array.setflags(write=False)
        self.data[relative] = result
        return result

    @cached_property
    def public(self):
        return self.load("public/conditions.npz")

    @cached_property
    def geometry(self):
        a = self.public
        matrix = np.eye(4)
        matrix[:3, 3] = a["origin_xyz"]
        matrix[:3, :3] = np.diag(a["spacing_xyz"])
        np.testing.assert_allclose(a["xyz_to_m"], matrix, atol=1e-9, rtol=0)
        return Geometry.uniform(a["values"].shape, a["origin_xyz"], a["spacing_xyz"])

    @cached_property
    def condition(self):
        a = self.public
        return ConditionData(a["S"], a["M0"], a["values"], a["surface_z"], a["boreholes"])

    @cached_property
    def truth(self):
        a = self.load("private/truth.npz")
        np.testing.assert_array_equal(a["raw"] >= 0, self.condition.support)
        np.testing.assert_array_equal(a["raw"][self.condition.known], self.condition.values[self.condition.known])
        np.testing.assert_array_equal(a["target_roi"], a["raw"] == int(a["target_raw_id"]))
        return a

    @cached_property
    def section_indices(self):
        return dict(zip("XYZ", self.load("RUN_CONFIG.json")["evaluation"]["fixed_section_index_xyz"]))

    @cached_property
    def survey_arrays(self):
        return self.load("public/survey.npz")

    @cached_property
    def sampling(self):
        return self.load("public/survey.json")

    @cached_property
    def survey(self):
        a, s = self.survey_arrays, self.sampling
        h = self.geometry.axes[2][1] - self.geometry.axes[2][0]
        x, y, z = self.geometry.axes
        def coords(prefix):
            ij = a[prefix + "_xy_indices"]
            solver = a[("sources" if prefix == "source" else "receivers") + "_depth_y_x"]
            np.testing.assert_array_equal(solver[:, 1:], ij[:, ::-1] + s["edge_padding"])
            world_z = z[-1] + (s["top_cover"] - solver[:, 0]) * h
            np.testing.assert_allclose(world_z, s["plane_z_m"], atol=1e-7, rtol=0)
            return np.column_stack((x[ij[:, 0]], y[ij[:, 1]], world_z))
        train = tuple(self.load("observations/train.npz")["shots"].tolist())
        held = tuple(self.load("observations/heldout/heldout.npz")["shots"].tolist())
        if train != tuple(s["train_shots"]) or held != tuple(self.load("private/geometry/HOLDOUT.json")["heldout_shots"]):
            raise ValueError("Train/held-out shot order disagrees with its recorded enumeration")
        return SurveyData(coords("source"), coords("receiver"), a["receiver_mask"], np.arange(len(a["source_xy_indices"])),
                          np.arange(len(a["receiver_xy_indices"])), train, held)

    @cached_property
    def time_s(self):
        return np.arange(self.sampling["record_count"]) * self.sampling["record_dt_s"]

    def generation(self, seed):
        return self.load(self.base(seed) + "GENERATION_SEALED.json")

    def evaluation(self, seed):
        return self.load(self.base(seed) + "evaluation/EVALUATION.json")

    def interfaces(self, seed):
        arrays = self.load(self.base(seed) + "evaluation/interface_scores_effective.npz")
        np.testing.assert_array_equal(arrays["S"], self.condition.support)
        np.testing.assert_array_equal(arrays["M0"], self.condition.known)
        np.testing.assert_array_equal(arrays["xyz_to_m"], self.public["xyz_to_m"])
        return arrays

    def inversion(self):
        return self.load("INVERSION_SEALED.json")

    def gradient(self):
        return self.load("inversion/checkpoints/L_step01.pt")["gradient"]

    def fwi_diagnostics(self):
        return self.load("evaluation/FWI_FIXED_BAND_DIAGNOSTICS.json")

    def fine_grid(self):
        return self.load("optional_fine_grid/SEALED.json"), self.load("optional_fine_grid/fine_shot.npz")

    def volumes(self, seed, representation="effective"):
        base = self.base(seed)
        volumes = {"True": self.truth["raw"], "Flow-only": self.load(base + "baseline/A.pt")[representation],
                   "Guided": self.load(base + self.generation(seed)["asset"])[representation]}
        for name in ("Flow-only", "Guided"):
            np.testing.assert_array_equal(volumes[name][self.condition.known], self.condition.values[self.condition.known])
        return {k: VolumeData(v, "categorical", name=k) for k, v in volumes.items()}

    def velocities(self, *, stages=False):
        inv = self.load("INVERSION_SEALED.json")
        initial = self.load("public/velocity_background.npz")["vp"]
        fields = {"True": self.truth["vp"], "Initial": initial, "FWI": self.load(inv["path"])["vp"]}
        if stages:
            fields.update({name: self.load(f"inversion/candidate_{letter}.pt")["vp"] for name, letter in (("Low-band end", "L"), ("Full-band end", "F"))})
        return {k: VolumeData(v, "continuous", "m/s", k) for k, v in fields.items()}

    def predictions(self, seed):
        base = self.base(seed)
        p = self.load(base + "evaluation/predictions.npz")
        generation = self.load(base + self.generation(seed)["asset"])
        held = self.load(base + "evaluation/heldout_hard_predictions.npz")
        common = self.survey
        expected_shape = (len(common.receiver_ids), len(self.time_s))
        for split, ids in (("train", common.train_ids), ("heldout", common.heldout_ids)):
            np.testing.assert_array_equal(p[split + "_shots"], ids)
            official = self.load(f"observations/{'train' if split == 'train' else 'heldout/heldout'}.npz")
            for method, key in (("background", "bg"), ("noisy", "noisy")):
                np.testing.assert_array_equal(p[f"{split}_{method}"], official[key])
            for method in ("noisy", "background", "FWI", "A", "B"):
                if p[f"{split}_{method}"].shape != (len(ids), *expected_shape):
                    raise ValueError(f"Seed {seed} {split} {method}: unexpected shot/receiver/time axes")
        for name in ("A", "B", "FWI"):
            np.testing.assert_array_equal(p[f"heldout_{name}"], held[name])
        np.testing.assert_array_equal(p["train_B"], generation["train_predictions"])
        a = self.load(base + "guided/candidates/A.pt")
        np.testing.assert_array_equal(p["train_A"], a["train_predictions"])
        np.testing.assert_array_equal(a["effective"], self.volumes(seed)["Flow-only"].values)
        if self.load("INVERSION_SEALED.json")["chosen"] != "background":
            np.testing.assert_array_equal(p["train_FWI"], self.load(self.load("INVERSION_SEALED.json")["path"])["train_predictions"])
        return p

    def record(self, seed, split, field, shot_id):
        lookup = self.survey.shot_index(shot_id)
        if field in ("Clean", "Noise"):
            return self.load("private/observations.npz")["clean" if field == "Clean" else "realized_noise"][lookup]
        mapping = {"Observed": "noisy", "Initial": "background", "FWI": "FWI", "Flow-only": "A", "Guided": "B"}
        p = self.load(self.base(seed) + "evaluation/predictions.npz")
        location, = np.flatnonzero(p[f"{split}_shots"] == shot_id)
        return p[f"{split}_{mapping[field]}"][location]

    def gather(self, record, shot_id, axis, indices):
        s = self.survey
        return GatherData(record[indices], self.time_s, s.receiver_xyz_m[indices, "XY".index(axis)],
                          s.valid[s.shot_index(shot_id), indices], shot_id, s.receiver_ids[indices], axis)

    def confirm_unchanged(self):
        if tree_identity(self.root) != self.initial_tree:
            raise ValueError("The historical Stage30 tree changed during redraw")
        for record in self.records.values():
            if record["status"] == "AVAILABLE" and sha256(Path(record["path"])) != record["sha256"]:
                raise ValueError(f"Original redraw source changed: {record['path']}")

    def inventory(self):
        return {"run_path": str(self.root), "axis_order": "XYZ, Z up", "units": {"coordinate": "m", "Vp": "m/s", "scalar": "code units"},
                "support": self.geometry.support, "bounds_m": self.geometry.bounds, "files": self.records}
