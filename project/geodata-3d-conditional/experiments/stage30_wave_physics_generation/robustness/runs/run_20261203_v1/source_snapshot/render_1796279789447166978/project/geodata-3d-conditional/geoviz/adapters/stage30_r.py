"""Read-only Stage30-R renderer adapter for sealed numeric arrays."""

from functools import cached_property
from pathlib import Path

import numpy as np

from geoviz.adapters.stage30 import Stage30, sha256
from geoviz.contracts import SurveyData, VolumeData


class Stage30R:
    def __init__(self, run, parent):
        self.root = Path(run).resolve()
        self.parent = Stage30(parent)
        self.assets = {}

    def load(self, relative):
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError(f"Stage30-R asset outside the formal run: {path}")
        digest = sha256(path)
        previous = self.assets.setdefault(relative, digest)
        if previous != digest:
            raise ValueError(f"Stage30-R changed after plotting began: {relative}")
        if path.suffix == ".json":
            import json
            return json.loads(path.read_text(encoding="utf-8"))
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as stored:
                return dict(stored)
        if path.suffix == ".pt":
            import torch
            return {name: value.detach().numpy() if isinstance(value, torch.Tensor) else value
                    for name, value in torch.load(path, weights_only=True, mmap=True, map_location="cpu").items()}
        return path.read_text(encoding="utf-8")

    def sealed(self, record):
        payload = self.load(record["asset"])
        if self.assets[record["asset"]] != record["sha256"]:
            raise ValueError("Modified Stage30-R sealed data")
        return payload

    @cached_property
    def final(self):
        return self.load("evaluation/EVALUATION.json")

    @cached_property
    def r1(self):
        return self.load("R1_SEALED.json")

    @cached_property
    def r2(self):
        return self.load("R2_SEALED.json")

    @cached_property
    def geology(self):
        return self.load("evaluation/R2_geology.npz" if "seeds" in self.r2 else "evaluation/R1_geology.npz")

    def models(self, seed):
        results = {"True": VolumeData(self.geology["truth"], "categorical")}
        for name in ("A", "B30", "R1", "R2"):
            key = f"seed{seed}_{name}_effective_labels"
            if key in self.geology:
                results[name] = VolumeData(self.geology[key], "categorical")
        return results

    @cached_property
    def velocities(self):
        historic = self.parent.velocities()
        current = {"True": historic["True"], "Initial": historic["Initial"], "Old FWI": historic["FWI"],
                   "R1 FWI": VolumeData(self.sealed(self.load("R1/FWI_SEALED.json"))["vp"], "continuous", "m/s")}
        if "seeds" in self.r2:
            current["R2 FWI"] = VolumeData(self.sealed(self.load("R2/FWI_SEALED.json"))["vp"], "continuous", "m/s")
        return current

    def new_survey(self):
        metadata = self.load("R2/public/h_div_3/SURVEY.json")
        data = self.load("R2/public/h_div_3/survey_and_mapping.npz")
        survey = SurveyData(data["source_xyz_m"], data["receiver_xyz_m"], data["receiver_mask"],
                            np.arange(len(data["source_locations"])), np.arange(len(data["receiver_locations"])),
                            tuple(metadata["train_shots"]), tuple(metadata["heldout_shots"]))
        return survey, metadata, data

    def verify_unchanged(self):
        self.parent.confirm_unchanged()
        for relative, digest in self.assets.items():
            if sha256(self.root / relative) != digest:
                raise ValueError(f"Sealed renderer input changed: {relative}")
