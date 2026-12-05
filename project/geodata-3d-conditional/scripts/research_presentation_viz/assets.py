"""Read-only provenance and numeric contracts for the presentation inputs."""

import importlib.metadata as metadata
import subprocess
import sys
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from geoviz.adapters.stage30 import Stage30
from geoviz.export import file_digest, write_json
from scripts.stage30.common import CHECKPOINT, EXPERIMENT, PROJECT, REPO, read_json

PARENT = EXPERIMENT / "runs/run_20261202_v2"
ROBUST = EXPERIMENT / "robustness/runs/run_20261203_v1"
STAGE28 = PROJECT / "experiments/stage28_geophysics_visualization/run_20261204_v1"
CASES = PROJECT / "experiments/full_structuralgeo_benchmark/cases"
COMMITS = ("49d8478", "88c70fe", "d4d3ac2", "70b7110", "ab34a02")
SEEDS = (42, 142)
NEW_SEEDS = (2026, 2027)
STEPS = (0, 4, 8, 12, 16, 24, 32)
WAVE_SHOT = 0
WAVE_INTERVAL = 150
WAVE_STEPS = tuple(range(600, 2701, WAVE_INTERVAL))
REPEAT_TOLERANCE = {"max_abs": 0., "relative_l2": 0.}


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], text=True, capture_output=True, check=False).stdout.strip()


def fields(value):
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {key: fields(v) for key, v in value.items() if isinstance(v, (np.ndarray, torch.Tensor))}
    return {}


def array_contract(name, shape):
    if name in {"source", "endpoint"}:
        return "B, E, X, Y, Z", "Flow embedding units"
    if name.startswith("second_") or name == "snapshots":
        return ("shot, depth, Y, X" if len(shape) == 4 else "time, depth, Y, X"), "Deepwave code units"
    if name in {"source_locations", "receiver_locations", "sources_depth_y_x", "receivers_depth_y_x"}:
        return "point, depth-Y-X", "solver grid index"
    if name.endswith("_xyz_m"):
        return "point, XYZ", "m"
    if name in {"source_xy_indices", "receiver_xy_indices", "boreholes"}:
        return "point, XY", "grid index"
    if name in {"surface_z", "origin_xyz", "spacing_xyz", "xyz_to_m", "spacing_depth_y_x_m"}:
        return ("X, Y" if name == "surface_z" else "coordinate metadata"), "m"
    if name in {"solver_time_s", "time_s", "times_s"}:
        return "time", "s"
    if name == "frequencies_hz":
        return "frequency", "Hz"
    if name in {"vp", "soft_vp", "vp_codebook"}:
        return ("raw class" if len(shape) == 1 else "X, Y, Z"), "m/s"
    if name in {"raw", "effective", "values", "truth"} or name.endswith("_labels"):
        return "X, Y, Z", "raw ID"
    if len(shape) >= 2 and shape[-2:] == [441, 1001]:
        return ("shot, receiver, time" if len(shape) == 3 else "receiver, time"), "Deepwave code units"
    if name == "receiver_mask":
        return "shot, receiver", "boolean"
    if len(shape) == 3 and shape == [64, 64, 64]:
        return "X, Y, Z", "mask or diagnostic field"
    return None, None


def inspect(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            info = {name: fields(archive[name]) for name in archive.files}
    elif path.suffix == ".pt":
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        info = fields(data) if isinstance(data, dict) else {"tensor": fields(data)}
    elif path.suffix == ".npy":
        info = {"array": fields(np.load(path, mmap_mode="r", allow_pickle=False))}
    else:
        return {}
    for name, row in info.items():
        row["axes"], row["unit"] = array_contract(name, row["shape"])
    return info


class Inventory:
    def __init__(self):
        self.rows = {}

    def add(self, path, experiment, expected=None, *, describe=False):
        path = Path(path).resolve()
        key = str(path)
        row = self.rows.setdefault(key, {"path": key, "source_experiment": experiment})
        if not path.is_file():
            row.update(status="MISSING", expected_sha256=expected)
            return row
        if "sha256" not in row:
            row.update(sha256=file_digest(path), bytes=path.stat().st_size)
        if expected is not None:
            row["expected_sha256"] = expected
        row["status"] = ("SAVED_UNVERIFIED" if not row.get("expected_sha256") else
                         "SAVED_VERIFIED" if row["expected_sha256"] == row["sha256"] else "BLOCKED")
        if describe and "fields" not in row:
            try:
                row["fields"] = inspect(path)
            except (ValueError, RuntimeError, OSError) as error:
                row["inspection_error"] = str(error)
        return row

    def checked(self, path, experiment, expected=None):
        row = self.add(path, experiment, expected)
        if row["status"] in {"BLOCKED", "MISSING"}:
            raise ValueError(f"{row['status']} input: {path}")
        return row


def register_seals(inventory):
    def add(root, path, digest=None, describe=False):
        relative = root / path
        return inventory.add(relative, root.name, digest, describe=describe)

    def read(root, path):
        add(root, path)
        f = root / path
        return read_json(f) if f.is_file() else {}

    for root in (PARENT, ROBUST):
        for name in ("REPORT.md", "COMMANDS.md", "PROTOCOL.json", "RUN_STATUS.json", "ENVIRONMENT.json",
                     "figures/FIGURE_MANIFEST.json", "figures/FIGURES.md", "figures/CAPTIONS.md"):
            if (root / name).is_file():
                add(root, name)
    for name in ("demo_final_v1.json", "stage30_r_v1.json"):
        add(EXPERIMENT, "configs/" + name)
    add(PROJECT, "DEVELOPMENT_HANDOFF.md")
    official = read(PARENT, "PROTOCOL.json")
    add(PARENT, "RUN_CONFIG.json", official.get("run_config_sha256"))
    for name, prefix, key in (
        ("manifests/INPUTS_PUBLIC.json", "public/", None),
        ("manifests/OBSERVATIONS_SEALED.json", "", None),
        ("manifests/PRIVATE_GEOMETRY_INVENTORY.json", "", "artifacts"),
        ("VERIFICATION.json", "", "verified_artifacts"),
        ("optional_seed142/SEALED.json", "optional_seed142/", "artifacts"),
    ):
        mapping = read(PARENT, name)
        for item, digest in (mapping.get(key, {}) if key else mapping).items():
            add(PARENT, prefix + item, digest, Path(item).suffix in {".pt", ".npz", ".npy"})
    for root in (PARENT, PARENT / "optional_seed142"):
        a = read(root, "baseline/BASELINE_SEALED.json")
        add(root, "baseline/A.pt", a.get("asset_sha256"), True)
        cp = a.get("model", {}).get("checkpoint", {}).get("checkpoint", {})
        if cp:
            inventory.add(CHECKPOINT, "Stage30 EMA", cp["sha256"])["fields"] = {
                "checkpoint": {"format": "Lightning checkpoint", "weight_policy": "ema",
                               "epoch": a["model"]["checkpoint"]["checkpoint_epoch"]}}
        src = a.get("source", {})
        if "path" in src:
            inventory.add(src["path"], "Stage30 registered source", src["file_sha256"], describe=True)
        g = read(root, "GENERATION_SEALED.json")
        inv = read(root, "INVERSION_SEALED.json")
        for row in g.get("candidates", []):
            rel = f"guided/candidates/{row['name']}.pt"
            add(root, rel, g.get("sha256") if rel == g.get("asset") else None, True)
        if inv:
            add(root, inv["path"], inv["sha256"], True)
        for name in ("evaluation/predictions.npz", "evaluation/heldout_hard_predictions.npz",
                     "evaluation/interface_scores_effective.npz", "evaluation/EVALUATION.json"):
            add(root, name, describe=True)
    for name in ("R0/SEALED.json", "R1_SEALED.json", "R1/FWI_SEALED.json",
                 "R2/OBSERVATION_SEALED.json", "R2_CALIBRATION_SEALED.json", "R2_SEALED.json"):
        def visit(node):
            if isinstance(node, dict):
                if "asset" in node and "sha256" in node:
                    add(ROBUST, node["asset"], node["sha256"], True)
                for value in node.values():
                    visit(value)
            elif isinstance(node, list):
                for value in node:
                    visit(value)

        visit(read(ROBUST, name))
    for glob in ("R1/seed*/*representative.pt", "evaluation/R1*.npz",
                 "R2/public/h_div_3/*", "figures/paper/R07_actual_wavefields.*"):
        for file in sorted(ROBUST.glob(glob)):
            add(ROBUST, file.relative_to(ROBUST), describe=True)
    for root in sorted(CASES.glob("fullgeo_case*")):
        manifest = read(root, "manifest.json")
        add(root, "truth/history.json", manifest.get("saved_file_sha256", {}).get("truth/history.json"))
        add(root, "truth/true_model.pt", manifest.get("saved_file_sha256", {}).get("truth/true_model.pt"), True)
    for relative in ("REPORT.md", "ASSET_AUDIT.json", "MISSING_ASSETS.md", "figures/CAPTIONS.md",
                     "figures/PLOT_MANIFEST.json", "derived/INDEX.json"):
        add(STAGE28, relative)
    stage28_inventory = read(STAGE28, "ASSET_AUDIT.json").get("assets", {})
    for row in stage28_inventory.values():
        if not isinstance(row, dict) or not row.get("path"):
            continue
        path = REPO / row["path"]
        item = inventory.add(path, "Stage28 historical", row.get("expected_file_sha256"),
                             describe=path.suffix in {".pt", ".npz", ".npy"})
        if not path.is_file() and row.get("status"):
            item["recorded_historical_status"] = row["status"]
    def indexed_records(node):
        if not isinstance(node, dict):
            return
        if "path" in node and "file_sha256" in node:
            item = inventory.add(REPO / node["path"], "Stage28 derived", node["file_sha256"], describe=True)
            item["registered_axes"] = node.get("axes")
            item["registered_units"] = node.get("units")
        for child in node.values():
            indexed_records(child)

    indexed_records(read(STAGE28, "derived/INDEX.json"))
    for file in sorted((STAGE28 / "derived").glob("*/*")):
        if file.is_file():
            add(STAGE28, file.relative_to(STAGE28), describe=True)
    for name in ("stage30_viz_run_20261203_v1", "stage30_viz_run_20261203_v2", "stage30_viz_run_20261203_redraw",
                 "stage30_viz_run_20261203_v3"):
        for file in sorted((EXPERIMENT / "visualizations" / name).rglob("*")):
            if file.is_file() and file.suffix in {".md", ".json", ".npz", ".png", ".pdf", ".svg"}:
                inventory.add(file, name, describe=file.suffix == ".npz")
    for path in ("figures/CAPTIONS.md", "figures/PLOT_MANIFEST.json"):
        add(STAGE28, path)
    for file in sorted((STAGE28 / "figures").glob("fig*.*")):
        inventory.add(file, "Stage28 visualization")
    for file in sorted(Path("/home/xmj/mcy/repro_samples/structuralgeo_64").glob("*.pt")):
        inventory.add(file, "Historical local example, tectonic metadata unverified", describe=True)


def audit(out):
    inventory = Inventory()
    register_seals(inventory)
    records = list(inventory.rows.values())
    inventory_plan = [
        {"product": "F02/F05/F06/F08/F09/F10/F11/F12", "status": "DERIVABLE"},
        {"product": "F03 and F04 seeds 2026, 2027", "status": "REQUIRES_INFERENCE"},
        {"product": "F07 Stage30 h", "status": "REQUIRES_FORWARD"},
        {"product": "F07 h/3", "status": "DERIVABLE"},
        {"product": "R2 guided endpoint", "status": "REQUIRES_OPTIMIZATION", "authorized": False},
    ]
    write_json(out / "manifests/ASSET_AUDIT.json", {"assets": records, "plan": inventory_plan})
    command = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, check=False)
    packages = {name: metadata.version(name) for name in
                ("torch", "numpy", "scipy", "matplotlib", "deepwave", "pyvista", "vtk", "Pillow")}
    write_json(out / "manifests/ENVIRONMENT.json", {
        "python": sys.version, "executable": sys.executable, "packages": packages, "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "gpu": command.stdout.strip() or command.stderr.strip(),
        "git_head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "git_status": git("status", "--short"), "git_remote": git("remote", "get-url", "origin"),
        "resolved_commits": {rev: git("rev-parse", "--verify", rev + "^{commit}") for rev in COMMITS},
    })
    write_json(out / "manifests/PROTOCOL.json", {
        "parent": str(PARENT), "robustness": str(ROBUST), "flow_steps": STEPS, "flow_feature_channel": 0,
        "new_seeds": NEW_SEEDS, "coarse_wave_shot": WAVE_SHOT, "coarse_wave_steps": WAVE_STEPS, "receiver_plane_display_target_time_s": 3.2,
        "wave_callback_frequency": WAVE_INTERVAL, "wave_same_operator_repeat_tolerance": REPEAT_TOLERANCE,
        "tolerance_basis": "Exact equality for unchanged operator, CUDA backend, inputs and sampling; "
                           "Flow endpoint and velocity use historical Stage30 RUN_CONFIG acceptance.",
        "gather_line": "X-directed receiver line nearest source Y, ties at lower Y, increasing X",
        "gather_band": "Stage30 F, official DataBands; noisy synthetic observation, no AGC",
    })
    print("Asset audit:", {s: sum(r["status"] == s for r in records) for s in
                          ("SAVED_VERIFIED", "SAVED_UNVERIFIED", "MISSING", "BLOCKED")}, flush=True)


class Data:
    def __init__(self, out):
        self.inventory = Inventory()
        self.audit_path = out / "manifests/ASSET_AUDIT.json"
        self.registry = {x["path"]: x for x in read_json(self.audit_path)["assets"]}
        self.root = PARENT
        self.used = set()
        self.verification = {}

    def record(self, path, experiment):
        path = Path(path).resolve()
        historical = self.registry.get(str(path), {})
        row = self.inventory.checked(path, experiment, historical.get("expected_sha256"))
        if historical.get("sha256") and historical["sha256"] != row["sha256"]:
            raise ValueError(f"Input changed after audit: {path}")
        self.used.add(str(path))
        return row

    def json(self, path, experiment="Stage30"):
        self.record(path, experiment)
        return read_json(path)

    def npz(self, path, experiment="Stage30", keys=None):
        self.record(path, experiment)
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in (archive.files if keys is None else keys)}

    def pt(self, path, experiment="Stage30"):
        self.record(path, experiment)
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(payload, torch.Tensor):
            return payload.numpy()
        return {name: value.numpy() if isinstance(value, torch.Tensor) else value for name, value in payload.items()}

    @cached_property
    def adapter(self):
        return Stage30(self.root)

    @cached_property
    def public(self):
        return self.npz(self.root / "public/conditions.npz")

    @cached_property
    def config(self):
        return self.json(self.root / "RUN_CONFIG.json")

    @cached_property
    def truth(self):
        truth = self.npz(self.root / "private/truth.npz")
        np.testing.assert_array_equal(truth["raw"] >= 0, self.support)
        np.testing.assert_array_equal(truth["raw"][self.known], self.public["values"][self.known])
        np.testing.assert_array_equal(truth["target_roi"], truth["raw"] == truth["target_raw_id"])
        np.testing.assert_array_equal(truth["vp"], self.velocity(truth["raw"]))
        return truth

    @property
    def support(self):
        return self.public["S"]

    @property
    def known(self):
        return self.public["M0"]

    def velocity(self, labels):
        # Float32 table lookup and cover exactly match Flow.hard_velocity.
        table = self.public["vp_codebook"].astype(np.float32)
        np.testing.assert_array_equal(table, np.asarray(self.config["petrophysics"]["raw_class_vp_m_s"], np.float32))
        return np.where(self.support, table[labels.clip(min=0)], np.float32(self.config["petrophysics"]["cover_vp_m_s"]))

    def check_model(self, row, name):
        raw, effective = row["raw"], row["effective"]
        values = self.public["values"]
        for labels in (raw, effective):
            assert labels.shape == self.support.shape and labels.dtype.kind in "iu"
            assert labels.min() >= -1 and labels.max() <= 13
        raw_errors = int(np.count_nonzero(raw[self.known] != values[self.known]))
        effective_errors = int(np.count_nonzero(effective[self.known] != values[self.known]))
        assert raw_errors == effective_errors == 0, f"Original condition violation in {name}"
        np.testing.assert_array_equal(effective >= 0, self.support)
        np.testing.assert_array_equal(row["vp"], self.velocity(effective))
        raw_air = int(np.count_nonzero((raw == -1) & self.support))
        differences = int(np.count_nonzero(raw != effective))
        assert differences == raw_air, f"Unexpected raw/effective disagreement in {name}"
        self.verification[name] = dict(raw_violations=raw_errors, effective_violations=effective_errors,
                                       raw_air_in_S=raw_air, raw_effective_difference=differences,
                                       vp_lookup_exact=True)
        return row

    def root_for(self, seed):
        return self.root / Stage30.base(seed)

    def generation(self, seed):
        return self.json(self.root_for(seed) / "GENERATION_SEALED.json")

    def r1_seal(self, seed):
        return self.json(ROBUST / "R1_SEALED.json", "Stage30-R1")["seeds"][str(seed)]

    def model(self, seed, name):
        root = self.root_for(seed)
        if name == "A":
            self.json(root / "baseline/BASELINE_SEALED.json")
            path = root / "baseline/A.pt"
        elif name.startswith("R1"):
            seal = self.r1_seal(seed)
            rel = seal["asset"] if name == "R1" else next(b["asset"] for b in seal["blocks"] if b["block"] == name)
            return self.check_model(self.pt(ROBUST / rel, "Stage30-R1"), f"{seed}/{name}")
        else:
            seal = self.generation(seed)
            path = root / (seal["asset"] if name == "B30" else f"guided/candidates/{name}.pt")
        return self.check_model(self.pt(path), f"{seed}/{name}")
