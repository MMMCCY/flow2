"""Verify archive identity and freeze the Stage30-R access boundary."""

from importlib.metadata import version
from inspect import signature
from pathlib import Path
import platform
from shutil import disk_usage
import socket
import subprocess
import sys

import numpy as np
import torch

from scripts.stage30.common import CHECKPOINT, REPO, read_json, read_npz, read_pt, write_json
from .support import AssetError, checked, parent_source, file_sha256, inside


def environment():
    import deepwave
    from deepwave.checkpointing import run_segments

    if version("deepwave") != "0.1.0":
        raise AssetError("Stage30-R requires the original Deepwave 0.1.0 environment")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise AssetError("The original compiled CUDA operator needs exactly one visible GPU")
    properties = torch.cuda.get_device_properties(0)
    gpu_available, gpu_total = torch.cuda.mem_get_info()
    device_line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    return {
        "host": socket.gethostname(), "platform": platform.platform(),
        "python": sys.executable, "python_version": sys.version,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "torch_path": torch.__file__,
        "deepwave": version("deepwave"), "deepwave_path": deepwave.__file__,
        "scalar_signature": str(signature(deepwave.scalar)),
        "segment_signature": str(signature(run_segments)),
        "plan_available": hasattr(deepwave, "plan"), "estimate_memory_available": hasattr(deepwave, "estimate_memory"),
        "gpu": properties.name, "compute_capability": [properties.major, properties.minor],
        "gpu_available_bytes": gpu_available, "gpu_total_bytes": gpu_total, "nvidia_smi": device_line,
        "memory": Path("/proc/meminfo").read_text().splitlines()[:3],
        "disk": {"total_bytes": disk_usage(REPO).total, "free_bytes": disk_usage(REPO).free},
    }


def inventory(parent, run):
    public, private, old_models = {}, {}, {}
    heldout = set()
    for relative, digest in read_json(parent / "manifests/OBSERVATIONS_SEALED.json").items():
        path = checked(inside(parent, relative), digest)
        if "heldout" in path.parts:
            heldout.add(path)
        if "private" in path.parts or path in heldout:
            private[str(path)] = digest
        else:
            public[str(path)] = digest
    for relative, digest in read_json(parent / "manifests/INPUTS_PUBLIC.json").items():
        path = checked(inside(parent, "public/" + relative), digest)
        public[str(path)] = digest
    for seed in (42, 142):
        root = parent_source(parent, seed)
        a = read_json(root / "baseline/BASELINE_SEALED.json")
        b = read_json(root / "GENERATION_SEALED.json")
        left, right = a["model"], b["model"]
        if (left["checkpoint"]["ema_entry_count"], left["checkpoint"]["ema_applied"]) != (411, True):
            raise AssetError("The original EMA overlay has unexpected coverage")
        if any(state[key] != left["before_entries"] for state in (left, right)
               for key in ("before_entries", "after_entries")):
            raise AssetError("Frozen parameter identity differs across archived arms")
        arms = {}
        for name, relative, digest in (("A", "baseline/A.pt", a["asset_sha256"]), ("B30", b["asset"], b["sha256"])):
            path = checked(inside(root, relative), digest)
            state = read_pt(path)
            required = ("source", "endpoint", "raw", "effective", "vp")
            if any(key not in state for key in required):
                raise AssetError(f"Source and endpoint contract incomplete at {path}")
            if any(state[key].shape != (1, 15, 64, 64, 64) or not torch.isfinite(state[key]).all()
                   for key in ("source", "endpoint")):
                raise AssetError(f"Invalid archived source or endpoint at {path}")
            arms[name] = {"path": str(path), "sha256": digest, "fields": {key: list(state[key].shape) for key in required}}
            public[str(path)] = digest
        if a["source"]["seed"] != seed:
            raise AssetError(f"Archived source seed differs for {root}")
        old_models[str(seed)] = {**arms, "model_hash": left["before_hash"], "ema_entries": 411,
                                 "model_hash_entries": len(left["before_entries"]), "chosen": b["chosen"]["name"]}
        prediction = root / "evaluation/predictions.npz"
        prediction_digest = read_json(root / "VERIFICATION.json")["verified_artifacts"].get("evaluation/predictions.npz")             if (root / "VERIFICATION.json").exists() else read_json(root / "SEALED.json")["artifacts"].get("evaluation/predictions.npz")
        if prediction_digest is None:
            prediction_digest = file_sha256(prediction)
        private[str(prediction)] = file_sha256(checked(prediction, prediction_digest))

    archived = read_json(parent / "ENVIRONMENT.json")
    public[str(CHECKPOINT)] = archived["checkpoint"]["sha256"]
    checked(CHECKPOINT, public[str(CHECKPOINT)])
    truth = parent / "private/truth.npz"
    authority = read_json(parent / "manifests/PRIVATE_GEOMETRY_INVENTORY.json")["artifacts"]
    private[str(truth)] = authority["private/truth.npz"]
    checked(truth, private[str(truth)])
    inversion = read_json(parent / "INVERSION_SEALED.json")
    f = checked(inside(parent, inversion["path"]), inversion["sha256"])
    public[str(f)] = inversion["sha256"]
    training = read_npz(parent / "observations/train.npz")
    survey = read_json(parent / "public/survey.json")
    if training["shots"].tolist() != survey["train_shots"] or not np.all(training["denominator"] > 0):
        raise AssetError("Old normalization, shot IDs or training gather identity inconsistent")
    write_json(run / "PUBLIC_INPUTS.json", {"files": public, "training_shots": survey["train_shots"],
               "sealed_full_denominator": float(training["denominator"][1]), "sources": old_models,
               "selected_fwi": str(f)})
    write_json(run / "private/PRIVATE_INPUTS.json", {"files": private})
    records = {}
    protected = [*parent.parent.glob("run_*"), *parent.parent.parent.glob("visualizations/stage30_viz_run_*")]
    for tree in protected:
        if tree.is_dir():
            records[str(tree)] = {str(path.relative_to(tree)): [path.stat().st_size, path.stat().st_mtime_ns]
                                  for path in tree.rglob("*") if path.is_file()}
    write_json(run / "ASSET_MANIFEST.json", {"trees": records, "public": public,
               "private_inventory_sha256": file_sha256(run / "private/PRIVATE_INPUTS.json")})
    return archived


def audit(run, parent):
    info = environment()
    archived = inventory(parent, run)
    if info["torch"] != archived["torch"] or Path(info["deepwave_path"]).resolve() != Path(archived["deepwave_path"]).resolve():
        raise AssetError("Use the archived numerical environment and original binary")
    write_json(run / "ENVIRONMENT.json", info)
    acceptance = parent / "manifests/ACCEPTANCE_REUSE.json"
    previous = read_json(acceptance)
    for relative, digest in previous["source_hashes"].items():
        checked(REPO / relative, digest)
    wheel = Path(archived["wheel_checksum"].split("  ", 1)[1])
    checked(wheel, previous["wheel_sha256"])
    write_json(run / "NECESSARY_CHECKS.json", {
        "status": "ASSETS_AND_ORIGINAL_ENGINE_VERIFIED",
        "same_environment": True, "historical_acceptance_record": str(acceptance),
        "historical_acceptance_sha256": file_sha256(acceptance),
        "verified_source_hashes": previous["source_hashes"], "wheel_sha256": previous["wheel_sha256"],
        "r1_acceptance_record": "R1/NUMERICAL_CHECKS.json",
        "fine_acceptance_record": "R2/NUMERICAL_CHECKS.json",
    })
