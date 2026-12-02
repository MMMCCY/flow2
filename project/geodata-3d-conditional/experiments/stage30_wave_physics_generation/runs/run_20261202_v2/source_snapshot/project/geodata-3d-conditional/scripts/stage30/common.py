"""Stage30 paths, immutable artifacts, and phase inputs."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from inference_runtime import file_sha256


PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT.parents[1]
EXPERIMENT = PROJECT / "experiments/stage30_wave_physics_generation"
PROFILE = "demo_final_v1"
CHECKPOINT = PROJECT / "demo_model/conditional-weights.ckpt"
SOURCE42 = PROJECT / "experiments/stage25_laccolith_shape/run_20261019_v3/source/seed42.pt"


class AssetError(RuntimeError):
    pass


class NumericalError(RuntimeError):
    pass


class ResourceLimit(RuntimeError):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, writer, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            if replace:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data, *, replace=False):
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda stream: stream.write(content.encode()), replace=replace)


def save_npz(path, **data):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **data))


def read_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def save_pt(path, data):
    atomic_write(path, lambda stream: torch.save(data, stream))


def read_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def assets(root, paths):
    return {str(path.relative_to(root)): file_sha256(path) for path in paths}


def inputs(run, role):
    """Verify the exact registry keys needed by this inference process."""
    registry = read_json(run / "manifests/INPUTS_PUBLIC.json")
    allowed = {"conditions.npz", "velocity_background.npz", "survey.npz", "survey.json"}
    if set(registry) != allowed:
        raise AssetError("Unexpected fields in the public registry")
    names = ["conditions.npz"] if role == "baseline" else sorted(allowed)
    for name in names:
        if file_sha256(run / "public" / name) != registry[name]:
            raise AssetError(f"Public input hash mismatch: {name}")
    if role != "baseline":
        train = read_json(run / "manifests/TRAIN_SEALED.json")
        if set(train) != {"train.npz"} or file_sha256(run / "observations/train.npz") != train["train.npz"]:
            raise AssetError("Training observation seal mismatch")
    return read_npz(run / "public/conditions.npz")


def inference_firewall(run, phase):
    forbidden_parts = {"private", "evaluation", "figures"}
    if phase == "baseline":
        forbidden_parts |= {"observations", "inversion", "guided"}
    if phase in {"invert", "generate"}:
        forbidden_parts.add("heldout")
    if phase == "generate":
        forbidden_parts.add("inversion")

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(run) and forbidden_parts & set(path.relative_to(run).parts):
            raise PermissionError(f"{phase} cannot read or write {path.relative_to(run)}")

    sys.addaudithook(guard)


def device_setup():
    if not torch.cuda.is_available():
        raise AssetError("Stage30 requires native CUDA on the target host")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.device("cuda:0")


def time_left(run, reserve=0):
    return read_json(run / "RESOURCE_BUDGET.json")["deadline_epoch_s"] - time.time() - reserve


def update_resource_plan(run, record):
    file = run / "RESOURCE_PLAN.json"
    existing = read_json(file) if file.exists() else []
    write_json(file, [*existing, {"epoch_s": time.time(), **record}], replace=True)
