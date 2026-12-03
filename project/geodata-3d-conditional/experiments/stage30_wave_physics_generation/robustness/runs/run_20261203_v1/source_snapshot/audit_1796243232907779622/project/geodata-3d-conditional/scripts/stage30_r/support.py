"""Immutable public inputs, process roles, and resumable run records."""

import os
from pathlib import Path
import sys
import time

import torch

from scripts.stage30.common import (
    AssetError, CHECKPOINT, NumericalError, ResourceLimit, atomic_write,
    file_sha256, read_json, read_pt, write_json,
)


def parent_source(parent, seed):
    return parent if seed == 42 else parent / "optional_seed142"


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise AssetError(f"Asset escapes its registered directory: {relative}")
    return path


def checked(path, sha):
    if not path.is_file() or file_sha256(path) != sha:
        raise AssetError(f"Missing or changed sealed asset: {path} (expected {sha})")
    return path


def load_registered(seal, run):
    return read_pt(checked(inside(run, seal["asset"]), seal["sha256"]))


def save_state(path, value):
    atomic_write(path, lambda stream: torch.save(value, stream), replace=True)


def json_state(path, value):
    write_json(path, value, replace=True)


def register(path, root):
    return {"asset": str(path.relative_to(root)), "sha256": file_sha256(path)}


def budget_left(run, margin=0):
    return read_json(run / "RESOURCE_PLAN.json")["deadline_epoch_s"] - time.time() - margin


def deadline_check(deadline, estimated=0.0):
    if time.time() + estimated >= deadline:
        raise ResourceLimit("Insufficient time before the frozen deadline")


def resource_event(run, name, **values):
    path = run / "manifests" / "resource_events" / f"{time.time_ns()}_{name}.json"
    write_json(path, {"event": name, "epoch_s": time.time(), **values})


def parent_paths(parent):
    allowed = {parent / "RUN_CONFIG.json"}
    for seed in (42, 142):
        root = parent_source(parent, seed)
        a = root / "baseline/BASELINE_SEALED.json"
        b = root / "GENERATION_SEALED.json"
        allowed.update((a, b, root / "baseline/A.pt", inside(root, read_json(b)["asset"])))
    for name in ("manifests/INPUTS_PUBLIC.json", "manifests/TRAIN_SEALED.json",
                 "public/conditions.npz", "public/survey.npz", "public/survey.json",
                 "public/velocity_background.npz", "observations/train.npz",
                 "INVERSION_SEALED.json"):
        allowed.add(parent / name)
    allowed.add(inside(parent, read_json(parent / "INVERSION_SEALED.json")["path"]))
    return allowed


def optimization_firewall(parent, run, role):
    """Guard registered Python file access. This is not an OS sandbox."""
    allowed = parent_paths(parent)
    allowed_checkpoint = CHECKPOINT.resolve()
    stage_runs = parent.parent
    stage_experiment = stage_runs.parent
    denied = []
    exclusions = {"private", "heldout", "evaluation", "figures", "reports", "R0", "PRIVATE_INPUTS.json"}

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        name = os.fsdecode(args[0])
        if not os.path.isabs(name):
            name = os.path.join(os.getcwd(), name)
        # The vast majority of imports are outside the experiment's data tree.
        if not name.startswith(str(stage_experiment)) and "geodata-3d-conditional" not in name:
            return
        path = Path(name).resolve()
        flags = args[2]
        writing = isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        forbidden_tree = path.is_relative_to(stage_runs) or path.is_relative_to(stage_experiment / "visualizations")
        old_denied = forbidden_tree and (path not in allowed or writing)
        new_denied = path.is_relative_to(run) and bool(exclusions.intersection(path.relative_to(run).parts))
        foreign_artifact = path.suffix == ".ckpt" and path != allowed_checkpoint
        if old_denied or new_denied or foreign_artifact:
            denied.append(str(path))
            raise PermissionError(f"{role} cannot open {path}")

    sys.addaudithook(guard)
    for probe in (parent / "private/truth.npz", parent / "observations/heldout/heldout.npz",
                  run / "evaluation/metrics.json", run / "private/PRIVATE_INPUTS.json"):
        try:
            probe.open("rb")
        except PermissionError:
            continue
        raise NumericalError(f"{role}: firewall failed verification for {probe}")
    write_json(run / "manifests" / f"{role}_READ_POLICY.json", {
        "implementation": "Python audit hook, not OS isolation",
        "parent_allowlist": sorted(str(path) for path in allowed),
        "checkpoint": str(allowed_checkpoint),
        "negative_open_probes": denied,
    }, replace=True)
