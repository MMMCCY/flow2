"""Resolve and verify the frozen Stage25/26 receipts and new run assets."""
import os
from pathlib import Path
import subprocess
import sys

import torch

from guidance.seismic import acoustic_tables_from_config, seismic_operator_from_config
from guidance.seismic_inversion import labels_to_clean_prior_acoustic
from scripts.stage21.common import (PROJECT, REPO, file_hash, read_json, tensor_hash,
                                    verify_tensor, well_mask, write_json)
from scripts.stage21v2.common import check_condition
from scripts.geophysical_frontend.numerics import rock_properties

EXPERIMENTS = PROJECT / "experiments"
OLD = EXPERIMENTS / "stage26_physical_seismic/run_20261019_v1"
STAGE25 = EXPERIMENTS / "stage25_laccolith_shape/run_20261019_v3"
OBS_FREEZE = STAGE25 / "physics/OBSERVATION_FREEZE.json"
RUNS = EXPERIMENTS / "geophysical_frontend_depth_v1"
VISUALIZATION = PROJECT / "visualization_standards/geophysical_inversion_v1"


def run_directory(run_id):
    if not run_id or run_id in (".", "..") or not all(c.isalnum() or c in "_-" for c in run_id):
        raise ValueError("Use a run ID made of letters, digits, underscores or hyphens")
    return RUNS / run_id


def store_tensor(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    value = value.detach().cpu().contiguous()
    torch.save(value, temporary)
    temporary.replace(path)
    record = dict(path=str(path.relative_to(REPO)), file_sha256=file_hash(path),
                  tensor_sha256=tensor_hash(value))
    verify_tensor(record)
    return record


def config_and_receipts():
    freeze = read_json(OLD / "INPUT_FREEZE.json")
    inversion = read_json(OLD / "INVERSION_STATE.json")
    observation = read_json(OBS_FREEZE)
    conditions = read_json(OLD / "CONDITIONS_FROZEN.json")
    if (file_hash(OBS_FREEZE) != freeze["old_observation_freeze_sha256"]
            or file_hash(OLD / "layout.json") != freeze["layout_sha256"]
            or any(freeze[key] != observation["assets"][key] for key in ("observation", "subsurface"))
            or conditions["assets"] != inversion["assets"]):
        raise ValueError("Stage25/26 receipts disagree")
    configs = {}
    for name in ("acoustic_codebook.json", "observation_config.json"):
        path = OLD / "configs" / name
        if not (file_hash(path) == freeze["config_sha256"][name] == observation["config_sha256"][name]):
            raise ValueError(f"Frozen config mismatch: {name}")
        configs[name] = read_json(path)
    return freeze, inversion, configs


def source_inventory():
    paths = [*Path(__file__).parent.glob("*.py"), *VISUALIZATION.glob("*.py"),
             VISUALIZATION / "figure_config.json"]
    paths += [PROJECT / name for name in ("guidance/seismic.py", "guidance/seismic_inversion.py",
                                          "scripts/stage26/common.py", "scripts/stage21/common.py",
                                          "scripts/stage21v2/common.py")]
    return {str(p.relative_to(REPO)): file_hash(p) for p in sorted(paths)}


def git_inventory():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()
    return dict(head=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                status=git("status", "--short", "--branch"))


def isolate_solver():
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).absolute()
        if ("truth" in path.parts or path.name in ("evaluation_registry.json", "GEOMETRY.json")
                or path.suffix == ".ckpt"):
            raise PermissionError(f"Evaluation or model asset in solve process: {path}")
    sys.addaudithook(audit)


def load_inputs(out):
    freeze, inversion, configs = config_and_receipts()
    tables, table_meta = acoustic_tables_from_config(configs["acoustic_codebook.json"], 15)
    operator, _ = seismic_operator_from_config(configs["observation_config.json"])
    operator_meta = operator.metadata()
    cfg = configs["observation_config.json"]
    if cfg["sample_mask"] != "all" or cfg["noise"]["type"] != "none" or cfg["trace_grid"] != "all_xy_columns":
        raise ValueError("This frozen run expects noiseless, full-lateral and full-time observations")
    observed_record = freeze["observation"]
    observation_identity = "frozen_binary"
    if not (REPO / observed_record["path"]).exists():
        recovered = read_json(out / "OBSERVATION_RECOVERY.json")
        observed_record = recovered["observation"]
        observation_identity = ("regenerated_identical" if recovered["matches_frozen_tensor"]
                                else "regenerated_unverified_identity")
    obs = verify_tensor(observed_record)
    rock = verify_tensor(freeze["subsurface"])
    original = check_condition(freeze["original_conditions"])
    values, mask = original["original_values"], original["original_mask"]
    if (not torch.equal(mask, original["mask"]) or not torch.equal(values, original["values"])
            or rock.dtype != torch.bool or not torch.equal(rock, ~(mask & (values == -1)))):
        raise ValueError("Frozen subsurface mask or original conditions disagree")
    if (obs.shape != (1, 1, 64, 64, 400) or obs.dtype != torch.float64 or not torch.isfinite(obs).all()
            or not obs.square().mean() > 0):
        raise ValueError("Frozen observation shape, dtype or values")

    legacy = inversion["assets"]
    bundle = None
    sources = {}
    assets = dict(observed=observed_record, subsurface=freeze["subsurface"],
                  original_values=freeze["original_conditions"]["original_values"],
                  original_mask=freeze["original_conditions"]["original_mask"])

    def historical(key, bundle_key=None, index=None):
        nonlocal bundle
        record = legacy[key]
        if (REPO / record["path"]).exists():
            result = verify_tensor(record)
            assets[key] = record
            sources[key] = record["path"]
            return result
        bundle_record = inversion["numerical_bundle"]
        bundle_path = REPO / bundle_record["path"]
        if bundle_key is None or not bundle_path.exists():
            return None
        if bundle is None:
            if file_hash(bundle_path) != bundle_record["file_sha256"]:
                raise ValueError("Numerical bundle hash mismatch")
            bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        result = bundle[bundle_key]
        if index is not None:
            result = result[index]
        if tensor_hash(result) != record["tensor_sha256"]:
            raise ValueError(f"Bundle tensor mismatch: {key}")
        assets[key] = store_tensor(out / "arrays" / f"{key}.pt", result)
        sources[key] = f"{bundle_record['path']}::{bundle_key}" + (f"[{index}]" if index is not None else "")
        return result

    prior = historical("prior_exact", "prior_exact")
    assigned = rock_properties(values, tables)
    target = torch.cat((assigned["impedance"], assigned["slowness"]), dim=1).double()
    if prior is None:
        prediction = verify_tensor(freeze["A_prediction"])
        prior, _ = labels_to_clean_prior_acoustic(prediction, tables.property_table.double(), rock)
        prior = torch.where(mask, target, prior)
        if tensor_hash(prior) != legacy["prior_exact"]["tensor_sha256"]:
            raise ValueError("Rebuilt A prior does not match the frozen prior")
        assets["prior_exact"] = store_tensor(out / "arrays/prior_exact.pt", prior)
        sources["prior_exact"] = f"{freeze['A_prediction']['path']} via Stage26 prior cleanup and exact overwrite"
    old = historical("updated", "updated")
    for name, acoustic in (("prior_exact", prior), ("updated", old)):
        if acoustic is not None and (acoustic.shape != (1, 2, 64, 64, 64)
                                    or not torch.isfinite(acoustic).all() or (acoustic <= 0).any()
                                    or not torch.equal(acoustic[mask.expand_as(acoustic)], target[mask.expand_as(target)])):
            raise ValueError(f"Invalid acoustic field or exact conditions: {name}")
    if old is not None and not torch.equal(old[:, 1:2], prior[:, 1:2]):
        raise ValueError("Historical update changed frozen A slowness")
    missing = []
    prior_seismic = historical("prior_seismic", "fields", 0)
    old_seismic = historical("updated_seismic", "fields", 1)
    for key, seismic, acoustic in (("prior_seismic", prior_seismic, prior), ("updated_seismic", old_seismic, old)):
        if seismic is None and acoustic is not None:
            with torch.no_grad():
                seismic = operator(acoustic[:, :1], acoustic[:, 1:2], rock)
            assets[key] = store_tensor(out / "arrays" / f"{key}.pt", seismic)
            sources[key] = "Verified saved acoustic field and frozen forward operator"
        if seismic is not None and (seismic.shape != obs.shape or not torch.isfinite(seismic).all()):
            raise ValueError(f"Invalid historical seismic field: {key}")
        if seismic is None:
            missing.append(key)
    if old is None:
        missing.append("updated")
    old_labels = historical("classification_D")
    layout = read_json(OLD / "layout.json")
    well512 = well_mask(layout["levels"]["512"])
    holdout = well_mask(layout["holdout"])
    if (well512 & holdout).any() or len(layout["levels"]["512"]) != 512 or len(layout["holdout"]) != 256:
        raise ValueError("Unexpected frozen well or holdout layout")
    candidate = well512 & rock & ~mask & ~holdout
    occupied = (well512 | holdout)[0, 0, :, 26, 0]
    x = min((i for i in range(64) if not occupied[i]), key=lambda i: (abs(i - 31.5), i))
    assets["well512"] = store_tensor(out / "arrays/well512.pt", well512)
    assets["holdout"] = store_tensor(out / "arrays/holdout.pt", holdout)
    assets["candidate"] = store_tensor(out / "arrays/candidate.pt", candidate)
    return dict(assets=assets, sources=sources, missing=missing, configs=configs, rock=rock,
                values=values, mask=mask, prior=prior, old=old, old_labels=old_labels, observed=obs,
                identity=observation_identity, tables=tables, table_meta=table_meta,
                operator=operator, operator_meta=operator_meta, x=x, candidate=candidate)
