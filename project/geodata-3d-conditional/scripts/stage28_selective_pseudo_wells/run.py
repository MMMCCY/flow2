"""Stage28 selective pseudo-wells, using only sealed Stage26 inputs in preparation."""
import argparse
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from scipy import ndimage

from guidance.seismic_inversion import invert_acoustic_member, parse_inversion_config
from scripts.stage26.common import (
    CHECKPOINT, CHECKPOINT_SHA, EXPECTED_MODEL, OLD, PROJECT, REPO, ROOT,
    check_condition, classify_impedance, file_hash, git_snapshot,
    hard_labels_to_acoustic, json_hash, read_json, save_tensor, setup,
    sources, tensor_hash, utc, verify_tensor, well_mask, write_csv, write_json,
)

ARMS = ("Selected", "Prior-same-mask", "Matched-thinning")
SHAPE = (1, 1, 64, 64, 64)
FAC = (0.5, 2.0)
THRESHOLD = 0.4
THIN_SEED = 26042


def install_guard(out, phase):
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        owned = path == out or out in path.parents
        if writing and (PROJECT / "experiments") in path.parents and not owned:
            raise PermissionError(f"Historical outputs are read-only: {path}")
        if phase in ("prepare", "flow"):
            blocked = {"truth", "evaluation_registry.json", "GEOMETRY.json", "oracle", "diagnostics"}
            if blocked.intersection(path.parts) or OLD / "arms/B" in path.parents or OLD / "arms/C" in path.parents:
                raise PermissionError(f"Evaluation asset denied in {phase}: {path}")
        if phase == "flow" and {"observations", "preprocessing", "evaluation"}.intersection(path.parts):
            raise PermissionError(f"Numerical asset denied in flow: {path}")
        if phase != "flow" and path.suffix == ".ckpt":
            raise PermissionError(f"Checkpoint denied in {phase}")
    sys.addaudithook(audit)


def identity():
    paths = [Path(__file__).resolve()]
    return {**sources(), **{str(p.relative_to(REPO)): file_hash(p) for p in paths}}


def classify_stability(fields, table, unknown, tolerance=THRESHOLD):
    """Keep nearest and runner-up in the same raw-label order as Stage26."""
    code = table[0, 1:].log()
    gap = (code[:, None] - code).abs().fill_diagonal_(float("inf")).min(1).values
    logs = torch.stack([a[0, 0].log() for a in fields])
    distances = (logs[..., None] - code).abs()
    sorted_distances, sorted_labels = distances.sort(dim=-1, stable=True)
    nearest = sorted_labels[..., 0]
    first = sorted_distances[..., 0]
    second = sorted_distances[..., 1]
    nominal = nearest[0]
    local_gap = gap[nominal]
    eps = 8 * torch.finfo(logs.dtype).eps * max(1.0, float(code.abs().max()))
    agreement = (nearest == nominal).all(0)
    unique = ((second - first) > eps).all(0)
    within = (logs - code[nominal]).abs().amax(0) <= tolerance * local_gap
    stable = unknown & agreement & unique & (local_gap > 0) & within & torch.isfinite(logs).all(0)
    return nominal, stable, {
        "nearest": nearest.to(torch.int8), "runner_up": sorted_labels[..., 1].to(torch.int8),
        "min_distance": first.contiguous(), "runner_up_distance": second.contiguous(),
        "distance_gap": (second - first), "agreement": agreement, "unique": unique,
        "within_tolerance": within, "stable_Z": stable,
    }


def support_mask(nominal, stable):
    retained = np.zeros(stable.shape, dtype=bool)
    for c in range(14):
        components, n = ndimage.label((stable & (nominal == c)).numpy())
        keep = np.zeros(n + 1, dtype=bool)
        # A component spans columns iff it has an X or Y face adjacency.
        for axis in (0, 1):
            a, b = np.take(components, range(components.shape[axis] - 1), axis), np.take(
                components, range(1, components.shape[axis]), axis
            )
            keep[np.unique(a[(a > 0) & (a == b)])] = True
        retained |= keep[components]
    return torch.from_numpy(retained)


def matched_thinning(md, ms, vd):
    gen = torch.Generator(device="cpu").manual_seed(THIN_SEED)
    result = torch.zeros_like(md)
    for x, y in ms.any(dim=2).nonzero().tolist():
        for label in torch.unique(vd[x, y, ms[x, y]], sorted=True).tolist():
            candidates = (md[x, y] & (vd[x, y] == label)).nonzero().flatten()
            count = int((ms[x, y] & (vd[x, y] == label)).sum())
            picked = candidates[torch.randperm(len(candidates), generator=gen)[:count]]
            result[x, y, picked] = True
    for label in range(14):
        assert torch.equal((result & (vd == label)).sum(2), (ms & (vd == label)).sum(2))
    return result


def condition(values, mask, labels, extra):
    result = torch.full_like(values, -1, dtype=torch.long)
    result[extra] = labels[extra]
    result[mask] = values[mask].long()
    return result, mask | extra


def smoke():
    table = torch.exp(torch.arange(15, dtype=torch.float64))[None, :]
    z = torch.ones((1, 1, 4, 3, 6), dtype=torch.float64)
    fields = [z.clone() for _ in range(3)]
    unknown = torch.ones((4, 3, 6), dtype=torch.bool)
    for a in fields:
        a[0, 0, 0:2, 0, 1:3] = np.exp(1.2)
        a[0, 0, 3, 2, 1] = np.exp(1.2)
        a[0, 0, 0:2, 0, 3] = np.exp(1.5)
    fields[2][0, 0, 1, 0, 2] = np.exp(1.8)
    nominal, stable, _ = classify_stability(fields, table, unknown)
    supported = support_mask(nominal, stable)
    assert supported[0:2, 0, 1].all()
    assert not supported[3, 2, 1] and not stable[0:2, 0, 3].any()
    assert not stable[1, 0, 2]
    om = torch.zeros_like(z, dtype=torch.bool)
    om[0, 0, 0, 0, -1] = True
    v, m = condition(torch.full_like(z, -1, dtype=torch.long), om, nominal[None, None], supported[None, None])
    assert m[0, 0, 0, 0, -1] and not m[0, 0, 0, 0, 3]
    assert v[0, 0, 0, 0, -1] == v[0, 0, 0, 0, 3] == -1
    assert m[0, 0, 0, 0, 1] and v[0, 0, 0, 0, 1] == 0


def prepare(out):
    install_guard(out, "prepare")
    smoke()
    out.mkdir(parents=True)
    freeze = read_json(ROOT / "INPUT_FREEZE.json")
    inversion = read_json(ROOT / "INVERSION_STATE.json")
    old = read_json(ROOT / "CONDITIONS_FROZEN.json")["conditions"]
    for name, digest in freeze["config_sha256"].items():
        assert file_hash(ROOT / "configs" / name) == digest
    for name in ("guidance/seismic.py", "guidance/seismic_inversion.py"):
        p = PROJECT / name
        assert file_hash(p) == freeze["source_sha256"][str(p.relative_to(REPO))]
    original = check_condition(freeze["original_conditions"])
    d0, d = (check_condition(old[k]) for k in ("D0", "D"))
    mv, m0 = original["values"], original["mask"]
    sub, obs, noise = (verify_tensor(freeze[k]) for k in ("subsurface", "observation", "noise"))
    table, operator = setup()
    prior, updated, v0, vd = (verify_tensor(inversion["assets"][k]) for k in (
        "prior_exact", "updated", "classification_D0", "classification_D"
    ))
    assert obs.shape == (1, 1, 64, 64, 400) and obs.dtype == torch.float64
    assert sub.shape == SHAPE and sub.dtype == torch.bool and torch.equal(sub, ~(m0 & (mv == -1)))
    assert noise.shape == (1, 15, 64, 64, 64) and noise.dtype == torch.float32
    assert prior.shape == updated.shape == (1, 2, 64, 64, 64)
    assert torch.equal(prior[:, 1], updated[:, 1])
    assert torch.equal(v0, classify_impedance(prior, table, sub, mv, m0))
    assert torch.equal(vd, classify_impedance(updated, table, sub, mv, m0))
    md = d["mask"] & ~m0
    assert int(md.sum()) == 26156 and torch.equal(d["mask"], d0["mask"]) and not (md & ~sub).any()
    assert torch.equal(vd[md], d["values"][md]) and torch.equal(v0[md], d0["values"][md])
    held = well_mask(read_json(ROOT / "layout.json")["holdout"])
    assert not (md & held).any()
    config = parse_inversion_config(read_json(ROOT / "configs/inversion_config.json"))
    protocol = {
        "git": git_snapshot(), "source_sha256": identity(), "seed": 42, "steps": 32,
        "checkpoint": CHECKPOINT, "checkpoint_sha256": CHECKPOINT_SHA,
        "expected_model_hash": EXPECTED_MODEL, "noise": freeze["noise"],
        "inputs": {k: file_hash(ROOT / k) for k in (
            "INPUT_FREEZE.json", "INVERSION_STATE.json", "CONDITIONS_FROZEN.json", "layout.json"
        )},
        "inversion_factors": FAC, "nominal_inversion": asdict(config), "stable_log_impedance_gap_fraction": THRESHOLD,
        "spatial_rule": "6-connected, same class, at least two XY columns on full original-unknown subsurface",
        "thinning": "CPU torch.Generator, XYZ order, by (x,y,nominal class)", "thinning_seed": THIN_SEED,
        "axis": "XYZ, Z upward", "raw_subsurface_classes": list(range(14)),
        "evaluation_domains": ["Stage25 E_original_free", "Stage25 E_holdout",
                               "Stage25 fixed cap evaluation box", "U = E_original_free & ~Md", "FULL"],
        "truth_access": False, "max_inversions": 2, "max_new_predictions": 3, "max_new_nfe": 96,
    }
    write_json(out / "PROTOCOL.json", protocol)
    target = hard_labels_to_acoustic(mv, table)
    perturbed = []
    fields = [updated]
    for fac in FAC:
        cfg = replace(config, prior_relative_weight=fac * config.prior_relative_weight,
                      vertical_smoothness_relative_weight=fac * config.vertical_smoothness_relative_weight)
        start = time.monotonic()
        p, upd, _, diag = invert_acoustic_member(
            prior, observed_seismic=obs, subsurface_mask=sub, condition_target=target,
            condition_mask=m0, property_table=table, forward_operator=operator, config=cfg
        )
        elapsed = time.monotonic() - start
        asset = save_tensor(out / "preprocessing" / f"updated_x{fac}.pt", upd)
        perturbed.append(dict(factor=fac, config=asdict(cfg), asset=asset, elapsed_seconds=elapsed, diagnostics=diag))
        write_json(out / "PERTURBATIONS.json", perturbed)
        assert torch.equal(p, prior) and torch.equal(upd[:, 1], prior[:, 1])
        assert torch.equal(upd[m0.expand_as(upd)], target[m0.expand_as(target)])
        fields.append(upd)
    assert all(torch.isfinite(f).all() and (f[:, 0] > 0).all() for f in fields)
    nominal, stable, flags = classify_stability(fields, table, (sub & ~m0)[0, 0])
    assert torch.equal(nominal[(sub & ~m0)[0, 0]], vd[0, 0][(sub & ~m0)[0, 0]])
    spatial = support_mask(nominal, stable)
    ms = md & stable[None, None] & spatial[None, None]
    mt = matched_thinning(md[0, 0], ms[0, 0], vd[0, 0])[None, None]
    flags.update(spatial_support=spatial, Md=md[0, 0], Ms=ms[0, 0], Mt=mt[0, 0])
    flags_asset = {k: save_tensor(out / "preprocessing" / f"{k}.pt", v) for k, v in flags.items()}
    records, aliases = {}, {}
    canonical = {"A": (mv, m0), "D0": (d0["values"], d0["mask"]), "D": (d["values"], d["mask"])}
    for arm, labels, extra in zip(ARMS, (vd, v0, vd), (ms, ms, mt)):
        v, m = condition(mv, m0, labels, extra)
        assert not ((extra & ~md) | (extra & held)).any() and (v[extra] >= 0).all() and (v[extra] <= 13).all()
        records[arm] = {
            "values": save_tensor(out / "conditions" / arm / "values.pt", v),
            "mask": save_tensor(out / "conditions" / arm / "mask.pt", m),
            "original_values": freeze["original_conditions"]["values"],
            "original_mask": freeze["original_conditions"]["mask"],
        }
        check_condition(records[arm])
        alias = next((name for name, (prev_v, prev_m) in canonical.items()
                      if torch.equal(prev_m, m) and torch.equal(prev_v[m], v[m])), None)
        if alias is None:
            canonical[arm] = (v, m)
        else:
            aliases[arm] = alias
    rows = []
    for x, y in md[0, 0].any(2).nonzero().tolist():
        mask = ms[0, 0, x, y].numpy()
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        rows.append(dict(x=x, y=y, candidates=int(md[0, 0, x, y].sum()), retained=int(mask.sum()),
                         segment_lengths=";".join(map(str, edges[1::2] - edges[::2]))))
    write_csv(out / "columns.csv", rows)
    write_json(out / "SELECTION.json", {
        "flags": flags_asset, "columns": len(rows), "candidate_voxels": int(md.sum()),
        "stable_Z_on_Md": int((md & stable[None, None]).sum()), "retained": int(ms.sum()),
        "matched_overlap": int((ms & mt).sum()),
        "matched_overlap_fraction": float((ms & mt).sum() / ms.sum()) if ms.any() else None,
        "changed_labels_on_Ms": int(((v0 != vd) & ms).sum()), "perturbations": perturbed,
    })
    write_json(out / "CONDITIONS_FROZEN.json", {
        "sealed_at_utc": utc(), "protocol_sha256": file_hash(out / "PROTOCOL.json"),
        "condition_record_sha256": json_hash(records), "conditions": records, "aliases": aliases,
        "canonical": [arm for arm in ARMS if arm not in aliases],
    })
    print("PREPARE_COMPLETE", int(md.sum()), int(ms.sum()), aliases, flush=True)


def flow(out):
    install_guard(out, "flow")
    from guidance.dflow import model_state_dict_hashes
    from scripts.stage21.run import initial_noise, sample_native
    import inference_runtime as runtime

    protocol = read_json(out / "PROTOCOL.json")
    seal = read_json(out / "CONDITIONS_FROZEN.json")
    assert file_hash(out / "PROTOCOL.json") == seal["protocol_sha256"]
    assert json_hash(seal["conditions"]) == seal["condition_record_sha256"]
    assert protocol["source_sha256"] == identity()
    assert file_hash(REPO / CHECKPOINT) == CHECKPOINT_SHA
    noise = verify_tensor(protocol["noise"])
    assert torch.equal(noise, initial_noise(42, 15, (64, 64, 64)))
    result = {}
    if seal["canonical"]:
        from model_train_sh_inference_cond import Geo3DStochInterp
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available()
        model, report = runtime.load_model_with_weight_policy(
            Geo3DStochInterp, REPO / CHECKPOINT, map_location="cuda", weight_source="ema"
        )
        assert report["ema_entry_count"] == 411 and report["ema_excluded_frozen_parameters"] == ["embedding.weight"]
        model.requires_grad_(False).eval().float().to("cuda")
        assert noise.shape[1] == model.embedding.embedding_dim
        model_hash, entries = model_state_dict_hashes(model)
        assert model_hash == EXPECTED_MODEL
        write_json(out / "GPU_ENVIRONMENT.json", {
            "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "device": torch.cuda.get_device_name(0),
            "weights": report, "model_hash": model_hash, "precision": "FP32, no TF32/autocast",
        })
        for arm in seal["canonical"]:
            output = out / "predictions" / arm
            output.mkdir(parents=True)
            ts = check_condition(seal["conditions"][arm])
            state = dict(status="running", nfe=0, seed=42, model_hash=model_hash,
                         noise_hash=tensor_hash(noise), conditions=seal["conditions"][arm])
            write_json(output / "receipt.json", state)
            def count(_net, _inputs):
                if state["nfe"] >= 32:
                    raise RuntimeError("32-call budget exceeded")
                state["nfe"] += 1
            hook = model.net.register_forward_pre_hook(count)
            start = time.monotonic()
            try:
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    pred, continuous, trace = sample_native(model, noise.cuda(), ts["values"].cuda(), ts["mask"].cuda(), 32)
                pred_record = save_tensor(output / "prediction.pt", pred)
                del continuous
                assert state["nfe"] == len(trace) == 32
                assert model_state_dict_hashes(model) == (model_hash, entries)
                assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
                assert not ((pred != ts["values"]) & ts["mask"]).any()
                write_json(output / "trace.json", trace)
                state.update(status="completed", elapsed_seconds=time.monotonic() - start, prediction=pred_record)
                result[arm] = state
                print("FLOW_COMPLETE", arm, state["nfe"], state["elapsed_seconds"], flush=True)
            except Exception as exc:
                state.update(status="failed", error=repr(exc))
                raise
            finally:
                hook.remove()
                write_json(output / "receipt.json", state)
    write_json(out / "PREDICTIONS_FROZEN.json", {
        "sealed_at_utc": utc(), "conditions_sha256": file_hash(out / "CONDITIONS_FROZEN.json"),
        "new": result, "aliases": seal["aliases"], "new_predictions": len(result),
        "velocity_evaluations": sum(s["nfe"] for s in result.values()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "flow"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.parent != PROJECT / "experiments/stage28_selective_pseudo_wells":
        raise ValueError("Choose a new Stage28 run directory")
    torch.set_num_threads(4)
    {"prepare": prepare, "flow": flow}[args.phase](out)


if __name__ == "__main__":
    main()
