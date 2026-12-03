"""Independent held-out evaluation and fixed original-grid geological measures."""

from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from geoviz.comparison import paired_changes, target_errors, target_geometry
from geoviz.contracts import Geometry
from scripts.stage30.common import NumericalError, device_setup, read_json, read_npz, save_npz, write_json
from scripts.stage30.evaluate import _compare_interfaces, _interface_mask
from scripts.stage30.postprocess import class_scores, csv_file, full_physical
from scripts.stage30.wave import Acoustic, DataBands
from .continue_source import original_states
from .invert import historical_velocity
from .support import checked, load_registered, parent_source


def mean_defined(values):
    finite = [value for value in values if value is not None]
    return float(np.mean(finite)) if finite else None


def difference(a, b):
    return b - a if a is not None and b is not None else None


def relative_improvement(a, b):
    return (a - b) / a if a is not None and b is not None and a > 1e-12 else None


def enough(value, lower):
    return value is not None and value >= lower


def scientific_status(before, after, before_phys, after_phys, cfg, limited=False, r2_requirements=None):
    changes = {k: difference(before.get(k), after.get(k)) for k in ("miou", "truth_miou", "accuracy", "target_iou", "boundary_f1")}
    changes["assd_relative"] = relative_improvement(before.get("assd_m"), after.get("assd_m"))
    changes["heldout_relative"] = relative_improvement(before_phys, after_phys)
    improve = {
        "common_miou": enough(changes["miou"], cfg["common_miou_gain"]),
        "truth_miou": enough(changes["truth_miou"], cfg["truth_miou_gain"]),
        "target_iou": enough(changes["target_iou"], cfg["structure_gain"]),
        "boundary_f1": enough(changes["boundary_f1"], cfg["structure_gain"]),
        "assd": enough(changes["assd_relative"], cfg["assd_relative_gain"]),
        "heldout": enough(changes["heldout_relative"], cfg["heldout_relative_gain"]),
    }
    checks = {
        "classification_gain": improve["common_miou"] or improve["truth_miou"],
        "accuracy_retained": enough(changes["accuracy"], -cfg["accuracy_max_drop"]),
        "structure_gain": improve["target_iou"] or improve["boundary_f1"] or improve["assd"],
        "structure_retained": all(enough(changes[k], -cfg["structure_max_drop"]) for k in ("target_iou", "boundary_f1"))
                               and enough(changes["assd_relative"], -cfg["assd_relative_max_increase"]),
        "heldout_gain": improve["heldout"],
        "conditions_match": before.get("condition_fraction") == after.get("condition_fraction") == 1,
        **(r2_requirements or {}),
    }
    ceiling = enough(before.get("miou"), cfg["ceiling"]) or all(
        enough(before.get(k), cfg["ceiling"]) for k in ("target_iou", "boundary_f1"))
    if limited:
        status = "RESOURCE_LIMITED"
    elif all(checks.values()):
        status = "POSITIVE"
    elif ceiling:
        status = "CEILING_LIMITED"
    elif any(improve.values()):
        status = "MIXED"
    else:
        status = "NEGATIVE"
    return {"status": status, "changes": changes, "checks": checks, "material_improvement": improve, "ceiling": ceiling}


def contacts(labels, support, unknown):
    result = {}
    for axis in range(3):
        l = labels.swapaxes(0, axis)
        s = support.swapaxes(0, axis)
        u = unknown.swapaxes(0, axis)
        active = s[1:] & s[:-1] & (u[1:] | u[:-1]) & (l[1:] >= 0) & (l[:-1] >= 0) & (l[1:] != l[:-1])
        indices = np.argwhere(active)
        lower, upper = l[:-1][active], l[1:][active]
        low, high = np.minimum(lower, upper), np.maximum(lower, upper)
        xyz = indices.astype(np.float64)
        xyz[:, 0] += .5
        xyz[:, [0, axis]] = xyz[:, [axis, 0]]
        for a, b in np.unique(np.stack([low, high], axis=1), axis=0):
            name = f"{a}_{b}"
            result.setdefault(name, []).append(xyz[(low == a) & (high == b)])
    return {key: np.concatenate(parts) for key, parts in result.items()}


def geometry_from(public):
    axes = tuple(public["origin_xyz"][axis] + np.arange(n) * public["spacing_xyz"][axis]
                 for axis, n in enumerate(public["S"].shape))
    return Geometry(axes)


def group_masks(public):
    geometry = geometry_from(public)
    x, y, z = geometry.axes
    unknown = public["S"] & ~public["M0"]
    surface = public["surface_z"]
    fraction = np.divide(surface[..., None] - z, surface[..., None] - z[0],
                         out=np.zeros(unknown.shape), where=surface[..., None] > z[0])
    fraction = np.clip(fraction, 0, 1)
    depth = np.searchsorted([1/3, 2/3], fraction, side="right")
    i, j = np.indices((len(x), len(y)))
    dist = np.hypot((i[..., None] - public["boreholes"][:, 0]) * (x[1] - x[0]),
                    (j[..., None] - public["boreholes"][:, 1]) * (y[1] - y[0])).min(axis=-1)
    bin_id = np.searchsorted(np.asarray([4, 8, 16]) * (z[1] - z[0]), dist, side="right")
    edge = np.ones(unknown.shape, dtype=bool)
    edge[3:-3, 3:-3, 3:-3] = False
    return {**{name: unknown & (depth == ID) for ID, name in enumerate(("shallow", "middle", "deep"))},
            **{name: unknown & (bin_id[..., None] == ID) for ID, name in enumerate(("0–4h", "4–8h", "8–16h", ">=16h"))},
            "edge": unknown & edge, "interior": unknown & ~edge}


def structure_stats(truth_target, model_target):
    common = truth_target["single_interval"] & model_target["single_interval"]
    descriptions = {}
    for key in ("total_thickness_m", "upper_outer_m", "lower_outer_m"):
        delta = model_target[key][common] - truth_target[key][common]
        descriptions[key] = {"common_mae_m": float(np.abs(delta).mean()) if len(delta) else None,
                             "common_median_signed_m": float(np.median(delta)) if len(delta) else None}
    return {"present_columns": int(model_target["present"].sum()),
            "continuous_columns": int(model_target["single_interval"].sum()),
            "missing_columns": int((~model_target["present"]).sum()),
            "multi_segment_columns": int((model_target["segments"] > 1).sum()),
            "common_continuous_columns": int(common.sum()), **descriptions}


def publish_arrays(path, arrays):
    if not path.exists():
        save_npz(path, **arrays)
        return
    with np.load(path, allow_pickle=False) as previous:
        if set(previous.files) != set(arrays):
            raise NumericalError(f"Saved evaluation fields disagree at {path}")
        for name, values in arrays.items():
            np.testing.assert_array_equal(previous[name], values, strict=True)


def geology(run, public, truth_asset, arms, output):
    truth, target = truth_asset["raw"], int(truth_asset["target_raw_id"])
    support, m0 = public["S"], public["M0"]
    unknown = support & ~m0
    true_classes = sorted(np.unique(truth[unknown]).tolist())
    geometric = geometry_from(public)
    measure_sets = group_masks(public)
    linear = public["xyz_to_m"][:3, :3]
    h = float(public["spacing_xyz"][2])
    true_mask, true_cross = _interface_mask(truth, support, unknown)
    true_faces = contacts(truth, support, unknown)
    truth_layer = target_geometry(truth, geometric, target, support=support)
    result, counts, portions, contact_rows = {}, [], [], []
    arrays = {"truth": truth, "S": support, "M0": m0, "U": unknown, "truth_interface": true_mask,
              **{f"truth_target_{key}": value for key, value in truth_layer.items()}}
    result["truth_cross_m0"] = true_cross
    result["truth_classes"] = true_classes
    for name, values in measure_sets.items():
        arrays["stratum_" + name] = values
    for representation in ("raw", "effective"):
        result[representation] = {}
        all_classes = sorted(set(true_classes).union(*(
            set(np.unique(state[representation][unknown]).tolist()) for by_seed in arms.values() for state in by_seed.values()
        )))
        result[representation]["cross_seed_union"] = all_classes
        for seed, by_seed in arms.items():
            candidate_map = {name: np.asarray(state[representation]) for name, state in by_seed.items()}
            common = sorted(set(true_classes).union(*(set(np.unique(a[unknown])) for a in candidate_map.values())))
            common = [int(val) for val in common]
            candidate_faces = {key: contacts(labels, support, unknown) for key, labels in candidate_map.items()}
            common_contacts = sorted(set(true_faces).union(*(set(faces) for faces in candidate_faces.values())))
            paired_results = {}
            result[representation][str(seed)] = {"classes": common, "models": {}, "historical_pairs": paired_results}
            contingency = {}
            for name, labels in candidate_map.items():
                prefix = f"seed{seed}_{name}_{representation}"
                summary, rows = class_scores(truth, labels, unknown, common, target, h ** 3, name, representation)
                contingency[name] = {row["raw_id"]: row["iou"] for row in rows}
                for row in rows:
                    estimated, actual = row["predicted_voxels"], row["truth_voxels"]
                    row.update(seed=seed, precision=row["tp"] / estimated if estimated else None,
                               recall=row["tp"] / actual if actual else None)
                counts.extend(rows)
                # The per-class undefined value is recorded as NA. Fixed-ensemble
                # means assign zero contribution to that class, independent of arm.
                summary["miou"] = sum(row["iou"] or 0. for row in rows if row["raw_id"] in common) / len(common)
                summary["macro_f1"] = sum(row["f1"] or 0. for row in rows if row["raw_id"] in common) / len(common)
                summary["truth_miou"] = mean_defined(row["iou"] for row in rows if row["raw_id"] in true_classes)
                summary["cross_seed_miou"] = sum(row["iou"] or 0. for row in rows if row["raw_id"] in all_classes) / len(all_classes)
                absent_fp = sum(row["fp"] for row in rows if row["raw_id"] not in true_classes)
                boundary, cross = _interface_mask(labels, support, unknown)
                summary.update(_compare_interfaces(np.argwhere(true_mask), np.argwhere(boundary), linear, 2 * h))
                condition = float((labels[m0] == public["values"][m0]).mean())
                if condition != 1.0:
                    raise NumericalError(f"Condition integrity failure at {prefix}")
                layer = target_geometry(labels, geometric, target, support=support)
                components, n_components = ndimage.label(layer["body"], structure=ndimage.generate_binary_structure(3, 1))
                histogram = np.bincount(components.ravel())[1:]
                voxel_count = int(histogram.sum())
                summary.update(condition_fraction=condition, absent_class_fp=absent_fp, absent_class_fraction=absent_fp / unknown.sum(),
                               interface_count=int(boundary.sum()), cross_m0_edges=cross,
                               underground_air_voxels=int(((labels == -1) & support).sum()),
                               target_6_connected_components=n_components,
                               target_nonlargest_fraction=1. - int(histogram.max()) / voxel_count if voxel_count else None,
                               target_structure=structure_stats(truth_layer, layer))
                result[representation][str(seed)]["models"][name] = summary
                faces = candidate_faces[name]
                arrays[prefix+"_labels"] = labels
                arrays[prefix+"_interface"] = boundary
                empty = np.empty((0, 3), dtype=float)
                for key in common_contacts:
                    truth_points, predicted_points = true_faces.get(key, empty), faces.get(key, empty)
                    score = _compare_interfaces(truth_points, predicted_points, linear, 2 * h)
                    contact_rows.append({"seed": seed, "model": name, "representation": representation, "raw_pair": key,
                                         "truth_faces": len(truth_points), "pred_faces": len(predicted_points),
                                         "coverage_truth_face_count_ratio": len(predicted_points) / len(truth_points) if len(truth_points) else None, **score})
                if representation == "effective":
                    for layer_key, value in layer.items():
                        arrays[prefix + "_target_" + layer_key] = value
                    for key, points in faces.items():
                        arrays[prefix + "_contact_" + key] = points @ linear.T + public["xyz_to_m"][:3, 3]
                    arrays[prefix + "_target_error"] = target_errors(truth, labels, unknown, target)
                    for key, mask in measure_sets.items():
                        num = int(mask.sum())
                        if num:
                            portions.append({"seed":seed, "model":name, "stratum":key, "voxels":num,
                                             "correct":int(((labels == truth) & mask).sum()),
                                             "accuracy":float((labels[mask] == truth[mask]).mean())})
            for first, second in (("A", "B30"), ("B30", "R1"), ("R1", "R2")):
                if not (first in candidate_map and second in candidate_map):
                    continue
                pair = sorted(set(int(label) for name in (first, second) for label in np.unique(candidate_map[name][unknown]))
                              .union(true_classes) - {-1})
                paired_results[f"{first}_to_{second}"] = {"classes": pair, **{
                    name: sum(contingency[name][label] or 0. for label in pair) / len(pair) for name in (first, second)}}
                if representation == "effective":
                    arrays[f"seed{seed}_{first}_{second}_changes"] = paired_changes(truth, candidate_map[first], candidate_map[second], unknown)
    for key, points in true_faces.items():
        arrays["truth_contact_" + key] = points @ linear.T + public["xyz_to_m"][:3, 3]
    evaluation = run / "evaluation"
    publish_arrays(evaluation / f"{output}_geology.npz", arrays)
    for key, rows in (("classes", counts), ("contact_pairs", contact_rows), ("strata", portions)):
        path = evaluation / f"{output}_{key}.csv"
        if not path.exists():
            csv_file(path, rows)
    return result


def old_candidates(run, parent):
    arms = {}
    seal = read_json(run / "R1_SEALED.json")
    for seed in (42, 142):
        a, b, _, _ = original_states(parent, seed)
        arms[seed] = {"A": a, "B30": b, "R1": load_registered(seal["seeds"][str(seed)], run)}
    return arms


def archived_records(parent, seed):
    path = parent_source(parent, seed) / "evaluation/predictions.npz"
    result = read_npz(path)
    return {split: {"shots": result[f"{split}_shots"], **{name: result[f"{split}_{name}"]
            for name in ("background", "FWI", "A", "B", "noisy")}} for split in ("train", "heldout")}


def score_records(prediction, observation, background, shots, wave, bands, eps, band="F"):
    mask = wave.mask.detach().cpu()[shots.tolist()]
    if band != "F":
        obj = DataBands(bands.samples, wave.settings["record_dt_s"], {
            "low_band_half_cosine_corners_hz": [.5,1,2.5,3], "full_band_half_cosine_corners_hz": [.5,1,6,8]})
        obj.windows["F"] = bands.windows[band]
    else:
        obj = bands
    total = full_physical(prediction, observation, background, mask, obj, eps)
    total["by_shot"] = [{"shot": int(shot), **full_physical(p[None], o[None], b[None], m[None], obj, eps)}
                        for p, o, b, m, shot in zip(prediction, observation, background, mask, shots, strict=True)]
    return total


@torch.no_grad()
def propagate(wave, vp, shots):
    device = wave.mask.device
    values = torch.as_tensor(vp, device=device, dtype=torch.float32)
    return np.stack([wave.forward(values, int(shot)).cpu().numpy() for shot in shots])


def load_private_verification(run):
    file = run / "private/PRIVATE_INPUTS.json"
    check = read_json(run / "ASSET_MANIFEST.json")
    checked(file, check["private_inventory_sha256"])
    for path, digest in read_json(file)["files"].items():
        checked(Path(path), digest)


def r1_results(run, parent, config):
    load_private_verification(run)
    device = device_setup()
    torch.set_num_threads(4)
    old = read_json(parent / "RUN_CONFIG.json")
    public = read_npz(parent / "public/conditions.npz")
    truth = read_npz(parent / "private/truth.npz")
    arms = old_candidates(run, parent)
    stats = geology(run, public, truth, arms, "R1")
    wave = Acoustic(parent, old, device)
    bands = DataBands(wave.settings["record_count"], wave.settings["record_dt_s"], old["misfit"])
    eps = old["misfit"]["noisy_background_energy_epsilon"]
    fwi_path = run / "R1/FWI_SEALED.json"
    fwi = load_registered(read_json(fwi_path), run) if fwi_path.exists() else {"vp": historical_velocity(parent)}
    initial_vp = read_npz(parent / "public/velocity_background.npz")["vp"]
    eval_vps = {"Initial": initial_vp, "old_F": historical_velocity(parent), "R1_FWI": fwi["vp"]}
    unknown = public["S"] & ~public["M0"]
    rv = {}
    for name, vp in eval_vps.items():
        delta = np.asarray(vp)[unknown].astype(np.float64) - truth["vp"][unknown]
        rv[name] = {"MAE_m_s": float(np.abs(delta).mean()), "RMSE_m_s": float(np.sqrt(np.mean(delta ** 2)))}
    fwi_records = {}
    integrity = read_json(run / "R1_SEALED.json")
    data, decisions, wave_arrays = {}, {}, {}
    for seed, models in arms.items():
        scores = {}
        archive = archived_records(parent, seed)
        for split, records in archive.items():
            shots, obs, bg = (records[k] for k in ("shots", "noisy", "background"))
            scores[split] = {}
            if split not in fwi_records:
                fwi_records[split] = propagate(wave, fwi["vp"], shots)
            for tag, pred in (("Initial", bg), ("old_F", records["FWI"]), ("R1_FWI", fwi_records[split]),
                              ("A", records["A"]), ("B30", records["B"]), ("Observed", obs)):
                wave_arrays[f"seed{seed}_{split}_{tag}"] = pred
                if tag != "Observed":
                    scores[split][tag] = score_records(pred, obs, bg, shots, wave, bands, eps)
            prediction = models["R1"]["train_predictions"].numpy() if split == "train" else propagate(wave, models["R1"]["vp"], shots)
            if split == "train" and models["R1"]["train_shots"] != shots.tolist():
                raise NumericalError("R1 final train predictions do not match sealed IDs")
            wave_arrays[f"seed{seed}_{split}_R1"], wave_arrays[f"{split}_shots"] = prediction, shots
            scores[split]["R1"] = score_records(prediction, obs, bg, shots, wave, bands, eps)
        data[str(seed)] = scores
        metrics = stats["effective"][str(seed)]["models"]
        decisions[str(seed)] = scientific_status(metrics["B30"], metrics["R1"], scores["heldout"]["B30"]["r"],
                                                    scores["heldout"]["R1"]["r"], config["evaluation"],
                                                    limited=integrity["status"] != "COMPLETED")
    publish_arrays(run / "evaluation/R1_predictions.npz", wave_arrays)
    write_json(run / "evaluation/R1.json", {"status": "COMPLETED", "geology": stats, "physical": data, "fwi_errors": rv,
               "scientific_R1": decisions, "shot_forwards_this_evaluation": wave.calls})


def evaluate(run, parent, config, phase):
    if phase == "evaluate_r1":
        return r1_results(run, parent, config)
    r1 = read_json(run / "evaluation/R1.json")
    calibration = read_json(run / "R2_CALIBRATION_SEALED.json")
    r2 = read_json(run / "R2_SEALED.json")
    result = {"status": "COMPLETED", "r1": r1, "r0": read_json(run / "R0/SEALED.json")["status"],
              "r2_calibration": calibration, "r2": {"status": r2["status"]}}
    if "seeds" in r2 or r2.get("reference_evaluation_feasible"):
        from .refine import evaluate_r2
        result["r2"].update(evaluate_r2(run, parent, config, r2))
    write_json(run / "evaluation/EVALUATION.json", result)
