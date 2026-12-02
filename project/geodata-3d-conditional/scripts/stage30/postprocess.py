"""Read sealed outputs for Stage30 evaluation, figure rendering, and delivery."""

import csv
import math
import time

import numpy as np
import torch

from .common import (
    REPO, AssetError, NumericalError, atomic_write, device_setup, file_sha256,
    read_json, read_npz, read_pt, save_npz, write_json,
)
from .evaluate import evaluate_boundaries
from .flow import baseline_state
from .wave import Acoustic, DataBands


def csv_file(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))

    def encode(stream):
        from io import StringIO
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.write(buffer.getvalue().encode())

    atomic_write(path, encode)


def class_scores(truth, prediction, unknown, classes, selected, voxel_volume, model, representation):
    actual, estimated = truth[unknown], prediction[unknown]
    per_class = []
    for label in range(-1, 14):
        hit, declared = actual == label, estimated == label
        intersection = int((hit & declared).sum())
        targets, predicted = int(hit.sum()), int(declared.sum())
        union = targets + predicted - intersection
        per_class.append(dict(model=model, representation=representation, raw_id=label, tp=intersection,
                              truth_voxels=targets, predicted_voxels=predicted, fp=predicted - intersection,
                              fn=targets - intersection, iou=intersection / union if union else None,
                              f1=2 * intersection / (targets + predicted) if targets + predicted else None))
    used = [row for row in per_class if row["raw_id"] in classes]
    target = per_class[selected + 1]
    target_counts = {"target_truth_voxels": target["truth_voxels"], "target_predicted_voxels": target["predicted_voxels"],
                     "target_true_positive_voxels": target["tp"], "target_false_positive_voxels": target["fp"],
                     "target_false_negative_voxels": target["fn"]}
    summary = {
        "accuracy": float((actual == estimated).mean()), "u_voxels": int(actual.size),
        "miou": float(np.mean([(row["iou"] or 0.0) for row in used])),
        "macro_f1": float(np.mean([(row["f1"] or 0.0) for row in used])),
        "target_iou": target["iou"], **target_counts,
        "target_truth_volume_m3": target["truth_voxels"] * voxel_volume,
        "target_predicted_volume_m3": target["predicted_voxels"] * voxel_volume,
    }
    return summary, per_class


def full_physical(pred, obs, bg, mask, bands, eps):
    prediction, observed, background = (torch.as_tensor(a, dtype=torch.float64) for a in (pred, obs, bg))
    residual = prediction - observed
    raw_error = float((residual * mask[..., None]).square().sum())
    raw_data = float((observed * mask[..., None]).square().sum())
    band_error = float(bands.energy(residual, mask, "F"))
    band_bg = float(bands.energy(observed - background, mask, "F"))
    count = int(mask.sum()) * prediction.shape[-1]
    return dict(r=math.sqrt(band_error / band_bg) if band_bg > eps else None,
                band_error_energy=band_error, band_background_energy=band_bg,
                raw_relative_l2=math.sqrt(raw_error / raw_data) if raw_data > eps else None,
                raw_residual_rms=math.sqrt(raw_error / count), valid_samples=count)


def snr_rows(clean, noisy, bg, a, mask, shot_ids, name, bands, eps):
    clean, noisy, bg, a = (torch.as_tensor(values, dtype=torch.float64) for values in (clean, noisy, bg, a))
    noise = noisy - clean
    rows = []
    for indices in [list(range(len(shot_ids))), *[[i] for i in range(len(shot_ids))]]:
        ms = mask[indices]
        count = int(ms.sum()) * clean.shape[-1]
        row = dict(set=name, shot="all" if len(indices) > 1 else shot_ids[indices[0]], valid_samples=count,
                   injected_noise_rms=float((noise[indices] * ms[..., None]).square().sum().div(count).sqrt()))
        for band in ("L", "F"):
            prefix = "low" if band == "L" else "full"
            snr_signal = float(bands.energy(clean[indices] - bg[indices], ms, band))
            snr_noise = float(bands.energy(noise[indices], ms, band))
            row.update({f"{prefix}_signal_energy": snr_signal, f"{prefix}_noise_energy": snr_noise,
                        f"{prefix}_filtered_noise_rms": math.sqrt(snr_noise / count),
                        f"{prefix}_snr_db": 10 * math.log10(snr_signal / snr_noise) if snr_signal > eps and snr_noise > eps else None})
        base_energy = float(bands.energy(a[indices] - clean[indices], ms, "F"))
        row.update(baseline_difference_energy=base_energy,
                   r_baseline_signal=math.sqrt(base_energy / row["full_noise_energy"]) if row["full_noise_energy"] > eps else None)
        rows.append(row)
    return rows


def delta(a, b):
    return b - a if a is not None and b is not None else None


def greater(value, threshold):
    return value is not None and value >= threshold


def final_status(a, b, guided, config, eps):
    geology = {key: delta(a[key], b[key]) for key in ("miou", "target_iou", "boundary_f1")}
    train = a["train"]["r"], b["train"]["r"]
    held = a["heldout"]["r"], b["heldout"]["r"]
    heldout_gain = ((held[0] - held[1]) / held[0]) if held[0] is not None and held[0] > eps and held[1] is not None else None
    pos = config["evaluation"]["positive"]
    min_gain = pos["one_of_target_iou_or_boundary_f1_absolute_gain_min"]
    max_drop = pos["other_target_iou_or_boundary_f1_max_absolute_drop"]
    iou, boundary = geology["target_iou"], geology["boundary_f1"]
    checks = {
        "miou_gain": greater(geology["miou"], pos["miou_absolute_gain_min"]),
        "paired_target_or_boundary_gain": ((greater(iou, min_gain) and greater(boundary, -max_drop)) or
                                          (greater(boundary, min_gain) and greater(iou, -max_drop))),
        "train_hard_error_decreased": train[0] is not None and train[1] is not None and train[1] < train[0],
        "heldout_hard_error_decreased": greater(heldout_gain, pos["heldout_hard_relative_error_decrease_min"]),
        "conditions_complete": a["condition_fraction"] == 1 and b["condition_fraction"] == 1,
        "frozen_weights": guided["model"]["before_entries"] == guided["model"]["after_entries"],
    }
    mixed = config["confirmed_decisions"]["final_status"]["mixed_any_of"]
    material = {key: greater(value, mixed[f"{key}_absolute_gain_min"]) for key, value in geology.items()}
    material["heldout"] = greater(heldout_gain, mixed["heldout_hard_relative_error_decrease_min"])
    ceiling = config["evaluation"]["ceiling"]
    ceilings = (a["miou"] >= ceiling["miou_min"] or all(greater(a[key], ceiling["both_target_iou_and_boundary_f1_min"])
                                                        for key in ("target_iou", "boundary_f1")))
    if not checks["conditions_complete"] or not checks["frozen_weights"]:
        status = "FAILED_NUMERICS"
    elif guided["resource_partial"]:
        status = "PARTIAL_RESOURCE_LIMIT"
    elif all(checks.values()):
        status = "COMPLETED_POSITIVE"
    elif ceilings:
        status = "CEILING_LIMITED"
    elif any(material.values()) and not guided["baseline_fallback"]:
        status = "COMPLETED_MIXED"
    else:
        status = "COMPLETED_NEGATIVE"
    return dict(status=status, positive_checks=checks, meaningful_improvement=material,
                geology_gains=geology, heldout_relative_gain=heldout_gain,
                train_r_difference=delta(train[0], train[1]), ceiling=ceilings)


def evaluate(run, config):
    started = time.monotonic()
    device = device_setup()
    folder = run / "evaluation"
    guided = read_json(run / "GENERATION_SEALED.json")
    inversion = read_json(run / "INVERSION_SEALED.json")
    if file_sha256(run / guided["asset"]) != guided["sha256"] or file_sha256(run / inversion["path"]) != inversion["sha256"]:
        raise AssetError("A sealed candidate is missing or has changed")
    for relative, digest in read_json(run / "manifests/OBSERVATIONS_SEALED.json").items():
        if file_sha256(run / relative) != digest:
            raise AssetError(f"Observation seal differs: {relative}")
    truth = read_npz(run / "private/truth.npz")
    public = read_npz(run / "public/conditions.npz")
    train = read_npz(run / "observations/train.npz")
    hold = read_npz(run / "observations/heldout/heldout.npz")
    a0, base = baseline_state(run)
    a = read_pt(run / "guided/candidates/A.pt")
    b = read_pt(run / guided["asset"])
    if not torch.equal(a["effective"], a0["effective"]) or not torch.equal(a["source"], a0["source"]):
        raise NumericalError("The full baseline score separated from the sealed A field")
    if base["model"]["before_entries"] != guided["model"]["after_entries"]:
        raise NumericalError("Baseline and selection do not use identical weights")
    s, m0 = public["S"], public["M0"]
    unknown = s & ~m0
    target = int(truth["target_raw_id"])
    classes = sorted(set.union(*(set(np.unique(array[unknown]).tolist()) for array in
                              (truth["raw"], a["effective"].numpy(), b["effective"].numpy()))) - {-1})
    class_rows, results = [], {}
    voxel_volume = float(np.prod(public["spacing_xyz"]))
    for arm in ("raw", "effective"):
        path = folder / f"interface_scores_{arm}.npz"
        if path.exists():
            import json
            with np.load(path, allow_pickle=False) as registered:
                boundary = json.loads(registered["metadata_json"].item())
        else:
            boundary = evaluate_boundaries(
                truth_labels=truth["raw"], flow_only_labels=a[arm].numpy(), physics_guided_labels=b[arm].numpy(),
                support=s, original_mask=m0, xyz_to_m=public["xyz_to_m"], grid_spacing_m=public["spacing_xyz"][0], output_path=path,
            )
        coverage = {}
        for method, candidate, scorer in (("A", a, "flow_only"), ("B", b, "physics_guided")):
            raw = candidate[arm].numpy()
            row, per_class = class_scores(truth["raw"], raw, unknown, classes, target, voxel_volume, method, arm)
            row.update(boundary["scores"][scorer], condition_fraction=float((raw[m0] == public["values"][m0]).mean()),
                       known_well_voxels=int((m0 & ~public["surface_mask"]).sum()), surface_voxels=int(public["surface_mask"].sum()),
                       underground_air_voxels=int(((raw == -1) & s).sum()))
            class_rows.extend(per_class)
            coverage[method] = row
        results[arm] = coverage

    wave = Acoustic(run, config, device)
    bands = DataBands(wave.settings["record_count"], wave.settings["record_dt_s"], config["misfit"])
    eps = config["misfit"]["noisy_background_energy_epsilon"]
    fwi = read_pt(run / inversion["path"]) if inversion["chosen"] != "background" else None
    predictions, metrics, noise = {}, [], []
    private = read_npz(run / "private/observations.npz")
    for name, observed in (("train", train), ("heldout", hold)):
        shots = observed["shots"].tolist()
        mask = wave.mask[shots].cpu()
        if name == "train":
            ap, bp = a["train_predictions"].numpy(), b["train_predictions"].numpy()
            fp = fwi["train_predictions"].numpy() if fwi else observed["bg"]
        else:
            path = folder / "heldout_hard_predictions.npz"
            if path.exists():
                saved = read_npz(path)
                ap, bp, fp = (saved[key] for key in ("A", "B", "FWI"))
            else:
                with torch.no_grad():
                    ap = torch.stack([wave.forward(a["vp"].to(device), shot) for shot in shots]).cpu().numpy()
                    bp = ap if guided["baseline_fallback"] else torch.stack([wave.forward(b["vp"].to(device), shot) for shot in shots]).cpu().numpy()
                    fp = (torch.stack([wave.forward(fwi["vp"].to(device), shot) for shot in shots]).cpu().numpy()
                          if fwi else observed["bg"])
                save_npz(path, A=ap, B=bp, FWI=fp)
        for method, pred in (("background", observed["bg"]), ("FWI", fp), ("A", ap), ("B", bp)):
            physical = full_physical(pred, observed["noisy"], observed["bg"], mask, bands, eps)
            if method in ("A", "B"):
                results["effective"][method][name] = physical
            metrics.append(dict(model=method, set=name, **physical))
            predictions[f"{name}_{method}"] = pred
        predictions[f"{name}_noisy"] = observed["noisy"]
        predictions[f"{name}_shots"] = observed["shots"]
        noise.extend(snr_rows(private["clean"][shots], observed["noisy"], observed["bg"], ap, mask, shots, name, bands, eps))

    def save_data(path, **values):
        if not path.exists():
            save_npz(path, **values)

    save_data(folder / "predictions.npz", **predictions)
    bg = read_npz(run / "public/velocity_background.npz")["vp"]
    fwi_velocity = fwi["vp"].numpy() if fwi else bg
    speed = {}
    for method, model in (("background", bg), ("FWI", fwi_velocity)):
        residual = (model.astype(np.float64) - truth["vp"])[unknown]
        speed[method] = dict(mae_m_s=float(np.abs(residual).mean()), rmse_m_s=float(np.sqrt((residual**2).mean())))
    summary = final_status(results["effective"]["A"], results["effective"]["B"], guided, config, eps)
    summary.update(seed=config["flow"]["primary_source_seed"], chosen=guided["chosen"], baseline_fallback=guided["baseline_fallback"],
                   geology=results, physical=metrics, class_union=classes, target_raw_id=target, fwi_velocity_errors=speed,
                   fwi_status=inversion["status"], new_heldout_wave_calls=wave.calls,
                   elapsed_s=time.monotonic() - started)
    metric_rows = [{"model": name, "representation": key, **{k: v for k, v in values.items() if not isinstance(v, dict)}}
                   for key, models in results.items() for name, values in models.items()]
    for file, rows in (("metrics.csv", [*metric_rows, *metrics]), ("class_metrics.csv", class_rows),
                       ("signal_noise_metrics.csv", noise), ("gradient_diagnostics.csv", guided["trace"]),
                       ("fwi_trace.csv", inversion["trace"])):
        if not (folder / file).exists():
            csv_file(folder / file, rows)
    write_json(folder / "EVALUATION.json", summary)
    print(f"Paired core evaluated: {summary['status']} primary {guided['chosen']['name']}", flush=True)
