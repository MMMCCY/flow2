"""R0 fixed-operator comparisons without optimization or new observations."""

import time

import numpy as np
import torch

from scripts.stage30.common import device_setup, read_json, read_npz, save_npz, write_json
from scripts.stage30.postprocess import csv_file
from scripts.stage30.wave import DataBands
from .evaluate import load_private_verification, old_candidates, propagate
from .grid import Grid
from .support import budget_left, register, resource_event
from .wave import FineAcoustic, survey


def bands_old(old, record):
    return DataBands(record["record_count"], record["record_dt_s"], old["misfit"])


def energy(waves, mask, bands, band):
    data = torch.as_tensor(waves, dtype=torch.float64)
    return float(bands.energy(data, torch.as_tensor(mask), band))


def ratio(top, bottom, eps):
    return float(np.sqrt(top / bottom)) if bottom > eps else None


def spectra(a, b, mask, record_dt):
    left = np.fft.rfft(a[mask].astype(np.float64), axis=-1)
    right = np.fft.rfft(b[mask].astype(np.float64), axis=-1)
    product = left * np.conj(right)
    weights = np.abs(product)
    total = weights.sum(axis=0)
    phase = np.divide(np.sum(np.angle(product)**2 * weights, axis=0), total,
                      out=np.zeros(total.shape), where=total > 0)
    return {"freq_hz": np.fft.rfftfreq(a.shape[-1], record_dt),
            "phase_rms_rad": np.where(total > 0, np.sqrt(phase), np.nan),
            "fin_energy": np.square(np.abs(left)).sum(axis=0),
            "coarse_energy": np.square(np.abs(right)).sum(axis=0),
            "error_energy": np.square(np.abs(left-right)).sum(axis=0)}


def cached_shot(folder, wave, model_name, velocity, shot):
    path = folder / f"{model_name}_shot{shot:02}.npz"
    if path.exists():
        return read_npz(path)["record"], path
    result, = propagate(wave, velocity, [shot])
    save_npz(path, record=result)
    return result, path


def r0(run, parent, config):
    started = time.monotonic()
    load_private_verification(run)
    device = device_setup()
    folder = run / "R0"
    old = read_json(parent / "RUN_CONFIG.json")
    co = read_json(parent / "public/survey.json")
    original_geometry = read_npz(parent / "public/survey.npz")
    support = read_npz(parent / "public/conditions.npz")
    grid = Grid.make(co, support, old, 2, device)
    settings, survey_arrays = survey(grid, original_geometry, co, old)
    for path, contents in ((folder / "GRID.json", grid.specification()), (folder / "SURVEY.json", settings)):
        if not path.exists():
            write_json(path, contents)
    survey_file = folder / "survey_and_mapping.npz"
    if not survey_file.exists():
        save_npz(survey_file, **survey_arrays, **grid.mapping_arrays())
    wave = FineAcoustic(grid, settings, survey_arrays, old)
    bands = bands_old(old, co)
    old_waveforms = read_npz(run / "evaluation/R1_predictions.npz")
    truth = read_npz(parent / "private/truth.npz")
    original = read_npz(parent / "private/observations.npz")
    arms = old_candidates(run, parent)
    velocities = {"Initial": read_npz(parent / "public/velocity_background.npz")["vp"], "True": truth["vp"],
                  **{f"seed{seed}_{name}": state["vp"] for seed, by_arm in arms.items() for name,state in by_arm.items()}}
    train, heldout = old_waveforms["train_shots"].tolist(), old_waveforms["heldout_shots"].tolist()
    plan_path = folder / "SCHEDULE.json"
    cache_folder = folder / "shot_cache"
    if not plan_path.exists():
        t = time.monotonic()
        cached_shot(cache_folder, wave, "Initial", velocities["Initial"], train[0])
        seconds = time.monotonic() - t
        available = min(config["r0_wall_clock_seconds"], budget_left(run, config["evaluation_reserve_seconds"]))
        estimate = (len(train) + len(heldout)) * len(velocities) * seconds * config["resource_margin"]
        limited = estimate > available
        write_json(plan_path, {"shot_forward_seconds": seconds, "full_estimated_seconds": estimate,
                               "available_seconds": available, "resource_limited": limited,
                               "train": [train[0]] if limited else train, "heldout": [heldout[0]] if limited else heldout})
        resource_event(run, "R0_first_actual_shot", seconds=seconds, estimated_full_seconds=estimate, resource_limited=limited)
    plan = read_json(plan_path)
    selected = plan["train"] + plan["heldout"]
    waves, references, metric_rows, display, spectral = {}, {}, [], {"shot_ids": np.asarray(selected)}, {}
    survey_mask = original_geometry["receiver_mask"]
    eps = old["misfit"]["noisy_background_energy_epsilon"]
    offsets = co["spacing_xyz"][0] * np.linalg.norm(original_geometry["source_xy_indices"][:, None] -
                                                   original_geometry["receiver_xy_indices"][None], axis=-1)
    valid_offsets = offsets[survey_mask]
    thresholds = np.quantile(valid_offsets, [1/3, 2/3])

    def coarse(name, shot):
        if name == "True":
            return original["clean"][shot]
        seed, _, method = name.partition("_")
        split, index = ("train", train.index(shot)) if shot in train else ("heldout", heldout.index(shot))
        key = f"{seed}_{split}_{method}" if method else f"seed42_{split}_{name}"
        return old_waveforms[key][index]

    for name, vp in velocities.items():
        waves[name] = {}
        for shot in selected:
            fine, path = cached_shot(cache_folder, wave, name, vp, shot)
            references[path.name] = register(path, run)
            waves[name][shot] = fine
        print(f"R0 {name}: {len(selected)} fine shots", flush=True)

    for name in velocities:
        total_rows = []
        for shot in selected:
            fine, coarse_full = waves[name][shot], coarse(name, shot)
            fine_bg, coarse_bg = waves["Initial"][shot], coarse("Initial", shot)
            fine_delta, coarse_delta = fine.astype(np.float64) - fine_bg, coarse_full.astype(np.float64) - coarse_bg
            background_error = fine_bg.astype(np.float64) - coarse_bg
            terms = {"total_error": fine.astype(np.float64) - coarse_full, "total_signal": fine,
                     "increment_error": fine_delta - coarse_delta, "increment_signal": fine_delta,
                     "background_error": background_error, "clean_error": fine.astype(np.float64) - waves["True"][shot],
                     "clean_background": fine_bg.astype(np.float64) - waves["True"][shot],
                     "realized_noise": original["realized_noise"][shot]}
            np.testing.assert_allclose(terms["total_error"], background_error + terms["increment_error"], atol=1e-12, rtol=0)
            valid = survey_mask[shot]
            subsets = (("all", valid), ("near", valid & (offsets[shot] < thresholds[0])),
                       ("middle", valid & (offsets[shot] >= thresholds[0]) & (offsets[shot] < thresholds[1])),
                       ("far", valid & (offsets[shot] >= thresholds[1])))
            for band in ("L", "F"):
                per_receiver = {key: bands.filter(torch.as_tensor(values, dtype=torch.float64), band).square().sum(dim=-1).numpy()
                                for key, values in terms.items()}
                for subset, mask in subsets:
                    points = {key: float(value[mask].sum()) for key, value in per_receiver.items()}
                    total_rows.append({"model": name, "shot": int(shot), "set": "train" if shot in train else "heldout",
                                       "band": band, "offset": subset, "valid_receivers": int(mask.sum()), **points})
            if shot in (selected[0], plan["heldout"][0]):
                tag = f"{name}_shot{shot:02}"
                display[tag + "_coarse"] = coarse_full
                display[tag + "_fine"] = fine
                display[tag + "_coarse_delta"] = coarse_delta
                display[tag + "_fine_delta"] = fine_delta
                display[tag + "_background_error"] = background_error
                display[tag + "_increment_error"] = terms["increment_error"]
                for label, left, right in (("raw", fine, coarse_full), ("increment", fine_delta, coarse_delta)):
                    for key, values in spectra(left, right, valid, co["record_dt_s"]).items():
                        spectral[f"{tag}_{label}_{key}"] = values
        for split in ("train", "heldout"):
            for band in ("L", "F"):
                for offset in ("all", "near", "middle", "far"):
                    rows = [row for row in total_rows if row["set"] == split and row["band"] == band and row["offset"] == offset]
                    if rows:
                        total_rows.append({"model": name, "shot": "ALL", "set": split, "band": band, "offset": offset,
                                           "valid_receivers": sum(row["valid_receivers"] for row in rows),
                                           **{key: sum(row[key] for row in rows) for key in terms}})
        for row in total_rows:
            row.update(e_total=ratio(row["total_error"], row["total_signal"], eps),
                       e_inc=ratio(row["increment_error"], row["increment_signal"], eps),
                       R_f_clean=ratio(row["clean_error"], row["clean_background"], eps),
                       total_error_vs_noise=ratio(row["total_error"], row["realized_noise"], eps),
                       increment_error_vs_noise=ratio(row["increment_error"], row["realized_noise"], eps))
        metric_rows.extend(total_rows)
    for name, payload in (("display_gathers.npz", display), ("spectra.npz", spectral)):
        path = folder / name
        if not path.exists():
            save_npz(path, **payload)
    if not (folder / "metrics.csv").exists():
        csv_file(folder / "metrics.csv", metric_rows)
    write_json(folder / "SEALED.json", {"status": "PARTIAL_RESOURCE_LIMIT" if plan["resource_limited"] else "COMPLETED",
               "selected_shots": selected, "plan": plan, "offset_m_thresholds": thresholds.tolist(),
               "shot_records": references, "waves_this_process": wave.calls, "elapsed_s": time.monotonic() - started,
               "historical_optional_half_open_reference": read_json(parent / "optional_fine_grid/SEALED.json"),
               "aggregate": [row for row in metric_rows if row["shot"] == "ALL" and row["offset"] == "all"]})
