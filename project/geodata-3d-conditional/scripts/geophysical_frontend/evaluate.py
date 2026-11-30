"""Post-seal evaluation against Stage25 truth and creation of the plot manifest."""
import argparse
import csv
import os
from pathlib import Path

import torch

from guidance.seismic import acoustic_tables_from_config
from scripts.geophysical_frontend.assets import (
    REPO, STAGE25, VISUALIZATION, file_hash, run_directory, store_tensor, verify_tensor,
    read_json, write_json,
)
from scripts.geophysical_frontend.numerics import Z_REF, rock_properties


def table(path, columns, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def same_class_neighbor(values, rock):
    match = rock[..., :-1] & rock[..., 1:] & (values[..., :-1] == values[..., 1:])
    result = torch.zeros_like(rock)
    result[..., :-1] |= match
    result[..., 1:] |= match
    return result


def mapping_metrics(truth, labels, domain, written, thin):
    target = domain & (truth == 9)
    kept = domain & written
    correct = labels == truth
    n, n_kept = int(domain.sum()), int(kept.sum())
    errors = int((kept & ~correct).sum())
    true_thin = domain & thin
    return dict(
        candidates=n, retained=n_kept, retained_fraction=n_kept / n if n else "NA",
        wrong=errors, wrong_fraction_of_retained=errors / n_kept if n_kept else "NA",
        raw9_truth=int(target.sum()),
        raw9_correct=int((target & kept & correct).sum()),
        raw9_wrong=int((target & kept & ~correct).sum()),
        raw9_blank=int((target & ~kept).sum()),
        raw9_false_positive=int((kept & (labels == 9) & ~target).sum()),
        true_single_cell_layer=int(true_thin.sum()),
        single_cell_correct=int((true_thin & kept & correct).sum()),
        single_cell_wrong=int((true_thin & kept & ~correct).sum()),
        single_cell_blank=int((true_thin & ~kept).sum()),
    )


def evaluate(out):
    inputs = read_json(out / "INPUTS.json")
    seal = read_json(out / "FRONTEND_SEALED.json")
    records = dict(seal["assets"])
    missing = list(seal["missing"])
    data = {}

    def get(asset):
        if asset not in data:
            data[asset] = verify_tensor(records[asset])
        return data[asset]

    rock = get("subsurface")
    free = rock & ~get("original_mask")
    obs = get("observed")
    same_observation = inputs["observation_identity"] != "regenerated_unverified_identity"
    fit = []
    for variant, key in (("A", "prior_seismic"), ("Stage26", "updated_seismic"), ("depth_v1", "new_seismic")):
        if key in records and (same_observation or variant == "depth_v1"):
            fit.append(dict(variant=variant, samples=obs.numel(), relative_l2=float((get(key) - obs).norm() / obs.norm())))
    table(out / "seismic_fit.csv", ("variant", "samples", "relative_l2"), fit)

    registry_path = STAGE25 / "evaluation_registry.json"
    registry = read_json(registry_path) if registry_path.exists() else {}
    geometry = registry.get("geometry", {})
    truth_record = registry.get("truth")
    continuous, classification, section_metrics = [], [], []
    if truth_record and (REPO / truth_record["path"]).exists():
        records["truth"] = truth_record
        truth = get("truth")
        mask = get("original_mask")
        if (not torch.equal(truth != -1, rock) or
                not torch.equal(truth[mask], get("original_values")[mask])):
            raise ValueError("Stage25 truth does not match the frozen support and original conditions")
        tables, _ = acoustic_tables_from_config(read_json(out / "configs/acoustic_codebook.json"), 15)
        properties = rock_properties(truth, tables)
        for name in ("density", "vp", "impedance"):
            records[f"truth_{name}"] = store_tensor(out / f"evaluation/truth_{name}.pt", properties[name])
        ref = (properties["impedance"].double() / Z_REF).log()

        domains = {"original_unknown_subsurface": free}
        for key, expected in (("E_original_free", free), ("E_holdout", get("holdout") & free)):
            record = registry["domains"][key]["mask"]
            if (REPO / record["path"]).exists():
                actual = verify_tensor(record)
                if not torch.equal(actual, expected):
                    raise ValueError(f"Saved domain disagrees with frozen support: {key}")
                if key == "E_holdout":
                    domains["fixed_holdout"] = actual
            else:
                missing.append(key)
        bounds = geometry["cap_evaluation_box_indices"]
        cap = torch.zeros_like(rock)
        cap[(slice(None), slice(None), *(slice(bounds[k][0], bounds[k][1] + 1) for k in "xyz"))] = True
        domains["fixed_cap_box_original_unknown"] = cap & free
        for variant, key in (("A", "prior_exact"), ("Stage26", "updated"), ("depth_v1", "updated_depth")):
            if key in records and (same_observation or variant == "depth_v1"):
                err = ((get(key)[:, :1] / Z_REF).log() - ref).abs()
                continuous.extend(dict(variant=variant, domain=name, voxels=int(domain.sum()),
                                       log_impedance_MAE=float(err[domain].mean()) if domain.any() else "NA")
                                  for name, domain in domains.items())

        candidate = get("candidate")
        thin = rock & ~same_class_neighbor(truth, rock)
        section = torch.zeros_like(rock)
        section[:, :, :, inputs["location"]["y_index"], :] = True
        for variant, key in (("Stage26 nearest", "classification_D"), ("depth_v1 nearest", "new_nearest"),
                             ("depth_v1 HMM", "new_hmm"), ("depth_v1 HMM selective", "new_hmm")):
            if key not in records or (not same_observation and key == "classification_D"):
                continue
            written = get("hmm_accept") if variant.endswith("selective") else free
            classification.append(dict(variant=variant, **mapping_metrics(truth, get(key), candidate, written, thin)))
            section_metrics.append(dict(variant=variant, **mapping_metrics(
                truth, get(key), (candidate if variant.endswith("selective") else free) & section,
                written, thin)))
        table(out / "log_impedance_MAE.csv", ("variant", "domain", "voxels", "log_impedance_MAE"), continuous)
        cols = list(classification[0])
        table(out / "lithology_and_pseudo_wells.csv", cols, classification)
        table(out / "section_layers.csv", cols, section_metrics)
    else:
        missing.append("truth")
    write_json(out / "EVALUATION.json", dict(seismic_fit=fit, log_impedance=continuous,
                                            classification=classification, section_layers=section_metrics,
                                            missing=missing, compared_to_same_observation=same_observation,
                                            evaluator_sha256=file_hash(Path(__file__))))

    for variant, record in seal["conditions"].items():
        for key in ("values", "mask"):
            records[f"{variant}_{key}"] = record[key]
    plotting_assets = {}
    for key, record in records.items():
        value = get(key) if key not in ("hmm_support",) else None
        is_time = key in ("observed", "prior_seismic", "updated_seismic", "new_seismic")
        units = "dimensionless"
        if key in ("prior_exact", "updated"):
            units = ["kg m^-2 s^-1", "s m^-1"]
        units = {"truth_density": "kg m^-3", "truth_vp": "m s^-1", "truth_impedance": "kg m^-2 s^-1",
                 "updated_depth": "kg m^-2 s^-1"}.get(key, units)
        plotting_assets[key] = dict(path=os.path.relpath(REPO / record["path"], out),
                                    file_sha256=record["file_sha256"], tensor_sha256=record["tensor_sha256"],
                                    source=inputs["sources"].get(key, record["path"]),
                                    axes=["B", "C", "X", "Y", "T" if is_time else "Z"],
                                    shape=list(value.shape) if value is not None else [1, 14, *rock.shape[2:]],
                                    channel_order=([*range(14)] if key == "hmm_support" else
                                                   ["impedance", "slowness"] if key in ("prior_exact", "updated") else
                                                   [key]),
                                    unit=units)
    forward = inputs["forward"]
    spacing = forward["cell_size_m"]
    xs = geometry.get("bounds", [[0]])[0][0]
    top = geometry.get("bounds", [[0], [0], [None, None]])[2][-1]
    config = VISUALIZATION / "figure_config.json"
    write_json(out / "MANIFEST.json", dict(
        schema="geophysical_inversion_v1", case=inputs["case"], **inputs["location"],
        axes=dict(x_index0_m=xs, cell_size_m=spacing, depth_datum="top grid cell center",
                  depth_datum_elevation_m=top, z_index_increases="up", time_datum="local surface of each trace",
                  dt_ms=forward["sample_interval_ms"], observation_window_ms=[0, forward["recording_end_ms"]]),
        wavelet=forward["wavelet"], noise=inputs["noise"], codebook=inputs["rock_physics"]["id"],
        assets=plotting_assets, same_observation=same_observation,
        observation_identity=inputs["observation_identity"], missing=missing,
        available_panels=[name for name, requirements in {
            "truth": ("truth",), "truth_density": ("truth_density",), "truth_vp": ("truth_vp",),
            "truth_impedance": ("truth_impedance",), "observed": ("observed",),
            "observed_waveform": ("observed",), "prior_seismic": ("prior_seismic",),
            "updated_seismic": ("updated_seismic",), "new_seismic": ("new_seismic",),
            "updated_seismic_residual": ("observed", "updated_seismic"),
            "new_seismic_residual": ("observed", "new_seismic"), "prior_exact": ("prior_exact",),
            "updated": ("updated",), "updated_depth": ("updated_depth",),
            "updated_error": ("updated", "truth_impedance"),
            "updated_depth_error": ("updated_depth", "truth_impedance"),
            "impedance_profile": ("updated_depth",),
            "classification_D": ("classification_D",), "new_nearest": ("new_nearest",),
            "new_hmm": ("new_hmm",), "ordinary_wells": ("ordinary_values", "ordinary_mask"),
            "selective_wells": ("selective_values", "selective_mask"),
        }.items() if set(requirements) <= records.keys()
            and (same_observation or name not in ("prior_seismic", "updated_seismic", "updated_seismic_residual"))],
        masks=dict(rock="subsurface", original="original_mask", well_layout="well512", holdout="holdout",
                   candidates="candidate", ordinary="ordinary_mask", selective="selective_mask"),
        truth_role="synthetic evaluation and drawing after the front end is sealed",
        figure_config=os.path.relpath(config, out), color_limits="COLOR_LIMITS.json",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(run_directory(args.run_id))


if __name__ == "__main__":
    main()
