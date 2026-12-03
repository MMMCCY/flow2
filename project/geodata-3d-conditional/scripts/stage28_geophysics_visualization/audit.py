"""Trace historical assets through registries, seals, and tensor identities."""
import json
from pathlib import Path

import numpy as np
import torch

from boreholes import make_surface_mask
from guidance.seismic import acoustic_tables_from_config, seismic_operator_from_config
from guidance.seismic_inversion import parse_inversion_config
from scripts.stage21.common import (
    check_labels, file_hash, json_hash, load_tensor, read_json, tensor_hash, well_mask,
    write_json,
)
from scripts.stage26.common import classify_impedance
from scripts.stage28_selective_pseudo_wells.run import classify_stability, support_mask

from .common import (
    CONTINUOUS, FLOW, PSEUDO, REPO, SELECTIVE, STAGE21, STAGE25, STAGE26, STRENGTH,
    Case, hard_field, require, xyz,
)


class Audit:
    def __init__(self):
        self.entries = {}
        self.checks = {}

    def check(self, name, condition):
        self.checks[name] = bool(condition)
        require(condition, name)

    def note(self, name, status, **evidence):
        self.entries[name] = dict(status=status, **evidence)

    def read(self, name, path, expected=None, *, kind="json", expected_tensor=None,
             shape=None, units=None, dtype=None):
        path = path.resolve()
        evidence = {"path": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
                    "expected_file_sha256": expected, "expected_tensor_sha256": expected_tensor,
                    "units": units}
        if not path.is_file():
            self.note(name, "MISSING", **evidence)
            return None
        try:
            actual = file_hash(path)
            evidence["file_sha256"] = actual
            require(expected is None or expected == actual, "file SHA-256 mismatch")
            if kind == "tensor":
                result = load_tensor(path)
                evidence.update(shape=list(result.shape), dtype=str(result.dtype),
                                tensor_sha256=tensor_hash(result))
                require(expected_tensor is None or expected_tensor == evidence["tensor_sha256"],
                        "tensor SHA-256 mismatch")
                require(shape is None or tuple(result.shape) == tuple(shape), "unexpected shape")
                require(bool(torch.isfinite(result).all()), "nonfinite tensor")
                if dtype == "labels":
                    check_labels(result)
                elif dtype == "positive":
                    require(result.dtype == torch.float64 and bool((result > 0).all()),
                            "acoustics must be positive float64")
                elif dtype is not None:
                    require(result.dtype == dtype, f"unexpected dtype, expected {dtype}")
            elif kind == "bundle":
                result = torch.load(path, weights_only=True, map_location="cpu")
            elif kind == "json":
                result = read_json(path)
            else:
                result = path.read_text(encoding="utf-8")
        except (ValueError, OSError, RuntimeError, TypeError, EOFError) as exc:
            self.note(name, "INVALID", **evidence, reason=str(exc))
            return None
        self.note(name, "SAVED_VERIFIED" if expected or expected_tensor else "SAVED_UNVERIFIED", **evidence)
        return result

    def tensor(self, name, record, **kwargs):
        return self.read(name, REPO / record["path"], record["file_sha256"], kind="tensor",
                         expected_tensor=record.get("tensor_sha256"), **kwargs)

    def condition(self, prefix, record, shape):
        result = {key: self.tensor(f"{prefix}/{key}", item, shape=shape,
                                   dtype=torch.bool if key.endswith("mask") else "labels",
                                   units="bool" if key.endswith("mask") else "raw class")
                  for key, item in record.items()}
        if any(value is None for value in result.values()):
            return None
        v, m, ov, om = (result[k] for k in ("values", "mask", "original_values", "original_mask"))
        self.check(f"{prefix}/preserves original and unknown placeholder",
                   not (om & ~m).any() and torch.equal(v[om], ov[om]) and (v[~m] == -1).all())
        return result


def fields_from_bundle(audit, name, record, value, bundle):
    if value is not None or bundle is None:
        return value
    recovery = {"prior_seismic": lambda b: b["fields"][0],
                "updated_seismic": lambda b: b["fields"][1]}
    t = recovery.get(name, lambda b: b[name])(bundle)
    if tensor_hash(t) != record["tensor_sha256"] or not torch.isfinite(t).all():
        return None
    audit.note(f"Stage26/{name} recovery", "DERIVABLE", source="Stage26/numerical_bundle",
               tensor_sha256=tensor_hash(t), shape=list(t.shape), dtype=str(t.dtype))
    return t


def load_main(a):
    a26 = read_json(STAGE26 / "ARTIFACT_HASHES.json")
    a25 = read_json(STAGE25 / "ARTIFACT_HASHES.json")
    r28 = a.read("Stage28/PROTOCOL", SELECTIVE / "PROTOCOL.json")
    r26 = {k: a.read(f"Stage26/{k}", STAGE26 / k, v) for k, v in r28["inputs"].items()}
    freeze, inv, old, layout = (r26[f"{key}.json"] for key in
                                ("INPUT_FREEZE", "INVERSION_STATE", "CONDITIONS_FROZEN", "layout"))
    er = a.read("Stage25/evaluation registry", STAGE25 / "evaluation_registry.json",
                a25["evaluation_registry.json"])
    evaluation26 = a.read("Stage26/EVALUATION", STAGE26 / "EVALUATION.json", a26["EVALUATION.json"])
    a.check("Stage25 evaluation registry cross-seal",
            evaluation26["old_evaluation_registry_sha256"] == file_hash(STAGE25 / "evaluation_registry.json"))
    for root, prefix, rel, digest in [
        (STAGE25, "Stage25", "REPORT.md", a25["REPORT.md"]),
        (STAGE26, "Stage26", "REPORT.md", a26["REPORT.md"]),
        (SELECTIVE, "Stage28", "REPORT.md", None),
    ]:
        a.read(f"{prefix}/report", root / rel, digest, kind="text")

    for rel in ("boreholes.py", "guidance/seismic.py", "guidance/seismic_inversion.py", "scripts/stage26/common.py",
                "scripts/stage28_selective_pseudo_wells/run.py"):
        path = STAGE26.parents[2] / rel
        ref = str(path.relative_to(REPO))
        expected = r28["source_sha256"][ref]
        a.check(f"historical source {rel}", a.read(f"source/{rel}", path, expected, kind="text") is not None)
        if ref in freeze["source_sha256"]:
            a.check(f"Stage26 source seal {rel}", freeze["source_sha256"][ref] == expected)
    configs = {k: a.read(f"Stage26/config/{k}", STAGE26 / "configs" / k, v)
               for k, v in freeze["config_sha256"].items()}
    original_observation = a.read("Stage25/OBSERVATION_FREEZE", STAGE25 / "physics/OBSERVATION_FREEZE.json",
                                  freeze["old_observation_freeze_sha256"])
    a.check("original observation identity and support", original_observation["assets"]["observation"] == freeze["observation"]
            and original_observation["assets"]["subsurface"] == freeze["subsurface"]
            and original_observation["config_sha256"] == freeze["config_sha256"])
    codebook = configs["acoustic_codebook.json"]
    obs_cfg = configs["observation_config.json"]
    tables, _ = acoustic_tables_from_config(codebook, len(codebook["values"]))
    table = tables.property_table.double()
    op, _ = seismic_operator_from_config(obs_cfg)
    nominal = parse_inversion_config(configs["inversion_config.json"])
    geo = er["geometry"]
    shape = (1, 1, *op.grid_shape)
    seismic_shape = (1, 1, *op.grid_shape[:2], op.num_time_samples)
    field_shape = (1, 2, *op.grid_shape)
    a.check("grid, axes, TWT and wavelet match specification",
            tuple(geo["shape"]) == op.grid_shape == (64, 64, 64)
            and geo["axes"] == "XYZ, increasing Z upward"
            and geo["bounds"] == [[-1920, 1920]] * 3
            and np.allclose(op.cell_size_m, np.diff(geo["bounds"], axis=1).ravel() / 63)
            and op.sample_interval_ms == 8 and op.num_time_samples == 400 and op.recording_end_ms == 3192
            and obs_cfg["wavelet"]["peak_frequency_hz"] == 25)
    sub = a.tensor("Stage26/true underground support", freeze["subsurface"], shape=shape, dtype=torch.bool, units="bool")
    observation = a.tensor("Stage26/observed seismic", freeze["observation"], shape=seismic_shape,
                           dtype=torch.float64, units="dimensionless amplitude")
    truth = a.tensor("Stage25/truth", er["truth"], shape=shape, dtype="labels", units="raw class")
    main = Case("laccolith", geo, table, op, observation, sub, truth)
    if truth is not None:
        main.labels["Truth"] = truth
        main.provenance["Truth"] = er["truth"]
    original = a.condition("Stage26/original condition", freeze["original_conditions"], shape)
    conditions = {"A": original}
    for arm in ("D0", "D"):
        conditions[arm] = a.condition(f"Stage26/{arm}/condition", old["conditions"][arm], shape)
    if original is not None:
        om, ov = original["mask"], original["values"]
        if sub is None:
            sub = ~(om & (ov == -1))
            main.subsurface = sub
            a.note("true underground support recovery", "DERIVABLE", source="Stage26/original condition")
        a.check("surface and well mask geometry",
                torch.equal(sub, ~(om & (ov == -1)))
                and torch.equal(om, make_surface_mask(torch.where(sub, 0, -1)) | well_mask(layout["original_wells"])))
        if truth is not None:
            a.check("original wells and surface match truth", torch.equal(sub, truth != -1)
                    and torch.equal(ov[om], truth[om]))
    if sub is not None:
        main.regions["underground"] = xyz(sub)
    main.regions["FULL"] = np.ones(op.grid_shape, dtype=bool)
    for key, record in er["domains"].items():
        t = a.tensor(f"Stage25/{key}", record["mask"], shape=shape, dtype=torch.bool, units="bool")
        if t is not None:
            main.regions[key] = xyz(t)
    cap = np.zeros(op.grid_shape, dtype=bool)
    cap[tuple(slice(geo["cap_evaluation_box_indices"][k][0], geo["cap_evaluation_box_indices"][k][1] + 1)
              for k in "xyz")] = True
    main.regions["cap"] = cap
    main.regions["holdout_layout"] = xyz(well_mask(layout["holdout"]))
    if truth is not None:
        main.regions["raw9"] = xyz(truth) == geo["raw_target"]
        main.regions["background"] = (xyz(truth) >= 0) & ~main.regions["raw9"]
        main.regions["surface_air"] = xyz(truth) == -1

    bundle = a.read("Stage26/numerical_bundle", REPO / inv["numerical_bundle"]["path"],
                    inv["numerical_bundle"]["file_sha256"], kind="bundle")
    for key, label, target, unit, expected_shape, dtype in [
        ("prior_exact", "A prior", main.fields, ["kg m^-2 s^-1", "s/m"], field_shape, "positive"),
        ("updated", CONTINUOUS[1.0], main.fields, ["kg m^-2 s^-1", "s/m"], field_shape, "positive"),
        ("prior_seismic", "A prior", main.saved_records, "dimensionless amplitude", seismic_shape, torch.float64),
        ("updated_seismic", CONTINUOUS[1.0], main.saved_records, "dimensionless amplitude", seismic_shape, torch.float64),
        ("classification_D0", "DIRECT_PRIOR", main.labels, "raw class", shape, "labels"),
        ("classification_D", "DIRECT_UPDATED", main.labels, "raw class", shape, "labels"),
    ]:
        record = inv["assets"][key]
        v = a.tensor(f"Stage26/{key}", record, units=unit, shape=expected_shape, dtype=dtype)
        if key not in ("classification_D0", "classification_D"):
            v = fields_from_bundle(a, key, record, v, bundle)
        if v is not None:
            target[label] = v
            main.provenance[label if target is not main.saved_records else f"saved traces/{label}"] = record
        elif target is main.fields:
            a.note(f"Stage26/{key} unavailable for evaluation", "REQUIRES_NEW_INVERSION", path=record["path"])
    for arm in ("D0", "D", *DIRECT_NAMES):
        rel = f"physics/{arm}_hard_seismic.pt"
        t = a.read(f"Stage26/{arm} saved hard traces", STAGE26 / rel, a26[rel], kind="tensor",
                   shape=seismic_shape, dtype=torch.float64, units="dimensionless amplitude")
        if t is not None:
            main.saved_records[arm] = t
            main.provenance[f"saved traces/{arm}"] = a.entries[f"Stage26/{arm} saved hard traces"]

    done = a.read("Stage28/PREDICTIONS_FROZEN", SELECTIVE / "PREDICTIONS_FROZEN.json")
    seal = a.read("Stage28/CONDITIONS_FROZEN", SELECTIVE / "CONDITIONS_FROZEN.json", done["conditions_sha256"])
    a.check("Stage28 protocol and condition seal",
            file_hash(SELECTIVE / "PROTOCOL.json") == seal["protocol_sha256"]
            and json_hash(seal["conditions"]) == seal["condition_record_sha256"])
    for key in ("Stage28/PROTOCOL", "Stage28/PREDICTIONS_FROZEN"):
        a.entries[key]["identity_note"] = "cross-checked against conditions seal or per-arm receipts"
    historical = a.read("Stage28/EVALUATION", SELECTIVE / "evaluation/EVALUATION.json")
    select = a.read("Stage28/SELECTION", SELECTIVE / "SELECTION.json")
    perturb = a.read("Stage28/PERTURBATIONS", SELECTIVE / "PERTURBATIONS.json")
    a.check("Stage28 perturbation cross-record",
            select["perturbations"] == perturb and [r["factor"] for r in perturb] == r28["inversion_factors"])
    a.check("Stage26 fixed inversion settings", nominal.config_id == r28["nominal_inversion"]["config_id"]
            and all(getattr(nominal, k) == r28["nominal_inversion"][k]
                    for k in ("prior_relative_weight", "vertical_smoothness_relative_weight")))
    for rec in perturb:
        label = CONTINUOUS[rec["factor"]]
        a.check(f"{label} frozen regularization",
                all(rec["config"][k] == rec["factor"] * getattr(nominal, k)
                    for k in ("prior_relative_weight", "vertical_smoothness_relative_weight")))
        field = a.tensor(f"Stage28/{label}", rec["asset"], shape=field_shape, dtype="positive",
                         units=["kg m^-2 s^-1", "s/m"])
        if field is not None:
            main.fields[label] = field
            main.provenance[label] = rec["asset"]
        else:
            a.note(f"Stage28/{label} unavailable for evaluation", "REQUIRES_NEW_INVERSION", path=rec["asset"]["path"])
        a.note(f"Stage28/{label} seismic", "DERIVABLE", source=[rec["asset"]["path"], "verified historical operator"])
    for key, rec in select["flags"].items():
        stacked = key in ("nearest", "runner_up", "min_distance", "runner_up_distance", "distance_gap")
        dtype = torch.int8 if key in ("nearest", "runner_up") else torch.float64 if stacked else torch.bool
        value = a.tensor(f"Stage28/selection/{key}", rec,
                         shape=(len(perturb) + 1, *op.grid_shape) if stacked else op.grid_shape,
                         dtype=dtype, units="raw class" if dtype == torch.int8 else "ln impedance distance" if stacked else "bool")
        if value is not None:
            main.flags[key] = value
    for arm in PSEUDO[2:]:
        conditions[arm] = a.condition(f"Stage28/{arm}/condition", seal["conditions"][arm], shape)
    for arm in FLOW:
        group = STAGE25 if arm == "A" else STAGE26
        if arm in FLOW[:3]:
            folder = group / "arms" / arm / "predictions/seed42"
            completion = a.read(f"{arm} completion receipt", folder / "completion_receipt.json")
            receipt = a.read(f"{arm} receipt", folder / "receipt.json", completion["receipt_sha256"] if completion else None)
            if receipt is not None:
                a.check(f"{arm} historical prediction identity",
                        receipt["prediction"] == evaluation26["prediction_assets"][arm]
                        and receipt["base_hash_after"] == r28["expected_model_hash"]
                        and receipt["initial_noise_tensor_sha256"] == freeze["noise"]["tensor_sha256"])
                if arm == "A":
                    a.check("A same historical prior source", receipt["prediction"] == freeze["A_prediction"])
            prediction = evaluation26["prediction_assets"][arm]
        elif arm in done["aliases"]:
            prediction = main.provenance[done["aliases"][arm]]
        else:
            receipt = a.read(f"Stage28/{arm} receipt", SELECTIVE / "predictions" / arm / "receipt.json")
            saved = done["new"][arm]
            if receipt is not None:
                a.check(f"{arm} frozen prediction identity",
                        receipt == saved and saved["status"] == "completed" and saved["nfe"] == r28["steps"]
                        and saved["conditions"] == seal["conditions"][arm]
                        and saved["model_hash"] == r28["expected_model_hash"]
                        and saved["noise_hash"] == freeze["noise"]["tensor_sha256"])
            prediction = saved["prediction"]
        a.check(f"{arm} evaluation registry identity", prediction == historical["prediction_assets"][arm])
        labels = a.tensor(f"{arm} historical prediction", prediction, shape=shape, dtype="labels", units="raw class")
        if labels is None:
            a.note(f"{arm} prediction unavailable for evaluation", "REQUIRES_NEW_INFERENCE", path=prediction["path"])
            continue
        c = conditions[arm]
        if c is not None:
            a.check(f"{arm} hard-condition agreement", torch.equal(labels[c["mask"]], c["values"][c["mask"]]))
        main.labels[arm] = labels
        main.provenance[arm] = prediction
    if "A prior" in main.fields and "A" in main.labels:
        a.check("A prior is identical to hard A", torch.equal(main.fields["A prior"], hard_field(main.labels["A"], table)))
    if original is not None and sub is not None:
        verify_pseudo(a, main, conditions, original, layout, r28)
    for arm in main.labels:
        if arm not in main.saved_records and arm != "Truth":
            a.note(f"{arm} hard seismic forward", "DERIVABLE", source=[main.provenance[arm], "verified historical operator"])
    a.note("Truth acoustic properties", "DERIVABLE", source=[er["truth"]["path"], "Stage26/config/acoustic_codebook.json"])
    a.note("fixed cap and holdout layout masks", "DERIVABLE", source=["Stage25 evaluation registry", "Stage26/layout.json"])
    return main, dict(protocol=r28, freeze=freeze, inversion=inv, selection=select,
                      evaluation=historical, evaluation26=evaluation26, configs=configs)


DIRECT_NAMES = ("DIRECT_PRIOR", "DIRECT_UPDATED")


def verify_pseudo(a, case, conditions, original, layout, protocol):
    sub, table = case.subsurface, case.table
    om, ov = original["mask"], original["values"]
    md = well_mask(layout["levels"]["512"]) & sub & ~om
    a.check("no hard candidate locations in registered holdout",
            not (md & well_mask(layout["holdout"])).any()
            and ("E_holdout" not in case.regions or not (xyz(md) & case.regions["E_holdout"]).any()))
    expected = {"Md": md, "Ms": None, "Mt": None}
    for arm, key in (("Selected", "Ms"), ("Matched-thinning", "Mt")):
        if conditions[arm] is not None:
            expected[key] = conditions[arm]["mask"] & ~om
    for key, value in expected.items():
        if key in case.flags and value is not None:
            a.check(f"{key} matches sealed condition and layout", torch.equal(case.flags[key], value[0, 0]))
        elif value is not None:
            case.flags[key] = value[0, 0]
            a.note(f"{key} recovery", "DERIVABLE", source=["original conditions", "historical layout/conditions"])
        if key in case.flags:
            case.regions[key] = case.flags[key].numpy()
    a.check("Md is disjoint from Stage26 holdout and historical E_holdout",
            not (xyz(md) & case.regions["holdout_layout"]).any()
            and not (xyz(md) & case.regions.get("E_holdout", False)).any())
    for label, field_name in zip(DIRECT_NAMES, ("A prior", CONTINUOUS[1.0])):
        if field_name in case.fields:
            v = classify_impedance(case.fields[field_name], table, sub, ov, om)
            if label in case.labels:
                a.check(f"{label} historical classification reproduced", torch.equal(v, case.labels[label]))
            else:
                case.labels[label] = v
                case.provenance[label] = {"method": "historical classify_impedance", "input": case.provenance[field_name]}
                a.note(f"{label} recovery", "DERIVABLE", source=[field_name, "historical classify_impedance"])
    for label in CONTINUOUS.values():
        if label in case.fields:
            v = case.fields[label]
            if "A prior" in case.fields:
                a.check(f"{label} fixed slowness", torch.equal(v[:, 1:], case.fields["A prior"][:, 1:]))
            a.check(f"{label} exact conditions", torch.equal(v[om.expand_as(v)], hard_field(ov, table)[om.expand_as(v)]))
    if all(label in case.fields for label in CONTINUOUS.values()):
        zs = [case.fields[n][:, :1] for n in CONTINUOUS.values()]
        nominal, stable, reproduced = classify_stability(zs, table, (sub & ~om)[0, 0],
                                                         protocol["stable_log_impedance_gap_fraction"])
        reproduced["spatial_support"] = support_mask(nominal, stable)
        for key, value in reproduced.items():
            if key in case.flags:
                a.check(f"historical selection {key}", torch.equal(case.flags[key], value))
            else:
                case.flags[key] = value
                a.note(f"{key} recovery", "DERIVABLE", source=["historical classify_stability", *CONTINUOUS.values()])
        if "Ms" in case.flags:
            a.check("final Ms from spatial filter", torch.equal(case.flags["Ms"], md[0, 0] & stable & reproduced["spatial_support"]))
    for arm in PSEUDO:
        c = conditions[arm]
        if c is None:
            continue
        keep = c["mask"] & ~om
        intended_mask = {"D0": "Md", "D": "Md", "Selected": "Ms",
                         "Prior-same-mask": "Ms", "Matched-thinning": "Mt"}[arm]
        if intended_mask in case.flags:
            a.check(f"{arm} expected candidate mask", torch.equal(keep[0, 0], case.flags[intended_mask]))
        a.check(f"{arm} mask constrained to candidate support", not (keep & ~md).any())
        cls = "DIRECT_PRIOR" if arm in ("D0", "Prior-same-mask") else "DIRECT_UPDATED"
        if cls in case.labels:
            a.check(f"{arm} matches direct classification", torch.equal(c["values"][keep], case.labels[cls][keep]))
        case.pseudo[arm] = (xyz(c["values"]), xyz(keep))
    if "Selected" in case.pseudo and "Matched-thinning" in case.pseudo:
        vs, ms = case.pseudo["Selected"]
        vt, mt = case.pseudo["Matched-thinning"]
        a.check("matched thinning by column and nominal class",
                all(np.array_equal((ms & (vs == cls)).sum(2), (mt & (vt == cls)).sum(2)) for cls in range(14)))
    if "E_original_free" in case.regions:
        case.regions["U"] = case.regions["E_original_free"] & ~xyz(md)
    if "Ms" in case.regions:
        case.regions["Md_rejected"] = xyz(md) & ~case.regions["Ms"]


def load_strength(a, main, metadata):
    protocol = a.read("Strength/PROTOCOL", STRENGTH / "PROTOCOL.json")
    frozen = a.read("Strength/CONDITIONS_FROZEN", STRENGTH / "CONDITIONS_FROZEN.json")
    records = a.read("Strength/INPUTS", STRENGTH / "INPUTS.json", frozen["inputs_sha256"])
    a.check("Strength protocol and conditions seal",
            file_hash(STRENGTH / "PROTOCOL.json") == frozen["protocol_sha256"]
            and all(frozen["conditions"][name] == item["conditions"] for name, item in records.items()))
    a.check("Strength frozen source and configuration",
            protocol["configs"] == metadata["freeze"]["config_sha256"]
            and all(hash_ == file_hash(REPO / rel) for rel, hash_ in protocol["source_sha256"].items()
                    if rel.endswith(("guidance/seismic.py", "guidance/seismic_inversion.py", "scripts/stage28_strength/run.py"))))
    prediction_path = STRENGTH / "PREDICTIONS_FROZEN.json"
    frozen_predictions = a.read("Strength/PREDICTIONS_FROZEN", prediction_path)
    runs = sorted(str(p.relative_to(REPO)) for p in STRENGTH.parent.rglob("*")
                  if p.is_file() and any(token in p.name.lower() for token in
                                         ("prediction", "receipt", "trace", "report", "evaluation", ".log")))
    shape = (1, 1, *main.operator.grid_shape)
    eval_registry = a.read("Strength/Stage21 evaluation registry", STAGE21 / "evaluation_registry.json")
    a.read("Strength/Stage21 inference registry", STAGE21 / "inference_registry.json")
    cases, overview = {}, {}
    for name, item in records.items():
        mr = {key: a.tensor(f"Strength/{name}/{key}", rec, shape=shape, dtype=torch.bool, units="bool")
              for key, rec in {"Md": item["Md"], "holdout": item["held"], **item["masks"]}.items()}
        original = a.condition(f"Strength/{name}/original", item["original"], shape)
        if original is None:
            continue
        ov, om = original["values"], original["mask"]
        sub = ~(om & (ov == -1))
        layout_root = STAGE26 if name == "laccolith" else STAGE21
        layout = a.read(f"Strength/{name}/layout", layout_root / "layout.json", item["inputs"]["layout_sha256"])
        a.check(f"Strength/{name} layout consistency",
                (mr["Md"] is None or torch.equal(mr["Md"], well_mask(layout["levels"]["512"]) & sub & ~om))
                and (mr["holdout"] is None or torch.equal(mr["holdout"], well_mask(layout["holdout"]))))
        for key, value in mr.items():
            if value is not None and key in item["counts"]:
                a.check(f"Strength/{name}/{key} registered count", int(value.sum()) == item["counts"][key])
        for key in ("nominal_distance", "perturbed_distance_max"):
            a.tensor(f"Strength/{name}/{key}", item[key], shape=main.operator.grid_shape,
                     dtype=torch.float64, units="ln impedance distance")
        labels = {key: a.tensor(f"Strength/{name}/{key}", item[f"{key}_labels"],
                                shape=shape, dtype="labels", units="raw class")
                  for key in ("prior", "updated")}
        if name == "laccolith":
            case = Case(name, main.geometry, main.table, main.operator, main.observed, sub, main.truth,
                        fields={k: main.fields[k] for k in FRONTEND_NAMES if k in main.fields},
                        labels={k: v for k, v in main.labels.items() if k == "Truth"},
                        saved_records={k: v for k, v in main.saved_records.items() if k in FRONTEND_NAMES},
                        provenance={k: v for k, v in main.provenance.items()
                                    if k in (*FRONTEND_NAMES, "Truth", "saved traces/A prior", "saved traces/Updated x1.0")})
            case.regions.update({k: v for k, v in main.regions.items() if k in
                                 ("E_original_free", "E_holdout", "cap", "raw9", "background")})
            prior_air = 0
        else:
            registry = eval_registry["cases"][name]
            geom_path = STRENGTH.parents[1] / "full_structuralgeo_benchmark" / "cases" / name / "manifest.json"
            geom = a.read(f"Strength/{name}/geometry", geom_path)
            shape_xyz = main.operator.grid_shape
            geometry = dict(bounds=geom["bounds"], center_xy_indices=[n // 2 for n in shape_xyz[:2]])
            a.check(f"Strength/{name} frozen physical grid spacing",
                    np.allclose(np.diff(geometry["bounds"], axis=1).ravel() / (np.array(shape_xyz) - 1),
                                main.operator.cell_size_m))
            truth = a.tensor(f"Strength/{name}/truth", registry["truth"], shape=shape, dtype="labels", units="raw class")
            obs_registry = a.read(f"Strength/{name}/observation registry", STRENGTH / "observation" / f"{name}.json")
            a.check(f"Strength/{name} observation truth and operator identity",
                    obs_registry["truth_source"] == registry["truth"]
                    and obs_registry["codebook_sha256"] == protocol["configs"]["acoustic_codebook.json"]
                    and obs_registry["operator_sha256"] == protocol["configs"]["observation_config.json"])
            obs = a.tensor(f"Strength/{name}/observed", obs_registry["observation"],
                           shape=(1, 1, *shape_xyz[:2], main.operator.num_time_samples), dtype=torch.float64,
                           units="dimensionless amplitude")
            case = Case(name, geometry, main.table, main.operator, obs, sub, truth)
            if truth is not None:
                a.check(f"Strength/{name} original condition and surface truth",
                        torch.equal(truth != -1, sub) and torch.equal(truth[om], ov[om]))
                case.labels["Truth"] = truth
                case.provenance["Truth"] = registry["truth"]
            for key in ("E_original_free", "E_holdout"):
                rec = registry["domains"][key]
                t = a.tensor(f"Strength/{name}/{key}", rec.get("mask", rec.get("tensor")),
                             shape=shape, dtype=torch.bool, units="bool")
                if t is not None:
                    case.regions[key] = xyz(t)
            calls = a.read(f"Strength/{name}/INVERSIONS", STRENGTH / name / "INVERSIONS.json")
            a.check(f"Strength/{name} inversion registry consistency", calls == item["inputs"]["inversion_calls"])
            for run in calls:
                label = CONTINUOUS[run["factor"]]
                x = a.tensor(f"Strength/{name}/{label}", run["updated"], shape=(1, 2, *shape_xyz),
                             dtype="positive", units=["kg m^-2 s^-1", "s/m"])
                if x is not None:
                    a.check(f"Strength/{name}/{label} condition projection",
                            torch.equal(x[om.expand_as(x)], hard_field(ov, main.table)[om.expand_as(x)]))
                    case.fields[label] = x
                    case.provenance[label] = run["updated"]
            nominal = case.fields.get(CONTINUOUS[1.0])
            if nominal is not None:
                a.check(f"Strength/{name} common fixed slowness",
                        all(torch.equal(x[:, 1:], nominal[:, 1:]) for x in case.fields.values()))
                if labels["updated"] is not None:
                    a.check(f"Strength/{name} nominal classification reproduced",
                            torch.equal(labels["updated"], classify_impedance(nominal, main.table, sub, ov, om)))
            a42 = a.tensor(f"Strength/{name}/historical A42", item["inputs"]["prior_prediction"],
                           shape=shape, dtype="labels", units="raw class")
            prior_air = int(((a42 == -1) & sub).sum()) if a42 is not None else None
            a.note(f"Strength/{name}/prior_exact", "MISSING",
                   path=f"{STRENGTH.relative_to(REPO)}/{name}/historical prior_exact (no registered file)",
                   reason=f"A42 contains {prior_air} underground-air voxels. Historical prior construction "
                          "removed underground air before inversion; offline evaluation preserves saved geology.",
                   checked=["INPUTS.json", "INVERSIONS.json", f"{name}/numerical"],
                   affected="exact continuous prior comparators in front-end plots and metrics")
        case.regions["FULL"] = np.ones(main.operator.grid_shape, dtype=bool)
        case.regions["underground"] = xyz(sub)
        for mask, t in mr.items():
            if t is not None:
                case.regions[mask] = xyz(t)
        if "E_original_free" in case.regions and "Md" in case.regions:
            case.regions["U"] = case.regions["E_original_free"] & ~case.regions["Md"]
        for arm in ("Stage28", "Strong", "Strong-prior"):
            c = a.condition(f"Strength/{name}/{arm}/condition", item["conditions"][arm], shape)
            if c is None:
                continue
            keep = c["mask"] & ~om
            expected = mr["Stage28" if arm == "Stage28" else "Strong"]
            ref = labels["prior" if arm == "Strong-prior" else "updated"]
            a.check(f"Strength/{name}/{arm} condition linked to historical mask/labels",
                    (expected is None or torch.equal(keep, expected))
                    and (ref is None or torch.equal(c["values"][keep], ref[keep]))
                    and (mr["holdout"] is None or not (keep & mr["holdout"]).any()))
            case.pseudo[arm] = (xyz(c["values"]), xyz(keep))
        if labels["updated"] is not None and mr["Md"] is not None:
            for key in ("Md", "stricter_distance", "after_wider_support"):
                if mr[key] is not None:
                    case.pseudo[key] = (xyz(labels["updated"]), xyz(mr[key]))
        if labels["prior"] is not None and mr["Md"] is not None:
            case.pseudo["Prior on Md"] = (xyz(labels["prior"]), xyz(mr["Md"]))
        cases[name] = case

        reuse, availability = {}, {}
        for seed, arms in frozen["reuse"][name].items():
            reuse[seed] = {}
            availability[seed] = {}
            for arm in protocol["arms"]:
                key = f"Strength/{name}/{seed}/{arm}"
                if arm in arms:
                    rec = arms[arm]
                    t = a.tensor(f"{key} reused prediction", rec, shape=shape, dtype="labels", units="raw class")
                    reuse[seed][arm] = dict(asset=rec, verified=t is not None,
                                            duplicates_selective=(name == "laccolith" and seed == "42" and arm in ("A", "Stage28")))
                    availability[seed][arm] = "verified historical reuse" if t is not None else "invalid reuse"
                    continue
                folder = STRENGTH / name / "predictions" / seed / arm
                registration = (frozen_predictions or {}).get("predictions", {}).get(name, {}).get(seed, {}).get(arm)
                receipt = a.read(f"{key} receipt", folder / "receipt.json")
                if receipt is not None and registration == receipt and "prediction" in receipt:
                    t = a.tensor(f"{key} prediction", receipt["prediction"], shape=shape, dtype="labels", units="raw class")
                    if t is not None:
                        availability[seed][arm] = "verified saved prediction"
                        continue
                availability[seed][arm] = "missing verified Strength inference"
                a.note(f"{key} new inference needed", "REQUIRES_NEW_INFERENCE",
                       path=str((folder / "labels.pt").relative_to(REPO)),
                       checked=[str(prediction_path.relative_to(REPO)), str(folder.relative_to(REPO))],
                       affected="Strength case/seed Flow end-point evaluation")
        overview[name] = dict(reused=reuse, predictions=availability, counts=item["counts"],
                              prior_source_underground_air=prior_air)
    return cases, dict(protocol=protocol, found_run_files=runs, cases=overview,
                       prediction_seal_exists=frozen_predictions is not None)


FRONTEND_NAMES = ("A prior", *CONTINUOUS.values())


def write_audit(out, audit):
    write_json(out / "ASSET_AUDIT.json", {"assets": audit.entries, "verification": audit.checks})
    grouped = {}
    for name, e in audit.entries.items():
        if e["status"] in {"MISSING", "INVALID", "REQUIRES_NEW_INVERSION", "REQUIRES_NEW_INFERENCE", "SAVED_UNVERIFIED"}:
            grouped.setdefault(e["status"], []).append((name, e))
    lines = ["# 历史资产缺失与身份限制", "",
             "检查范围为 Stage28 Selective、Strength、注册表指向的 Stage25/26、Stage21v2 目录和封存回执。",
             "状态与实际路径以 ASSET_AUDIT.json 为准。没有恢复的预测需要单独授权推理，"
             "没有合法数值恢复途径的反演需要单独授权。", ""]
    for status, items in grouped.items():
        lines.extend([f"## {status}", ""])
        for name, entry in items:
            notes = [entry.get("path", ""), entry.get("reason", ""), entry.get("affected", "")]
            if entry.get("checked"):
                notes.append("核对 " + "、".join(entry["checked"]))
            lines.append(f"- {name}。{'。'.join(n for n in notes if n)}")
        lines.append("")
    (out / "MISSING_ASSETS.md").write_text("\n".join(lines), encoding="utf-8")
