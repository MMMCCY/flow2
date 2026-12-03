"""Physical, seismic, classification, and condition metrics for frozen models."""
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy import ndimage

from scripts.stage21.common import tensor_hash, write_csv, write_json
from scripts.stage25.evaluate import surface_distance
from scripts.stage28_selective_pseudo_wells.evaluate import target_metrics

from .common import (
    CONTINUOUS, DIRECT, FLOW, PROPERTIES, hard_field, properties, record_derived, require,
    safe_ratio, xyz,
)


def stats(pred, ref):
    if not ref.size:
        return dict(n=0, mae=None, rmse=None, relative_l2=None, bias=None, p50=None, p90=None, p95=None)
    e = pred.astype(np.float64) - ref
    ae = np.abs(e)
    p50, p90, p95 = np.quantile(ae, [.5, .9, .95])
    return dict(n=e.size, mae=float(ae.mean()), rmse=float(np.sqrt(np.mean(e * e))),
                relative_l2=safe_ratio(np.linalg.norm(e), np.linalg.norm(ref)), bias=float(e.mean()),
                p50=float(p50), p90=float(p90), p95=float(p95))


def seismic_stats(pred, ref, norm_floor):
    e = pred - ref
    energy = float(np.einsum("ij,ij->", e.reshape(-1, e.shape[-1]), e.reshape(-1, e.shape[-1])))
    p, obs = pred.ravel(), ref.ravel()
    ref_norm = np.linalg.norm(obs)
    pc = p - p.mean()
    oc = obs - obs.mean()
    standard = np.linalg.norm(pc) * np.linalg.norm(oc)
    return dict(samples=e.size, relative_l2=float(np.sqrt(energy) / ref_norm) if ref_norm > norm_floor else None,
                reference_norm=float(ref_norm), denominator_floor=norm_floor,
                amplitude_mae=float(np.abs(e).mean()), rmse=float(np.sqrt(energy / e.size)),
                residual_energy=energy, pearson=float(np.dot(pc, oc) / standard)
                if np.linalg.norm(pc) > norm_floor and np.linalg.norm(oc) > norm_floor else None)


def trace_error(pred, ref, norm_floor):
    ref_norm = np.linalg.norm(ref, axis=-1)
    valid = ref_norm > norm_floor
    err = np.linalg.norm(pred - ref, axis=-1)
    return np.divide(err, ref_norm, out=np.zeros_like(err), where=valid), valid, ref_norm


def forward(case, acoustic):
    z, s = acoustic[:, :1], acoustic[:, 1:]
    response = case.operator.interface_response(z, s, case.subsurface)
    refl, time, valid = response
    end = case.operator.recording_end_ms
    spill = valid & (time > end)
    late = dict(valid_interfaces=int(valid.sum()), interfaces_after_recording_end=int(spill.sum()),
                nonzero_reflections_after_end=int((spill & (refl != 0)).sum()),
                partly_deposited_after_end=int((spill & (time < end + case.operator.sample_interval_ms)
                                                 & (refl != 0)).sum()),
                max_valid_twt_ms=float(time[valid].max()) if valid.any() else None,
                affected_traces=int(spill.any(-1).sum()), recording_end_ms=end)
    return case.operator(z, s, case.subsurface), late


def pseudo_quality(name, truth, pred, candidate, keep):
    good = pred == truth
    for label in ("ALL", *range(-1, 14)):
        actual = np.ones_like(truth, dtype=bool) if label == "ALL" else truth == label
        declared = np.ones_like(truth, dtype=bool) if label == "ALL" else pred == label
        n = int((candidate & actual).sum())
        retained = int((keep & actual).sum())
        true_positives = int((keep & actual & declared & good).sum())
        emitted = int((keep & declared).sum())
        yield dict(arm=name, raw_label=label, candidates=n, retained=retained, rejected=n-retained,
                   correct=true_positives, wrong=retained-true_positives, predicted_label_count=emitted,
                   false_positive=emitted-true_positives, retention=safe_ratio(retained, n),
                   accuracy=safe_ratio(true_positives, retained), precision=safe_ratio(true_positives, emitted),
                   recall=safe_ratio(true_positives, n), correct_fraction=safe_ratio(true_positives, n),
                   wrong_fraction=safe_ratio(retained-true_positives, n), reject_fraction=safe_ratio(n-retained, n))


def transition_maps(prior, updated, truth):
    before = prior == truth
    after = updated == truth
    return {"wrong_to_right": ~before & after, "right_to_wrong": before & ~after,
            "wrong_to_other_wrong": ~before & ~after & (prior != updated),
            "wrong_unchanged": ~before & ~after & (prior == updated),
            "right_unchanged": before & after}


def pseudo_analysis(case, out, result):
    if case.truth is None or "Md" not in case.regions:
        return
    truth, md = xyz(case.truth), case.regions["Md"]
    definitions = dict(case.pseudo)
    if "D" in definitions and "stable_Z" in case.flags:
        definitions["Stable-Z only"] = (definitions["D"][0], md & case.flags["stable_Z"].numpy())
    for arm, (pred, keep) in definitions.items():
        result.quality.extend(pseudo_quality(arm, truth, pred, md, keep))
    comparison = [("D0-to-D", "D0", "D"), ("Prior-same-mask-to-Selected", "Prior-same-mask", "Selected"),
                  ("prior-to-updated on Md", "Prior on Md", "Md"),
                  ("Strong-prior-to-Strong", "Strong-prior", "Strong")]
    for label, a, b in comparison:
        if a not in definitions or b not in definitions:
            continue
        p0, k0 = definitions[a]
        p1, k1 = definitions[b]
        keep = k0 & k1
        for name, flag in transition_maps(p0, p1, truth).items():
            for cls in ("ALL", *np.unique(truth[keep]).tolist()):
                cls_keep = keep if cls == "ALL" else keep & (truth == cls)
                result.transitions.append(dict(comparison=label, transition=name, truth_raw_label=cls,
                                               scope="same retained positions", count=int((cls_keep & flag).sum()),
                                               denominator=int(cls_keep.sum())))
        changes = keep & (p0 != p1)
        if changes.any():
            tuples, counts = np.unique(np.stack([truth[changes], p0[changes], p1[changes]], axis=1),
                                       axis=0, return_counts=True)
            for (t, p, q), n in zip(tuples, counts):
                result.changed_classes.append(dict(comparison=label, truth_raw_label=t, prior_label=p,
                                                   updated_label=q, count=n))
    if "Selected" in definitions and "Stable-Z only" in definitions:
        pred, stable = definitions["Stable-Z only"]
        spatial_removed = stable & ~definitions["Selected"][1]
        for cls in ("ALL", *np.unique(truth[md]).tolist()):
            keep = stable if cls == "ALL" else stable & (truth == cls)
            for status, flag in (("removed_correct", pred == truth), ("removed_wrong", pred != truth)):
                result.transitions.append(dict(comparison="Stable-Z to Selected", transition=status,
                                               truth_raw_label=cls, scope="formerly stable positions",
                                               count=int((keep & spatial_removed & flag).sum()), denominator=int(keep.sum())))
    if "Selected" in definitions and "Matched-thinning" in definitions:
        m1, m2 = (definitions[k][1] for k in ("Selected", "Matched-thinning"))
        for cls in ("ALL", *np.unique(truth[md]).tolist()):
            keep = md if cls == "ALL" else md & (truth == cls)
            for status, mask in (("both", m1 & m2), ("Selected_only", m1 & ~m2), ("Matched_only", m2 & ~m1)):
                result.transitions.append(dict(comparison="Selected vs Matched-thinning", transition=status,
                                               truth_raw_label=cls, scope="candidate positions",
                                               count=int((keep & mask).sum()), denominator=int(keep.sum())))
    result.derived["region_masks"] = {}
    for name, m in case.regions.items():
        result.derived["region_masks"][name] = record_derived(
            out, "regions", name, m, "bool", "fixed retrospective domain", ["ASSET_AUDIT.json", name])


def classification_analysis(case, result):
    if case.truth is None:
        return
    truth = xyz(case.truth)
    target = case.geometry.get("raw_target")
    for arm, t in case.labels.items():
        pred = xyz(t)
        for region, mask in case.regions.items():
            if not mask.any():
                continue
            classes = np.unique(truth[mask])
            y = truth[mask]
            p = pred[mask]
            ious = [(int(((y == c) & (p == c)).sum()) / int(((y == c) | (p == c)).sum()))
                    for c in classes]
            metrics = dict(arm=arm, region=region, n=y.size, accuracy=float((p == y).mean()),
                           miou_truth_present=float(np.mean(ious)))
            if target is not None:
                metrics.update(target_metrics(pred == target, truth == target, mask))
            result.geology.append(metrics)
        if target is not None:
            body = pred == target
            c, n = ndimage.label(body, np.ones((3, 3, 3), dtype=bool))
            sizes = np.bincount(c.ravel())[1:]
            result.shape.append(dict(arm=arm, components_26=n, target_voxels=int(body.sum()),
                                     largest_component=int(sizes.max()) if sizes.size else 0,
                                     assd_m=surface_distance(body, truth == target, case.operator.cell_size_m)))


def codebook_analysis(case, result, gap_fraction):
    if case.truth is None or "Md" not in case.regions:
        return
    code = case.table[0, 1:].log().numpy()
    order = np.argsort(code)
    mid = (code[order][:-1] + code[order][1:]) / 2
    boundaries = dict(zip(order, zip(np.r_[-np.inf, mid], np.r_[mid, np.inf])))
    for c, (low, high) in boundaries.items():
        nearest_gap = np.min(np.abs(code[c] - np.delete(code, c)))
        result.codebook.append(dict(raw_class=c, codebook_impedance=float(np.exp(code[c])), log_impedance=code[c],
                                    nearest_low=float(low) if np.isfinite(low) else None,
                                    nearest_high=float(high) if np.isfinite(high) else None,
                                    stable_low=code[c] - gap_fraction * nearest_gap,
                                    stable_high=code[c] + gap_fraction * nearest_gap))
    truth = xyz(case.truth)
    for arm in ("A prior", *CONTINUOUS.values()):
        if arm not in result.properties:
            continue
        values = result.properties[arm]["log_Z"]
        distances = (case.fields[arm][:, :1].log() - case.table[0, 1:].log()[None, :, None, None, None]).abs()
        nearest = distances.argmin(1)[0].numpy()
        for region in ("underground", "Md", "Ms", "Md_rejected"):
            if region not in case.regions:
                continue
            mask = case.regions[region]
            for row in result.codebook:
                c = row["raw_class"]
                locations = mask & (truth == c)
                x = values[locations]
                if x.size:
                    result.classification.append(dict(
                        arm=arm, region=region, raw_class=c, n=x.size,
                        nearest_class_interval_hits=int((nearest[locations] == c).sum()),
                        stable_distance_interval_hits=int(((x >= row["stable_low"]) & (x <= row["stable_high"])).sum()),
                        log_Z_mean=float(x.mean()), log_Z_bias=float((x-code[c]).mean()),
                        log_Z_p05=float(np.quantile(x, .05)), log_Z_p50=float(np.median(x)),
                        log_Z_p95=float(np.quantile(x, .95))))


@dataclass
class Evaluation:
    properties: dict = field(default_factory=dict)
    traces: dict = field(default_factory=dict)
    trace_maps: dict = field(default_factory=dict)
    property_rows: list = field(default_factory=list)
    regional: list = field(default_factory=list)
    classwise: list = field(default_factory=list)
    impedance_changes: list = field(default_factory=list)
    seismic_rows: list = field(default_factory=list)
    windows: list = field(default_factory=list)
    quality: list = field(default_factory=list)
    transitions: list = field(default_factory=list)
    changed_classes: list = field(default_factory=list)
    geology: list = field(default_factory=list)
    shape: list = field(default_factory=list)
    summary: list = field(default_factory=list)
    classification: list = field(default_factory=list)
    codebook: list = field(default_factory=list)
    air: dict = field(default_factory=dict)
    derived: dict = field(default_factory=dict)
    saved_replay: dict = field(default_factory=dict)


def evaluate(case, out, gap_fraction):
    result = Evaluation()
    out.mkdir(parents=True, exist_ok=True)
    obs = xyz(case.observed) if case.observed is not None else None
    if obs is not None:
        # Amplitudes are dimensionless. Scale trace denominator floor to the largest observed trace norm.
        trace_floor = float(64 * np.finfo(obs.dtype).eps * max(1.0, np.linalg.norm(obs, axis=-1).max()))
    acoustics = dict(case.fields)
    acoustics.update({name: hard_field(t, case.table) for name, t in case.labels.items()})
    cached = {}
    for name, acoustic in acoustics.items():
        result.properties[name] = properties(acoustic)
        if case.subsurface is not None and name in case.labels:
            result.air[name] = xyz(case.labels[name] == -1) & xyz(case.subsurface)
        provenance = [case.provenance[name], "frozen full acoustic codebook"] if name in case.labels else [case.provenance[name]]
        acoustic_record = record_derived(
            out, "acoustic", name, acoustic, ["kg m^-2 s^-1", "s/m"],
            "frozen hard-label lookup" if name in case.labels else "verified saved acoustic field", provenance)
        result.derived[name] = {"acoustic": acoustic_record,
            "vp_density": record_derived(out, "vp_density", name,
                np.stack([result.properties[name][key] for key in ("Vp", "rho")]),
                ["m/s", "kg/m^3"], "Vp=1/s; rho=Z*s", [acoustic_record["path"]]),
        }
        if case.subsurface is None:
            continue
        ident = tensor_hash(acoustic)
        if ident not in cached:
            cached[ident] = forward(case, acoustic)
        traces, late = cached[ident]
        if name in case.saved_records or name == "Truth" and case.observed is not None:
            saved = case.saved_records.get(name, case.observed)
            difference = float((traces-saved).abs().max())
            result.saved_replay[name] = difference
            require(difference <= 1e-12, f"{case.name} {name} frozen forward replay max difference: {difference}")
        result.traces[name] = prediction = xyz(traces)
        result.derived[name]["seismic"] = record_derived(out, "seismic", name, traces, "dimensionless amplitude",
            "frozen XYZ acoustic forward on fixed true support", [acoustic_record["path"]])
        if obs is None:
            continue
        rel, valid, norms = trace_error(prediction, obs, trace_floor)
        result.trace_maps[name] = np.ma.array(rel, mask=~valid)
        result.derived[name]["trace_relative_l2"] = record_derived(
            out, "trace_relative_l2", name, rel, "dimensionless", "masked relative L2; zeros excluded by shared validity mask", provenance)
        summary = seismic_stats(prediction, obs, trace_floor)
        result.seismic_rows.append(dict(arm=name, **summary, undefined_trace_count=int((~valid).sum()),
                                        valid_trace_count=int(valid.sum()), **late))
        # Four fixed 100-sample windows on the historical 400-sample recording.
        for indices in np.array_split(np.arange(obs.shape[-1]), 4):
            result.windows.append(dict(arm=name, start_ms=case.time[indices[0]], end_ms=case.time[indices[-1]],
                                       **seismic_stats(prediction[..., indices], obs[..., indices], trace_floor)))
    if result.trace_maps:
        result.derived["trace_denominator"] = {
            "valid": record_derived(out, "trace_relative_l2", "valid", valid, "bool",
                                    f"observation norm > {trace_floor:.17g}", ["frozen observation"]),
            "norm": record_derived(out, "trace_relative_l2", "observation_norm", norms, "dimensionless amplitude",
                                   "L2 norm over full recording", ["frozen observation"]),
        }

    truth_prop = result.properties.get("Truth")
    if truth_prop is not None:
        truth = xyz(case.truth)
        full = case.regions["FULL"]
        prior = result.properties.get("A prior")
        baseline = np.abs(prior["Z"] - truth_prop["Z"]) if prior is not None else None
        for name, prop in result.properties.items():
            if baseline is not None:
                delta = np.abs(prop["Z"]-truth_prop["Z"]) - baseline
                for region, mask in case.regions.items():
                    vals = delta[mask]
                    result.impedance_changes.append(dict(
                        arm=name, region=region, n=vals.size, improved=int((vals < 0).sum()),
                        deteriorated=int((vals > 0).sum()), unchanged=int((vals == 0).sum()),
                        mean_delta_z=float(vals.mean()) if vals.size else None, units="kg m^-2 s^-1"))
            for quantity, unit in PROPERTIES.items():
                p, t = prop[quantity], truth_prop[quantity]
                for region, m in case.regions.items():
                    row = dict(arm=name, property=quantity, units=unit, **stats(p[m], t[m]))
                    result.regional.append(dict(row, region=region))
                    if region == "FULL":
                        result.property_rows.append(row)
                for cls in range(-1, 14):
                    m = full & (truth == cls)
                    result.classwise.append(dict(arm=name, property=quantity, units=unit, truth_raw_label=cls,
                                                 **stats(p[m], t[m])))
    classification_analysis(case, result)
    pseudo_analysis(case, out, result)
    codebook_analysis(case, result, gap_fraction)
    make_summary(result)
    write_metrics(out, result)
    return result


def make_summary(result):
    seismic = {r["arm"]: r for r in result.seismic_rows}
    physical = {(r["arm"], r["region"], r["property"]): r for r in result.regional}
    geology = {(r["arm"], r["region"]): r for r in result.geology}
    for arm in result.properties:
        r = seismic.get(arm, {})
        row = dict(arm=arm, stage=("continuous" if arm.startswith(("Updated", "A prior")) else
                                   "direct mechanism" if arm in DIRECT else "Flow" if arm in FLOW else "truth"),
                   seismic_relative_l2=r.get("relative_l2"), seismic_pearson=r.get("pearson"),
                   seismic_residual_energy=r.get("residual_energy"),
                   interfaces_after_recording_end=r.get("interfaces_after_recording_end"),
                   underground_air=int(result.air[arm].sum()) if arm in result.air else None)
        for region in ("FULL", "underground", "U", "cap", "raw9", "background"):
            g = geology.get((arm, region), {})
            row.update({f"{region}_target_iou": g.get("iou"), f"{region}_target_tp": g.get("tp"),
                        f"{region}_target_reference": g.get("reference_target"),
                        f"{region}_accuracy": g.get("accuracy")})
            for quantity in PROPERTIES:
                row[f"{region}_{quantity}_mae"] = physical.get((arm, region, quantity), {}).get("mae")
        result.summary.append(row)


def write_metrics(out, result):
    for name, rows in (
        ("property_errors", result.property_rows), ("seismic_errors", result.seismic_rows),
        ("regional_property_errors", result.regional), ("classwise_property_errors", result.classwise),
        ("impedance_error_changes", result.impedance_changes),
        ("pseudo_well_diagnostics", result.quality), ("error_transitions", result.transitions),
        ("physics_summary", result.summary), ("seismic_time_windows", result.windows),
        ("class_transition_detail", result.changed_classes), ("geology_metrics", result.geology),
        ("shape_metrics", result.shape), ("classification_intervals", result.classification), ("codebook_intervals", result.codebook)
    ):
        if rows:
            write_csv(out / "metrics" / f"{name}.csv", rows)
    write_json(out / "derived" / "INDEX.json", result.derived)


def historical_regression(case, result, metadata, audit):
    measured = {r["arm"]: r["relative_l2"] for r in result.seismic_rows}
    historical = {r["arm"]: r["relative_l2"] for r in metadata["evaluation"]["physics"]}
    historical.update({"A prior": metadata["inversion"]["relative_l2"]["A_prior"],
                       CONTINUOUS[1.0]: metadata["inversion"]["relative_l2"]["continuous_updated"]})
    historical["DIRECT_UPDATED"] = next(r["relative_l2"] for r in metadata["evaluation26"]["physical_errors"]
                                        if r["arm"] == "DIRECT_UPDATED")
    checks = []
    for arm, reference in historical.items():
        value = measured.get(arm)
        checks.append(dict(metric="seismic relative L2", arm=arm, actual=value, reference=reference,
                           absolute_tolerance=1e-10, passed=abs(value-reference) <= 1e-10 if value is not None else None))
    quality = {(q["arm"], q["raw_label"]): q for q in result.quality}
    for old in metadata["evaluation"]["quality"]:
        name = old["method"]
        for metric, cls, new in (
            ("candidates", "ALL", "candidates"), ("retained", "ALL", "retained"), ("wrong", "ALL", "wrong"),
            ("accuracy", "ALL", "accuracy"), ("fixed_target", 9, "candidates"),
            ("target_correct", 9, "correct"), ("target_wrong", 9, "wrong"), ("target_abstained", 9, "rejected"),
        ):
            value = quality.get((name, cls), {}).get(new)
            tolerance = 1e-12 if metric == "accuracy" else 0
            checks.append(dict(metric=metric, arm=name, actual=value, reference=old[metric],
                               absolute_tolerance=tolerance, passed=abs(value-old[metric]) <= tolerance
                               if value is not None else None))
    mask = case.regions.get("U")
    if case.truth is not None and mask is not None:
        actual = int((mask & (xyz(case.truth) == 9)).sum())
        row = next(r for r in metadata["evaluation"]["metrics"] if r["domain"] == "U")
        checks.append(dict(metric="U target denominator", actual=actual, reference=row["reference_target"],
                           absolute_tolerance=0, passed=actual == row["reference_target"]))
    for r in checks:
        if r["passed"] is not None:
            audit.check(f"historical regression {r.get('arm', 'Stage28')}/{r['metric']}", r["passed"])
    return checks
