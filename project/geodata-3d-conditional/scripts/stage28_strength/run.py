"""Paired strength comparison of partial pseudo-wells on three synthetic cases."""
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

from guidance.seismic_inversion import labels_to_clean_prior_acoustic, invert_acoustic_member, parse_inversion_config
from scripts.stage21.run import initial_noise, sample_native
from scripts.stage23.evaluate import sealed_prediction
from scripts.stage26.common import (
    CHECKPOINT, CHECKPOINT_SHA, EXPECTED_MODEL, OLD, PROJECT, REPO, ROOT, SPACING,
    check_condition, classify_impedance, file_hash, git_snapshot, hard_labels_to_acoustic,
    read_json, save_tensor, setup, sources, tensor_hash, utc, verify_tensor, well_mask, write_json,
)
from scripts.stage28_selective_pseudo_wells.run import classify_stability, condition, support_mask

S21 = PROJECT / "experiments/stage21v2_dense_virtual_boreholes/run_20261016_v1"
S28 = PROJECT / "experiments/stage28_selective_pseudo_wells/run_20261111_v1"
CASES = ("laccolith", "fullgeo_case02", "fullgeo_case03")
SEEDS = (42, 142, 242)
ARMS = ("A", "Stage28", "Strong", "Strong-prior")
FACTORS = (1.0, 0.5, 2.0)
RULE = dict(distance_fraction=0.25, min_component_columns=4, min_vertical_segment=2)
SHAPE = (1, 1, 64, 64, 64)


def save(out, name, value):
    return save_tensor(out / (name + ".pt"), value)


def support_at_least_four(nominal, stable):
    mask = np.zeros(stable.shape, dtype=bool)
    for c in range(14):
        components, count = ndimage.label((stable & (nominal == c)).numpy())
        x, y, z = components.nonzero()
        pairs = np.unique(components[x, y, z].astype(np.int64) * 4096 + x * 64 + y)
        column_counts = np.bincount(pairs // 4096, minlength=count + 1)
        mask |= column_counts[components] >= RULE["min_component_columns"]
    return torch.from_numpy(mask)


def keep_segments(extra, labels):
    retained = torch.zeros_like(extra)
    adjacent = extra[..., :-1] & extra[..., 1:] & (labels[..., :-1] == labels[..., 1:])
    retained[..., :-1] |= adjacent
    retained[..., 1:] |= adjacent
    return retained


def smoke():
    stable = torch.zeros((5, 5, 5), dtype=torch.bool)
    stable[:4, 0, 0] = True
    stable[:3, 3, 3] = True
    label = torch.zeros_like(stable, dtype=torch.long)
    assert support_at_least_four(label, stable).sum() == 4
    mask = torch.tensor([True, False, True, True, True, True, False])
    labels = torch.tensor([1, 1, 3, 3, 2, 3, 3])
    assert keep_segments(mask, labels).tolist() == [False, False, True, True, False, False, False]


def signature():
    src = [Path(__file__).resolve(), PROJECT / "scripts/stage28_selective_pseudo_wells/run.py"]
    return {**sources(), **{str(p.relative_to(REPO)): file_hash(p) for p in src}}


def old_a(case, seed, noise):
    if case == "laccolith" and seed == 42:
        folder = OLD / "arms/A/predictions/seed42"
    else:
        folder = S21 / f"predictions/{case}/seed{seed}/A_9"
        if case == "laccolith" or not folder.is_dir():
            return None
    receipt, _ = sealed_prediction(folder)
    assert receipt["base_hash_before"] == receipt["base_hash_after"] == EXPECTED_MODEL
    assert receipt["initial_noise_tensor_sha256"] == tensor_hash(noise)
    assert receipt.get("historical_velocity_evaluations", receipt["velocity_evaluations"]) == 32
    assert receipt.get("seed", receipt.get("source_seed")) == seed
    return receipt["prediction"]


def protect(out, phase):
    """Only the synthesis phase can see labels to create synthetic observations."""
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if writing and (PROJECT / "experiments") in p.parents and out not in p.parents:
            raise PermissionError(f"Read-only previous assets: {p}")
        if phase in ("prepare", "sample"):
            if {"truth", "evaluation_registry.json", "GEOMETRY.json"}.intersection(p.parts):
                raise PermissionError(f"Truth denied: {p}")
        if phase == "sample" and {"numerical", "observation", "preprocessing", "physics"}.intersection(p.parts):
            raise PermissionError(f"Observations/fields denied during sampling: {p}")
    sys.addaudithook(audit)


def synthesize(out):
    protect(out, "synthesize")
    smoke()
    out.mkdir(parents=True)
    configs = read_json(ROOT / "INPUT_FREEZE.json")["config_sha256"]
    assert all(file_hash(ROOT / "configs" / name) == sha for name, sha in configs.items())
    write_json(out / "PROTOCOL.json", dict(
        git=git_snapshot(), frozen_at_utc=utc(), source_sha256=signature(), cases=CASES, seeds=SEEDS, arms=ARMS,
        strong_rule=RULE, old_rule=dict(distance_fraction=.4, min_component_columns=2, min_vertical_segment=1),
        inversion_factors=FACTORS, configs=configs, model_hash=EXPECTED_MODEL, checkpoint_sha256=CHECKPOINT_SHA,
        prior="each case uses its A seed42 fixed slowness and starting impedance for all three generation seeds",
        evaluation_domain="original-free outside all 512-layout candidate voxels, fixed by case",
        design="one joint strengthening policy; control uses same Strong mask with prior labels; no parameter sweep",
        max_new_nfe=32*len(ARMS)*len(SEEDS)*len(CASES), max_new_inversions=6,
    ))
    table, operator = setup()
    evaluation = read_json(S21 / "evaluation_registry.json")["cases"]
    registry = read_json(S21 / "inference_registry.json")["conditions"]
    for case in CASES[1:]:
        er = evaluation[case]
        geom = read_json(PROJECT / f"experiments/full_structuralgeo_benchmark/cases/{case}/manifest.json")
        assert np.allclose(np.diff(geom["bounds"], axis=1).ravel()/63, [SPACING]*3)
        truth = verify_tensor(er["truth"])
        orig = check_condition(registry[case]["A_9"])
        sub = ~(orig["mask"] & (orig["values"] == -1))
        assert torch.equal(sub, truth != -1)
        assert torch.equal(orig["values"][orig["mask"]], truth[orig["mask"]])
        field = hard_labels_to_acoustic(truth, table)
        with torch.no_grad():
            obs = operator(field[:, :1], field[:, 1:], sub)
        assert obs.shape == (1, 1, 64, 64, 400) and torch.isfinite(obs).all()
        write_json(out / "observation" / f"{case}.json", dict(
            observation=save(out, f"observation/{case}", obs),
            truth_source=er["truth"], codebook_sha256=configs["acoustic_codebook.json"],
            operator_sha256=configs["observation_config.json"], sampling="8 ms, 25 Hz, no extra noise",
        ))
        print("SYNTHESIZED", case, flush=True)


def prepare(out):
    protect(out, "prepare")
    p = read_json(out / "PROTOCOL.json")
    assert p["source_sha256"] == signature()
    table, operator = setup()
    default = parse_inversion_config(read_json(ROOT / "configs/inversion_config.json"))
    freeze = read_json(ROOT / "INPUT_FREEZE.json")
    st26inv = read_json(ROOT / "INVERSION_STATE.json")["assets"]
    st26cond = read_json(ROOT / "CONDITIONS_FROZEN.json")["conditions"]
    st28sel = read_json(S28 / "SELECTION.json")
    registry = read_json(S21 / "inference_registry.json")["conditions"]
    prediction_old = read_json(S28 / "PREDICTIONS_FROZEN.json")["new"]
    records, reuse = {}, {}
    for case in CASES:
        t0 = time.monotonic()
        case_out = out / case
        case_out.mkdir()
        is_cap = case == "laccolith"
        layout = read_json((ROOT if is_cap else S21) / "layout.json")
        orig_record = freeze["original_conditions"] if is_cap else registry[case]["A_9"]
        orig = check_condition(orig_record)
        mv, m0 = orig["values"], orig["mask"]
        sub = ~(m0 & (mv == -1))
        held = well_mask(layout["holdout"])
        md = well_mask(layout["levels"]["512"]) & sub & ~m0
        assert not (md & held).any()
        priors = {}
        for seed in SEEDS:
            noise = initial_noise(seed, 15, (64,)*3)
            priors[str(seed)] = old_a(case, seed, noise)
            if is_cap and seed == 42:
                assert torch.equal(noise, verify_tensor(freeze["noise"]))
        assert priors["42"] is not None
        if is_cap:
            assert torch.equal(md, check_condition(st26cond["D"])["mask"] & ~m0)
            prior = verify_tensor(st26inv["prior_exact"])
            fields = [verify_tensor(st26inv["updated"])] + [verify_tensor(x["asset"]) for x in st28sel["perturbations"]]
            assert [x["factor"] for x in st28sel["perturbations"]] == list(FACTORS[1:])
            calls = []
        else:
            obs = verify_tensor(read_json(out / "observation" / f"{case}.json")["observation"])
            a42 = verify_tensor(priors["42"])
            prior, _ = labels_to_clean_prior_acoustic(a42, table, sub)
            targets = hard_labels_to_acoustic(mv, table)
            fields, calls = [], []
            for factor in FACTORS:
                config = replace(default, prior_relative_weight=factor*default.prior_relative_weight,
                                 vertical_smoothness_relative_weight=factor*default.vertical_smoothness_relative_weight)
                start = time.monotonic()
                exact, updated, _, diag = invert_acoustic_member(
                    prior, observed_seismic=obs, subsurface_mask=sub, condition_target=targets,
                    condition_mask=m0, property_table=table, forward_operator=operator, config=config,
                )
                assert torch.equal(exact[:, 1:], updated[:, 1:])
                assert torch.equal(updated[m0.expand_as(updated)], targets[m0.expand_as(targets)])
                fields.append(updated)
                calls.append(dict(factor=factor, config=asdict(config), diagnostics=diag, seconds=time.monotonic()-start,
                                  updated=save(case_out, f"numerical/updated_{factor}", updated)))
                write_json(case_out / "INVERSIONS.json", calls)
                if factor == 1.0:
                    prior_exact = exact
                else:
                    assert torch.equal(exact, prior_exact)
            prior = prior_exact
        assert all(torch.isfinite(x).all() and (x[:, 0] > 0).all() and torch.equal(prior[:, 1], x[:, 1]) for x in fields)
        v0 = classify_impedance(prior, table, sub, mv, m0)
        vd = classify_impedance(fields[0], table, sub, mv, m0)
        nominal, stable, flags = classify_stability(fields, table, (sub & ~m0)[0, 0], .4)
        _, strict, _ = classify_stability(fields, table, (sub & ~m0)[0, 0], RULE["distance_fraction"])
        old_support = support_mask(nominal, stable)
        strong_support = support_at_least_four(nominal, strict)
        assert not (strict & ~stable).any()
        regular = md & old_support[None, None]
        distance_only = md & strict[None, None]
        supported = md & strong_support[None, None]
        strong = keep_segments(supported, vd)
        assert not (strong & ~regular).any() and torch.equal(nominal[stable], vd[0, 0][stable])
        if is_cap:
            assert torch.equal(regular[0, 0], verify_tensor(st28sel["flags"]["Ms"]))
        cuts = dict(Md=md, Stage28=regular, Strong=strong, stricter_distance=distance_only,
                    after_wider_support=supported)
        records[case] = dict(
            Md=save(case_out, "masks/Md", md), original=orig_record,
            masks={k: save(case_out, f"masks/{k}", mask) for k, mask in cuts.items() if k != "Md"},
            counts={k: int(mask.sum()) for k, mask in cuts.items()}, held=save(case_out, "masks/holdout", held),
            prior_labels=save(case_out, "labels/prior", v0), updated_labels=save(case_out, "labels/updated", vd),
            nominal_distance=save(case_out, "numerical/nominal_distance", flags["min_distance"][0]),
            perturbed_distance_max=save(case_out, "numerical/perturbed_distance_max", flags["min_distance"].amax(0)),
            inputs=dict(layout_sha256=file_hash((ROOT if is_cap else S21)/"layout.json"), prior_prediction=priors["42"],
                        inversion_calls=calls, elapsed_seconds=time.monotonic()-t0),
        )
        c = {"A": orig_record}
        for arm, extra, labels in (("Stage28", regular, vd), ("Strong", strong, vd), ("Strong-prior", strong, v0)):
            values, mask = condition(mv, m0, labels, extra)
            assert not (extra & held).any() and (values[extra] >= 0).all() and (values[extra] < 14).all()
            c[arm] = dict(values=save(case_out, f"conditions/{arm}/values", values),
                          mask=save(case_out, f"conditions/{arm}/mask", mask),
                          original_values=orig_record["original_values"], original_mask=orig_record["original_mask"])
            check_condition(c[arm])
        if is_cap:
            historical = check_condition(read_json(S28/"CONDITIONS_FROZEN.json")["conditions"]["Selected"])
            assert torch.equal(historical["values"], verify_tensor(c["Stage28"]["values"]))
        records[case]["conditions"] = c
        reuse[case] = {seed: {"A": a} if a is not None else {} for seed, a in priors.items()}
        if is_cap:
            reuse[case]["42"]["Stage28"] = prediction_old["Selected"]["prediction"]
        print("PREPARED", case, records[case]["counts"], flush=True)
    write_json(out / "INPUTS.json", records)
    write_json(out / "CONDITIONS_FROZEN.json", dict(sealed_at_utc=utc(),
               protocol_sha256=file_hash(out/"PROTOCOL.json"), inputs_sha256=file_hash(out/"INPUTS.json"),
               conditions={case: records[case]["conditions"] for case in CASES}, reuse=reuse))


def sample(out):
    protect(out, "sample")
    from guidance.dflow import model_state_dict_hashes
    from model_train_sh_inference_cond import Geo3DStochInterp
    import inference_runtime as runtime

    seal = read_json(out / "CONDITIONS_FROZEN.json")
    assert seal["protocol_sha256"] == file_hash(out/"PROTOCOL.json") and seal["inputs_sha256"] == file_hash(out/"INPUTS.json")
    assert signature() == read_json(out / "PROTOCOL.json")["source_sha256"]
    assert file_hash(REPO / CHECKPOINT) == CHECKPOINT_SHA
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model, report = runtime.load_model_with_weight_policy(Geo3DStochInterp, REPO / CHECKPOINT,
                                                         map_location="cuda", weight_source="ema")
    assert report["ema_entry_count"] == 411 and report["ema_excluded_frozen_parameters"] == ["embedding.weight"]
    model.requires_grad_(False).eval().float().cuda()
    identity = model_state_dict_hashes(model)
    assert identity[0] == EXPECTED_MODEL
    run = dict(model_hash=identity[0], torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), weight_report=report, predictions={})
    for case in CASES:
        c = {k: check_condition(v) for k, v in seal["conditions"][case].items()}
        run["predictions"][case] = {}
        for seed in SEEDS:
            noise = initial_noise(seed, 15, (64,)*3)
            group = {}
            for arm in ARMS:
                ts = c[arm]
                prediction = seal["reuse"][case][str(seed)].get(arm)
                alias = next((k for k in group if torch.equal(c[k]["mask"], ts["mask"])
                              and torch.equal(c[k]["values"], ts["values"])), None)
                state = dict(case=case, arm=arm, seed=seed, nfe=0, noise_sha256=tensor_hash(noise))
                if prediction is not None:
                    state.update(prediction=prediction, reused=True)
                    pred = verify_tensor(prediction)
                elif alias is not None:
                    pred = verify_tensor(group[alias]["prediction"])
                    state.update(prediction=group[alias]["prediction"], alias=alias)
                else:
                    start = time.monotonic()
                    def count(_, __):
                        state["nfe"] += 1
                        if state["nfe"] > 32:
                            raise RuntimeError("NFE budget")
                    handle = model.net.register_forward_pre_hook(count)
                    try:
                        with torch.no_grad(), torch.autocast("cuda", enabled=False):
                            pred, continuous, trace = sample_native(model, noise.cuda(), ts["values"].cuda(), ts["mask"].cuda(), 32)
                        del continuous
                        state["prediction"] = save(out, f"{case}/predictions/{seed}/{arm}/labels", pred)
                        state["seconds"] = time.monotonic()-start
                        assert len(trace) == state["nfe"] == 32 and model_state_dict_hashes(model) == identity
                        write_json(out / case / f"predictions/{seed}/{arm}/trace.json", trace)
                    finally:
                        handle.remove()
                assert not ((pred != ts["values"]) & ts["mask"]).any()
                group[arm] = state
                write_json(out / case / f"predictions/{seed}/{arm}/receipt.json", state)
                print("SAMPLE", case, seed, arm, state["nfe"], flush=True)
            run["predictions"][case][str(seed)] = group
    run["new_nfe"] = sum(s["nfe"] for case in run["predictions"].values() for seed in case.values() for s in seed.values())
    run["conditions_sha256"] = file_hash(out / "CONDITIONS_FROZEN.json")
    run["sealed_at_utc"] = utc()
    write_json(out / "PREDICTIONS_FROZEN.json", run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("synthesize", "prepare", "sample"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.parent == PROJECT / "experiments/stage28_strength"
    torch.set_num_threads(4)
    {"synthesize": synthesize, "prepare": prepare, "sample": sample}[args.phase](out)


if __name__ == "__main__":
    main()
