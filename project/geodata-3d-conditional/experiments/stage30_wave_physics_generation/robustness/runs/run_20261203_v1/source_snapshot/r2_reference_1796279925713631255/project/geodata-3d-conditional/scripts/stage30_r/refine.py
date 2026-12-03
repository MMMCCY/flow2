"""R2 public calibration, isolated acquisition and continuation."""

import math
import time

import numpy as np
import torch

from scripts.stage30.common import NumericalError, ResourceLimit, device_setup, inputs, read_json, read_npz, read_pt, save_npz, write_json
from scripts.stage30.flow import Flow
from scripts.stage30.optimize import rms
from .continue_source import candidate_better, check_projection, gradient, original_states, relative_gain, score
from .diagnostics import cached_shot, energy, ratio, spectra
from .grid import Grid
from .objective import Training
from .support import budget_left, checked, inside, load_registered, register, resource_event, save_state
from .wave import FineAcoustic, high_bands, survey


def setup(parent, run, config, device, persist=False):
    old = read_json(parent / "RUN_CONFIG.json")
    public = read_npz(parent / "public/conditions.npz")
    base_meta = read_json(parent / "public/survey.json")
    base_survey = read_npz(parent / "public/survey.npz")
    engines, arrays = {}, {}
    for refinement in config["r2"]["fine_ratios"]:
        grid = Grid.make(base_meta, public, old, refinement, device)
        meta, values = survey(grid, base_survey, base_meta, old, config["r2"])
        wave = FineAcoustic(grid, meta, values, old)
        engines[refinement], arrays[refinement] = wave, values
        if persist:
            folder = run / "R2" / "public" / f"h_div_{refinement}"
            for name, payload in (("GRID.json", grid.specification()), ("SURVEY.json", meta)):
                if not (folder / name).exists():
                    write_json(folder / name, payload)
            data = folder / "survey_and_mapping.npz"
            if not data.exists():
                save_npz(data, **values, **grid.mapping_arrays())
    fine, observation = engines[2], engines[3]
    a, b = arrays[2], arrays[3]
    np.testing.assert_allclose(a["source_xyz_m"], b["source_xyz_m"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(a["receiver_xyz_m"], b["receiver_xyz_m"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(a["time_s"], b["time_s"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(a["receiver_mask"], b["receiver_mask"])
    spacing = math.gcd(fine.settings["stride"], observation.settings["stride"])
    indices = [a["source_unscaled"][::fine.settings["stride"] // spacing],
               b["source_unscaled"][::observation.settings["stride"] // spacing]]
    relative = float(np.max(np.abs(indices[0].astype(np.float64) - indices[1])) / np.max(np.abs(indices[0])))
    if relative > config["r2"]["source_agreement_max"]:
        raise NumericalError(f"The common-time physical wavelets differ by {relative}")
    return engines, arrays, old, public, relative


def production_candidates(run, parent):
    seal = read_json(run / "R1_SEALED.json")
    states = {}
    for seed in (42, 142):
        a, b, _, _ = original_states(parent, seed)
        states[seed] = {"A": a, "B30": b, "R1": load_registered(seal["seeds"][str(seed)], run)}
    return states


def public_calibration_model_names(run, parent):
    states = production_candidates(run, parent)
    names, models = {}, {}
    for seed, arms in states.items():
        for key in ("A", "R1"):
            name = f"seed{seed}_{key}"
            vp = arms[key]["vp"]
            unique = next((registered for registered, candidate in models.items() if torch.equal(candidate, vp)), name)
            names[name] = unique
            models[unique] = vp
    return names, models


def pair_records(folder, waves, name, vp, shot):
    data = {}
    for key, refinement in (("i", 2), ("o", 3)):
        data[key], _ = cached_shot(folder / key, waves[refinement], name, vp, shot)
    return data


def r2_calibrate(run, parent, config):
    started = time.monotonic()
    r1 = read_json(run / "R1_SEALED.json")
    if not (run / "R0/SEALED.json").is_file():
        raise FileNotFoundError("The R0 evaluator must finish before public R2 calibration")
    target = run / "R2_CALIBRATION_SEALED.json"
    if any(record["added_attempts"] < 8 for record in r1["seeds"].values()):
        write_json(target, {"status": "PARTIAL_RESOURCE_LIMIT", "reason": "two lawful R1 continuations not available"})
        return
    device = device_setup()
    waves, arrays, old, public, source_agreement = setup(parent, run, config, device, persist=True)
    obs = waves[3]
    bands = high_bands(obs.settings, config["r2"])
    cache = run / "R2/public/calibration_cache"
    selected = config["r2"]["calibration_shots"]
    if selected != [obs.settings["train_shots"][0], obs.settings["train_shots"][len(obs.settings["train_shots"]) // 2]]:
        raise NumericalError("Calibration shots differ from the frozen survey IDs")
    background = read_npz(parent / "public/velocity_background.npz")["vp"]
    names, cases = public_calibration_model_names(run, parent)
    eps = old["misfit"]["noisy_background_energy_epsilon"]
    gathered, rows = {}, []
    if budget_left(run, config["evaluation_reserve_seconds"]) < 600:
        write_json(target, {"status": "PARTIAL_RESOURCE_LIMIT", "reason": "insufficient time for complete public calibration"})
        return

    background_waves = {shot: pair_records(cache, waves, "Initial", background, shot) for shot in selected}
    for name, vp in cases.items():
        for shot in selected:
            actual = pair_records(cache, waves, name, vp, shot)
            bg = background_waves[shot]
            fine_delta = actual["i"].astype(np.float64) - bg["i"]
            truth_operator_delta = actual["o"].astype(np.float64) - bg["o"]
            residual = truth_operator_delta - fine_delta
            raw_error = actual["o"].astype(np.float64) - actual["i"]
            valid = arrays[3]["receiver_mask"][shot]
            tag = f"{name}_shot{shot:02}"
            gathered.update({f"{tag}_i": actual["i"], f"{tag}_o": actual["o"], f"{tag}_corrected": actual["i"].astype(np.float64) + bg["o"] - bg["i"],
                             f"{tag}_increment_i": fine_delta, f"{tag}_increment_o": truth_operator_delta})
            for band in ("M", "H"):
                denom = energy(truth_operator_delta, valid, bands, band)
                corrected, uncorrected = (energy(field, valid, bands, band) for field in (residual, raw_error))
                phase = spectra(bands.filter(torch.as_tensor(truth_operator_delta), band).numpy(),
                                bands.filter(torch.as_tensor(fine_delta), band).numpy(), valid, obs.settings["record_dt_s"])
                within = (phase["freq_hz"] >= 1) & (phase["freq_hz"] <= (5 if band == "M" else 8))
                weights = np.sqrt(phase["coarse_energy"] * phase["fin_energy"])[within]
                actual_phase = phase["phase_rms_rad"][within]
                valid_spectral = np.isfinite(actual_phase) & (weights > 0)
                rank = float(np.sqrt(np.average(actual_phase[valid_spectral] ** 2, weights=weights[valid_spectral]))) if np.any(valid_spectral) else None
                rows.append({"model": name, "shot": shot, "band": band, "increment_energy_o": denom, "corrected_energy": corrected,
                             "uncorrected_energy": uncorrected, "corrected_ratio": ratio(corrected, denom, eps),
                             "uncorrected_ratio": ratio(uncorrected, denom, eps), "phase_rms_rad": rank})
        print(f"R2 public calibration {name}: complete", flush=True)
    for shot, terms in background_waves.items():
        for key, array in terms.items():
            gathered[f"Initial_shot{shot:02}_{key}"] = array
    if not (cache.parent / "calibration_display.npz").exists():
        save_npz(cache.parent / "calibration_display.npz", **gathered)
    valid_rows = [row for row in rows if row["corrected_ratio"] is not None]
    high = [row for row in valid_rows if row["band"] == "H"]
    grouped = ratio(sum(row["corrected_energy"] for row in high), sum(row["increment_energy_o"] for row in high), eps)
    fail = [row for row in valid_rows if row["corrected_ratio"] > config["r2"]["max_individual_ratio"]]
    passed = grouped is not None and grouped <= config["r2"]["max_h_group_ratio"] and not fail

    constant = np.full(public["S"].shape, old["petrophysics"]["cover_vp_m_s"], dtype=np.float32)
    uniform = pair_records(cache, waves, "uniform_source_units", constant, selected[0])
    # Check the first physical arrival on the valid receiver nearest to the source.
    shot = selected[0]
    offsets = np.linalg.norm(arrays[3]["receiver_xyz_m"] - arrays[3]["source_xyz_m"][shot], axis=-1)
    valid = np.flatnonzero(arrays[3]["receiver_mask"][shot])
    rid = int(valid[np.argmin(offsets[valid])])
    time_axis = arrays[3]["time_s"]
    expected = old["wave"]["wavelet"]["nominal_delay_s"] + offsets[rid] / float(constant.flat[0])
    direct = (time_axis >= expected - .5) & (time_axis <= expected + .5)
    arrivals = {key: {"time_s": float(time_axis[direct][np.argmax(np.abs(gather[rid, direct]))]),
                      "absolute_peak": float(np.max(np.abs(gather[rid, direct])))}
                for key, gather in uniform.items()}
    if not all(value["absolute_peak"] > 0 for value in arrivals.values()):
        raise NumericalError("Homogeneous source convention produced a zero direct arrival")

    if passed:
        for shot in obs.settings["train_shots"]:
            if shot not in background_waves:
                if budget_left(run, config["evaluation_reserve_seconds"]) <= 240:
                    write_json(target, {"status": "PARTIAL_RESOURCE_LIMIT", "reason": "unable to finish public background correction",
                                        "rows": rows, "high_group_ratio": grouped, "shots": selected})
                    return
                background_waves[shot] = pair_records(cache, waves, "Initial", background, shot)
        order = obs.settings["train_shots"]
        fo = np.stack([background_waves[shot]["o"] for shot in order])
        fi = np.stack([background_waves[shot]["i"] for shot in order])
        data = run / "R2/public/correction.npz"
        if not data.exists():
            save_npz(data, shots=np.asarray(order), bg_o=fo, bg_i=fi, delta0=(fo.astype(np.float64) - fi).astype(np.float32))
        correction = register(data, run)
    else:
        correction = None
    reason = ("public thresholds passed" if passed else
              "no non-degenerate high-band public increment was available" if grouped is None else
              "H aggregate corrected ratio exceeded registered bound" if grouped > config["r2"]["max_h_group_ratio"] else
              "a per-model/shot M/H corrected ratio exceeded registered bound")
    write_json(target, {"status": "PASSED" if passed else "BLOCKED_DISCRETIZATION",
              "reason": reason,
              "high_group_ratio": grouped, "limit_high_group": config["r2"]["max_h_group_ratio"],
              "limit_model_shot_band": config["r2"]["max_individual_ratio"], "failures": fail,
              "rows": rows, "public_model_identity": names, "shots": selected, "correction": correction,
              "source_shared_samples_max_relative_difference": source_agreement,
              "homogeneous_source_units": {"shot": shot if not passed else selected[0], "receiver": rid, "expected_peak_time_s": expected, **arrivals,
                    "peak_o_over_i": arrivals["o"]["absolute_peak"] / arrivals["i"]["absolute_peak"]},
              "new_truth_access": False, "wave_call_counts": {str(k): w.calls for k,w in waves.items()}, "elapsed_s": time.monotonic() - started})


def generate_noise(clean, background, mask, train, bands, cfg, eps):
    random = np.random.default_rng(np.random.SeedSequence([cfg["noise_seed"], cfg["noise_seed_namespace"]]))
    n0 = bands.filter(torch.from_numpy(random.standard_normal(clean.shape)), "H")
    clean64 = torch.as_tensor(clean, dtype=torch.float64)
    validity = torch.as_tensor(mask)
    signal = clean64[train] - torch.as_tensor(background, dtype=torch.float64)
    signal_e = float(bands.energy(signal, validity[train], "H"))
    n0_e = float(bands.energy(n0[train], validity[train], "H"))
    if not all(math.isfinite(value) and value > eps for value in (signal_e, n0_e)):
        raise NumericalError(f"Cannot calibrate degenerate R2 SNR: {signal_e}, {n0_e}")
    alpha = math.sqrt(signal_e / n0_e) * 10 ** (-cfg["snr_db"] / 20)
    injected = alpha * n0
    observed = (clean64 + injected).float()
    realized = observed.double() - clean64
    noise_e = float(bands.energy(realized[train], validity[train], "H"))
    actual = 10 * math.log10(signal_e / noise_e)
    if abs(actual - cfg["snr_db"]) > cfg["snr_tolerance_db"]:
        raise NumericalError(f"R2 actual train SNR differs from registered tolerance: {actual}")
    denominators = {name: float(bands.energy(observed[train].double() - torch.as_tensor(background, dtype=torch.float64),
                                            validity[train], name)) for name in bands.windows}
    if any(not math.isfinite(energy) or energy <= eps for energy in denominators.values()):
        raise NumericalError(f"Degenerate R2 C_b: {denominators}")
    return observed.numpy(), realized.numpy(), injected.numpy(), {
        "alpha": alpha, "snr_train_h_db": actual, "signal_h_energy": signal_e,
        "realized_noise_h_energy": noise_e, "unit_noise_h_energy": n0_e,
        "denominators": {name: value + eps for name, value in denominators.items()},
    }


def r2_observe(run, parent, config):
    from .evaluate import load_private_verification
    load_private_verification(run)
    device = device_setup()
    waves, arrays, old, _, _ = setup(parent, run, config, device)
    fine = waves[3]
    bands = high_bands(fine.settings, config["r2"])
    cal = read_json(run / "R2_CALIBRATION_SEALED.json")
    correction = read_npz(checked(inside(run, cal["correction"]["asset"]), cal["correction"]["sha256"]))
    private = run / "R2/private"
    truth = read_npz(parent / "private/truth.npz")["vp"]
    truth = torch.as_tensor(truth, device=device)
    snapshots = private / "wavefield_snapshots.npz"
    train = fine.settings["train_shots"]
    hold = fine.settings["heldout_shots"]
    count = len(fine.locations)
    if budget_left(run, config["evaluation_reserve_seconds"]) < 20 * count:
        write_json(run / "R2/OBSERVATION_SEALED.json", {"status": "PARTIAL_RESOURCE_LIMIT", "reason": "insufficient budget for full observation split"})
        return
    units = "scalar wavefield amplitude in Deepwave code units"
    collected = {}
    forward_seconds = []
    interval = round(1.0 / fine.settings["dt_solver_s"])
    captures = {interval * second: second for second in (2, 3, 4, 5)}

    def capture(state):
        if state.step in captures:
            collected[f"second_{captures[state.step]}"] = state.get_wavefield("wavefield_0", view="inner", mode="read").cpu().numpy().copy()

    clean = []
    with torch.no_grad():
        for shot in range(count):
            path = private / "observations" / f"shot{shot:02}.npz"
            if path.exists():
                value = read_npz(path)["clean"]
            else:
                started = time.monotonic()
                value = fine.forward(truth, shot, callback=capture if shot == train[0] else None, frequency=interval).cpu().numpy()
                forward_seconds.append(time.monotonic() - started)
                if len(collected) == len(captures) and not snapshots.exists():
                    save_npz(snapshots, **collected, steps=np.array(list(captures)), times_s=np.array(list(captures)) * fine.settings["dt_solver_s"],
                             shot=np.array(shot), spacing_depth_y_x_m=np.asarray(fine.grid.spacing))
                save_npz(path, clean=value)
            clean.append(value)
            print(f"R2 observation {shot+1}/{count}", flush=True)
    clean = np.stack(clean)
    if correction["shots"].tolist() != train:
        raise NumericalError("Background correction order differs from train shot IDs")
    noisy, realized, injected, diagnostics = generate_noise(
        clean, correction["bg_o"], arrays[3]["receiver_mask"], train, bands, config["r2"], old["misfit"]["noisy_background_energy_epsilon"]
    )
    public_data = run / "R2/public/train.npz"
    private_data = private / "observations.npz"
    heldout = private / "heldout.npz"
    items = ((public_data, {"noisy": noisy[train], "shots": np.asarray(train), "delta0": correction["delta0"],
                            "denominators": np.array([diagnostics["denominators"][name] for name in ("L", "M", "H")])}),
             (private_data, {"clean": clean, "realized_noise": realized, "injected_noise": injected}),
             (heldout, {"noisy": noisy[hold], "shots": np.asarray(hold)}))
    for path, value in items:
        if not path.exists():
            save_npz(path, **value)
    write_json(private / "NOISE.json", diagnostics)
    write_json(run / "R2/OBSERVATION_SEALED.json", {"status": "COMPLETED", "train": register(public_data, run),
              "capture": {"status": "COMPLETED", **register(snapshots, run), "units": units} if snapshots.is_file()
                         else {"status": "UNAVAILABLE_NOT_SAVED"}, "wave_calls": fine.calls,
              "forward_seconds_h_div_3": forward_seconds})


def live_training(run, waves, config):
    from .support import AssetError
    observe = read_json(run / "R2/OBSERVATION_SEALED.json")
    if observe["status"] != "COMPLETED":
        raise AssetError("Complete new observation seal is required")
    training = observe["train"]
    records = read_npz(checked(inside(run, training["asset"]), training["sha256"]))
    wave = waves[2]
    meta = wave.settings
    if records["shots"].tolist() != meta["train_shots"]:
        raise NumericalError("Corrected R2 training IDs differ from the survey")
    dev = wave.mask.device
    bands = high_bands(meta, config["r2"])
    return Training(wave, bands, meta["train_shots"], meta["train_groups"], torch.as_tensor(records["noisy"], device=dev),
                    dict(zip(("L", "M", "H"), records["denominators"], strict=True)), "H",
                    dict(zip(meta["train_shots"], torch.as_tensor(records["delta0"], device=dev), strict=True)))


def source_checkpoint(run, path, runtime, training, source, z0, endpoint, tau, predictions=False):
    with torch.no_grad():
        raw, effective, vp = runtime.decode(endpoint)
        registered, gathers = score(runtime, training, source, z0, endpoint, predictions)
    save_state(path, {"source": source.detach().cpu(), "endpoint": endpoint.detach().cpu(), "raw": raw.cpu(),
                      "effective": effective.cpu(), "vp": vp.cpu(), "score": registered,
                      "train_predictions_uncorrected_i": gathers, "train_shots": training.shots, "temperature": tau})
    return {**register(path, run), "score": registered}


def r2_optimize(run, parent, config):
    from .checks import fine_gradient_checks
    from .invert import r2_fwi

    observe = read_json(run / "R2/OBSERVATION_SEALED.json")
    final_path = run / "R2_SEALED.json"
    if observe["status"] != "COMPLETED":
        write_json(final_path, {"status": observe["status"], "reason": observe["reason"], "optimization_started": False})
        return

    device = device_setup()
    waves, arrays, old, public, _ = setup(parent, run, config, device)
    training = live_training(run, waves, config)
    runtime = Flow(inputs(parent, "generate"), old, device)
    r2_cfg = config["r2"]
    r1 = read_json(run / "R1_SEALED.json")
    if runtime.before_entries != r1["model"]["after_entries"]:
        raise NumericalError("R2 weight identity differs from R1")
    settings = config["acceptance"]
    metadata = run / "R2/NUMERICAL_CHECKS.json"
    available = budget_left(run, config["evaluation_reserve_seconds"])
    if available < 600:
        write_json(final_path, {"status": "PARTIAL_RESOURCE_LIMIT", "reason": "insufficient budget for fine gradient and evaluation",
                              "optimization_started": False})
        return
    bg = read_npz(parent / "public/velocity_background.npz")["vp"]
    try:
        if metadata.exists():
            timing = read_json(metadata)
            training.wave.segments = timing["plan"]["selected_segments"]
            training.wave.storage = timing["plan"]["selected_storage"]
        else:
            timing = fine_gradient_checks(run, training.wave, training, bg, training.shots[0], config, old)
    except (NumericalError, ResourceLimit, torch.cuda.OutOfMemoryError) as error:
        status = "FAILED_NUMERICS" if isinstance(error, NumericalError) else "PARTIAL_RESOURCE_LIMIT"
        write_json(final_path, {"status": status, "reason": str(error), "optimization_started": False})
        return
    wall_start = time.time()
    h2_forward = timing.get("no_gradient_forward_seconds", timing["forward_seconds"])
    h3_forward = float(np.median(observe["forward_seconds_h_div_3"])) if observe.get("forward_seconds_h_div_3") else 4 * h2_forward
    minimum_update = 4 * timing["gradient_seconds"] + 38
    full_score = 12 * h2_forward
    engine_estimate = config["resource_margin"] * (minimum_update + full_score / 6)
    # Twelve potential distinct velocities, including background and up to
    # three independent FWI controls. Public cache contributes 20 per grid.
    evaluation_waves = (16 * 12 - 20) * (h2_forward + h3_forward) + 16 * h2_forward
    reference_waves = (16 * 9 - 20) * (h2_forward + h3_forward) + 16 * h2_forward
    reserve = max(config["evaluation_reserve_seconds"], evaluation_waves * config["resource_margin"] + 600)
    deadline = time.time() + budget_left(run, reserve)
    planning_file = run / "R2/SCHEDULE.json"
    if not planning_file.exists():
        write_json(planning_file, {"planned_at_epoch_s": wall_start, "deadline_epoch_s": deadline,
                   "physical_gradient_seconds": timing["gradient_seconds"], "full_score_seconds_estimate": full_score,
                   "initial_update_seconds_estimate": engine_estimate, "reserve_for_final_evaluation_and_figures_seconds": reserve,
                   "h2_no_grad_forward_seconds": h2_forward, "h3_no_grad_forward_seconds": h3_forward,
                   "alternating_stage_seed_order": [[stage["id"], seed] for stage in r2_cfg["stages"] for seed in config["seeds"]]})
    else:
        deadline = read_json(planning_file)["deadline_epoch_s"]
    if deadline - time.time() < 2 * (engine_estimate * 12 + full_score * 6):
        reference_needed = reference_waves * config["resource_margin"] + 900.
        reference_available = budget_left(run)
        write_json(final_path, {"status": "PARTIAL_RESOURCE_LIMIT",
                              "reason": "cannot fund both seeds minimum M/H attempts and independent physical evaluation",
                              "optimization_started": False, "elapsed_s": time.time() - wall_start,
                              "reference_evaluation_feasible": reference_available >= reference_needed,
                              "reference_evaluation_estimated_seconds": reference_needed,
                              "seconds_available_after_numerical_checks": reference_available})
        return

    arms = production_candidates(run, parent)
    best, states, histories = {}, {}, {}
    tau = r2_cfg["temperature"]
    for seed, models in arms.items():
        folder = run / "R2" / f"seed{seed}"
        z0 = models["A"]["source"].to(device)
        options = []
        for name, state in models.items():
            asset = folder / f"{name}_initial.pt"
            if asset.exists():
                obj = {**register(asset, run), "score": read_pt(asset)["score"]}
            else:
                obj = source_checkpoint(run, asset, runtime, training, state["source"].to(device), z0,
                                        state["endpoint"].to(device), tau)
            options.append({"name": name, **obj})
        states[seed] = models["R1"]["source"].to(device), z0, models["R1"]["endpoint"].to(device)
        best[seed], histories[seed] = options, []

    partial = False
    age = {seed: 0 for seed in config["seeds"]}
    holders = {}
    for stage_id, stage in enumerate(r2_cfg["stages"]):
        for seed_id, seed in enumerate(config["seeds"]):
            initial_source, z0, endpoint = states[seed]
            folder = run / "R2" / f"seed{seed}"
            saved = folder / f"{stage['id']}_resume.pt"
            source = initial_source.clone().requires_grad_(True)
            opt = torch.optim.Adam([source], lr=stage["lr"], betas=(.9,.999), eps=1e-8)
            rows, stage_candidates = [], []
            if saved.exists():
                record = read_pt(saved)
                with torch.no_grad():
                    source.copy_(record["source"])
                endpoint = record["endpoint"].to(device)
                opt.load_state_dict(record["optimizer"])
                rows, stage_candidates = record["trace"], record["candidates"]
                torch.set_rng_state(record["cpu_rng"])
                torch.cuda.set_rng_state(record["cuda_rng"])
            stop_path = folder / f"{stage['id']}_SEAL.json"
            limit = stage["attempts"]
            if stage_id <= 1:
                unstarted_h = (2 * r2_cfg["stages"][1]["minimum"] if stage_id == 0 else 0)
                next_seed = stage["minimum"] if seed_id == 0 else 0
                bound = deadline - (unstarted_h + next_seed) * engine_estimate
            else:
                bound = deadline - (r2_cfg["stages"][2]["minimum"] * engine_estimate if seed_id == 0 else 0)
            if stop_path.exists():
                existing = read_json(stop_path)
                histories[seed].append(existing)
                age[seed] += len(rows)
                best[seed].extend(stage_candidates)
                states[seed] = source.detach(), z0, endpoint
                partial |= existing["status"] == "RESOURCE_LIMITED"
                continue
            reason = "ATTEMPT_CAP"
            scorings = [row["score"]["total_hard"] for row in best[seed] + stage_candidates]
            h_previous = sum(len(block["attempts"]) for block in histories[seed] if block["band"] == "H")
            for step in range(len(rows) + 1, limit + 1):
                if time.time() + engine_estimate + full_score >= bound:
                    reason = "RESOURCE_LIMITED"
                    partial = True
                    break
                t = time.monotonic()
                nfe, calls, adjoints = runtime.nfe, training.wave.calls, training.adjoints
                prior_labels = runtime.decode(endpoint)[1]
                shots = training.groups[(age[seed] + step - 1) % len(training.groups)]
                preserved = source.detach().clone(), endpoint
                opt.zero_grad(set_to_none=True)
                try:
                    row, _ = gradient(runtime, training, source, z0, endpoint,
                                      {**stage, "temperature": tau}, shots, old)
                except NumericalError as error:
                    row = {"rejected_numerics": str(error)}
                else:
                    from copy import deepcopy
                    prev_optimizer = deepcopy(opt.state_dict())
                    opt.step()
                    runtime.project_source(source, z0)
                    if not torch.isfinite(source).all():
                        row["rejected_numerics"] = "nonfinite projected source"
                        with torch.no_grad():
                            source.copy_(preserved[0])
                        opt.load_state_dict(prev_optimizer)
                    else:
                        with torch.no_grad():
                            endpoint, _ = runtime.solve(source)
                        check_projection(runtime, source, z0)
                row.update(attempt=step, shots=shots, stage=stage["id"], band=stage["band"], lr=stage["lr"],
                           source_rms_shift=rms((source - z0)[runtime.free]),
                           effective_changed=int((runtime.decode(endpoint)[1] != prior_labels).sum()),
                           flow_calls=runtime.nfe - nfe, physical_forwards=training.wave.calls - calls,
                           physical_vjps=training.adjoints - adjoints, seconds=time.monotonic() - t)
                rows.append(row)
                if not holders:
                    holders["first"] = row["seconds"]
                    floor = config["resource_margin"] * (row["seconds"] + full_score / 6)
                    engine_estimate = max(engine_estimate, floor)
                    resource_event(run, "R2_first_update", seconds=row["seconds"], updated_expected_attempt_seconds=engine_estimate)
                if step % 6 == 0 or step == limit:
                    path = folder / f"{stage['id']}_{step:02}_candidate.pt"
                    candidate = source_checkpoint(run, path, runtime, training, source, z0, endpoint, tau)
                    stage_candidates.append({"name": f"{stage['id']}_{step:02}", "checkpoint_step": step, **candidate})
                    scorings.append(candidate["score"]["total_hard"])
                    if stage["band"] == "H" and h_previous + step >= 12 and step >= stage["minimum"] and len(scorings) >= 3:
                        progress = relative_gain(min(scorings[:-2]), min(scorings))
                        if progress < settings["plateau_relative"]:
                            reason = "H_TRAINING_PLATEAU"
                save_state(saved, {"source": source.detach().cpu(), "endpoint": endpoint.detach().cpu(), "optimizer": opt.state_dict(),
                                   "trace": rows, "candidates": stage_candidates, "cpu_rng": torch.get_rng_state(),
                                   "cuda_rng": torch.cuda.get_rng_state(), "protocol_sha256": file_sha256(run / "PROTOCOL.json")})
                print(f"R2 seed{seed} {stage['id']} {step}/{limit}: {row['seconds']:.1f} s", flush=True)
                if reason == "H_TRAINING_PLATEAU":
                    break
            if rows and (not stage_candidates or stage_candidates[-1]["checkpoint_step"] != len(rows)):
                name = f"{stage['id']}_last"
                stage_candidates.append({"name": name, "checkpoint_step": len(rows), **source_checkpoint(
                    run, folder / (name + ".pt"), runtime, training, source, z0, endpoint, tau)})
                state = read_pt(saved)
                state["candidates"] = stage_candidates
                save_state(saved, state)
            status = {"status": reason, "band": stage["band"], "stage": stage["id"], "attempts": rows}
            write_json(stop_path, status)
            histories[seed].append(status)
            states[seed] = source.detach(), z0, endpoint
            age[seed] += len(rows)
            best[seed].extend(stage_candidates)
    records = {}
    for seed in config["seeds"]:
        choices = best[seed]
        chosen = choices[0]
        for entry in choices[1:]:
            if candidate_better(chosen["score"]["total_hard"], entry["score"]["total_hard"], settings):
                chosen = entry
        result = load_registered(chosen, run)
        folder = run / "R2" / f"seed{seed}"
        records[str(seed)] = {**source_checkpoint(run, folder / "selected.pt", runtime, training,
                                                  result["source"].to(device), states[seed][1],
                                                  result["endpoint"].to(device), tau, predictions=True),
                              "selected": chosen["name"], "trace": histories[seed], "candidates": choices}
    model = runtime.verify()
    del runtime
    torch.cuda.empty_cache()
    r2_fwi(run, parent, config, training, old, public, device, deadline, time.time() - wall_start)
    write_json(final_path, {"status": "PARTIAL_RESOURCE_LIMIT" if partial else "COMPLETED", "seeds": records, "model": model,
                           "gradient_strategy": "exact time segmentation", "actual_attempts": age,
                           "wave_calls": training.wave.calls, "adjoint_calls": training.adjoints,
                           "segment_recomputes": training.wave.segment_recompute_calls, "elapsed_s": time.time() - wall_start})


def r2_band_statistics(prediction, observed, background, masks, offsets_m, thresholds, bands, eps):
    residual = prediction.astype(np.float64) - observed
    reference = observed.astype(np.float64) - background
    rows = []
    for band in bands.windows:
        energy_by_trace = [bands.filter(torch.as_tensor(item, dtype=torch.float64), band).square().sum(dim=-1).numpy()
                           for item in (residual, reference)]
        for subset, include in (("all", masks), ("near", masks & (offsets_m < thresholds[0])),
                                ("middle", masks & (offsets_m >= thresholds[0]) & (offsets_m < thresholds[1])),
                                ("far", masks & (offsets_m >= thresholds[1]))):
            numbers = [np.where(include, values, 0.).sum(axis=1) for values in energy_by_trace]
            rows.append({"band": band, "offset": subset, "summary": {"energy": float(numbers[0].sum()),
                         "normalizer": float(numbers[1].sum()), "R": ratio(numbers[0].sum(), numbers[1].sum(), eps)},
                         "by_shot": [{"energy": float(a), "normalizer": float(b), "R": ratio(a,b,eps)}
                                     for a,b in zip(*numbers)]})
    return rows


def evaluate_r2(run, parent, config, seal):
    from .evaluate import geology, load_private_verification, scientific_status
    from .invert import historical_velocity
    from scripts.stage30.postprocess import csv_file

    load_private_verification(run)
    waves, arrays, old, public, _ = setup(parent, run, config, device_setup())
    truth_asset = read_npz(parent / "private/truth.npz")
    truth_obs = read_npz(run / "R2/private/observations.npz")
    initial_v = read_npz(parent / "public/velocity_background.npz")["vp"]
    train = read_npz(run / "R2/public/train.npz")
    hold = read_npz(run / "R2/private/heldout.npz")
    valid = arrays[3]["receiver_mask"]
    offsets = np.linalg.norm(arrays[3]["source_xyz_m"][:, None] - arrays[3]["receiver_xyz_m"][None], axis=-1)
    thresholds = np.quantile(offsets[valid], [1/3, 2/3])
    bands = high_bands(waves[3].settings, config["r2"])
    eps = old["misfit"]["noisy_background_energy_epsilon"]
    old_arms = production_candidates(run, parent)
    has_r2 = "seeds" in seal
    if has_r2:
        for seed, cases in old_arms.items():
            cases["R2"] = load_registered(seal["seeds"][str(seed)], run)
    limits_by_seed = geology(run, public, truth_asset, old_arms, "R2") if has_r2 else None
    fwi = {"old_F": historical_velocity(parent)}
    for key, seal_path in (("R1_FWI", "R1/FWI_SEALED.json"), ("R2_FWI", "R2/FWI_SEALED.json")):
        if (run / seal_path).exists():
            fwi[key] = load_registered(read_json(run / seal_path), run)["vp"]
    unknown = public["S"] & ~public["M0"]
    fwi_error = {}
    for key, velocity in {"Initial": initial_v, **fwi}.items():
        error = np.asarray(velocity)[unknown].astype(np.float64) - truth_asset["vp"][unknown]
        fwi_error[key] = {"MAE_m_s": float(np.abs(error).mean()), "RMSE_m_s": float(np.sqrt(np.mean(error ** 2)))}

    unique = {}
    physical = {}
    diagnosis, display, data_rows = {}, {}, []
    cache = run / "R2" / "evaluation_cache"
    cal_cache = run / "R2" / "public" / "calibration_cache"
    cal = read_json(run / "R2_CALIBRATION_SEALED.json")
    shots_by_split = {"train": train, "heldout": hold}
    for seed, cases in old_arms.items():
        velocities = {"Initial": initial_v, **fwi, **{name: arm["vp"] for name,arm in cases.items()}}
        physical[str(seed)] = {}
        for split, record in shots_by_split.items():
            selected = record["shots"]
            observations = record["noisy"]
            display[f"{split}_shots"] = selected
            display[f"{split}_observed"] = observations
            raw = {}
            for name, vp in velocities.items():
                label = f"seed{seed}_{name}" if name not in ("Initial", *fwi) else name
                current = torch.as_tensor(vp)
                dedup = next((key for key,value in unique.items() if torch.equal(value,current)), label)
                unique.setdefault(dedup, current)
                raw[name] = {"i": [], "o": []}
                cache_name = cal["public_model_identity"].get(label, label)
                for shot in selected:
                    for key, refinement in (("i",2), ("o",3)):
                        calibrated = cal_cache / key / f"{cache_name}_shot{int(shot):02}.npz"
                        if calibrated.is_file():
                            values = read_npz(calibrated)["record"]
                        else:
                            if budget_left(run, 700) <= 0 and not (cache / key / f"{dedup}_shot{int(shot):02}.npz").is_file():
                                raise ResourceLimit("Stopped new-model reference propagation to retain time for the delivery")
                            values, _ = cached_shot(cache / key, waves[refinement], dedup, current, int(shot))
                        raw[name][key].append(values)
                for key in raw[name]:
                    raw[name][key] = np.stack(raw[name][key])
                print(f"R2 independent evaluation seed {seed} {split} {name}: {len(selected)} shots", flush=True)
            background = raw["Initial"]
            offset = background["o"].astype(np.float64) - background["i"]
            masks = valid[selected]
            physical[str(seed)][split] = {}
            for name, terms in raw.items():
                predictions = {"R_corr": terms["i"].astype(np.float64) + offset, "R_o": terms["o"]}
                physical[str(seed)][split][name] = {}
                for measure, prediction in predictions.items():
                    label = f"seed{seed}_{split}_{name}_{measure}"
                    display[label] = prediction.astype(np.float32)
                    by_row = r2_band_statistics(prediction, observations, background["o"], masks, offsets[selected], thresholds, bands, eps)
                    for row in by_row:
                        for shot, value in zip(selected, row.pop("by_shot"), strict=True):
                            data_rows.append({"seed":seed, "split":split, "model":name, "metric":measure, "band":row["band"],
                                              "offset":row["offset"], "shot":int(shot), **value})
                        data_rows.append({"seed":seed, "split":split, "model":name, "metric":measure, "band":row["band"],
                                          "offset":row["offset"], "shot":"ALL", **row["summary"]})
                    physical[str(seed)][split][name][measure] = next(
                        row["summary"]["R"] for row in by_row if row["band"] == "H" and row["offset"] == "all"
                    )
            if split not in diagnosis:
                truth_i = np.stack([cached_shot(cache / "i", waves[2], "True", truth_asset["vp"], int(shot))[0] for shot in selected])
                true_o = truth_obs["clean"][selected]
                mismatch = truth_i.astype(np.float64) + offset - true_o
                noise = truth_obs["realized_noise"][selected]
                h_out = {}
                for band in bands.windows:
                    e_sig = energy(true_o.astype(np.float64) - background["o"], masks, bands, band)
                    e_noise = energy(noise, masks, bands, band)
                    e_mismatch = energy(mismatch, masks, bands, band)
                    sample_count = int(masks.sum()) * true_o.shape[-1]
                    h_out[band] = {"R_mismatch_truth": ratio(e_mismatch,e_sig,eps), "mismatch_vs_noise": ratio(e_mismatch,e_noise,eps),
                                   "truth_increment_energy": e_sig, "noise_energy": e_noise, "mismatch_energy": e_mismatch,
                                   "snr_db": 10*math.log10(e_sig/e_noise) if min(e_sig,e_noise)>eps else None,
                                   "filtered_noise_rms": math.sqrt(e_noise/sample_count),
                                   "realized_noise_rms": math.sqrt(float(np.sum(np.square(noise) * masks[...,None]))/sample_count)}
                    band_rows = r2_band_statistics(truth_i.astype(np.float64)+offset, true_o, background["o"], masks, offsets[selected], thresholds, bands, eps)
                    for row in (entry for entry in band_rows if entry["band"] == band):
                        for shot, value in zip(selected, row["by_shot"], strict=True):
                            data_rows.append({"seed":"all", "split":split, "model":"True", "metric":"R_mismatch_truth",
                                              "band":band, "offset":row["offset"], "shot":int(shot), **value})
                diagnosis[split] = h_out
    decisions = {}
    for seed, predicted in physical.items() if has_r2 else ():
        models = limits_by_seed["effective"][seed]["models"]
        fits, held = predicted["train"], predicted["heldout"]
        checks = {"Rcorr_train_decreased": fits["R2"]["R_corr"] < fits["R1"]["R_corr"],
                  "Ro_heldout_not_worse": held["R2"]["R_o"] <= held["R1"]["R_o"],
                  "truth_discrete_mismatch_le_limit": all(row["H"]["R_mismatch_truth"] is not None and
                        row["H"]["R_mismatch_truth"] <= config["r2"]["model_mismatch_limit"] for row in diagnosis.values())}
        decisions[seed] = scientific_status(models["R1"], models["R2"], held["R1"]["R_o"], held["R2"]["R_o"],
                                            config["evaluation"], seal["status"] != "COMPLETED", checks)
    from geoviz.export import export_arrays
    asset = export_arrays(run / "evaluation" / "R2_waves", "prediction", display)
    csv_file(run / "evaluation/R2_physical.csv", data_rows)
    return {"physical": physical, "truth_mismatch": diagnosis, "scores": decisions, "reference_only": not has_r2,
            "predictions": asset, "fwi_errors": fwi_error, "wave_call_counts": {str(k): wave.calls for k,wave in waves.items()},
            **({"geology": limits_by_seed} if has_r2 else {})}


def r2_reference(run, parent, config):
    """Recover the preregistered no-gradient subset after the fine adjoint failed."""
    seal = read_json(run / "R2_SEALED.json")
    observation = read_json(run / "R2/OBSERVATION_SEALED.json")
    target = run / "evaluation/R2_REFERENCE.json"
    if "seeds" in seal or seal["status"] != "PARTIAL_RESOURCE_LIMIT" or observation["status"] != "COMPLETED":
        raise ResourceLimit("Reference recovery requires complete observations and a resource-stopped R2 optimization")
    ticks = sorted(path.stat().st_mtime for path in (run / "R2/private/observations").glob("shot*.npz"))
    h3 = float(np.median(np.diff(ticks)))
    h2 = read_json(run / "R0/SEALED.json")["plan"]["shot_forward_seconds"]
    compute = ((16 * 9 - 20) * (h2 + h3) + 16 * h2) * config["resource_margin"]
    schedule = {"h2_measured_seconds": h2, "h3_median_shot_interval_seconds": h3,
                "estimated_seconds_including_margin": compute, "delivery_seconds_remaining": budget_left(run),
                "output_reserve_seconds": 900}
    if budget_left(run) <= compute + schedule["output_reserve_seconds"]:
        write_json(target, {"status": "PARTIAL_RESOURCE_LIMIT", "schedule": schedule, "reason": "insufficient remaining time for a complete split evaluation"})
        return
    resource_event(run, "R2_reference_recovery", **schedule)
    begin = time.monotonic()
    try:
        raw = evaluate_r2(run, parent, config, seal)
    except ResourceLimit as error:
        write_json(target, {"status": "PARTIAL_RESOURCE_LIMIT", "schedule": schedule, "reason": str(error)})
        return
    write_json(target, {"status": "COMPLETED", "schedule": schedule, "elapsed_s": time.monotonic() - begin,
                        "optimization_status": seal["status"], **raw})
