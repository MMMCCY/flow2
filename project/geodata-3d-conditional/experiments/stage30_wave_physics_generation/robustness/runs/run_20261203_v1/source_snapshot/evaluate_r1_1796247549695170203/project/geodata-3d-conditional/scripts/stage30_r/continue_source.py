"""Full-batch hard-score continuation with reversible Adam proposals."""

from copy import deepcopy
import math
import time

import torch

from scripts.stage30.common import NumericalError, device_setup, file_sha256, inputs, read_json, read_pt, save_pt, write_json
from scripts.stage30.flow import Flow, baseline_state
from scripts.stage30.optimize import region_masks, rms
from .objective import Training
from .support import checked, inside, parent_source, register, resource_event, save_state


def relative_gain(previous, current):
    return (previous - current) / max(abs(previous), 1e-30)


def improved(previous, current, cfg):
    threshold = (cfg["absolute_decrease_near_zero"] if abs(previous) < cfg["near_zero_objective"]
                 else cfg["relative_decrease"] * abs(previous))
    return previous - current > threshold


def candidate_better(previous, current, cfg):
    return relative_gain(previous, current) > cfg["tie_relative"]


def objective(value, regularizer):
    return {"data_hard": value, "regularizer": regularizer, "total_hard": value + regularizer}


@torch.no_grad()
def score(runtime, data, source, z0, endpoint, save_predictions=False):
    _, _, vp = runtime.decode(endpoint)
    fit, predictions = data.score(vp, save_predictions)
    return objective(fit, float(runtime.regularization(source, z0))), predictions


def endpoint_diff(actual, expected, actual_vp, expected_vp, config):
    errors = {"endpoint_max_abs": float((actual.detach() - expected).abs().max()),
              "vp_relative_l2": float((actual_vp.detach() - expected_vp).norm() / expected_vp.norm())}
    if (errors["endpoint_max_abs"] > config["endpoint_recompute_max_abs_tolerance"]
            or errors["vp_relative_l2"] > config["vp_recompute_relative_l2_tolerance"]):
        raise NumericalError(f"Recomputed original Flow endpoint or Vp deviated: {errors}")
    return errors


def original_states(parent, seed):
    root = parent_source(parent, seed)
    a, a_seal = baseline_state(root)
    b_seal = read_json(root / "GENERATION_SEALED.json")
    b = read_pt(checked(inside(root, b_seal["asset"]), b_seal["sha256"]))
    return a, b, a_seal, b_seal


def gradient(runtime, data, source, z0, endpoint, stage, shots, original_cfg):
    tau = stage["temperature"]
    free = runtime.free[0, 0]
    with torch.no_grad():
        _, hard, _, expected_labels, q, cosine = runtime.properties(endpoint, tau, "hard_ste")
        top = cosine.topk(2, dim=0).values
        quantiles = hard.new_tensor([0.1, 0.5, 0.9, 0.99])
        qmax = q.amax(0)[free]
        row = {"q_max_ge_0p99_fraction": float((qmax >= .99).float().mean()),
               "q_max_quantiles": torch.quantile(qmax, quantiles).tolist(),
               "cosine_gap_quantiles": torch.quantile((top[0] - top[1])[free], quantiles).tolist()}
        del q, cosine, top, qmax
    start_wave = time.monotonic()
    data_value, physical = data.vjp(hard, shots, stage["band"])
    torch.cuda.synchronize()
    row["wave_vjp_s"] = time.monotonic() - start_wave
    torch.cuda.empty_cache()
    start_flow = time.monotonic()
    recomputed, _ = runtime.solve(source)
    velocity, _, _, _, _, _ = runtime.properties(recomputed, tau, "hard_ste")
    row.update(endpoint_diff(recomputed, endpoint, velocity, hard, original_cfg["acceptance"]))
    vel_vjp, = torch.autograd.grad(velocity, recomputed, physical)
    src_data, = torch.autograd.grad(recomputed, source, vel_vjp)
    regularizer = runtime.regularization(source, z0)
    src_reg, = torch.autograd.grad(regularizer, source)
    src_data.mul_(runtime.free)
    source.grad = src_data + src_reg
    if not torch.isfinite(source.grad).all() or not torch.isfinite(physical).all():
        raise NumericalError("Nonfinite separated source VJP")
    edges, interior = region_masks(free, original_cfg["evaluation"]["boundary_gradient_band_cells"])
    row.update({
        "batch_data": data_value, "vp_gradient_rms": rms(physical[free]), "endpoint_gradient_rms": rms(vel_vjp[runtime.free]),
        "source_data_gradient_rms": rms(src_data[runtime.free]), "source_regularizer_gradient_rms": rms(src_reg[runtime.free]),
        "edge_vp_gradient_rms": rms(physical[edges]), "interior_vp_gradient_rms": rms(physical[interior]),
        "flow_source_vjp_s": time.monotonic() - start_flow,
    })
    if row["vp_gradient_rms"] <= 0 or row["source_data_gradient_rms"] <= 0:
        raise NumericalError("Degenerate source or physical VJP")
    return row, expected_labels


@torch.no_grad()
def solve_trial(runtime, data, source, z0):
    endpoint, _ = runtime.solve(source)
    tested, _ = score(runtime, data, source, z0, endpoint)
    return endpoint, tested


@torch.no_grad()
def save_candidate(path, runtime, data, source, z0, endpoint, tau, hard_predictions=True):
    raw, effective, hard = runtime.decode(endpoint)
    _, _, soft, _, _, _ = runtime.properties(endpoint, tau, "soft")
    value, predicted = data.score(hard, hard_predictions)
    soft_value, _ = data.score(soft)
    registered = objective(value, float(runtime.regularization(source, z0)))
    registered.update(data_soft=soft_value, soft_hard_gap=value - soft_value)
    save_state(path, {"source": source.detach().cpu(), "endpoint": endpoint.detach().cpu(),
                     "raw": raw.cpu(), "effective": effective.cpu(), "vp": hard.cpu(),
                     "train_predictions": predicted, "score": registered, "temperature": tau,
                     "train_shots": data.shots})
    return registered


def check_projection(runtime, source, z0):
    if torch.any(source.detach()[~runtime.free] != z0[~runtime.free]):
        raise NumericalError("Projection changed fixed sources")
    if rms((source.detach() - z0)[runtime.free]) > 0.350001:
        raise NumericalError("Source is outside the original RMS trust region")


def initialize_seed(run, parent, seed, runtime, data, original_cfg, cfg):
    folder = run / "R1" / f"seed{seed}"
    path = folder / "initial.json"
    a, b, a_seal, b_seal = original_states(parent, seed)
    if a_seal["model"]["before_entries"] != runtime.before_entries or b_seal["model"]["after_entries"] != runtime.before_entries:
        raise NumericalError("Loaded EMA parameters do not match historical entries")
    z0, z, endpoint = a["source"].to(runtime.device), b["source"].to(runtime.device), b["endpoint"].to(runtime.device)
    check_projection(runtime, z, z0)
    if path.exists():
        return z0, z, endpoint, read_json(path)
    with torch.no_grad():
        recomputed, _ = runtime.solve(z)
        check = endpoint_diff(recomputed, endpoint, runtime.decode(recomputed)[2], b["vp"].to(runtime.device),
                              original_cfg["acceptance"])
        for state in (a, b):
            raw, effective, vp = runtime.decode(state["endpoint"].to(runtime.device))
            for key, got in (("raw", raw), ("effective", effective), ("vp", vp)):
                if not torch.equal(state[key], got.cpu()):
                    raise NumericalError(f"Archived exact decode mismatch: seed {seed}, {key}")
        initial_b, _ = score(runtime, data, z, z0, endpoint)
        initial_a, _ = score(runtime, data, z0, z0, a["endpoint"].to(runtime.device))
        archived = b_seal["chosen"]
        for field in initial_b:
            if not math.isclose(initial_b[field], archived[field], rel_tol=cfg["historical_score_rtol"], abs_tol=1e-10):
                raise NumericalError(f"seed {seed} B30 {field} differs from archived score")
    state = {"A": initial_a, "B30": initial_b, "check": check,
             "source_rms_shift": rms((z - z0)[runtime.free]), "comparison": "new scores against old B30 seal"}
    write_json(path, state)
    return z0, z, endpoint, state


def optimizer_state(optimizer, source, endpoint, score_row, history, accepted, rejected, halvings, runtime, data, plan_sha):
    return {"source": source.detach().cpu(), "endpoint": endpoint.detach().cpu(), "optimizer": optimizer.state_dict(),
            "score": score_row, "history": history, "accepted": accepted, "consecutive_rejections": rejected,
            "lr_halvings": halvings, "next_attempt": len(history) + 1, "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(), "program_calls": [runtime.nfe, data.wave.calls, data.adjoints],
            "plan_sha256": plan_sha}


def continuation_block(run, folder, stage, runtime, data, initial_source, z0, initial_endpoint, initial_score,
                       cfg, original_cfg, deadline, starting_attempt, first_timing):
    state_path = folder / f"{stage['id']}_resume.pt"
    result_path = folder / f"{stage['id']}_sealed.json"
    if result_path.exists():
        return read_json(result_path)
    plan_sha = file_sha256(run / "PROTOCOL.json")
    start_counts = runtime.nfe, data.wave.calls, data.adjoints
    source = initial_source.detach().clone().requires_grad_(True)
    endpoint, current = initial_endpoint, initial_score
    optimizer = torch.optim.Adam([source], lr=stage["lr"], betas=(.9, .999), eps=1e-8)
    history, accepted, rejected, halvings = [], 0, 0, 0
    if state_path.exists():
        prior = read_pt(state_path)
        if prior["plan_sha256"] != plan_sha:
            raise NumericalError("Checkpoint protocol identity changed")
        source.data.copy_(prior["source"])
        endpoint, current = prior["endpoint"].to(runtime.device), prior["score"]
        optimizer.load_state_dict(prior["optimizer"])
        history, accepted, rejected, halvings = (prior[key] for key in ("history", "accepted", "consecutive_rejections", "lr_halvings"))
        torch.set_rng_state(prior["cpu_rng"])
        torch.cuda.set_rng_state(prior["cuda_rng"])
    else:
        actual, _ = score(runtime, data, source, z0, endpoint)
        if not math.isclose(actual["total_hard"], current["total_hard"], rel_tol=cfg["historical_score_rtol"], abs_tol=1e-10):
            raise NumericalError(f"Opening score for {stage['id']} differs from committed candidate")
        current = actual

    stop = "ATTEMPT_CAP"
    for number in range(len(history) + 1, stage["attempts"] + 1):
        estimate = max(first_timing or 0, *(row["seconds"] for row in history[-3:]), 0)
        if time.time() + 1.2 * (estimate or 45) >= deadline:
            stop = "RESOURCE_LIMITED"
            break
        started = time.monotonic()
        if rejected and rejected % cfg["lr_rejection_interval"] == 0 and halvings < cfg["max_lr_halvings"]:
            group = optimizer.param_groups[0]
            group["lr"] = max(cfg["minimum_lr"], group["lr"] / 2)
            halvings += 1
        lr = optimizer.param_groups[0]["lr"]
        nfe, calls, adjoints = runtime.nfe, data.wave.calls, data.adjoints
        torch.cuda.reset_peak_memory_stats()
        previous_score, before = current, source.detach().clone()
        opt_before = deepcopy(optimizer.state_dict())
        optimizer.zero_grad(set_to_none=True)
        row, labels_before = gradient(runtime, data, source, z0, endpoint, stage, data.shots, original_cfg)
        optimizer.step()
        direction = source.detach() - before
        tested_values, accepted_step = [], False
        for fraction in (1.0, 0.5):
            with torch.no_grad():
                source.copy_(before + fraction * direction)
                runtime.project_source(source, z0)
            trial_endpoint, tested = solve_trial(runtime, data, source, z0)
            tested_values.append({"step_fraction": fraction, **tested})
            if improved(previous_score["total_hard"], tested["total_hard"], cfg):
                endpoint, current, accepted_step = trial_endpoint, tested, True
                break
        if accepted_step:
            rejected = 0
            accepted += 1
        else:
            rejected += 1
            optimizer.load_state_dict(opt_before)
            with torch.no_grad():
                source.copy_(before)
        check_projection(runtime, source, z0)
        torch.cuda.synchronize()
        raw, labels_after, _ = runtime.decode(endpoint)
        edge, interior = region_masks(runtime.free[0, 0], original_cfg["evaluation"]["boundary_gradient_band_cells"])
        changed = labels_before != labels_after
        row.update(number=number, cumulative_attempt=starting_attempt + number, accepted=accepted_step, lr=lr,
                   decision="full_or_half_improved" if accepted_step else "hard_objective_did_not_decrease",
                   age_consecutive_reject=rejected, lr_halvings=halvings, **current, proposed_scores=tested_values,
                   edge_changed=int((changed & edge).sum()), interior_changed=int((changed & interior).sum()),
                   effective_changed=int((changed & runtime.free[0, 0]).sum()),
                   raw_air_corrections=int(((raw == -1) & runtime.support).sum()), shots=data.shots,
                   source_rms_shift=rms((source.detach() - z0)[runtime.free]), flow_nfe=runtime.nfe - nfe,
                   forward_calls=data.wave.calls - calls, adjoint_calls=data.adjoints - adjoints,
                   seconds=time.monotonic() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
        history.append(row)
        save_state(state_path, optimizer_state(optimizer, source, endpoint, current, history, accepted,
                                               rejected, halvings, runtime, data, plan_sha))
        if number == 1:
            resource_event(run, "R1_first_update", seed=folder.name, block=stage["id"], seconds=row["seconds"],
                           estimated_full_budget_s=row["seconds"] * 144 * 1.2, first_physical_gradient=data.first_gradient)
        print(f"{folder.name} {stage['id']} {number:02d}: E={current['total_hard']:.8g} {'accepted' if accepted_step else 'rejected'} {row['seconds']:.1f}s", flush=True)
        if number % 8 == 0:
            save_candidate(folder / f"{stage['id']}_{number:02d}_representative.pt", runtime, data, source, z0, endpoint, stage["temperature"])
        if number >= stage["minimum"]:
            first = (history[-cfg["plateau_window"]]["proposed_scores"][0]["total_hard"]
                     if len(history) < cfg["plateau_window"] else
                     (initial_score["total_hard"] if len(history) == cfg["plateau_window"]
                      else history[-cfg["plateau_window"] - 1]["total_hard"]))
            if relative_gain(first, current["total_hard"]) < cfg["plateau_relative"] or rejected >= cfg["stop_rejection_count"]:
                stop = "TRAINING_PLATEAU" if rejected < cfg["stop_rejection_count"] else "CONSECUTIVE_REJECTIONS"
                break

    end_path = folder / f"{stage['id']}_final.pt"
    scored = save_candidate(end_path, runtime, data, source, z0, endpoint, stage["temperature"])
    latest = {"status": stop, "attempts": len(history), "accepted": accepted, "history": history,
              **register(end_path, run), "score": scored, "block": stage["id"],
              "program_call_increment": [now - before for now, before in zip(
                  (runtime.nfe, data.wave.calls, data.adjoints), start_counts)]}
    write_json(result_path, latest)
    return latest


def r1(run, parent, config):
    device = device_setup()
    old = read_json(parent / "RUN_CONFIG.json")
    runtime = Flow(inputs(parent, "generate"), old, device)
    training = Training.old(parent, old, device)
    settings = config["acceptance"]
    seeds = config["seeds"]
    plan_path = run / "R1" / "SCHEDULE.json"
    if not plan_path.exists():
        end = read_json(run / "RESOURCE_PLAN.json")["deadline_epoch_s"]
        write_json(plan_path, {"started_epoch_s": time.time(),
                   "deadline_epoch_s": min(end - config["evaluation_reserve_seconds"],
                                           time.time() + config["r1_wall_clock_seconds"]),
                   "order": [[block["id"], seed] for block in config["r1"] for seed in seeds]})
    plan = read_json(plan_path)
    all_choices, current, records = {}, {}, {seed: [] for seed in seeds}
    time_hint, cap = None, plan["deadline_epoch_s"]
    checks = {}
    for seed in seeds:
        z0, z, endpoint, initial = initialize_seed(run, parent, seed, runtime, training, old, settings)
        checks[str(seed)] = initial["check"]
        _, _, _, b_seal = original_states(parent, seed)
        root = parent_source(parent, seed)
        candidates = []
        for name, path, digest in (("A", root / "baseline/A.pt", read_json(root / "baseline/BASELINE_SEALED.json")["asset_sha256"]),
                                   ("B30", root / b_seal["asset"], b_seal["sha256"])):
            candidates.append({"name": name, "path": str(path), "sha256": digest, "score": initial[name]})
        all_choices[seed] = candidates
        current[seed] = (z0, z, endpoint, initial["B30"], 24)
    write_json(run / "R1/NUMERICAL_CHECKS.json", {"endpoint_and_vp": checks, "ema_entries": 411,
               "frozen_model_state_sha256": runtime.before_hash, "full_batch_multiplier": 1}, replace=True)

    for block in config["r1"]:
        for index, seed in enumerate(seeds):
            z0, source, endpoint, initial_score, start_idx = current[seed]
            deadline = cap
            if block == config["r1"][0] and index == 0:
                deadline -= (time_hint or 60) * block["minimum"] * config["resource_margin"]
            stage = continuation_block(run, run / "R1" / f"seed{seed}", block, runtime, training, source, z0,
                                       endpoint, initial_score, settings, old, deadline, start_idx, time_hint)
            if stage["history"]:
                time_hint = max(time_hint or 0, stage["history"][0]["seconds"])
            records[seed].append(stage)
            candidate = read_pt(run / stage["asset"])
            all_choices[seed].append({"name": block["id"], "path": str(run / stage["asset"]),
                                      "sha256": stage["sha256"], "score": stage["score"]})
            current[seed] = z0, candidate["source"].to(device), candidate["endpoint"].to(device), stage["score"], start_idx + stage["attempts"]
        if any(records[seed][-1]["status"] == "RESOURCE_LIMITED" for seed in seeds):
            break

    result, state = {}, runtime.verify()
    model_check = file_sha256(run / "PROTOCOL.json")
    for seed in seeds:
        best = all_choices[seed][0]
        for candidate in all_choices[seed][1:]:
            if candidate_better(best["score"]["total_hard"], candidate["score"]["total_hard"], settings):
                best = candidate
        selected = read_pt(checked(inside(parent_source(parent, seed), best["path"]), best["sha256"]))             if best["name"] in {"A", "B30"} else read_pt(checked(inside(run, best["path"]), best["sha256"]))
        path = run / "R1" / f"seed{seed}" / "selected.pt"
        final = save_candidate(path, runtime, training, selected["source"].to(device), current[seed][0],
                               selected["endpoint"].to(device), config["r1"][-1]["temperature"])
        result[str(seed)] = {**register(path, run), "selected": best["name"], "score": final,
            "added_attempts": sum(row["attempts"] for row in records[seed]),
            "accepted_updates": sum(row["accepted"] for row in records[seed]),
            "blocks": records[seed], "candidates": all_choices[seed]}
    partial = any(row["status"] == "RESOURCE_LIMITED" for seed in seeds for row in records[seed])
    status = "PARTIAL_RESOURCE_LIMIT" if partial else "COMPLETED"
    write_json(run / "R1_SEALED.json", {"status": status, "seeds": result, "protocol_sha256": model_check,
              "model": state, "physical_calls_this_process": training.wave.calls, "adjoints_this_process": training.adjoints,
              "first_physical_gradient": training.first_gradient})
