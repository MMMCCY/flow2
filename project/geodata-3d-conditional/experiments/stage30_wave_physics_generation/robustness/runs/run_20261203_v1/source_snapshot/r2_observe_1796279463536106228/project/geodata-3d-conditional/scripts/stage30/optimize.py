"""Shared physical objective, independent velocity FWI and separated Flow VJP."""

import math
import time

import torch
import torch.nn.functional as F

from .common import (
    NumericalError, ResourceLimit, device_setup, file_sha256, inputs, read_json, read_npz, read_pt,
    save_pt, time_left, update_resource_plan, write_json,
)
from .flow import Flow, baseline_state
from .wave import Acoustic, DataBands


class TrainingData:
    def __init__(self, run, config, device):
        self.wave = Acoustic(run, config, device)
        settings = self.wave.settings
        self.bands = DataBands(settings["record_count"], settings["record_dt_s"], config["misfit"])
        data = read_npz(run / "observations/train.npz")
        self.shots = data["shots"].tolist()
        if self.shots != settings["train_shots"] or data["noisy"].shape[0] != len(self.shots):
            raise NumericalError("Training record index disagrees with public survey")
        self.groups = settings["train_groups"]
        self.noisy = dict(zip(self.shots, torch.as_tensor(data["noisy"], device=device)))
        self.denom = dict(zip("LF", data["denominator"].tolist()))
        self.multiplier = config["misfit"]["batch_multiplier"]
        self.first_gradient = None

    def loss(self, prediction, shot, band):
        return self.bands.energy(prediction - self.noisy[shot], self.wave.mask[shot], band) / (2 * self.denom[band])

    def vjp(self, vp, shots, band):
        """One wave graph at a time. The returned gradient is on the original XYZ grid."""
        leaf = vp.detach().requires_grad_(True)
        total = 0.0
        gradient = torch.zeros_like(leaf)
        for shot in shots:
            measure = self.first_gradient is None
            if measure:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.monotonic()
            prediction = self.wave.forward(leaf, shot)
            value = self.multiplier * self.loss(prediction, shot, band)
            if measure:
                torch.cuda.synchronize()
                forward_s = time.monotonic() - start
            grad, = torch.autograd.grad(value, leaf)
            if measure:
                torch.cuda.synchronize()
                self.first_gradient = dict(shot=shot, forward_s=forward_s, backward_s=time.monotonic() - start - forward_s,
                                           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
            gradient += grad
            total += float(value.detach())
            del value, prediction, grad
        if not torch.isfinite(gradient).all() or not math.isfinite(total):
            raise NumericalError("Nonfinite shot gradient or loss")
        return total, gradient

    @torch.no_grad()
    def score(self, vp):
        predictions = [self.wave.forward(vp, shot) for shot in self.shots]
        total = sum(float(self.loss(prediction, shot, "F")) for shot, prediction in zip(self.shots, predictions))
        if not math.isfinite(total):
            raise NumericalError("Nonfinite complete-training candidate score")
        return total, torch.stack(predictions).cpu()


def neighbor_smoothness(log_vp, mask, cfg):
    sum_squared = log_vp.new_zeros(())
    n_edges = 0
    for dim in range(3):
        data = log_vp.movedim(dim, 0)
        supported = mask.movedim(dim, 0)
        edges = supported[1:] & supported[:-1]
        sum_squared += ((data[1:] - data[:-1])[edges] / cfg["smoothness_log_vp_scale"]).square().sum()
        n_edges += int(edges.sum())
    return cfg["smoothness_weight"] * sum_squared / n_edges


def expand_log_vp(control, support, cover_log):
    if control.shape != support.shape:
        control = F.interpolate(control[None, None], size=support.shape, mode="trilinear", align_corners=True)[0, 0]
    return torch.where(support, control, cover_log)


def fit_log_vp_grid(data, n):
    if data.shape[0] == n:
        return data.clone()
    return F.interpolate(data[None, None], size=(n,) * 3, mode="trilinear", align_corners=True)[0, 0]


def region_masks(support, width):
    edge = torch.ones_like(support)
    edge[width:-width, width:-width, width:-width] = False
    return support & edge, support & ~edge


def rms(value):
    return float(value.detach().square().mean().sqrt()) if value.numel() else 0.0


def stage_checkpoint(folder, stage, step, state):
    path = folder / f"{stage}_step{step:02d}.pt"
    save_pt(path, state)
    return path


def budget(run, config):
    return time_left(run, config["resources"]["minimum_final_evaluation_reserve_s"])


def invert(run, config):
    start_phase = time.monotonic()
    device = device_setup()
    public = inputs(run, "invert")
    data = TrainingData(run, config, device)
    support = torch.as_tensor(public["S"], device=device)
    background = torch.as_tensor(read_npz(run / "public/velocity_background.npz")["vp"], device=device)
    dark = "inversion"
    cfg = config["fwi"]
    ref = config["petrophysics"]["reference_vp_m_s"]
    bounds = [math.log(v / ref) for v in (min(public["vp_codebook"]), max(public["vp_codebook"]))]
    cover = math.log(config["petrophysics"]["cover_vp_m_s"] / ref)
    log_vp = (background / ref).log()
    train = read_npz(run / "observations/train.npz")
    bg_error = (float(train["denominator"][1]) - config["misfit"]["noisy_background_energy_epsilon"]) / (2 * float(train["denominator"][1]))
    candidates = [{"name": "background", "total": bg_error + float(neighbor_smoothness(log_vp, support, cfg)), "data": bg_error}]
    folder = run / dark / "checkpoints"
    plan_path = run / dark / "UPDATE_LIMIT.json"
    limit = read_json(plan_path)["updates_total"] if plan_path.exists() else cfg["low_updates"] + cfg["full_updates"]
    stop = budget(run, config) <= 0
    rows = []
    edges, inside = region_masks(support, config["evaluation"]["boundary_gradient_band_cells"])
    for band, planned, n in (("L", cfg["low_updates"], cfg["low_control_shape_xyz"][0]),
                             ("F", cfg["full_updates"], cfg["full_control_shape_xyz"][0])):
        if stop or len(rows) >= limit:
            break
        control = fit_log_vp_grid(log_vp, n).requires_grad_(True)
        optimizer = torch.optim.Adam([control], lr=cfg["learning_rate"])
        updated = 0
        for step in range(1, planned + 1):
            path = folder / f"{band}_step{step:02d}.pt"
            if path.exists():
                state = read_pt(path)
                with torch.no_grad():
                    control.copy_(state["parameter"].to(device))
                optimizer.load_state_dict(state["optimizer"])
                rows.append(state["diagnostics"])
                updated += 1
                continue
            if len(rows) >= limit or budget(run, config) <= 0:
                stop = True
                break
            ts = time.monotonic()
            group = data.groups[len(rows) % len(data.groups)]
            optimizer.zero_grad(set_to_none=True)
            log_map = expand_log_vp(control, support, cover)
            vp = ref * log_map.exp()
            data_loss, g = data.vjp(vp, group, band)
            reg = neighbor_smoothness(log_map, support, cfg)
            torch.autograd.backward((vp, reg), (g, None))
            optimizer.step()
            with torch.no_grad():
                control.clamp_(*bounds)
            torch.cuda.synchronize()
            seconds = time.monotonic() - ts
            row = dict(band=band, step=step, shots=group, batch_data=data_loss, regularizer=float(reg.detach()),
                       gradient_rms=rms(g[support]), edge_gradient_rms=rms(g[edges]), interior_gradient_rms=rms(g[inside]), seconds=seconds)
            stage_checkpoint(folder, band, step, {"parameter": control.detach().cpu(), "optimizer": optimizer.state_dict(),
                                                        "diagnostics": row, "gradient": g.cpu(), "torch_cpu_rng": torch.get_rng_state()})
            rows.append(row)
            updated += 1
            if not plan_path.exists():
                median_anticipated = 1.2 * seconds
                available = max(0.0, min(0.20 * config["resources"]["wall_clock_budget_s"], budget(run, config) * 0.25))
                limit = max(1, min(limit, int(available / median_anticipated)))
                plan = {"updates_total": limit, "first_gradient": data.first_gradient, "first_update_s": seconds,
                        "fwi_available_s": available, "estimated_available_for_main_after_fwi_s": budget(run, config) - limit * median_anticipated}
                write_json(plan_path, plan)
                update_resource_plan(run, {"event": "first_fwi_update", **plan})
            print(f"FWI {band} update {step}/{planned}, {seconds:.2f}s", flush=True)
        if not updated:
            break

        log_vp = expand_log_vp(control.detach(), support, cover)
        vp = ref * log_vp.exp()
        path = run / dark / f"candidate_{band}.pt"
        if path.exists():
            saved = read_pt(path)
            row = saved["score"]
        else:
            fit, prediction = data.score(vp)
            row = {"name": band, "data": fit, "total": fit + float(neighbor_smoothness(log_vp, support, cfg))}
            save_pt(path, {"vp": vp.cpu(), "train_predictions": prediction, "score": row})
        candidates.append(row)
    best = min(candidates, key=lambda row: row["total"])
    best_path = run / dark / f"candidate_{best['name']}.pt" if best["name"] != "background" else run / "public/velocity_background.npz"
    status = "COMPLETED_FWI" if len(rows) == 16 else ("PARTIAL_FWI" if rows else "SKIPPED_RESOURCE")
    write_json(run / "INVERSION_SEALED.json", {"status": status, "chosen": best["name"], "path": str(best_path.relative_to(run)),
               "sha256": file_sha256(best_path), "candidates": candidates, "trace": rows,
               "new_shot_forward_calls": data.wave.calls, "elapsed_s": time.monotonic() - start_phase})


def checkpoint_score(folder, name, runtime, source, z0, endpoint, tau, data):
    path = folder / f"{name}.pt"
    if path.exists():
        return read_pt(path)["score"]
    start = time.monotonic()
    raw, effective, hard = runtime.decode(endpoint)
    with torch.no_grad():
        _, _, soft, _, _, _ = runtime.properties(endpoint, tau, "soft")
        data_hard, train_predictions = data.score(hard)
        data_soft, soft_predictions = data.score(soft)
        reg = float(runtime.regularization(source, z0))
    score = {"name": name, "data_hard": data_hard, "data_soft": data_soft, "soft_hard_gap": data_hard - data_soft,
             "regularizer": reg, "total_hard": data_hard + reg, "seconds": time.monotonic() - start,
             "raw_air_corrections_in_S": int(((raw == -1) & runtime.support).sum())}
    save_pt(path, {"source": source.detach().cpu(), "endpoint": endpoint.detach().cpu(), "raw": raw.cpu(),
                   "effective": effective.cpu(), "vp": hard.cpu(), "soft_vp": soft.cpu(),
                   "train_predictions": train_predictions, "train_soft_predictions": soft_predictions, "score": score})
    return score


def flow_update(runtime, source, z0, endpoint, optimizer, stage, data, shot_group, config):
    device = runtime.device
    tau, mode, band = (stage[name] for name in ("temperature", "decode", "band"))
    start = time.monotonic()
    nfe_before = runtime.nfe
    with torch.no_grad():
        detached_vp, _, _, labels_before, q, cosine = runtime.properties(endpoint, tau, mode)
        original_raw = runtime.model.decode(endpoint)[0] - 1
        free = runtime.free[0, 0]
        max_q = q.amax(0)[free]
        top = cosine.topk(2, dim=0).values
        gap = (top[0] - top[1])[free]
        quantiles = torch.tensor([0.1, 0.5, 0.9, 0.99], device=device)
        q_stats = torch.quantile(max_q, quantiles).tolist()
        gap_stats = torch.quantile(gap, quantiles).tolist()
        q_saturated = float((max_q >= 0.99).float().mean())
        del q, cosine, max_q, top, gap
    torch.cuda.synchronize()
    initial_flow_s = time.monotonic() - start
    physical_start = time.monotonic()
    data_loss, vp_gradient = data.vjp(detached_vp, shot_group, band)
    torch.cuda.synchronize()
    wave_s = time.monotonic() - physical_start

    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vjp_start = time.monotonic()
    recomputed, _ = runtime.solve(source)
    vp, _, _, _, _, _ = runtime.properties(recomputed, tau, mode)
    with torch.no_grad():
        endpoint_error = float((recomputed - endpoint).abs().max())
        vp_error = float((vp - detached_vp).norm() / detached_vp.norm())
    cfg = config["acceptance"]
    if endpoint_error > cfg["endpoint_recompute_max_abs_tolerance"] or vp_error > cfg["vp_recompute_relative_l2_tolerance"]:
        raise NumericalError(f"Recomputed Flow endpoint or velocity disagrees: {endpoint_error}, {vp_error}")
    endpoint_grad, = torch.autograd.grad(vp, recomputed, vp_gradient)
    source_data_grad, = torch.autograd.grad(recomputed, source, endpoint_grad)
    regularizer = runtime.regularization(source, z0)
    source_reg_grad, = torch.autograd.grad(regularizer, source)
    source_restricted_grad = source_data_grad * runtime.free
    source.grad = source_restricted_grad + source_reg_grad
    if not torch.isfinite(source.grad).all():
        raise NumericalError("Nonfinite source gradient")
    optimizer.step()
    runtime.project_source(source, z0)
    torch.cuda.synchronize()
    flow_vjp_s = time.monotonic() - vjp_start
    with torch.no_grad():
        after_endpoint, _ = runtime.solve(source)
        raw_after, labels_after, _ = runtime.decode(after_endpoint)
    edge, inside = region_masks(free, config["evaluation"]["boundary_gradient_band_cells"])
    return after_endpoint, dict(
        shots=shot_group, batch_data=data_loss, regularizer=float(regularizer.detach()), q_max_quantiles=q_stats,
        cosine_gap_quantiles=gap_stats, q_max_ge_0p99_fraction=q_saturated,
        vp_gradient_rms=rms(vp_gradient[free]), endpoint_gradient_rms=rms(endpoint_grad[runtime.free]),
        source_data_gradient_rms=rms(source_restricted_grad[runtime.free]),
        source_regularizer_gradient_rms=rms(source_reg_grad[runtime.free]),
        source_nonzero_fraction=float((source_restricted_grad[runtime.free] != 0).float().mean()),
        edge_vp_gradient_rms=rms(vp_gradient[edge]), interior_vp_gradient_rms=rms(vp_gradient[inside]),
        edge_changed_voxels=int(((labels_after != labels_before) & edge).sum()), edge_voxels=int(edge.sum()),
        interior_changed_voxels=int(((labels_after != labels_before) & inside).sum()), interior_voxels=int(inside.sum()),
        raw_changed_voxels=int(((raw_after != original_raw) & free).sum()),
        effective_changed_voxels=int(((labels_after != labels_before) & free).sum()),
        source_rms_shift=rms((source - z0)[runtime.free]), endpoint_max_error=endpoint_error,
        vp_relative_error=vp_error, flow_nfe=runtime.nfe - nfe_before, flow_initial_s=initial_flow_s,
        wave_vjp_s=wave_s, flow_vjp_s=flow_vjp_s, seconds=time.monotonic() - start,
    )


def resource_limits(run, stages, update_seconds, score_seconds, config):
    margin = 1 + config["resources"]["timing_estimate_margin_fraction"]
    room = int((budget(run, config) / margin - 4 * score_seconds) / update_seconds) + 1
    limits = [stage["minimum_updates"] for stage in stages]
    base_sum = sum(limits)
    if room < base_sum:
        return limits, False
    for i, stage in enumerate(stages):
        extra = min(room - base_sum, stage["updates"] - limits[i])
        limits[i] += extra
        base_sum += extra
    return limits, True


def generate(run, config):
    start = time.monotonic()
    device = device_setup()
    public = inputs(run, "generate")
    runtime = Flow(public, config, device)
    baseline, sealed_base = baseline_state(run)
    if sealed_base["model"]["before_entries"] != runtime.before_entries:
        raise NumericalError("Baseline and guided weights differ")
    z0 = baseline["source"].to(device)
    source = z0.clone().requires_grad_(True)
    endpoint = baseline["endpoint"].to(device)
    data = TrainingData(run, config, device)
    folder = run / "guided/candidates"
    base_score = checkpoint_score(folder, "A", runtime, source, z0, endpoint, 0.12, data)
    scores = [base_score]
    stages = config["flow"]["stages"]
    trace = []
    limits_path = run / "guided/UPDATE_LIMITS.json"
    limits = [stage["updates"] for stage in stages]
    full_minimum_possible = True
    if limits_path.exists():
        plan = read_json(limits_path)
        limits, full_minimum_possible = plan["limits"], plan["can_finish_minimum"]
    resource_stop = False

    for stage_index, stage in enumerate(stages):
        name = stage["name"]
        optimizer = torch.optim.Adam([source], lr=stage["learning_rate"])
        step = 0
        while step < limits[stage_index]:
            step += 1
            path = run / f"guided/checkpoints/{name}_step{step:02d}.pt"
            if path.exists():
                state = read_pt(path)
                with torch.no_grad():
                    source.copy_(state["source"].to(device))
                optimizer.load_state_dict(state["optimizer"])
                endpoint = state["endpoint"].to(device)
                row = state["diagnostics"]
            else:
                next_need = 1.2 * (base_score["seconds"] + (trace[-1]["seconds"] if trace else 0))
                if budget(run, config) < next_need or not full_minimum_possible:
                    step -= 1
                    resource_stop = True
                    break
                group = data.groups[len(trace) % len(data.groups)]
                torch.cuda.reset_peak_memory_stats()
                endpoint, row = flow_update(runtime, source, z0, endpoint, optimizer, stage, data, group, config)
                row.update(stage=name, step=step, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
                stage_checkpoint(path.parent, name, step, {"source": source.detach().cpu(), "endpoint": endpoint.cpu(),
                                 "optimizer": optimizer.state_dict(), "diagnostics": row, "torch_cpu_rng": torch.get_rng_state()})
            trace.append(row)
            if not limits_path.exists():
                limits, full_minimum_possible = resource_limits(run, stages, row["seconds"], base_score["seconds"], config)
                plan = {"limits": limits, "can_finish_minimum": full_minimum_possible, "first_update": row,
                        "first_wave_gradient": data.first_gradient, "first_complete_candidate_score_s": base_score["seconds"]}
                write_json(limits_path, plan)
                update_resource_plan(run, {"event": "first_complete_primary_guidance_update", **plan})
            print(f"Flow guidance {name} update {step}/{limits[stage_index]}, {row['seconds']:.2f}s", flush=True)
            if name == "G-M" and step == max(1, limits[stage_index] // 2):
                scores.append(checkpoint_score(folder, f"{name}_step{step:02d}", runtime, source, z0, endpoint, stage["temperature"], data))

        if step:
            candidate = f"{name}_step{step:02d}"
            if scores[-1]["name"] != candidate:
                scores.append(checkpoint_score(folder, candidate, runtime, source, z0, endpoint, stage["temperature"], data))
        if resource_stop:
            break
    chosen = scores[0]
    relative_tie = config["flow"]["hard_candidate_relative_tie_tolerance"]
    for candidate in scores[1:]:
        difference = chosen["total_hard"] - candidate["total_hard"]
        if difference > relative_tie * max(abs(chosen["total_hard"]), abs(candidate["total_hard"])):
            chosen = candidate
    state_path = folder / f"{chosen['name']}.pt"
    counts = {stage["name"]: sum(row["stage"] == stage["name"] for row in trace) for stage in stages}
    partial = any(counts[stage["name"]] < stage["minimum_updates"] for stage in stages)
    write_json(run / "GENERATION_SEALED.json", {"chosen": chosen, "asset": str(state_path.relative_to(run)),
               "sha256": file_sha256(state_path), "baseline_fallback": chosen["name"] == "A", "candidates": scores,
               "updates": counts, "resource_partial": partial, "trace": trace, "model": runtime.verify(),
               "new_shot_forward_calls": data.wave.calls, "elapsed_s": time.monotonic() - start})
