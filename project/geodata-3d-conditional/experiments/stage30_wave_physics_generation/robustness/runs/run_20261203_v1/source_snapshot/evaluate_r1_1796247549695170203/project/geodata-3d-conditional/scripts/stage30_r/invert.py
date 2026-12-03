"""Independent continuous-Vp controls using the original Stage30 prior."""

from copy import deepcopy
import math
import time

import torch

from scripts.stage30.common import device_setup, inputs, read_json, read_npz, read_pt, write_json
from scripts.stage30.optimize import neighbor_smoothness
from .continue_source import candidate_better, improved, objective, relative_gain
from .objective import Training
from .support import checked, inside, register, resource_event, save_state


class Continuous:
    def __init__(self, public, old, device):
        self.support = torch.as_tensor(public["S"], dtype=torch.bool, device=device)
        self.reference = float(old["petrophysics"]["reference_vp_m_s"])
        self.cover_vp = float(old["petrophysics"]["cover_vp_m_s"])
        self.bounds = tuple(math.log(v / self.reference) for v in (2500.0, 6500.0))
        self.cover = math.log(self.cover_vp / self.reference)
        self.smooth_cfg = old["fwi"]

    def fields(self, control):
        log_vp = torch.where(self.support, control, self.cover)
        return log_vp, torch.where(self.support, self.reference * log_vp.exp(), self.cover_vp)

    def score(self, training, control, predictions=False):
        with torch.no_grad():
            log_vp, velocity = self.fields(control)
            data, records = training.score(velocity, predictions)
            score = objective(data, float(neighbor_smoothness(log_vp, self.support, self.smooth_cfg)))
        return score, records

    def gradient(self, training, control, shots, band):
        log_vp, vp = self.fields(control)
        fit, wave_gradient = training.vjp(vp.detach(), shots, band)
        smooth = neighbor_smoothness(log_vp, self.support, self.smooth_cfg)
        torch.autograd.backward((vp, smooth), (wave_gradient, None))
        if not torch.isfinite(control.grad).all():
            from .support import NumericalError
            raise NumericalError("Nonfinite independent continuous parameter gradient")
        return fit, float(smooth.detach())

    def project(self, control):
        with torch.no_grad():
            control.clamp_(*self.bounds)


def velocity_control(vp, properties):
    return (torch.as_tensor(vp, device=properties.support.device) / properties.reference).log()


def historical_velocity(parent):
    record = read_json(parent / "INVERSION_SEALED.json")
    path = checked(inside(parent, record["path"]), record["sha256"])
    return (read_pt(path) if path.suffix == ".pt" else read_npz(path))["vp"]


def save_selected(run, folder, props, training, candidate_name, parameter, trace, candidates, status, exact_velocity=None):
    if exact_velocity is None:
        velocity = props.fields(parameter.detach())[1]
        best, predictions = props.score(training, parameter, predictions=True)
    else:
        velocity = torch.as_tensor(exact_velocity, device=props.support.device)
        fit, predictions = training.score(velocity, save_predictions=True)
        regularizer = neighbor_smoothness(props.fields(parameter.detach())[0], props.support, props.smooth_cfg)
        best = objective(fit, float(regularizer))
    path = folder / "selected.pt"
    save_state(path, {"vp": velocity.cpu(), "parameter": parameter.detach().cpu(),
                      "train_predictions": predictions, "train_shots": training.shots, "score": best})
    write_json(folder / "FWI_SEALED.json", {
        "status": status, **register(path, run), "selected": candidate_name, "score": best,
        "trace": trace, "candidates": candidates, "shot_forward_calls": training.wave.calls,
        "shot_gradient_calls": training.adjoints,
    })


def r1_fwi(run, parent, config):
    device = device_setup()
    old = read_json(parent / "RUN_CONFIG.json")
    public = inputs(parent, "invert")
    props = Continuous(public, old, device)
    training = Training.old(parent, old, device)
    folder = run / "R1"
    schedule = read_json(folder / "SCHEDULE.json")
    start = time.time()
    deadline = min(schedule["deadline_epoch_s"], start + config["fwi_budget_fraction"] * config["r1_wall_clock_seconds"])
    archived = historical_velocity(parent)
    parameters = velocity_control(archived, props).requires_grad_(True)
    fit, _ = training.score(torch.as_tensor(archived, device=device))
    smooth = neighbor_smoothness(props.fields(parameters.detach())[0], props.support, props.smooth_cfg)
    current = objective(fit, float(smooth))
    candidates = [{"name": "old_F", **current}]
    path = folder / "fwi_resume.pt"
    settings = config["acceptance"]
    trace = []
    if path.exists():
        recovery = read_pt(path)
        trace = recovery["trace"]
        current = recovery["score"]
        candidates = recovery["candidates"]
        with torch.no_grad():
            parameters.copy_(recovery["parameter"])
    else:
        recovery = None
    status = "COMPLETED"
    stop = False
    estimate = 40
    for block in config["r1_fwi"]:
        optimizer = torch.optim.Adam([parameters], lr=block["lr"])
        same = [row for row in trace if row["block"] == block["id"]]
        rejects = same[-1]["rejections"] if same else 0
        if same and recovery["block"] == block["id"]:
            optimizer.load_state_dict(recovery["optimizer"])
        for number in range(len(same) + 1, block["attempts"] + 1):
            if time.time() + estimate * config["resource_margin"] > deadline:
                status = "PARTIAL_FWI" if trace else "SKIPPED_RESOURCE"
                stop = True
                break
            t0 = time.monotonic()
            before = parameters.detach().clone()
            prior = deepcopy(optimizer.state_dict())
            optimizer.zero_grad(set_to_none=True)
            fit, reg = props.gradient(training, parameters, training.shots, "F")
            optimizer.step()
            direction = parameters.detach() - before
            initial = current["total_hard"]
            accepted = False
            trials = []
            for fraction in (1.0, 0.5):
                with torch.no_grad():
                    parameters.copy_(before + fraction * direction)
                props.project(parameters)
                trial, _ = props.score(training, parameters)
                trials.append({"step_fraction": fraction, **trial})
                if improved(initial, trial["total_hard"], settings):
                    current, accepted = trial, True
                    break
            if accepted:
                rejects = 0
                candidates.append({"name": f"{block['id']}_{number:02}", **current})
            else:
                rejects += 1
                optimizer.load_state_dict(prior)
                with torch.no_grad():
                    parameters.copy_(before)
            elapsed = time.monotonic() - t0
            estimate = max(elapsed, estimate * .85)
            row = {"block": block["id"], "attempt": number, "lr": block["lr"], "accepted": accepted, "trials": trials,
                   "seconds": elapsed, "rejections": rejects, "prefit": fit, "pre_regularizer": reg, **current}
            trace.append(row)
            save_state(path, {"parameter": parameters.detach().cpu(), "trace": trace, "score": current,
                              "candidates": candidates, "block": block["id"], "optimizer": optimizer.state_dict()})
            print(f"R1 FWI {block['id']} {number:02d}: E={current['total_hard']:.8g} "
                  f"{'accepted' if accepted else 'rejected'} {elapsed:.1f}s", flush=True)
            if len(trace) == 1:
                resource_event(run, "R1_FWI_first_update", seconds=elapsed, first_gradient=training.first_gradient,
                               deadline_epoch_s=deadline)
            if len(trace) >= 16 and (rejects >= 6 or relative_gain(trace[-9]["total_hard"], current["total_hard"]) < .001):
                stop = True
                break
        if stop:
            break
    chosen = candidates[-1]["name"]
    save_selected(run, folder, props, training, chosen, parameters, trace, candidates, status,
                  exact_velocity=archived if chosen == "old_F" else None)


def r2_fwi(run, parent, config, training, old, public, device, optimization_deadline, main_seconds):
    props = Continuous(public, old, device)
    horizon = time.time() + main_seconds * config["fwi_budget_fraction"] / (1 - config["fwi_budget_fraction"])
    deadline = min(horizon, optimization_deadline)
    folder = run / "R2"
    initial = {
        "Initial": read_npz(parent / "public/velocity_background.npz")["vp"],
        "old_F": historical_velocity(parent),
        "R1_FWI": read_pt(run / read_json(run / "R1/FWI_SEALED.json")["asset"])["vp"],
    }
    entries = []
    for key, vp in initial.items():
        control = velocity_control(vp, props)
        start = time.monotonic()
        row, _ = props.score(training, control)
        entries.append({"name": key, "seconds": time.monotonic() - start, **row})
    parameter = velocity_control(initial["R1_FWI"], props).detach().requires_grad_()
    best, chosen = parameter.detach().clone(), entries[-1]
    maximum = config["acceptance"]
    for entry in entries[:-1]:
        if candidate_better(chosen["total_hard"], entry["total_hard"], maximum):
            best, chosen = velocity_control(initial[entry["name"]], props), entry
    trace = []
    estimate = max(row["seconds"] for row in entries) * 2.0
    status = "COMPLETED"
    for block in config["r2"]["fwi_stages"]:
        optimizer = torch.optim.Adam([parameter], lr=block["lr"])
        for attempt in range(1, block["attempts"] + 1):
            if time.time() + estimate * config["resource_margin"] > deadline:
                status = "PARTIAL_FWI" if trace else "SKIPPED_RESOURCE"
                break
            start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            shots = training.groups[len(trace) % len(training.groups)]
            batch, reg = props.gradient(training, parameter, shots, block["id"])
            optimizer.step()
            props.project(parameter)
            diag = {"attempt": attempt, "stage": block["id"], "band": block["id"], "shots": shots,
                    "batch_data": batch, "regularizer": reg, "lr": block["lr"]}
            if attempt % 6 == 0 or attempt == block["attempts"]:
                candidate, _ = props.score(training, parameter)
                row = {"name": f"{block['id']}_{attempt:02}", **candidate}
                diag["candidate"] = row
                entries.append(row)
                if candidate_better(chosen["total_hard"], row["total_hard"], maximum):
                    best, chosen = parameter.detach().clone(), row
            diag["seconds"] = time.monotonic() - start
            estimate = max(estimate * .9, diag["seconds"])
            trace.append(diag)
        if status != "COMPLETED":
            break
    save_selected(run, folder, props, training, chosen["name"], best, trace, entries, status,
                  exact_velocity=initial.get(chosen["name"]))
