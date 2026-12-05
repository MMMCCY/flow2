"""Frozen inference and one-shot callback capture using Stage30 operators."""

import inspect
import time

import numpy as np
import torch

from geoviz.export import file_digest, write_json
from scripts.stage30.common import CHECKPOINT, device_setup, save_npz
from scripts.stage30.flow import Flow
from scripts.stage30.wave import Acoustic, depth_to_xyz, extended_velocity, xyz_to_depth

from .assets import REPEAT_TOLERANCE, STEPS, WAVE_INTERVAL, WAVE_SHOT, WAVE_STEPS


def errors(measured, reference):
    a = np.asarray(measured, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite or misaligned replay")
    delta = a - b
    return {"max_abs": float(np.max(np.abs(delta))), "relative_l2": float(np.linalg.norm(delta) / np.linalg.norm(b))}


def cuda(device):
    actual = device_setup()
    requested = torch.device(device)
    if requested.type != "cuda" or requested.index not in (None, 0):
        raise ValueError("Formal Stage30 replay uses cuda:0; CPU is available for audit/redraw")
    torch.cuda.init()
    return actual


def resources(start):
    torch.cuda.synchronize()
    return {"elapsed_s": time.monotonic() - start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "device": torch.cuda.get_device_name()}


def cache(out, name, data, source_paths, render_only):
    path = out / "derived" / f"{name}.npz"
    receipt = path.with_suffix(".json")
    if receipt.is_file():
        meta = data.json(receipt, "Presentation computation")
        for record in meta["inputs"]:
            actual = data.record(record["path"], record["source_experiment"])
            if actual["sha256"] != record["sha256"]:
                raise ValueError(f"Derived input changed for {name}: {record['path']}")
        if file_digest(path) != meta["sha256"] or not meta["passed"]:
            raise ValueError(f"Unverified derived result: {path}")
        return path, meta
    if render_only:
        raise FileNotFoundError(f"Render-only requires verified {receipt}")
    if path.exists():
        raise FileExistsError(f"Unsealed computation exists at {path}; retain it and select a fresh run directory")
    meta = {"inputs": [data.record(item, "Stage30") for item in sorted(set(map(str, source_paths)))]}
    return path, meta


def publish(path, meta, **arrays):
    save_npz(path, **arrays)
    meta.update(passed=True, sha256=file_digest(path), path=str(path))
    write_json(path.with_suffix(".json"), meta)


@torch.no_grad()
def flow_result(data, out, seed, device, *, render_only=False, trajectory=False):
    root = data.root_for(42)
    seal_path = root / "baseline/BASELINE_SEALED.json"
    seal = data.json(seal_path)
    name = "flow_trajectory" if trajectory else f"realization_seed{seed}"
    inputs = [CHECKPOINT, data.root / "RUN_CONFIG.json", data.root / "public/conditions.npz", seal_path,
              data.root / "manifests/INPUTS_PUBLIC.json"]
    if trajectory:
        if seed != 42:
            raise ValueError("The registered trajectory uses seed42")
        inputs.extend((root / "baseline/A.pt", seal["source"]["path"]))
    path, meta = cache(out, name, data, inputs, render_only)
    if path.is_file():
        data.verification[name] = meta
        return data.npz(path, "Presentation computation"), meta
    torch.cuda.reset_peak_memory_stats(cuda(device))
    start = time.monotonic()
    checkpoint_sha = seal["model"]["checkpoint"]["checkpoint"]["sha256"]
    if data.record(CHECKPOINT, "Stage30 EMA")["sha256"] != checkpoint_sha:
        raise ValueError("EMA checkpoint hash differs from the baseline seal")
    runtime = Flow(data.public, data.config, cuda(device))
    if runtime.before_hash != seal["model"]["before_hash"]:
        raise ValueError("Loaded EMA weights differ from Stage30")
    states = {}
    if trajectory:
        registered = data.model(42, "A")
        source = torch.from_numpy(registered["source"]).to(runtime.device)
        np.testing.assert_array_equal(data.pt(seal["source"]["path"]), registered["source"])

        def capture(step, state):
            if step in STEPS:
                states[step] = state.to("cpu", copy=True)

        endpoint, _ = runtime.solve(source, diagnostics=True, state_callback=capture)
        if tuple(states) != STEPS or runtime.nfe != runtime.cfg["steps"]:
            raise ValueError("Missing authoritative Flow state or unexpected NFE")
        rows = {}
        for step, state_cpu in states.items():
            state = state_cpu.to(runtime.device)
            if not torch.equal(state[runtime.mask.expand_as(state)], runtime.embedded[runtime.mask.expand_as(state)]):
                raise ValueError(f"Projection differs at Flow k={step}")
            raw, effective, vp = runtime.decode(state)
            values = {"raw": raw.cpu().numpy(), "effective": effective.cpu().numpy(), "vp": vp.cpu().numpy()}
            data.check_model(values, f"Flow k={step}")
            rows[step] = values
        measured = endpoint.cpu().numpy()
        np.testing.assert_array_equal(measured, states[STEPS[-1]].numpy())
        end = rows[STEPS[-1]]
        difference = errors(measured, registered["endpoint"])
        vp_error = errors(end["vp"], registered["vp"])
        agree = {key: float(np.mean(end[key] == registered[key])) for key in ("raw", "effective")}
        limits = data.config["acceptance"]
        meta.update(endpoint_error=difference, vp_error=vp_error, label_agreement=agree)
        if (difference["max_abs"] > limits["endpoint_recompute_max_abs_tolerance"] or
                vp_error["relative_l2"] > limits["vp_recompute_relative_l2_tolerance"] or min(agree.values()) != 1):
            write_json(path.with_suffix(".failed.json"), {**meta, "passed": False, "resources": resources(start)})
            raise ValueError(f"Archived A replay failed endpoint/label acceptance: {difference}, {vp_error}, {agree}")
        payload = {"state": np.stack([state.numpy() for state in states.values()]), "step": np.array(STEPS),
                   "time": np.asarray(STEPS) / runtime.cfg["steps"],
                   **{key: np.stack([row[key] for row in rows.values()]) for key in ("raw", "effective", "vp")}}
        meta.update(state_axes="time, B, E, X, Y, Z", projected_steps=list(STEPS),
                    stage_checks={f"k={k}": data.verification[f"Flow k={k}"] for k in STEPS},
                    state_time="k/N", velocity_evaluation_time="(k+0.5)/N")
    else:
        source, registration = runtime.source(seed)
        endpoint, _ = runtime.solve(source)
        raw, effective, vp = runtime.decode(endpoint)
        payload = {"source": source.cpu().numpy(), "endpoint": endpoint.cpu().numpy(), "raw": raw.cpu().numpy(),
                   "effective": effective.cpu().numpy(), "vp": vp.cpu().numpy()}
        data.check_model(payload, f"realization {seed}")
        meta.update(source=registration, checks=data.verification[f"realization {seed}"])
    verified = runtime.verify()
    meta.update(seed=seed, flow=runtime.cfg, weight_sha256=checkpoint_sha,
                checkpoint_weight_policy="ema", model_state_before=verified["before_hash"],
                model_state_after=verified["after_hash"], nfe=verified["nfe"], resources=resources(start))
    publish(path, meta, **payload)
    data.verification[name] = meta
    print(f"Verified {name}: {meta['resources']}", flush=True)
    return data.npz(path, "Presentation computation"), meta


@torch.no_grad()
def wave_result(data, out, device, *, render_only=False):
    root = data.root
    inputs = [root / name for name in ("public/survey.json", "public/survey.npz", "RUN_CONFIG.json",
                                      "private/truth.npz", "private/observations.npz")]
    path, meta = cache(out, "wavefield_h", data, inputs, render_only)
    if path.is_file():
        data.verification["wavefield_h"] = meta
        return data.npz(path, "Presentation computation"), meta
    import deepwave

    parameters = inspect.signature(deepwave.scalar).parameters
    if not {"forward_callback", "callback_frequency"} <= parameters.keys():
        raise ValueError("Installed Deepwave scalar lacks the formal callback API")
    dev = cuda(device)
    torch.cuda.reset_peak_memory_stats(dev)
    start = time.monotonic()
    solver = Acoustic(root, data.config, dev)
    truth = torch.as_tensor(data.truth["vp"], device=dev)
    settings = solver.settings
    assert WAVE_SHOT in settings["train_shots"]
    marker = torch.arange(14 * 17 * 27).reshape(14, 17, 27)
    assert torch.equal(depth_to_xyz(xyz_to_depth(marker)), marker)
    assert xyz_to_depth(marker)[2, 3, 4] == marker[4, 3, 24]
    extended = extended_velocity(truth, settings["top_cover"], settings["edge_padding"],
                                 settings["bottom_padding"], solver.cover)
    expected_shape = tuple(extended.shape)
    captured = {}

    def capture(state):
        if state.step in WAVE_STEPS:
            array = state.get_wavefield("wavefield_0", view="inner", mode="read")
            if tuple(array.shape) != (1, *expected_shape):
                raise ValueError(f"Unexpected callback domain {tuple(array.shape)} vs {expected_shape}")
            captured[state.step] = array[0].to("cpu", copy=True).numpy()

    actual = solver.forward(truth, WAVE_SHOT, callback=capture, callback_frequency=WAVE_INTERVAL).cpu().numpy()
    authority = solver.forward(truth, WAVE_SHOT).cpu().numpy()
    seal = data.npz(root / "private/observations.npz", keys=("clean",))["clean"][WAVE_SHOT]
    comparison = errors(actual, authority)
    history = errors(actual, seal)
    meta.update(callback_vs_no_callback=comparison, callback_vs_archived_clean=history,
                config=data.config["wave"], survey=settings, shot=WAVE_SHOT, units="Deepwave scalar code units",
                field_axes="time, depth, Y, X", callback_view="inner, expanded velocity domain, no PML",
                forward_calls=solver.calls, resources=resources(start))
    if any(comparison[k] > limit or history[k] > limit for k, limit in REPEAT_TOLERANCE.items()):
        write_json(path.with_suffix(".failed.json"), {**meta, "passed": False})
        raise ValueError(f"Wave replay mismatch: callback {comparison}, sealed clean {history}")
    if tuple(captured) != WAVE_STEPS or not all(np.isfinite(frame).all() for frame in captured.values()):
        raise ValueError("Incomplete or nonfinite wavefield captures")
    publish(path, meta, snapshots=np.stack(list(captured.values())), steps=np.asarray(WAVE_STEPS),
            times_s=np.asarray(WAVE_STEPS) * settings["solver_dt_s"], gather=actual,
            velocity_xyz=depth_to_xyz(extended).cpu().numpy())
    data.verification["wavefield_h"] = meta
    print(f"Verified wavefield_h: {meta['resources']}", flush=True)
    return data.npz(path, "Presentation computation"), meta
