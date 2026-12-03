"""Necessary tests of exact segmented three-dimensional propagation."""

import math
import time

import torch

from scripts.stage30.common import NumericalError, ResourceLimit, write_json
from .wave import high_wavelet


def relative_l2(left, right):
    return float((left - right).norm().double() / left.norm().double().clamp_min(1e-30))


def direct_vs_segments(device, spacing, dt, segments=4):
    import deepwave
    import numpy as np

    shape = (17, 19, 21)
    grid = torch.arange(math.prod(shape), dtype=torch.float32, device=device).reshape(shape)
    vp = (2700 + .018 * grid + 50 * torch.sin(grid / 13)).requires_grad_()
    source = torch.as_tensor(high_wavelet(np.arange(257) * dt, [.5, 1, 6, 8],
                                         256 * dt, 80 * dt, .025, 1.),
                             dtype=torch.float32, device=device)[None, None]
    kwargs = {"source_amplitudes": source, "source_locations": torch.tensor([[[8, 9, 10]]], device=device),
              "receiver_locations": torch.tensor([[[8, 10, 10], [11, 9, 12], [5, 9, 13]]], device=device),
              "accuracy": 8, "pml_width": 8, "max_vel": 6500., "pml_freq": 3., "storage_mode": "device",
              "storage_compression": False, "backend": "compiled", "model_gradient_sampling_interval": 1}
    results = []
    for count in (None, segments):
        vp.grad = None
        out = deepwave.scalar(vp, spacing, dt, checkpoint_segments=count, **kwargs)
        traces = out.receiver_amplitudes
        weights = torch.linspace(.5, 1.5, traces.shape[-1], device=device)
        (traces.double().square() * weights).mean().backward()
        if vp.grad is None:
            raise NumericalError("Segment acceptance generated no medium gradient")
        results.append([traces.detach(), vp.grad.detach().clone()])
    data, grads = (relative_l2(left, right) for left, right in zip(*results))
    if max(data, grads) > .001 or float(results[0][1].norm()) <= 0:
        raise NumericalError(f"Small exact segmentation failed: records {data}; gradients {grads}")
    return {"shape_depth_y_x": shape, "segments": segments, "trace_relative_l2": data,
            "gradient_relative_l2": grads, "direct_gradient_l2": float(results[0][1].norm())}


def measure_fine_gradient(wave, training, vp, shot):
    started = time.monotonic()
    leaf = vp.detach().clone().requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    estimate = torch.cuda.mem_get_info()[0]
    predicted = wave.forward(leaf, shot)
    objective = training.loss(predicted, shot, "H")
    torch.cuda.synchronize()
    forward_seconds = time.monotonic() - started
    objective.backward()
    torch.cuda.synchronize()
    if leaf.grad is None:
        raise NumericalError("The full-size independent physical leaf has no gradient")
    return (leaf.grad.detach(), forward_seconds, time.monotonic() - started,
            torch.cuda.max_memory_allocated(), estimate)


def fine_gradient_checks(run, wave, training, public_background, shot, config, old):
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    vp = torch.as_tensor(public_background, device=wave.mask.device)
    planned = wave.choose_checkpoint(vp, shot, config["r2"]["checkpoint_segments"])
    small = direct_vs_segments(vp.device, wave.grid.spacing, wave.settings["dt_solver_s"])
    torch.cuda.empty_cache()
    start_calls = wave.calls
    failed_device_plan = None
    try:
        grad, forward_s, grad_time, peak, estimate = measure_fine_gradient(wave, training, vp, shot)
    except torch.cuda.OutOfMemoryError as error:
        if wave.storage != "device":
            raise
        failed_device_plan = str(error)
    if failed_device_plan is not None:
        gc.collect()
        torch.cuda.empty_cache()
        wave.storage = "cpu"
        planned.update(failed_device_plan=failed_device_plan, selected_storage="cpu")
        grad, forward_s, grad_time, peak, estimate = measure_fine_gradient(wave, training, vp, shot)
    if not torch.isfinite(grad).all() or float(grad.norm()) == 0.:
        raise NumericalError("Nonfinite or degenerate actual fine-wave VJP")
    if peak > .8 * estimate:
        raise ResourceLimit(f"Measured fine VJP violates 20% GPU headroom: peak={peak} free_before={estimate}")
    reference = grad / grad.norm()
    seed = torch.Generator(device="cpu").manual_seed(30030)
    random = torch.randn(grad.shape, generator=seed).to(grad.device)
    random -= (reference * random).sum() * reference
    random /= random.norm()
    direction_records = []
    plain_forwards = []
    with torch.no_grad():
        for direction in (reference, .5 * reference + math.sqrt(.75) * random):
            direction = direction / direction.abs().max()
            analytic = float((direction.double() * grad.double()).sum())
            results = []
            for st in (.5, 1., 2.):
                ts = time.monotonic()
                plus = float(training.loss(wave.forward(vp + st * direction, shot), shot, "H"))
                minus = float(training.loss(wave.forward(vp - st * direction, shot), shot, "H"))
                plain_forwards.append((time.monotonic() - ts) / 2)
                fd = (plus - minus) / (2 * st)
                deviation = abs(fd - analytic) / max(abs(fd), abs(analytic), 1e-30)
                results.append({"max_vp_step_m_s": st, "finite_difference": fd, "relative_error": deviation})
            direction_records.append({"analytic": analytic, "multiperturbation": results})
    if any(abs(r["analytic"]) < 1e-12 or min(obj["relative_error"] for obj in r["multiperturbation"]) > .05
           for r in direction_records):
        raise NumericalError(f"Actual fine solver direction derivative failed: {direction_records}")
    result = {"status": "PASSED", "plan": planned, "small_exact_comparison": small, "directional_derivatives": direction_records,
              "setup": "single fixed public background training shot, full H data term and coarse velocity directions",
              "shot": shot, "forward_seconds": forward_s, "gradient_seconds": grad_time, "peak_allocated_bytes": peak,
              "no_gradient_forward_seconds": sum(plain_forwards) / len(plain_forwards),
              "added_wave_calls": wave.calls - start_calls, "storage_compression": False, "model_gradient_stride": 1}
    write_json(run / "R2/NUMERICAL_CHECKS.json", result)
    return result
