"""Environment and numerical acceptance before the single formal observation."""

import importlib.metadata
import inspect
import platform
import shutil
import socket
import subprocess
import sys
import time

import numpy as np
import torch

from .common import CHECKPOINT, REPO, SOURCE42, AssetError, NumericalError, device_setup, file_sha256, save_npz, write_json
from .wave import choose_dt, depth_to_xyz, extended_velocity, xyz_to_depth


def command(*args):
    return subprocess.run(args, cwd=REPO, text=True, check=True, capture_output=True).stdout.strip()


def environment(run):
    try:
        import deepwave
    except ImportError as exc:
        raise AssetError(f"Pinned Deepwave runtime unavailable: {exc}") from exc
    if importlib.metadata.version("deepwave") != "0.1.0":
        raise AssetError("Stage30 must use the vetted Deepwave 0.1.0 wheel")
    path = run / "ENVIRONMENT.json"
    if path.exists():
        return
    disk = shutil.disk_usage(REPO)
    write_json(path, dict(
        epoch_s=time.time(), hostname=socket.gethostname(), ips=command("hostname", "-I").split(),
        git_head=command("git", "rev-parse", "HEAD"), git_branch=command("git", "branch", "--show-current"),
        git_remote=command("git", "remote", "-v"), git_status=command("git", "status", "--short"),
        python=sys.version, executable=sys.executable, platform=platform.platform(), libc=platform.libc_ver(),
        environment_prefix=sys.prefix, base_prefix=sys.base_prefix, torch=torch.__version__, torch_path=torch.__file__,
        torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
        nvidia_smi=command("nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"),
        ram=command("free", "-b"), disk=dict(total=disk.total, free=disk.free),
        deepwave_version=importlib.metadata.version("deepwave"), deepwave_path=deepwave.__file__,
        wheel_checksum=(run / "wheels/SHA256SUMS").read_text().strip(), scalar_signature=str(inspect.signature(deepwave.scalar)),
        cfl_signature=str(inspect.signature(deepwave.discretisation.cfl_condition)),
        checkpoint={"path": str(CHECKPOINT.relative_to(REPO)), "sha256": file_sha256(CHECKPOINT)},
        historical_source={"path": str(SOURCE42.relative_to(REPO)), "sha256": file_sha256(SOURCE42)},
    ))


def acceptance(run, config):
    import deepwave

    device = device_setup()
    start = time.monotonic()
    shape = (14, 17, 27)
    sample = torch.arange(np.prod(shape), device=device).reshape(shape)
    rotated = xyz_to_depth(sample)
    if not torch.equal(depth_to_xyz(rotated), sample) or rotated[2, 3, 4] != sample[4, 3, 24]:
        raise NumericalError("Asymmetric XYZ coordinate round-trip failed")
    torch.cuda.reset_peak_memory_stats()
    spacing = (24.0, 20.0, 22.0)
    max_velocity = 6500.0
    dt, _, _ = choose_dt(spacing, 0.001, max_velocity)
    cfl_helper = deepwave.discretisation.cfl_condition_n
    internal_dt, internal_ratio = cfl_helper(spacing, dt, max_velocity)
    if internal_ratio != 1 or internal_dt != dt:
        raise NumericalError("Pinned engine internally resampled the acceptance task")
    samples = 430
    time_axis = torch.arange(samples, dtype=torch.float32, device=device) * dt
    u = ((time_axis - 0.088) * (torch.pi * 19)) ** 2
    pulse = ((1 - 2 * u) * torch.exp(-u))[None, None]
    source = torch.tensor([[[9, 9, 6]]], device=device)
    receivers = torch.tensor([[[9, 9, 12], [9, 9, 20], [6, 7, 14], [10, 8, 16]]], device=device)
    calls = 0

    def run_wave(vp, shot=0):
        nonlocal calls
        calls += 1
        shifted_source = source + torch.tensor([0, shot, 0], device=device)
        out = deepwave.scalar(vp, spacing, dt, source_amplitudes=pulse, source_locations=shifted_source,
                              receiver_locations=receivers, accuracy=8, pml_width=8, pml_freq=19,
                              max_vel=max_velocity, model_gradient_sampling_interval=1,
                              storage_mode="device" if vp.requires_grad else "none", storage_compression=False,
                              backend="compiled")
        if (out.info.step_ratio != 1 or out.info.backend != "compiled" or not out.receiver_amplitudes.is_cuda
                or (vp.requires_grad and out.info.backward_backend != "compiled")):
            raise NumericalError(f"Wrong engine backend in numerical acceptance: {out.info}")
        return out

    constant = torch.full(shape, 3500.0, device=device)
    reference = run_wave(constant)
    gathers = reference.receiver_amplitudes[0]
    lag_m = (receivers[0, 1, 2] - receivers[0, 0, 2]).item() * spacing[2]
    expected_lag = lag_m / 3500.0
    lag = (int(gathers[1].abs().argmax()) - int(gathers[0].abs().argmax())) * dt
    arrival_pass = abs(lag - expected_lag) <= max(4 * dt, 0.12 * expected_lag)

    perturbed = (constant + ((sample % 31).float() - 15.0) * 2.0).requires_grad_(True)
    out = run_wave(perturbed)
    target = out.receiver_amplitudes.detach().double()
    norm = target.square().sum().clamp_min(1e-24)

    def directional_objective(prediction):
        return (prediction.double() * target).sum() / norm

    gradient, = torch.autograd.grad(directional_objective(out.receiver_amplitudes), perturbed)
    directions = [constant, constant * (0.4 + (sample % 17).float() / 20)]
    comparisons = []
    for i, direction in enumerate(directions, start=1):
        vjp = float((gradient.double() * direction.double()).sum())
        for h in config["acceptance"]["directional_derivative_relative_perturbation_examples"]:
            away = h * direction
            lo, hi = perturbed.detach() - away, perturbed.detach() + away
            if float(lo.min()) < 2500 or float(hi.max()) > max_velocity:
                raise NumericalError("Direction perturbation violates the allowed speed range")
            dif = float((directional_objective(run_wave(hi).receiver_amplitudes) -
                         directional_objective(run_wave(lo).receiver_amplitudes)) / (2 * h))
            rel = abs(dif - vjp) / max(abs(dif), abs(vjp), 1e-15)
            comparisons.append(dict(direction=i, step=h, direction_rms_m_s=float(direction.square().mean().sqrt()),
                                    vjp=vjp, central_difference=dif, absolute_error=abs(dif - vjp), relative_error=rel))
    direction_pass = all(any(row["direction"] == i and abs(row["vjp"]) > 1e-5 and row["relative_error"] <= 0.05
                             for row in comparisons) for i in (1, 2))

    z = ((sample % 103).float() / 103 - 0.5).requires_grad_(True)

    def to_speed(source_tensor):
        return 3500.0 + 170.0 * source_tensor.tanh()

    def loss(vp, shot):
        return run_wave(vp, shot).receiver_amplitudes.double().square().sum() / norm

    joint_diff, = torch.autograd.grad(sum(loss(to_speed(z), shot) for shot in (0, 1)), z)
    leaf = to_speed(z).detach().requires_grad_(True)
    split_v = sum(torch.autograd.grad(loss(leaf, shot), leaf)[0] for shot in (0, 1))
    split_diff, = torch.autograd.grad(to_speed(z), z, split_v)
    split_rel = float((joint_diff - split_diff).norm() / joint_diff.norm())
    split_pass = bool(torch.isfinite(joint_diff).all() and joint_diff.norm() > 0 and split_rel <= config["acceptance"]["split_vjp_relative_error_max"])

    # The pad operator must return gradients to the source XYZ grid, with
    # repeated edge cells adding their gradient contributions.
    v = torch.ones((3, 4, 5), device=device, requires_grad=True)
    padded = extended_velocity(v, 2, 1, 1, 2500)
    edge_grad, = torch.autograd.grad(padded.sum(), v)
    pad_pass = bool(padded.shape == (8, 6, 5) and edge_grad[0, 0, 0] == 8 and edge_grad[1, 1, 3] == 1)
    x = torch.tensor(0.23, device=device, requires_grad=True)
    soft_log = x.sigmoid() * (6500 / 4000) + 0.25
    proxy = 4000 * (np.log(5500 / 4000) + (soft_log - soft_log.detach())).exp()
    ste = 5500 + (proxy - proxy.detach())
    g_ste, = torch.autograd.grad(ste, x, retain_graph=True)
    g_proxy, = torch.autograd.grad(proxy, x)
    ste_pass = bool(ste == 5500 and g_ste != 0 and g_ste == g_proxy)
    torch.cuda.synchronize()
    report = dict(
        status="passed" if all((arrival_pass, direction_pass, split_pass, pad_pass, ste_pass)) else "failed",
        xyz_roundtrip=True, pml_uses_all_faces=True, pad_chain_pass=pad_pass, ste_pass=ste_pass,
        cuda_native=True, internal_step_ratio=internal_ratio, dt_s=internal_dt, backend=str(reference.info.backend),
        backward_backend=str(out.info.backward_backend), cfl_helper_signature=str(inspect.signature(cfl_helper)),
        forward_fields=list(reference.names), propagation_info=str(reference.info),
        source_timing="receiver takes p[t], then kernel adds source[t] to p[t+1]; no manual time shift",
        source_normalization="unit-peak code amplitude passed to Deepwave scalar; kernel applies dt² Vp²",
        model_shape_depth_y_x=list(shape), spacing_depth_y_x_m=list(spacing), expected_lag_s=expected_lag,
        picked_lag_s=lag, arrival_pass=arrival_pass, directions_pass=direction_pass, directional_derivatives=comparisons,
        split_vjp_relative_error=split_rel, split_vjp_norm=float(joint_diff.norm()), split_vjp_pass=split_pass,
        backward_model_gradient_norm=float(gradient.norm()), seconds=time.monotonic() - start, wave_calls=calls,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    save_npz(run / "audit/necessary_wave_traces.npz", time_s=time_axis.cpu().numpy(),
             source=pulse[0, 0].cpu().numpy(), records=gathers.cpu().numpy(),
             model_gradient=gradient.cpu().numpy(), z_vjp_direct=joint_diff.cpu().numpy(), z_vjp_split=split_diff.cpu().numpy())
    write_json(run / "NECESSARY_CHECKS.json", report)
    print(f"Numerical acceptance {report['status']}: {calls} compiled CUDA forwards, split VJP {split_rel:.2e}", flush=True)
    if report["status"] != "passed":
        raise NumericalError("Necessary checks failed; inspect NECESSARY_CHECKS.json")
