"""Run the already registered fine-grid shot and optional source only after core verification."""

import argparse
import math
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
REPO = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from scripts.stage30.common import (
    NumericalError, assets, device_setup, file_sha256, inference_firewall, read_json, read_npz,
    save_npz, time_left, update_resource_plan, write_json,
)
from scripts.stage30.wave import Acoustic, DataBands, choose_dt, extended_velocity, frequency_window


def fine_shot(parent, config):
    import deepwave

    out = parent / "optional_fine_grid"
    if (out / "SEALED.json").exists():
        return read_json(out / "SEALED.json")
    device = device_setup()
    wave = Acoustic(parent, config, device)
    settings = wave.settings
    survey = read_npz(parent / "public/survey.npz")
    truth = torch.as_tensor(read_npz(parent / "private/truth.npz")["vp"], device=device)
    shots = read_npz(parent / "observations/train.npz")
    shot = int(shots["shots"][0])
    observations = read_npz(parent / "private/observations.npz")
    coarse = observations["clean"][shot]
    background = shots["bg"][0]
    noise = observations["realized_noise"][shot]
    mask = wave.mask[shot].cpu()

    coarse_h = np.asarray(settings["spacing_xyz"][::-1])
    h = coarse_h / 2
    dt, stride, _ = choose_dt(h, settings["record_dt_s"], config["wave"]["max_vel_m_s"])
    _, ratio = deepwave.discretisation.cfl_condition_n(h.tolist(), dt, config["wave"]["max_vel_m_s"])
    if ratio != 1 or 2 * dt != settings["solver_dt_s"]:
        raise NumericalError("Fine simulation time axis does not align with coarse state")

    # Double both the FFT length and sample rate so the same discrete set of
    # physical frequencies defines the continuous delayed pulse before tapering.
    n_fft = 2 * settings["fft_n"]
    frequency = np.fft.rfftfreq(n_fft, dt)
    wave_cfg = config["wave"]["wavelet"]
    frequency_response = frequency_window(frequency, wave_cfg["half_cosine_corner_frequencies_hz"])
    time_s = np.arange(2 * (settings["nt_solver"] - 1) + 1) * dt
    phasor = np.exp(-2j * np.pi * frequency * settings["delay_s"])
    untapered = np.fft.irfft(frequency_response * phasor, n=n_fft)[:time_s.size]
    from_end = np.maximum(0, np.minimum(time_s, settings["duration_s"] - time_s))
    envelope = (1 - np.cos(np.pi * np.minimum(from_end / settings["end_taper_s"], 1))) / 2
    tapered = untapered * envelope
    unscaled = tapered / np.abs(tapered[::2]).max()
    waveform_error = float(np.max(np.abs(unscaled[::2] - survey["source_amplitudes"])))
    if waveform_error > 2e-7:
        raise NumericalError("Fine-grid wavelet disagrees with the sealed coarse source")
    source_scale = float(coarse_h.prod() / h.prod())
    source = torch.as_tensor(source_scale * unscaled, dtype=torch.float32, device=device)[None, None]

    with torch.no_grad():
        velocity = extended_velocity(truth, settings["top_cover"], settings["edge_padding"], settings["bottom_padding"], wave.cover)
        # Coordinates at odd fine indices lie on original cell boundaries.
        # Use a fixed half-open extent convention toward larger indices.
        for dim, size in enumerate(velocity.shape):
            velocity = velocity.index_select(dim, (torch.arange(2 * size - 1, device=device) + 1) // 2)
        model_dims = list(velocity.shape)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        fine = deepwave.scalar(
            velocity.contiguous(), h.tolist(), dt, source_amplitudes=source,
            source_locations=2 * wave.source_locations[shot:shot + 1], receiver_locations=2 * wave.receiver_locations,
            accuracy=config["wave"]["space_accuracy_order"], pml_width=2 * settings["pml_width_cells"],
            pml_freq=config["wave"]["pml_freq_hz"], max_vel=config["wave"]["max_vel_m_s"],
            model_gradient_sampling_interval=1, storage_mode="none", storage_compression=False, backend="compiled",
        )
        records = fine.receiver_amplitudes[0, :, ::stride].cpu().numpy()
        seconds = time.monotonic() - t
    if fine.info.step_ratio != 1 or fine.info.backend != "compiled" or records.shape != coarse.shape or not np.isfinite(records).all():
        raise NumericalError("Fine shot violates the frozen record or solver contract")

    bands = DataBands(coarse.shape[-1], settings["record_dt_s"], config["misfit"])
    coarse_t, fine_t, bg_t, noise_t = (torch.as_tensor(a, dtype=torch.float64) for a in (coarse, records, background, noise))
    energy = {}
    for label, signal in (("coarse", coarse_t), ("fine", fine_t), ("difference", fine_t - coarse_t),
                          ("coarse_minus_public_background", coarse_t - bg_t), ("injected_noise", noise_t)):
        energy[label] = float(bands.energy(signal, mask, "F"))
    c_spec, f_spec = (np.fft.rfft(bands.filter(t, "F")[mask].numpy(), axis=-1) for t in (coarse_t, fine_t))
    t_freq = np.fft.rfftfreq(coarse.shape[-1], settings["record_dt_s"])
    passband = (t_freq >= 1) & (t_freq <= 5)
    cross = (f_spec * c_spec.conj())[:, passband]
    weights = np.abs(cross)
    phase_rms = np.sqrt(np.sum(weights * np.angle(cross) ** 2) / weights.sum())
    result = dict(
        status="COMPLETED", shot=shot, forward_calls=1, elapsed_s=seconds, internal_steps_ratio=fine.info.step_ratio,
        shape_depth_y_x=model_dims, spacing_depth_y_x_m=h.tolist(), solver_dt_s=dt, pml_width_cells=2 * settings["pml_width_cells"],
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
        source_amplitude_multiplier=source_scale, coarse_source_resample_max_abs_error=waveform_error,
        units_reference="https://ausargeo.com/deepwave/units", discretisation_reference="https://ausargeo.com/deepwave/discretisation",
        source_convention="single-cell -v² dt², no automatic volume division; preserve cell-integrated monopole strength",
        interface_convention="same physical affine and half-open boundaries, tie on the larger axis index",
        full_band_relative_l2=math.sqrt(energy["difference"] / energy["coarse"]),
        reflection_sensitive_relative_l2=math.sqrt(energy["difference"] / energy["coarse_minus_public_background"]),
        noise_relative_discrepancy=math.sqrt(energy["difference"] / energy["injected_noise"]),
        full_band_rms_amplitude_ratio=math.sqrt(energy["fine"] / energy["coarse"]),
        full_band_cross_spectral_phase_rms_rad=float(phase_rms), energies=energy,
    )
    save_npz(out / "fine_shot.npz", fine=records, coarse=coarse, public_background=background, noise=noise,
             fine_solver_time_s=time_s, fine_injected_source=source[0, 0].cpu().numpy(), valid_receivers=mask.numpy())
    result["data_sha256"] = file_sha256(out / "fine_shot.npz")
    write_json(out / "SEALED.json", result)
    update_resource_plan(parent, {"event": "optional_fine_shot", "forward_calls": 1, "elapsed_s": seconds})
    print(f"Fine grid sealed: full relative L2 {result['full_band_relative_l2']:.5g}, background-sensitive {result['reflection_sensitive_relative_l2']:.5g}", flush=True)
    return result


def prepare_extension(parent, extension, config):
    extension.mkdir(exist_ok=True)
    mandatory = (
        "ENVIRONMENT.json", "RESOURCE_BUDGET.json", "NECESSARY_CHECKS.json", "INVERSION_SEALED.json",
        "manifests/INPUTS_PUBLIC.json", "manifests/TRAIN_SEALED.json", "manifests/OBSERVATIONS_SEALED.json",
        "public/conditions.npz", "public/survey.npz", "public/survey.json", "public/velocity_background.npz",
        "observations/train.npz", "observations/heldout/heldout.npz", "private/truth.npz", "private/observations.npz",
    )
    inv = read_json(parent / "INVERSION_SEALED.json")
    origins = sorted(set(mandatory) | {inv["path"]})
    for relative in origins:
        source = parent / relative
        dest = extension / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.link(source, dest)
    if not (extension / "PROTOCOL.json").exists():
        write_json(extension / "PROTOCOL.json", dict(
            profile=config["profile"], run_config=config, parent=parent.name,
            parent_evaluation_sha256=file_sha256(parent / "evaluation/EVALUATION.json"),
            inputs=assets(parent, [parent / name for name in origins]),
        ))


def source_phase(extension, phase):
    config = read_json(extension / "PROTOCOL.json")["run_config"]
    if phase == "baseline":
        from scripts.stage30.flow import baseline as execute
    elif phase == "generate":
        from scripts.stage30.optimize import generate as execute
    else:
        from scripts.stage30.postprocess import evaluate as execute
    if phase != "evaluate":
        inference_firewall(extension, phase)
    start = time.time()
    execute(extension, config)
    write_json(extension / f"manifests/{phase}_TIMING.json", {"phase": phase, "elapsed_s": time.time() - start})


def run_optional_source(parent, config):
    gen = read_json(parent / "GENERATION_SEALED.json")
    base = read_json(parent / "baseline/BASELINE_SEALED.json")
    evaluate = read_json(parent / "evaluation/EVALUATION.json")
    estimate = 1.2 * (gen["elapsed_s"] + base["seconds"] + evaluate["elapsed_s"])
    reserve = config["resources"]["minimum_final_evaluation_reserve_s"]
    remaining = time_left(parent, reserve)
    allowed = remaining > estimate
    decision = parent / "manifests/OPTIONAL_SOURCE_DECISION.json"
    if not decision.exists():
        write_json(decision, {"remaining_after_reserve_s": remaining, "estimated_seed142_s": estimate,
                              "execute": allowed, "basis": "time and memory from the primary run; no score involved"})
    else:
        allowed = read_json(decision)["execute"]
    if not allowed:
        return
    extension = parent / "optional_seed142"
    secondary = {**config, "flow": {**config["flow"], "primary_source_seed": config["flow"]["optional_source_seed"]}}
    prepare_extension(parent, extension, secondary)
    phases = (("baseline", "baseline/BASELINE_SEALED.json"), ("generate", "GENERATION_SEALED.json"), ("evaluate", "evaluation/EVALUATION.json"))
    for phase, seal in phases:
        if (extension / seal).exists():
            continue
        print(f"seed 142 {phase} start", flush=True)
        command = [sys.executable, __file__, "--run-dir", str(extension), "--source-phase", phase]
        with (extension / "COMMANDS.md").open("a", encoding="utf-8") as f:
            f.write("\n" + " ".join(command) + "\n")
        subprocess.run(command, check=True, cwd=REPO)
    paths = [extension / seal for _, seal in phases]
    if not (extension / "SEALED.json").exists():
        write_json(extension / "SEALED.json", {"seed": secondary["flow"]["primary_source_seed"],
                   "status": read_json(extension / "evaluation/EVALUATION.json")["status"], "artifacts": assets(extension, paths)})
    print("seed 142 sealed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-phase", choices=("baseline", "generate", "evaluate"))
    args = parser.parse_args()
    parent = args.run_dir.resolve()
    if args.source_phase:
        source_phase(parent, args.source_phase)
        return
    verified = read_json(parent / "VERIFICATION.json")["verified_artifacts"]
    for path in ("evaluation/EVALUATION.json", "GENERATION_SEALED.json", "figures/FIGURE_MANIFEST.json"):
        if file_sha256(parent / path) != verified[path]:
            raise NumericalError(f"Core result changed: {path}")
    config = read_json(parent / "PROTOCOL.json")["run_config"]
    if not (parent / "optional_fine_grid/SEALED.json").exists() and time_left(parent, 120) > 0:
        fine_shot(parent, config)
    run_optional_source(parent, config)


if __name__ == "__main__":
    main()
