"""The shared 3D scalar observation operator and fixed Stage30 data terms."""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .common import NumericalError, device_setup, file_sha256, read_json, read_npz, save_npz, update_resource_plan, write_json


def frequency_window(frequencies, corners):
    a, b, c, d = corners
    rise = (1 - np.cos(np.pi * np.clip((frequencies - a) / (b - a), 0, 1))) / 2
    fall = (1 + np.cos(np.pi * np.clip((frequencies - c) / (d - c), 0, 1))) / 2
    return rise * fall


def solver_wavelet(config, dt, stride, duration, spacing):
    w = config["wave"]["wavelet"]
    fp = config["confirmed_decisions"]["wavelet_spectral_acceptance"]
    samples = int(round(duration / (dt * stride))) * stride + 1
    fft_n = 1 << max(16, (8 * samples - 1).bit_length())
    frequencies = np.fft.rfftfreq(fft_n, dt)
    base_spectrum = frequency_window(frequencies, w["half_cosine_corner_frequencies_hz"])
    time_axis = np.arange(samples) * dt
    delay = w["nominal_delay_s"]
    delayed = np.fft.irfft(base_spectrum * np.exp(-2j * np.pi * frequencies * delay), n=fft_n)[:samples]
    end_taper = w["nominal_end_taper_s"]
    distance_from_end = np.maximum(0, np.minimum(time_axis, duration - time_axis))
    taper = (1 - np.cos(np.pi * np.minimum(distance_from_end / end_taper, 1))) / 2
    wavelet = delayed * taper
    wavelet = (w["peak_amplitude"] * wavelet / np.max(np.abs(wavelet))).astype(np.float32)

    amplitudes = np.abs(np.fft.rfft(wavelet.astype(np.float64), n=fft_n))
    energies = amplitudes ** 2
    energies[1:-1] *= 2
    min_vp = min(config["petrophysics"]["cover_vp_m_s"], *config["petrophysics"]["raw_class_vp_m_s"])
    grid_limit = min_vp / (config["wave"]["min_points_per_shortest_wavelength"] * max(spacing))
    significant = frequencies[amplitudes >= fp["significant_amplitude_fraction_inclusive"] * amplitudes.max()][-1]
    secondary = frequencies[amplitudes >= fp["secondary_amplitude_fraction_inclusive"] * amplitudes.max()][-1]
    report = {
        "fft_n": fft_n, "duration_s": duration, "solver_dt_s": dt, "nt_solver": samples,
        "delay_s": delay, "end_taper_s": end_taper, "peak_amplitude": float(np.abs(wavelet).max()),
        "significant_frequency_hz": float(significant), "frequency_0p1_percent_hz": float(secondary),
        "grid_frequency_limit_hz": float(grid_limit),
        "points_per_wavelength": float(min_vp / (significant * max(spacing))),
        "energy_fraction_above_grid_limit": float(energies[frequencies > grid_limit].sum() / energies.sum()),
        "accepted": bool(significant <= grid_limit),
    }
    return report, dict(source_amplitudes=wavelet, solver_time_s=time_axis, frequencies_hz=frequencies,
                        amplitude_spectrum=amplitudes, energy_spectrum=energies)


def choose_dt(spacing, record_dt, max_vel):
    # Deepwave's default dimension-independent Courant number is 0.6.
    cfl_limit = 0.6 / (max_vel * math.sqrt(sum(h ** -2 for h in spacing)))
    ratio = max(1, math.ceil(record_dt / (0.90 * cfl_limit)))
    return record_dt / ratio, ratio, cfl_limit


def xyz_to_depth(volume):
    return volume.flip(-1).permute(2, 1, 0)


def depth_to_xyz(volume):
    return volume.permute(2, 1, 0).flip(-1)


def extended_velocity(vp, top, side, bottom, cover):
    depth = xyz_to_depth(vp)
    extended = F.pad(depth[None, None], (side, side, side, side, 0, bottom), mode="replicate")[0, 0]
    return F.pad(extended, (0, 0, 0, 0, top, 0), value=cover).contiguous()


def write_survey(run, config, public):
    from deepwave.discretisation import cfl_condition_n

    wave, survey = config["wave"], config["survey"]
    spacing = public["spacing_xyz"]
    if not np.allclose(spacing, spacing[0], rtol=0, atol=1e-9):
        raise NumericalError("The configured uniform survey grid requires equal XYZ spacing")
    h = float(spacing[0])
    z0 = public["origin_xyz"][2]
    nz = public["S"].shape[-1]
    top, side, bottom = (wave[key] for key in ("min_top_cover_cells", "lateral_extension_cells_each_face", "bottom_extension_cells"))
    plane_z = int(np.ceil((float(public["surface_z"].max()) - z0) / h + survey["min_source_receiver_plane_above_surface_cells"]))
    plane_depth = nz - 1 + top - plane_z
    if plane_depth < survey["min_source_receiver_plane_below_top_pml_cells"]:
        raise NumericalError("Survey plane is too close to the upper PML")

    source_xy = np.array([(x, y) for x in survey["source_axis_xy_indices"] for y in survey["source_axis_xy_indices"]])
    receiver_xy = np.array([(x, y) for x in survey["receiver_axis_xy_indices"] for y in survey["receiver_axis_xy_indices"]])
    sources = np.column_stack((np.full(len(source_xy), plane_depth), source_xy[:, ::-1] + side))
    receivers = np.column_stack((np.full(len(receiver_xy), plane_depth), receiver_xy[:, ::-1] + side))
    receiver_mask = np.linalg.norm(source_xy[:, None] - receiver_xy[None, :], axis=-1) >= survey["exclude_horizontal_offsets_below_cells"]
    grid_shape = len(survey["source_axis_xy_indices"])
    heldout = [grid_shape * i + j for i, j in survey["heldout_source_grid_indices"]]
    train = [shot for shot in range(len(sources)) if shot not in heldout]
    groups = [[shot for shot in train if (sum(divmod(shot, grid_shape)) % 3) == g] for g in range(3)]
    if not all(len(group) == survey["shots_per_update"] for group in groups):
        groups = [train[g::3] for g in range(3)]

    record_dt = wave["dt_record_s"]
    dt, stride, cfl_limit = choose_dt(spacing, record_dt, wave["max_vel_m_s"])
    internal_dt, internal_ratio = cfl_condition_n(spacing, dt, wave["max_vel_m_s"])
    if internal_ratio != 1 or internal_dt != dt:
        raise NumericalError("Survey time step fails the installed 3D CFL helper")
    duration = wave["nominal_duration_s"]
    furthest = np.maximum(source_xy, (nz - 1) - source_xy) * h
    direct_bound_m = np.linalg.norm(np.column_stack((furthest, np.full(len(sources), plane_z * h))), axis=1).max()
    receiver_bound_m = np.linalg.norm(np.column_stack((np.maximum(receiver_xy, (nz - 1) - receiver_xy) * h,
                                                      np.full(len(receivers), plane_z * h))), axis=1).max()
    conservative_seconds = (direct_bound_m + receiver_bound_m) / config["petrophysics"]["cover_vp_m_s"] + wave["wavelet"]["nominal_delay_s"]
    duration = max(duration, math.ceil(conservative_seconds / record_dt) * record_dt)
    spectrum, arrays = solver_wavelet(config, dt, stride, duration, spacing)
    metadata = dict(spectrum, record_dt_s=record_dt, stride=stride, cfl_limit_s=cfl_limit,
                    internal_step_ratio=internal_ratio, train_shots=train, train_groups=groups,
                    top_cover=top, edge_padding=side, bottom_padding=bottom,
                    plane_z_m=float(z0 + plane_z * h), plane_depth_index=plane_depth,
                    expected_conservative_travel_plus_delay_s=float(conservative_seconds),
                    origin_xyz=list(public["origin_xyz"]), spacing_xyz=spacing.tolist(),
                    pml_width_cells=wave["pml_width_cells_each_face"],
                    record_count=1 + int(round(duration / record_dt)))
    if not (run / "public/survey.npz").exists():
        save_npz(run / "public/survey.npz", sources_depth_y_x=sources, receivers_depth_y_x=receivers,
                 source_xy_indices=source_xy, receiver_xy_indices=receiver_xy, receiver_mask=receiver_mask, **arrays)
    if not (run / "public/survey.json").exists():
        write_json(run / "public/survey.json", metadata)
    if not spectrum["accepted"]:
        raise NumericalError("The actual injected source spectrum violates the eight-points-per-wavelength condition")
    if not (run / "private/geometry/HOLDOUT.json").exists():
        write_json(run / "private/geometry/HOLDOUT.json", {"heldout_shots": heldout})


class Acoustic:
    def __init__(self, run, config, device):
        self.settings = read_json(run / "public/survey.json")
        self.config = config["wave"]
        self.cover = config["petrophysics"]["cover_vp_m_s"]
        arrays = read_npz(run / "public/survey.npz")
        self.source = torch.as_tensor(arrays["source_amplitudes"], device=device)[None, None]
        self.source_locations = torch.as_tensor(arrays["sources_depth_y_x"], device=device)[:, None]
        self.receiver_locations = torch.as_tensor(arrays["receivers_depth_y_x"], device=device)[None]
        self.mask = torch.as_tensor(arrays["receiver_mask"], device=device)
        self.last_info = None
        self.calls = 0

    def forward(self, vp, shot, *, final_field=False, callback=None, callback_frequency=1):
        import deepwave

        s, cfg = self.settings, self.config
        velocity = extended_velocity(vp, s["top_cover"], s["edge_padding"], s["bottom_padding"], self.cover)
        self.calls += 1
        capture = {} if callback is None else {"forward_callback": callback, "callback_frequency": callback_frequency}
        output = deepwave.scalar(
            velocity, s["spacing_xyz"][::-1], s["solver_dt_s"], source_amplitudes=self.source,
            source_locations=self.source_locations[shot:shot + 1], receiver_locations=self.receiver_locations,
            accuracy=cfg["space_accuracy_order"], pml_width=cfg["pml_width_cells_each_face"],
            pml_freq=cfg["pml_freq_hz"], max_vel=cfg["max_vel_m_s"], model_gradient_sampling_interval=1,
            storage_mode="device" if vp.requires_grad else "none", storage_compression=False, backend="compiled",
            **capture,
        )
        self.last_info = output.info
        if output.info.step_ratio != 1 or output.info.backend != "compiled":
            raise NumericalError(f"Unexpected acoustic backend or internal sampling: {output.info}")
        gather = output.receiver_amplitudes[0, :, ::s["stride"]].contiguous()
        if gather.shape != (self.mask.shape[1], s["record_count"]):
            raise NumericalError(f"Acoustic record has unexpected shape {gather.shape}")
        return (gather, output.wavefield_0.detach()) if final_field else gather


class DataBands:
    def __init__(self, samples, record_dt, config):
        self.samples = samples
        f = np.fft.rfftfreq(3 * samples, record_dt)
        self.windows = {band: frequency_window(f, config[key]) for band, key in
                        (("L", "low_band_half_cosine_corners_hz"), ("F", "full_band_half_cosine_corners_hz"))}

    def filter(self, recordings, band):
        n = self.samples
        coeff = torch.as_tensor(self.windows[band], dtype=recordings.dtype, device=recordings.device)
        padded = F.pad(recordings, (n, n))
        return torch.fft.irfft(torch.fft.rfft(padded) * coeff, n=3 * n)[..., n:2 * n]

    def energy(self, recordings, mask, band):
        residual = self.filter(recordings, band)
        return (residual * mask[..., None]).square().sum(dtype=torch.float64)


def observe(run, config):
    device = device_setup()
    wave = Acoustic(run, config, device)
    bands = DataBands(wave.settings["record_count"], wave.settings["record_dt_s"], config["misfit"])
    truth = torch.as_tensor(read_npz(run / "private/truth.npz")["vp"], device=device)
    background = torch.as_tensor(read_npz(run / "public/velocity_background.npz")["vp"], device=device)
    train = wave.settings["train_shots"]
    heldout = read_json(run / "private/geometry/HOLDOUT.json")["heldout_shots"]
    rows = []
    with torch.no_grad():
        for shot in range(len(wave.source_locations)):
            path = run / f"private/shot_observations/shot{shot:02d}.npz"
            if path.exists():
                rows.append(read_npz(path))
                continue
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            first = shot == train[0]
            clean = wave.forward(truth, shot, final_field=first)
            if first:
                clean, final = clean
            torch.cuda.synchronize()
            forward_s = time.monotonic() - start
            bg = wave.forward(background, shot)
            row = dict(clean=clean.cpu().numpy(), background=bg.cpu().numpy())
            if not all(np.isfinite(array).all() for array in row.values()):
                raise NumericalError(f"Nonfinite traces in shot {shot}")
            if first:
                row["final_wavefield"] = final.cpu().numpy()
                update_resource_plan(run, {"event": "first_observation_shot", "shot": shot, "seconds": forward_s,
                                           "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                                           "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()})
            save_npz(path, **row)
            rows.append(row)
            print(f"observation {shot + 1}/{len(wave.source_locations)} clean forward {forward_s:.3f}s", flush=True)

    clean, bg = (torch.as_tensor(np.stack([row[key] for row in rows]), dtype=torch.float64) for key in ("clean", "background"))
    mask = wave.mask.cpu()
    noise_cfg = config["confirmed_decisions"]["noise"]
    generator = torch.Generator(device="cpu").manual_seed(noise_cfg["seed"])
    noise = bands.filter(torch.randn(clean.shape, generator=generator, dtype=torch.float64), "F")
    signal_energy = float(bands.energy(clean[train] - bg[train], mask[train], "F"))
    noise_energy = float(bands.energy(noise[train], mask[train], "F"))
    eps = config["misfit"]["noisy_background_energy_epsilon"]
    diagnostics = {"train_signal_energy": signal_energy, "train_unscaled_noise_energy": noise_energy}
    if not all(math.isfinite(x) and x > eps for x in (signal_energy, noise_energy)):
        write_json(run / "private/NOISE_DEGENERACY.json", {key: str(value) for key, value in diagnostics.items()})
        raise NumericalError("Degenerate clean background difference or unit noise energy")
    alpha = math.sqrt(signal_energy / noise_energy) / (10 ** (noise_cfg["snr_target_db"] / 20))
    observed = (clean + alpha * noise).float()
    realized = observed.double() - clean
    actual_snr = 10 * math.log10(signal_energy / float(bands.energy(realized[train], mask[train], "F")))
    diagnostics.update(alpha=alpha, verified_train_snr_full_db=actual_snr)
    path = run / "private/NOISE_CALIBRATION.json"
    if not path.exists():
        write_json(path, diagnostics)
    if abs(actual_snr - noise_cfg["snr_target_db"]) > noise_cfg["snr_tolerance_db"]:
        raise NumericalError("Saved FP32 records do not meet the prescribed 30 dB acceptance")
    denominator = [float(bands.energy(observed[train].double() - bg[train], mask[train], band)) for band in ("L", "F")]
    if not all(math.isfinite(x) and x > eps for x in denominator):
        raise NumericalError("Degenerate fixed training misfit energy")
    denominator = np.asarray(denominator) + eps
    outputs = (
        (run / "observations/train.npz", dict(shots=train, noisy=observed[train].numpy(), bg=bg[train].float().numpy(), denominator=denominator)),
        (run / "observations/heldout/heldout.npz", dict(shots=heldout, noisy=observed[heldout].numpy(), bg=bg[heldout].float().numpy())),
        (run / "private/observations.npz", dict(clean=clean.float().numpy(), realized_noise=realized.numpy(), injected_noise=(alpha * noise).numpy())),
    )
    for file, data in outputs:
        if not file.exists():
            save_npz(file, **data)
    write_json(run / "manifests/OBSERVATIONS_SEALED.json", {str(file.relative_to(run)): file_sha256(file) for file, _ in outputs})
    write_json(run / "manifests/TRAIN_SEALED.json", {"train.npz": file_sha256(outputs[0][0])})
