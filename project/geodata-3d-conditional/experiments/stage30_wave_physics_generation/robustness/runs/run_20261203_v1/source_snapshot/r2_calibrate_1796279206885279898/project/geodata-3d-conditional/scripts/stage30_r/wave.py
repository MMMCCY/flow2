"""Fine CUDA propagation and physical-time survey construction."""

import math

import numpy as np
import torch

from scripts.stage30.common import NumericalError, ResourceLimit
from scripts.stage30.wave import DataBands, choose_dt, frequency_window, solver_wavelet


def solver_time(grid, settings, old):
    from deepwave.discretisation import cfl_condition_n
    record_dt = settings["record_dt_s"]
    dt, stride, cfl = choose_dt(grid.spacing, record_dt, old["wave"]["max_vel_m_s"])
    official, ratio = cfl_condition_n(grid.spacing, dt, old["wave"]["max_vel_m_s"])
    if ratio != 1 or not math.isclose(dt, official, rel_tol=0, abs_tol=1e-15):
        raise NumericalError(f"Nested grid would invoke internal subdivision: {dt}, {official}, {ratio}")
    count = (settings["record_count"] - 1) * stride + 1
    return dt, stride, cfl, np.arange(count, dtype=np.float64) * dt


def high_wavelet(t, corners, duration, delay, taper, peak):
    # Integrate the continuous, zero-phase amplitude spectrum. Its nonnegative
    # spectrum attains the maximum zero-phase amplitude at the chosen delay.
    nodes, weights = np.polynomial.legendre.leggauss(80)
    samples, quadrature = [], []
    for lower, upper in zip(corners, corners[1:]):
        frequency = lower + (nodes + 1.) * (upper - lower) * .5
        samples.append(frequency)
        quadrature.append(weights * (upper - lower) * .5 * frequency_window(frequency, corners))
    frequencies, weighted = np.concatenate(samples), np.concatenate(quadrature)
    trace = (np.cos(2 * np.pi * (t[:, None] - delay) * frequencies[None]) @ weighted) / weighted.sum()
    end_dist = np.maximum(0, np.minimum(t, duration - t))
    window = (1 - np.cos(np.pi * np.minimum(end_dist / taper, 1))) / 2
    return (trace * window * peak).astype(np.float32)


def spectral_report(t, source, grid, limits):
    fft_size = 1 << max(16, (8 * len(t) - 1).bit_length())
    frequencies = np.fft.rfftfreq(fft_size, t[1] - t[0])
    amplitude = np.abs(np.fft.rfft(source.astype(np.float64), n=fft_size))
    relative = amplitude / amplitude.max()
    energy = amplitude ** 2
    energy[1:-1] *= 2
    high = float(frequencies[relative >= .01][-1])
    grid_limit = 2500.0 / (8 * max(grid.spacing))
    report = {"fft_count": fft_size, "significant_hz_1pct": high, "significant_hz_0p1pct": float(frequencies[relative >= .001][-1]),
              "grid_limit_hz": grid_limit, "points_per_shortest_significant_wavelength": 2500.0 / (high * max(grid.spacing)),
              "target_source_window_hz": limits, "energy_fraction_outside_target": float(
                  energy[(frequencies < limits[0]) | (frequencies > limits[-1])].sum() / energy.sum()),
              "energy_fraction_above_grid_limit": float(energy[frequencies > grid_limit].sum() / energy.sum())}
    if high > grid_limit:
        raise NumericalError("Injected high frequency waveform exceeds eight points per significant wavelength")
    return report, {"frequencies_hz": frequencies, "amplitude_spectrum": amplitude, "energy_spectrum": energy}


def survey(grid, archived, settings, old, high=None):
    old_sources = archived["sources_depth_y_x"]
    old_receivers = archived["receivers_depth_y_x"]
    if high is None:
        receivers, mask = old_receivers, archived["receiver_mask"]
    else:
        axis_x = set(archived["receiver_xy_indices"][:, 0])
        axis_y = set(archived["receiver_xy_indices"][:, 1])
        new_axis = range(2, 63, 2)
        new_xy = np.array([(x, y) for x in sorted(axis_x.union(new_axis)) for y in sorted(axis_y.union(new_axis))])
        receivers = np.column_stack((np.full(len(new_xy), old_sources[0, 0]), new_xy[:, ::-1] + grid.side))
        assert set(map(tuple, old_receivers)) < set(map(tuple, receivers))
        separation = np.linalg.norm(archived["source_xy_indices"][:, None] - new_xy[None], axis=-1)
        mask = separation >= old["survey"]["exclude_horizontal_offsets_below_cells"]
    dt, stride, cfl, t = solver_time(grid, settings, old)
    duration = (settings["record_count"] - 1) * settings["record_dt_s"]
    config = old["wave"]["wavelet"]
    if high is None:
        _, parameters = solver_wavelet(old, dt, stride, duration, grid.spacing)
        source = parameters["source_amplitudes"]
        deviation = np.max(np.abs(source[::stride] - archived["source_amplitudes"][::settings["stride"]]))
        if deviation > 2e-7:
            raise NumericalError(f"Old waveform on the fine clock differed at shared samples: {deviation}")
        corners = config["half_cosine_corner_frequencies_hz"]
    else:
        corners = high["bands"]["H"]
        source = high_wavelet(t, corners, duration, config["nominal_delay_s"], config["nominal_end_taper_s"], config["peak_amplitude"])
    param, spectrum = spectral_report(t, source, grid, corners)
    source_locations, receiver_locations = old_sources * grid.refinement, receivers * grid.refinement
    grid.verify_coordinates(old_sources, source_locations)
    grid.verify_coordinates(receivers, receiver_locations)
    depths = np.r_[grid.origin_xyz[2] + (grid.coarse_shape[2] - 1 + grid.top) * grid.spacing_xyz[2],
                   grid.origin_xyz[1] - grid.side * grid.spacing_xyz[1],
                   grid.origin_xyz[0] - grid.side * grid.spacing_xyz[0]]
    source_world = ((source_locations * grid.spacing * [-1, 1, 1]) + depths)[:, ::-1]
    receiver_world = ((receiver_locations * grid.spacing * [-1, 1, 1]) + depths)[:, ::-1]
    metadata = {**param, "dt_solver_s": dt, "record_dt_s": settings["record_dt_s"], "cfl_limit_s": cfl, "stride": stride,
                "step_ratio": 1, "samples_solver": len(t), "record_count": settings["record_count"],
                "source_integral_multiplier": grid.refinement ** 3, "duration_s": duration,
                "train_shots": settings["train_shots"], "train_groups": settings["train_groups"],
                "heldout_shots": sorted(set(range(len(source_locations))) - set(settings["train_shots"])),
                "receivers": len(receiver_locations)}
    arrays = {"source_amplitudes": source * grid.refinement ** 3, "source_unscaled": source,
              "solver_time_s": t, "time_s": t[::stride], "source_locations": source_locations,
              "receiver_locations": receiver_locations, "receiver_mask": mask, "source_xyz_m": source_world,
              "receiver_xyz_m": receiver_world, **spectrum}
    return metadata, arrays


def high_bands(meta, cfg):
    bands = DataBands(meta["record_count"], meta["record_dt_s"],
                      {"low_band_half_cosine_corners_hz": cfg["bands"]["L"], "full_band_half_cosine_corners_hz": cfg["bands"]["H"]})
    frequencies = np.fft.rfftfreq(3 * meta["record_count"], meta["record_dt_s"])
    bands.windows = {name: frequency_window(frequencies, value) for name, value in cfg["bands"].items()}
    return bands


class FineAcoustic:
    def __init__(self, grid, settings, arrays, old, segments=None, storage="device"):
        self.grid, self.settings, self.segments, self.storage = grid, settings, segments, storage
        self.config = old["wave"]
        self.locations = torch.as_tensor(arrays["source_locations"], device=grid.device)[:, None]
        self.receivers = torch.as_tensor(arrays["receiver_locations"], device=grid.device)[None]
        self.mask = torch.as_tensor(arrays["receiver_mask"], device=grid.device)
        self.source = torch.as_tensor(arrays["source_amplitudes"], dtype=torch.float32, device=grid.device)[None, None]
        self.calls = 0
        self.gradient_calls = 0
        self.segment_recompute_calls = 0

    def parameters(self, shot, gradients, segments=None):
        return dict(source_amplitudes=self.source, source_locations=self.locations[shot:shot + 1],
                    receiver_locations=self.receivers, accuracy=8, pml_width=self.grid.pml,
                    pml_freq=self.config["pml_freq_hz"], max_vel=self.config["max_vel_m_s"],
                    model_gradient_sampling_interval=1, storage_mode=self.storage if gradients else "none",
                    storage_compression=False, checkpoint_segments=segments if gradients else None, backend="compiled")

    def forward(self, coarse, shot, callback=None, frequency=1):
        import deepwave
        velocity = self.grid.coarse_to_fine(coarse)
        self.calls += 1
        if coarse.requires_grad:
            if self.segments is None:
                raise ResourceLimit("Fine gradient needs a frozen exact segmentation plan")
            self.gradient_calls += 1
            self.segment_recompute_calls += self.segments - 1
        out = deepwave.scalar(velocity, self.grid.spacing, self.settings["dt_solver_s"],
                              **self.parameters(shot, coarse.requires_grad, self.segments),
                              forward_callback=callback, callback_frequency=frequency)
        if out.info.step_ratio != 1 or out.info.backend != "compiled":
            raise NumericalError(f"Unexpected fine solver state {out.info}")
        gather = out.receiver_amplitudes[0, :, ::self.settings["stride"]].contiguous()
        if gather.shape != (self.mask.shape[1], self.settings["record_count"]):
            raise NumericalError("Fine gather differs from the fixed recording space")
        return gather

    def choose_checkpoint(self, coarse, shot, choices):
        import deepwave
        trial = self.grid.coarse_to_fine(coarse).requires_grad_(True)
        available, total = torch.cuda.mem_get_info()
        options = []
        for storage in ("device", "cpu"):
            self.storage = storage
            for segments in choices:
                plan = deepwave.plan(deepwave.scalar, trial, self.grid.spacing, self.settings["dt_solver_s"],
                                     **self.parameters(shot, True, segments))
                memory = dict(plan.memory)
                options.append({"segments": segments, "storage": storage, "memory": memory, "info": repr(plan.info),
                                "warnings": list(plan.warnings)})
                device_estimate = int(memory["total_bytes_lower_bound"])
                if storage == "cpu":
                    device_estimate -= int(memory["backward_storage_bytes"])
                if device_estimate < .8 * available:
                    self.segments = segments
                    return {"selected_segments": segments, "selected_storage": storage, "estimated_device_bytes": device_estimate,
                            "available_device_bytes": available, "total_device_bytes": total, "options": options}
        raise ResourceLimit(f"Exact fine gradient exceeds available memory estimates: {options}")
