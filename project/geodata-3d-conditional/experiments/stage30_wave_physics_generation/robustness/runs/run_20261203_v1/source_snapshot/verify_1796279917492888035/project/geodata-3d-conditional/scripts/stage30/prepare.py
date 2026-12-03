"""Build the single native case before observation or Flow inference."""

import numpy as np
import torch
from scipy import ndimage

from boreholes import _jittered_grid_points, make_surface_mask
from geogen.generation.geowords import BED_ROCK_VAL, SEDIMENT_VALS
from geogen.model.geomodel import GeoModel
from geogen.model.geoprocess import Bedrock, Fold, Sedimentation, Tilt, UnconformityBase
from geogen.model.util import slip_normal_vectors

from .common import AssetError, REPO, read_json, save_npz, write_json


def native_geometry(rng, bounds, shape, amplitude_range):
    # The preset describes one asymmetric fold on a tilted four-class history.
    # Candidate variability is confined to native process parameters and RNG.
    classes = rng.choice(SEDIMENT_VALS, size=3, replace=False).tolist()
    thickness = [float(rng.uniform(610, 690)), float(rng.uniform(720, 805)), 1450.0]
    strike = float(rng.uniform(29, 57))
    fold_args = dict(
        strike=strike, dip=90.0, rake=0.0, period=float(rng.uniform(5950, 6500)),
        amplitude=float(rng.uniform(*amplitude_range)), phase=float(rng.uniform(0.09, 0.16)),
        shape=float(rng.uniform(0.17, 0.24)), origin=(0.0, 0.0, 0.0),
    )
    tilt_args = dict(strike=float(rng.uniform(12, 80)), dip=float(rng.uniform(3, 6)))
    fold = Fold(**fold_args)
    model = GeoModel(bounds=bounds, resolution=shape, height_tracking=False, name="stage30_native_fold")
    model.add_history([
        Bedrock(-1360.0, BED_ROCK_VAL), Sedimentation(classes, thickness, base=-1360.0),
        Tilt(**tilt_args), fold, UnconformityBase(760.0),
    ])
    model.compute_model(keep_snapshots=False, normalize=False)
    labels = np.nan_to_num(model.get_data_grid(), nan=-1).astype(np.int8)
    axes = tuple(np.linspace(*bound, n, dtype=np.float64) for bound, n in zip(bounds, shape))
    native_axes = (model.X[:, 0, 0], model.Y[0, :, 0], model.Z[0, 0, :])
    if any(not np.allclose(a, native, atol=0.001, rtol=0) for a, native in zip(axes, native_axes)):
        raise AssetError("Native coordinate grid disagrees with the frozen affine")
    slip, normal = slip_normal_vectors(fold.rake + np.pi / 2, fold.dip, fold.strike)
    return labels, axes, {
        "sediment_raw_ids": classes, "sediment_thickness_m": thickness,
        "basement_top_m": -1360.0, "erosion_elevation_m": 760.0, "fold": fold_args,
        "tilt": tilt_args, "fold_slip_xyz": slip.tolist(), "fold_normal_xyz": normal.tolist(),
        "horizontal_wavelength_m": fold.period / float(np.linalg.norm(normal[:2])),
    }


def conditions(labels, boreholes, axes):
    surface_mask = make_surface_mask(torch.from_numpy(labels)[None, None]).numpy()[0, 0]
    public_air = surface_mask & (labels == -1)
    first_air = labels.shape[-1] - public_air.sum(axis=-1)
    zi = np.arange(labels.shape[-1])
    support = zi < first_air[..., None]
    if not np.array_equal(~support, public_air) or np.any(first_air == 0):
        raise AssetError("Public surface is not a contiguous top-air suffix over rock")
    if not np.array_equal(support, labels >= 0):
        raise AssetError("Original conditions conflict with publicly reconstructed underground support")
    surface_elevation = (axes[2][first_air - 1] + axes[2][np.minimum(first_air, len(zi) - 1)]) / 2
    original = surface_mask.copy()
    original[boreholes[:, 0], boreholes[:, 1], :] = True
    return dict(
        S=support, M0=original, surface_mask=surface_mask,
        values=np.where(original, labels, -1).astype(np.int8),
        surface_z=surface_elevation, boreholes=boreholes,
    )


def geometry_measurement(labels, label, public, axes, config):
    thickness_floor = config["median_thickness_cells_min_inclusive"]
    depth_cap = config["median_midpoint_relative_depth_max_inclusive"]
    target = labels == label
    _, connected = ndimage.label(target)
    nz = target.shape[-1]
    width = target.sum(axis=-1)
    first = target.argmax(axis=-1)
    last = nz - 1 - target[..., ::-1].argmax(axis=-1)
    ix, iy = np.indices(target.shape[:2])
    lower_label = labels[ix, iy, np.maximum(first - 1, 0)]
    upper_label = labels[ix, iy, np.minimum(last + 1, nz - 1)]
    valid = (width > 0) & (width == last - first + 1) & (first > 0) & (last < nz - 1)
    valid &= (lower_label >= 0) & (upper_label >= 0) & (lower_label != label) & (upper_label != label)
    z = axes[2]
    hz = (z[-1] - z[0]) / (len(z) - 1)
    lower = np.where(valid, z[first] - hz / 2, np.nan)
    upper = np.where(valid, z[last] + hz / 2, np.nan)
    # With center-to-center contacts on this uniform grid, each occupied node
    # contributes one cell thickness. Count cells exactly at the threshold.
    thickness_cells = np.where(valid, width, np.nan)
    depth = (public["surface_z"] - (upper + lower) / 2) / (public["surface_z"] - z[0])
    arrays = dict(
        valid_columns=valid, upper_z_m=upper, lower_z_m=lower, thickness_cells=thickness_cells,
        thickness_m=thickness_cells * hz, relative_midpoint_depth=depth,
    )
    report = dict(raw_id=int(label), connected_components=int(connected),
                  u_voxels=int((target & public["S"] & ~public["M0"]).sum()),
                  valid_column_count=int(valid.sum()), valid_column_fraction=float(valid.mean()), eligible=False)
    if valid.any():
        quantiles = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
        thickness_q = np.quantile(thickness_cells[valid], quantiles)
        depth_q = np.quantile(depth[valid], quantiles)
        report.update(quantiles=quantiles, thickness_cells_quantiles=thickness_q.tolist(),
                      relative_midpoint_depth_quantiles=depth_q.tolist(),
                      eligible=bool(connected == 1 and thickness_q[3] >= thickness_floor and depth_q[3] <= depth_cap))
    return report, arrays


def fold_relief(arrays, axes):
    components, count = ndimage.label(arrays["valid_columns"])
    if not count:
        raise AssetError("No continuous upper interface in the selected layer")
    region = components == (1 + np.bincount(components.ravel())[1:].argmax())
    x, y = np.meshgrid(axes[0], axes[1], indexing="ij")
    design = np.stack([x[region], y[region], np.ones(region.sum())], axis=1)
    plane, _, rank, _ = np.linalg.lstsq(design, arrays["upper_z_m"][region], rcond=None)
    if rank != 3:
        raise AssetError("Selected fold contact does not support a 3D plane fit")
    fitted = np.where(region, plane[0] * x + plane[1] * y + plane[2], np.nan)
    residual = arrays["upper_z_m"] - fitted
    relief = float(np.ptp(residual[region]))
    hz = (axes[2][-1] - axes[2][0]) / (len(axes[2]) - 1)
    return dict(plane_coefficients=plane.tolist(), relief_m=relief, relief_cells=relief / hz,
                fit_columns=int(region.sum())), dict(fold_fit_mask=region, fitted_plane_m=fitted, detrended_upper_m=residual)


def background(public, vp_table):
    support = public["S"]
    x, y = public["boreholes"].T
    values = public["values"][x, y]
    indices = (support.sum(axis=-1)[..., None] - 1 - np.arange(support.shape[-1])).clip(0)
    valid = support[x, y]
    counts = np.bincount(indices[x, y][valid], minlength=support.shape[-1])
    totals = np.bincount(indices[x, y][valid], weights=np.log(vp_table[values[valid]] / 4000), minlength=len(counts))
    bins = np.flatnonzero(counts)
    trend = np.interp(np.arange(len(counts)), bins, totals[bins] / counts[bins]) if bins.size else np.full(
        len(counts), np.log(np.median(vp_table) / 4000)
    )
    smoothed = ndimage.gaussian_filter1d(trend, sigma=4.0, mode="nearest")
    sampled = smoothed[indices]
    vp = np.where(support, 4000 * np.exp(sampled), 2500).astype(np.float32)
    return dict(vp=vp, raw_log_trend=trend, smoothed_log_trend=smoothed, well_counts=counts)


def prepare(run, config):
    from .wave import write_survey
    from .common import assets

    geometry = config["geology"]
    shape = tuple(geometry["shape_xyz"])
    bounds = tuple(tuple(bound) for bound in geometry["nominal_bounds_m_xyz"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(geometry["borehole_seed"])
        boreholes = _jittered_grid_points(*shape[:2], geometry["borehole_count"]).numpy()
    if len(set(map(tuple, boreholes))) != geometry["borehole_count"]:
        raise AssetError("Original jittered-grid wells are not eight distinct columns")

    rock_vp = np.asarray(config["petrophysics"]["raw_class_vp_m_s"], dtype=np.float64)
    historical = read_json(REPO / config["petrophysics"]["codebook"])["values"]
    if not np.array_equal(rock_vp, [historical[str(label)]["vp"] for label in range(14)]):
        raise AssetError("The current historical Vp codebook differs from the protocol")

    candidates = []
    rng = np.random.SeedSequence(geometry["native_seed"])
    for index, child in enumerate(rng.spawn(geometry["max_geometry_candidates"]), start=1):
        labels, axes, native = native_geometry(
            np.random.default_rng(child), bounds, shape, geometry.get("native_fold_amplitude_m", (290.0, 335.0))
        )
        public = conditions(labels, boreholes, axes)
        spacing = tuple((axis[-1] - axis[0]) / (len(axis) - 1) for axis in axes)
        rows, fields = [], {}
        for label in native["sediment_raw_ids"]:
            row, maps = geometry_measurement(labels, label, public, axes, config["confirmed_decisions"]["target_layer_eligibility"])
            fields.update({f"raw{label}_{name}": value for name, value in maps.items()})
            rows.append(row)
        eligible = sorted((row for row in rows if row["eligible"]), key=lambda row: (-row["u_voxels"], row["raw_id"]))
        raw_ids = np.unique(labels[public["S"]]).tolist()
        report = dict(candidate=index, seed_entropy=child.entropy, seed_spawn_key=list(child.spawn_key), native=native,
                      present_rock_classes=raw_ids, target_checks=rows, accepted=False)
        if eligible:
            chosen = eligible[0]["raw_id"]
            target_maps = {key.split("_", 1)[1]: value for key, value in fields.items() if key.startswith(f"raw{chosen}_")}
            fold, fold_arrays = fold_relief(target_maps, axes)
            low, high = config["confirmed_decisions"]["fold_relief"]["accepted_relief_cells_inclusive"]
            min_classes, max_classes = geometry["major_class_count_inclusive"]
            report.update(target_raw_id=chosen, fold=fold, accepted=bool(
                low <= fold["relief_cells"] <= high and min_classes <= len(raw_ids) <= max_classes
                and native["horizontal_wavelength_m"] >= geometry["min_fold_lateral_scale_cells"] * max(spacing[:2])
            ))
            fields.update(fold_arrays)
        candidates.append(report)
        field_path = run / f"private/geometry/candidate_{index:02d}.npz"
        if not field_path.exists():
            save_npz(field_path, **fields)
        write_json(run / "private/geometry/CANDIDATES.json", candidates, replace=True)
        if report["accepted"]:
            break
    else:
        raise AssetError("Exhausted the 20 authorized native geometry candidates")

    origin = np.array([axis[0] for axis in axes])
    affine = np.diag([*spacing, 1.0])
    affine[:3, 3] = origin
    public.update(origin_xyz=origin, xyz_to_m=affine, spacing_xyz=np.array(spacing), vp_codebook=rock_vp)
    background_data = background(public, rock_vp)
    truth_vp = np.where(public["S"], rock_vp[labels.clip(min=0)], 2500).astype(np.float32)
    for path, data in (
        (run / "public/conditions.npz", public),
        (run / "public/velocity_background.npz", background_data),
        (run / "private/truth.npz", dict(raw=labels, vp=truth_vp, target_raw_id=report["target_raw_id"], target_roi=labels == report["target_raw_id"])),
    ):
        if not path.exists():
            save_npz(path, **data)
    write_survey(run, config, public)
    paths = [run / "public" / name for name in ("conditions.npz", "velocity_background.npz", "survey.npz", "survey.json")]
    write_json(run / "manifests/INPUTS_PUBLIC.json", assets(run / "public", paths))
