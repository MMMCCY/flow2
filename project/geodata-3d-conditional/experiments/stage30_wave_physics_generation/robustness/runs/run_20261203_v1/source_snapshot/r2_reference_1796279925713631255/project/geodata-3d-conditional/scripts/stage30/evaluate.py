"""Independent Stage30 boundary scoring from the original XYZ label volumes."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial import cKDTree


GRID_SHAPE_XYZ = (64, 64, 64)


def _interface_mask(
    labels: np.ndarray, support: np.ndarray, unknown: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    rock = support & (labels >= 0)
    points = np.zeros_like(support)
    cross_m0_edges = {}

    for axis, name in enumerate("XYZ"):
        axis_labels = np.moveaxis(labels, axis, 0)
        axis_rock = np.moveaxis(rock, axis, 0)
        axis_unknown = np.moveaxis(unknown, axis, 0)
        axis_points = np.moveaxis(points, axis, 0)

        # Visit each undirected face-neighbor edge once on the original grid.
        contact = axis_rock[:-1] & axis_rock[1:] & (axis_labels[:-1] != axis_labels[1:])
        lower_unknown, upper_unknown = axis_unknown[:-1], axis_unknown[1:]
        cross_m0_edges[name] = int(np.count_nonzero(contact & (lower_unknown ^ upper_unknown)))
        axis_points[:-1] |= contact & lower_unknown
        axis_points[1:] |= contact & upper_unknown

    return points, cross_m0_edges


def _nearest_distances_m(
    source_indices: np.ndarray, target_indices: np.ndarray, linear_xyz_to_m: np.ndarray
) -> np.ndarray:
    # A common origin cancels from distances. Recompute from index differences
    # to preserve inclusive two-cell matches without coordinate cancellation.
    tree = cKDTree(target_indices @ linear_xyz_to_m.T)
    _, nearest = tree.query(source_indices @ linear_xyz_to_m.T)
    offsets = source_indices - target_indices[nearest]
    return np.linalg.norm(offsets @ linear_xyz_to_m.T, axis=1)


def _compare_interfaces(
    truth: np.ndarray, predicted: np.ndarray, linear_xyz_to_m: np.ndarray, tolerance_m: float
) -> dict:
    if not truth.size or not predicted.size:
        if not truth.size and not predicted.size:
            status = "both_empty"
        else:
            status = "truth_empty" if not truth.size else "prediction_empty"
        return {
            "status": status,
            "precision": 0.0 if predicted.size else None,
            "recall": 0.0 if truth.size else None,
            "boundary_f1": None if status == "both_empty" else 0.0,
            "assd_m": None,
        }

    prediction_to_truth = _nearest_distances_m(predicted, truth, linear_xyz_to_m)
    truth_to_prediction = _nearest_distances_m(truth, predicted, linear_xyz_to_m)
    precision = float(np.mean(prediction_to_truth <= tolerance_m))
    recall = float(np.mean(truth_to_prediction <= tolerance_m))
    return {
        "status": "valid",
        "precision": precision,
        "recall": recall,
        "boundary_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "assd_m": float(
            (prediction_to_truth.sum() + truth_to_prediction.sum()) / (len(truth) + len(predicted))
        ),
    }


def evaluate_boundaries(
    *,
    truth_labels: np.ndarray,
    flow_only_labels: np.ndarray,
    physics_guided_labels: np.ndarray,
    support: np.ndarray,
    original_mask: np.ndarray,
    xyz_to_m: np.ndarray,
    grid_spacing_m: float,
    output_path: Path,
) -> dict:
    """Score A and B against truth on common fixed masks and publish one NPZ.

    Inputs are full 64³ integer label volumes in XYZ order and the frozen
    original-grid coordinate affine. The caller supplies the frozen reference
    spacing h in meters. Call once per label representation with distinct paths.
    The NPZ stores the masks and a scalar JSON string named ``metadata_json``.
    """
    support = np.asarray(support)
    original_mask = np.asarray(original_mask)
    for name, mask in (("support", support), ("original_mask", original_mask)):
        if mask.shape != GRID_SHAPE_XYZ or mask.dtype != np.bool_:
            raise ValueError(f"{name} must be a bool array on the original 64³ XYZ grid")
    unknown = support & ~original_mask

    xyz_to_m = np.asarray(xyz_to_m, dtype=np.float64)
    if (
        xyz_to_m.shape != (4, 4)
        or not np.isfinite(xyz_to_m).all()
        or not np.array_equal(xyz_to_m[3], [0, 0, 0, 1])
        or np.linalg.matrix_rank(xyz_to_m[:3, :3]) != 3
    ):
        raise ValueError("xyz_to_m must be a finite nonsingular 4×4 coordinate affine")
    tolerance_m = 2 * float(grid_spacing_m)
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("grid_spacing_m must give a finite positive two-cell tolerance")

    models = {
        "truth": truth_labels,
        "flow_only": flow_only_labels,
        "physics_guided": physics_guided_labels,
    }
    point_masks = {}
    model_stats = {}
    for name, labels in models.items():
        labels = np.asarray(labels)
        if labels.shape != GRID_SHAPE_XYZ or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{name} labels must be an integer array on the original 64³ XYZ grid")
        if labels.min() < -1 or labels.max() > 13:
            raise ValueError(f"{name} has labels outside the Stage30 range [-1, 13]")

        points, cross_m0_edges = _interface_mask(labels, support, unknown)
        point_masks[name] = points
        model_stats[name] = {
            "interface_point_count": int(np.count_nonzero(points)),
            "cross_m0_contact_edge_count": sum(cross_m0_edges.values()),
            "cross_m0_contact_edge_count_by_axis": cross_m0_edges,
        }

    truth_indices = np.argwhere(point_masks["truth"])
    scores = {
        name: _compare_interfaces(
            truth_indices, np.argwhere(point_masks[name]), xyz_to_m[:3, :3], tolerance_m
        )
        for name in ("flow_only", "physics_guided")
    }
    summary = {"tolerance_m": tolerance_m, "models": model_stats, "scores": scores}

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish the combined masks and statistics together and preserve prior results.
    with NamedTemporaryFile(dir=output_path.parent, suffix=".npz") as output:
        np.savez_compressed(
            output,
            S=support,
            M0=original_mask,
            xyz_to_m=xyz_to_m,
            metadata_json=json.dumps(summary, allow_nan=False),
            **{f"{name}_interface_mask": mask for name, mask in point_masks.items()},
        )
        output.flush()
        os.link(output.name, output_path)
    return summary
