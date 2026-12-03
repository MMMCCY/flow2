"""Truth-blind geometry summaries and fixed-domain paired display masks."""

import numpy as np


def target_geometry(values, geometry, label, *, support=None):
    body = values == label
    if support is not None:
        body &= support
    z_edges = geometry.edges[2]
    starts = body & ~np.pad(body[..., :-1], ((0, 0), (0, 0), (1, 0)))
    count = starts.sum(axis=2)
    hit = count != 0
    bottom = np.where(hit, z_edges[body.argmax(axis=2)], np.nan)
    upper = np.where(hit, z_edges[body.shape[2] - body[..., ::-1].argmax(axis=2)], np.nan)
    thickness = np.where(hit, np.sum(body * np.diff(z_edges), axis=2), np.nan)
    return {"body": body, "present": hit, "segments": count, "upper_outer_m": upper, "lower_outer_m": bottom,
            "total_thickness_m": thickness, "single_interval": count == 1}


def paired_changes(truth, a, b, unknown):
    a_ok, b_ok = a == truth, b == truth
    return np.where(unknown, np.select([a_ok & b_ok, ~a_ok & b_ok, a_ok & ~b_ok], [0, 1, 2], default=3), -1).astype(np.int8)


def target_errors(truth, predicted, unknown, label):
    t, p = truth == label, predicted == label
    return np.where(unknown, np.select([t & p, ~t & p, t & ~p], [1, 2, 3]), -1).astype(np.int8)


def occurrence_frequency(volumes, label):
    arrays = list(volumes)
    if not arrays or any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Occurrence frequency requires one or more co-registered realizations")
    return np.mean([array == label for array in arrays], axis=0), {
        "sample_count": len(arrays), "definition": "fraction of supplied hard realizations containing the class per voxel",
    }


def contact_faces(volume, geometry, left, right):
    """Return exact physical quadrilateral faces between two discrete classes."""
    from .contracts import VolumeData
    VolumeData(volume, "categorical").validate_geometry(geometry)
    faces = []
    edges = geometry.edges
    for axis in range(3):
        values = np.moveaxis(volume, axis, 0)
        touching = ((values[:-1] == left) & (values[1:] == right)) | ((values[:-1] == right) & (values[1:] == left))
        other = [i for i in range(3) if i != axis]
        for k, i, j in np.argwhere(touching):
            face = np.empty((4, 3))
            face[:, axis] = edges[axis][k + 1]
            face[:, other[0]] = edges[other[0]][[i, i + 1, i + 1, i]]
            face[:, other[1]] = edges[other[1]][[j, j, j + 1, j + 1]]
            faces.append(face)
    return np.asarray(faces).reshape(-1, 4, 3)
