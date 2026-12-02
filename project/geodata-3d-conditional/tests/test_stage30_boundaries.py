import json

import numpy as np
import pytest

from scripts.stage30.evaluate import GRID_SHAPE_XYZ, evaluate_boundaries


def evaluate(tmp_path, truth, flow_only, physics_guided, support, m0, *, spacing=(1, 1, 1)):
    affine = np.diag([*spacing, 1.0])
    affine[:3, 3] = [-1920, -1920, -1920]
    output = tmp_path / "boundary_evaluation.npz"
    result = evaluate_boundaries(
        truth_labels=truth,
        flow_only_labels=flow_only,
        physics_guided_labels=physics_guided,
        support=support,
        original_mask=m0,
        xyz_to_m=affine,
        grid_spacing_m=spacing[1],
        output_path=output,
    )
    return result, output


def test_extracts_full_grid_contacts_and_scores_only_unique_unknown_endpoints(tmp_path):
    labels = np.zeros(GRID_SHAPE_XYZ, dtype=np.int8)
    support = np.zeros(GRID_SHAPE_XYZ, dtype=bool)
    m0 = np.zeros_like(support)

    center = (10, 10, 10)
    unknown_neighbor = (10, 11, 10)
    known_neighbors = ((11, 10, 10), (10, 10, 9))
    support[center] = support[unknown_neighbor] = True
    labels[unknown_neighbor] = 1
    for pt in known_neighbors:
        support[pt] = m0[pt] = True
        labels[pt] = 1

    # An M0-only contact contributes no points or cross-M0 edges.
    support[20:22, 20, 20] = m0[20:22, 20, 20] = True
    labels[21, 20, 20] = 1
    # A change in either S or M0 alone is not an interface.
    support[30:32, 30, 30] = True
    m0[31, 30, 30] = True
    labels[32, 30, 30] = 1
    # Even in S, a predicted raw-air voxel cannot make a rock-rock contact.
    support[40:42, 40, 40] = True
    m0[41, 40, 40] = True
    labels[40, 40, 40] = -1
    # Neither wraparound nor diagonal neighbors are valid contacts.
    support[[0, 63], 50, 50] = True
    labels[63, 50, 50] = 1
    support[50, 50, 50] = support[51, 51, 51] = True
    labels[51, 51, 51] = 1

    summary, path = evaluate(tmp_path, labels, labels, labels, support, m0)
    expected = np.zeros_like(support)
    expected[center] = expected[unknown_neighbor] = True
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["S"], support)
        np.testing.assert_array_equal(data["M0"], m0)
        assert json.loads(data["metadata_json"].item()) == summary
        for model in ("truth", "flow_only", "physics_guided"):
            np.testing.assert_array_equal(data[f"{model}_interface_mask"], expected)
            assert summary["models"][model] == {
                "interface_point_count": 2,
                "cross_m0_contact_edge_count": 2,
                "cross_m0_contact_edge_count_by_axis": {"X": 1, "Y": 0, "Z": 1},
            }

    assert summary["scores"]["flow_only"]["boundary_f1"] == 1.0
    assert summary["scores"]["flow_only"]["assd_m"] == 0.0
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate(tmp_path, labels, labels, labels, support, m0)
    assert path.read_bytes() == original


def test_both_scores_use_physical_nearest_distances_and_include_exact_tolerance(tmp_path):
    support = np.zeros(GRID_SHAPE_XYZ, dtype=bool)
    m0 = np.zeros_like(support)
    labels = np.zeros(GRID_SHAPE_XYZ, dtype=np.int8)
    # Keep identical M0 rock labels. Each contact adds exactly one U point.
    for y in (10, 12, 17):
        support[10:12, y, 10] = True
        m0[11, y, 10] = True
    truth, flow_only = labels.copy(), labels.copy()
    truth[10, 10, 10] = 1
    flow_only[10, [12, 17], 10] = 1

    h_y = 3840 / 63
    summary, _ = evaluate(
        tmp_path, truth, flow_only, labels, support, m0, spacing=(40, h_y, 55)
    )
    assert summary["tolerance_m"] == 2 * h_y
    scores = summary["scores"]["flow_only"]
    assert scores["precision"] == 0.5
    assert scores["recall"] == 1.0
    assert scores["boundary_f1"] == pytest.approx(2 / 3)
    assert scores["assd_m"] == pytest.approx((2 + 7 + 2) * h_y / 3)
    assert summary["scores"]["physics_guided"] == {
        "status": "prediction_empty",
        "precision": None,
        "recall": 0.0,
        "boundary_f1": 0.0,
        "assd_m": None,
    }


def test_empty_truth_is_distinguished_from_two_empty_interfaces(tmp_path):
    support = np.zeros(GRID_SHAPE_XYZ, dtype=bool)
    support[10:12, 10, 10] = True
    labels = np.zeros(GRID_SHAPE_XYZ, dtype=np.int8)
    with_contact = labels.copy()
    with_contact[10, 10, 10] = 1
    summary, _ = evaluate(tmp_path, labels, labels, with_contact, support, np.zeros_like(support))
    assert summary["scores"]["flow_only"] == {
        "status": "both_empty", "precision": None, "recall": None,
        "boundary_f1": None, "assd_m": None,
    }
    assert summary["scores"]["physics_guided"] == {
        "status": "truth_empty", "precision": 0.0, "recall": None,
        "boundary_f1": 0.0, "assd_m": None,
    }
