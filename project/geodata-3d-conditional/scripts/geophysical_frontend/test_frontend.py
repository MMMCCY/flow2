"""Focused mechanics on small volumes, without a second case solve."""
import itertools

import numpy as np
import torch

from guidance.seismic import ConvolutionalSeismic
from scripts.geophysical_frontend.numerics import (
    STAY, Z_REF, DepthObjective, hmm_marginals, pseudo_well_values,
)


def test_depth_update_holds_known_air_and_conditions_and_counts_lateral_faces():
    shape = (1, 1, 2, 1, 3)
    z = torch.full(shape, 5.5e6, dtype=torch.float64)
    s = torch.full_like(z, 1 / 2500)
    rock = torch.tensor([1, 1, 0, 1, 1, 0], dtype=torch.bool).reshape(shape)
    known = torch.tensor([0, 1, 1, 1, 1, 1], dtype=torch.bool).reshape(shape)
    op = ConvolutionalSeismic(shape[2:], cell_size_m=60, num_time_samples=21,
                              sample_interval_ms=8, peak_frequency_hz=25, wavelet_duration_ms=128)
    obs = torch.full((1, 1, 2, 1, 21), 0.01, dtype=torch.float64)
    model = DepthObjective(torch.cat((z, s), dim=1), obs, rock, known,
                           torch.tensor([1.0, 3.0], dtype=torch.float64), op)
    assert model.edge_count == model.size == 1
    u = torch.tensor([0.2], dtype=torch.float64)
    updated, predicted, delta = model.fields(u)
    assert torch.equal(updated[~model.free], z[~model.free])
    assert torch.equal(predicted, op(updated, s, rock))
    _, terms = model.terms(u, delta, predicted)
    assert np.isclose(terms["background"], 0.025 * (0.2 / 2)**2)
    assert np.isclose(terms["lateral"], 0.1 * 0.1**2 * (np.sqrt(2) - 1))


def test_hmm_uses_marginals_and_breaks_at_air_with_original_class_clamped():
    centers = torch.tensor([1.0, 1.5], dtype=torch.float64)
    m = torch.tensor([1.0, 1.0, 1.3, 1.35, 1.45, 1.0], dtype=torch.float64).reshape(1, 1, 1, 1, -1)
    shape = m.shape
    rock = torch.tensor([1, 1, 0, 1, 1, 1], dtype=torch.bool).reshape(shape)
    known = torch.tensor([0, 0, 1, 0, 1, 0], dtype=torch.bool).reshape(shape)
    values = torch.tensor([-1, -1, -1, -1, 1, -1]).reshape(shape)
    labels, support, accept, config = hmm_marginals(Z_REF * m.exp(), centers, rock, values, known)
    transition = STAY * np.eye(2) + (1 - STAY) / 2
    for indices in ((1, 0), (5, 4, 3)):
        weights = np.zeros((len(indices), 2))
        for seq in itertools.product(range(2), repeat=len(indices)):
            weight = 0.5
            for j, (i, raw) in enumerate(zip(indices, seq)):
                if known[..., i]:
                    weight *= raw == int(values[..., i])
                else:
                    weight *= np.exp(-0.5 * ((float(m[..., i]) - float(centers[raw])) / config["sigma"])**2)
                if j:
                    weight *= transition[seq[j - 1], raw]
            for j, raw in enumerate(seq):
                weights[j, raw] += weight
        np.testing.assert_allclose(support[0, :, 0, 0, list(indices)].T, weights / weights[0].sum())
    assert not support[..., 2].any()
    assert not (accept & known).any()
    added = rock & ~known & accept
    result, mask = pseudo_well_values(labels, values, known, added)
    assert torch.equal(mask, added | known)
    assert (result[~mask] == -1).all()
    assert result[..., 2] == -1 and mask[..., 2]
    assert result[..., 4] == 1 and mask[..., 4]
