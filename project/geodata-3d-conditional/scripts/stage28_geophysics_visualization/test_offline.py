"""Pre-render checks using verified inputs and small numerical examples."""
import numpy as np
import torch

from .audit import Audit
from .common import CONTINUOUS, FRONTEND, hard_field, properties, section, xyz
from .evaluate import seismic_stats, stats, trace_error
from .plot import color_scales, property_arms, symmetric_range


def verify_before_plot(case, result, audit, codebook, out):
    xyz_shape = case.operator.grid_shape
    labels = torch.arange(-1, 14).reshape(1, 1, 1, 1, 15)
    acoustic = hard_field(labels, case.table)
    z, s = acoustic.numpy().reshape(2, 15)
    density = np.array([codebook["values"][str(k)]["density"] for k in range(-1, 14)])
    vp = np.array([codebook["values"][str(k)]["vp"] for k in range(-1, 14)])
    fields = properties(acoustic)
    audit.check("test full codebook lookup and units",
                np.allclose(z, density*vp, rtol=1e-7) and np.allclose(s, 1/vp, rtol=1e-7))
    audit.check("test Vp and density derivations",
                np.allclose(fields["Vp"].ravel(), vp, rtol=1e-7)
                and np.allclose(fields["rho"].ravel(), density, rtol=1e-7))

    i, j, k = np.indices(xyz_shape)
    counter = i*10_000 + j*100 + k
    profile = section(counter, case.y)
    audit.check("test XYZ section Z upward and X horizontal",
                profile[0, 1] == 10_000 + case.y*100 and profile[1, 0] == case.y*100 + 1)
    audit.check("test fixed two-way time axis", len(case.time) == 400 and case.time[0] == 0
                and case.time[-1] == 3192 and np.all(np.diff(case.time) == 8))
    if case.subsurface is not None and "D" in case.labels:
        air = (case.labels["D"] == -1) & case.subsurface
        raw = hard_field(case.labels["D"], case.table)
        audit.check("test underground air retained in forward input",
                    air.any() and np.array_equal(result.air["D"], xyz(air))
                    and torch.all(raw[:, :1][air] == case.table[0, 0])
                    and torch.all(raw[:, 1:][air] == case.table[1, 0]))

    if case.subsurface is not None and "Truth" in case.labels:
        v = hard_field(case.labels["Truth"], case.table)
        one = case.operator(v[:, :1], v[:, 1:], case.subsurface)
        two = case.operator(v[:, :1], v[:, 1:], case.subsurface)
        audit.check("test unchanged acoustics forward determinism", torch.equal(one, two))
        if case.observed is not None:
            audit.check("test truth replay exact within float64 tolerance",
                        torch.allclose(two, case.observed, atol=1e-12, rtol=0))
    p, t = np.array([1., 4.]), np.array([2., 2.])
    r = stats(p, t)
    audit.check("test analytic property metrics", r["mae"] == 1.5 and r["bias"] == .5
                and np.isclose(r["rmse"], np.sqrt(2.5)) and np.isclose(r["relative_l2"], np.sqrt(5/8))
                and np.isclose(r["p90"], 1.9) and stats(t[:0], t[:0])["mae"] is None)
    reference = np.ones((2, 2, 4))
    reference[0, 0, :] = 0
    reference[0, 1, :] = 1e-16
    prediction = reference + 1
    trace, valid, _ = trace_error(prediction, reference, 1e-14)
    audit.check("test seismic near-zero denominator remains distinguishable",
                valid.sum() == 2 and (trace[~valid] == 0).all() and np.allclose(trace[valid], 1)
                and seismic_stats(np.ones((1,4)), np.zeros((1,4)), 1e-14)["relative_l2"] is None)
    colors, _ = color_scales(case, result)
    p = result.properties
    if p:
        audit.check("test one shared impedance scale across models",
                    colors["Z"].limits == (min(v["Z"].min()/1e6 for v in p.values()),
                                           max(v["Z"].max()/1e6 for v in p.values())))
    audit.check("test residual limits are symmetric",
                all(s.limits[0] == -s.limits[1] for k, s in colors.items()
                    if "residual" in k or k in ("amplitude", "delta_Z"))
                and symmetric_range([np.zeros(5)]) == (-1, 1))
    saved_updates = {arm: {"Vp": np.ones(2)} for arm in CONTINUOUS.values()}
    audit.check("test fixed-velocity figure with missing prior",
                property_arms(FRONTEND, saved_updates, "Vp") == (CONTINUOUS[1.0],))
    missing = Audit()
    probe = out / "nonexistent_test_asset.pt"
    audit.check("test unavailable input classified without fabricated values",
                missing.read("probe", probe, kind="tensor") is None
                and missing.entries["probe"]["status"] == "MISSING")
