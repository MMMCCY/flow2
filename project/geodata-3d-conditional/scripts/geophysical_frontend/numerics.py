"""Fixed-physics depth inversion and offline lithology mapping."""
import csv
import time

import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.special import logsumexp
import torch

from guidance.seismic import hard_labels_to_acoustic

Z_REF = 1e6
SOLVER = dict(maxiter=60, maxfun=160, maxls=12, ftol=1e-8, gtol=1e-5)
BACKGROUND = 0.05
LATERAL = 0.10
KAPPA = 0.1
STAY = 0.35
MIN_SUPPORT = 0.80
MAX_DISTANCE_SIGMA = 1.5
MIN_RUN = 2


def rock_properties(labels, tables):
    """Return separate [B,1,X,Y,Z] properties in SI, using the frozen parser."""
    acoustic = hard_labels_to_acoustic(labels, tables.property_table)
    category = labels.long() + 1
    return {
        "density": tables.density_kg_m3.to(labels.device)[category],
        "vp": tables.velocity_m_s.to(labels.device)[category],
        "impedance": acoustic[:, :1],
        "slowness": acoustic[:, 1:2],
    }


def log_centers(tables):
    return (tables.impedance_kg_m2_s[1:].double() / Z_REF).log()


class DepthObjective:
    def __init__(self, prior, observation, rock, original_mask, centers, operator):
        self.z0, self.slowness = prior.double().split(1, dim=1)
        self.rock = rock
        self.free = rock & ~original_mask
        self.indices = self.free.flatten().nonzero().flatten()
        self.size = self.indices.numel()
        self.m0 = (self.z0 / Z_REF).log()
        self.observation = observation
        self.obs_energy = observation.square().mean()
        self.operator = operator
        self.centers = centers
        self.span = centers.max() - centers.min()
        if not self.size or not self.span > 0 or not self.obs_energy > 0:
            raise ValueError("The case requires a free domain, distinct centers and nonzero data")
        self.forward_calls = 0
        self.gradient_calls = 0
        self.edges = []
        for dim in (2, 3):
            first = [slice(None)] * 5
            last = first.copy()
            first[dim], last[dim] = slice(None, -1), slice(1, None)
            a, b = tuple(first), tuple(last)
            valid = rock[a] & rock[b] & (self.free[a] | self.free[b])
            self.edges.append((a, b, valid))
        self.edge_count = sum(int(valid.sum()) for _, _, valid in self.edges)

    def bounds(self):
        m_free = self.m0[self.free]
        lower = (self.centers.min() - m_free).cpu().numpy()
        upper = (self.centers.max() - m_free).cpu().numpy()
        if (lower > 0).any() or (upper < 0).any():
            raise ValueError("Frozen prior falls outside the inversion bounds")
        return Bounds(lower, upper)

    def fields(self, u):
        delta = torch.zeros_like(self.m0).reshape(-1).scatter(0, self.indices, u)
        delta = delta.view_as(self.m0)
        impedance = torch.where(self.free, Z_REF * (self.m0 + delta).exp(), self.z0)
        self.forward_calls += 1
        prediction = self.operator(impedance, self.slowness, self.rock)
        return impedance, prediction, delta

    def terms(self, u, delta, prediction):
        residual = (prediction - self.observation).square().mean()
        data = residual / (2 * self.obs_energy.clamp_min(1e-12))
        background = (BACKGROUND / 2) * (u / self.span).square().mean()
        lateral = delta.new_zeros(())
        if self.edge_count:
            for a, b, valid in self.edges:
                q = (delta[a] - delta[b])[valid] / self.span
                lateral = lateral + (KAPPA**2 * ((1 + (q / KAPPA).square()).sqrt() - 1)).sum()
            lateral = LATERAL * lateral / self.edge_count
        total = data + background + lateral
        return total, dict(objective=float(total.detach()), data=float(data.detach()),
                           background=float(background.detach()), lateral=float(lateral.detach()),
                           relative_l2=float((residual / self.obs_energy).sqrt().detach()))

    def value_gradient(self, x):
        u = torch.tensor(x, device=self.z0.device, dtype=torch.float64, requires_grad=True)
        _, prediction, delta = self.fields(u)
        value, metrics = self.terms(u, delta, prediction)
        self.gradient_calls += 1
        gradient, = torch.autograd.grad(value * self.size, u)
        if not torch.isfinite(value) or not torch.isfinite(gradient).all():
            raise FloatingPointError("Non-finite objective or gradient")
        return float(value.detach()) * self.size, gradient.cpu().numpy(), metrics


def invert_depth(objective, log_path, options=None):
    """Save the last finite, feasible iterate accepted by L-BFGS-B."""
    started = time.monotonic()
    bounds = objective.bounds()
    accepted = np.zeros(objective.size, dtype=np.float64)
    initial = objective.value_gradient(accepted)
    last_trial = accepted.copy(), initial
    metrics = initial[2]
    iteration = 0
    with log_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["iteration", "forward_calls", "gradient_calls",
                                                    "elapsed_seconds", *metrics])
        writer.writeheader()

        def record():
            writer.writerow(dict(iteration=iteration, forward_calls=objective.forward_calls,
                                 gradient_calls=objective.gradient_calls,
                                 elapsed_seconds=time.monotonic() - started, **metrics))
            stream.flush()

        def value_gradient(x):
            nonlocal last_trial
            if not np.array_equal(x, last_trial[0]):
                last_trial = x.copy(), objective.value_gradient(x)
            return last_trial[1][:2]

        def callback(x):
            nonlocal accepted, metrics, iteration
            value_gradient(x)
            if ((x < bounds.lb) | (x > bounds.ub)).any():
                raise FloatingPointError("Accepted iterate outside bounds")
            accepted, metrics = x.copy(), last_trial[1][2]
            iteration += 1
            record()

        record()
        try:
            result = minimize(value_gradient, accepted.copy(), method="L-BFGS-B", jac=True,
                              bounds=bounds, callback=callback, options=options or SOLVER)
            status = dict(success=bool(result.success), status=int(result.status),
                          message=str(result.message), scipy_nit=int(result.nit),
                          scipy_nfev=int(result.nfev))
        except FloatingPointError as exc:
            status = dict(success=False, status=None, message=str(exc))
    with torch.no_grad():
        u = torch.as_tensor(accepted, device=objective.z0.device)
        impedance, prediction, delta = objective.fields(u)
        _, final = objective.terms(u, delta, prediction)
    status.update(iterations=iteration, forward_calls=objective.forward_calls,
                  gradient_calls=objective.gradient_calls, initial_gradient_finite=True,
                  initial_scaled_gradient_linf=float(np.linalg.norm(initial[1], ord=np.inf)),
                  free_voxels=objective.size, lateral_edges=objective.edge_count,
                  initial=initial[2], final=final, elapsed_seconds=time.monotonic() - started)
    return impedance.cpu(), prediction.cpu(), status


def nearest_codebook(impedance, tables, rock, values, mask):
    # The historical classifier uses absolute log impedance and first argmin.
    from scripts.stage26.common import classify_impedance
    return classify_impedance(impedance, tables.property_table.double(), rock, values, mask)


def hmm_marginals(impedance, centers, rock, original_values, original_mask):
    """Batched log-space messages per depth, reinitialized at each rock segment."""
    mu = centers.numpy()
    gaps = np.diff(np.unique(mu))
    if not gaps.size:
        raise ValueError("HMM needs at least two distinct codebook centers")
    spacing = float(np.median(gaps))
    sigma = 0.5 * spacing
    k = len(mu)
    log_transition = np.log(STAY * np.eye(k) + (1 - STAY) / k)
    x = (impedance / Z_REF).log().flip(-1).numpy()[:, 0]
    shape = x.shape
    depth = shape[-1]
    x = x.reshape(-1, depth)
    valid = rock.flip(-1).numpy().reshape(-1, depth)
    known = (original_mask & rock).flip(-1).numpy().reshape(-1, depth)
    values = original_values.flip(-1).numpy().reshape(-1, depth)
    emission = -0.5 * ((x[..., None] - mu) / sigma) ** 2
    columns, positions = np.nonzero(known)
    emission[columns, positions] = -np.inf
    emission[columns, positions, values[columns, positions].astype(int)] = 0

    alpha = np.empty_like(emission)
    alpha[:, 0] = emission[:, 0] - np.log(k)
    for j in range(1, depth):
        message = logsumexp(alpha[:, j - 1, :, None] + log_transition, axis=1)
        alpha[:, j] = emission[:, j] + np.where(valid[:, j - 1, None], message, -np.log(k))
    beta = np.zeros_like(emission)
    for j in range(depth - 2, -1, -1):
        message = logsumexp(log_transition + (emission[:, j + 1] + beta[:, j + 1])[:, None, :],
                            axis=2)
        beta[:, j] = np.where(valid[:, j + 1, None], message, 0)
    q = alpha + beta
    q = np.exp(q - logsumexp(q, axis=-1, keepdims=True))
    q[~valid] = 0
    support = torch.from_numpy(q.reshape(*shape, k)).movedim(-1, 1).flip(-1).contiguous()
    scores, predicted = support.max(dim=1, keepdim=True)
    labels = torch.where(rock, predicted, -1)
    labels = torch.where(original_mask, original_values.long(), labels)
    neighbor = (labels[..., 1:] == labels[..., :-1]) & rock[..., 1:] & rock[..., :-1]
    in_run = torch.zeros_like(rock)
    in_run[..., 1:] |= neighbor
    in_run[..., :-1] |= neighbor
    distance = ((impedance / Z_REF).log() - centers[labels.clamp_min(0)]).abs()
    accept = rock & ~original_mask & (scores >= MIN_SUPPORT) & (distance <= MAX_DISTANCE_SIGMA * sigma) & in_run
    return labels, support, accept, dict(mu=mu.tolist(), g=spacing, sigma=sigma,
                                          transition=np.exp(log_transition).tolist(),
                                          stay=STAY, min_support=MIN_SUPPORT,
                                          max_distance_sigma=MAX_DISTANCE_SIGMA, min_run=MIN_RUN)


def pseudo_well_values(labels, original_values, original_mask, added):
    mask = original_mask | added
    values = torch.where(original_mask, original_values,
                         torch.where(added, labels, -1).to(original_values))
    return values, mask
