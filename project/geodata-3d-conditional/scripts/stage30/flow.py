"""Frozen Flow, paired endpoint decoding, and source-only optimization."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from guidance.dflow import differentiable_flow_solve, freeze_model_for_dflow, model_state_dict_hashes
from inference_runtime import load_model_with_weight_policy, load_tensor

from .common import (
    CHECKPOINT, SOURCE42, AssetError, NumericalError, device_setup, file_sha256,
    inputs, read_json, read_pt, save_pt, write_json,
)


class Flow:
    def __init__(self, public, config, device):
        from model_train_sh_inference_cond import Geo3DStochInterp

        self.cfg = config["flow"]
        if not CHECKPOINT.is_file():
            raise AssetError(f"Missing authoritative checkpoint: {CHECKPOINT}")
        model, self.checkpoint_report = load_model_with_weight_policy(Geo3DStochInterp, CHECKPOINT, "cpu", "ema")
        self.model = model.to(device).float()
        freeze_model_for_dflow(self.model)
        self.before_hash, self.before_entries = model_state_dict_hashes(self.model)
        self.device = device
        self.values = torch.as_tensor(public["values"], device=device, dtype=torch.long)[None, None]
        self.mask = torch.as_tensor(public["M0"], device=device)[None, None]
        self.support = torch.as_tensor(public["S"], device=device)
        self.free = (self.support & ~self.mask[0, 0])[None, None].expand(1, 15, -1, -1, -1)
        self.table = torch.as_tensor(public["vp_codebook"], dtype=torch.float32, device=device)
        self.reference = config["petrophysics"]["reference_vp_m_s"]
        self.cover = config["petrophysics"]["cover_vp_m_s"]
        self.log_table = (self.table / self.reference).log()
        with torch.no_grad():
            self.embedded = self.model.embed(self.values)
            self.conditioning = self.embedded * self.mask
            codes = torch.arange(-1, 14, device=device).reshape(1, 1, 1, 1, 15)
            decoded = self.model.decode(self.model.embed(codes))[None] - 1
            if not torch.equal(decoded.reshape(-1), codes.reshape(-1)):
                raise NumericalError("Authority raw/embedding roundtrip failed")
        self.nfe = 0
        self.net_hook = self.model.net.register_forward_pre_hook(self._count)

    def _count(self, _module, _inputs):
        self.nfe += 1

    def verify(self):
        after, entries = model_state_dict_hashes(self.model)
        if self.before_entries != entries or any(p.grad is not None or p.requires_grad for p in self.model.parameters()):
            raise NumericalError("Frozen parameter identity or gradient integrity failed")
        return dict(checkpoint=self.checkpoint_report, before_hash=self.before_hash, after_hash=after,
                    before_entries=self.before_entries, after_entries=entries, nfe=self.nfe)

    def source(self, seed):
        shape = tuple(self.embedded.shape)
        if seed == 42 and SOURCE42.is_file():
            source = load_tensor(SOURCE42)
            if tuple(source.shape) == shape and source.dtype == torch.float32 and torch.isfinite(source).all():
                return source.to(self.device), {"path": str(SOURCE42), "file_sha256": file_sha256(SOURCE42), "seed": seed}
        rng = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(shape, generator=rng, dtype=torch.float32).to(self.device), {"seed": seed, "generator": "CPU torch.Generator"}

    def solve(self, source, *, diagnostics=False, state_callback=None):
        state, report = differentiable_flow_solve(
            self.model, source, self.conditioning, self.embedded, self.mask,
            n_steps=self.cfg["steps"], solver=self.cfg["solver"],
            use_gradient_checkpointing=self.cfg["gradient_checkpointing"],
            condition_values=self.values if diagnostics else None,
            collect_step_diagnostics=diagnostics,
            state_callback=state_callback,
        )
        if not torch.isfinite(state).all():
            raise NumericalError("Nonfinite Flow endpoint")
        return state, report

    def properties(self, endpoint, tau, mode):
        similarities = torch.einsum(
            "exyz,ce->cxyz", F.normalize(endpoint[0], dim=0), F.normalize(self.model.embedding.weight[1:], dim=1)
        )
        effective = similarities.argmax(dim=0)
        effective = torch.where(self.support, effective, -1)
        effective = torch.where(self.mask[0, 0], self.values[0, 0], effective)
        hard = self.hard_velocity(effective)
        q = torch.softmax(similarities / tau, dim=0)
        condition_q = F.one_hot(self.values[0, 0].clamp(min=0), num_classes=14).movedim(-1, 0).to(q.dtype)
        q = torch.where((self.support & self.mask[0, 0])[None], condition_q, q)
        log_soft = torch.einsum("cxyz,c->xyz", q, self.log_table)
        soft = torch.where(self.support, self.reference * log_soft.exp(), self.cover)
        if mode == "hard_ste":
            # Forward is the exact Vp lookup. The derivative evaluates the
            # log mixture at hard q with soft q as its straight-through proxy.
            log_at_hard = (hard / self.reference).log() + (log_soft - log_soft.detach())
            proxy = torch.where(self.support, self.reference * log_at_hard.exp(), self.cover)
            vp = hard + (proxy - proxy.detach())
        else:
            vp = soft
        return vp, hard, soft, effective, q, similarities

    def hard_velocity(self, labels):
        return torch.where(self.support, self.table[labels.clamp(min=0)], self.cover)

    @torch.no_grad()
    def decode(self, endpoint):
        raw = self.model.decode(endpoint)[0] - 1
        _, hard, _, effective, _, _ = self.properties(endpoint, 0.10, "soft")
        mask, known = self.mask[0, 0], self.values[0, 0]
        if not torch.equal(raw[mask], known[mask]) or not torch.equal(effective[mask], known[mask]):
            raise NumericalError("Raw or effective labels violate original conditions")
        return raw, effective, hard

    def regularization(self, source, reference):
        free_source = source[self.free]
        move = (free_source - reference[self.free]).square().mean()
        shell = (free_source.norm() / np.sqrt(free_source.numel()) - 1).square()
        return self.cfg["source_regularization_weight"] * (move + shell)

    @torch.no_grad()
    def project_source(self, source, reference):
        delta = (source - reference) * self.free
        rms = delta[self.free].square().mean().sqrt()
        maximum = self.cfg["max_free_source_rms_displacement"]
        source.copy_(reference + delta * (maximum / rms.clamp_min(maximum)))


def baseline(run, config):
    public = inputs(run, "baseline")
    runtime = Flow(public, config, device_setup())
    seed = config["flow"]["primary_source_seed"]
    z0, registration = runtime.source(seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.no_grad():
        endpoint, diagnostics = runtime.solve(z0, diagnostics=True)
        raw, effective, vp = runtime.decode(endpoint)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    path = run / "baseline/A.pt"
    save_pt(path, {"source": z0.cpu(), "endpoint": endpoint.cpu(), "raw": raw.cpu(), "effective": effective.cpu(), "vp": vp.cpu()})
    write_json(run / "baseline/BASELINE_SEALED.json", {
        "asset_sha256": file_sha256(path), "source": registration, "integrator": diagnostics,
        "model": runtime.verify(), "seconds": seconds,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "raw_air_corrections_in_S": int(((raw == -1) & runtime.support).sum()),
    })
    print(f"baseline A complete: {runtime.nfe} forwards, {seconds:.3f}s", flush=True)


def baseline_state(run):
    seal = read_json(run / "baseline/BASELINE_SEALED.json")
    path = run / "baseline/A.pt"
    if file_sha256(path) != seal["asset_sha256"]:
        raise AssetError("Baseline asset hash mismatch")
    return read_pt(path), seal
