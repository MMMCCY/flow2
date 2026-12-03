"""Sealed complete-training scores and shotwise physical gradients."""

import math
import time

import torch

from scripts.stage30.common import NumericalError, read_npz
from scripts.stage30.wave import Acoustic, DataBands


class Training:
    def __init__(self, wave, bands, shots, groups, noisy, denominators, score_band, correction=None):
        self.wave, self.bands = wave, bands
        self.shots, self.groups = list(shots), groups
        self.noisy = dict(zip(self.shots, noisy, strict=True))
        self.denominators = denominators
        self.score_band = score_band
        self.correction = correction or {}
        self.first_gradient = None
        self.adjoints = 0

    @classmethod
    def old(cls, parent, config, device):
        wave = Acoustic(parent, config, device)
        recorded = read_npz(parent / "observations/train.npz")
        settings = wave.settings
        if settings["train_shots"] != recorded["shots"].tolist():
            raise NumericalError("Archived train order differs from survey")
        bands = DataBands(settings["record_count"], settings["record_dt_s"], config["misfit"])
        return cls(wave, bands, settings["train_shots"], settings["train_groups"],
                   torch.as_tensor(recorded["noisy"], device=device),
                   dict(zip(("L", "F"), recorded["denominator"], strict=True)), "F")

    def loss(self, prediction, shot, band):
        residual = prediction - self.noisy[shot]
        if shot in self.correction:
            residual = residual + self.correction[shot]
        return self.bands.energy(residual, self.wave.mask[shot], band) / (2 * self.denominators[band])

    def vjp(self, velocity, shots, band):
        if not shots or len(set(shots)) != len(shots) or not set(shots).issubset(self.shots):
            raise NumericalError(f"Invalid training shot set {shots}")
        multiplier = len(self.shots) / len(shots)
        gradient = torch.zeros_like(velocity)
        total = 0.0
        for shot in shots:
            leaf = velocity.detach().requires_grad_(True)
            start = time.monotonic()
            measure = self.first_gradient is None and velocity.is_cuda
            if measure:
                torch.cuda.reset_peak_memory_stats()
            predicted = self.wave.forward(leaf, shot)
            objective = multiplier * self.loss(predicted, shot, band)
            if measure:
                torch.cuda.synchronize()
                forward_s = time.monotonic() - start
            objective.backward()
            self.adjoints += 1
            if leaf.grad is None:
                raise NumericalError("No physical gradient to original Vp")
            gradient.add_(leaf.grad)
            total += float(objective.detach())
            if measure:
                torch.cuda.synchronize()
                self.first_gradient = {"shot": shot, "forward_s": forward_s, "backward_s": time.monotonic() - start - forward_s,
                                       "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                       "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            del predicted, objective, leaf
        if not math.isfinite(total) or not torch.isfinite(gradient).all():
            raise NumericalError("Nonfinite physical gradient or loss")
        return total, gradient

    @torch.no_grad()
    def score(self, velocity, save_predictions=False):
        records = []
        total = 0.0
        for shot in self.shots:
            prediction = self.wave.forward(velocity, shot)
            total += float(self.loss(prediction, shot, self.score_band))
            if save_predictions:
                records.append(prediction.cpu())
        if not math.isfinite(total):
            raise NumericalError("Nonfinite exact complete-training score")
        return total, torch.stack(records) if save_predictions else None
