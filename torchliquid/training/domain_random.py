"""Domain randomization for sim-to-real transfer.

Applies random perturbations to inputs and dynamics during training
to improve robustness and OOD generalization.
"""

from __future__ import annotations

import torch
from torch import Tensor


class DomainRandomizer:
    """Applies domain randomization to training data.

    Parameters
    ----------
    noise_std : float
        Std of additive Gaussian noise on inputs.
    time_jitter : float
        Max random perturbation to time-step sizes.
    feature_dropout : float
        Probability of zeroing out input features.
    scale_range : tuple
        (min, max) for random input scaling.

    Example
    -------
    >>> randomizer = DomainRandomizer(noise_std=0.05)
    >>> for batch in train_loader:
    ...     batch = randomizer(batch)
    ...     output = model(batch)
    """

    def __init__(
        self,
        noise_std: float = 0.01,
        time_jitter: float = 0.1,
        feature_dropout: float = 0.0,
        scale_range: tuple = (0.9, 1.1),
    ):
        self.noise_std = noise_std
        self.time_jitter = time_jitter
        self.feature_dropout = feature_dropout
        self.scale_range = scale_range

    def __call__(self, input: Tensor, timespans: Tensor | None = None):
        """Apply randomizations.

        Parameters
        ----------
        input : Tensor (batch, seq_len, features)
        timespans : Tensor (batch, seq_len, 1), optional

        Returns
        -------
        Tuple of (randomized_input, randomized_timespans)
        """
        x = input

        # Additive noise
        if self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise

        # Feature dropout
        if self.feature_dropout > 0:
            mask = torch.bernoulli(
                torch.full_like(x, 1.0 - self.feature_dropout)
            )
            x = x * mask / (1.0 - self.feature_dropout)

        # Random scaling
        lo, hi = self.scale_range
        if lo != 1.0 or hi != 1.0:
            scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(lo, hi)
            x = x * scale

        # Time jitter
        ts = timespans
        if ts is not None and self.time_jitter > 0:
            jitter = torch.empty_like(ts).uniform_(
                1.0 - self.time_jitter, 1.0 + self.time_jitter
            )
            ts = ts * jitter
            ts = ts.clamp(min=1e-6)

        return x, ts
