"""Time-constant divergence analyzer for OOD detection.

Monitors the distribution of effective time constants (τ) during
inference. When τ values diverge significantly from the training
distribution, it signals that the model is encountering OOD data.

This exploits a unique property of liquid networks: their adaptive
time constants shift measurably when facing unseen distributions.
"""

from __future__ import annotations

import warnings
from collections import deque
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor


class TauAnalyzer:
    """Monitors time-constant distributions for OOD detection.

    Usage
    -----
    >>> analyzer = TauAnalyzer()
    >>> # During training: record baseline τ distribution
    >>> for batch in train_loader:
    ...     output, h = model(batch)
    ...     analyzer.record_training(model)
    >>> analyzer.finalize_baseline()
    >>>
    >>> # During inference: check for distribution shift
    >>> for batch in test_loader:
    ...     output, h = model(batch)
    ...     report = analyzer.check(model)
    ...     if report["is_ood"]:
    ...         print(f"OOD detected! KL divergence: {report['kl_div']:.4f}")
    """

    def __init__(
        self,
        window_size: int = 100,
        kl_threshold: float = 0.5,
        num_bins: int = 50,
    ):
        self.window_size = window_size
        self.kl_threshold = kl_threshold
        self.num_bins = num_bins

        # Training baseline
        self._train_tau_values: list = []
        self._train_mean: Optional[Tensor] = None
        self._train_std: Optional[Tensor] = None
        self._train_hist: Optional[Tensor] = None
        self._hist_edges: Optional[Tensor] = None

        # Inference window
        self._inference_window = deque(maxlen=window_size)

    def _extract_tau(self, model: nn.Module) -> Tensor:
        """Extract all τ parameters from a liquid model."""
        tau_values = []
        for name, param in model.named_parameters():
            if "tau" in name.lower():
                tau_values.append(param.detach().cpu().flatten())
        if not tau_values:
            return torch.tensor([])
        return torch.cat(tau_values)

    def record_training(self, model: nn.Module) -> None:
        """Record τ values during training for baseline."""
        tau = self._extract_tau(model)
        if tau.numel() > 0:
            self._train_tau_values.append(tau)

    def finalize_baseline(self) -> Dict[str, float]:
        """Compute baseline statistics from recorded training τ values."""
        if not self._train_tau_values:
            warnings.warn("No training τ values recorded.")
            return {}

        all_tau = torch.cat(self._train_tau_values)
        self._train_mean = all_tau.mean()
        self._train_std = all_tau.std() + 1e-8

        # Build histogram
        self._train_hist = torch.histc(all_tau, bins=self.num_bins)
        self._train_hist = self._train_hist / self._train_hist.sum()
        self._hist_edges = torch.linspace(
            all_tau.min().item(), all_tau.max().item(), self.num_bins + 1
        )

        return {
            "mean": self._train_mean.item(),
            "std": self._train_std.item(),
            "min": all_tau.min().item(),
            "max": all_tau.max().item(),
            "num_samples": len(self._train_tau_values),
        }

    def check(self, model: nn.Module) -> Dict[str, float]:
        """Check current τ values against baseline for OOD.

        Returns
        -------
        dict with keys:
            is_ood: bool — whether OOD is detected
            kl_div: float — KL divergence from baseline
            mean_shift: float — shift in mean τ (in std units)
            std_ratio: float — ratio of current std to baseline std
        """
        if self._train_mean is None:
            return {"is_ood": False, "kl_div": 0.0, "mean_shift": 0.0, "std_ratio": 1.0}

        tau = self._extract_tau(model)
        if tau.numel() == 0:
            return {"is_ood": False, "kl_div": 0.0, "mean_shift": 0.0, "std_ratio": 1.0}

        self._inference_window.append(tau)

        # Compute current statistics
        current_tau = torch.cat(list(self._inference_window))
        curr_mean = current_tau.mean()
        curr_std = current_tau.std() + 1e-8

        # Mean shift (in baseline std units)
        mean_shift = abs((curr_mean - self._train_mean) / self._train_std).item()

        # Std ratio
        std_ratio = (curr_std / self._train_std).item()

        # KL divergence (histogram-based)
        curr_hist = torch.histc(
            current_tau, bins=self.num_bins,
            min=self._hist_edges[0].item(),
            max=self._hist_edges[-1].item(),
        )
        curr_hist = curr_hist / curr_hist.sum()

        # Add small epsilon to avoid log(0)
        eps = 1e-10
        p = self._train_hist + eps
        q = curr_hist + eps
        kl_div = (p * torch.log(p / q)).sum().item()

        is_ood = kl_div > self.kl_threshold or mean_shift > 3.0

        return {
            "is_ood": is_ood,
            "kl_div": kl_div,
            "mean_shift": mean_shift,
            "std_ratio": std_ratio,
        }
