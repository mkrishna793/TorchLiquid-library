"""Hidden state trajectory tracker for liquid dynamics analysis.

Records and analyzes hidden state trajectories to detect unstable
or chaotic dynamics, compute Lyapunov exponents, and generate
phase-space diagnostics.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import torch
from torch import Tensor


class DynamicsTracker:
    """Records hidden state trajectories for analysis.

    Usage
    -----
    >>> tracker = DynamicsTracker(max_steps=500)
    >>> for batch in data_loader:
    ...     output, h = model(batch)
    ...     tracker.record(h)
    >>> report = tracker.analyze()
    >>> print(f"Lyapunov exponent: {report['lyapunov_estimate']:.4f}")
    """

    def __init__(self, max_steps: int = 1000):
        self.max_steps = max_steps
        self._trajectories: deque = deque(maxlen=max_steps)

    def record(self, hidden_state: Tensor) -> None:
        """Record a hidden state snapshot.

        Parameters
        ----------
        hidden_state : Tensor
            Shape (batch, hidden_size). Only the first batch element
            is recorded to save memory.
        """
        self._trajectories.append(hidden_state[0].detach().cpu().clone())

    def clear(self) -> None:
        """Clear all recorded trajectories."""
        self._trajectories.clear()

    @property
    def num_recorded(self) -> int:
        return len(self._trajectories)

    def get_trajectory(self) -> Tensor:
        """Get the recorded trajectory as a tensor.

        Returns
        -------
        Tensor (num_steps, hidden_size)
        """
        if not self._trajectories:
            return torch.tensor([])
        return torch.stack(list(self._trajectories))

    def analyze(self) -> Dict[str, float]:
        """Analyze the recorded trajectory.

        Returns
        -------
        dict with:
            mean_norm: mean L2 norm of hidden states
            max_norm: maximum L2 norm (unbounded growth = instability)
            velocity_mean: mean change between consecutive states
            velocity_std: std of velocity (high = chaotic)
            lyapunov_estimate: estimated max Lyapunov exponent
            is_stable: whether dynamics appear stable
        """
        if len(self._trajectories) < 3:
            return {
                "mean_norm": 0.0, "max_norm": 0.0,
                "velocity_mean": 0.0, "velocity_std": 0.0,
                "lyapunov_estimate": 0.0, "is_stable": True,
            }

        traj = self.get_trajectory()  # (T, H)

        # Norms
        norms = torch.norm(traj, dim=-1)
        mean_norm = norms.mean().item()
        max_norm = norms.max().item()

        # Velocities (state differences)
        velocities = torch.norm(traj[1:] - traj[:-1], dim=-1)
        velocity_mean = velocities.mean().item()
        velocity_std = velocities.std().item()

        # Lyapunov exponent estimate (finite-time)
        # Measures average exponential divergence rate
        if len(traj) > 10:
            diffs = torch.norm(traj[1:] - traj[:-1], dim=-1)
            diffs = torch.clamp(diffs, min=1e-10)
            log_diffs = torch.log(diffs)
            lyapunov = log_diffs.mean().item()
        else:
            lyapunov = 0.0

        # Stability check
        is_stable = (
            max_norm < 100.0 and
            lyapunov < 0.5 and
            not torch.isnan(traj).any().item() and
            not torch.isinf(traj).any().item()
        )

        return {
            "mean_norm": mean_norm,
            "max_norm": max_norm,
            "velocity_mean": velocity_mean,
            "velocity_std": velocity_std,
            "lyapunov_estimate": lyapunov,
            "is_stable": is_stable,
        }
