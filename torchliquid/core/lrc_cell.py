"""Liquid Resistance-Capacitance (LRC) neural network cell.

Extends the LTC model by introducing a state-dependent "liquid
capacitance" term that suppresses oscillations and improves stability,
especially when using inexpensive explicit solvers.

Reference:
    Farsang, Neubauer & Grosu, "Liquid Resistance Liquid Capacitance
    Networks", 2024.

ODE: C(x, I) · dx/dt = -(1/R + NN(x, I, θ)) · x + NN(x, I, θ) · A

where C(x, I) is a state-dependent capacitance that damps oscillations.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from torchliquid.core.liquid_cell import LiquidCell
from torchliquid.core.ode_solver import ODESolver, get_solver


class LRCCell(LiquidCell):
    """Liquid Resistance-Capacitance (LRC) cell.

    Adds a learned "liquid capacitance" C(x, I) to the LTC ODE. The
    capacitance damps oscillations and improves generalization when
    using cheap explicit solvers (Euler with 1 step).

    Parameters
    ----------
    input_size : int
        Dimensionality of input features.
    hidden_size : int
        Number of hidden units.
    ode_solver : str
        ODE solver: ``"euler"``, ``"rk4"``, or ``"dopri5"``.
    solver_steps : int
        Number of solver steps per time-step.
    capacitance_units : int
        Width of the capacitance network.
    wiring : optional
        A ``Wiring`` object for sparse NCP connectivity.

    Example
    -------
    >>> cell = LRCCell(20, 64)
    >>> x = torch.randn(8, 20)
    >>> h = torch.zeros(8, 64)
    >>> out, h_new = cell(x, h)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        ode_solver: Literal["euler", "rk4", "dopri5"] = "euler",
        solver_steps: int = 1,
        capacitance_units: int = 64,
        wiring=None,
    ):
        if wiring is not None:
            actual_hidden = wiring.units
        else:
            actual_hidden = hidden_size

        super().__init__(input_size, actual_hidden)
        self.solver_steps = solver_steps
        self.wiring = wiring

        if wiring is not None and hasattr(wiring, "output_size"):
            self.output_size = wiring.output_size
        else:
            self.output_size = actual_hidden

        self.solver: ODESolver = get_solver(ode_solver)

        # ── Resistance (R) ──────────────────────────────────────────
        self.R = nn.Parameter(torch.ones(1, actual_hidden))

        # ── Bias vector (A) ─────────────────────────────────────────
        self.A = nn.Parameter(torch.zeros(1, actual_hidden))

        # ── Synaptic network NN(x, I, θ) ────────────────────────────
        concat_size = input_size + actual_hidden
        self.synapse = nn.Sequential(
            nn.Linear(concat_size, actual_hidden),
            nn.Sigmoid(),
        )

        # ── Capacitance network C(x, I) ─────────────────────────────
        # State-dependent capacitance: damps oscillations
        self.capacitance = nn.Sequential(
            nn.Linear(concat_size, capacitance_units),
            nn.SiLU(),
            nn.Linear(capacitance_units, actual_hidden),
            nn.Softplus(),  # C must be positive
        )

        # ── Sensory input projection ────────────────────────────────
        self.sensory = nn.Linear(input_size, actual_hidden)

        self._init_weights()

    def _init_weights(self):
        nn.init.uniform_(self.R, 0.5, 2.0)
        nn.init.zeros_(self.A)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.3)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _ode_rhs(self, hx: Tensor, input: Tensor) -> Tensor:
        """Compute the LRC ODE right-hand side.

        C(x,I) · dx/dt = -(1/R + NN(x,I,θ)) · x + NN(x,I,θ) · A + sensory(I)

        We return dx/dt = [-(1/R + NN) · x + NN · A + sensory] / C
        """
        x_cat = torch.cat([input, hx], dim=-1)

        # Synaptic activation
        nn_activation = self.synapse(x_cat)

        # Capacitance (positive, state-dependent)
        C = self.capacitance(x_cat)
        C = C + 0.1  # ensure minimum capacitance for stability

        # Resistance
        R_clamped = torch.clamp(self.R.abs(), min=1e-6)
        inv_R = 1.0 / R_clamped

        # Sensory
        sensory_input = self.sensory(input)

        # ODE: dx/dt = [-(1/R + NN) · x + NN · A + sensory] / C
        numerator = -(inv_R + nn_activation) * hx + nn_activation * self.A + sensory_input
        dxdt = numerator / C

        return dxdt

    def forward(
        self,
        input: Tensor,
        hx: Tensor,
        timespans: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Integrate the LRC ODE for one time-step.

        Parameters
        ----------
        input : Tensor
            Shape ``(batch, input_size)``.
        hx : Tensor
            Hidden state, shape ``(batch, hidden_size)``.
        timespans : Tensor, optional
            Time delta, shape ``(batch, 1)``. Defaults to 1.0.

        Returns
        -------
        output : Tensor
            Shape ``(batch, output_size)``.
        h_new : Tensor
            Updated hidden state, shape ``(batch, hidden_size)``.
        """
        if timespans is None:
            dt_total = 1.0
        else:
            dt_total = timespans

        dt = dt_total / self.solver_steps

        t = torch.zeros(1, device=hx.device, dtype=hx.dtype)

        def rhs(x, _t):
            return self._ode_rhs(x, input)

        h = hx
        for _ in range(self.solver_steps):
            h = self.solver.step(rhs, h, t, dt)

        output = self._extract_output(h)
        return output, h

    def _extract_output(self, h: Tensor) -> Tensor:
        if self.wiring is not None and hasattr(self.wiring, "motor_indices"):
            return h[:, self.wiring.motor_indices]
        return h

    def extra_repr(self) -> str:
        solver_name = type(self.solver).__name__
        wiring_str = f", wiring={type(self.wiring).__name__}" if self.wiring else ""
        return (
            f"input_size={self.input_size}, hidden_size={self.hidden_size}, "
            f"solver={solver_name}, steps={self.solver_steps}{wiring_str}"
        )
