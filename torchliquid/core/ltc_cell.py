"""Liquid Time-Constant (LTC) neural network cell.

Implements the LTC dynamics from:
    Hasani et al., "Liquid Time-Constant Networks",
    AAAI Conference on Artificial Intelligence, 2021.

The LTC cell describes neural dynamics through an ODE:

    dx/dt = -(1/τ + NN(x, I, θ)) · x + NN(x, I, θ) · A

where τ are learnable time constants that allow each neuron to
dynamically adjust its response speed based on input signals.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from torchliquid.core.liquid_cell import LiquidCell
from torchliquid.core.ode_solver import ODESolver, get_solver


class _LTCSynapticLayer(nn.Module):
    """Synaptic connection layer for LTC neurons.

    Implements the nonlinear mapping NN(x, I, θ) that modulates the
    ODE dynamics. Uses sigmoid gating on pre-synaptic activations.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        wiring=None,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Input-to-hidden weights
        self.W_input = nn.Linear(input_size, hidden_size, bias=True)
        # Hidden-to-hidden (recurrent) weights
        self.W_rec = nn.Linear(hidden_size, hidden_size, bias=False)
        # Synaptic activation modulation
        self.W_mu = nn.Parameter(torch.randn(1, hidden_size) * 0.01)
        self.W_sigma = nn.Parameter(torch.ones(1, hidden_size))

    def forward(self, input: Tensor, hx: Tensor) -> Tensor:
        """Compute the synaptic nonlinearity NN(x, I, θ).

        Returns a (batch, hidden_size) tensor representing the
        input-modulated synaptic activation.
        """
        # Pre-synaptic activation
        pre = self.W_input(input) + self.W_rec(hx)

        # Sigmoid-gated synaptic function
        # Learnable center (mu) and spread (sigma) for the sigmoid
        activation = torch.sigmoid(
            self.W_sigma * (pre - self.W_mu)
        )

        return activation


class LTCCell(LiquidCell):
    """Liquid Time-Constant (LTC) cell with ODE-based dynamics.

    Unlike CfC (closed-form), LTC uses a numerical ODE solver to
    integrate the continuous-time dynamics. This is more accurate
    but slower than CfC.

    Parameters
    ----------
    input_size : int
        Dimensionality of input features.
    hidden_size : int
        Number of hidden units.
    ode_solver : str
        ODE solver: ``"euler"``, ``"rk4"``, or ``"dopri5"``.
    solver_steps : int
        Number of solver steps per time-step. More steps = more accurate
        but slower. 6 is a good default.
    wiring : optional
        A ``Wiring`` object for sparse NCP connectivity.

    Example
    -------
    >>> cell = LTCCell(input_size=20, hidden_size=64, ode_solver="euler")
    >>> x = torch.randn(8, 20)
    >>> h = torch.zeros(8, 64)
    >>> out, h_new = cell(x, h)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        ode_solver: Literal["euler", "rk4", "dopri5"] = "euler",
        solver_steps: int = 6,
        wiring=None,
    ):
        # If wiring provided, use its total units
        if wiring is not None:
            actual_hidden = wiring.units
        else:
            actual_hidden = hidden_size

        super().__init__(input_size, actual_hidden)
        self.solver_steps = solver_steps
        self.wiring = wiring

        # Output size
        if wiring is not None and hasattr(wiring, "output_size"):
            self.output_size = wiring.output_size
        else:
            self.output_size = actual_hidden

        # ODE solver
        self.solver: ODESolver = get_solver(ode_solver)

        # Learnable parameters for the ODE
        # τ — base time constants (always FP32 for numerical stability)
        self.tau = nn.Parameter(torch.ones(1, actual_hidden))
        # A — bias vector
        self.A = nn.Parameter(torch.zeros(1, actual_hidden))

        # Synaptic layer — the NN(x, I, θ) in the ODE
        self.synapse = _LTCSynapticLayer(input_size, actual_hidden, wiring)

        # Sensory input projection (separate from recurrent)
        self.sensory = nn.Linear(input_size, actual_hidden)

        self._init_weights()

    def _init_weights(self):
        """Initialise for stable ODE integration."""
        nn.init.uniform_(self.tau, 0.5, 2.0)
        nn.init.zeros_(self.A)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.3)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _ode_rhs(
        self,
        hx: Tensor,
        input: Tensor,
    ) -> Tensor:
        """Compute the right-hand side of the LTC ODE.

        dx/dt = -(1/τ + NN(x, I, θ)) · x + NN(x, I, θ) · A + sensory(I)

        Parameters
        ----------
        hx : Tensor
            Current hidden state, shape ``(batch, hidden)``.
        input : Tensor
            Current input, shape ``(batch, input_size)``.

        Returns
        -------
        Tensor
            dx/dt, same shape as *hx*.
        """
        # Synaptic activation: NN(x, I, θ)
        nn_activation = self.synapse(input, hx)

        # Effective inverse time constant: 1/τ + NN(x, I, θ)
        # Clamp tau to prevent division by zero
        tau_clamped = torch.clamp(self.tau.abs(), min=1e-6)
        inv_tau = 1.0 / tau_clamped + nn_activation

        # ODE right-hand side
        # dx/dt = -inv_tau · x + nn_activation · A + sensory
        sensory_input = self.sensory(input)
        dxdt = -inv_tau * hx + nn_activation * self.A + sensory_input

        return dxdt

    def forward(
        self,
        input: Tensor,
        hx: Tensor,
        timespans: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Integrate the LTC ODE for one time-step.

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
            dt_total = timespans  # (batch, 1)

        # Divide total time into solver_steps sub-steps
        dt = dt_total / self.solver_steps

        # Dummy time (LTC dynamics are time-invariant, input is held constant)
        t = torch.zeros(1, device=hx.device, dtype=hx.dtype)

        # Create a closure over the current input for the solver
        def rhs(x, _t):
            return self._ode_rhs(x, input)

        # Integrate
        h = hx
        for _ in range(self.solver_steps):
            h = self.solver.step(rhs, h, t, dt)

        # Extract output
        output = self._extract_output(h)
        return output, h

    def _extract_output(self, h: Tensor) -> Tensor:
        """Extract motor neurons for wired cells, full state otherwise."""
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
