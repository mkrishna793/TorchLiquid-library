"""Numerical ODE solvers for Liquid Time-Constant dynamics.

All solvers operate on batched tensors and are fully differentiable
through PyTorch's autograd. They require no external libraries.

Solvers
-------
EulerSolver   – First-order explicit Euler. Fast, O(dt) local error.
RK4Solver     – Classical fourth-order Runge-Kutta. O(dt⁵) local error.
DOPRI5Solver  – Dormand-Prince adaptive-step. Best for stiff dynamics.
"""

from __future__ import annotations

import abc
from typing import Callable

import torch
from torch import Tensor


class ODESolver(abc.ABC):
    """Abstract base for fixed-step ODE solvers.

    All solvers implement a single interface::

        x_next = solver.step(rhs, x, t, dt)

    where ``rhs(x, t) -> dx/dt`` is the right-hand side function.
    """

    @abc.abstractmethod
    def step(
        self,
        rhs: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        t: Tensor,
        dt: Tensor,
    ) -> Tensor:
        """Advance the state by one step.

        Parameters
        ----------
        rhs : callable
            Function ``f(x, t) -> dx/dt``.
        x : Tensor
            Current state, shape ``(batch, hidden)``.
        t : Tensor
            Current time, broadcastable.
        dt : Tensor
            Step size, broadcastable.

        Returns
        -------
        Tensor
            Next state, same shape as *x*.
        """
        ...


class EulerSolver(ODESolver):
    """Explicit Euler method — first-order, O(dt).

    .. math::
        x_{n+1} = x_n + dt \\cdot f(x_n, t_n)

    Fastest solver. Suitable when *solver_steps* is large enough to
    compensate for the low order, or when dynamics are smooth.
    """

    def step(
        self,
        rhs: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        t: Tensor,
        dt: Tensor,
    ) -> Tensor:
        return x + dt * rhs(x, t)


class RK4Solver(ODESolver):
    """Classical fourth-order Runge-Kutta.

    .. math::
        k_1 &= f(x_n,\\; t_n) \\\\
        k_2 &= f(x_n + \\tfrac{dt}{2} k_1,\\; t_n + \\tfrac{dt}{2}) \\\\
        k_3 &= f(x_n + \\tfrac{dt}{2} k_2,\\; t_n + \\tfrac{dt}{2}) \\\\
        k_4 &= f(x_n + dt \\cdot k_3,\\; t_n + dt) \\\\
        x_{n+1} &= x_n + \\tfrac{dt}{6}(k_1 + 2k_2 + 2k_3 + k_4)

    Four RHS evaluations per step. Excellent accuracy-to-cost ratio
    for moderately stiff systems.
    """

    def step(
        self,
        rhs: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        t: Tensor,
        dt: Tensor,
    ) -> Tensor:
        half_dt = 0.5 * dt
        k1 = rhs(x, t)
        k2 = rhs(x + half_dt * k1, t + half_dt)
        k3 = rhs(x + half_dt * k2, t + half_dt)
        k4 = rhs(x + dt * k3, t + dt)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


class DOPRI5Solver(ODESolver):
    """Dormand-Prince 5(4) adaptive-step solver.

    Uses embedded error estimation to adapt step size. When used with
    a fixed step count (as in LTC cells), it behaves as a high-order
    fixed-step method with 6 RHS evaluations and O(dt⁵) local error.

    For true adaptive stepping, use :meth:`integrate` instead.
    """

    # Butcher tableau coefficients (Dormand-Prince)
    _A = [
        [],
        [1.0 / 5.0],
        [3.0 / 40.0, 9.0 / 40.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
        [9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0],
    ]
    _B5 = [35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0]
    _C = [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0]

    def step(
        self,
        rhs: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        t: Tensor,
        dt: Tensor,
    ) -> Tensor:
        k = []
        for i, (a_row, c) in enumerate(zip(self._A, self._C)):
            if i == 0:
                x_stage = x
            else:
                x_stage = x + dt * sum(a * ki for a, ki in zip(a_row, k))
            k.append(rhs(x_stage, t + c * dt))

        # Fifth-order solution
        return x + dt * sum(b * ki for b, ki in zip(self._B5, k))

    def integrate(
        self,
        rhs: Callable[[Tensor, Tensor], Tensor],
        x0: Tensor,
        t0: float,
        t1: float,
        atol: float = 1e-6,
        rtol: float = 1e-3,
        max_steps: int = 1000,
    ) -> Tensor:
        """Adaptive-step integration from *t0* to *t1*.

        Uses local error estimation to adjust step size dynamically.
        Useful for stiff or highly nonlinear dynamics where fixed steps
        may be insufficient.
        """
        # Fourth-order coefficients for error estimation
        b4 = [5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0,
              -92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0]

        device = x0.device
        dtype = x0.dtype
        t = torch.tensor(t0, device=device, dtype=dtype)
        t_end = torch.tensor(t1, device=device, dtype=dtype)
        x = x0.clone()
        dt = (t_end - t) / 10.0  # initial step guess

        for _ in range(max_steps):
            if t >= t_end:
                break

            dt = torch.min(dt, t_end - t)

            # Compute stages
            k = []
            for i, (a_row, c) in enumerate(zip(self._A, self._C)):
                if i == 0:
                    x_stage = x
                else:
                    x_stage = x + dt * sum(a * ki for a, ki in zip(a_row, k))
                k.append(rhs(x_stage, t + c * dt))

            # Need one more stage for error estimation
            x_stage = x + dt * sum(b * ki for b, ki in zip(self._B5, k))
            k.append(rhs(x_stage, t + dt))

            # Fifth-order solution
            x5 = x + dt * sum(b * ki for b, ki in zip(self._B5, k[:6]))

            # Fourth-order solution (for error estimate)
            x4 = x + dt * sum(b * ki for b, ki in zip(b4, k))

            # Error estimate
            err = torch.max(torch.abs(x5 - x4)).item()
            tol = atol + rtol * torch.max(torch.abs(x5)).item()

            if err <= tol:
                x = x5
                t = t + dt

            # Adapt step size
            if err > 0:
                dt = 0.9 * dt * (tol / err) ** 0.2
            else:
                dt = 2.0 * dt

            dt = torch.clamp(dt, min=1e-10)

        return x


def get_solver(name: str) -> ODESolver:
    """Factory function to get a solver by name.

    Parameters
    ----------
    name : str
        One of ``"euler"``, ``"rk4"``, ``"dopri5"``.
    """
    solvers = {
        "euler": EulerSolver,
        "rk4": RK4Solver,
        "dopri5": DOPRI5Solver,
    }
    if name not in solvers:
        raise ValueError(
            f"Unknown solver '{name}'. Choose from {list(solvers.keys())}."
        )
    return solvers[name]()
