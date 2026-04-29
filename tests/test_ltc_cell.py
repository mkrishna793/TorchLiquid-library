"""Tests for LTC cell and ODE solvers."""

import pytest
import torch
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchliquid.core.ltc_cell import LTCCell
from torchliquid.core.lrc_cell import LRCCell
from torchliquid.core.ode_solver import EulerSolver, RK4Solver, DOPRI5Solver


class TestODESolvers:
    """Test ODE solver correctness against analytical solutions."""

    def test_euler_exponential_decay(self):
        """Euler solver approximates exp(-t) with small dt."""
        def rhs(x, t):
            return -x
        solver = EulerSolver()
        x = torch.tensor([[1.0]])
        t = torch.tensor(0.0)
        dt = torch.tensor(0.001)
        for _ in range(1000):  # integrate to t=1
            x = solver.step(rhs, x, t, dt)
            t = t + dt
        expected = torch.exp(torch.tensor(-1.0))
        assert abs(x.item() - expected.item()) < 0.01

    def test_rk4_exponential_decay(self):
        """RK4 should be much more accurate than Euler."""
        def rhs(x, t):
            return -x
        solver = RK4Solver()
        x = torch.tensor([[1.0]])
        t = torch.tensor(0.0)
        dt = torch.tensor(0.01)
        for _ in range(100):
            x = solver.step(rhs, x, t, dt)
            t = t + dt
        expected = torch.exp(torch.tensor(-1.0))
        assert abs(x.item() - expected.item()) < 1e-6

    def test_dopri5_exponential_decay(self):
        """DOPRI5 should match RK4 accuracy."""
        def rhs(x, t):
            return -x
        solver = DOPRI5Solver()
        x = torch.tensor([[1.0]])
        t = torch.tensor(0.0)
        dt = torch.tensor(0.01)
        for _ in range(100):
            x = solver.step(rhs, x, t, dt)
            t = t + dt
        expected = torch.exp(torch.tensor(-1.0))
        assert abs(x.item() - expected.item()) < 1e-5


class TestLTCCell:
    def test_basic_forward(self):
        cell = LTCCell(input_size=10, hidden_size=32)
        x = torch.randn(4, 10)
        h = torch.zeros(4, 32)
        out, h_new = cell(x, h)
        assert out.shape == (4, 32)
        assert h_new.shape == (4, 32)

    def test_different_solvers(self):
        for solver in ["euler", "rk4", "dopri5"]:
            cell = LTCCell(input_size=10, hidden_size=16, ode_solver=solver)
            x = torch.randn(2, 10)
            h = torch.zeros(2, 16)
            out, h_new = cell(x, h)
            assert out.shape == (2, 16), f"Failed for solver={solver}"

    def test_gradient_flow(self):
        cell = LTCCell(input_size=8, hidden_size=16, solver_steps=2)
        x = torch.randn(2, 8, requires_grad=True)
        h = torch.zeros(2, 16)
        out, _ = cell(x, h)
        out.sum().backward()
        assert x.grad is not None

    def test_stability(self):
        """LTC should remain stable over many steps."""
        cell = LTCCell(input_size=4, hidden_size=16, solver_steps=2)
        x = torch.randn(2, 4)
        h = torch.zeros(2, 16)
        for _ in range(200):
            _, h = cell(x, h)
        assert not torch.isnan(h).any()
        assert not torch.isinf(h).any()


class TestLRCCell:
    def test_basic_forward(self):
        cell = LRCCell(input_size=10, hidden_size=32)
        x = torch.randn(4, 10)
        h = torch.zeros(4, 32)
        out, h_new = cell(x, h)
        assert out.shape == (4, 32)

    def test_gradient_flow(self):
        cell = LRCCell(input_size=8, hidden_size=16, solver_steps=1)
        x = torch.randn(2, 8, requires_grad=True)
        h = torch.zeros(2, 16)
        out, _ = cell(x, h)
        out.sum().backward()
        assert x.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
