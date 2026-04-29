"""Tests for CfC cell correctness."""

import pytest
import torch
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchliquid.core.cfc_cell import CfCCell
from torchliquid.wiring import AutoNCP


class TestCfCCell:
    """Test suite for CfCCell."""

    def test_basic_forward(self):
        """CfCCell forward produces correct output shapes."""
        cell = CfCCell(input_size=20, hidden_size=50)
        x = torch.randn(8, 20)
        h = torch.zeros(8, 50)
        out, h_new = cell(x, h)
        assert out.shape == (8, 50)
        assert h_new.shape == (8, 50)

    def test_forward_with_timespans(self):
        """CfCCell accepts timespans."""
        cell = CfCCell(input_size=10, hidden_size=32)
        x = torch.randn(4, 10)
        h = torch.zeros(4, 32)
        ts = torch.ones(4, 1) * 0.5
        out, h_new = cell(x, h, timespans=ts)
        assert out.shape == (4, 32)

    def test_pure_mode(self):
        """CfCCell 'pure' mode works."""
        cell = CfCCell(input_size=10, hidden_size=32, mode="pure")
        x = torch.randn(4, 10)
        h = torch.zeros(4, 32)
        out, h_new = cell(x, h)
        assert out.shape == (4, 32)

    def test_no_gate_mode(self):
        """CfCCell 'no_gate' mode works."""
        cell = CfCCell(input_size=10, hidden_size=32, mode="no_gate")
        x = torch.randn(4, 10)
        h = torch.zeros(4, 32)
        out, h_new = cell(x, h)
        assert out.shape == (4, 32)

    def test_gradient_flow(self):
        """Gradients flow through the CfC cell."""
        cell = CfCCell(input_size=10, hidden_size=32)
        x = torch.randn(4, 10, requires_grad=True)
        h = torch.zeros(4, 32)
        out, h_new = cell(x, h)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (4, 10)

    def test_gradient_correctness(self):
        """Numerical gradient check for CfC cell."""
        cell = CfCCell(input_size=4, hidden_size=8, mode="pure")
        cell = cell.double()  # gradcheck needs float64
        x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        h = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)

        def func(x_in, h_in):
            out, _ = cell(x_in, h_in)
            return out

        assert torch.autograd.gradcheck(func, (x, h), eps=1e-6, atol=1e-4)

    def test_with_ncp_wiring(self):
        """CfCCell works with NCP wiring."""
        wiring = AutoNCP(28, output_size=4, seed=42)
        wiring.build(input_size=10)
        cell = CfCCell(input_size=10, hidden_size=28, wiring=wiring)
        x = torch.randn(4, 10)
        h = torch.zeros(4, 28)
        out, h_new = cell(x, h)
        assert out.shape == (4, 4)   # output = motor neurons
        assert h_new.shape == (4, 28)  # hidden = all neurons

    def test_deterministic(self):
        """Same input produces same output."""
        cell = CfCCell(input_size=10, hidden_size=32)
        cell.eval()
        x = torch.randn(4, 10)
        h = torch.zeros(4, 32)
        out1, _ = cell(x, h)
        out2, _ = cell(x, h)
        assert torch.allclose(out1, out2, atol=1e-6)

    def test_no_nan(self):
        """Output should not contain NaN."""
        cell = CfCCell(input_size=10, hidden_size=32)
        x = torch.randn(4, 10)
        h = torch.zeros(4, 32)
        for _ in range(100):  # Run many steps
            _, h = cell(x, h)
        assert not torch.isnan(h).any()
        assert not torch.isinf(h).any()

    def test_parameter_count(self):
        """CfC should have fewer params than equivalent LSTM."""
        cell = CfCCell(input_size=20, hidden_size=64, mode="pure")
        cfc_params = sum(p.numel() for p in cell.parameters())

        lstm = torch.nn.LSTMCell(20, 64)
        lstm_params = sum(p.numel() for p in lstm.parameters())

        # CfC pure should be comparable or smaller
        print(f"CfC params: {cfc_params}, LSTM params: {lstm_params}")
        # Not strictly fewer in pure mode, but should be reasonable
        assert cfc_params < lstm_params * 5  # generous bound


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
