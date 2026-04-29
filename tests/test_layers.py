"""Tests for high-level API layers."""

import pytest
import torch
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchliquid import NCPCFC, LiquidLayer, LiquidLSTM, CfCCell, LiquidRNN


class TestNCPCFC:
    def test_basic_forward(self):
        layer = NCPCFC(input_size=16, hidden_size=32, output_size=4)
        x = torch.randn(4, 20, 16)
        out, h = layer(x)
        assert out.shape == (4, 20, 4)

    def test_fully_connected(self):
        layer = NCPCFC(input_size=16, hidden_size=32, wiring="fully")
        x = torch.randn(4, 20, 16)
        out, h = layer(x)
        assert out.shape == (4, 20, 32)

    def test_with_hidden_state(self):
        layer = NCPCFC(input_size=16, hidden_size=32, wiring="fully")
        x = torch.randn(4, 10, 16)
        h0 = torch.zeros(4, 32)
        out, h = layer(x, hx=h0)
        assert out.shape == (4, 10, 32)
        assert h.shape == (4, 32)

    def test_with_timespans(self):
        layer = NCPCFC(input_size=16, hidden_size=32, wiring="fully")
        x = torch.randn(4, 10, 16)
        ts = torch.ones(4, 10, 1) * 0.5
        out, h = layer(x, timespans=ts)
        assert out.shape == (4, 10, 32)

    def test_gradient_flow(self):
        layer = NCPCFC(input_size=8, hidden_size=16, wiring="fully")
        x = torch.randn(2, 5, 8, requires_grad=True)
        out, h = layer(x)
        out.sum().backward()
        assert x.grad is not None

    def test_return_sequences_false(self):
        layer = NCPCFC(input_size=8, hidden_size=16,
                       wiring="fully", return_sequences=False)
        x = torch.randn(4, 10, 8)
        out, h = layer(x)
        assert out.shape == (4, 1, 16)


class TestLiquidLayer:
    def test_cfc(self):
        layer = LiquidLayer(input_size=8, hidden_size=16, cell_type="cfc")
        x = torch.randn(2, 10, 8)
        out, h = layer(x)
        assert out.shape == (2, 10, 16)

    def test_ltc(self):
        layer = LiquidLayer(input_size=8, hidden_size=16,
                            cell_type="ltc", solver_steps=2)
        x = torch.randn(2, 5, 8)
        out, h = layer(x)
        assert out.shape == (2, 5, 16)

    def test_lrc(self):
        layer = LiquidLayer(input_size=8, hidden_size=16,
                            cell_type="lrc", solver_steps=1)
        x = torch.randn(2, 5, 8)
        out, h = layer(x)
        assert out.shape == (2, 5, 16)

    def test_ncp_wiring(self):
        layer = LiquidLayer(input_size=8, hidden_size=28,
                            cell_type="cfc", wiring="ncp", output_size=4)
        x = torch.randn(2, 10, 8)
        out, h = layer(x)
        assert out.shape == (2, 10, 4)

    def test_invalid_cell_type(self):
        with pytest.raises(ValueError):
            LiquidLayer(input_size=8, hidden_size=16, cell_type="invalid")


class TestLiquidLSTM:
    def test_drop_in_replacement(self):
        """LiquidLSTM matches torch.nn.LSTM interface."""
        model = LiquidLSTM(input_size=16, hidden_size=32,
                           num_layers=2, batch_first=True)
        x = torch.randn(4, 10, 16)
        output, (h_n, c_n) = model(x)
        assert output.shape == (4, 10, 32)
        assert h_n.shape == (2, 4, 32)
        assert c_n.shape == (2, 4, 32)

    def test_single_layer(self):
        model = LiquidLSTM(input_size=8, hidden_size=16, num_layers=1)
        x = torch.randn(2, 5, 8)
        output, (h_n, c_n) = model(x)
        assert output.shape == (2, 5, 16)


class TestLiquidRNN:
    def test_wraps_cell(self):
        cell = CfCCell(input_size=10, hidden_size=20)
        rnn = LiquidRNN(cell, return_sequences=True, batch_first=True)
        x = torch.randn(4, 15, 10)
        out, h = rnn(x)
        assert out.shape == (4, 15, 20)
        assert h.shape == (4, 20)

    def test_single_step_input(self):
        """2D input (batch, features) should work."""
        cell = CfCCell(input_size=10, hidden_size=20)
        rnn = LiquidRNN(cell)
        x = torch.randn(4, 10)  # no seq dim
        out, h = rnn(x)
        assert out.shape == (4, 1, 20)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
