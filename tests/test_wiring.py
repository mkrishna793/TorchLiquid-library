"""Tests for wiring topologies."""

import pytest
import torch
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchliquid.wiring import AutoNCP, FullyConnected, NCPWiring, RandomWiring


class TestFullyConnected:
    def test_build(self):
        w = FullyConnected(32, output_size=4)
        w.build(input_size=16)
        assert w.adjacency_matrix.shape == (32, 32)
        assert w.sensory_adjacency.shape == (16, 32)
        assert w.adjacency_matrix.sum() == 32 * 32  # all ones

    def test_motor_indices(self):
        w = FullyConnected(32, output_size=4)
        assert w.motor_indices == [28, 29, 30, 31]


class TestNCPWiring:
    def test_build(self):
        w = NCPWiring(inter_neurons=8, command_neurons=6, motor_neurons=4, seed=42)
        w.build(input_size=10)
        assert w.units == 18
        assert w.output_size == 4
        assert len(w.motor_indices) == 4
        assert w.adjacency_matrix.shape == (18, 18)
        assert w.sensory_adjacency.shape == (10, 18)

    def test_sparsity(self):
        w = NCPWiring(inter_neurons=8, command_neurons=6, motor_neurons=4, seed=42)
        w.build(input_size=10)
        assert w.sparsity_ratio < 1.0  # should be sparse
        assert w.num_connections > 0

    def test_motor_reachable(self):
        """Every motor neuron must have at least one incoming connection."""
        w = NCPWiring(inter_neurons=8, command_neurons=6, motor_neurons=4, seed=42)
        w.build(input_size=10)
        adj = w.adjacency_matrix
        for m in w.motor_indices:
            incoming = adj[:, m].abs().sum()
            assert incoming > 0, f"Motor neuron {m} has no incoming connections"


class TestAutoNCP:
    def test_auto_partition(self):
        w = AutoNCP(28, output_size=4, seed=42)
        w.build(input_size=20)
        assert w.units == 28
        assert w.output_size == 4
        assert w.motor_neurons == 4
        assert w.inter_neurons + w.command_neurons + w.motor_neurons == 28

    def test_summary(self):
        w = AutoNCP(28, output_size=4, seed=42)
        w.build(input_size=20)
        s = w.summary()
        assert "AutoNCP" in s
        assert "28" in s

    def test_invalid_output_size(self):
        with pytest.raises(ValueError):
            AutoNCP(10, output_size=10)  # output_size must be < units


class TestRandomWiring:
    def test_build(self):
        w = RandomWiring(32, output_size=4, connection_probability=0.3, seed=42)
        w.build(input_size=16)
        assert w.adjacency_matrix.shape == (32, 32)
        assert 0 < w.sparsity_ratio < 1.0

    def test_reproducibility(self):
        w1 = RandomWiring(32, output_size=4, seed=42)
        w1.build(input_size=16)
        w2 = RandomWiring(32, output_size=4, seed=42)
        w2.build(input_size=16)
        assert torch.allclose(w1.adjacency_matrix, w2.adjacency_matrix)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
