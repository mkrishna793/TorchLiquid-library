"""Fully-connected wiring — behaves like a standard RNN.

All neurons are connected to all other neurons and all inputs.
This is equivalent to an LSTM/GRU with no sparsity constraints.
"""

from __future__ import annotations

import numpy as np

from torchliquid.wiring.wiring_base import Wiring


class FullyConnected(Wiring):
    """Dense wiring where every neuron connects to every other neuron.

    Parameters
    ----------
    units : int
        Total number of neurons.
    output_size : int, optional
        Number of output neurons (last *output_size* neurons).
        Defaults to *units* (all neurons are output).
    """

    def __init__(self, units: int, output_size: int | None = None):
        super().__init__(units)
        self._output_size = output_size if output_size is not None else units
        self._motor_indices = list(range(units - self._output_size, units))

    def build(self, input_size: int) -> "FullyConnected":
        """Create fully-connected adjacency matrices."""
        # All-to-all recurrent connections
        self._adjacency_matrix = np.ones((self.units, self.units), dtype=np.float32)

        # All inputs connect to all neurons
        self._sensory_adjacency = np.ones((input_size, self.units), dtype=np.float32)

        # Polarity: all excitatory
        self._polarity = np.ones_like(self._adjacency_matrix)
        self._sensory_polarity = np.ones_like(self._sensory_adjacency)

        return self
