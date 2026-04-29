"""Random sparse wiring (Erdős–Rényi random graph).

Creates a random sparse connectivity pattern where each possible
connection exists with a given probability.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from torchliquid.wiring.wiring_base import Wiring


class RandomWiring(Wiring):
    """Random sparse wiring with configurable density.

    Parameters
    ----------
    units : int
        Total number of neurons.
    output_size : int, optional
        Number of output neurons. Defaults to *units*.
    connection_probability : float
        Probability of each connection existing. 0.0 = empty, 1.0 = dense.
    seed : int, optional
        Random seed for reproducibility.

    Example
    -------
    >>> wiring = RandomWiring(32, output_size=4, connection_probability=0.3)
    >>> wiring.build(input_size=16)
    >>> print(f"Sparsity: {wiring.sparsity_ratio:.2f}")
    """

    def __init__(
        self,
        units: int,
        output_size: int | None = None,
        connection_probability: float = 0.3,
        seed: Optional[int] = None,
    ):
        super().__init__(units)
        self._output_size = output_size if output_size is not None else units
        self._motor_indices = list(range(units - self._output_size, units))
        self.connection_probability = connection_probability
        self.seed = seed

    def build(self, input_size: int) -> "RandomWiring":
        """Generate random adjacency matrices."""
        rng = np.random.default_rng(self.seed)

        # Random recurrent connections
        self._adjacency_matrix = (
            rng.random((self.units, self.units)) < self.connection_probability
        ).astype(np.float32)
        # Remove self-connections
        np.fill_diagonal(self._adjacency_matrix, 0)

        # Random sensory connections
        self._sensory_adjacency = (
            rng.random((input_size, self.units)) < self.connection_probability
        ).astype(np.float32)

        # Random polarity
        self._polarity = np.where(
            self._adjacency_matrix != 0,
            rng.choice([1.0, -1.0], size=self._adjacency_matrix.shape),
            0.0,
        ).astype(np.float32)
        self._sensory_polarity = np.where(
            self._sensory_adjacency != 0,
            rng.choice([1.0, -1.0], size=self._sensory_adjacency.shape),
            0.0,
        ).astype(np.float32)

        # Ensure every output neuron has at least one incoming connection
        for m in self._motor_indices:
            if np.sum(np.abs(self._adjacency_matrix[:, m])) == 0:
                src = rng.integers(0, self.units)
                while src == m:
                    src = rng.integers(0, self.units)
                self._adjacency_matrix[src, m] = 1.0
                self._polarity[src, m] = 1.0

        return self
