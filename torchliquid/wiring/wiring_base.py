"""Abstract base class for wiring topologies.

A Wiring object defines a *fixed* sparse connectivity pattern between
neurons. Once built, the pattern does not change during training — only
the weights on existing connections are learned.

The wiring stores:
- ``adjacency_matrix`` — (units × units) boolean mask for recurrent connections
- ``sensory_adjacency`` — (input_size × units) boolean mask for input connections
- Layer membership indices for NCP-style architectures
"""

from __future__ import annotations

import abc
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor


class Wiring(abc.ABC):
    """Abstract base for all wiring topologies.

    Parameters
    ----------
    units : int
        Total number of neurons in the network.
    """

    def __init__(self, units: int):
        self.units = units
        self._output_size: int = units

        # Adjacency matrices — set during build()
        self._adjacency_matrix: Optional[np.ndarray] = None
        self._sensory_adjacency: Optional[np.ndarray] = None

        # Layer indices — set by subclasses
        self._sensory_indices: List[int] = []
        self._inter_indices: List[int] = []
        self._command_indices: List[int] = []
        self._motor_indices: List[int] = []

        # Polarity: +1 (excitatory) or -1 (inhibitory) per connection
        self._polarity: Optional[np.ndarray] = None
        self._sensory_polarity: Optional[np.ndarray] = None

    @property
    def output_size(self) -> int:
        """Number of output (motor) neurons."""
        return self._output_size

    @property
    def motor_indices(self) -> List[int]:
        """Indices of motor neurons in the hidden state vector."""
        return self._motor_indices

    @property
    def adjacency_matrix(self) -> Optional[Tensor]:
        """(units, units) boolean tensor of recurrent connections."""
        if self._adjacency_matrix is None:
            return None
        return torch.tensor(self._adjacency_matrix, dtype=torch.float32)

    @property
    def sensory_adjacency(self) -> Optional[Tensor]:
        """(input_size, units) boolean tensor of input connections."""
        if self._sensory_adjacency is None:
            return None
        return torch.tensor(self._sensory_adjacency, dtype=torch.float32)

    @property
    def num_connections(self) -> int:
        """Total number of active connections (recurrent + sensory)."""
        count = 0
        if self._adjacency_matrix is not None:
            count += int(np.sum(self._adjacency_matrix != 0))
        if self._sensory_adjacency is not None:
            count += int(np.sum(self._sensory_adjacency != 0))
        return count

    @property
    def sparsity_ratio(self) -> float:
        """Fraction of possible connections that are active."""
        if self._adjacency_matrix is None:
            return 1.0
        total = self.units * self.units
        active = int(np.sum(self._adjacency_matrix != 0))
        return active / max(total, 1)

    @abc.abstractmethod
    def build(self, input_size: int) -> "Wiring":
        """Materialise the connectivity pattern.

        Must be called before the wiring can be used with a cell.
        Sets ``_adjacency_matrix`` and ``_sensory_adjacency``.

        Parameters
        ----------
        input_size : int
            Number of input features.

        Returns
        -------
        self
        """
        ...

    def _add_connection(
        self,
        src: int,
        dst: int,
        polarity: int = 1,
        is_sensory: bool = False,
    ):
        """Add a single connection to the adjacency matrix.

        Parameters
        ----------
        src, dst : int
            Source and destination neuron indices.
        polarity : int
            +1 for excitatory, -1 for inhibitory.
        is_sensory : bool
            If True, this is an input→hidden connection.
        """
        if is_sensory:
            assert self._sensory_adjacency is not None
            self._sensory_adjacency[src, dst] = polarity
            if self._sensory_polarity is not None:
                self._sensory_polarity[src, dst] = polarity
        else:
            assert self._adjacency_matrix is not None
            self._adjacency_matrix[src, dst] = polarity
            if self._polarity is not None:
                self._polarity[src, dst] = polarity

    def summary(self) -> str:
        """Human-readable summary of the wiring configuration."""
        lines = [
            f"Wiring: {type(self).__name__}",
            f"  Total neurons:  {self.units}",
            f"  Output neurons: {self.output_size}",
            f"  Connections:    {self.num_connections}",
            f"  Sparsity:       {self.sparsity_ratio:.3f}",
        ]
        if self._sensory_indices:
            lines.append(f"  Sensory:  {len(self._sensory_indices)} neurons")
        if self._inter_indices:
            lines.append(f"  Inter:    {len(self._inter_indices)} neurons")
        if self._command_indices:
            lines.append(f"  Command:  {len(self._command_indices)} neurons")
        if self._motor_indices:
            lines.append(f"  Motor:    {len(self._motor_indices)} neurons")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(units={self.units}, "
            f"output_size={self.output_size}, "
            f"connections={self.num_connections})"
        )
