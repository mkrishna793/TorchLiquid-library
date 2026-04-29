"""Neural Circuit Policy (NCP) wiring topology.

Implements the biologically-inspired 4-layer sparse architecture
from Lechner et al. (Nature Machine Intelligence, 2020).

Topology:
    sensory → inter → command → motor

- Sensory neurons receive input features
- Inter (interneurons) process intermediate representations
- Command neurons make decisions
- Motor neurons produce outputs

The wiring is sparse and fixed — only pre-defined connections exist.
This enables extreme compactness: 19 neurons can drive a car.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from torchliquid.wiring.wiring_base import Wiring


class NCPWiring(Wiring):
    """Four-layer NCP wiring with configurable sparsity.

    Parameters
    ----------
    inter_neurons : int
        Number of interneurons (processing layer).
    command_neurons : int
        Number of command neurons (decision layer).
    motor_neurons : int
        Number of motor neurons (output layer).
    sensory_fanout : int
        How many inter neurons each input connects to.
    inter_fanout : int
        How many command neurons each inter neuron connects to.
    command_fanout : int
        How many motor neurons each command neuron connects to.
    recurrence_probability : float
        Probability of recurrent connections within each layer.
    seed : int, optional
        Random seed for reproducible wiring.

    Example
    -------
    >>> wiring = NCPWiring(
    ...     inter_neurons=8,
    ...     command_neurons=6,
    ...     motor_neurons=4,
    ...     sensory_fanout=4,
    ...     inter_fanout=4,
    ...     command_fanout=4,
    ... )
    >>> wiring.build(input_size=20)
    >>> print(wiring.summary())
    """

    def __init__(
        self,
        inter_neurons: int,
        command_neurons: int,
        motor_neurons: int,
        sensory_fanout: int = 4,
        inter_fanout: int = 4,
        command_fanout: int = 4,
        recurrence_probability: float = 0.1,
        seed: Optional[int] = None,
    ):
        total = inter_neurons + command_neurons + motor_neurons
        super().__init__(total)

        self.inter_neurons = inter_neurons
        self.command_neurons = command_neurons
        self.motor_neurons = motor_neurons
        self.sensory_fanout = sensory_fanout
        self.inter_fanout = inter_fanout
        self.command_fanout = command_fanout
        self.recurrence_probability = recurrence_probability
        self.seed = seed

        self._output_size = motor_neurons

        # Assign layer indices
        idx = 0
        self._inter_indices = list(range(idx, idx + inter_neurons))
        idx += inter_neurons
        self._command_indices = list(range(idx, idx + command_neurons))
        idx += command_neurons
        self._motor_indices = list(range(idx, idx + motor_neurons))

    def build(self, input_size: int) -> "NCPWiring":
        """Materialise the sparse NCP connectivity pattern.

        Creates connections following the 4-layer hierarchy:
        input → inter → command → motor, with optional within-layer
        recurrence.
        """
        rng = np.random.default_rng(self.seed)

        # Initialise adjacency matrices
        self._adjacency_matrix = np.zeros(
            (self.units, self.units), dtype=np.float32
        )
        self._sensory_adjacency = np.zeros(
            (input_size, self.units), dtype=np.float32
        )
        self._polarity = np.zeros_like(self._adjacency_matrix)
        self._sensory_polarity = np.zeros_like(self._sensory_adjacency)

        # Sensory indices: inputs connect to inter neurons
        self._sensory_indices = list(range(input_size))

        # ── Layer 1: Input → Inter ──────────────────────────────────
        for i in range(input_size):
            # Each input connects to 'sensory_fanout' random inter neurons
            fanout = min(self.sensory_fanout, self.inter_neurons)
            targets = rng.choice(
                self._inter_indices, size=fanout, replace=False
            )
            for t in targets:
                polarity = rng.choice([1, -1])
                self._add_connection(i, t, polarity, is_sensory=True)

        # ── Layer 2: Inter → Command ────────────────────────────────
        for src in self._inter_indices:
            fanout = min(self.inter_fanout, self.command_neurons)
            targets = rng.choice(
                self._command_indices, size=fanout, replace=False
            )
            for t in targets:
                polarity = rng.choice([1, -1])
                self._add_connection(src, t, polarity)

        # ── Layer 3: Command → Motor ────────────────────────────────
        for src in self._command_indices:
            fanout = min(self.command_fanout, self.motor_neurons)
            targets = rng.choice(
                self._motor_indices, size=fanout, replace=False
            )
            for t in targets:
                polarity = rng.choice([1, -1])
                self._add_connection(src, t, polarity)

        # ── Recurrent connections within layers ─────────────────────
        for layer_indices in [
            self._inter_indices,
            self._command_indices,
            self._motor_indices,
        ]:
            n = len(layer_indices)
            for i in range(n):
                for j in range(n):
                    if i != j and rng.random() < self.recurrence_probability:
                        src = layer_indices[i]
                        dst = layer_indices[j]
                        polarity = rng.choice([1, -1])
                        self._add_connection(src, dst, polarity)

        # ── Ensure every motor neuron is reachable ──────────────────
        # If a motor neuron has no incoming connections, connect from
        # a random command neuron.
        for m in self._motor_indices:
            if np.sum(np.abs(self._adjacency_matrix[:, m])) == 0:
                src = rng.choice(self._command_indices)
                self._add_connection(src, m, polarity=1)

        return self
