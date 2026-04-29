"""Automatic NCP wiring builder.

Convenience class that auto-partitions neurons into the four NCP layers
based on simple heuristics, so users don't need to manually specify
inter/command/motor counts.
"""

from __future__ import annotations

from typing import Optional

from torchliquid.wiring.ncp_wiring import NCPWiring


class AutoNCP(NCPWiring):
    """Automatic NCP wiring — just specify total neurons and output size.

    Heuristic layer partitioning:
    - Motor:   output_size neurons
    - Command: 40% of remaining
    - Inter:   60% of remaining

    Parameters
    ----------
    units : int
        Total number of neurons in the network.
    output_size : int
        Number of output (motor) neurons.
    sensory_fanout : int
        Connections per input to inter neurons.
    inter_fanout : int
        Connections per inter to command neurons.
    command_fanout : int
        Connections per command to motor neurons.
    recurrence_probability : float
        Probability of within-layer recurrent connections.
    seed : int, optional
        Random seed for reproducible wiring.

    Example
    -------
    >>> wiring = AutoNCP(28, 4)    # 28 neurons, 4 outputs
    >>> wiring.build(input_size=20)
    >>> print(wiring.summary())
    Wiring: AutoNCP
      Total neurons:  28
      Output neurons: 4
      Connections:    ~120
      Sparsity:       ~0.15
      Sensory:  20 neurons
      Inter:    14 neurons
      Command:  10 neurons
      Motor:    4 neurons
    """

    def __init__(
        self,
        units: int,
        output_size: int,
        sensory_fanout: int = 4,
        inter_fanout: int = 4,
        command_fanout: int = 4,
        recurrence_probability: float = 0.1,
        seed: Optional[int] = None,
    ):
        if output_size >= units:
            raise ValueError(
                f"output_size ({output_size}) must be less than "
                f"total units ({units})."
            )

        motor = output_size
        remaining = units - motor

        # Heuristic: 60% inter, 40% command
        inter = max(1, int(0.6 * remaining))
        command = max(1, remaining - inter)

        super().__init__(
            inter_neurons=inter,
            command_neurons=command,
            motor_neurons=motor,
            sensory_fanout=min(sensory_fanout, inter),
            inter_fanout=min(inter_fanout, command),
            command_fanout=min(command_fanout, motor),
            recurrence_probability=recurrence_probability,
            seed=seed,
        )
