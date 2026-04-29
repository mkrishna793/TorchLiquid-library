"""High-level convenience layers for TorchLiquid.

These classes combine cells + wiring + sequence processing into
single-line usable modules that mirror the ``torch.nn.LSTM`` interface.

Flagship classes
----------------
NCPCFC       – NCP-wired CfC layer (recommended default)
LiquidLayer  – Generic wrapper: pick cell type and wiring at runtime
LiquidLSTM   – Drop-in LSTM replacement using LTC dynamics
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from torchliquid.core.liquid_cell import LiquidCell, LiquidRNN
from torchliquid.core.cfc_cell import CfCCell
from torchliquid.core.ltc_cell import LTCCell
from torchliquid.core.lrc_cell import LRCCell
from torchliquid.wiring import AutoNCP, FullyConnected, NCPWiring, RandomWiring
from torchliquid.wiring.wiring_base import Wiring


def _build_wiring(
    wiring: Union[str, Wiring],
    hidden_size: int,
    output_size: Optional[int],
) -> Optional[Wiring]:
    """Resolve a wiring specification into a Wiring object.

    Parameters
    ----------
    wiring : str or Wiring
        - ``"fully"`` or ``"dense"`` → FullyConnected
        - ``"ncp"``                  → AutoNCP
        - ``"random"``               → RandomWiring
        - ``None``                   → no wiring (fully connected cell)
        - A ``Wiring`` instance      → used directly
    hidden_size : int
        Total number of neurons.
    output_size : int or None
        Number of output neurons (for NCP/random).
    """
    if wiring is None or wiring == "fully" or wiring == "dense":
        return None  # Cells default to fully-connected when wiring=None

    if isinstance(wiring, Wiring):
        return wiring

    out = output_size or hidden_size

    if wiring == "ncp":
        return AutoNCP(units=hidden_size, output_size=out, seed=42)
    elif wiring == "random":
        return RandomWiring(
            units=hidden_size, output_size=out,
            connection_probability=0.3, seed=42,
        )
    else:
        raise ValueError(
            f"Unknown wiring type '{wiring}'. "
            f"Choose from: 'fully', 'ncp', 'random', or pass a Wiring object."
        )


class NCPCFC(nn.Module):
    """NCP-wired CfC layer — the **recommended default** for TorchLiquid.

    Combines the CfC closed-form dynamics with NCP sparse wiring for
    maximum parameter efficiency and interpretability.

    Parameters
    ----------
    input_size : int
        Number of input features.
    hidden_size : int
        Total number of neurons in the liquid network.
    output_size : int, optional
        Number of output (motor) neurons. Defaults to *hidden_size*.
    wiring : str or Wiring
        Wiring topology: ``"ncp"`` (default), ``"fully"``, ``"random"``,
        or a custom ``Wiring`` object.
    mode : str
        CfC cell mode: ``"default"``, ``"pure"``, or ``"no_gate"``.
    backbone_units : int
        Width of backbone MLP layers.
    backbone_layers : int
        Number of backbone MLP layers.
    backbone_dropout : float
        Dropout in backbone.
    return_sequences : bool
        If True, return outputs at every time-step.
    batch_first : bool
        If True, input is (batch, seq, features).
    bidirectional : bool
        If True, process sequence in both directions.

    Example
    -------
    >>> layer = NCPCFC(input_size=64, hidden_size=128, output_size=10)
    >>> x = torch.randn(8, 50, 64)  # (batch, seq, features)
    >>> output, h_last = layer(x)
    >>> output.shape   # (8, 50, 10)
    >>> h_last.shape   # (8, 128)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: Optional[int] = None,
        wiring: Union[str, Wiring] = "ncp",
        mode: Literal["default", "pure", "no_gate"] = "default",
        backbone_units: int = 128,
        backbone_layers: int = 1,
        backbone_dropout: float = 0.0,
        return_sequences: bool = True,
        batch_first: bool = True,
        bidirectional: bool = False,
    ):
        super().__init__()

        # Build wiring
        wiring_obj = _build_wiring(wiring, hidden_size, output_size)
        if wiring_obj is not None:
            wiring_obj.build(input_size)

        # Build CfC cell
        cell = CfCCell(
            input_size=input_size,
            hidden_size=hidden_size,
            mode=mode,
            backbone_units=backbone_units,
            backbone_layers=backbone_layers,
            backbone_dropout=backbone_dropout,
            wiring=wiring_obj,
        )

        # Wrap in sequence processor
        self.rnn = LiquidRNN(
            cell=cell,
            return_sequences=return_sequences,
            batch_first=batch_first,
            bidirectional=bidirectional,
        )

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = cell.output_size

    def forward(
        self,
        input: Tensor,
        hx: Optional[Tensor] = None,
        timespans: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Process an input sequence.

        Parameters
        ----------
        input : Tensor
            Shape ``(batch, seq_len, input_size)``.
        hx : Tensor, optional
            Initial hidden state, shape ``(batch, hidden_size)``.
        timespans : Tensor, optional
            Per-step time deltas, shape ``(batch, seq_len, 1)``.

        Returns
        -------
        output : Tensor
            Sequence of outputs.
        h_last : Tensor
            Final hidden state.
        """
        return self.rnn(input, hx, timespans)


class LiquidLayer(nn.Module):
    """Generic liquid layer — configure cell type and wiring at runtime.

    Parameters
    ----------
    input_size : int
        Number of input features.
    hidden_size : int
        Number of hidden units.
    cell_type : str
        Cell type: ``"cfc"`` (default), ``"ltc"``, ``"lrc"``.
    wiring : str or Wiring
        Wiring: ``"fully"`` (default), ``"ncp"``, ``"random"``.
    output_size : int, optional
        For NCP wiring — number of motor neurons.
    ode_solver : str
        For LTC/LRC: ``"euler"``, ``"rk4"``, ``"dopri5"``.
    solver_steps : int
        For LTC/LRC: number of ODE steps per time-step.
    return_sequences : bool
        Return outputs at every step.
    batch_first : bool
        Batch-first input layout.
    bidirectional : bool
        Bidirectional processing.
    **cell_kwargs
        Additional keyword arguments passed to the cell constructor.

    Example
    -------
    >>> layer = LiquidLayer(
    ...     input_size=32, hidden_size=64,
    ...     cell_type="ltc", wiring="ncp", output_size=8,
    ...     ode_solver="rk4", solver_steps=4,
    ... )
    >>> x = torch.randn(4, 100, 32)
    >>> output, h = layer(x)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        cell_type: Literal["cfc", "ltc", "lrc"] = "cfc",
        wiring: Union[str, Wiring, None] = "fully",
        output_size: Optional[int] = None,
        ode_solver: str = "euler",
        solver_steps: int = 6,
        return_sequences: bool = True,
        batch_first: bool = True,
        bidirectional: bool = False,
        **cell_kwargs,
    ):
        super().__init__()

        # Build wiring
        wiring_obj = _build_wiring(wiring, hidden_size, output_size)
        if wiring_obj is not None:
            wiring_obj.build(input_size)

        # Build cell
        if cell_type == "cfc":
            cell = CfCCell(
                input_size=input_size,
                hidden_size=hidden_size,
                wiring=wiring_obj,
                **cell_kwargs,
            )
        elif cell_type == "ltc":
            cell = LTCCell(
                input_size=input_size,
                hidden_size=hidden_size,
                ode_solver=ode_solver,
                solver_steps=solver_steps,
                wiring=wiring_obj,
            )
        elif cell_type == "lrc":
            cell = LRCCell(
                input_size=input_size,
                hidden_size=hidden_size,
                ode_solver=ode_solver,
                solver_steps=solver_steps,
                wiring=wiring_obj,
            )
        else:
            raise ValueError(
                f"Unknown cell_type '{cell_type}'. "
                f"Choose from: 'cfc', 'ltc', 'lrc'."
            )

        self.rnn = LiquidRNN(
            cell=cell,
            return_sequences=return_sequences,
            batch_first=batch_first,
            bidirectional=bidirectional,
        )

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = cell.output_size

    def forward(
        self,
        input: Tensor,
        hx: Optional[Tensor] = None,
        timespans: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        return self.rnn(input, hx, timespans)


class LiquidLSTM(nn.Module):
    """Drop-in LSTM replacement using LTC dynamics.

    Matches the ``torch.nn.LSTM`` interface so you can swap it into
    existing code with minimal changes.

    Parameters
    ----------
    input_size : int
        Input feature dimension.
    hidden_size : int
        Hidden state dimension.
    num_layers : int
        Number of stacked liquid layers.
    dropout : float
        Dropout between layers (if num_layers > 1).
    batch_first : bool
        Batch-first input layout.
    bidirectional : bool
        Bidirectional processing.

    Example
    -------
    >>> # Replace torch.nn.LSTM with LiquidLSTM
    >>> # Before: lstm = nn.LSTM(64, 128, num_layers=2, batch_first=True)
    >>> lstm = LiquidLSTM(64, 128, num_layers=2, batch_first=True)
    >>> x = torch.randn(8, 50, 64)
    >>> output, (h_n, c_n) = lstm(x)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        batch_first: bool = True,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bidirectional = bidirectional

        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for i in range(num_layers):
            in_sz = input_size if i == 0 else hidden_size * (2 if bidirectional else 1)
            layer = LiquidLayer(
                input_size=in_sz,
                hidden_size=hidden_size,
                cell_type="cfc",
                wiring="fully",
                return_sequences=True,
                batch_first=batch_first,
                bidirectional=bidirectional if i == 0 else False,
            )
            self.layers.append(layer)

            if dropout > 0 and i < num_layers - 1:
                self.dropouts.append(nn.Dropout(dropout))
            else:
                self.dropouts.append(nn.Identity())

    def forward(
        self,
        input: Tensor,
        hx: Optional[Tuple[Tensor, Tensor]] = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """Forward pass matching torch.nn.LSTM interface.

        Returns
        -------
        output : Tensor
            Shape ``(batch, seq, hidden * num_directions)``.
        (h_n, c_n) : tuple of Tensor
            Final hidden state and cell state (c_n = h_n for liquid cells).
        """
        x = input
        h_states = []

        for i, (layer, drop) in enumerate(zip(self.layers, self.dropouts)):
            x, h = layer(x)
            h_states.append(h)
            x = drop(x)

        # Stack hidden states: (num_layers, batch, hidden)
        h_n = torch.stack(h_states, dim=0)
        # Liquid cells don't have a separate cell state, duplicate h_n
        c_n = h_n.clone()

        return x, (h_n, c_n)
