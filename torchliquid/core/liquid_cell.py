"""Abstract base cell and generic sequence wrapper for Liquid Neural Networks.

LiquidCell  – Abstract base class (like torch.nn.RNNCell).
LiquidRNN   – Sequence wrapper (like torch.nn.RNN wrapping RNNCell).
"""

from __future__ import annotations

import abc
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from torchliquid.utils.checks import (
    validate_hidden_state,
    validate_input,
    validate_timespans,
)


class LiquidCell(nn.Module, abc.ABC):
    """Abstract base for all liquid neural network cells.

    Every cell processes a *single time-step* and returns the updated
    hidden state. For sequence processing, wrap with :class:`LiquidRNN`.

    Subclasses must implement :meth:`forward`.
    """

    def __init__(self, input_size: int, hidden_size: int, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    @abc.abstractmethod
    def forward(
        self,
        input: Tensor,
        hx: Tensor,
        timespans: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Process one time-step.

        Parameters
        ----------
        input : Tensor
            Shape ``(batch, input_size)``.
        hx : Tensor
            Hidden state, shape ``(batch, hidden_size)``.
        timespans : Tensor, optional
            Time delta for this step, shape ``(batch, 1)``.

        Returns
        -------
        output : Tensor
            Cell output, shape ``(batch, hidden_size)`` or
            ``(batch, output_size)`` for wired cells.
        hx_new : Tensor
            Updated hidden state, shape ``(batch, hidden_size)``.
        """
        ...

    def init_hidden(self, batch_size: int) -> Tensor:
        """Create a zero-initialised hidden state on the same device as
        the cell's parameters."""
        p = next(self.parameters())
        return torch.zeros(
            batch_size, self.hidden_size, device=p.device, dtype=p.dtype
        )

    @property
    def state_size(self) -> int:
        """Number of hidden units."""
        return self.hidden_size


class LiquidRNN(nn.Module):
    """Wraps any :class:`LiquidCell` for full-sequence processing.

    Mimics the interface of ``torch.nn.RNN`` / ``torch.nn.LSTM`` so it
    can be used as a drop-in replacement.

    Parameters
    ----------
    cell : LiquidCell
        The cell to iterate over time.
    return_sequences : bool
        If ``True``, return outputs at every time-step.
        If ``False``, return only the last output.
    batch_first : bool
        If ``True``, input shape is ``(batch, seq, features)``.
    bidirectional : bool
        If ``True``, run a second cell in reverse and concatenate.
    """

    def __init__(
        self,
        cell: LiquidCell,
        return_sequences: bool = True,
        batch_first: bool = True,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.cell = cell
        self.return_sequences = return_sequences
        self.batch_first = batch_first
        self.bidirectional = bidirectional

        if bidirectional:
            # Second cell with independent parameters
            self.cell_bwd = type(cell)(
                cell.input_size, cell.hidden_size
            )

    @property
    def input_size(self) -> int:
        return self.cell.input_size

    @property
    def hidden_size(self) -> int:
        return self.cell.hidden_size

    def forward(
        self,
        input: Tensor,
        hx: Optional[Tensor] = None,
        timespans: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Run the cell over an input sequence.

        Parameters
        ----------
        input : Tensor
            Shape ``(batch, seq_len, input_size)`` if *batch_first*.
        hx : Tensor, optional
            Initial hidden state. If ``None``, zeros are used.
        timespans : Tensor, optional
            Per-step time deltas, shape ``(batch, seq_len, 1)``.

        Returns
        -------
        output : Tensor
            If *return_sequences*, shape ``(batch, seq_len, hidden_size)``.
            Otherwise ``(batch, hidden_size)``.
        h_last : Tensor
            Final hidden state, shape ``(batch, hidden_size)``.
        """
        # ── Validate inputs ──────────────────────────────────────────
        input = validate_input(input, self.cell.input_size, self.batch_first)

        if self.batch_first:
            batch_size, seq_len, _ = input.shape
        else:
            seq_len, batch_size, _ = input.shape
            input = input.transpose(0, 1)  # → (batch, seq, feat)

        hx = validate_hidden_state(
            hx, batch_size, self.cell.hidden_size,
            device=input.device, dtype=input.dtype,
        )
        timespans = validate_timespans(
            timespans, batch_size, seq_len,
            device=input.device, dtype=input.dtype,
        )

        # ── Forward pass ─────────────────────────────────────────────
        outputs_fwd = self._run_sequence(
            self.cell, input, hx, timespans
        )

        if self.bidirectional:
            # Reverse the sequence
            input_rev = input.flip(dims=[1])
            ts_rev = timespans.flip(dims=[1])
            hx_bwd = validate_hidden_state(
                None, batch_size, self.cell.hidden_size,
                device=input.device, dtype=input.dtype,
            )
            outputs_bwd = self._run_sequence(
                self.cell_bwd, input_rev, hx_bwd, ts_rev
            )
            # Reverse back and concatenate
            outputs_bwd = outputs_bwd.flip(dims=[1])
            outputs = torch.cat([outputs_fwd, outputs_bwd], dim=-1)
        else:
            outputs = outputs_fwd

        # ── Format output ────────────────────────────────────────────
        if not self.batch_first:
            outputs = outputs.transpose(0, 1)

        h_last = outputs[:, -1, :] if self.batch_first else outputs[-1, :, :]

        if self.return_sequences:
            return outputs, h_last
        else:
            return h_last.unsqueeze(1) if self.batch_first else h_last, h_last

    def _run_sequence(
        self,
        cell: LiquidCell,
        input: Tensor,
        hx: Tensor,
        timespans: Tensor,
    ) -> Tensor:
        """Iterate the cell over the time dimension.

        Parameters
        ----------
        input : Tensor
            Shape ``(batch, seq_len, input_size)``.
        hx : Tensor
            Shape ``(batch, hidden_size)``.
        timespans : Tensor
            Shape ``(batch, seq_len, 1)``.

        Returns
        -------
        Tensor
            Shape ``(batch, seq_len, output_size)``.
        """
        seq_len = input.size(1)
        outputs = []

        for t in range(seq_len):
            x_t = input[:, t, :]          # (batch, input_size)
            ts_t = timespans[:, t, :]     # (batch, 1)
            out_t, hx = cell(x_t, hx, ts_t)
            outputs.append(out_t)

        return torch.stack(outputs, dim=1)  # (batch, seq, output)
