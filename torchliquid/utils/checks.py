"""Input validation utilities for TorchLiquid.

All public-facing modules use these helpers to produce clear error messages
before tensors reach the compute kernels.
"""

from __future__ import annotations

import torch
from torch import Tensor
from typing import Optional, Tuple


def validate_input(
    input: Tensor,
    input_size: int,
    batch_first: bool = True,
) -> Tensor:
    """Validate and normalise a sequence input tensor.

    Parameters
    ----------
    input : Tensor
        Expected shape ``(batch, seq_len, input_size)`` when *batch_first*
        is ``True``, otherwise ``(seq_len, batch, input_size)``.
    input_size : int
        Required last-dimension size.
    batch_first : bool
        Whether the batch dimension comes first.

    Returns
    -------
    Tensor
        The same tensor, guaranteed contiguous.

    Raises
    ------
    ValueError
        If the tensor shape is wrong.
    """
    if input.dim() == 2:
        # Single time-step: (batch, features) → (batch, 1, features)
        input = input.unsqueeze(1 if batch_first else 0)

    if input.dim() != 3:
        raise ValueError(
            f"Expected 2-D or 3-D input tensor, got {input.dim()}-D "
            f"with shape {tuple(input.shape)}."
        )

    feat_dim = input.size(2) if batch_first else input.size(2)
    if feat_dim != input_size:
        raise ValueError(
            f"Expected input feature dimension {input_size}, "
            f"got {feat_dim} (shape={tuple(input.shape)})."
        )

    return input.contiguous()


def validate_hidden_state(
    hx: Optional[Tensor],
    batch_size: int,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Validate or initialise a hidden-state tensor.

    Parameters
    ----------
    hx : Tensor or None
        If ``None``, a zero-initialised tensor is returned.
    batch_size : int
        Required batch dimension.
    hidden_size : int
        Required hidden dimension.
    device, dtype
        Target device and dtype for newly created tensors.

    Returns
    -------
    Tensor
        Shape ``(batch_size, hidden_size)``, contiguous.
    """
    if hx is None:
        return torch.zeros(
            batch_size, hidden_size, device=device, dtype=dtype
        )

    if hx.dim() != 2:
        raise ValueError(
            f"Expected 2-D hidden state (batch, hidden), "
            f"got {hx.dim()}-D with shape {tuple(hx.shape)}."
        )
    if hx.size(0) != batch_size:
        raise ValueError(
            f"Hidden state batch size {hx.size(0)} does not match "
            f"input batch size {batch_size}."
        )
    if hx.size(1) != hidden_size:
        raise ValueError(
            f"Hidden state size {hx.size(1)} does not match "
            f"configured hidden_size {hidden_size}."
        )
    return hx.contiguous()


def validate_timespans(
    timespans: Optional[Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    default_value: float = 1.0,
) -> Tensor:
    """Validate or create a timespans tensor.

    Parameters
    ----------
    timespans : Tensor or None
        Per-step time deltas. Shape ``(batch, seq_len, 1)`` or ``(batch, seq_len)``.
        If ``None``, returns a tensor filled with *default_value*.
    default_value : float
        Used when *timespans* is ``None``.

    Returns
    -------
    Tensor
        Shape ``(batch, seq_len, 1)``.
    """
    if timespans is None:
        return torch.full(
            (batch_size, seq_len, 1),
            default_value,
            device=device,
            dtype=dtype,
        )

    if timespans.dim() == 2:
        timespans = timespans.unsqueeze(-1)

    if timespans.dim() != 3:
        raise ValueError(
            f"Expected timespans of shape (batch, seq_len, 1), "
            f"got {tuple(timespans.shape)}."
        )
    return timespans.contiguous()
