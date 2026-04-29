"""Parallel prefix scan for liquid sequence processing.

The CfC linear recurrence h_t = a_t * h_{t-1} + b_t can be
parallelized using the associative operator:
    (a1, b1) ⊕ (a2, b2) = (a1*a2, a2*b1 + b2)

This reduces O(T) sequential → O(log T) parallel depth.

Pure PyTorch implementation (works on all backends).
Triton version planned for GPU acceleration.
"""

from __future__ import annotations

import torch
from torch import Tensor


def sequential_scan(
    a: Tensor,
    b: Tensor,
    h0: Tensor,
) -> Tensor:
    """Sequential linear recurrence scan (baseline).

    h_t = a_t * h_{t-1} + b_t

    Parameters
    ----------
    a : Tensor (batch, seq_len, hidden)
    b : Tensor (batch, seq_len, hidden)
    h0 : Tensor (batch, hidden)

    Returns
    -------
    Tensor (batch, seq_len, hidden) — all hidden states
    """
    batch, seq_len, hidden = a.shape
    outputs = []
    h = h0

    for t in range(seq_len):
        h = a[:, t, :] * h + b[:, t, :]
        outputs.append(h)

    return torch.stack(outputs, dim=1)


def parallel_scan(
    a: Tensor,
    b: Tensor,
    h0: Tensor,
) -> Tensor:
    """Parallel prefix scan for linear recurrences.

    Uses the Blelloch algorithm in pure PyTorch. On GPU, this
    achieves O(log T) depth through parallel tensor operations.

    Parameters
    ----------
    a : Tensor (batch, seq_len, hidden)
    b : Tensor (batch, seq_len, hidden)
    h0 : Tensor (batch, hidden)

    Returns
    -------
    Tensor (batch, seq_len, hidden)
    """
    batch, seq_len, hidden = a.shape

    # Prepend h0 as the initial element
    # Transform: incorporate h0 into b[0]
    b = b.clone()
    b[:, 0, :] = a[:, 0, :] * h0 + b[:, 0, :]

    # Pad sequence length to next power of 2
    log2_T = max(1, (seq_len - 1).bit_length())
    T_pad = 1 << log2_T

    if T_pad > seq_len:
        pad_a = torch.ones(batch, T_pad - seq_len, hidden,
                           device=a.device, dtype=a.dtype)
        pad_b = torch.zeros(batch, T_pad - seq_len, hidden,
                            device=a.device, dtype=a.dtype)
        a = torch.cat([a, pad_a], dim=1)
        b = torch.cat([b, pad_b], dim=1)

    # ── Up-sweep (reduce) ──────────────────────────────────────
    aa = a.clone()
    bb = b.clone()

    for d in range(log2_T):
        stride = 1 << (d + 1)
        half = 1 << d

        # Indices: pairs at distance 'stride'
        right = torch.arange(stride - 1, T_pad, stride, device=a.device)
        left = right - half

        if len(right) == 0:
            break

        # (a1, b1) ⊕ (a2, b2) = (a1*a2, a2*b1 + b2)
        aa_left = aa[:, left, :]
        bb_left = bb[:, left, :]
        aa_right = aa[:, right, :]
        bb_right = bb[:, right, :]

        aa[:, right, :] = aa_left * aa_right
        bb[:, right, :] = aa_right * bb_left + bb_right

    # ── Down-sweep ─────────────────────────────────────────────
    for d in range(log2_T - 2, -1, -1):
        stride = 1 << (d + 1)
        half = 1 << d

        right = torch.arange(stride + half - 1, T_pad, stride, device=a.device)
        left = right - half

        if len(right) == 0:
            continue

        aa_left = aa[:, left, :]
        bb_left = bb[:, left, :]
        aa_right = aa[:, right, :]
        bb_right = bb[:, right, :]

        aa[:, right, :] = aa_left * aa_right
        bb[:, right, :] = aa_right * bb_left + bb_right

    # Result is in bb
    return bb[:, :seq_len, :]


def liquid_scan(
    a: Tensor,
    b: Tensor,
    h0: Tensor,
    use_parallel: bool = True,
) -> Tensor:
    """Dispatch to sequential or parallel scan.

    Parameters
    ----------
    a : Tensor (batch, seq_len, hidden)
        Multiplicative coefficients: a_t = (1 - σ_t) for CfC
    b : Tensor (batch, seq_len, hidden)
        Additive coefficients: b_t = σ_t · g_t for CfC
    h0 : Tensor (batch, hidden)
        Initial hidden state
    use_parallel : bool
        If True and seq_len > 32, use parallel scan.

    Returns
    -------
    Tensor (batch, seq_len, hidden)
    """
    seq_len = a.size(1)

    if use_parallel and seq_len > 32 and a.is_cuda:
        return parallel_scan(a, b, h0)
    else:
        return sequential_scan(a, b, h0)
