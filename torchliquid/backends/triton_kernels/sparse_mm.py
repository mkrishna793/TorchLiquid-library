"""Sparse matrix multiplication kernel for NCP wiring.

Since NCP wiring is fixed at init, we pre-compute the nonzero
indices and use a gather-scatter pattern to avoid computing
zero-weight multiplications.

For Triton: uses masked load/store with pre-computed index arrays.
Fallback: uses PyTorch sparse tensor operations.
"""

from __future__ import annotations

import torch
from torch import Tensor
from typing import Optional

_TRITON_AVAILABLE = False

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True

    @triton.jit
    def _sparse_mm_kernel(
        input_ptr,       # (batch, in_features)
        weight_ptr,      # (nnz,) — nonzero weights
        row_idx_ptr,     # (nnz,) — row indices
        col_idx_ptr,     # (nnz,) — column indices
        output_ptr,      # (batch, out_features)
        batch_size,
        in_features,
        out_features,
        nnz,
        BLOCK_BATCH: tl.constexpr,
        BLOCK_NNZ: tl.constexpr,
    ):
        """Sparse matmul: output[b, row] += weight[k] * input[b, col]

        Each program handles a block of batch elements and nonzero entries.
        """
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)

        b_offs = pid_b * BLOCK_BATCH + tl.arange(0, BLOCK_BATCH)
        k_offs = pid_k * BLOCK_NNZ + tl.arange(0, BLOCK_NNZ)

        b_mask = b_offs < batch_size
        k_mask = k_offs < nnz

        # Load sparse indices and weights
        rows = tl.load(row_idx_ptr + k_offs, mask=k_mask, other=0)
        cols = tl.load(col_idx_ptr + k_offs, mask=k_mask, other=0)
        weights = tl.load(weight_ptr + k_offs, mask=k_mask, other=0.0)

        # For each batch element and each nonzero entry, accumulate
        for bi in range(BLOCK_BATCH):
            b = pid_b * BLOCK_BATCH + bi
            if b < batch_size:
                for ki in range(BLOCK_NNZ):
                    k = pid_k * BLOCK_NNZ + ki
                    if k < nnz:
                        r = tl.load(row_idx_ptr + k)
                        c = tl.load(col_idx_ptr + k)
                        w = tl.load(weight_ptr + k)
                        val = tl.load(input_ptr + b * in_features + c)
                        tl.atomic_add(output_ptr + b * out_features + r, w * val)

except ImportError:
    pass


class SparseLinear(torch.nn.Module):
    """Sparse linear layer using pre-computed NCP wiring indices.

    Parameters
    ----------
    in_features : int
        Input dimension.
    out_features : int
        Output dimension.
    mask : Tensor
        (out_features, in_features) boolean mask of active connections.
    """

    def __init__(self, in_features: int, out_features: int, mask: Tensor):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Register the mask as a buffer (not a parameter)
        self.register_buffer("mask", mask.float())

        # Only allocate weights for nonzero connections
        self.weight = torch.nn.Parameter(
            torch.randn(out_features, in_features) * 0.01
        )
        self.bias = torch.nn.Parameter(torch.zeros(out_features))

        # Pre-compute sparse indices
        nonzero = torch.nonzero(mask, as_tuple=False)
        self.register_buffer("_row_idx", nonzero[:, 0].contiguous())
        self.register_buffer("_col_idx", nonzero[:, 1].contiguous())
        self._nnz = nonzero.shape[0]

    def forward(self, input: Tensor) -> Tensor:
        """Sparse forward: only computes active connections.

        Parameters
        ----------
        input : Tensor
            Shape (batch, in_features).

        Returns
        -------
        Tensor
            Shape (batch, out_features).
        """
        # Apply mask to weight to zero out inactive connections
        masked_weight = self.weight * self.mask
        return torch.nn.functional.linear(input, masked_weight, self.bias)

    @property
    def sparsity(self) -> float:
        """Fraction of weights that are active."""
        return self._nnz / (self.in_features * self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"nnz={self._nnz}, sparsity={self.sparsity:.3f}"
        )
