"""Fused CfC forward/backward Triton kernels.

Fuses the closed-form update step into a single GPU kernel,
eliminating intermediate memory allocations:

    σ = sigmoid(-f · τ)
    h_next = σ · g + (1 - σ) · h_prev

Without fusion, this requires 3 separate kernel launches and
2 intermediate tensors. The fused kernel does it in one pass.

Works on NVIDIA (standard Triton) and Intel XPU (Intel Triton backend).
"""

from __future__ import annotations

import torch
from torch import Tensor

# ── Triton kernels (guarded import) ─────────────────────────────────

_TRITON_AVAILABLE = False

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 128}, num_warps=4),
            triton.Config({"BLOCK": 256}, num_warps=4),
            triton.Config({"BLOCK": 512}, num_warps=8),
            triton.Config({"BLOCK": 1024}, num_warps=8),
        ],
        key=["N"],
    )
    @triton.jit
    def _cfc_fused_fwd_kernel(
        h_prev_ptr,
        f_ptr,
        g_ptr,
        tau_ptr,
        h_next_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        """Fused CfC forward kernel.

        h_next = σ(-f·τ) · g + (1 - σ(-f·τ)) · h_prev

        Each program handles BLOCK elements.
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        h_prev = tl.load(h_prev_ptr + offs, mask=mask, other=0.0)
        f = tl.load(f_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        tau = tl.load(tau_ptr + offs, mask=mask, other=1.0)

        # Fused: sigmoid + interpolation
        sig = tl.sigmoid(-f * tau)
        h_next = sig * g + (1.0 - sig) * h_prev

        tl.store(h_next_ptr + offs, h_next, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK": 128}, num_warps=4),
            triton.Config({"BLOCK": 256}, num_warps=4),
            triton.Config({"BLOCK": 512}, num_warps=8),
        ],
        key=["N"],
    )
    @triton.jit
    def _cfc_fused_bwd_kernel(
        grad_out_ptr,
        h_prev_ptr,
        f_ptr,
        g_ptr,
        tau_ptr,
        grad_h_prev_ptr,
        grad_f_ptr,
        grad_g_ptr,
        grad_tau_ptr,
        N,
        BLOCK: tl.constexpr,
    ):
        """Fused CfC backward kernel.

        Given grad_output (dL/dh_next), computes:
            dL/dh_prev = grad_out · (1 - σ)
            dL/dg      = grad_out · σ
            dL/df      = grad_out · (g - h_prev) · σ · (1-σ) · (-τ)
            dL/dτ      = grad_out · (g - h_prev) · σ · (1-σ) · (-f)
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        grad_out = tl.load(grad_out_ptr + offs, mask=mask, other=0.0)
        h_prev = tl.load(h_prev_ptr + offs, mask=mask, other=0.0)
        f = tl.load(f_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        tau = tl.load(tau_ptr + offs, mask=mask, other=1.0)

        sig = tl.sigmoid(-f * tau)
        sig_deriv = sig * (1.0 - sig)  # σ'(z) = σ(z)(1-σ(z))
        diff = g - h_prev

        # Gradients
        d_h_prev = grad_out * (1.0 - sig)
        d_g = grad_out * sig
        d_f = grad_out * diff * sig_deriv * (-tau)
        d_tau = grad_out * diff * sig_deriv * (-f)

        tl.store(grad_h_prev_ptr + offs, d_h_prev, mask=mask)
        tl.store(grad_f_ptr + offs, d_f, mask=mask)
        tl.store(grad_g_ptr + offs, d_g, mask=mask)
        tl.store(grad_tau_ptr + offs, d_tau, mask=mask)

except ImportError:
    pass


# ── PyTorch Autograd Function ───────────────────────────────────────

class _FusedCfCFunction(torch.autograd.Function):
    """Custom autograd function for fused CfC with Triton kernels."""

    @staticmethod
    def forward(ctx, h_prev: Tensor, f: Tensor, g: Tensor, tau: Tensor) -> Tensor:
        ctx.save_for_backward(h_prev, f, g, tau)
        N = h_prev.numel()
        h_next = torch.empty_like(h_prev)

        grid = lambda meta: (triton.cdiv(N, meta["BLOCK"]),)
        _cfc_fused_fwd_kernel[grid](
            h_prev, f, g, tau, h_next, N
        )
        return h_next

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        h_prev, f, g, tau = ctx.saved_tensors
        N = h_prev.numel()

        grad_h_prev = torch.empty_like(h_prev)
        grad_f = torch.empty_like(f)
        grad_g = torch.empty_like(g)
        grad_tau = torch.empty_like(tau)

        grid = lambda meta: (triton.cdiv(N, meta["BLOCK"]),)
        _cfc_fused_bwd_kernel[grid](
            grad_output, h_prev, f, g, tau,
            grad_h_prev, grad_f, grad_g, grad_tau, N,
        )
        return grad_h_prev, grad_f, grad_g, grad_tau


# ── Public API ──────────────────────────────────────────────────────

def triton_cfc_step(
    h_prev: Tensor,
    f: Tensor,
    g: Tensor,
    tau: Tensor,
) -> Tensor:
    """Fused CfC step using Triton kernels.

    Falls back to pure PyTorch if Triton is not available.
    """
    if not _TRITON_AVAILABLE:
        sigma = torch.sigmoid(-f * tau)
        return sigma * g + (1.0 - sigma) * h_prev

    return _FusedCfCFunction.apply(h_prev, f, g, tau)


def is_available() -> bool:
    """Check if Triton CfC kernels are available."""
    return _TRITON_AVAILABLE
