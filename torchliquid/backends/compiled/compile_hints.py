"""torch.compile hints for Tier 2 acceleration.

Provides compile-friendly rewrites of core liquid operations.
When wrapped with torch.compile, PyTorch's Inductor backend
automatically fuses elementwise ops and optimizes memory access.
"""

from __future__ import annotations

import torch
from torch import Tensor


def cfc_step_compilable(h_prev: Tensor, f: Tensor, g: Tensor, tau: Tensor) -> Tensor:
    """CfC step written for torch.compile fusion.

    Avoids in-place ops and Python control flow to maximize
    compiler optimization.
    """
    sig = torch.sigmoid(torch.neg(f * tau))
    one_minus_sig = torch.sub(torch.ones_like(sig), sig)
    return torch.add(torch.mul(sig, g), torch.mul(one_minus_sig, h_prev))


def ltc_euler_step_compilable(
    hx: Tensor,
    inv_tau: Tensor,
    nn_act: Tensor,
    bias_A: Tensor,
    sensory: Tensor,
    dt: Tensor,
) -> Tensor:
    """LTC Euler step written for torch.compile fusion."""
    dxdt = -inv_tau * hx + nn_act * bias_A + sensory
    return hx + dt * dxdt


# Compiled versions — created lazily
_compiled_cfc_step = None
_compiled_ltc_step = None


def get_compiled_cfc_step():
    """Get the torch.compile'd CfC step function."""
    global _compiled_cfc_step
    if _compiled_cfc_step is None:
        if hasattr(torch, "compile"):
            _compiled_cfc_step = torch.compile(
                cfc_step_compilable,
                mode="reduce-overhead",
                dynamic=False,
            )
        else:
            _compiled_cfc_step = cfc_step_compilable
    return _compiled_cfc_step


def get_compiled_ltc_step():
    """Get the torch.compile'd LTC step function."""
    global _compiled_ltc_step
    if _compiled_ltc_step is None:
        if hasattr(torch, "compile"):
            _compiled_ltc_step = torch.compile(
                ltc_euler_step_compilable,
                mode="reduce-overhead",
                dynamic=False,
            )
        else:
            _compiled_ltc_step = ltc_euler_step_compilable
    return _compiled_ltc_step
