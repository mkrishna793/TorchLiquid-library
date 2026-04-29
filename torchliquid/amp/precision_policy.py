"""Per-component mixed precision policy for liquid networks.

Liquid networks have components with different precision sensitivities:
- Time constants (τ): MUST stay FP32 — small values, precision-critical
- Gate networks (f, g): FP16/BF16 OK — standard MLP operations
- Hidden states (h): FP16 with loss scaling — large tensors, memory win
- ODE solver intermediates: FP32 — numerical stability required

This module provides utilities to enforce these policies automatically.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class LiquidPrecisionPolicy:
    """Precision policy for liquid network components.

    Attributes
    ----------
    tau_dtype : torch.dtype
        Dtype for time constants. Always FP32 recommended.
    gate_dtype : torch.dtype
        Dtype for gate networks (f, g MLPs).
    hidden_dtype : torch.dtype
        Dtype for hidden state tensors.
    solver_dtype : torch.dtype
        Dtype for ODE solver intermediates.
    enabled : bool
        Whether AMP is enabled at all.
    """

    tau_dtype: torch.dtype = torch.float32
    gate_dtype: torch.dtype = torch.float32
    hidden_dtype: torch.dtype = torch.float32
    solver_dtype: torch.dtype = torch.float32
    enabled: bool = False

    @classmethod
    def fp16(cls) -> "LiquidPrecisionPolicy":
        """FP16 mixed precision (NVIDIA GPUs)."""
        return cls(
            tau_dtype=torch.float32,      # Always FP32
            gate_dtype=torch.float16,
            hidden_dtype=torch.float16,
            solver_dtype=torch.float32,   # Always FP32
            enabled=True,
        )

    @classmethod
    def bf16(cls) -> "LiquidPrecisionPolicy":
        """BF16 mixed precision (Ampere+ NVIDIA, Intel)."""
        return cls(
            tau_dtype=torch.float32,
            gate_dtype=torch.bfloat16,
            hidden_dtype=torch.bfloat16,
            solver_dtype=torch.float32,
            enabled=True,
        )

    @classmethod
    def fp32(cls) -> "LiquidPrecisionPolicy":
        """Full FP32 precision (default, safest)."""
        return cls(enabled=False)


def apply_precision_policy(
    module: nn.Module,
    policy: LiquidPrecisionPolicy,
) -> nn.Module:
    """Apply a precision policy to a liquid network module.

    Casts parameters to their policy-specified dtypes while keeping
    time constants in FP32.

    Parameters
    ----------
    module : nn.Module
        A TorchLiquid module (CfCCell, LTCCell, NCPCFC, etc.)
    policy : LiquidPrecisionPolicy
        The precision policy to apply.

    Returns
    -------
    nn.Module
        The same module with modified parameter dtypes.
    """
    if not policy.enabled:
        return module

    for name, param in module.named_parameters():
        if "tau" in name or "time_const" in name:
            # Time constants: always FP32
            param.data = param.data.to(policy.tau_dtype)
        elif any(k in name for k in ("ff1", "ff2", "gate", "backbone")):
            # Gate networks: can use reduced precision
            param.data = param.data.to(policy.gate_dtype)
        else:
            # Everything else: hidden dtype
            param.data = param.data.to(policy.hidden_dtype)

    return module


@contextlib.contextmanager
def liquid_autocast(
    policy: Optional[LiquidPrecisionPolicy] = None,
    device_type: str = "cuda",
):
    """Context manager for liquid-aware automatic mixed precision.

    Wraps torch.amp.autocast with liquid-specific settings.

    Parameters
    ----------
    policy : LiquidPrecisionPolicy, optional
        If None, uses default FP32 (no casting).
    device_type : str
        Device type for autocast: "cuda", "xpu", or "cpu".

    Example
    -------
    >>> policy = LiquidPrecisionPolicy.bf16()
    >>> with liquid_autocast(policy, device_type="cuda"):
    ...     output, h = model(input)
    """
    if policy is None or not policy.enabled:
        yield
        return

    dtype = policy.gate_dtype  # Use gate dtype as the autocast dtype

    if hasattr(torch.amp, "autocast"):
        with torch.amp.autocast(device_type=device_type, dtype=dtype):
            yield
    elif hasattr(torch.cuda.amp, "autocast") and device_type == "cuda":
        with torch.cuda.amp.autocast(dtype=dtype):
            yield
    else:
        yield
