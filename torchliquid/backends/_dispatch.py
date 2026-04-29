"""Backend auto-dispatch for TorchLiquid.

Detects the best available compute backend and provides unified
access to accelerated operations. Falls back gracefully to pure
PyTorch when no acceleration is available.

Tier 1: Triton fused kernels  (NVIDIA CUDA / Intel XPU)
Tier 2: torch.compile         (any backend PyTorch supports)
Tier 3: Pure PyTorch           (always works — CPU/CUDA/XPU)
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from typing import Literal, Optional

import torch
from torch import Tensor

logger = logging.getLogger("torchliquid.backends")


@dataclass(frozen=True)
class BackendInfo:
    """Information about the active compute backend."""

    tier: int  # 1, 2, or 3
    name: str  # "triton", "compile", "pytorch"
    device: str  # "cuda", "xpu", "cpu"
    triton_available: bool
    compile_available: bool
    gpu_name: Optional[str] = None


def _check_triton() -> bool:
    """Check if Triton is importable and functional."""
    try:
        import triton
        import triton.language as tl
        return True
    except ImportError:
        return False
    except Exception:
        return False


def _check_compile() -> bool:
    """Check if torch.compile is available."""
    return hasattr(torch, "compile")


def _detect_device() -> str:
    """Detect the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    # Check for Intel XPU
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def _get_gpu_name(device: str) -> Optional[str]:
    """Get the GPU name if available."""
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    if device == "xpu" and hasattr(torch.xpu, "get_device_name"):
        return torch.xpu.get_device_name(0)
    return None


def get_backend(prefer: Literal["auto", "triton", "compile", "pytorch"] = "auto") -> BackendInfo:
    """Detect and return the best available backend.

    Parameters
    ----------
    prefer : str
        Backend preference. ``"auto"`` picks the best available.

    Returns
    -------
    BackendInfo
        Details about the selected backend.
    """
    triton_ok = _check_triton()
    compile_ok = _check_compile()
    device = _detect_device()
    gpu_name = _get_gpu_name(device)

    if prefer == "triton" and triton_ok and device in ("cuda", "xpu"):
        tier, name = 1, "triton"
    elif prefer == "compile" and compile_ok:
        tier, name = 2, "compile"
    elif prefer == "pytorch":
        tier, name = 3, "pytorch"
    elif prefer == "auto":
        if triton_ok and device in ("cuda", "xpu"):
            tier, name = 1, "triton"
        elif compile_ok and device != "cpu":
            tier, name = 2, "compile"
        else:
            tier, name = 3, "pytorch"
    else:
        tier, name = 3, "pytorch"

    info = BackendInfo(
        tier=tier,
        name=name,
        device=device,
        triton_available=triton_ok,
        compile_available=compile_ok,
        gpu_name=gpu_name,
    )

    logger.info(
        f"TorchLiquid backend: Tier {tier} ({name}) on {device}"
        + (f" [{gpu_name}]" if gpu_name else "")
    )
    return info


# ── Accelerated Operations ──────────────────────────────────────────

def cfc_fused_step(
    h_prev: Tensor,
    f: Tensor,
    g: Tensor,
    tau: Tensor,
    backend: Optional[BackendInfo] = None,
) -> Tensor:
    """Fused CfC step: h = σ(-f·τ)·g + (1-σ(-f·τ))·h_prev.

    Dispatches to the best available backend automatically.

    Parameters
    ----------
    h_prev : Tensor (batch, hidden)
    f : Tensor (batch, hidden) — gate speed
    g : Tensor (batch, hidden) — gate target
    tau : Tensor (batch, hidden) — time constants

    Returns
    -------
    Tensor (batch, hidden)
    """
    if backend is None:
        backend = get_backend()

    if backend.tier == 1 and h_prev.is_cuda:
        try:
            from torchliquid.backends.triton_kernels.cfc_fused import triton_cfc_step
            return triton_cfc_step(h_prev, f, g, tau)
        except Exception:
            pass  # Fall through

    if backend.tier <= 2:
        return _cfc_step_compiled(h_prev, f, g, tau)

    return _cfc_step_pytorch(h_prev, f, g, tau)


def _cfc_step_pytorch(h_prev: Tensor, f: Tensor, g: Tensor, tau: Tensor) -> Tensor:
    """Pure PyTorch CfC step (Tier 3 — always works)."""
    sigma = torch.sigmoid(-f * tau)
    return sigma * g + (1.0 - sigma) * h_prev


# Tier 2: torch.compile wrapper (lazy — only compiles if available)
_cfc_step_compiled = _cfc_step_pytorch  # default fallback

if _check_compile():
    try:
        _cfc_step_compiled = torch.compile(
            _cfc_step_pytorch,
            mode="reduce-overhead",
            dynamic=False,
        )
    except Exception:
        _cfc_step_compiled = _cfc_step_pytorch
