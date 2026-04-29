"""Global configuration for TorchLiquid.

Controls backend selection, precision policies, and logging.
Thread-safe singleton pattern.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class LiquidConfig:
    """Library-wide configuration.

    Attributes
    ----------
    backend : str
        Preferred compute backend. ``"auto"`` selects the best available.
    default_solver : str
        Default ODE solver for LTC/LRC cells.
    solver_steps : int
        Default number of ODE solver steps per time-step.
    default_dtype : str
        Default floating point dtype for new parameters.
    enable_amp : bool
        Whether to enable automatic mixed precision helpers.
    tau_precision : str
        Precision for time-constant parameters (always FP32 recommended).
    log_level : str
        Logging verbosity.
    """

    backend: Literal["auto", "triton", "compile", "pytorch"] = "auto"
    default_solver: Literal["euler", "rk4", "dopri5"] = "euler"
    solver_steps: int = 6
    default_dtype: Literal["float32", "float64", "bfloat16"] = "float32"
    enable_amp: bool = False
    tau_precision: Literal["float32", "float64"] = "float32"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "WARNING"


# ── Singleton ──────────────────────────────────────────────────────────

_lock = threading.Lock()
_config: LiquidConfig | None = None


def get_config() -> LiquidConfig:
    """Return the global configuration (create if needed)."""
    global _config
    if _config is None:
        with _lock:
            if _config is None:
                _config = LiquidConfig()
    return _config


def set_config(config: LiquidConfig) -> None:
    """Replace the global configuration."""
    global _config
    with _lock:
        _config = config


def reset_config() -> None:
    """Reset to default configuration."""
    global _config
    with _lock:
        _config = LiquidConfig()
