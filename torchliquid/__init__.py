"""TorchLiquid — Production-grade Liquid Neural Networks for PyTorch.

A library that makes LNNs as easy to use as torch.nn.LSTM.

Quick Start
-----------
>>> import torch
>>> from torchliquid import NCPCFC, CfCCell, LTCCell, AutoNCP
>>>
>>> # Flagship: NCP-wired CfC layer
>>> layer = NCPCFC(input_size=64, hidden_size=128, output_size=10)
>>> x = torch.randn(8, 50, 64)
>>> output, h = layer(x)
>>>
>>> # Low-level: CfC cell for custom loops
>>> cell = CfCCell(input_size=20, hidden_size=50)
>>> x_step = torch.randn(8, 20)
>>> h = torch.zeros(8, 50)
>>> out, h = cell(x_step, h)
>>>
>>> # With wiring
>>> wiring = AutoNCP(28, output_size=4)
>>> wiring.build(input_size=20)
>>> cell = CfCCell(20, 28, wiring=wiring)
"""

from torchliquid._version import __version__

# ── Core cells ──────────────────────────────────────────────────────
from torchliquid.core.liquid_cell import LiquidCell, LiquidRNN
from torchliquid.core.cfc_cell import CfCCell
from torchliquid.core.ltc_cell import LTCCell
from torchliquid.core.lrc_cell import LRCCell
from torchliquid.core.ode_solver import EulerSolver, RK4Solver, DOPRI5Solver

# ── Wiring ──────────────────────────────────────────────────────────
from torchliquid.wiring import (
    Wiring,
    FullyConnected,
    NCPWiring,
    AutoNCP,
    RandomWiring,
)

# ── High-level layers ──────────────────────────────────────────────
from torchliquid.layers import NCPCFC, LiquidLayer, LiquidLSTM

# ── Configuration ──────────────────────────────────────────────────
from torchliquid.utils.config import LiquidConfig, get_config, set_config

__all__ = [
    # Version
    "__version__",
    # Cells
    "LiquidCell",
    "LiquidRNN",
    "CfCCell",
    "LTCCell",
    "LRCCell",
    # Solvers
    "EulerSolver",
    "RK4Solver",
    "DOPRI5Solver",
    # Wiring
    "Wiring",
    "FullyConnected",
    "NCPWiring",
    "AutoNCP",
    "RandomWiring",
    # Layers
    "NCPCFC",
    "LiquidLayer",
    "LiquidLSTM",
    # Config
    "LiquidConfig",
    "get_config",
    "set_config",
]
