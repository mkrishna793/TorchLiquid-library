"""TorchLiquid wiring module — sparse NCP topology engine."""

from torchliquid.wiring.wiring_base import Wiring
from torchliquid.wiring.fully_connected import FullyConnected
from torchliquid.wiring.ncp_wiring import NCPWiring
from torchliquid.wiring.auto_ncp import AutoNCP
from torchliquid.wiring.random_wiring import RandomWiring

__all__ = [
    "Wiring",
    "FullyConnected",
    "NCPWiring",
    "AutoNCP",
    "RandomWiring",
]
