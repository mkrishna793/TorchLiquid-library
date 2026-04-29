"""TorchLiquid backend acceleration layer."""

from torchliquid.backends._dispatch import get_backend, BackendInfo

__all__ = ["get_backend", "BackendInfo"]
