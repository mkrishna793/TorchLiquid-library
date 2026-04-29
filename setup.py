"""Setup script for TorchLiquid (fallback for editable installs)."""

from setuptools import setup, find_packages

setup(
    name="torchliquid",
    version="0.1.0",
    packages=find_packages(include=["torchliquid*"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0",
        "numpy>=1.24",
    ],
)
