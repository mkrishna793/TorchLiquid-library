# 🧪 TorchLiquid

**Production-grade Liquid Neural Networks for PyTorch**

TorchLiquid makes Liquid Neural Networks (LNNs) as easy to use as `torch.nn.LSTM` with multi-backend acceleration (NVIDIA CUDA, Intel XPU, CPU).

Based on the research paper: *"Accuracy, Memory Efficiency and Generalization: A Comparative Study on Liquid Neural Networks and Recurrent Neural Networks"* (arXiv:2510.07578)

## ⚡ Quick Start

```python
import torch
from torchliquid import NCPCFC, LiquidLayer, LiquidLSTM

# Flagship: NCP-wired CfC layer
layer = NCPCFC(input_size=64, hidden_size=128, output_size=10)
x = torch.randn(8, 50, 64)  # (batch, seq, features)
output, h = layer(x)
# output.shape = (8, 50, 10)

# Drop-in LSTM replacement
lstm = LiquidLSTM(input_size=64, hidden_size=128, num_layers=2)
output, (h_n, c_n) = lstm(x)

# Generic: pick cell type and wiring
layer = LiquidLayer(
    input_size=32, hidden_size=64,
    cell_type="ltc",      # "cfc", "ltc", "lrc"
    wiring="ncp",          # "fully", "ncp", "random"
    output_size=8,
    ode_solver="rk4",
)
```

## 🏗️ Architecture

```
Tier 1: Triton Fused Kernels (NVIDIA CUDA / Intel XPU)
Tier 2: torch.compile       (automatic fusion, any backend)
Tier 3: Pure PyTorch         (always works — CPU/CUDA/XPU)
```

The library automatically selects the best available backend.

## 📦 Installation

```bash
pip install -e .                    # Basic install
pip install -e ".[triton]"          # With Triton acceleration
pip install -e ".[dev]"             # With dev/test tools
```

## 🧬 Cell Types

| Cell | Description | Speed | Accuracy |
|------|-------------|-------|----------|
| **CfCCell** | Closed-form continuous-time (no ODE solver) | ⚡⚡⚡ | ★★★ |
| **LTCCell** | Liquid time-constant (ODE solver) | ⚡ | ★★★★ |
| **LRCCell** | Liquid resistance-capacitance (damped) | ⚡⚡ | ★★★★ |

## 🕸️ Wiring Topologies

| Wiring | Description | Parameters |
|--------|-------------|------------|
| **FullyConnected** | Dense (like LSTM) | Most |
| **AutoNCP** | Auto NCP 4-layer sparse | 10-100× fewer |
| **NCPWiring** | Manual NCP configuration | Configurable |
| **RandomWiring** | Erdős–Rényi random sparse | Configurable |

## 🧪 Running Tests

```bash
pytest tests/ -v
```

## 📚 Examples

```bash
python examples/01_sine_wave.py     # Damped sine wave (LNN vs GRU)
```

## 📄 License

Apache 2.0
