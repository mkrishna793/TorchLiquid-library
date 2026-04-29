"""Example 1: Damped Sine Wave Prediction — LNN vs GRU.

Reproduces the synthetic time-series experiment from the paper
(arXiv:2510.07578, Section IV). Demonstrates that LNNs model
decaying oscillatory dynamics more faithfully than GRUs.

Usage:
    python examples/01_sine_wave.py
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Generate synthetic data ─────────────────────────────────────────

def generate_damped_sine(
    n_samples: int = 500,
    seq_len: int = 100,
    noise_std: float = 0.0,
) -> tuple:
    """Generate damped sine wave sequences.

    y(t) = exp(-0.1t) * sin(2πt/20)
    """
    t = torch.linspace(0, seq_len * 0.1, seq_len).unsqueeze(0).expand(n_samples, -1)
    # Random phase offset per sample
    phase = torch.rand(n_samples, 1) * 2 * math.pi
    # Random damping factor
    damping = 0.05 + torch.rand(n_samples, 1) * 0.15

    y = torch.exp(-damping * t) * torch.sin(2 * math.pi * t / 2.0 + phase)

    if noise_std > 0:
        y = y + torch.randn_like(y) * noise_std

    # Input: y[t], Target: y[t+1]
    inputs = y[:, :-1].unsqueeze(-1)   # (N, seq-1, 1)
    targets = y[:, 1:].unsqueeze(-1)   # (N, seq-1, 1)
    return inputs, targets


def main():
    print("=" * 60)
    print("TorchLiquid Example: Damped Sine Wave Prediction")
    print("=" * 60)

    # ── Import TorchLiquid ──────────────────────────────────────
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from torchliquid import NCPCFC, LiquidLayer

    device = "cpu"
    torch.manual_seed(42)

    # ── Data ────────────────────────────────────────────────────
    train_x, train_y = generate_damped_sine(400, 100)
    val_x, val_y = generate_damped_sine(100, 100)

    train_ds = TensorDataset(train_x, train_y)
    val_ds = TensorDataset(val_x, val_y)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    # ── Models ──────────────────────────────────────────────────
    # LNN (CfC)
    lnn_model = nn.Sequential()
    lnn_rnn = LiquidLayer(
        input_size=1, hidden_size=32, cell_type="cfc",
        wiring="fully", return_sequences=True,
    )
    lnn_model.add_module("rnn", lnn_rnn)
    lnn_readout = nn.Linear(32, 1)
    lnn_model.add_module("readout", lnn_readout)

    # GRU (baseline)
    class GRUModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(1, 32, batch_first=True)
            self.readout = nn.Linear(32, 1)

        def forward(self, x, hx=None):
            out, h = self.gru(x)
            return self.readout(out), h

    gru_model = GRUModel()

    # ── Train both ──────────────────────────────────────────────
    loss_fn = nn.MSELoss()

    for name, model in [("LNN (CfC)", lnn_model), ("GRU", gru_model)]:
        print(f"\n--- Training {name} ---")
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {param_count:,}")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

        for epoch in range(100):
            model.train()
            epoch_loss = 0.0
            for bx, by in train_loader:
                optimizer.zero_grad()
                if isinstance(model, GRUModel):
                    out, _ = model(bx)
                else:
                    rnn_out, _ = model.rnn(bx)
                    out = model.readout(rnn_out)
                loss = loss_fn(out, by)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            if (epoch + 1) % 25 == 0:
                # Validation
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for bx, by in val_loader:
                        if isinstance(model, GRUModel):
                            out, _ = model(bx)
                        else:
                            rnn_out, _ = model.rnn(bx)
                            out = model.readout(rnn_out)
                        val_loss += loss_fn(out, by).item()

                print(f"  Epoch {epoch+1:3d} | "
                      f"train={epoch_loss/len(train_loader):.6f} | "
                      f"val={val_loss/len(val_loader):.6f}")

    print("\n" + "=" * 60)
    print("Done! LNN should show lower validation loss, especially")
    print("near zero-crossings and at the decaying envelope.")
    print("=" * 60)


if __name__ == "__main__":
    main()
