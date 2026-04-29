"""Example 2: Walker2d Kinematic Trajectory Prediction.

Demonstrates Liquid Neural Networks on a simulated physics task.
We generate synthetic Walker2d-like kinematic data (joint angles)
and train an LTC network to predict the next state.

Compares parameter efficiency of an NCP-wired LTC vs a dense LSTM.
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def generate_walker_data(n_samples: int = 200, seq_len: int = 100):
    """Generate synthetic 17-DOF joint trajectories."""
    t = torch.linspace(0, 10, seq_len).unsqueeze(0).expand(n_samples, -1)
    
    # Simulate 17 joints with different frequencies and phases
    data = []
    for i in range(17):
        freq = 0.5 + torch.rand(n_samples, 1) * 1.5
        phase = torch.rand(n_samples, 1) * 2 * math.pi
        amp = 0.2 + torch.rand(n_samples, 1) * 0.8
        joint = amp * torch.sin(2 * math.pi * freq * t + phase)
        data.append(joint.unsqueeze(-1))
        
    x = torch.cat(data, dim=-1)  # (batch, seq, 17)
    
    # Input: state at t, Target: state at t+1
    inputs = x[:, :-1, :]
    targets = x[:, 1:, :]
    return inputs, targets

def main():
    print("=" * 60)
    print("TorchLiquid Example: Walker2d Kinematics")
    print("=" * 60)

    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from torchliquid import LiquidLayer, LiquidLSTM, AutoNCP
    
    # ── Data ────────────────────────────────────────────────────
    train_x, train_y = generate_walker_data(200, 50)
    val_x, val_y = generate_walker_data(50, 50)
    
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=32)
    
    # ── Model 1: Liquid LTC with NCP Sparse Wiring ──────────────
    # We use 36 neurons total, auto-partitioned, to predict 17 outputs
    lnn_model = LiquidLayer(
        input_size=17,
        hidden_size=36,
        cell_type="ltc",
        wiring="ncp",
        output_size=17,
        ode_solver="euler",
        solver_steps=4,
    )
    
    # ── Model 2: Standard LSTM ──────────────────────────────────
    class DenseLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(17, 64, batch_first=True)
            self.out = nn.Linear(64, 17)
        def forward(self, x):
            h, _ = self.lstm(x)
            return self.out(h), None
            
    lstm_model = DenseLSTM()
    
    loss_fn = nn.MSELoss()
    
    for name, model in [("Liquid LTC (NCP)", lnn_model), ("Dense LSTM", lstm_model)]:
        print(f"\n--- {name} ---")
        params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {params:,}")
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        for epoch in range(50):
            model.train()
            train_loss = 0.0
            for bx, by in train_loader:
                optimizer.zero_grad()
                out, _ = model(bx)
                loss = loss_fn(out, by)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            if (epoch + 1) % 10 == 0:
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for bx, by in val_loader:
                        out, _ = model(bx)
                        val_loss += loss_fn(out, by).item()
                print(f"Epoch {epoch+1:2d} | Train: {train_loss/len(train_loader):.4f} | Val: {val_loss/len(val_loader):.4f}")

if __name__ == "__main__":
    main()
