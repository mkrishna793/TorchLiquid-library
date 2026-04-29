"""Example 3: Time Series Forecasting with OOD Diagnostics.

Demonstrates how to use the TauAnalyzer to detect Out-of-Distribution
(OOD) data during inference by monitoring the time constants.
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def generate_series(n_samples: int = 100, seq_len: int = 50, ood: bool = False):
    """Generate basic sine waves, or noisy/high-freq waves for OOD."""
    t = torch.linspace(0, 10, seq_len).unsqueeze(0).expand(n_samples, -1)
    
    if not ood:
        # In-distribution: clean, low frequency
        y = torch.sin(t)
    else:
        # Out-of-distribution: high frequency + noise
        y = torch.sin(3 * t) + torch.randn_like(t) * 0.5
        
    inputs = y[:, :-1].unsqueeze(-1)
    targets = y[:, 1:].unsqueeze(-1)
    return inputs, targets

def main():
    print("=" * 60)
    print("TorchLiquid Example: Time Series & OOD Detection")
    print("=" * 60)

    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from torchliquid import NCPCFC
    from torchliquid.ood import TauAnalyzer
    
    # ── Data ────────────────────────────────────────────────────
    train_x, train_y = generate_series(200, 50, ood=False)
    test_ood_x, test_ood_y = generate_series(50, 50, ood=True)
    
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=32, shuffle=True)
    
    # ── Model ───────────────────────────────────────────────────
    model = NCPCFC(input_size=1, hidden_size=32, output_size=1, wiring="fully")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    
    print("Training model on In-Distribution data...")
    for epoch in range(20):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            out, _ = model(bx)
            loss = loss_fn(out, by)
            loss.backward()
            optimizer.step()
            
    # ── OOD Baseline ────────────────────────────────────────────
    print("\nRecording baseline tau distribution...")
    analyzer = TauAnalyzer(kl_threshold=0.5)
    
    model.eval()
    with torch.no_grad():
        for bx, _ in train_loader:
            model(bx)
            analyzer.record_training(model)
            
    baseline_stats = analyzer.finalize_baseline()
    print(f"Baseline tau mean: {baseline_stats['mean']:.4f}, std: {baseline_stats['std']:.4f}")
    
    # ── OOD Detection ───────────────────────────────────────────
    print("\nTesting on Out-of-Distribution data...")
    with torch.no_grad():
        out, _ = model(test_ood_x)
        report = analyzer.check(model)
        
    print("\n--- Diagnostic Report ---")
    print(f"Is OOD detected?   : {report['is_ood']}")
    print(f"KL Divergence      : {report['kl_div']:.4f} (Threshold: 0.5)")
    print(f"Mean Shift (std)   : {report['mean_shift']:.2f}")

if __name__ == "__main__":
    main()
