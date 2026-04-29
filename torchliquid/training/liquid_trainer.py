"""Optimized training loop for liquid networks.

Handles AMP, gradient clipping, LR scheduling, checkpointing,
and liquid-specific training concerns.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader


class LiquidTrainer:
    """Complete training loop for liquid networks.

    Parameters
    ----------
    model : nn.Module
        A TorchLiquid model.
    optimizer : torch.optim.Optimizer, optional
        Optimizer. Defaults to AdamW.
    loss_fn : callable, optional
        Loss function. Defaults to MSELoss.
    lr : float
        Learning rate.
    grad_clip : float
        Max gradient norm for clipping.
    device : str
        Target device.
    checkpoint_dir : str, optional
        Directory for saving checkpoints.

    Example
    -------
    >>> from torchliquid import NCPCFC
    >>> from torchliquid.training import LiquidTrainer
    >>> model = NCPCFC(input_size=32, hidden_size=64, output_size=4)
    >>> trainer = LiquidTrainer(model, lr=0.001, device="cpu")
    >>> history = trainer.fit(train_loader, val_loader, epochs=50)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        loss_fn: Optional[Callable] = None,
        lr: float = 1e-3,
        grad_clip: float = 1.0,
        device: str = "cpu",
        checkpoint_dir: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn or nn.MSELoss()
        self.grad_clip = grad_clip

        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, weight_decay=1e-5
            )
        else:
            self.optimizer = optimizer

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=lr * 0.01
        )

        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 100,
        verbose: bool = True,
    ) -> Dict[str, list]:
        """Train the model.

        Parameters
        ----------
        train_loader : DataLoader
            Training data. Each batch should yield (input, target).
        val_loader : DataLoader, optional
            Validation data.
        epochs : int
            Number of training epochs.
        verbose : bool
            Print progress.

        Returns
        -------
        dict with 'train_loss', 'val_loss', 'lr', 'epoch_time' lists.
        """
        history = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "epoch_time": [],
        }
        best_val_loss = float("inf")

        for epoch in range(epochs):
            t0 = time.time()

            # ── Train ────────────────────────────────────────────
            train_loss = self._train_epoch(train_loader)
            history["train_loss"].append(train_loss)

            # ── Validate ─────────────────────────────────────────
            if val_loader is not None:
                val_loss = self._eval_epoch(val_loader)
                history["val_loss"].append(val_loss)
            else:
                val_loss = None

            # ── LR Schedule ──────────────────────────────────────
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]
            history["lr"].append(current_lr)

            elapsed = time.time() - t0
            history["epoch_time"].append(elapsed)

            # ── Checkpoint ───────────────────────────────────────
            if val_loss is not None and val_loss < best_val_loss:
                best_val_loss = val_loss
                if self.checkpoint_dir:
                    self._save_checkpoint(epoch, val_loss)

            # ── Print ────────────────────────────────────────────
            if verbose and (epoch % max(1, epochs // 20) == 0 or epoch == epochs - 1):
                val_str = f", val={val_loss:.6f}" if val_loss is not None else ""
                print(
                    f"Epoch {epoch+1:4d}/{epochs} | "
                    f"train={train_loss:.6f}{val_str} | "
                    f"lr={current_lr:.2e} | {elapsed:.1f}s"
                )

        return history

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        count = 0

        for batch in loader:
            inputs, targets = self._unpack_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)

            output, _ = self.model(inputs)
            loss = self.loss_fn(output, targets)

            loss.backward()

            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )

            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            count += inputs.size(0)

        return total_loss / max(count, 1)

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        count = 0

        for batch in loader:
            inputs, targets = self._unpack_batch(batch)
            output, _ = self.model(inputs)
            loss = self.loss_fn(output, targets)
            total_loss += loss.item() * inputs.size(0)
            count += inputs.size(0)

        return total_loss / max(count, 1)

    def _unpack_batch(self, batch):
        if isinstance(batch, (list, tuple)):
            inputs = batch[0].to(self.device)
            targets = batch[1].to(self.device)
        else:
            inputs = batch.to(self.device)
            targets = inputs
        return inputs, targets

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        path = self.checkpoint_dir / f"best_model.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
        }, path)
