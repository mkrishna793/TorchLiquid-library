"""Test-time fast adaptation via τ fine-tuning.

Freezes all network weights except time constants (τ), then
performs a few gradient steps on the new data to adapt the
model's temporal dynamics to the test distribution.

This exploits the finding from UA-LNN that τ parameters are
the most effective knobs for domain adaptation.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
from torch import Tensor


class FastAdaptation:
    """Test-time τ adaptation for OOD data.

    Usage
    -----
    >>> adapter = FastAdaptation(model, lr=0.001, steps=10)
    >>> # Adapt to new distribution
    >>> adapted_model = adapter.adapt(new_data_loader, loss_fn)
    >>> # Use adapted model
    >>> output, h = adapted_model(test_input)
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        steps: int = 10,
        momentum: float = 0.9,
    ):
        self.model = model
        self.lr = lr
        self.steps = steps
        self.momentum = momentum

    def _get_tau_params(self) -> list:
        """Extract only τ parameters from the model."""
        tau_params = []
        for name, param in self.model.named_parameters():
            if "tau" in name.lower():
                tau_params.append(param)
        return tau_params

    def _freeze_non_tau(self) -> dict:
        """Freeze all parameters except τ. Returns original requires_grad state."""
        original_state = {}
        for name, param in self.model.named_parameters():
            original_state[name] = param.requires_grad
            if "tau" not in name.lower():
                param.requires_grad = False
            else:
                param.requires_grad = True
        return original_state

    def _restore_grad_state(self, original_state: dict) -> None:
        """Restore original requires_grad state."""
        for name, param in self.model.named_parameters():
            if name in original_state:
                param.requires_grad = original_state[name]

    def adapt(
        self,
        data: Tensor,
        loss_fn: Optional[Callable] = None,
        targets: Optional[Tensor] = None,
    ) -> nn.Module:
        """Adapt τ parameters to new data distribution.

        Parameters
        ----------
        data : Tensor
            Input data, shape (batch, seq_len, features).
        loss_fn : callable, optional
            Loss function. If None, uses self-supervised reconstruction loss.
        targets : Tensor, optional
            Target labels/values. Required if loss_fn needs targets.

        Returns
        -------
        nn.Module
            The adapted model (same object, modified in-place).
        """
        # Freeze everything except τ
        original_state = self._freeze_non_tau()
        tau_params = self._get_tau_params()

        if not tau_params:
            self._restore_grad_state(original_state)
            return self.model

        # Optimizer for τ only
        optimizer = torch.optim.SGD(
            tau_params, lr=self.lr, momentum=self.momentum
        )

        # Default loss: self-supervised (predict next step)
        if loss_fn is None:
            def loss_fn(output, target=None):
                # Next-step prediction loss
                if output.dim() == 3 and output.size(1) > 1:
                    pred = output[:, :-1, :]
                    actual = output[:, 1:, :]
                    return torch.nn.functional.mse_loss(pred, actual)
                return torch.zeros(1, device=output.device)

        self.model.train()
        for step in range(self.steps):
            optimizer.zero_grad()
            output, _ = self.model(data)

            if targets is not None:
                loss = loss_fn(output, targets)
            else:
                loss = loss_fn(output)

            loss.backward()
            # Clip τ gradients for stability
            torch.nn.utils.clip_grad_norm_(tau_params, max_norm=1.0)
            optimizer.step()

            # Clamp τ to positive values
            with torch.no_grad():
                for p in tau_params:
                    p.clamp_(min=1e-6)

        # Restore original grad state
        self._restore_grad_state(original_state)
        self.model.eval()

        return self.model

    def reset_tau(self) -> None:
        """Reset τ parameters to ones (re-initialise)."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if "tau" in name.lower():
                    nn.init.ones_(param)
