"""Physics-aware curriculum learning for liquid networks.

Gradually increases task difficulty during training:
1. Start with short sequences, increase length
2. Start with clean data, gradually add noise
3. Start with simple dynamics, increase complexity
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CurriculumScheduler:
    """Manages curriculum learning schedules.

    Parameters
    ----------
    initial_seq_len : int
        Starting sequence length.
    max_seq_len : int
        Maximum sequence length.
    seq_len_warmup_epochs : int
        Epochs to linearly ramp sequence length.
    initial_noise : float
        Starting noise level (0 = none).
    max_noise : float
        Maximum noise level.
    noise_warmup_epochs : int
        Epochs to linearly ramp noise.

    Example
    -------
    >>> scheduler = CurriculumScheduler(
    ...     initial_seq_len=10, max_seq_len=200,
    ...     seq_len_warmup_epochs=50,
    ...     initial_noise=0.0, max_noise=0.1,
    ...     noise_warmup_epochs=30,
    ... )
    >>> for epoch in range(100):
    ...     params = scheduler.get_params(epoch)
    ...     print(f"Epoch {epoch}: seq_len={params['seq_len']}, "
    ...           f"noise={params['noise']:.3f}")
    """

    initial_seq_len: int = 10
    max_seq_len: int = 200
    seq_len_warmup_epochs: int = 50
    initial_noise: float = 0.0
    max_noise: float = 0.1
    noise_warmup_epochs: int = 30

    def get_params(self, epoch: int) -> dict:
        """Get curriculum parameters for the given epoch.

        Returns
        -------
        dict with:
            seq_len: int — current sequence length
            noise: float — current noise level
            difficulty: float — overall difficulty (0 to 1)
        """
        # Sequence length ramp
        if self.seq_len_warmup_epochs > 0:
            seq_progress = min(1.0, epoch / self.seq_len_warmup_epochs)
        else:
            seq_progress = 1.0
        seq_len = int(
            self.initial_seq_len +
            seq_progress * (self.max_seq_len - self.initial_seq_len)
        )

        # Noise ramp
        if self.noise_warmup_epochs > 0:
            noise_progress = min(1.0, epoch / self.noise_warmup_epochs)
        else:
            noise_progress = 1.0
        noise = self.initial_noise + noise_progress * (self.max_noise - self.initial_noise)

        # Overall difficulty
        difficulty = (seq_progress + noise_progress) / 2.0

        return {
            "seq_len": seq_len,
            "noise": noise,
            "difficulty": difficulty,
        }
