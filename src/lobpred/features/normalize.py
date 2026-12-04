"""Feature-wise z-scoring with statistics from training days only (paper Sec. 2.3.1:
"v_a^(1) is standardized using the mean and standard deviation of the first level ask
volumes"; we use the 4 training days instead of a 5-day rolling window, DEVIATIONS #2).
"""

from __future__ import annotations

import torch


def fit_zscore(x_train: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-column mean and std (float64 accumulation); std 0 -> 1."""
    x = x_train.double()
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)
    std = torch.where(std > 0, std, torch.ones_like(std))
    return mean.float(), std.float()


def apply_zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean.to(x.device)) / std.to(x.device)
