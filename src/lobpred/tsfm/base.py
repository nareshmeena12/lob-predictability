"""Forecaster contract shared by every foundation-model baseline.

A forecaster receives a batch of contexts and returns quantile forecasts of the target
for the next `steps` events:

    contexts: list of {"target": (C,) float64 mid prices in $,
                       "past_covariates": {name: (C,) float64}}   (covariates optional)
    predict_quantiles(contexts, steps) -> (levels (Q,), quantiles (n, Q, steps))

quantiles[i, :, k] are the forecast quantiles of the target k+1 events after the last
context value. Levels must be increasing in (0, 1). Fluxion-Tide (or any other model)
plugs in by implementing this contract; see `load_plugin`.
"""

from __future__ import annotations

import importlib
from typing import Protocol

import numpy as np


class Forecaster(Protocol):
    name: str
    uses_covariates: bool

    def predict_quantiles(self, contexts: list[dict], steps: int) -> tuple[np.ndarray, np.ndarray]:
        ...


def load_plugin(spec: dict, device: str, uses_covariates: bool = False) -> Forecaster | None:
    """Plug-in forecaster from config: {checkpoint, factory: 'module.path:function'}.

    The factory is called as factory(checkpoint=..., device=..., uses_covariates=...) and
    must return an object implementing `Forecaster`. Returns None (skip) when no
    checkpoint is configured."""
    if not spec or not spec.get("checkpoint"):
        return None
    if not spec.get("factory"):
        raise ValueError("a plug-in checkpoint is set but no factory ('module:function')")
    mod, _, fn = spec["factory"].partition(":")
    return getattr(importlib.import_module(mod), fn)(checkpoint=spec["checkpoint"], device=device,
                                                     uses_covariates=uses_covariates)
