"""Chronos-2 (amazon/chronos-2, package `chronos-forecasting`) behind the Forecaster contract.

Compute nodes have no internet: run slurm/prefetch_models.sh on a login node first; jobs
set HF_HUB_OFFLINE=1 and read the model from $HF_HOME.
"""

from __future__ import annotations

import numpy as np


class Chronos2Forecaster:
    def __init__(self, model_id: str = "amazon/chronos-2", device: str = "cuda",
                 uses_covariates: bool = False, batch_size: int = 256, dtype: str = "float32",
                 pipeline=None):
        self.name = "chronos2_" + ("cov" if uses_covariates else "mid")
        self.uses_covariates = uses_covariates
        self.batch_size = batch_size
        if pipeline is None:                      # injectable for tests
            import torch
            from chronos import Chronos2Pipeline
            pipeline = Chronos2Pipeline.from_pretrained(model_id, device_map=device,
                                                        torch_dtype=getattr(torch, dtype))
        self.pipeline = pipeline
        self.levels = np.asarray(pipeline.quantiles, dtype=np.float64)

    def predict_quantiles(self, contexts: list[dict], steps: int) -> tuple[np.ndarray, np.ndarray]:
        inputs = []
        for c in contexts:
            d = {"target": np.asarray(c["target"], np.float64)}
            if self.uses_covariates and c.get("past_covariates"):
                d["past_covariates"] = {k: np.asarray(v, np.float64)
                                        for k, v in c["past_covariates"].items()}
            inputs.append(d)
        out = self.pipeline.predict(inputs, prediction_length=steps, batch_size=self.batch_size)
        # each element: (n_variates=1, n_quantiles, steps)
        q = np.stack([o[0].float().cpu().numpy() if hasattr(o, "cpu") else np.asarray(o)[0]
                      for o in out]).astype(np.float64)
        return self.levels, q
