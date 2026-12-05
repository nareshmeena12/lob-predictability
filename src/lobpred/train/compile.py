"""Opt-in torch.compile for training (config `train.compile`, env COMPILE=1 in the runners).

`SafeForward` wraps the eager model. When compiled, its forward calls go through
`torch.compile(model, dynamic=True)`. dynamic=True avoids recompiles for the short last batch and
the eval batch size. On any compile or compiled-step error it logs a warning and switches to
eager mode for the rest of the run; a compile problem never fails a run.
The optimiser, checkpoints and state_dicts always use the eager module, so checkpoints carry no
"_orig_mod." prefix. `clean_state` strips it anyway, so compiled and eager runs can resume each
other's checkpoints.
"""

from __future__ import annotations

import time
from typing import Callable

import torch

PREFIX = "_orig_mod."


def clean_state(sd: dict) -> dict:
    """State dict without the torch.compile wrapper prefix."""
    return {(k[len(PREFIX):] if k.startswith(PREFIX) else k): v for k, v in sd.items()}


class SafeForward:
    """Callable forward of `model`, compiled when requested, with permanent eager fallback."""

    def __init__(self, model: torch.nn.Module, enabled: bool, log: Callable[[str], None] = print):
        self.model, self.log = model, log
        self.requested = bool(enabled)
        self.compiled = None
        self.compile_s = 0.0           # wall time of the first call per mode (train / eval) = compile cost
        self.error: str | None = None
        self._seen: set[bool] = set()
        if self.requested:
            try:
                self.compiled = torch.compile(model, dynamic=True)
            except Exception as e:     # noqa: BLE001 -- never fail the run
                self.fallback(e)

    def eval(self):                    # so predict() can take either a model or a SafeForward
        self.model.eval()
        return self

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    @property
    def active(self) -> bool:
        return self.compiled is not None

    def fallback(self, e: BaseException) -> None:
        self.error = f"{type(e).__name__}: {e}"[:500]
        self.compiled = None
        self.log(f"WARNING: torch.compile failed, continuing in eager mode ({self.error})")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.compiled is None:
            return self.model(x)
        mode = self.model.training
        first = mode not in self._seen
        t0 = time.time()
        try:
            out = self.compiled(x)
        except Exception as e:         # noqa: BLE001
            self.fallback(e)
            return self.model(x)
        if first:
            if x.is_cuda:
                torch.cuda.synchronize()
            self._seen.add(mode)
            dt = time.time() - t0
            self.compile_s += dt
            self.log(f"torch.compile ({'train' if mode else 'eval'} graph): first call {dt:.1f}s")
        return out

    def info(self) -> dict:
        return {"compile_requested": self.requested, "compiled": self.active,
                "compile_s": round(self.compile_s, 2), "compile_error": self.error}


def train_step(fwd: SafeForward, xb, yb, loss_fn, opt, scaler, amp, dev_type: str) -> torch.Tensor:
    """One optimiser step. If the compiled backward raises, fall back to eager and redo the step."""
    for _ in range(2):
        try:
            with torch.autocast(dev_type, dtype=amp[1], enabled=amp[0]):
                logits = fwd(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            break
        except Exception as e:         # noqa: BLE001
            if not fwd.active:
                raise
            fwd.fallback(e)
    scaler.step(opt)
    scaler.update()
    return loss
