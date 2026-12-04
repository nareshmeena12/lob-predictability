"""Phase 2: zero-shot foundation-model baselines (Chronos-2; Fluxion-Tide plug-in).

    python scripts/run_tsfm.py --runtime perlmutter            # every stock with a reference run
    python scripts/run_tsfm.py --stocks AAPL --n-origins 100   # quick look
Uses the per-stock reference run's labels when it exists, otherwise rebuilds them from the
books (so it can run in parallel with training). On compute nodes the model must be in the
local HF cache (slurm/prefetch_models.sh). Skipped unless tsfm.enabled (or --enable).
"""

from __future__ import annotations

import argparse
import sys

from lobpred.config import REPO_ROOT, add_config_args, config_from_args
from lobpred.selection import read_stock_list
from lobpred.tsfm.run import build_forecasters, get_reference, tsfm_dir, tsfm_stock


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stocks", nargs="+")
    p.add_argument("--n-origins", type=int)
    p.add_argument("--device", default=None, help="default cuda if available")
    p.add_argument("--enable", action="store_true", help="run even if tsfm.enabled is false")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if not (cfg.get("tsfm", {}).get("enabled") or args.enable):
        print("tsfm.enabled is false: skipping (use --enable to force)")
        return 0
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    log = lambda m: print(m, flush=True)  # noqa: E731
    stocks = args.stocks or read_stock_list(REPO_ROOT / cfg["data"]["stocks_file"])
    fcs = build_forecasters(cfg, device, log)
    log(f"forecasters: {[f.name for f in fcs]} on {device}; {len(stocks)} stocks")
    for s in stocks:
        ref = None
        for f in fcs:
            out = tsfm_dir(cfg, s, f.name) / "preds_test.npz"
            if out.exists() and not args.force:
                log(f"{s} {f.name}: exists")
                continue
            ref = ref if ref is not None else get_reference(cfg, s, log=log)
            if ref is None:
                break
            tsfm_stock(cfg, s, f, n_origins=args.n_origins, force=args.force, ref=ref, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
