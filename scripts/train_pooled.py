"""Phase 2: pooled cross-stock model -> zero-shot -> fine-tuning (see lobpred/train/pooled.py).

    python scripts/train_pooled.py --runtime perlmutter                     # all stages
    python scripts/train_pooled.py --stage train --max-epochs 1             # one stage
    python scripts/train_pooled.py --stage finetune --stock XYZ             # one held-out stock
Stages (idempotent, resumable): train (1 GPU) -> predict (in-sample 'pooled' and held-out
'zeroshot' test predictions) -> finetune (held-out stocks, spread over --gpus).
Skipped unless pooled.enabled is true in the config (or --enable).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lobpred.config import add_config_args, config_from_args
from lobpred.train.launch import detect_gpus, launch
from lobpred.train.pooled import (MODEL_POOLED, MODEL_ZEROSHOT, finetune_dir, finetune_stock,
                                  pooled_split, predict_pooled, train_pooled)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--stage", choices=["all", "train", "predict", "finetune"], default="all")
    p.add_argument("--stock", help="finetune one stock (default: all held-out stocks)")
    p.add_argument("--enable", action="store_true", help="run even if pooled.enabled is false")
    p.add_argument("--device")
    p.add_argument("--max-epochs", type=int)
    p.add_argument("--max-rows-per-day", type=int)
    p.add_argument("--max-batches", type=int)
    p.add_argument("--gpus", default="auto", help="GPUs for the fine-tuning jobs ('auto', N, 0)")
    p.add_argument("--jobs-per-gpu", type=int, default=2)
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    if not (cfg.get("pooled", {}).get("enabled") or args.enable):
        print("pooled.enabled is false: skipping (use --enable to force)")
        return 0
    log = lambda m: print(m, flush=True)  # noqa: E731
    train, hold = pooled_split(cfg)
    log(f"pooled {cfg['pooled']['rep']}: train {train}; held out {hold}")
    tiny = dict(max_rows_per_day=args.max_rows_per_day, device=args.device)
    if args.stage in ("all", "train"):
        train_pooled(cfg, max_epochs=args.max_epochs, max_batches_per_epoch=args.max_batches,
                     log=log, **tiny)
    if args.stage in ("all", "predict"):
        predict_pooled(cfg, train, MODEL_POOLED, log=log, **tiny)
        predict_pooled(cfg, hold, MODEL_ZEROSHOT, log=log, **tiny)
    if args.stage == "finetune" and args.stock:
        s = finetune_stock(cfg, args.stock, max_epochs=args.max_epochs,
                           max_batches_per_epoch=args.max_batches, log=log, **tiny)
        return 0 if s.get("epochs") else 1
    if args.stage in ("all", "finetune") and hold:
        extra = [x for kv in args.set for x in ("--set", kv)]
        if args.window:                             # fine-tuning runs in the same window
            extra += ["--window", args.window]
        for flag, v in (("--max-epochs", args.max_epochs), ("--max-rows-per-day", args.max_rows_per_day),
                        ("--max-batches", args.max_batches), ("--device", args.device)):
            if v is not None:
                extra += [flag, str(v)]
        if args.enable:
            extra.append("--enable")

        def cmd(config_path, runtime, stock, rep, ex):
            return [sys.executable, str(Path(__file__).resolve()), "--config", config_path,
                    "--runtime", runtime, "--stage", "finetune", "--stock", stock, *ex]

        gpus = detect_gpus(args.gpus) if args.device != "cpu" else []
        recs = launch(cfg, args.config, args.runtime, [(s, cfg["pooled"]["rep"]) for s in hold],
                      jobs=1, extra=extra, gpus=gpus, jobs_per_gpu=args.jobs_per_gpu,
                      poll_s=5.0, log=log, cmd_fn=cmd, run_dir_fn=finetune_dir)
        if any(r["rc"] != 0 for r in recs):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
