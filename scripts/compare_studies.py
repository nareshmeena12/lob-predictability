"""B6: combined figure ITCH (configs/full.yaml) vs Databento (configs/databento.yaml) per common
stock, from both studies' cross-window summaries (run scripts/cross_window.py for both first).

    python scripts/compare_studies.py --runtime perlmutter
Writes results/databento/{tables/itch_vs_databento.csv, figures/fig6_itch_vs_databento.png}
and copies them to $HOME/lob-results/databento/.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

from lobpred.config import REPO_ROOT, add_config_args, config_from_args, load_config
from lobpred.eval.compare import fig_compare, merge_studies
from lobpred.eval.pipeline import export_dir
from lobpred.eval.windows import windows_dir
from lobpred.runlog import write_json


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--itch-config", default=str(REPO_ROOT / "configs" / "full.yaml"))
    p.add_argument("--no-export", action="store_true")
    p.set_defaults(config=str(REPO_ROOT / "configs" / "databento.yaml"))
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    icfg = load_config(args.itch_config, runtime=args.runtime)
    f = lambda c: windows_dir(c) / "tables" / "cross_window_median.csv"   # noqa: E731
    m = merge_studies(pd.read_csv(f(icfg)), pd.read_csv(f(cfg)))
    tables, figs = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["figures"])
    tables.mkdir(parents=True, exist_ok=True)
    m.to_csv(tables / "itch_vs_databento.csv", index=False)
    fig, rho = fig_compare(m, cfg["labels"]["horizons"], figs / "fig6_itch_vs_databento.png")
    write_json({"n_common": len(m), "spearman": {k: {"rho": v[0], "p": v[1], "n": v[2]} for k, v in rho.items()}},
               tables / "itch_vs_databento.json")
    files = [tables / "itch_vs_databento.csv", tables / "itch_vs_databento.json", fig]
    exp = export_dir(cfg)
    if exp and not args.no_export:
        for x in files:
            d = exp / x.parent.name / x.name
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(x, d)
    print(f"{len(m)} common stocks; Spearman ITCH vs Databento: " +
          ", ".join(f"{k} {v[0]:.2f} (p {v[1]:.3f})" for k, v in rho.items()))
    for x in files:
        print(f"wrote {x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
