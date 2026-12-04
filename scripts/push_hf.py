"""M4: push books + meta tables to the private HF dataset, with manifest.json (sha256 per file).

Uploads only books/*/*.parquet, meta tables/rows and manifest.json (never raw ITCH or
pass-1 messages). Resumable; unchanged files are not re-uploaded. Refuses to push
to a public repo. HF_TOKEN comes from the environment.

    HF_TOKEN=... python scripts/push_hf.py --runtime box
    python scripts/push_hf.py --manifest-only        # write + summarise the manifest, no upload
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lobpred.config import add_config_args, config_from_args
from lobpred.hub import MANIFEST, build_manifest, get_token, push
from lobpred.runlog import git_hash


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--root", help="data dir holding books/ and meta/ (default: parent of paths.books)")
    p.add_argument("--manifest-only", action="store_true")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    t0 = time.time()
    root = Path(args.root) if args.root else cfg["paths"]["books"].parent
    info = {"git": git_hash(), "repo_id": cfg["hf"]["repo_id"]}
    if args.manifest_only:
        man = build_manifest(root, **info)
        (root / MANIFEST).write_text(json.dumps(man, indent=1))
    else:
        man = push(root, cfg["hf"]["repo_id"], get_token(), **info)
    print(f"{man['n_files']} files, {man['total_bytes'] / 1e9:.2f} GB, manifest {root / MANIFEST}"
          f"{'' if args.manifest_only else ' -> ' + cfg['hf']['repo_id']}; "
          f"wall time {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
