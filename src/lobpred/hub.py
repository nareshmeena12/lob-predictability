"""Push/pull the processed data to the private Hugging Face dataset, with a hash manifest.

`root` is the local data directory that holds books/ and meta/ (e.g. data/ locally,
/content/data/data on Colab). manifest.json maps each pushed file to its sha256 and
size; pull re-hashes every file and fails on any mismatch (M4 "identical hashes").
Raw ITCH files and pass-1 messages are never pushed.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import time
from pathlib import Path

PUSH_PATTERNS = ["books/*/*.parquet", "meta/*.parquet", "meta/*.csv", "meta/rows/*.json",
                 "manifest.json"]
MANIFEST = "manifest.json"


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def list_files(root: Path, patterns: list[str] = PUSH_PATTERNS) -> list[str]:
    root = Path(root)
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel != MANIFEST and not rel.startswith(".cache/") \
                and any(fnmatch.fnmatchcase(rel, pat) for pat in patterns):
            out.append(rel)
    return sorted(out)


def build_manifest(root: Path, patterns: list[str] = PUSH_PATTERNS, **info) -> dict:
    files = {rel: {"sha256": sha256_file(Path(root) / rel),
                   "bytes": (Path(root) / rel).stat().st_size}
             for rel in list_files(root, patterns)}
    return {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_files": len(files), "total_bytes": sum(f["bytes"] for f in files.values()),
            **info, "files": files}


def verify_manifest(root: Path, manifest: dict, subset: list[str] | None = None) -> list[str]:
    """Problems found (empty list = every listed file present with the same hash)."""
    problems = []
    for rel, meta in manifest["files"].items():
        if subset is not None and not any(fnmatch.fnmatchcase(rel, s) for s in subset):
            continue
        p = Path(root) / rel
        if not p.exists():
            problems.append(f"missing {rel}")
        elif p.stat().st_size != meta["bytes"]:
            problems.append(f"size {rel}: {p.stat().st_size} != {meta['bytes']}")
        elif sha256_file(p) != meta["sha256"]:
            problems.append(f"sha256 {rel}")
    return problems


def get_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("HF_TOKEN is not set (Colab: userdata.get('HF_TOKEN'); box: export it)")
    return tok


def push(root: Path, repo_id: str, token: str, **info) -> dict:
    """Write manifest.json and upload books/meta (resumable, content-addressed)."""
    import json

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise SystemExit(f"{repo_id} is PUBLIC; refusing to push (Nasdaq data must stay private)")
    manifest = build_manifest(root, **info)
    (Path(root) / MANIFEST).write_text(json.dumps(manifest, indent=1))
    api.upload_large_folder(repo_id=repo_id, folder_path=str(root), repo_type="dataset",
                            allow_patterns=PUSH_PATTERNS, private=True)
    return manifest


def pull(root: Path, repo_id: str, token: str, patterns: list[str] | None = None) -> dict:
    """Download (only missing/changed files) and verify against the remote manifest."""
    import json

    from huggingface_hub import snapshot_download

    pats = (patterns or ["books/*/*.parquet", "meta/*", "meta/rows/*"]) + [MANIFEST]
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(root), token=token,
                      allow_patterns=pats)
    manifest = json.loads((Path(root) / MANIFEST).read_text())
    problems = verify_manifest(root, manifest, subset=pats)
    if problems:
        raise SystemExit(f"{len(problems)} files fail the manifest check: {problems[:10]}")
    return manifest
