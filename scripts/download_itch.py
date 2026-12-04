"""Download the Phase 1 Nasdaq TotalView-ITCH 5.0 sample files (M0).

Lists the Nasdaq directory first to find the exact file names for the configured
days (S + MMDDYY + -v50*.gz), then downloads each one with HTTP Range resume into
`paths.raw`. A file is complete only when its size equals the server's
Content-Length; partial data lives in `<name>.part` until then. Idempotent:
complete files are skipped unless --force.

    python scripts/download_itch.py --runtime box --list-only
    python scripts/download_itch.py --runtime box --days 2025-12-12 --limit-bytes 10000000
    python scripts/download_itch.py --runtime box
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import quote, urljoin

from lobpred.config import add_config_args, config_from_args

CHUNK = 8 << 20
UA = {"User-Agent": "lobpred-downloader/0.1"}


def file_prefix(day: str) -> str:
    """'2025-12-08' -> 'S120825' (Nasdaq naming: S + MMDDYY)."""
    return "S" + date.fromisoformat(day).strftime("%m%d%y")


def list_directory(base_url: str) -> list[str]:
    req = urllib.request.Request(base_url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode("latin-1")
    return sorted(set(re.findall(r"S\d{6}-v50[^\"<>/]*?\.gz|\d{8}\.NASDAQ_ITCH50\.gz", html)))


def resolve_names(days: list[str], listing: list[str]) -> dict[str, str]:
    out = {}
    for d in days:
        archive = date.fromisoformat(d).strftime("%m%d%Y") + ".NASDAQ_ITCH50.gz"   # 2018-2020 samples
        hits = [n for n in listing if (n.startswith(file_prefix(d) + "-") and n.endswith(".gz"))
                or n == archive]
        if len(hits) != 1:
            raise SystemExit(f"{d}: expected exactly one file for {file_prefix(d)} / {archive}, "
                             f"found {hits}")
        out[d] = hits[0]
    return out


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def download(url: str, dest: Path, size: int, limit_bytes: int | None = None,
             retries: int = 20) -> bool:
    """Resumable download to dest.part, renamed to dest when size matches.

    Returns True when the full file is present. With limit_bytes, stops early
    (smoke test) and leaves the .part file for a later resume.
    """
    part = dest.with_name(dest.name + ".part")
    target = size if limit_bytes is None else min(size, limit_bytes)
    t0, start_have = time.time(), (part.stat().st_size if part.exists() else 0)
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            print(f"  {part.name} larger than remote ({have} > {size}); restarting")
            part.unlink()
            have = 0
        if have >= target:
            break
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as f:
                if have and r.status != 206:
                    raise IOError(f"server ignored Range (status {r.status})")
                last = time.time()
                while have < target:
                    buf = r.read(min(CHUNK, target - have))
                    if not buf:
                        break
                    f.write(buf)
                    have += len(buf)
                    if time.time() - last > 10:
                        mbps = (have - start_have) / (time.time() - t0) / 1e6
                        print(f"  {dest.name}: {have / 1e9:.2f}/{size / 1e9:.2f} GB "
                              f"({mbps:.1f} MB/s)", flush=True)
                        last = time.time()
        except (OSError, IOError) as e:
            wait = min(60, 2 ** attempt)
            print(f"  error ({e}); retry {attempt + 1}/{retries} in {wait}s", flush=True)
            time.sleep(wait)
    have = part.stat().st_size if part.exists() else 0
    if have == size:
        part.replace(dest)
        return True
    if limit_bytes is not None and have >= target:
        print(f"  stopped at --limit-bytes ({have} bytes in {part.name})")
        return False
    raise SystemExit(f"{dest.name}: incomplete after {retries} attempts ({have}/{size} bytes)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--days", nargs="+", help="subset of configured days (YYYY-MM-DD)")
    p.add_argument("--oop", action="store_true",
                   help="also allow/download the out-of-period days (oop.days, e.g. 2019-12-30)")
    p.add_argument("--list-only", action="store_true", help="resolve names and sizes, no download")
    p.add_argument("--limit-bytes", type=float, help="stop each file after N bytes (smoke test)")
    p.add_argument("--force", action="store_true", help="re-download complete files")
    args = p.parse_args(argv)
    cfg = config_from_args(args)

    t0 = time.time()
    base = cfg["data"]["itch_base_url"]
    all_days = [d for split in ("train", "val", "test") for d in cfg["data"]["days"][split]]
    oop_days = list(cfg.get("oop", {}).get("days") or []) if args.oop else []
    days = args.days or all_days + oop_days
    unknown = set(days) - set(all_days) - set(oop_days)
    if unknown:
        raise SystemExit(f"days not in config: {sorted(unknown)}")

    listing = list_directory(base)
    names = resolve_names(days, listing)
    raw = cfg["paths"]["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    limit = int(args.limit_bytes) if args.limit_bytes else None

    for d in days:
        name = names[d]
        url = urljoin(base, quote(name))
        size = remote_size(url)
        dest = raw / name
        print(f"{d}  {name}  {size / 1e9:.2f} GB  -> {dest}", flush=True)
        if args.list_only:
            continue
        if dest.exists() and not args.force:
            if dest.stat().st_size == size:
                print("  complete, skipping")
                continue
            print(f"  size mismatch ({dest.stat().st_size} != {size}); re-downloading")
            dest.unlink()
        elif dest.exists():
            dest.unlink()
        if args.force:
            dest.with_name(name + ".part").unlink(missing_ok=True)
        if download(url, dest, size, limit):
            print(f"  done, size verified ({size} bytes)")
    print(f"wall time {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
