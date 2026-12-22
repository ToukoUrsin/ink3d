#!/usr/bin/env python3
"""Download the public files listed in data_manifest.json (about 2.5 GB) and check them. Finished files are skipped."""
import argparse
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def is_present(item, root):
    """True if the file is on disk with the expected size."""
    path = root / item["path"]
    return path.is_file() and path.stat().st_size == item["bytes"]


def fetch(item, root):
    """Download one file unless it is present, then verify its checksum if the manifest has one."""
    path = root / item["path"]
    if not is_present(item, root):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        request = urllib.request.Request(item["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as r, open(tmp, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        if tmp.stat().st_size != item["bytes"]:
            raise RuntimeError(f"{item['url']}: {tmp.stat().st_size} bytes, expected {item['bytes']}")
        os.replace(tmp, path)
    if "sha256" in item and hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise RuntimeError(f"{path}: checksum differs (the publisher may have changed the file)")


def main():
    """Fetch or check everything in the manifest."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--check", action="store_true", help="only verify files already on disk")
    args = p.parse_args()
    items = json.loads((HERE / "data_manifest.json").read_text())
    if args.check:
        missing = [item["path"] for item in items if not is_present(item, args.data)]
        if missing:
            raise SystemExit(f"{len(missing)} files missing or wrong size, e.g. {missing[0]}")
    with ThreadPoolExecutor(6) as pool:
        for job in [pool.submit(fetch, i, args.data) for i in items]:
            job.result()
    zgroup = args.data / "p0841/ct.zarr/.zgroup"
    if not zgroup.is_file():
        zgroup.write_text('{"zarr_format": 2}')
    print(len(items), "files ready in", args.data)


if __name__ == "__main__":
    main()
