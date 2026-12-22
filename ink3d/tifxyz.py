"""Minimal tifxyz reader (x.tif, y.tif, z.tif, meta.json) without the C++ vc_reader, and the open-data S3 helpers the
benchmarks use to find and sample segment meshes (s3_list, canvas_to_grid, bilinear)."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np


def fetch(url_dir: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        p = dest / name
        if not p.exists():
            tmp = Path(f"{p}.{os.getpid()}.part")
            with urllib.request.urlopen(f"{url_dir.rstrip('/')}/{name}") as r, open(tmp, "wb") as f:
                f.write(r.read())
            tmp.replace(p)
    return dest


def read(path: str | Path) -> tuple[np.ndarray, float, dict]:
    """Stored grid as (H,W,3) XYZ float64 with NaN where undefined; grid scale (stored cells per full-res pixel)."""
    import tifffile
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text())
    x, y, z = (tifffile.imread(p / f"{c}.tif").astype(np.float64) for c in "xyz")
    xyz = np.stack([x, y, z], -1)
    bad = (x == -1) | (z <= 0) | ~np.isfinite(xyz).all(-1)
    xyz[bad] = np.nan
    sc = meta.get("scale", [1.0, 1.0])
    return xyz, float(sc[0]), meta


def normals_xyz(xyz: np.ndarray) -> np.ndarray:
    n = np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


def s3_list(prefix: str, delimiter: str | None = "/") -> tuple[list[str], list[str]]:
    keys, prefixes, token = [], [], None
    while True:
        url = f"{S3}/?list-type=2&prefix={prefix}" + (f"&delimiter={delimiter}" if delimiter else "")
        if token:
            url += "&continuation-token=" + urllib.request.quote(token)
        xml = urllib.request.urlopen(url).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        prefixes += re.findall(r"<Prefix>([^<]+)</Prefix>", xml)[1:] if delimiter else []
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys, prefixes
        token = m.group(1)


def canvas_to_grid(c, n_grid, scale):
    """Inverse of the render canvas map used by #2877/inkbench: canvas px -> stored-grid index."""
    return (c + 0.5 - round(n_grid / scale) / 2) * scale + n_grid / 2


def _bilinear(g, fy, fx):
    H, W = g.shape[:2]
    y0 = np.floor(fy).astype(np.int64); x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2); x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]; wx = (fx - x0)[..., None]
    o = g[y0, x0] * (1 - wy) * (1 - wx) + g[y0 + 1, x0] * wy * (1 - wx) + g[y0, x0 + 1] * (1 - wy) * wx + g[y0 + 1, x0 + 1] * wy * wx
    o[~inside] = np.nan
    return o


bilinear = _bilinear
