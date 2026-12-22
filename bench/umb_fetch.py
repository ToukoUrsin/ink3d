"""Download one OME-Zarr pyramid level (uncompressed zarr v2 chunks over HTTP) for z < ZMAX (level-0 voxels) into a .npy.
Slices at/above ZMAX are never kept (reserved-region guard: pass the volume's z_reserved_from).
  python bench/umb_fetch.py URL LEVEL ZMAX OUT.npy [--threads 48]"""
import argparse, json, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("url"); ap.add_argument("level", type=int); ap.add_argument("zmax", type=int); ap.add_argument("out")
ap.add_argument("--threads", type=int, default=48)
a = ap.parse_args()
base = a.url.rstrip("/") + f"/{a.level}"
meta = json.loads(urllib.request.urlopen(base + "/.zarray").read())
assert meta["compressor"] is None and meta["dtype"] == "|u1", meta
Z, Y, X = meta["shape"]; cz, cy, cx = meta["chunks"]; sep = meta.get("dimension_separator", ".")
f = 1 << a.level
zk = min(Z, a.zmax // f)                      # level-L slices k with 8k+8 <= zmax are kept
arr = np.zeros((zk, Y, X), np.uint8)
def get(idx):
    iz, iy, ix = idx
    key = sep.join(map(str, idx))
    for t in range(5):
        try:
            b = urllib.request.urlopen(f"{base}/{key}", timeout=120).read(); break
        except urllib.error.HTTPError as e:
            if e.code == 404: return
            if t == 4: raise
        except Exception:
            if t == 4: raise
    c = np.frombuffer(b, np.uint8).reshape(cz, cy, cx)
    z0, y0, x0 = iz * cz, iy * cy, ix * cx
    z1, y1, x1 = min(zk, z0 + cz), min(Y, y0 + cy), min(X, x0 + cx)
    if z1 > z0:
        arr[z0:z1, y0:y1, x0:x1] = c[: z1 - z0, : y1 - y0, : x1 - x0]
jobs = [(iz, iy, ix) for iz in range((zk + cz - 1) // cz) for iy in range((Y + cy - 1) // cy) for ix in range((X + cx - 1) // cx)]
with ThreadPoolExecutor(a.threads) as ex:
    list(ex.map(get, jobs))
np.save(a.out, arr)
print(json.dumps({"url": a.url, "level": a.level, "shape_full": [Z, Y, X], "kept_z": zk, "zmax_l0": a.zmax, "chunks": len(jobs)}), flush=True)