"""Shared helpers for the second benchmark (bench/clean): public sources, downloads, mesh loaders.

Sources (all public, fetched at run time, pinned):
- PHerc1447 refined human labels + tifxyz meshes: HF dataset YoussefMoNader/ink-8um-pherc1447-surfaces (CC BY-NC 4.0)
- PHerc0846A hand labels + papyrus masks: github.com/jeff-j-chen/HercUeNet (MIT); its 0846A meshes are in the encrypted
  utils/tifxyz_0846A.tar.enc, whose passphrase that repository's README prints (TIFXYZ_PASSPHRASE); it is read from the
  README at run time
- CT: the Vesuvius Challenge open-data bucket (CC BY-NC 4.0)
"""
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ink3d import tifxyz  # noqa: E402

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
HF1447_REV = os.environ.get("HF1447_REV", "7e4d918712a8d8642a6fdeee45b80217c1e98317")
HF1447 = f"https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/{HF1447_REV}"
VOL1447_ID, VOL846_ID = "20250521151220", "20250728152254"
VOL1447 = f"{S3}/PHerc1447/volumes/{VOL1447_ID}-8.640um-1.2m-116keV-masked.zarr"
VOL846 = f"{S3}/PHerc0846A/volumes/{VOL846_ID}-9.362um-1.2m-113keV-masked.zarr"
HERC_COMMIT = os.environ.get("HERC_COMMIT", "9831e7930bbe0f8c899aaa130f2bbd9eff795110")
HERC_RAW = f"https://raw.githubusercontent.com/jeff-j-chen/HercUeNet/{HERC_COMMIT}"
RES_FROM_1447 = 15942      # PHerc1447 reserved z (ink3d/reserved.json z_reserved_from)
TILE = 104                 # tile side in render px (1 px = 1 voxel)
MAX_POINTS = 40000


def fetch(url, dest):
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + f".{os.getpid()}.part")
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
        tmp.replace(dest)
    return dest


def bilinear(g, fy, fx):
    H, W = g.shape[:2]
    y0 = np.floor(fy).astype(np.int64); x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2); x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]; wx = (fx - x0)[..., None]
    o = g[y0, x0] * (1 - wy) * (1 - wx) + g[y0 + 1, x0] * wy * (1 - wx) + g[y0, x0 + 1] * (1 - wy) * wx + g[y0 + 1, x0 + 1] * wy * wx
    o[~inside] = np.nan
    return o


def orient_to_axis(xyz, n, vol_url):
    """Flip n (XYZ grid normals) so that most of them point toward the volume-centre axis (the recto side)."""
    from ink3d.volume import Volume
    Hv, Wv = Volume(vol_url, 0).shape[1:]
    ok = np.isfinite(xyz).all(-1) & np.isfinite(n).all(-1)
    dots = (n[..., 0] * (Wv / 2 - xyz[..., 0]) + n[..., 1] * (Hv / 2 - xyz[..., 1]))[ok]
    agree = float((dots > 0).mean())
    return (n, 1.0, agree) if agree >= 0.5 else (-n, -1.0, agree)


def hf1447_files(seg, cache, labels=True, v8in=False):
    names = ["tifxyz/x.tif", "tifxyz/y.tif", "tifxyz/z.tif", "tifxyz/meta.json"]
    names += ["labels/inklabels.png", "labels/mask.png"] if labels else []
    names += ["predictions/v8in.png"] if v8in else []
    d = Path(cache) / "hf1447" / seg
    for f in names:
        fetch(f"{HF1447}/{seg}/{f}", d / f)
    return d


def hf1447_mesh(seg, cache):
    """HF tifxyz (scale 0.25: vertex (i, j) = render px (4i, 4j)) of PHerc1447 segment seg: xyz (H, W, 3) with NaN where
    undefined, and n = -normals_xyz oriented toward the scroll axis (+n = recto/air side)."""
    import tifffile
    d = hf1447_files(seg, cache, labels=False)
    meta = json.loads((d / "tifxyz/meta.json").read_text())
    assert VOL1447_ID in meta["volume"] and abs(meta["scale"][0] - 0.25) < 1e-6
    x, y, z = (tifffile.imread(d / f"tifxyz/{c}.tif").astype(np.float64) for c in "xyz")
    xyz = np.stack([x, y, z], -1); bad = (x == -1) | (z <= 0) | ~np.isfinite(xyz).all(-1); xyz[bad] = np.nan
    n, sign, agree = orient_to_axis(xyz, -tifxyz.normals_xyz(xyz), VOL1447)
    return xyz, n, {"normal": f"n = {-sign:+.0f}*tifxyz.normals_xyz(HF tifxyz)[..., ::-1] (ZYX), oriented toward the "
                              f"volume-centre axis (agreement {agree:.3f}); +n = recto/air side", "normal_coef": -sign}


def herc_passphrase():
    """TIFXYZ_PASSPHRASE as printed in the HercUeNet README at the pinned commit (env HERC_PASSPHRASE overrides)."""
    if os.environ.get("HERC_PASSPHRASE"):
        return os.environ["HERC_PASSPHRASE"]
    txt = urllib.request.urlopen(f"{HERC_RAW}/README.md", timeout=120).read().decode()
    m = re.search(r'TIFXYZ_PASSPHRASE\s*=\s*"([^"]+)"', txt)
    if not m:
        raise SystemExit("HercUeNet README: TIFXYZ_PASSPHRASE not found")
    return m.group(1)


def mesh846_dir(cache):
    """Download and decrypt utils/tifxyz_0846A.tar.enc (openssl enc -aes-256-cbc -pbkdf2 -iter 600000) into
    CACHE/mesh846; returns the directory holding one tifxyz folder per mesh."""
    out = Path(cache) / "mesh846"
    if not (out / "tifxyz").is_dir():
        enc = fetch(f"{HERC_RAW}/utils/tifxyz_0846A.tar.enc", Path(cache) / "tifxyz_0846A.tar.enc")
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TIFXYZ_PW=herc_passphrase())
        dec = subprocess.run(["openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2", "-iter", "600000", "-pass", "env:TIFXYZ_PW", "-in", str(enc)],
                             env=env, check=True, capture_output=True).stdout
        subprocess.run(["tar", "-xf", "-", "-C", str(out)], input=dec, check=True)
    return out / "tifxyz"


# 846A label name -> (mesh dir in the archive, render id (mask name), ccw quarter turns of the render)
SHEETS846 = {
    "20261012073244": ("auto_grown_20261012073244544_abf", "20261012073244", 0),
    "20260921094413": ("auto_grown_20260921094413486_flatboi", "20260921094413", 0),
    "20261012065813": ("auto_grown_20261012065803387_straight_abf_m28", "20261012065812", 0),
    "20261012065817": ("auto_grown_20261012065803387_straightened2_abf_in_1", "20261012065816", 2),
    "20261012065819": ("auto_grown_20261012065803387_straightened2_abf_out_1", "20261012065818", 2),
    "20261012065821": ("auto_grown_20261012065803387_straightened2_abf_out_2", "20261012065820", 2),
    "20261012065823": ("auto_grown_20261012065803387_straightened2_abf_out_3", "20261012065822", 2),
}


def mesh846(name, cache):
    """Mesh of an 846A sheet on HercUeNet's render grid: rot90(grid, turns) -> crop valid bbox +-8 -> render size
    ((gh-1)*20+1, (gw-1)*20+1); label px (r, c) -> grid ((r+.5)*gh/H-.5, (c+.5)*gw/W-.5). Returns xyz (NaN where
    undefined), valid, (H, W), to_grid."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    mesh, _, turns = SHEETS846[name]
    d = mesh846_dir(cache) / mesh
    X, Y, Z = (np.array(Image.open(d / f"{c}.tif")).astype(np.float32) for c in "xyz")
    valid = (X != -1) & (Y != -1) & (Z != -1)
    if turns:
        X, Y, Z, valid = (np.ascontiguousarray(np.rot90(g, turns)) for g in (X, Y, Z, valid))
    ys, xs = np.where(valid)
    y0 = max(0, ys.min() - 8); y1 = min(valid.shape[0], ys.max() + 9); x0 = max(0, xs.min() - 8); x1 = min(valid.shape[1], xs.max() + 9)
    X, Y, Z, valid = X[y0:y1, x0:x1], Y[y0:y1, x0:x1], Z[y0:y1, x0:x1], valid[y0:y1, x0:x1]
    gh, gw = X.shape
    H = int(round((gh - 1) * 20.0)) + 1; W = int(round((gw - 1) * 20.0)) + 1
    xyz = np.stack([X, Y, Z], -1).astype(np.float64); xyz[~valid] = np.nan
    return xyz, valid, (H, W), (lambda r, c: ((r + 0.5) * gh / H - 0.5, (c + 0.5) * gw / W - 0.5))


def save_points(path, P, N, ink, ys, xs, tid, meta, **extra):
    np.savez_compressed(path, zyx=P.astype(np.float32), n=N.astype(np.float32), ink=ink, grid_yx=np.stack([ys, xs], -1).astype(np.int32),
                        tile=tid.astype(np.int16), meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **extra)


def tile_points(tiles, xyz_fn, n_fn, keep):
    """Points of 104-px tiles: render px -> mesh positions / normals (ZYX), keep-mask, subsample to MAX_POINTS (seed 0)."""
    ys, xs, tid = [], [], []
    for k, (y, x, _) in enumerate(tiles):
        yy, xx = np.meshgrid(np.arange(y, y + TILE), np.arange(x, x + TILE), indexing="ij")
        ys.append(yy.ravel()); xs.append(xx.ravel()); tid.append(np.full(yy.size, k))
    ys = np.concatenate(ys); xs = np.concatenate(xs); tid = np.concatenate(tid)
    P = xyz_fn(ys, xs)[..., ::-1]; N = n_fn(ys, xs)[..., ::-1]
    N = N / np.linalg.norm(N, axis=-1, keepdims=True)
    ok = np.isfinite(P).all(-1) & np.isfinite(N).all(-1) & keep[ys, xs]
    ys, xs, tid, P, N = ys[ok], xs[ok], tid[ok], P[ok], N[ok]
    if len(ys) > MAX_POINTS:
        k = np.sort(np.random.default_rng(0).choice(len(ys), MAX_POINTS, replace=False)); ys, xs, tid, P, N = ys[k], xs[k], tid[k], P[k], N[k]
    return ys, xs, tid, P, N


def ct_tile_diagnostics(vol_url, P, N, ink, tid, ts=range(-8, 9)):
    """Per tile: mean CT profile along n and AUC of the raw CT at offsets t (reads one 256^3 crop per tile)."""
    import torch
    from ink3d.evaluate import roc_auc
    from ink3d.geom import sample_points
    from ink3d.volume import Volume
    vol = Volume(vol_url, 0); per = {}
    for k in np.unique(tid):
        m = tid == k
        o = np.round(P[m].mean(0)).astype(int) - 128
        ct = torch.from_numpy(vol.read(*o, 256, 256, 256).astype(np.float32))
        p = torch.from_numpy((P[m] - o).astype(np.float32)); n = torch.from_numpy(N[m].astype(np.float32))
        s = {t: sample_points(ct, p + t * n).numpy() for t in ts}
        per[int(k)] = {"ink": round(float(ink[m].mean()), 3), "ct_profile": {t: round(float(v.mean()), 1) for t, v in s.items()},
                       "auc_ct_at_t": {t: round(roc_auc(v, ink[m]), 3) for t, v in s.items() if t % 2 == 0 and abs(t) <= 6}}
    return per
