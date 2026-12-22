"""Sample an external 3D ink prediction (yuichi916/vesuvius-ink3d benchmark zarrs: uint8, 0 = missing, p = (v-1)/254,
attr origin_zyx) at our #2877 points and offsets, and save npz in bench0841 format for metrics/ensembles.
  python bench/sample_ext.py EXT_DIR TAG OUT_PREFIX [--cache CACHE]"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np, zarr, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench0841 import SEGMENTS, OFFSETS, segment_points
from ink3d.geom import sample_points
ap = argparse.ArgumentParser(); ap.add_argument("ext"); ap.add_argument("tag"); ap.add_argument("out"); ap.add_argument("--cache", default="cache0841")
a = ap.parse_args()
arrs = []
for p in sorted(glob.glob(f"{a.ext}/{a.tag}_*.zarr")):
    z = zarr.open_array(p, mode="r"); o = np.array(z.attrs["origin_zyx"]); arrs.append((o, np.asarray(z[:])))
print("volumes", len(arrs))
for seg in SEGMENTS:
    P = segment_points(seg, Path(a.cache)); Z = P["zyx"]; N = P["n"]
    v = np.full((len(OFFSETS), len(Z)), np.nan, np.float32)
    for o, arr in arrs:
        sh = np.array(arr.shape)
        inb = ((Z - o >= 6) & (Z - o < sh - 6)).all(1)
        if not inb.any(): continue
        t = torch.from_numpy(arr.astype(np.float32))
        prob = torch.where(t > 0, (t - 1) / 254, torch.full_like(t, float("nan")))
        pz = torch.from_numpy((Z[inb] - o).astype(np.float32)); nz = torch.from_numpy(N[inb].astype(np.float32))
        for i, off in enumerate(OFFSETS):
            v[i, inb] = sample_points(prob, pz + off * nz).numpy()
    print(seg, "covered", float(np.isfinite(v[OFFSETS.index(0)]).mean()))
    np.savez_compressed(f"{a.out}.{seg[:14]}.{a.tag}.npz", v=v, ink=P["ink"], grid_yx=P["grid_yx"])
