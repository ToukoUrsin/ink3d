"""D1: segment-anchored 3D targets from published 9 um teacher maps on S3 (no GPU).

For each public segment of a (non-reserved) volume: the '-on-{volid}' tifxyz mesh + the teacher ink maps on its
render canvas (reader-v3, reader-v4, argus-v3, ink9um-s43) -> z-scored logit mean -> splat into crops around the mesh
(targets.segment_targets). Every crop passes volume.assert_trainable before any read.

  python -m dev.student.build_d1 --sample PHerc0814 --volid 20250804134230 --spacing-um 9.362 --out data/d1 --crops-per-seg 40
"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np

from ink3d import tifxyz
from ink3d.tifxyz import S3, _bilinear, canvas_to_grid, s3_list  # noqa: F401 (moved to ink3d/tifxyz.py)
from ink3d.volume import Volume, assert_trainable

from .targets import save_sample, segment_targets

MODELS = ("reader-v3", "reader-v4", "argus-v3", "ink9um")


def fuse_maps(maps: list[np.ndarray], valid: np.ndarray) -> np.ndarray:
    zs = []
    for m in maps:
        p = np.clip(m.astype(np.float32) / 255.0, 1e-3, 1 - 1e-3)
        lg = np.log(p / (1 - p))
        v = lg[valid]
        zs.append((lg - v.mean()) / max(v.std(), 1e-3))
    z = np.mean(zs, 0)
    return 1 / (1 + np.exp(-1.5 * z))   # calibrated-ish: z=0 -> 0.5


def orient_to_axis(xyz_grid: np.ndarray, n_xyz: np.ndarray, axis_yx) -> np.ndarray:
    ok = np.isfinite(n_xyz).all(-1)
    radial = np.zeros_like(n_xyz)
    radial[..., 1] = axis_yx[0] - xyz_grid[..., 1]
    radial[..., 0] = axis_yx[1] - xyz_grid[..., 0]
    s = np.sign(np.nansum((n_xyz * radial)[ok]))
    return n_xyz * (s if s != 0 else 1)


def build_segment(sample, seg_prefix, volid, vol: Volume, spacing_um, out: Path, crops_per_seg, crop, rng, cache: Path):
    seg = seg_prefix.rstrip("/").rsplit("/", 1)[-1]
    keys, _ = s3_list(seg_prefix + "mesh/", None)
    mesh = sorted({k.rsplit("/", 1)[0] for k in keys if f"-on-{volid}" in k and k.endswith("x.tif") and "intermediate" not in k})
    maps = [k for k in s3_list(seg_prefix + "ink-detection/", None)[0] if volid in k and k.endswith(".tif")]
    maps = [k for k in maps if any(m in k for m in MODELS)]
    if not mesh or not maps:
        return {"segment": seg, "skipped": "no mesh or maps"}
    d = tifxyz.fetch(f"{S3}/{mesh[0]}", cache / seg / "mesh")
    xyz, s, meta = tifxyz.read(d)
    import tifffile
    arrs = []
    for k in maps:
        f = cache / seg / k.rsplit("/", 1)[-1]
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.name + f".{os.getpid()}.part")
            tmp.write_bytes(urllib.request.urlopen(f"{S3}/{k}").read())
            tmp.replace(f)
        arrs.append(tifffile.imread(f))
    shape = arrs[0].shape
    arrs = [a for a in arrs if a.shape == shape]
    H, W = xyz.shape[:2]
    Hc, Wc = shape
    exp = (round(H / s), round(W / s))
    if abs(exp[0] - Hc) > 2 or abs(exp[1] - Wc) > 2:
        return {"segment": seg, "skipped": f"canvas {shape} vs expected {exp}"}
    D, Hv, Wv = vol.shape
    # recto side = -dP/dU x dP/dV (tifxyz convention; on PHerc0841 w00 this points to the scroll centre for 84% of
    # cells). Geometric sign is used, not the axis, so flat fragments (0009B, 0343P) are oriented correctly too.
    n = -tifxyz.normals_xyz(xyz)
    agree = float(np.nanmean(np.sign(np.sum(n * orient_to_axis(xyz, n, (Hv / 2, Wv / 2)), -1))))
    cov = np.any([a > 0 for a in arrs], 0)
    prob = fuse_maps(arrs, cov)
    cy, cx = np.nonzero(cov[::16, ::16]); cy *= 16; cx *= 16
    if len(cy) == 0:
        return {"segment": seg, "skipped": "no coverage"}
    made = []
    for i in rng.choice(len(cy), size=min(crops_per_seg, len(cy)), replace=False):
        gy, gx = canvas_to_grid(cy[i], H, s), canvas_to_grid(cx[i], W, s)
        gi, gj = int(np.clip(round(gy), 0, H - 1)), int(np.clip(round(gx), 0, W - 1))
        if not np.isfinite(xyz[gi, gj]).all():
            continue
        cz, cyy, cxx = xyz[gi, gj][::-1]
        z0, y0, x0 = int(cz) - crop // 2, int(cyy) - crop // 2, int(cxx) - crop // 2
        bbox = (z0, y0, x0, z0 + crop, y0 + crop, x0 + crop)
        try:
            assert_trainable(vol.url, bbox, vol.level)
        except Exception as e:
            if e.__class__.__name__ == "ReservedRegionError":
                continue
            raise
        # stored-grid cells inside the crop (+margin) -> canvas window -> full-res points
        inb = np.isfinite(xyz).all(-1) & (np.abs(xyz[..., 2] - cz) < crop) & (np.abs(xyz[..., 1] - cyy) < crop) & (np.abs(xyz[..., 0] - cxx) < crop)
        gi_all, gj_all = np.nonzero(inb)
        c0y = int(max(0, np.floor((gi_all.min() - H / 2) / s + exp[0] / 2 - 0.5) - 2)); c1y = int(min(Hc, np.ceil((gi_all.max() - H / 2) / s + exp[0] / 2 - 0.5) + 3))
        c0x = int(max(0, np.floor((gj_all.min() - W / 2) / s + exp[1] / 2 - 0.5) - 2)); c1x = int(min(Wc, np.ceil((gj_all.max() - W / 2) / s + exp[1] / 2 - 0.5) + 3))
        yy, xx = np.meshgrid(np.arange(c0y, c1y), np.arange(c0x, c1x), indexing="ij")
        fy, fx = canvas_to_grid(yy, H, s), canvas_to_grid(xx, W, s)
        from ink3d.geom import sample_points  # noqa
        P = _bilinear(xyz, fy, fx)[..., ::-1]
        N = _bilinear(n, fy, fx)[..., ::-1]
        N = N / np.linalg.norm(N, axis=-1, keepdims=True)
        pr = prob[c0y:c1y, c0x:c1x]
        valid = np.isfinite(P).all(-1) & np.isfinite(N).all(-1) & cov[c0y:c1y, c0x:c1x]
        P = np.where(valid[..., None], P, 0); N = np.where(valid[..., None], N, 0)
        ct = vol.read(z0, y0, x0, crop, crop, crop)
        if (ct > 0).mean() < 0.05:
            continue
        smp = segment_targets(ct, (z0, y0, x0), P.astype(np.float32), N.astype(np.float32), pr.astype(np.float32), valid)
        name = f"{sample}_{seg}_{z0}_{y0}_{x0}.npz"
        save_sample(out / name, smp, {"sample": sample, "volume": vol.url, "volid": volid, "segment": seg, "bbox": list(bbox),
                                      "spacing_um": spacing_um, "has_sheet": False, "maps": [k.rsplit("/", 1)[-1] for k in maps], "source": "D1"})
        made.append(name)
    return {"segment": seg, "crops": len(made), "maps": len(arrs), "normal_axis_agreement": round(agree, 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--volid", required=True)
    ap.add_argument("--spacing-um", type=float, required=True)
    ap.add_argument("--volume-url", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops-per-seg", type=int, default=40)
    ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--segments", nargs="*", default=None)
    ap.add_argument("--cache", default="cache_d1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    url = a.volume_url
    if not url:
        _, vols = s3_list(f"{a.sample}/volumes/")
        url = next(f"{S3}/{p.rstrip('/')}" for p in vols if p.split("/")[-2].startswith(a.volid) and p.rstrip("/").endswith("masked.zarr") and "vcd3d" not in p)
    vol = Volume(url, 0)
    _, segs = s3_list(f"{a.sample}/segments/")
    if a.segments:
        segs = [p for p in segs if any(s in p for s in a.segments)]
    rng = np.random.default_rng(a.seed)
    log = []
    for p in segs:
        try:
            r = build_segment(a.sample, p, a.volid, vol, a.spacing_um, out, a.crops_per_seg, a.crop, rng, Path(a.cache))
        except Exception as e:  # keep going; reserved-region errors are re-raised
            if e.__class__.__name__ == "ReservedRegionError":
                r = {"segment": p, "skipped": f"reserved: {e}"}
            else:
                r = {"segment": p, "error": repr(e)[:300]}
        print(json.dumps(r), flush=True)
        log.append(r)
    (out / f"build_{a.sample}_{a.volid}.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
