"""Second benchmark, PHerc1447 tile point sets (bench0841 --points format) from refined human labels that are not in the
official S3 ink labels: HF YoussefMoNader/ink-8um-pherc1447-surfaces (CC BY-NC 4.0), segments w058 / w060, PHerc1447
8.64 um scan, z below the reserved start (15942).

Per segment: 4 tiles of 104 x 104 render px (1 px = 1 voxel) inside the certainty mask (>= 99.5 % masked, mesh defined),
ink fraction 0.15-0.6 (closest to 0.35 first), >= 400 px apart (L1), z < 15942 - 300; every masked px of the tiles,
subsampled to 40,000 points (seed 0). ink = label > 127. Normal: -tifxyz.normals_xyz oriented toward the volume-centre
axis (+n = recto/air side). Also stored: ref_v8in = the dataset's own 2D prediction (predictions/v8in.png, base v8-in,
on the label grid) at the points, per-tile CT profiles and raw-CT AUCs (meta), unless --no-ct.

  python bench/clean/build_1447_tiles.py OUT_DIR [--cache CACHE] [--segments w058 w060] [--no-ct]
writes OUT_DIR/PHerc1447_<seg>.npz (zyx, n, ink, grid_yx, tile, ref_v8in, ref_rv3 = NaN, meta json bytes).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (HF1447, HF1447_REV, RES_FROM_1447, TILE, VOL1447, VOL1447_ID, bilinear, ct_tile_diagnostics,  # noqa: E402
                    hf1447_files, hf1447_mesh, save_points, tile_points)


def pick_tiles(lab, msk, xyz, n_tiles=4):
    H, W = lab.shape
    cands = []
    for y in range(0, H - TILE, TILE // 2):
        for x in range(0, W - TILE, TILE // 2):
            if msk[y:y + TILE, x:x + TILE].mean() < 0.995:
                continue
            g = xyz[y // 4:(y + TILE) // 4 + 1, x // 4:(x + TILE) // 4 + 1]
            if not np.isfinite(g).all() or g[..., 2].max() > RES_FROM_1447 - 300:
                continue
            f = lab[y:y + TILE, x:x + TILE].mean()
            if 0.15 <= f <= 0.6:
                cands.append((abs(f - 0.35), y, x, f))
    cands.sort()
    chosen = []
    for _, y, x, f in cands:
        if all(abs(y - a) + abs(x - b) >= 400 for a, b, _ in chosen):
            chosen.append((y, x, f))
        if len(chosen) >= n_tiles:
            break
    return chosen


def build(seg, out, cache, ct=True):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    d = hf1447_files(seg, cache, labels=True, v8in=True)
    xyz, n, nmeta = hf1447_mesh(seg, cache)
    lab = np.asarray(Image.open(d / "labels/inklabels.png").convert("L")) > 127
    msk = np.asarray(Image.open(d / "labels/mask.png").convert("L")) > 0
    tiles = pick_tiles(lab, msk, xyz)
    ys, xs, tid, P, N = tile_points(tiles, lambda y, x: bilinear(xyz, y * 0.25, x * 0.25), lambda y, x: bilinear(n, y * 0.25, x * 0.25), msk)
    ink = lab[ys, xs]
    assert P[:, 0].max() < RES_FROM_1447, "reserved z"
    v8 = np.asarray(Image.open(d / "predictions/v8in.png").convert("L")).astype(np.float32) / 255
    ref_v8in = v8[ys, xs]
    from ink3d.evaluate import roc_auc
    meta = {"scroll": "PHerc1447", "segment": seg, "volume": VOL1447, "volid": VOL1447_ID, "spacing_um": 8.64,
            "source": f"{HF1447}/{seg}/labels/inklabels.png (> 127 = ink) + labels/mask.png (certainty mask); refined human labels",
            "hf_revision": HF1447_REV, "licence": "CC BY-NC 4.0", "not_in_official_s3_inklabels": True, **nmeta,
            "tiles_render_yx": [[int(a), int(b), round(float(f), 3)] for a, b, f in tiles], "tile": TILE, "points": int(len(ys)),
            "ink_fraction": float(ink.mean()), "z_range": [float(P[:, 0].min()), float(P[:, 0].max())], "reserved_from_z": RES_FROM_1447,
            "ref_v8in_note": "HF predictions/v8in.png (base v8-in, not trained on PHerc1447) on the label grid (exact)",
            "ref_v8in_auc": round(roc_auc(ref_v8in, ink), 3),
            "ref_v8in_auc_per_tile": [round(roc_auc(ref_v8in[tid == k], ink[tid == k]), 3) for k in range(len(tiles))],
            "ref_rv3": "not built: the S3 copy of these meshes is a different saved state from the HF mesh the labels were drawn on",
            "mesh_position_note": "the HF spiral-fit mesh is not always on the recto face (per-tile CT profiles); score with a band along n"}
    if ct:
        meta["per_tile_ct"] = ct_tile_diagnostics(VOL1447, P, N, ink, tid)
    save_points(Path(out) / f"PHerc1447_{seg}.npz", P, N, ink, ys, xs, tid, meta, ref_v8in=ref_v8in,
                ref_rv3=np.full(len(ys), np.nan, np.float32))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("per_tile_ct", "source")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--cache", default="cache_clean")
    ap.add_argument("--segments", nargs="+", default=["w058", "w060"]); ap.add_argument("--no-ct", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for s in a.segments:
        build(s, a.out, a.cache, ct=not a.no_ct)
