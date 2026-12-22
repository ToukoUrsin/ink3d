"""Second benchmark, PHerc0846A point sets (bench0841 --points format) from the First Letters winner's hand labels
(github.com/jeff-j-chen/HercUeNet, MIT; CT CC BY-NC 4.0). PHerc0846A is not a reserved scroll; 9.362 um scan.

Per sheet (7 sheets, bench/clean/common.SHEETS846): label = dilated_inklabels/0846a_inklabels/<name>.png
(>= 200 = ink, 0 = no ink, 1..199 excluded), papyrus mask = masks/<render id>.png, mesh from the repository's encrypted
utils/tifxyz_0846A.tar.enc (passphrase printed in its README, read at run time), mapped to HercUeNet's render grid.
4 tiles of 104 x 104 px inside the mask (>= 99.5 % papyrus, >= 90 % labelled), ink fraction 0.12-0.6 (closest to
0.3 first), >= 400 px apart (L1); every labelled px of the tiles, subsampled to 40,000 points (seed 0). Normal:
-tifxyz.normals_xyz oriented toward the volume-centre axis (+n = recto/air side). Per-tile CT profiles and raw-CT AUCs in
meta unless --no-ct.

  python bench/clean/build_846a.py OUT_DIR [--cache CACHE] [--sheets NAME ...] [--no-ct]
writes OUT_DIR/PHerc0846A_<name>.npz (zyx, n, ink, grid_yx, tile, ref_rv3 = NaN, meta json bytes).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (HERC_COMMIT, HERC_RAW, SHEETS846, TILE, VOL846, VOL846_ID, bilinear, ct_tile_diagnostics, fetch,  # noqa: E402
                    mesh846, orient_to_axis, save_points, tile_points)
from ink3d import tifxyz  # noqa: E402


def build(name, out, cache, ct=True):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    mesh, rid, turns = SHEETS846[name]
    xyz, valid, (H, W), to_grid = mesh846(name, cache)
    lab = np.asarray(Image.open(fetch(f"{HERC_RAW}/dilated_inklabels/0846a_inklabels/{name}.png", Path(cache) / "herc" / f"lab_{name}.png")).convert("L"))
    msk = np.asarray(Image.open(fetch(f"{HERC_RAW}/masks/{rid}.png", Path(cache) / "herc" / f"mask_{rid}.png")).convert("L"))
    info = {"name": name, "render_HW": [H, W], "label_shape": list(lab.shape), "mask_shape": list(msk.shape)}
    if lab.shape != (H, W) or msk.shape != (H, W):
        raise SystemExit(f"render size mismatch: {info}")
    try:                                   # diagnostic only: papyrus mask vs the re-derived valid mask
        import cv2
        vu = cv2.resize(valid.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.999
        info["mask_iou_vs_mesh"] = round(float((vu & (msk > 0)).sum() / max((vu | (msk > 0)).sum(), 1)), 4)
    except ImportError:
        pass
    ink = lab >= 200; paper = msk > 0; sup = paper & ((lab == 0) | (lab >= 200))
    n, sign, agree = orient_to_axis(xyz, -tifxyz.normals_xyz(xyz), VOL846)
    cands = []
    for y in range(0, H - TILE, TILE // 2):
        for x in range(0, W - TILE, TILE // 2):
            if paper[y:y + TILE, x:x + TILE].mean() < 0.995 or sup[y:y + TILE, x:x + TILE].mean() < 0.9:
                continue
            f = ink[y:y + TILE, x:x + TILE].mean()
            if 0.12 <= f <= 0.6:
                cands.append((abs(f - 0.3), y, x, f))
    cands.sort(); tiles = []
    for _, y, x, f in cands:
        if all(abs(y - a) + abs(x - b) >= 400 for a, b, _ in tiles):
            tiles.append((y, x, f))
        if len(tiles) >= 4:
            break
    if not tiles:
        print(json.dumps({"name": name, "skip": "no tile"})); return
    ys, xs, tid, P, N = tile_points(tiles, lambda y, x: bilinear(xyz, *to_grid(y, x)), lambda y, x: bilinear(n, *to_grid(y, x)), sup)
    inkp = ink[ys, xs]
    meta = {"scroll": "PHerc0846A", "segment": name, "mesh": mesh, "render_id": rid, "rot90_ccw": turns, "volume": VOL846,
            "volid": VOL846_ID, "spacing_um": 9.362, "herc_commit": HERC_COMMIT,
            "source": "github.com/jeff-j-chen/HercUeNet dilated_inklabels/0846a_inklabels/<name>.png (>= 200 = ink, 0 = no ink, 1..199 excluded; "
                      "winner team hand/iterative labels, dilated) + masks/<render_id>.png (papyrus mask); mesh from utils/tifxyz_0846A.tar.enc",
            "licence": "MIT (repo LICENSE); CT CC BY-NC 4.0", "not_in_official_s3_inklabels": True,
            "render_to_grid": "rot90(grid, turns) -> crop valid bbox +-8 -> render ((gh-1)*20+1, (gw-1)*20+1); px (r,c) -> grid ((r+.5)*gh/H-.5, (c+.5)*gw/W-.5)",
            "normal": f"n = {-sign:+.0f}*tifxyz.normals_xyz(rotated+cropped grid)[..., ::-1] (ZYX), oriented toward the volume-centre axis "
                      f"(agreement {agree:.3f}); +n = recto/air side", "normal_coef": -sign,
            "frac_uncertain_label_in_mask": round(float(((lab > 0) & (lab < 200))[paper].mean()), 4), **info,
            "tiles_render_yx": [[int(a), int(b), round(float(f), 3)] for a, b, f in tiles], "tile": TILE, "points": int(len(ys)),
            "ink_fraction": float(inkp.mean()), "z_range": [float(P[:, 0].min()), float(P[:, 0].max())],
            "ref_rv3": "none (no S3 segment / 2D map for these meshes)"}
    if ct:
        meta["per_tile_ct"] = ct_tile_diagnostics(VOL846, P, N, inkp, tid)
    save_points(Path(out) / f"PHerc0846A_{name}.npz", P, N, inkp, ys, xs, tid, meta, ref_rv3=np.full(len(ys), np.nan, np.float32))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("source", "render_to_grid", "per_tile_ct")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--cache", default="cache_clean")
    ap.add_argument("--sheets", nargs="+", default=list(SHEETS846)); ap.add_argument("--no-ct", action="store_true")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for s in a.sheets:
        build(s, a.out, a.cache, ct=not a.no_ct)
