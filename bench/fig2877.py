"""#2877 figures: for every evaluation tile, human ink labels | official reader-v3 map on the hand-made mesh | ours
(mesh-free, the entry = config entry unless CONFIG says otherwise, band-max over -4..+4 voxels), each sampled at the
same label points.
Each panel title gives the tile's AUC: the official map at the point (a 2D map has one value per point); ours both at
the point (offset 0, on the label mesh) and as "±4" (max over offsets -4..+4 along the mesh normal, the image shown).
  python bench/fig2877.py OUT_DIR [CONFIG]  (reads OUT_DIR/*.<seg>.<CONFIG>.npz written by bench0841.py, CONFIG default
  entry (the entry); writes OUT_DIR/fig2877_<CONFIG>.png and the per-tile AUCs to OUT_DIR/fig2877_tiles.json
  (fig2877_tiles_<CONFIG>.json for other configs))
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.evaluate import roc_auc
from bench.bench0841 import DEFAULT_TILES, TILE

out = Path(sys.argv[1]); ENTRY = "entry"   # the entry's bench0841 config (= infer.py --mode entry)
name = sys.argv[2] if len(sys.argv) > 2 else ENTRY; Z = 4


def norm(x, m):
    v = x[m]
    lo, hi = (np.percentile(v, [1, 99]) if v.size else (0, 1))
    return np.where(m, np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1), 0)


rows = []; table = {"note": "per-tile AUC at the #2877 label points of each tile: ref_point = official reader-v3 2D map on the "
                         "mesh; ours_point = ours at offset 0 (on the label mesh); ours_max4 = ours, max over offsets -4..+4 "
                         "along the mesh normal (the image in the figure)", "config": name, "tiles": []}
for seg, tiles in DEFAULT_TILES.items():
    f = sorted(glob.glob(str(out / f"*.{seg[:14]}.{name}.npz")))
    if not f:
        print("missing", seg); continue
    d = np.load(f[0]); yx = d["grid_yx"]; ink = d["ink"]; ref = d["ref_rv3"]
    offs = d["offsets"] if "offsets" in d.files else np.arange(-(len(d["v"]) // 2), len(d["v"]) // 2 + 1)
    vb = d["v"][np.abs(offs) <= Z]                       # band-max over -4..+4 even when the profile is wider
    ours = np.nanmax(np.where(np.isnan(vb), -1, vb), 0)
    v0 = d["v"][list(offs).index(0)]
    for ty, tx in tiles:
        m = (yx[:, 0] >= ty) & (yx[:, 0] < ty + TILE) & (yx[:, 1] >= tx) & (yx[:, 1] < tx + TILE) & (ours >= 0)
        if m.sum() < 100:
            continue
        canv = [np.zeros((TILE, TILE)) for _ in range(3)]; mask = np.zeros((TILE, TILE), bool)
        iy, ix = yx[m, 0] - ty, yx[m, 1] - tx; mask[iy, ix] = True
        for k, val in enumerate((ink[m].astype(float), ref[m], ours[m])):
            canv[k][iy, ix] = val
        canv = [norm(c, mask) for c in canv]
        a_ref = roc_auc(ref[m], ink[m]) if np.isfinite(ref[m]).all() else float("nan"); a_our = roc_auc(ours[m], ink[m])
        m0 = m & np.isfinite(v0)
        a_our0 = roc_auc(v0[m0], ink[m0])
        table["tiles"].append({"segment": seg, "tile_yx": [int(ty), int(tx)], "points": int(m.sum()),
                               "ink_fraction": round(float(ink[m].mean()), 4), "ref_point": round(float(a_ref), 4),
                               "ours_point": round(float(a_our0), 4), "ours_max4": round(float(a_our), 4)})
        gap = np.full((TILE, 4), 0.25)
        im = np.concatenate([canv[0], gap, canv[1], gap, canv[2]], 1)
        im = Image.fromarray((im * 255).astype(np.uint8)).resize((im.shape[1] * Z, TILE * Z), Image.NEAREST).convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.text((6, 4), f"{seg} tile {ty},{tx}  labels", fill=(255, 200, 0))
        dr.text(((TILE + 4) * Z + 6, 4), f"reader-v3 on mesh (official)  AUC {a_ref:.3f} (point)", fill=(255, 200, 0))
        dr.text(((2 * TILE + 8) * Z + 6, 4), f"ours ({name}), mesh-free, max over +-4", fill=(255, 200, 0))
        dr.text(((2 * TILE + 8) * Z + 6, 16), f"AUC {a_our:.3f} (+-4), {a_our0:.3f} (point)", fill=(255, 200, 0))
        rows.append(im)
if rows:
    W = max(r.width for r in rows); H = sum(r.height + 6 for r in rows)
    fig = Image.new("RGB", (W, H), (40, 40, 40)); y = 0
    for r in rows:
        fig.paste(r, (0, y)); y += r.height + 6
    fig.save(out / f"fig2877_{name}.png"); print("wrote", out / f"fig2877_{name}.png", len(rows), "tiles")
tj = out / ("fig2877_tiles.json" if name == ENTRY else f"fig2877_tiles_{name}.json")
tj.write_text(json.dumps(table, indent=1)); print("wrote", tj)
