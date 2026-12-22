"""Second benchmark (confirmation set; see WRITEUP.md for the decisions it was used in): PHerc1447 w058/w060 refined
human labels (YoussefMoNader, CC BY-NC, evaluation only; HF revision pinned, env HF1447_REV), z 11000-14500 (below the reserved start 15942). Picks per winding the 2 windows of 600x2400 render px
with the most labelled area (ink fraction 10-45 %), samples up to 25k label points per window (mask > 0; label > 127 = ink),
and writes points npz for bench0841.py --points (zyx, n towards the umbilicus, ink, grid_yx).
  python bench/prep1447.py OUT_DIR [--umbilicus data/umb/estimated/PHerc1447.json]"""
import argparse, json, sys, urllib.request
from pathlib import Path
import numpy as np, tifffile
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d import tifxyz
from ink3d.infer import load_umbilicus
from ink3d.volume import umbilicus_xy_at
HF = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/" + __import__("os").environ.get("HF1447_REV", "7e4d918712a8d8642a6fdeee45b80217c1e98317")
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--umbilicus", default=str(Path(__file__).resolve().parents[1] / "data/umb/estimated/PHerc1447.json"))
ap.add_argument("--win", type=int, nargs=2, default=(600, 2400)); ap.add_argument("--per", type=int, default=2); ap.add_argument("--n", type=int, default=25000)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); umb = load_umbilicus(a.umbilicus)
rng = np.random.default_rng(0)
def get(rel):
    f = out / "src" / rel; f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists(): f.write_bytes(urllib.request.urlopen(f"{HF}/{rel}", timeout=300).read())
    return f
def bil(g, fy, fx):
    H, W = g.shape[:2]; y0 = np.clip(np.floor(fy).astype(int), 0, H - 2); x0 = np.clip(np.floor(fx).astype(int), 0, W - 2)
    wy = (fy - y0)[..., None]; wx = (fx - x0)[..., None]
    return g[y0, x0] * (1 - wy) * (1 - wx) + g[y0 + 1, x0] * wy * (1 - wx) + g[y0, x0 + 1] * (1 - wy) * wx + g[y0 + 1, x0 + 1] * wy * wx
manifest = []
for w in ("w058", "w060"):
    for c in "xyz": get(f"{w}/tifxyz/{c}.tif")
    get(f"{w}/tifxyz/meta.json")
    lab = np.asarray(Image.open(get(f"{w}/labels/inklabels.png")).convert("L")); msk = np.asarray(Image.open(get(f"{w}/labels/mask.png")).convert("L")) > 0
    xyz = np.stack([tifffile.imread(out / "src" / w / "tifxyz" / f"{c}.tif").astype(np.float64) for c in "xyz"], -1)
    xyz[(xyz <= 0).all(-1)] = np.nan
    nrm = tifxyz.normals_xyz(xyz)
    H, W = lab.shape; hy, wx = a.win
    cand = []
    for y in range(0, H - hy, hy // 2):
        for x in range(0, W - wx, wx // 4):
            m = msk[y:y + hy, x:x + wx]; f = m.mean()
            if f < 0.5: continue
            ink = (lab[y:y + hy, x:x + wx][m] > 127).mean()
            if 0.10 <= ink <= 0.45: cand.append((f, y, x, ink))
    cand.sort(reverse=True); chosen = []
    for f, y, x, ink in cand:
        if all(abs(y - cy) >= hy or abs(x - cx) >= wx for _, cy, cx, _ in chosen): chosen.append((f, y, x, ink))
        if len(chosen) == a.per: break
    for k, (f, y, x, ink) in enumerate(chosen):
        yy, xx = np.nonzero(msk[y:y + hy, x:x + wx]); yy += y; xx += x
        sel = rng.choice(len(yy), min(a.n, len(yy)), replace=False); yy, xx = yy[sel], xx[sel]
        p = bil(xyz, yy / 4.0, xx / 4.0); n = bil(nrm, yy / 4.0, xx / 4.0)
        ok = np.isfinite(p).all(1) & np.isfinite(n).all(1); p, n, yy, xx = p[ok], n[ok], yy[ok], xx[ok]
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        zyx = p[:, ::-1]; nz = n[:, ::-1]
        u = np.array([umbilicus_xy_at(umb, z) for z in zyx[:, 0]])
        rad = np.stack([np.zeros(len(zyx)), u[:, 0] - zyx[:, 1], u[:, 1] - zyx[:, 2]], 1)
        nz = nz * np.sign((nz * rad).sum(1, keepdims=True))     # recto normal towards the axis, per point
        key = f"{w}_{k}"
        np.savez_compressed(out / f"points_{key}.npz", zyx=zyx.astype(np.float32), n=nz.astype(np.float32), ink=lab[yy, xx] > 127, grid_yx=np.stack([yy, xx], 1))
        manifest.append({"key": key, "window_rc": [int(y), int(x), hy, wx], "mask_frac": round(float(f), 3), "ink_frac": round(float(ink), 3), "points": int(ok.sum()),
                         "z": [float(zyx[:, 0].min()), float(zyx[:, 0].max())]})
        print(manifest[-1], flush=True)
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
