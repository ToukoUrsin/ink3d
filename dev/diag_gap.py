"""Where does bridge v2 lose against the mesh on #2877? Per label point: offset (along the mesh recto normal) and lateral
distance to the nearest atlas sheet point, sheet/mesh normal agreement, S3 mesh-reader values. Joins with v2a npz later."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench0841 import segment_points, list_keys, VOL9, VOL9_URL
from ink3d.volume import Volume, umbilicus_xy_at
from ink3d.infer import load_umbilicus
from ink3d.incrop import IncropBridge
import tifffile, urllib.request

seg = sys.argv[1]; out = sys.argv[2]
cache = Path.home() / "cache0841"; cache.mkdir(exist_ok=True)
dev = torch.device("cuda")
P = segment_points(seg, cache)
Z, N = P["zyx"], P["n"]
umb = load_umbilicus(str(Path(__file__).with_name("umb0841.json")))
refs = {}
for key in list_keys(f"PHerc0841/segments/{seg}/ink-detection/"):
    if VOL9 in key and key.endswith(".tif") and ("reader-v3" in key or "argus" in key):
        f = cache / seg / key.rsplit("/", 1)[-1]
        if not f.exists():
            f.write_bytes(urllib.request.urlopen("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/" + key).read())
        r = tifffile.imread(f).astype(np.float32)
        ry = np.clip(np.rint(P["render_yx"][:, 0]).astype(int), 0, r.shape[0] - 1); rx = np.clip(np.rint(P["render_yx"][:, 1]).astype(int), 0, r.shape[1] - 1)
        refs["ref_" + ("argus" if "argus" in key else "rv3")] = r[ry, rx]
# orient mesh normal towards the umbilicus (recto side)
uy = np.array([umbilicus_xy_at(umb, z) for z in Z[:, 0]])
rad = np.stack([np.zeros(len(Z)), uy[:, 0] - Z[:, 1], uy[:, 1] - Z[:, 2]], 1)
sgn = np.sign((N * rad).sum(1)); N = N * np.where(sgn == 0, 1, sgn)[:, None]
br = IncropBridge(str(Path.home() / "weights"), (), dev)
crop, margin = 256, 48; inner = crop - 2 * margin
lo_all = np.floor(Z.min(0)) - margin
starts = [np.arange(lo_all[i], Z[:, i].max() + 1, inner).astype(int) for i in range(3)]
res = {k: np.full(len(Z), np.nan, np.float32) for k in ("off", "lat", "ndot", "nsheets", "band_at")}
res["crop"] = np.full(len(Z), -1, np.int32)
vol = Volume(VOL9_URL, 0); nc = 0; t0 = time.time()
for z0 in starts[0]:
    for y0 in starts[1]:
        for x0 in starts[2]:
            lo = np.array([z0, y0, x0]) + margin
            sel = np.nonzero((Z >= lo).all(1) & (Z < lo + inner).all(1))[0]
            if sel.size == 0:
                continue
            ct = torch.from_numpy(vol.read(z0, y0, x0, crop, crop, crop)).to(dev).float()
            u = umbilicus_xy_at(umb, z0 + crop / 2)
            sh = br.surface(ct, torch.tensor([u[0] - y0, u[1] - x0], device=dev))
            p = Z[sel] - np.array([z0, y0, x0]); n = N[sel]
            band = br.last_band.cpu().numpy(); q = np.clip(np.rint(p).astype(int), 0, crop - 1)
            res["band_at"][sel] = band[q[:, 0], q[:, 1], q[:, 2]]
            res["crop"][sel] = nc; nc += 1
            if sh is None:
                continue
            pts, nrm, m = sh
            sp = pts[m].cpu().numpy(); sn = nrm[m].cpu().numpy()
            res["nsheets"][sel] = len(pts)
            tree = cKDTree(sp)
            # nearest sheet point within a 6-voxel ball, preferring the one closest laterally
            dist, idx = tree.query(p, k=8, distance_upper_bound=6.0)
            best_off = np.full(len(p), np.nan); best_lat = np.full(len(p), np.nan); best_nd = np.full(len(p), np.nan)
            for j in range(8):
                ok = np.isfinite(dist[:, j])
                ii = np.where(ok, idx[:, j], 0)
                d = sp[ii] - p
                off = (d * n).sum(1); lat = np.linalg.norm(d - off[:, None] * n, axis=1)
                better = ok & (np.isnan(best_lat) | (lat < best_lat))
                best_off[better] = off[better]; best_lat[better] = lat[better]; best_nd[better] = (sn[ii] * n).sum(1)[better]
            res["off"][sel] = best_off; res["lat"][sel] = best_lat; res["ndot"][sel] = best_nd
            print(f"crop {nc} {time.time()-t0:.0f}s med|off| {np.nanmedian(np.abs(best_off)):.2f} miss {np.isnan(best_off).mean():.2f}", flush=True)
np.savez_compressed(out, ink=P["ink"], **res, **refs)
print("DONE")
