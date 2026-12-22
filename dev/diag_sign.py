"""Bug #1 diagnosis: is the bridge's recto side right at the #2877 points?
Per segment, the K crops with most points: nearest bridge recto point to each label point, dot(our normal, mesh recto
normal = -dP/dU x dP/dV), and bridge AUC with normal_sign +1 / -1, for umbilicus = centre | estimate | file."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from scipy.spatial import cKDTree
import bench0841 as b
from ink3d.evaluate import roc_auc
from ink3d.geom import sample_points
from dev.student.unroll import LocalUnroll, UnrollConfig, thin_surface
from ink3d.volume import Volume, umbilicus_xy_at
from ink3d.infer import load_umbilicus

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=4)
ap.add_argument("--umbilicus", default="")
ap.add_argument("--teachers", default="readerv3")
ap.add_argument("--out", default="diag_sign.json")
ap.add_argument("--segments", nargs="+", default=list(b.SEGMENTS))
ap.add_argument("--modes", default="centre,estimate,file")
ap.add_argument("--signs", default="1,-1")
ap.add_argument("--charts", default="voxel,layered")
a = ap.parse_args()
dev = torch.device("cuda")
from dev.student.unroll import build_unroll
class A: pass
aa = A(); aa.surface = "m7"; aa.teachers = a.teachers; aa.weights_dir = str(Path.home() / "runs/weights"); aa.unroll_cfg = ""
base = build_unroll(aa, dev)
vol = Volume(b.VOL9_URL, 0); D, Hv, Wv = vol.shape
umb = load_umbilicus(a.umbilicus) if a.umbilicus else None
class Cached:
    def __init__(s, p): s.p = p
    def __call__(s, ct): return s.p
res = []
for seg in a.segments:
    P = b.segment_points(seg, Path.home() / "runs/cache0841")
    Z, N, ink = P["zyx"], -P["n"], P["ink"]          # recto normal hypothesis: -mesh normal
    cen = np.array([Hv / 2, Wv / 2])
    rad = np.stack([np.zeros(len(Z)), cen[0] - Z[:, 1], cen[1] - Z[:, 2]], 1); rad /= np.linalg.norm(rad, axis=1, keepdims=True)
    row = {"segment": seg, "mesh_recto_to_centre": float(((N * rad).sum(1) > 0).mean())}
    if umb is not None:
        u = np.array([umbilicus_xy_at(umb, z) for z in Z[:, 0]])
        ru = np.stack([np.zeros(len(Z)), u[:, 0] - Z[:, 1], u[:, 1] - Z[:, 2]], 1); ru /= np.linalg.norm(ru, axis=1, keepdims=True)
        row["mesh_recto_to_umb"] = float(((N * ru).sum(1) > 0).mean())
    # crops with most points
    inner, margin, crop = 160, 48, 256
    lo_all = np.floor(Z.min(0)) - margin
    cells = np.floor((Z - lo_all - margin) / inner).astype(int)
    keys, counts = np.unique(cells, axis=0, return_counts=True)
    crops = []
    for kk in keys[np.argsort(-counts)][:a.k]:
        z0, y0, x0 = (lo_all + kk * inner).astype(int)
        sel = np.nonzero((cells == kk).all(1))[0]
        ct = torch.from_numpy(vol.read(z0, y0, x0, crop, crop, crop)).to(dev).float()
        prob = base.surface_model(ct).float()
        p = torch.as_tensor(Z[sel] - np.array([z0, y0, x0]), device=dev, dtype=torch.float32)
        nm = torch.as_tensor(N[sel], device=dev, dtype=torch.float32)
        cr = {"crop": [int(z0), int(y0), int(x0)], "n": int(len(sel))}
        umbs = {"centre": torch.tensor([Hv / 2 - y0, Wv / 2 - x0], device=dev, dtype=torch.float32), "estimate": None}
        if umb is not None:
            uyx = umbilicus_xy_at(umb, z0 + crop / 2)
            umbs["file"] = torch.tensor([uyx[0] - y0, uyx[1] - x0], device=dev, dtype=torch.float32)
        umbs = {k: v for k, v in umbs.items() if k in a.modes.split(",")}
        for uname, uy in umbs.items():
            cfg = UnrollConfig(surface_mode="boundary", min_chart_points=1000)
            pts, nn_ = thin_surface(prob, cfg, uy)
            tree = cKDTree(pts.cpu().numpy())
            dd, ii = tree.query(p.cpu().numpy(), k=1)
            agree = (nn_[torch.as_tensor(ii, device=dev)] * nm).sum(1).cpu().numpy()
            cr[uname] = {"near_dist_med": round(float(np.median(dd)), 2), "agree_frac": round(float((agree > 0).mean()), 3)}
            for sgn in [float(x) for x in a.signs.split(",")]:
                for chm in a.charts.split(","):
                    cfg2 = UnrollConfig(surface_mode="boundary", min_chart_points=1000, normal_sign=sgn, charts=chm)
                    t0 = time.time()
                    inkv = LocalUnroll(Cached(prob), base.teachers, cfg2)(ct, uy)["ink"]
                    vals = torch.stack([sample_points(inkv, p + o * nm) for o in range(-4, 5)]).cpu().numpy()
                    cr[uname][f"auc_s{int(sgn)}_{chm}"] = round(roc_auc(vals.max(0), ink[sel]), 3)
                    cr[uname][f"sec_{chm}"] = round(time.time() - t0, 1)
        crops.append(cr)
        print(json.dumps(cr), flush=True)
    row["crops"] = crops
    res.append(row)
    print(json.dumps({k: v for k, v in row.items() if k != "crops"}), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))