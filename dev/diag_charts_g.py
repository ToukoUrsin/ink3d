"""Is the ink lost in the charts (reader on our geometry) or in the splat/blend? Chart-level AUC at label points vs
final-volume AUC, for the K densest crops of one segment."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from scipy.spatial import cKDTree
import bench0841 as b
from ink3d.evaluate import roc_auc
from ink3d.geom import sample_points
from dev.student.unroll import LocalUnroll, UnrollConfig
from ink3d.volume import Volume, umbilicus_xy_at
from ink3d.infer import load_umbilicus
from dev.student.unroll import build_unroll
ap = argparse.ArgumentParser(); ap.add_argument("--seg", default="20260220213127-w00"); ap.add_argument("--k", type=int, default=3)
ap.add_argument("--umbilicus", default="umb0841.json"); ap.add_argument("--png", default="")
ap.add_argument("--skip", type=int, default=0)
a = ap.parse_args()
dev = torch.device("cuda")
class A: pass
aa = A(); aa.surface = "m7"; aa.teachers = "readerv3"; aa.weights_dir = str(Path.home() / "runs/weights"); aa.unroll_cfg = ""
base = build_unroll(aa, dev)
vol = Volume(b.VOL9_URL, 0); umb = load_umbilicus(a.umbilicus)
P = b.segment_points(a.seg, Path.home() / "runs/cache0841"); Z, N, ink = P["zyx"], -P["n"], P["ink"]
inner, margin, crop = 160, 48, 256
lo_all = np.floor(Z.min(0)) - margin
cells = np.floor((Z - lo_all - margin) / inner).astype(int)
keys, counts = np.unique(cells, axis=0, return_counts=True)
for kk in keys[np.argsort(-counts)][a.skip:a.skip + a.k]:
    z0, y0, x0 = (lo_all + kk * inner).astype(int)
    sel = np.nonzero((cells == kk).all(1))[0]
    ct = torch.from_numpy(vol.read(z0, y0, x0, crop, crop, crop)).to(dev).float()
    uyx = umbilicus_xy_at(umb, z0 + crop / 2)
    uy = torch.tensor([uyx[0] - y0, uyx[1] - x0], device=dev, dtype=torch.float32)
    lu = LocalUnroll(base.surface_model, base.teachers, UnrollConfig(surface_mode="boundary", min_chart_points=300, charts="grown", link_radius=2))
    out = lu(ct, uy, return_debug=True)
    p = Z[sel] - np.array([z0, y0, x0]); nm = N[sel]; lab = ink[sel]
    pt = torch.as_tensor(p, device=dev, dtype=torch.float32); nt = torch.as_tensor(nm, device=dev, dtype=torch.float32)
    vals = torch.stack([sample_points(out["ink"], pt + o * nt) for o in range(-4, 5)]).cpu().numpy()
    best_w = np.zeros(len(sel)); prob_at = out["sheet_prob"][tuple(torch.as_tensor(np.round(p).astype(int).clip(0, 255).T, device=dev))].cpu().numpy(); best_p = np.full(len(sel), np.nan); per = []
    for ci, ch in enumerate(out["charts"]):
        X = ch.positions()[ch.valid].cpu().numpy(); pr = ch.prob[ch.valid].cpu().numpy(); w = ch.weight[ch.valid].cpu().numpy()
        cosn = float(abs((ch.n[ch.valid] @ torch.as_tensor(nm.mean(0), device=dev, dtype=torch.float32)).mean()))
        dd, ii = cKDTree(X).query(p, k=1)
        near = dd < 2.0
        if near.sum() > 50:
            per.append({"chart": ci, "n_near": int(near.sum()), "auc": round(roc_auc(pr[ii[near]], lab[near]), 3), "mean_w": round(float(w[ii[near]].mean()), 2),
                        "area": int(ch.valid.sum()), "cos_d_mesh": round(cosn, 2)})
        upd = near & (w[ii] > best_w)
        best_w[upd] = w[ii][upd]; best_p[upd] = pr[ii][upd]
    okb = ~np.isnan(best_p)
    # volume sampled at the best chart's own surface points (not the mesh points): fusion loss vs geometry offset
    bx = np.full((len(sel), 3), np.nan); bw2 = np.zeros(len(sel))
    for ch in out["charts"]:
        X = ch.positions()[ch.valid].cpu().numpy(); w = ch.weight[ch.valid].cpu().numpy(); Nn = ch.n[ch.valid].cpu().numpy()
        dd, ii = cKDTree(X).query(p, k=1); upd = (dd < 2.0) & (w[ii] > bw2)
        bx[upd] = X[ii][upd] - 0.5 * Nn[ii][upd]; bw2[upd] = w[ii][upd]
    okx = ~np.isnan(bx).any(1)
    vx = sample_points(out["ink"], torch.as_tensor(np.nan_to_num(bx), device=dev, dtype=torch.float32)).cpu().numpy()
    dist_mesh = np.linalg.norm(bx[okx] - p[okx], axis=1)
    sgn_off = ((bx[okx] - p[okx]) * nm[okx]).sum(1)
    res = {"crop": [int(z0), int(y0), int(x0)], "n": int(len(sel)), "vol_bandmax": round(roc_auc(vals.max(0), lab), 3),
           "vol_point": round(roc_auc(vals[4], lab), 3), "best_chart_auc": round(roc_auc(best_p[okb], lab[okb]), 3),
           "vol_at_chartpts_auc": round(roc_auc(vx[okx], lab[okx]), 3), "vol_at_meshpts_same_subset": round(roc_auc(vals.max(0)[okx], lab[okx]), 3),
           "chart_minus_mesh_along_n_med": round(float(np.median(sgn_off)), 2), "chart_mesh_dist_med": round(float(np.median(dist_mesh)), 2), "best_cov": round(float(okb.mean()), 3),
           "n_charts": len(out["charts"]), "m7_at_pts_med": round(float(np.median(prob_at)), 2), "ink_frac": round(float(lab.mean()), 3), "charts_near": sorted(per, key=lambda r: -r["n_near"])[:6]}
    print(json.dumps(res), flush=True)