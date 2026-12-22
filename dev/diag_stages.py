import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from scipy.spatial import cKDTree
import bench0841 as b
import dev.student.unroll as U
from dev.student.unroll import UnrollConfig, thin_surface
from dev.student.geom_extra import icosa_dirs, plane_basis, blur2d
from ink3d.volume import Volume, umbilicus_xy_at
from ink3d.infer import load_umbilicus
from ink3d.teachers import M7Surface, find_nnunet_dir, hf_file, HF
dev = torch.device("cuda")
m7 = M7Surface(find_nnunet_dir(hf_file(HF["m7"][0], None, str(Path.home() / "runs/weights"))), dev)
vol = Volume(b.VOL9_URL, 0); umb = load_umbilicus("umb0841.json")
seg = "20260220213127-w00"; z0, y0, x0 = 14671, 3999, 3390
P = b.segment_points(seg, Path.home() / "runs/cache0841"); Z = P["zyx"]
p = Z - np.array([z0, y0, x0]); p = p[((p >= 48) & (p < 208)).all(1)]
ct = torch.from_numpy(vol.read(z0, y0, x0, 256, 256, 256)).to(dev).float()
prob = m7(ct)
uyx = umbilicus_xy_at(umb, z0 + 128); uy = torch.tensor([uyx[0] - y0, uyx[1] - x0], device=dev, dtype=torch.float32)
cfg = UnrollConfig(surface_mode="boundary", min_chart_points=1000)
pts, n = thin_surface(prob, cfg, uy)
cov = lambda X: round(float((cKDTree(X).query(p)[0] < 2).mean()), 3) if len(X) else 0.0
out = {"pts": cov(pts.cpu().numpy())}
# nearest surface point for each label point: its normal vs mesh normal
dd, ii = cKDTree(pts.cpu().numpy()).query(p)
dirs = icosa_dirs(dev, pts.dtype); cos_cone = float(np.cos(np.deg2rad(cfg.cone_deg)))
kept_pts, cells, final = [], [], []
for d in dirs:
    cosang = n @ d; member = cosang > cos_cone
    if int(member.sum()) < cfg.min_chart_points: continue
    idx = torch.nonzero(member)[:, 0]; e1, e2 = plane_basis(d); Pp = pts[idx]
    uu = (Pp @ e1).cpu().numpy().astype(np.float64); vv = (Pp @ e2).cpu().numpy().astype(np.float64); hh = (Pp @ d).cpu().numpy().astype(np.float64)
    nid, comp, nu, nv, nh, nw, ncnt = U._layered_components(uu, vv, hh, np.ones_like(uu), cfg.layer_gap, cfg.layer_dh, 1)
    ccount = np.bincount(comp, weights=ncnt)
    big = ccount >= cfg.min_chart_points
    keep_pt = big[comp[nid]]
    kept_pts.append(Pp[torch.as_tensor(keep_pt, device=dev)].cpu().numpy())
out["in_big_components"] = cov(np.concatenate(kept_pts))
out["n_components_total"] = int(len(ccount))
# component size distribution near label points
dd2, ii2 = cKDTree(pts.cpu().numpy()).query(p)
print(json.dumps(out))
# charts
chs = U.build_charts_layered(pts, n, ct.shape, cfg)
X = np.concatenate([c.positions()[c.valid].cpu().numpy() for c in chs])
print(json.dumps({"charts_valid": cov(X), "n": len(chs)}))
# per-cone: how many label-adjacent points, how many component sizes
for d in dirs:
    cosang = n @ d; member = cosang > cos_cone
    idx = torch.nonzero(member)[:, 0]
    if len(idx) == 0: continue
    Pp = pts[idx].cpu().numpy(); near = cKDTree(p).query(Pp)[0] < 2
    if near.sum() < 100: continue
    e1, e2 = plane_basis(d); Pt = pts[idx]
    uu = (Pt @ e1).cpu().numpy().astype(np.float64); vv = (Pt @ e2).cpu().numpy().astype(np.float64); hh = (Pt @ d).cpu().numpy().astype(np.float64)
    nid, comp, nu, nv, nh, nw, ncnt = U._layered_components(uu, vv, hh, np.ones_like(uu), cfg.layer_gap, cfg.layer_dh, 1)
    ccount = np.bincount(comp, weights=ncnt)
    cs = ccount[comp[nid[near]]]
    print(json.dumps({"dir": d.cpu().numpy().round(2).tolist(), "near_pts": int(near.sum()), "comp_size_of_near_pts_pct": np.percentile(cs, [10, 50, 90]).round(0).tolist(), "n_nodes": int(len(nh)), "n_pts": int(len(uu))}))
