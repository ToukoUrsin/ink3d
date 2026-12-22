"""Coverage of label points by surface extraction variants (fraction within 2 voxels), densest crops of each segment."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from scipy.spatial import cKDTree
import bench0841 as b
from dev.student.unroll import UnrollConfig, thin_surface, build_charts_layered
from ink3d.volume import Volume, umbilicus_xy_at
from ink3d.infer import load_umbilicus
from ink3d.teachers import M7Surface, find_nnunet_dir, hf_file, HF
dev = torch.device("cuda")
m7 = M7Surface(find_nnunet_dir(hf_file(HF["m7"][0], None, str(Path.home() / "runs/weights"))), dev)
vol = Volume(b.VOL9_URL, 0); umb = load_umbilicus("umb0841.json")
variants = {"layered": dict(surface_mode="boundary", min_chart_points=1000, charts="layered"),
            "grown": dict(surface_mode="boundary", min_chart_points=300, charts="grown"),
            "grown_r2": dict(surface_mode="boundary", min_chart_points=300, charts="grown", link_radius=2)}
for seg in b.SEGMENTS:
    P = b.segment_points(seg, Path.home() / "runs/cache0841"); Z = P["zyx"]
    inner, margin, crop = 160, 48, 256
    lo_all = np.floor(Z.min(0)) - margin
    cells = np.floor((Z - lo_all - margin) / inner).astype(int)
    keys, counts = np.unique(cells, axis=0, return_counts=True)
    for kk in keys[np.argsort(-counts)][:3]:
        z0, y0, x0 = (lo_all + kk * inner).astype(int)
        sel = np.nonzero((cells == kk).all(1))[0]
        ct = torch.from_numpy(vol.read(z0, y0, x0, crop, crop, crop)).to(dev).float()
        prob = m7(ct)
        uyx = umbilicus_xy_at(umb, z0 + crop / 2); uy = torch.tensor([uyx[0] - y0, uyx[1] - x0], device=dev, dtype=torch.float32)
        p = Z[sel] - np.array([z0, y0, x0])
        row = {"seg": seg[:14], "crop": [int(z0), int(y0), int(x0)], "prob_at_pts": round(float(np.median(
            prob[tuple(torch.as_tensor(np.round(p).astype(int).T, device=dev))].cpu().numpy())), 2)}
        cand = torch.nonzero(prob > 0.3).float().cpu().numpy()
        row["c3"] = round(float((cKDTree(cand).query(p)[0] < 2).mean()), 3) if len(cand) else 0
        for name, kw in variants.items():
            cfg = UnrollConfig(**kw)
            pts, n = thin_surface(prob, cfg, uy)
            row[name + "_pts"] = round(float((cKDTree(pts.cpu().numpy()).query(p)[0] < 2).mean()), 3) if len(pts) else 0
            import dev.student.unroll as U, time
            t0 = time.time()
            chs = {"grown": U.build_charts_grown, "layered": U.build_charts_layered}[cfg.charts](pts, n, ct.shape, cfg)
            row[name + "_s"] = round(time.time() - t0, 1)
            X = np.concatenate([c.positions()[c.valid].cpu().numpy() for c in chs]) if chs else np.zeros((1, 3))
            row[name + "_charts"] = round(float((cKDTree(X).query(p)[0] < 2).mean()), 3); row[name + "_n"] = len(chs)
        print(json.dumps(row), flush=True)