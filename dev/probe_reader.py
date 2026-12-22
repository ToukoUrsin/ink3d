"""Probe: run our ReaderTeacher on a MESH-guided surface volume (ground-truth geometry) for one #2877 tile.
If AUC ~ S3 reference, our reader path (normalisation, layer order, tiling) is right and the bridge's problem is geometry."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
import bench0841 as b
from ink3d import tifxyz
from ink3d.evaluate import roc_auc
from ink3d.geom import sample_points
from ink3d.volume import Volume
from ink3d.teachers import ReaderTeacher, hf_file, HF
seg = sys.argv[1] if len(sys.argv) > 1 else "20260220213127-w00"
dev = torch.device("cuda")
cache = Path.home() / "runs/cache0841"
P = b.segment_points(seg, cache)
xyz9, s9, _ = tifxyz.read(cache / seg / "m9")
H9, W9 = xyz9.shape[:2]
n9 = -tifxyz.normals_xyz(xyz9)                      # recto normal (verified: points to umbilicus 99.97%)
ry, rx = P["render_yx"][:, 0], P["render_yx"][:, 1]
teacher = ReaderTeacher(hf_file(*HF["readerv3"], str(Path.home() / "runs/weights")), dev)
vol = Volume(b.VOL9_URL, 0)
out = {}
shifts = [float(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0"])]
for direction in [f"forward@{s}" for s in shifts]:
    shift = float(direction.split("@")[1]); teacher.direction = "forward"
    scores, labels, refs = [], [], []
    # process label points in canvas windows of 384x384
    cy0s = np.arange(np.floor(ry.min()), ry.max() + 1, 320).astype(int); cx0s = np.arange(np.floor(rx.min()), rx.max() + 1, 320).astype(int)
    for cy0 in cy0s:
        for cx0 in cx0s:
            sel = np.nonzero((ry >= cy0 + 32) & (ry < cy0 + 352) & (rx >= cx0 + 32) & (rx < cx0 + 352))[0]
            if len(sel) < 50:
                continue
            cy = np.arange(cy0, cy0 + 384); cx = np.arange(cx0, cx0 + 384)
            gy = (cy + 0.5 - round(H9 / s9) / 2) * s9 + H9 / 2; gx = (cx + 0.5 - round(W9 / s9) / 2) * s9 + W9 / 2
            GY, GX = np.meshgrid(gy, gx, indexing="ij")
            X = b.bilinear(xyz9, GY, GX)[..., ::-1]; N = b.bilinear(n9, GY, GX)[..., ::-1]
            N = N / np.linalg.norm(N, axis=-1, keepdims=True)
            ok = np.isfinite(X).all(-1) & np.isfinite(N).all(-1)
            if ok.mean() < 0.2:
                continue
            lo = np.floor(np.nanmin(X[ok], 0)).astype(int) - 12; hi = np.ceil(np.nanmax(X[ok], 0)).astype(int) + 12
            ct = torch.from_numpy(vol.read(*lo, *(hi - lo))).to(dev).float()
            Xt = torch.as_tensor(np.where(ok[..., None], X - lo + shift * N, 0), device=dev, dtype=torch.float32)
            Nt = torch.as_tensor(np.where(ok[..., None], N, 0), device=dev, dtype=torch.float32)
            t = torch.arange(teacher.layers, device=dev, dtype=torch.float32) - teacher.center
            sv = sample_points(ct, Xt[None] - t[:, None, None, None] * Nt[None])   # canonical: into papyrus
            pr = teacher(sv).cpu().numpy()
            yy = np.clip(np.rint(ry[sel]).astype(int) - cy0, 0, 383); xx = np.clip(np.rint(rx[sel]).astype(int) - cx0, 0, 383)
            scores.append(pr[yy, xx]); labels.append(P["ink"][sel])
    s = np.concatenate(scores); l = np.concatenate(labels)
    out[direction] = {"auc": roc_auc(s, l), "n": int(len(l))}
    print(seg, direction, out[direction], flush=True)