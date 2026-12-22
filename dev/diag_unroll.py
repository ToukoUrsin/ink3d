"""Diagnostics: sweep recto_shift on the phantom and print AUC/coverage (run: python tests/diag_unroll.py)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, torch
from dev.student.phantom import make_phantom
from dev.student.unroll import LocalUnroll, UnrollConfig, ThresholdSurface, LayerMeanTeacher, thin_surface
from ink3d.evaluate import roc_auc
ph = make_phantom(shape=(48, 96, 96), seed=1)
ct = torch.from_numpy(ph["ct"]).float(); umb = torch.tensor(ph["umb_yx"])
surf = ThresholdSurface()
prob = surf(ct)
print("prob papyrus mean", float(prob[torch.from_numpy(ph["papyrus"])].mean()), "air", float(prob[~torch.from_numpy(ph["papyrus"])].mean()))
for thr in (0.3, 0.4, 0.5):
    pts, n = thin_surface(prob, UnrollConfig(surface_threshold=thr), umb)
    q = pts.round().long()
    d = ph["depth"][q[:, 0], q[:, 1], q[:, 2]]
    pap = ph["papyrus"][q[:, 0], q[:, 1], q[:, 2]]
    # radial direction check: normals should point to the axis
    rad = np.stack([np.zeros(len(q)), ph["umb_yx"][0] - q[:, 1].numpy(), ph["umb_yx"][1] - q[:, 2].numpy()], 1)
    rad /= np.linalg.norm(rad, axis=1, keepdims=True)
    cosr = (n.numpy() * rad).sum(1)
    print(f"thr {thr}: pts {len(pts)} papyrus {pap.mean():.2f} depth mean {d[pap].mean():.2f} std {d[pap].std():.2f} cos(n,radial) mean {cosr.mean():.2f} min {cosr.min():.2f}")
for shift in (0.0, 1.0, 2.0, 2.5, 3.0, 4.0):
    out = LocalUnroll(surf, [LayerMeanTeacher()], UnrollConfig(surface_threshold=0.4, recto_shift=shift, min_chart_points=80, slab=(0, 1)))(ct, umb)
    ink = out["ink"].numpy(); w = out["weight"].numpy() > 0
    sl = ph["recto_slab"] & w
    print(f"shift {shift}: charted {w.sum()} recto-slab charted {sl.sum()} of {ph['recto_slab'].sum()} auc {roc_auc(ink[sl], ph['ink'][sl]):.3f} "
          f"ink mass on slab {ink[ph['recto_slab']].sum() / max(ink.sum(), 1e-6):.2f}")
