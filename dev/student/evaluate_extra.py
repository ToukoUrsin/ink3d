"""score_segment (crop-tiling scorer of a 3D crop predictor on a labelled surface), used only by the abandoned student
path (dev/student/test_student.py). Moved out of ink3d/evaluate.py."""
from __future__ import annotations

import numpy as np
import torch

from ink3d.evaluate import roc_auc
from ink3d.geom import sample_points


def tile_origins(pmin, pmax, crop, margin):
    inner = crop - 2 * margin
    starts = []
    for a, b in zip(pmin, pmax):
        s = np.arange(np.floor(a) - margin, np.ceil(b) + 1, inner)
        starts.append(s.astype(int))
    return [(z, y, x) for z in starts[0] for y in starts[1] for x in starts[2]], inner


def score_segment(predictor, read_crop, positions, normals, label, mask, crop=256, margin=48, band=3,
                  umbilicus_yx=None, device="cpu", max_crops=None, return_maps=False):
    """predictor(ct_crop_tensor, umb_yx_crop) -> {'ink': (D,H,W)}; read_crop(z0,y0,x0,size)->uint8 (size,)*3.
    positions/normals (Hs,Ws,3) level-0 ZYX, normals to recto air side; label/mask (Hs,Ws) bool."""
    dev = torch.device(device)
    use = mask & np.isfinite(positions).all(-1) & (positions[..., 0] >= 0)
    P = positions[use]; N = normals[use]
    pmin, pmax = P.min(0), P.max(0)
    origins, inner = tile_origins(pmin, pmax, crop, margin)
    point = np.full(len(P), np.nan, np.float32); bmax = np.full(len(P), np.nan, np.float32)
    done = 0
    for (z0, y0, x0) in origins:
        lo = np.array([z0 + margin, y0 + margin, x0 + margin]); hi = lo + inner
        sel = np.nonzero((P >= lo).all(1) & (P < hi).all(1))[0]
        if sel.size == 0:
            continue
        ct = torch.as_tensor(read_crop(z0, y0, x0, crop), device=dev).float()
        umb = None
        if umbilicus_yx is not None:
            umb = torch.tensor([umbilicus_yx[0] - y0, umbilicus_yx[1] - x0], device=dev, dtype=torch.float32)
        ink = predictor(ct, umb)["ink"].float()
        p = torch.as_tensor(P[sel] - np.array([z0, y0, x0]), device=dev, dtype=torch.float32)
        n = torch.as_tensor(N[sel], device=dev, dtype=torch.float32)
        vals = torch.stack([sample_points(ink, p - t * n) for t in range(-band, band + 1)])
        point[sel] = vals[band].cpu().numpy()
        bmax[sel] = vals.max(0).values.cpu().numpy()
        done += 1
        if max_crops and done >= max_crops:
            break
    lab = label[use].astype(bool)
    ok = ~np.isnan(point)
    res = {"auc_point": roc_auc(point[ok], lab[ok]), "auc_band_max": roc_auc(bmax[ok], lab[ok]),
           "n_points": int(ok.sum()), "pos_frac": float(lab[ok].mean()) if ok.any() else None, "crops": done}
    if return_maps:
        mp = np.full(mask.shape, np.nan, np.float32); mb = np.full(mask.shape, np.nan, np.float32)
        mp[use] = point; mb[use] = bmax
        res["map_point"], res["map_band_max"] = mp, mb
    return res
