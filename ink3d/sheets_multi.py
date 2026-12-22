"""better in-crop sheet extraction for bridge v2.

Bridge v2 (Grudgeboy split_sheets) measures every sheet as a height field along ONE mean "up" per crop. Where sheets
curve or two wrap directions meet inside a 256^3 crop, steep parts (|slope| large) either fail the column link and fall
apart into fragments below MIN_AREA (dropped -> no ink at all) or are read foreshortened. Here:

  multi_up: cluster the recto normals of the band voxels (spherical k-means, k chosen by angular spread), give each
            cluster its own up, and split each cluster's band separately; each sheet is then a height field in a frame
            within ~30 deg of its own normal.
  residual: after the first pass, split band voxels that no sheet covers again (own up, smaller minimum area).

Only the crop's own surface prediction (band, normal) is used. Settings are fixed (no per-scroll tuning).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .incrop import gb
from .sheets_p import BAND, split_sheets_p

_g = gb()
SIDE = _g.SIDE


def _cat(lists):
    pts = [s[0] for s in lists if s is not None]
    if not pts:
        return None
    return torch.cat(pts), torch.cat([s[1] for s in lists if s is not None]), torch.cat([s[2] for s in lists if s is not None])


@torch.inference_mode()
def cluster_normals(band, normal, thr=BAND, max_k=4, spread_deg=28.0, n_sample=60000, seed=0):
    """Spherical k-means of recto normals at band voxels (weighted by band). Returns (centres (k,3), voxel index, labels)."""
    idx = torch.nonzero(band > thr)
    if idx.shape[0] < 500:
        return None
    g = torch.Generator(device=band.device).manual_seed(seed)
    sel = idx[torch.randperm(idx.shape[0], generator=g, device=band.device)[:n_sample]]
    v = normal[:, sel[:, 0], sel[:, 1], sel[:, 2]].T                    # (n,3) unit, inward
    w = band[sel[:, 0], sel[:, 1], sel[:, 2]]
    cos_lim = math.cos(math.radians(spread_deg))
    best = None
    for k in range(1, max_k + 1):
        # farthest-point init, then 15 Lloyd steps on the sphere
        c = [F.normalize((v * w[:, None]).sum(0), dim=0)]
        for _ in range(1, k):
            d = torch.stack([v @ ci for ci in c], 1).max(1).values
            c.append(v[torch.argmin(d)])
        c = torch.stack(c)
        for _ in range(15):
            lab = torch.argmax(v @ c.T, 1)
            c = torch.stack([F.normalize((v[lab == j] * w[lab == j, None]).sum(0) + 1e-6 * c[j], dim=0) for j in range(k)])
        lab = torch.argmax(v @ c.T, 1)
        cosv = (v * c[lab]).sum(1)
        p90 = torch.quantile(cosv, 0.10).item()     # 90% of voxels within acos(p90) of their centre
        sizes = torch.bincount(lab, minlength=k).float() / len(lab)
        best = (c, p90, sizes)
        if p90 >= cos_lim or sizes.min() < 0.04:
            if sizes.min() < 0.04 and k > 1:
                best = prev
            break
        prev = best
    return best[0]


@torch.inference_mode()
def split_multi_up(band, normal, spread_deg=28.0, max_k=4, overlap=2, min_area=None, link=None, sigma=2.0, base=None):
    """One split per normal cluster. Voxel ownership by nearest centre (cos), each cluster mask dilated by overlap voxels."""
    cent = cluster_normals(band, normal, max_k=max_k, spread_deg=spread_deg)
    if cent is None:
        return base if base is not None else split_sheets_p(band, normal)
    k = cent.shape[0]
    if k == 1:
        return base if base is not None else split_sheets_p(band, normal, link_tol=link, sigma=sigma, min_area=min_area)
    dots = torch.einsum("kc,czyx->kzyx", cent, normal)
    own = torch.argmax(dots, 0)
    outs = []
    for j in range(k):
        m = (own == j).float()
        if overlap:
            m = F.max_pool3d(m[None, None], 2 * overlap + 1, 1, overlap)[0, 0]
        outs.append(split_sheets_p(band * m, normal, link_tol=link, sigma=sigma, min_area=min_area, up=cent[j]))
    return _cat(outs)


@torch.inference_mode()
def covered_mask(sheets, dil=2):
    """Voxels within ~dil of any sheet point (sheet mask)."""
    occ = torch.zeros(SIDE, SIDE, SIDE, device=sheets[0].device)
    if sheets is not None:
        pts, _, msk = sheets
        q = pts[msk].round().long().clamp(0, SIDE - 1)
        occ[q[:, 0], q[:, 1], q[:, 2]] = 1
    return F.max_pool3d(occ[None, None], 2 * dil + 1, 1, dil)[0, 0] > 0


@torch.inference_mode()
def add_residual(band, normal, sheets, dil=3, min_area=1200, min_vox=1500, multi=True, spread_deg=28.0, gain=1.0):
    """Second pass on band voxels no sheet covers. gain > 1 lowers the effective band threshold (weak surfaces)."""
    if sheets is None:
        cov = torch.zeros_like(band, dtype=torch.bool)
    else:
        cov = covered_mask(sheets, dil)
    res = (band * gain).clamp(max=1.0) * (~cov).float()
    if int((res > BAND).sum()) < min_vox:
        return sheets
    extra = split_multi_up(res, normal, spread_deg=spread_deg, min_area=min_area) if multi else split_sheets_p(res, normal, min_area=min_area)
    return _cat([sheets, extra])


@torch.inference_mode()
def build(spec: dict, band, normal, base):
    """spec: {"multi": bool, "spread": deg, "residual": bool, "res_min_area": px, "min_area": px}"""
    sh = base
    if spec.get("multi"):
        sh = split_multi_up(band, normal, spread_deg=spec.get("spread", 28.0), max_k=spec.get("max_k", 4),
                            overlap=spec.get("overlap", 2), min_area=spec.get("min_area"), base=base)
    elif spec.get("min_area"):
        sh = split_sheets_p(band, normal, min_area=spec["min_area"])
    for _ in range(int(spec.get("residual", 0))):
        sh = add_residual(band, normal, sh, dil=spec.get("res_dil", 3), min_area=spec.get("res_min_area", 1200),
                          multi=spec.get("res_multi", True), spread_deg=spec.get("spread", 28.0), gain=spec.get("res_gain", 1.0))
    return sh
