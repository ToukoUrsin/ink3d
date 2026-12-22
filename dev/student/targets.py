"""Track B targets: turn teacher output on a crop into dense 3D supervision.

Per voxel of a crop we store (all uint8 0..255):
  ink    soft ink probability (recto slab only)
  w_ink  loss weight for ink: recto slab = teacher confidence; sheet interior/verso and far air = explicit
         negatives at lower weight; everything uncharted = 0 (ignored)
  recto  1 on the recto face voxel set (aux target)
  sheet  sheet probability from the surface model (aux target)
Two sources: (a) LocalUnroll on any non-reserved crop (no segment needed), (b) public segments (tifxyz)
with 2.5D teacher ensemble predictions on their full surface volume (better surfaces, longer context).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from .geom_extra import splat_nearest


def confidence(p: torch.Tensor) -> torch.Tensor:
    """0 at p=0.5, 1 at p in {0,1}: down-weights teacher indecision."""
    return (2 * (p - 0.5)).abs().clamp(0, 1) ** 0.5


def dense_targets(ct: torch.Tensor, ink: torch.Tensor, ink_w: torch.Tensor, recto: torch.Tensor,
                  sheet: torch.Tensor, slab_hi: int = 2, neg_gap: int = 2, w_interior: float = 0.3,
                  w_air: float = 0.1, air_thr: float = 40.0) -> dict[str, np.ndarray]:
    """ink, ink_w: teacher ink prob and accumulated weight (0 = not charted). recto: 0/1 recto voxels."""
    rec = recto.cpu().numpy() > 0
    if rec.any():
        dist = ndimage.distance_transform_edt(~rec)
    else:
        dist = np.full(rec.shape, 1e9, np.float32)
    sheet_np = sheet.cpu().numpy()
    ct_np = ct.cpu().numpy()
    charted = ink_w.cpu().numpy() > 0
    p = ink.cpu().numpy()
    w = np.zeros_like(p, dtype=np.float32)
    t = np.zeros_like(p, dtype=np.float32)
    conf = confidence(ink).cpu().numpy()
    w[charted] = conf[charted]
    t[charted] = p[charted]
    # explicit negatives: papyrus deeper than the slab (sheet interior, verso, other sheets' interiors)
    interior = (sheet_np > 0.5) & (dist > slab_hi + neg_gap) & ~charted
    w[interior] = w_interior
    air = (ct_np < air_thr) & (dist > slab_hi + neg_gap) & ~charted
    w[air] = w_air
    q = lambda a: np.clip(np.round(a * 255), 0, 255).astype(np.uint8)
    return {"ct": ct_np.clip(0, 255).astype(np.uint8), "ink": q(t), "w_ink": q(w), "recto": q(rec.astype(np.float32)),
            "sheet": q(np.clip(sheet_np, 0, 1))}


def from_unroll(ct: torch.Tensor, out: dict, **kw) -> dict[str, np.ndarray]:
    return dense_targets(ct, out["ink"], out["weight"], out["recto"], out["sheet_prob"], **kw)


def segment_splat(shape, origin_zyx, positions: np.ndarray, normals: np.ndarray, prob: np.ndarray,
                  valid: np.ndarray, slab=(-1, 2), device="cpu"):
    """Project a segment's 2D ink probability into a crop. positions/normals: (Hs,Ws,3) level-0 ZYX with normals
    pointing to the recto air side; prob (Hs,Ws) in [0,1]. Returns ink, weight, recto tensors on the crop grid."""
    dev = torch.device(device)
    acc = torch.zeros(shape, device=dev); wsum = torch.zeros(shape, device=dev)
    rec = torch.zeros(shape, device=dev); rw = torch.zeros(shape, device=dev)
    X = torch.as_tensor(positions, device=dev, dtype=torch.float32) - torch.as_tensor(origin_zyx, device=dev, dtype=torch.float32)
    N = torch.as_tensor(normals, device=dev, dtype=torch.float32)
    P = torch.as_tensor(prob, device=dev, dtype=torch.float32)
    V = torch.as_tensor(valid, device=dev).float()
    for depth in range(slab[0], slab[1] + 1):
        splat_nearest(acc, wsum, X - depth * N, P, V)
    splat_nearest(rec, rw, X, torch.ones_like(P), V)
    ink = torch.where(wsum > 0, acc / wsum.clamp(min=1e-6), torch.zeros_like(acc))
    return ink, wsum, (rw > 0).float()


def segment_targets(ct: np.ndarray, origin_zyx, positions: np.ndarray, normals: np.ndarray, prob: np.ndarray,
                    valid: np.ndarray, slab=(-1, 2), neg_into=(4, 8), neg_air=(-5, -3), w_interior=0.3, w_air=0.15,
                    device="cpu") -> dict[str, np.ndarray]:
    """Dense targets for one crop from ONE labelled segment (D1). Negatives are restricted to this sheet's own
    interior (depths neg_into into the papyrus) and its recto-side gap (neg_air), so a neighbouring sheet's
    unlabelled recto is never marked as 'no ink'. Teacher confidence weights the slab."""
    shape = ct.shape
    ink, w, rec = segment_splat(shape, origin_zyx, positions, normals, prob, valid, slab=slab, device=device)
    X = torch.as_tensor(positions, dtype=torch.float32) - torch.as_tensor(origin_zyx, dtype=torch.float32)
    N = torch.as_tensor(normals, dtype=torch.float32); V = torch.as_tensor(valid).float()
    neg = {}
    for key, (lo, hi) in (("int", neg_into), ("air", neg_air)):
        acc = torch.zeros(shape); cnt = torch.zeros(shape)
        for depth in range(lo, hi + 1):
            splat_nearest(acc, cnt, X - depth * N, torch.zeros_like(V), V)
        neg[key] = cnt > 0
    charted = w > 0
    conf = confidence(ink)
    zero = torch.zeros_like(ink)
    wt = torch.where(charted, conf, torch.where(neg["int"], zero + w_interior, torch.where(neg["air"], zero + w_air, zero)))
    tgt = torch.where(charted, ink, torch.zeros_like(ink))
    q = lambda a: np.clip(np.round(a.numpy() * 255), 0, 255).astype(np.uint8)
    sheet = np.zeros(shape, np.uint8)
    return {"ct": np.clip(ct, 0, 255).astype(np.uint8), "ink": q(tgt), "w_ink": q(wt), "recto": q(rec), "sheet": sheet}


def save_sample(path, sample: dict[str, np.ndarray], meta: dict):
    np.savez_compressed(path, **sample, meta=np.frombuffer(__import__("json").dumps(meta).encode(), dtype=np.uint8))


def load_sample(path) -> tuple[dict[str, np.ndarray], dict]:
    z = np.load(path)
    meta = __import__("json").loads(bytes(z["meta"]).decode())
    return {k: z[k] for k in z.files if k != "meta"}, meta
