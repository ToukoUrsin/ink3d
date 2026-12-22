"""Synthetic rolled-scroll phantom for CPU smoke tests: a spiral sheet around a z-parallel axis,
text-like ink strokes on the recto (axis-facing) face, noise. Provides ground truth for unroll/eval tests."""
from __future__ import annotations

import numpy as np


def make_phantom(shape=(64, 96, 96), axis_yx=(-80.0, 48.0), r0=60.0, pitch=14.0, thickness=6.0,
                 ink_depth=2.0, seed=0, noise=8.0):
    rng = np.random.default_rng(seed)
    D, H, W = shape
    z, y, x = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    dy, dx = y - axis_yx[0], x - axis_yx[1]
    r = np.hypot(dy, dx)
    th = np.arctan2(dy, dx)  # (-pi, pi]
    w = (r - r0 - pitch * th / (2 * np.pi)) / pitch
    wi = np.floor(w)
    depth = (w - wi) * pitch               # distance from inner (recto) face, along radius
    papyrus = depth < thickness
    theta_unwrapped = th + 2 * np.pi * wi
    s = (r0 + pitch * theta_unwrapped / (2 * np.pi)) * theta_unwrapped  # approx arc length
    # strokes: random rectangles in (s, z) per winding, repeating every period in s
    period = 40.0
    strokes = []
    for _ in range(10):
        strokes.append((rng.uniform(0, period), rng.uniform(2, 8), rng.uniform(0, D), rng.uniform(3, 12)))
    sm = np.mod(s + 13.0 * wi, period)
    pattern = np.zeros(shape, bool)
    for s0, sl, z0, zl in strokes:
        pattern |= (sm >= s0) & (sm < s0 + sl) & (z >= z0) & (z < z0 + zl)
    ink = papyrus & (depth < ink_depth) & pattern
    ct = np.where(papyrus, 130.0, 25.0)
    ct = ct + np.where(ink, 45.0, 0.0)
    ct = ct + rng.normal(0, noise, shape)
    ct = np.clip(ct, 0, 255).astype(np.uint8)
    recto_slab = papyrus & (depth < ink_depth)
    return {"ct": ct, "ink": ink, "papyrus": papyrus, "recto_slab": recto_slab, "depth": depth,
            "pattern": pattern, "umb_yx": np.array(axis_yx, dtype=np.float32), "winding": wi}


def phantom_segment(ph, winding: int, z_range=None, ds: float = 1.0, r0=60.0, pitch=14.0):
    """A tifxyz-like grid for one winding's recto face: positions (Hs,Ws,3) ZYX, normals to recto air,
    valid mask, and 2D GT ink label sampled from the phantom."""
    D, H, W = ph["ct"].shape
    ay, ax = ph["umb_yx"]
    zs = np.arange(0, D, ds) if z_range is None else np.arange(*z_range, ds)
    ths = np.linspace(-np.pi, np.pi, 2000)
    tu = ths + 2 * np.pi * winding
    r = r0 + pitch * tu / (2 * np.pi) + pitch * winding * 0  # inner face radius of this winding
    r = r0 + pitch * (ths / (2 * np.pi) + winding)
    yy = ay + r * np.sin(ths); xx = ax + r * np.cos(ths)
    inside = (yy >= 0) & (yy < H - 1) & (xx >= 0) & (xx < W - 1)
    yy, xx, ths = yy[inside], xx[inside], ths[inside]
    if len(yy) < 2:
        raise ValueError("winding not in crop")
    # resample to ~1 voxel arc spacing
    seg = np.hypot(np.diff(yy), np.diff(xx)); s = np.concatenate([[0], np.cumsum(seg)])
    sg = np.arange(0, s[-1], ds)
    yy = np.interp(sg, s, yy); xx = np.interp(sg, s, xx)
    Hs, Ws = len(zs), len(sg)
    pos = np.zeros((Hs, Ws, 3), np.float32)
    pos[..., 0] = zs[:, None]; pos[..., 1] = yy[None]; pos[..., 2] = xx[None]
    ny, nx = ay - yy, ax - xx
    nn = np.hypot(ny, nx)
    normals = np.zeros_like(pos)
    normals[..., 1] = (ny / nn)[None]; normals[..., 2] = (nx / nn)[None]
    # GT label: ink at 1 voxel into papyrus
    p = pos - 1.0 * normals
    q = np.round(p).astype(int)
    q[..., 0] = q[..., 0].clip(0, D - 1); q[..., 1] = q[..., 1].clip(0, H - 1); q[..., 2] = q[..., 2].clip(0, W - 1)
    label = ph["ink"][q[..., 0], q[..., 1], q[..., 2]]
    valid = ph["papyrus"][q[..., 0], q[..., 1], q[..., 2]]
    return {"positions": pos, "normals": normals, "valid": valid, "label": label}
