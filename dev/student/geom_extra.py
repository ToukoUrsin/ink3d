"""Geometry helpers used only by the abandoned student / unroll path (dev/student): 2D Gaussian, nearest splatting,
icosahedral directions, plane bases. Moved out of ink3d/geom.py (the entry does not use them)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ink3d.geom import gaussian_kernel1d


def blur2d(v: torch.Tensor, sigma: float) -> torch.Tensor:
    k = gaussian_kernel1d(sigma, v.device, v.dtype)
    r = (k.numel() - 1) // 2
    x = v[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x[0, 0]


def splat_nearest(acc: torch.Tensor, wsum: torch.Tensor, pts: torch.Tensor, val: torch.Tensor, w: torch.Tensor) -> None:
    """acc[round(p)] += val*w ; wsum[round(p)] += w, for points inside the grid."""
    D, H, W = acc.shape
    q = torch.round(pts.reshape(-1, 3)).long()
    v = val.reshape(-1); ww = w.reshape(-1)
    ok = (q[:, 0] >= 0) & (q[:, 0] < D) & (q[:, 1] >= 0) & (q[:, 1] < H) & (q[:, 2] >= 0) & (q[:, 2] < W) & (ww > 0)
    q, v, ww = q[ok], v[ok], ww[ok]
    lin = (q[:, 0] * H + q[:, 1]) * W + q[:, 2]
    acc.view(-1).index_add_(0, lin, (v * ww).to(acc.dtype))
    wsum.view(-1).index_add_(0, lin, ww.to(wsum.dtype))


def icosa_dirs(device=None, dtype=torch.float32) -> torch.Tensor:
    """20 unit directions (dodecahedron vertices = icosahedron face centres), ZYX order. Max gap to nearest ~37.4 deg."""
    p = (1 + 5 ** 0.5) / 2
    v = []
    for a in (-1, 1):
        for b in (-1, 1):
            for c in (-1, 1):
                v.append((a, b, c))
    for a in (-1, 1):
        for b in (-1, 1):
            v.append((0, a / p, b * p)); v.append((a / p, b * p, 0)); v.append((a * p, 0, b / p))
    t = torch.tensor(v, dtype=torch.float64)
    t = t / t.norm(dim=1, keepdim=True)
    return t.to(device=device, dtype=dtype)


def plane_basis(d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.tensor([1.0, 0.0, 0.0], device=d.device, dtype=d.dtype)
    if abs(float(d @ a)) > 0.9:
        a = torch.tensor([0.0, 1.0, 0.0], device=d.device, dtype=d.dtype)
    e1 = a - (a @ d) * d
    e1 = e1 / e1.norm()
    e2 = torch.linalg.cross(d, e1)
    return e1, e2
