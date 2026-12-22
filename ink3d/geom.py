"""Device-agnostic 3D geometry helpers in torch used by the entry: separable Gaussian, gradients, structure-tensor normals,
trilinear sampling at arbitrary points. All coordinates are crop-local ZYX voxels. (The 2D/splatting helpers of the abandoned
student path are in dev/student/geom_extra.py.)"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def gaussian_kernel1d(sigma: float, device, dtype=torch.float32) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur3d(v: torch.Tensor, sigma: float) -> torch.Tensor:
    """v: (D,H,W) or (C,D,H,W). Separable Gaussian with replicate padding."""
    squeeze = v.ndim == 3
    x = v[None, None] if squeeze else v[:, None]
    k = gaussian_kernel1d(sigma, v.device, v.dtype)
    r = (k.numel() - 1) // 2
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = k.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - axis)] = r
        pad[2 * (2 - axis) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x[0, 0] if squeeze else x[:, 0]



def gradient3d(v: torch.Tensor) -> torch.Tensor:
    """Central differences, (3,D,H,W) in ZYX order."""
    gz = torch.zeros_like(v); gy = torch.zeros_like(v); gx = torch.zeros_like(v)
    gz[1:-1] = (v[2:] - v[:-2]) / 2
    gy[:, 1:-1] = (v[:, 2:] - v[:, :-2]) / 2
    gx[:, :, 1:-1] = (v[:, :, 2:] - v[:, :, :-2]) / 2
    return torch.stack([gz, gy, gx])


def structure_normals(prob: torch.Tensor, points: torch.Tensor, sigma_d: float = 1.5, sigma_i: float = 3.0) -> torch.Tensor:
    """Unsigned unit normals (N,3 ZYX) of a sheet-like field at integer points (N,3):
    dominant eigenvector of the smoothed gradient outer product."""
    g = gradient3d(blur3d(prob, sigma_d))
    idx = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    pts = points.long()
    comps = []
    for a, b in idx:
        t = blur3d(g[a] * g[b], sigma_i)
        comps.append(t[pts[:, 0], pts[:, 1], pts[:, 2]])
    m = torch.zeros(points.shape[0], 3, 3, device=prob.device, dtype=torch.float32)
    for (a, b), c in zip(idx, comps):
        m[:, a, b] = c.float(); m[:, b, a] = c.float()
    m = m / m.diagonal(dim1=1, dim2=2).sum(-1).clamp(min=1e-12)[:, None, None]
    out = torch.empty(points.shape[0], 3, device=prob.device, dtype=torch.float32)
    step = 1 << 18
    for i in range(0, m.shape[0], step):
        mi = m[i:i + step]
        try:
            _, vecs = torch.linalg.eigh(mi)
        except Exception:
            _, vecs = torch.linalg.eigh(mi.cpu())
            vecs = vecs.to(m.device)
        out[i:i + step] = vecs[:, :, 2]
    return out.to(prob.dtype)


def sample_points(vol: torch.Tensor, pts: torch.Tensor, fill: float = 0.0) -> torch.Tensor:
    """Trilinear sample of vol (D,H,W) at float ZYX points (...,3). Outside -> fill."""
    D, H, W = vol.shape
    shp = pts.shape[:-1]
    p = pts.reshape(-1, 3).to(vol.dtype)
    scale = torch.tensor([D - 1, H - 1, W - 1], device=vol.device, dtype=vol.dtype).clamp(min=1)
    g = (2 * p / scale - 1).flip(-1)  # -> xyz
    out = F.grid_sample(vol[None, None], g.view(1, -1, 1, 1, 3), mode="bilinear", padding_mode="zeros", align_corners=True)
    out = out.view(-1)
    if fill != 0.0:
        inside = ((p >= 0) & (p <= scale)).all(-1)
        out = torch.where(inside, out, torch.full_like(out, fill))
    return out.view(shp)
