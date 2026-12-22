"""Parameterised copy of split_sheets from Grudgeboy/incrop-3d-ink @bbb3794 (MIT, (c) 2026 Jamie McAllister):
link tolerance, height smoothing sigma, coarse step and minimum sheet area as arguments. Plus refine_sheets (ours):
snap each sheet pixel to the full-resolution peak of the recto-band probability along its normal."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from .incrop import gb

_g = gb()
SIDE, PATCH, BAND, LINK, MIN_AREA = _g.SIDE, _g.PATCH, _g.BAND, _g.LINK, _g.MIN_AREA
sample, link, dev = _g.sample, _g.link, _g.dev


@torch.inference_mode()
def split_sheets_p(band, normal, link_tol=None, sigma=2.0, step=2, min_area=None, up=None):
    """Split the surface band into sheets. Returns points, recto normals and a valid mask, each (sheets, 384, 384).
    Rows follow +z, as in published segment renders. Returns None if no sheet is large enough."""
    if not (band > BAND).any():
        return None
    if up is None:
        up = F.normalize(normal[:, band > BAND].mean(1), dim=0)  # mean recto direction: heights are measured along it
    else:
        up = F.normalize(up.to(dev).float(), dim=0)              # caller-given frame (one per normal cluster)
    z = torch.tensor([1.0, 0, 0], device=dev)
    if abs(float(z @ up)) > 0.95:                               # near-horizontal sheet, rows follow +y instead
        z = torch.tensor([0, 1.0, 0], device=dev)
    d_row = F.normalize(z - (z @ up) * up, dim=0)
    d_col = torch.linalg.cross(d_row.flip(0), -up.flip(0)).flip(0)
    grid = torch.from_numpy(np.arange(PATCH) - (PATCH - 1) / 2).float().to(dev)
    mid = (SIDE - 1) / 2
    heights = torch.arange(-200.0, 201.0, device=dev)
    n_h = len(heights)

    # surface probability along columns parallel to `up`, peaks refined with a parabola
    coarse = grid[::step] + 0.5
    base = mid + coarse[:, None, None] * d_row + coarse[None, :, None] * d_col
    column = torch.stack([sample(band, base + h * up) for h in heights], -1)
    column = F.avg_pool1d(column.reshape(-1, 1, n_h), 3, 1, 1).reshape(column.shape)
    highest = F.max_pool1d(column.reshape(-1, 1, n_h), 7, 1, 3).reshape(column.shape)
    is_peak = (column == highest) & (column > BAND * 0.8)
    is_peak[..., [0, -1]] = False
    value, idx = torch.topk(column * is_peak, 24, dim=-1)
    before = torch.gather(column, -1, (idx - 1).clamp(min=0))
    after = torch.gather(column, -1, (idx + 1).clamp(max=n_h - 1))
    offset = (0.5 * (before - after) / (before - 2 * value + after).clamp(max=-1e-6)).clamp(-0.5, 0.5)
    height = heights[idx] + offset

    local = sample(normal, base[:, :, None] + height[..., None] * up)
    along = (local * up[:, None, None, None]).sum(0).clamp(min=0.2)
    slope_r = -(local * d_row[:, None, None, None]).sum(0) / along
    slope_c = -(local * d_col[:, None, None, None]).sum(0) / along
    arrays = [t.cpu().numpy().astype(np.float32) for t in (height, value, slope_r, slope_c)]
    label, _ = link(*arrays, (value > 0).sum(-1).cpu().numpy(), float(step), LINK if link_tol is None else link_tol)
    height = height.cpu().numpy()

    points, normals, masks = [], [], []
    ids, sizes = np.unique(label[label >= 0], return_counts=True)
    for sheet in ids[sizes * step * step >= (MIN_AREA if min_area is None else min_area)]:
        hit = label == sheet
        found = hit.any(-1)
        h = np.where(hit, height, 0).sum(-1)
        weight = ndi.gaussian_filter(found.astype(np.float32), sigma)
        smooth = ndi.gaussian_filter(h * found, sigma) / np.maximum(weight, 1e-3)
        filled = ndi.binary_closing(np.pad(found, 4), iterations=3)[4:-4, 4:-4] & (weight > 0.15)
        smooth = torch.from_numpy(smooth[None, None]).float().to(dev)
        smooth = F.interpolate(smooth, size=(PATCH, PATCH), mode="bilinear", align_corners=False)[0, 0]
        mask = torch.from_numpy(filled[None, None].astype(np.float32)).to(dev)
        mask = F.interpolate(mask, size=(PATCH, PATCH), mode="nearest")[0, 0] > 0
        g_row, g_col = torch.gradient(smooth, dim=0)[0], torch.gradient(smooth, dim=1)[0]
        pts = mid + grid[:, None, None] * d_row + grid[None, :, None] * d_col + smooth[..., None] * up
        nrm = F.normalize(up - g_row[..., None] * d_row - g_col[..., None] * d_col, dim=-1)
        mask &= ((pts >= 0) & (pts <= SIDE - 1)).all(-1)
        points.append(pts)
        normals.append(nrm)
        masks.append(mask)
    return (torch.stack(points), torch.stack(normals), torch.stack(masks)) if points else None




@torch.inference_mode()
def refine_sheets(band, sheets, reach=3.0, step=0.5, sigma=2.0, min_peak=0.35):
    """Move each sheet pixel along its normal to the band-probability peak within +-reach (parabolic sub-step),
    smooth the displacement over the sheet (mask-normalised Gaussian), recompute normals from the new heights' grid."""
    pts, nrm, mask = sheets
    t = torch.arange(-reach, reach + 1e-6, step, device=pts.device)
    prof = torch.stack([sample(band, pts + float(s) * nrm) for s in t])           # (T,K,H,W)
    v, i = prof.max(0)
    im = i.clamp(1, len(t) - 2)
    a_ = prof.gather(0, (im - 1)[None])[0]; b_ = prof.gather(0, im[None])[0]; c_ = prof.gather(0, (im + 1)[None])[0]
    frac = (0.5 * (a_ - c_) / (a_ - 2 * b_ + c_).clamp(max=-1e-6)).clamp(-0.5, 0.5)
    d = (t[im] + frac * step) * ((i > 0) & (i < len(t) - 1)).float()
    ok = mask & (v > min_peak)
    d = torch.where(ok, d, torch.zeros_like(d))
    out = []
    dn = d.cpu().numpy(); okn = ok.cpu().numpy().astype(np.float32)
    w = np.stack([ndi.gaussian_filter(o, sigma) for o in okn]); s = np.stack([ndi.gaussian_filter(x * o, sigma) for x, o in zip(dn, okn)])
    ds = torch.from_numpy(s / np.maximum(w, 1e-3)).to(pts.device).float()
    new = pts + ds[..., None] * nrm
    # normals from the refined positions (cross product of grid derivatives, signed like the old normals)
    gr = torch.gradient(new, dim=1)[0]; gc = torch.gradient(new, dim=2)[0]
    nn_ = F.normalize(torch.linalg.cross(gr, gc, dim=-1), dim=-1)
    nn_ = nn_ * torch.where((nn_ * nrm).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    nn_ = torch.where(torch.isfinite(nn_), nn_, nrm)
    m2 = mask & ((new >= 0) & (new <= SIDE - 1)).all(-1)
    return new, nn_, m2
