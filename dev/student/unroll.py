"""Track A: LocalUnroll. One 3D CT crop -> sheet surface (predicted from the same crop) -> local charts ->
short normal columns -> allowed 2.5D ink model(s) -> ink written back into a thin recto slab of the crop.

Rule basis (3D Ink prize): input is one crop <= 2.5 mm a side; the model may predict intermediate surfaces
from the same crop; an umbilicus file is allowed. Nothing here reads anything outside the crop except the
umbilicus (used only to orient normals towards the recto side; fallback = volume centre axis).

Canonical surface-volume convention used by teachers: layer k samples depth t_k = (k - center) voxels
INTO the papyrus from the recto face (k < center = air on the recto side).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np
import torch
from scipy import ndimage

from ink3d.geom import sample_points, structure_normals

from .geom_extra import blur2d, icosa_dirs, plane_basis, splat_nearest


class SurfaceModel(Protocol):
    def __call__(self, ct: torch.Tensor) -> torch.Tensor:  # (D,H,W) raw 0..255 float -> sheet/recto prob (D,H,W)
        ...


class Teacher(Protocol):
    layers: int     # number of layers the model wants
    center: int     # index of the layer that sits on the recto face

    def __call__(self, sv: torch.Tensor) -> torch.Tensor:  # (L,H,W) raw 0..255 float, canonical -> prob (H,W)
        ...


@dataclass
class UnrollConfig:
    surface_threshold: float = 0.5
    normal_sign: float = 1.0          # diagnostics: -1 flips the recto side decision
    surface_mode: str = "boundary"   # boundary (recto face of a predicted band) | nms (mid-surface ridge)
    nms: bool = True
    nms_sigma: float = 1.5
    recto_shift: float = 0.0          # voxels along +n (towards recto air) applied to surface points; calibrate on benchmark
    cone_deg: float = 45.0            # chart membership cone around each of the 20 directions
    min_chart_points: int = 400
    charts: str = "grown"             # grown (BFS single-valued patches) | layered | voxel (v0)
    layer_gap: float = 2.5
    layer_dh: float = 1.5
    link_radius: int = 1
    drop_folds: bool = True
    patch_steps: int = 96             # BFS radius (cells) of grown patches
    max_cell_std: float = 1.5         # drop chart cells whose heights disagree (touching sheets)
    fill_sigma: float = 1.5
    slab: tuple[int, int] = (-1, 2)   # depths (into papyrus) written with ink: inclusive range
    min_cell_weight: float = 0.05
    sigma_d: float = 1.5
    sigma_i: float = 3.0


@dataclass
class Chart:
    d: torch.Tensor
    e1: torch.Tensor
    e2: torch.Tensor
    origin_uv: tuple[float, float]
    h: torch.Tensor        # (Hc,Wc) height along d
    n: torch.Tensor        # (Hc,Wc,3) unit normal pointing to recto air side
    valid: torch.Tensor    # (Hc,Wc) bool
    weight: torch.Tensor   # (Hc,Wc) blending weight

    def positions(self) -> torch.Tensor:
        Hc, Wc = self.h.shape
        dev, dt = self.h.device, self.h.dtype
        u = torch.arange(Hc, device=dev, dtype=dt)[:, None] + self.origin_uv[0]
        v = torch.arange(Wc, device=dev, dtype=dt)[None, :] + self.origin_uv[1]
        return u[..., None] * self.e1 + v[..., None] * self.e2 + self.h[..., None] * self.d


def orient_towards(normals: torch.Tensor, pts: torch.Tensor, umb_yx: torch.Tensor) -> torch.Tensor:
    """Flip unsigned normals so they point towards the scroll axis (recto side; Herculaneum text is on the inside)."""
    radial = torch.zeros_like(pts)
    radial[:, 1] = umb_yx[0] - pts[:, 1]
    radial[:, 2] = umb_yx[1] - pts[:, 2]
    s = torch.sign((normals * radial).sum(1))
    s[s == 0] = 1
    return normals * s[:, None]


def estimate_axis_yx(pts: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Scroll-axis point (y,x) from the crop alone: least-squares intersection of the sheet-normal lines in the
    yx plane (normals of wound sheets converge on the axis). Used only to sign normals when no umbilicus is given."""
    d = n[:, 1:].double()
    w = d.norm(dim=1)
    ok = w > 0.3
    if int(ok.sum()) < 10:
        return pts[:, 1:].mean(0)
    d = d[ok] / w[ok, None]; p = pts[ok][:, 1:].double()
    I = torch.eye(2, dtype=torch.float64, device=pts.device)
    M = I[None] - d[:, :, None] * d[:, None, :]
    A = M.sum(0) + 1e-6 * I
    b = (M @ p[:, :, None]).sum(0)[:, 0]
    return torch.linalg.solve(A, b).to(pts.dtype)


def thin_surface(prob: torch.Tensor, cfg: UnrollConfig, umb_yx: torch.Tensor | None):
    if cfg.surface_mode == "boundary":
        return recto_boundary(prob, cfg, umb_yx)
    return thin_surface_nms(prob, cfg, umb_yx)


def recto_boundary(prob: torch.Tensor, cfg: UnrollConfig, umb_yx: torch.Tensor | None):
    """Recto shell from a band/occupancy-like sheet prediction: voxels of the predicted band whose axis-facing
    neighbour (along the oriented normal) is outside the band. One voxel thick, on the recto face by construction."""
    import torch.nn.functional as F
    m = (prob > cfg.surface_threshold).float()
    inner = -F.max_pool3d(-m[None, None], 3, 1, 1)[0, 0]          # erosion
    cand = torch.nonzero((m > 0) & (inner < 1))
    if cand.shape[0] == 0:
        return cand.float(), cand.float()
    n = structure_normals(prob, cand, cfg.sigma_d, cfg.sigma_i)
    pts = cand.to(prob.dtype)
    if umb_yx is None:
        umb_yx = estimate_axis_yx(pts, n)
    n = orient_towards(n, pts, umb_yx) * cfg.normal_sign
    out_side = sample_points(prob, pts + 1.5 * n) < cfg.surface_threshold
    in_side = sample_points(prob, pts - 1.5 * n) >= cfg.surface_threshold
    keep = out_side & in_side
    pts, n = pts[keep], n[keep]
    if cfg.recto_shift:
        pts = pts + cfg.recto_shift * n
    return pts, n


def thin_surface_nms(prob: torch.Tensor, cfg: UnrollConfig, umb_yx: torch.Tensor | None):
    """Candidate voxels -> oriented normals -> non-max suppression along the normal. Returns (pts float N3, normals N3)."""
    cand = torch.nonzero(prob > cfg.surface_threshold)
    if cand.shape[0] == 0:
        return cand.float(), cand.float()
    n = structure_normals(prob, cand, cfg.sigma_d, cfg.sigma_i)
    pts = cand.to(prob.dtype)
    if umb_yx is None:
        umb_yx = estimate_axis_yx(pts, n)
    n = orient_towards(n, pts, umb_yx) * cfg.normal_sign
    if cfg.nms:
        # NMS on a blurred copy: saturated (plateau) surface predictions get a ridge at the sheet middle.
        from ink3d.geom import blur3d
        pb = blur3d(prob, cfg.nms_sigma) if cfg.nms_sigma > 0 else prob
        p0 = pb[cand[:, 0], cand[:, 1], cand[:, 2]]
        keep = (p0 >= sample_points(pb, pts + n)) & (p0 > sample_points(pb, pts - n))
        pts, n = pts[keep], n[keep]
    if cfg.recto_shift:
        pts = pts + cfg.recto_shift * n
    return pts, n


def build_charts(pts: torch.Tensor, n: torch.Tensor, shape, cfg: UnrollConfig) -> list[Chart]:
    charts: list[Chart] = []
    if pts.shape[0] == 0:
        return charts
    dev, dt = pts.device, pts.dtype
    dirs = icosa_dirs(dev, dt)
    cos_cone = float(np.cos(np.deg2rad(cfg.cone_deg)))
    D, H, W = shape
    q = torch.round(pts).long().clamp(min=0)
    q[:, 0].clamp_(max=D - 1); q[:, 1].clamp_(max=H - 1); q[:, 2].clamp_(max=W - 1)
    for d in dirs:
        cosang = n @ d
        member = cosang > cos_cone
        if int(member.sum()) < cfg.min_chart_points:
            continue
        idx = torch.nonzero(member)[:, 0]
        qi = q[idx].cpu().numpy()
        lo = qi.min(0); hi = qi.max(0) + 1          # label only the members' bounding box
        mask = np.zeros(tuple(hi - lo), dtype=bool)
        qr = qi - lo
        mask[qr[:, 0], qr[:, 1], qr[:, 2]] = True
        lab, nlab = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
        comp = torch.from_numpy(lab[qr[:, 0], qr[:, 1], qr[:, 2]]).to(dev)
        counts = torch.bincount(comp, minlength=nlab + 1)
        e1, e2 = plane_basis(d)
        for c in torch.nonzero(counts >= cfg.min_chart_points)[:, 0].tolist():
            if c == 0:
                continue
            sel = idx[comp == c]
            P = pts[sel]
            u, v, h = P @ e1, P @ e2, P @ d
            u0, v0 = float(torch.floor(u.min())), float(torch.floor(v.min()))
            ui = torch.round(u - u0).long(); vi = torch.round(v - v0).long()
            Hc, Wc = int(ui.max()) + 1, int(vi.max()) + 1
            lin = ui * Wc + vi
            cnt = torch.bincount(lin, minlength=Hc * Wc).to(dt)
            hs = torch.bincount(lin, weights=h, minlength=Hc * Wc).to(dt)
            hs2 = torch.bincount(lin, weights=h * h, minlength=Hc * Wc).to(dt)
            ws = torch.bincount(lin, weights=cosang[sel], minlength=Hc * Wc).to(dt)
            has = cnt > 0
            mean = torch.where(has, hs / cnt.clamp(min=1), torch.zeros_like(hs))
            std = torch.sqrt((hs2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0))
            good = has & (std <= cfg.max_cell_std)
            m = good.to(dt).view(Hc, Wc)
            hm = (mean * good).view(Hc, Wc)
            # normalized-convolution fill + smoothing
            sm = blur2d(m, cfg.fill_sigma)
            hf = blur2d(hm, cfg.fill_sigma) / sm.clamp(min=1e-6)
            footprint = torch.from_numpy(ndimage.binary_closing(m.cpu().numpy() > 0, iterations=2)).to(dev)
            valid = (sm > 0.25) & footprint
            if int(valid.sum()) < cfg.min_chart_points:
                continue
            gu = torch.zeros_like(hf); gv = torch.zeros_like(hf)
            gu[1:-1] = (hf[2:] - hf[:-2]) / 2; gv[:, 1:-1] = (hf[:, 2:] - hf[:, :-2]) / 2
            nn_ = d[None, None, :] - gu[..., None] * e1 - gv[..., None] * e2
            nn_ = nn_ / nn_.norm(dim=-1, keepdim=True)
            cos_cell = (nn_ @ d)
            wcell = ((cos_cell - cos_cone) / (1 - cos_cone)).clamp(0, 1) * valid
            charts.append(Chart(d, e1, e2, (u0, v0), hf, nn_, valid, wcell))
    return charts


def _layered_components(u, v, h, w, gap: float, dh: float, radius: int = 1):
    """Split points of one cone into single-valued sheets: per (u,v) cell cluster heights into layer nodes
    (new node where the sorted height jumps by > gap), link nodes of neighbouring cells whose heights differ by
    <= dh (nearest only), connected components of that graph. Returns node id per point, component per node,
    node cell (ui, vi), node mean height, node weight."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ui = np.round(u).astype(np.int64); vi = np.round(v).astype(np.int64)
    ui -= ui.min(); vi -= vi.min()
    Wc = int(vi.max()) + 3
    cell = ui * Wc + vi
    order = np.lexsort((h, cell))
    cs, hs = cell[order], h[order]
    new = np.ones(len(cs), bool)
    new[1:] = (cs[1:] != cs[:-1]) | (np.diff(hs) > gap)
    nid_sorted = np.cumsum(new) - 1
    nid = np.empty_like(nid_sorted); nid[order] = nid_sorted
    nn = int(nid_sorted[-1]) + 1
    cnt = np.bincount(nid, minlength=nn).astype(np.float64)
    nh = np.bincount(nid, weights=h, minlength=nn) / np.maximum(cnt, 1)
    nw = np.bincount(nid, weights=w, minlength=nn)
    ncell = np.zeros(nn, np.int64); ncell[nid] = cell
    # nodes sorted by (cell, h) -> searchable keys
    o2 = np.lexsort((nh, ncell)); kc, kh = ncell[o2], nh[o2]
    rows, cols = [], []
    offs = [(du, dv) for du in range(0, radius + 1) for dv in range(-radius, radius + 1) if (du > 0 or dv > 0)]
    for du, dv in offs:
        tol = dh * max(1.0, float(np.hypot(du, dv)))
        tc = ncell + du * Wc + dv
        lo = np.searchsorted(kc, tc, side="left"); hi = np.searchsorted(kc, tc, side="right")
        has = hi > lo
        if not has.any():
            continue
        src = np.nonzero(has)[0]
        # nearest height in the target cell: search within [lo, hi)
        # vectorised nearest: binary search on (cell, h) composite via float key
        key = kc.astype(np.float64) * 1e5 + kh
        q = tc[src].astype(np.float64) * 1e5 + nh[src]
        p = np.searchsorted(key, q)
        best = np.full(len(src), -1, np.int64); bestd = np.full(len(src), np.inf)
        for cand in (p - 1, p):
            okc = (cand >= lo[src]) & (cand < hi[src])
            cc = np.clip(cand, 0, len(key) - 1)
            d = np.where(okc, np.abs(kh[cc] - nh[src]), np.inf)
            better = d < bestd
            best = np.where(better, o2[cc], best); bestd = np.where(better, d, bestd)
        ok = bestd <= tol
        rows.append(src[ok]); cols.append(best[ok])
    if rows:
        r = np.concatenate(rows); c = np.concatenate(cols)
        g = coo_matrix((np.ones(len(r)), (r, c)), shape=(nn, nn))
        _, comp = connected_components(g, directed=False)
    else:
        comp = np.arange(nn)
    return nid, comp, ncell // Wc, ncell % Wc, nh, nw, cnt


def build_charts_layered(pts: torch.Tensor, n: torch.Tensor, shape, cfg: "UnrollConfig") -> list:
    """Charts = single-valued sheet patches per cone direction (layer-aware; touching sheets do not merge)."""
    charts = []
    if pts.shape[0] == 0:
        return charts
    dev, dt = pts.device, pts.dtype
    dirs = icosa_dirs(dev, dt)
    cos_cone = float(np.cos(np.deg2rad(cfg.cone_deg)))
    for d in dirs:
        cosang = n @ d
        member = cosang > cos_cone
        if int(member.sum()) < cfg.min_chart_points:
            continue
        idx = torch.nonzero(member)[:, 0]
        e1, e2 = plane_basis(d)
        P = pts[idx]
        u = (P @ e1).cpu().numpy().astype(np.float64); v = (P @ e2).cpu().numpy().astype(np.float64)
        h = (P @ d).cpu().numpy().astype(np.float64); w = cosang[idx].cpu().numpy().astype(np.float64)
        nid, comp, nu, nv, nh, nw, ncnt = _layered_components(u, v, h, w, cfg.layer_gap, cfg.layer_dh, cfg.link_radius)
        u0g, v0g = np.round(u).min(), np.round(v).min()
        ccount = np.bincount(comp, weights=ncnt)
        for c in np.nonzero(ccount >= cfg.min_chart_points)[0]:
            sel = np.nonzero(comp == c)[0]
            Hc, Wc = int(nu[sel].max() - nu[sel].min()) + 1, int(nv[sel].max() - nv[sel].min()) + 1
            uo, vo = int(nu[sel].min()), int(nv[sel].min())
            lin = (nu[sel] - uo) * Wc + (nv[sel] - vo)
            cntc = np.bincount(lin, minlength=Hc * Wc)
            hsum = np.bincount(lin, weights=nh[sel], minlength=Hc * Wc)
            good = cntc >= 1
            if cfg.drop_folds:
                good = cntc == 1                          # a cell visited twice by one component = ambiguous
            else:
                hsum = np.where(cntc > 1, hsum / np.maximum(cntc, 1), hsum)
            m = torch.from_numpy(good.reshape(Hc, Wc).astype(np.float32)).to(dev)
            hm = torch.from_numpy(np.where(good, hsum, 0).reshape(Hc, Wc).astype(np.float32)).to(dev)
            sm = blur2d(m, cfg.fill_sigma)
            hf = blur2d(hm, cfg.fill_sigma) / sm.clamp(min=1e-6)
            footprint = torch.from_numpy(ndimage.binary_closing(good.reshape(Hc, Wc), iterations=2)).to(dev)
            valid = (sm > 0.25) & footprint
            if int(valid.sum()) < cfg.min_chart_points:
                continue
            gu = torch.zeros_like(hf); gv = torch.zeros_like(hf)
            gu[1:-1] = (hf[2:] - hf[:-2]) / 2; gv[:, 1:-1] = (hf[:, 2:] - hf[:, :-2]) / 2
            nn_ = d[None, None, :] - gu[..., None] * e1 - gv[..., None] * e2
            nn_ = nn_ / nn_.norm(dim=-1, keepdim=True)
            wcell = (((nn_ @ d) - cos_cone) / (1 - cos_cone)).clamp(0, 1) * valid
            charts.append(Chart(d, e1, e2, (float(u0g + uo), float(v0g + vo)), hf, nn_, valid, wcell))
    return charts


def _node_graph(u, v, h, gap, dh, radius=1):
    """Layer nodes per (u,v) cell and symmetric CSR adjacency between nodes of neighbouring cells (nearest height,
    |dh| <= tol). Returns nid (per point), node cell u/v, node height, node count, CSR indptr/indices."""
    from scipy.sparse import coo_matrix
    ui = np.round(u).astype(np.int64); vi = np.round(v).astype(np.int64)
    ui -= ui.min(); vi -= vi.min()
    Wc = int(vi.max()) + 2 * radius + 3
    vi += radius + 1
    cell = ui * Wc + vi
    order = np.lexsort((h, cell))
    cs, hs = cell[order], h[order]
    new = np.ones(len(cs), bool)
    new[1:] = (cs[1:] != cs[:-1]) | (np.diff(hs) > gap)
    nid_sorted = np.cumsum(new) - 1
    nid = np.empty_like(nid_sorted); nid[order] = nid_sorted
    nn = int(nid_sorted[-1]) + 1
    cnt = np.bincount(nid, minlength=nn).astype(np.float64)
    nh = np.bincount(nid, weights=h, minlength=nn) / np.maximum(cnt, 1)
    ncell = np.zeros(nn, np.int64); ncell[nid] = cell
    o2 = np.lexsort((nh, ncell)); kc, kh = ncell[o2], nh[o2]
    key = kc.astype(np.float64) * 1e5 + kh
    rows, cols = [], []
    for du in range(0, radius + 1):
        for dv in range(-radius, radius + 1):
            if du == 0 and dv <= 0:
                continue
            tol = dh * max(1.0, float(np.hypot(du, dv)))
            tc = ncell + du * Wc + dv
            lo = np.searchsorted(kc, tc, side="left"); hi = np.searchsorted(kc, tc, side="right")
            src = np.nonzero(hi > lo)[0]
            if len(src) == 0:
                continue
            q = tc[src].astype(np.float64) * 1e5 + nh[src]
            pp = np.searchsorted(key, q)
            best = np.full(len(src), -1, np.int64); bestd = np.full(len(src), np.inf)
            for cand in (pp - 1, pp):
                okc = (cand >= lo[src]) & (cand < hi[src])
                cc = np.clip(cand, 0, len(key) - 1)
                dd = np.where(okc, np.abs(kh[cc] - nh[src]), np.inf)
                better = dd < bestd
                best = np.where(better, o2[cc], best); bestd = np.where(better, dd, bestd)
            ok = bestd <= tol
            rows.append(src[ok]); cols.append(best[ok])
    r = np.concatenate(rows) if rows else np.zeros(0, np.int64); c = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    g = coo_matrix((np.ones(2 * len(r)), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(nn, nn)).tocsr()
    return nid, ncell // Wc, ncell % Wc - (radius + 1), nh, cnt, g.indptr, g.indices, Wc


def _grow_patches(nu, nv, nh, ncnt, indptr, indices, max_steps, min_nodes, rng_seed=0):
    """Level-synchronous BFS patches over the node graph. A patch takes at most one node per cell (the one closest in
    height to its parent), so it is single-valued and stays on one sheet where sheets touch. Seeds are the unassigned
    nodes with most points. Patches may overlap. Returns list of node-index arrays. (numpy-only inner loop)"""
    nn = len(nh)
    assigned = np.zeros(nn, bool)
    order = np.argsort(-ncnt, kind="stable")
    W = int(nv.max()) + 2
    cellkey = nu.astype(np.int64) * W + nv.astype(np.int64)
    ncell = int(cellkey.max()) + 1
    taken = np.zeros(ncell, bool)
    deg = np.diff(indptr)
    patches = []
    for s in order:
        if assigned[s]:
            continue
        members = [np.array([s])]
        taken[cellkey[s]] = True
        frontier = np.array([s])
        for _ in range(max_steps):
            lens = deg[frontier]
            tot = int(lens.sum())
            if tot == 0:
                break
            par = np.repeat(frontier, lens)
            offs = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
            nb = indices[np.repeat(indptr[frontier], lens) + offs]
            ck = cellkey[nb]
            ok = ~taken[ck]
            if not ok.any():
                break
            nb, par, ck = nb[ok], par[ok], ck[ok]
            dhh = np.abs(nh[nb] - nh[par])
            o = np.lexsort((dhh, ck))
            nb, ck = nb[o], ck[o]
            first = np.ones(len(nb), bool); first[1:] = ck[1:] != ck[:-1]
            nb = nb[first]
            taken[cellkey[nb]] = True
            members.append(nb)
            frontier = nb
        mem = np.unique(np.concatenate(members))
        taken[cellkey[mem]] = False
        assigned[mem] = True
        if ncnt[mem].sum() >= min_nodes:
            patches.append(mem)
    return patches


def build_charts_grown(pts: torch.Tensor, n: torch.Tensor, shape, cfg: "UnrollConfig") -> list:
    """Charts from BFS-grown single-valued patches per cone direction (robust where sheets touch)."""
    charts = []
    if pts.shape[0] == 0:
        return charts
    dev, dt = pts.device, pts.dtype
    dirs = icosa_dirs(dev, dt)
    cos_cone = float(np.cos(np.deg2rad(cfg.cone_deg)))
    for d in dirs:
        cosang = n @ d
        member = cosang > cos_cone
        if int(member.sum()) < cfg.min_chart_points:
            continue
        idx = torch.nonzero(member)[:, 0]
        e1, e2 = plane_basis(d)
        P = pts[idx]
        u = (P @ e1).cpu().numpy().astype(np.float64); v = (P @ e2).cpu().numpy().astype(np.float64)
        h = (P @ d).cpu().numpy().astype(np.float64)
        nid, nu, nv, nh, ncnt, indptr, indices, _ = _node_graph(u, v, h, cfg.layer_gap, cfg.layer_dh, cfg.link_radius)
        u0g, v0g = np.round(u).min(), np.round(v).min()
        for mem in _grow_patches(nu, nv, nh, ncnt, indptr, indices, cfg.patch_steps, cfg.min_chart_points):
            uo, vo = int(nu[mem].min()), int(nv[mem].min())
            Hc, Wc = int(nu[mem].max()) - uo + 1, int(nv[mem].max()) - vo + 1
            lin = (nu[mem] - uo) * Wc + (nv[mem] - vo)
            good = np.zeros(Hc * Wc, bool); good[lin] = True
            hgrid = np.zeros(Hc * Wc); hgrid[lin] = nh[mem]
            # CPU blur: charts are small and shapes vary (cuDNN autotune per shape costs ~20 ms each on GPU)
            g2 = good.reshape(Hc, Wc).astype(np.float32)
            smn = ndimage.gaussian_filter(g2, cfg.fill_sigma, mode="nearest", truncate=3.0)
            hfn = ndimage.gaussian_filter(hgrid.reshape(Hc, Wc).astype(np.float32), cfg.fill_sigma, mode="nearest", truncate=3.0) / np.maximum(smn, 1e-6)
            fp = ndimage.binary_closing(good.reshape(Hc, Wc), iterations=2)
            sm = torch.from_numpy(smn).to(dev); hf = torch.from_numpy(hfn).to(dev)
            valid = (sm > 0.25) & torch.from_numpy(fp).to(dev)
            if int(valid.sum()) < cfg.min_chart_points:
                continue
            gu = torch.zeros_like(hf); gv = torch.zeros_like(hf)
            gu[1:-1] = (hf[2:] - hf[:-2]) / 2; gv[:, 1:-1] = (hf[:, 2:] - hf[:, :-2]) / 2
            nn_ = d[None, None, :] - gu[..., None] * e1 - gv[..., None] * e2
            nn_ = nn_ / nn_.norm(dim=-1, keepdim=True)
            wcell = (((nn_ @ d) - cos_cone) / (1 - cos_cone)).clamp(0, 1) * valid
            charts.append(Chart(d, e1, e2, (float(u0g + uo), float(v0g + vo)), hf, nn_, valid, wcell))
    return charts


def surface_volume(ct: torch.Tensor, chart: Chart, layers: int, center: int, step: float = 1.0) -> torch.Tensor:
    X = chart.positions()                                   # (Hc,Wc,3)
    t = (torch.arange(layers, device=ct.device, dtype=ct.dtype) - center) * step  # depth into papyrus
    P = X[None] - t[:, None, None, None] * chart.n[None]    # n points to air => minus goes into papyrus
    return sample_points(ct, P)                             # (L,Hc,Wc)


@dataclass
class LocalUnroll:
    surface_model: SurfaceModel
    teachers: list
    cfg: UnrollConfig = field(default_factory=UnrollConfig)
    combine: str = "mean"   # how teacher probs are combined: mean | zmean (z-score mean then sigmoid)

    @torch.no_grad()
    def __call__(self, ct: torch.Tensor, umb_yx: torch.Tensor | None = None, return_debug: bool = False):
        ct = ct.float()
        D, H, W = ct.shape
        prob = self.surface_model(ct).float()
        pts, n = thin_surface(prob, self.cfg, None if umb_yx is None else umb_yx.to(ct.dtype))
        builder = {"grown": build_charts_grown, "layered": build_charts_layered, "voxel": build_charts}[self.cfg.charts]
        charts = builder(pts, n, (D, H, W), self.cfg)
        acc = torch.zeros_like(ct); wsum = torch.zeros_like(ct)
        recto = torch.zeros_like(ct); rw = torch.zeros_like(ct)
        lo, hi = self.cfg.slab
        for ch in charts:
            probs = []
            for t in self.teachers:
                sv = surface_volume(ct, ch, t.layers, t.center)
                probs.append(t(sv).float())
            p = torch.stack(probs).mean(0) if self.combine == "mean" else _zmean(probs, ch.valid)
            if return_debug:
                ch.prob = p
            X = ch.positions()
            w = ch.weight * (ch.weight > self.cfg.min_cell_weight)
            for depth in range(lo, hi + 1):
                splat_nearest(acc, wsum, X - depth * ch.n, p, w)
            splat_nearest(recto, rw, X, torch.ones_like(p), w)
        ink = torch.where(wsum > 0, acc / wsum.clamp(min=1e-6), torch.zeros_like(acc))
        out = {"ink": ink, "weight": wsum, "recto": (rw > 0).float(), "sheet_prob": prob}
        if return_debug:
            out.update(pts=pts, normals=n, charts=charts)
        return out


def _zmean(probs: list[torch.Tensor], valid: torch.Tensor) -> torch.Tensor:
    zs = []
    for p in probs:
        logit = torch.logit(p.clamp(1e-4, 1 - 1e-4))
        v = logit[valid]
        zs.append((logit - v.mean()) / v.std().clamp(min=1e-3) if v.numel() > 10 else logit)
    return torch.sigmoid(torch.stack(zs).mean(0))


# ---------------------------------------------------------------- simple models usable without weights (tests, baselines)
class ThresholdSurface:
    """Mid-sheet proxy from CT intensity (tests / sanity baseline): a strong blur makes the profile across a sheet
    peak at its middle; linear map, no top clamp (a clamp would flatten the peak)."""

    def __init__(self, lo: float = 25.0, hi: float = 180.0, sigma: float = 2.0):
        self.lo, self.hi, self.sigma = lo, hi, sigma

    def __call__(self, ct: torch.Tensor) -> torch.Tensor:
        from ink3d.geom import blur3d
        return ((blur3d(ct, self.sigma) - self.lo) / (self.hi - self.lo)).clamp(min=0)


class FaceSurface:
    """Recto-face proxy: papyrus voxels with air towards the scroll axis. For tests on phantoms."""

    def __init__(self, umb_yx, thr: float = 100.0):
        self.umb, self.thr = umb_yx, thr

    def __call__(self, ct: torch.Tensor) -> torch.Tensor:
        from ink3d.geom import blur3d
        occ = (blur3d(ct, 0.7) > self.thr).float()
        return blur3d(occ, 1.0)


class LayerMeanTeacher:
    """Toy 2.5D 'model': ink = brighter first papyrus layers. Used only in tests."""
    layers, center = 9, 4

    def __init__(self, depth=(0, 2), scale: float = 0.1, bias: float = 0.0):
        self.depth, self.scale, self.bias = depth, scale, bias

    def __call__(self, sv: torch.Tensor) -> torch.Tensor:
        a = sv[self.center + self.depth[0]: self.center + self.depth[1] + 1].mean(0)
        b = sv[self.center + 3:].mean(0)
        return torch.sigmoid(self.scale * (a - b) + self.bias)


def build_unroll(a, device):
    """CLI glue (moved from ink3d/teachers.py; the unroll path is not reachable from infer.py): --surface m7|threshold, --teachers readerv3,readerv4,argusv3,ink9um42."""
    import os
    from pathlib import Path
    from ink3d.teachers import HF, M7Surface, ReaderTeacher, find_nnunet_dir, hf_file
    cache = os.environ.get("INK3D_CACHE", str(Path(a.weights_dir).resolve()))
    if a.surface == "m7":
        surf = M7Surface(find_nnunet_dir(hf_file(HF["m7"][0], None, cache)), device)
    elif a.surface == "threshold":
        surf = ThresholdSurface()
    else:
        raise SystemExit(f"unknown surface model {a.surface}")
    teachers = []
    for name in a.teachers.split(","):
        repo, fn = HF[name]
        path = hf_file(repo, fn, cache)
        if path.is_dir():
            cands = sorted(path.rglob("*.pth")) + sorted(path.rglob("*.pt"))
            path = cands[0]
        teachers.append(ReaderTeacher(path, device))
    cfg = UnrollConfig(**json_or_empty(getattr(a, "unroll_cfg", "")))
    return LocalUnroll(surf, teachers, cfg, combine="zmean" if len(teachers) > 1 else "mean")


def json_or_empty(s):
    import json
    import os
    from pathlib import Path
    if not s:
        return {}
    return json.loads(Path(s).read_text()) if os.path.exists(s) else json.loads(s)
