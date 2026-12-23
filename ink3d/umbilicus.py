"""Umbilicus (scroll axis) from the CT itself, for volumes without a published one.

Per z (every --step level-0 slices): read one slice at pyramid level L, 2D structure tensor on the papyrus, take
coherent pixels' sheet normals, and find the point closest (weighted least squares, IRLS-Huber) to all normal lines:
wound sheets' normals converge on the axis. Output: JSON {"points": [[z, y, x], ...], "order": "zyx"} in level-0 voxels,
plus the fit quality: "spread" (per point: median distance in level-0 voxels of the normal lines from the fitted
centre, before the z smoothing) and "median_spread". Allowed by the 3D Ink rules ("an umbilicus file ... may be used as
an extra input").

  python -m ink3d.umbilicus --volume URL --out umb.json [--level 3] [--step 256] [--method legacy|core]

Methods. --method legacy (the default, unchanged; the benchmarks' estimated files data/umb/estimated/ come from it): the
normal-line fit above. --method core (from branch lu, 18.12.2026): per slice the centre of the papyrus core (Otsu papyrus
mask of the non-zero voxels, closed, holes filled, specks dropped; centroid of the pixels deeper than half the maximum
distance to the section edge); slices whose section is under half the median area (scroll ends, broken-off fragments)
carry the nearest trusted estimate; robust smoothing along z (rolling median of 9, 3 MAD outlier rejection, mean). On the
12 published umbilici (z below the reserved thirds only) its recto side agrees with the official one on 0.966 of the
coherent papyrus pixels on average, worst scroll 0.905, against 0.946 / 0.859 for legacy (docs/umbilicus_check.md,
docs/umbilicus_core_vs_official.json); on PHerc0846A it puts the recto side right on 25 of the 28 label tiles (legacy 9).
Its "spread" is the legacy fit-quality number evaluated at the core centre (the median distance of the slice's coherent
sheet-normal lines from the smoothed centre the run uses), so the SPREAD_WARN level means the same for both methods.
The reserved-region runs do not use this estimate: hand-made axes exist for the six scrolls without an official file
(data/umb/handmade/, data/reserved_manifest.json), and core lies a median 2.6 mm from them (docs/umbilicus_check.md,
section 6). It is for scrolls that have neither.

Quality. A small spread means the sheet normals converge on one axis. A large one means they do not (compressed or
flattened papyrus, strong deformation), and then the recto side can come out wrong, which makes the reader see the
sheets from behind. Logged runs: PHerc0841 394, PHerc0191 535, 0257 552, 1218 588, 1545 632, PHerc0846A 826, 0268 931
(median, level-0 voxels). On PHerc0846A the estimate puts the recto side wrong at 74-100 % of the label points (the label
tiles' mesh normals) of 6 of the 7 clean label sheets, all in the top of the volume (z > ~10.8k; agreement 0.000-0.261),
and right only on the seventh sheet, low in the volume (z 3.1-4.7k) (docs/umbilicus_check.md).
The script prints a WARNING when the median spread exceeds SPREAD_WARN and lists the z of the slices above it.
What to do: wherever an official or a hand-made umbilicus exists, use it instead of this estimate (data/umb/official/,
data/umb/handmade/, or the scroll's published umbilicus file); otherwise check the estimate visually on a few slices,
and treat results in the flagged z ranges as low confidence.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import ndimage

from .volume import Volume

SPREAD_WARN = 700.0   # level-0 voxels; above it the axis fit is poor (see the module docstring)


def slice_axis(img: np.ndarray, sigma_d=1.0, sigma_i=4.0, min_coh=0.5, iters=6, init=None):
    f = ndimage.gaussian_filter(img.astype(np.float32), sigma_d)
    gy, gx = np.gradient(f)
    jyy = ndimage.gaussian_filter(gy * gy, sigma_i); jxx = ndimage.gaussian_filter(gx * gx, sigma_i)
    jxy = ndimage.gaussian_filter(gx * gy, sigma_i)
    tr = jyy + jxx
    disc = np.sqrt(((jyy - jxx) / 2) ** 2 + jxy ** 2)
    l1 = tr / 2 + disc; l2 = tr / 2 - disc
    coh = (l1 - l2) / np.maximum(l1 + l2, 1e-6)
    # dominant eigenvector (normal to sheets): angle
    theta = 0.5 * np.arctan2(2 * jxy, jyy - jxx)
    ny, nx = np.cos(theta), np.sin(theta)
    m = (coh > min_coh) & (img > np.percentile(img[img > 0], 30) if (img > 0).any() else False)
    ys, xs = np.nonzero(m)
    if len(ys) < 200:
        return None
    sel = np.random.default_rng(0).choice(len(ys), size=min(len(ys), 40000), replace=False)
    p = np.stack([ys[sel], xs[sel]], 1).astype(np.float64)
    d = np.stack([ny[ys[sel], xs[sel]], nx[ys[sel], xs[sel]]], 1)
    w = coh[ys[sel], xs[sel]].astype(np.float64)
    c = np.array(init if init is not None else [img.shape[0] / 2, img.shape[1] / 2], np.float64)
    I = np.eye(2)
    for _ in range(iters):
        M = I[None] - d[:, :, None] * d[:, None, :]
        r = p - c
        dist = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", r, M, r), 0))
        s = np.median(dist) + 1e-6
        ww = w * np.minimum(1.0, 1.5 * s / np.maximum(dist, 1e-6))   # Huber
        A = (ww[:, None, None] * M).sum(0); b = (ww[:, None, None] * M @ p[:, :, None]).sum(0)[:, 0]
        c = np.linalg.solve(A + 1e-6 * I, b)
    return c, float(np.median(dist))


# ------------------------------------------------------------------------------------------- --method core (branch lu, 18.12)
def otsu(v):
    h, e = np.histogram(v, 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def papyrus_section(img):
    """The papyrus cross-section of one slice: above the Otsu threshold of the non-zero voxels (drops dim mounts /
    supports that some masked volumes keep), closed, holes filled, components under 2 % of the section dropped; None
    when it is smaller than 100 pixels."""
    nz = img > 0
    if nz.sum() < 100:
        return None
    p2 = img > otsu(img[nz])
    filled = ndimage.binary_fill_holes(ndimage.binary_closing(p2, iterations=4))
    lab, n = ndimage.label(filled)
    if n > 1:
        sz = ndimage.sum(filled, lab, np.arange(1, n + 1))
        filled = np.isin(lab, 1 + np.nonzero(sz >= 0.02 * sz.sum())[0])
    if filled.sum() < 100:
        return None
    return filled


def slice_core(img, core_q=0.5):
    """(centre (y, x) of the papyrus core, section area) of one slice in its own pixels, or None: the centroid of the
    section pixels whose distance to the section edge is >= core_q x its maximum."""
    filled = papyrus_section(img)
    if filled is None:
        return None
    dt = ndimage.gaussian_filter(ndimage.distance_transform_edt(filled), 3)
    core = dt >= core_q * dt.max()
    return np.array(ndimage.center_of_mass(core), np.float64), float(filled.sum())


def normal_lines(img, min_coh=0.5, n=40000, sigma_d=1.0, sigma_i=4.0):
    """Coherent papyrus pixels of a slice and their in-plane sheet normals (as slice_axis): (p (n, 2), d (n, 2)) or None."""
    f = ndimage.gaussian_filter(img.astype(np.float32), sigma_d)
    gy, gx = np.gradient(f)
    jyy = ndimage.gaussian_filter(gy * gy, sigma_i); jxx = ndimage.gaussian_filter(gx * gx, sigma_i)
    jxy = ndimage.gaussian_filter(gx * gy, sigma_i)
    disc = np.sqrt(((jyy - jxx) / 2) ** 2 + jxy ** 2); tr = jyy + jxx
    coh = 2 * disc / np.maximum(tr, 1e-6)
    theta = 0.5 * np.arctan2(2 * jxy, jyy - jxx)
    m = (coh > min_coh) & (img > np.percentile(img[img > 0], 30))
    ys, xs = np.nonzero(m)
    if len(ys) < 200:
        return None
    sel = np.random.default_rng(0).choice(len(ys), size=min(len(ys), n), replace=False)
    ys, xs = ys[sel], xs[sel]
    return (np.stack([ys, xs], 1).astype(np.float64), np.stack([np.cos(theta[ys, xs]), np.sin(theta[ys, xs])], 1))


def line_spread(lines, c):
    """Median distance of the normal lines from the point c (the legacy fit-quality number, any centre)."""
    if lines is None:
        return None
    p, d = lines
    r = p - np.asarray(c, np.float64)
    along = (r * d).sum(1)
    return float(np.median(np.sqrt(np.maximum((r * r).sum(1) - along ** 2, 0))))


def robust_smooth(z, yx, win=9, k=3.0, min_mad=8.0):
    """Robust along-z smoothing: rolling median (window win), drop points farther than k x MAD (floored at min_mad) from
    it, then a rolling mean of the survivors at every z. yx: (n, 2)."""
    n = len(z)
    if n < 3:
        return yx.copy()
    h = win // 2
    med = np.array([np.median(yx[max(0, i - h): i + h + 1], 0) for i in range(n)])
    res = np.linalg.norm(yx - med, axis=1)
    mad = max(np.median(res) * 1.4826, min_mad)
    keep = res <= k * mad
    if keep.sum() < 2:
        return med
    out = np.empty_like(yx)
    zk, yk = z[keep], yx[keep]
    for i in range(n):
        j = np.abs(zk - z[i]) <= h * (np.median(np.diff(z)) if n > 1 else 1)
        out[i] = yk[j].mean(0) if j.any() else med[i]
    return out


# the --method core settings (branch lu, chosen on the 12 published umbilici, z below the reserved thirds only)
CORE = {"core_q": 0.5, "win": 9, "k": 3.0, "end_area": 0.5}


def estimate_core(get_slice, depth, f, step=256, core_q=CORE["core_q"], win=CORE["win"], k=CORE["k"],
                  end_area=CORE["end_area"], with_spread=True):
    """--method core on a whole volume. get_slice(i) -> level slice i (level factor f; depth = level slices).
    Returns (points (n, 3) zyx level 0, rows): rows per used slice {z, y_raw, x_raw, area, trusted, spread} in level-0
    voxels; spread = median distance of the slice's normal lines from the smoothed centre (None: too few coherent pixels)."""
    raw, lines = [], []
    for zi in range(0, depth, max(1, step // f)):
        img = np.asarray(get_slice(zi))
        if (img > 0).mean() < 0.02:
            continue
        r = slice_core(img, core_q)
        if r is None:
            continue
        c, area = r
        raw.append([zi * f, c[0] * f, c[1] * f, area * f * f])
        lines.append(normal_lines(img) if with_spread else None)
    R = np.array(raw, np.float64).reshape(-1, 4)
    if not len(R):
        raise SystemExit("umbilicus --method core: no slice with papyrus")
    ok = R[:, 3] >= end_area * np.median(R[:, 3]) if end_area > 0 else np.ones(len(R), bool)
    if end_area > 0 and ok.sum() >= 3 and not ok.all():
        T = R[ok]
        Ts = robust_smooth(T[:, 0], T[:, 1:3], win=win, k=k, min_mad=8.0 * f)
        sm = np.stack([np.interp(R[:, 0], T[:, 0], Ts[:, 0]), np.interp(R[:, 0], T[:, 0], Ts[:, 1])], 1)
    else:
        ok = np.ones(len(R), bool)
        sm = robust_smooth(R[:, 0], R[:, 1:3], win=win, k=k, min_mad=8.0 * f)
    pts = np.concatenate([R[:, :1], sm], 1)
    rows = []
    for i in range(len(R)):
        s = line_spread(lines[i], sm[i] / f) if with_spread else None
        rows.append({"z": int(R[i, 0]), "y_raw": round(float(R[i, 1]), 1), "x_raw": round(float(R[i, 2]), 1),
                     "area": int(round(R[i, 3])), "trusted": bool(ok[i]), "spread": None if s is None else round(s * f, 1)})
    return pts, rows


def core_record(pts, rows, volume, level, step):
    """The JSON written by --method core (the format infer.py reads, plus the per-slice quality record)."""
    sp = [r["spread"] for r in rows]
    vals = [s for s in sp if s is not None]
    med = round(float(np.median(vals)), 1) if vals else None
    return {"points": np.round(pts, 1).tolist(), "order": "zyx", "method": "core",
            "source": "ink3d.umbilicus --method core (CT papyrus-core centre, branch lu 18.12.2026)",
            "volume": volume, "level": level, "step": step, "params": CORE,
            "spread": sp, "median_spread": med, "spread_warn": SPREAD_WARN,
            "z_spread_above_warn": [r["z"] for r in rows if r["spread"] is not None and r["spread"] > SPREAD_WARN],
            "slices": rows,
            "spread_note": "per point: median distance (level-0 voxels) of the slice's coherent sheet-normal lines from the "
                           "smoothed core centre (the legacy fit-quality number at this centre); large = the sheets do not "
                           "wind round this axis cleanly (crushed papyrus) and the recto side is less certain there. "
                           "trusted false = section under end_area x the median area: the slice carries the nearest "
                           "trusted estimate. Use an official umbilicus where one exists."}


def _warn(med, high):
    if med is not None and med > SPREAD_WARN:
        print(f"WARNING: median spread {med:.0f} level-0 voxels > {SPREAD_WARN:.0f}: the axis fit is poor and the recto "
              "side may be wrong; use an official umbilicus file if one exists", flush=True)
    elif high:
        print(f"WARNING: spread > {SPREAD_WARN:.0f} level-0 voxels at z = {high} (median {med:.0f}): low confidence there",
              flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--step", type=int, default=256)
    ap.add_argument("--method", default="legacy", choices=["legacy", "core"],
                    help="legacy (default): normal-line fit; core: papyrus-core centre (see the module docstring)")
    a = ap.parse_args(argv)
    vol = Volume(a.volume, a.level)
    arr = vol.open()
    f = 1 << a.level
    D = arr.shape[0]
    if a.method == "core":
        cache = {}

        def get(i):                       # one chunk-slab read per chunk depth (zarr would re-read it for every slice)
            c = (getattr(arr, "chunks", None) or (1,))[0] or 1
            b = (i // c) * c
            if b not in cache:
                cache.clear(); cache[b] = np.asarray(arr[b: min(D, b + c)])
            return cache[b][i - b]
        pts, rows = estimate_core(get, D, f, step=a.step)
        for r in rows:
            print(json.dumps(r), flush=True)
        rec = core_record(pts, rows, a.volume, a.level, a.step)
        json.dump(rec, open(a.out, "w"))
        _warn(rec["median_spread"], rec["z_spread_above_warn"])
        return
    pts = []
    prev = None
    for z in range(0, D, max(1, a.step // f)):
        img = np.asarray(arr[z])
        if (img > 0).mean() < 0.02:
            continue
        r = slice_axis(img, init=prev)
        if r is None:
            continue
        c, spread = r
        prev = c
        pts.append([z * f, c[0] * f, c[1] * f, spread * f])
        print(json.dumps({"z": z * f, "y": round(c[0] * f, 1), "x": round(c[1] * f, 1), "spread": round(spread * f, 1)}), flush=True)
    P = np.array(pts)
    # smooth along z (median of 5) for robustness
    sm = P.copy()
    for i in range(len(P)):
        lo, hi = max(0, i - 2), min(len(P), i + 3)
        sm[i, 1:3] = np.median(P[lo:hi, 1:3], 0)
    spread = P[:, 3].round(1)
    med = float(np.median(spread))
    high = [int(z) for z, s in zip(P[:, 0], spread) if s > SPREAD_WARN]
    json.dump({"points": sm[:, :3].round(1).tolist(), "order": "zyx", "source": "ink3d.umbilicus (CT structure tensor)",
               "volume": a.volume, "level": a.level, "spread": spread.tolist(), "median_spread": round(med, 1),
               "spread_warn": SPREAD_WARN, "z_spread_above_warn": high,
               "spread_note": "per point: median distance (level-0 voxels) of the slice's sheet-normal lines from the fitted "
                              "centre, before z smoothing; large = poor fit (see ink3d/umbilicus.py). Use an official "
                              "umbilicus where one exists."}, open(a.out, "w"))
    if med > SPREAD_WARN:
        print(f"WARNING: median spread {med:.0f} level-0 voxels > {SPREAD_WARN:.0f}: the axis fit is poor and the recto "
              "side may be wrong; use an official umbilicus file if one exists", flush=True)
    elif high:
        print(f"WARNING: spread > {SPREAD_WARN:.0f} level-0 voxels at z = {high} (median {med:.0f}): low confidence there",
              flush=True)


if __name__ == "__main__":
    main()
