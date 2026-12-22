"""Whole-volume / z-ROI / bbox inference with the entry's crop predictor.

  python -m ink3d.infer --volume URL_OR_PATH --umbilicus umb.json (--zroi Z0 Z1 | --bbox Z0 Y0 X0 Z1 Y1 X1) \
      --out pred.zarr [--mode entry] [--worker i --workers n] [--resume] [--no-single-pass [--block 1024]] [--no-seamless]

THE ENTRY is --mode entry with --seamless; both are the defaults (--no-seamless turns seamless blending off: cheaper, but
the output then depends on the block split; not the entry). The seamless output is computed in a single pass by default
(--single-pass, "Single pass" below: every crop of the global grid once per run, bit-identical to the block schedule
--no-single-pass, which computes the crops on block faces once per block they touch). The entry reads the sheets with reader-v3, the reader the
prize page names as allowed. The other modes are alternatives, not the entry (see "Modes" below); the alt_argus* modes use
argus-v3, which is NOT named on the prize page (the training data of its label teachers is undocumented), and need an
image built with --build-arg WITH_ARGUS=1 (the default image does not contain argus-v3). alt_argus = the entry's pipeline
with argus-v3 instead of reader-v3 (the entry until 20.12.2026; the two are close on the second benchmark,
docs/bootstrap.json); alt_argus_fast = alt_argus without the dihedral TTA x8 (on the second benchmark lower than
alt_argus: PHerc1447 windows point AUC -0.015, bootstrap 95 % interval [-0.024, -0.005]; so the entry keeps the TTA).
Names before 21.12.2026 are still accepted (MODE_ALIASES: quality_rv3 = entry, quality = alt_argus, fast = alt_argus_fast,
quality_v21 = alt_argus_v21, draft = alt_argus_draft); the output records the new name.

Output (--out): an OME-Zarr group (zarr format 2, OME-NGFF 0.4 multiscales) with two arrays, both with the volume's
level shape, chunks 128^3, written block by block in volume coordinates:
  ink       uint8, 0..255 = ink probability x 255 (rounded). Zstd level 3.
  coverage  uint8, 1 where at least one crop wrote a sheet value for this voxel (the predictor found a sheet there and
            splatted its recto slab), else 0. So ink 0 with coverage 1 = "sheet, no ink", coverage 0 = "no sheet seen /
            not computed". Blosc zstd with bit shuffle.
The group's .zattrs hold "multiscales" (one entry per array, axes z/y/x in micrometer, scale = the voxel spacing at
--level) and "ink3d" (mode, crop, step, seamless, volume, level, spacing and its source). Read it with
ink3d.infer.open_output(path) or zarr.open_group(path)["ink"]. A later run into the same --out must use the same
volume shape, mode, crop, step, level and seamless setting (refused otherwise), so one zarr never mixes settings.
Voxels no crop reached are 0 in both arrays, including voxels whose only crops were skipped as near-empty (less than
MIN_FILL = 2 % non-zero CT: air or the masked outside of the scroll). A block that gets no crop at all is not written
(it stays at the fill value 0); this is logged per block ("crops": 0 with a "warning" and the counts of skipped crops)
and summarised at the end of the run, so an empty output is never silent.
Disk size (uint8, chunks 128^3, the compressors above): measured on a fully papyrus-filled PHerc0841 bbox
(512x768x768, docs/ablation.md seamless run) 0.68 MB per ink chunk and about 0.06 MB per coverage chunk (of 2.1 MB raw),
i.e. ~0.74 MB per 128^3 chunk with papyrus; chunks outside the scroll are never written. With the papyrus chunk counts
of docs/count_*_t2.json (31k-116k per reserved third) that is ~23-86 GB per reserved third (e.g. PHerc0211 ~41 GB),
~580 GB for all 13 thirds. Raw uint8 would be about 3x as much.

Voxel spacing. Read from the volume's OME-Zarr metadata (multiscales coordinateTransformations scale of --level, when
the axes carry a physical unit); the open-data volumes give scale 1.0 without a unit, so the fallback is the
"-<um>um-" in the volume name (e.g. 20250821151531-9.366um-1.2m-113keV-masked.zarr). --spacing-um is optional: when
given and the volume's own value differs by more than 1 %, infer.py refuses; it is used only when neither metadata nor
name give a spacing. The spacing is used for the 2.5 mm check (crop x spacing at --level must be <= 2.5 mm a side;
256 = 2.40 mm at 9.366 um) and recorded in the output; scans are read at their native scale (no resampling).

Crop grid. Crops are crop^3 voxels (default 256) on ONE global grid: crop starts at off + k*step on each axis with
off = -(crop - step) // 2, relative to the volume origin. Each crop's central step^3 "core" [k*step, (k+1)*step) tiles
the volume. Overlapping crops are blended per voxel with window3d (separable cosine-tapered window, edge 1/8 of the
crop, floor 1e-3) times the crop's own coverage mask (predictor weight > 0), then normalised by the summed weights
("simple blending" of overlapping crops).

Blocks. The output region is cut into blocks (--block, default 1024, starts aligned to multiples of 128); blocks are
independent. Two ways to choose a block's crops:
  --no-seamless  crops of the global grid whose core intersects the block. Each crop is computed once per run (cost =
              number of cores), but a voxel within (crop - step) / 2 of a block face misses the crops owned by the
              neighbouring block, so values there depend on where block faces fall (--block, --zroi, --bbox).
  --seamless (default, the entry)  every crop of the global grid that intersects the block. Every voxel gets every crop that covers it,
              so the output does not depend on --block / --worker / --zroi / --bbox (tests/test_infer.py checks this
              bit for bit). Crops that straddle block faces are computed once per block they touch: per axis
              (block + crop) / step crops instead of block / step, i.e. x1.95 the crops of the default at --block 1024
              (computed from the crop counts; seconds per crop measured equal, docs/ablation.md), x2.37 at 768
              (crop 256, step 128). Use the largest --block that fits in GPU memory (three block buffers, two float32;
              1024 fits a 48 GB L40S).
  --single-pass (default with --seamless) computes the --seamless output without blocks: every crop of the global grid
              exactly once per run (x1.00 the crops instead of x1.95), bit-identical to the block schedule (see "Single
              pass"). The block schedule is kept as the reference (--no-single-pass) and for remote --out.

Single pass (ink3d/single_pass.py has the details and the proof of the order argument). The reference blends each voxel's
crops in lexicographic order of their starts in float32; the single pass adds the same float32 terms in the same order,
so the uint8 output is bit for bit the block schedule's (tests/test_infer.py: several --workers splits, --zroi splits,
unaligned --bbox, a tiny RAM budget that forces spills, --near-points, and a run killed with SIGKILL and resumed).
Workers (--worker i --workers n) own contiguous ranges of crop rows (crop starts in z; balanced by the crops near the
points with --near-points); each sweeps its crops row by row into float32 accumulators per 128^3 output chunk and writes
a chunk as soon as its last crop is in. The 128-voxel chunk layers where two workers' rows meet are merged when both are
done (by whichever finishes last; a finished worker restarted with --resume retries the merge), so all workers of a run
must write to the same local --out directory. With --workers > 1 the crop must be twice the step (the default 256/128).
RAM: the unfinished chunks' accumulators (about two to three chunk layers of the worker's cross-section, 16 MB per
128^3 chunk) are kept up to --acc-ram-gb (default 16) and spill (Blosc-lz4) to OUT/ink3d_sp beyond that; the scratch
directory is deleted chunk by chunk as chunks are written and merged. GPU memory: one crop at a time (no block buffers).
Resume: --resume continues after the last checkpoint (--ckpt-sec, default 600 s), never adding a crop twice; a killed
single-pass worker loses at most the crops since its last checkpoint.

Resume (block schedule, --no-single-pass; the single pass checkpoints instead, see "Single pass"). After a block's chunks are written, infer.py writes a done marker for it inside the output group
(OUT/ink3d_done/Z0_Y0_X0_Z1_Y1_X1.json: the block, its crop counts, and a fingerprint of what decides its values beyond
the group's settings: the --near-points crop set and --incrop-cfg). Markers are written on every run. With --resume, a
block whose marker exists and has the same fingerprint is skipped; every other block is computed (again), so a run
killed in the middle of a block (spot interruption, OOM, kill) loses at most the blocks it was working on, and the
resumed output is the same as an uninterrupted run's (blocks are independent and each block's chunks are rewritten
whole; tests/test_infer.py kills a run with SIGKILL and checks this bit for bit). Restart a killed worker with the same
arguments plus --resume (with --worker i --workers n: the same i and n). Readers ignore the marker directory (zarr opens
"ink" and "coverage" as before; listing the group's members warns that ink3d_done is not a zarr node).

Parallel runs. The ONLY safe way to run several processes (or machines) into one --out at the same time is
--worker i --workers n with the same other arguments: workers get disjoint blocks (single pass: disjoint crop rows, and
each 128^3 chunk is written by exactly one process), so no two processes ever write the same 128^3 chunk. Separate runs with different --zroi / --bbox into one --out are safe only
when their bounds are multiples of 128 (or the volume end): an unaligned bound puts two runs' blocks into one chunk, and
concurrent writes to a chunk lose data. infer.py therefore refuses --zroi / --bbox bounds and a --block that are not
128-aligned unless --allow-unaligned (for one process at a time, e.g. a scoring bbox).

--near-points NPZ... (needs seamless, the default; for scoring): only compute crops whose box comes within --near-radius voxels of a
point (npz key "zyx"). Every voxel within that radius of a point still gets every crop that covers it, so the values
there are identical to a full --seamless run of the same region; elsewhere the output is incomplete.

Rule notes: the predictor sees exactly one crop and the crop's two umbilicus numbers (the axis position in the crop's
own y/x frame); nothing else (no mesh, no segmentation, no neighbouring crops, no state between crops).

Modes (--mode; one setting for every scroll; numbers in docs/ and WRITEUP.md):
  entry            THE ENTRY (default; old name quality_rv3): in-crop surface (atlas-mini-h) -> height-field sheets ->
                   reader-v3 (named on the prize page) with CT context on the whole height field and dihedral TTA x8 ->
                   recto slab -4..3 voxels splatted back into the crop
  alt_argus        alternative, not the entry (old name quality): the entry with argus-v3 instead of reader-v3 (argus-v3 is
                   not named on the prize page; the entry until 20.12.2026). Needs WITH_ARGUS=1 at image build.
  alt_argus_fast   alternative, not the entry (old name fast): alt_argus without the TTA (1 reader pass instead of 8)
  alt_argus_v21    alternative, not the entry (old name quality_v21): alt_argus with the previous recto slab -1..2
  alt_argus_draft  alternative, not the entry (old name draft): argus-v3, no reader context, no TTA, default slab
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from .volume import Volume, umbilicus_xy_at
from . import single_pass


WINDOW_EDGE = 0.125   # cosine taper over the outer 1/8 of the crop on each side
WINDOW_FLOOR = 1e-3
MIN_FILL = 0.02       # crops with less than 2 % non-zero CT are skipped
OUT_CHUNK = 128       # output chunk edge; blocks and --zroi/--bbox bounds must be multiples of it (see "Parallel runs")
SPACING_TOL = 0.01    # --spacing-um may differ from the volume's own spacing by at most 1 %
UNIT_UM = {"micrometer": 1.0, "micron": 1.0, "um": 1.0, "nanometer": 1e-3, "nm": 1e-3, "millimeter": 1e3, "mm": 1e3}


def window1d(n, device, edge=WINDOW_EDGE):
    x = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n
    e = edge
    w = torch.clamp(torch.minimum(x, 1 - x) / e, max=1.0)
    return (0.5 - 0.5 * torch.cos(math.pi * w)).clamp(min=WINDOW_FLOOR)


def window3d(n, device):
    w = window1d(n, device)
    return w[:, None, None] * w[None, :, None] * w[None, None, :]


def window_at(pos, n, edge=WINDOW_EDGE):
    """window3d evaluated at continuous in-crop ZYX positions pos (..., 3) (numpy, float64): equals window3d at integer
    positions; used by bench/bench0841.py to blend point samples with the same weights infer.py gives voxels."""
    x = (np.asarray(pos, np.float64) + 0.5) / n
    w = np.clip(np.minimum(x, 1 - x) / edge, None, 1.0)
    w = np.clip(0.5 - 0.5 * np.cos(np.pi * w), WINDOW_FLOOR, None)
    return np.prod(w, -1)


def grid_offset(crop, step):
    """Crop starts of the global grid are grid_offset + k*step (relative to the volume origin)."""
    return -((crop - step) // 2)


def crop_starts(lo, hi, crop, step, seamless):
    """Global-grid crop starts on one axis for the half-open voxel range [lo, hi).
    seamless: every crop [s, s + crop) that intersects the range; else every crop whose core [k*step, (k+1)*step)
    intersects it (crop s = off + k*step has its core at s - off)."""
    off = grid_offset(crop, step)
    if seamless:
        k0, k1 = (lo - crop - off) // step + 1, -((off - hi) // step) - 1
    else:
        k0, k1 = lo // step, -((-hi) // step) - 1
    return [off + k * step for k in range(int(k0), int(k1) + 1)]


def crops_near_points(zyx, crop, step, radius):
    """Set of global-grid crop starts (cz, cy, cx) whose box comes within radius voxels of any point (N, 3)."""
    p = np.asarray(zyx, np.float64).reshape(-1, 3)
    off = grid_offset(crop, step)
    lo = np.floor(p - radius).astype(np.int64); hi = np.ceil(p + radius).astype(np.int64) + 1
    k0 = (lo - crop - off) // step + 1; k1 = -((off - hi) // step) - 1
    if len(p):                                   # many points share their crop range: dedupe first (exact, much faster)
        kk = np.unique(np.concatenate([k0, k1], 1), axis=0)
        k0, k1 = kk[:, :3], kk[:, 3:]
    span = int((k1 - k0).max()) + 1 if len(p) else 0
    keys = []
    for dz in range(span):
        for dy in range(span):
            for dx in range(span):
                k = k0 + np.array([dz, dy, dx])
                ok = (k <= k1).all(1)
                keys.append(k[ok])
    if not keys:
        return set()
    ks = np.unique(np.concatenate(keys), axis=0)
    return {tuple(int(v) for v in off + kk * step) for kk in ks}


def load_umbilicus(path):
    if not path:
        return None
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "control_points" in d:     # official / VC3D umbilicus format (x, y, z)
        cp = [p for p in d["control_points"] if p.get("inside", True)]
        arr = np.array([[p["z"], p["y"], p["x"]] for p in cp], np.float64)
        arr = arr[np.argsort(arr[:, 0])]
        if len(arr) >= 5:                                  # median of 5 along z against stray estimates
            sm = arr.copy()
            for i in range(len(arr)):
                sm[i, 1:] = np.median(arr[max(0, i - 2): i + 3, 1:], 0)
            arr = sm
        return arr
    pts = d.get("points", d) if isinstance(d, dict) else d
    arr = np.asarray(pts, np.float64)
    order = json.loads(Path(path).read_text()).get("order", "zyx") if isinstance(d, dict) else "zyx"
    if order == "xyz":
        arr = arr[:, ::-1]
    return arr


def run_block(predictor, vol: Volume, block, crop, step, umb, device, min_fill=MIN_FILL, level_factor=1, seamless=False,
              allowed=None, stats=None, with_coverage=False):
    """Blend the crops of the global grid chosen for this block (see the module docstring) into a uint8 block.
    allowed: optional set of crop starts (cz, cy, cx); other crops are skipped (--near-points).
    stats: optional dict, filled with the counts of crops used, skipped as near-empty, and not near the points.
    Returns (ink uint8, n crops), or (ink uint8, coverage uint8, n crops) with with_coverage (coverage = 1 where the
    summed blending weight is > 0, i.e. at least one crop's coverage mask was > 0 there)."""
    z0, y0, x0, z1, y1, x1 = block
    acc = torch.zeros((z1 - z0, y1 - y0, x1 - x0), device=device)
    wsum = torch.zeros_like(acc)
    win = window3d(crop, device)
    zs, ys, xs = (crop_starts(lo, hi, crop, step, seamless) for lo, hi in ((z0, z1), (y0, y1), (x0, x1)))
    n = 0
    for cz in zs:
        for cy in ys:
            for cx in xs:
                if allowed is not None and (cz, cy, cx) not in allowed:
                    if stats is not None:
                        stats["not_near_points"] = stats.get("not_near_points", 0) + 1
                    continue
                raw = vol.read(cz, cy, cx, crop, crop, crop)
                if (raw > 0).mean() < min_fill:
                    if stats is not None:
                        stats["skipped_empty"] = stats.get("skipped_empty", 0) + 1
                    continue
                ct = torch.as_tensor(raw, device=device).float()
                umb_crop = None
                if umb is not None:
                    uyx = umbilicus_xy_at(umb, (cz + crop / 2) * level_factor) / level_factor
                    umb_crop = torch.tensor([uyx[0] - cy, uyx[1] - cx], device=device, dtype=torch.float32)
                out = predictor(ct, umb_crop)
                w = win * (out["weight"] > 0).float() if "weight" in out else win
                # paste the intersection with the block
                a = [max(cz, z0), max(cy, y0), max(cx, x0)]
                b = [min(cz + crop, z1), min(cy + crop, y1), min(cx + crop, x1)]
                if any(p >= q for p, q in zip(a, b)):
                    continue
                cs = (slice(a[0] - cz, b[0] - cz), slice(a[1] - cy, b[1] - cy), slice(a[2] - cx, b[2] - cx))
                bs = (slice(a[0] - z0, b[0] - z0), slice(a[1] - y0, b[1] - y0), slice(a[2] - x0, b[2] - x0))
                acc[bs] += out["ink"][cs] * w[cs]
                wsum[bs] += w[cs]
                n += 1
    if stats is not None:
        stats["used"] = n
    ink = torch.where(wsum > 0, acc / wsum.clamp(min=1e-6), torch.zeros_like(acc))
    ink8 = (ink * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    if with_coverage:
        return ink8, (wsum > 0).to(torch.uint8).cpu().numpy(), n
    return ink8, n


ENTRY_MODE = "entry"
INCROP_MODES = {
    # THE ENTRY: atlas-mini-h surface (w27b) -> height-field sheets -> reader-v3 (named on the prize page) with CT context on
    # the whole height field (ctx -1), dihedral TTA x8 -> recto slab -4..3 voxels along the sheet normal
    "entry": {"fast": True, "reader": "readerv3", "ctx": -1, "syms": list(range(8)), "surface_mode": "w27b", "slab": [-4, 3]},
    # alternatives, not the entry; all use argus-v3 (NOT named on the prize page; image build arg WITH_ARGUS=1):
    # the entry with argus-v3 instead of reader-v3 (the entry until 20.12.2026)
    "alt_argus": {"fast": True, "reader": "argusv3", "ctx": -1, "syms": list(range(8)), "surface_mode": "w27b", "slab": [-4, 3]},
    # alt_argus without TTA
    "alt_argus_fast": {"fast": True, "reader": "argusv3", "ctx": -1, "syms": [0], "surface_mode": "w27b", "slab": [-4, 3]},
    # alt_argus with the previous recto slab (-1..2, the splat default); for comparison only
    "alt_argus_v21": {"fast": True, "reader": "argusv3", "ctx": -1, "syms": list(range(8)), "surface_mode": "w27b"},
    # w27 surface, argus-v3, no reader context, no TTA, default slab; for comparison only
    "alt_argus_draft": {"fast": True, "reader": "argusv3", "syms": [0]},
}
# names used before 21.12.2026 (docs, release run names): the same settings; outputs record the new name
MODE_ALIASES = {"quality_rv3": "entry", "quality": "alt_argus", "fast": "alt_argus_fast", "quality_v21": "alt_argus_v21",
                "draft": "alt_argus_draft"}


def canonical_mode(mode):
    """The mode name for a --mode value (new name, or an old name of MODE_ALIASES); None stays None."""
    return MODE_ALIASES.get(mode, mode) if mode is not None else None

def build_incrop(a, device):
    """The entry's crop predictor (ink3d/incrop.py): in-crop surface -> height-field sheets -> reader -> recto slab.
    pred(ct, umb) sees one crop (D, H, W) and its umbilicus (y, x) in crop coordinates, and returns per-voxel
    {"ink": probability, "weight": > 0 where a sheet slab was splatted}."""
    from .incrop import IncropBridge
    cfg = dict(INCROP_MODES[canonical_mode(a.mode)])
    if a.incrop_cfg:
        cfg.update(json.loads(Path(a.incrop_cfg).read_text() if Path(a.incrop_cfg).is_file() else a.incrop_cfg))
    readers = (cfg["reader"],) if cfg.get("fast") else tuple(cfg["readers"])
    br = IncropBridge(a.weights_dir, readers, device)

    def pred(ct, umb=None):
        if umb is None:
            raise SystemExit("--predictor incrop needs --umbilicus (official file, or python -m ink3d.umbilicus)")
        sh = br.surface(ct, umb, 0.0, cfg.get("surface_mode", "w27"))
        if cfg.get("sheets"):   # residual pass on band voxels no sheet covers (ink3d/sheets_multi.py)
            from .sheets_multi import build as build_sheets
            sh = build_sheets(cfg["sheets"], br.last_band, br.last_normal, sh)
        if sh is None:
            z = torch.zeros_like(ct)
            return {"ink": z, "weight": z}
        if cfg.get("fast"):
            pr = br.read_fast(ct, sh, cfg["reader"], tuple(cfg.get("syms", [0])), ctx=int(cfg.get("ctx", 0)))
        else:
            pr = br.read(ct, sh, cfg.get("readers"), tuple(cfg.get("syms", [0])), tuple(cfg.get("shifts", [0])))
        ink, wgt = br.splat(pr, sh, cfg.get("slab"), gate=cfg.get("gate"), ct=ct, gate_tol=cfg.get("gate_tol", 1.0))
        return {"ink": ink, "weight": wgt}
    return pred


def build_predictor(a, device):
    """The entry's predictor (incrop) is the only one infer.py offers. The abandoned Track-B predictors (dev/student/unroll.py,
    dev/student/model.py) are not part of this package; dev/student/test_student.py exercises them directly."""
    return build_incrop(a, device)


def _root_attrs(url):
    """The OME-Zarr root attributes of a volume (local path or http/s3 URL); {} when there are none or it cannot be read."""
    try:
        import zarr
        if url.startswith("http") or url.startswith("s3://"):
            try:
                from zarr.storage import FsspecStore
                g = zarr.open_group(FsspecStore.from_url(url.rstrip("/"), read_only=True), mode="r")
            except ImportError:                                            # zarr 2
                import fsspec
                g = zarr.open_group(store=fsspec.get_mapper(url.rstrip("/")), mode="r")
        else:
            g = zarr.open_group(str(url), mode="r")
        d = dict(g.attrs)
        return d.get("ome", d)                                             # OME-NGFF 0.5 keeps it under "ome"
    except Exception:
        return {}


def spacing_from_metadata(attrs, level=0):
    """Voxel spacing in um at the given multiscales level from OME-NGFF attributes, or None when the axes carry no
    physical unit (the open-data volumes give scale 1.0 with no unit: voxel units) or there is no such dataset."""
    try:
        ms = attrs["multiscales"][0]
        axes = [ax for ax in ms.get("axes", []) if (ax.get("type", "space") if isinstance(ax, dict) else "space") == "space"]
        units = {ax.get("unit") for ax in axes if isinstance(ax, dict)}
        if len(units) != 1 or None in units or str(next(iter(units))).lower() not in UNIT_UM:
            return None
        f = UNIT_UM[str(next(iter(units))).lower()]
        ds = ms["datasets"][level]
        sc = [t["scale"] for t in ds.get("coordinateTransformations", []) if t.get("type") == "scale"]
        if not sc:
            return None
        sp = [float(v) * f for v in sc[0][-3:]]
        return max(sp)                                                     # anisotropic: the largest edge decides 2.5 mm
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def spacing_from_name(url):
    """Level-0 spacing in um from an open-data volume name '...-<um>um-...' (e.g. 20250821151531-9.366um-1.2m-...)."""
    m = re.findall(r"-(\d+(?:\.\d+)?)um(?:-|\.zarr|/|$)", str(url).rstrip("/").rsplit("/", 1)[-1])
    return float(m[-1]) if m else None


def volume_spacing(url, level=0, given=None):
    """(spacing in um at --level, level-0 spacing in um, source) for the volume.
    Order: OME-Zarr multiscales (physical unit) -> volume name -> --spacing-um (given). When the volume itself gives a
    spacing and --spacing-um differs from it by more than SPACING_TOL, refuse (SystemExit)."""
    attrs = _root_attrs(url)
    lvl = spacing_from_metadata(attrs, level)
    base = spacing_from_metadata(attrs, 0)
    src = "ome-zarr multiscales"
    if lvl is None or base is None:
        base = spacing_from_name(url)
        lvl = None if base is None else base * (1 << level)
        src = "volume name"
    if base is None:
        if given is None:
            raise SystemExit(f"{url}: no voxel spacing in the OME-Zarr metadata or the volume name; give --spacing-um")
        return given * (1 << level), given, "--spacing-um (the volume gives none)"
    if given is not None and abs(given - base) > SPACING_TOL * base:
        raise SystemExit(f"--spacing-um {given} differs from the volume's own spacing {base} um ({src}) by more than "
                         f"{SPACING_TOL:.0%}: refused (omit --spacing-um to use the volume's value)")
    return lvl, base, src


def check_aligned(a, shape):
    """Bounds and --block must be multiples of OUT_CHUNK (or the volume end) unless --allow-unaligned (module docstring,
    "Parallel runs"). Returns the list of problems (empty = aligned)."""
    D, H, W = shape
    bad = []
    if a.block % OUT_CHUNK:
        bad.append(f"--block {a.block}")
    bounds = []
    if a.bbox:
        z0, y0, x0, z1, y1, x1 = a.bbox
        bounds = [("z0", z0, D), ("y0", y0, H), ("x0", x0, W), ("z1", z1, D), ("y1", y1, H), ("x1", x1, W)]
    elif a.zroi:
        bounds = [("z0", a.zroi[0], D), ("z1", a.zroi[1], D)]
    for name, v, n in bounds:
        if v % OUT_CHUNK and not (name.endswith("1") and v >= n):
            bad.append(f"{name}={v}")
    return bad


def _create_array(g, name, shape, compressor):
    try:                                                                   # zarr 3
        return g.require_array(name, shape=shape, chunks=(OUT_CHUNK,) * 3, dtype="uint8", fill_value=0,
                               compressors=compressor, chunk_key_encoding={"name": "v2", "separator": "/"})
    except TypeError:                                                      # zarr 2
        return g.require_dataset(name, shape=shape, chunks=(OUT_CHUNK,) * 3, dtype="uint8", fill_value=0,
                                 compressor=compressor, dimension_separator="/", exact=True)


def create_output(path, shape, spacing_level_um, info):
    """Create (or reopen) the output OME-Zarr group with arrays ink and coverage (module docstring). info: dict stored
    as the "ink3d" attribute; reopening refuses a different shape or different mode/crop/step/level/seamless."""
    import zarr
    from numcodecs import Blosc, Zstd
    for attempt in range(5):                                               # several workers may create it at once
        try:
            try:
                g = zarr.open_group(str(path), mode="a", zarr_format=2)
            except TypeError:
                g = zarr.open_group(str(path), mode="a")
            old = dict(g.attrs).get("ink3d")
            if old:
                diff = {k: (old.get(k), info.get(k)) for k in ("mode", "crop", "step", "level", "seamless", "shape", "predictor")
                        if (canonical_mode(old.get(k)) if k == "mode" else old.get(k)) != info.get(k)}   # old mode names = new
                if diff:
                    raise SystemExit(f"{path} was written with other settings {diff}: use another --out")
            ink = _create_array(g, "ink", shape, Zstd(level=3))
            cov = _create_array(g, "coverage", shape, Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE))
            if not old:
                s = float(spacing_level_um)
                axes = [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"]
                g.attrs.update({
                    "multiscales": [{"version": "0.4", "name": name, "axes": axes, "type": "none",
                                     "datasets": [{"path": name, "coordinateTransformations": [{"type": "scale", "scale": [s, s, s]}]}],
                                     "metadata": {"description": desc}}
                                    for name, desc in (("ink", "ink probability x 255 (uint8)"),
                                                       ("coverage", "1 = at least one crop wrote a sheet value here, 0 = none"))],
                    "ink3d": info})
            return g, ink, cov
        except SystemExit:
            raise
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 + 3 * attempt)


DONE_DIR = "ink3d_done"   # per-block done markers inside the output group (module docstring, "Resume")


def block_key(blk):
    return "_".join(str(int(v)) for v in blk)


def run_fingerprint(allowed, incrop_cfg):
    """What decides a block's values beyond the group's settings (checked by create_output): the --near-points crop set
    (None = every crop) and --incrop-cfg. A done marker is honoured by --resume only when its fingerprint is equal."""
    near = None
    if allowed is not None:
        near = hashlib.sha256(json.dumps(sorted(allowed)).encode()).hexdigest()
    return {"near_points": near, "incrop_cfg": incrop_cfg or None}


def mark_done(out, blk, rec, fingerprint):
    """Write the done marker of a block (after its chunks are written); atomic (rename), so a kill leaves no half marker."""
    d = Path(out) / DONE_DIR
    d.mkdir(parents=True, exist_ok=True)
    f = d / (block_key(blk) + ".json")
    tmp = d / f".{block_key(blk)}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps({"block": [int(v) for v in blk], "fingerprint": fingerprint, "record": rec,
                               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    os.replace(tmp, f)


def is_done(out, blk, fingerprint):
    f = Path(out) / DONE_DIR / (block_key(blk) + ".json")
    if not f.is_file():
        return False
    try:
        m = json.loads(f.read_text())
    except ValueError:
        return False
    return m.get("block") == [int(v) for v in blk] and m.get("fingerprint") == fingerprint


def open_output(path):
    """(ink, coverage, attrs) of an infer.py output; ink alone (coverage None) for a bare uint8 zarr array (older
    outputs and the test fixtures)."""
    import zarr
    try:
        g = zarr.open_group(str(path), mode="r")
        return g["ink"], (g["coverage"] if "coverage" in g else None), dict(g.attrs)
    except Exception:
        return zarr.open_array(str(path), mode="r"), None, {}


def main(argv=None):
    ap = argparse.ArgumentParser(description="ink3d inference. THE ENTRY = the defaults: --mode entry (reader-v3) --seamless. See the module docstring.")
    ap.add_argument("--volume", required=True)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--spacing-um", type=float, default=None,
                    help="level-0 voxel spacing; optional, the volume's OME-Zarr metadata / name decide; refused if >1%% off")
    ap.add_argument("--predictor", default="incrop", choices=["incrop"],
                    help="the entry's crop predictor (the only one; kept as a flag so the output records it)")
    ap.add_argument("--mode", default=ENTRY_MODE, choices=list(INCROP_MODES) + sorted(MODE_ALIASES), metavar="MODE",
                    help="incrop setting, the same for every scroll. entry (the default) = THE ENTRY: reader-v3, named on the "
                         "prize page. alt_argus = the same pipeline with argus-v3, which is NOT named on the prize page (an "
                         "alternative, not the entry; needs an image built with --build-arg WITH_ARGUS=1); alt_argus_fast = "
                         "alt_argus without the TTA; alt_argus_v21, alt_argus_draft = older argus-v3 settings kept for comparison. "
                         "Old names still accepted: quality_rv3 = entry, quality = alt_argus, fast = alt_argus_fast, "
                         "quality_v21 = alt_argus_v21, draft = alt_argus_draft")
    ap.add_argument("--incrop-cfg", default="", help="JSON string or file overriding the incrop mode (development only)")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--umbilicus", default="")
    ap.add_argument("--zroi", type=int, nargs=2, default=None)
    ap.add_argument("--bbox", type=int, nargs=6, default=None)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--step", type=int, default=128)
    ap.add_argument("--block", type=int, default=1024, help="block edge (multiple of 128; the largest that fits in GPU memory)")
    ap.add_argument("--seamless", action=argparse.BooleanOptionalAction, default=True,
                    help="every crop that intersects a block, so the output does not depend on the block split (default, the "
                         "entry); --no-seamless: only the crops whose core is in the block (cheaper, depends on the split)")
    ap.add_argument("--single-pass", action=argparse.BooleanOptionalAction, default=True,
                    help="with --seamless (default): every crop of the global grid exactly once per run, bit-identical to the "
                         "block schedule (--no-single-pass, which recomputes crops on block faces); needs a local --out")
    ap.add_argument("--acc-ram-gb", type=float, default=16.0,
                    help="single pass: RAM for the float32 accumulators of unfinished chunks; beyond it they spill to OUT/ink3d_sp")
    ap.add_argument("--ckpt-sec", type=float, default=600.0, help="single pass: checkpoint interval for --resume (seconds)")
    ap.add_argument("--ckpt-crops", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--near-points", nargs="*", default=None, help="needs seamless (the default): only crops near these points (npz key zyx), for scoring")
    ap.add_argument("--near-radius", type=float, default=13.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-empty", action="store_true", help="exit 0 even when this worker computed no crop at all")
    ap.add_argument("--resume", action="store_true",
                    help="skip blocks with a done marker (OUT/ink3d_done, same --near-points / --incrop-cfg) from an earlier run "
                         "into the same --out; restart a killed run with its own arguments plus --resume")
    ap.add_argument("--allow-unaligned", action="store_true",
                    help="accept --zroi/--bbox bounds and --block that are not multiples of 128 (one process per --out only)")
    ap.add_argument("--worker", type=int, default=0, help="with --workers: the only safe concurrent split of one --out")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    a.mode = canonical_mode(a.mode)
    sp_level, sp0, sp_src = volume_spacing(a.volume, a.level, a.spacing_um)
    if a.crop * sp_level > 2500 + 1e-6:
        raise SystemExit(f"crop {a.crop} at {sp_level:.3f} um ({sp_src}) = {a.crop * sp_level / 1000:.3f} mm exceeds 2.5 mm a side")
    device = torch.device(a.device)
    vol = Volume(a.volume, a.level)
    D, H, W = vol.shape
    if a.bbox:
        z0, y0, x0, z1, y1, x1 = a.bbox
    else:
        z0, z1 = (a.zroi if a.zroi else (0, D)); y0, x0, y1, x1 = 0, 0, H, W
    bad = check_aligned(a, (D, H, W))
    if bad and not a.allow_unaligned:
        raise SystemExit(f"not 128-aligned: {', '.join(bad)}. Output chunks are 128^3; runs whose blocks share a chunk can lose "
                         "writes when they run at the same time. Use aligned bounds, or --worker/--workers to split one run, or "
                         "--allow-unaligned when this is the only process writing --out.")
    info = {"format": "ink3d-1", "volume": a.volume, "level": a.level, "shape": [D, H, W], "spacing_um": sp_level,
            "spacing_um_level0": sp0, "spacing_source": sp_src, "predictor": a.predictor,
            "mode": a.mode if a.predictor == "incrop" else None, "entry": a.predictor == "incrop" and a.mode == ENTRY_MODE and a.seamless
            and not a.incrop_cfg, "crop": a.crop, "step": a.step, "seamless": a.seamless,
            "single_pass": bool(a.seamless and a.single_pass),
            "ink": "uint8 0..255 = ink probability x 255", "coverage": "uint8 1 = at least one crop wrote a sheet value here"}
    if a.incrop_cfg:
        info["incrop_cfg"] = a.incrop_cfg
    _, out_ink, out_cov = create_output(a.out, (D, H, W), sp_level, info)
    umb = load_umbilicus(a.umbilicus)
    predictor = build_predictor(a, device)
    allowed = None
    if a.near_points:
        if not a.seamless:
            raise SystemExit("--near-points needs seamless blending (the default): drop --no-seamless")
        zyx = np.concatenate([np.load(f)["zyx"] for f in a.near_points]) / (1 << a.level)
        allowed = crops_near_points(zyx, a.crop, a.step, a.near_radius)
    if a.resume and "://" in str(a.out):
        raise SystemExit("--resume needs a local --out (the done markers are files inside the output group)")
    fp = run_fingerprint(allowed, a.incrop_cfg)
    C = OUT_CHUNK          # the written region starts at the chunk boundary at or below each lower bound (both schedules)
    if a.seamless and a.single_pass:
        return _main_single_pass(a, predictor, vol, umb, device, allowed, fp, (z0 - z0 % C, y0 - y0 % C, x0 - x0 % C, z1, y1, x1),
                                 out_ink, out_cov, sp_level, sp_src)
    B = a.block
    blocks = [(bz, by, bx, min(bz + B, z1), min(by + B, y1), min(bx + B, x1))
              for bz in range(z0 - z0 % C, z1, B) for by in range(y0 - y0 % C, y1, B) for bx in range(x0 - x0 % C, x1, B)]
    mine = blocks[a.worker::a.workers]
    t0 = time.time()
    empty, total, resumed = [], 0, 0
    done_before = [blk for blk in mine if is_done(a.out, blk, fp)] if a.resume else []
    print(json.dumps({"start": True, "mode": info["mode"], "seamless": a.seamless, "spacing_um": sp_level, "spacing_source": sp_src,
                      "blocks": len(mine), "of_blocks": len(blocks), "worker": a.worker, "workers": a.workers,
                      **({"resume": True, "blocks_done_before": len(done_before)} if a.resume else {})}), flush=True)
    done_before = set(done_before)
    for i, blk in enumerate(mine):
        if blk in done_before:
            resumed += 1
            print(json.dumps({"block": blk, "skipped": "done marker (--resume)", "i": i + 1, "of": len(mine)}), flush=True)
            continue
        st = {}
        arr, cov, n = run_block(predictor, vol, blk, a.crop, a.step, umb, device, level_factor=1 << a.level, seamless=a.seamless,
                                allowed=allowed, stats=st, with_coverage=True)
        total += n
        rec = {"block": blk, "seamless": a.seamless, "crops": n, "skipped_empty": st.get("skipped_empty", 0), "i": i + 1,
               "of": len(mine), "sec": round(time.time() - t0, 1)}
        if allowed is not None:
            rec["not_near_points"] = st.get("not_near_points", 0)
        if n:
            sl = (slice(blk[0], blk[3]), slice(blk[1], blk[4]), slice(blk[2], blk[5]))
            out_ink[sl] = arr
            out_cov[sl] = cov
        else:
            empty.append(blk)
            rec["warning"] = ("no crop in this block: not written, stays 0 ("
                              + ("all its crops are near-empty CT" if st.get("skipped_empty") else "no crop near the points") + ")")
        mark_done(a.out, blk, rec, fp)
        print(json.dumps(rec), flush=True)
    print(json.dumps({"done": True, "blocks": len(mine), "blocks_without_crops": len(empty), "crops": total,
                      **({"blocks_skipped_resume": resumed} if a.resume else {}), "sec": round(time.time() - t0, 1)}), flush=True)
    if empty:
        print(f"WARNING: {len(empty)} of {len(mine)} blocks got zero crops and were left at 0: {empty[:8]}"
              + (" ..." if len(empty) > 8 else ""), flush=True)
    if mine and total == 0 and resumed < len(mine):
        print("ERROR: no crop was computed at all: the output is empty (check --bbox/--zroi, --near-points, the volume URL; "
              "--allow-empty accepts this)", flush=True)
        if not a.allow_empty:
            raise SystemExit(3)

def _main_single_pass(a, predictor, vol, umb, device, allowed, fp, region, out_ink, out_cov, sp_level, sp_src):
    """--seamless --single-pass (the default): ink3d/single_pass.py; same output as the block schedule."""
    if "://" in str(a.out):
        raise SystemExit("--single-pass needs a local --out (its accumulators and merge markers live in OUT/ink3d_sp); "
                         "use --no-single-pass for a remote --out")
    win = window3d(a.crop, device)
    lf = 1 << a.level
    crop = a.crop

    def predict(cz, cy, cx):
        raw = vol.read(cz, cy, cx, crop, crop, crop)
        if (raw > 0).mean() < MIN_FILL:
            return None
        ct = torch.as_tensor(raw, device=device).float()
        umb_crop = None
        if umb is not None:
            uyx = umbilicus_xy_at(umb, (cz + crop / 2) * lf) / lf
            umb_crop = torch.tensor([uyx[0] - cy, uyx[1] - cx], device=device, dtype=torch.float32)
        out = predictor(ct, umb_crop)
        w = win * (out["weight"] > 0).float() if "weight" in out else win
        return (out["ink"] * w).cpu().numpy(), w.cpu().numpy()      # the reference's terms: ink * w and w (float32)

    sp = single_pass.SinglePass(a.out, region, a.crop, a.step, OUT_CHUNK, a.worker, a.workers, fp, crop_starts,
                                allowed=allowed, ram_gb=a.acc_ram_gb, ckpt_sec=a.ckpt_sec, ckpt_crops=a.ckpt_crops,
                                log=lambda s: print(s, flush=True))
    print(json.dumps({"start": True, "mode": canonical_mode(a.mode), "seamless": True, "single_pass": True, "spacing_um": sp_level,
                      "spacing_source": sp_src, "worker": a.worker, "workers": a.workers, "rows": len(sp.rows),
                      "row_range": [sp.rows[0], sp.rows[-1]] if sp.rows else None, "grid_crops": len(sp.rows) * sp.NY * sp.NX,
                      "run": sp.key, **({"resume": True} if a.resume else {})}), flush=True)
    res = sp.run(predict, out_ink, out_cov, resume=a.resume)
    print(json.dumps({"done": True, "single_pass": True, **res}), flush=True)
    if res.get("merge", {}).get("layers_waiting"):
        print(f"NOTE: {len(res['merge']['layers_waiting'])} boundary chunk layer(s) wait for other workers; whichever worker "
              "finishes last merges them (or rerun any finished worker with --resume)", flush=True)
    if sp.rows and res.get("crops", 0) == 0 and not res.get("resumed_done"):
        print("ERROR: no crop was computed at all: the output is empty (check --bbox/--zroi, --near-points, the volume URL; "
              "--allow-empty accepts this)", flush=True)
        if not a.allow_empty:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
