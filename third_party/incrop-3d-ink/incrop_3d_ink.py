#!/usr/bin/env python3
"""Mesh-free 3D ink detection inside small CT crops of Herculaneum scrolls (8-9.4 um scans).

Each 256^3 cube is handled on its own:
  CT -> recto surface and normals (atlas-mini-h-allowed) -> separate sheets -> flatten 17 layers
     -> 2D ink reader (reader-v3) -> write the ink back onto the recto side of each sheet in 3D.
No mesh or segmentation is read. The only thing shared between cubes is the scroll centre (umbilicus), which is
estimated from the predicted surface normals unless you pass --umbilicus.

Example:
  python incrop_3d_ink.py --volume scroll.zarr --origin 13568 2432 2304 --origin 13568 2432 2432 --out out/
"""
import os

for _name in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "6")  # must be set before numpy, torch and numba load

import argparse
import gc
import heapq
import json
import subprocess
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

SIDE = 256  # cube edge in voxels: 2.21 mm at 8.64 um, 2.40 mm at 9.366 um
PATCH = 384  # reader input size in pixels
LAYERS = np.arange(-8, 9)  # 17 layers along the recto normal, outer to inner
MIN_AREA = 3000  # smallest sheet kept, in pixels
BAND = 0.5  # surface probability threshold
LINK = 1.2  # largest height mismatch (voxels) when joining neighbouring columns into a sheet
SLAB = np.arange(-1, 2.01, 0.5)  # ink is written from 1 voxel outside to 2 voxels inside the surface
HERE = Path(__file__).resolve().parent
dev = torch.device("cuda")
_ticks = 0


def breathe():
    """Drain the GPU queue every third sub-window. Keeps Windows/WSL from resetting the driver; no effect on results."""
    global _ticks
    _ticks += 1
    if _ticks % 3 == 0:
        torch.cuda.synchronize()
        time.sleep(0.04)


# ---------------------------------------------------------------- models


def load_reader(path):
    """The 2D ink reader, loaded with villa's own checkpoint loader."""
    from vesuvius.ink_detection.inference.infer import configure_single_model

    reader = configure_single_model(Path(path), amp_dtype="auto")
    reader.model.to(dev)
    return reader


def load_surface_model(weights, backbone=None):
    """atlas-mini-h-allowed on the DINOvol backbone saved by fetch_weights.py.

    With `backbone=None`, villa downloads the full 2.6 GB DINOvol checkpoint instead.
    """
    from safetensors.torch import load_file
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import AtlasMiniH

    model = AtlasMiniH(load_base_backbone=backbone is None)
    if backbone is not None:
        model.backbone.load_state_dict(torch.load(backbone, weights_only=True), strict=True)
    missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
    if unexpected or any(k.startswith("decoder.") for k in missing):
        raise ValueError(f"surface weights do not fit: missing {missing}, unexpected {unexpected}")
    return model.eval().to(dev)


# ---------------------------------------------------------------- surface


def sample(volume, points):
    """Trilinear sample of a (K,) Z, Y, X tensor at (..., 3) zyx points; zero outside the cube."""
    vol = volume if volume.ndim == 4 else volume[None]
    size = torch.tensor(vol.shape[1:], device=dev, dtype=torch.float32)
    grid = (2 * points / (size - 1) - 1).flip(-1)
    out = F.grid_sample(vol[None].float(), grid.reshape(1, -1, 1, 1, 3), align_corners=True, padding_mode="zeros")
    out = out[0].reshape(vol.shape[0], *points.shape[:-1])
    out = out * ((points >= 0) & (points <= size - 1)).all(-1)
    return out if volume.ndim == 4 else out[0]


@torch.inference_mode()
def predict_surface(model, ct, to_centre):
    """Recto surface probability and unit normal (zyx, pointing to the scroll centre) for one cube.

    The 27 windows run one at a time on purpose: batching changed final ink values by up to 0.76.
    """
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import predict

    band_sum = torch.zeros(SIDE, SIDE, SIDE, device=dev)
    weight_sum = torch.zeros_like(band_sum)
    normal_sum = torch.zeros(3, SIDE, SIDE, SIDE, device=dev)
    ramp = torch.from_numpy(np.maximum(np.hanning(128), 0.05).astype(np.float32)).to(dev)
    weight = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None]
    raw = ct.cpu().numpy().astype(np.uint8)
    for corner in np.ndindex(3, 3, 3):
        win = tuple(slice(64 * a, 64 * a + 128) for a in corner)
        band, normal = predict(model, raw[win])
        band = torch.from_numpy(band).to(dev)
        normal = torch.from_numpy(normal[::-1].copy()).to(dev)  # xyz -> zyx
        inward = (normal * to_centre[(slice(None), *win)]).sum(0)
        normal = normal * torch.where(inward < 0, -1.0, 1.0)
        band_sum[win] += band * weight
        normal_sum[(slice(None), *win)] += normal * band * weight
        weight_sum[win] += weight
        breathe()
    return band_sum / weight_sum, F.normalize(normal_sum, dim=0)


def estimate_centre(model, read_cube, origins):
    """Scroll centre (y, x): least-squares meeting point of the predicted surface normals, one 128^3 window per cube.

    The sign of a normal cancels out, so no earlier guess is needed. It needs cubes that see the scroll from clearly
    different directions: check `conditioning` (near 1 is good) and that the two split halves agree.
    """
    from vesuvius.neural_tracing.winding_models.atlas_winding.atlas_mini_h import predict

    lhs, rhs, count = np.zeros((2, 2, 2)), np.zeros((2, 2)), 0
    rng = np.random.default_rng(0)
    for i, origin in enumerate(origins):
        band, normal = predict(model, read_cube(origin)[64:192, 64:192, 64:192])
        breathe()
        idx = np.argwhere(band > BAND)
        if not len(idx):
            continue
        idx = idx[rng.choice(len(idx), min(2000, len(idx)), replace=False)]
        direction = normal[::-1][1:, idx[:, 0], idx[:, 1], idx[:, 2]].T.astype(np.float64)
        length = np.linalg.norm(direction, axis=1)
        keep = length > 0.5
        direction = direction[keep] / length[keep, None]
        points = (idx[keep] + 64 + np.array(origin))[:, 1:].astype(np.float64)
        project = np.eye(2) - direction[:, :, None] * direction[:, None]
        lhs[i % 2] += project.sum(0)
        rhs[i % 2] += (project @ points[:, :, None]).sum(0)[:, 0]
        count += int(keep.sum())
    if np.linalg.matrix_rank(lhs.sum(0)) < 2:
        raise SystemExit("No usable surface in these cubes: pass --umbilicus.")
    halves = [np.linalg.solve(a, b).tolist() if np.linalg.matrix_rank(a) == 2 else None for a, b in zip(lhs, rhs)]
    return dict(
        centre_yx=np.linalg.solve(lhs.sum(0), rhs.sum(0)).tolist(),
        method="least-squares intersection of predicted surface normals, no mesh",
        points=count,
        conditioning=float(np.linalg.cond(lhs.sum(0))),
        split_half_centres=halves,
    )


@nb.njit(cache=True)
def link(height, peak, slope_r, slope_c, count, step, tol):
    """Grow sheets over columns, strongest peaks first. A neighbour joins if its height fits the local slope.
    Each sheet has at most one height per column, so two sheets can never merge into one."""
    rows, cols, depth = height.shape
    label = -np.ones((rows, cols, depth), np.int32)
    order = np.argsort(-peak.ravel())
    current = 0
    taken = -np.ones((rows, cols), np.int32)
    for s in order:
        if peak.ravel()[s] <= 0:
            break
        r, c, k = s // (cols * depth), (s // depth) % cols, s % depth
        if label[r, c, k] >= 0:
            continue
        heap = [(0.0, r, c, k)]
        while heap:
            _, r, c, k = heapq.heappop(heap)
            if label[r, c, k] >= 0 or taken[r, c] == current:
                continue
            label[r, c, k] = current
            taken[r, c] = current
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = r + dr, c + dc
                if a < 0 or b < 0 or a >= rows or b >= cols or taken[a, b] == current:
                    continue
                for j in range(count[a, b]):
                    if label[a, b, j] >= 0:
                        continue
                    rise_r = dr * (slope_r[r, c, k] + slope_r[a, b, j])
                    rise_c = dc * (slope_c[r, c, k] + slope_c[a, b, j])
                    slope = 0.5 * (rise_r + rise_c)
                    miss = abs(height[a, b, j] - height[r, c, k] - slope * step)
                    if miss < tol:
                        heapq.heappush(heap, (miss, a, b, j))
        current += 1
    return label, current


@torch.inference_mode()
def split_sheets(band, normal):
    """Split the surface band into sheets. Returns points, recto normals and a valid mask, each (sheets, 384, 384).
    Rows follow +z, as in published segment renders. Returns None if no sheet is large enough."""
    if not (band > BAND).any():
        return None
    up = F.normalize(normal[:, band > BAND].mean(1), dim=0)  # mean recto direction: heights are measured along it
    z = torch.tensor([1.0, 0, 0], device=dev)
    d_row = F.normalize(z - (z @ up) * up, dim=0)
    d_col = torch.linalg.cross(d_row.flip(0), -up.flip(0)).flip(0)
    grid = torch.from_numpy(np.arange(PATCH) - (PATCH - 1) / 2).float().to(dev)
    mid, step = (SIDE - 1) / 2, 2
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
    label, _ = link(*arrays, (value > 0).sum(-1).cpu().numpy(), float(step), LINK)
    height = height.cpu().numpy()

    points, normals, masks = [], [], []
    ids, sizes = np.unique(label[label >= 0], return_counts=True)
    for sheet in ids[sizes * step * step >= MIN_AREA]:
        hit = label == sheet
        found = hit.any(-1)
        h = np.where(hit, height, 0).sum(-1)
        weight = ndi.gaussian_filter(found.astype(np.float32), 2)
        smooth = ndi.gaussian_filter(h * found, 2) / np.maximum(weight, 1e-3)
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


# ---------------------------------------------------------------- ink


def patch_starts(length):
    """Start positions of PATCH-wide windows; one centred window if the sheet is narrower than PATCH."""
    if length <= PATCH:
        return [-(PATCH - length) // 2]
    return sorted({*range(0, length - PATCH, 128), length - PATCH})


@torch.inference_mode()
def read_ink(reader, ct, points, normals, mask):
    """Ink probability for every sheet pixel. Only voxels of this cube are read; layers outside it are zero."""
    from vesuvius.ink_detection.inference.infer import logits_to_probabilities, normalize_flat_patch

    count, height, width = mask.shape
    out = torch.zeros(count, height, width, device=dev)
    weight = torch.zeros_like(out)
    hann = torch.hann_window(PATCH + 2, periodic=False, device=dev)[1:-1]
    window = torch.outer(hann, hann).clamp(min=1e-3)
    for k in range(count):
        stack = torch.stack([sample(ct, points[k] + float(layer) * normals[k]) for layer in LAYERS]).round() * mask[k]
        for a in patch_starts(height):
            for b in patch_starts(width):
                y0, x0, y1, x1 = max(a, 0), max(b, 0), min(a + PATCH, height), min(b + PATCH, width)
                if not mask[k, y0:y1, x0:x1].any():
                    continue
                inner = np.s_[y0 - a : y1 - a, x0 - b : x1 - b]
                patch = torch.zeros(len(LAYERS), PATCH, PATCH, device=dev)
                patch[(slice(None), *inner)] = stack[:, y0:y1, x0:x1]
                x = normalize_flat_patch(patch.permute(1, 2, 0).cpu().numpy(), reader.preprocessing)
                x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None, None].to(dev)
                with torch.autocast("cuda", dtype=reader.amp_dtype or torch.float16):
                    logits = reader.model(x)
                prob = logits_to_probabilities(logits, image_hw=(PATCH, PATCH))[0, 0]
                out[k, y0:y1, x0:x1] += (prob * window)[inner]
                weight[k, y0:y1, x0:x1] += window[inner]
                breathe()
    return out / weight.clamp(min=1e-9)


def splat(prob, points, normals, mask):
    """Write ink onto the recto slab. Returns summed values and weights, each SIDE^3."""
    value = torch.zeros(SIDE**3, device=dev)
    weight = torch.zeros_like(value)
    p, n, v = points[mask], normals[mask], prob[mask]
    stride = torch.tensor([SIDE * SIDE, SIDE, 1], device=dev)
    for depth in SLAB:
        q = p + float(depth) * n
        low = q.floor()
        frac = q - low
        for corner in np.ndindex(2, 2, 2):
            corner = torch.tensor(corner, device=dev)
            i = (low + corner).long()
            w = torch.where(corner == 1, frac, 1 - frac).prod(-1)
            inside = ((i >= 0) & (i < SIDE)).all(-1)
            j = (i[inside] * stride).sum(-1)
            value.index_add_(0, j, w[inside] * v[inside])
            weight.index_add_(0, j, w[inside])
    return value.view(SIDE, SIDE, SIDE), weight.view(SIDE, SIDE, SIDE)


def process_cube(surface_model, reader, raw, origin, centre):
    """One cube -> {sheets, mask_bits, values}: ink probability on recto voxels, packed."""
    ct = torch.from_numpy(raw.astype(np.float32)).to(dev)
    axis = torch.arange(SIDE, device=dev).float()
    to_centre = torch.zeros(3, SIDE, SIDE, SIDE, device=dev)
    to_centre[1] = (float(centre[0]) - float(origin[1]) - axis)[None, :, None]
    to_centre[2] = (float(centre[1]) - float(origin[2]) - axis)[None, None, :]
    sheets = split_sheets(*predict_surface(surface_model, ct, to_centre))
    if sheets is None:
        return dict(sheets=np.array(0))
    return dict(sheets=np.array(len(sheets[0])), **pack(*splat(read_ink(reader, ct, *sheets), *sheets)))


# ---------------------------------------------------------------- files


def pack(value, weight):
    """Keep only voxels that received ink values: a bit mask plus their averaged values."""
    m = weight > 0.05
    return dict(mask_bits=np.packbits(m.cpu().numpy()), values=(value[m] / weight[m]).cpu().numpy())


def load_cube(path):
    """(mask, ink) from a checkpoint, or None if the cube held no sheet."""
    with np.load(path) as z:
        if "values" not in z.files:
            return None
        mask = np.unpackbits(z["mask_bits"]).astype(bool).reshape(SIDE, SIDE, SIDE)
        ink = np.zeros((SIDE, SIDE, SIDE), np.float32)
        ink[mask] = z["values"]
    return mask, ink


def cube_path(folder, origin):
    """Checkpoint file of the cube whose lowest corner is `origin` (z, y, x)."""
    return Path(folder) / "cube_{}_{}_{}.npz".format(*origin)


def save_atomic(path, arrays):
    """Write a checkpoint so that a crash leaves either the whole file or none."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def is_complete(path):
    """True if the checkpoint exists and every array in it can be read."""
    try:
        with np.load(path) as z:
            return "sheets" in z.files and all(z[k] is not None for k in z.files)
    except Exception:  # missing, truncated or corrupt: compute it again
        return False


_ramp = (np.minimum(np.arange(SIDE) + 1, SIDE - np.arange(SIDE)).clip(max=64) / 64.0).astype(np.float32)
BLEND = _ramp[:, None, None] * _ramp[None, :, None] * _ramp[None, None]  # weight of a voxel within its cube


def write_zarr(folder, cube_folder, origins, shape, voxel_um):
    """Blend the cubes into an OME-Zarr (v2, uint8) in scan coordinates. 0 = no sheet here, 1..255 = ink 0..1."""
    from numcodecs import Blosc

    codec = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    root, level = Path(folder), Path(folder) / "0"
    level.mkdir(parents=True, exist_ok=True)
    group = {
        "multiscales": [
            {
                "version": "0.4",
                "name": "ink",
                "axes": [{"name": axis, "type": "space", "unit": "micrometer"} for axis in "zyx"],
                "datasets": [
                    {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [voxel_um] * 3}]}
                ],
            }
        ],
        "encoding": "0 = no sheet, 1..255 = ink probability 0..1",
    }
    array = {
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": [128, 128, 128],
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": codec.get_config(),
    }
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (root / ".zattrs").write_text(json.dumps(group))
    (level / ".zarray").write_text(json.dumps(array))

    users = {}
    for origin in origins:
        low, high = np.array(origin) // 128, -(-(np.array(origin) + SIDE) // 128)
        for c in np.ndindex(*(high - low)):
            users.setdefault(tuple(int(v) for v in low + c), []).append(origin)
    cache = {}
    for chunk, near in sorted(users.items()):
        total, weight = np.zeros((128,) * 3, np.float32), np.zeros((128,) * 3, np.float32)
        cache = {o: v for o, v in cache.items() if o[0] + SIDE > chunk[0] * 128}  # chunks come in z order
        if len(cache) > 24:
            cache = {o: v for o, v in cache.items() if o in near}
        for origin in near:
            if origin not in cache:
                cache[origin] = load_cube(cube_path(cube_folder, origin))
            if cache[origin] is None:
                continue
            mask, cube_ink = cache[origin]
            start = np.array(chunk) * 128 - np.array(origin)
            src = tuple(slice(max(s, 0), min(s + 128, SIDE)) for s in start)
            dst = tuple(slice(a.start - s, a.stop - s) for a, s in zip(src, start))
            w = BLEND[src] * mask[src]
            total[dst] += cube_ink[src] * w
            weight[dst] += w
        ink = np.clip(total / np.maximum(weight, 1e-9), 0, 1)
        out = np.where(weight > 0, 1 + np.rint(254 * ink), 0).astype(np.uint8)
        if out.any():
            path = level.joinpath(*map(str, chunk))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(codec.encode(out.tobytes()))


# ---------------------------------------------------------------- command line


def gpu_status():
    """[temperature C, power W, memory MiB], or None if nvidia-smi is not available."""
    query = ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=30, check=True).stdout
        return [float(v) for v in out.splitlines()[0].split(",")]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def wait_until_cool(limit=86):
    """Pause while the GPU is at or above `limit` C. Returns the last status."""
    status = gpu_status()
    while status and status[0] >= limit:
        time.sleep(10)
        status = gpu_status()
    return status


def refuse_reserved(volume, origins):
    """The 3D Ink Detection Prize reserves the top third of 13 scans. Do not read them while developing."""
    for entry in json.loads((HERE / "reserved_bounds.json").read_text())["volumes"]:
        if entry["volume"] not in str(volume):
            continue
        top, limit = max(o[0] for o in origins) + SIDE, entry["z_reserved_start"]
        if top > limit:
            raise SystemExit(
                f"{entry['scroll']}: z up to {top} enters the reserved region (z >= {limit}). "
                "Use --allow-reserved only for a final submission run."
            )


def read_cube(volume, origin):
    """Raw uint8 CT of one cube. Warns if an octant is empty: masked papyrus, or chunks missing on disk."""
    raw = np.asarray(volume[tuple(slice(a, a + SIDE) for a in origin)])
    octants = [tuple(slice(128 * a, 128 * a + 128) for a in corner) for corner in np.ndindex(2, 2, 2)]
    empty = sum(not raw[octant].any() for octant in octants)
    if empty:
        print(f"warning: cube {origin}: {empty} of 8 octants are all zero (masked, or missing chunks)", flush=True)
    return raw


def find_centre(args, surface_model, volume, origins):
    """Scroll centre (y, x) from --umbilicus, from an earlier run in the same folder, or estimated from the cubes."""
    if args.umbilicus:
        return json.loads(args.umbilicus.read_text())["centre_yx"]
    path, corners = args.out / "umbilicus.json", [list(o) for o in origins]
    if path.is_file():
        centre = json.loads(path.read_text())
        if centre.get("origins") != corners:
            raise SystemExit(f"{path} was estimated from other cubes. Use a new --out folder or pass --umbilicus.")
        return centre["centre_yx"]
    centre = estimate_centre(surface_model, lambda origin: read_cube(volume, origin), origins)
    path.write_text(json.dumps({**centre, "origins": corners}, indent=1))
    if centre["conditioning"] > 10 or None in centre["split_half_centres"]:
        print("warning: these cubes do not pin down the scroll centre well; consider --umbilicus", flush=True)
    return centre["centre_yx"]


def parse_args():
    """Command line options."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volume", required=True, help="OME-Zarr scan: local folder or URL")
    p.add_argument("--volume-id", default="", help="scan id, if the path does not show it")
    p.add_argument("--level", default="0", help="resolution level to read; use the one nearest 8-9.4 um")
    p.add_argument("--voxel-um", type=float, default=8.64, help="only written to the output metadata")
    p.add_argument(
        "--origin",
        type=int,
        nargs=3,
        action="append",
        metavar=("Z", "Y", "X"),
        help="cube corner; repeat for more cubes",
    )
    p.add_argument("--origins", type=Path, help="JSON list of [z, y, x] corners")
    p.add_argument("--out", type=Path, required=True, help="output folder; finished cubes found there are skipped")
    p.add_argument("--umbilicus", type=Path, help='JSON {"centre_yx": [y, x]}; default: estimate it from the cubes')
    p.add_argument("--reader", type=Path, default=HERE / "weights/reader-v3.pth")
    p.add_argument("--surface", type=Path, default=HERE / "weights/atlas-mini-h.safetensors")
    p.add_argument("--backbone", type=Path, default=HERE / "weights/dinovol_teacher_backbone.pt")
    p.add_argument("--villa", type=Path, default=os.environ.get("VILLA_DIR"), help="villa checkout (for dinovol/)")
    p.add_argument("--vram-fraction", type=float, default=0.75, help="largest share of GPU memory to use")
    p.add_argument("--allow-reserved", action="store_true", help="permit the regions reserved by the 3D Ink prize")
    args = p.parse_args()
    missing = [str(f) for f in (args.reader, args.surface, args.backbone) if not f.is_file()]
    if missing:
        p.error("weights not found: " + ", ".join(missing) + ". Run fetch_weights.py first.")
    return args


def main():
    """Run every requested cube, then blend them into one OME-Zarr."""
    args = parse_args()
    origins = [tuple(o) for o in (args.origin or [])]
    if args.origins:
        origins += [tuple(int(v) for v in o) for o in json.loads(args.origins.read_text())]
    if not origins:
        raise SystemExit("Give at least one --origin or an --origins file.")
    if not args.allow_reserved:
        refuse_reserved(f"{args.volume} {args.volume_id}", origins)
    if args.villa:
        sys.path.insert(0, str(args.villa / "dinovol"))
    from vesuvius.ink_detection.volume_io import open_volume

    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    volume = open_volume(args.volume, args.level)
    shape = tuple(int(v) for v in volume.shape)
    for origin in origins:
        if min(origin) < 0 or any(a + SIDE > size for a, size in zip(origin, shape)):
            raise SystemExit(f"cube {origin} leaves the volume {shape}")

    cubes = args.out / "cubes"
    cubes.mkdir(parents=True, exist_ok=True)
    surface_model = load_surface_model(args.surface, args.backbone)
    reader = load_reader(args.reader)
    centre = find_centre(args, surface_model, volume, origins)
    print("scroll centre (y, x):", [round(v, 1) for v in centre], flush=True)

    start = time.time()
    for i, origin in enumerate(origins, 1):
        path = cube_path(cubes, origin)
        if is_complete(path):
            continue
        status = wait_until_cool()
        if status and (i == 1 or i % 10 == 0):
            temperature, power, memory = status
            with open(args.out / "progress.log", "a") as log:
                log.write(
                    f"cube {i}/{len(origins)}, {temperature:.0f} C, {power:.0f} W, {memory:.0f} MiB, "
                    f"{time.time() - start:.0f} s\n"
                )
        save_atomic(path, process_cube(surface_model, reader, read_cube(volume, origin), origin, centre))
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(0.25)
    print(f"{len(origins)} cubes done in {time.time() - start:.0f} s", flush=True)
    write_zarr(args.out / "ink.zarr", cubes, origins, shape, args.voxel_um)
    print("wrote", args.out / "ink.zarr")


if __name__ == "__main__":
    main()
