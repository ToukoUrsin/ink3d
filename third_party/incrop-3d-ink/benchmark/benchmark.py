#!/usr/bin/env python3
"""Score mesh-free ink, public 3D ink models and a published mesh on the same surface points of two strips.

The published mesh and the human labels are used here only, to judge results. incrop_3d_ink.py never sees them.
Every method gets the same 256^3 cubes and nothing outside them, the same blending and the same scoring.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import incrop_3d_ink as tool  # noqa: E402  (sets thread limits first)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402

C = tool.SIDE
OFFSETS = range(-4, 5)  # best value within 4 voxels of the mesh, for every method
REACH = 253  # how far the 3D models can predict without reading outside a 256^3 cube
MODELS = {
    "stos": "hf_scrollprize_stos/stos-25.57m-linear-fs4.pt",
    "lift9_v11a": "hf_andreburnt_9um/stos_9um_v11a_ema.pt",
}


def shard(folder):
    """A one-shard zarr v3 uint8 array, decoded directly."""
    from numcodecs import Blosc

    meta = json.loads((folder / "0/zarr.json").read_text())
    a, b = (v // 512 for v in meta["chunk_grid"]["configuration"]["chunk_shape"])
    raw = (folder / "0/c/0/0").read_bytes()
    index = np.frombuffer(raw[-(a * b * 16 + 4) : -4], "<u8").reshape(a, b, 2)
    out = np.full((a * 512, b * 512), meta["fill_value"], np.uint8)
    for i, j in np.ndindex(a, b):
        start, size = (int(v) for v in index[i, j])
        if start != 2**64 - 1:
            tile = np.frombuffer(Blosc().decode(raw[start : start + size]), np.uint8)
            out[i * 512 : i * 512 + 512, j * 512 : j * 512 + 512] = tile.reshape(512, 512)
    return out[: meta["shape"][0], : meta["shape"][1]]


def resize_label(folder, size):
    """Binary label resampled to the 9.366 um render grid; a pixel counts if more than half of it is marked."""
    label = (shard(folder) > 127).astype(np.float32)
    return cv2.resize(label, size, interpolation=cv2.INTER_AREA) > 0.5


def load_strip(data, strip):
    """Mesh points, normals, ink label and labelled area on the render pixels of the whole segment."""
    root = data / strip["folder"] / strip["segment"]
    is_1447 = strip["folder"] == "p1447"
    mesh = root / ("tifxyz" if is_1447 else "mesh_9.366um.tifxyz")
    grid = np.stack([tifffile.imread(mesh / f"{axis}.tif") for axis in "zyx"], -1).astype(np.float32)
    bad = (grid <= 0).any(-1) | ~np.isfinite(grid).all(-1)
    grid[bad] = 0
    if is_1447:
        step = 4  # render pixels per mesh vertex
        ink = cv2.imread(str(root / "labels/inklabels.png"), cv2.IMREAD_GRAYSCALE) > 127
        area = cv2.imread(str(root / "labels/mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    else:
        step = 20
        size = (grid.shape[1] * step, grid.shape[0] * step)
        ink = resize_label(root / "inklabels.zarr", size)
        area = resize_label(root / "supervision.zarr", size)

    rows, cols = np.mgrid[0 : ink.shape[0], 0 : ink.shape[1]].astype(np.float32) / step
    points = cv2.remap(grid, cols, rows, cv2.INTER_LINEAR)
    ok = cv2.remap(bad.astype(np.float32), cols, rows, cv2.INTER_LINEAR, borderValue=1) == 0
    d_row, d_col = np.gradient(grid, axis=0), np.gradient(grid, axis=1)
    normal = np.cross(d_col[..., ::-1], d_row[..., ::-1])[..., ::-1].astype(np.float32)
    normal = cv2.remap(normal, cols, rows, cv2.INTER_LINEAR)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    ok &= cv2.erode(ok.astype(np.uint8), np.ones((9, 9))) > 0
    return dict(points=points, normal=normal, ok=ok, ink=ink, area=area)


class Gather:
    """Blends per-cube volumes at the strip's surface points, the way incrop_3d_ink blends its cubes."""

    def __init__(self, points, normal):
        self.p, self.n = points, normal
        self.sum = np.zeros((len(OFFSETS), len(points)), np.float32)
        self.weight = np.zeros_like(self.sum)

    def add(self, origin, value, mask):
        """Add one cube: `value` where `mask` is set, weighted down towards the cube faces."""
        q = self.p - np.array(origin, np.float32)
        near = np.flatnonzero(((q > -5) & (q < C + 4)).all(1))
        for i, depth in enumerate(OFFSETS):
            g = np.rint(q[near] + depth * self.n[near]).astype(int)
            inside = ((g >= 0) & (g < C)).all(1)
            g, j = tuple(g[inside].T), near[inside]
            w = tool.BLEND[g] * mask[g]
            self.sum[i, j] += value[g] * w
            self.weight[i, j] += w

    def result(self):
        """Best blended value within 4 voxels of each surface point; 0 where no cube gave one."""
        return np.where(self.weight > 0, self.sum / np.maximum(self.weight, 1e-9), 0).max(0)


def auc(score, ink):
    """Area under the ROC curve from ranks, with ties shared."""
    if ink.all() or not ink.any():
        return float("nan")
    _, inverse, count = np.unique(score, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]
    n = ink.sum()
    return float((rank[ink].sum() - n * (n + 1) / 2) / (n * (len(ink) - n)))


def interval(samples):
    """95% bootstrap interval."""
    return [round(float(v), 3) for v in np.nanpercentile(samples, [2.5, 97.5])]


def score(maps, ink, use, ours="mesh_free", rounds=400):
    """AUC with a 95% interval from resampling 64 px (0.6 mm) blocks, and paired differences from `ours`."""
    yy, xx = np.mgrid[0 : use.shape[0], 0 : use.shape[1]]
    use = use & (yy % 2 == 0) & (xx % 2 == 0)
    y, block = ink[use], (yy[use] // 64) * 1000 + xx[use] // 64
    ids, inverse = np.unique(block, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(ids))]
    rng = np.random.default_rng(0)
    flat = {name: image[use] for name, image in maps.items()}
    boot = {name: [] for name in maps}
    for _ in range(rounds):
        pick = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        for name in maps:
            boot[name].append(auc(flat[name][pick], y[pick]))

    full = {name: auc(flat[name], y) for name in maps}
    out = {name: dict(auc=round(full[name], 3), ci95=interval(boot[name])) for name in maps}
    out["mesh_free_minus"] = {
        name: dict(
            delta=round(full[ours] - full[name], 3),
            ci95=interval(np.array(boot[ours]) - np.array(boot[name])),
        )
        for name in maps
        if name != ours
    }
    out["pixels"] = int(use.sum())
    out["ink_fraction"] = round(float(y.mean()), 3)
    return out


class Strip:
    """One test strip: its cubes, CT, and the surface points where every method is scored."""

    def __init__(self, data, runs, scroll, info):
        from vesuvius.ink_detection.volume_io import open_volume

        self.run, self.info = runs / scroll, info
        self.cubes = [tuple(c) for c in info["cubes"]]
        self.volume = open_volume(str(data / info["folder"] / "ct.zarr"), 0)
        self.full = load_strip(data, info)
        (r0, r1), (c0, c1) = info["rows"], info["cols"]
        self.cut = np.s_[r0:r1, c0:c1]
        self.ok = self.full["ok"][self.cut]
        self.points = self.full["points"][self.cut]
        self.centre = np.array(json.loads((self.run / "umbilicus.json").read_text())["centre_yx"])

        # the mesh normal may point either way: turn it towards the scroll centre, which is the recto side
        side = np.sign(np.median(self.inward(self.full["normal"])))
        self.recto = (self.full["normal"] * side).astype(np.float32)
        self.wrong_sign = float((self.inward(self.recto) < 0).mean())

    def inward(self, normal):
        """Component of `normal` towards the scroll centre at the strip's surface points."""
        points, normal = self.points[self.ok], normal[self.cut][self.ok]
        return ((self.centre - points[:, 1:]) * normal[:, 1:]).sum(-1)

    def gather(self):
        """An empty accumulator at the strip's surface points."""
        return Gather(self.points[self.ok], self.recto[self.cut][self.ok])

    def read_saved(self, folder):
        """Blend the checkpoints in `folder` at the surface points."""
        gather = self.gather()
        for origin in self.cubes:
            saved = tool.load_cube(tool.cube_path(folder, origin))
            if saved:
                mask, ink = saved
                gather.add(origin, ink, mask)
        return gather.result()


def read_mesh(strip, reader_path):
    """The same 2D reader on the published mesh, limited to the same cubes. Finished cubes are reused."""
    folder, reader = strip.run / "mesh", None
    folder.mkdir(exist_ok=True)
    for origin in strip.cubes:
        path = tool.cube_path(folder, origin)
        if tool.is_complete(path):
            continue
        local = strip.full["points"] - np.array(origin, np.float32)
        mask = strip.full["ok"] & ((local >= 0) & (local <= C - 1)).all(-1)
        result = dict(sheets=np.array(0))
        if mask.sum() >= tool.MIN_AREA:
            reader = reader or tool.load_reader(reader_path)
            box = tuple(slice(index.min(), index.max() + 1) for index in np.nonzero(mask))
            sheet = [
                torch.from_numpy(np.ascontiguousarray(array[box])).to(tool.dev)[None]
                for array in (local, strip.recto, mask)
            ]
            ct = torch.from_numpy(tool.read_cube(strip.volume, origin).astype(np.float32)).to(tool.dev)
            ink = tool.read_ink(reader, ct, *sheet)
            result = dict(sheets=np.array(1), **tool.pack(*tool.splat(ink, *sheet)))
        tool.save_atomic(path, result)
    return strip.read_saved(folder)


def read_3d_model(strip, checkpoint):
    """A public 3D ink model on the same cubes, with 128 and 256 voxel windows.

    Returns the scores and the seconds per cube, each keyed by window size.
    """
    from vesuvius.ink_detection.stos.infer import infer_bbox
    from vesuvius.ink_detection.stos.model import load_checkpoint

    model, _ = load_checkpoint(checkpoint, device=tool.dev)
    model.eval()
    config = model.config
    mask = np.zeros((C, C, C), bool)
    mask[:REACH, :REACH, :REACH] = True
    scores, seconds = {}, {}
    for window, batch in ((128, 4), (256, 1)):
        model.config = dataclasses.replace(config, view_side=window)
        gather, start = strip.gather(), time.time()
        for origin in strip.cubes:
            box = (*origin, *[v + REACH for v in origin])
            options = dict(batch_size=batch, step=window // 2, device=tool.dev, use_autocast=True)
            value = np.zeros((C, C, C), np.float32)
            value[:REACH, :REACH, :REACH] = infer_bbox(model, strip.volume, box, **options)
            gather.add(origin, value, mask)
            torch.cuda.synchronize()
            time.sleep(0.04)
        scores[window] = gather.result()
        seconds[window] = round((time.time() - start) / len(strip.cubes), 2)
    del model
    torch.cuda.empty_cache()
    return scores, seconds


def near_training(strip, windows):
    """Cubes that touch a surface-model training window, and the strip pixels inside those cubes."""
    low = np.array([w["low"][::-1] for w in windows if strip.info["volume"] in w["scan"]])  # xyz -> zyx
    pixels, touching = np.zeros(strip.ok.shape, bool), 0
    for origin in strip.cubes:
        if ((low < np.array(origin) + C) & (low + 128 > np.array(origin))).all(1).any():
            touching += 1
            pixels |= ((strip.points >= origin) & (strip.points < np.array(origin) + C)).all(-1)
    return touching, pixels


def benchmark(strip, data, windows):
    """Run or load every method on one strip, save the maps for figure.py, and return the scores."""
    flat = {"mesh_free": strip.read_saved(strip.run / "cubes")}
    flat["mesh_same_cubes"] = read_mesh(strip, data / "bridge/reader-v3.pth")
    torch.cuda.empty_cache()
    seconds = {}
    for name, checkpoint in MODELS.items():
        scores, speed = read_3d_model(strip, data / checkpoint)
        for window in scores:
            flat[f"{name}_{window}"] = scores[window]
            seconds[f"{name}_{window}"] = speed[window]

    maps = {}
    for name, values in flat.items():
        maps[name] = np.full(strip.ok.shape, np.nan, np.float32)
        maps[name][strip.ok] = values
    ink, area = strip.full["ink"][strip.cut], strip.full["area"][strip.cut] & strip.ok
    touching, near = near_training(strip, windows)
    np.savez_compressed(strip.run / "maps.npz", ink=ink, area=area, ok=strip.ok, **maps)
    return dict(
        all=score(maps, ink, area),
        outside_surface_training_cubes=score(maps, ink, area & ~near),
        cubes=len(strip.cubes),
        cubes_touching_surface_training=touching,
        labelled_fraction=round(float(area[strip.ok].mean()), 3),
        sheet_coverage=round(float((maps["mesh_free"][strip.ok] > 0).mean()), 3),
        seconds_per_cube=seconds,
        wrong_sign_normals=round(strip.wrong_sign, 4),
        centre_yx=strip.centre.round(1).tolist(),
    )


def main():
    """Benchmark both strips and write results.json."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder filled by fetch_data.py")
    p.add_argument("--runs", type=Path, required=True, help="<scroll>/ output folders of incrop_3d_ink.py")
    p.add_argument("--villa", type=Path, required=True, help="villa checkout")
    p.add_argument("--results", type=Path, default=HERE / "results.json")
    args = p.parse_args()
    sys.path.insert(0, str(args.villa / "dinovol"))
    torch.cuda.set_per_process_memory_fraction(0.75)
    windows = json.loads((args.data / "docs/atlas_windows.json").read_text())
    results = {}
    for scroll, info in json.loads((HERE / "strips.json").read_text()).items():
        results[scroll] = benchmark(Strip(args.data, args.runs, scroll, info), args.data, windows)
        args.results.write_text(json.dumps(results, indent=1))
        print(scroll, json.dumps(results[scroll]["all"]), flush=True)


if __name__ == "__main__":
    main()
