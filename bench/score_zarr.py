"""Score an infer.py output zarr at label points: the number the entry ships, not a benchmark re-implementation.

Samples the output's uint8 "ink" array (infer.py's OME-Zarr group, ink3d.infer.open_output; a bare uint8 zarr array
also works) trilinearly (/255) at point + o * n for o in --offsets (default -12..12, n = recto-side normal of the
label mesh) and reports bench/metrics.py metrics (point, max1/2/4, mean3, far_near_ink) per point set, plus the
fraction of points whose nearest voxel has coverage 1 (coverage_at_point_frac) and the zarr's "ink3d" attributes
(mode, seamless, spacing; zarr_attrs in the output json).

  # #2877 points (bench0841.segment_points; the zarr of a segment is ZARR_DIR/<segment>.zarr, or one --zarr for all)
  python bench/score_zarr.py --segments2877 --zarr-dir OUT/infer2877 --cache OUT/cache0841 --out OUT/infer2877.json
  # any points npz (zyx, n, ink; e.g. bench/prep1447.py, bench/clean/*)
  python bench/score_zarr.py --points A.npz B.npz --zarr pred.zarr --out scores.json
  # helpers for env/repro.sh: write the #2877 points as npz (infer.py --near-points), and the tile bboxes
  python bench/score_zarr.py --segments2877 --cache C --dump-points OUT/pts2877
  python bench/score_zarr.py --segments2877 --cache C --write-bbox bench/tiles2877_bbox.json --margin 128
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.metrics import profile_metrics  # noqa: E402

CELL = 256


def trilinear(a, q):
    """a: (D, H, W) float array, q: (M, 3) ZYX in a's index frame; out-of-range neighbours count as 0."""
    D, H, W = a.shape
    f = np.floor(q).astype(np.int64); t = q - f
    out = np.zeros(len(q))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                i = f + np.array([dz, dy, dx])
                ok = (i >= 0).all(1) & (i[:, 0] < D) & (i[:, 1] < H) & (i[:, 2] < W)
                w = (t[:, 0] if dz else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dx else 1 - t[:, 2])
                v = np.zeros(len(q)); v[ok] = a[i[ok, 0], i[ok, 1], i[ok, 2]]
                out += w * v
    return out


def sample_profile(arr, zyx, n, offsets):
    """(len(offsets), N) values in [0, 1] of the uint8 array arr (zarr or numpy) at zyx + o * n."""
    from ink3d.volume import read_padded
    zyx = np.asarray(zyx, np.float64); n = np.asarray(n, np.float64)
    v = np.zeros((len(offsets), len(zyx)))
    cells = np.floor(zyx / CELL).astype(np.int64)
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    R = max(abs(int(o)) for o in offsets) + 2
    for g in range(inv.max() + 1 if len(inv) else 0):
        m = np.nonzero(inv == g)[0]
        lo = np.floor(zyx[m].min(0) - R).astype(int); hi = np.ceil(zyx[m].max(0) + R).astype(int) + 1
        reg = read_padded(arr, (*lo, *hi)).astype(np.float64) / 255.0
        for i, o in enumerate(offsets):
            v[i, m] = trilinear(reg, zyx[m] + o * n[m] - lo)
    return v


def points_2877(segments, cache):
    from bench.bench0841 import DEFAULT_TILES, TILE, segment_points
    out = {}
    for seg in segments:
        P = segment_points(seg, Path(cache))
        yx = P["grid_yx"]; tile = np.full(len(yx), -1, np.int16)
        for k, (ty, tx) in enumerate(DEFAULT_TILES[seg]):
            tile[(yx[:, 0] >= ty) & (yx[:, 0] < ty + TILE) & (yx[:, 1] >= tx) & (yx[:, 1] < tx + TILE)] = k
        out[seg] = {"zyx": P["zyx"], "n": P["n"], "ink": P["ink"], "grid_yx": yx, "tile": tile}
    return out


def write_bbox(sets, path, margin):
    from bench.bench0841 import DEFAULT_TILES, VOL9_URL
    res = {"note": "bboxes [z0, y0, x0, z1, y1, x1) (level-0 voxels of the 9.366 um PHerc0841 scan) of the #2877 label points "
                   f"of each tile +- {margin} voxels; segment bbox = union of its tiles. Written by bench/score_zarr.py --write-bbox.",
           "volume": VOL9_URL, "spacing_um": 9.366, "margin": margin, "segments": {}}
    for seg, P in sets.items():
        rows = []
        for k, (ty, tx) in enumerate(DEFAULT_TILES[seg]):
            z = P["zyx"][P["tile"] == k]
            lo = np.floor(z.min(0)).astype(int) - margin; hi = np.ceil(z.max(0)).astype(int) + 1 + margin
            rows.append({"tile_yx": [ty, tx], "points": int(len(z)), "bbox": [*lo.tolist(), *hi.tolist()],
                         "centre": np.round(z.mean(0)).astype(int).tolist()})
        b = np.array([r["bbox"] for r in rows])
        res["segments"][seg] = {"bbox": [*b[:, :3].min(0).tolist(), *b[:, 3:].max(0).tolist()], "points": int(len(P["zyx"])), "tiles": rows}
    Path(path).write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", nargs="*", default=None)
    ap.add_argument("--segments2877", nargs="*", default=None, help="#2877 segments (no value = all three)")
    ap.add_argument("--cache", default="cache0841")
    ap.add_argument("--zarr", default="")
    ap.add_argument("--zarr-dir", default="")
    ap.add_argument("--offsets", type=int, nargs=2, default=(-12, 12))
    ap.add_argument("--out", default="")
    ap.add_argument("--save-profiles", action="store_true", help="also write OUT.<set>.npz (v, offsets, ink)")
    ap.add_argument("--dump-points", default="")
    ap.add_argument("--write-bbox", default="")
    ap.add_argument("--margin", type=int, default=128)
    a = ap.parse_args(argv)
    sets = {}
    if a.segments2877 is not None:
        from bench.bench0841 import SEGMENTS
        sets.update(points_2877(a.segments2877 or list(SEGMENTS), a.cache))
    for f in a.points or []:
        d = np.load(f); sets[Path(f).stem.replace("points_", "")] = {k: d[k] for k in d.files if k in ("zyx", "n", "ink", "grid_yx", "tile")}
    if not sets:
        raise SystemExit("no points: give --segments2877 and/or --points")
    if a.dump_points:
        Path(a.dump_points).mkdir(parents=True, exist_ok=True)
        for name, P in sets.items():
            np.savez_compressed(Path(a.dump_points) / f"points_{name}.npz", **P)
    if a.write_bbox:
        print(json.dumps(write_bbox(sets, a.write_bbox, a.margin)["segments"], indent=1))
    if not (a.zarr or a.zarr_dir):
        return
    from ink3d.infer import open_output
    O = np.arange(a.offsets[0], a.offsets[1] + 1)
    res = {"zarr": a.zarr or a.zarr_dir, "offsets": O.tolist(), "sets": {}}
    for name, P in sets.items():
        path = a.zarr or str(Path(a.zarr_dir) / f"{name}.zarr")
        arr, cov, attrs = open_output(path)
        if attrs.get("ink3d"):
            res.setdefault("zarr_attrs", attrs["ink3d"])
            if res["zarr_attrs"].get("mode") != attrs["ink3d"].get("mode"):
                res["zarr_attrs"]["mode"] = "mixed"
        v = sample_profile(arr, P["zyx"], P["n"], O)
        row = profile_metrics(v, P["ink"], O)
        if "tile" in P:
            row["tiles"] = {int(k): profile_metrics(v[:, P["tile"] == k], P["ink"][P["tile"] == k], O) for k in np.unique(P["tile"]) if k >= 0}
        row["zero_at_point_frac"] = round(float((v[list(O).index(0)] == 0).mean()), 4)
        if cov is not None:
            c0 = np.rint(np.asarray(P["zyx"], np.float64)).astype(np.int64)
            row["coverage_at_point_frac"] = round(float((sample_profile(cov, c0, np.zeros_like(c0, np.float64), [0])[0] > 0).mean()), 4)
        res["sets"][name] = row
        print(name, {k: x for k, x in row.items() if k != "tiles"}, flush=True)
        if a.save_profiles and a.out:
            np.savez_compressed(Path(a.out).with_suffix(f".{name}.npz"), v=v.astype(np.float32), offsets=O, ink=P["ink"])
    keys = [k for k in ("point", "max1", "max2", "max4", "mean3", "far_near_ink") if all(k in r for r in res["sets"].values())]
    res["mean_over_sets"] = {k: round(float(np.mean([r[k] for r in res["sets"].values() if r[k] is not None])), 4) for k in keys}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    print("MEAN", res["mean_over_sets"])


if __name__ == "__main__":
    main()
